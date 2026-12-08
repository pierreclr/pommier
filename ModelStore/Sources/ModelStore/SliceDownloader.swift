import Foundation

public struct SliceProgress: Equatable, Sendable {
    public var completedBytes: Int64
    public var totalBytes: Int64

    public var fractionCompleted: Double {
        totalBytes == 0 ? 1 : Double(completedBytes) / Double(totalBytes)
    }
}

/// Downloads a planned slice.
///
/// The slice is assembled in a hidden staging directory next to its destination:
/// `model.safetensors` is created at its final size, its header is written, and each range
/// request writes its pieces at their final offsets. A journal records the finished requests
/// (after their bytes are flushed to disk), so an interrupted or cancelled download resumes
/// without fetching them again. Once every byte is there and checked, the manifest is written and
/// the staging directory is renamed to the destination: a slice that is not complete never
/// appears as installed.
public struct SliceDownloader: Sendable {
    public struct Options: Sendable {
        /// Range requests in flight at once.
        public var maximumConcurrentRequests = 4
        /// Attempts per request before giving up (transient errors only).
        public var maximumAttempts = 3
        /// Pause before the second attempt; doubled for each further attempt.
        public var retryDelay: Duration = .milliseconds(500)
        /// Refuse to start when the volume has less free space than what remains to write.
        public var checkDiskSpace = true

        public init() {}
    }

    public static let weightsFileName = "model.safetensors"
    static let journalFileName = "download-journal.json"

    public var source: SliceSource
    public var options: Options

    public init(source: SliceSource, options: Options = Options()) {
        self.source = source
        self.options = options
    }

    struct Journal: Codable {
        var fingerprint: String
        var completedChunks: Set<Int>
    }

    @discardableResult
    public func download(
        _ plan: SlicePlan, progress: (@Sendable (SliceProgress) -> Void)? = nil
    ) async throws -> InstalledSlice {
        let fileManager = FileManager.default
        let destination = plan.request.destination.standardizedFileURL
        guard !fileManager.fileExists(atPath: destination.path) else {
            throw ModelStoreError.destinationExists(destination.path)
        }
        let staging = SliceStore.stagingDirectory(for: destination)
        let journalURL = staging.appendingPathComponent(Self.journalFileName)
        let weightsURL = staging.appendingPathComponent(Self.weightsFileName)

        // Reuse a previous attempt only if it follows the same plan.
        var journal = (try? Data(contentsOf: journalURL)).flatMap { try? JSONDecoder().decode(Journal.self, from: $0) }
        if journal?.fingerprint != plan.fingerprint {
            if fileManager.fileExists(atPath: staging.path) { try fileManager.removeItem(at: staging) }
            journal = Journal(fingerprint: plan.fingerprint, completedChunks: [])
        }
        try fileManager.createDirectory(at: staging, withIntermediateDirectories: true)
        let weightsSize = (try? weightsURL.resourceValues(forKeys: [.fileSizeKey]).fileSize).map(Int64.init)
        if weightsSize != plan.weightsFileSize { journal!.completedChunks = [] }
        journal!.completedChunks.formIntersection(plan.chunks.map(\.index))
        let recorder = JournalRecorder(url: journalURL, journal: journal!)
        try await recorder.save()

        let pendingSideFiles = plan.sideFiles.filter { file in
            let size = try? staging.appendingPathComponent(file.path).resourceValues(forKeys: [.fileSizeKey]).fileSize
            return size.map(Int64.init) != file.size
        }
        let pendingChunks = plan.chunks.filter { !journal!.completedChunks.contains($0.index) }
        let remaining = pendingChunks.reduce(0) { $0 + $1.length } + pendingSideFiles.reduce(0) { $0 + $1.size }
        if options.checkDiskSpace, let available = SliceStore.availableCapacity(at: staging),
            available < remaining
        {
            throw ModelStoreError.insufficientDiskSpace(required: remaining, available: available)
        }
        let counter = ProgressCounter(
            completed: plan.downloadBytes - remaining, total: plan.downloadBytes, report: progress)
        await counter.report()

        // Side files: small, fetched whole.
        for file in pendingSideFiles {
            try Task.checkCancellation()
            let data = try await withRetries {
                try await source.readWhole(repo: plan.request.repo, commit: plan.commit, path: file.path)
            }
            guard Int64(data.count) == file.size else {
                throw ModelStoreError.unexpectedLength(url: file.path, expected: file.size, received: Int64(data.count))
            }
            try data.write(to: staging.appendingPathComponent(file.path), options: .atomic)
            await counter.add(file.size)
        }

        // The weights file, at its final size, with its header.
        let output = try OutputFile(url: weightsURL, size: plan.weightsFileSize)
        defer { output.close() }
        try output.write(plan.headerPrefix, at: 0)

        try await withThrowingTaskGroup(of: DownloadChunk.self) { group in
            var queue = pendingChunks.makeIterator()
            func startNext() -> Bool {
                guard let chunk = queue.next() else { return false }
                group.addTask {
                    try Task.checkCancellation()
                    let bytes = try await withRetries {
                        try await source.read(
                            repo: plan.request.repo, commit: plan.commit, path: chunk.shard,
                            range: chunk.sourceRange)
                    }
                    guard Int64(bytes.count) == chunk.length else {
                        throw ModelStoreError.unexpectedLength(
                            url: chunk.shard, expected: chunk.length, received: Int64(bytes.count))
                    }
                    try bytes.withUnsafeBytes { raw in
                        for segment in chunk.segments {
                            try output.write(
                                UnsafeRawBufferPointer(
                                    rebasing: raw[Int(segment.offsetInChunk) ..< Int(segment.offsetInChunk + segment.length)]),
                                at: segment.destinationOffset)
                        }
                    }
                    try output.flush()
                    return chunk
                }
                return true
            }
            for _ in 0 ..< max(1, options.maximumConcurrentRequests) {
                if !startNext() { break }
            }
            while let chunk = try await group.next() {
                try await recorder.complete(chunk.index)
                await counter.add(chunk.length)
                _ = startNext()
            }
        }
        try Task.checkCancellation()

        // Checks before installing.
        let completed = await recorder.completed
        guard completed.isSuperset(of: plan.chunks.map(\.index)) else {
            throw ModelStoreError.verificationFailed("some byte ranges are missing")
        }
        try output.flush()
        guard try output.size() == plan.weightsFileSize else {
            throw ModelStoreError.verificationFailed("\(Self.weightsFileName) has the wrong size")
        }
        guard try output.read(0 ..< Int64(plan.headerPrefix.count)) == plan.headerPrefix else {
            throw ModelStoreError.verificationFailed("\(Self.weightsFileName) has the wrong header")
        }
        for file in plan.sideFiles {
            let size = try staging.appendingPathComponent(file.path).resourceValues(forKeys: [.fileSizeKey]).fileSize
            guard size.map(Int64.init) == file.size else {
                throw ModelStoreError.verificationFailed("\(file.path) has the wrong size")
            }
        }

        let manifest = SliceManifest(
            formatVersion: SliceManifest.currentFormatVersion, repo: plan.request.repo,
            revision: plan.request.revision, commit: plan.commit,
            firstLayer: plan.request.layers.lowerBound, lastLayer: plan.request.layers.upperBound,
            totalLayers: plan.request.totalLayers, policy: plan.request.policy,
            tensorCount: plan.tensors.count,
            files: [.init(path: Self.weightsFileName, size: plan.weightsFileSize)]
                + plan.sideFiles.map { .init(path: $0.path, size: $0.size) },
            installedAt: Date())
        try fileManager.removeItem(at: journalURL)
        try SliceStore.manifestEncoder.encode(manifest)
            .write(to: staging.appendingPathComponent(SliceStore.manifestFileName), options: .atomic)
        try fileManager.createDirectory(
            at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard rename(staging.path, destination.path) == 0 else {
            throw ModelStoreError.io("cannot move the slice into \(destination.path): errno \(errno)")
        }
        return InstalledSlice(
            directory: destination, manifest: manifest,
            bytesOnDisk: try SliceStore.bytesOnDisk(destination))
    }

    private func withRetries<T>(_ body: () async throws -> T) async throws -> T {
        var attempt = 1
        var delay = options.retryDelay
        while true {
            do {
                return try await body()
            } catch {
                if error is CancellationError || Task.isCancelled { throw CancellationError() }
                guard attempt < options.maximumAttempts, Self.isTransient(error) else { throw error }
                attempt += 1
                try await Task.sleep(for: delay)
                delay *= 2
            }
        }
    }

    static func isTransient(_ error: Error) -> Bool {
        if error is URLError { return true }
        switch error as? ModelStoreError {
        case .httpStatus(let status, _): return status == 429 || status >= 500
        case .unexpectedLength, .offline, .rateLimited: return true
        default: return false
        }
    }
}

private actor JournalRecorder {
    let url: URL
    var journal: SliceDownloader.Journal

    init(url: URL, journal: SliceDownloader.Journal) {
        self.url = url
        self.journal = journal
    }

    var completed: Set<Int> { journal.completedChunks }

    func complete(_ index: Int) throws {
        journal.completedChunks.insert(index)
        try save()
    }

    func save() throws {
        try JSONEncoder().encode(journal).write(to: url, options: .atomic)
    }
}

private actor ProgressCounter {
    var completed: Int64
    let total: Int64
    let callback: (@Sendable (SliceProgress) -> Void)?

    init(completed: Int64, total: Int64, report: (@Sendable (SliceProgress) -> Void)?) {
        self.completed = completed
        self.total = total
        callback = report
    }

    func add(_ bytes: Int64) {
        completed += bytes
        report()
    }

    func report() {
        callback?(SliceProgress(completedBytes: completed, totalBytes: total))
    }
}

/// Positional writes into one file, safe from several tasks at once.
private final class OutputFile: @unchecked Sendable {
    let url: URL
    private let descriptor: Int32

    init(url: URL, size: Int64) throws {
        self.url = url
        descriptor = open(url.path, O_RDWR | O_CREAT, 0o644)
        guard descriptor >= 0 else { throw ModelStoreError.io("cannot open \(url.path): errno \(errno)") }
        var info = stat()
        guard fstat(descriptor, &info) == 0 else { throw ModelStoreError.io("cannot stat \(url.path)") }
        if Int64(info.st_size) != size, ftruncate(descriptor, off_t(size)) != 0 {
            throw ModelStoreError.io("cannot size \(url.path): errno \(errno)")
        }
    }

    func close() { _ = Darwin.close(descriptor) }

    func write(_ bytes: [UInt8], at offset: Int64) throws {
        try bytes.withUnsafeBytes { try write($0, at: offset) }
    }

    func write(_ buffer: UnsafeRawBufferPointer, at offset: Int64) throws {
        var done = 0
        while done < buffer.count {
            let written = pwrite(descriptor, buffer.baseAddress! + done, buffer.count - done, off_t(offset) + off_t(done))
            guard written > 0 else { throw ModelStoreError.io("cannot write \(url.path): errno \(errno)") }
            done += written
        }
    }

    func flush() throws {
        guard fsync(descriptor) == 0 else { throw ModelStoreError.io("cannot flush \(url.path): errno \(errno)") }
    }

    func size() throws -> Int64 {
        var info = stat()
        guard fstat(descriptor, &info) == 0 else { throw ModelStoreError.io("cannot stat \(url.path)") }
        return Int64(info.st_size)
    }

    func read(_ range: Range<Int64>) throws -> [UInt8] {
        var buffer = [UInt8](repeating: 0, count: Int(range.upperBound - range.lowerBound))
        var done = 0
        try buffer.withUnsafeMutableBytes { raw in
            while done < raw.count {
                let n = pread(descriptor, raw.baseAddress! + done, raw.count - done, off_t(range.lowerBound) + off_t(done))
                guard n > 0 else { throw ModelStoreError.io("cannot read \(url.path)") }
                done += n
            }
        }
        return buffer
    }
}
