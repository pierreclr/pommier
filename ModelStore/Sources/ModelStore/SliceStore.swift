import Foundation

/// The record written next to each installed slice.
public struct SliceManifest: Codable, Equatable, Sendable {
    public struct File: Codable, Equatable, Sendable {
        public var path: String
        public var size: Int64
    }

    public var formatVersion: Int
    public var repo: String
    /// The revision that was asked for.
    public var revision: String
    /// The commit the bytes come from.
    public var commit: String
    public var firstLayer: Int
    /// Exclusive.
    public var lastLayer: Int
    public var totalLayers: Int
    public var policy: SelectionPolicy
    public var tensorCount: Int
    public var files: [File]
    public var installedAt: Date

    public var layers: Range<Int> { firstLayer ..< lastLayer }

    public static let currentFormatVersion = 1
}

/// A slice found on disk.
public struct InstalledSlice: Equatable, Sendable {
    public var directory: URL
    public var manifest: SliceManifest
    public var bytesOnDisk: Int64
}

/// A download that was interrupted, kept for resuming.
public struct PartialDownload: Equatable, Sendable {
    public var directory: URL
    /// Where the slice will go once finished.
    public var destination: URL
    public var bytesOnDisk: Int64
}

/// Manages the slices installed under one root directory. A slice is a sub-directory holding a
/// `slice-manifest.json`; the manifest is only written once the slice is complete, and the
/// directory only appears under its final name by an atomic rename.
public struct SliceStore: Sendable {
    public var root: URL

    public static let manifestFileName = "slice-manifest.json"
    static let partialSuffix = ".partial"

    public init(root: URL) {
        self.root = root
    }

    /// A directory under the root for a new slice of `repo`, layers `layers`.
    public func directory(repo: String, layers: Range<Int>) -> URL {
        let name = repo.replacingOccurrences(of: "/", with: "--")
        return root.appendingPathComponent("\(name)--layers-\(layers.lowerBound)-\(layers.upperBound)")
    }

    /// Where a download into `destination` is staged: a hidden sibling on the same volume.
    public static func stagingDirectory(for destination: URL) -> URL {
        let parent = destination.deletingLastPathComponent()
        return parent.appendingPathComponent(".\(destination.lastPathComponent)\(partialSuffix)")
    }

    public static func readManifest(in directory: URL) throws -> SliceManifest {
        let data = try Data(contentsOf: directory.appendingPathComponent(manifestFileName))
        return try manifestDecoder.decode(SliceManifest.self, from: data)
    }

    static var manifestEncoder: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        return encoder
    }

    static var manifestDecoder: JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }

    public func installedSlices() throws -> [InstalledSlice] {
        guard FileManager.default.fileExists(atPath: root.path) else { return [] }
        let entries = try FileManager.default.contentsOfDirectory(
            at: root, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])
        return try entries.sorted { $0.lastPathComponent < $1.lastPathComponent }.compactMap { directory in
            guard (try? directory.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                let manifest = try? Self.readManifest(in: directory)
            else { return nil }
            return InstalledSlice(
                directory: directory, manifest: manifest, bytesOnDisk: try Self.bytesOnDisk(directory))
        }
    }

    public func partialDownloads() throws -> [PartialDownload] {
        guard FileManager.default.fileExists(atPath: root.path) else { return [] }
        let entries = try FileManager.default.contentsOfDirectory(
            at: root, includingPropertiesForKeys: nil, options: [])
        return try entries.compactMap { directory in
            let name = directory.lastPathComponent
            guard name.hasPrefix("."), name.hasSuffix(Self.partialSuffix) else { return nil }
            let finalName = String(name.dropFirst().dropLast(Self.partialSuffix.count))
            return PartialDownload(
                directory: directory, destination: root.appendingPathComponent(finalName),
                bytesOnDisk: try Self.bytesOnDisk(directory))
        }
    }

    /// The disk space of every installed slice and every partial download under the root.
    public func totalBytesUsed() throws -> Int64 {
        try installedSlices().reduce(0) { $0 + $1.bytesOnDisk }
            + partialDownloads().reduce(0) { $0 + $1.bytesOnDisk }
    }

    public func delete(_ slice: InstalledSlice) throws {
        try removeChild(slice.directory, requireManifest: true)
    }

    public func discard(_ partial: PartialDownload) throws {
        try removeChild(partial.directory, requireManifest: false)
    }

    private func removeChild(_ directory: URL, requireManifest: Bool) throws {
        let parent = directory.standardizedFileURL.deletingLastPathComponent().path
        guard parent == root.standardizedFileURL.path,
            !requireManifest
                || FileManager.default.fileExists(
                    atPath: directory.appendingPathComponent(Self.manifestFileName).path)
        else { throw ModelStoreError.notAnInstalledSlice(directory.path) }
        try FileManager.default.removeItem(at: directory)
    }

    /// The space files take on disk (allocated blocks, so a sparse partial file counts for what it
    /// holds).
    public static func bytesOnDisk(_ directory: URL) throws -> Int64 {
        let keys: [URLResourceKey] = [.isRegularFileKey, .totalFileAllocatedSizeKey, .fileSizeKey]
        guard let enumerator = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: keys)
        else { return 0 }
        var total: Int64 = 0
        for case let url as URL in enumerator {
            let values = try url.resourceValues(forKeys: Set(keys))
            guard values.isRegularFile == true else { continue }
            total += Int64(values.totalFileAllocatedSize ?? values.fileSize ?? 0)
        }
        return total
    }

    /// The free space usable for large files on the volume of `url`.
    public static func availableCapacity(at url: URL) -> Int64? {
        var probe = url
        while !FileManager.default.fileExists(atPath: probe.path), probe.pathComponents.count > 1 {
            probe.deleteLastPathComponent()
        }
        let values = try? probe.resourceValues(forKeys: [
            .volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey,
        ])
        if let important = values?.volumeAvailableCapacityForImportantUsage, important > 0 {
            return important
        }
        return values?.volumeAvailableCapacity.map(Int64.init)
    }
}
