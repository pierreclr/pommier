import Foundation
import XCTest

@testable import ModelStore

final class DownloadTests: XCTestCase {
    var root: URL!
    let model = FakeModel.make()

    override func setUpWithError() throws {
        root = try makeTemporaryDirectory()
        StubServer.shared.reset(files: model.files)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private func request(_ layers: Range<Int>, policy: SelectionPolicy = .referenceCompatible, sideFiles: SideFiles? = nil) -> SliceRequest {
        SliceRequest(
            repo: FakeModel.repo, layers: layers, totalLayers: 4,
            destination: SliceStore(root: root).directory(repo: FakeModel.repo, layers: layers),
            sideFiles: sideFiles, policy: policy)
    }

    private func planner(maximumRequest: Int64 = 16 << 20, gap: Int64 = 0) -> SlicePlanner {
        var options = SlicePlanner.Options()
        options.maximumRequestBytes = maximumRequest
        options.maximumGapBytes = gap
        options.headerProbeBytes = 64  // force the second header read
        return SlicePlanner(source: makeStubSource(), options: options)
    }

    private func downloader(concurrency: Int = 3, attempts: Int = 1) -> SliceDownloader {
        var options = SliceDownloader.Options()
        options.maximumConcurrentRequests = concurrency
        options.maximumAttempts = attempts
        options.retryDelay = .milliseconds(1)
        return SliceDownloader(source: makeStubSource(), options: options)
    }

    private func shardRangeRequests() -> [LoggedRequest] {
        StubServer.shared.log.filter { $0.url.contains("cdn.test") && $0.url.contains(".safetensors") }
    }

    func testPlanBeforeDownloading() async throws {
        let plan = try await planner().plan(request(1 ..< 3))
        XCTAssertEqual(plan.commit, FakeModel.commit)
        XCTAssertEqual(plan.shards.map(\.path), ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
        XCTAssertEqual(
            plan.tensors.map(\.name),
            [
                "model.embed_tokens.weight", "model.layers.1.mlp.weight",
                "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight",
                "model.layers.1.ple.ple_embedding.ngram_embedding.1.weight",
                "lm_head.weight", "model.layers.1.norm.weight", "model.layers.2.empty",
                "model.layers.2.mlp.weight", "model.layers.2.norm.weight", "model.norm.weight",
            ])
        let expectedBytes: Int64 = 1000 + 517 + 2048 + 1500 + 900 + 64 + 777 + 64 + 48
        XCTAssertEqual(plan.tensorBytes, expectedBytes)
        XCTAssertEqual(plan.keptTotals[.ngramTable], CategoryTotal(tensors: 2, bytes: 3548))
        XCTAssertEqual(plan.checkpointTotals[.layer]?.tensors, 9)
        // Layer 1 is in the slice, so the n-gram tables are too; the side files of a non-first
        // slice are the configuration only.
        XCTAssertEqual(plan.sideFiles, [RemoteFile(path: "config.json", size: Int64(model.config.count))])
        XCTAssertEqual(plan.downloadBytes, plan.tensorBytes + Int64(model.config.count))
        XCTAssertEqual(plan.weightsFileSize, Int64(model.expectedSlice(keeping: FakeModel.referenceKeeps(1 ..< 3)).count))
        // Only headers and the configuration were read: no tensor byte.
        let shardReads = shardRangeRequests()
        XCTAssertEqual(shardReads.count, 4)  // a probe and the rest of each header
        XCTAssertTrue(shardReads.allSatisfy { $0.range != nil })
        XCTAssertFalse(FileManager.default.fileExists(atPath: SliceStore.stagingDirectory(for: plan.request.destination).path))
    }

    func testDownloadIsByteExactAndCompatible() async throws {
        for (layers, policy) in [(1 ..< 3, SelectionPolicy.referenceCompatible), (0 ..< 1, .referenceCompatible), (2 ..< 4, .minimal), (0 ..< 4, .referenceCompatible)] {
            StubServer.shared.clearLog()
            let plan = try await planner(maximumRequest: 300).plan(request(layers, policy: policy))
            StubServer.shared.clearLog()
            let seen = Box<[SliceProgress]>([])
            let slice = try await downloader().download(plan) { seen.value.append($0) }

            let written = try Data(contentsOf: slice.directory.appendingPathComponent("model.safetensors"))
            let selector = TensorSelector(layers: layers, totalLayers: 4, policy: policy)
            XCTAssertEqual(written, model.expectedSlice(keeping: selector.keeps), "\(layers) \(policy)")
            if policy == .referenceCompatible {
                XCTAssertEqual(written, model.expectedSlice(keeping: FakeModel.referenceKeeps(layers)))
            }
            XCTAssertEqual(try Data(contentsOf: slice.directory.appendingPathComponent("config.json")), model.config)
            XCTAssertEqual(
                FileManager.default.fileExists(atPath: slice.directory.appendingPathComponent("tokenizer.json").path),
                layers.lowerBound == 0)

            // Every tensor read back through the rewritten header.
            let prefix = Array(written.prefix(Int(plan.headerPrefix.count)))
            let header = try SafetensorsHeader.parse(prefix: prefix, file: "slice")
            let originals = Dictionary(uniqueKeysWithValues: model.shards.flatMap(\.tensors).map { ($0.name, $0.bytes) })
            for tensor in header.tensors {
                let start = Int(header.dataStart + tensor.dataRange.lowerBound)
                let end = Int(header.dataStart + tensor.dataRange.upperBound)
                XCTAssertEqual(Array(written[start ..< end]), originals[tensor.name], tensor.name)
            }

            // Requests: all ranged, never over 300 bytes, the Range header survived the redirect,
            // a generic User-Agent, and the bytes requested are exactly the planned ones.
            let requests = shardRangeRequests()
            XCTAssertEqual(requests.count, plan.chunks.count)
            var requested: Int64 = 0
            for logged in requests {
                let bounds = try XCTUnwrap(logged.range).dropFirst(6).split(separator: "-").map { Int64($0)! }
                XCTAssertLessThanOrEqual(bounds[1] - bounds[0] + 1, 300)
                requested += bounds[1] - bounds[0] + 1
                XCTAssertEqual(logged.userAgent, HubSource.defaultUserAgent)
            }
            XCTAssertEqual(requested, plan.tensorBytes)
            XCTAssertEqual(seen.value.last, SliceProgress(completedBytes: plan.downloadBytes, totalBytes: plan.downloadBytes))
            XCTAssertEqual(seen.value.map(\.completedBytes), seen.value.map(\.completedBytes).sorted())
        }
    }

    func testCoalescingNeedsFewRequests() async throws {
        let plan = try await planner().plan(request(0 ..< 4))
        // Kept tensors are back to back in each shard, except around the dropped
        // `model.layers.10.unused` in the second one: three requests.
        XCTAssertEqual(plan.chunks.count, 3)
        XCTAssertEqual(plan.chunks.map(\.segments.count), [6, 4, 2])
        try await downloader().download(plan)
        XCTAssertEqual(shardRangeRequests().filter { $0.range != nil }.count, 4 + 3)
    }

    func testOnlyCategoriesKeepsThoseTensorsAndTheSideFiles() async throws {
        var options = SlicePlanner.Options()
        options.onlyCategories = [.inputEmbedding]
        let plan = try await SlicePlanner(source: makeStubSource(), options: options).plan(request(0 ..< 2))
        XCTAssertEqual(plan.tensors.map(\.name), ["model.embed_tokens.weight"])
        XCTAssertEqual(Set(plan.keptTotals.keys), [.inputEmbedding])
        XCTAssertTrue(plan.sideFiles.contains { $0.path == "config.json" })
        let slice = try await downloader().download(plan)
        let written = try Data(contentsOf: slice.directory.appendingPathComponent("model.safetensors"))
        XCTAssertEqual(written, model.expectedSlice(keeping: { $0 == "model.embed_tokens.weight" }))
    }

    func testMinimalPolicyDropsUnusedEdgeTensors() async throws {
        let middle = try await planner().plan(request(1 ..< 3, policy: .minimal))
        XCTAssertFalse(middle.tensors.contains { [.inputEmbedding, .outputHead, .finalNorm].contains($0.category) })
        XCTAssertEqual(middle.keptTotals[.ngramTable]?.tensors, 2)
        let last = try await planner().plan(request(3 ..< 4, policy: .minimal))
        XCTAssertEqual(Set(last.tensors.map(\.category)), [.layer, .outputHead, .finalNorm])
        let first = try await planner().plan(request(0 ..< 1, policy: .minimal))
        XCTAssertEqual(Set(first.tensors.map(\.category)), [.layer, .inputEmbedding])
    }

    func testRangeIgnoredIsAnError() async throws {
        let plan = try await planner().plan(request(1 ..< 3))
        StubServer.shared.ignoreRange = true
        do {
            try await downloader().download(plan)
            XCTFail("expected an error")
        } catch {
            // Requests run concurrently: whichever shard answers first reports the error.
            guard case .rangeNotHonoured(let url) = error as? ModelStoreError else { return XCTFail("\(error)") }
            XCTAssertTrue(url.hasPrefix("https://hub.test/\(FakeModel.repo)/resolve/\(FakeModel.commit)/model-0000"), url)
        }
        XCTAssertTrue(try SliceStore(root: root).installedSlices().isEmpty)
    }

    func testCredentialsStayOnTheHub() async throws {
        let source = makeStubSource(token: "secret-token")
        _ = try await source.read(repo: FakeModel.repo, commit: FakeModel.commit, path: "config.json", range: 0 ..< 10)
        let log = StubServer.shared.log
        XCTAssertEqual(log.first { $0.url.contains("hub.test") }?.authorization, "Bearer secret-token")
        XCTAssertNil(log.first { $0.url.contains("cdn.test") }?.authorization)
        XCTAssertEqual(log.first { $0.url.contains("cdn.test") }?.range, "bytes=0-9")
    }

    func testResumeAfterInterruption() async throws {
        let plan = try await planner(maximumRequest: 200).plan(request(0 ..< 4))
        XCTAssertGreaterThan(plan.chunks.count, 20)
        StubServer.shared.clearLog()
        StubServer.shared.failShardRequests(after: 9)
        do {
            try await downloader(concurrency: 1).download(plan)
            XCTFail("expected an interruption")
        } catch {
            XCTAssertEqual(error as? ModelStoreError, .httpStatus(500, url: "https://hub.test/\(FakeModel.repo)/resolve/\(FakeModel.commit)/model-00001-of-00002.safetensors"))
        }
        let store = SliceStore(root: root)
        XCTAssertTrue(try store.installedSlices().isEmpty)
        XCTAssertEqual(try store.partialDownloads().map(\.destination.lastPathComponent), [plan.request.destination.lastPathComponent])
        let firstRun = Set(shardRangeRequests().prefix(9).compactMap(\.range))
        XCTAssertEqual(firstRun.count, 9)

        StubServer.shared.failShardRequests(after: nil)
        StubServer.shared.clearLog()
        let seen = Box<[SliceProgress]>([])
        let slice = try await downloader(concurrency: 4).download(plan) { seen.value.append($0) }
        let secondRun = Set(shardRangeRequests().compactMap(\.range))
        XCTAssertTrue(firstRun.isDisjoint(with: secondRun), "finished ranges were fetched again")
        XCTAssertEqual(firstRun.count + secondRun.count, plan.chunks.count)
        XCTAssertGreaterThan(seen.value.first!.completedBytes, 0)
        XCTAssertEqual(
            try Data(contentsOf: slice.directory.appendingPathComponent("model.safetensors")),
            model.expectedSlice(keeping: FakeModel.referenceKeeps(0 ..< 4)))
        XCTAssertTrue(try store.partialDownloads().isEmpty)
    }

    func testDifferentPlanStartsOver() async throws {
        let plan = try await planner(maximumRequest: 200).plan(request(0 ..< 4))
        StubServer.shared.failShardRequests(after: 5)
        _ = try? await downloader(concurrency: 1).download(plan)
        StubServer.shared.failShardRequests(after: nil)
        // Same destination, other chunking: nothing of the old attempt is trusted.
        let other = try await planner(maximumRequest: 333).plan(request(0 ..< 4))
        StubServer.shared.clearLog()
        let slice = try await downloader().download(other)
        XCTAssertEqual(shardRangeRequests().count, other.chunks.count)
        XCTAssertEqual(
            try Data(contentsOf: slice.directory.appendingPathComponent("model.safetensors")),
            model.expectedSlice(keeping: FakeModel.referenceKeeps(0 ..< 4)))
    }

    func testCancellation() async throws {
        let plan = try await planner(maximumRequest: 100).plan(request(0 ..< 4))
        StubServer.shared.delay = 0.05
        let completed = Box<Int64>(0)
        let task = Task { try await downloader(concurrency: 2).download(plan) { completed.value = $0.completedBytes } }
        // Cancel once a few ranges are in.
        let sideBytes = plan.sideFiles.reduce(0) { $0 + $1.size }
        while completed.value < sideBytes + 300 { try await Task.sleep(for: .milliseconds(5)) }
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("expected cancellation")
        } catch {
            XCTAssertTrue(error is CancellationError, "\(error)")
        }
        let store = SliceStore(root: root)
        XCTAssertTrue(try store.installedSlices().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: plan.request.destination.path))
        let fetched = shardRangeRequests().count
        XCTAssertLessThan(fetched, plan.chunks.count)

        StubServer.shared.delay = 0
        StubServer.shared.clearLog()
        let slice = try await downloader().download(plan)
        XCTAssertLessThan(shardRangeRequests().count, plan.chunks.count)
        XCTAssertEqual(
            try Data(contentsOf: slice.directory.appendingPathComponent("model.safetensors")),
            model.expectedSlice(keeping: FakeModel.referenceKeeps(0 ..< 4)))
    }

    func testManifestListAndDelete() async throws {
        let store = SliceStore(root: root)
        XCTAssertEqual(try store.totalBytesUsed(), 0)
        let first = try await downloader().download(try await planner().plan(request(0 ..< 2)))
        let second = try await downloader().download(try await planner().plan(request(2 ..< 4, policy: .minimal)))

        let slices = try store.installedSlices()
        XCTAssertEqual(slices.map(\.directory.lastPathComponent), [first.directory.lastPathComponent, second.directory.lastPathComponent])
        let manifest = slices[0].manifest
        XCTAssertEqual(manifest.repo, FakeModel.repo)
        XCTAssertEqual(manifest.revision, "main")
        XCTAssertEqual(manifest.commit, FakeModel.commit)
        XCTAssertEqual(manifest.layers, 0 ..< 2)
        XCTAssertEqual(manifest.totalLayers, 4)
        XCTAssertEqual(manifest.policy, .referenceCompatible)
        XCTAssertEqual(Set(manifest.files.map(\.path)), ["model.safetensors", "config.json", "tokenizer.json"])
        XCTAssertEqual(slices[1].manifest.policy, .minimal)
        XCTAssertEqual(slices[1].manifest.files.map(\.path), ["model.safetensors", "config.json"])
        for slice in slices {
            let logical = slice.manifest.files.reduce(0) { $0 + $1.size }
            XCTAssertGreaterThanOrEqual(slice.bytesOnDisk, logical)
        }
        XCTAssertEqual(try store.totalBytesUsed(), slices.reduce(0) { $0 + $1.bytesOnDisk })
        XCTAssertFalse(FileManager.default.fileExists(atPath: first.directory.appendingPathComponent("download-journal.json").path))

        // A second download to an installed destination is refused.
        do {
            try await downloader().download(try await planner().plan(request(0 ..< 2)))
            XCTFail("expected an error")
        } catch {
            XCTAssertEqual(error as? ModelStoreError, .destinationExists(first.directory.standardizedFileURL.path))
        }

        try store.delete(slices[0])
        XCTAssertEqual(try store.installedSlices().map(\.manifest.layers), [2 ..< 4])
        XCTAssertThrowsError(
            try store.delete(InstalledSlice(directory: root.deletingLastPathComponent(), manifest: manifest, bytesOnDisk: 0)))
        try store.delete(try store.installedSlices()[0])
        XCTAssertEqual(try store.totalBytesUsed(), 0)
    }

    func testRequestValidation() async throws {
        do {
            _ = try await planner().plan(request(0 ..< 4).with { $0.totalLayers = 5; $0.layers = 0 ..< 5 })
            XCTFail("expected an error")
        } catch {
            XCTAssertEqual(error as? ModelStoreError, .invalidRequest("the model has 4 layers, the request says 5"))
        }
        do {
            _ = try await planner().plan(request(0 ..< 4).with { $0.layers = 3 ..< 3 })
            XCTFail("expected an error")
        } catch {
            XCTAssertEqual(error as? ModelStoreError, .invalidRequest("layer range 3..<3 is not inside 0..<4"))
        }
        do {
            _ = try await planner().plan(request(0 ..< 4, sideFiles: SideFiles(required: ["config.json", "missing.txt"])))
            XCTFail("expected an error")
        } catch {
            XCTAssertEqual(error as? ModelStoreError, .missingFile("missing.txt"))
        }
    }
}

extension SliceRequest {
    func with(_ change: (inout SliceRequest) -> Void) -> SliceRequest {
        var copy = self
        change(&copy)
        return copy
    }
}
