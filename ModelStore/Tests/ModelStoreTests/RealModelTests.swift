import Foundation
import PommierCore
import XCTest

@testable import ModelStore

/// Opt-in checks against a real checkpoint. Skipped unless their environment variables are set.
///
/// - `MODELSTORE_LOCAL_MODEL`: a complete local copy of a model (only headers are read, unless
///   `MODELSTORE_LOCAL_SLICE_OUTPUT` asks for a slice to be written).
/// - `MODELSTORE_REAL_NETWORK=1` with `MODELSTORE_REAL_REPO`: reads the shard headers and ONE
///   small tensor from the Hugging Face Hub, and compares them with the local copy.
final class RealModelTests: XCTestCase {
    private var environment: [String: String] { ProcessInfo.processInfo.environment }

    private func localModel() throws -> URL {
        guard let path = environment["MODELSTORE_LOCAL_MODEL"] else {
            throw XCTSkip("set MODELSTORE_LOCAL_MODEL to a local model directory")
        }
        return URL(fileURLWithPath: path)
    }

    private func layerCount(_ directory: URL) throws -> Int {
        let object = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("config.json"))) as! [String: Any]
        let text = object["text_config"] as? [String: Any]
        return (text?["num_hidden_layers"] ?? object["num_hidden_layers"]) as! Int
    }

    private static func describe(_ totals: [TensorCategory: CategoryTotal]) -> String {
        TensorCategory.allCases.compactMap { category in
            totals[category].map { "\(category.rawValue): \($0.tensors) tensors, \($0.bytes) bytes" }
        }.joined(separator: "; ")
    }

    func testLocalCheckpointSelection() async throws {
        let directory = try localModel()
        let total = try layerCount(directory)
        let planner = SlicePlanner(source: LocalDirectorySource(directory: directory))
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("unused-\(UUID().uuidString)")

        let reference = try await planner.plan(
            SliceRequest(repo: "local/model", layers: 23 ..< total, totalLayers: total, destination: scratch))
        print("checkpoint: \(Self.describe(reference.checkpointTotals))")
        for (layers, policy) in [
            (0 ..< 23, SelectionPolicy.referenceCompatible), (23 ..< total, .referenceCompatible),
            (0 ..< 23, .minimal), (23 ..< total, .minimal), (10 ..< 20, .minimal),
        ] {
            let plan = try await planner.plan(
                SliceRequest(repo: "local/model", layers: layers, totalLayers: total, destination: scratch, policy: policy))
            print(
                "slice \(layers) \(policy): \(plan.tensors.count) tensors, \(plan.tensorBytes) bytes, "
                    + "\(plan.chunks.count) requests of \(plan.chunks.reduce(0) { $0 + $1.length }) bytes, "
                    + "side files \(plan.sideFiles.map(\.path)); \(Self.describe(plan.keptTotals))")
        }
        if total == 40 {
            // What the reference packing script reported for this range.
            XCTAssertEqual(reference.tensors.count, 948)
            XCTAssertEqual(reference.tensorBytes, 8_713_112_704)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: scratch.path))

        // Optionally write a slice, to compare with the output of the reference script.
        if let output = environment["MODELSTORE_LOCAL_SLICE_OUTPUT"], let spec = environment["MODELSTORE_LOCAL_SLICE_LAYERS"] {
            let bounds = spec.split(separator: "-").map { Int($0)! }
            let plan = try await planner.plan(
                SliceRequest(
                    repo: "local/model", layers: bounds[0] ..< bounds[1], totalLayers: total,
                    destination: URL(fileURLWithPath: output), sideFiles: .configOnly))
            let start = Date()
            let slice = try await SliceDownloader(source: LocalDirectorySource(directory: directory)).download(plan)
            print("wrote \(slice.directory.path): \(plan.tensors.count) tensors, \(plan.weightsFileSize) bytes in \(Date().timeIntervalSince(start)) s")
        }
    }

    func testRealNetworkHeadersAndOneTensor() async throws {
        guard environment["MODELSTORE_REAL_NETWORK"] == "1", let repo = environment["MODELSTORE_REAL_REPO"] else {
            throw XCTSkip("set MODELSTORE_REAL_NETWORK=1 and MODELSTORE_REAL_REPO to read from the Hub")
        }
        let directory = try localModel()
        let total = try layerCount(directory)
        let hub = HubSource()
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("unused-\(UUID().uuidString)")
        let request = SliceRequest(repo: repo, layers: 23 ..< total, totalLayers: total, destination: scratch)

        // Headers only.
        let remote = try await SlicePlanner(source: hub).plan(request)
        let local = try await SlicePlanner(source: LocalDirectorySource(directory: directory)).plan(request)
        print("commit \(remote.commit); \(remote.tensors.count) tensors, \(remote.downloadBytes) bytes to download")
        XCTAssertEqual(remote.commit.count, 40)
        XCTAssertEqual(remote.headerPrefix, local.headerPrefix)
        XCTAssertEqual(remote.shards.map(\.path), local.shards.map(\.path))
        XCTAssertEqual(remote.shards.map(\.size), local.shards.map(\.size))
        XCTAssertEqual(remote.chunks, local.chunks)

        // One small tensor (a few bytes to a few KB), compared byte for byte.
        let tensor = try XCTUnwrap(
            remote.tensors.filter { $0.size >= 64 && $0.size <= 8192 }.min { $0.size < $1.size })
        let bytes = try await hub.read(repo: repo, commit: remote.commit, path: tensor.shard, range: tensor.sourceRange)
        let expected = try await LocalDirectorySource(directory: directory)
            .read(repo: repo, commit: "local", path: tensor.shard, range: tensor.sourceRange)
        print("tensor \(tensor.name): \(bytes.count) bytes from \(tensor.shard) \(tensor.sourceRange)")
        XCTAssertEqual(bytes, expected)
    }

    /// Downloads only the vision encoder of `MODELSTORE_REAL_REPO` (range requests on the shards)
    /// and the first slice's side files to `MODELSTORE_VISION_OUTPUT`, which must not exist.
    func testVisionEncoderOnlyFromTheHub() async throws {
        guard environment["MODELSTORE_REAL_NETWORK"] == "1", let repo = environment["MODELSTORE_REAL_REPO"],
            let output = environment["MODELSTORE_VISION_OUTPUT"]
        else {
            throw XCTSkip("set MODELSTORE_REAL_NETWORK=1, MODELSTORE_REAL_REPO and MODELSTORE_VISION_OUTPUT")
        }
        let total = SupportedModels.model(repo: repo)?.descriptor.layerCount ?? 40
        var options = SlicePlanner.Options()
        options.onlyCategories = [.vision]
        let plan = try await SlicePlanner(source: HubSource(), options: options).plan(
            SliceRequest(
                repo: repo, layers: 0 ..< 1, totalLayers: total, destination: URL(fileURLWithPath: output),
                sideFiles: SideFiles(
                    required: ["config.json"],
                    optional: ["preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja"])))
        print("commit \(plan.commit): \(plan.tensors.count) vision tensors, \(plan.tensorBytes) bytes, \(plan.chunks.count) requests, side files \(plan.sideFiles.map { "\($0.path) \($0.size)" })")
        XCTAssertEqual(Set(plan.keptTotals.keys), [.vision])
        let start = Date()
        let slice = try await SliceDownloader(source: HubSource()).download(plan)
        print("wrote \(slice.directory.path) in \(Int(Date().timeIntervalSince(start))) s")
    }

    private static func mib(_ bytes: UInt64) -> String { String(format: "%.0f MiB", Double(bytes) / 1_048_576) }

    /// Resident memory of a slice with the current engine, which loads the input embedding, the
    /// output head and the final mixer on every slice.
    private static func residentToday(_ entry: InspectedCheckpoint, _ layers: Range<Int>) -> UInt64 {
        entry.layerMemoryBytes[layers].reduce(0, +) + entry.inputEmbeddingBytes + entry.outputHeadBytes + entry.finalMixerBytes
    }

    func testLocalCheckpointFigures() async throws {
        let directory = try localModel()
        let outcome = try await CheckpointInspector(source: LocalDirectorySource(directory: directory))
            .inspect(repo: "local/model", commit: "local")
        guard case .accepted(let entry) = outcome else { return XCTFail("\(outcome)") }
        let d = entry.descriptor
        print("local: \(d.layerCount) layers, \(d.memoryBytesPerLayer) B/layer, first +\(d.firstSliceExtraMemoryBytes), last +\(d.lastSliceExtraMemoryBytes), table \(d.diskTableBytes) B at layer \(d.diskTableLayer ?? -1), download \(d.totalDownloadBytes) B, \(entry.quantization.label), fast \(entry.fastKernels.level)")
        let first = Self.residentToday(entry, 0 ..< 23), last = Self.residentToday(entry, 23 ..< d.layerCount)
        print("resident today: 0..<23 \(first) B = \(Self.mib(first)) (measured 11,065 MiB); 23..<40 \(last) B = \(Self.mib(last)) (measured 8,309 MiB)")
        if d.layerCount == 40 {
            XCTAssertEqual(Double(first) / 1_048_576, 11_065, accuracy: 11_065 * 0.001)
            XCTAssertEqual(Double(last) / 1_048_576, 8_309, accuracy: 8_309 * 0.001)
            XCTAssertEqual(d.diskTableBytes, 11_520_222_192)
            XCTAssertEqual(d.diskTableLayer, 1)
            // The local copy is the text-only twin: same language model as the supported entry.
            let supported = SupportedModels.defaultModel.descriptor
            XCTAssertEqual(d.memoryBytesPerLayer, supported.memoryBytesPerLayer)
            XCTAssertEqual(d.firstSliceExtraMemoryBytes, supported.firstSliceExtraMemoryBytes)
            XCTAssertEqual(d.lastSliceExtraMemoryBytes, supported.lastSliceExtraMemoryBytes)
            XCTAssertEqual(d.diskTableBytes, supported.diskTableBytes)
        }
    }

    /// Verifies every built-in entry against the Hub (headers and JSON only), and prints the
    /// figures found, ready to paste when an entry has to be updated.
    func testSupportedModelsMatchTheHub() async throws {
        guard environment["MODELSTORE_REAL_NETWORK"] == "1" else {
            throw XCTSkip("set MODELSTORE_REAL_NETWORK=1 to check the supported models on the Hub")
        }
        let hub = HubSource()
        var failures: [String] = []
        for model in SupportedModels.all {
            let start = Date()
            let outcome = try await CheckpointInspector(source: hub).inspect(repo: model.repo, commit: nil)
            guard case .accepted(let found) = outcome else {
                failures.append("\(model.repo): \(outcome)")
                continue
            }
            let d = found.descriptor
            print("""
                \(model.repo) @\(found.commit) (\(String(format: "%.1f", Date().timeIntervalSince(start))) s): \
                bits \(d.quantizationBits) group \(found.quantization.groupSize ?? 0) overrides \(found.quantization.overrideCount), \
                memoryBytesPerLayer: \(d.memoryBytesPerLayer), firstSliceExtraMemoryBytes: \(d.firstSliceExtraMemoryBytes), \
                lastSliceExtraMemoryBytes: \(d.lastSliceExtraMemoryBytes), diskTableBytes: \(d.diskTableBytes), \
                diskTableLayer: \(d.diskTableLayer ?? -1), totalDownloadBytes: \(d.totalDownloadBytes), \
                weightBytes: \(d.totalDownloadBytes - found.sideFileBytes), vision \(found.visionTowerBytes), \
                fast \(found.fastKernels.level) \(found.fastKernels.fraction), layers min \(found.layerMemoryBytes.min()!) max \(found.layerMemoryBytes.max()!), \
                pooled \(SupportedModels.pooledMemoryBytes(SupportedModel(descriptor: d, support: model.support, isDefault: false, visionTowerBytes: found.visionTowerBytes, quantizationGroupSize: 0, weightBytes: 0, fastKernels: .none))) B, unused \(found.unusedBytes) B
                """)
            let reasons = SupportedModels.differences(model, found)
            if !reasons.isEmpty { failures.append("\(model.repo): \(reasons)") }

            // What each slice of a 23 / 17 split downloads (headers only, nothing is fetched).
            let planner = SlicePlanner(source: hub)
            for layers in [0 ..< 23, 23 ..< d.layerCount] {
                let plan = try await planner.plan(
                    SliceRequest(
                        repo: model.repo, revision: found.commit, layers: layers, totalLayers: d.layerCount,
                        destination: FileManager.default.temporaryDirectory.appendingPathComponent("unused-\(UUID().uuidString)")))
                let prefixes = Set(plan.tensors.filter { $0.layer == nil }.map { $0.name.split(separator: ".").prefix(2).joined(separator: ".") })
                print("slice \(layers): \(plan.tensors.count) tensors, \(plan.tensorBytes) tensor bytes, \(plan.downloadBytes) bytes to download, \(plan.weightsFileSize) B model.safetensors; side files \(plan.sideFiles.map { "\($0.path) \($0.size)" }); vision \(plan.keptTotals[.vision].map { "\($0.tensors) tensors \($0.bytes) B" } ?? "none"); MTP kept \(plan.keptTotals[.mtp] != nil); non-layer prefixes \(prefixes.sorted())")
                XCTAssertEqual(plan.keptTotals[.vision] != nil, layers.lowerBound == 0)
                XCTAssertNil(plan.keptTotals[.mtp])
            }
        }
        XCTAssertEqual(failures, [])
    }
}
