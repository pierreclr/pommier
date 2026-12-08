import Foundation
import PommierCore

/// A checkpoint this version supports, with the figures placement needs.
///
/// The figures were computed by `CheckpointInspector` from the repositories' headers (never
/// their weights); `SupportedModels.verify` recomputes them before any download and refuses a
/// repository that no longer matches.
public struct SupportedModel: Hashable, Sendable, Identifiable {
    public enum Support: String, Hashable, Sendable {
        /// The language model was run and measured on real devices; the fast Metal kernels cover it.
        case measured
        /// The engine loads it, but it takes the slower generic path and has not been measured.
        case loadsNotAccelerated
    }

    public var descriptor: ModelDescriptor
    public var support: Support
    public var isDefault: Bool
    /// The vision encoder, downloaded and held by the device hosting the first slice, in
    /// addition to `descriptor.firstSliceExtraMemoryBytes`. 0 for a text-only checkpoint.
    public var visionTowerBytes: UInt64
    public var quantizationGroupSize: Int
    /// Bytes of the tensors the engine uses, vision encoder included (side files excluded):
    /// what the check compares.
    public var weightBytes: UInt64
    public var fastKernels: FastKernelCoverage.Level

    public var id: String { descriptor.repo }
    public var repo: String { descriptor.repo }
}

public enum SupportedModels {
    /// The checkpoints this version runs. Adding one is one entry here: its figures come from
    /// `testSupportedModelsMatchTheHub`, which prints them.
    public static let all: [SupportedModel] = [
        // Qwen4-35B-A3B, 4-bit, with its vision encoder. 40 layers; the n-gram table (layer 1)
        // stays on disk on the device hosting that layer; the MTP head is not downloaded.
        SupportedModel(
            descriptor: ModelDescriptor(
                repo: "mlx-community/Qwen4-35B-A3B-4bit", displayName: "Qwen4-35B-A3B · 4-bit",
                quantizationBits: 4, layerCount: 40, memoryBytesPerLayer: 479_169_108,
                firstSliceExtraMemoryBytes: 286_064_640, lastSliceExtraMemoryBytes: 288_440_320,
                diskTableBytes: 11_520_222_192, diskTableLayer: 1, totalDownloadBytes: 32_178_537_059),
            support: .measured, isDefault: true, visionTowerBytes: 893_142_496, quantizationGroupSize: 64,
            weightBytes: 32_154_633_936, fastKernels: .full)
    ]

    public static var defaultModel: SupportedModel { all.first { $0.isDefault }! }

    public static func model(repo: String) -> SupportedModel? { all.first { $0.repo == repo } }

    /// Memory the whole model needs across the devices: every layer once, the embedding, the
    /// head and the vision encoder (the n-gram table stays on disk).
    public static func pooledMemoryBytes(_ model: SupportedModel) -> UInt64 {
        let d = model.descriptor
        return d.memoryBytesPerLayer * UInt64(d.layerCount) + d.firstSliceExtraMemoryBytes
            + d.lastSliceExtraMemoryBytes + model.visionTowerBytes
    }

    /// Checks, before any download, that `repo` at its current commit (or `commit`) is a
    /// supported model and still matches its entry: config, file list and the figures computed
    /// from the safetensors headers. Returns the inspection, whose `commit` the download should
    /// pin.
    public static func verify(repo: String, commit: String? = nil, source: SliceSource) async throws -> InspectedCheckpoint {
        guard let model = model(repo: repo) else {
            throw ModelStoreError.unsupportedModel(repo: repo, reasons: ["not in the list of supported models"])
        }
        let outcome = try await CheckpointInspector(source: source).inspect(repo: repo, commit: commit)
        switch outcome {
        case .rejected(let rejection):
            throw ModelStoreError.unsupportedModel(repo: repo, reasons: [rejection.reason])
        case .accepted(let inspected):
            let reasons = differences(model, inspected)
            guard reasons.isEmpty else { throw ModelStoreError.unsupportedModel(repo: repo, reasons: reasons) }
            return inspected
        }
    }

    /// What differs between a supported entry and an inspected repository.
    public static func differences(_ model: SupportedModel, _ inspected: InspectedCheckpoint) -> [String] {
        let expected = model.descriptor, found = inspected.descriptor
        var reasons: [String] = []
        func check<T: Equatable>(_ name: String, _ a: T, _ b: T) {
            if a != b { reasons.append("\(name): expected \(a), found \(b)") }
        }
        check("quantization bits", expected.quantizationBits, found.quantizationBits)
        check("quantization group size", model.quantizationGroupSize, inspected.quantization.groupSize ?? 0)
        check("mixed-precision overrides", 0, inspected.quantization.overrideCount)
        check("layer count", expected.layerCount, found.layerCount)
        check("memory per layer", expected.memoryBytesPerLayer, found.memoryBytesPerLayer)
        check("first-slice extra memory", expected.firstSliceExtraMemoryBytes, found.firstSliceExtraMemoryBytes)
        check("last-slice extra memory", expected.lastSliceExtraMemoryBytes, found.lastSliceExtraMemoryBytes)
        check("n-gram table bytes", expected.diskTableBytes, found.diskTableBytes)
        check("n-gram table layer", expected.diskTableLayer, found.diskTableLayer)
        check("weight bytes", model.weightBytes, found.totalDownloadBytes - inspected.sideFileBytes)
        check("vision encoder bytes", model.visionTowerBytes, inspected.visionTowerBytes)
        check("fast kernels", model.fastKernels, inspected.fastKernels.level)
        return reasons
    }
}
