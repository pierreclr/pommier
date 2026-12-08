import Foundation
import PommierCore

/// How much of the work the engine's fast Metal kernels cover for a checkpoint.
public struct FastKernelCoverage: Codable, Hashable, Sendable {
    /// Share of the bytes of the kernel-covered modules (MoE experts, shared expert,
    /// hyper-connection mixers, n-gram tables) whose quantization lets the fast kernels run.
    public var fraction: Double

    public enum Level: String, Codable, Sendable { case full, partial, none }

    public var level: Level {
        fraction >= 0.999 ? .full : (fraction <= 0.001 ? .none : .partial)
    }
}

/// A repository the engine can load, with the figures placement needs.
public struct InspectedCheckpoint: Codable, Hashable, Sendable, Identifiable {
    public var descriptor: ModelDescriptor
    public var familyID: String
    public var modelType: String
    /// The commit every figure was read from.
    public var commit: String
    /// The quantization and modality, e.g. "4-bit · text".
    public var variantLabel: String
    public var quantization: QuantizationInfo
    public var fastKernels: FastKernelCoverage
    /// No vision encoder in the repository.
    public var isTextOnly: Bool
    /// Memory of each layer once loaded (the on-disk n-gram table excluded).
    public var layerMemoryBytes: [UInt64]
    public var inputEmbeddingBytes: UInt64
    public var outputHeadBytes: UInt64
    /// The final norm or hyper-connection mixer, read by the last slice.
    public var finalMixerBytes: UInt64
    /// The vision encoder: downloaded and loaded by the first slice only (counted neither in
    /// the layers nor in the first-slice extra, so that placement adds it explicitly).
    public var visionTowerBytes: UInt64
    /// Bytes in the repository the engine never uses (MTP head): never downloaded.
    public var unusedBytes: UInt64
    /// Bytes of `config.json` and the tokenizer files.
    public var sideFileBytes: UInt64
    /// Whether memory figures are exact (false when weights are expanded at load, as FP8 is).
    public var memoryIsExact: Bool
    public var notes: [String]

    public var id: String { descriptor.repo }
}

/// A repository the engine cannot load, with the reason.
public struct RejectedRepository: Codable, Hashable, Sendable {
    public var repo: String
    public var commit: String?
    public var reason: String
}

/// Reads `config.json` and the safetensors headers of a repository (never tensor data) and
/// decides whether the engine can load it.
public struct CheckpointInspector: Sendable {
    public enum Outcome: Sendable {
        case accepted(InspectedCheckpoint)
        case rejected(RejectedRepository)
    }

    /// Bumped whenever the rules change, so that cached results are recomputed.
    public static let version = 2

    public var source: SliceSource
    public var families: [ModelFamily]
    /// The side files counted in the download size.
    public var sideFiles: SideFiles
    public var maximumConcurrentHeaders: Int

    public init(
        source: SliceSource, families: [ModelFamily] = ModelFamily.supported,
        sideFiles: SideFiles = .configTokenizerAndProcessors, maximumConcurrentHeaders: Int = 4
    ) {
        self.source = source
        self.families = families
        self.sideFiles = sideFiles
        self.maximumConcurrentHeaders = maximumConcurrentHeaders
    }

    /// Inspects `repo` at `commit` (resolved from `main` when `nil`). Network failures are
    /// thrown; anything wrong with the repository itself is a rejection.
    public func inspect(repo: String, commit commitID: String?) async throws -> Outcome {
        let commit: String
        if let given = commitID {
            commit = given
        } else {
            commit = try await source.resolveRevision(repo: repo, revision: "main")
        }
        func reject(_ reason: String) -> Outcome { .rejected(RejectedRepository(repo: repo, commit: commit, reason: reason)) }
        do {
            let files = try await source.listFiles(repo: repo, commit: commit)
            let sizes = Dictionary(files.map { ($0.path, $0.size) }, uniquingKeysWith: { first, _ in first })
            guard sizes["config.json"] != nil else { return reject("no config.json") }
            let configData = try await source.readWhole(repo: repo, commit: commit, path: "config.json")
            guard let config = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any] else {
                return reject("config.json is not a JSON object")
            }
            let modelType = config["model_type"] as? String ?? "(none)"
            guard let family = families.first(where: { $0.modelTypes.contains(modelType) }) else {
                return reject("model_type \(modelType) is not supported by the engine")
            }
            let text = ModelFamily.textConfiguration(config)
            let missing = family.requiredTextKeys.filter { text[$0] == nil || text[$0] is NSNull }
            guard missing.isEmpty else { return reject("config.json lacks \(missing.joined(separator: ", "))") }
            let problems = family.validate(text)
            guard problems.isEmpty else { return reject(problems.joined(separator: "; ")) }
            guard let layerCount = family.layerCount(config), layerCount > 0 else {
                return reject("no layer count")
            }

            let shards = files.map(\.path).filter { $0.hasSuffix(".safetensors") && !$0.contains("/") }.sorted()
            guard !shards.isEmpty else { return reject("no safetensors weights") }
            let headers = try await readHeaders(repo: repo, commit: commit, shards: shards, sizes: sizes)

            return measure(
                repo: repo, commit: commit, family: family, config: config,
                layerCount: layerCount, modelType: modelType, headers: headers, sizes: sizes)
        } catch let error as ModelStoreError {
            switch error {
            case .offline, .rateLimited: throw error
            case .httpStatus(let status, _) where status >= 500: throw error
            default: return reject(error.localizedDescription)
            }
        }
    }

    private func readHeaders(repo: String, commit: String, shards: [String], sizes: [String: Int64]) async throws
        -> [(String, SafetensorsHeader)]
    {
        try await withThrowingTaskGroup(of: (Int, SafetensorsHeader).self) { group in
            var results = [SafetensorsHeader?](repeating: nil, count: shards.count)
            var next = 0
            func start() {
                guard next < shards.count else { return }
                let index = next
                next += 1
                group.addTask {
                    (index, try await source.readSafetensorsHeader(
                        repo: repo, commit: commit, path: shards[index], size: sizes[shards[index]]!))
                }
            }
            for _ in 0 ..< max(1, maximumConcurrentHeaders) { start() }
            while let (index, header) = try await group.next() {
                results[index] = header
                start()
            }
            return zip(shards, results.map { $0! }).map { ($0, $1) }
        }
    }

    /// Engine-side constants of the n-gram hash: checked against the config, then dropped.
    static let droppedSuffixes = [
        "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_vocab_sizes",
        "ple_embedding.ngram_heads_offsets",
    ]

    func measure(
        repo: String, commit: String, family: ModelFamily, config: [String: Any],
        layerCount: Int, modelType: String, headers: [(String, SafetensorsHeader)], sizes: [String: Int64]
    ) -> Outcome {
        func reject(_ reason: String) -> Outcome { .rejected(RejectedRepository(repo: repo, commit: commit, reason: reason)) }
        var layerMemory = [UInt64](repeating: 0, count: layerCount)
        var layerSeen = [Bool](repeating: false, count: layerCount)
        var tableBytes: UInt64 = 0
        var tableLayers = Set<Int>()
        var embedding: UInt64 = 0, head: UInt64 = 0, mixer: UInt64 = 0, other: UInt64 = 0, unused: UInt64 = 0
        var tensorBytes: UInt64 = 0
        var dtypes = Set<String>()
        var notes: [String] = []
        var outOfRange = 0
        var kernelBytes: UInt64 = 0, fastBytes: UInt64 = 0
        var vision: UInt64 = 0
        var seen = Set<String>()
        // Quantized modules carry `scales`; only they can run the quantized kernels.
        let quantizedModules = Set(headers.flatMap { $0.1.tensors.map(\.name) }.filter { $0.hasSuffix(".scales") }
            .map { String($0.dropLast(".scales".count)) })

        for (_, header) in headers {
            for tensor in header.tensors {
                guard seen.insert(tensor.name).inserted else { return reject("tensor \(tensor.name) is in two shards") }
                let bytes = UInt64(tensor.dataRange.upperBound - tensor.dataRange.lowerBound)
                let dtype = tensor.entry.first { $0.key == "dtype" }?.value.stringValue ?? "?"
                let classification = TensorSelector.classify(tensor.name)
                if classification.category == .mtp {
                    unused += bytes
                    continue
                }
                if classification.category == .vision {
                    vision += bytes
                    tensorBytes += bytes
                    continue
                }
                tensorBytes += bytes
                dtypes.insert(dtype)
                // What the tensor costs in memory once loaded.
                var memory = bytes
                if tensor.name.hasSuffix("_scale_inv") || Self.droppedSuffixes.contains(where: { tensor.name.hasSuffix($0) }) {
                    memory = 0
                } else if dtype.hasPrefix("F8") {
                    memory = bytes * 2  // expanded to bf16 at load
                }
                let canonical = TensorSelector.canonicalName(tensor.name) ?? tensor.name
                let module = String(tensor.name.split(separator: ".").dropLast().joined(separator: "."))
                if quantizedModules.contains(module), family.fastKernelModules.contains(where: { canonical.contains($0) }) {
                    kernelBytes += bytes
                    if family.runsFastKernels(family.moduleQuantization(module, config: config)) { fastBytes += bytes }
                }
                switch classification.category {
                case .ngramTable:
                    tableBytes += bytes
                    if let layer = classification.layer { tableLayers.insert(layer) }
                case .layer:
                    guard let layer = classification.layer, layer < layerCount else {
                        outOfRange += 1
                        continue
                    }
                    layerMemory[layer] += memory
                    layerSeen[layer] = true
                case .inputEmbedding: embedding += memory
                case .outputHead: head += memory
                case .finalNorm: mixer += memory
                case .other: other += memory
                case .vision, .mtp: break
                }
            }
        }

        // Completeness: what the engine needs to build every layer.
        let missingLayers = layerSeen.indices.filter { !layerSeen[$0] }
        guard missingLayers.isEmpty else {
            return reject("no weights for layers \(missingLayers.prefix(5).map(String.init).joined(separator: ", "))")
        }
        guard embedding > 0 else { return reject("no input embedding (model.embed_tokens)") }
        let text = ModelFamily.textConfiguration(config)
        let tied = (text["tie_word_embeddings"] as? Bool) ?? (config["tie_word_embeddings"] as? Bool) ?? false
        guard head > 0 || tied else { return reject("no output head (lm_head) and embeddings are not tied") }
        let pleLayers = Set((text["ple_layer_ids"] as? [Int] ?? []).map { $0 - 1 })
        if family.diskTableMarker != nil, !pleLayers.isEmpty {
            guard pleLayers.isSubset(of: tableLayers) else {
                return reject("no n-gram table for PLE layers \(pleLayers.subtracting(tableLayers).sorted())")
            }
        }
        if outOfRange > 0 { notes.append("\(outOfRange) tensors belong to layers past num_hidden_layers; the engine ignores them") }
        if other > 0 { notes.append("\(other) bytes of unclassified tensors, counted on the first slice") }
        if unused > 0 { notes.append("\(unused) bytes of MTP weights the engine does not use are not downloaded") }

        let quantization = family.quantization(config, tensorDTypes: dtypes)
        let fast = FastKernelCoverage(fraction: kernelBytes == 0 ? 0 : Double(fastBytes) / Double(kernelBytes))
        if fast.level != .full {
            notes.append("the fast Metal kernels cover \(Int((fast.fraction * 100).rounded()))% of the MoE, mixer and n-gram weights; the rest takes the slower generic path")
        }
        if quantization.isFP8 { notes.append("FP8 weights are expanded to bf16 when loaded: memory is twice the download") }

        let totalLayerMemory = layerMemory.reduce(0, +)
        let perLayer = (totalLayerMemory + UInt64(layerCount) - 1) / UInt64(layerCount)
        let sideBytes = (sideFiles.required + sideFiles.optional).reduce(UInt64(0)) { $0 + UInt64(max(0, sizes[$1] ?? 0)) }
        let variant = quantization.label + (vision > 0 ? "" : " · text")
        let descriptor = ModelDescriptor(
            repo: repo, displayName: "\(repo.split(separator: "/").last.map(String.init) ?? repo) · \(variant)", quantizationBits: quantization.bits,
            layerCount: layerCount, memoryBytesPerLayer: perLayer,
            firstSliceExtraMemoryBytes: embedding + other,
            lastSliceExtraMemoryBytes: head + mixer + (tied && head == 0 ? embedding : 0),
            diskTableBytes: tableBytes, diskTableLayer: tableLayers.min(),
            totalDownloadBytes: tensorBytes + sideBytes)
        return .accepted(
            InspectedCheckpoint(
                descriptor: descriptor, familyID: family.id, modelType: modelType, commit: commit,
                variantLabel: variant, quantization: quantization,
                fastKernels: fast, isTextOnly: vision == 0, layerMemoryBytes: layerMemory,
                inputEmbeddingBytes: embedding, outputHeadBytes: head, finalMixerBytes: mixer,
                visionTowerBytes: vision, unusedBytes: unused, sideFileBytes: sideBytes, memoryIsExact: !quantization.isFP8,
                notes: notes))
    }
}
