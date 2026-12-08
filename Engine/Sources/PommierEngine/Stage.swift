// A stage: layers [first, last) of a model, loaded and run on this device.
//
// Every call must come from the SAME thread: MLX binds its execution stream to the calling thread.
import CoreImage
import Foundation
import Metal
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

public enum StageError: Error, CustomStringConvertible {
    case notLoaded
    case unsupportedModel(String)
    case badStreams(expected: Int, got: Int)
    case badPositions(expected: Int, got: Int)
    case noVision
    case unreadableImage
    case missingImageFeatures(placeholders: Int, available: Int)

    public var description: String {
        switch self {
        case .notLoaded: return "no stage loaded"
        case .unsupportedModel(let type): return "unsupported model_type \(type)"
        case .badStreams(let expected, let got):
            return "streams hold \(got) bytes, expected \(expected)"
        case .badPositions(let expected, let got):
            return "\(got) positions given, expected \(expected) (three per token)"
        case .noVision:
            return "this stage has no vision tower (first stage of a model directory holding one only)"
        case .unreadableImage: return "the image could not be decoded"
        case .missingImageFeatures(let placeholders, let available):
            return "the prompt has \(placeholders) more image placeholders than the \(available) image rows queued"
        }
    }
}

/// The special tokens a prompt with images uses, from `config.json`.
public struct VisionTokens: Sendable, Equatable {
    public var imageToken: Int32
    public var visionStart: Int32
    public var visionEnd: Int32
}

/// One image run through the vision tower: one feature row per image placeholder.
public final class EncodedImage {
    /// Placeholders the image takes in the prompt.
    public let tokenCount: Int
    /// Size of the decoded image, in pixels.
    public let sourceWidth: Int
    public let sourceHeight: Int
    /// Size it was resized to before patching, in pixels.
    public let resizedWidth: Int
    public let resizedHeight: Int
    let frame: THW
    let features: MLXArray
    /// The preprocessed patches, kept for `Stage.referenceLastLogits`.
    let pixels: MLXArray

    init(
        tokenCount: Int, source: CGSize, resized: (Int, Int), frame: THW, features: MLXArray,
        pixels: MLXArray
    ) {
        self.tokenCount = tokenCount
        sourceWidth = Int(source.width)
        sourceHeight = Int(source.height)
        resizedWidth = resized.0
        resizedHeight = resized.1
        self.frame = frame
        self.features = features
        self.pixels = pixels
    }

    /// The vision tower's features `[tokenCount, hidden]` as Float values, row by row.
    public func featureValues() -> [Float] { features.asType(.float32).asArray(Float.self) }
    public var featureWidth: Int { features.dim(1) }
}

private final class LimitBox: @unchecked Sendable { var value = 0 }

/// The model of a stage: the text model, or for a first stage whose directory holds the vision
/// tower, the multimodal model (vision tower and this stage's layers).
private enum StageModel {
    case text(Qwen4ExpModel)
    case multimodal(Qwen4MoE, VisionTokens, Qwen3VLProcessor, mergeSize: Int)

    var module: Module {
        switch self {
        case .text(let model): return model
        case .multimodal(let model, _, _, _): return model
        }
    }

    func newCache() throws -> [KVCache] {
        switch self {
        case .text(let model): return try model.newCache(parameters: nil)
        case .multimodal(let model, _, _, _): return try model.newCache(parameters: nil)
        }
    }
}

public final class Stage {
    public let first: Int
    public let last: Int
    public let layerCount: Int
    /// Width of the state passed between stages (values per token).
    public private(set) var streamWidth = 0
    public var streamDType: DType = .float16

    private let model: StageModel
    private var cache: [KVCache]
    /// Image feature rows queued for the next placeholders of the prompt, and how many were used.
    private var pendingFeatures: MLXArray?
    private var pendingOffset = 0

    /// Loads layers `[first, last)` of the model stored in `directory`. Weights of other layers
    /// are never read. A first stage also loads the vision tower when the directory holds it
    /// (tensors, `vision_config` and `preprocessor_config.json`) and `vision` is set; otherwise
    /// it is the text model, exactly as without images.
    public init(directory: URL, first: Int, last: Int, vision: Bool = true) throws {
        let configData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: configData)
        guard ["qwen4_moe", "qwen4_moe_text", "qwen4_exp"].contains(base.modelType) else {
            throw StageError.unsupportedModel(base.modelType)
        }
        self.first = first
        self.last = last
        Qwen4ExpStage.layerRange = first ..< last
        layerCount = last - first

        if first == 0, vision, let processor = Self.visionProcessor(directory: directory, config: configData) {
            let configuration = try JSONDecoder().decode(Qwen4MoEConfiguration.self, from: configData)
            let multimodal = Qwen4MoE(configuration)
            try loadWeights(
                modelDirectory: directory, model: multimodal,
                quantization: base.quantization,
                perLayerQuantization: base.perLayerQuantization,
                componentLoading: .immediate,
                embeddingStorage: .backed)
            multimodal.train(false)
            try multimodal.prepare()
            let tokens = try Self.visionTokens(configData)
            model = .multimodal(multimodal, tokens, processor.processor, mergeSize: processor.mergeSize)
        } else {
            let configuration = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: configData)
            let text = Qwen4ExpModel(configuration)
            try loadWeights(
                modelDirectory: directory, model: text,
                quantization: base.quantization,
                perLayerQuantization: base.perLayerQuantization,
                embeddingStorage: .backed)
            // MLX modules start in training mode, where the fast Metal kernels are bypassed.
            text.train(false)
            try text.prepare()
            model = .text(text)
        }
        cache = try model.newCache()

        // Wire the resident weights so the system does not move or compress them between tokens.
        // The n-gram table, read from disk, is not counted.
        let parameters = model.module.parameters().flattened()
        residentWeightBytes = parameters
            .filter { !$0.0.contains("ngram_embedding") }
            .reduce(0) { $0 + $1.1.nbytes }
        visionTowerBytes = parameters
            .filter { $0.0.hasPrefix("vision_tower.") }
            .reduce(0) { $0 + $1.1.nbytes }
        // MLX counts the on-disk n-gram table as active memory. Above its memory limit it waits for
        // each operation to finish before starting the next (measured: 85% of the time per token),
        // so the limit is lifted.
        if ProcessInfo.processInfo.environment["POMMIER_KEEP_MEMORY_LIMIT"] == nil {
            Memory.memoryLimit = 1 << 40
        }
        // Above Metal's recommended working set size, wiring is refused and MLX aborts.
        let workingSet = Int(MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? 0)
        if ProcessInfo.processInfo.environment["POMMIER_NO_WIRED"] == nil,
            residentWeightBytes < workingSet
        {
            let ticket = WiredMemoryTicket(
                size: residentWeightBytes, policy: MLX.WiredSumPolicy(), kind: .active)
            let done = DispatchSemaphore(value: 0)
            let limit = LimitBox()
            Task.detached {
                limit.value = await ticket.start()
                done.signal()
            }
            done.wait()
            wiredLimitBytes = limit.value
        }
    }

    /// Bytes of weights kept in memory (the on-disk table excluded), vision tower included.
    public private(set) var residentWeightBytes = 0
    /// Bytes of the vision tower's weights (0 without one).
    public private(set) var visionTowerBytes = 0
    /// Wired memory limit applied by MLX (0: none).
    public private(set) var wiredLimitBytes = 0

    /// The image tokens, when this stage holds the vision tower.
    public var visionTokens: VisionTokens? {
        if case .multimodal(_, let tokens, _, _) = model { return tokens }
        return nil
    }

    /// Forgets the current conversation and any queued image.
    public func reset() throws {
        cache = try model.newCache()
        pendingFeatures = nil
        pendingOffset = 0
        Memory.clearCache()
    }

    /// Middle stages: declares the width and number type of the state the previous stage sends,
    /// before `forward(ids:streams:)` is called with it.
    public func setIncomingState(width: Int, dtype: DType) {
        streamWidth = width
        streamDType = dtype
    }

    // MARK: - Images

    /// Decodes image files (PNG, JPEG, HEIC…), preprocesses each as the model's processor does
    /// (resize to a multiple of 32 pixels within the pixel budget, normalisation, patches) and
    /// runs the vision tower once over all of them, as the library does for one prompt (attention
    /// stays within each image). First stage with a vision tower only.
    public func encodeImages(_ files: [Data]) throws -> [EncodedImage] {
        guard case .multimodal(let multimodal, _, let processor, let mergeSize) = model else {
            throw StageError.noVision
        }
        guard !files.isEmpty else { return [] }
        var prepared: [(image: CIImage, pixels: MLXArray, frame: THW)] = []
        for data in files {
            // Upright as the EXIF orientation says, as transformers' `load_image` does.
            guard let image = CIImage(data: data, options: [.applyOrientationProperty: true]) else {
                throw StageError.unreadableImage
            }
            let (pixels, frame) = try processor.preprocess(images: [image], processing: nil)
            prepared.append((image, pixels, frame))
        }
        let features = try multimodal.stageImageFeatures(
            pixels: concatenated(prepared.map(\.pixels), axis: 0), frames: prepared.map(\.frame))
        eval(features)
        let counts = prepared.map { $0.frame.product / (mergeSize * mergeSize) }
        guard features.dim(0) == counts.reduce(0, +) else {
            throw StageError.missingImageFeatures(placeholders: counts.reduce(0, +), available: features.dim(0))
        }
        var start = 0
        return zip(prepared, counts).map { item, count in
            defer { start += count }
            let patch = item.pixels.dim(1) / (3 * 2)  // channels × temporal patch × patch²
            let side = Int(Double(patch).squareRoot())
            return EncodedImage(
                tokenCount: count, source: item.image.extent.size,
                resized: (item.frame.w * side, item.frame.h * side), frame: item.frame,
                features: features[start ..< (start + count)], pixels: item.pixels)
        }
    }

    /// Queues the feature rows of `images`, in prompt order: the next image placeholders the
    /// first stage reads take them, chunk after chunk. `reset()` drops them.
    public func queueImages(_ images: [EncodedImage]) {
        guard !images.isEmpty else { return }
        var rows = images.map(\.features)
        if let pendingFeatures {
            rows.insert(pendingFeatures[pendingOffset...], at: 0)
        }
        pendingFeatures = concatenated(rows, axis: 0)
        pendingOffset = 0
    }

    /// The (t, h, w) rotary positions of a whole prompt (three per token, row by row) whose image
    /// placeholders were expanded for `images`, in order; as the multimodal model computes them.
    public func positions(prompt ids: [Int32], images: [EncodedImage]) throws -> [Int32] {
        guard case .multimodal(let multimodal, _, _, _) = model else { throw StageError.noVision }
        let positions = multimodal.stagePositions(
            ids: MLXArray(ids, [1, ids.count]), imageFrames: images.map(\.frame))
        return positions.asType(.int32).asArray(Int32.self)
    }

    /// The token embeddings of `ids` `[1, L]` with the next queued image rows at the image
    /// placeholders.
    private func embeddings(_ multimodal: Qwen4MoE, ids: [Int32], tokens: MLXArray, image: Int32)
        throws -> MLXArray?
    {
        let indices = ids.indices.filter { ids[$0] == image }
        guard !indices.isEmpty else { return nil }
        let available = (pendingFeatures?.dim(0) ?? 0) - pendingOffset
        guard let pendingFeatures, available >= indices.count else {
            throw StageError.missingImageFeatures(placeholders: indices.count, available: available)
        }
        let embeddings = multimodal.stageEmbeddings(ids: tokens)
        let rows = pendingFeatures[pendingOffset ..< (pendingOffset + indices.count)]
        embeddings[0, MLXArray(indices.map { Int32($0) }), 0...] = rows.asType(embeddings.dtype)
        pendingOffset += indices.count
        return embeddings
    }

    // MARK: - Checks

    /// Check: the logits after the last row of `prompt` read in `chunks` by this stage, then the
    /// final mixer and the output head. Without `positions`, text positions. Resets the
    /// conversation before and after.
    public func lastLogits(
        prompt: [Int32], images: [EncodedImage], positions: [Int32]?, chunks: [Range<Int>]
    ) throws -> [Float] {
        guard case .multimodal(let multimodal, _, _, _) = model else { throw StageError.noVision }
        try reset()
        defer { try? reset() }
        queueImages(images)
        var last: MLXArray?
        for chunk in chunks {
            last = try run(
                ids: Array(prompt[chunk]), input: nil,
                positions: positions.map { Array($0[(3 * chunk.lowerBound) ..< (3 * chunk.upperBound)]) })
            eval(last!, cache)
        }
        guard let last else { return [] }
        return multimodal.stageLogits(streams: last).reshaped(-1).asType(.float32).asArray(Float.self)
    }

    /// Check: the same logits from the library's own multimodal prompt path
    /// (`Qwen4MoE.prepare`, which encodes the pixels itself), reading the prompt in chunks of
    /// `stepSize` up to the last token, then the last token alone. Resets the conversation
    /// before and after.
    public func referenceLastLogits(prompt: [Int32], images: [EncodedImage], stepSize: Int) throws -> [Float] {
        guard case .multimodal(let multimodal, _, _, _) = model else { throw StageError.noVision }
        try reset()
        defer { try? reset() }
        let input = LMInput(
            text: .init(tokens: MLXArray(prompt, [1, prompt.count])),
            image: images.isEmpty
                ? nil
                : .init(pixels: concatenated(images.map(\.pixels), axis: 0), frames: images.map(\.frame)))
        let result = try multimodal.prepare(
            input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: stepSize, chunking: .remainder))
        guard case .logits(let output) = result else {
            throw StageError.unsupportedModel("the reference path returned tokens instead of logits")
        }
        return output.logits.reshaped(-1).asType(.float32).asArray(Float.self)
    }

    // MARK: - Forward

    /// Runs the layers on `ids`; returns the streams `[1, L, width]`.
    private func run(ids: [Int32], input: MLXArray?, positions: [Int32]?) throws -> MLXArray {
        let tokens = MLXArray(ids, [1, ids.count])
        var rotary: MLXArray? = nil
        if let positions {
            guard positions.count == 3 * ids.count else {
                throw StageError.badPositions(expected: 3 * ids.count, got: positions.count)
            }
            rotary = MLXArray(positions, [1, ids.count, 3])
        }
        switch model {
        case .text(let text):
            return text.stageForward(ids: tokens, streams: input, positions: rotary, cache: cache)
        case .multimodal(let multimodal, let vision, _, _):
            let embeddings =
                input == nil
                ? try embeddings(multimodal, ids: ids, tokens: tokens, image: vision.imageToken) : nil
            return multimodal.stageForward(
                ids: tokens, streams: input, embeddings: embeddings, positions: rotary, cache: cache)
        }
    }

    /// Runs the stage on tokens `ids`. `streams` is the state returned by the previous stage
    /// (raw bytes, `ids.count` rows); `nil` for the first stage. `positions`: the tokens'
    /// (t, h, w) rotary positions, three per token, when the prompt holds an image.
    public func forward(ids: [Int32], streams: Data?, positions: [Int32]? = nil) throws -> Data {
        var input: MLXArray? = nil
        if let streams {
            let expected = ids.count * streamWidth * streamDType.size
            guard streamWidth > 0, streams.count == expected else {
                throw StageError.badStreams(expected: expected, got: streams.count)
            }
            input = MLXArray(streams, [1, ids.count, streamWidth], dtype: streamDType)
        }
        let output = try run(ids: ids, input: input, positions: positions)
        eval(output, cache)
        streamWidth = output.dim(2)
        streamDType = output.dtype
        return output.asData(access: .copy).data
    }

    /// Last stage: runs the layers, then returns the `count` most likely tokens.
    public func forwardToTokens(
        ids: [Int32], streams: Data, width: Int, dtype: DType, positions: [Int32]? = nil,
        count: Int = 1
    ) throws -> [Int32] {
        streamWidth = width
        streamDType = dtype
        let expected = ids.count * width * dtype.size
        guard streams.count == expected else {
            throw StageError.badStreams(expected: expected, got: streams.count)
        }
        let input = MLXArray(streams, [1, ids.count, width], dtype: dtype)
        let output = try run(ids: ids, input: input, positions: positions)
        let logits: MLXArray
        switch model {
        case .text(let text): logits = text.stageLogits(streams: output).reshaped(-1)
        case .multimodal(let multimodal, _, _, _):
            logits = multimodal.stageLogits(streams: output).reshaped(-1)
        }
        let top = argSort(-logits)[0 ..< count].asType(.int32)
        eval(top, cache)
        return top.asArray(Int32.self)
    }

    /// Last stage: runs the layers, then returns the `count` most likely tokens with their
    /// scores (logits), best first, for the origin to draw one.
    public func forwardToCandidates(
        ids: [Int32], streams: Data, width: Int, dtype: DType, positions: [Int32]? = nil,
        count: Int
    ) throws -> (ids: [Int32], logits: [Float]) {
        streamWidth = width
        streamDType = dtype
        let expected = ids.count * width * dtype.size
        guard streams.count == expected else {
            throw StageError.badStreams(expected: expected, got: streams.count)
        }
        let input = MLXArray(streams, [1, ids.count, width], dtype: dtype)
        let output = try run(ids: ids, input: input, positions: positions)
        let logits: MLXArray
        switch model {
        case .text(let text): logits = text.stageLogits(streams: output).reshaped(-1)
        case .multimodal(let multimodal, _, _, _):
            logits = multimodal.stageLogits(streams: output).reshaped(-1)
        }
        let scores = logits.asType(.float32)
        let order = argSort(-scores)[0 ..< min(count, scores.dim(0))]
        let best = scores[order]
        let top = order.asType(.int32)
        eval(top, best, cache)
        return (top.asArray(Int32.self), best.asArray(Float.self))
    }

    /// Code of the state's number type, as it travels on the wire.
    public static func code(of dtype: DType) -> UInt8 {
        switch dtype {
        case .float16: return 0
        case .bfloat16: return 1
        default: return 2
        }
    }

    public static func dtype(code: UInt8) -> DType {
        switch code {
        case 0: return .float16
        case 1: return .bfloat16
        default: return .float32
        }
    }

    public static var activeMemoryBytes: Int { Memory.activeMemory }
    public static var peakMemoryBytes: Int { Memory.peakMemory }
    /// Starts measuring the peak again from the current use.
    public static func resetPeakMemory() { Memory.peakMemory = 0 }

    // MARK: - Vision files

    /// The image processor of `directory`, or `nil` when the directory lacks the vision tower's
    /// tensors, its `vision_config` or `preprocessor_config.json`.
    private static func visionProcessor(directory: URL, config: Data) -> (processor: Qwen3VLProcessor, mergeSize: Int)? {
        guard let root = try? JSONSerialization.jsonObject(with: config) as? [String: Any],
            root["vision_config"] is [String: Any],
            let data = try? Data(contentsOf: directory.appendingPathComponent("preprocessor_config.json")),
            let configuration = try? JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: data),
            hasVisionTower(directory)
        else { return nil }
        return (Qwen3VLProcessor(configuration, tokenizer: NoTokenizer()), configuration.mergeSize)
    }

    private static func visionTokens(_ config: Data) throws -> VisionTokens {
        let root = (try JSONSerialization.jsonObject(with: config) as? [String: Any]) ?? [:]
        func id(_ key: String, _ fallback: Int32) -> Int32 { (root[key] as? NSNumber)?.int32Value ?? fallback }
        // The defaults are the library's, for configurations that omit them.
        return VisionTokens(
            imageToken: id("image_token_id", 248_056), visionStart: id("vision_start_token_id", 248_053),
            visionEnd: id("vision_end_token_id", 248_054))
    }

    static let visionPrefixes = ["vision_tower.", "model.vision_tower.", "visual.", "model.visual."]

    /// Whether the checkpoint in `directory` holds vision tower tensors: from the shard index
    /// when there is one, else from the headers of the top-level safetensors files.
    static func hasVisionTower(_ directory: URL) -> Bool {
        func isVision(_ name: String) -> Bool { visionPrefixes.contains { name.hasPrefix($0) } }
        let index = directory.appendingPathComponent("model.safetensors.index.json")
        if let data = try? Data(contentsOf: index) {
            let map = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["weight_map"]
            return (map as? [String: Any])?.keys.contains(where: isVision) ?? false
        }
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "safetensors" }.contains { url in
            guard let handle = try? FileHandle(forReadingFrom: url) else { return false }
            defer { try? handle.close() }
            guard let prefix = try? handle.read(upToCount: 8), prefix.count == 8 else { return false }
            let length = prefix.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
            guard length < 100_000_000, let header = try? handle.read(upToCount: Int(length)),
                let object = try? JSONSerialization.jsonObject(with: header) as? [String: Any]
            else { return false }
            return object.keys.contains(where: isVision)
        }
    }
}

/// The image processor takes a tokenizer for chat prompts; image preprocessing never uses it.
private struct NoTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        throw MLXLMCommon.TokenizerError.missingChatTemplate
    }
}

/// MLX's buffer cache, for code that does not import MLX.
public enum EngineMemory {
    /// Returns the buffers MLX keeps for reuse to the system (after a stage is unloaded).
    public static func releaseCachedBuffers() {
        Memory.clearCache()
    }
}
