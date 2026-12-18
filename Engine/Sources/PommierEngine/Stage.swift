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
    case noVisionFiles(String)
    case noImageRows(String)
    case unreadableImage
    case missingImageFeatures(placeholders: Int, available: Int)
    case cannotRewind
    case noSuchSlot(Int)
    case cannotFork(String)

    public var description: String {
        switch self {
        case .notLoaded: return "no stage loaded"
        case .cannotRewind: return "this stage cannot take back the last row"
        case .noSuchSlot(let slot): return "no conversation slot \(slot) (a stage keeps \(Stage.slotCount))"
        case .cannotFork(let reason): return "this conversation cannot be copied: \(reason)"
        case .unsupportedModel(let type): return "unsupported model_type \(type)"
        case .badStreams(let expected, let got):
            return "streams hold \(got) bytes, expected \(expected)"
        case .badPositions(let expected, let got):
            return "\(got) positions given, expected \(expected) (three per token)"
        case .noVision:
            return "this stage has no vision tower (first stage of a model directory holding one only)"
        case .noVisionFiles(let directory):
            return "this device was asked to encode the images, but its model directory lacks the vision tower "
                + "(vision_config in config.json, the vision tensors and preprocessor_config.json): \(directory)"
        case .noImageRows(let reason): return "the image rows received cannot be used: \(reason)"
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
    /// The preprocessed patches, kept for `Stage.referenceLastLogits`; none for an image another
    /// device encoded.
    let pixels: MLXArray?

    init(
        tokenCount: Int, source: CGSize, resized: (Int, Int), frame: THW, features: MLXArray,
        pixels: MLXArray?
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

    // An image encoded on one device and placed in the prompt on another: the rows travel as the
    // tower produced them, byte for byte, with their number type (the codes of `Stage.code(of:)`).

    /// The patch grid (t, h, w) the image was cut into, which the prompt's positions follow.
    public var grid: (t: Int, h: Int, w: Int) { (frame.t, frame.h, frame.w) }
    /// The features' number type, or `nil` when it is none of the three that travel.
    public var featureDTypeCode: UInt8? {
        switch features.dtype {
        case .float16, .bfloat16, .float32: return Stage.code(of: features.dtype)
        default: return nil
        }
    }
    /// The features' bytes, `tokenCount × featureWidth` values row by row, unchanged.
    public func featureBytes() -> Data {
        eval(features)
        return features.asData(access: .copy).data
    }

    /// An image another device's vision tower encoded, from what `grid`, `featureDTypeCode`,
    /// `featureWidth` and `featureBytes()` gave there. Call on the stage's thread.
    public convenience init(
        sourceWidth: Int, sourceHeight: Int, resizedWidth: Int, resizedHeight: Int, grid: (t: Int, h: Int, w: Int),
        featureWidth: Int, featureDTypeCode: UInt8, featureBytes: Data
    ) throws {
        guard featureDTypeCode <= 2 else { throw StageError.noImageRows("unknown number type \(featureDTypeCode)") }
        let dtype = Stage.dtype(code: featureDTypeCode)
        let rowBytes = featureWidth * dtype.size
        guard featureWidth > 0, !featureBytes.isEmpty, featureBytes.count % rowBytes == 0 else {
            throw StageError.noImageRows("\(featureBytes.count) bytes for rows of \(featureWidth) values")
        }
        guard grid.t > 0, grid.h > 0, grid.w > 0 else { throw StageError.noImageRows("empty patch grid") }
        let rows = featureBytes.count / rowBytes
        self.init(
            tokenCount: rows, source: CGSize(width: sourceWidth, height: sourceHeight),
            resized: (resizedWidth, resizedHeight), frame: THW(grid.t, grid.h, grid.w),
            features: MLXArray(featureBytes, [rows, featureWidth], dtype: dtype), pixels: nil)
    }
}

/// Which stage holds the model's vision tower.
public enum VisionLoading: Sendable {
    /// A first stage loads the tower when its directory holds it; the other stages never do.
    case automatic
    /// This stage holds the tower, whatever its layers: loading fails when the directory lacks it.
    case host
    /// Another device holds the tower. A first stage whose `config.json` has a `vision_config`
    /// still places the image rows it is given (`EncodedImage.init(sourceWidth:…)`) and computes
    /// the prompt's positions, without the tower's weights.
    case elsewhere
}

/// What encodes images on this stage: the processor and the tower's forward.
private struct ImageEncoder {
    let processor: Qwen3VLProcessor
    let mergeSize: Int
    let features: (MLXArray, [THW]) throws -> MLXArray
}

private final class LimitBox: @unchecked Sendable { var value = 0 }

/// The model of a stage: the text model, or for a first stage whose directory holds the vision
/// tower, the multimodal model (vision tower and this stage's layers). With the tower on another
/// device, a first stage is the multimodal model without the tower (no processor then).
private enum StageModel {
    case text(Qwen4ExpModel)
    case multimodal(Qwen4MoE, VisionTokens, Qwen3VLProcessor?, mergeSize: Int)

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

    deinit { Self.liveStages.add(-1) }

    private let model: StageModel
    /// The vision tower of this stage, when it holds one: the multimodal model's own, or on a
    /// stage that does not start the model, a tower loaded beside the layers.
    private let imageEncoder: ImageEncoder?
    private var cache: [KVCache]
    /// Image feature rows queued for the next placeholders of the prompt, and how many were used.
    private var pendingFeatures: MLXArray?
    private var pendingOffset = 0

    /// Loads layers `[first, last)` of the model stored in `directory`. Weights of other layers
    /// are never read. A first stage also loads the vision tower when the directory holds it
    /// (tensors, `vision_config` and `preprocessor_config.json`); otherwise it is the text model,
    /// exactly as without images. `vision` moves the tower to another stage (see `VisionLoading`):
    /// a stage that hosts it without the first layers keeps its text model untouched and loads the
    /// tower beside it, from the same directory.
    public init(directory: URL, first: Int, last: Int, vision: VisionLoading = .automatic) throws {
        let configData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: configData)
        guard ["qwen4_moe", "qwen4_moe_text", "qwen4_exp"].contains(base.modelType) else {
            throw StageError.unsupportedModel(base.modelType)
        }
        self.first = first
        self.last = last
        Qwen4ExpStage.layerRange = first ..< last
        NESegment.installIfAsked(layers: first ..< last)
        layerCount = last - first

        let processor = vision == .elsewhere ? nil : Self.visionProcessor(directory: directory, config: configData)
        if vision == .host, processor == nil { throw StageError.noVisionFiles(directory.path) }
        var standaloneTowerBytes = 0
        if first == 0, let processor {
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
            imageEncoder = ImageEncoder(processor: processor.processor, mergeSize: processor.mergeSize) {
                try multimodal.stageImageFeatures(pixels: $0, frames: $1)
            }
        } else if first == 0, vision == .elsewhere,
            let configuration = try? JSONDecoder().decode(Qwen4MoEConfiguration.self, from: configData)
        {
            // The multimodal model without its tower: the tower's tensors are not read.
            let multimodal = Qwen4MoE(configuration)
            try loadWeights(
                modelDirectory: directory, model: multimodal,
                quantization: base.quantization,
                perLayerQuantization: base.perLayerQuantization,
                excludedComponents: [.vision],
                componentLoading: .immediate,
                embeddingStorage: .backed)
            multimodal.train(false)
            try multimodal.prepare()
            model = .multimodal(
                multimodal, try Self.visionTokens(configData), nil, mergeSize: Self.mergeSize(configData))
            imageEncoder = nil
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
            if vision == .host, let processor {
                // The tower alone, beside this stage's layers: nothing else of the checkpoint is read.
                let configuration = try JSONDecoder().decode(Qwen4MoEConfiguration.self, from: configData)
                let tower = Qwen4MoEVisionTower(configuration, excluding: Self.namespacesOutsideTheTower(directory))
                try loadWeights(
                    modelDirectory: directory, model: tower,
                    quantization: base.quantization,
                    perLayerQuantization: base.perLayerQuantization)
                tower.train(false)
                standaloneTowerBytes = tower.parameters().flattened().reduce(0) { $0 + $1.1.nbytes }
                imageEncoder = ImageEncoder(processor: processor.processor, mergeSize: processor.mergeSize) {
                    tower.features(pixels: $0, frames: $1)
                }
            } else {
                imageEncoder = nil
            }
        }
        cache = try model.newCache()
        try loadMTP()
        Self.liveStages.add(1)

        // Wire the resident weights so the system does not move or compress them between tokens.
        // The n-gram table, read from disk, is not counted.
        let parameters = model.module.parameters().flattened()
        residentWeightBytes = parameters
            .filter { !$0.0.contains("ngram_embedding") }
            .reduce(0) { $0 + $1.1.nbytes }
        visionTowerBytes = parameters
            .filter { $0.0.hasPrefix("vision_tower.") }
            .reduce(0) { $0 + $1.1.nbytes }
        // A tower loaded beside the layers counts like the multimodal model's own.
        residentWeightBytes += standaloneTowerBytes
        visionTowerBytes += standaloneTowerBytes
        // MLX counts the on-disk n-gram table as active memory. Above its memory limit it waits for
        // each operation to finish before starting the next (measured: 85% of the time per token),
        // so the limit is lifted.
        if ProcessInfo.processInfo.environment["POMMIER_KEEP_MEMORY_LIMIT"] == nil {
            Memory.memoryLimit = 1 << 40
        }
        // Above Metal's recommended working set size, wiring is refused and MLX aborts.
        let workingSet = Int(MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? 0)
        workingSetBytes = workingSet
        // A slice larger than the working set (17 layers on a 12 GB iPad) is wired up to 95 % of it
        // rather than not at all: left unwired, the system compressed it between tokens and the
        // layers ran three to four times slower with a healthy chip.
        let wiredSize = min(residentWeightBytes, Int(Double(workingSet) * 0.95))
        if ProcessInfo.processInfo.environment["POMMIER_NO_WIRED"] == nil, wiredSize > 0 {
            let ticket = WiredMemoryTicket(
                size: wiredSize, policy: MLX.WiredSumPolicy(), kind: .active)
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
    /// Metal's recommended working set size on this device.
    public private(set) var workingSetBytes = 0

    /// The image tokens, when this stage places image rows in a prompt: a first stage with the
    /// vision tower, or one given the rows another device encoded (`VisionLoading.elsewhere`).
    public var visionTokens: VisionTokens? {
        if case .multimodal(_, let tokens, _, _) = model { return tokens }
        return nil
    }

    /// Whether this stage holds the vision tower, and so can `encodeImages`.
    public var hostsVisionTower: Bool { imageEncoder != nil }

    // MARK: - Conversation slots

    /// Conversations a stage keeps side by side, so that two can be in flight around the ring at
    /// once and that an idle one finds its context at its next turn. Each has its own caches (the
    /// recurrent state of the linear attention layers, the keys and values of the full attention
    /// layers, the n-gram history); the weights are shared. A kept conversation costs about 8 MB
    /// per thousand tokens. The wire format carries the slot in one byte.
    public static let slotCount = 16

    /// Everything that belongs to one conversation.
    private struct Conversation {
        var cache: [KVCache]
        var pendingFeatures: MLXArray?
        var pendingOffset: Int
        var drafterState: MTPDrafterState?
        var previousRows: MLXArray?
        var previousIds: [Int32]
        var chained: Int
        var fedTokens: [Int32]
        var lastPass: Pass?
        var rewoundTo: Int?
        var sharing: Sharing
    }

    /// What a conversation keeps so that another one can start as a copy of its first tokens.
    private struct Sharing {
        /// Rows read since the conversation started.
        var tokens = 0
        /// It took image features or image positions: such a conversation is never copied.
        var images = false
        /// The points a copy can start from, in the order they were marked.
        var marks: [Mark] = []
    }

    /// The caches that cannot be cut back (the recurrent state of the linear attention layers, a
    /// PLE layer's n-gram context with it), as they were after `tokens` rows; by layer of the stage.
    /// Never changed once made, so conversations copied from one another share them.
    private struct Mark {
        let tokens: Int
        let recurrent: [Int: KVCache]
    }

    /// The conversations set aside, by slot; the current slot's lives in the stage's own fields.
    private var parked: [Int: Conversation] = [:]
    public private(set) var slot = 0

    /// Makes `slot` the conversation that `forward` and `reset` work on. A slot never used starts
    /// as a fresh conversation.
    public func select(slot target: Int) throws {
        guard target != slot else { return }
        guard (0 ..< Self.slotCount).contains(target) else { throw StageError.noSuchSlot(target) }
        let incoming = try parked.removeValue(forKey: target)
            ?? Conversation(
                cache: model.newCache(), pendingFeatures: nil, pendingOffset: 0,
                drafterState: drafter?.makeState(parameters: nil), previousRows: nil, previousIds: [],
                chained: 0, fedTokens: [], lastPass: nil, rewoundTo: nil, sharing: Sharing())
        parked[slot] = Conversation(
            cache: cache, pendingFeatures: pendingFeatures, pendingOffset: pendingOffset,
            drafterState: drafterState, previousRows: previousRows, previousIds: previousIds,
            chained: chained, fedTokens: fedTokens, lastPass: lastPass, rewoundTo: rewoundTo, sharing: sharing)
        cache = incoming.cache
        pendingFeatures = incoming.pendingFeatures
        pendingOffset = incoming.pendingOffset
        drafterState = incoming.drafterState
        previousRows = incoming.previousRows
        previousIds = incoming.previousIds
        chained = incoming.chained
        fedTokens = incoming.fedTokens
        lastPass = incoming.lastPass
        rewoundTo = incoming.rewoundTo
        sharing = incoming.sharing
        slot = target
    }

    /// Forgets the current slot's conversation and any image queued for it.
    public func reset() throws {
        cache = try model.newCache()
        pendingFeatures = nil
        pendingOffset = 0
        drafterState = drafter?.makeState(parameters: nil)
        previousRows = nil
        previousIds = []
        chained = 0
        fedTokens = []
        lastPass = nil
        rewoundTo = nil
        sharing = Sharing()
        Memory.clearCache()
    }

    // MARK: - Copies of a conversation's first tokens

    /// Marks a conversation keeps at most. One costs the recurrent state of every linear attention
    /// layer of the stage (about 2 MB a layer for Qwen4-35B-A3B), whatever the number of tokens.
    public static let markLimit = 8

    private var sharing = Sharing()

    /// Rows the current slot's conversation has read.
    public var tokenCount: Int { sharing.tokens }

    /// Remembers the current slot's conversation as it is now, as a point `fork` can start a copy
    /// from. The keys and values of the attention layers can be cut back to any length, but the
    /// recurrent state of a linear attention layer only exists for the rows read so far: a copy of
    /// fewer rows needs the state kept here. Text conversations only.
    public func mark() throws {
        guard !sharing.images else { throw StageError.cannotFork("it holds an image") }
        guard sharing.tokens > 0 else { throw StageError.cannotFork("it holds nothing") }
        if sharing.marks.contains(where: { $0.tokens == sharing.tokens }) { return }
        guard sharing.marks.count < Self.markLimit else {
            throw StageError.cannotFork("it already keeps \(Self.markLimit) marks")
        }
        var recurrent: [Int: KVCache] = [:]
        for (index, entry) in cache.enumerated() where !entry.isTrimmable { recurrent[index] = entry.copy() }
        // Evaluated now: a lazy copy would keep the graph of the pass that made the state.
        eval(recurrent.values.flatMap { $0.innerState() })
        sharing.marks.append(Mark(tokens: sharing.tokens, recurrent: recurrent))
    }

    /// Makes slot `target` a copy of the first `tokens` rows of slot `source`'s conversation, as if
    /// it had read them itself. `source` is only read: it may be the current slot or a parked one,
    /// and goes on as before. `tokens` must be all the rows `source` has read, or a count at which
    /// it was marked (`mark()`). Text conversations only.
    ///
    /// `target` may be `source`: the slot then goes back to its first `tokens` rows (the copy is
    /// made as for another slot, then takes the place of what it was made from).
    ///
    /// What the copy takes, cache by cache and field by field:
    /// - attention layers (keys, values, indexer keys): a deep copy (`KVCache.copy()` makes new
    ///   arrays, so nothing the copy appends or trims reaches the source), cut back to `tokens`;
    /// - linear attention layers (convolution and recurrent state, a PLE layer's convolution state
    ///   and n-gram context): a copy of the mark's, or of the live ones when `tokens` is all of it;
    /// - the recurrent caches' one-row rewind point is not copied: as after a prompt read, there is
    ///   no two-row pass to take back;
    /// - queued image features: none, the source is a text conversation and whatever waited in
    ///   `target` goes with its old conversation, as `reset()` does;
    /// - the draft head's state and the rows it waits for: a stage that drafts refuses the copy,
    ///   because the head's history cannot be cut back to `tokens` rows;
    /// - the marks up to `tokens`: shared with the source, so the copy can be copied in turn.
    public func fork(from source: Int, to target: Int, keeping tokens: Int) throws {
        for slot in [source, target] where !(0 ..< Self.slotCount).contains(slot) { throw StageError.noSuchSlot(slot) }
        let held: (cache: [KVCache], sharing: Sharing)
        if source == slot {
            held = (cache, sharing)
        } else if let conversation = parked[source] {
            held = (conversation.cache, conversation.sharing)
        } else {
            throw StageError.cannotFork("slot \(source) holds nothing")
        }
        guard !held.sharing.images else { throw StageError.cannotFork("slot \(source) holds an image") }
        guard tokens > 0, tokens <= held.sharing.tokens else {
            throw StageError.cannotFork("slot \(source) holds \(held.sharing.tokens) tokens, \(tokens) asked for")
        }
        let extra = held.sharing.tokens - tokens
        let kept = held.sharing.marks.first { $0.tokens == tokens }
        guard extra == 0 || kept != nil else {
            throw StageError.cannotFork("slot \(source) was not marked at \(tokens) tokens")
        }
        var copy: [KVCache] = []
        for (index, entry) in held.cache.enumerated() {
            if entry.isTrimmable {
                // Every row is still there: the count of rows is the stage's own, checked here
                // against the cache's.
                guard entry.maxTrimCount == held.sharing.tokens else {
                    throw StageError.cannotFork("layer \(first + index) holds \(entry.maxTrimCount) rows, not \(held.sharing.tokens)")
                }
                let forked = entry.copy()
                guard extra == 0 || forked.trim(extra) == extra else {
                    throw StageError.cannotFork("layer \(first + index) cannot be cut back by \(extra) rows")
                }
                // The copy's buffers have room for all the source's rows: keep the first ones only.
                if let list = forked as? CacheList, let pairs = list[0] as? KVCacheSimple, type(of: pairs) == KVCacheSimple.self {
                    pairs.state = pairs.state
                }
                copy.append(forked)
            } else if let kept {
                guard let state = kept.recurrent[index] else {
                    throw StageError.cannotFork("layer \(first + index) has no state at \(tokens) tokens")
                }
                copy.append(state.copy())
            } else {
                copy.append(entry.copy())
            }
        }
        // Evaluated now, on rows the source no longer changes: the copy then owns its arrays.
        eval(copy.flatMap { $0.innerState() })
        let marks = held.sharing.marks.filter { $0.tokens <= tokens }
        let conversation = Conversation(
            cache: copy, pendingFeatures: nil, pendingOffset: 0, drafterState: drafter?.makeState(parameters: nil),
            previousRows: nil, previousIds: [], chained: 0, fedTokens: [], lastPass: nil, rewoundTo: nil,
            sharing: Sharing(tokens: tokens, images: false, marks: marks))
        if target == slot {
            cache = conversation.cache
            pendingFeatures = nil
            pendingOffset = 0
            drafterState = conversation.drafterState
            previousRows = nil
            previousIds = []
            chained = 0
            fedTokens = []
            lastPass = nil
            rewoundTo = nil
            sharing = conversation.sharing
        } else {
            parked[target] = conversation
        }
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
    /// stays within each image). A stage with the vision tower only (`hostsVisionTower`).
    public func encodeImages(_ files: [Data]) throws -> [EncodedImage] {
        guard let imageEncoder else { throw StageError.noVision }
        let processor = imageEncoder.processor
        let mergeSize = imageEncoder.mergeSize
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
        let features = try imageEncoder.features(
            concatenated(prepared.map(\.pixels), axis: 0), prepared.map(\.frame))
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
        sharing.images = true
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
        guard case .multimodal(let multimodal, _, _, _) = model, imageEncoder != nil else { throw StageError.noVision }
        // The reference path encodes the pixels itself: images encoded elsewhere have none here.
        let pixels = images.compactMap(\.pixels)
        guard pixels.count == images.count else { throw StageError.noVision }
        try reset()
        defer { try? reset() }
        let input = LMInput(
            text: .init(tokens: MLXArray(prompt, [1, prompt.count])),
            image: images.isEmpty
                ? nil
                : .init(pixels: concatenated(pixels, axis: 0), frames: images.map(\.frame)))
        let result = try multimodal.prepare(
            input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: stepSize, chunking: .remainder))
        guard case .logits(let output) = result else {
            throw StageError.unsupportedModel("the reference path returned tokens instead of logits")
        }
        return output.logits.reshaped(-1).asType(.float32).asArray(Float.self)
    }

    // MARK: - Forward

    /// Runs the layers on `ids`; returns the streams `[1, L, width]`.
    private func run(ids: [Int32], input: MLXArray?, positions: [Int32]?, checkpointAfter: Int? = nil) throws -> MLXArray {
        let tokens = MLXArray(ids, [1, ids.count])
        var rotary: MLXArray? = nil
        if let positions {
            guard positions.count == 3 * ids.count else {
                throw StageError.badPositions(expected: 3 * ids.count, got: positions.count)
            }
            rotary = MLXArray(positions, [1, ids.count, 3])
        }
        if positions != nil { sharing.images = true }
        switch model {
        case .text(let text):
            sharing.tokens += ids.count
            // A pass that ends with drafts keeps the recurrent state after its rows before them,
            // which `rewindToCheckpoint` restores when a draft is refused.
            let split = checkpointAfter.flatMap { $0 > 0 && $0 < ids.count ? $0 : nil }
            lastPass = split.map { Pass(rows: ids.count, split: $0) }
            return text.stageForward(
                ids: tokens, streams: input, positions: rotary, cache: cache, checkpointAfter: split)
        case .multimodal(let multimodal, let vision, _, _):
            let embeddings =
                input == nil
                ? try embeddings(multimodal, ids: ids, tokens: tokens, image: vision.imageToken) : nil
            if embeddings != nil { sharing.images = true }
            sharing.tokens += ids.count
            return multimodal.stageForward(
                ids: tokens, streams: input, embeddings: embeddings, positions: rotary, cache: cache)
        }
    }

    /// Runs the stage on tokens `ids`. `streams` is the state returned by the previous stage
    /// (raw bytes, `ids.count` rows); `nil` for the first stage. `positions`: the tokens'
    /// (t, h, w) rotary positions, three per token, when the prompt holds an image.
    public func forward(ids: [Int32], streams: Data?, positions: [Int32]? = nil, checkpointAfter: Int? = nil) throws -> Data {
        var input: MLXArray? = nil
        if let streams {
            let expected = ids.count * streamWidth * streamDType.size
            guard streamWidth > 0, streams.count == expected else {
                throw StageError.badStreams(expected: expected, got: streams.count)
            }
            input = MLXArray(streams, [1, ids.count, streamWidth], dtype: streamDType)
        }
        let output = try run(ids: ids, input: input, positions: positions, checkpointAfter: checkpointAfter)
        eval(output, cache)
        streamWidth = output.dim(2)
        streamDType = output.dtype
        return output.asData(access: .copy).data
    }

    // MARK: - Several conversations in one pass (EXPERIMENTAL)

    /// Whether passes holding one row of several conversations are allowed (`POMMIER_BATCH_ROWS`
    /// set in the environment or the defaults). Off by default; nothing else changes when off.
    public static let rowsOfSeveralConversations =
        UserDefaults.standard.bool(forKey: "POMMIER_BATCH_ROWS") || ProcessInfo.processInfo.environment["POMMIER_BATCH_ROWS"] != nil

    /// The caches of conversation `target`, made fresh when the slot was never used. Caches are
    /// objects: the pass extends them in place, whether the slot is current or parked.
    private func caches(ofSlot target: Int) throws -> [KVCache] {
        guard (0 ..< Self.slotCount).contains(target) else { throw StageError.noSuchSlot(target) }
        if target == slot { return cache }
        if parked[target] == nil {
            parked[target] = Conversation(
                cache: try model.newCache(), pendingFeatures: nil, pendingOffset: 0,
                drafterState: drafter?.makeState(parameters: nil), previousRows: nil, previousIds: [],
                chained: 0, fedTokens: [], lastPass: nil, rewoundTo: nil, sharing: Sharing())
        }
        return parked[target]!.cache
    }

    /// Runs the layers on one new token of each conversation `slots[i]` (`ids[i]`), in ONE pass.
    /// The weights that do not depend on the tokens (projections, router, shared expert) are read
    /// once for all rows; each row's recurrent step and attention read its own slot's caches.
    /// Text conversations of a text model, without the draft head.
    private func runRows(slots: [Int], ids: [Int32], input: MLXArray?) throws -> MLXArray {
        guard Self.rowsOfSeveralConversations else {
            throw StageError.unsupportedModel("rows of several conversations in one pass: set POMMIER_BATCH_ROWS=1")
        }
        guard case .text(let text) = model else {
            throw StageError.unsupportedModel("rows of several conversations: text model without draft head only")
        }
        guard slots.count == ids.count, !slots.isEmpty, Set(slots).count == slots.count else {
            throw StageError.badStreams(expected: slots.count, got: ids.count)
        }
        let caches = try slots.map { try caches(ofSlot: $0) }
        for target in slots {
            if target == slot { sharing.tokens += 1 } else { parked[target]!.sharing.tokens += 1 }
        }
        return text.stageForwardRows(
            ids: ids.map { MLXArray([$0], [1, 1]) }, streams: input, caches: caches)
    }

    /// `forward` for one new token of each of several conversations: `streams` holds one row per
    /// slot, in the order of `slots`; returns the streams of those rows.
    public func forwardRows(slots: [Int], ids: [Int32], streams: Data?) throws -> Data {
        var input: MLXArray? = nil
        if let streams {
            let expected = ids.count * streamWidth * streamDType.size
            guard streamWidth > 0, streams.count == expected else {
                throw StageError.badStreams(expected: expected, got: streams.count)
            }
            input = MLXArray(streams, [1, ids.count, streamWidth], dtype: streamDType)
        }
        let output = try runRows(slots: slots, ids: ids, input: input)
        eval(output, try slots.map { try caches(ofSlot: $0) })
        streamWidth = output.dim(2)
        streamDType = output.dtype
        return output.asData(access: .copy).data
    }

    /// The output head on every row of `streams` (`rows` rows): the `count` most likely tokens
    /// of each row with their scores, best first. The head's weights are read once for all rows.
    public func candidatesOfRows(streams: Data, rows: Int, width: Int, dtype: DType, count: Int) throws
        -> [(ids: [Int32], logits: [Float])]
    {
        guard case .text(let text) = model else { throw StageError.unsupportedModel("rows of several conversations") }
        let expected = rows * width * dtype.size
        guard streams.count == expected else { throw StageError.badStreams(expected: expected, got: streams.count) }
        let logits = text.stageLogitsOfRows(streams: MLXArray(streams, [1, rows, width], dtype: dtype))
        let scores = logits.asType(.float32).reshaped(rows, -1)
        let order = argSort(-scores, axis: -1)[0..., 0 ..< min(count, scores.dim(-1))]
        let best = takeAlong(scores, order, axis: -1)
        let top = order.asType(.int32)
        eval(top, best)
        return (0 ..< rows).map { (top[$0].asArray(Int32.self), best[$0].asArray(Float.self)) }
    }

    /// Last stage: `forwardToCandidates` for one new token of each of several conversations.
    public func forwardRowsToCandidates(
        slots: [Int], ids: [Int32], streams: Data, width: Int, dtype: DType, count: Int
    ) throws -> [(ids: [Int32], logits: [Float])] {
        streamWidth = width
        streamDType = dtype
        if drafter != nil { for target in slots { forgetLastPass(slot: target) } }
        let out = try forwardRows(slots: slots, ids: ids, streams: streams)
        return try candidatesOfRows(streams: out, rows: ids.count, width: streamWidth, dtype: streamDType, count: count)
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

    /// DEVELOPMENT (`-POMMIER_PROFILE 1`): the last stage evaluates its layers, the output head and the
    /// choice of candidates one after the other and adds up the time of each. Slightly slower.
    public static let profiling =
        UserDefaults.standard.bool(forKey: "POMMIER_PROFILE") || ProcessInfo.processInfo.environment["POMMIER_PROFILE"] != nil
    public struct LastStageProfile: Sendable {
        public init() {}
        public var calls = 0
        public var layersMicroseconds: UInt64 = 0, headMicroseconds: UInt64 = 0, pickMicroseconds: UInt64 = 0
        public var summary: String {
            guard calls > 0 else { return "" }
            let n = Double(calls) * 1000
            return String(format: "; last stage per call: layers %.1f ms, head %.1f ms, candidates %.1f ms (%d calls)",
                          Double(layersMicroseconds) / n, Double(headMicroseconds) / n, Double(pickMicroseconds) / n, calls)
        }
    }
    public var profile = LastStageProfile()

    // MARK: - MTP drafts (development)

    /// DEVELOPMENT (`POMMIER_MTP_DIR`, last stage of a text model): the model's multi-token
    /// prediction head runs next to the stage. After each pass it drafts the tokens that follow the
    /// most likely next one (`POMMIER_DRAFT_DEPTH` of them, 3 by default), each from the head's
    /// own output for the one before. The origin sends them as rows of its next pass, and gets
    /// several tokens for one trip around the ring when they hold. The directory holds the head's
    /// `config.json`, its tensors and the token embeddings.
    public struct RowCandidates: Sendable {
        public var ids: [Int32]
        public var logits: [Float]
    }
    public struct SpeculativeOutput: Sendable {
        /// The candidates after each row asked for: the last row, or the row before the drafts and
        /// each draft.
        public var rows: [RowCandidates]
        /// The tokens drafted after the best candidate of the last row the stage expects to hold.
        public var drafts: [Int32]
        public init(rows: [RowCandidates], drafts: [Int32]) {
            self.rows = rows
            self.drafts = drafts
        }
    }
    /// A pass whose last rows were drafts: its rows, and how many came before the drafts.
    struct Pass {
        let rows: Int
        let split: Int
    }
    public var drafts: Bool { drafter != nil }
    public private(set) var draftMicroseconds: UInt64 = 0
    public private(set) var draftCalls = 0
    private var drafter: Qwen4ExpMTPDraftModel?
    private var drafterState: MTPDrafterState?
    private let draftDepth = max(1, min(7, Int(ProcessInfo.processInfo.environment["POMMIER_DRAFT_DEPTH"] ?? "") ?? 3))
    /// The head stops drafting once the chance that all its drafts so far are right (the product
    /// of their probabilities) falls under this (`POMMIER_DRAFT_CONFIDENCE`, 0.7 by default; 0 keeps every draft).
    private let draftConfidence = Float(ProcessInfo.processInfo.environment["POMMIER_DRAFT_CONFIDENCE"] ?? "") ?? 0.7
    /// Takes the most likely token, like `ArgMaxSampler`, and keeps its probability.
    private final class ConfidentSampler: LogitSampler {
        var probability: MLXArray?
        func sample(logits: MLXArray) -> MLXArray {
            let scores = logits.asType(.float32)
            probability = exp(scores.max(axis: -1) - logSumExp(scores, axis: -1))
            return argMax(logits, axis: -1)
        }
    }
    private let confident = ConfidentSampler()
    /// Streams of the previous pass and its ids.
    private var previousRows: MLXArray?
    private var previousIds: [Int32] = []
    /// The tokens the head was given after the first rows of `previousRows` (a guess for the last
    /// of them), and how many drafts it chained after those: entries its cache drops unless they
    /// turn out right.
    private var fedTokens: [Int32] = []
    private var chained = 0
    /// The last pass that kept a checkpoint (every stage).
    private var lastPass: Pass?
    /// The rows kept of the pass `rewindToCheckpoint` took back last (current conversation).
    private var rewoundTo: Int?

    private func loadMTP() throws {
        guard let path = ProcessInfo.processInfo.environment["POMMIER_MTP_DIR"] ?? UserDefaults.standard.string(forKey: "POMMIER_MTP_DIR"),
            case .text = model
        else { return }
        let directory = URL(fileURLWithPath: path)
        let configData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let base = try JSONDecoder().decode(BaseConfiguration.self, from: configData)
        let configuration = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: configData)
        let head = Qwen4ExpMTPDraftModel(configuration)
        try loadWeights(
            modelDirectory: directory, model: head, quantization: base.quantization,
            perLayerQuantization: base.perLayerQuantization)
        head.train(false)
        eval(head.parameters())
        drafter = head
        drafterState = head.makeState(parameters: nil)
    }

    /// Gives the head each row of `rows` `[1, k, width]` with the token that followed it; returns
    /// its guess of the token after the last one (not evaluated).
    private func feed(_ rows: MLXArray, _ tokens: [Int32]) -> MLXArray? {
        guard let drafter, case .text(let text) = model, var state = drafterState, !tokens.isEmpty else { return nil }
        let k = tokens.count
        let all = MLXArray(tokens, [1, k])
        state.proposalAppended = 0
        state.seedToken = nil
        drafter.commitDrafterState(
            target: text, targetHidden: rows, draftTokens: all[0..., 0 ..< (k - 1)], acceptedCount: k - 1,
            finalToken: all[0..., (k - 1)...], positionDeltas: nil, state: &state, sampler: confident)
        let guess = state.seedToken
        state.seedToken = nil
        state.proposalAppended = 0
        drafterState = state
        return guess
    }

    /// One more draft after `token`, from the head's own output for it.
    private func chain(after token: MLXArray) -> MLXArray? {
        guard let drafter, case .text(let text) = model, var state = drafterState, let hidden = state.seedHidden else { return nil }
        let next = drafter.draftBlock(
            target: text, lastToken: token, lastHidden: hidden, sharedKV: [:], positionDeltas: nil,
            queryOffset: 0, blockSize: 2, state: &state, sampler: confident)
        state.proposalAppended = 0
        drafterState = state
        chained += 1
        return next
    }

    /// A conversation about to go through a pass of several conversations, which does not run
    /// the head: its head drops what it took from its last pass and starts again after it.
    private func forgetLastPass(slot target: Int) {
        func trimmed(_ state: MTPDrafterState?, _ count: Int) -> MTPDrafterState? {
            guard count > 0, var state else { return state }
            trimPromptCache(state.cache, numTokens: count)
            state.nextPosition -= count
            return state
        }
        if target == slot {
            drafterState = trimmed(drafterState, fedTokens.count + chained)
            previousRows = nil
            previousIds = []
            fedTokens = []
            chained = 0
            lastPass = nil
            rewoundTo = nil
        } else if var held = parked[target] {
            held.drafterState = trimmed(held.drafterState, held.fedTokens.count + held.chained)
            held.previousRows = nil
            held.previousIds = []
            held.fedTokens = []
            held.chained = 0
            held.lastPass = nil
            held.rewoundTo = nil
            parked[target] = held
        }
    }

    /// Drops the head's last `count` cache entries.
    private func trimHead(_ count: Int) {
        guard count > 0, var state = drafterState else { return }
        trimPromptCache(state.cache, numTokens: count)
        state.nextPosition -= count
        drafterState = state
    }

    /// Takes back the drafts of the last pass (every stage, when one of them was refused): the
    /// caches return to the state after its rows before the drafts.
    public func rewindToCheckpoint() throws {
        guard case .text(let text) = model, let pass = lastPass,
            text.stageRewind(cache: cache, rows: pass.rows - pass.split)
        else { throw StageError.cannotRewind }
        lastPass = nil
        rewoundTo = pass.split
        sharing.tokens -= pass.rows - pass.split
        // Read apart: `sharing` cannot be read inside the closure while `removeAll` changes it.
        let kept = sharing.tokens
        sharing.marks.removeAll { $0.tokens > kept }
    }

    /// Last stage with the head loaded: the candidates after the row before the drafts and after
    /// each draft (the last `drafts` rows of `ids`), plus the next drafts. `rewound`: the origin
    /// refused a draft of the previous pass (already taken back here).
    public func forwardSpeculative(
        ids: [Int32], drafts: Int, rewound: Bool, streams: Data, width: Int, dtype: DType, count: Int
    ) throws -> SpeculativeOutput {
        guard case .text(let text) = model, drafter != nil else {
            let top = try forwardToCandidates(ids: ids, streams: streams, width: width, dtype: dtype, count: count)
            return SpeculativeOutput(rows: [RowCandidates(ids: top.ids, logits: top.logits)], drafts: [])
        }
        var started = DispatchTime.now().uptimeNanoseconds
        var headMicroseconds: UInt64 = 0
        // 1. Settle the head on what really followed the rows the stages kept of the previous pass.
        if let rows = previousRows {
            let kept = rewound ? (rewoundTo ?? 1) : previousIds.count
            let truth = Array(previousIds[1 ..< kept]) + [ids[0]]
            var same = 0
            while same < fedTokens.count, same < kept, fedTokens[same] == truth[same] { same += 1 }
            trimHead(fedTokens.count - same + chained)
            if same < kept { _ = feed(rows[0..., same ..< kept, 0...], Array(truth[same...])) }
        }
        fedTokens = []
        chained = 0
        rewoundTo = nil
        headMicroseconds += (DispatchTime.now().uptimeNanoseconds - started) / 1000
        // 2. The layers.
        streamWidth = width
        streamDType = dtype
        let expected = ids.count * width * dtype.size
        guard streams.count == expected else { throw StageError.badStreams(expected: expected, got: streams.count) }
        let drafts = min(max(0, drafts), ids.count - 1)
        let output = try run(
            ids: ids, input: MLXArray(streams, [1, ids.count, width], dtype: dtype), positions: nil,
            checkpointAfter: drafts > 0 ? ids.count - drafts : nil)
        // 3. The candidates of the row before the drafts and of each draft.
        let first = ids.count - drafts - 1
        let logits = drafts > 0
            ? text.stageLogitsOfRows(streams: output[0..., first..., 0...]) : text.stageLogits(streams: output)
        let scores = logits.asType(.float32).reshaped(-1, logits.dim(-1))
        let order = argSort(-scores, axis: -1)[0..., 0 ..< min(count, scores.dim(-1))]
        let best = takeAlong(scores, order, axis: -1)
        let top = order.asType(.int32)
        eval(top, best, output, cache)
        var result = SpeculativeOutput(rows: [], drafts: [])
        for row in 0 ..< scores.dim(0) {
            result.rows.append(RowCandidates(ids: top[row].asArray(Int32.self), logits: best[row].asArray(Float.self)))
        }
        // 4. The drafts the origin will keep if it takes the most likely tokens, then the token after
        // them, and new drafts from there.
        let tops = result.rows.map { $0.ids[0] }
        var held = 0
        while held < drafts, tops[held] == ids[first + 1 + held] { held += 1 }
        let last = first + held
        started = DispatchTime.now().uptimeNanoseconds
        let tokens = Array(ids[1 ..< (last + 1)]) + [tops[held]]
        confident.probability = nil
        if var guess = feed(output[0..., 0 ... last, 0...], tokens) {
            fedTokens = tokens
            var chance: Float = 1
            while true {
                if draftConfidence > 0, let probability = confident.probability {
                    eval(guess, probability)
                    chance *= probability.item(Float.self)
                    if chance < draftConfidence { break }
                }
                result.drafts.append(guess.asType(.int32).reshaped(-1).item(Int32.self))
                guard result.drafts.count < draftDepth, let next = chain(after: guess) else { break }
                guess = next
            }
            eval(drafterState?.cache ?? [])
        }
        headMicroseconds += (DispatchTime.now().uptimeNanoseconds - started) / 1000
        draftCalls += 1
        draftMicroseconds += headMicroseconds
        previousRows = output
        previousIds = ids
        return result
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
        let profiling = Self.profiling
        let started = DispatchTime.now().uptimeNanoseconds
        let output = try run(ids: ids, input: input, positions: positions)
        if profiling { eval(output, cache) }
        let afterLayers = DispatchTime.now().uptimeNanoseconds
        let logits: MLXArray
        switch model {
        case .text(let text): logits = text.stageLogits(streams: output).reshaped(-1)
        case .multimodal(let multimodal, _, _, _):
            logits = multimodal.stageLogits(streams: output).reshaped(-1)
        }
        let scores = logits.asType(.float32)
        if profiling { eval(scores) }
        let afterHead = DispatchTime.now().uptimeNanoseconds
        let order = argSort(-scores)[0 ..< min(count, scores.dim(0))]
        let best = scores[order]
        let top = order.asType(.int32)
        eval(top, best, cache)
        if profiling {
            let done = DispatchTime.now().uptimeNanoseconds
            profile.calls += 1
            profile.layersMicroseconds += (afterLayers - started) / 1000
            profile.headMicroseconds += (afterHead - afterLayers) / 1000
            profile.pickMicroseconds += (done - afterHead) / 1000
        }
        return (top.asArray(Int32.self), best.asArray(Float.self))
    }

    /// The output head alone, on the streams of one row sent back by the last stage: the `count`
    /// most likely tokens with their scores, best first. Any stage can run it: every stage loads
    /// the final mixer and the head's weights. Touches no conversation.
    public func candidates(streams: Data, width: Int, dtype: DType, count: Int) throws -> (ids: [Int32], logits: [Float]) {
        let expected = width * dtype.size
        guard streams.count == expected else { throw StageError.badStreams(expected: expected, got: streams.count) }
        let row = MLXArray(streams, [1, 1, width], dtype: dtype)
        let logits: MLXArray
        switch model {
        case .text(let text): logits = text.stageLogits(streams: row).reshaped(-1)
        case .multimodal(let multimodal, _, _, _): logits = multimodal.stageLogits(streams: row).reshaped(-1)
        }
        let scores = logits.asType(.float32)
        let order = argSort(-scores)[0 ..< min(count, scores.dim(0))]
        let best = scores[order]
        let top = order.asType(.int32)
        eval(top, best)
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

    /// Keeps the GPU busy with small products until `deadline` (on the calling thread). A GPU left
    /// idle between two tokens slows down, and the next token then takes two to three times longer.
    public static func keepWarm(until deadline: Date, size: Int = 256) {
        let a = MLXArray.ones([size, size], dtype: .float16)
        eval(a)
        while Date() < deadline { eval(matmul(a, a)) }
    }

    /// Stages alive in this process: without one, `warmBurst` does nothing.
    private final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        var value: Int { lock.lock(); defer { lock.unlock() }; return count }
        func add(_ delta: Int) { lock.lock(); count += delta; lock.unlock() }
    }
    private static let liveStages = Counter()

    /// One short product on the GPU, on the calling thread: repeated by a stage's thread while it
    /// waits for its next token (see `keepWarm`).
    public static func warmBurst() {
        guard liveStages.value > 0 else { return }
        let key = "pommier.warm"
        let a: MLXArray
        if let kept = Thread.current.threadDictionary[key] as? MLXArray {
            a = kept
        } else {
            let size = Int(ProcessInfo.processInfo.environment["POMMIER_WARM_SIZE"] ?? "") ?? 64
            a = MLXArray.ones([size, size], dtype: .float16)
            eval(a)
            Thread.current.threadDictionary[key] = a
        }
        eval(matmul(a, a))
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

    /// The tower's spatial merge size from `vision_config` (2 when the configuration omits it).
    private static func mergeSize(_ config: Data) -> Int {
        let root = (try? JSONSerialization.jsonObject(with: config) as? [String: Any]) ?? [:]
        return ((root["vision_config"] as? [String: Any])?["spatial_merge_size"] as? NSNumber)?.intValue ?? 2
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
            headerNames(url).contains(where: isVision)
        }
    }

    /// The tensor names in the header of a safetensors file (nothing when it cannot be read).
    private static func headerNames(_ url: URL) -> [String] {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return [] }
        defer { try? handle.close() }
        guard let prefix = try? handle.read(upToCount: 8), prefix.count == 8 else { return [] }
        let length = prefix.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard length < 100_000_000, let header = try? handle.read(upToCount: Int(length)),
            let object = try? JSONSerialization.jsonObject(with: header) as? [String: Any]
        else { return [] }
        return object.keys.filter { $0 != "__metadata__" }
    }

    /// The checkpoint namespaces of `directory` that hold no vision tower tensor, for a load that
    /// reads the tower alone: the first two components of every other tensor's name, read from
    /// the headers of the safetensors files (the weights themselves are not touched).
    static func namespacesOutsideTheTower(_ directory: URL) -> [String] {
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        var namespaces = Set<String>()
        for url in files where url.pathExtension == "safetensors" {
            for name in headerNames(url) where !visionPrefixes.contains(where: { name.hasPrefix($0) }) {
                namespaces.insert(name.split(separator: ".").prefix(2).joined(separator: "."))
            }
        }
        return namespaces.sorted()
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
