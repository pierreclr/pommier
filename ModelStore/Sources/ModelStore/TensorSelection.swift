import Foundation

/// What a checkpoint tensor is, as far as slicing is concerned.
public enum TensorCategory: String, Codable, Sendable, CaseIterable {
    /// A tensor under `model.layers.<n>.`, other than an n-gram table.
    case layer
    /// An n-gram embedding table (name contains `ngram_embedding`). These are lookup tables read
    /// with the token ids; they can be very large.
    case ngramTable
    /// The token embedding (`model.embed_tokens.*`), read by the first slice.
    case inputEmbedding
    /// The output projection (`lm_head.*`), read by the last slice.
    case outputHead
    /// The final norm or the final hyper-connection stream mixer, read by the last slice.
    case finalNorm
    /// A vision encoder tensor, read by the first slice (which receives the images).
    case vision
    /// A multi-token-prediction head tensor. The engine drops them, so no slice downloads them.
    case mtp
    /// Any other tensor outside the layers.
    case other
}

/// The rule that decides which non-layer tensors a slice keeps.
public enum SelectionPolicy: String, Codable, Sendable, CaseIterable {
    /// The rule of the reference packing script: layer tensors are kept when their layer is in the
    /// slice, and EVERY tensor outside `model.layers.*` is kept by every slice. Use it while the
    /// inference engine expects every slice to carry the embedding, the head and the final mixer.
    case referenceCompatible
    /// Each non-layer tensor only goes to the slice that reads it: the input embedding to the
    /// first slice (and the last one too when the embeddings are tied), the output head and the
    /// final norm or mixer to the last slice. Unknown tensors are kept everywhere.
    case minimal
}

public struct TensorClassification: Equatable, Sendable {
    public var category: TensorCategory
    /// The layer the tensor belongs to, from its `model.layers.<n>.` prefix.
    public var layer: Int?
}

/// Decides which tensors a slice keeps. Pure and deterministic.
public struct TensorSelector: Sendable {
    public var layers: Range<Int>
    public var totalLayers: Int
    public var policy: SelectionPolicy
    /// Whether the output head reuses the input embedding (`tie_word_embeddings`).
    public var tiedEmbeddings: Bool
    /// Whether the slice keeps the vision encoder.
    public var includeVision: Bool

    public init(
        layers: Range<Int>, totalLayers: Int, policy: SelectionPolicy, tiedEmbeddings: Bool = false,
        includeVision: Bool = false
    ) {
        self.layers = layers
        self.totalLayers = totalLayers
        self.policy = policy
        self.tiedEmbeddings = tiedEmbeddings
        self.includeVision = includeVision
    }

    public var isFirstSlice: Bool { layers.lowerBound == 0 }
    public var isLastSlice: Bool { layers.upperBound == totalLayers }

    /// The name the engine gives a checkpoint tensor, or `nil` for a tensor it drops.
    ///
    /// Multimodal checkpoints store the language model under `language_model.` (mlx-vlm) or
    /// `model.language_model.` (transformers), next to `vision_tower.*` / `visual.*` and an
    /// optional `mtp.*` head. The engine strips the prefixes and drops the other two; this
    /// mirrors its rule so that selection works on every layout.
    public static func canonicalName(_ name: String) -> String? {
        if name.hasPrefix("mtp.") || name.hasPrefix("model.mtp.") { return nil }
        for prefix in visionPrefixes where name.hasPrefix(prefix) { return nil }
        if name.hasPrefix("model.language_model.") {
            return "model." + name.dropFirst("model.language_model.".count)
        }
        if name.hasPrefix("language_model.") {
            let rest = String(name.dropFirst("language_model.".count))
            // The engine checks for the MTP head before stripping; a nested one is reported as
            // MTP here too, so that it is never downloaded.
            if rest.hasPrefix("mtp.") || rest.hasPrefix("model.mtp.") { return nil }
            return rest
        }
        return name
    }

    static let visionPrefixes = ["model.visual.", "model.vision_tower.", "visual.", "vision_tower."]

    public static func classify(_ name: String) -> TensorClassification {
        guard let canonical = canonicalName(name) else {
            let isVision = visionPrefixes.contains { name.hasPrefix($0) }
            return TensorClassification(category: isVision ? .vision : .mtp, layer: nil)
        }
        let layer = layerIndex(of: canonical)
        if canonical.contains("ngram_embedding") {
            return TensorClassification(category: .ngramTable, layer: layer)
        }
        if let layer {
            return TensorClassification(category: .layer, layer: layer)
        }
        if canonical.hasPrefix("model.embed_tokens.") {
            return TensorClassification(category: .inputEmbedding, layer: nil)
        }
        if canonical.hasPrefix("lm_head.") {
            return TensorClassification(category: .outputHead, layer: nil)
        }
        if canonical.hasPrefix("model.norm.") || canonical.hasPrefix("model.hyper_connection_mixer.") {
            return TensorClassification(category: .finalNorm, layer: nil)
        }
        return TensorClassification(category: .other, layer: nil)
    }

    /// The `<n>` of a `model.layers.<n>.` prefix (the same pattern as the reference script:
    /// `^model\.layers\.(\d+)\.`), on an engine name (see `canonicalName`).
    public static func layerIndex(of name: String) -> Int? {
        let prefix = "model.layers."
        guard name.hasPrefix(prefix) else { return nil }
        let rest = name.dropFirst(prefix.count)
        let digits = rest.prefix { $0.isASCII && $0.isNumber }
        guard !digits.isEmpty, rest.dropFirst(digits.count).first == "." else { return nil }
        return Int(digits)
    }

    /// Whether the slice keeps the tensor.
    ///
    /// The n-gram rule: an n-gram table follows the layer that owns it (in this model family it
    /// lives under the PLE module of one early layer, so only the slice hosting that layer, the
    /// first slice in practice, downloads it). This is what the reference script does as a side
    /// effect of its layer-prefix rule; here it is explicit, and it holds for both policies. An
    /// n-gram table outside the layers goes to every slice under `referenceCompatible` and to the
    /// first slice only under `minimal`.
    ///
    /// Vision tensors are kept only when `includeVision` is set (the first slice, which encodes
    /// the images); MTP tensors are never kept, the engine does not use them. (The reference
    /// script predates multimodal checkpoints; on text checkpoints both rules agree byte for byte.)
    public func keeps(_ name: String) -> Bool {
        let classification = Self.classify(name)
        if classification.category == .vision { return includeVision }
        if classification.category == .mtp { return false }
        if let layer = classification.layer {
            return layers.contains(layer)
        }
        switch policy {
        case .referenceCompatible:
            return true
        case .minimal:
            switch classification.category {
            case .ngramTable: return isFirstSlice
            case .inputEmbedding: return isFirstSlice || (tiedEmbeddings && isLastSlice)
            case .outputHead, .finalNorm: return isLastSlice
            case .layer, .other: return true
            case .vision, .mtp: return false
            }
        }
    }
}
