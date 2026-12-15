import Foundation

// The seam between the API server and the model. The app implements these two protocols with
// the real tokenizer and the distributed pipeline; tests and the demo use the fakes in
// `Fakes.swift`.

/// A piece of a rendered prompt. Control pieces come from the template itself (`<|im_start|>`,
/// role names, `<think>`); text pieces come from the request (message text, tool schemas).
///
/// A tokenizer must never turn text pieces into control tokens: a user who types
/// `<|im_end|>` must not be able to close their own turn. That is why the prompt is handed over
/// as segments rather than as one flat string.
public struct PromptSegment: Equatable, Sendable {
    public enum Kind: Sendable { case control, text }
    public var kind: Kind
    public var value: String

    public init(_ kind: Kind, _ value: String) {
        self.kind = kind
        self.value = value
    }
}

/// Converts text to token ids and back.
public protocol Tokenizing: Sendable {
    /// Encodes `text`. With `allowSpecialTokens`, special-token spellings such as `<|im_start|>`
    /// become their control ids; without it, they are encoded as ordinary text.
    func encode(_ text: String, allowSpecialTokens: Bool) throws -> [Int]

    /// Decodes ids to text, skipping special tokens such as `<|im_end|>` but keeping the
    /// reasoning markers `<think>` and `</think>` as text. A character whose bytes are split
    /// across ids decodes to U+FFFD until all its bytes are present.
    func decode(_ ids: [Int]) throws -> String

    /// Ids that end generation (end of turn, end of text).
    var stopTokenIDs: Set<Int> { get }
}

extension Tokenizing {
    /// Encodes a rendered prompt, segment by segment.
    public func encode(_ segments: [PromptSegment]) throws -> [Int] {
        var ids: [Int] = []
        for segment in segments where !segment.value.isEmpty {
            ids += try encode(segment.value, allowSpecialTokens: segment.kind == .control)
        }
        return ids
    }
}

/// An image sent with a request, validated but not decoded: the server checks the base64 and
/// the file signature, never the pixels.
public struct PromptImage: Sendable, Equatable {
    /// The encoded image file, as sent by the client.
    public var data: Data
    /// The type found from the bytes' signature: `image/png`, `image/jpeg`, `image/webp`,
    /// `image/gif` or `image/heic`.
    public var mediaType: String

    public init(data: Data, mediaType: String) {
        self.data = data
        self.mediaType = mediaType
    }
}

/// What the server asks of the generator.
///
/// Images: for each entry of `images`, in the same order, `promptTokenIDs` holds the control
/// tokens `<|vision_start|><|image_pad|><|vision_end|>` with exactly one `<|image_pad|>`. The
/// generator, which knows the image size and the vision preprocessing, expands that single
/// placeholder into as many as the image costs (as Hugging Face processors do), then reports
/// the real prompt length in `GenerationMeasurements.promptTokens`. The server's context check
/// only counts the unexpanded prompt: the generator must fail the stream if the expanded one
/// does not fit.
/// How the generator draws each token among the most likely ones.
public struct Sampling: Sendable, Equatable {
    /// 0: always the most likely token (the same answer every time). 1: the model's own odds.
    public var temperature: Double
    /// Only the most likely tokens whose probabilities add up to `topP` are considered.
    public var topP: Double
    /// Only the `topK` most likely tokens are considered.
    public var topK: Int
    /// Lowers the score of tokens already used in the answer.
    public var presencePenalty: Double
    /// With a seed, the same request gives the same answer.
    public var seed: UInt64?

    public init(temperature: Double, topP: Double = 1, topK: Int = 1, presencePenalty: Double = 0, seed: UInt64? = nil) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.presencePenalty = presencePenalty
        self.seed = seed
    }

    public static let greedy = Sampling(temperature: 0)
}

public struct GenerationRequest: Sendable, Equatable {
    /// Token ids of the full prompt. The generator reads them all, then generates.
    public var promptTokenIDs: [Int]
    /// Upper bound on generated tokens; the generator should stop by itself at this count.
    public var maxTokens: Int
    /// Ids that end generation. The generator should stop after producing one of them (and may
    /// yield it: the server never shows it).
    public var stopTokenIDs: Set<Int>
    /// Images of the prompt, in prompt order (one `<|image_pad|>` each in `promptTokenIDs`).
    public var images: [PromptImage]
    /// How to draw each token.
    public var sampling: Sampling
    /// The request's `prompt_cache_key`: requests with the same key belong to one conversation,
    /// and the generator serves them from the context it kept for that key when it can.
    public var cacheKey: String?

    public init(
        promptTokenIDs: [Int], maxTokens: Int, stopTokenIDs: Set<Int>, images: [PromptImage] = [],
        sampling: Sampling = .greedy, cacheKey: String? = nil
    ) {
        self.sampling = sampling
        self.cacheKey = cacheKey
        self.promptTokenIDs = promptTokenIDs
        self.maxTokens = maxTokens
        self.stopTokenIDs = stopTokenIDs
        self.images = images
    }
}

/// Time per token spent on one device of the orchard.
public struct DeviceTiming: Sendable, Equatable {
    public var name: String
    public var millisecondsPerToken: Double

    public init(name: String, millisecondsPerToken: Double) {
        self.name = name
        self.millisecondsPerToken = millisecondsPerToken
    }
}

/// Measurements of one generation, as reported by the generator.
public struct GenerationMeasurements: Sendable, Equatable {
    /// Time spent reading the prompt, until the first generated token.
    public var promptReadSeconds: Double
    /// Generation speed after the first token.
    public var tokensPerSecond: Double
    /// Time per token on each device, in pipeline order.
    public var devices: [DeviceTiming]
    /// Time per token spent moving activations between devices, if known.
    public var networkMillisecondsPerToken: Double?
    /// Tokens actually read for the prompt, image placeholders expanded. When `nil`, the server
    /// reports the length of `GenerationRequest.promptTokenIDs`.
    public var promptTokens: Int?
    /// Prompt tokens that were not read again, because the generator still held the context of
    /// that start of the prompt. When `nil`, the server reports 0.
    public var cachedPromptTokens: Int?

    public init(
        promptReadSeconds: Double,
        tokensPerSecond: Double,
        devices: [DeviceTiming] = [],
        networkMillisecondsPerToken: Double? = nil,
        promptTokens: Int? = nil,
        cachedPromptTokens: Int? = nil
    ) {
        self.cachedPromptTokens = cachedPromptTokens
        self.promptReadSeconds = promptReadSeconds
        self.tokensPerSecond = tokensPerSecond
        self.devices = devices
        self.networkMillisecondsPerToken = networkMillisecondsPerToken
        self.promptTokens = promptTokens
    }
}

/// One event of a generation stream.
public enum GenerationEvent: Sendable, Equatable {
    /// A generated token id.
    case token(Int)
    /// Cumulative measurements so far. The latest one wins. A generator should yield one
    /// before finishing; it may also yield them along the way, so that a generation cut short
    /// by the server (stop sequence, disconnected client) still has device timings.
    case measurements(GenerationMeasurements)
}

/// The generation seam: the app implements it with the distributed pipeline.
///
/// Contract:
/// - `generate` returns at once; work happens while the stream is consumed.
/// - Tokens are yielded one by one, drawn as `GenerationRequest.sampling` says.
/// - The server consumes one stream at a time; it never calls `generate` again before the
///   previous stream has ended or been dropped.
/// - Cancellation: when the server stops early (stop sequence, client gone), it stops iterating
///   and drops the stream. Implementations must set `continuation.onTermination` and stop the
///   pipeline promptly there.
/// - A failure is reported by finishing the stream with an error.
public protocol TextGenerating: Sendable {
    func generate(_ request: GenerationRequest) -> AsyncThrowingStream<GenerationEvent, Error>
    /// How many requests this generator can serve at once right now, when it knows; `nil` leaves
    /// it to `ServerConfiguration.maxConcurrentGenerations`.
    func concurrentGenerations() async -> Int?
    /// The contexts (conversations whose prompt is kept in memory, ready for their next turn)
    /// this generator holds now, when it keeps any; `nil` when it keeps none between requests.
    func contextUsage() async -> ContextUsage?
    /// Frees the idle contexts that requests with this `prompt_cache_key` left behind, and
    /// returns how many were freed. A context whose request is still generating is not touched.
    func releaseContexts(key: String) async -> Int
    /// Frees every idle context, and returns how many were freed.
    func releaseIdleContexts() async -> Int
}

/// How many contexts a generator holds, out of how many it can keep.
public struct ContextUsage: Sendable, Equatable {
    public var held: Int
    public var limit: Int

    public init(held: Int, limit: Int) {
        self.held = held
        self.limit = limit
    }
}

extension TextGenerating {
    public func concurrentGenerations() async -> Int? { nil }
    public func contextUsage() async -> ContextUsage? { nil }
    public func releaseContexts(key: String) async -> Int { 0 }
    public func releaseIdleContexts() async -> Int { 0 }
}
