import Foundation
import MLXLMCommon
import Tokenizers

/// Loads a model directory's tokenizer as an `MLXLMCommon.Tokenizer`.
///
/// mlx-swift-lm defines the `Tokenizer` and `TokenizerLoader` protocols but ships no
/// implementation; its documentation plugs in swift-transformers' `AutoTokenizer`, which is
/// what this loader does (the same bridge as mlx-swift-lm's `#huggingFaceTokenizerLoader`
/// macro, written out to avoid the macro dependency).
public struct ModelTokenizerLoader: MLXLMCommon.TokenizerLoader {
    public init() {}

    public func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await AutoTokenizer.from(modelFolder: directory)
        return TokenizerBridge(upstream)
    }
}

private struct TokenizerBridge: MLXLMCommon.Tokenizer {
    let upstream: any Tokenizers.Tokenizer

    init(_ upstream: any Tokenizers.Tokenizer) { self.upstream = upstream }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

/// The tokenizer of one model: encoding, incremental decoding and stop tokens.
public final class TextTokenizer: @unchecked Sendable {
    public let base: any MLXLMCommon.Tokenizer
    /// From the model's `generation_config.json`.
    public let stopTokenIDs: Set<Int32>

    public init(base: any MLXLMCommon.Tokenizer, stopTokenIDs: Set<Int32>) {
        self.base = base
        self.stopTokenIDs = stopTokenIDs
    }

    public static func load(model: ModelFiles) async throws -> TextTokenizer {
        let base = try await ModelTokenizerLoader().load(from: model.directory)
        return TextTokenizer(base: base, stopTokenIDs: Set(model.stopTokenIDs))
    }

    /// Token ids of `text`, special tokens written in it (`<|im_start|>`…) included as such.
    public func encode(_ text: String) -> [Int32] {
        base.encode(text: text, addSpecialTokens: false).map { Int32($0) }
    }

    public func decode(_ ids: [Int32]) -> String {
        base.decode(tokenIds: ids.map(Int.init), skipSpecialTokens: false)
    }

    /// A decoder for one generated sequence, emitting text as tokens arrive.
    public func makeDecoder() -> IncrementalDecoder {
        IncrementalDecoder(base.makeStreamingDetokenizer())
    }
}

/// Turns generated tokens into text as they arrive, holding back incomplete characters.
public struct IncrementalDecoder {
    private var detokenizer: any StreamingDetokenizer

    init(_ detokenizer: any StreamingDetokenizer) { self.detokenizer = detokenizer }

    /// Adds a token; returns the text it completes (possibly empty).
    public mutating func append(_ token: Int32) -> String {
        detokenizer.append(token: Int(token))
        return detokenizer.next() ?? ""
    }

    /// Returns whatever text is still held back.
    public mutating func finish() -> String { detokenizer.finish() ?? "" }
}

/// Prompts in the Qwen 4 chat format.
public enum ChatPrompt {
    /// One user message, reasoning off: what the model's `chat_template.jinja` renders for
    /// `[{"role": "user", …}]` with `reasoning_effort="off"` and `add_generation_prompt=true`.
    ///
    /// With `images`, the user content is that many image parts followed by the text part:
    /// each image renders as `<|vision_start|><|image_pad|><|vision_end|>`, with one placeholder
    /// that `ImagePlaceholders.expand` widens to the image's real token count.
    public static func qwen4SingleUser(_ message: String, images: Int = 0) -> String {
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            + "<|im_start|>user\n"
            + String(repeating: imagePart, count: max(0, images))
            + "\(message)<|im_end|>\n"
            + "<|im_start|>assistant\n<think></think>"
    }

    /// What the chat template renders for one image content part.
    public static let imagePart = "<|vision_start|><|image_pad|><|vision_end|>"
}

/// Image placeholders in a tokenized prompt.
public enum ImagePlaceholders {
    /// Replaces the single `image` placeholder of each `start image end` run with `counts[i]`
    /// placeholders, as the model's processor does. The prompt must hold exactly `counts.count`
    /// such runs and no other `image` token.
    public static func expand(
        _ ids: [Int32], counts: [Int], image: Int32, start: Int32, end: Int32
    ) throws -> [Int32] {
        var out: [Int32] = []
        out.reserveCapacity(ids.count + counts.reduce(0, +))
        var next = 0
        var index = 0
        while index < ids.count {
            let id = ids[index]
            if id == image {
                guard index > 0, ids[index - 1] == start, index + 1 < ids.count, ids[index + 1] == end else {
                    throw RuntimeError.invalidArgument("an image placeholder outside <|vision_start|>…<|vision_end|>")
                }
                guard next < counts.count else {
                    throw RuntimeError.invalidArgument("the prompt has more image placeholders than images (\(counts.count))")
                }
                out.append(contentsOf: repeatElement(image, count: counts[next]))
                next += 1
            } else {
                out.append(id)
            }
            index += 1
        }
        guard next == counts.count else {
            throw RuntimeError.invalidArgument("the prompt has \(next) image placeholders for \(counts.count) images")
        }
        return out
    }
}
