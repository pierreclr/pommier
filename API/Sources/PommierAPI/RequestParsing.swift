import Foundation

// Reading OpenAI and Ollama request bodies into one validated plan.
//
// Request parameters (OpenAI `POST /v1/chat/completions`; `/v1/completions` and Ollama follow
// the same rules for their own spellings). Ollama `/api/chat` messages
// take `images` (base64, no data-URL prefix) in user messages; they render before the
// message text.
//
// | Parameter                                   | Handling                                            |
// |---------------------------------------------|-----------------------------------------------------|
// | messages                                    | honoured: text parts, and images in user messages   |
// |   image_url parts ({"url":...} or a string; | base64 data URLs only (PNG, JPEG, WebP, GIF, HEIC); |
// |   detail ignored), input_image parts        |   http(s) and other URLs -> 400 (nothing fetched)   |
// |   images in other roles                     | rejected (400)                                      |
// |   audio, video, file parts                  | rejected (400)                                      |
// |   more than limits.maxImagesPerRequest      | rejected (400); an image over limits.maxImageBytes  |
// |                                             |   decoded -> 413                                    |
// | stream, stream_options.include_usage        | honoured                                            |
// | max_completion_tokens, max_tokens           | honoured (the first wins when both are set)         |
// | stop (string or list, up to 16)             | honoured, matched on decoded answer text            |
// | reasoning_effort, enable_thinking,          | honoured (off by default)                           |
// |   chat_template_kwargs.{enable_thinking,    |                                                     |
// |   reasoning_effort, preserve_thinking}      |                                                     |
// | tools, tool_choice "auto" / "none"          | honoured ("none": tools are not shown to the model) |
// | tool_choice "required" or a named function  | rejected (400): cannot be forced yet                |
// | n (other than 1)                            | rejected (400)                                      |
// | logprobs true, top_logprobs                 | rejected (400)                                      |
// | response_format other than "text"           | rejected (400): output cannot be constrained yet    |
// | logit_bias (non-empty)                      | rejected (400)                                      |
// | modalities other than ["text"], audio       | rejected (400)                                      |
// | temperature, top_p, top_k,                  | honoured; without them the server's defaults apply  |
// |   presence_penalty, seed                    |   (`ServerConfiguration.defaultSampling`).          |
// |                                             |   temperature 0 always takes the most likely token  |
// | min_p, frequency_penalty,                   | ignored. Values other than the neutral default are  |
// |   repetition_penalty                        |   listed in the `X-Pommier-Ignored` response header |
// | prompt_cache_key (string, up to 256 bytes)  | honoured: requests with the same key go back to the |
// |                                             |   context kept for it, when it is idle              |
// | model                                       | ignored: one model is served; responses name it     |
// | user, metadata, store, service_tier,        | ignored                                             |
// |   parallel_tool_calls, prediction, others   |                                                     |
//
// Responses report the prompt tokens that were not read again in
// `usage.prompt_tokens_details.cached_tokens`.
//
// Kept contexts are released with:
//
// | Endpoint                    | Effect                                                              |
// |-----------------------------|---------------------------------------------------------------------|
// | DELETE /v1/contexts/{key}   | frees the idle context kept for that `prompt_cache_key`             |
// | DELETE /v1/contexts         | frees every idle context                                            |
//
// Both answer `{"released": N}`; a context whose request is still generating is not touched.

/// The sampling parameters a request set; the others come from the server's defaults.
struct SamplingRequest: Equatable {
    var temperature: Double?
    var topP: Double?
    var topK: Int?
    var presencePenalty: Double?
    var seed: UInt64?

    func resolved(defaults: Sampling) -> Sampling {
        Sampling(
            temperature: temperature ?? defaults.temperature, topP: topP ?? defaults.topP, topK: topK ?? defaults.topK,
            presencePenalty: presencePenalty ?? defaults.presencePenalty, seed: seed ?? defaults.seed)
    }
}

/// A validated request, whatever its wire format.
struct ChatPlan {
    var messages: [ChatMessage]
    var options: ChatTemplateOptions
    /// Read tool calls back from the output.
    var parseTools: Bool
    var stream: Bool
    var includeUsage: Bool
    var maxTokens: Int?
    var stop: [String]
    var sampling = SamplingRequest()
    /// `prompt_cache_key`: names the conversation, so its next turn finds its context.
    var cacheKey: String?
    /// Sampling parameters that were set but are not honoured.
    var ignored: [String]
}

/// A validated raw-completion request.
struct CompletionPlan {
    var prompt: String
    var stream: Bool
    var includeUsage: Bool
    var maxTokens: Int?
    var stop: [String]
    var sampling = SamplingRequest()
    var cacheKey: String?
    var ignored: [String]
}

enum RequestParsing {
    static func parseBody(_ body: Data) throws -> JSONValue {
        guard !body.isEmpty else {
            throw APIError.invalidRequest("The request body is empty; expected a JSON object.")
        }
        let value: JSONValue
        do {
            value = try JSONValue.parse(body)
        } catch {
            throw APIError.invalidRequest("The request body is not valid JSON: \(error).")
        }
        guard value.isObject else {
            throw APIError.invalidRequest("The request body must be a JSON object.")
        }
        return value
    }

    // MARK: OpenAI chat completions

    static func chatPlan(_ body: JSONValue, limits: ServerConfiguration.Limits = .init()) throws -> ChatPlan {
        guard let rawMessages = body["messages"]?.arrayValue else {
            throw APIError.invalidRequest("'messages' is required and must be an array.", param: "messages")
        }
        guard !rawMessages.isEmpty else {
            throw APIError.invalidRequest("'messages' must contain at least one message.", param: "messages")
        }
        var images = ImageReader(limits: limits)
        let messages = try rawMessages.enumerated().map { try openAIMessage($1, index: $0, images: &images) }

        try rejectUnsupported(body)
        let (stream, includeUsage) = try streamFlags(body)
        let maxTokens = try tokenLimit(body, keys: ["max_completion_tokens", "max_tokens"])
        let stop = try stopSequences(body["stop"], param: "stop")

        let kwargs = body["chat_template_kwargs"]
        if let kwargs, !kwargs.isNull, !kwargs.isObject {
            throw APIError.invalidRequest("'chat_template_kwargs' must be an object.", param: "chat_template_kwargs")
        }
        let effortValue = try optionalString(body["reasoning_effort"] ?? kwargs?["reasoning_effort"], param: "reasoning_effort")
        let enableThinking = try optionalBool(body["enable_thinking"] ?? kwargs?["enable_thinking"], param: "enable_thinking")
        let preserveThinking = try optionalBool(kwargs?["preserve_thinking"], param: "chat_template_kwargs.preserve_thinking") ?? true
        let effort: ReasoningEffort
        do {
            effort = try ReasoningEffort.resolve(reasoningEffort: effortValue, enableThinking: enableThinking)
        } catch let error as ChatTemplateError {
            throw APIError.invalidRequest(error.message, param: error.parameter)
        }

        var tools: [JSONValue] = []
        if let rawTools = body["tools"], !rawTools.isNull {
            guard let list = rawTools.arrayValue else {
                throw APIError.invalidRequest("'tools' must be an array.", param: "tools")
            }
            tools = list
        }
        var parseTools = !tools.isEmpty
        if let choice = body["tool_choice"], !choice.isNull {
            switch choice.stringValue {
            case "auto"?:
                break
            case "none"?:
                tools = []
                parseTools = false
            default:
                throw APIError.unsupported(
                    "tool_choice",
                    "tool_choice 'required' or a named function cannot be enforced yet; use 'auto' or 'none'."
                )
            }
        }

        return ChatPlan(
            messages: messages,
            options: ChatTemplateOptions(reasoningEffort: effort, preserveThinking: preserveThinking, tools: tools),
            parseTools: parseTools,
            stream: stream,
            includeUsage: includeUsage,
            maxTokens: maxTokens,
            stop: stop,
            sampling: try sampling(body, prefix: ""),
            cacheKey: try cacheKey(body),
            ignored: ignoredSampling(body)
        )
    }

    static func openAIMessage(_ value: JSONValue, index: Int, images: inout ImageReader) throws -> ChatMessage {
        let param = "messages[\(index)]"
        guard value.isObject else {
            throw APIError.invalidRequest("Each message must be an object.", param: param)
        }
        guard let roleName = value["role"]?.stringValue else {
            throw APIError.invalidRequest("Each message needs a string 'role'.", param: "\(param).role")
        }
        guard let role = ChatMessage.Role(rawValue: roleName) else {
            throw APIError.invalidRequest(
                "Unexpected message role '\(roleName)'. Supported roles are system, developer, user, assistant and tool.",
                param: "\(param).role"
            )
        }
        let content = try parts(of: value["content"], param: "\(param).content", role: role, images: &images)
        var message = ChatMessage(role: role, content: content?.text)
        if let parts = content?.parts, parts.contains(where: { if case .image = $0 { true } else { false } }) {
            message.parts = parts
        }
        if role == .assistant {
            if let reasoning = value["reasoning_content"] {
                message.reasoning = reasoningText(reasoning)
            } else if let reasoning = value["reasoning"] {
                message.reasoning = reasoningText(reasoning)
            }
            if let calls = value["tool_calls"], !calls.isNull {
                guard let list = calls.arrayValue else {
                    throw APIError.invalidRequest("'tool_calls' must be an array.", param: "\(param).tool_calls")
                }
                message.toolCalls = try list.map { try toolCall($0, param: "\(param).tool_calls") }
            }
        }
        if role == .tool, let id = value["tool_call_id"], !id.isNull {
            switch id {
            case let .string(text): message.toolCallID = text
            case let .int(number): message.toolCallID = String(number)
            default: throw APIError.invalidRequest("'tool_call_id' must be a string.", param: "\(param).tool_call_id")
            }
        }
        return message
    }

    /// Message content: a string, `null`, or a list of parts. Text parts are
    /// `{"type":"text","text":...}` (or `input_text`) or bare strings; image parts are
    /// `{"type":"image_url","image_url":{"url":...}}` (the url may also be given directly as a
    /// string) or `{"type":"input_image","image_url":...}`, base64 data URLs only, in user
    /// messages only. Audio, video and file parts are refused.
    static func parts(
        of content: JSONValue?,
        param: String,
        role: ChatMessage.Role,
        images: inout ImageReader
    ) throws -> (text: String, parts: [ChatContentPart])? {
        guard let content, !content.isNull else { return nil }
        if let text = content.stringValue { return (text, [.text(text)]) }
        guard let parts = content.arrayValue else {
            throw APIError.invalidRequest("Message content must be a string or an array of content parts.", param: param)
        }
        var text = ""
        var result: [ChatContentPart] = []
        func append(_ piece: String) {
            text += piece
            if case let .text(last)? = result.last {
                result[result.count - 1] = .text(last + piece)
            } else {
                result.append(.text(piece))
            }
        }
        for (index, part) in parts.enumerated() {
            if let piece = part.stringValue {
                append(piece)
                continue
            }
            let type = part["type"]?.stringValue
            let partParam = "\(param)[\(index)]"
            switch type {
            case "text"?, "input_text"?:
                if let piece = part["text"], !piece.isNull {
                    guard let piece = piece.stringValue else {
                        throw APIError.invalidRequest("A text part's 'text' must be a string.", param: param)
                    }
                    append(piece)
                }
            case "image_url"?, "input_image"?:
                guard role == .user else {
                    throw APIError.invalidRequest(
                        "Images are only accepted in user messages, not in \(role.rawValue) messages.",
                        param: partParam,
                        code: "unsupported_content_type"
                    )
                }
                if type == "input_image", let fileID = part["file_id"], !fileID.isNull {
                    throw APIError.invalidRequest(
                        "Image file ids are not supported: inline the image as a base64 data URL in 'image_url'.",
                        param: "\(partParam).file_id",
                        code: "unsupported_image_url"
                    )
                }
                let field = part["image_url"]
                guard let url = field?.stringValue ?? field?["url"]?.stringValue else {
                    throw APIError.invalidRequest(
                        "An image part needs 'image_url', as {\"url\": \"data:image/png;base64,...\"} or as the URL string.",
                        param: "\(partParam).image_url"
                    )
                }
                result.append(.image(try images.read(dataURL: url, param: "\(partParam).image_url")))
            case "image"?, "input_audio"?, "audio"?, "audio_url"?, "video"?, "video_url"?, "file"?:
                let hint = type == "image" ? " Send images as 'image_url' parts with a base64 data URL." : ""
                throw APIError.invalidRequest(
                    "Content parts of type '\(type!)' are not supported: this model reads text and images only.\(hint)",
                    param: param,
                    code: "unsupported_content_type"
                )
            default:
                throw APIError.invalidRequest(
                    "Unexpected content part type '\(type ?? "null")'. Supported types are text and image_url.",
                    param: param
                )
            }
        }
        return (text, result)
    }

    /// Prior reasoning, rendered like the template's `render_reasoning` macro.
    static func reasoningText(_ value: JSONValue) -> String? {
        switch value {
        case .null: return nil
        case let .string(text): return text
        case let .array(items):
            return items.map { item -> String in
                if let text = item.stringValue { return text }
                let type = item["type"]
                if item.isObject, type == nil || type == .null || type == .string("text") {
                    return item["text"]?.stringValue ?? ""
                }
                return item.templateJSON()
            }.joined()
        default:
            return value.templateJSON()
        }
    }

    static func toolCall(_ value: JSONValue, param: String) throws -> ToolCall {
        guard value.isObject else {
            throw APIError.invalidRequest("Each tool call must be an object.", param: param)
        }
        let function = value["function"]?.isObject == true ? value["function"]! : value
        guard let name = function["name"]?.stringValue else {
            throw APIError.invalidRequest("Each tool call needs a function name.", param: param)
        }
        var arguments: JSONValue = .object([])
        switch function["arguments"] {
        case nil, .null?:
            arguments = .null
        case let .string(text)?:
            // OpenAI sends arguments as a JSON string; the template reads them as a dict.
            if text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                arguments = .null
            } else if let parsed = try? JSONValue.parse(text), parsed.isObject {
                arguments = parsed
            } else {
                throw APIError.invalidRequest("Tool call arguments must be a JSON object.", param: param)
            }
        case let value? where value.isObject:
            arguments = value
        default:
            throw APIError.invalidRequest("Tool call arguments must be a JSON object.", param: param)
        }
        var id: String?
        if let rawID = value["id"] {
            switch rawID {
            case let .string(text): id = text
            case let .int(number): id = String(number)
            default: id = nil
            }
        }
        return ToolCall(id: id, name: name, arguments: arguments)
    }

    // MARK: OpenAI raw completions

    static func completionPlan(_ body: JSONValue) throws -> CompletionPlan {
        let prompt: String
        switch body["prompt"] {
        case let .string(text)?:
            prompt = text
        case let .array(items)? where items.count == 1 && items[0].stringValue != nil:
            prompt = items[0].stringValue!
        case .array?:
            throw APIError.unsupported("prompt", "Only a single prompt string is supported (no batches, no token arrays).")
        default:
            throw APIError.invalidRequest("'prompt' is required and must be a string.", param: "prompt")
        }
        try rejectUnsupported(body)
        if let echo = body["echo"], echo.boolValue == true {
            throw APIError.unsupported("echo", "'echo' is not supported.")
        }
        if let suffix = body["suffix"], !suffix.isNull {
            throw APIError.unsupported("suffix", "'suffix' is not supported.")
        }
        if let bestOf = body["best_of"], !bestOf.isNull, bestOf.intValue != 1 {
            throw APIError.unsupported("best_of", "'best_of' other than 1 is not supported.")
        }
        let (stream, includeUsage) = try streamFlags(body)
        return CompletionPlan(
            prompt: prompt,
            stream: stream,
            includeUsage: includeUsage,
            maxTokens: try tokenLimit(body, keys: ["max_tokens"]),
            stop: try stopSequences(body["stop"], param: "stop"),
            sampling: try sampling(body, prefix: ""),
            cacheKey: try cacheKey(body),
            ignored: ignoredSampling(body)
        )
    }

    // MARK: Ollama chat

    static func ollamaChatPlan(_ body: JSONValue, limits: ServerConfiguration.Limits = .init()) throws -> ChatPlan {
        guard let rawMessages = body["messages"]?.arrayValue, !rawMessages.isEmpty else {
            throw APIError.invalidRequest("'messages' is required and must be a non-empty array.", param: "messages")
        }
        var images = ImageReader(limits: limits)
        var messages: [ChatMessage] = []
        for (index, raw) in rawMessages.enumerated() {
            let param = "messages[\(index)]"
            var message = try openAIMessage(raw, index: index, images: &images)
            if let rawImages = raw["images"], !rawImages.isNull {
                guard let list = rawImages.arrayValue else {
                    throw APIError.invalidRequest("'images' must be an array of base64 strings.", param: "\(param).images")
                }
                if !list.isEmpty {
                    guard message.role == .user else {
                        throw APIError.invalidRequest(
                            "Images are only accepted in user messages, not in \(message.role.rawValue) messages.",
                            param: "\(param).images",
                            code: "unsupported_content_type"
                        )
                    }
                    let decoded = try list.enumerated().map { imageIndex, item -> ChatContentPart in
                        let itemParam = "\(param).images[\(imageIndex)]"
                        guard let text = item.stringValue else {
                            throw APIError.invalidRequest("Each image must be a base64 string.", param: itemParam)
                        }
                        return .image(try images.read(base64: text, param: itemParam))
                    }
                    // Images before the text, as Ollama renders them.
                    message.parts = decoded + (message.parts ?? [.text(message.content ?? "")])
                }
            }
            if message.role == .assistant, let thinking = raw["thinking"]?.stringValue {
                message.reasoning = thinking
            }
            if message.role == .tool, message.toolCallID == nil, let name = raw["tool_name"]?.stringValue {
                message.toolCallID = name
            }
            messages.append(message)
        }

        if let format = body["format"], !format.isNull, format != .string("") {
            throw APIError.unsupported("format", "'format' (structured output) is not supported yet.")
        }
        let options = body["options"]
        var stream = true
        if let flag = body["stream"], !flag.isNull {
            guard let value = flag.boolValue else {
                throw APIError.invalidRequest("'stream' must be a boolean.", param: "stream")
            }
            stream = value
        }
        var maxTokens: Int?
        if let limit = options?["num_predict"], !limit.isNull {
            guard let value = limit.intValue else {
                throw APIError.invalidRequest("'options.num_predict' must be an integer.", param: "options.num_predict")
            }
            maxTokens = value > 0 ? value : nil  // Ollama: -1 means no limit.
        }

        var effort: ReasoningEffort = .off
        switch body["think"] {
        case nil, .null?, .bool(false)?: effort = .off
        case .bool(true)?: effort = .high
        case let .string(level)?:
            do {
                effort = try ReasoningEffort.resolve(reasoningEffort: level, enableThinking: nil)
            } catch let error as ChatTemplateError {
                throw APIError.invalidRequest(error.message, param: "think")
            }
        default:
            throw APIError.invalidRequest("'think' must be a boolean or an effort level.", param: "think")
        }

        var tools: [JSONValue] = []
        if let rawTools = body["tools"], !rawTools.isNull {
            guard let list = rawTools.arrayValue else {
                throw APIError.invalidRequest("'tools' must be an array.", param: "tools")
            }
            tools = list
        }
        return ChatPlan(
            messages: messages,
            options: ChatTemplateOptions(reasoningEffort: effort, tools: tools),
            parseTools: !tools.isEmpty,
            stream: stream,
            includeUsage: false,
            maxTokens: maxTokens,
            stop: try stopSequences(options?["stop"], param: "options.stop"),
            sampling: try options.map { try sampling($0, prefix: "options.") } ?? SamplingRequest(),
            ignored: options.map(ignoredSampling) ?? []
        )
    }

    // MARK: Shared checks

    static func rejectUnsupported(_ body: JSONValue) throws {
        if let n = body["n"], !n.isNull, n.intValue != 1 {
            throw APIError.unsupported("n", "Only n=1 is supported.")
        }
        if let logprobs = body["logprobs"], !logprobs.isNull, logprobs != .bool(false) {
            throw APIError.unsupported("logprobs", "'logprobs' is not supported.")
        }
        if let top = body["top_logprobs"], !top.isNull {
            throw APIError.unsupported("top_logprobs", "'top_logprobs' is not supported.")
        }
        if let format = body["response_format"], !format.isNull, format["type"]?.stringValue != "text" {
            throw APIError.unsupported("response_format", "Only response_format {\"type\":\"text\"} is supported; JSON output cannot be enforced yet.")
        }
        if let bias = body["logit_bias"], !bias.isNull, bias.objectValue?.isEmpty != true {
            throw APIError.unsupported("logit_bias", "'logit_bias' is not supported.")
        }
        if let modalities = body["modalities"], !modalities.isNull, modalities != .array(["text"]) {
            throw APIError.unsupported("modalities", "Only the text modality is supported.")
        }
        if let audio = body["audio"], !audio.isNull {
            throw APIError.unsupported("audio", "Audio output is not supported.")
        }
    }

    static func streamFlags(_ body: JSONValue) throws -> (Bool, Bool) {
        var stream = false
        if let flag = body["stream"], !flag.isNull {
            guard let value = flag.boolValue else {
                throw APIError.invalidRequest("'stream' must be a boolean.", param: "stream")
            }
            stream = value
        }
        var includeUsage = false
        if let options = body["stream_options"], !options.isNull {
            guard options.isObject else {
                throw APIError.invalidRequest("'stream_options' must be an object.", param: "stream_options")
            }
            includeUsage = try optionalBool(options["include_usage"], param: "stream_options.include_usage") ?? false
        }
        return (stream, includeUsage)
    }

    static func tokenLimit(_ body: JSONValue, keys: [String]) throws -> Int? {
        for key in keys {
            guard let value = body[key], !value.isNull else { continue }
            guard let limit = value.intValue, limit >= 1 else {
                throw APIError.invalidRequest("'\(key)' must be a positive integer.", param: key)
            }
            return limit
        }
        return nil
    }

    static func stopSequences(_ value: JSONValue?, param: String) throws -> [String] {
        guard let value, !value.isNull else { return [] }
        if let text = value.stringValue { return text.isEmpty ? [] : [text] }
        guard let list = value.arrayValue else {
            throw APIError.invalidRequest("'stop' must be a string or an array of strings.", param: param)
        }
        guard list.count <= 16 else {
            throw APIError.invalidRequest("At most 16 stop sequences are supported.", param: param)
        }
        return try list.map { item in
            guard let text = item.stringValue else {
                throw APIError.invalidRequest("'stop' must be a string or an array of strings.", param: param)
            }
            return text
        }.filter { !$0.isEmpty }
    }

    static func optionalString(_ value: JSONValue?, param: String) throws -> String? {
        guard let value, !value.isNull else { return nil }
        guard let text = value.stringValue else {
            throw APIError.invalidRequest("'\(param)' must be a string.", param: param)
        }
        return text
    }

    static func optionalBool(_ value: JSONValue?, param: String) throws -> Bool? {
        guard let value, !value.isNull else { return nil }
        guard let flag = value.boolValue else {
            throw APIError.invalidRequest("'\(param)' must be a boolean.", param: param)
        }
        return flag
    }

    /// The sampling parameters of a request, checked.
    static func sampling(_ body: JSONValue, prefix: String) throws -> SamplingRequest {
        func number(_ name: String, _ range: ClosedRange<Double>) throws -> Double? {
            guard let value = body[name], !value.isNull else { return nil }
            guard let number = value.doubleValue, range.contains(number) else {
                throw APIError.invalidRequest(
                    "'\(prefix)\(name)' must be a number between \(range.lowerBound) and \(range.upperBound).",
                    param: prefix + name)
            }
            return number
        }
        func integer(_ name: String, atLeast minimum: Int) throws -> Int? {
            guard let value = body[name], !value.isNull else { return nil }
            guard let number = value.intValue, number >= minimum else {
                throw APIError.invalidRequest("'\(prefix)\(name)' must be an integer of at least \(minimum).", param: prefix + name)
            }
            return number
        }
        var request = SamplingRequest()
        request.temperature = try number("temperature", 0...2)
        request.topP = try number("top_p", 0...1)
        // Ollama's 0 and OpenAI-style clients' 0 both mean "no limit": the candidates sent back.
        if let k = try integer("top_k", atLeast: 0) { request.topK = k == 0 ? Int.max : k }
        request.presencePenalty = try number("presence_penalty", -2...2)
        if let seed = try integer("seed", atLeast: Int.min) { request.seed = UInt64(bitPattern: Int64(seed)) }
        if request.topP == 0 { request.topP = nil; request.temperature = 0 }  // nothing but the best token
        return request
    }

    /// `prompt_cache_key`, bounded: it ends up in a URL (`DELETE /v1/contexts/{key}`).
    static func cacheKey(_ body: JSONValue) throws -> String? {
        guard let key = try optionalString(body["prompt_cache_key"], param: "prompt_cache_key"), !key.isEmpty else { return nil }
        guard key.utf8.count <= 256 else {
            throw APIError.invalidRequest("'prompt_cache_key' must be at most 256 bytes long.", param: "prompt_cache_key")
        }
        return key
    }

    /// Sampling parameters that are not honoured, set to something other than their neutral value.
    static func ignoredSampling(_ body: JSONValue) -> [String] {
        let neutral: [(String, Double)] = [
            ("min_p", 0), ("frequency_penalty", 0), ("repetition_penalty", 1), ("repeat_penalty", 1),
        ]
        return neutral.compactMap { name, neutralValue in
            guard let value = body[name], !value.isNull else { return nil }
            return value.doubleValue == neutralValue ? nil : name
        }
    }
}

// MARK: Images

/// Reads the images of one request: base64 data URLs (OpenAI) or bare base64 (Ollama). Checks
/// the base64, the size, the count and the file signature; pixels are never decoded.
struct ImageReader {
    /// Accepted declared types. The bytes must also carry the signature of one of them; the
    /// image keeps the type found in the bytes (a JPEG sent as `image/png` is read as JPEG).
    static let mediaTypes = ["image/png", "image/jpeg", "image/webp", "image/gif", "image/heic"]

    let maxImages: Int
    let maxImageBytes: Int
    private(set) var count = 0

    init(limits: ServerConfiguration.Limits) {
        maxImages = limits.maxImagesPerRequest
        maxImageBytes = limits.maxImageBytes
    }

    /// An image given as a URL: only `data:<type>;base64,<data>` is accepted.
    mutating func read(dataURL url: String, param: String) throws -> PromptImage {
        let url = url.trimmingCharacters(in: .whitespacesAndNewlines)
        guard url.prefix(5).lowercased() == "data:" else {
            let scheme = url.firstIndex(of: ":").map { String(url[..<$0]).lowercased() }
            let remote = scheme == "http" || scheme == "https"
            throw APIError.invalidRequest(
                (remote ? "Remote image URLs are not supported: the server does not fetch URLs. "
                    : "Unsupported image URL\(scheme.map { " scheme '\($0)'" } ?? ""). ")
                    + "Inline the image as a base64 data URL instead, such as 'data:image/png;base64,iVBORw0...'.",
                param: param,
                code: "unsupported_image_url"
            )
        }
        guard let comma = url.firstIndex(of: ",") else {
            throw APIError.invalidRequest("The image data URL has no ',' before its data.", param: param, code: "invalid_image")
        }
        let header = url[url.index(url.startIndex, offsetBy: 5)..<comma].lowercased()
        let fields = header.split(separator: ";", omittingEmptySubsequences: false).map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        var declared = fields.first ?? ""
        if declared == "image/jpg" { declared = "image/jpeg" }
        guard Self.mediaTypes.contains(declared) else {
            throw APIError.invalidRequest(
                "Unsupported image type '\(declared)'. Supported types are \(Self.mediaTypes.joined(separator: ", ")).",
                param: param,
                code: "unsupported_image_type"
            )
        }
        guard fields.dropFirst().contains("base64") else {
            throw APIError.invalidRequest(
                "The image data URL must be base64-encoded ('data:\(declared);base64,...').",
                param: param,
                code: "invalid_image"
            )
        }
        return try read(base64: String(url[url.index(after: comma)...]), param: param, allowDataURL: false)
    }

    /// An image given as base64 (Ollama). A data URL is accepted too.
    mutating func read(base64 text: String, param: String, allowDataURL: Bool = true) throws -> PromptImage {
        if allowDataURL, text.prefix(5).lowercased() == "data:" {
            return try read(dataURL: text, param: param)
        }
        count += 1
        guard count <= maxImages else {
            throw APIError.invalidRequest(
                "Too many images: at most \(maxImages) per request.",
                param: param,
                code: "too_many_images"
            )
        }
        var cleaned = text.filter { !$0.isWhitespace }
        guard cleaned.utf8.count / 4 * 3 <= maxImageBytes + 3 else { throw tooLarge(param) }
        if cleaned.utf8.count % 4 != 0 {
            cleaned += String(repeating: "=", count: 4 - cleaned.utf8.count % 4)
        }
        guard let data = Data(base64Encoded: cleaned), !data.isEmpty else {
            throw APIError.invalidRequest("The image is not valid base64.", param: param, code: "invalid_image")
        }
        guard data.count <= maxImageBytes else { throw tooLarge(param) }
        guard let type = Self.detectType(data) else {
            throw APIError.invalidRequest(
                "The image is not a PNG, JPEG, WebP, GIF or HEIC file (unrecognized file signature).",
                param: param,
                code: "invalid_image"
            )
        }
        return PromptImage(data: data, mediaType: type)
    }

    private func tooLarge(_ param: String) -> APIError {
        APIError(
            status: 413,
            type: "invalid_request_error",
            code: "image_too_large",
            message: "The image is larger than \(maxImageBytes) bytes once decoded.",
            param: param
        )
    }

    /// The image type from the file signature, or `nil`.
    static func detectType(_ data: Data) -> String? {
        let bytes = [UInt8](data.prefix(12))
        func ascii(_ range: Range<Int>) -> String? {
            guard bytes.count >= range.upperBound else { return nil }
            return String(decoding: bytes[range], as: UTF8.self)
        }
        if bytes.starts(with: [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) { return "image/png" }
        if bytes.starts(with: [0xFF, 0xD8, 0xFF]) { return "image/jpeg" }
        if ascii(0..<6) == "GIF87a" || ascii(0..<6) == "GIF89a" { return "image/gif" }
        if ascii(0..<4) == "RIFF", ascii(8..<12) == "WEBP" { return "image/webp" }
        // HEIF container: an `ftyp` box whose major brand is a HEIC one.
        let heicBrands: Set<String> = ["heic", "heix", "heim", "heis", "hevc", "hevx", "mif1", "msf1"]
        if ascii(4..<8) == "ftyp", let brand = ascii(8..<12), heicBrands.contains(brand) { return "image/heic" }
        return nil
    }
}
