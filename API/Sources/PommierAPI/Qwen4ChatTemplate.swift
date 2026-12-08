import Foundation

/// The Qwen 4 chat format, reproduced from the model's `chat_template.jinja`: system and
/// developer messages, user messages with images in place, assistant history with or without
/// reasoning, tool definitions, tool calls and tool results (with the template's reordering of
/// tool results by call id).
///
/// An image renders as `imagePlaceholder`, one `<|image_pad|>` per image; the generator
/// expands it (see `GenerationRequest`). Not covered: video and audio parts (the API rejects
/// them before rendering), and the template's `add_vision_id` option (off by default).
public struct Qwen4ChatTemplate: ChatTemplate {
    public init() {}

    /// Control tokens standing for one image.
    public static let imagePlaceholder = "<|vision_start|><|image_pad|><|vision_end|>"

    public var reasoningEndMarker: String { "</think>" }
    public var toolCallStartMarker: String { "<tool_call>" }

    public func outputStartsInReasoning(options: ChatTemplateOptions) -> Bool {
        options.reasoningEffort != .off
    }

    public func render(_ messages: [ChatMessage], options: ChatTemplateOptions) throws -> [PromptSegment] {
        let effort = options.reasoningEffort
        var out = PromptBuilder()

        out.control("<|im_start|>system\nReasoning effort is set to \(effort.rawValue).")
        if !options.tools.isEmpty {
            out.control("\n\n")
            try renderTools(options.tools, into: &out)
        }
        out.control("<|im_end|>\n")

        let ordered = Self.reorderToolResults(messages)

        // Without preserve_thinking, reasoning survives only on and after the last user turn.
        var lastUser = -1
        if !options.preserveThinking {
            lastUser = ordered.lastIndex(where: { $0.role == .user }) ?? -1
        }

        for (index, message) in ordered.enumerated() {
            switch message.role {
            case .system, .developer, .user:
                let role = message.role == .user ? "user" : "system"
                out.control("<|im_start|>\(role)\n")
                if let parts = message.parts {
                    for part in parts {
                        switch part {
                        case let .text(text): out.text(text)
                        case .image: out.control(Self.imagePlaceholder)
                        }
                    }
                } else {
                    out.text(message.content ?? "")
                }
                out.control("<|im_end|>\n")
            case .assistant:
                let reasoning: String
                if !options.preserveThinking && index < lastUser {
                    reasoning = ""
                } else {
                    reasoning = Self.trim(message.reasoning ?? "")
                }
                let content = Self.trim(message.content ?? "")
                out.control("<|im_start|>assistant\n<think>")
                if effort == .off && reasoning.isEmpty {
                    out.control("</think>")
                } else {
                    out.text(reasoning)
                    out.control("</think>")
                }
                out.text(content)
                for call in message.toolCalls {
                    try renderToolCall(call, into: &out)
                }
                out.control("<|im_end|>")
                out.control("\n")
            case .tool:
                out.control("<|im_start|>tool\n")
                out.text(message.content ?? "")
                out.control("\n<|im_end|>\n")
            }
        }

        if options.addGenerationPrompt {
            out.control("<|im_start|>assistant\n<think>")
            if effort == .off {
                out.control("</think>")
            }
        }
        return out.segments
    }

    // MARK: Tools

    private func renderTools(_ tools: [JSONValue], into out: inout PromptBuilder) throws {
        out.control("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
        for tool in tools {
            guard tool.isObject else {
                throw ChatTemplateError("Unexpected tool spec \(tool.serialized()). Expected a function schema dict.", parameter: "tools")
            }
            let normalized: JSONValue
            if tool["type"] == .string("function"), tool["function"] != nil {
                normalized = tool
            } else if let function = tool["function"] {
                normalized = .object([("type", "function"), ("function", function)])
            } else {
                normalized = .object([("type", "function"), ("function", tool)])
            }
            out.text(normalized.templateJSON())
            out.control("\n")
        }
        out.control("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
        out.control("<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>")
    }

    private func renderToolCall(_ call: ToolCall, into out: inout PromptBuilder) throws {
        out.control("<tool_call>\n<function=")
        out.text(call.name)
        out.control(">\n")
        switch call.arguments {
        case let .object(pairs):
            for (name, value) in pairs {
                out.control("<parameter=")
                out.text(name)
                out.control(">\n")
                if case let .string(text) = value {
                    out.text(text)
                } else {
                    out.text(value.templateJSON())
                }
                out.control("\n</parameter>\n")
            }
        case .null:
            break
        case let .string(text) where Self.trim(text).isEmpty:
            break
        default:
            throw ChatTemplateError("Unexpected argument types. Expected dict.", parameter: "messages")
        }
        out.control("</function>\n</tool_call>")
    }

    /// Sorts each run of consecutive tool results by the position of their call in the
    /// preceding assistant message, but only when every result names a call of that message.
    /// Otherwise the run keeps its order. (Content is always text here.)
    static func reorderToolResults(_ messages: [ChatMessage]) -> [ChatMessage] {
        var result: [ChatMessage] = []
        var callIDs: [String] = []
        var pending: [(position: Int?, message: ChatMessage)] = []
        var unresolved = false

        func flush() {
            if !unresolved {
                pending = pending.enumerated()
                    .sorted { ($0.element.position ?? 0, $0.offset) < ($1.element.position ?? 0, $1.offset) }
                    .map(\.element)
            }
            result += pending.map(\.message)
            pending = []
            unresolved = false
        }

        for message in messages {
            if message.role != .tool {
                flush()
                if message.role == .assistant {
                    callIDs = message.toolCalls.compactMap(\.id)
                }
                result.append(message)
            } else {
                var position: Int?
                if let id = message.toolCallID {
                    position = callIDs.firstIndex(of: id)
                }
                if position == nil { unresolved = true }
                pending.append((position, message))
            }
        }
        flush()
        return result
    }

    static func trim(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: Reading tool calls back

    /// Parses `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`
    /// blocks. Parameter values are strings when the tool's schema says so, otherwise JSON when
    /// they parse as JSON, otherwise strings.
    public func parseToolCalls(_ text: String, tools: [JSONValue]) -> ParsedToolCalls? {
        var rest = Substring(text)
        var calls: [ToolCall] = []

        func skipWhitespace() {
            rest = rest.drop(while: { $0.isWhitespace })
        }
        func consume(_ token: String) -> Bool {
            guard rest.hasPrefix(token) else { return false }
            rest = rest.dropFirst(token.count)
            return true
        }
        func take(until terminator: String) -> Substring? {
            guard let range = rest.range(of: terminator) else { return nil }
            let value = rest[rest.startIndex..<range.lowerBound]
            rest = rest[range.upperBound...]
            return value
        }

        while true {
            skipWhitespace()
            guard consume("<tool_call>") else { break }
            skipWhitespace()
            guard consume("<function="), let name = take(until: ">") else { return nil }
            let functionName = String(name).trimmingCharacters(in: .whitespaces)
            guard !functionName.isEmpty else { return nil }
            let schema = Self.parameterTypes(of: functionName, in: tools)
            var arguments: [(String, JSONValue)] = []
            while true {
                skipWhitespace()
                if consume("</function>") { break }
                guard consume("<parameter="), let parameterName = take(until: ">"),
                      var value = take(until: "</parameter>")
                else { return nil }
                if value.hasPrefix("\n") { value = value.dropFirst() }
                if value.hasSuffix("\n") { value = value.dropLast() }
                let key = String(parameterName)
                arguments.append((key, Self.convert(String(value), type: schema[key])))
            }
            skipWhitespace()
            guard consume("</tool_call>") else { return nil }
            calls.append(ToolCall(id: nil, name: functionName, arguments: .object(arguments)))
        }
        guard !calls.isEmpty else { return nil }
        return ParsedToolCalls(calls: calls, trailingText: String(rest).trimmingCharacters(in: .whitespacesAndNewlines))
    }

    private static func parameterTypes(of name: String, in tools: [JSONValue]) -> [String: String] {
        for tool in tools {
            let function = tool["function"] ?? tool
            guard function["name"]?.stringValue == name else { continue }
            var types: [String: String] = [:]
            for (key, schema) in function["parameters"]?["properties"]?.objectValue ?? [] {
                if let type = schema["type"]?.stringValue { types[key] = type }
            }
            return types
        }
        return [:]
    }

    private static func convert(_ value: String, type: String?) -> JSONValue {
        if type == "string" { return .string(value) }
        if let parsed = try? JSONValue.parse(value) { return parsed }
        return .string(value)
    }
}
