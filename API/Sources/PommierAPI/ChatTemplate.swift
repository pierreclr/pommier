import Foundation

/// One message of a conversation, already validated, independent of the wire format
/// (OpenAI or Ollama).
public struct ChatMessage: Equatable, Sendable {
    public enum Role: String, Sendable { case system, developer, user, assistant, tool }

    public var role: Role
    /// Text content; `nil` when the message had no content (`null` or absent). With images,
    /// the text parts joined.
    public var content: String?
    /// Text and images in their order, for a message that holds images; `nil` otherwise. The
    /// template renders these instead of `content` when set.
    public var parts: [ChatContentPart]?
    /// Reasoning of a previous assistant turn (`reasoning_content`, or `reasoning`).
    public var reasoning: String?
    /// Tool calls of a previous assistant turn.
    public var toolCalls: [ToolCall]
    /// For a tool result: the id of the call it answers.
    public var toolCallID: String?

    public init(
        role: Role,
        content: String?,
        reasoning: String? = nil,
        toolCalls: [ToolCall] = [],
        toolCallID: String? = nil
    ) {
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
    }

    /// A message made of text and images, in order. `content` is set to the text parts joined.
    public init(role: Role, parts: [ChatContentPart]) {
        let text = parts.map { part -> String in
            if case let .text(value) = part { return value }
            return ""
        }.joined()
        self.init(role: role, content: text)
        self.parts = parts
    }

    /// The message's images, in order.
    public var images: [PromptImage] {
        (parts ?? []).compactMap { part in
            if case let .image(image) = part { return image }
            return nil
        }
    }
}

/// A piece of message content.
public enum ChatContentPart: Equatable, Sendable {
    case text(String)
    case image(PromptImage)
}

/// A function call, either from the conversation history or parsed from the model's output.
public struct ToolCall: Equatable, Sendable {
    public var id: String?
    public var name: String
    /// The arguments, as a JSON object (key order preserved).
    public var arguments: JSONValue

    public init(id: String?, name: String, arguments: JSONValue) {
        self.id = id
        self.name = name
        self.arguments = arguments
    }
}

/// How much the model reasons before answering.
public enum ReasoningEffort: String, Sendable, CaseIterable {
    case off, low, high, xhigh

    /// Resolves the request's `reasoning_effort` and `enable_thinking` the way the Qwen 4
    /// template does, except for the default: with neither set, reasoning is off here (the
    /// template's default is `high`), so that plain chat clients get prompt answers.
    ///
    /// Accepted efforts: `off`, `low`, `high`, `xhigh`, plus the OpenAI spellings `none` (off),
    /// `minimal` (low) and `medium` (high).
    public static func resolve(reasoningEffort: String?, enableThinking: Bool?) throws -> ReasoningEffort {
        var requested: ReasoningEffort?
        if let reasoningEffort {
            switch reasoningEffort {
            case "none": requested = .off
            case "minimal": requested = .low
            case "medium": requested = .high
            default:
                guard let effort = ReasoningEffort(rawValue: reasoningEffort) else {
                    throw ChatTemplateError(
                        "Unexpected reasoning_effort '\(reasoningEffort)'. Supported values are off, low, high and xhigh (also none, minimal and medium).",
                        parameter: "reasoning_effort"
                    )
                }
                requested = effort
            }
        }
        switch enableThinking {
        case nil:
            return requested ?? .off
        case true?:
            if requested == .off {
                throw ChatTemplateError(
                    "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.",
                    parameter: "enable_thinking"
                )
            }
            return requested ?? .high
        case false?:
            if let requested, requested != .off {
                throw ChatTemplateError(
                    "Conflicting thinking settings: enable_thinking=false with reasoning_effort=\(requested.rawValue).",
                    parameter: "enable_thinking"
                )
            }
            return .off
        }
    }
}

/// Options of one rendering.
public struct ChatTemplateOptions: Sendable {
    public var reasoningEffort: ReasoningEffort
    /// Keep the reasoning of earlier assistant turns (the template's `preserve_thinking`).
    public var preserveThinking: Bool
    /// Tool definitions, as sent by the client (`{"type":"function","function":{...}}`).
    public var tools: [JSONValue]
    /// End with the opening of the assistant turn.
    public var addGenerationPrompt: Bool

    public init(
        reasoningEffort: ReasoningEffort = .off,
        preserveThinking: Bool = true,
        tools: [JSONValue] = [],
        addGenerationPrompt: Bool = true
    ) {
        self.reasoningEffort = reasoningEffort
        self.preserveThinking = preserveThinking
        self.tools = tools
        self.addGenerationPrompt = addGenerationPrompt
    }
}

/// A request the template cannot render. Reported to the client as a 400.
public struct ChatTemplateError: Error, Equatable, CustomStringConvertible {
    public var message: String
    public var parameter: String?

    public init(_ message: String, parameter: String? = nil) {
        self.message = message
        self.parameter = parameter
    }

    public var description: String { message }
}

/// The result of parsing tool calls out of generated text.
public struct ParsedToolCalls: Equatable, Sendable {
    public var calls: [ToolCall]
    /// Text found after the last call, if any (normally empty).
    public var trailingText: String
}

/// The chat format of one model family: how a conversation becomes a prompt, and how the
/// generated text is read back. Add a conforming type to support another family.
public protocol ChatTemplate: Sendable {
    /// Renders the conversation as prompt segments (control and text pieces).
    func render(_ messages: [ChatMessage], options: ChatTemplateOptions) throws -> [PromptSegment]

    /// Whether the generated text starts inside a reasoning block, for these options.
    func outputStartsInReasoning(options: ChatTemplateOptions) -> Bool

    /// The text that closes a reasoning block in the generated output.
    var reasoningEndMarker: String { get }

    /// The text that opens a tool call in the generated output.
    var toolCallStartMarker: String { get }

    /// Parses tool calls from generated text starting at `toolCallStartMarker`. Returns `nil`
    /// when the text is not a well-formed sequence of calls (it is then returned as content).
    func parseToolCalls(_ text: String, tools: [JSONValue]) -> ParsedToolCalls?
}

extension ChatTemplate {
    /// The rendered prompt as one string, for logs and golden tests.
    public func renderText(_ messages: [ChatMessage], options: ChatTemplateOptions) throws -> String {
        try render(messages, options: options).map(\.value).joined()
    }
}

/// Collects prompt segments, merging neighbours of the same kind.
struct PromptBuilder {
    private(set) var segments: [PromptSegment] = []

    mutating func control(_ value: String) { append(.control, value) }
    mutating func text(_ value: String) { append(.text, value) }

    private mutating func append(_ kind: PromptSegment.Kind, _ value: String) {
        guard !value.isEmpty else { return }
        if let last = segments.last, last.kind == kind {
            segments[segments.count - 1].value += value
        } else {
            segments.append(PromptSegment(kind, value))
        }
    }
}
