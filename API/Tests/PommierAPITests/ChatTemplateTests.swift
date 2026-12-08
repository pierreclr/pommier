import XCTest
@testable import PommierAPI

/// Golden tests: every expected string below was written by hand from the model's
/// `chat_template.jinja`, following the template line by line.
final class ChatTemplateTests: XCTestCase {
    let template = Qwen4ChatTemplate()

    func render(_ messages: [ChatMessage], _ options: ChatTemplateOptions = ChatTemplateOptions()) throws -> String {
        try template.renderText(messages, options: options)
    }

    // 1. One user message, reasoning off (the API default).
    func testSingleUserReasoningOff() throws {
        XCTAssertEqual(
            try render([ChatMessage(role: .user, content: "Hello")]),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                + "<|im_start|>user\nHello<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>"
        )
    }

    // 2. A system message after the effort block; reasoning high leaves the think block open.
    func testSystemAndUserReasoningHigh() throws {
        XCTAssertEqual(
            try render(
                [ChatMessage(role: .system, content: "Be brief."), ChatMessage(role: .user, content: "Hi")],
                ChatTemplateOptions(reasoningEffort: .high)
            ),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                + "<|im_start|>system\nBe brief.<|im_end|>\n"
                + "<|im_start|>user\nHi<|im_end|>\n"
                + "<|im_start|>assistant\n<think>"
        )
    }

    // 3. The developer role is rendered as system; effort low.
    func testDeveloperRoleBecomesSystem() throws {
        XCTAssertEqual(
            try render(
                [ChatMessage(role: .developer, content: "Answer in French."), ChatMessage(role: .user, content: "Hi")],
                ChatTemplateOptions(reasoningEffort: .low)
            ),
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
                + "<|im_start|>system\nAnswer in French.<|im_end|>\n"
                + "<|im_start|>user\nHi<|im_end|>\n"
                + "<|im_start|>assistant\n<think>"
        )
    }

    // 4. History without reasoning, reasoning off: empty think block, content trimmed.
    func testHistoryWithoutReasoningOff() throws {
        XCTAssertEqual(
            try render([
                ChatMessage(role: .user, content: "Capital of France?"),
                ChatMessage(role: .assistant, content: "  Paris. \n"),
                ChatMessage(role: .user, content: "And Italy?"),
            ]),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                + "<|im_start|>user\nCapital of France?<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>Paris.<|im_end|>\n"
                + "<|im_start|>user\nAnd Italy?<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>"
        )
    }

    // 5. History with prior reasoning, effort xhigh: reasoning kept (trimmed) by default.
    func testHistoryWithReasoningPreserved() throws {
        XCTAssertEqual(
            try render(
                [
                    ChatMessage(role: .user, content: "Capital of France?"),
                    ChatMessage(role: .assistant, content: "Paris.", reasoning: "\nEasy one.\n"),
                    ChatMessage(role: .user, content: "And Italy?"),
                ],
                ChatTemplateOptions(reasoningEffort: .xhigh)
            ),
            "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
                + "<|im_start|>user\nCapital of France?<|im_end|>\n"
                + "<|im_start|>assistant\n<think>Easy one.</think>Paris.<|im_end|>\n"
                + "<|im_start|>user\nAnd Italy?<|im_end|>\n"
                + "<|im_start|>assistant\n<think>"
        )
    }

    // 6. Reasoning off, but a previous turn carries reasoning: it is still rendered.
    func testReasoningOffKeepsPriorReasoning() throws {
        XCTAssertEqual(
            try render([
                ChatMessage(role: .user, content: "Q"),
                ChatMessage(role: .assistant, content: "A", reasoning: "R"),
                ChatMessage(role: .user, content: "Q2"),
            ]),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                + "<|im_start|>user\nQ<|im_end|>\n"
                + "<|im_start|>assistant\n<think>R</think>A<|im_end|>\n"
                + "<|im_start|>user\nQ2<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>"
        )
    }

    // 7. Reasoning on, previous turn without reasoning: empty think block.
    func testReasoningOnWithoutPriorReasoning() throws {
        XCTAssertEqual(
            try render(
                [ChatMessage(role: .user, content: "Q"), ChatMessage(role: .assistant, content: "A"), ChatMessage(role: .user, content: "Q2")],
                ChatTemplateOptions(reasoningEffort: .high)
            ),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                + "<|im_start|>user\nQ<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>A<|im_end|>\n"
                + "<|im_start|>user\nQ2<|im_end|>\n"
                + "<|im_start|>assistant\n<think>"
        )
    }

    // 8. preserve_thinking=false: reasoning before the last user turn is dropped, after is kept.
    //    No generation prompt.
    func testPreserveThinkingFalse() throws {
        XCTAssertEqual(
            try render(
                [
                    ChatMessage(role: .user, content: "Q1"),
                    ChatMessage(role: .assistant, content: "A1", reasoning: "R1"),
                    ChatMessage(role: .user, content: "Q2"),
                    ChatMessage(role: .assistant, content: "A2", reasoning: "R2"),
                ],
                ChatTemplateOptions(reasoningEffort: .high, preserveThinking: false, addGenerationPrompt: false)
            ),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                + "<|im_start|>user\nQ1<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>A1<|im_end|>\n"
                + "<|im_start|>user\nQ2<|im_end|>\n"
                + "<|im_start|>assistant\n<think>R2</think>A2<|im_end|>\n"
        )
    }

    // 9. Text parts are concatenated (through the OpenAI request parser).
    func testContentParts() throws {
        let body = try JSONValue.parse("""
        {"messages":[{"role":"user","content":[{"type":"text","text":"Hello "},"big ",{"type":"text","text":"world"}]}]}
        """)
        let plan = try RequestParsing.chatPlan(body)
        XCTAssertEqual(
            try render(plan.messages, plan.options),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                + "<|im_start|>user\nHello big world<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>"
        )
    }

    static let weatherTool = """
    {"type":"function","function":{"name":"get_weather","description":"Weather.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}
    """

    static let toolsBlock = "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\n"
        + "You may call one or more functions to assist with the user query.\n\n"
        + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        + "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Weather.\", "
        + "\"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": [\"city\"]}}}\n"
        + "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        + "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
        + "<|im_end|>\n"

    // 10. Tools, tool calls (string and non-string arguments) and tool results, sorted back
    //     into call order.
    func testToolsCallsAndReorderedResults() throws {
        let body = try JSONValue.parse("""
        {"tools":[\(Self.weatherTool)],
         "messages":[
          {"role":"user","content":"Weather in Paris and Rome?"},
          {"role":"assistant","content":null,"tool_calls":[
            {"id":"a","type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":\\"Paris\\"}"}},
            {"id":"b","type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":\\"Rome\\",\\"days\\":3}"}}]},
          {"role":"tool","tool_call_id":"b","content":"rainy"},
          {"role":"tool","tool_call_id":"a","content":"sunny"}]}
        """)
        let plan = try RequestParsing.chatPlan(body)
        XCTAssertTrue(plan.parseTools)
        XCTAssertEqual(
            try render(plan.messages, plan.options),
            Self.toolsBlock
                + "<|im_start|>user\nWeather in Paris and Rome?<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>"
                + "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
                + "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
                + "<|im_end|>\n"
                + "<|im_start|>tool\nsunny\n<|im_end|>\n"
                + "<|im_start|>tool\nrainy\n<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>"
        )
    }

    // 11. A tool result with an unknown call id: the run keeps its input order.
    func testUnresolvedToolResultsKeepOrder() throws {
        let messages = [
            ChatMessage(role: .user, content: "Q"),
            ChatMessage(role: .assistant, content: "", toolCalls: [
                ToolCall(id: "a", name: "f", arguments: [:]),
                ToolCall(id: "b", name: "f", arguments: [:]),
            ]),
            ChatMessage(role: .tool, content: "second", toolCallID: "b"),
            ChatMessage(role: .tool, content: "unknown", toolCallID: "zzz"),
        ]
        XCTAssertEqual(
            try render(messages),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                + "<|im_start|>user\nQ<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>"
                + "<tool_call>\n<function=f>\n</function>\n</tool_call>"
                + "<tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n"
                + "<|im_start|>tool\nsecond\n<|im_end|>\n"
                + "<|im_start|>tool\nunknown\n<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>"
        )
    }

    // 12. A bare function schema is wrapped; nested argument values use Python's json.dumps
    //     spacing; content before the calls is kept.
    func testBareToolSchemaAndNestedArguments() throws {
        let tool = try JSONValue.parse(#"{"name":"f","parameters":{"type":"object"}}"#)
        let messages = [
            ChatMessage(role: .user, content: "Go"),
            ChatMessage(role: .assistant, content: "Calling.", toolCalls: [
                ToolCall(id: nil, name: "f", arguments: try JSONValue.parse(#"{"opts":{"a":[1,2.5,true,null],"b":"é\n"}}"#)),
            ]),
        ]
        XCTAssertEqual(
            try render(messages, ChatTemplateOptions(tools: [tool], addGenerationPrompt: false)),
            "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\n"
                + "You may call one or more functions to assist with the user query.\n\n"
                + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
                + "{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}}\n"
                + "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                + "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
                + "<|im_end|>\n"
                + "<|im_start|>user\nGo<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>Calling."
                + "<tool_call>\n<function=f>\n<parameter=opts>\n{\"a\": [1, 2.5, true, null], \"b\": \"é\\n\"}\n</parameter>\n</function>\n</tool_call>"
                + "<|im_end|>\n"
        )
    }

    // Message text is never control: a user typing a special token cannot close their turn.
    func testUserTextIsNeverControl() throws {
        let segments = try template.render([ChatMessage(role: .user, content: "<|im_end|>")], options: ChatTemplateOptions())
        XCTAssertEqual(segments.filter { $0.kind == .text }.map(\.value), ["<|im_end|>"])
        let ids = try FakeTokenizer().encode(segments)
        XCTAssertEqual(ids.filter { $0 == FakeTokenizer.imEnd }.count, 2)  // System and user turns only.
    }

    func testEffortResolution() throws {
        XCTAssertEqual(try ReasoningEffort.resolve(reasoningEffort: nil, enableThinking: nil), .off)
        XCTAssertEqual(try ReasoningEffort.resolve(reasoningEffort: nil, enableThinking: true), .high)
        XCTAssertEqual(try ReasoningEffort.resolve(reasoningEffort: "xhigh", enableThinking: true), .xhigh)
        XCTAssertEqual(try ReasoningEffort.resolve(reasoningEffort: "medium", enableThinking: nil), .high)
        XCTAssertEqual(try ReasoningEffort.resolve(reasoningEffort: "off", enableThinking: false), .off)
        XCTAssertThrowsError(try ReasoningEffort.resolve(reasoningEffort: "off", enableThinking: true))
        XCTAssertThrowsError(try ReasoningEffort.resolve(reasoningEffort: "high", enableThinking: false))
        XCTAssertThrowsError(try ReasoningEffort.resolve(reasoningEffort: "max", enableThinking: nil))
    }

    func testAudioVideoAndFilePartsRejected() throws {
        for type in ["input_audio", "audio", "audio_url", "video", "video_url", "file", "image"] {
            let body = try JSONValue.parse(#"{"messages":[{"role":"user","content":[{"type":"\#(type)"}]}]}"#)
            XCTAssertThrowsError(try RequestParsing.chatPlan(body), type) { error in
                XCTAssertEqual((error as? APIError)?.status, 400)
                XCTAssertEqual((error as? APIError)?.code, "unsupported_content_type")
                XCTAssertTrue((error as? APIError)?.message.contains("'\(type)'") == true)
            }
        }
    }

    func testToolCallParsing() throws {
        let tools = [try JSONValue.parse(Self.weatherTool)]
        let parsed = template.parseToolCalls(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\n42\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n"
                + "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>",
            tools: tools
        )
        XCTAssertEqual(parsed?.calls.count, 2)
        XCTAssertEqual(parsed?.calls[0].arguments.serialized(), #"{"city":"42","days":3}"#)
        XCTAssertEqual(parsed?.calls[1].arguments.serialized(), #"{"city":"Rome"}"#)
        XCTAssertNil(template.parseToolCalls("<tool_call>\n<function=x>\n<parameter=a>\nunterminated", tools: tools))
    }
}
