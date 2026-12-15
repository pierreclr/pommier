import Foundation

// Generation endpoints: OpenAI chat completions, OpenAI raw completions, Ollama chat.

extension PommierServer {
    // MARK: Shared plumbing

    /// Runs a generation for a streaming response: takes the model, sends the response head
    /// and `opening` at once, streams `emit`'s output, then lets `closing` write the end.
    /// A client that goes away cancels the generation; a generator failure after the head was
    /// sent is reported with `failureEvent`.
    private func stream(
        _ context: Context,
        job: CompletionJob,
        contentType: String,
        extraHeaders: [(String, String)],
        opening: Data,
        delta: @escaping (CompletionDelta) -> Data,
        closing: (CompletionOutcome) -> Data,
        failureEvent: (APIError) -> Data
    ) async throws {
        let http = context.http
        try await acquireModel()
        let head = HTTPStatus.head(
            status: 200,
            headers: [("Content-Type", contentType), ("X-Accel-Buffering", "no")] + context.headers + extraHeaders,
            contentLength: nil
        )
        do {
            try await http.write(head + opening)
        } catch {
            await gate.release()
            http.cancel()
            return
        }
        let outcome: CompletionOutcome
        do {
            outcome = try await generate(job) { piece in
                try await http.write(delta(piece))
            }
        } catch is CancellationError {
            log("generation cancelled: client went away")
            http.cancel()
            return
        } catch is HTTPConnection.Closed {
            log("generation cancelled: client went away")
            http.cancel()
            return
        } catch {
            log("generation failed: \(error)")
            try? await http.write(failureEvent(.server("Generation failed: \(error)")))
            await http.close()
            return
        }
        try? await http.write(closing(outcome))
        await http.close()
        logOutcome(outcome)
    }

    /// Runs a generation for a single JSON response.
    private func collect(_ job: CompletionJob) async throws -> CompletionOutcome {
        try await acquireModel()
        do {
            let outcome = try await generate(job) { _ in }
            logOutcome(outcome)
            return outcome
        } catch let error as CancellationError {
            log("generation cancelled: client went away")
            throw error
        } catch {
            log("generation failed: \(error)")
            throw APIError.server("Generation failed: \(error)")
        }
    }

    private func logOutcome(_ outcome: CompletionOutcome) {
        log(String(
            format: "generated prompt_tokens=%d tokens=%d finish=%@ tokens_per_s=%.1f prompt_read_s=%.2f",
            outcome.promptTokens, outcome.completionTokens, outcome.finishReason.rawValue,
            outcome.measurements.tokensPerSecond, outcome.measurements.promptReadSeconds
        ))
    }

    private static func sse(_ value: JSONValue) -> Data {
        Data("data: \(value.serialized())\n\n".utf8)
    }

    private static func randomID(_ prefix: String) -> String {
        let alphabet = Array("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        return prefix + String((0..<24).map { _ in alphabet.randomElement()! })
    }

    func usageJSON(_ outcome: CompletionOutcome) -> JSONValue {
        [
            "prompt_tokens": .int(outcome.promptTokens),
            "completion_tokens": .int(outcome.completionTokens),
            "total_tokens": .int(outcome.promptTokens + outcome.completionTokens),
            "prompt_tokens_details": ["cached_tokens": .int(outcome.cachedPromptTokens)],
            "completion_tokens_details": ["reasoning_tokens": .int(outcome.reasoningTokens)],
        ]
    }

    // MARK: POST /v1/chat/completions

    func chatCompletions(_ context: Context) async throws {
        let body = try RequestParsing.parseBody(context.request.body)
        let plan = try RequestParsing.chatPlan(body, limits: configuration.limits)
        let job = try prepare(plan)
        let id = Self.randomID("chatcmpl-")
        let created = Int(Date().timeIntervalSince1970)
        let model = configuration.model.id
        let extraHeaders = ignoredHeader(plan.ignored)

        func chunk(_ delta: JSONValue, finish: FinishReason?) -> JSONValue {
            [
                "id": .string(id),
                "object": "chat.completion.chunk",
                "created": .int(created),
                "model": .string(model),
                "choices": [[
                    "index": 0,
                    "delta": delta,
                    "logprobs": nil,
                    "finish_reason": finish.map { .string($0.rawValue) } ?? .null,
                ]],
            ]
        }

        if plan.stream {
            let includeUsage = plan.includeUsage
            try await stream(
                context,
                job: job,
                contentType: "text/event-stream",
                extraHeaders: extraHeaders,
                opening: Self.sse(chunk(["role": "assistant", "content": ""], finish: nil)),
                delta: { piece in
                    switch piece {
                    case let .reasoning(text): return Self.sse(chunk(["reasoning_content": .string(text)], finish: nil))
                    case let .content(text): return Self.sse(chunk(["content": .string(text)], finish: nil))
                    }
                },
                closing: { outcome in
                    var data = Data()
                    if !outcome.toolCalls.isEmpty {
                        let calls = outcome.toolCalls.enumerated().map { index, call -> JSONValue in
                            [
                                "index": .int(index),
                                "id": .string(call.id ?? ""),
                                "type": "function",
                                "function": ["name": .string(call.name), "arguments": .string(call.arguments.serialized())],
                            ]
                        }
                        data += Self.sse(chunk(["tool_calls": .array(calls)], finish: nil))
                    }
                    var final = chunk([:], finish: outcome.finishReason)
                    if includeUsage {
                        // OpenAI's form: usage comes in its own chunk with no choices.
                        data += Self.sse(final)
                        final = [
                            "id": .string(id), "object": "chat.completion.chunk", "created": .int(created),
                            "model": .string(model), "choices": [], "usage": self.usageJSON(outcome),
                        ]
                    } else {
                        final = final.setting("usage", self.usageJSON(outcome))
                    }
                    data += Self.sse(final.setting("pommier", self.measurementsJSON(outcome)))
                    data += Data("data: [DONE]\n\n".utf8)
                    return data
                },
                failureEvent: { error in Self.sse(error.json) }
            )
            return
        }

        let outcome = try await collect(job)
        var message: JSONValue = ["role": "assistant"]
        let hasCalls = !outcome.toolCalls.isEmpty
        message = message.setting("content", hasCalls && outcome.content.isEmpty ? .null : .string(outcome.content))
        if job.startsInReasoning {
            message = message.setting("reasoning_content", .string(outcome.reasoning))
        }
        if hasCalls {
            message = message.setting("tool_calls", .array(outcome.toolCalls.map { call in
                [
                    "id": .string(call.id ?? ""),
                    "type": "function",
                    "function": ["name": .string(call.name), "arguments": .string(call.arguments.serialized())],
                ]
            }))
        }
        let response: JSONValue = [
            "id": .string(id),
            "object": "chat.completion",
            "created": .int(created),
            "model": .string(model),
            "choices": [[
                "index": 0,
                "message": message,
                "logprobs": nil,
                "finish_reason": .string(outcome.finishReason.rawValue),
            ]],
            "usage": usageJSON(outcome),
            "pommier": measurementsJSON(outcome),
        ]
        await send(context, .json(200, response, headers: extraHeaders))
    }

    // MARK: POST /v1/completions

    func completions(_ context: Context) async throws {
        let body = try RequestParsing.parseBody(context.request.body)
        let plan = try RequestParsing.completionPlan(body)
        let ids: [Int]
        do {
            // A raw prompt is the caller's own: special-token spellings are honoured.
            ids = try tokenizer.encode(plan.prompt, allowSpecialTokens: true)
        } catch {
            throw APIError.server("Tokenization failed: \(error)")
        }
        let job = CompletionJob(
            promptTokenIDs: ids,
            maxTokens: try budget(promptTokens: ids.count, requested: plan.maxTokens),
            sampling: plan.sampling.resolved(defaults: configuration.defaultSampling),
            cacheKey: plan.cacheKey,
            stopSequences: plan.stop,
            startsInReasoning: false,
            reasoningEndMarker: template.reasoningEndMarker,
            toolCallMarker: nil,
            tools: []
        )
        let id = Self.randomID("cmpl-")
        let created = Int(Date().timeIntervalSince1970)
        let model = configuration.model.id

        func chunk(_ text: String, finish: FinishReason?) -> JSONValue {
            [
                "id": .string(id),
                "object": "text_completion",
                "created": .int(created),
                "model": .string(model),
                "choices": [[
                    "text": .string(text),
                    "index": 0,
                    "logprobs": nil,
                    "finish_reason": finish.map { .string($0.rawValue) } ?? .null,
                ]],
            ]
        }

        if plan.stream {
            let includeUsage = plan.includeUsage
            try await stream(
                context,
                job: job,
                contentType: "text/event-stream",
                extraHeaders: ignoredHeader(plan.ignored),
                opening: Data(),
                delta: { piece in
                    if case let .content(text) = piece { return Self.sse(chunk(text, finish: nil)) }
                    return Data()
                },
                closing: { outcome in
                    var data = Data()
                    var final = chunk("", finish: outcome.finishReason)
                    if includeUsage {
                        data += Self.sse(final)
                        final = [
                            "id": .string(id), "object": "text_completion", "created": .int(created),
                            "model": .string(model), "choices": [], "usage": self.usageJSON(outcome),
                        ]
                    } else {
                        final = final.setting("usage", self.usageJSON(outcome))
                    }
                    data += Self.sse(final.setting("pommier", self.measurementsJSON(outcome)))
                    data += Data("data: [DONE]\n\n".utf8)
                    return data
                },
                failureEvent: { error in Self.sse(error.json) }
            )
            return
        }
        let outcome = try await collect(job)
        let response = chunk(outcome.content, finish: outcome.finishReason)
            .setting("usage", usageJSON(outcome))
            .setting("pommier", measurementsJSON(outcome))
        await send(context, .json(200, response, headers: ignoredHeader(plan.ignored)))
    }

    // MARK: POST /api/chat (Ollama)

    func ollamaChat(_ context: Context) async throws {
        let body = try RequestParsing.parseBody(context.request.body)
        let plan = try RequestParsing.ollamaChatPlan(body, limits: configuration.limits)
        let job = try prepare(plan)
        let model = configuration.model.id
        let thinking = job.startsInReasoning

        func line(_ value: JSONValue) -> Data {
            Data((value.serialized() + "\n").utf8)
        }
        func message(content: String, thinking: String?, calls: [ToolCall]) -> JSONValue {
            var message: JSONValue = ["role": "assistant", "content": .string(content)]
            if let thinking { message = message.setting("thinking", .string(thinking)) }
            if !calls.isEmpty {
                message = message.setting("tool_calls", .array(calls.map { call in
                    ["function": ["name": .string(call.name), "arguments": call.arguments.isNull ? [:] : call.arguments]]
                }))
            }
            return message
        }
        func doneFields(_ outcome: CompletionOutcome) -> [(String, JSONValue)] {
            [
                ("done", true),
                ("done_reason", .string(outcome.finishReason == .length ? "length" : "stop")),
                ("total_duration", .int(Int(outcome.totalNanoseconds))),
                ("load_duration", 0),
                ("prompt_eval_count", .int(outcome.promptTokens)),
                ("prompt_eval_duration", .int(Int(outcome.promptReadNanoseconds))),
                ("eval_count", .int(outcome.completionTokens)),
                ("eval_duration", .int(Int(outcome.generationNanoseconds))),
                ("pommier", measurementsJSON(outcome)),
            ]
        }

        if plan.stream {
            try await stream(
                context,
                job: job,
                contentType: "application/x-ndjson",
                extraHeaders: ignoredHeader(plan.ignored),
                opening: Data(),
                delta: { piece in
                    let now = Self.iso8601(Date())
                    let content: String
                    var thought: String?
                    switch piece {
                    case let .reasoning(text): content = ""; thought = text
                    case let .content(text): content = text
                    }
                    return line([
                        "model": .string(model), "created_at": .string(now),
                        "message": message(content: content, thinking: thought, calls: []), "done": false,
                    ])
                },
                closing: { outcome in
                    var data = Data()
                    let now = Self.iso8601(Date())
                    if !outcome.toolCalls.isEmpty {
                        data += line([
                            "model": .string(model), "created_at": .string(now),
                            "message": message(content: "", thinking: nil, calls: outcome.toolCalls), "done": false,
                        ])
                    }
                    data += line(.object([
                        ("model", .string(model)), ("created_at", .string(now)),
                        ("message", message(content: "", thinking: nil, calls: [])),
                    ] + doneFields(outcome)))
                    return data
                },
                failureEvent: { error in line(["error": .string(error.message)]) }
            )
            return
        }
        let outcome = try await collect(job)
        let response = JSONValue.object([
            ("model", .string(model)),
            ("created_at", .string(Self.iso8601(Date()))),
            ("message", message(content: outcome.content, thinking: thinking ? outcome.reasoning : nil, calls: outcome.toolCalls)),
        ] + doneFields(outcome))
        await send(context, .json(200, response, headers: ignoredHeader(plan.ignored)))
    }
}
