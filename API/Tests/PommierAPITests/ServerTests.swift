import XCTest
@testable import PommierAPI

/// Integration tests over loopback, with the scripted generator.
final class ServerTests: XCTestCase {
    var servers: [PommierServer] = []

    override func tearDown() {
        servers.forEach { $0.stop() }
        servers = []
    }

    let tokenizer = FakeTokenizer(pieces: ["Hel", "lo", " wor", "ld", "Hello", " world", "Let", " me", " think", "Answer", "."])

    func start(
        _ text: String,
        delay: Duration = .zero,
        configure: (inout ServerConfiguration) -> Void = { _ in }
    ) async throws -> (UInt16, ScriptedGenerator) {
        let ids = try tokenizer.encode(text, allowSpecialTokens: true)
        return try await start(script: ids, delay: delay, configure: configure)
    }

    func start(
        script: [Int],
        delay: Duration = .zero,
        configure: (inout ServerConfiguration) -> Void = { _ in }
    ) async throws -> (UInt16, ScriptedGenerator) {
        var configuration = ServerConfiguration(model: ModelDescriptor(id: "test-model", contextLength: 4096))
        configuration.port = 0
        configure(&configuration)
        let generator = ScriptedGenerator(script: script, delay: delay)
        let server = PommierServer(configuration: configuration, generator: generator, tokenizer: tokenizer)
        servers.append(server)
        let port = try await server.start()
        return (port, generator)
    }

    let hello = #"{"model":"x","messages":[{"role":"user","content":"Hi"}]}"#

    func streamBody(_ extra: String = "") -> String {
        #"{"model":"x","stream":true,"messages":[{"role":"user","content":"Hi"}]"# + extra + "}"
    }

    func content(of events: [JSONValue], key: String = "content") -> String {
        events.compactMap { $0["choices"]?.arrayValue?.first?["delta"]?[key]?.stringValue }.joined()
    }

    // MARK: Chat completions

    func testNonStreamingCompletion() async throws {
        let (port, generator) = try await start("Hello world")
        let response = try await postJSON(port: port, path: "/v1/chat/completions", hello)
        XCTAssertEqual(response.status, 200)
        XCTAssertEqual(response.headers["content-type"], "application/json")
        let json = try XCTUnwrap(response.json)
        XCTAssertEqual(json["object"], "chat.completion")
        XCTAssertEqual(json["model"], "test-model")
        let choice = try XCTUnwrap(json["choices"]?.arrayValue?.first)
        XCTAssertEqual(choice["message"]?["content"], "Hello world")
        XCTAssertEqual(choice["message"]?["role"], "assistant")
        XCTAssertNil(choice["message"]?["reasoning_content"])
        XCTAssertEqual(choice["finish_reason"], "stop")
        XCTAssertEqual(json["usage"]?["completion_tokens"], 2)
        let promptTokens = try XCTUnwrap(json["usage"]?["prompt_tokens"]?.intValue)
        XCTAssertEqual(promptTokens, generator.requests.first?.promptTokenIDs.count)
        XCTAssertEqual(json["pommier"]?["devices"]?.arrayValue?.count, 2)
        // The prompt the generator received is the rendered template.
        let prompt = try tokenizer.decode(generator.requests[0].promptTokenIDs)
        XCTAssertEqual(prompt, "system\nReasoning effort is set to off.\nuser\nHi\nassistant\n<think></think>")
    }

    func testStreamingFraming() async throws {
        let (port, _) = try await start("Hello world")
        let response = try await postJSON(port: port, path: "/v1/chat/completions", streamBody())
        XCTAssertEqual(response.status, 200)
        XCTAssertEqual(response.headers["content-type"], "text/event-stream")
        XCTAssertNil(response.headers["content-length"])
        let text = response.text
        XCTAssertTrue(text.hasSuffix("data: [DONE]\n\n"))
        let rawEvents = text.components(separatedBy: "\n\n").filter { !$0.isEmpty }
        XCTAssertTrue(rawEvents.allSatisfy { $0.hasPrefix("data: ") && !$0.dropFirst(6).contains("\n") })
        let events = response.events
        XCTAssertEqual(events.first?["choices"]?.arrayValue?.first?["delta"]?["role"], "assistant")
        XCTAssertEqual(content(of: events), "Hello world")
        let last = try XCTUnwrap(events.last)
        XCTAssertEqual(last["choices"]?.arrayValue?.first?["finish_reason"], "stop")
        XCTAssertEqual(last["usage"]?["completion_tokens"], 2)
        XCTAssertNotNil(last["pommier"]?["tokens_per_second"])
        XCTAssertTrue(events.dropLast().allSatisfy { $0["choices"]?.arrayValue?.first?["finish_reason"] == .null })
        XCTAssertTrue(events.allSatisfy { $0["object"] == "chat.completion.chunk" && $0["id"] == events[0]["id"] })
    }

    func testStreamingIncludeUsageChunk() async throws {
        let (port, _) = try await start("Hello")
        let response = try await postJSON(port: port, path: "/v1/chat/completions", streamBody(#","stream_options":{"include_usage":true}"#))
        let events = response.events
        let finish = events[events.count - 2]
        XCTAssertEqual(finish["choices"]?.arrayValue?.first?["finish_reason"], "stop")
        XCTAssertNil(finish["usage"])
        let usage = try XCTUnwrap(events.last)
        XCTAssertEqual(usage["choices"], .array([]))
        XCTAssertEqual(usage["usage"]?["completion_tokens"], 1)
        XCTAssertNotNil(usage["pommier"])
    }

    func testStopSequenceAcrossTokenBoundaries() async throws {
        // Tokens: "Hel" "lo" " wor" "ld"; the stop "lo wo" spans three of them.
        let (port, generator) = try await start(script: [2000, 2001, 2002, 2003, 2002, 2003], delay: .milliseconds(5))
        let response = try await postJSON(port: port, path: "/v1/chat/completions", streamBody(#","stop":["xyz","lo wo"]"#))
        let events = response.events
        XCTAssertEqual(content(of: events), "Hel")
        XCTAssertFalse(response.text.contains("lo wo"))
        XCTAssertEqual(events.last?["choices"]?.arrayValue?.first?["finish_reason"], "stop")
        let awaited1 = await eventually { generator.cancellations == 1 && generator.active == 0 }
        XCTAssertTrue(awaited1)

        let single = try await postJSON(port: port, path: "/v1/chat/completions", #"{"messages":[{"role":"user","content":"Hi"}],"stop":"ld"}"#)
        XCTAssertEqual(single.json?["choices"]?.arrayValue?.first?["message"]?["content"], "Hello wor")
    }

    func testMultiByteCharactersSplitAcrossTokens() async throws {
        let text = "café 🍎 ok"
        let (port, _) = try await start(script: Array(text.utf8).map(Int.init))
        let response = try await postJSON(port: port, path: "/v1/chat/completions", streamBody())
        let pieces = response.events.compactMap { $0["choices"]?.arrayValue?.first?["delta"]?["content"]?.stringValue }
        XCTAssertFalse(pieces.contains { $0.contains("\u{FFFD}") })
        XCTAssertEqual(pieces.joined(), text)

        // A stop sequence made of a multi-byte character.
        let stopped = try await postJSON(port: port, path: "/v1/chat/completions",
                                         #"{"messages":[{"role":"user","content":"Hi"}],"stop":"🍎"}"#)
        XCTAssertEqual(stopped.json?["choices"]?.arrayValue?.first?["message"]?["content"], "café ")
    }

    func testMaxTokens() async throws {
        let (port, generator) = try await start("Hello world Hello world")
        let response = try await postJSON(port: port, path: "/v1/chat/completions",
                                          #"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":3}"#)
        let json = try XCTUnwrap(response.json)
        XCTAssertEqual(json["choices"]?.arrayValue?.first?["finish_reason"], "length")
        XCTAssertEqual(json["usage"]?["completion_tokens"], 3)
        XCTAssertEqual(json["choices"]?.arrayValue?.first?["message"]?["content"], "Hello world ")
        XCTAssertEqual(generator.requests.last?.maxTokens, 3)

        let newer = try await postJSON(port: port, path: "/v1/chat/completions",
                                       #"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":9,"max_completion_tokens":1}"#)
        XCTAssertEqual(newer.json?["usage"]?["completion_tokens"], 1)
        XCTAssertEqual(newer.json?["choices"]?.arrayValue?.first?["message"]?["content"], "Hello")
    }

    func testClientDisconnectCancelsGeneration() async throws {
        let (port, generator) = try await start(script: Array(repeating: 2004, count: 400), delay: .milliseconds(20))
        let client = try RawClient(port: port)
        let body = streamBody()
        let received = await Task.detached {
            client.send("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(body.utf8.count)\r\n\r\n\(body)")
            return String(decoding: client.read(until: "\"content\":\"Hello\""), as: UTF8.self)
        }.value
        XCTAssertTrue(received.contains("Hello"))
        XCTAssertEqual(generator.active, 1)
        let closedAt = Date()
        client.close()
        let awaited2 = await eventually(timeout: 2) { generator.active == 0 }
        XCTAssertTrue(awaited2)
        XCTAssertLessThan(Date().timeIntervalSince(closedAt), 1.0)
        XCTAssertEqual(generator.cancellations, 1)
        XCTAssertEqual(generator.completions, 0)
        // The model is free again.
        let next = try await postJSON(port: port, path: "/v1/chat/completions", #"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2}"#)
        XCTAssertEqual(next.status, 200)
    }

    func testOneGenerationAtATimeWithBoundedQueue() async throws {
        let (port, generator) = try await start(script: Array(repeating: 2004, count: 15), delay: .milliseconds(20)) {
            $0.maxQueuedRequests = 1
            $0.retryAfterSeconds = 3
        }
        let first = Task { try await postJSON(port: port, path: "/v1/chat/completions", self.hello) }
        let awaited3 = await eventually { generator.active == 1 }
        XCTAssertTrue(awaited3)
        let second = Task { try await postJSON(port: port, path: "/v1/chat/completions", self.hello) }
        try await Task.sleep(for: .milliseconds(100))
        // Health answers at once while the model is busy, and shows one request waiting.
        let health = try await rawRequest(port: port, path: "/health")
        XCTAssertEqual(health.json?["busy"], true)
        XCTAssertEqual(health.json?["waiting"], 1)
        let third = try await postJSON(port: port, path: "/v1/chat/completions", hello)
        XCTAssertEqual(third.status, 429)
        XCTAssertEqual(third.headers["retry-after"], "3")
        XCTAssertEqual(third.json?["error"]?["code"], "server_busy")
        let results = try await [first.value, second.value]
        XCTAssertEqual(results.map(\.status), [200, 200])
        XCTAssertEqual(generator.maxActive, 1)
        XCTAssertEqual(generator.requests.count, 2)
    }

    func testTwoGenerationsAtOnceWhenTwoArePermitted() async throws {
        let (port, generator) = try await start(script: Array(repeating: 2004, count: 15), delay: .milliseconds(20)) {
            $0.maxConcurrentGenerations = 2
            $0.maxQueuedRequests = 1
            $0.retryAfterSeconds = 3
        }
        let first = Task { try await postJSON(port: port, path: "/v1/chat/completions", self.hello) }
        let second = Task { try await postJSON(port: port, path: "/v1/chat/completions", self.hello) }
        // Both run together: neither waits for the other.
        let together = await eventually { generator.active == 2 }
        XCTAssertTrue(together)
        let third = Task { try await postJSON(port: port, path: "/v1/chat/completions", self.hello) }
        try await Task.sleep(for: .milliseconds(100))
        let health = try await rawRequest(port: port, path: "/health")
        XCTAssertEqual(health.json?["busy"], true)
        XCTAssertEqual(health.json?["running"], 2)
        XCTAssertEqual(health.json?["waiting"], 1)
        // Two running and one in line: one more is refused.
        let fourth = try await postJSON(port: port, path: "/v1/chat/completions", hello)
        XCTAssertEqual(fourth.status, 429)
        XCTAssertEqual(fourth.headers["retry-after"], "3")
        let results = try await [first.value, second.value, third.value]
        XCTAssertEqual(results.map(\.status), [200, 200, 200])
        XCTAssertEqual(generator.maxActive, 2)
        XCTAssertEqual(generator.requests.count, 3)
    }

    func testReasoningSplit() async throws {
        let (port, _) = try await start("Let me think.</think>\n\nAnswer.")
        let body = #"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high"}"#
        let response = try await postJSON(port: port, path: "/v1/chat/completions", body)
        let message = try XCTUnwrap(response.json?["choices"]?.arrayValue?.first?["message"])
        XCTAssertEqual(message["reasoning_content"], "Let me think.")
        XCTAssertEqual(message["content"], "Answer.")
        XCTAssertEqual(response.json?["usage"]?["completion_tokens_details"]?["reasoning_tokens"], 5)

        let streamed = try await postJSON(port: port, path: "/v1/chat/completions",
                                          streamBody(#","chat_template_kwargs":{"enable_thinking":true}"#))
        XCTAssertEqual(content(of: streamed.events, key: "reasoning_content"), "Let me think.")
        XCTAssertEqual(content(of: streamed.events), "Answer.")

        let conflict = try await postJSON(port: port, path: "/v1/chat/completions",
                                          #"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high","enable_thinking":false}"#)
        XCTAssertEqual(conflict.status, 400)
        XCTAssertEqual(conflict.json?["error"]?["param"], "enable_thinking")
    }

    func testToolCallsInResponse() async throws {
        let output = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"
        let (port, _) = try await start(output)
        let body = #"{"messages":[{"role":"user","content":"Weather?"}],"tools":["# + ChatTemplateTests.weatherTool + "]"
        let response = try await postJSON(port: port, path: "/v1/chat/completions", body + "}")
        let choice = try XCTUnwrap(response.json?["choices"]?.arrayValue?.first)
        XCTAssertEqual(choice["finish_reason"], "tool_calls")
        XCTAssertEqual(choice["message"]?["content"], .null)
        let call = try XCTUnwrap(choice["message"]?["tool_calls"]?.arrayValue?.first)
        XCTAssertEqual(call["type"], "function")
        XCTAssertEqual(call["function"]?["name"], "get_weather")
        XCTAssertEqual(call["function"]?["arguments"], #"{"city":"Paris","days":2}"#)
        XCTAssertTrue(call["id"]?.stringValue?.hasPrefix("call_") == true)

        let streamed = try await postJSON(port: port, path: "/v1/chat/completions", body + #","stream":true}"#)
        XCTAssertEqual(content(of: streamed.events), "")
        let callChunk = streamed.events.first { $0["choices"]?.arrayValue?.first?["delta"]?["tool_calls"] != nil }
        XCTAssertEqual(callChunk?["choices"]?.arrayValue?.first?["delta"]?["tool_calls"]?.arrayValue?.first?["function"]?["name"], "get_weather")
        XCTAssertEqual(streamed.events.last?["choices"]?.arrayValue?.first?["finish_reason"], "tool_calls")

        // tool_choice "required" cannot be enforced: refused.
        let required = try await postJSON(port: port, path: "/v1/chat/completions", body + #","tool_choice":"required"}"#)
        XCTAssertEqual(required.status, 400)
        XCTAssertEqual(required.json?["error"]?["param"], "tool_choice")
    }

    func testParameterPolicy() async throws {
        let (port, _) = try await start("Hello")
        for (extra, param) in [(#""n":2"#, "n"), (#""logprobs":true"#, "logprobs"),
                               (#""response_format":{"type":"json_object"}"#, "response_format"),
                               (#""logit_bias":{"1":5}"#, "logit_bias")] {
            let response = try await postJSON(port: port, path: "/v1/chat/completions",
                                              #"{"messages":[{"role":"user","content":"Hi"}],"# + extra + "}")
            XCTAssertEqual(response.status, 400, extra)
            XCTAssertEqual(response.json?["error"]?["param"]?.stringValue, param)
            XCTAssertEqual(response.json?["error"]?["type"], "invalid_request_error")
        }
        let accepted = try await postJSON(port: port, path: "/v1/chat/completions",
                                          #"{"messages":[{"role":"user","content":"Hi"}],"temperature":0.7,"top_p":1,"seed":4,"n":1,"user":"u","repetition_penalty":1.1}"#)
        XCTAssertEqual(accepted.status, 200)
        XCTAssertEqual(accepted.headers["x-pommier-ignored"], "repetition_penalty")
        let greedy = try await postJSON(port: port, path: "/v1/chat/completions",
                                        #"{"messages":[{"role":"user","content":"Hi"}],"temperature":0}"#)
        XCTAssertNil(greedy.headers["x-pommier-ignored"])
        let tooHot = try await postJSON(port: port, path: "/v1/chat/completions",
                                        #"{"messages":[{"role":"user","content":"Hi"}],"temperature":9}"#)
        XCTAssertEqual(tooHot.status, 400)
        XCTAssertEqual(tooHot.json?["error"]?["param"]?.stringValue, "temperature")
    }

    func testSamplingParametersReachTheGenerator() throws {
        let defaults = Sampling(temperature: 0.7, topP: 0.8, topK: 20)
        let body = try RequestParsing.parseBody(Data(#"{"temperature":0.2,"top_k":0,"seed":-1}"#.utf8))
        let chosen = try RequestParsing.sampling(body, prefix: "").resolved(defaults: defaults)
        XCTAssertEqual(chosen, Sampling(temperature: 0.2, topP: 0.8, topK: .max, seed: .max))
        let none = try RequestParsing.sampling(try RequestParsing.parseBody(Data("{}".utf8)), prefix: "")
        XCTAssertEqual(none.resolved(defaults: defaults), defaults)
    }

    func testGeneratorFailureMidStream() async throws {
        var configuration = ServerConfiguration(model: ModelDescriptor(id: "m"))
        configuration.port = 0
        let generator = ScriptedGenerator(script: [2004, 2004, 2004])
        generator.failure = POSIXError(.EIO)
        generator.failAfter = 1
        let server = PommierServer(configuration: configuration, generator: generator, tokenizer: tokenizer)
        servers.append(server)
        let port = try await server.start()
        let streamed = try await postJSON(port: port, path: "/v1/chat/completions", streamBody())
        XCTAssertEqual(streamed.status, 200)
        XCTAssertEqual(streamed.events.last?["error"]?["type"], "server_error")
        XCTAssertFalse(streamed.text.contains("[DONE]"))
        let plain = try await postJSON(port: port, path: "/v1/chat/completions", hello)
        XCTAssertEqual(plain.status, 500)
    }

    func testContextLengthExceeded() async throws {
        let (port, _) = try await start("Hello") { $0.model.contextLength = 20 }
        let response = try await postJSON(port: port, path: "/v1/chat/completions",
                                          #"{"messages":[{"role":"user","content":"This prompt is far too long for twenty tokens."}]}"#)
        XCTAssertEqual(response.status, 400)
        XCTAssertEqual(response.json?["error"]?["code"], "context_length_exceeded")
    }

    // MARK: Kept contexts

    func testCachedTokensAreReported() async throws {
        let (port, generator) = try await start("Hello world")
        // A generator that says nothing of it: nothing was kept.
        let plain = try await postJSON(port: port, path: "/v1/chat/completions", hello)
        XCTAssertEqual(plain.json?["usage"]?["prompt_tokens_details"]?["cached_tokens"], 0)
        generator.cachedPromptTokens = 5
        let response = try await postJSON(port: port, path: "/v1/chat/completions", hello)
        XCTAssertEqual(response.json?["usage"]?["prompt_tokens_details"]?["cached_tokens"], 5)
        let stream = try await postJSON(port: port, path: "/v1/chat/completions", streamBody(#","stream_options":{"include_usage":true}"#))
        let usage = try XCTUnwrap(stream.events.last?["usage"])
        XCTAssertEqual(usage["prompt_tokens_details"]?["cached_tokens"], 5)
        XCTAssertNotNil(usage["prompt_tokens"]?.intValue)
    }

    func testPromptCacheKeyReachesTheGenerator() async throws {
        let (port, generator) = try await start("Hello")
        let keyed = #"{"prompt_cache_key":"agent-1","messages":[{"role":"user","content":"Hi"}]}"#
        let response = try await postJSON(port: port, path: "/v1/chat/completions", keyed)
        XCTAssertEqual(response.status, 200)
        _ = try await postJSON(port: port, path: "/v1/chat/completions", hello)
        XCTAssertEqual(generator.requests.map(\.cacheKey), ["agent-1", nil])
        let wrong = try await postJSON(port: port, path: "/v1/chat/completions", #"{"prompt_cache_key":7,"messages":[{"role":"user","content":"Hi"}]}"#)
        XCTAssertEqual(wrong.status, 400)
        XCTAssertEqual(wrong.json?["error"]?["param"], "prompt_cache_key")
    }

    func testReleasingContexts() async throws {
        let (port, generator) = try await start("Hello")
        generator.contextLimit = 16
        for key in ["agent-1", "agent 2", "agent-3"] {
            let body = #"{"prompt_cache_key":"\#(key)","messages":[{"role":"user","content":"Hi"}]}"#
            let response = try await postJSON(port: port, path: "/v1/chat/completions", body)
            XCTAssertEqual(response.status, 200)
        }
        let before = try await rawRequest(port: port, path: "/health")
        XCTAssertEqual(before.json?["contexts"], 3)
        // The key is percent-decoded.
        let one = try await rawRequest(port: port, method: "DELETE", path: "/v1/contexts/agent%202")
        XCTAssertEqual(one.status, 200)
        XCTAssertEqual(one.json?["released"], 1)
        XCTAssertEqual(generator.keptKeys, ["agent-1", "agent-3"])
        let unknown = try await rawRequest(port: port, method: "DELETE", path: "/v1/contexts/nobody")
        XCTAssertEqual(unknown.status, 200)
        XCTAssertEqual(unknown.json?["released"], 0)
        let all = try await rawRequest(port: port, method: "DELETE", path: "/v1/contexts")
        XCTAssertEqual(all.status, 200)
        XCTAssertEqual(all.json?["released"], 2)
        XCTAssertEqual(generator.keptKeys, [])
        let after = try await rawRequest(port: port, path: "/health")
        XCTAssertEqual(after.json?["contexts"], 0)
        let wrongMethod = try await rawRequest(port: port, path: "/v1/contexts")
        XCTAssertEqual(wrongMethod.status, 405)
        XCTAssertEqual(wrongMethod.headers["allow"], "DELETE")
    }

    func testReleasingContextsNeedsTheAPIKey() async throws {
        let (port, _) = try await start("Hello") { $0.apiKey = "secret" }
        let refused = try await rawRequest(port: port, method: "DELETE", path: "/v1/contexts")
        XCTAssertEqual(refused.status, 401)
        let allowed = try await rawRequest(port: port, method: "DELETE", path: "/v1/contexts", headers: ["Authorization": "Bearer secret"])
        XCTAssertEqual(allowed.status, 200)
    }

    func testHealthShowsCapacityAndContexts() async throws {
        let (port, generator) = try await start("Hello") { $0.maxConcurrentGenerations = 3 }
        // A generator that keeps no context: the capacity only.
        let plain = try await rawRequest(port: port, path: "/health")
        XCTAssertEqual(plain.json?["capacity"], 3)
        XCTAssertEqual(plain.json?["running"], 0)
        XCTAssertEqual(plain.json?["waiting"], 0)
        XCTAssertNil(plain.json?["contexts"])
        XCTAssertNil(plain.json?["max_contexts"])
        generator.contextLimit = 16
        let health = try await rawRequest(port: port, path: "/health")
        XCTAssertEqual(health.json?["contexts"], 0)
        XCTAssertEqual(health.json?["max_contexts"], 16)
    }

    // MARK: Other endpoints

    func testModelsAndHealth() async throws {
        let (port, _) = try await start("Hello")
        let models = try await rawRequest(port: port, path: "/v1/models")
        XCTAssertEqual(models.json?["object"], "list")
        XCTAssertEqual(models.json?["data"]?.arrayValue?.first?["id"], "test-model")
        let one = try await rawRequest(port: port, path: "/v1/models/test-model")
        XCTAssertEqual(one.json?["id"], "test-model")
        XCTAssertEqual(one.json?["context_length"], 4096)
        let missing = try await rawRequest(port: port, path: "/v1/models/other")
        XCTAssertEqual(missing.status, 404)
        XCTAssertEqual(missing.json?["error"]?["code"], "model_not_found")
        let health = try await rawRequest(port: port, path: "/health?verbose=1")
        XCTAssertEqual(health.json?["status"], "ok")
    }

    func testRawCompletions() async throws {
        let (port, generator) = try await start("Hello world")
        let response = try await postJSON(port: port, path: "/v1/completions", #"{"prompt":"<|im_start|>Say","max_tokens":5}"#)
        XCTAssertEqual(response.json?["object"], "text_completion")
        XCTAssertEqual(response.json?["choices"]?.arrayValue?.first?["text"], "Hello world")
        XCTAssertEqual(generator.requests.last?.promptTokenIDs.first, FakeTokenizer.imStart)
        let streamed = try await postJSON(port: port, path: "/v1/completions", #"{"prompt":"Say","stream":true}"#)
        let text = streamed.events.compactMap { $0["choices"]?.arrayValue?.first?["text"]?.stringValue }.joined()
        XCTAssertEqual(text, "Hello world")
        XCTAssertTrue(streamed.text.hasSuffix("data: [DONE]\n\n"))
    }

    func testOllamaEndpoints() async throws {
        let (port, _) = try await start("Hello world")
        let version = try await rawRequest(port: port, path: "/api/version")
        XCTAssertNotNil(version.json?["version"]?.stringValue)
        let tags = try await rawRequest(port: port, path: "/api/tags")
        XCTAssertEqual(tags.json?["models"]?.arrayValue?.first?["name"], "test-model")
        XCTAssertEqual(tags.json?["models"]?.arrayValue?.first?["details"]?["family"], "qwen4")
        let show = try await postJSON(port: port, path: "/api/show", #"{"model":"test-model"}"#)
        XCTAssertEqual(show.json?["capabilities"], ["completion", "tools", "thinking"])

        let streamed = try await postJSON(port: port, path: "/api/chat", #"{"model":"test-model","messages":[{"role":"user","content":"Hi"}]}"#)
        XCTAssertEqual(streamed.headers["content-type"], "application/x-ndjson")
        let lines = streamed.text.split(separator: "\n").map { try? JSONValue.parse(String($0)) }
        XCTAssertTrue(lines.allSatisfy { $0 != nil })
        XCTAssertEqual(lines.compactMap { $0?["message"]?["content"]?.stringValue }.joined(), "Hello world")
        let done = try XCTUnwrap(lines.last ?? nil)
        XCTAssertEqual(done["done"], true)
        XCTAssertEqual(done["done_reason"], "stop")
        XCTAssertEqual(done["eval_count"], 2)
        XCTAssertTrue(lines.dropLast().allSatisfy { $0?["done"] == false })

        let single = try await postJSON(port: port, path: "/api/chat",
                                        #"{"model":"m","stream":false,"options":{"num_predict":1},"messages":[{"role":"user","content":"Hi"}]}"#)
        XCTAssertEqual(single.json?["message"]?["content"], "Hello")
        XCTAssertEqual(single.json?["done_reason"], "length")

        let bad = try await postJSON(port: port, path: "/api/chat", #"{"messages":"no"}"#)
        XCTAssertEqual(bad.status, 400)
        XCTAssertNotNil(bad.json?["error"]?.stringValue)  // Ollama's error shape.
    }

    func testTestPageServedAndDisabled() async throws {
        let (port, _) = try await start("Hello")
        let page = try await rawRequest(port: port, path: "/")
        XCTAssertEqual(page.status, 200)
        XCTAssertEqual(page.headers["content-type"], "text/html; charset=utf-8")
        XCTAssertTrue(page.text.contains("<title>Pommier</title>"))
        XCTAssertFalse(page.text.contains("src=\"http"))
        XCTAssertNotNil(page.headers["content-security-policy"])

        let (otherPort, _) = try await start("Hello") { $0.testPageEnabled = false }
        let disabled = try await rawRequest(port: otherPort, path: "/")
        XCTAssertFalse(disabled.text.contains("<html"))
    }

    // MARK: Robustness

    func testMalformedAndOversizedRequests() async throws {
        let (port, _) = try await start("Hello") {
            $0.limits.maxHeaderBytes = 1024
            $0.limits.maxBodyBytes = 2048
        }
        func raw(_ text: String) async throws -> RawResponse {
            let client = try RawClient(port: port)
            defer { client.close() }
            return await Task.detached {
                client.send(text)
                return RawResponse(client.readAll())
            }.value
        }
        let awaited4 = try await raw("NONSENSE\r\n\r\n").status
        XCTAssertEqual(awaited4, 400)
        let awaited5 = try await raw("GET / HTTP/2.0\r\nHost: x\r\n\r\n").status
        XCTAssertEqual(awaited5, 505)
        let awaited6 = try await raw("GET / HTTP/1.1\r\n\r\n").status
        XCTAssertEqual(awaited6, 400)  // No Host.
        let awaited7 = try await raw("GET / HTTP/1.1\r\nHost: localhost\r\nBad Header: x\r\n\r\n").status
        XCTAssertEqual(awaited7, 400)
        let awaited8 = try await raw("GET / HTTP/1.1\r\nHost: localhost\r\nX-Big: \(String(repeating: "a", count: 2000))\r\n\r\n").status
        XCTAssertEqual(awaited8, 431)
        let awaited9 = try await raw("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999\r\n\r\n").status
        XCTAssertEqual(awaited9, 413)
        let awaited10 = try await raw("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n").status
        XCTAssertEqual(awaited10, 400)
        let awaited11 = try await raw("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n").status
        XCTAssertEqual(awaited11, 501)

        let invalidJSON = try await postJSON(port: port, path: "/v1/chat/completions", "{nope")
        XCTAssertEqual(invalidJSON.status, 400)
        XCTAssertEqual(invalidJSON.json?["error"]?["type"], "invalid_request_error")
        let noMessages = try await postJSON(port: port, path: "/v1/chat/completions", "{}")
        XCTAssertEqual(noMessages.json?["error"]?["param"], "messages")
        let badRole = try await postJSON(port: port, path: "/v1/chat/completions", #"{"messages":[{"role":"wizard","content":"x"}]}"#)
        XCTAssertEqual(badRole.status, 400)
        let awaited12 = try await rawRequest(port: port, path: "/nowhere").status
        XCTAssertEqual(awaited12, 404)
        let wrongMethod = try await rawRequest(port: port, path: "/v1/chat/completions")
        XCTAssertEqual(wrongMethod.status, 405)
        XCTAssertEqual(wrongMethod.headers["allow"], "POST")
    }

    func testExpectContinue() async throws {
        let (port, _) = try await start("Hello")
        let client = try RawClient(port: port)
        defer { client.close() }
        let body = hello
        let response = await Task.detached { () -> (String, RawResponse) in
            client.send("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: \(body.utf8.count)\r\n\r\n")
            let interim = String(decoding: client.read(until: "\r\n\r\n"), as: UTF8.self)
            client.send(body)
            return (interim, RawResponse(client.readAll()))
        }.value
        XCTAssertEqual(response.0, "HTTP/1.1 100 Continue\r\n\r\n")
        XCTAssertEqual(response.1.status, 200)
    }

    func testIdleConnectionIsDropped() async throws {
        let (port, _) = try await start("Hello") { $0.limits.idleTimeout = 0.3 }
        let client = try RawClient(port: port)
        defer { client.close() }
        let started = Date()
        let data = await Task.detached { client.readAll() }.value
        XCTAssertTrue(data.isEmpty)
        XCTAssertLessThan(Date().timeIntervalSince(started), 3)
        // A slow but steady client within the request timeout is still served.
        let response = try await rawRequest(port: port, path: "/health")
        XCTAssertEqual(response.status, 200)
    }

    // MARK: Security

    func testAPIKey() async throws {
        let (port, _) = try await start("Hello") { $0.apiKey = "secret-key" }
        let missing = try await postJSON(port: port, path: "/v1/chat/completions", hello)
        XCTAssertEqual(missing.status, 401)
        XCTAssertEqual(missing.json?["error"]?["code"], "invalid_api_key")
        XCTAssertEqual(missing.headers["www-authenticate"], "Bearer")
        let wrong = try await postJSON(port: port, path: "/v1/chat/completions", hello, headers: ["Authorization": "Bearer secret-kez"])
        XCTAssertEqual(wrong.status, 401)
        let right = try await postJSON(port: port, path: "/v1/chat/completions", hello, headers: ["Authorization": "Bearer secret-key"])
        XCTAssertEqual(right.status, 200)
        let awaited13 = try await rawRequest(port: port, path: "/v1/models").status
        XCTAssertEqual(awaited13, 401)
        let awaited14 = try await rawRequest(port: port, path: "/api/tags").status
        XCTAssertEqual(awaited14, 401)
        let awaited15 = try await rawRequest(port: port, path: "/health").status
        XCTAssertEqual(awaited15, 200)

        let (openPort, _) = try await start("Hello")
        let anyKey = try await rawRequest(port: openPort, path: "/v1/models", headers: ["Authorization": "Bearer whatever"])
        XCTAssertEqual(anyKey.status, 200)
        XCTAssertTrue(PommierServer.constantTimeEquals("abc", "abc"))
        XCTAssertFalse(PommierServer.constantTimeEquals("abc", "abcd"))
    }

    func testCORSOffByDefault() async throws {
        let (port, generator) = try await start("Hello")
        let foreign = try await postJSON(port: port, path: "/v1/chat/completions", hello, headers: ["Origin": "https://evil.example"])
        XCTAssertEqual(foreign.status, 403)
        XCTAssertNil(foreign.headers["access-control-allow-origin"])
        XCTAssertTrue(generator.requests.isEmpty)  // Nothing was generated.
        let preflight = try await rawRequest(port: port, method: "OPTIONS", path: "/v1/chat/completions",
                                             headers: ["Origin": "https://evil.example", "Access-Control-Request-Method": "POST"])
        XCTAssertNil(preflight.headers["access-control-allow-origin"])
        // The built-in page is same-origin and works.
        let sameOrigin = try await postJSON(port: port, path: "/v1/chat/completions", hello, headers: ["Origin": "http://127.0.0.1:\(port)"])
        XCTAssertEqual(sameOrigin.status, 200)
        XCTAssertNil(sameOrigin.headers["access-control-allow-origin"])
    }

    func testCORSAllowedOrigins() async throws {
        let (port, _) = try await start("Hello") { $0.allowedOrigins = ["https://tool.example"] }
        let preflight = try await rawRequest(port: port, method: "OPTIONS", path: "/v1/chat/completions", headers: [
            "Origin": "https://tool.example", "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization, content-type",
        ])
        XCTAssertEqual(preflight.status, 204)
        XCTAssertEqual(preflight.headers["access-control-allow-origin"], "https://tool.example")
        XCTAssertEqual(preflight.headers["access-control-allow-headers"], "authorization, content-type")
        let allowed = try await postJSON(port: port, path: "/v1/chat/completions", hello, headers: ["Origin": "https://tool.example"])
        XCTAssertEqual(allowed.status, 200)
        XCTAssertEqual(allowed.headers["access-control-allow-origin"], "https://tool.example")
        XCTAssertEqual(allowed.headers["vary"], "Origin")
        let other = try await postJSON(port: port, path: "/v1/chat/completions", hello, headers: ["Origin": "https://other.example"])
        XCTAssertEqual(other.status, 403)
    }

    func testDNSRebindingHostRefused() async throws {
        let (port, _) = try await start("Hello")
        let client = try RawClient(port: port)
        defer { client.close() }
        let response = await Task.detached {
            client.send("GET /v1/models HTTP/1.1\r\nHost: attacker.example:\(port)\r\n\r\n")
            return RawResponse(client.readAll())
        }.value
        XCTAssertEqual(response.status, 421)
    }
}
