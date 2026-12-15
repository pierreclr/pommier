import Foundation

/// Why a generation ended, in OpenAI's vocabulary.
public enum FinishReason: String, Sendable {
    case stop
    case length
    case toolCalls = "tool_calls"
}

/// One generation, ready to run.
struct CompletionJob: Sendable {
    var promptTokenIDs: [Int]
    var images: [PromptImage] = []
    var maxTokens: Int
    var sampling: Sampling = .greedy
    /// The request's `prompt_cache_key`, if any.
    var cacheKey: String?
    var stopSequences: [String]
    var startsInReasoning: Bool
    var reasoningEndMarker: String
    /// Set when tool calls should be parsed from the output.
    var toolCallMarker: String?
    var tools: [JSONValue]
}

/// A piece of text released to the client.
enum CompletionDelta: Equatable, Sendable {
    case reasoning(String)
    case content(String)
}

struct CompletionOutcome: Sendable {
    var finishReason: FinishReason
    var content: String
    var reasoning: String
    var toolCalls: [ToolCall]
    var promptTokens: Int
    /// Prompt tokens the generator did not read again (a kept context).
    var cachedPromptTokens: Int
    var completionTokens: Int
    var reasoningTokens: Int
    var measurements: GenerationMeasurements
    var promptReadNanoseconds: UInt64
    var generationNanoseconds: UInt64
    var totalNanoseconds: UInt64
}

/// Runs one generation: drives the generator, decodes, splits reasoning from content, applies
/// stop sequences and extracts tool calls. `emit` receives text as soon as it is safe to show;
/// if `emit` throws (client gone), generation stops and the error propagates.
struct CompletionEngine {
    let generator: TextGenerating
    let tokenizer: Tokenizing
    let template: ChatTemplate

    func run(
        _ job: CompletionJob,
        emit: (CompletionDelta) async throws -> Void
    ) async throws -> CompletionOutcome {
        let stopIDs = tokenizer.stopTokenIDs
        let stream = generator.generate(
            GenerationRequest(promptTokenIDs: job.promptTokenIDs, maxTokens: job.maxTokens, stopTokenIDs: stopIDs, images: job.images,
                              sampling: job.sampling, cacheKey: job.cacheKey)
        )

        var decoder = IncrementalDecoder()
        var splitter = ReasoningSplitter(startsInReasoning: job.startsInReasoning, marker: job.reasoningEndMarker)
        var stopper = StopSequenceMatcher(stops: job.stopSequences)
        var holdback = job.toolCallMarker.map { ToolCallHoldback(marker: $0) }

        var content = ""
        var reasoning = ""
        var generated = 0
        var reasoningTokens = 0
        var reported: GenerationMeasurements?
        var sawStopToken = false
        var stopSequenceHit = false

        let clock = ContinuousClock()
        let started = clock.now
        var firstTokenAt: ContinuousClock.Instant?
        var lastTokenAt = started

        func route(_ channel: OutputChannel, _ text: String) async throws {
            switch channel {
            case .reasoning:
                guard !text.isEmpty else { return }
                reasoning += text
                try await emit(.reasoning(text))
            case .content:
                var released = stopper.feed(text)
                if holdback != nil { released = holdback!.feed(released) }
                if !released.isEmpty {
                    content += released
                    try await emit(.content(released))
                }
                if stopper.stopped { stopSequenceHit = true }
            }
        }

        func process(_ text: String) async throws {
            guard !text.isEmpty, !stopSequenceHit else { return }
            for (channel, piece) in splitter.feed(text) {
                try await route(channel, piece)
                if stopSequenceHit { return }
            }
        }

        loop: for try await event in stream {
            switch event {
            case let .measurements(measurements):
                reported = measurements
            case let .token(id):
                // Past a stop token or the limit, a well-behaved generator only sends its final
                // measurements; any further token means it ignores the limits: stop it.
                if sawStopToken || generated >= job.maxTokens { break loop }
                let now = clock.now
                if firstTokenAt == nil { firstTokenAt = now }
                lastTokenAt = now
                if stopIDs.contains(id) {
                    sawStopToken = true
                    continue
                }
                generated += 1
                if splitter.inReasoning { reasoningTokens += 1 }
                try await process(try decoder.append(id, tokenizer: tokenizer))
                if stopSequenceHit { break loop }
            }
        }
        try Task.checkCancellation()

        var finish: FinishReason = (sawStopToken || stopSequenceHit || generated < job.maxTokens) ? .stop : .length
        var toolCalls: [ToolCall] = []
        if !stopSequenceHit {
            try await process(try decoder.flush(tokenizer: tokenizer))
        }
        if !stopSequenceHit {
            for (channel, piece) in splitter.flush() { try await route(channel, piece) }
            try await route(.content, stopper.flush())
        }
        if var pendingHoldback = holdback {
            let pending = pendingHoldback.flushPending()
            if !pending.isEmpty {
                content += pending
                try await emit(.content(pending))
            }
            if pendingHoldback.capturing {
                if let parsed = template.parseToolCalls(pendingHoldback.captured, tools: job.tools) {
                    toolCalls = parsed.calls.enumerated().map { index, call in
                        var call = call
                        call.id = Self.callID(index)
                        return call
                    }
                    if !parsed.trailingText.isEmpty {
                        content += parsed.trailingText
                        try await emit(.content(parsed.trailingText))
                    }
                    if finish == .stop { finish = .toolCalls }
                } else {
                    content += pendingHoldback.captured
                    try await emit(.content(pendingHoldback.captured))
                }
            }
            holdback = pendingHoldback
        }

        let ended = clock.now
        let first = firstTokenAt ?? ended
        let measurements = reported ?? Self.fallbackMeasurements(
            readSeconds: Self.seconds(first - started),
            generationSeconds: Self.seconds(lastTokenAt - first),
            tokens: generated
        )
        return CompletionOutcome(
            finishReason: finish,
            content: content,
            reasoning: reasoning,
            toolCalls: toolCalls,
            // The generator's count includes expanded image placeholders.
            promptTokens: measurements.promptTokens ?? job.promptTokenIDs.count,
            cachedPromptTokens: measurements.cachedPromptTokens ?? 0,
            completionTokens: generated,
            reasoningTokens: reasoningTokens,
            measurements: measurements,
            promptReadNanoseconds: Self.nanoseconds(first - started),
            generationNanoseconds: Self.nanoseconds(ended - first),
            totalNanoseconds: Self.nanoseconds(ended - started)
        )
    }

    /// Measured by the server when the generator reported nothing: wall-clock time to the first
    /// token, and speed over the following tokens. No per-device timings.
    static func fallbackMeasurements(readSeconds: Double, generationSeconds: Double, tokens: Int) -> GenerationMeasurements {
        let speed = tokens > 1 && generationSeconds > 0 ? Double(tokens - 1) / generationSeconds : 0
        return GenerationMeasurements(promptReadSeconds: readSeconds, tokensPerSecond: speed)
    }

    static func callID(_ index: Int) -> String {
        let alphabet = Array("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        let random = String((0..<20).map { _ in alphabet.randomElement()! })
        return "call_\(random)\(index)"
    }

    static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }

    static func nanoseconds(_ duration: Duration) -> UInt64 {
        UInt64(max(0, seconds(duration) * 1e9))
    }
}

/// Serves up to `permits` generation requests at once (one by default), the others in arrival
/// order. While the permits are taken, up to `maxWaiting` more requests wait in line; beyond
/// that, `acquire` fails with `GateFull` and the client gets 429 with `Retry-After`. A waiting
/// request whose client disconnects leaves the line.
actor GenerationGate {
    struct GateFull: Error {}

    private let maxWaiting: Int
    private var permits: Int
    private var running = 0
    private var waiters: [(id: UInt64, continuation: CheckedContinuation<Void, Error>)] = []
    private var nextID: UInt64 = 0

    init(maxWaiting: Int, permits: Int = 1) {
        self.maxWaiting = max(0, maxWaiting)
        self.permits = max(1, permits)
    }

    /// Every permit is taken: a new request waits.
    var isBusy: Bool { running >= permits }
    var inFlight: Int { running }
    var waiting: Int { waiters.count }

    /// `permits`: how many requests may run at once from now on, when the generator knows (the
    /// pipeline can hold more or fewer conversations after a new placement); `nil` keeps it.
    func acquire(permits new: Int? = nil) async throws {
        if let new, new != permits {
            permits = max(1, new)
            admit()
        }
        if running < permits, waiters.isEmpty {
            running += 1
            return
        }
        guard waiters.count < maxWaiting else { throw GateFull() }
        nextID += 1
        let id = nextID
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                waiters.append((id, continuation))
            }
        } onCancel: {
            Task { await self.leave(id) }
        }
    }

    func release() {
        running = max(0, running - 1)
        admit()
    }

    /// The freed permits pass directly to the next in line.
    private func admit() {
        while running < permits, !waiters.isEmpty {
            running += 1
            waiters.removeFirst().continuation.resume()
        }
    }

    private func leave(_ id: UInt64) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        waiters.remove(at: index).continuation.resume(throwing: CancellationError())
    }
}
