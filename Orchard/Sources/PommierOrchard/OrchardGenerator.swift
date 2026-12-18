import Foundation
import PommierAPI
import PommierCore
import PommierMesh

/// Why the orchard cannot generate right now.
public struct OrchardUnavailable: Error, CustomStringConvertible, LocalizedError {
    public var reason: String
    public init(_ reason: String) { self.reason = reason }
    public var description: String { "the orchard cannot answer: \(reason)" }
    public var errorDescription: String? { description }
}

/// What one generation measured, for the snapshot.
public struct GenerationOutcome: Sendable {
    public var promptTokens: Int
    /// Of which the slot already held, and that were not read again.
    public var cachedPromptTokens: Int
    public var promptSeconds: Double
    public var generatedTokens: Int
    public var decodeSteps: Int
    public var decodeSeconds: Double
    /// Mean compute per generated token, per device.
    public var millisecondsPerToken: [DeviceID: Double]
    /// Network time of each generated token (round trip minus compute), milliseconds.
    public var networkMilliseconds: [Double]
    /// DEVELOPMENT (MTP drafts): drafts sent with a pass, and those that held.
    public var draftsSent = 0
    public var draftsHeld = 0

    /// Tokens after the first per second (a pass gives two tokens when its draft holds).
    public var tokensPerSecond: Double { decodeSeconds > 0 ? Double(max(0, generatedTokens - 1)) / decodeSeconds : 0 }
}

/// The API server's generator: runs requests through the orchard's pipeline, each in a
/// conversation slot of its own for as long as it lasts (the server lets in as many at once as
/// `concurrentGenerations` says), drawing each token among the last stage's candidates as the
/// request's sampling says, and stops promptly when the client goes away.
///
/// The session keeps more slots than it lets generate at once: a conversation that is not
/// generating stays in its slot, so that its next turn reads only what is new. The slot of a new
/// request, never one that is generating:
/// 1. the idle slot last used with the request's `prompt_cache_key`, if it has one;
/// 2. else the idle slot whose conversation is the longest start of the prompt;
/// 3. else an idle slot that holds nothing;
/// 4. else the idle slot used least recently, whose conversation is overwritten; but not the
///    slot the new conversation would copy its start from, when another idle slot can be taken.
public final class OrchardGenerator: TextGenerating, @unchecked Sendable {
    /// The session to use now, or the reason there is none (paused, stopped).
    private let session: @Sendable () async -> Result<ServingSession, OrchardUnavailable>
    /// Conversations the pipeline can hold at once now.
    private let capacity: @Sendable () async -> Int
    private let deviceName: @Sendable (DeviceID) -> String
    private let finished: @Sendable (Result<GenerationOutcome, Error>) -> Void
    private let slotLock = NSLock()
    private var slots: [SlotState] = []
    /// The session `slots` describes: another session starts from stages that hold nothing.
    private var slotSession: ObjectIdentifier?

    /// What the generator knows of one conversation slot.
    private struct SlotState {
        /// A request is reading or generating in it.
        var generating = false
        /// It is being reset on the stages.
        var releasing = false
        /// A request has read into it since it was last released: the stages hold its caches.
        var held = false
        /// The `prompt_cache_key` of the conversation it holds.
        var key: String?
        /// When its last request ended (uptime, nanoseconds).
        var lastUsed: UInt64 = 0

        var idle: Bool { !generating && !releasing }
    }

    public init(
        session: @escaping @Sendable () async -> Result<ServingSession, OrchardUnavailable>,
        capacity: @escaping @Sendable () async -> Int = { 1 },
        deviceName: @escaping @Sendable (DeviceID) -> String,
        finished: @escaping @Sendable (Result<GenerationOutcome, Error>) -> Void
    ) {
        self.session = session
        self.capacity = capacity
        self.deviceName = deviceName
        self.finished = finished
    }

    public func concurrentGenerations() async -> Int? { max(1, await capacity()) }

    /// Brings `slots` in line with `session`. Call with `slotLock` held.
    private func track(_ session: ServingSession) {
        let count = max(1, session.slotCount)
        if slotSession != ObjectIdentifier(session) {
            slotSession = ObjectIdentifier(session)
            for slot in slots.indices where slots[slot].idle { slots[slot] = SlotState() }
        }
        if slots.count > count { slots.removeLast(slots.count - count) }
        while slots.count < count { slots.append(SlotState()) }
    }

    /// Takes the slot of `session` that a request for `prompt` generates in (see the rule above);
    /// `nil` when every slot is taken.
    private func takeSlot(_ session: ServingSession, prompt: [Int32], key: String?) -> Int? {
        slotLock.lock()
        defer { slotLock.unlock() }
        track(session)
        let idle = slots.indices.filter { slots[$0].idle }
        var kept: [Int: Int] = [:]
        for slot in idle where slots[slot].held { kept[slot] = session.keptTokens(prompt: prompt, slot: slot) }
        let choice: Int
        if let key, let same = idle.filter({ slots[$0].key == key }).max(by: { slots[$0].lastUsed < slots[$1].lastUsed }) {
            choice = same
        } else if let longest = idle.filter({ kept[$0, default: 0] > 0 }).max(by: { kept[$0, default: 0] < kept[$1, default: 0] }) {
            choice = longest
        } else if let empty = idle.first(where: { !slots[$0].held }) {
            choice = empty
        } else if !idle.isEmpty {
            // Every idle slot holds a conversation: one is overwritten, the one the prompt would
            // copy its start from last.
            let source = session.sharedSlot(prompt: prompt)
            choice = idle.min { ($0 == source ? 1 : 0, slots[$0].lastUsed) < ($1 == source ? 1 : 0, slots[$1].lastUsed) }!
        } else {
            return nil
        }
        slots[choice].generating = true
        slots[choice].held = true
        // A conversation that goes on without naming its key keeps it; one that is overwritten
        // takes the key of the request that overwrites it, or none.
        if key != nil || kept[choice, default: 0] == 0 { slots[choice].key = key }
        return choice
    }

    /// Requests holding a conversation slot now.
    public var running: Int {
        slotLock.lock()
        defer { slotLock.unlock() }
        return slots.count { $0.generating }
    }

    private func giveBack(_ slot: Int) {
        slotLock.lock()
        defer { slotLock.unlock() }
        guard slots.indices.contains(slot) else { return }
        slots[slot].generating = false
        slots[slot].lastUsed = DispatchTime.now().uptimeNanoseconds
    }

    public func contextUsage() async -> ContextUsage? {
        let session = try? await self.session().get()
        return slotLock.withLock {
            if let session { track(session) }
            return slots.isEmpty ? nil : ContextUsage(held: slots.count { $0.held }, limit: slots.count)
        }
    }

    public func releaseContexts(key: String) async -> Int { await release { $0.key == key } }

    public func releaseIdleContexts() async -> Int { await release { _ in true } }

    /// Resets, on every stage, the idle slots that hold a conversation and that `matches`
    /// accepts; returns how many. Nothing is released while the pipeline is unavailable: the
    /// stages could not be told.
    private func release(where matches: (SlotState) -> Bool) async -> Int {
        guard let session = try? await self.session().get() else { return 0 }
        let chosen = slotLock.withLock { () -> [Int] in
            track(session)
            let chosen = slots.indices.filter { slots[$0].idle && slots[$0].held && matches(slots[$0]) }
            // No request may take them while the stages reset them.
            for slot in chosen { slots[slot].releasing = true }
            return chosen
        }
        var released = 0
        for slot in chosen {
            let done = (try? await session.release(slot: slot)) != nil
            slotLock.withLock {
                guard slots.indices.contains(slot) else { return }
                // A reset that failed leaves the slot as it was: it can be released again.
                if done { slots[slot] = SlotState() } else { slots[slot].releasing = false }
            }
            if done { released += 1 }
        }
        return released
    }

    public func generate(_ request: GenerationRequest) -> AsyncThrowingStream<GenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let outcome = try await self.run(request, continuation: continuation)
                    self.finished(.success(outcome))
                    continuation.finish()
                } catch {
                    if !(error is CancellationError) { self.finished(.failure(error)) }
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func run(
        _ request: GenerationRequest, continuation: AsyncThrowingStream<GenerationEvent, Error>.Continuation
    ) async throws -> GenerationOutcome {
        let session: ServingSession
        switch await self.session() {
        case .success(let value): session = value
        case .failure(let unavailable): throw unavailable
        }
        let prompt = request.promptTokenIDs.map { Int32(clamping: $0) }
        guard let slot = takeSlot(session, prompt: prompt, key: request.cacheKey) else {
            throw OrchardUnavailable("every conversation of the pipeline is taken")
        }
        defer { giveBack(slot) }
        let stops = Set(request.stopTokenIDs.map { Int32(clamping: $0) })
        let started = DispatchTime.now().uptimeNanoseconds
        var sampler = TokenSampler(options: SamplingOptions(
            temperature: request.sampling.temperature, topK: request.sampling.topK, topP: request.sampling.topP,
            presencePenalty: request.sampling.presencePenalty, seed: request.sampling.seed))
        let (likeliest, firstStep, promptTokens) = try await session.read(
            prompt: prompt, images: request.images.map(\.data), slot: slot)
        let first = sampler.pick(candidates: firstStep.candidates, fallback: likeliest)
        let promptSeconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9

        var current = first
        var generated = 0
        var steps = 0
        var compute: [DeviceID: UInt64] = [:]
        var order: [DeviceID] = []
        var network: [Double] = []
        let decodeStarted = DispatchTime.now().uptimeNanoseconds
        func measurements() -> GenerationMeasurements {
            let seconds = Double(DispatchTime.now().uptimeNanoseconds - decodeStarted) / 1e9
            let devices = order.map { device in
                DeviceTiming(
                    name: deviceName(device),
                    millisecondsPerToken: steps > 0 ? Double(compute[device] ?? 0) / Double(steps) / 1000 : 0)
            }
            let networkMean = network.isEmpty ? nil : network.reduce(0, +) / Double(network.count)
            return GenerationMeasurements(
                promptReadSeconds: promptSeconds, tokensPerSecond: seconds > 0 ? Double(max(0, generated - 1)) / seconds : 0,
                devices: devices, networkMillisecondsPerToken: networkMean, promptTokens: promptTokens,
                cachedPromptTokens: firstStep.cachedTokens)
        }
        // DEVELOPMENT (MTP drafts): a last stage with the model's draft head answers each pass with
        // guesses of the tokens after the next one; the next pass carries them as its last rows.
        // Each row's token is drawn as without drafts (same sampler, same draws), and a guess holds
        // when it equals the token drawn: a token without a trip round the ring. After a refused
        // guess every stage takes back the drafts, and the guesses that held go again with the
        // next pass. POMMIER_DRAFTS=off: no drafts.
        let drafting = ProcessInfo.processInfo.environment["POMMIER_DRAFTS"] != "off"
        var drafts = drafting && first == firstStep.candidates.first?.id ? firstStep.drafts : []
        var refeed: [Int32] = []
        var rewind = false
        var drafted = 0
        var held = 0
        decoding: while generated < request.maxTokens {
            try Task.checkCancellation()
            continuation.yield(.token(Int(current)))
            generated += 1
            if stops.contains(current) || generated >= request.maxTokens { break }
            let k = drafts.count
            var ids: [Int32] = []
            if rewind { ids.append(Self.rewindMarker) }
            if k > 0 { ids.append(Self.draftCount(k)) }
            ids += refeed + [current] + drafts
            let step = ids.count == 1 ? try await session.step(current, slot: slot) : try await session.step(ids: ids, slot: slot)
            steps += 1
            for timing in step.timings {
                if compute[timing.device] == nil { order.append(timing.device) }
                compute[timing.device, default: 0] += timing.microseconds
            }
            network.append(Double(step.networkMicroseconds) / 1000)
            drafted += k
            let rows = k > 0 && step.rows.count == k + 1 ? step.rows : [step.candidates]
            var accepted = 0
            var next: Int32
            while true {
                let row = rows[accepted]
                let token = sampler.pick(candidates: row, fallback: row.first?.id ?? step.token)
                guard accepted < rows.count - 1, token == drafts[accepted] else {
                    next = token
                    break
                }
                accepted += 1
                held += 1
                continuation.yield(.token(Int(token)))
                generated += 1
                if stops.contains(token) || generated >= request.maxTokens { break decoding }
            }
            // The last stage drafted on the most likely tokens: its drafts follow only if those were taken.
            var likeliest = 0
            while likeliest < rows.count - 1, rows[likeliest].first?.id == drafts[likeliest] { likeliest += 1 }
            let follow = likeliest == accepted && rows[accepted].first?.id == next
            rewind = accepted < k
            refeed = rewind ? Array(drafts[0 ..< accepted]) : []
            current = next
            drafts = drafting && follow ? step.drafts : []
            if steps % 16 == 0 { continuation.yield(.measurements(measurements())) }
        }
        continuation.yield(.measurements(measurements()))
        let decodeSeconds = Double(DispatchTime.now().uptimeNanoseconds - decodeStarted) / 1e9
        return GenerationOutcome(
            promptTokens: promptTokens, cachedPromptTokens: firstStep.cachedTokens, promptSeconds: promptSeconds, generatedTokens: generated, decodeSteps: steps,
            decodeSeconds: decodeSeconds,
            millisecondsPerToken: compute.mapValues { steps > 0 ? Double($0) / Double(steps) / 1000 : 0 },
            networkMilliseconds: network, draftsSent: drafted, draftsHeld: held)
    }

    /// `Speculation.rewindMarker` (PommierRuntime): before the ids of a pass, every stage takes
    /// back the second row of the last pass.
    static let rewindMarker: Int32 = -1
    /// `Speculation.draftCount(k)`: the last `k` rows of the pass are drafts.
    static func draftCount(_ k: Int) -> Int32 { -100 - Int32(k) }
}
