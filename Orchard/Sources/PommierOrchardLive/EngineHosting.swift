import Foundation
import ModelStore
import PommierAPI
import PommierCore
import PommierMesh
import PommierOrchard
import PommierRuntime

#if os(iOS)
    import os
#endif

/// Model files with the orchard's identity: the pipeline handshake compares (repo, revision),
/// which `ModelFiles` derives from the whole `config.json`; the orchard uses the
/// language-model identity instead, so the text-only twin and the multimodal repository match.
func modelFiles(_ directory: URL, identity: String) throws -> ModelFiles {
    var model = try ModelFiles(directory: directory)
    let names = ModelIdentity.wireNames(identity)
    model.repo = names.repo
    model.revision = names.revision
    return model
}

/// Refuses a load the device cannot hold, instead of letting Metal abort the process.
enum MemoryHeadroom {
    struct Shortage: Error, CustomStringConvertible {
        var needed: UInt64
        var available: UInt64
        var description: String {
            String(format: "not enough memory: the layers need %.1f GB, %.1f GB is available", Double(needed) / 1e9, Double(available) / 1e9)
        }
    }

    /// Memory the stage will hold, from the supported model's figures.
    static func estimate(_ spec: StageSpec) -> UInt64 {
        guard let model = SupportedModels.model(repo: spec.repo) else { return 0 }
        let d = model.descriptor
        var bytes = UInt64(spec.layers.count) * d.memoryBytesPerLayer
        if spec.layers.lowerBound == 0 { bytes += d.firstSliceExtraMemoryBytes }
        if spec.finalStage || spec.layers.upperBound == d.layerCount { bytes += d.lastSliceExtraMemoryBytes }
        return bytes
    }

    /// `visionTower`: the stage also holds the vision tower, beside layers that do not start the
    /// model (the first slice's figure already counts it).
    static func check(_ spec: StageSpec, visionTower: Bool = false) throws {
        var needed = estimate(spec)
        if visionTower, spec.layers.lowerBound != 0 {
            needed += OrchardPlanner.originReserve(visionTowerBytes: SupportedModels.model(repo: spec.repo)?.visionTowerBytes ?? 0)
        }
        #if os(iOS)
            // The app's own limit, which the system enforces by killing the app.
            let available = UInt64(os_proc_available_memory())
            let margin: UInt64 = 400_000_000
            if needed + margin > available { throw Shortage(needed: needed, available: available) }
        #else
            // macOS compresses and swaps rather than kills: refuse only what cannot fit at all.
            let physical = ProcessInfo.processInfo.physicalMemory
            let ceiling = physical > 2_000_000_000 ? physical - 2_000_000_000 : 0
            if needed > ceiling { throw Shortage(needed: needed, available: ceiling) }
        #endif
    }
}

/// A hosting member's stage: an MLX slice served by Mesh's `PipelineNode`, advertised as
/// `_pommier._tcp` under the device id.
public final class EngineStageHost: StageHosting, @unchecked Sendable {
    private let me: DeviceID
    private let name: String
    private let kind: DeviceKind
    private let log: @Sendable (String) -> Void
    private let lock = NSLock()
    private var node: PipelineNode?
    private let authorizer = MemberListAuthorizer(members: [])
    private var stats = ConversationStats()
    private var lastMilliseconds: Double?

    private let port: UInt16

    public init(me: DeviceID, name: String, kind: DeviceKind, port: UInt16 = 0, log: @escaping @Sendable (String) -> Void) {
        self.port = port
        self.me = me
        self.name = name
        self.kind = kind
        self.log = log
    }

    public func updateMembers(_ members: Set<DeviceID>) { authorizer.update(members: members) }

    public func load(_ spec: StageSpec, directory: URL, members: Set<DeviceID>) async throws -> LoadedStage {
        await unload()
        // This device holds the vision tower when the plan says so: it then encodes the images.
        let vision: VisionLoading = spec.visionHost == me ? .host : .automatic
        try MemoryHeadroom.check(spec, visionTower: vision == .host)
        // Before the pipeline opens: which neighbours are joined to this device by a cable.
        for line in await WiredRoutes.shared.refresh(types: [ServiceAdvertisement.serviceType]) { log("cable: \(line)") }
        authorizer.update(members: members)
        let model = try modelFiles(directory, identity: spec.identity)
        let stats = ConversationStats()
        let box = RunnerHolder()
        let configuration = PipelineNode.Configuration(
            device: me, port: port != 0 ? port : PreferredPort.ifFree(PreferredPort.stage), advertisement: ServiceAdvertisement(device: me, name: name, kind: kind),
            tuning: LinkTuning(peerToPeer: spec.peerToPeer))
        let log = self.log
        let node = PipelineNode(
            configuration: configuration, authorizer: authorizer, executor: makeEngineExecutor(name: "pommier.stage")
        ) {
            let runner = try EngineStageRunner(
                model: model, layers: spec.layers, finalStage: spec.finalStage, stats: stats, vision: vision)
            box.runner = runner
            if runner.hostsVisionTower {
                log("vision tower loaded here: \(Format.gigabytes(runner.visionTowerBytes)) of the resident weights; this device encodes the images")
            }
            log(String(format: "stage loaded in %.1f s: %@ resident, wired limit %@ (working set %@), %@", runner.loadSeconds,
                       Format.gigabytes(runner.residentWeightBytes), Format.gigabytes(runner.wiredLimitBytes),
                       Format.gigabytes(runner.workingSetBytes), ProcessMemory.summary))
            runner.onConversationEnd = { [weak runner] previous in
                log(NodeService.summary(previous) + (runner?.profileSummary ?? ""))
            }
            return runner
        }
        let port = try await node.start()
        lock.lock()
        self.node = node
        self.stats = stats
        lock.unlock()
        log("pipeline stage layers \(spec.layers) listening on port \(port)")
        let memory = UInt64(max(0, box.runner?.residentWeightBytes ?? 0))
        // The node owns the runner: Stop must be able to free its weights.
        box.runner = nil
        return LoadedStage(memoryBytes: memory)
    }

    public func unload() async {
        lock.lock()
        let node = self.node
        self.node = nil
        lock.unlock()
        guard let node else { return }
        await node.stop()
        ProcessMemory.releaseCachedBuffers()
        log("stage unloaded: \(ProcessMemory.summary)")
    }

    public var millisecondsPerToken: Double? {
        lock.lock()
        defer { lock.unlock() }
        if let snapshot = stats.takeUnreported(idleFor: 1), snapshot.decodeSteps > 0 {
            lastMilliseconds = Double(snapshot.decodeMicroseconds) / Double(snapshot.decodeSteps) / 1000
        }
        return lastMilliseconds
    }
}

final class RunnerHolder: @unchecked Sendable {
    private let lock = NSLock()
    private var value: EngineStageRunner?
    var runner: EngineStageRunner? {
        get { lock.lock(); defer { lock.unlock() }; return value }
        set { lock.lock(); value = newValue; lock.unlock() }
    }
}

/// The origin: the local first slice, the pipeline and the tokenizer, over `OriginSession`.
public final class EngineOriginHost: OriginHosting, @unchecked Sendable {
    private let log: @Sendable (String) -> Void
    /// Who may be downstream: the orchard's members, kept up to date by the app.
    public let authorizer = MemberListAuthorizer(members: [])
    public init(log: @escaping @Sendable (String) -> Void) { self.log = log }

    public func updateMembers(_ members: Set<DeviceID>) { authorizer.update(members: members) }

    public func open(spec: StageSpec, directory: URL, me: DeviceID) async throws -> ServingSession {
        try MemoryHeadroom.check(spec)
        for line in await WiredRoutes.shared.refresh(types: [ServiceAdvertisement.serviceType]) { log("cable: \(line)") }
        let model = try modelFiles(directory, identity: spec.identity)
        let tokenizer = try await TextTokenizer.load(model: model)
        // The vision tower: on this device when its directory holds it, unless the plan names a host.
        let vision: VisionLoading = spec.visionHost == nil ? .automatic : spec.visionHost == me ? .host : .elsewhere
        let session = OriginSession(
            model: model, me: me, layers: spec.layers, route: [], tuning: LinkTuning(peerToPeer: spec.peerToPeer),
            requestTimeout: 60, authorizer: authorizer, vision: vision)
        // An empty route only loads the local slice.
        try await session.connect()
        if let runner = session.localRunner {
            log(String(format: "origin slice loaded in %.1f s: %@ resident, wired limit %@ (working set %@), %@",
                       runner.loadSeconds, Format.gigabytes(runner.residentWeightBytes),
                       Format.gigabytes(runner.wiredLimitBytes), Format.gigabytes(runner.workingSetBytes),
                       ProcessMemory.summary))
            if let host = spec.visionHost, host != me {
                log("vision tower not loaded here: \(host) encodes the images"
                    + (runner.visionTokens == nil ? " (this device's config.json has no vision_config: images will be refused)" : ""))
            } else if runner.hostsVisionTower {
                log("vision tower loaded here: \(Format.gigabytes(runner.visionTowerBytes)) of the resident weights")
            }
        }
        return EngineServingSession(session: session, tokenizer: tokenizer, log: log)
    }
}

final class EngineServingSession: ServingSession, InterleaveBenching, @unchecked Sendable {
    let session: OriginSession
    let text: TextTokenizer
    let tokenizer: Tokenizing

    let log: @Sendable (String) -> Void

    init(session: OriginSession, tokenizer: TextTokenizer, log: @escaping @Sendable (String) -> Void) {
        self.log = log
        self.session = session
        self.text = tokenizer
        self.tokenizer = OrchardTokenizer(tokenizer)
    }

    var localMemoryBytes: UInt64 { UInt64(max(0, session.localRunner?.residentWeightBytes ?? 0)) }

    /// What the stages hold for a slot since its last fresh conversation: the last prompt as the
    /// client wrote it, then the tokens generated after it. A prompt that continues them (the next
    /// turn of the same chat) keeps the conversation, and only its new tokens are read.
    ///
    /// The client writes the generated turn back in its own words: a tool call comes back from its
    /// parsed form, cut into tokens differently from what the model produced. So the generated
    /// tokens are matched by their text, up to the turn's end marker, and the stages keep the
    /// model's own tokens for that turn. `prompt` is then the client's version of all of it.
    struct Fed {
        var prompt: [Int32] = []
        var generated: [Int32] = []
        /// The drafts at the end of `generated`, which a rewind takes back.
        var drafts = 0
        var isEmpty: Bool { prompt.isEmpty }
    }
    private let fedLock = NSLock()
    private var fedTokens: [Int: Fed] = [:]
    private lazy var turnEnd: Int32? = {
        let ids = (try? tokenizer.encode("<|im_end|>", allowSpecialTokens: true)) ?? []
        return ids.count == 1 ? Int32(clamping: ids[0]) : nil
    }()
    private func fed(_ slot: Int) -> Fed {
        fedLock.lock(); defer { fedLock.unlock() }
        return fedTokens[slot] ?? Fed()
    }
    private func setFed(_ fed: Fed, slot: Int) {
        fedLock.lock(); fedTokens[slot] = fed.isEmpty ? nil : fed; fedLock.unlock()
    }
    /// How many of `prompt`'s first tokens the stages need not read again, given what they hold.
    private func resume(_ prompt: [Int32], after known: Fed) -> Int {
        guard !known.isEmpty, prompt.count > known.prompt.count, prompt.starts(with: known.prompt) else { return 0 }
        let rest = prompt[known.prompt.count...]
        if rest.starts(with: known.generated) {
            return rest.count > known.generated.count ? known.prompt.count + known.generated.count : 0
        }
        guard let turnEnd, let end = rest.firstIndex(of: turnEnd), end + 1 < prompt.count else { return 0 }
        func text(_ ids: some Sequence<Int32>) -> String {
            ((try? tokenizer.decode(ids.map { Int($0) })) ?? "\u{0}").filter { !$0.isWhitespace }
        }
        let written = text(prompt[known.prompt.count ..< end])
        return !written.contains("\u{0}") && written == text(known.generated) ? end : 0
    }
    private func forgetFed() {
        fedLock.lock(); fedTokens = [:]; fedLock.unlock()
        sharing.forgetAll()
    }

    /// The starts of the slots' conversations that a new conversation can copy instead of reading.
    private let sharing = SharedContexts()

    /// As many conversations as a stage keeps: an idle one costs its caches only (about 8 MB per
    /// thousand tokens on each device), and its next turn reads only what is new.
    var slotCount: Int { EngineStageRunner.slotCount }

    /// One conversation per stage of the pipeline: with as many conversations in flight as stages,
    /// no stage waits for the ring to come round.
    /// EXPERIMENTAL: with one-token steps gathered in row passes (`PipelineOrigin.stepsInRows`),
    /// more conversations than stages share the passes: `POMMIER_BATCH_ROWS_CONCURRENT`, default 8.
    var concurrentConversations: Int {
        let stages = (session.localRunner == nil ? 0 : 1) + session.origin.configuration.route.count
        if session.origin.stepsInRows, stages > 1 {
            let wanted = Int(ProcessInfo.processInfo.environment["POMMIER_BATCH_ROWS_CONCURRENT"] ?? "") ?? 8
            return max(1, min(slotCount, max(stages, wanted)))
        }
        return max(1, min(slotCount, stages))
    }

    func release(slot: Int) async throws {
        setFed(Fed(), slot: slot)
        sharing.forget(slot: slot)
        try await session.origin.reset(slot: slot)
    }

    func sharedSlot(prompt: [Int32]) -> Int? { sharing.source(for: prompt)?.slot }

    func connect(route: [RouteHop]) async throws {
        forgetFed()
        session.origin.updateRoute(route)
        try await session.origin.connect()
    }

    func disconnect() {
        forgetFed()
        session.origin.disconnect()
    }

    func keptTokens(prompt: [Int32], slot: Int) -> Int {
        resume(prompt, after: fed(slot))
    }

    func read(prompt: [Int32], images: [Data]) async throws -> (token: Int32, step: ServingStep, promptTokens: Int) {
        try await read(prompt: prompt, images: images, slot: 0)
    }

    func step(_ token: Int32) async throws -> ServingStep { try await step(token, slot: 0) }

    func read(prompt: [Int32], images: [Data], slot: Int) async throws -> (token: Int32, step: ServingStep, promptTokens: Int) {
        let token: Int32
        let reading: PromptReading
        let count: Int
        var cached = 0
        let known = fed(slot)
        setFed(Fed(), slot: slot)
        if session.origin.stepsInRows {
            let totals = session.origin.rowPassTotals
            log("rows (EXPERIMENTAL): \(totals.passes) passes held \(totals.rows) rows so far, \(totals.shared) of them more than one row")
        }
        if images.isEmpty {
            let kept = resume(prompt, after: known)
            // A conversation that does not go on in its own slot starts from a copy of another
            // slot's start when one begins like it (`SharedContexts`), and reads only the rest;
            // a slot whose client dropped what was generated goes back to a mark of its own.
            let session = self.session
            let (result, shared) = try await sharing.read(
                prompt: prompt, slot: slot, kept: kept, turnEnd: turnEnd, log: log,
                fork: { source, tokens in try await session.fork(from: source, to: slot, keeping: tokens) },
                read: { keeping, marks, progress in
                    try await session.read(prompt: prompt, keeping: keeping, slot: slot, marks: marks, progress: progress)
                })
            (token, reading) = result
            count = prompt.count
            cached = shared?.tokens ?? kept
            setFed(Fed(prompt: prompt), slot: slot)
            if kept > 0 {
                log("context kept: \(kept) tokens already read, \(prompt.count - kept) new")
            } else if shared != nil {
                // Logged by `sharing.read`.
            } else if !known.isEmpty {
                let held = known.prompt + known.generated
                let common = zip(held, prompt).prefix { $0 == $1 }.count
                log("context read again: the prompt (\(prompt.count) tokens) follows the last conversation (\(held.count) tokens) for \(common) tokens only")
            }
        } else {
            let prepared = try await session.prepareImages(prompt: prompt, images: images)
            let encoding = prepared.encoding
            log(String(
                format: "images: %d, %d tokens, encoded in %.2f s ", encoding.images.count,
                encoding.images.reduce(0) { $0 + $1.tokens }, encoding.seconds)
                + (encoding.device.map { String(format: "by \($0) (its tower: %.2f s, the rest is the transfer)", encoding.towerSeconds ?? 0) }
                    ?? "on this device"))
            (token, reading) = try await session.read(prompt: prepared.ids, images: prepared, slot: slot)
            count = prepared.ids.count
        }
        let packed = Speculation.unpack(reading.candidates)
        var step = ServingStep(
            token: token, candidates: packed.rows.last ?? [], timings: reading.computeMicroseconds.map { (device: $0.device, microseconds: $0.micros) },
            roundTripMicroseconds: UInt64(reading.seconds * 1e6), networkMicroseconds: reading.networkMicroseconds,
            cachedTokens: cached)
        step.drafts = packed.drafts
        return (token, step, count)
    }

    func step(_ token: Int32, slot: Int) async throws -> ServingStep {
        try await step(ids: [token], slot: slot)
    }

    /// DEVELOPMENT (MTP drafts): `ids` may start with markers (see `Speculation`): the stages
    /// take back the drafts of the last pass, and this pass ends with drafts.
    func step(ids: [Int32], slot: Int) async throws -> ServingStep {
        var known = fed(slot)
        setFed(Fed(), slot: slot)
        let step = try await session.origin.step(ids: ids, slot: slot)
        if !known.isEmpty {
            // What the stages hold: the rows of every pass, less the drafts taken back.
            let pass = Speculation.split(ids)
            if pass.rewind { known.generated.removeLast(min(known.drafts, known.generated.count)) }
            known.generated += pass.ids
            known.drafts = pass.drafts
            setFed(known, slot: slot)
        }
        let packed = Speculation.unpack(step.candidates)
        var serving = ServingStep(
            token: packed.rows.last?.first?.id ?? step.token, candidates: packed.rows.last ?? [],
            timings: step.timings.map { (device: $0.device, microseconds: $0.computeMicroseconds) },
            roundTripMicroseconds: step.roundTripMicroseconds, networkMicroseconds: step.networkMicroseconds)
        if packed.rows.count > 1 { serving.rows = packed.rows }
        serving.drafts = packed.drafts
        return serving
    }

    func probeLinks() async throws -> [LinkMeasurement] {
        try await session.origin.probeLinks(samples: 10, interval: 0.01)
    }

    var balanceHead: Bool {
        get { fedLock.lock(); defer { fedLock.unlock() }; return balancing }
        set { fedLock.lock(); balancing = newValue; fedLock.unlock() }
    }
    private var balancing = false

    var headAtOrigin: Bool {
        get { session.origin.headAtOrigin }
        set { session.origin.headAtOrigin = newValue }
    }

    /// DEVELOPMENT: four requests for long answers, taken in turn by the bench.
    static let benchRequests = [
        "Write a long, detailed story about a lighthouse keeper who finds a message in a bottle.",
        "Explain in detail how a bicycle stays upright, then how gears and brakes work.",
        "Décris en détail une journée de récolte dans un verger de pommiers, du matin au soir.",
        "Write a long tutorial that teaches the basics of sorting algorithms, with examples in Python.",
    ]

    func interleaveBench(slots: Int, seconds: Double, answerTokens: Int, windowSeconds: Double) async throws {
        // The bench takes over the stages' conversations: nothing of the last chat is kept.
        forgetFed()
        let template = Qwen4ChatTemplate()
        let prompts = try Self.benchRequests.map { request -> [Int32] in
            let segments = try template.render([ChatMessage(role: .user, content: request)], options: ChatTemplateOptions())
            return try tokenizer.encode(segments).map { Int32(clamping: $0) }
        }
        var options = InterleaveBench.Options()
        options.slots = slots
        options.seconds = seconds
        options.answerTokens = answerTokens
        options.windowSeconds = windowSeconds
        options.balanceHead = balanceHead
        log("bench: output head " + (balanceHead ? "shared between the two devices" : headAtOrigin ? "on this device" : "on the last stage"))
        log("bench: \(slots) conversation(s) in flight for \(Int(seconds)) s, answers of up to \(answerTokens) tokens, prompts of "
            + prompts.map { String($0.count) }.joined(separator: "/") + " tokens; \(ProcessMemory.summary)")
        _ = try await InterleaveBench.run(
            origin: session.origin, prompts: prompts, stopTokens: text.stopTokenIDs, options: options, report: log)
        log("bench: \(ProcessMemory.summary)")
    }

    func shutdown() async {
        await session.shutdown()
        ProcessMemory.releaseCachedBuffers()
        log("origin unloaded: \(ProcessMemory.summary)")
    }
}

/// The API's tokenizer over the model's.
///
/// Text typed by a user must never become a control token: with special tokens not allowed,
/// the text is encoded in pieces cut before and after every `<`, so no piece can spell
/// `<|im_end|>`, `<think>` or any other added token. This changes the tokenization of `<`
/// slightly (it is always its own token) and nothing else.
final class OrchardTokenizer: Tokenizing, @unchecked Sendable {
    let base: TextTokenizer
    /// The reasoning and tool-call markers that are single added tokens in this vocabulary, by
    /// id. Decoding skips special tokens, and these are among them: they are written back as
    /// text, because the API finds the end of the reasoning and each tool call by its marker.
    let markers: [Int: String]

    init(_ base: TextTokenizer) {
        self.base = base
        var markers: [Int: String] = [:]
        for marker in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
            let ids = base.base.encode(text: marker, addSpecialTokens: false)
            if ids.count == 1 { markers[ids[0]] = marker }
        }
        self.markers = markers
    }

    func encode(_ text: String, allowSpecialTokens: Bool) throws -> [Int] {
        if allowSpecialTokens { return base.base.encode(text: text, addSpecialTokens: false) }
        var ids: [Int] = []
        for piece in Self.pieces(text) where !piece.isEmpty {
            ids += base.base.encode(text: piece, addSpecialTokens: false)
        }
        return ids
    }

    static func pieces(_ text: String) -> [String] {
        var pieces: [String] = []
        var current = ""
        for character in text {
            if character == "<" {
                pieces.append(current)
                pieces.append("<")
                current = ""
            } else {
                current.append(character)
            }
        }
        pieces.append(current)
        return pieces
    }

    func decode(_ ids: [Int]) throws -> String {
        var text = ""
        var run: [Int] = []
        for id in ids {
            if let marker = markers[id] {
                if !run.isEmpty { text += base.base.decode(tokenIds: run, skipSpecialTokens: true) }
                run = []
                text += marker
            } else {
                run.append(id)
            }
        }
        if !run.isEmpty { text += base.base.decode(tokenIds: run, skipSpecialTokens: true) }
        return text
    }

    var stopTokenIDs: Set<Int> { Set(base.stopTokenIDs.map(Int.init)) }
}

/// Keeps the device awake with Runtime's `KeepAwake`.
public final class RuntimeAwake: AwakeKeeping, @unchecked Sendable {
    private let keep = KeepAwake()
    public init() {}
    public func start() { keep.start(reason: "Pommier is running a model") }
    public func stop() { keep.stop() }
}
