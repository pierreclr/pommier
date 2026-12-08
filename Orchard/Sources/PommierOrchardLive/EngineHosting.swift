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

    static func check(_ spec: StageSpec) throws {
        let needed = estimate(spec)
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
        try MemoryHeadroom.check(spec)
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
            let runner = try EngineStageRunner(model: model, layers: spec.layers, finalStage: spec.finalStage, stats: stats)
            box.runner = runner
            log(String(format: "stage loaded in %.1f s: %@ resident, %@", runner.loadSeconds,
                       Format.gigabytes(runner.residentWeightBytes), ProcessMemory.summary))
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
        let session = OriginSession(
            model: model, me: me, layers: spec.layers, route: [], tuning: LinkTuning(peerToPeer: spec.peerToPeer),
            requestTimeout: 60, authorizer: authorizer)
        // An empty route only loads the local slice.
        try await session.connect()
        if let runner = session.localRunner {
            log(String(format: "origin slice loaded in %.1f s: %@ resident, %@", runner.loadSeconds,
                       Format.gigabytes(runner.residentWeightBytes), ProcessMemory.summary))
        }
        return EngineServingSession(session: session, tokenizer: tokenizer, log: log)
    }
}

final class EngineServingSession: ServingSession, @unchecked Sendable {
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

    func connect(route: [RouteHop]) async throws {
        session.origin.updateRoute(route)
        try await session.origin.connect()
    }

    func disconnect() { session.origin.disconnect() }

    func read(prompt: [Int32], images: [Data]) async throws -> (token: Int32, step: ServingStep, promptTokens: Int) {
        let token: Int32
        let reading: PromptReading
        let count: Int
        if images.isEmpty {
            (token, reading) = try await session.read(prompt: prompt)
            count = prompt.count
        } else {
            let prepared = try await session.prepareImages(prompt: prompt, images: images)
            (token, reading) = try await session.read(prompt: prepared.ids, images: prepared)
            count = prepared.ids.count
        }
        let step = ServingStep(
            token: token, candidates: reading.candidates, timings: reading.computeMicroseconds.map { (device: $0.device, microseconds: $0.micros) },
            roundTripMicroseconds: UInt64(reading.seconds * 1e6), networkMicroseconds: reading.networkMicroseconds)
        return (token, step, count)
    }

    func step(_ token: Int32) async throws -> ServingStep {
        let step = try await session.origin.step(ids: [token])
        return ServingStep(
            token: step.token, candidates: step.candidates, timings: step.timings.map { (device: $0.device, microseconds: $0.computeMicroseconds) },
            roundTripMicroseconds: step.roundTripMicroseconds, networkMicroseconds: step.networkMicroseconds)
    }

    func probeLinks() async throws -> [LinkMeasurement] {
        try await session.origin.probeLinks(samples: 10, interval: 0.01)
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
    /// The reasoning markers that are single added tokens in this vocabulary, by id. Decoding
    /// skips special tokens, and these are among them: they are written back as text, because
    /// the API finds the end of the reasoning by its marker.
    let markers: [Int: String]

    init(_ base: TextTokenizer) {
        self.base = base
        var markers: [Int: String] = [:]
        for marker in ["<think>", "</think>"] {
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
