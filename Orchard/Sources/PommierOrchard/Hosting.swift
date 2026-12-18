import Foundation
import PommierAPI
import PommierCore
import PommierMesh

// The engine side of the orchard, behind protocols: the live implementations (MLX) are in
// `PommierOrchardLive`, tests use fakes.

/// Slices on this device's disk.
public protocol SliceInstalling: AnyObject, Sendable {
    /// What is installed, per model.
    func installed() -> [InstalledModel]
    /// Gets `assignment` onto the disk: nothing to do if a slice or a full local directory
    /// covers it; otherwise verifies the model and downloads the slice, resuming a partial one.
    func install(_ assignment: SliceAssignment, progress: @escaping @Sendable (Double) -> Void) async throws
    /// Directory holding these layers (a slice or a full local directory), for loading.
    func directory(repo: String, covering layers: Range<Int>) -> URL?
    /// Removes every downloaded slice of `repo` (a local development directory is never touched).
    func delete(repo: String) throws
    /// Removes slices of `repo` that do not cover `keep` (after a re-plan).
    func prune(repo: String, keeping keep: Range<Int>) throws
    /// Bytes this device's downloads of `repo` take.
    func diskBytes(repo: String) -> UInt64
}

/// What a loaded stage reports.
public struct LoadedStage: Sendable {
    public var memoryBytes: UInt64
    public init(memoryBytes: UInt64) { self.memoryBytes = memoryBytes }
}

/// The pipeline stage of a hosting member that is not the origin.
public protocol StageHosting: AnyObject, Sendable {
    /// Loads the slice from `directory` and starts serving it on the pipeline listener
    /// (Bonjour `_pommier._tcp`, instance name = device id). Refuses, rather than crashes, when
    /// the device lacks the memory.
    func load(_ spec: StageSpec, directory: URL, members: Set<DeviceID>) async throws -> LoadedStage
    func unload() async
    /// Updates who may connect.
    func updateMembers(_ members: Set<DeviceID>)
    /// Mean compute time per generated token of the last conversation.
    var millisecondsPerToken: Double? { get }
}

/// One step of a generation as the serving session measured it.
public struct ServingStep: Sendable {
    /// The most likely next token.
    public var token: Int32
    /// It and the next most likely ones with their scores, best first (may be empty).
    public var candidates: [TokenCandidate]
    /// Compute per stage, in pipeline order.
    public var timings: [(device: DeviceID, microseconds: UInt64)]
    public var roundTripMicroseconds: UInt64
    public var networkMicroseconds: UInt64
    /// On the step a `read` returns: the prompt's first tokens that the slot already held and
    /// that were not read again. 0 otherwise.
    public var cachedTokens: Int
    /// DEVELOPMENT (MTP drafts): after a pass with drafts, the candidates after the row before
    /// them and after each draft (`candidates` are then the last ones); empty otherwise.
    public var rows: [[TokenCandidate]] = []
    /// DEVELOPMENT (MTP drafts): the last stage's guesses of the tokens after the most likely
    /// one, assuming the most likely tokens are taken.
    public var drafts: [Int32] = []

    public init(
        token: Int32, candidates: [TokenCandidate] = [], timings: [(device: DeviceID, microseconds: UInt64)],
        roundTripMicroseconds: UInt64, networkMicroseconds: UInt64, cachedTokens: Int = 0
    ) {
        self.cachedTokens = cachedTokens
        self.token = token
        self.candidates = candidates
        self.timings = timings
        self.roundTripMicroseconds = roundTripMicroseconds
        self.networkMicroseconds = networkMicroseconds
    }
}

/// The origin's side of the pipeline: its own first slice, the connections to the other
/// stages, and the tokenizer.
public protocol ServingSession: AnyObject, Sendable {
    var tokenizer: Tokenizing { get }
    /// Memory held by the origin's own slice.
    var localMemoryBytes: UInt64 { get }
    /// (Re)opens the pipeline along `route`. The local slice stays loaded.
    func connect(route: [RouteHop]) async throws
    func disconnect()
    /// Reads the prompt (from a fresh conversation, in chunks); returns the most likely next token. With
    /// images, the prompt holds one placeholder per image, expanded by the origin.
    func read(prompt: [Int32], images: [Data]) async throws -> (token: Int32, step: ServingStep, promptTokens: Int)
    /// One generation step.
    func step(_ token: Int32) async throws -> ServingStep
    /// Conversations the pipeline keeps in memory, each in its own slot (0 ..< slotCount). Calls
    /// on different slots may overlap, each slot from one caller at a time.
    var slotCount: Int { get }
    /// How many of those conversations may generate at once: beyond the number of stages, a
    /// conversation only waits for the ring to come round. Never more than `slotCount`.
    var concurrentConversations: Int { get }
    /// `read(prompt:images:)` in the conversation of `slot`.
    func read(prompt: [Int32], images: [Data], slot: Int) async throws -> (token: Int32, step: ServingStep, promptTokens: Int)
    /// `step(_:)` in the conversation of `slot`.
    func step(_ token: Int32, slot: Int) async throws -> ServingStep
    /// DEVELOPMENT (MTP drafts): one pass of several ids in the conversation of `slot`, with
    /// markers before them (`Speculation` in PommierRuntime). Only a session whose steps carry
    /// drafts gets more than one id.
    func step(ids: [Int32], slot: Int) async throws -> ServingStep
    /// How many of `prompt`'s first tokens the conversation of `slot` has already read and would
    /// keep (the next turn of the chat that used this slot); 0 when it would read all of it.
    func keptTokens(prompt: [Int32], slot: Int) -> Int
    /// The slot whose conversation starts like `prompt` for long enough that a new conversation
    /// would take a copy of that start instead of reading it (see `SharedContexts`); `nil` when
    /// there is none.
    func sharedSlot(prompt: [Int32]) -> Int?
    /// Forgets the conversation of `slot` on every stage, so that its memory is returned.
    func release(slot: Int) async throws
    /// Round trip of every pipeline link.
    func probeLinks() async throws -> [LinkMeasurement]
    func shutdown() async
}

/// A session that holds one conversation: everything happens in slot 0.
extension ServingSession {
    public var slotCount: Int { 1 }
    public var concurrentConversations: Int { 1 }
    public func release(slot: Int) async throws {}
    public func read(prompt: [Int32], images: [Data], slot: Int) async throws -> (token: Int32, step: ServingStep, promptTokens: Int) {
        try await read(prompt: prompt, images: images)
    }
    public func step(_ token: Int32, slot: Int) async throws -> ServingStep { try await step(token) }
    public func step(ids: [Int32], slot: Int) async throws -> ServingStep { try await step(ids[ids.count - 1], slot: slot) }
    public func keptTokens(prompt: [Int32], slot: Int) -> Int { 0 }
    public func sharedSlot(prompt: [Int32]) -> Int? { nil }
}

/// DEVELOPMENT: a serving session that can generate answers in alternation, several
/// conversations in flight around the ring, and report the throughput (the `pair` intent).
public protocol InterleaveBenching: AnyObject, Sendable {
    func interleaveBench(slots: Int, seconds: Double, answerTokens: Int, windowSeconds: Double) async throws
    /// The output head on the origin's stage instead of the last stage's (see `PipelineOrigin.headAtOrigin`).
    var headAtOrigin: Bool { get set }
    /// The bench shares the output head between the two devices, pass by pass.
    var balanceHead: Bool { get set }
}

/// Creates the origin's session: loads the local first slice from `directory` (not connected:
/// `connect(route:)` follows).
public protocol OriginHosting: AnyObject, Sendable {
    func open(spec: StageSpec, directory: URL, me: DeviceID) async throws -> ServingSession
    /// Who may be downstream of the origin.
    func updateMembers(_ members: Set<DeviceID>)
}

/// Keeps the device awake while a model is loaded.
public protocol AwakeKeeping: AnyObject, Sendable {
    func start()
    func stop()
}

public final class NoAwakeKeeping: AwakeKeeping, @unchecked Sendable {
    public init() {}
    public func start() {}
    public func stop() {}
}
