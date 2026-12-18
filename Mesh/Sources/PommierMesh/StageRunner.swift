import Foundation
import PommierCore

/// What one stage hosts: a contiguous range of layers of one model revision.
public struct StageSlice: Hashable, Sendable {
    public var modelRepo: String
    public var modelRevision: String
    public var layers: Range<Int>
    /// Values per token in the state passed between stages, and their format.
    public var stateWidth: Int
    public var stateDType: StateDType

    public init(modelRepo: String, modelRevision: String, layers: Range<Int>, stateWidth: Int, stateDType: StateDType) {
        self.modelRepo = modelRepo
        self.modelRevision = modelRevision
        self.layers = layers
        self.stateWidth = stateWidth
        self.stateDType = stateDType
    }
}

public enum StageOutput: Hashable, Sendable {
    /// State for the next stage.
    case state(StageState)
    /// The last stage's most likely token.
    case token(Int32)
    /// The last stage's most likely tokens with their scores, best first (never empty).
    case candidates([TokenCandidate])
}

/// The computation of one slice. Implemented by the engine (MLX) and by fakes in tests.
///
/// Every call, construction included, happens on ONE dedicated thread (`StageExecutor`): the
/// engine binds its execution stream to the calling thread. Implementations need not be
/// thread-safe.
public protocol StageRunner: AnyObject {
    var slice: StageSlice { get }
    /// Forget the current conversation.
    func reset() throws
    /// Run the slice on `ids` (one row per id). `state` is the previous stage's output, `nil`
    /// for the first stage. The last stage returns `.token`, the others `.state`.
    func forward(ids: [Int32], state: StageState?) throws -> StageOutput
    /// The same, with the tokens' (t, h, w) rotary positions (three per id) when the prompt holds
    /// an image. The default refuses positions and otherwise calls `forward(ids:state:)`.
    func forward(ids: [Int32], positions: [Int32]?, state: StageState?) throws -> StageOutput
    /// Conversations a runner keeps side by side live in numbered slots, so that two of them can
    /// be in flight around the ring at once. Slot 0 is the conversation of the calls above; the
    /// defaults refuse any other slot.
    func reset(slot: Int) throws
    func forward(ids: [Int32], positions: [Int32]?, state: StageState?, slot: Int) throws -> StageOutput
    /// The output head moved to the origin: a last stage runs its layers only and returns the
    /// state of the LAST row (`.state`, one row), which the origin's own runner turns into the
    /// candidates with `head(state:)`. The two devices then share the work of a token more
    /// evenly. The defaults refuse.
    func forwardWithoutHead(ids: [Int32], positions: [Int32]?, state: StageState?, slot: Int) throws -> StageOutput
    func head(state: StageState) throws -> StageOutput
    /// A new conversation that starts like another one need not read their common start again.
    /// `mark` remembers the conversation of `slot` as it is now, as a point a copy can start from;
    /// `fork` makes slot `target` a copy of the first `tokens` tokens of slot `source` (all of it,
    /// or a count it was marked at), leaving `source` as it is. The default `mark` does nothing
    /// and the default `fork` refuses.
    func mark(slot: Int) throws
    func fork(from source: Int, to target: Int, keeping tokens: Int) throws
    /// The model's image encoder (vision tower) may live on any stage of the ring, beside its
    /// layers: that stage preprocesses and encodes the image files of a prompt for the origin,
    /// which places the rows in its first layers. The defaults hold no tower and refuse.
    var hostsVisionTower: Bool { get }
    func imageRows(of files: [Data]) throws -> [EncodedImageRows]
    /// EXPERIMENTAL: one new token of each of several conversations in one pass, row i continuing
    /// slot `slots[i]` with `ids[i]`. A last stage returns the candidates of every row. The default
    /// refuses.
    func forwardRows(slots: [Int], ids: [Int32], state: StageState?) throws -> StageRowsOutput
}

/// What a pass holding one row of several conversations gives.
public enum StageRowsOutput: Hashable, Sendable {
    /// The state of every row, in order, for the next stage.
    case state(StageState)
    /// The last stage's candidates of every row, in order, best first.
    case candidates([[TokenCandidate]])
}

extension StageRunner {
    public func reset(slot: Int) throws {
        guard slot == 0 else { throw MeshError.protocolViolation("layers \(slice.layers) keep one conversation only") }
        try reset()
    }

    public func forward(ids: [Int32], positions: [Int32]?, state: StageState?, slot: Int) throws -> StageOutput {
        guard slot == 0 else { throw MeshError.protocolViolation("layers \(slice.layers) keep one conversation only") }
        return try forward(ids: ids, positions: positions, state: state)
    }

    public func forwardWithoutHead(ids: [Int32], positions: [Int32]?, state: StageState?, slot: Int) throws -> StageOutput {
        throw MeshError.protocolViolation("layers \(slice.layers) cannot leave the output head to the origin")
    }

    public func head(state: StageState) throws -> StageOutput {
        throw MeshError.protocolViolation("layers \(slice.layers) cannot run the output head")
    }

    public func mark(slot: Int) throws {}

    public var hostsVisionTower: Bool { false }

    public func imageRows(of files: [Data]) throws -> [EncodedImageRows] {
        throw MeshError.protocolViolation("layers \(slice.layers) hold no vision tower")
    }

    public func fork(from source: Int, to target: Int, keeping tokens: Int) throws {
        throw MeshError.protocolViolation("layers \(slice.layers) cannot copy a conversation")
    }

    public func forwardRows(slots: [Int], ids: [Int32], state: StageState?) throws -> StageRowsOutput {
        throw MeshError.protocolViolation("layers \(slice.layers) cannot run rows of several conversations in one pass")
    }

    public func forward(ids: [Int32], positions: [Int32]?, state: StageState?) throws -> StageOutput {
        guard positions == nil else {
            throw MeshError.protocolViolation("layers \(slice.layers) cannot take image positions")
        }
        return try forward(ids: ids, state: state)
    }
}

/// Runs jobs one at a time on a single dedicated thread, for its whole life.
public final class StageExecutor: @unchecked Sendable {
    private final class Queue: @unchecked Sendable {
        let condition = NSCondition()
        var jobs: [() -> Void] = []
        var stopped = false
        var busyUntil = Date.distantPast
    }

    private let queue: Queue
    private let thread: Thread

    /// - Parameters:
    ///   - stackSize: engines may recurse deeply; 16 MiB by default.
    ///   - idleWork: a very short piece of work the thread repeats while it waits for its next job,
    ///     for `idleWindow` seconds after the last one. An engine uses it to keep its GPU from
    ///     slowing down between two tokens, while the other stages compute.
    ///   - idleInterval: after that window, `idleWork` still runs once every `idleInterval` seconds
    ///     for as long as the thread lives. An engine uses it to keep its weights in memory: left
    ///     alone for a minute on a machine short of memory, the system takes them back, and the next
    ///     token waits ten to thirty seconds for them.
    public init(
        name: String = "pommier.stage", stackSize: Int = 16 << 20, idleWork: (@Sendable () -> Void)? = nil,
        idleWindow: TimeInterval = 1, idleInterval: TimeInterval = 0.25
    ) {
        let queue = Queue()
        self.queue = queue
        thread = Thread {
            while true {
                queue.condition.lock()
                while queue.jobs.isEmpty && !queue.stopped {
                    if let idleWork, Date() < queue.busyUntil {
                        queue.condition.unlock()
                        idleWork()
                        queue.condition.lock()
                    } else if let idleWork {
                        if !queue.condition.wait(until: Date().addingTimeInterval(idleInterval)), queue.jobs.isEmpty, !queue.stopped {
                            queue.condition.unlock()
                            idleWork()
                            queue.condition.lock()
                        }
                    } else {
                        queue.condition.wait()
                    }
                }
                if queue.jobs.isEmpty && queue.stopped {
                    queue.condition.unlock()
                    return
                }
                let job = queue.jobs.removeFirst()
                queue.condition.unlock()
                job()
                if idleWork != nil {
                    queue.condition.lock()
                    queue.busyUntil = Date().addingTimeInterval(idleWindow)
                    queue.condition.unlock()
                }
            }
        }
        thread.name = name
        thread.stackSize = stackSize
        thread.qualityOfService = .userInitiated
        thread.start()
    }

    deinit { shutdown() }

    /// Runs `body` on the dedicated thread and returns its result.
    public func run<T>(_ body: @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<T, Error>) in
            let accepted = enqueue {
                do { continuation.resume(returning: try body()) } catch { continuation.resume(throwing: error) }
            }
            if !accepted { continuation.resume(throwing: MeshError.shutDown) }
        }
    }

    /// Lets queued jobs finish, then ends the thread.
    public func shutdown() {
        queue.condition.lock()
        queue.stopped = true
        queue.condition.signal()
        queue.condition.unlock()
    }

    private func enqueue(_ job: @escaping () -> Void) -> Bool {
        queue.condition.lock()
        defer { queue.condition.unlock() }
        if queue.stopped { return false }
        queue.jobs.append(job)
        queue.condition.signal()
        return true
    }
}

/// A runner owned by an executor: created on its thread and only ever called there.
final class HostedRunner: @unchecked Sendable {
    let executor: StageExecutor
    private var runner: StageRunner?
    private(set) var slice: StageSlice?
    /// Whether the loaded runner holds the vision tower (read from any thread after `load`).
    private(set) var hostsVisionTower = false

    init(executor: StageExecutor) { self.executor = executor }

    func load(_ factory: @escaping () throws -> StageRunner) async throws -> StageSlice {
        try await executor.run { [self] in
            let made = try factory()
            runner = made
            slice = made.slice
            hostsVisionTower = made.hostsVisionTower
            return made.slice
        }
    }

    func reset(slot: Int = 0) async throws {
        try await executor.run { [self] in
            guard let runner else { throw MeshError.notReady("no stage loaded") }
            try runner.reset(slot: slot)
        }
    }

    /// Output and compute time in microseconds (measured on the executor thread).
    /// The output head on a state row sent back by the last stage; output and compute time.
    func head(state: StageState) async throws -> (StageOutput, UInt64) {
        try await executor.run { [self] in
            guard let runner else { throw MeshError.notReady("no stage loaded") }
            let started = DispatchTime.now().uptimeNanoseconds
            let output = try runner.head(state: state)
            return (output, (DispatchTime.now().uptimeNanoseconds - started) / 1000)
        }
    }

    /// `withHead: false`: a last stage leaves the output head to the origin (see `StageRunner`).
    /// `mark`: the conversation is marked after the pass, in the same job. A runner that cannot
    /// mark does not fail the pass: a later `fork` from that point is refused instead.
    func forward(
        ids: [Int32], positions: [Int32]? = nil, state: StageState?, slot: Int = 0, withHead: Bool = true,
        mark: Bool = false
    ) async throws -> (StageOutput, UInt64) {
        try await executor.run { [self] in
            guard let runner else { throw MeshError.notReady("no stage loaded") }
            let started = DispatchTime.now().uptimeNanoseconds
            let output = try withHead
                ? runner.forward(ids: ids, positions: positions, state: state, slot: slot)
                : runner.forwardWithoutHead(ids: ids, positions: positions, state: state, slot: slot)
            if mark { try? runner.mark(slot: slot) }
            return (output, (DispatchTime.now().uptimeNanoseconds - started) / 1000)
        }
    }

    /// EXPERIMENTAL: see `StageRunner.forwardRows`; output and compute time.
    func forwardRows(slots: [Int], ids: [Int32], state: StageState?) async throws -> (StageRowsOutput, UInt64) {
        try await executor.run { [self] in
            guard let runner else { throw MeshError.notReady("no stage loaded") }
            let started = DispatchTime.now().uptimeNanoseconds
            let output = try runner.forwardRows(slots: slots, ids: ids, state: state)
            return (output, (DispatchTime.now().uptimeNanoseconds - started) / 1000)
        }
    }

    func fork(from source: Int, to target: Int, keeping tokens: Int) async throws {
        try await executor.run { [self] in
            guard let runner else { throw MeshError.notReady("no stage loaded") }
            try runner.fork(from: source, to: target, keeping: tokens)
        }
    }

    /// The images of one prompt through the runner's vision tower; rows and compute time.
    func imageRows(of files: [Data]) async throws -> ([EncodedImageRows], UInt64) {
        try await executor.run { [self] in
            guard let runner else { throw MeshError.notReady("no stage loaded") }
            let started = DispatchTime.now().uptimeNanoseconds
            let rows = try runner.imageRows(of: files)
            return (rows, (DispatchTime.now().uptimeNanoseconds - started) / 1000)
        }
    }

    /// Releases the runner on its own thread.
    func unload() async {
        _ = try? await executor.run { [self] in runner = nil }
    }
}
