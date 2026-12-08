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
}

extension StageRunner {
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
    }

    private let queue: Queue
    private let thread: Thread

    /// - Parameter stackSize: engines may recurse deeply; 16 MiB by default.
    public init(name: String = "pommier.stage", stackSize: Int = 16 << 20) {
        let queue = Queue()
        self.queue = queue
        thread = Thread {
            while true {
                queue.condition.lock()
                while queue.jobs.isEmpty && !queue.stopped { queue.condition.wait() }
                if queue.jobs.isEmpty && queue.stopped {
                    queue.condition.unlock()
                    return
                }
                let job = queue.jobs.removeFirst()
                queue.condition.unlock()
                job()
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

    init(executor: StageExecutor) { self.executor = executor }

    func load(_ factory: @escaping () throws -> StageRunner) async throws -> StageSlice {
        try await executor.run { [self] in
            let made = try factory()
            runner = made
            slice = made.slice
            return made.slice
        }
    }

    func reset() async throws {
        try await executor.run { [self] in
            guard let runner else { throw MeshError.notReady("no stage loaded") }
            try runner.reset()
        }
    }

    /// Output and compute time in microseconds (measured on the executor thread).
    func forward(ids: [Int32], positions: [Int32]? = nil, state: StageState?) async throws -> (StageOutput, UInt64) {
        try await executor.run { [self] in
            guard let runner else { throw MeshError.notReady("no stage loaded") }
            let started = DispatchTime.now().uptimeNanoseconds
            let output = try runner.forward(ids: ids, positions: positions, state: state)
            return (output, (DispatchTime.now().uptimeNanoseconds - started) / 1000)
        }
    }

    /// Releases the runner on its own thread.
    func unload() async {
        _ = try? await executor.run { [self] in runner = nil }
    }
}
