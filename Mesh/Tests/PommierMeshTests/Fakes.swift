import Foundation
import PommierCore
@testable import PommierMesh

/// Records calls into fake runners made from a thread other than the one that created them.
final class ThreadChecker: @unchecked Sendable {
    static let shared = ThreadChecker()
    private let lock = NSLock()
    private var violations: [String] = []

    func record(_ text: String) {
        lock.lock()
        violations.append(text)
        lock.unlock()
    }

    func removeLast() {
        lock.lock()
        if !violations.isEmpty { violations.removeLast() }
        lock.unlock()
    }

    var all: [String] {
        lock.lock()
        defer { lock.unlock() }
        return violations
    }
}

func currentThreadID() -> UInt64 {
    var id: UInt64 = 0
    pthread_threadid_np(nil, &id)
    return id
}

/// Deterministic stand-in for a model slice. The state is `width` 32-bit lanes per token; each
/// layer mixes the lanes with the layer index and the conversation history (like a KV cache), so
/// splitting the layers across stages gives exactly the result of one runner hosting them all.
final class FakeRunner: StageRunner {
    let slice: StageSlice
    let isLast: Bool
    let vocabulary: UInt32 = 50_000
    let owner: UInt64
    var history: UInt32 = 0
    var delay: TimeInterval
    private(set) var calls = 0

    init(slice: StageSlice, isLast: Bool, delay: TimeInterval = 0) {
        self.slice = slice
        self.isLast = isLast
        self.delay = delay
        self.owner = currentThreadID()
    }

    static func make(layers: Range<Int>, isLast: Bool, width: Int = 8, delay: TimeInterval = 0) -> FakeRunner {
        FakeRunner(slice: StageSlice(modelRepo: "example/fake-model", modelRevision: "r1", layers: layers,
                                     stateWidth: width, stateDType: .float32),
                   isLast: isLast, delay: delay)
    }

    private func check(_ what: String) {
        calls += 1
        if currentThreadID() != owner {
            ThreadChecker.shared.record("\(what) on layers \(slice.layers) from another thread")
        }
    }

    func reset() throws {
        check("reset")
        history = 0
    }

    /// Positions received by every runner, keyed by its layers, in call order.
    static let positionLog = PositionLog()

    func forward(ids: [Int32], positions: [Int32]?, state: StageState?) throws -> StageOutput {
        Self.positionLog.record(slice.layers, positions)
        return try forward(ids: ids, state: state)
    }

    func forward(ids: [Int32], state: StageState?) throws -> StageOutput {
        check("forward")
        if delay > 0 { Thread.sleep(forTimeInterval: delay) }
        let width = slice.stateWidth
        var lanes = [UInt32](repeating: 0, count: ids.count * width)
        if let state {
            guard state.bytes.count == lanes.count * 4 else { throw MeshError.protocolViolation("bad state size") }
            lanes = state.bytes.withUnsafeBytes { raw in
                (0..<lanes.count).map { UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
            }
        } else {
            for (row, id) in ids.enumerated() {
                for column in 0..<width { lanes[row * width + column] = UInt32(bitPattern: id) &+ UInt32(column) }
            }
        }
        for row in 0..<ids.count {
            let position = history &+ UInt32(row)
            for layer in slice.layers {
                for column in 0..<width {
                    let i = row * width + column
                    lanes[i] = (lanes[i] &* 2_654_435_761) ^ (UInt32(layer) &* 40_503 &+ position &* 97 &+ UInt32(column))
                }
            }
        }
        history &+= UInt32(ids.count)
        if isLast {
            let lastRow = lanes[((ids.count - 1) * width)...]
            let mixed = lastRow.reduce(UInt32(2_166_136_261)) { ($0 ^ $1) &* 16_777_619 }
            return .token(Int32(mixed % vocabulary))
        }
        var bytes = Data(capacity: lanes.count * 4)
        for lane in lanes { withUnsafeBytes(of: lane.littleEndian) { bytes.append(contentsOf: $0) } }
        return .state(StageState(width: width, dtype: .float32, bytes: bytes))
    }
}

/// What one runner hosting every layer generates: the expected output of any pipeline.
func referenceTokens(layers: Int, prompt: [Int32], maxTokens: Int, stop: Set<Int32> = []) throws -> [Int32] {
    let runner = FakeRunner.make(layers: 0..<layers, isLast: true)
    guard case .token(var current) = try runner.forward(ids: prompt, state: nil) else { return [] }
    var tokens: [Int32] = []
    while tokens.count < maxTokens, !stop.contains(current) {
        tokens.append(current)
        if tokens.count >= maxTokens { break }
        guard case .token(let next) = try runner.forward(ids: [current], state: nil) else { return [] }
        current = next
    }
    return tokens
}

final class PositionLog: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [Range<Int>: [[Int32]?]] = [:]
    func record(_ layers: Range<Int>, _ positions: [Int32]?) {
        lock.lock(); entries[layers, default: []].append(positions); lock.unlock()
    }
    func calls(_ layers: Range<Int>) -> [[Int32]?] {
        lock.lock(); defer { lock.unlock() }; return entries[layers] ?? []
    }
    func clear() { lock.lock(); entries = [:]; lock.unlock() }
}
