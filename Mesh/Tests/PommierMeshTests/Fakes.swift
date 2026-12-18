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
    /// This runner cannot copy a conversation.
    var refusesForks = false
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
        marks[slot] = nil
    }

    /// The lengths at which each slot's conversation was marked.
    private var marks: [Int: Set<UInt32>] = [:]
    /// Copies made by every runner, keyed by its layers, in call order.
    static let forkLog = ForkLog()

    func mark(slot: Int) throws {
        select(slot)
        marks[slot, default: []].insert(history)
    }

    func fork(from source: Int, to target: Int, keeping tokens: Int) throws {
        check("fork")
        if refusesForks { throw MeshError.protocolViolation("this runner copies nothing") }
        let held = source == slot ? history : parked[source] ?? 0
        guard tokens > 0, UInt32(tokens) == held || marks[source]?.contains(UInt32(tokens)) == true else {
            throw MeshError.protocolViolation("slot \(source) was not marked at \(tokens) tokens")
        }
        if target == slot { history = UInt32(tokens) } else { parked[target] = UInt32(tokens) }
        marks[target] = (marks[source] ?? []).filter { $0 <= UInt32(tokens) }
        Self.forkLog.record(slice.layers, [source, target, tokens])
    }

    /// The histories of the conversations set aside, by slot; `history` is the current slot's.
    private var parked: [Int: UInt32] = [:]
    private var slot = 0

    private func select(_ target: Int) {
        guard target != slot else { return }
        parked[slot] = history
        history = parked.removeValue(forKey: target) ?? 0
        slot = target
    }

    func reset(slot: Int) throws {
        select(slot)
        try reset()
    }

    func forward(ids: [Int32], positions: [Int32]?, state: StageState?, slot: Int) throws -> StageOutput {
        select(slot)
        return try forward(ids: ids, positions: positions, state: state)
    }

    private var skipHead = false

    func forwardWithoutHead(ids: [Int32], positions: [Int32]?, state: StageState?, slot: Int) throws -> StageOutput {
        select(slot)
        skipHead = true
        defer { skipHead = false }
        guard case .state(let all) = try forward(ids: ids, positions: positions, state: state) else {
            throw MeshError.protocolViolation("no state")
        }
        let row = slice.stateWidth * 4
        return .state(StageState(width: all.width, dtype: all.dtype, bytes: all.bytes.suffix(row)))
    }

    /// The head of the reference runner, on one row of lanes.
    func head(state: StageState) throws -> StageOutput {
        check("head")
        let lanes = state.bytes.withUnsafeBytes { raw in
            (0..<(state.bytes.count / 4)).map { UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
        }
        let mixed = lanes.reduce(UInt32(2_166_136_261)) { ($0 ^ $1) &* 16_777_619 }
        return .candidates([TokenCandidate(id: Int32(mixed % vocabulary), logit: 0)])
    }

    /// This runner holds the (fake) vision tower; `failsImages` makes its encoding fail.
    var hostsVisionTower = false
    var failsImages = false

    /// What the fake tower makes of one image file: one 16-bit row of two values per byte.
    static func rows(of file: Data) -> EncodedImageRows {
        var bytes = Data()
        for byte in file { bytes.append(contentsOf: [byte, byte ^ 0xFF, byte &+ 1, 0x3C]) }
        return EncodedImageRows(
            sourceWidth: file.count * 10, sourceHeight: 7, resizedWidth: file.count * 2, resizedHeight: 2, gridT: 1, gridH: 1,
            gridW: file.count, features: StageState(width: 2, dtype: .float16, bytes: bytes))
    }

    func imageRows(of files: [Data]) throws -> [EncodedImageRows] {
        check("imageRows")
        if failsImages { throw MeshError.protocolViolation("the image could not be decoded") }
        return files.map(Self.rows(of:))
    }

    /// Positions received by every runner, keyed by its layers, in call order.
    static let positionLog = PositionLog()

    func forward(ids: [Int32], positions: [Int32]?, state: StageState?) throws -> StageOutput {
        Self.positionLog.record(slice.layers, positions)
        return try forward(ids: ids, state: state)
    }

    /// One row per conversation, each run as its own one-token pass on its slot.
    func forwardRows(slots: [Int], ids: [Int32], state: StageState?) throws -> StageRowsOutput {
        let row = slice.stateWidth * 4
        var bytes = Data()
        var candidates: [[TokenCandidate]] = []
        for (index, (slot, id)) in zip(slots, ids).enumerated() {
            select(slot)
            let incoming = state.map { StageState(width: $0.width, dtype: $0.dtype, bytes: Data($0.bytes[(index * row)..<((index + 1) * row)])) }
            switch try forward(ids: [id], state: incoming) {
            case .token(let token): candidates.append([TokenCandidate(id: token, logit: 0)])
            case .state(let next): bytes.append(next.bytes)
            default: throw MeshError.protocolViolation("unexpected output")
            }
        }
        if isLast { return .candidates(candidates) }
        return .state(StageState(width: slice.stateWidth, dtype: .float32, bytes: bytes))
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
        if isLast && !skipHead {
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

final class ForkLog: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [Range<Int>: [[Int]]] = [:]
    func record(_ layers: Range<Int>, _ fork: [Int]) {
        lock.lock(); entries[layers, default: []].append(fork); lock.unlock()
    }
    func calls(_ layers: Range<Int>) -> [[Int]] {
        lock.lock(); defer { lock.unlock() }; return entries[layers] ?? []
    }
    func clear() { lock.lock(); entries = [:]; lock.unlock() }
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
