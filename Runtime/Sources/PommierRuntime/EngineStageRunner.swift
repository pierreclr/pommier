import Foundation
import PommierEngine
import PommierMesh

/// Stack size of the thread hosting an MLX stage. MLX's graph evaluation recurses deeply on
/// long graphs; 64 MiB is what the original two-device prototype ran with.
public let engineStackSize = 64 << 20

/// The executor every engine stage must run on: one dedicated thread with a large stack.
public func makeEngineExecutor(name: String = "pommier.engine") -> StageExecutor {
    StageExecutor(name: name, stackSize: engineStackSize)
}

/// What a stage did during one conversation (between two resets). Thread-safe: written on the
/// executor thread, read by whoever prints the summary.
public final class ConversationStats: @unchecked Sendable {
    public struct Snapshot: Sendable {
        public var forwards = 0
        /// Tokens in calls of more than one token (prompt reading).
        public var promptTokens = 0
        public var promptMicroseconds: UInt64 = 0
        /// Calls of exactly one token (generation).
        public var decodeSteps = 0
        public var decodeMicroseconds: UInt64 = 0
        public var lastForward: Date?
        public var reported = true
    }

    private let lock = NSLock()
    private var current = Snapshot()

    public init() {}

    func record(tokens: Int, microseconds: UInt64) {
        lock.lock()
        current.forwards += 1
        if tokens > 1 {
            current.promptTokens += tokens
            current.promptMicroseconds += microseconds
        } else {
            current.decodeSteps += 1
            current.decodeMicroseconds += microseconds
        }
        current.lastForward = Date()
        current.reported = false
        lock.unlock()
    }

    /// Returns the activity not yet reported and marks it reported; `nil` if there is none.
    /// With `idleFor`, only when no forward came in for that long.
    public func takeUnreported(idleFor: TimeInterval? = nil) -> Snapshot? {
        lock.lock()
        defer { lock.unlock() }
        guard !current.reported, current.forwards > 0 else { return nil }
        if let idleFor, let last = current.lastForward, Date().timeIntervalSince(last) < idleFor { return nil }
        current.reported = true
        return current
    }

    /// Starts a new conversation; returns the previous one if it was not reported yet.
    func reset() -> Snapshot? {
        lock.lock()
        defer { lock.unlock() }
        let previous = current
        current = Snapshot()
        return previous.reported || previous.forwards == 0 ? nil : previous
    }
}

/// The real `StageRunner`: one slice of the model, run with MLX through `PommierEngine.Stage`.
///
/// - First stage (layers start at 0): embeds the token ids and returns the state.
/// - Middle stage: reads the previous stage's state and returns its own.
/// - Last stage (layers end at the model's last layer, or `finalStage` forced): returns the
///   most likely next token.
///
/// A first stage whose model directory holds the vision tower also encodes images: the origin
/// queues their features (`queueImages`) before reading a prompt whose image placeholders
/// take them, and sends every stage the prompt's (t, h, w) rotary positions.
///
/// Calls longer than `chunkSize` tokens are split, so the working memory of one call stays
/// bounded whatever the prompt length (the caller should also send chunks: a whole long
/// prompt's state may not fit in one network frame).
///
/// Create it, and call it, on one `StageExecutor` thread made by `makeEngineExecutor()`.
public final class EngineStageRunner: StageRunner {
    public enum Role: String, Sendable { case first, middle, last }

    public let slice: StageSlice
    public let role: Role
    public let model: ModelFiles
    public let chunkSize: Int
    public let stats: ConversationStats
    public let loadSeconds: Double
    private let stage: Stage

    /// Called on the executor thread when a conversation ends (reset) with what it did.
    public var onConversationEnd: ((ConversationStats.Snapshot) -> Void)?

    public init(
        model: ModelFiles, layers: Range<Int>, finalStage: Bool = false, chunkSize: Int = 256,
        stats: ConversationStats = ConversationStats()
    ) throws {
        try model.validate(layers: layers)
        guard chunkSize > 0 else { throw RuntimeError.invalidArgument("chunk size must be positive") }
        let isFirst = layers.lowerBound == 0
        let isLast = finalStage || layers.upperBound == model.layerCount
        if isFirst && isLast {
            throw RuntimeError.unsupported(
                "one stage holding both the first and the last layers (the engine has no single-device path yet)")
        }
        role = isFirst ? .first : (isLast ? .last : .middle)
        self.model = model
        self.chunkSize = chunkSize
        self.stats = stats
        let started = Date()
        stage = try Stage(directory: model.directory, first: layers.lowerBound, last: layers.upperBound)

        var dtype = model.stateDType
        if role == .first {
            // Warm up and learn the real state format from one token; the cache is reset after.
            let bytes = try stage.forward(ids: [0], streams: nil)
            guard let produced = StateDType(rawValue: Stage.code(of: stage.streamDType)),
                stage.streamWidth == model.stateWidth, bytes.count == model.stateWidth * produced.byteSize
            else {
                throw RuntimeError.invalidModel(
                    "the engine produced a state of width \(stage.streamWidth), the configuration says \(model.stateWidth)")
            }
            dtype = produced
            try stage.reset()
        }
        slice = model.slice(layers: layers, stateDType: dtype)
        loadSeconds = Date().timeIntervalSince(started)
    }

    /// Bytes of weights kept in memory (the on-disk lookup table excluded).
    public var residentWeightBytes: Int { stage.residentWeightBytes }
    /// Bytes of the vision tower's weights, included in `residentWeightBytes` (0 without one).
    public var visionTowerBytes: Int { stage.visionTowerBytes }
    /// The image tokens, when this first stage holds the vision tower.
    public var visionTokens: VisionTokens? { stage.visionTokens }

    /// Runs the vision tower once over the images of one prompt (file bytes, in order).
    public func encodeImages(_ files: [Data]) throws -> [EncodedImage] { try stage.encodeImages(files) }

    /// Queues image features for the next image placeholders read (dropped by `reset`).
    public func queueImages(_ images: [EncodedImage]) { stage.queueImages(images) }

    /// The (t, h, w) rotary positions of a whole expanded prompt holding `images`.
    public func positions(prompt: [Int32], images: [EncodedImage]) throws -> [Int32] {
        try stage.positions(prompt: prompt, images: images)
    }
    /// Wired memory limit applied by MLX (0: none).
    public var wiredLimitBytes: Int { stage.wiredLimitBytes }
    public static var activeMemoryBytes: Int { Stage.activeMemoryBytes }
    public static var peakMemoryBytes: Int { Stage.peakMemoryBytes }

    public func reset() throws {
        if let previous = stats.reset() { onConversationEnd?(previous) }
        try stage.reset()
    }

    public func forward(ids: [Int32], state: StageState?) throws -> StageOutput {
        try forward(ids: ids, positions: nil, state: state)
    }

    public func forward(ids: [Int32], positions: [Int32]?, state: StageState?) throws -> StageOutput {
        let started = DispatchTime.now().uptimeNanoseconds
        defer {
            stats.record(tokens: ids.count, microseconds: (DispatchTime.now().uptimeNanoseconds - started) / 1000)
        }
        guard !ids.isEmpty else { throw RuntimeError.invalidArgument("forward with no token") }
        if let positions, positions.count != 3 * ids.count {
            throw RuntimeError.invalidArgument("\(positions.count) positions for \(ids.count) tokens")
        }
        func positionRows(_ range: Range<Int>) -> [Int32]? { positions.map { Array($0[(3 * range.lowerBound)..<(3 * range.upperBound)]) } }
        switch role {
        case .first:
            if state != nil { throw RuntimeError.invalidArgument("the first stage takes no incoming state") }
            var bytes = Data()
            for range in chunks(ids.count) {
                bytes.append(try stage.forward(ids: Array(ids[range]), streams: nil, positions: positionRows(range)))
            }
            return .state(try outgoing(bytes))
        case .middle:
            let incoming = try requireState(state, rows: ids.count)
            stage.setIncomingState(width: incoming.width, dtype: Stage.dtype(code: incoming.dtype.rawValue))
            var bytes = Data()
            for range in chunks(ids.count) {
                bytes.append(try stage.forward(
                    ids: Array(ids[range]), streams: rows(incoming, range), positions: positionRows(range)))
            }
            return .state(try outgoing(bytes))
        case .last:
            let incoming = try requireState(state, rows: ids.count)
            var candidates: [TokenCandidate] = []
            // Only the last chunk's candidates matter: they follow the last row.
            for range in chunks(ids.count) {
                let top = try stage.forwardToCandidates(
                    ids: Array(ids[range]), streams: rows(incoming, range), width: incoming.width,
                    dtype: Stage.dtype(code: incoming.dtype.rawValue), positions: positionRows(range),
                    count: TokenSampler.candidateCount)
                candidates = zip(top.ids, top.logits).map { TokenCandidate(id: $0, logit: $1) }
            }
            return .candidates(candidates)
        }
    }

    private func chunks(_ count: Int) -> [Range<Int>] { Chunking.ranges(count: count, size: chunkSize) }

    private func requireState(_ state: StageState?, rows: Int) throws -> StageState {
        guard let state else { throw RuntimeError.invalidArgument("layers \(slice.layers) need the previous stage's state") }
        guard state.width > 0, state.bytes.count == rows * state.width * state.dtype.byteSize else {
            throw RuntimeError.invalidArgument(
                "state holds \(state.bytes.count) bytes for \(rows) tokens of width \(state.width)")
        }
        return state
    }

    private func rows(_ state: StageState, _ range: Range<Int>) -> Data {
        let rowBytes = state.width * state.dtype.byteSize
        if range.lowerBound == 0 && range.count * rowBytes == state.bytes.count { return state.bytes }
        let start = state.bytes.startIndex + range.lowerBound * rowBytes
        return state.bytes.subdata(in: start..<(start + range.count * rowBytes))
    }

    private func outgoing(_ bytes: Data) throws -> StageState {
        guard let dtype = StateDType(rawValue: Stage.code(of: stage.streamDType)) else {
            throw RuntimeError.unsupported("state number type")
        }
        return StageState(width: stage.streamWidth, dtype: dtype, bytes: bytes)
    }
}

/// Splits a run of tokens into consecutive chunks.
public enum Chunking {
    public static let defaultSize = 256

    public static func ranges(count: Int, size: Int) -> [Range<Int>] {
        guard count > 0 else { return [] }
        let size = max(1, size)
        return stride(from: 0, to: count, by: size).map { $0..<min($0 + size, count) }
    }
}
