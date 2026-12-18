import Foundation
import PommierEngine
import PommierMesh

/// Stack size of the thread hosting an MLX stage. MLX's graph evaluation recurses deeply on
/// long graphs; 64 MiB is what the original two-device prototype ran with.
public let engineStackSize = 64 << 20

/// The executor every engine stage must run on: one dedicated thread with a large stack.
public func makeEngineExecutor(name: String = "pommier.engine") -> StageExecutor {
    // A GPU left idle while the other stages compute slows down: measured on an M5, 20 layers take
    // 11 ms a token back to back and 33 ms with 40 ms of rest before each. The stage's thread keeps
    // it busy with a tiny product for a second after each job. POMMIER_KEEP_WARM=0 turns this off.
    let setting = ProcessInfo.processInfo.environment["POMMIER_KEEP_WARM"] ?? UserDefaults.standard.string(forKey: "POMMIER_KEEP_WARM")
    if setting == "0" { return StageExecutor(name: name, stackSize: engineStackSize) }
    let work: @Sendable () -> Void = { Stage.warmBurst() }
    return StageExecutor(name: name, stackSize: engineStackSize, idleWork: work)
}

/// Which stage holds the model's vision tower (the engine's type, for code that does not import it).
public typealias VisionLoading = PommierEngine.VisionLoading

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
/// The tower can live on another stage instead (`vision: .host` there, `.elsewhere` on the first
/// stage): that stage encodes the image files the origin sends it (`imageRows(of:)`), and the
/// first stage queues the rows it gets back (`images(from:)`), exactly as its own.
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
        model: ModelFiles, layers: Range<Int>, finalStage: Bool = false, chunkSize: Int = Chunking.defaultSize,
        stats: ConversationStats = ConversationStats(), vision: VisionLoading = .automatic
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
        stage = try Stage(directory: model.directory, first: layers.lowerBound, last: layers.upperBound, vision: vision)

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
    /// The image tokens, when this first stage places image rows in a prompt (its own tower's, or
    /// another device's with `vision: .elsewhere`).
    public var visionTokens: VisionTokens? { stage.visionTokens }
    /// Whether this stage holds the vision tower.
    public var hostsVisionTower: Bool { stage.hostsVisionTower }

    /// The vision tower for another device: preprocesses and encodes the image files here, and
    /// returns each image's rows as the tower produced them (bytes and number type unchanged).
    public func imageRows(of files: [Data]) throws -> [EncodedImageRows] {
        try stage.encodeImages(files).map { image in
            guard let code = image.featureDTypeCode, let dtype = StateDType(rawValue: code) else {
                throw RuntimeError.unsupported("the vision tower's number type")
            }
            let grid = image.grid
            return EncodedImageRows(
                sourceWidth: image.sourceWidth, sourceHeight: image.sourceHeight, resizedWidth: image.resizedWidth,
                resizedHeight: image.resizedHeight, gridT: grid.t, gridH: grid.h, gridW: grid.w,
                features: StageState(width: image.featureWidth, dtype: dtype, bytes: image.featureBytes()))
        }
    }

    /// Images another device's tower encoded, ready for `queueImages` and `positions`.
    public func images(from rows: [EncodedImageRows]) throws -> [EncodedImage] {
        try rows.map { image in
            // The state is a whole number of copies of a token's embedding, which an image row replaces.
            guard image.features.width > 0, model.stateWidth % image.features.width == 0 else {
                throw RuntimeError.invalidArgument(
                    "image rows of width \(image.features.width) for a model whose state is \(model.stateWidth) wide")
            }
            return try EncodedImage(
                sourceWidth: image.sourceWidth, sourceHeight: image.sourceHeight, resizedWidth: image.resizedWidth,
                resizedHeight: image.resizedHeight, grid: (image.gridT, image.gridH, image.gridW),
                featureWidth: image.features.width, featureDTypeCode: image.features.dtype.rawValue,
                featureBytes: image.features.bytes)
        }
    }

    /// Runs the vision tower once over the images of one prompt (file bytes, in order).
    public func encodeImages(_ files: [Data]) throws -> [EncodedImage] { try stage.encodeImages(files) }

    /// Queues image features for the next image placeholders read (dropped by `reset`).
    /// Conversations a stage keeps at once.
    public static var slotCount: Int { Stage.slotCount }

    public func queueImages(_ images: [EncodedImage]) { stage.queueImages(images) }

    /// The same for the conversation of `slot`: the features wait with that conversation, whatever
    /// other slots read in between.
    public func queueImages(_ images: [EncodedImage], slot: Int) throws {
        try stage.select(slot: slot)
        stage.queueImages(images)
    }

    /// The (t, h, w) rotary positions of a whole expanded prompt holding `images`.
    public func positions(prompt: [Int32], images: [EncodedImage]) throws -> [Int32] {
        try stage.positions(prompt: prompt, images: images)
    }
    /// Wired memory limit applied by MLX (0: none).
    public var wiredLimitBytes: Int { stage.wiredLimitBytes }
    public var workingSetBytes: Int { stage.workingSetBytes }
    /// DEVELOPMENT: where the last stage's time went since the last reset (empty without `-POMMIER_PROFILE 1`).
    public var profileSummary: String {
        stage.profile.summary + ExpertUsage.chunkProfileSummary + (NESegment.summary.isEmpty ? "" : "; " + NESegment.summary.replacingOccurrences(of: "\n", with: "; "))
            + (stage.draftCalls > 0
                ? String(format: "; MTP head: %d calls, %.1f ms each", stage.draftCalls, Double(stage.draftMicroseconds) / Double(stage.draftCalls) / 1000) : "")
    }
    public static var activeMemoryBytes: Int { Stage.activeMemoryBytes }
    public static var peakMemoryBytes: Int { Stage.peakMemoryBytes }

    public func reset() throws {
        if let previous = stats.reset() { onConversationEnd?(previous) }
        stage.profile = .init()
        if Stage.profiling { ExpertUsage.startChunkProfile() }
        NESegment.resetStats()
        try stage.reset()
    }

    public func forward(ids: [Int32], state: StageState?) throws -> StageOutput {
        try forward(ids: ids, positions: nil, state: state)
    }

    // Conversation slots. The mesh always calls with a slot (0 by default). The statistics and
    // the profile are those of the stage, every slot together.
    public func reset(slot: Int) throws {
        try stage.select(slot: slot)
        try reset()
    }

    public func forward(ids: [Int32], positions: [Int32]?, state: StageState?, slot: Int) throws -> StageOutput {
        try stage.select(slot: slot)
        return try forward(ids: ids, positions: positions, state: state)
    }

    // Copies of a conversation's first tokens (see `Stage.fork`). Everything a conversation holds
    // on a device is in its stage's slot, the first stage's n-gram context included; the output
    // head (`head(state:)`, when it runs at the origin) keeps nothing between two rows.
    public func mark(slot: Int) throws {
        try stage.select(slot: slot)
        try stage.mark()
    }

    public func fork(from source: Int, to target: Int, keeping tokens: Int) throws {
        try stage.fork(from: source, to: target, keeping: tokens)
    }

    public func forward(ids: [Int32], positions: [Int32]?, state: StageState?) throws -> StageOutput {
        let started = DispatchTime.now().uptimeNanoseconds
        defer {
            stats.record(tokens: ids.count, microseconds: (DispatchTime.now().uptimeNanoseconds - started) / 1000)
        }
        // DEVELOPMENT (speculative passes): markers before the ids ask every stage to take back the
        // drafts of the previous pass, and say how many of this pass's last rows are drafts.
        let (rewound, drafts, ids) = Speculation.split(ids)
        if rewound { try stage.rewindToCheckpoint() }
        guard !ids.isEmpty else { throw RuntimeError.invalidArgument("forward with no token") }
        // A pass with drafts runs in one chunk, which keeps the checkpoint before them.
        let checkpoint = drafts > 0 && chunks(ids.count).count == 1 ? ids.count - drafts : nil
        if let positions, positions.count != 3 * ids.count {
            throw RuntimeError.invalidArgument("\(positions.count) positions for \(ids.count) tokens")
        }
        func positionRows(_ range: Range<Int>) -> [Int32]? { positions.map { Array($0[(3 * range.lowerBound)..<(3 * range.upperBound)]) } }
        switch role {
        case .first:
            if state != nil { throw RuntimeError.invalidArgument("the first stage takes no incoming state") }
            var bytes = Data()
            for range in chunks(ids.count) {
                bytes.append(try stage.forward(
                    ids: Array(ids[range]), streams: nil, positions: positionRows(range), checkpointAfter: checkpoint))
            }
            return .state(try outgoing(bytes))
        case .middle:
            let incoming = try requireState(state, rows: ids.count)
            stage.setIncomingState(width: incoming.width, dtype: Stage.dtype(code: incoming.dtype.rawValue))
            var bytes = Data()
            for range in chunks(ids.count) {
                bytes.append(try stage.forward(
                    ids: Array(ids[range]), streams: rows(incoming, range), positions: positionRows(range),
                    checkpointAfter: checkpoint))
            }
            return .state(try outgoing(bytes))
        case .last:
            let incoming = try requireState(state, rows: ids.count)
            if stage.drafts, positions == nil {
                var output = Stage.SpeculativeOutput(rows: [], drafts: [])
                for (index, range) in chunks(ids.count).enumerated() {
                    output = try stage.forwardSpeculative(
                        ids: Array(ids[range]), drafts: checkpoint == nil ? 0 : drafts, rewound: rewound && index == 0,
                        streams: rows(incoming, range), width: incoming.width,
                        dtype: Stage.dtype(code: incoming.dtype.rawValue), count: TokenSampler.candidateCount)
                }
                return .candidates(Speculation.pack(
                    rows: output.rows.map { row in zip(row.ids, row.logits).map { TokenCandidate(id: $0, logit: $1) } },
                    drafts: output.drafts))
            }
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

    /// EXPERIMENTAL (POMMIER_BATCH_ROWS=1): one new token of each of several conversations in one
    /// pass (see `Stage.forwardRows`). A last stage answers the candidates of every row.
    public func forwardRows(slots: [Int], ids: [Int32], state: StageState?) throws -> StageRowsOutput {
        let started = DispatchTime.now().uptimeNanoseconds
        defer {
            stats.record(tokens: ids.count, microseconds: (DispatchTime.now().uptimeNanoseconds - started) / 1000)
        }
        guard !ids.isEmpty, slots.count == ids.count else {
            throw RuntimeError.invalidArgument("\(ids.count) rows for \(slots.count) slots")
        }
        switch role {
        case .first:
            if state != nil { throw RuntimeError.invalidArgument("the first stage takes no incoming state") }
            return .state(try outgoing(try stage.forwardRows(slots: slots, ids: ids, streams: nil)))
        case .middle:
            let incoming = try requireState(state, rows: ids.count)
            stage.setIncomingState(width: incoming.width, dtype: Stage.dtype(code: incoming.dtype.rawValue))
            return .state(try outgoing(try stage.forwardRows(slots: slots, ids: ids, streams: incoming.bytes)))
        case .last:
            let incoming = try requireState(state, rows: ids.count)
            let rows = try stage.forwardRowsToCandidates(
                slots: slots, ids: ids, streams: incoming.bytes, width: incoming.width,
                dtype: Stage.dtype(code: incoming.dtype.rawValue), count: TokenSampler.candidateCount)
            return .candidates(rows.map { zip($0.ids, $0.logits).map { TokenCandidate(id: $0, logit: $1) } })
        }
    }

    // The output head at the origin: the last stage returns the streams of its last row, and the
    // origin's stage chooses the candidates. No MTP drafts on this path.
    public func forwardWithoutHead(ids: [Int32], positions: [Int32]?, state: StageState?, slot: Int) throws -> StageOutput {
        guard role == .last else { return try forward(ids: ids, positions: positions, state: state, slot: slot) }
        try stage.select(slot: slot)
        let started = DispatchTime.now().uptimeNanoseconds
        defer {
            stats.record(tokens: ids.count, microseconds: (DispatchTime.now().uptimeNanoseconds - started) / 1000)
        }
        guard !ids.isEmpty, !ids.contains(where: { $0 < 0 }) else {
            throw RuntimeError.unsupported("speculative passes with the output head at the origin")
        }
        if let positions, positions.count != 3 * ids.count {
            throw RuntimeError.invalidArgument("\(positions.count) positions for \(ids.count) tokens")
        }
        let incoming = try requireState(state, rows: ids.count)
        stage.setIncomingState(width: incoming.width, dtype: Stage.dtype(code: incoming.dtype.rawValue))
        var last = Data()
        for range in chunks(ids.count) {
            // The stage's own width and type change to its output's after the first call.
            stage.setIncomingState(width: incoming.width, dtype: Stage.dtype(code: incoming.dtype.rawValue))
            last = try stage.forward(
                ids: Array(ids[range]), streams: rows(incoming, range),
                positions: positions.map { Array($0[(3 * range.lowerBound)..<(3 * range.upperBound)]) })
        }
        let out = try outgoing(last)
        let rowBytes = out.width * out.dtype.byteSize
        return .state(StageState(width: out.width, dtype: out.dtype, bytes: last.subdata(in: (last.endIndex - rowBytes)..<last.endIndex)))
    }

    public func head(state: StageState) throws -> StageOutput {
        let top = try stage.candidates(
            streams: state.bytes, width: state.width, dtype: Stage.dtype(code: state.dtype.rawValue),
            count: TokenSampler.candidateCount)
        return .candidates(zip(top.ids, top.logits).map { TokenCandidate(id: $0, logit: $1) })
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
    /// 256 tokens; POMMIER_CHUNK_SIZE changes it for a measurement (every device of the ring
    /// must then be started with the same value).
    public static let defaultSize = Int(ProcessInfo.processInfo.environment["POMMIER_CHUNK_SIZE"] ?? "").flatMap { $0 > 0 ? $0 : nil } ?? 256

    public static func ranges(count: Int, size: Int) -> [Range<Int>] {
        guard count > 0 else { return [] }
        let size = max(1, size)
        return stride(from: 0, to: count, by: size).map { $0..<min($0 + size, count) }
    }
}

/// DEVELOPMENT: how a speculative pass travels in today's messages, until the wire protocol has
/// fields for it. Before the ids of a pass, the origin may put a rewind marker (every stage takes
/// back the drafts of the previous pass) and a draft count (its last rows are drafts: every stage
/// keeps a checkpoint before them). A last stage with the model's MTP head answers with the
/// candidates of the row before the drafts and of each draft, then its drafts for the next pass,
/// packed in one candidate list.
public enum Speculation {
    public static let rewindMarker: Int32 = -1
    static let rowMarker: Int32 = -2
    static let draftMarker: Int32 = -3
    /// `draftCount(k)`: the last `k` rows of the pass are drafts.
    static let draftCountBase: Int32 = -100

    public static func draftCount(_ k: Int) -> Int32 { draftCountBase - Int32(k) }

    /// The markers at the start of `ids`, and the ids after them.
    public static func split(_ ids: [Int32]) -> (rewind: Bool, drafts: Int, ids: [Int32]) {
        var rewind = false
        var drafts = 0
        var index = 0
        while index < ids.count, ids[index] < 0 {
            if ids[index] == rewindMarker { rewind = true } else if ids[index] <= draftCountBase { drafts = Int(draftCountBase - ids[index]) }
            index += 1
        }
        return (rewind, drafts, Array(ids[index...]))
    }

    public static func pack(rows: [[TokenCandidate]], drafts: [Int32]) -> [TokenCandidate] {
        var packed: [TokenCandidate] = []
        for (index, row) in rows.enumerated() {
            if index > 0 { packed.append(TokenCandidate(id: rowMarker, logit: 0)) }
            packed += row
        }
        if !drafts.isEmpty {
            packed.append(TokenCandidate(id: draftMarker, logit: 0))
            packed += drafts.map { TokenCandidate(id: $0, logit: 0) }
        }
        return packed
    }

    /// The candidates of each row and the drafts; a plain list is one row without drafts.
    public static func unpack(_ candidates: [TokenCandidate]) -> (rows: [[TokenCandidate]], drafts: [Int32]) {
        var rows: [[TokenCandidate]] = [[]]
        for (index, candidate) in candidates.enumerated() {
            if candidate.id == rowMarker {
                rows.append([])
            } else if candidate.id == draftMarker {
                return (rows, candidates[(index + 1)...].map(\.id))
            } else {
                rows[rows.count - 1].append(candidate)
            }
        }
        return (rows, [])
    }
}
