import Foundation
import PommierCore

// Wire protocol of the pipeline, independent of the transport.
//
// Frame: `length: u32` (little-endian, bytes that follow, at least 1) then `type: u8` then the
// payload. All integers little-endian. Strings: `u16` byte count then UTF-8. Lists: a count,
// then the items; every count is checked against the bytes actually present before anything is
// allocated, so a peer's length field never causes an allocation larger than the frame itself,
// and frames larger than `WireLimits.maxFrameBytes` are refused before being buffered.
//
// Session: the upstream side sends `hello` (magic, protocol version, role, session, model,
// state format, route), the receiver answers `welcome` or `error`. Then:
//   origin → stage 0 → … → last stage : `forward`, `reset`, `probe` (one way, hop by hop)
//
// A `forward` may carry the tokens' (t, h, w) rotary positions: a prompt holding an image places
// its image tokens on a 2D grid, so every stage with attention layers needs them. Version 2 added
// them; text-only forwards are encoded as in version 1. Version 3 added the candidates of a
// `result`: the most likely next tokens with their scores, best first, so that the origin can
// draw one (sampling) instead of always taking the first. Version 4 added the conversation slot
// of a `forward` and of a `reset`: a stage keeps several conversations side by side, so that two
// can be in flight around the ring at once. A `forward` in slot 0 is encoded as in version 3.
// It also added the output head at the origin: a `forward` may ask the last stage for the state of
// its last row (`lastState`) instead of a `result`, and the origin chooses the token itself.
// Version 5 added `fork`: a new conversation that starts like another one takes a copy of their
// common start on every stage instead of reading it again. A `forward` may ask every stage to
// mark its conversation after the pass, as a point such a copy can start from; a `forward` that
// does not is encoded as in version 4.
//   origin → stage 0 → … → last stage : `fork` (one way, hop by hop, like `reset`)
// Version 6 added the image encoder on a stage: the origin sends the image files of a prompt
// (`encodeImages`) down the pipeline; the first stage that holds the model's vision tower encodes
// them and answers `encodedImages` to its upstream, which relays it up to the origin like an
// `error`. The rows travel as the tower produced them, byte for byte, with their number type.
//   origin → stage 0 → … → the vision host : `encodeImages` (hop by hop, until a stage has the tower)
//   the vision host → its upstream → … → origin : `encodedImages`
// EXPERIMENTAL, without a version change (only sent when POMMIER_BATCH_ROWS=1 is set; a peer that
// does not know them refuses the frame): `forwardRows` carries one new token of each of several
// conversations in ONE pass, row i continuing slot `slots[i]`; the last stage answers `rowResults`,
// one candidate list per row, in the same order.
//   origin → stage 0 → … → last stage : `forwardRows`; last stage → origin : `rowResults`
//   last stage → origin (return channel): `result` or `lastState`, `resetDone`, `forkDone`, `probeResult`
//   any stage → its upstream            : `error` (relayed up to the origin)
//   either way on any link              : `ping` / `pong`

public enum WireProtocol {
    /// Version of this protocol. A peer with another version is refused at handshake.
    public static let version: UInt16 = 6
    /// "PMSH": first bytes of every hello, to reject a stranger speaking another protocol.
    public static let magic: [UInt8] = [0x50, 0x4D, 0x53, 0x48]
}

public struct WireLimits: Hashable, Sendable {
    /// Largest frame accepted (bytes after the length field). Prompt reading sends the state of
    /// every prompt token at once: 4096 tokens × 4096 values × 2 bytes is 32 MiB.
    public var maxFrameBytes: Int = 128 << 20
    public var maxStringBytes: Int = 1024
    public var maxErrorMessageBytes: Int = 4096
    public var maxRouteHops: Int = 16
    public var maxTimings: Int = 64
    public var maxMeasurements: Int = 64
    /// Images of one prompt. Their bytes, and the rows that come back (about 5 MiB for a
    /// 1,240-token image in 16-bit values), must also fit in one frame.
    public var maxImages: Int = 64

    public init(maxFrameBytes: Int = 128 << 20) { self.maxFrameBytes = maxFrameBytes }
}

/// Number format of the state passed between stages (codes match the engine's).
public enum StateDType: UInt8, Hashable, Codable, Sendable {
    case float16 = 0, bfloat16 = 1, float32 = 2
    public var byteSize: Int { self == .float32 ? 4 : 2 }
}

/// One possible next token and its score (the model's logit) at the last stage.
public struct TokenCandidate: Hashable, Sendable {
    public var id: Int32
    public var logit: Float

    public init(id: Int32, logit: Float) {
        self.id = id
        self.logit = logit
    }
}

/// Hidden state of a batch of tokens: `rows × width` values, raw bytes.
public struct StageState: Hashable, Sendable {
    public var width: Int
    public var dtype: StateDType
    public var bytes: Data
    public init(width: Int, dtype: StateDType, bytes: Data) {
        self.width = width
        self.dtype = dtype
        self.bytes = bytes
    }
}

/// One image a stage's vision tower encoded, as the origin needs it to place the image in a prompt.
public struct EncodedImageRows: Hashable, Sendable {
    /// Size of the decoded image, and the size it was resized to before patching, in pixels.
    public var sourceWidth: Int
    public var sourceHeight: Int
    public var resizedWidth: Int
    public var resizedHeight: Int
    /// The patch grid (t, h, w) the image was cut into: the prompt's rotary positions follow it.
    public var gridT: Int
    public var gridH: Int
    public var gridW: Int
    /// One row per image placeholder of the prompt, as the tower produced them.
    public var features: StageState

    public init(
        sourceWidth: Int, sourceHeight: Int, resizedWidth: Int, resizedHeight: Int, gridT: Int, gridH: Int, gridW: Int,
        features: StageState
    ) {
        self.sourceWidth = sourceWidth
        self.sourceHeight = sourceHeight
        self.resizedWidth = resizedWidth
        self.resizedHeight = resizedHeight
        self.gridT = gridT
        self.gridH = gridH
        self.gridW = gridW
        self.features = features
    }

    /// Placeholders the image takes in the prompt.
    public var tokenCount: Int {
        let rowBytes = features.width * features.dtype.byteSize
        return rowBytes > 0 ? features.bytes.count / rowBytes : 0
    }
}

/// Where a stage can be reached.
public enum StageAddress: Hashable, Sendable, CustomStringConvertible {
    /// Host name or IP literal; an IPv6 link-local address carries its zone (`fe80::1%en8`).
    case hostPort(host: String, port: UInt16)
    /// Bonjour service name, resolved by each node on its own network (zones differ per device).
    case service(name: String, type: String, domain: String)

    public static func service(named name: String) -> StageAddress {
        .service(name: name, type: ServiceAdvertisement.serviceType, domain: "local.")
    }

    /// Parses "host:port", "[v6]:port" or "[fe80::1%en8]:port".
    public init?(parsing text: String) {
        guard let colon = text.lastIndex(of: ":") else { return nil }
        var host = String(text[..<colon])
        guard let port = UInt16(text[text.index(after: colon)...]) else { return nil }
        if host.hasPrefix("[") && host.hasSuffix("]") { host = String(host.dropFirst().dropLast()) }
        guard !host.isEmpty else { return nil }
        self = .hostPort(host: host, port: port)
    }

    public var description: String {
        switch self {
        case .hostPort(let host, let port): return host.contains(":") ? "[\(host)]:\(port)" : "\(host):\(port)"
        case .service(let name, let type, let domain): return "\(name).\(type).\(domain)"
        }
    }
}

/// One stage of the route announced at handshake.
public struct RouteHop: Hashable, Sendable {
    public var device: DeviceID
    public var layers: Range<Int>
    public var address: StageAddress
    public init(device: DeviceID, layers: Range<Int>, address: StageAddress) {
        self.device = device
        self.layers = layers
        self.address = address
    }
}

/// Link tuning carried by the hello so every node applies the origin's choice downstream.
public struct LinkTuning: Hashable, Sendable {
    /// Use peer-to-peer Wi-Fi (Network.framework `includePeerToPeer`): devices reach each other
    /// without a shared router. On by default.
    public var peerToPeer: Bool = true
    /// Mark pipeline traffic as interactive (`NWParameters.serviceClass = .interactiveVoice`).
    /// Off by default; its effect has not been measured.
    public var interactiveServiceClass: Bool = false
    /// While tokens flow, send a small ping on every outgoing link this often (0 = off), to
    /// test whether it keeps a dozing Wi-Fi radio awake. Off by default; not measured.
    public var keepAwakeIntervalMilliseconds: UInt16 = 0
    /// Stop the keep-awake pings after this long without a forward.
    public var keepAwakeIdleMilliseconds: UInt16 = 2000

    public init(
        peerToPeer: Bool = true, interactiveServiceClass: Bool = false,
        keepAwakeIntervalMilliseconds: UInt16 = 0, keepAwakeIdleMilliseconds: UInt16 = 2000
    ) {
        self.peerToPeer = peerToPeer
        self.interactiveServiceClass = interactiveServiceClass
        self.keepAwakeIntervalMilliseconds = keepAwakeIntervalMilliseconds
        self.keepAwakeIdleMilliseconds = keepAwakeIdleMilliseconds
    }

    /// Interactive service class and 20 ms keep-awake pings, to be benchmarked against `.init()`.
    public static let lowLatencyExperiment = LinkTuning(
        interactiveServiceClass: true, keepAwakeIntervalMilliseconds: 20)
}

public enum SessionRole: UInt8, Hashable, Sendable {
    /// Carries `forward` / `reset` / `probe` down the pipeline.
    case pipeline = 0
    /// Opened by the origin to the last stage, which sends results back on it.
    case returnChannel = 1
    /// Only answers pings (latency measurement of any member).
    case probe = 2
}

public struct Hello: Hashable, Sendable {
    public var version: UInt16 = WireProtocol.version
    public var role: SessionRole
    public var session: UInt64
    public var sender: DeviceID
    public var modelRepo: String
    public var modelRevision: String
    public var stateWidth: UInt32
    public var stateDType: StateDType
    public var tuning: LinkTuning
    /// First hop is the receiver; the rest is what it must connect to downstream.
    public var route: [RouteHop]

    public init(
        role: SessionRole, session: UInt64, sender: DeviceID, modelRepo: String, modelRevision: String,
        stateWidth: UInt32, stateDType: StateDType, tuning: LinkTuning, route: [RouteHop]
    ) {
        self.role = role
        self.session = session
        self.sender = sender
        self.modelRepo = modelRepo
        self.modelRevision = modelRevision
        self.stateWidth = stateWidth
        self.stateDType = stateDType
        self.tuning = tuning
        self.route = route
    }
}

/// Compute time of one stage for one request.
public struct StageTiming: Hashable, Sendable {
    public var device: DeviceID
    public var layers: Range<Int>
    public var computeMicroseconds: UInt64
    public init(device: DeviceID, layers: Range<Int>, computeMicroseconds: UInt64) {
        self.device = device
        self.layers = layers
        self.computeMicroseconds = computeMicroseconds
    }
}

/// Round-trip statistics of one link, from pings.
public struct LinkStats: Hashable, Sendable {
    public var samples: Int
    public var minimumMicroseconds: UInt32
    public var medianMicroseconds: UInt32
    public var p95Microseconds: UInt32

    public init(samples: Int, minimumMicroseconds: UInt32, medianMicroseconds: UInt32, p95Microseconds: UInt32) {
        self.samples = samples
        self.minimumMicroseconds = minimumMicroseconds
        self.medianMicroseconds = medianMicroseconds
        self.p95Microseconds = p95Microseconds
    }

    /// Statistics of round-trip samples in microseconds (nearest-rank percentiles).
    public init?(roundTripsMicroseconds samples: [UInt64]) {
        guard !samples.isEmpty else { return nil }
        let sorted = samples.sorted()
        func rank(_ p: Double) -> UInt32 {
            let i = min(sorted.count - 1, max(0, Int((p * Double(sorted.count)).rounded(.up)) - 1))
            return UInt32(clamping: sorted[i])
        }
        self.init(samples: sorted.count, minimumMicroseconds: UInt32(clamping: sorted[0]),
                  medianMicroseconds: rank(0.5), p95Microseconds: rank(0.95))
    }

    public var medianMilliseconds: Double { Double(medianMicroseconds) / 1000 }
}

public struct LinkMeasurement: Hashable, Sendable {
    public var from: DeviceID
    public var to: DeviceID
    public var stats: LinkStats
    public init(from: DeviceID, to: DeviceID, stats: LinkStats) {
        self.from = from
        self.to = to
        self.stats = stats
    }
}

public enum WireErrorCode: UInt16, Hashable, Sendable {
    case unauthorized = 1
    case versionMismatch = 2
    case modelMismatch = 3
    case sliceMismatch = 4
    case peerUnavailable = 5
    case timeout = 6
    case runnerFailed = 7
    case protocolViolation = 8
    case notReady = 9
    case unknown = 0xFFFF
}

public enum WireMessage: Hashable, Sendable {
    case hello(Hello)
    case welcome(version: UInt16, responder: DeviceID, chain: [DeviceID])
    /// `slot`: the conversation to start again.
    case reset(requestID: UInt32, slot: UInt8 = 0)
    case resetDone(requestID: UInt32)
    /// `positions`: `nil`, or three values (t, h, w) per id, row by row. `slot`: the conversation
    /// the ids continue. `headAtOrigin`: the last stage answers `lastState` instead of `result`.
    /// `mark`: every stage remembers the conversation as it is after the pass, for a later `fork`.
    case forward(
        requestID: UInt32, ids: [Int32], positions: [Int32]?, state: StageState?, timings: [StageTiming], slot: UInt8 = 0,
        headAtOrigin: Bool = false, mark: Bool = false)
    /// Slot `to` becomes a copy of the first `keeping` tokens of slot `from`'s conversation, on
    /// every stage. `keeping` is a count slot `from` was marked at, or all it holds.
    case fork(requestID: UInt32, from: UInt8, to: UInt8, keeping: UInt32)
    case forkDone(requestID: UInt32)
    /// The last stage's state after the last row of a `forward` that asked for it (one row).
    case lastState(requestID: UInt32, state: StageState, timings: [StageTiming])
    /// `token` is the most likely next token; `candidates` holds it and the next most likely
    /// ones, best first (empty from a stage that only knows its best token).
    case result(requestID: UInt32, token: Int32, candidates: [TokenCandidate], timings: [StageTiming])
    case ping(nonce: UInt64)
    case pong(nonce: UInt64)
    case error(requestID: UInt32, code: WireErrorCode, device: DeviceID, message: String)
    case probe(requestID: UInt32, samples: UInt16, intervalMicroseconds: UInt32, measurements: [LinkMeasurement])
    case probeResult(requestID: UInt32, measurements: [LinkMeasurement])
    /// The image files of one prompt (PNG, JPEG, HEIC… as received), in order, for the first stage
    /// down the pipeline that holds the vision tower.
    case encodeImages(requestID: UInt32, images: [Data])
    /// The answer: one entry per image, in order, from `device`, whose tower took
    /// `computeMicroseconds` (preprocessing included).
    case encodedImages(requestID: UInt32, device: DeviceID, images: [EncodedImageRows], computeMicroseconds: UInt64)
    /// EXPERIMENTAL: one new token of each of several conversations in one pass; row i continues
    /// slot `slots[i]` with `ids[i]`. `state`: one row per id, `nil` from the origin without layers.
    case forwardRows(requestID: UInt32, slots: [UInt8], ids: [Int32], state: StageState?, timings: [StageTiming])
    /// EXPERIMENTAL: the answer to a `forwardRows`, the candidates of each row (best first), in order.
    case rowResults(requestID: UInt32, rows: [[TokenCandidate]], timings: [StageTiming])

    var typeCode: UInt8 {
        switch self {
        case .hello: return 1
        case .welcome: return 2
        case .reset: return 3
        case .resetDone: return 4
        case .forward: return 5
        case .result: return 6
        case .ping: return 7
        case .pong: return 8
        case .error: return 9
        case .probe: return 10
        case .probeResult: return 11
        case .lastState: return 12
        case .fork: return 13
        case .forkDone: return 14
        case .encodeImages: return 15
        case .encodedImages: return 16
        case .forwardRows: return 17
        case .rowResults: return 18
        }
    }
}

public enum WireError: Error, Hashable, Sendable, CustomStringConvertible {
    case truncated
    case emptyFrame
    case frameTooLarge(length: UInt64, limit: Int)
    case unknownMessageType(UInt8)
    case badMagic
    case unsupportedVersion(UInt16)
    case stringTooLong(Int)
    case invalidUTF8
    case tooManyItems(Int)
    case invalidValue(String)
    case trailingBytes(Int)

    public var description: String {
        switch self {
        case .truncated: return "frame ends early"
        case .emptyFrame: return "empty frame"
        case .frameTooLarge(let length, let limit): return "frame of \(length) bytes exceeds the \(limit)-byte limit"
        case .unknownMessageType(let code): return "unknown message type \(code)"
        case .badMagic: return "not a Pommier peer (bad magic)"
        case .unsupportedVersion(let version): return "protocol version \(version) is not supported (this side speaks \(WireProtocol.version))"
        case .stringTooLong(let count): return "string of \(count) bytes is too long"
        case .invalidUTF8: return "string is not UTF-8"
        case .tooManyItems(let count): return "list of \(count) items is too long"
        case .invalidValue(let what): return "invalid value: \(what)"
        case .trailingBytes(let count): return "\(count) unexpected bytes at the end of a frame"
        }
    }
}

// MARK: - Encoding

struct ByteWriter {
    var bytes: [UInt8] = []
    mutating func u8(_ v: UInt8) { bytes.append(v) }
    mutating func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { bytes.append(contentsOf: $0) } }
    mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { bytes.append(contentsOf: $0) } }
    mutating func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { bytes.append(contentsOf: $0) } }
    mutating func i32(_ v: Int32) { u32(UInt32(bitPattern: v)) }
    mutating func raw(_ data: Data) { bytes.append(contentsOf: data) }
    mutating func raw(_ data: [UInt8]) { bytes.append(contentsOf: data) }
    mutating func string(_ s: String, limit: Int) throws {
        let utf8 = Array(s.utf8)
        guard utf8.count <= limit, utf8.count <= Int(UInt16.max) else { throw WireError.stringTooLong(utf8.count) }
        u16(UInt16(utf8.count))
        raw(utf8)
    }
}

struct ByteReader {
    let bytes: [UInt8]
    var offset: Int
    let end: Int

    init(_ bytes: [UInt8], from: Int = 0) {
        self.bytes = bytes
        self.offset = from
        self.end = bytes.count
    }
    var remaining: Int { end - offset }

    mutating func take(_ n: Int) throws -> ArraySlice<UInt8> {
        guard n >= 0, n <= remaining else { throw WireError.truncated }
        defer { offset += n }
        return bytes[offset..<(offset + n)]
    }
    mutating func u8() throws -> UInt8 { try take(1).first! }
    mutating func u16() throws -> UInt16 { try little(UInt16.self) }
    mutating func u32() throws -> UInt32 { try little(UInt32.self) }
    mutating func u64() throws -> UInt64 { try little(UInt64.self) }
    mutating func i32() throws -> Int32 { Int32(bitPattern: try u32()) }

    private mutating func little<T: FixedWidthInteger>(_: T.Type) throws -> T {
        let slice = try take(MemoryLayout<T>.size)
        var value: T = 0
        for (shift, byte) in slice.enumerated() { value |= T(byte) << (8 * shift) }
        return value
    }

    mutating func string(limit: Int) throws -> String {
        let count = Int(try u16())
        guard count <= limit else { throw WireError.stringTooLong(count) }
        guard let s = String(bytes: try take(count), encoding: .utf8) else { throw WireError.invalidUTF8 }
        return s
    }

    /// A list count, refused when it exceeds `limit` or cannot fit in the remaining bytes.
    mutating func count(_ raw: Int, limit: Int, minimumItemBytes: Int) throws -> Int {
        guard raw <= limit else { throw WireError.tooManyItems(raw) }
        guard raw * minimumItemBytes <= remaining else { throw WireError.truncated }
        return raw
    }
}

public enum WireCodec {

    /// A whole frame: length, type, payload.
    public static func encodeFrame(_ message: WireMessage, limits: WireLimits = .init()) throws -> Data {
        var w = ByteWriter()
        w.u32(0)
        w.u8(message.typeCode)
        try encodePayload(message, into: &w, limits: limits)
        let length = w.bytes.count - 4
        guard length <= limits.maxFrameBytes else {
            throw WireError.frameTooLarge(length: UInt64(length), limit: limits.maxFrameBytes)
        }
        withUnsafeBytes(of: UInt32(length).littleEndian) { header in
            for i in 0..<4 { w.bytes[i] = header[i] }
        }
        return Data(w.bytes)
    }

    static func encodeRange(_ range: Range<Int>, into w: inout ByteWriter) throws {
        guard range.lowerBound >= 0, range.upperBound <= Int(UInt32.max) else {
            throw WireError.invalidValue("layer range \(range)")
        }
        w.u32(UInt32(range.lowerBound))
        w.u32(UInt32(range.upperBound))
    }

    static func encodeState(_ state: StageState, into w: inout ByteWriter) throws {
        guard state.width >= 0, state.width <= Int(UInt32.max), state.bytes.count <= Int(UInt32.max) else {
            throw WireError.invalidValue("state size")
        }
        w.u32(UInt32(state.width))
        w.u8(state.dtype.rawValue)
        w.u32(UInt32(state.bytes.count))
        w.raw(state.bytes)
    }

    static func decodeState(_ r: inout ByteReader) throws -> StageState {
        let width = Int(try r.u32())
        guard let dtype = StateDType(rawValue: try r.u8()) else { throw WireError.invalidValue("state dtype") }
        let byteCount = Int(try r.u32())
        return StageState(width: width, dtype: dtype, bytes: Data(try r.take(byteCount)))  // take() checks the bytes are present
    }

    static func encodeTimings(_ timings: [StageTiming], into w: inout ByteWriter, limits: WireLimits) throws {
        guard timings.count <= min(limits.maxTimings, 255) else { throw WireError.tooManyItems(timings.count) }
        w.u8(UInt8(timings.count))
        for timing in timings {
            try w.string(timing.device.rawValue, limit: limits.maxStringBytes)
            try encodeRange(timing.layers, into: &w)
            w.u64(timing.computeMicroseconds)
        }
    }

    static func encodeMeasurements(_ list: [LinkMeasurement], into w: inout ByteWriter, limits: WireLimits) throws {
        guard list.count <= min(limits.maxMeasurements, 255) else { throw WireError.tooManyItems(list.count) }
        w.u8(UInt8(list.count))
        for m in list {
            try w.string(m.from.rawValue, limit: limits.maxStringBytes)
            try w.string(m.to.rawValue, limit: limits.maxStringBytes)
            w.u16(UInt16(clamping: m.stats.samples))
            w.u32(m.stats.minimumMicroseconds)
            w.u32(m.stats.medianMicroseconds)
            w.u32(m.stats.p95Microseconds)
        }
    }

    static func encodePayload(_ message: WireMessage, into w: inout ByteWriter, limits: WireLimits) throws {
        switch message {
        case .hello(let h):
            w.raw(WireProtocol.magic)
            w.u16(h.version)
            w.u8(h.role.rawValue)
            w.u64(h.session)
            try w.string(h.sender.rawValue, limit: limits.maxStringBytes)
            try w.string(h.modelRepo, limit: limits.maxStringBytes)
            try w.string(h.modelRevision, limit: limits.maxStringBytes)
            w.u32(h.stateWidth)
            w.u8(h.stateDType.rawValue)
            w.u8((h.tuning.peerToPeer ? 1 : 0) | (h.tuning.interactiveServiceClass ? 2 : 0))
            w.u16(h.tuning.keepAwakeIntervalMilliseconds)
            w.u16(h.tuning.keepAwakeIdleMilliseconds)
            guard h.route.count <= min(limits.maxRouteHops, 255) else { throw WireError.tooManyItems(h.route.count) }
            w.u8(UInt8(h.route.count))
            for hop in h.route {
                try w.string(hop.device.rawValue, limit: limits.maxStringBytes)
                try encodeRange(hop.layers, into: &w)
                switch hop.address {
                case .hostPort(let host, let port):
                    w.u8(0)
                    try w.string(host, limit: limits.maxStringBytes)
                    w.u16(port)
                case .service(let name, let type, let domain):
                    w.u8(1)
                    try w.string(name, limit: limits.maxStringBytes)
                    try w.string(type, limit: limits.maxStringBytes)
                    try w.string(domain, limit: limits.maxStringBytes)
                }
            }
        case .welcome(let version, let responder, let chain):
            w.u16(version)
            try w.string(responder.rawValue, limit: limits.maxStringBytes)
            guard chain.count <= min(limits.maxRouteHops, 255) else { throw WireError.tooManyItems(chain.count) }
            w.u8(UInt8(chain.count))
            for id in chain { try w.string(id.rawValue, limit: limits.maxStringBytes) }
        case .reset(let id, let slot):
            w.u32(id)
            w.u8(slot)
        case .resetDone(let id):
            w.u32(id)
        case .fork(let id, let from, let to, let keeping):
            w.u32(id)
            w.u8(from)
            w.u8(to)
            w.u32(keeping)
        case .forkDone(let id):
            w.u32(id)
        case .forward(let id, let ids, let positions, let state, let timings, let slot, let headAtOrigin, let mark):
            w.u32(id)
            guard ids.count <= Int(UInt32.max) else { throw WireError.tooManyItems(ids.count) }
            w.u32(UInt32(ids.count))
            for token in ids { w.i32(token) }
            // Flags: 1 = a state follows, 2 = positions follow (3 per id), 4 = a slot follows them,
            // 8 = the output head is at the origin, 16 = the stages mark the conversation after the pass.
            if let positions, positions.count != 3 * ids.count {
                throw WireError.invalidValue("\(positions.count) positions for \(ids.count) tokens")
            }
            w.u8((state == nil ? 0 : 1) | (positions == nil ? 0 : 2) | (slot == 0 ? 0 : 4) | (headAtOrigin ? 8 : 0) | (mark ? 16 : 0))
            if let state { try encodeState(state, into: &w) }
            for position in positions ?? [] { w.i32(position) }
            if slot != 0 { w.u8(slot) }
            try encodeTimings(timings, into: &w, limits: limits)
        case .lastState(let id, let state, let timings):
            w.u32(id)
            try encodeState(state, into: &w)
            try encodeTimings(timings, into: &w, limits: limits)
        case .result(let id, let token, let candidates, let timings):
            w.u32(id)
            w.i32(token)
            try encodeTimings(timings, into: &w, limits: limits)
            guard candidates.count <= Int(UInt16.max) else { throw WireError.tooManyItems(candidates.count) }
            w.u16(UInt16(candidates.count))
            for candidate in candidates {
                w.i32(candidate.id)
                w.u32(candidate.logit.bitPattern)
            }
        case .ping(let nonce), .pong(let nonce):
            w.u64(nonce)
        case .error(let id, let code, let device, let text):
            w.u32(id)
            w.u16(code.rawValue)
            try w.string(device.rawValue, limit: limits.maxStringBytes)
            // Long messages are cut, never refused: an error must always get through.
            var cut = text
            while cut.utf8.count > limits.maxErrorMessageBytes { cut.removeLast() }
            try w.string(cut, limit: limits.maxErrorMessageBytes)
        case .probe(let id, let samples, let interval, let measurements):
            w.u32(id)
            w.u16(samples)
            w.u32(interval)
            try encodeMeasurements(measurements, into: &w, limits: limits)
        case .probeResult(let id, let measurements):
            w.u32(id)
            try encodeMeasurements(measurements, into: &w, limits: limits)
        case .encodeImages(let id, let images):
            w.u32(id)
            guard images.count <= min(limits.maxImages, 255) else { throw WireError.tooManyItems(images.count) }
            w.u8(UInt8(images.count))
            for image in images {
                guard image.count <= Int(UInt32.max) else { throw WireError.invalidValue("image size") }
                w.u32(UInt32(image.count))
                w.raw(image)
            }
        case .encodedImages(let id, let device, let images, let micros):
            w.u32(id)
            try w.string(device.rawValue, limit: limits.maxStringBytes)
            w.u64(micros)
            guard images.count <= min(limits.maxImages, 255) else { throw WireError.tooManyItems(images.count) }
            w.u8(UInt8(images.count))
            for image in images {
                let sizes = [
                    image.sourceWidth, image.sourceHeight, image.resizedWidth, image.resizedHeight, image.gridT, image.gridH,
                    image.gridW,
                ]
                guard sizes.allSatisfy({ $0 >= 0 && $0 <= Int(UInt32.max) }) else { throw WireError.invalidValue("image size") }
                for size in sizes { w.u32(UInt32(size)) }
                try encodeState(image.features, into: &w)
            }
        case .forwardRows(let id, let slots, let ids, let state, let timings):
            w.u32(id)
            guard slots.count == ids.count, ids.count <= Int(UInt16.max) else { throw WireError.tooManyItems(ids.count) }
            w.u16(UInt16(ids.count))
            for (slot, token) in zip(slots, ids) {
                w.u8(slot)
                w.i32(token)
            }
            w.u8(state == nil ? 0 : 1)
            if let state { try encodeState(state, into: &w) }
            try encodeTimings(timings, into: &w, limits: limits)
        case .rowResults(let id, let rows, let timings):
            w.u32(id)
            try encodeTimings(timings, into: &w, limits: limits)
            guard rows.count <= Int(UInt16.max) else { throw WireError.tooManyItems(rows.count) }
            w.u16(UInt16(rows.count))
            for row in rows {
                guard row.count <= Int(UInt16.max) else { throw WireError.tooManyItems(row.count) }
                w.u16(UInt16(row.count))
                for candidate in row {
                    w.i32(candidate.id)
                    w.u32(candidate.logit.bitPattern)
                }
            }
        }
    }

    // MARK: - Decoding

    /// Decodes one frame body (type byte and payload, without the length field).
    public static func decodeBody(_ body: [UInt8], limits: WireLimits = .init()) throws -> WireMessage {
        guard !body.isEmpty else { throw WireError.emptyFrame }
        var r = ByteReader(body, from: 1)
        let message: WireMessage
        switch body[0] {
        case 1: message = .hello(try decodeHello(&r, limits: limits))
        case 2:
            let version = try r.u16()
            let responder = DeviceID(try r.string(limit: limits.maxStringBytes))
            let n = try r.count(Int(try r.u8()), limit: limits.maxRouteHops, minimumItemBytes: 2)
            var chain: [DeviceID] = []
            for _ in 0..<n { chain.append(DeviceID(try r.string(limit: limits.maxStringBytes))) }
            message = .welcome(version: version, responder: responder, chain: chain)
        case 3:
            let id = try r.u32()
            message = .reset(requestID: id, slot: try r.u8())
        case 4: message = .resetDone(requestID: try r.u32())
        case 5:
            let id = try r.u32()
            let n = try r.count(Int(try r.u32()), limit: Int.max, minimumItemBytes: 4)
            var ids: [Int32] = []
            ids.reserveCapacity(n)  // bounded: n × 4 bytes are present in this frame
            for _ in 0..<n { ids.append(try r.i32()) }
            let flags = try r.u8()
            guard flags & ~31 == 0 else { throw WireError.invalidValue("forward flags") }
            var state: StageState?
            if flags & 1 != 0 { state = try decodeState(&r) }
            var positions: [Int32]?
            if flags & 2 != 0 {
                let count = try r.count(3 * n, limit: Int.max, minimumItemBytes: 4)
                var list: [Int32] = []
                list.reserveCapacity(count)  // bounded: count × 4 bytes are present in this frame
                for _ in 0..<count { list.append(try r.i32()) }
                positions = list
            }
            let slot = flags & 4 != 0 ? try r.u8() : 0
            message = .forward(
                requestID: id, ids: ids, positions: positions, state: state, timings: try decodeTimings(&r, limits: limits),
                slot: slot, headAtOrigin: flags & 8 != 0, mark: flags & 16 != 0)
        case 6:
            let id = try r.u32()
            let token = try r.i32()
            let timings = try decodeTimings(&r, limits: limits)
            let count = Int(try r.u16())
            var candidates: [TokenCandidate] = []
            for _ in 0..<count {
                // Each read checks the bytes present: a false count ends in `truncated`.
                let id = try r.i32()
                candidates.append(TokenCandidate(id: id, logit: Float(bitPattern: try r.u32())))
            }
            message = .result(requestID: id, token: token, candidates: candidates, timings: timings)
        case 7: message = .ping(nonce: try r.u64())
        case 8: message = .pong(nonce: try r.u64())
        case 9:
            let id = try r.u32()
            let code = WireErrorCode(rawValue: try r.u16()) ?? .unknown
            let device = DeviceID(try r.string(limit: limits.maxStringBytes))
            let text = try r.string(limit: limits.maxErrorMessageBytes)
            message = .error(requestID: id, code: code, device: device, message: text)
        case 10:
            let id = try r.u32()
            let samples = try r.u16()
            let interval = try r.u32()
            message = .probe(requestID: id, samples: samples, intervalMicroseconds: interval,
                             measurements: try decodeMeasurements(&r, limits: limits))
        case 11:
            let id = try r.u32()
            message = .probeResult(requestID: id, measurements: try decodeMeasurements(&r, limits: limits))
        case 12:
            let id = try r.u32()
            let state = try decodeState(&r)
            message = .lastState(requestID: id, state: state, timings: try decodeTimings(&r, limits: limits))
        case 13:
            let id = try r.u32()
            let from = try r.u8()
            let to = try r.u8()
            message = .fork(requestID: id, from: from, to: to, keeping: try r.u32())
        case 14: message = .forkDone(requestID: try r.u32())
        case 15:
            let id = try r.u32()
            let n = try r.count(Int(try r.u8()), limit: limits.maxImages, minimumItemBytes: 4)
            var images: [Data] = []
            for _ in 0..<n {
                let byteCount = Int(try r.u32())
                images.append(Data(try r.take(byteCount)))  // take() checks the bytes are present
            }
            message = .encodeImages(requestID: id, images: images)
        case 16:
            let id = try r.u32()
            let device = DeviceID(try r.string(limit: limits.maxStringBytes))
            let micros = try r.u64()
            let n = try r.count(Int(try r.u8()), limit: limits.maxImages, minimumItemBytes: 37)
            var images: [EncodedImageRows] = []
            for _ in 0..<n {
                var sizes: [Int] = []
                for _ in 0..<7 { sizes.append(Int(try r.u32())) }
                images.append(EncodedImageRows(
                    sourceWidth: sizes[0], sourceHeight: sizes[1], resizedWidth: sizes[2], resizedHeight: sizes[3],
                    gridT: sizes[4], gridH: sizes[5], gridW: sizes[6], features: try decodeState(&r)))
            }
            message = .encodedImages(requestID: id, device: device, images: images, computeMicroseconds: micros)
        case 17:
            let id = try r.u32()
            let n = try r.count(Int(try r.u16()), limit: Int(UInt16.max), minimumItemBytes: 5)
            var slots: [UInt8] = []
            var ids: [Int32] = []
            for _ in 0..<n {
                slots.append(try r.u8())
                ids.append(try r.i32())
            }
            let flags = try r.u8()
            guard flags & ~1 == 0 else { throw WireError.invalidValue("forwardRows flags") }
            let state = flags & 1 != 0 ? try decodeState(&r) : nil
            message = .forwardRows(requestID: id, slots: slots, ids: ids, state: state, timings: try decodeTimings(&r, limits: limits))
        case 18:
            let id = try r.u32()
            let timings = try decodeTimings(&r, limits: limits)
            let n = try r.count(Int(try r.u16()), limit: Int(UInt16.max), minimumItemBytes: 2)
            var rows: [[TokenCandidate]] = []
            for _ in 0..<n {
                let count = try r.count(Int(try r.u16()), limit: Int(UInt16.max), minimumItemBytes: 8)
                var row: [TokenCandidate] = []
                for _ in 0..<count {
                    let token = try r.i32()
                    row.append(TokenCandidate(id: token, logit: Float(bitPattern: try r.u32())))
                }
                rows.append(row)
            }
            message = .rowResults(requestID: id, rows: rows, timings: timings)
        default:
            throw WireError.unknownMessageType(body[0])
        }
        guard r.remaining == 0 else { throw WireError.trailingBytes(r.remaining) }
        return message
    }

    static func decodeRange(_ r: inout ByteReader) throws -> Range<Int> {
        let lower = Int(try r.u32())
        let upper = Int(try r.u32())
        guard lower <= upper else { throw WireError.invalidValue("layer range \(lower)..<\(upper)") }
        return lower..<upper
    }

    static func decodeHello(_ r: inout ByteReader, limits: WireLimits) throws -> Hello {
        guard Array(try r.take(4)) == WireProtocol.magic else { throw WireError.badMagic }
        let version = try r.u16()
        // Everything after the version may change between versions: stop here.
        guard version == WireProtocol.version else { throw WireError.unsupportedVersion(version) }
        guard let role = SessionRole(rawValue: try r.u8()) else { throw WireError.invalidValue("role") }
        let session = try r.u64()
        let sender = DeviceID(try r.string(limit: limits.maxStringBytes))
        let repo = try r.string(limit: limits.maxStringBytes)
        let revision = try r.string(limit: limits.maxStringBytes)
        let width = try r.u32()
        guard let dtype = StateDType(rawValue: try r.u8()) else { throw WireError.invalidValue("state dtype") }
        let flags = try r.u8()
        let tuning = LinkTuning(
            peerToPeer: flags & 1 != 0, interactiveServiceClass: flags & 2 != 0,
            keepAwakeIntervalMilliseconds: try r.u16(), keepAwakeIdleMilliseconds: try r.u16())
        let n = try r.count(Int(try r.u8()), limit: limits.maxRouteHops, minimumItemBytes: 13)
        var route: [RouteHop] = []
        for _ in 0..<n {
            let device = DeviceID(try r.string(limit: limits.maxStringBytes))
            let layers = try decodeRange(&r)
            let address: StageAddress
            switch try r.u8() {
            case 0:
                let host = try r.string(limit: limits.maxStringBytes)
                address = .hostPort(host: host, port: try r.u16())
            case 1:
                address = .service(
                    name: try r.string(limit: limits.maxStringBytes),
                    type: try r.string(limit: limits.maxStringBytes),
                    domain: try r.string(limit: limits.maxStringBytes))
            default: throw WireError.invalidValue("address kind")
            }
            route.append(RouteHop(device: device, layers: layers, address: address))
        }
        var hello = Hello(
            role: role, session: session, sender: sender, modelRepo: repo, modelRevision: revision,
            stateWidth: width, stateDType: dtype, tuning: tuning, route: route)
        hello.version = version
        return hello
    }

    static func decodeTimings(_ r: inout ByteReader, limits: WireLimits) throws -> [StageTiming] {
        let n = try r.count(Int(try r.u8()), limit: limits.maxTimings, minimumItemBytes: 18)
        var list: [StageTiming] = []
        for _ in 0..<n {
            let device = DeviceID(try r.string(limit: limits.maxStringBytes))
            let layers = try decodeRange(&r)
            list.append(StageTiming(device: device, layers: layers, computeMicroseconds: try r.u64()))
        }
        return list
    }

    static func decodeMeasurements(_ r: inout ByteReader, limits: WireLimits) throws -> [LinkMeasurement] {
        let n = try r.count(Int(try r.u8()), limit: limits.maxMeasurements, minimumItemBytes: 18)
        var list: [LinkMeasurement] = []
        for _ in 0..<n {
            let from = DeviceID(try r.string(limit: limits.maxStringBytes))
            let to = DeviceID(try r.string(limit: limits.maxStringBytes))
            let samples = Int(try r.u16())
            let stats = LinkStats(samples: samples, minimumMicroseconds: try r.u32(),
                                  medianMicroseconds: try r.u32(), p95Microseconds: try r.u32())
            list.append(LinkMeasurement(from: from, to: to, stats: stats))
        }
        return list
    }
}

/// Splits a byte stream into messages. Refuses a frame larger than the limit as soon as its
/// length field arrives, before buffering it.
public struct FrameDecoder: Sendable {
    public let limits: WireLimits
    private var buffer: [UInt8] = []
    private var start = 0

    public init(limits: WireLimits = .init()) { self.limits = limits }

    /// Bytes received but not yet decoded.
    public var bufferedByteCount: Int { buffer.count - start }

    public mutating func append(_ data: Data) { buffer.append(contentsOf: data) }
    public mutating func append(_ bytes: [UInt8]) { buffer.append(contentsOf: bytes) }

    /// Next complete message, `nil` when more bytes are needed. After an error the stream is
    /// out of sync: close the connection.
    public mutating func next() throws -> WireMessage? {
        guard bufferedByteCount >= 4 else { return nil }
        var length: UInt64 = 0
        for i in 0..<4 { length |= UInt64(buffer[start + i]) << (8 * i) }
        guard length > 0 else { throw WireError.emptyFrame }
        guard length <= UInt64(limits.maxFrameBytes) else {
            throw WireError.frameTooLarge(length: length, limit: limits.maxFrameBytes)
        }
        let total = 4 + Int(length)
        guard bufferedByteCount >= total else { return nil }
        let body = Array(buffer[(start + 4)..<(start + total)])
        start += total
        if start == buffer.count {
            buffer.removeAll(keepingCapacity: buffer.count <= 1 << 20)
            start = 0
        } else if start > 1 << 20 {
            buffer.removeFirst(start)
            start = 0
        }
        return try WireCodec.decodeBody(body, limits: limits)
    }
}
