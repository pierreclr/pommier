import Foundation
import PommierCore

// Control plane between the devices of an orchard: who is there, who is a member, what each
// device holds, and what the coordinating device asks of the others. It is separate from the
// pipeline protocol (Mesh's `WireProtocol`), which carries hidden states and tokens.
//
// Frame: magic "PMCP" (4 bytes), protocol version (u16, little-endian), payload length (u32,
// little-endian, at most `ControlProtocol.maxPayloadBytes`), then the payload: one
// `ControlEnvelope` in JSON. A frame larger than the limit is refused from its header, before
// anything is buffered. Every request gets exactly one answer on the same connection.
//
// Messages a device that is not a member may send: `describe`, `knock`, and `knockAnswer` to a
// device that knocked at its door. Everything else from a non-member is refused (`notMember`).
//
// SECURITY: plaintext, and the sender id is claimed, not proven (see Mesh's PeerAuthorizer.swift).
// All bytes go through `ControlConnection`, the one place where TLS would be added.

public enum ControlProtocol {
    public static let version: UInt16 = 1
    /// "PMCP".
    public static let magic: [UInt8] = [0x50, 0x4D, 0x43, 0x50]
    public static let headerBytes = 10
    public static let maxPayloadBytes = 1 << 20
    /// Bonjour type of the control listener. The pipeline keeps `_pommier._tcp`.
    public static let serviceType = "_pommier-ctl._tcp"
    public static let appVersion = "0.1"
}

/// A model, or part of it, held on a device's disk.
public struct InstalledModel: Codable, Hashable, Sendable {
    public var repo: String
    /// Layer ranges present. A full model directory lists `0..<layerCount`.
    public var layers: [Range<Int>]
    public var bytesOnDisk: UInt64
    /// Identity of the language model in these files (see `ModelIdentity`), when known.
    public var identity: String?
    /// The files come from a local full model directory (development shortcut), not a download.
    public var fromLocalDirectory: Bool

    public init(repo: String, layers: [Range<Int>], bytesOnDisk: UInt64, identity: String? = nil, fromLocalDirectory: Bool = false) {
        self.repo = repo
        self.layers = layers
        self.bytesOnDisk = bytesOnDisk
        self.identity = identity
        self.fromLocalDirectory = fromLocalDirectory
    }

    /// Whether one installed range covers `needed`.
    public func covers(_ needed: Range<Int>) -> Bool {
        layers.contains { $0.lowerBound <= needed.lowerBound && needed.upperBound <= $0.upperBound }
    }
}

/// What a device says about itself (`describe`), and the base of its state reports.
public struct DeviceDescription: Codable, Hashable, Sendable {
    public var info: DeviceInfo
    public var lentMemoryBytes: UInt64
    public var installs: [InstalledModel]
    public var appVersion: String
    public var protocolVersion: UInt16
    /// The device's IPv4 addresses on the local network, and the port of its control listener.
    /// Peers connect to them directly over Wi-Fi: resolving the Bonjour service again can
    /// return the host name and port of a previous launch for a long time.
    public var addresses: [String]?
    public var controlPort: UInt16?

    public init(
        info: DeviceInfo, lentMemoryBytes: UInt64, installs: [InstalledModel], appVersion: String = ControlProtocol.appVersion,
        protocolVersion: UInt16 = ControlProtocol.version, addresses: [String]? = nil, controlPort: UInt16? = nil
    ) {
        self.addresses = addresses
        self.controlPort = controlPort
        self.info = info
        self.lentMemoryBytes = lentMemoryBytes
        self.installs = installs
        self.appVersion = appVersion
        self.protocolVersion = protocolVersion
    }

    public var id: DeviceID { info.id }
}

/// A slice download on one device.
public struct DownloadStatus: Codable, Hashable, Sendable {
    public var repo: String
    public var layers: Range<Int>
    public var fraction: Double
    /// Set when the download stopped on an error; a new `assign` retries it.
    public var failure: String?

    public init(repo: String, layers: Range<Int>, fraction: Double, failure: String? = nil) {
        self.repo = repo
        self.layers = layers
        self.fraction = fraction
        self.failure = failure
    }
}

/// The pipeline stage of one device.
public enum StageStatus: Codable, Hashable, Sendable {
    case none
    case loading(StageSpec)
    case loaded(StageSpec, memoryBytes: UInt64)
    case failed(StageSpec, message: String)

    public var spec: StageSpec? {
        switch self {
        case .none: return nil
        case .loading(let spec), .loaded(let spec, _), .failed(let spec, _): return spec
        }
    }
}

/// A device's state, sent to every member every few seconds and on every change.
public struct StateReport: Codable, Hashable, Sendable {
    public var description: DeviceDescription
    public var usedMemoryBytes: UInt64
    public var download: DownloadStatus?
    public var stage: StageStatus
    /// What the device is doing, as its card shows it.
    public var activity: DeviceActivity
    /// Mean compute time per generated token of its stage, over the last conversation.
    public var millisecondsPerToken: Double?
    /// Path and round trip this device measured to other members.
    public var paths: [DeviceID: LinkPath]
    public var sentAt: Date

    public init(
        description: DeviceDescription, usedMemoryBytes: UInt64 = 0, download: DownloadStatus? = nil,
        stage: StageStatus = .none, activity: DeviceActivity = .idle, millisecondsPerToken: Double? = nil, paths: [DeviceID: LinkPath] = [:],
        sentAt: Date = Date()
    ) {
        self.description = description
        self.usedMemoryBytes = usedMemoryBytes
        self.download = download
        self.stage = stage
        self.activity = activity
        self.millisecondsPerToken = millisecondsPerToken
        self.paths = paths
        self.sentAt = sentAt
    }
}

/// What a hosting device must load.
public struct StageSpec: Codable, Hashable, Sendable {
    public var repo: String
    public var layers: Range<Int>
    /// The stage answers with tokens even though its layers do not end the model (development
    /// orchards limited to their first layers).
    public var finalStage: Bool
    /// Language-model identity every stage must share (see `ModelIdentity`).
    public var identity: String
    /// The model's real layer count (the pipeline may use fewer in development).
    public var modelLayerCount: Int
    /// Peer-to-peer Wi-Fi on the pipeline links (only when the chosen path needs it).
    public var peerToPeer: Bool
    /// The device of the ring that holds the model's vision tower and encodes the images. The
    /// stage of that device loads the tower beside its layers, and fails to load when its model
    /// directory lacks it; the origin, when it is another device, does not load its own. A stage
    /// reported as loaded with this spec therefore has the tower. `nil`: the origin encodes when
    /// its directory holds the tower.
    public var visionHost: DeviceID?

    public init(
        repo: String, layers: Range<Int>, finalStage: Bool, identity: String, modelLayerCount: Int, peerToPeer: Bool,
        visionHost: DeviceID? = nil
    ) {
        self.visionHost = visionHost
        self.repo = repo
        self.layers = layers
        self.finalStage = finalStage
        self.identity = identity
        self.modelLayerCount = modelLayerCount
        self.peerToPeer = peerToPeer
    }
}

/// One slice to have on disk.
public struct SliceAssignment: Codable, Hashable, Sendable {
    public var repo: String
    public var layers: Range<Int>
    /// The model's real layer count.
    public var modelLayerCount: Int

    public init(repo: String, layers: Range<Int>, modelLayerCount: Int) {
        self.repo = repo
        self.layers = layers
        self.modelLayerCount = modelLayerCount
    }
}

/// Orders from the coordinating device to a hosting member.
public enum OrchardCommand: Codable, Hashable, Sendable {
    /// Have this slice on disk: download what is missing (from the Hub) and report progress.
    case assign(SliceAssignment)
    /// Load this stage and serve it on the pipeline listener.
    case load(StageSpec)
    /// Release the stage.
    case unload
    /// Delete every slice of this model, cancelling a download.
    case delete(repo: String)
}

/// A measured path to a peer.
public struct LinkPath: Codable, Hashable, Sendable {
    public var kind: LinkKind
    public var medianMilliseconds: Double
    /// Only with enough samples (see `TokenTimes.p95MinimumSamples`).
    public var p95Milliseconds: Double?
    public var samples: Int
    /// Interface the connection used, e.g. "en0", "awdl0", "lo0".
    public var interface: String?

    public init(kind: LinkKind, medianMilliseconds: Double, p95Milliseconds: Double? = nil, samples: Int, interface: String? = nil) {
        self.kind = kind
        self.medianMilliseconds = medianMilliseconds
        self.p95Milliseconds = p95Milliseconds
        self.samples = samples
        self.interface = interface
    }
}

public enum RefusalCode: String, Codable, Hashable, Sendable {
    case notMember, versionMismatch, badRequest, failed
}

public enum ControlMessage: Codable, Hashable, Sendable {
    /// "Who are you?" Answered by `description` to anyone.
    case describe
    case description(DeviceDescription)
    /// The sender asks to join; the receiver's owner answers in a pop-up.
    case knock(DeviceDescription)
    /// The receiver of a knock answers it.
    case knockAnswer(accepted: Bool, DeviceDescription)
    /// The sender removed the receiver from its orchard: the receiver forgets the sender too.
    case remove
    /// A member tells the receiver that this device was accepted into the orchard on the
    /// sender (whose owner answered its knock): the orchard is one group, so the receiver adds
    /// it too. Only accepted from a member.
    case introduce(DeviceDescription)
    /// A member removed this device from the orchard: the receiver forgets it too.
    case forget(DeviceID)
    case report(StateReport)
    /// The orchard's current plan, from the coordinating device.
    case plan(OrchardPlan)
    case command(OrchardCommand)
    /// Measure the paths to these members and answer with `measurements`.
    case measure(peers: [DeviceID])
    case measurements([DeviceID: LinkPath])
    case ping
    case pong
    case ok
    case refused(code: RefusalCode, message: String)

    /// Messages a non-member may send.
    public var allowedFromStrangers: Bool {
        switch self {
        case .describe, .knock, .knockAnswer, .ping: return true
        default: return false
        }
    }
}

public struct ControlEnvelope: Codable, Hashable, Sendable {
    public var sender: DeviceID
    public var message: ControlMessage

    public init(sender: DeviceID, message: ControlMessage) {
        self.sender = sender
        self.message = message
    }
}

public enum ControlError: Error, Hashable, Sendable, CustomStringConvertible {
    case badMagic
    case unsupportedVersion(UInt16)
    case frameTooLarge(Int)
    case malformed(String)
    case unreachable(DeviceID, String)
    case timeout(String)
    case refused(RefusalCode, String)
    case closed

    public var description: String {
        switch self {
        case .badMagic: return "not a Pommier control peer"
        case .unsupportedVersion(let v): return "control protocol version \(v) is not supported (this device speaks \(ControlProtocol.version))"
        case .frameTooLarge(let n): return "control frame of \(n) bytes exceeds the \(ControlProtocol.maxPayloadBytes)-byte limit"
        case .malformed(let why): return "malformed control message: \(why)"
        case .unreachable(let device, let why): return "\(device) is unreachable: \(why)"
        case .timeout(let what): return "timed out: \(what)"
        case .refused(let code, let message): return "refused (\(code.rawValue)): \(message)"
        case .closed: return "connection closed"
        }
    }
}

/// Encoding and decoding of control frames.
public enum ControlCodec {
    static let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.dateEncodingStrategy = .millisecondsSince1970
        return e
    }()
    static let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .millisecondsSince1970
        return d
    }()

    public static func encode(_ envelope: ControlEnvelope) throws -> Data {
        let payload = try encoder.encode(envelope)
        guard payload.count <= ControlProtocol.maxPayloadBytes else { throw ControlError.frameTooLarge(payload.count) }
        var frame = Data(ControlProtocol.magic)
        withUnsafeBytes(of: ControlProtocol.version.littleEndian) { frame.append(contentsOf: $0) }
        withUnsafeBytes(of: UInt32(payload.count).littleEndian) { frame.append(contentsOf: $0) }
        frame.append(payload)
        return frame
    }

    /// Reads a header; returns the payload length.
    public static func payloadLength(header: Data) throws -> Int {
        let bytes = [UInt8](header)
        guard bytes.count == ControlProtocol.headerBytes else { throw ControlError.malformed("short header") }
        guard Array(bytes[0..<4]) == ControlProtocol.magic else { throw ControlError.badMagic }
        let version = UInt16(bytes[4]) | UInt16(bytes[5]) << 8
        guard version == ControlProtocol.version else { throw ControlError.unsupportedVersion(version) }
        let length = Int(UInt32(bytes[6]) | UInt32(bytes[7]) << 8 | UInt32(bytes[8]) << 16 | UInt32(bytes[9]) << 24)
        guard length <= ControlProtocol.maxPayloadBytes else { throw ControlError.frameTooLarge(length) }
        guard length > 0 else { throw ControlError.malformed("empty payload") }
        return length
    }

    public static func decode(payload: Data) throws -> ControlEnvelope {
        do {
            return try decoder.decode(ControlEnvelope.self, from: payload)
        } catch {
            throw ControlError.malformed("\(error)")
        }
    }

    /// Decodes one whole frame (header and payload).
    public static func decode(frame: Data) throws -> ControlEnvelope {
        guard frame.count >= ControlProtocol.headerBytes else { throw ControlError.malformed("short frame") }
        let start = frame.startIndex
        let length = try payloadLength(header: frame.subdata(in: start..<(start + ControlProtocol.headerBytes)))
        guard frame.count == ControlProtocol.headerBytes + length else { throw ControlError.malformed("frame length") }
        return try decode(payload: frame.subdata(in: (start + ControlProtocol.headerBytes)..<frame.endIndex))
    }
}
