import Foundation
import PommierCore

/// A device seen on the network (Bonjour TXT record of the control listener).
public struct PeerSighting: Hashable, Sendable {
    public var id: DeviceID
    public var name: String
    public var kind: DeviceKind
    public var protocolVersion: UInt16

    public init(id: DeviceID, name: String, kind: DeviceKind, protocolVersion: UInt16 = ControlProtocol.version) {
        self.id = id
        self.name = name
        self.kind = kind
        self.protocolVersion = protocolVersion
    }
}

/// Answers one request from a peer.
public typealias ControlHandler = @Sendable (ControlEnvelope) async -> ControlMessage

/// How control messages travel. The network implementation is `NetworkControlTransport`;
/// tests use `InMemoryControlNetwork`.
public protocol ControlTransport: AnyObject, Sendable {
    /// Starts listening and advertising.
    func start(advertising me: PeerSighting, handler: @escaping ControlHandler) async throws
    func stop()
    /// One request, one answer. Throws `ControlError` when the peer cannot be reached in time.
    func request(_ message: ControlMessage, to peer: DeviceID, timeout: TimeInterval) async throws -> ControlMessage
    /// Starts or stops browsing. Browsing on peer-to-peer Wi-Fi degrades established links, so
    /// the orchard stops it while a model is loaded (advertising goes on).
    func setBrowsing(_ enabled: Bool)
    /// Called with the current list of devices seen, on every change while browsing.
    var onSightings: (@Sendable ([PeerSighting]) -> Void)? { get set }
    /// Measures the candidate paths to `peer` (cable, Wi-Fi, direct wireless), keeps the best
    /// one for later requests, and returns it; `nil` when none answers.
    func measurePath(to peer: DeviceID, samples: Int) async -> LinkPath?
    /// The path last chosen for `peer`.
    func path(to peer: DeviceID) -> LinkPath?
    /// The port the control listener is bound to (0: unknown).
    var boundPort: UInt16 { get }
    /// Advertise and accept on peer-to-peer Wi-Fi too (the default), or not.
    func setPeerToPeer(_ enabled: Bool) async
    /// What `peer` says its local-network addresses and control port are.
    func setAddresses(_ addresses: [String], controlPort: UInt16, of peer: DeviceID)
}

extension ControlTransport {
    public var boundPort: UInt16 { 0 }
    public func setPeerToPeer(_ enabled: Bool) async {}
    public func setAddresses(_ addresses: [String], controlPort: UInt16, of peer: DeviceID) {}
}

// MARK: - In memory

/// Connects transports inside one process, for tests: requests go straight to the handler of
/// the target device. Devices can be cut off and brought back.
public final class InMemoryControlNetwork: @unchecked Sendable {
    private let lock = NSLock()
    private var handlers: [DeviceID: (PeerSighting, ControlHandler)] = [:]
    private var down: Set<DeviceID> = []
    private var transports: [DeviceID: InMemoryControlTransport] = [:]
    /// Round trip reported by `measurePath`.
    public var pathKind: LinkKind = .wifi
    public var pathMilliseconds: Double = 4

    public init() {}

    public func transport(for device: DeviceID) -> InMemoryControlTransport {
        lock.lock()
        defer { lock.unlock() }
        if let existing = transports[device] { return existing }
        let made = InMemoryControlTransport(network: self, me: device)
        transports[device] = made
        return made
    }

    /// The device stops answering (as if it quit or left the network).
    public func cut(_ device: DeviceID) {
        lock.lock()
        down.insert(device)
        lock.unlock()
        announce()
    }

    public func restore(_ device: DeviceID) {
        lock.lock()
        down.remove(device)
        lock.unlock()
        announce()
    }

    func register(_ device: DeviceID, sighting: PeerSighting, handler: @escaping ControlHandler) {
        lock.lock()
        handlers[device] = (sighting, handler)
        lock.unlock()
        announce()
    }

    func unregister(_ device: DeviceID) {
        lock.lock()
        handlers[device] = nil
        lock.unlock()
        announce()
    }

    func deliver(_ envelope: ControlEnvelope, to device: DeviceID) async throws -> ControlMessage {
        lock.lock()
        let entry = handlers[device]
        let unreachable = down.contains(device) || down.contains(envelope.sender)
        lock.unlock()
        guard let entry, !unreachable else { throw ControlError.unreachable(device, "not on the network") }
        // Through the codec, so tests exercise the encoding of every message.
        let decoded = try ControlCodec.decode(frame: try ControlCodec.encode(envelope))
        let answer = await entry.1(decoded)
        let back = try ControlCodec.decode(frame: try ControlCodec.encode(ControlEnvelope(sender: device, message: answer)))
        return back.message
    }

    func sightings(excluding me: DeviceID) -> [PeerSighting] {
        lock.lock()
        defer { lock.unlock() }
        return handlers.filter { $0.key != me && !down.contains($0.key) }.map(\.value.0).sorted { $0.id.rawValue < $1.id.rawValue }
    }

    func isUp(_ device: DeviceID) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return handlers[device] != nil && !down.contains(device)
    }

    private func announce() {
        lock.lock()
        let all = Array(transports.values)
        lock.unlock()
        for transport in all { transport.announce() }
    }
}

public final class InMemoryControlTransport: ControlTransport, @unchecked Sendable {
    private weak var network: InMemoryControlNetwork?
    private let me: DeviceID
    private let lock = NSLock()
    private var browsing = false
    private var chosen: [DeviceID: LinkPath] = [:]
    public var onSightings: (@Sendable ([PeerSighting]) -> Void)?

    init(network: InMemoryControlNetwork, me: DeviceID) {
        self.network = network
        self.me = me
    }

    public var isBrowsing: Bool {
        lock.lock()
        defer { lock.unlock() }
        return browsing
    }

    public func start(advertising sighting: PeerSighting, handler: @escaping ControlHandler) async throws {
        network?.register(me, sighting: sighting, handler: handler)
    }

    public func stop() { network?.unregister(me) }

    public func request(_ message: ControlMessage, to peer: DeviceID, timeout: TimeInterval) async throws -> ControlMessage {
        guard let network else { throw ControlError.closed }
        return try await network.deliver(ControlEnvelope(sender: me, message: message), to: peer)
    }

    public func setBrowsing(_ enabled: Bool) {
        lock.lock()
        browsing = enabled
        lock.unlock()
        if enabled { announce() }
    }

    func announce() {
        guard isBrowsing, let network, network.isUp(me) else { return }
        onSightings?(network.sightings(excluding: me))
    }

    public func measurePath(to peer: DeviceID, samples: Int) async -> LinkPath? {
        guard let network, network.isUp(peer) else { return nil }
        let path = LinkPath(kind: network.pathKind, medianMilliseconds: network.pathMilliseconds, samples: samples, interface: "test0")
        lock.lock()
        chosen[peer] = path
        lock.unlock()
        return path
    }

    public func path(to peer: DeviceID) -> LinkPath? {
        lock.lock()
        defer { lock.unlock() }
        return chosen[peer]
    }
}
