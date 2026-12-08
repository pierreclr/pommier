import Foundation
import Network
import PommierCore
import PommierMesh

/// How a control connection to a peer is constrained.
public enum PathChoice: String, Codable, Hashable, Sendable, CaseIterable {
    /// Whatever the system picks, peer-to-peer Wi-Fi allowed (to find a peer at all).
    case automatic
    /// Cable only: USB-C or Thunderbolt networking, Ethernet.
    case wired
    /// Wi-Fi through an access point, peer-to-peer off.
    case wifi
    /// Direct wireless link (peer-to-peer Wi-Fi).
    case directWireless
}

/// One framed control connection: the only place where control-plane bytes are written and read.
///
/// SECURITY SEAM: plaintext TCP. Channel security (TLS bound to paired keys) belongs in
/// `parameters(_:)`, like Mesh's `MeshTransport.parameters(tuning:)` for the pipeline.
final class ControlConnection: @unchecked Sendable {
    let connection: NWConnection
    private let queue: DispatchQueue

    init(_ connection: NWConnection) {
        self.connection = connection
        self.queue = DispatchQueue(label: "pommier.control.connection")
    }

    static func parameters(_ choice: PathChoice) -> NWParameters {
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        tcp.connectionTimeout = 5
        tcp.enableKeepalive = true
        tcp.keepaliveIdle = 10
        let parameters = NWParameters(tls: nil, tcp: tcp)
        switch choice {
        case .automatic:
            parameters.includePeerToPeer = true
        case .wired:
            // The cable is chosen by naming its interface in the endpoint (`WiredRoutes`):
            // requiring an interface type is not enough, the system does not look at a
            // link-local-only cable by itself.
            parameters.includePeerToPeer = false
        case .wifi:
            parameters.includePeerToPeer = false
            parameters.requiredInterfaceType = .wifi
        case .directWireless:
            parameters.includePeerToPeer = true
            parameters.prohibitedInterfaceTypes = [.wiredEthernet, .loopback]
        }
        return parameters
    }

    static func endpoint(for peer: DeviceID, staticPeers: [DeviceID: StaticPeer] = [:]) -> NWEndpoint {
        if let fixed = staticPeers[peer], let port = NWEndpoint.Port(rawValue: fixed.controlPort) {
            return .hostPort(host: NWEndpoint.Host(fixed.host), port: port)
        }
        return .service(name: String(peer.rawValue.prefix(63)), type: ControlProtocol.serviceType, domain: "local.", interface: nil)
    }

    /// The peer's control service over the cable that joins it to this device, if there is one.
    static func wiredEndpoint(for peer: DeviceID) -> NWEndpoint? {
        let name = String(peer.rawValue.prefix(63))
        guard let cable = WiredRoutes.shared.interface(name: name, type: ControlProtocol.serviceType) else { return nil }
        return .service(name: name, type: ControlProtocol.serviceType, domain: "local.", interface: cable)
    }

    /// Waits until ready. A connection that waits (no route, refused, unknown service) fails at once.
    func start(timeout: TimeInterval) async throws {
        let resume = Resume<Void>()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            resume.set(continuation)
            connection.stateUpdateHandler = { [weak self] state in
                switch state {
                case .ready: resume.succeed(())
                case .waiting(let error):
                    if resume.fail(ControlError.closed.withDetail("\(error)")) { self?.cancel() }
                case .failed(let error): resume.fail(ControlError.closed.withDetail("\(error)"))
                case .cancelled: resume.fail(ControlError.closed)
                default: break
                }
            }
            connection.start(queue: queue)
            queue.asyncAfter(deadline: .now() + timeout) { [weak self] in
                if resume.fail(ControlError.timeout("connecting")) { self?.cancel() }
            }
        }
    }

    func cancel() { connection.cancel() }

    /// Interface the connection runs over, e.g. "en0", "awdl0", "lo0".
    var interfaceName: String? {
        connection.currentPath?.availableInterfaces.first?.name
    }

    var linkKind: LinkKind {
        let name = interfaceName ?? ""
        if name.hasPrefix("awdl") || name.hasPrefix("llw") { return .directWireless }
        guard let used = connection.currentPath?.availableInterfaces.first else { return .wifi }
        // Anything that is not a radio is a cable: Ethernet, Thunderbolt, the USB-C link to an
        // iPad (type `.other`), and loopback between two instances on one machine.
        switch used.type {
        case .wifi, .cellular: return .wifi
        default: return .wired
        }
    }

    func send(_ data: Data, timeout: TimeInterval) async throws {
        let resume = Resume<Void>()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            resume.set(continuation)
            connection.send(content: data, completion: .contentProcessed { error in
                if let error { resume.fail(ControlError.closed.withDetail("\(error)")) } else { resume.succeed(()) }
            })
            queue.asyncAfter(deadline: .now() + timeout) { [weak self] in
                if resume.fail(ControlError.timeout("sending")) { self?.cancel() }
            }
        }
    }

    func receive(exactly count: Int, timeout: TimeInterval?) async throws -> Data {
        let resume = Resume<Data>()
        return try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Data, Error>) in
            resume.set(continuation)
            connection.receive(minimumIncompleteLength: count, maximumLength: count) { data, _, isComplete, error in
                if let data, data.count == count {
                    resume.succeed(data)
                } else if let error {
                    resume.fail(ControlError.closed.withDetail("\(error)"))
                } else if isComplete {
                    resume.fail(ControlError.closed)
                } else {
                    resume.fail(ControlError.malformed("short read"))
                }
            }
            if let timeout {
                queue.asyncAfter(deadline: .now() + timeout) { [weak self] in
                    if resume.fail(ControlError.timeout("waiting for an answer")) { self?.cancel() }
                }
            }
        }
    }

    func write(_ envelope: ControlEnvelope, timeout: TimeInterval) async throws {
        try await send(try ControlCodec.encode(envelope), timeout: timeout)
    }

    func read(timeout: TimeInterval?) async throws -> ControlEnvelope {
        let header = try await receive(exactly: ControlProtocol.headerBytes, timeout: timeout)
        let length = try ControlCodec.payloadLength(header: header)
        let payload = try await receive(exactly: length, timeout: timeout ?? 30)
        return try ControlCodec.decode(payload: payload)
    }
}

extension ControlError {
    func withDetail(_ detail: String) -> ControlError {
        switch self {
        case .closed: return .unreachable(DeviceID("?"), detail)
        default: return self
        }
    }
}

/// Resumes a continuation once, whoever comes first.
final class Resume<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<T, Error>?
    private var early: Result<T, Error>?

    func set(_ continuation: CheckedContinuation<T, Error>) {
        lock.lock()
        if let early {
            lock.unlock()
            continuation.resume(with: early)
            return
        }
        self.continuation = continuation
        lock.unlock()
    }

    private var done = false

    @discardableResult func succeed(_ value: T) -> Bool { finish(.success(value)) }
    @discardableResult func fail(_ error: Error) -> Bool { finish(.failure(error)) }

    private func finish(_ result: Result<T, Error>) -> Bool {
        lock.lock()
        if done { lock.unlock(); return false }
        done = true
        if let continuation {
            self.continuation = nil
            lock.unlock()
            continuation.resume(with: result)
        } else {
            early = result
            lock.unlock()
        }
        return true
    }
}

/// The control plane over the network: a Bonjour-advertised listener (`_pommier-ctl._tcp`,
/// instance name = device id), one connection per request, and a browser that can be paused.
public final class NetworkControlTransport: ControlTransport, @unchecked Sendable {
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "pommier.control")
    private var listener: NWListener?
    private var browser: NWBrowser?
    private var handler: ControlHandler?
    private var me: PeerSighting?
    private var chosen: [DeviceID: (choice: PathChoice, path: LinkPath)] = [:]
    private var known: [DeviceID: (hosts: [String], port: UInt16)] = [:]
    private var peerToPeer = true
    private var connections: [ObjectIdentifier: ControlConnection] = [:]
    public var onSightings: (@Sendable ([PeerSighting]) -> Void)?
    /// Port of the control listener (0: any).
    public let port: UInt16
    public var log: @Sendable (String) -> Void

    /// DEV: peers at fixed addresses, described periodically instead of browsed.
    public let staticPeers: [DeviceID: StaticPeer]
    private var bonjourSeen: [PeerSighting] = []
    private var staticSeen: [DeviceID: PeerSighting] = [:]
    private var staticTask: Task<Void, Never>?

    public init(port: UInt16 = 0, staticPeers: [StaticPeer] = [], log: @escaping @Sendable (String) -> Void = { _ in }) {
        self.port = port
        self.staticPeers = Dictionary(staticPeers.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        self.log = log
    }

    private func publishSightings() {
        lock.lock()
        var all = Dictionary(bonjourSeen.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        for (id, sighting) in staticSeen { all[id] = sighting }
        let handler = onSightings
        lock.unlock()
        handler?(all.values.sorted { $0.id.rawValue < $1.id.rawValue })
    }

    /// DEV: describes the fixed-address peers every two seconds while browsing is on.
    private func startStaticDiscovery() {
        guard !staticPeers.isEmpty else { return }
        lock.lock()
        let running = staticTask != nil
        lock.unlock()
        guard !running else { return }
        let task = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                var found: [DeviceID: PeerSighting] = [:]
                for peer in self.staticPeers.keys {
                    if case .description(let description)? = try? await self.request(.describe, to: peer, timeout: 2) {
                        found[peer] = PeerSighting(
                            id: peer, name: description.info.name, kind: description.info.kind,
                            protocolVersion: description.protocolVersion)
                    }
                }
                self.lock.lock()
                let changed = self.staticSeen != found
                self.staticSeen = found
                self.lock.unlock()
                if changed { self.publishSightings() }
                try? await Task.sleep(nanoseconds: 2_000_000_000)
            }
        }
        lock.lock()
        staticTask = task
        lock.unlock()
    }

    public var listeningPort: UInt16? {
        lock.lock()
        defer { lock.unlock() }
        return listener?.port?.rawValue
    }

    static func txt(_ sighting: PeerSighting) -> NWTXTRecord {
        NWTXTRecord([
            "id": String(sighting.id.rawValue.prefix(200)), "name": String(sighting.name.prefix(200)),
            "kind": sighting.kind.rawValue, "pv": String(sighting.protocolVersion),
        ])
    }

    static func sighting(_ txt: [String: String]) -> PeerSighting? {
        guard let id = txt["id"], !id.isEmpty, let pv = txt["pv"].flatMap(UInt16.init) else { return nil }
        return PeerSighting(
            id: DeviceID(id), name: txt["name"] ?? id, kind: txt["kind"].flatMap(DeviceKind.init(rawValue:)) ?? .other,
            protocolVersion: pv)
    }

    public func start(advertising sighting: PeerSighting, handler: @escaping ControlHandler) async throws {
        // The port of an instance that just quit can refuse a new listener for a moment: insist
        // before settling for a random one, which the other devices would not know.
        if port != 0 {
            for attempt in 0..<8 {
                do {
                    try await listen(advertising: sighting, handler: handler, peerToPeer: true, port: port)
                    return
                } catch {
                    lock.lock()
                    let failed = listener
                    listener = nil
                    lock.unlock()
                    failed?.cancel()
                    log("control listener on port \(port), attempt \(attempt + 1) failed: \(error)")
                    try? await Task.sleep(nanoseconds: 500_000_000)
                }
            }
        }
        try await listen(advertising: sighting, handler: handler, peerToPeer: true, port: 0)
    }

    /// Advertises and accepts on peer-to-peer Wi-Fi too, or not. Advertising there keeps the
    /// radio hopping between channels, which adds latency spikes to the access-point link: an
    /// orchard that serves a model over a cable and the access point turns it off.
    public func setPeerToPeer(_ enabled: Bool) async {
        lock.lock()
        let current = peerToPeer
        let old = listener
        let sighting = me
        let handler = self.handler
        lock.unlock()
        guard enabled != current, let old, let sighting, let handler else { return }
        let bound = old.port?.rawValue ?? port
        old.cancel()
        for attempt in 0..<5 {
            do {
                try await listen(advertising: sighting, handler: handler, peerToPeer: enabled, port: bound)
                return
            } catch {
                log("control listener restart \(attempt + 1) failed: \(error)")
                try? await Task.sleep(nanoseconds: 300_000_000)
            }
        }
    }

    private func listen(advertising sighting: PeerSighting, handler: @escaping ControlHandler, peerToPeer enabled: Bool, port: UInt16) async throws {
        let parameters = ControlConnection.parameters(.automatic)
        parameters.includePeerToPeer = enabled
        parameters.allowLocalEndpointReuse = true
        let listener = try NWListener(using: parameters, on: port == 0 ? .any : (NWEndpoint.Port(rawValue: port) ?? .any))
        listener.service = NWListener.Service(
            name: String(sighting.id.rawValue.prefix(63)), type: ControlProtocol.serviceType, domain: nil,
            txtRecord: Self.txt(sighting))
        listener.newConnectionHandler = { [weak self] connection in
            guard let self else { connection.cancel(); return }
            Task { await self.serve(ControlConnection(connection)) }
        }
        lock.lock()
        self.handler = handler
        self.me = sighting
        self.listener = listener
        self.peerToPeer = enabled
        lock.unlock()
        let resume = Resume<Void>()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            resume.set(continuation)
            listener.stateUpdateHandler = { state in
                switch state {
                case .ready: resume.succeed(())
                case .failed(let error), .waiting(let error): resume.fail(ControlError.unreachable(sighting.id, "listener: \(error)"))
                case .cancelled: resume.fail(ControlError.closed)
                default: break
                }
            }
            listener.start(queue: queue)
            queue.asyncAfter(deadline: .now() + 10) { resume.fail(ControlError.timeout("starting the control listener")) }
        }
        log("control listener on port \(listener.port?.rawValue ?? 0), advertised as \(ControlProtocol.serviceType)\(enabled ? "" : " (no peer-to-peer)")")
    }

    public func stop() {
        lock.lock()
        let listener = self.listener
        let browser = self.browser
        let open = Array(connections.values)
        self.listener = nil
        self.browser = nil
        connections.removeAll()
        lock.unlock()
        listener?.cancel()
        browser?.cancel()
        lock.lock()
        staticTask?.cancel()
        staticTask = nil
        lock.unlock()
        for connection in open { connection.cancel() }
    }

    // MARK: Serving

    private func track(_ connection: ControlConnection, _ add: Bool) {
        lock.lock()
        if add { connections[ObjectIdentifier(connection)] = connection } else { connections[ObjectIdentifier(connection)] = nil }
        lock.unlock()
    }

    private func serve(_ connection: ControlConnection) async {
        track(connection, true)
        defer {
            track(connection, false)
            connection.cancel()
        }
        do { try await connection.start(timeout: 10) } catch { return }
        lock.lock()
        let handler = self.handler
        let me = self.me?.id ?? DeviceID("?")
        lock.unlock()
        guard let handler else { return }
        while true {
            let envelope: ControlEnvelope
            do {
                envelope = try await connection.read(timeout: 60)
            } catch ControlError.unsupportedVersion(let version) {
                // The payload is in a format this side may not read: answer in ours and close.
                try? await connection.write(
                    ControlEnvelope(sender: me, message: .refused(code: .versionMismatch, message: ControlError.unsupportedVersion(version).description)),
                    timeout: 2)
                return
            } catch ControlError.malformed(let why) {
                try? await connection.write(ControlEnvelope(sender: me, message: .refused(code: .badRequest, message: why)), timeout: 2)
                return
            } catch {
                return
            }
            let answer = await handler(envelope)
            do {
                try await connection.write(ControlEnvelope(sender: me, message: answer), timeout: 10)
            } catch {
                return
            }
        }
    }

    // MARK: Requests

    private func choice(for peer: DeviceID) -> PathChoice {
        lock.lock()
        defer { lock.unlock() }
        return chosen[peer]?.choice ?? .automatic
    }

    private func sender() -> DeviceID {
        lock.lock()
        defer { lock.unlock() }
        return me?.id ?? DeviceID("?")
    }

    private func open(_ peer: DeviceID, choice: PathChoice, timeout: TimeInterval) async throws -> ControlConnection {
        var endpoint = ControlConnection.endpoint(for: peer, staticPeers: staticPeers)
        if choice == .wired, staticPeers[peer] == nil {
            guard let cabled = ControlConnection.wiredEndpoint(for: peer) else {
                throw ControlError.unreachable(peer, "no cable to this device")
            }
            endpoint = cabled
        }
        if choice == .wifi, staticPeers[peer] == nil, let address = knownAddress(of: peer) {
            // By address: the Bonjour record of a relaunched peer can stay stale on Wi-Fi.
            endpoint = address
        }
        let connection = ControlConnection(NWConnection(to: endpoint, using: ControlConnection.parameters(choice)))
        do {
            try await connection.start(timeout: timeout)
        } catch {
            connection.cancel()
            throw ControlError.unreachable(peer, "\(error)")
        }
        return connection
    }

    public var boundPort: UInt16 {
        lock.lock()
        defer { lock.unlock() }
        return listener?.port?.rawValue ?? 0
    }

    public func setAddresses(_ addresses: [String], controlPort: UInt16, of peer: DeviceID) {
        lock.lock()
        known[peer] = addresses.isEmpty || controlPort == 0 ? nil : (addresses, controlPort)
        lock.unlock()
    }

    private func knownAddress(of peer: DeviceID) -> NWEndpoint? {
        lock.lock()
        defer { lock.unlock() }
        guard let entry = known[peer], let host = entry.hosts.first, let port = NWEndpoint.Port(rawValue: entry.port) else { return nil }
        return .hostPort(host: NWEndpoint.Host(host), port: port)
    }

    public func request(_ message: ControlMessage, to peer: DeviceID, timeout: TimeInterval) async throws -> ControlMessage {
        var choice = choice(for: peer)
        var connection: ControlConnection
        do {
            connection = try await open(peer, choice: choice, timeout: min(timeout, 5))
        } catch where choice != .automatic {
            // The chosen path went away (cable unplugged): fall back to any path.
            choice = .automatic
            connection = try await open(peer, choice: .automatic, timeout: min(timeout, 5))
        }
        defer { connection.cancel() }
        do {
            try await connection.write(ControlEnvelope(sender: sender(), message: message), timeout: timeout)
            let answer = try await connection.read(timeout: timeout)
            return answer.message
        } catch let error as ControlError {
            throw error
        } catch {
            throw ControlError.unreachable(peer, "\(error)")
        }
    }

    // MARK: Paths

    /// Pings `peer` over each candidate path and keeps the fastest.
    public func measurePath(to peer: DeviceID, samples: Int) async -> LinkPath? {
        var best: (PathChoice, LinkPath)?
        for line in await WiredRoutes.shared.refresh(types: [ControlProtocol.serviceType, ServiceAdvertisement.serviceType]) {
            log("cable: \(line)")
        }
        for candidate in [PathChoice.wired, .wifi, .directWireless, .automatic] {
            guard let path = await measure(peer, over: candidate, samples: samples) else { continue }
            if candidate == .directWireless && path.kind != .directWireless { continue }
            if candidate == .wired && path.kind != .wired { continue }
            if best == nil || Self.cost(path) < Self.cost(best!.1) { best = (candidate, path) }
        }
        guard let best else { return nil }
        lock.lock()
        chosen[peer] = (best.0, best.1)
        lock.unlock()
        log("path to \(peer): \(best.1.kind.rawValue) over \(best.1.interface ?? "?"), \(String(format: "%.2f", best.1.medianMilliseconds)) ms median of \(best.1.samples)")
        return best.1
    }

    /// What a path is compared on. An idle ping flatters the direct wireless link: under
    /// generation it cost 23 to 27 ms per token where Wi-Fi through the access point cost 17,
    /// for the same idle median. It has to be clearly faster to be chosen.
    static let directWirelessPenalty = 1.5

    static func cost(_ path: LinkPath) -> Double {
        path.kind == .directWireless ? path.medianMilliseconds * directWirelessPenalty : path.medianMilliseconds
    }

    func measure(_ peer: DeviceID, over choice: PathChoice, samples: Int) async -> LinkPath? {
        guard let connection = try? await open(peer, choice: choice, timeout: 2) else { return nil }
        defer { connection.cancel() }
        var rtts: [Double] = []
        let me = sender()
        for _ in 0..<max(1, samples) {
            let started = DispatchTime.now().uptimeNanoseconds
            do {
                try await connection.write(ControlEnvelope(sender: me, message: .ping), timeout: 2)
                _ = try await connection.read(timeout: 2)
            } catch {
                break
            }
            rtts.append(Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6)
        }
        guard !rtts.isEmpty else { return nil }
        let stats = RoundTrips(rtts)
        return LinkPath(
            kind: connection.linkKind, medianMilliseconds: stats.median, p95Milliseconds: stats.p95,
            samples: rtts.count, interface: connection.interfaceName)
    }

    public func path(to peer: DeviceID) -> LinkPath? {
        lock.lock()
        defer { lock.unlock() }
        return chosen[peer]?.path
    }

    // MARK: Browsing

    public func setBrowsing(_ enabled: Bool) {
        lock.lock()
        let current = browser
        let me = self.me?.id
        lock.unlock()
        if !enabled {
            lock.lock()
            staticTask?.cancel()
            staticTask = nil
            lock.unlock()
            current?.cancel()
            lock.lock()
            browser = nil
            lock.unlock()
            if current != nil { log("browsing stopped") }
            return
        }
        startStaticDiscovery()
        guard current == nil else { return }
        let parameters = NWParameters()
        parameters.includePeerToPeer = true
        let browser = NWBrowser(for: .bonjourWithTXTRecord(type: ControlProtocol.serviceType, domain: nil), using: parameters)
        browser.browseResultsChangedHandler = { [weak self] results, _ in
            var seen: [DeviceID: PeerSighting] = [:]
            for result in results {
                guard case .bonjour(let txt) = result.metadata, let sighting = Self.sighting(txt.dictionary),
                    sighting.id != me
                else { continue }
                seen[sighting.id] = sighting
            }
            guard let self else { return }
            self.lock.lock()
            self.bonjourSeen = Array(seen.values)
            self.lock.unlock()
            self.publishSightings()
        }
        let log = self.log
        browser.stateUpdateHandler = { state in
            switch state {
            case .failed(let error): log("browsing failed: \(error)")
            case .waiting(let error): log("browsing waits: \(error) (is local network access allowed for Pommier?)")
            default: break
            }
        }
        lock.lock()
        self.browser = browser
        lock.unlock()
        browser.start(queue: queue)
        log("browsing for \(ControlProtocol.serviceType)")
    }
}

/// Median and 95th percentile of round trips (nearest rank); the 95th only from
/// `p95MinimumSamples` samples.
public struct RoundTrips: Sendable {
    public static let p95MinimumSamples = 300
    public var median: Double
    public var p95: Double?
    public var count: Int

    public init(_ samples: [Double], p95MinimumSamples: Int = RoundTrips.p95MinimumSamples) {
        let sorted = samples.sorted()
        count = sorted.count
        func rank(_ p: Double) -> Double {
            guard !sorted.isEmpty else { return 0 }
            let i = min(sorted.count - 1, max(0, Int((p * Double(sorted.count)).rounded(.up)) - 1))
            return sorted[i]
        }
        median = rank(0.5)
        p95 = sorted.count >= p95MinimumSamples ? rank(0.95) : nil
    }
}
