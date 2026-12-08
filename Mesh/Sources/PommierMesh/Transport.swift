import Foundation
import Network
import PommierCore

/// Builds Network.framework parameters for every pipeline connection, listener and browser.
public enum MeshTransport {
    /// TCP with no delay and keepalive.
    ///
    /// SECURITY SEAM: plaintext. Channel security (TLS bound to paired keys) belongs here; see
    /// `PeerAuthorizer.swift`.
    public static func parameters(tuning: LinkTuning) -> NWParameters {
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        tcp.enableKeepalive = true
        tcp.keepaliveIdle = 10
        tcp.keepaliveInterval = 2
        tcp.keepaliveCount = 3
        tcp.connectionTimeout = 5
        let parameters = NWParameters(tls: nil, tcp: tcp)
        parameters.includePeerToPeer = tuning.peerToPeer
        parameters.allowLocalEndpointReuse = true
        if tuning.interactiveServiceClass { parameters.serviceClass = .interactiveVoice }
        return parameters
    }

    public static func endpoint(_ address: StageAddress) -> NWEndpoint {
        switch address {
        case .hostPort(let host, let port):
            return .hostPort(host: NWEndpoint.Host(host), port: NWEndpoint.Port(rawValue: port) ?? .any)
        case .service(let name, let type, let domain):
            // A cable to that device, when there is one, is always the fastest path.
            return .service(
                name: name, type: type, domain: domain,
                interface: WiredRoutes.shared.interface(name: name, type: type))
        }
    }
}

/// Resumes a continuation exactly once, whoever comes first (answer, error, timeout).
final class Once<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<T, Error>?

    init(_ continuation: CheckedContinuation<T, Error>) { self.continuation = continuation }

    var isDone: Bool {
        lock.lock()
        defer { lock.unlock() }
        return continuation == nil
    }

    private func take() -> CheckedContinuation<T, Error>? {
        lock.lock()
        defer { lock.unlock() }
        let taken = continuation
        continuation = nil
        return taken
    }

    @discardableResult func succeed(_ value: T) -> Bool {
        guard let c = take() else { return false }
        c.resume(returning: value)
        return true
    }

    @discardableResult func fail(_ error: Error) -> Bool {
        guard let c = take() else { return false }
        c.resume(throwing: error)
        return true
    }
}

/// A bounded queue with one async consumer.
final class Mailbox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [T] = []
    private var waiter: Once<T>?
    private let capacity: Int

    init(capacity: Int = 256) { self.capacity = capacity }

    /// `false` when full (the producer should drop the connection).
    @discardableResult func push(_ item: T) -> Bool {
        lock.lock()
        if let waiter, !waiter.isDone {
            self.waiter = nil
            lock.unlock()
            waiter.succeed(item)
            return true
        }
        guard items.count < capacity else {
            lock.unlock()
            return false
        }
        items.append(item)
        lock.unlock()
        return true
    }

    func next(timeout: TimeInterval) async throws -> T {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<T, Error>) in
            let once = Once(continuation)
            lock.lock()
            if !items.isEmpty {
                let item = items.removeFirst()
                lock.unlock()
                once.succeed(item)
                return
            }
            waiter = once
            lock.unlock()
            DispatchQueue.global().asyncAfter(deadline: .now() + timeout) { [weak self] in
                if once.fail(MeshError.timeout("no message within \(timeout) s")) {
                    self?.lock.lock()
                    if self?.waiter === once { self?.waiter = nil }
                    self?.lock.unlock()
                }
            }
        }
    }
}

/// A TCP connection carrying wire frames. One reader at a time; `ping` is answered and `pong`
/// matched to `roundTrip` calls inside `receive`, which never returns them.
final class FramedConnection: @unchecked Sendable {
    let connection: NWConnection
    let label: String
    let limits: WireLimits
    private let queue: DispatchQueue

    // Owned by `queue`.
    private var decoder: FrameDecoder
    private var readFailure: Error?
    private var closedError: MeshError?
    private var outstandingRead = false
    private var waiter: Once<WireMessage>?
    private var pongWaiters: [UInt64: (once: Once<UInt64>, sentAt: UInt64)] = [:]

    init(_ connection: NWConnection, label: String, limits: WireLimits) {
        self.connection = connection
        self.label = label
        self.limits = limits
        self.decoder = FrameDecoder(limits: limits)
        self.queue = DispatchQueue(label: "pommier.connection.\(label)")
    }

    /// Opens a connection and waits until it is ready.
    static func open(
        _ address: StageAddress, tuning: LinkTuning, limits: WireLimits, timeout: TimeInterval
    ) async throws -> FramedConnection {
        let connection = NWConnection(to: MeshTransport.endpoint(address), using: MeshTransport.parameters(tuning: tuning))
        let framed = FramedConnection(connection, label: address.description, limits: limits)
        try await framed.start(timeout: timeout)
        return framed
    }

    /// Starts the connection (opened or accepted) and waits until it is ready.
    func start(timeout: TimeInterval) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            let once = Once(continuation)
            let label = self.label
            connection.stateUpdateHandler = { [weak self] state in
                switch state {
                case .ready:
                    once.succeed(())
                case .waiting(let error):
                    // Refused or unreachable: fail now rather than wait for the path to change.
                    if once.fail(MeshError.connectionFailed("\(label): \(error)")) { self?.close() }
                case .failed(let error):
                    once.fail(MeshError.connectionFailed("\(label): \(error)"))
                    self?.markClosed(.connectionClosed("\(label): \(error)"))
                case .cancelled:
                    once.fail(MeshError.connectionClosed(label))
                    self?.markClosed(.connectionClosed(label))
                default:
                    break
                }
            }
            connection.start(queue: queue)
            queue.asyncAfter(deadline: .now() + timeout) { [weak self] in
                if once.fail(MeshError.timeout("connecting to \(label)")) { self?.close() }
            }
        }
    }

    var isClosed: Bool { queue.sync { closedError != nil } }

    /// Closes after the sends already queued.
    func close() {
        queue.async {
            self.connection.cancel()
            self.markClosed(.connectionClosed("\(self.label): closed"))
        }
    }

    /// On `queue`.
    private func markClosed(_ error: MeshError) {
        if closedError == nil { closedError = error }
        let waiters = pongWaiters
        pongWaiters.removeAll()
        for (_, entry) in waiters { entry.once.fail(closedError ?? error) }
        pump()
    }

    // MARK: Sending

    func send(_ message: WireMessage, timeout: TimeInterval) async throws {
        let frame = try WireCodec.encodeFrame(message, limits: limits)
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            let once = Once(continuation)
            queue.async { [self] in
                if let closedError { once.fail(closedError); return }
                connection.send(content: frame, completion: .contentProcessed { [weak self] error in
                    if let error {
                        let failure = MeshError.connectionClosed("\(self?.label ?? "?"): send failed: \(error)")
                        once.fail(failure)
                        self?.queue.async { self?.markClosed(failure) }
                    } else {
                        once.succeed(())
                    }
                })
                queue.asyncAfter(deadline: .now() + timeout) { [weak self] in
                    if once.fail(MeshError.timeout("sending to \(self?.label ?? "?")")) { self?.close() }
                }
            }
        }
    }

    /// Fire and forget (pongs, keep-awake pings, relayed errors). A failure closes the connection.
    func sendQuietly(_ message: WireMessage) {
        guard let frame = try? WireCodec.encodeFrame(message, limits: limits) else { return }
        queue.async { [self] in
            if closedError != nil { return }
            connection.send(content: frame, completion: .contentProcessed { [weak self] error in
                if let error { self?.queue.async { self?.markClosed(.connectionClosed("send failed: \(error)")) } }
            })
        }
    }

    /// Ping round trip in microseconds. Needs a reader on this connection (`receive` running).
    func roundTrip(timeout: TimeInterval) async throws -> UInt64 {
        let nonce = UInt64.random(in: 1...UInt64.max)
        return try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<UInt64, Error>) in
            let once = Once(continuation)
            queue.async { [self] in
                if let closedError { once.fail(closedError); return }
                pongWaiters[nonce] = (once, DispatchTime.now().uptimeNanoseconds)
                guard let frame = try? WireCodec.encodeFrame(.ping(nonce: nonce), limits: limits) else { return }
                connection.send(content: frame, completion: .contentProcessed { _ in })
                queue.asyncAfter(deadline: .now() + timeout) { [weak self] in
                    if once.fail(MeshError.timeout("ping to \(self?.label ?? "?")")) { self?.pongWaiters[nonce] = nil }
                }
            }
        }
    }

    // MARK: Receiving

    /// Next message other than ping/pong. `timeout` nil waits as long as the connection lives.
    /// Throws `WireError` for a malformed frame (the stream is then unusable but the connection
    /// stays open so the caller can answer with an error), `MeshError` otherwise.
    func receive(timeout: TimeInterval?) async throws -> WireMessage {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<WireMessage, Error>) in
            let once = Once(continuation)
            queue.async { [self] in
                if let waiter, !waiter.isDone {
                    once.fail(MeshError.protocolViolation("two readers on \(label)"))
                    return
                }
                waiter = once
                if let timeout {
                    queue.asyncAfter(deadline: .now() + timeout) { [weak self] in
                        if once.fail(MeshError.timeout("waiting for \(self?.label ?? "?")")) {
                            if self?.waiter === once { self?.waiter = nil }
                        }
                    }
                }
                pump()
            }
        }
    }

    /// On `queue`: deliver what is buffered, read more if someone waits.
    private func pump() {
        guard let current = waiter else { return }
        if current.isDone { waiter = nil; return }
        if let readFailure {
            waiter = nil
            current.fail(readFailure)
            return
        }
        while true {
            let message: WireMessage?
            do {
                message = try decoder.next()
            } catch {
                readFailure = error
                waiter = nil
                current.fail(error)
                return
            }
            guard let message else { break }
            switch message {
            case .ping(let nonce):
                sendQuietly(.pong(nonce: nonce))
            case .pong(let nonce):
                if let entry = pongWaiters.removeValue(forKey: nonce) {
                    entry.once.succeed((DispatchTime.now().uptimeNanoseconds - entry.sentAt) / 1000)
                }
            default:
                waiter = nil
                current.succeed(message)
                return
            }
        }
        if let closedError {
            waiter = nil
            current.fail(closedError)
            return
        }
        if outstandingRead { return }
        outstandingRead = true
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            self.outstandingRead = false
            if let data, !data.isEmpty { self.decoder.append(data) }
            if let error {
                self.markClosed(.connectionClosed("\(self.label): \(error)"))
            } else if isComplete {
                self.markClosed(.connectionClosed("\(self.label): peer closed the connection"))
            } else {
                self.pump()
            }
        }
    }
}

/// Accepts pipeline connections, optionally advertised over Bonjour.
final class MeshListener: @unchecked Sendable {
    private let listener: NWListener
    private let queue = DispatchQueue(label: "pommier.listener")

    init(
        port: UInt16, bindHost: String?, tuning: LinkTuning, advertisement: ServiceAdvertisement?,
        onConnection: @escaping (NWConnection) -> Void
    ) throws {
        let parameters = MeshTransport.parameters(tuning: tuning)
        let nwPort = port == 0 ? NWEndpoint.Port.any : (NWEndpoint.Port(rawValue: port) ?? .any)
        if let bindHost {
            parameters.requiredLocalEndpoint = .hostPort(host: NWEndpoint.Host(bindHost), port: nwPort)
            listener = try NWListener(using: parameters)
        } else {
            listener = try NWListener(using: parameters, on: nwPort)
        }
        if let advertisement {
            listener.service = NWListener.Service(
                name: advertisement.serviceName, type: ServiceAdvertisement.serviceType,
                domain: nil, txtRecord: advertisement.txtRecord())
        }
        listener.newConnectionHandler = onConnection
    }

    /// Starts listening; returns the port.
    func start(timeout: TimeInterval) async throws -> UInt16 {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<UInt16, Error>) in
            let once = Once(continuation)
            let listener = self.listener
            listener.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    once.succeed(listener.port?.rawValue ?? 0)
                case .failed(let error), .waiting(let error):
                    once.fail(MeshError.connectionFailed("listener: \(error)"))
                case .cancelled:
                    once.fail(MeshError.connectionClosed("listener cancelled"))
                default:
                    break
                }
            }
            listener.start(queue: queue)
            queue.asyncAfter(deadline: .now() + timeout) {
                if once.fail(MeshError.timeout("starting the listener")) { listener.cancel() }
            }
        }
    }

    func stop() { listener.cancel() }
}

/// A mutex for short critical sections that never span an `await` (so it is safe to take from
/// async code, unlike `NSLock.lock()`, which Swift flags there).
final class ShortLock: @unchecked Sendable {
    private let mutex = NSLock()
    func lock() { mutex.lock() }
    func unlock() { mutex.unlock() }
}
