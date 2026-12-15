import Foundation
import Network

/// DEV: carries a pipeline link through this device, byte for byte.
///
/// Three devices cabled in a star (two of them only to the one in the middle) have one hop of
/// their ring without a cable; alone it would go over Wi-Fi. The device in the middle listens
/// here, and whoever dials in is joined to the stage it reaches by its own cable. Nothing is
/// read or changed: the two ends authenticate each other as on a direct link.
///
/// A relay can stop carrying anything without its owner being told: its listener fails (a
/// network change takes it down for good), or the stage it reaches does not answer. Whoever dials
/// in is then closed at once rather than left to its own timeout, and `needsRebuild` says so: the
/// owner makes another relay before it hands the port out again.
public final class StageRelay: @unchecked Sendable {
    private let listener: NWListener
    /// The stage the relay reaches, as this device dials it.
    public let target: StageAddress
    private let connectTimeout: TimeInterval
    private let log: (@Sendable (String) -> Void)?
    private let queue = DispatchQueue(label: "pommier.stage-relay", qos: .userInteractive)
    private let lock = NSLock()
    private var listening = false
    /// Links joined to the target now.
    private var joined = 0
    /// The last dial of the target failed, and none has succeeded since.
    private var unreachable = false
    private var listenedPort: UInt16 = 0

    public var port: UInt16 { lock.withLock { listenedPort } }

    /// - Parameter connectTimeout: how long the target has to answer a dial.
    public init(to target: StageAddress, connectTimeout: TimeInterval = 5, log: (@Sendable (String) -> Void)? = nil) throws {
        self.target = target
        self.connectTimeout = connectTimeout
        self.log = log
        listener = try NWListener(using: MeshTransport.parameters(tuning: Self.tuning), on: .any)
    }

    deinit { listener.cancel() }

    private static var tuning: LinkTuning {
        var tuning = LinkTuning()
        tuning.peerToPeer = false
        return tuning
    }

    /// The relay cannot be counted on: it no longer listens, or the target did not answer the
    /// last dial and no link is joined to it. Make another one (the target is dialed anew for
    /// every link, but a listener that failed never comes back).
    public var needsRebuild: Bool { lock.withLock { !listening || (unreachable && joined == 0) } }

    /// Why `needsRebuild` holds, for the log.
    public var condition: String {
        lock.withLock { !listening ? "its listener stopped" : unreachable ? "it could not reach \(target)" : "it is in order" }
    }

    /// Starts listening and returns the port, or `nil` if the listener is not ready in time.
    public func start(timeout: TimeInterval = 2) -> UInt16? {
        let ready = DispatchSemaphore(value: 0)
        listener.stateUpdateHandler = { [weak self] state in
            switch state {
            case .ready:
                self?.lock.withLock { self?.listening = true }
                ready.signal()
            case .failed(let error):
                // A listener that failed does not listen again: the port answers nobody from now on.
                self?.listenerEnded("failed: \(error)")
                ready.signal()
            case .cancelled:
                self?.listenerEnded(nil)
                ready.signal()
            default: break
            }
        }
        listener.newConnectionHandler = { [weak self] inbound in
            guard let self else { return inbound.cancel() }
            self.join(inbound)
        }
        listener.start(queue: queue)
        guard ready.wait(timeout: .now() + timeout) == .success, let found = listener.port?.rawValue, found != 0,
              lock.withLock({ listening })
        else {
            listener.cancel()
            return nil
        }
        lock.withLock { listenedPort = found }
        return found
    }

    public func stop() { listener.cancel() }

    private func listenerEnded(_ reason: String?) {
        let was = lock.withLock { () -> Bool in
            defer { listening = false }
            return listening
        }
        if was, let reason { log?("relay to \(target): the listener on port \(port) \(reason)") }
        if reason != nil { listener.cancel() }
    }

    /// One link through the relay; owned by `queue`.
    private final class Link {
        let inbound: NWConnection
        let outbound: NWConnection
        var ready = false
        var closed = false
        init(inbound: NWConnection, outbound: NWConnection) {
            self.inbound = inbound
            self.outbound = outbound
        }
    }

    /// Joins whoever dialed in to the target. Bytes only start to flow once the target answered;
    /// if it does not, the dialer is closed at once and can dial again.
    private func join(_ inbound: NWConnection) {
        // The endpoint is resolved now: the cabled interface of a Bonjour service can change.
        let outbound = NWConnection(to: MeshTransport.endpoint(target), using: MeshTransport.parameters(tuning: Self.tuning))
        let link = Link(inbound: inbound, outbound: outbound)
        outbound.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state {
            case .ready:
                guard !link.ready, !link.closed else { return }
                link.ready = true
                self.lock.withLock {
                    self.joined += 1
                    self.unreachable = false
                }
                self.pump(link, from: inbound, to: outbound)
                self.pump(link, from: outbound, to: inbound)
            case .waiting(let error), .failed(let error):
                // Refused or unreachable: close the dialer now rather than wait for the path to change.
                self.close(link, failure: "\(error)")
            default: break
            }
        }
        inbound.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled: self?.close(link, failure: nil)
            default: break
            }
        }
        inbound.start(queue: queue)
        outbound.start(queue: queue)
        queue.asyncAfter(deadline: .now() + connectTimeout) { [weak self] in
            if !link.ready { self?.close(link, failure: "no answer within \(self?.connectTimeout ?? 0) s") }
        }
    }

    /// Closes both ends of `link`, once. `failure`: why the target could not be reached, when the
    /// link never was joined to it.
    private func close(_ link: Link, failure: String?) {
        guard !link.closed else { return }
        link.closed = true
        link.inbound.cancel()
        link.outbound.cancel()
        if link.ready {
            lock.withLock { joined -= 1 }
        } else if let failure {
            lock.withLock { unreachable = true }
            log?("relay to \(target): \(failure)")
        }
    }

    private func pump(_ link: Link, from: NWConnection, to: NWConnection) {
        from.receive(minimumIncompleteLength: 1, maximumLength: 1 << 18) { [weak self] data, _, finished, error in
            guard let self else { return }
            if let data, !data.isEmpty {
                to.send(content: data, completion: .contentProcessed { [weak self] failure in
                    if failure != nil { self?.queue.async { self?.close(link, failure: nil) } }
                })
            }
            if finished || error != nil {
                self.close(link, failure: nil)
            } else {
                self.pump(link, from: from, to: to)
            }
        }
    }
}
