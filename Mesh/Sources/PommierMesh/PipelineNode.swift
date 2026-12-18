import Foundation
import Network
import PommierCore

/// Serves one slice: accepts its upstream neighbour, runs the slice, forwards the state to its
/// downstream neighbour, or (last stage) sends the token straight back to the origin.
///
/// The runner is created and called only on the node's `StageExecutor` thread.
///
/// One pipeline session at a time: a new, authorized pipeline hello replaces the current
/// session (this is how the origin reconnects).
public final class PipelineNode: @unchecked Sendable {
    public struct Configuration: Sendable {
        public var device: DeviceID
        /// 0 picks a free port.
        public var port: UInt16
        /// Listen on one address only (e.g. "127.0.0.1" in tests); `nil` listens on every interface.
        public var bindHost: String?
        /// Bonjour advertisement; `nil` does not advertise.
        public var advertisement: ServiceAdvertisement?
        /// Peer-to-peer and service class of the listener (sessions apply the origin's tuning downstream).
        public var tuning: LinkTuning
        public var limits: WireLimits
        public var handshakeTimeout: TimeInterval
        public var connectTimeout: TimeInterval
        public var sendTimeout: TimeInterval

        public init(
            device: DeviceID, port: UInt16 = 0, bindHost: String? = nil,
            advertisement: ServiceAdvertisement? = nil, tuning: LinkTuning = .init(),
            limits: WireLimits = .init(), handshakeTimeout: TimeInterval = 10,
            connectTimeout: TimeInterval = 5, sendTimeout: TimeInterval = 10
        ) {
            self.device = device
            self.port = port
            self.bindHost = bindHost
            self.advertisement = advertisement
            self.tuning = tuning
            self.limits = limits
            self.handshakeTimeout = handshakeTimeout
            self.connectTimeout = connectTimeout
            self.sendTimeout = sendTimeout
        }
    }

    final class Session: @unchecked Sendable {
        let id: UInt64
        let upstream: FramedConnection
        let upstreamDevice: DeviceID
        let downstream: FramedConnection?
        let next: RouteHop?
        let tuning: LinkTuning
        var returnChannel: FramedConnection?
        var broken: (DeviceID, String)?
        var lastForwardNanoseconds = DispatchTime.now().uptimeNanoseconds
        var lastRequestID: UInt32 = 0
        var keepAwake: Task<Void, Never>?

        init(
            id: UInt64, upstream: FramedConnection, upstreamDevice: DeviceID, downstream: FramedConnection?,
            next: RouteHop?, tuning: LinkTuning
        ) {
            self.id = id
            self.upstream = upstream
            self.upstreamDevice = upstreamDevice
            self.downstream = downstream
            self.next = next
            self.tuning = tuning
        }

        /// Where the last stage sends results: the origin's return channel, or the upstream
        /// connection when the origin itself is upstream.
        var replyConnection: FramedConnection { returnChannel ?? upstream }

        func close() {
            keepAwake?.cancel()
            upstream.close()
            downstream?.close()
            returnChannel?.close()
        }
    }

    public let configuration: Configuration
    private let authorizer: PeerAuthorizer
    private let hosted: HostedRunner
    private let factory: () throws -> StageRunner
    private let lock = ShortLock()
    private var listener: MeshListener?
    private var session: Session?
    private var open: [ObjectIdentifier: FramedConnection] = [:]
    private var stopped = false
    public private(set) var slice: StageSlice?
    public private(set) var port: UInt16?

    public init(
        configuration: Configuration, authorizer: PeerAuthorizer, executor: StageExecutor = StageExecutor(),
        runnerFactory: @escaping () throws -> StageRunner
    ) {
        self.configuration = configuration
        self.authorizer = authorizer
        self.hosted = HostedRunner(executor: executor)
        self.factory = runnerFactory
    }

    private var me: DeviceID { configuration.device }

    /// Loads the slice (on the executor thread), then listens. Returns the port.
    @discardableResult
    public func start() async throws -> UInt16 {
        let loaded = try await hosted.load(factory)
        lock.lock()
        slice = loaded
        lock.unlock()
        let listener = try MeshListener(
            port: configuration.port, bindHost: configuration.bindHost, tuning: configuration.tuning,
            advertisement: configuration.advertisement
        ) { [weak self] connection in
            guard let self else { connection.cancel(); return }
            let framed = FramedConnection(connection, label: "\(connection.endpoint)", limits: self.configuration.limits)
            Task { await self.serve(framed) }
        }
        let port = try await listener.start(timeout: configuration.connectTimeout)
        lock.lock()
        self.listener = listener
        self.port = port
        lock.unlock()
        return port
    }

    /// Stops listening, closes every connection and releases the runner (on its thread).
    public func stop() async {
        lock.lock()
        stopped = true
        let listener = self.listener
        let connections = Array(open.values)
        let session = self.session
        self.listener = nil
        self.session = nil
        open.removeAll()
        lock.unlock()
        listener?.stop()
        session?.close()
        for connection in connections { connection.close() }
        await hosted.unload()
        hosted.executor.shutdown()
    }

    // MARK: - Connections

    private func track(_ connection: FramedConnection) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if stopped { return false }
        open[ObjectIdentifier(connection)] = connection
        return true
    }

    private func untrack(_ connection: FramedConnection) {
        lock.lock()
        open[ObjectIdentifier(connection)] = nil
        lock.unlock()
    }

    private func refuse(_ connection: FramedConnection, _ code: WireErrorCode, _ message: String) async {
        try? await connection.send(.error(requestID: 0, code: code, device: me, message: message), timeout: 2)
        connection.close()
    }

    private func serve(_ connection: FramedConnection) async {
        guard track(connection) else { connection.close(); return }
        defer { untrack(connection) }
        do {
            try await connection.start(timeout: configuration.handshakeTimeout)
        } catch {
            connection.close()
            return
        }
        let first: WireMessage
        do {
            first = try await connection.receive(timeout: configuration.handshakeTimeout)
        } catch WireError.unsupportedVersion(let version) {
            await refuse(connection, .versionMismatch, "protocol version \(version) is not supported; this device speaks \(WireProtocol.version)")
            return
        } catch {
            await refuse(connection, .protocolViolation, "expected a hello: \(error)")
            return
        }
        guard case .hello(let hello) = first else {
            await refuse(connection, .protocolViolation, "expected a hello")
            return
        }
        // SECURITY SEAM: the claimed id is not verified (see PeerAuthorizer.swift).
        guard authorizer.authorize(hello.sender, direction: .inbound) else {
            await refuse(connection, .unauthorized, "device \(hello.sender) is not a member")
            return
        }
        guard let target = hello.route.first, target.device == me else {
            await refuse(connection, .sliceMismatch, "this is device \(me), the route is addressed to \(hello.route.first?.device.rawValue ?? "nobody")")
            return
        }
        switch hello.role {
        case .probe:
            try? await connection.send(.welcome(version: WireProtocol.version, responder: me, chain: [me]), timeout: configuration.sendTimeout)
            // Pings are answered while reading; nothing else is expected.
            while (try? await connection.receive(timeout: nil)) != nil {}
            connection.close()
        case .returnChannel:
            await attachReturnChannel(connection, hello: hello)
        case .pipeline:
            await servePipeline(connection, hello: hello, target: target)
        }
    }

    private func attachReturnChannel(_ connection: FramedConnection, hello: Hello) async {
        lock.lock()
        let current = session
        let matches = current != nil && current!.id == hello.session && current!.next == nil
        if matches {
            current!.returnChannel?.close()
            current!.returnChannel = connection
        }
        lock.unlock()
        guard let current, matches else {
            await refuse(connection, .notReady, "no pipeline session \(hello.session) ending on this device")
            return
        }
        do {
            try await connection.send(.welcome(version: WireProtocol.version, responder: me, chain: [me]), timeout: configuration.sendTimeout)
        } catch {
            connection.close()
            return
        }
        while (try? await connection.receive(timeout: nil)) != nil {}
        lock.lock()
        if current.returnChannel === connection { current.returnChannel = nil }
        lock.unlock()
        connection.close()
    }

    private func servePipeline(_ upstream: FramedConnection, hello: Hello, target: RouteHop) async {
        guard let slice else {
            await refuse(upstream, .notReady, "no slice loaded")
            return
        }
        guard hello.modelRepo == slice.modelRepo, hello.modelRevision == slice.modelRevision else {
            await refuse(upstream, .modelMismatch, "this device hosts \(slice.modelRepo)@\(slice.modelRevision), not \(hello.modelRepo)@\(hello.modelRevision)")
            return
        }
        guard target.layers == slice.layers else {
            await refuse(upstream, .sliceMismatch, "this device hosts layers \(slice.layers), not \(target.layers)")
            return
        }
        guard Int(hello.stateWidth) == slice.stateWidth, hello.stateDType == slice.stateDType else {
            await refuse(upstream, .modelMismatch, "state is \(slice.stateWidth) × \(slice.stateDType) here, \(hello.stateWidth) × \(hello.stateDType) announced")
            return
        }

        // Connect downstream first, so the welcome confirms the whole rest of the chain.
        var downstream: FramedConnection?
        var chain = [me]
        let next = hello.route.count > 1 ? hello.route[1] : nil
        if let next {
            guard authorizer.authorize(next.device, direction: .outbound) else {
                await refuse(upstream, .unauthorized, "next stage \(next.device) is not a member")
                return
            }
            do {
                let connection = try await FramedConnection.open(
                    next.address, tuning: hello.tuning, limits: configuration.limits, timeout: configuration.connectTimeout)
                downstream = connection
                var forwarded = hello
                forwarded.sender = me
                forwarded.route = Array(hello.route.dropFirst())
                try await connection.send(.hello(forwarded), timeout: configuration.sendTimeout)
                let reply = try await connection.receive(timeout: configuration.handshakeTimeout * Double(hello.route.count))
                switch reply {
                case .welcome(_, let responder, let rest) where responder == next.device:
                    chain += rest
                case .welcome(_, let responder, _):
                    throw MeshError.protocolViolation("expected \(next.device), \(responder) answered")
                case .error(_, let code, let device, let message):
                    // Relay the precise refusal from further down.
                    try? await upstream.send(.error(requestID: 0, code: code, device: device, message: message), timeout: 2)
                    connection.close()
                    upstream.close()
                    return
                default:
                    throw MeshError.protocolViolation("expected a welcome from \(next.device)")
                }
            } catch {
                downstream?.close()
                await refuse(upstream, .peerUnavailable, "cannot reach next stage \(next.device) at \(next.address): \(error)")
                return
            }
        }

        let session = Session(
            id: hello.session, upstream: upstream, upstreamDevice: hello.sender, downstream: downstream, next: next,
            tuning: hello.tuning)
        lock.lock()
        let previous = self.session
        self.session = stopped ? nil : session
        lock.unlock()
        previous?.close()
        if let downstream { _ = track(downstream) }

        do {
            try await upstream.send(.welcome(version: WireProtocol.version, responder: me, chain: chain), timeout: configuration.sendTimeout)
        } catch {
            endSession(session)
            return
        }
        if let downstream, let next { watchDownstream(downstream, next: next, session: session) }
        startKeepAwake(session)

        // Requests from upstream, one at a time.
        while true {
            let message: WireMessage
            do {
                message = try await upstream.receive(timeout: nil)
            } catch {
                break
            }
            await handle(message, session: session, slice: slice)
        }
        // Upstream is gone. The last stage tells the origin which device vanished before the
        // return channel closes, so the origin names the right device.
        lock.lock()
        let current = self.session === session && !stopped
        let back = session.returnChannel
        let requestID = session.lastRequestID
        lock.unlock()
        if current, let back {
            try? await back.send(.error(
                requestID: requestID, code: .peerUnavailable, device: session.upstreamDevice,
                message: "upstream stage \(session.upstreamDevice) disconnected from \(me)"), timeout: 1)
        }
        endSession(session)
    }

    private func endSession(_ session: Session) {
        lock.lock()
        if self.session === session { self.session = nil }
        lock.unlock()
        if let downstream = session.downstream { untrack(downstream) }
        session.close()
    }

    private func handle(_ message: WireMessage, session: Session, slice: StageSlice) async {
        let upstream = session.upstream
        func fail(_ id: UInt32, _ code: WireErrorCode, _ device: DeviceID, _ text: String) {
            upstream.sendQuietly(.error(requestID: id, code: code, device: device, message: text))
        }
        switch message {
        case .forward(let id, let ids, let positions, let state, var timings, let slot, let headAtOrigin, let mark):
            session.lastForwardNanoseconds = DispatchTime.now().uptimeNanoseconds
            session.lastRequestID = id
            if let broken = brokenState(session) {
                fail(id, .peerUnavailable, broken.0, broken.1)
                return
            }
            // DEVELOPMENT: the negative ids before a speculative pass's tokens are markers, without state rows.
            let stateRows = ids.count - ids.prefix { $0 < 0 }.count
            if let state, state.bytes.count != stateRows * state.width * state.dtype.byteSize {
                fail(id, .protocolViolation, me, "state holds \(state.bytes.count) bytes for \(ids.count) tokens of width \(state.width)")
                return
            }
            if let positions, positions.count != 3 * ids.count {
                fail(id, .protocolViolation, me, "\(positions.count) positions for \(ids.count) tokens")
                return
            }
            let output: StageOutput
            let micros: UInt64
            do {
                // Only the last stage has a head to leave to the origin.
                (output, micros) = try await hosted.forward(
                    ids: ids, positions: positions, state: state, slot: Int(slot),
                    withHead: !(headAtOrigin && session.next == nil), mark: mark)
            } catch {
                fail(id, .runnerFailed, me, "layers \(slice.layers): \(error)")
                return
            }
            timings.append(StageTiming(device: me, layers: slice.layers, computeMicroseconds: micros))
            switch output {
            case .state(let next):
                guard let downstream = session.downstream else {
                    guard headAtOrigin else {
                        fail(id, .protocolViolation, me, "the last stage produced a state instead of a token")
                        return
                    }
                    session.replyConnection.sendQuietly(.lastState(requestID: id, state: next, timings: timings))
                    return
                }
                do {
                    try await downstream.send(
                        .forward(
                            requestID: id, ids: ids, positions: positions, state: next, timings: timings, slot: slot,
                            headAtOrigin: headAtOrigin, mark: mark),
                        timeout: configuration.sendTimeout)
                } catch {
                    markBroken(session, detail: "sending to it failed: \(error)")
                }
            case .token, .candidates:
                guard session.next == nil else {
                    fail(id, .protocolViolation, me, "a middle stage produced a token")
                    return
                }
                var candidates: [TokenCandidate] = []
                var token: Int32 = 0
                if case .token(let only) = output { token = only }
                if case .candidates(let list) = output {
                    guard let best = list.first else {
                        fail(id, .runnerFailed, me, "layers \(slice.layers): no candidate token")
                        return
                    }
                    token = best.id
                    candidates = list
                }
                session.replyConnection.sendQuietly(
                    .result(requestID: id, token: token, candidates: candidates, timings: timings))
            }
        case .forwardRows(let id, let slots, let ids, let state, var timings):
            session.lastForwardNanoseconds = DispatchTime.now().uptimeNanoseconds
            session.lastRequestID = id
            if let broken = brokenState(session) {
                fail(id, .peerUnavailable, broken.0, broken.1)
                return
            }
            if let state, state.bytes.count != ids.count * state.width * state.dtype.byteSize {
                fail(id, .protocolViolation, me, "state holds \(state.bytes.count) bytes for \(ids.count) rows of width \(state.width)")
                return
            }
            let output: StageRowsOutput
            let micros: UInt64
            do {
                (output, micros) = try await hosted.forwardRows(slots: slots.map(Int.init), ids: ids, state: state)
            } catch {
                fail(id, .runnerFailed, me, "layers \(slice.layers): \(error)")
                return
            }
            timings.append(StageTiming(device: me, layers: slice.layers, computeMicroseconds: micros))
            switch output {
            case .state(let next):
                guard let downstream = session.downstream else {
                    fail(id, .protocolViolation, me, "the last stage produced a state instead of tokens")
                    return
                }
                do {
                    try await downstream.send(
                        .forwardRows(requestID: id, slots: slots, ids: ids, state: next, timings: timings),
                        timeout: configuration.sendTimeout)
                } catch {
                    markBroken(session, detail: "sending to it failed: \(error)")
                }
            case .candidates(let rows):
                guard session.next == nil else {
                    fail(id, .protocolViolation, me, "a middle stage produced tokens")
                    return
                }
                session.replyConnection.sendQuietly(.rowResults(requestID: id, rows: rows, timings: timings))
            }
        case .reset(let id, let slot):
            do {
                try await hosted.reset(slot: Int(slot))
            } catch {
                fail(id, .runnerFailed, me, "reset: \(error)")
                return
            }
            if let broken = brokenState(session) {
                fail(id, .peerUnavailable, broken.0, broken.1)
            } else if let downstream = session.downstream {
                do { try await downstream.send(.reset(requestID: id, slot: slot), timeout: configuration.sendTimeout) } catch {
                    markBroken(session, detail: "sending to it failed: \(error)")
                }
            } else {
                session.replyConnection.sendQuietly(.resetDone(requestID: id))
            }
        case .fork(let id, let from, let to, let keeping):
            // A stage that cannot make the copy says so: the origin then reads the prompt whole,
            // from a reset that reaches every stage, whatever the stages before this one copied.
            do {
                try await hosted.fork(from: Int(from), to: Int(to), keeping: Int(keeping))
            } catch {
                fail(id, .runnerFailed, me, "fork: \(error)")
                return
            }
            if let broken = brokenState(session) {
                fail(id, .peerUnavailable, broken.0, broken.1)
            } else if let downstream = session.downstream {
                do {
                    try await downstream.send(.fork(requestID: id, from: from, to: to, keeping: keeping), timeout: configuration.sendTimeout)
                } catch {
                    markBroken(session, detail: "sending to it failed: \(error)")
                }
            } else {
                session.replyConnection.sendQuietly(.forkDone(requestID: id))
            }
        case .encodeImages(let id, let files):
            session.lastRequestID = id
            guard hosted.hostsVisionTower else {
                // Not here: the next stage may hold the tower. Its answer comes back through
                // `watchDownstream`, like an error.
                if let broken = brokenState(session) {
                    fail(id, .peerUnavailable, broken.0, broken.1)
                } else if let downstream = session.downstream {
                    do { try await downstream.send(message, timeout: configuration.sendTimeout) } catch {
                        markBroken(session, detail: "sending to it failed: \(error)")
                    }
                } else {
                    fail(id, .notReady, me, "no stage of the pipeline holds the vision tower")
                }
                return
            }
            do {
                let (rows, micros) = try await hosted.imageRows(of: files)
                guard rows.count == files.count else {
                    fail(id, .runnerFailed, me, "images: \(rows.count) encoded for \(files.count) sent")
                    return
                }
                try await upstream.send(
                    .encodedImages(requestID: id, device: me, images: rows, computeMicroseconds: micros),
                    timeout: configuration.sendTimeout)
            } catch {
                fail(id, .runnerFailed, me, "images: \(error)")
            }
        case .probe(let id, let samples, let interval, var measurements):
            guard let downstream = session.downstream, let next = session.next else {
                session.replyConnection.sendQuietly(.probeResult(requestID: id, measurements: measurements))
                return
            }
            var rtts: [UInt64] = []
            for index in 0..<Int(min(samples, 1000)) {
                if index > 0, interval > 0 { try? await Task.sleep(nanoseconds: UInt64(interval) * 1000) }
                if let rtt = try? await downstream.roundTrip(timeout: 2) { rtts.append(rtt) }
            }
            if let stats = LinkStats(roundTripsMicroseconds: rtts) {
                measurements.append(LinkMeasurement(from: me, to: next.device, stats: stats))
            }
            do {
                try await downstream.send(.probe(requestID: id, samples: samples, intervalMicroseconds: interval, measurements: measurements), timeout: configuration.sendTimeout)
            } catch {
                markBroken(session, detail: "sending to it failed: \(error)")
            }
        default:
            fail(0, .protocolViolation, me, "unexpected message from upstream")
        }
    }

    private func brokenState(_ session: Session) -> (DeviceID, String)? {
        lock.lock()
        defer { lock.unlock() }
        return session.broken
    }

    /// The next stage is gone: tell upstream (it relays to the origin) and refuse further work
    /// until the origin opens a new session.
    private func markBroken(_ session: Session, detail: String) {
        guard let next = session.next else { return }
        lock.lock()
        let first = session.broken == nil
        if first { session.broken = (next.device, detail) }
        let requestID = session.lastRequestID
        lock.unlock()
        guard first else { return }
        session.downstream?.close()
        session.upstream.sendQuietly(.error(
            requestID: requestID, code: .peerUnavailable, device: next.device,
            message: "next stage \(next.device) (layers \(next.layers)) is unavailable: \(detail)"))
    }

    /// Reads the downstream link: relays errors, and the images a stage further down encoded,
    /// upstream (their pings and pongs are handled by the connection) and notices when the next
    /// stage disappears.
    private func watchDownstream(_ downstream: FramedConnection, next: RouteHop, session: Session) {
        Task { [weak self] in
            while true {
                do {
                    let message = try await downstream.receive(timeout: nil)
                    switch message {
                    case .error, .encodedImages: session.upstream.sendQuietly(message)
                    default: break
                    }
                } catch {
                    guard let self else { return }
                    self.lock.lock()
                    let current = self.session === session && !self.stopped
                    self.lock.unlock()
                    if current { self.markBroken(session, detail: "\(error)") }
                    return
                }
            }
        }
    }

    /// Optional keep-awake pings downstream while forwards flow (see `LinkTuning`).
    private func startKeepAwake(_ session: Session) {
        let interval = UInt64(session.tuning.keepAwakeIntervalMilliseconds)
        guard interval > 0, let downstream = session.downstream else { return }
        let idle = UInt64(session.tuning.keepAwakeIdleMilliseconds) * 1_000_000
        session.keepAwake = Task {
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: interval * 1_000_000)
                if DispatchTime.now().uptimeNanoseconds - session.lastForwardNanoseconds < idle {
                    downstream.sendQuietly(.ping(nonce: 0))
                }
            }
        }
    }
}
