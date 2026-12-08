import Foundation
import Network
import PommierCore

/// Result of one pass through the pipeline.
public struct PipelineStep: Hashable, Sendable {
    /// The most likely next token.
    public var token: Int32
    /// It and the next most likely ones with their scores, best first; empty when the last
    /// stage only reports its best token.
    public var candidates: [TokenCandidate] = []
    /// Compute time of every stage, in pipeline order (the origin's local stage included).
    public var timings: [StageTiming]
    /// Wall-clock time of the whole pass, seen from the origin.
    public var roundTripMicroseconds: UInt64
    /// Round trip minus remote compute: network, copies and queueing.
    public var networkMicroseconds: UInt64 {
        let compute = timings.reduce(UInt64(0)) { $0 + $1.computeMicroseconds }
        return roundTripMicroseconds > compute ? roundTripMicroseconds - compute : 0
    }
}

public struct GenerationReport: Hashable, Sendable {
    public enum StopReason: Hashable, Sendable { case stopToken, maxTokens, cancelled }
    public struct DeviceTime: Hashable, Sendable {
        public var device: DeviceID
        public var layers: Range<Int>
        /// Mean compute time per generated token on this device.
        public var millisecondsPerToken: Double
    }

    /// Generated tokens (the stop token excluded).
    public var tokens: [Int32]
    public var promptTokenCount: Int
    /// The prompt-reading pass.
    public var prefill: PipelineStep
    public var decodeSteps: Int
    public var decodeSeconds: Double
    public var stopReason: StopReason
    /// Per device, in pipeline order (decode steps only).
    public var deviceTimes: [DeviceTime]
    public var networkMillisecondsPerToken: Double

    public var tokensPerSecond: Double { decodeSeconds > 0 ? Double(decodeSteps) / decodeSeconds : 0 }
    public var stats: GenerationStats {
        let prefillSeconds = Double(prefill.roundTripMicroseconds) / 1e6
        return GenerationStats(
            tokensPerSecond: tokensPerSecond,
            promptTokensPerSecond: prefillSeconds > 0 ? Double(promptTokenCount) / prefillSeconds : nil,
            tokensGenerated: tokens.count)
    }
}

/// Drives generation from this device: optionally runs the first slice locally, sends work
/// down the pipeline, and receives each token straight from the last stage.
///
/// Calls must not overlap (`MeshError.busy`). After a `stageUnavailable` or timeout error the
/// origin is disconnected; `connect()` again (with a new route if the placement changed), then
/// `reset()` and restart the generation: the stages' conversation state is lost.
public final class PipelineOrigin: @unchecked Sendable {
    public struct Configuration: Sendable {
        public var device: DeviceID
        public var modelRepo: String
        public var modelRevision: String
        public var stateWidth: Int
        public var stateDType: StateDType
        /// Remote stages in pipeline order (after the local stage, if any).
        public var route: [RouteHop]
        public var tuning: LinkTuning
        public var limits: WireLimits
        public var connectTimeout: TimeInterval
        /// Per remote stage: the chain handshake is sequential.
        public var handshakeTimeout: TimeInterval
        public var sendTimeout: TimeInterval
        /// Longest wait for one pass (prompt reading included).
        public var requestTimeout: TimeInterval

        public init(
            device: DeviceID, modelRepo: String, modelRevision: String, stateWidth: Int, stateDType: StateDType,
            route: [RouteHop], tuning: LinkTuning = .init(), limits: WireLimits = .init(),
            connectTimeout: TimeInterval = 5, handshakeTimeout: TimeInterval = 10,
            sendTimeout: TimeInterval = 10, requestTimeout: TimeInterval = 120
        ) {
            self.device = device
            self.modelRepo = modelRepo
            self.modelRevision = modelRevision
            self.stateWidth = stateWidth
            self.stateDType = stateDType
            self.route = route
            self.tuning = tuning
            self.limits = limits
            self.connectTimeout = connectTimeout
            self.handshakeTimeout = handshakeTimeout
            self.sendTimeout = sendTimeout
            self.requestTimeout = requestTimeout
        }
    }

    enum Link { case first, returnChannel }
    enum Event { case message(WireMessage, Link), closed(Link, Error) }

    public private(set) var configuration: Configuration
    private let authorizer: PeerAuthorizer
    private let hosted: HostedRunner?
    private let factory: (() throws -> StageRunner)?
    private let lock = ShortLock()
    private var localSlice: StageSlice?
    private var first: FramedConnection?
    private var returnChannel: FramedConnection?
    private var mailbox = Mailbox<Event>()
    private var connected = false
    private var busy = false
    private var nextRequestID: UInt32 = 0
    private var lastActivityNanoseconds = DispatchTime.now().uptimeNanoseconds
    private var keepAwake: Task<Void, Never>?

    /// - Parameter localRunner: the first slice, run on this device (created and called on
    ///   `executor`'s thread). `nil` when this device hosts no layers.
    public init(
        configuration: Configuration, authorizer: PeerAuthorizer, executor: StageExecutor? = nil,
        localRunner: (() throws -> StageRunner)? = nil
    ) {
        self.configuration = configuration
        self.authorizer = authorizer
        self.factory = localRunner
        self.hosted = localRunner == nil ? nil : HostedRunner(executor: executor ?? StageExecutor(name: "pommier.origin.stage"))
    }

    private var me: DeviceID { configuration.device }

    /// Replace the route (after a new placement); takes effect at the next `connect()`.
    public func updateRoute(_ route: [RouteHop]) {
        lock.lock()
        configuration.route = route
        lock.unlock()
    }

    private func begin() throws {
        lock.lock()
        defer { lock.unlock() }
        if busy { throw MeshError.busy }
        busy = true
    }

    private func end() {
        lock.lock()
        busy = false
        lock.unlock()
    }

    // MARK: - Connection

    /// Loads the local slice if needed, then opens the pipeline and the return channel.
    /// Returns the devices of the pipeline in order.
    @discardableResult
    public func connect() async throws -> [DeviceID] {
        try begin()
        defer { end() }
        closeConnections()
        let route = configuration.route
        var chain: [DeviceID] = []
        if let hosted, let factory {
            if localSlice == nil { localSlice = try await hosted.load(factory) }
            chain.append(me)
        }
        guard !route.isEmpty else {
            guard hosted != nil else { throw MeshError.notReady("empty route and no local stage") }
            setConnected(first: nil, returnChannel: nil)
            return chain
        }
        for hop in route where !authorizer.authorize(hop.device, direction: .outbound) {
            throw MeshError.refused(code: .unauthorized, device: hop.device, message: "device \(hop.device) is not a member")
        }

        let session = UInt64.random(in: 1...UInt64.max)
        func hello(_ role: SessionRole, _ route: [RouteHop]) -> WireMessage {
            .hello(Hello(
                role: role, session: session, sender: me, modelRepo: configuration.modelRepo,
                modelRevision: configuration.modelRevision, stateWidth: UInt32(configuration.stateWidth),
                stateDType: configuration.stateDType, tuning: configuration.tuning, route: route))
        }
        let firstConnection = try await open(route[0])
        do {
            try await firstConnection.send(hello(.pipeline, route), timeout: configuration.sendTimeout)
            chain += try await awaitWelcome(firstConnection, from: route[0].device,
                                            timeout: configuration.handshakeTimeout * Double(route.count))
        } catch {
            firstConnection.close()
            throw error
        }
        var back: FramedConnection?
        if route.count >= 2, let last = route.last {
            do {
                let connection = try await open(last)
                back = connection
                try await connection.send(hello(.returnChannel, [last]), timeout: configuration.sendTimeout)
                _ = try await awaitWelcome(connection, from: last.device, timeout: configuration.handshakeTimeout)
            } catch {
                firstConnection.close()
                back?.close()
                throw error
            }
        }
        setConnected(first: firstConnection, returnChannel: back)
        return chain
    }

    private func open(_ hop: RouteHop) async throws -> FramedConnection {
        do {
            return try await FramedConnection.open(
                hop.address, tuning: configuration.tuning, limits: configuration.limits, timeout: configuration.connectTimeout)
        } catch {
            throw MeshError.stageUnavailable(device: hop.device, detail: "cannot connect to \(hop.address): \(error)")
        }
    }

    private func awaitWelcome(_ connection: FramedConnection, from device: DeviceID, timeout: TimeInterval) async throws -> [DeviceID] {
        let reply: WireMessage
        do {
            reply = try await connection.receive(timeout: timeout)
        } catch {
            throw MeshError.stageUnavailable(device: device, detail: "no welcome: \(error)")
        }
        switch reply {
        case .welcome(let version, let responder, let chain):
            guard version == WireProtocol.version else {
                throw MeshError.refused(code: .versionMismatch, device: responder, message: "protocol version \(version)")
            }
            guard responder == device else {
                throw MeshError.protocolViolation("expected \(device), \(responder) answered")
            }
            return chain
        case .error(_, let code, let device, let message):
            throw MeshError.refused(code: code, device: device, message: message)
        default:
            throw MeshError.protocolViolation("expected a welcome from \(device)")
        }
    }

    private func setConnected(first: FramedConnection?, returnChannel: FramedConnection?) {
        let mailbox = Mailbox<Event>()
        lock.lock()
        self.first = first
        self.returnChannel = returnChannel
        self.mailbox = mailbox
        connected = true
        lock.unlock()
        if let first { read(first, as: .first, into: mailbox) }
        if let returnChannel { read(returnChannel, as: .returnChannel, into: mailbox) }
        startKeepAwake()
    }

    private func read(_ connection: FramedConnection, as link: Link, into mailbox: Mailbox<Event>) {
        Task {
            while true {
                do {
                    let message = try await connection.receive(timeout: nil)
                    if !mailbox.push(.message(message, link)) {
                        connection.close()
                        mailbox.push(.closed(link, MeshError.protocolViolation("peer floods the origin")))
                        return
                    }
                } catch {
                    mailbox.push(.closed(link, error))
                    return
                }
            }
        }
    }

    private func closeConnections() {
        lock.lock()
        let connections = [first, returnChannel]
        first = nil
        returnChannel = nil
        connected = false
        keepAwake?.cancel()
        keepAwake = nil
        lock.unlock()
        for connection in connections { connection?.close() }
    }

    /// Closes the pipeline connections (the local slice stays loaded).
    public func disconnect() { closeConnections() }

    /// Disconnects and releases the local slice on its thread.
    public func shutdown() async {
        closeConnections()
        if let hosted {
            await hosted.unload()
            hosted.executor.shutdown()
        }
    }

    public var isConnected: Bool {
        lock.lock()
        defer { lock.unlock() }
        return connected
    }

    private func startKeepAwake() {
        let interval = UInt64(configuration.tuning.keepAwakeIntervalMilliseconds)
        guard interval > 0 else { return }
        let idle = UInt64(configuration.tuning.keepAwakeIdleMilliseconds) * 1_000_000
        let task = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: interval * 1_000_000)
                guard let self else { return }
                self.lock.lock()
                let active = DispatchTime.now().uptimeNanoseconds - self.lastActivityNanoseconds < idle
                let links = [self.first, self.returnChannel].compactMap { $0 }
                self.lock.unlock()
                if active { for link in links { link.sendQuietly(.ping(nonce: 0)) } }
            }
        }
        lock.lock()
        keepAwake = task
        lock.unlock()
    }

    // MARK: - Requests

    private func prepareRequest() throws -> (UInt32, FramedConnection?, Mailbox<Event>) {
        lock.lock()
        defer { lock.unlock() }
        guard connected else { throw MeshError.notConnected }
        nextRequestID &+= 1
        lastActivityNanoseconds = DispatchTime.now().uptimeNanoseconds
        return (nextRequestID, first, mailbox)
    }

    private func device(of link: Link) -> DeviceID {
        let route = configuration.route
        switch link {
        case .first: return route.first?.device ?? me
        case .returnChannel: return route.last?.device ?? me
        }
    }

    /// Waits for the reply matching `predicate`; errors and lost links end the wait.
    private func awaitReply<T>(
        _ mailbox: Mailbox<Event>, requestID: UInt32, _ match: (WireMessage) -> T?
    ) async throws -> T {
        while true {
            let event: Event
            do {
                event = try await mailbox.next(timeout: configuration.requestTimeout)
            } catch {
                closeConnections()
                let devices = configuration.route.map(\.device.rawValue).joined(separator: " → ")
                throw MeshError.timeout("no answer from the pipeline (\(devices)) within \(configuration.requestTimeout) s")
            }
            switch event {
            case .message(let message, _):
                if let value = match(message) { return value }
                // A lost device concerns every request, whichever one it was reported with.
                if case .error(let id, let code, let device, let text) = message,
                   id == requestID || id == 0 || code == .peerUnavailable {
                    if code == .peerUnavailable {
                        closeConnections()
                        throw MeshError.stageUnavailable(device: device, detail: text)
                    }
                    throw MeshError.remote(code: code, device: device, message: text)
                }
                // Anything else (a late reply to an abandoned request) is ignored.
            case .closed(let link, let error):
                closeConnections()
                throw MeshError.stageUnavailable(device: device(of: link), detail: "connection lost: \(error)")
            }
        }
    }

    /// One pass: `ids` through every stage; returns the chosen token and the timings.
    /// `positions`: the tokens' (t, h, w) rotary positions, three per id, for a prompt holding
    /// an image; every stage receives them.
    public func step(ids: [Int32], positions: [Int32]? = nil) async throws -> PipelineStep {
        if let positions, positions.count != 3 * ids.count {
            throw MeshError.protocolViolation("\(positions.count) positions for \(ids.count) tokens")
        }
        try begin()
        defer { end() }
        return try await stepUnlocked(ids: ids, positions: positions)
    }

    private func stepUnlocked(ids: [Int32], positions: [Int32]? = nil) async throws -> PipelineStep {
        let started = DispatchTime.now().uptimeNanoseconds
        let (requestID, firstConnection, mailbox) = try prepareRequest()
        var timings: [StageTiming] = []
        var state: StageState?
        if let hosted, let slice = localSlice {
            let (output, micros) = try await hosted.forward(ids: ids, positions: positions, state: nil)
            timings.append(StageTiming(device: me, layers: slice.layers, computeMicroseconds: micros))
            switch output {
            case .token, .candidates:
                guard firstConnection == nil else {
                    throw MeshError.protocolViolation("the local stage returned a token but remote stages follow")
                }
                var token: Int32 = 0
                var candidates: [TokenCandidate] = []
                if case .token(let only) = output { token = only }
                if case .candidates(let list) = output, let best = list.first {
                    token = best.id
                    candidates = list
                }
                return PipelineStep(token: token, candidates: candidates, timings: timings,
                                    roundTripMicroseconds: (DispatchTime.now().uptimeNanoseconds - started) / 1000)
            case .state(let s):
                state = s
            }
        }
        guard let firstConnection else { throw MeshError.notConnected }
        do {
            try await firstConnection.send(
                .forward(requestID: requestID, ids: ids, positions: positions, state: state, timings: timings),
                                           timeout: configuration.sendTimeout)
        } catch {
            closeConnections()
            throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
        }
        let (token, candidates, allTimings) = try await awaitReply(mailbox, requestID: requestID) {
            message -> (Int32, [TokenCandidate], [StageTiming])? in
            if case .result(let id, let token, let candidates, let timings) = message, id == requestID {
                return (token, candidates, timings)
            }
            return nil
        }
        return PipelineStep(token: token, candidates: candidates, timings: allTimings,
                            roundTripMicroseconds: (DispatchTime.now().uptimeNanoseconds - started) / 1000)
    }

    /// Starts a new conversation on every stage.
    public func reset() async throws {
        try begin()
        defer { end() }
        try await resetUnlocked()
    }

    private func resetUnlocked() async throws {
        let (requestID, firstConnection, mailbox) = try prepareRequest()
        if let hosted { try await hosted.reset() }
        guard let firstConnection else { return }
        do {
            try await firstConnection.send(.reset(requestID: requestID), timeout: configuration.sendTimeout)
        } catch {
            closeConnections()
            throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
        }
        _ = try await awaitReply(mailbox, requestID: requestID) { message -> Bool? in
            if case .resetDone(let id) = message, id == requestID { return true }
            return nil
        }
    }

    /// Measures every link of the pipeline with `samples` pings each: origin ↔ first remote
    /// stage, origin ↔ last stage (return channel), and each stage ↔ the next.
    public func probeLinks(samples: UInt16 = 10, interval: TimeInterval = 0.02) async throws -> [LinkMeasurement] {
        try begin()
        defer { end() }
        let (requestID, firstConnection, mailbox) = try prepareRequest()
        guard let firstConnection else { return [] }
        lock.lock()
        let back = returnChannel
        lock.unlock()
        var results: [LinkMeasurement] = []
        func measure(_ connection: FramedConnection, to device: DeviceID) async {
            var rtts: [UInt64] = []
            for index in 0..<Int(samples) {
                if index > 0, interval > 0 { try? await Task.sleep(nanoseconds: UInt64(interval * 1e9)) }
                if let rtt = try? await connection.roundTrip(timeout: 2) { rtts.append(rtt) }
            }
            if let stats = LinkStats(roundTripsMicroseconds: rtts) {
                results.append(LinkMeasurement(from: me, to: device, stats: stats))
            }
        }
        await measure(firstConnection, to: device(of: .first))
        if let back { await measure(back, to: device(of: .returnChannel)) }
        do {
            try await firstConnection.send(
                .probe(requestID: requestID, samples: samples, intervalMicroseconds: UInt32(interval * 1e6), measurements: []),
                timeout: configuration.sendTimeout)
        } catch {
            closeConnections()
            throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
        }
        let downstream = try await awaitReply(mailbox, requestID: requestID) { message -> [LinkMeasurement]? in
            if case .probeResult(let id, let measurements) = message, id == requestID { return measurements }
            return nil
        }
        return results + downstream
    }

    /// Reads `prompt`, then generates up to `maxTokens` tokens, stopping at a stop token or
    /// when `onToken` returns `false`. Resets the conversation first.
    public func generate(
        prompt: [Int32], maxTokens: Int, stopTokens: Set<Int32> = [], onToken: (Int32) -> Bool = { _ in true }
    ) async throws -> GenerationReport {
        try begin()
        defer { end() }
        try await resetUnlocked()
        let prefill = try await stepUnlocked(ids: prompt)
        var current = prefill.token
        var tokens: [Int32] = []
        var steps = 0
        var computeByStage: [Int: (StageTiming, UInt64)] = [:]
        var network: UInt64 = 0
        var reason = GenerationReport.StopReason.maxTokens
        let started = DispatchTime.now().uptimeNanoseconds
        while tokens.count < maxTokens {
            if stopTokens.contains(current) { reason = .stopToken; break }
            tokens.append(current)
            if !onToken(current) { reason = .cancelled; break }
            if tokens.count >= maxTokens { break }
            let step = try await stepUnlocked(ids: [current])
            for (index, timing) in step.timings.enumerated() {
                let total = (computeByStage[index]?.1 ?? 0) + timing.computeMicroseconds
                computeByStage[index] = (timing, total)
            }
            network += step.networkMicroseconds
            steps += 1
            current = step.token
        }
        let seconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
        let perStep = { (micros: UInt64) in steps > 0 ? Double(micros) / Double(steps) / 1000 : 0 }
        let devices = computeByStage.keys.sorted().compactMap { index -> GenerationReport.DeviceTime? in
            guard let (timing, total) = computeByStage[index] else { return nil }
            return .init(device: timing.device, layers: timing.layers, millisecondsPerToken: perStep(total))
        }
        return GenerationReport(
            tokens: tokens, promptTokenCount: prompt.count, prefill: prefill, decodeSteps: steps,
            decodeSeconds: seconds, stopReason: reason, deviceTimes: devices,
            networkMillisecondsPerToken: perStep(network))
    }
}

/// Measures the round trip to any member that runs a `PipelineNode`, without a pipeline
/// (for `DeviceState.latencyMilliseconds` and the planner's `NetworkCostModel`).
public enum LinkProbe {
    public static func measure(
        from me: DeviceID, to device: DeviceID, at address: StageAddress, samples: Int = 10,
        interval: TimeInterval = 0.02, tuning: LinkTuning = .init(), limits: WireLimits = .init(),
        timeout: TimeInterval = 5
    ) async throws -> LinkMeasurement {
        let connection = try await FramedConnection.open(address, tuning: tuning, limits: limits, timeout: timeout)
        defer { connection.close() }
        let hello = Hello(
            role: .probe, session: UInt64.random(in: 1...UInt64.max), sender: me, modelRepo: "", modelRevision: "",
            stateWidth: 0, stateDType: .float16, tuning: tuning,
            route: [RouteHop(device: device, layers: 0..<0, address: address)])
        try await connection.send(.hello(hello), timeout: timeout)
        switch try await connection.receive(timeout: timeout) {
        case .welcome(_, let responder, _) where responder == device: break
        case .error(_, let code, let from, let message): throw MeshError.refused(code: code, device: from, message: message)
        default: throw MeshError.protocolViolation("expected a welcome from \(device)")
        }
        // A reader must run for pongs to be matched.
        let reader = Task { while (try? await connection.receive(timeout: nil)) != nil {} }
        defer { reader.cancel() }
        var rtts: [UInt64] = []
        for index in 0..<samples {
            if index > 0, interval > 0 { try await Task.sleep(nanoseconds: UInt64(interval * 1e9)) }
            rtts.append(try await connection.roundTrip(timeout: timeout))
        }
        guard let stats = LinkStats(roundTripsMicroseconds: rtts) else {
            throw MeshError.protocolViolation("no samples")
        }
        return LinkMeasurement(from: me, to: device, stats: stats)
    }
}
