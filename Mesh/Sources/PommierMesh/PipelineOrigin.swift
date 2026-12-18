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
/// Calls must not overlap (`MeshError.busy`), with one exception: `step`, `steps`, `reset` and
/// `fork` (which counts as a call on its target slot) of different slots may be in flight together, each from its own caller (the API serving
/// several conversations); `interleave` keeps several conversations in flight from one caller.
/// A reply finds its caller by its request id: a call that may overlap another registers a
/// mailbox of its own for its requests, and the connection readers deliver there what answers
/// them; a lost link or a lost device is told to every caller. After a `stageUnavailable` or timeout error the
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
    /// A call that needs the pipeline to itself is running.
    private var exclusive = false
    /// Slots with a `step`, `steps` or `reset` in flight.
    private var sharedSlots: Set<Int> = []
    /// Mailboxes of the requests in flight that registered one, by request id.
    private var waiters: [UInt32: Mailbox<Event>] = [:]
    private var nextRequestID: UInt32 = 0
    private var lastActivityNanoseconds = DispatchTime.now().uptimeNanoseconds
    private var keepAwake: Task<Void, Never>?

    /// The output head runs on this device's stage instead of the last stage's: the last stage
    /// sends back the state of its last row and the local runner chooses the candidates. With two
    /// conversations in flight the slowest device sets the pace, and this moves a few milliseconds
    /// a token from the last device to this one. Needs a local stage and remote stages; off by
    /// default, POMMIER_HEAD_AT_ORIGIN=1 turns it on. Set it between calls only.
    public var headAtOrigin = ProcessInfo.processInfo.environment["POMMIER_HEAD_AT_ORIGIN"] == "1"

    /// What the last stage answered: the token, or its last state for this device's head.
    private enum Reply {
        case token(Int32, [TokenCandidate], [StageTiming])
        case state(StageState, [StageTiming])

        init?(_ message: WireMessage, isPending: (UInt32) -> Bool) {
            switch message {
            case .result(let id, let token, let candidates, let timings) where isPending(id):
                self = .token(token, candidates, timings)
            case .lastState(let id, let state, let timings) where isPending(id):
                self = .state(state, timings)
            default: return nil
            }
        }
    }

    /// The token of a reply; a state goes through the local head first, whose time is added as
    /// one more timing of this device (with no layers). `wanted: false` skips the head: the token
    /// after a chunk that is not the prompt's last is never used.
    private func resolve(_ reply: Reply, wanted: Bool = true) async throws -> (Int32, [TokenCandidate], [StageTiming]) {
        switch reply {
        case .token(let token, let candidates, let timings): return (token, candidates, timings)
        case .state(let state, var timings):
            guard wanted else { return (0, [], timings) }
            guard let hosted, let slice = localSlice else {
                throw MeshError.protocolViolation("a state came back but this device has no stage for the output head")
            }
            let (output, micros) = try await hosted.head(state: state)
            let end = slice.layers.upperBound
            timings.append(StageTiming(device: me, layers: end..<end, computeMicroseconds: micros))
            guard case .candidates(let list) = output, let best = list.first else {
                throw MeshError.protocolViolation("the local head returned no candidate")
            }
            return (best.id, list, timings)
        }
    }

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
        if exclusive || !sharedSlots.isEmpty { throw MeshError.busy }
        exclusive = true
    }

    private func end() {
        lock.lock()
        exclusive = false
        lock.unlock()
    }

    /// A call on `slot` that other slots' calls may overlap.
    private func beginShared(slot: Int) throws {
        lock.lock()
        defer { lock.unlock() }
        if exclusive || sharedSlots.contains(slot) { throw MeshError.busy }
        sharedSlots.insert(slot)
    }

    private func endShared(slot: Int) {
        lock.lock()
        sharedSlots.remove(slot)
        lock.unlock()
    }

    /// The replies to `requestID` go to `mailbox` until `unregister`.
    private func register(_ requestID: UInt32, _ mailbox: Mailbox<Event>) {
        lock.lock()
        waiters[requestID] = mailbox
        lock.unlock()
    }

    private func unregister(_ requestIDs: [UInt32]) {
        lock.lock()
        for id in requestIDs { waiters[id] = nil }
        lock.unlock()
    }

    /// Hands an event to who waits for it: the mailbox registered for the request it answers,
    /// else `shared` (the calls that have the pipeline to themselves read there). A lost link or
    /// a lost device goes to every mailbox. `false` when a mailbox is full.
    private func deliver(_ event: Event, shared: Mailbox<Event>) -> Bool {
        var targets: [Mailbox<Event>] = []
        var everyone = false
        lock.lock()
        switch event {
        case .closed:
            everyone = true
        case .message(let message, _):
            switch message {
            case .error(let id, let code, _, _):
                if id == 0 || code == .peerUnavailable { everyone = true } else if let box = waiters[id] { targets = [box] }
            case .result(let id, _, _, _), .lastState(let id, _, _), .rowResults(let id, _, _):
                if let box = waiters[id] { targets = [box] }
            case .resetDone(let id), .forkDone(let id):
                if let box = waiters[id] { targets = [box] }
            case .encodedImages(let id, _, _, _):
                if let box = waiters[id] { targets = [box] }
            default:
                break
            }
        }
        if everyone {
            targets = [shared]
            for box in waiters.values where !targets.contains(where: { $0 === box }) { targets.append(box) }
        } else if targets.isEmpty {
            // A late reply to an abandoned request, when no call reads the shared mailbox: dropped
            // here, or such replies would pile up there until the peer seemed to flood the origin.
            var answersARequest = false
            if case .message(let message, _) = event {
                switch message {
                case .result, .lastState, .rowResults, .resetDone, .forkDone, .encodedImages, .error: answersARequest = true
                default: break
                }
            }
            if answersARequest, !exclusive {
                lock.unlock()
                return true
            }
            targets = [shared]
        }
        lock.unlock()
        var delivered = true
        for box in targets where !box.push(event) { delivered = false }
        return delivered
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
        Task { [weak self] in
            /// Without the origin there is nobody but the shared mailbox.
            func hand(_ event: Event) -> Bool { self?.deliver(event, shared: mailbox) ?? mailbox.push(event) }
            while true {
                do {
                    let message = try await connection.receive(timeout: nil)
                    if !hand(.message(message, link)) {
                        connection.close()
                        _ = hand(.closed(link, MeshError.protocolViolation("peer floods the origin")))
                        return
                    }
                } catch {
                    _ = hand(.closed(link, error))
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
    /// `mark`: every stage then marks the conversation as it is after the pass, as a point
    /// `fork` can start a copy from.
    public func step(ids: [Int32], positions: [Int32]? = nil, slot: Int = 0, mark: Bool = false) async throws -> PipelineStep {
        if let positions, positions.count != 3 * ids.count {
            throw MeshError.protocolViolation("\(positions.count) positions for \(ids.count) tokens")
        }
        try beginShared(slot: slot)
        defer { endShared(slot: slot) }
        let busy = stepsInRows ? busySlots(stepping: slot) : 1
        if stepsInRows, ids.count == 1, positions == nil, !mark, !headAtOrigin, hosted != nil, localSlice != nil,
           hasRemoteStages, busy > rowsAbove {
            return try await stepInRows(token: ids[0], slot: slot)
        }
        return try await stepUnlocked(ids: ids, positions: positions, slot: slot, mark: mark)
    }

    /// EXPERIMENTAL: row passes start once more than this many conversations step at once
    /// (`POMMIER_BATCH_ROWS_ABOVE`, default 3): below, each keeps passes of its own, where the
    /// last stage's draft head can add drafts.
    public var rowsAbove = Int(ProcessInfo.processInfo.environment["POMMIER_BATCH_ROWS_ABOVE"] ?? "") ?? 3
    /// Guarded by `lock`: when each slot last stepped.
    private var lastStepAt: [Int: UInt64] = [:]

    /// The conversations that stepped in the last half second, `slot` (stepping now) included.
    private func busySlots(stepping slot: Int) -> Int {
        lock.lock()
        defer { lock.unlock() }
        // Read under the lock: another conversation may have written a later time just before.
        let now = DispatchTime.now().uptimeNanoseconds
        lastStepAt[slot] = now
        lastStepAt = lastStepAt.filter { $0.value + 500_000_000 > now }
        return lastStepAt.count
    }

    private var hasRemoteStages: Bool {
        lock.lock()
        defer { lock.unlock() }
        return first != nil
    }

    // MARK: - One-token steps of several conversations in one pass (EXPERIMENTAL)

    /// EXPERIMENTAL (POMMIER_BATCH_ROWS=1 on every device, in the environment or the defaults):
    /// the one-token `step`s of different slots (the API serving several conversations) are
    /// gathered and travel as ONE `forwardRows` pass, one row per conversation. Prompts, marks
    /// and image positions still travel as passes of their own. Off: nothing changes.
    public static let rowsInSteps =
        UserDefaults.standard.bool(forKey: "POMMIER_BATCH_ROWS") || ProcessInfo.processInfo.environment["POMMIER_BATCH_ROWS"] != nil
    /// `rowsInSteps` for this origin (tests turn it on). Set it between calls only.
    public var stepsInRows = PipelineOrigin.rowsInSteps
    /// Row passes on their way at once (about one per stage, so that every stage has one to work
    /// on); the conversations are spread evenly over them (`POMMIER_BATCH_ROWS_GROUPS`, default 3).
    public var rowGroups = Int(ProcessInfo.processInfo.environment["POMMIER_BATCH_ROWS_GROUPS"] ?? "") ?? 3
    /// After a row pass comes back, how long its conversations are waited for to come back with
    /// their next token before a new pass leaves without them (`POMMIER_BATCH_ROWS_GATHER_MS`).
    public var rowGatherSeconds = (Double(ProcessInfo.processInfo.environment["POMMIER_BATCH_ROWS_GATHER_MS"] ?? "") ?? 2) / 1000

    private struct RowWaiter {
        let slot: Int
        let token: Int32
        let done: Once<PipelineStep>
    }

    private struct RowPass {
        let waiters: [RowWaiter]
        let started: UInt64
    }

    /// Guarded by `lock`.
    private var rowQueue: [RowWaiter] = []
    private var rowPasses: [UInt32: RowPass] = [:]
    /// Slots of a pass that came back, expected with their next token until `rowExpectedUntil`.
    private var rowExpected: Set<Int> = []
    private var rowExpectedUntil: UInt64 = 0
    private var rowDispatching = false
    private var rowPassesSent = 0
    private var rowsSent = 0
    private var rowPassesShared = 0

    /// Row passes sent since this origin was made, the rows they held, and the passes that held
    /// more than one row (conversations really computed together).
    public var rowPassTotals: (passes: Int, rows: Int, shared: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (rowPassesSent, rowsSent, rowPassesShared)
    }
    /// The row passes' replies, and the wake-ups of the dispatcher (a `ping` with `rowKick`).
    private let rowMailbox = Mailbox<Event>(capacity: 4096)
    private static let rowKick: UInt64 = 0x524F_5753

    private func stepInRows(token: Int32, slot: Int) async throws -> PipelineStep {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<PipelineStep, Error>) in
            lock.lock()
            rowQueue.append(RowWaiter(slot: slot, token: token, done: Once(continuation)))
            rowExpected.remove(slot)
            let start = !rowDispatching
            rowDispatching = true
            lock.unlock()
            if start {
                Task { await self.dispatchRows() }
            } else {
                rowMailbox.push(.message(.ping(nonce: Self.rowKick), .first))
            }
        }
    }

    /// Sends the waiting conversations as row passes and hands each its answer; ends when
    /// nothing waits and nothing is on its way.
    private func dispatchRows() async {
        while true {
            lock.lock()
            let now = DispatchTime.now().uptimeNanoseconds
            if rowPasses.isEmpty && rowQueue.isEmpty {
                rowExpected.removeAll()
                rowDispatching = false
                lock.unlock()
                return
            }
            let groups = max(1, rowGroups)
            var batch: [RowWaiter] = []
            var wait = configuration.requestTimeout
            if !rowQueue.isEmpty && rowPasses.count < groups {
                if !rowExpected.isEmpty && now < rowExpectedUntil {
                    wait = max(0.0002, Double(rowExpectedUntil - now) / 1e9)
                } else {
                    rowExpected.removeAll()
                    let active = rowQueue.count + rowPasses.values.reduce(0) { $0 + $1.waiters.count }
                    let cap = max(1, (active + groups - 1) / groups)
                    batch = Array(rowQueue.prefix(cap))
                    rowQueue.removeFirst(batch.count)
                }
            }
            let oldest = rowPasses.values.map(\.started).min()
            lock.unlock()

            if !batch.isEmpty {
                await launchRows(batch)
                continue
            }
            let event: Event
            do {
                event = try await rowMailbox.next(timeout: wait)
            } catch {
                if let oldest, Double(DispatchTime.now().uptimeNanoseconds - oldest) / 1e9 > configuration.requestTimeout {
                    closeConnections()
                    failAllRows(MeshError.timeout("no answer from the pipeline within \(configuration.requestTimeout) s"))
                }
                continue
            }
            switch event {
            case .message(.rowResults(let id, let rows, let timings), _):
                lock.lock()
                let pass = rowPasses.removeValue(forKey: id)
                if let pass {
                    rowExpected.formUnion(pass.waiters.map(\.slot))
                    rowExpectedUntil = DispatchTime.now().uptimeNanoseconds + UInt64(rowGatherSeconds * 1e9)
                }
                lock.unlock()
                unregister([id])
                guard let pass else { continue }
                guard rows.count == pass.waiters.count, rows.allSatisfy({ !$0.isEmpty }) else {
                    let error = MeshError.protocolViolation("\(rows.count) rows answered for \(pass.waiters.count) sent")
                    for waiter in pass.waiters { waiter.done.fail(error) }
                    continue
                }
                let roundTrip = (DispatchTime.now().uptimeNanoseconds - pass.started) / 1000
                for (waiter, row) in zip(pass.waiters, rows) {
                    waiter.done.succeed(PipelineStep(
                        token: row[0].id, candidates: row, timings: timings, roundTripMicroseconds: roundTrip))
                }
            case .message(.error(let id, let code, let device, let text), _):
                if code == .peerUnavailable || id == 0 {
                    if code == .peerUnavailable { closeConnections() }
                    failAllRows(code == .peerUnavailable
                        ? MeshError.stageUnavailable(device: device, detail: text)
                        : MeshError.remote(code: code, device: device, message: text))
                } else {
                    lock.lock()
                    let pass = rowPasses.removeValue(forKey: id)
                    lock.unlock()
                    unregister([id])
                    for waiter in pass?.waiters ?? [] {
                        waiter.done.fail(MeshError.remote(code: code, device: device, message: text))
                    }
                }
            case .closed(let link, let error):
                closeConnections()
                failAllRows(MeshError.stageUnavailable(device: device(of: link), detail: "connection lost: \(error)"))
            case .message:
                continue
            }
        }
    }

    /// Runs the local stage on `batch` and sends the pass on; a failure fails its conversations.
    private func launchRows(_ batch: [RowWaiter]) async {
        let started = DispatchTime.now().uptimeNanoseconds
        var requestID: UInt32?
        do {
            let (id, firstConnection, _) = try prepareRequest()
            requestID = id
            guard let firstConnection, let hosted, let slice = localSlice else { throw MeshError.notConnected }
            register(id, rowMailbox)
            lock.lock()
            rowPasses[id] = RowPass(waiters: batch, started: started)
            rowPassesSent += 1
            rowsSent += batch.count
            if batch.count > 1 { rowPassesShared += 1 }
            lock.unlock()
            let (output, micros) = try await hosted.forwardRows(
                slots: batch.map(\.slot), ids: batch.map(\.token), state: nil)
            guard case .state(let state) = output else {
                throw MeshError.protocolViolation("the local stage returned tokens but remote stages follow")
            }
            do {
                try await firstConnection.send(
                    .forwardRows(
                        requestID: id, slots: batch.map { UInt8($0.slot) }, ids: batch.map(\.token), state: state,
                        timings: [StageTiming(device: me, layers: slice.layers, computeMicroseconds: micros)]),
                    timeout: configuration.sendTimeout)
            } catch {
                closeConnections()
                throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
            }
        } catch {
            if let requestID {
                lock.lock()
                rowPasses[requestID] = nil
                lock.unlock()
                unregister([requestID])
            }
            for waiter in batch { waiter.done.fail(error) }
        }
    }

    /// Fails every conversation waiting for a row pass or on one.
    private func failAllRows(_ error: Error) {
        lock.lock()
        let waiters = rowQueue + rowPasses.values.flatMap(\.waiters)
        let ids = Array(rowPasses.keys)
        rowQueue.removeAll()
        rowPasses.removeAll()
        rowExpected.removeAll()
        lock.unlock()
        unregister(ids)
        for waiter in waiters { waiter.done.fail(error) }
    }

    private func stepUnlocked(
        ids: [Int32], positions: [Int32]? = nil, slot: Int = 0, mark: Bool = false
    ) async throws -> PipelineStep {
        let started = DispatchTime.now().uptimeNanoseconds
        let (requestID, firstConnection, _) = try prepareRequest()
        // Its own mailbox: another slot's pass may be on its way at the same time.
        let mailbox = Mailbox<Event>()
        register(requestID, mailbox)
        defer { unregister([requestID]) }
        var timings: [StageTiming] = []
        var state: StageState?
        if let hosted, let slice = localSlice {
            let (output, micros) = try await hosted.forward(ids: ids, positions: positions, state: nil, slot: slot, mark: mark)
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
                .forward(
                    requestID: requestID, ids: ids, positions: positions, state: state, timings: timings, slot: UInt8(slot),
                    headAtOrigin: headAtOrigin && hosted != nil, mark: mark),
                timeout: configuration.sendTimeout)
        } catch {
            closeConnections()
            throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
        }
        let reply = try await awaitReply(mailbox, requestID: requestID) { Reply($0) { $0 == requestID } }
        let (token, candidates, allTimings) = try await resolve(reply)
        return PipelineStep(token: token, candidates: candidates, timings: allTimings,
                            roundTripMicroseconds: (DispatchTime.now().uptimeNanoseconds - started) / 1000)
    }

    /// Several passes in a row with the stages overlapping: while the remote stages work on one
    /// chunk, the local stage computes the next. At most `window` chunks are on their way at any
    /// time, which bounds the memory the states take. One step per chunk, in order; a step's
    /// round trip then includes its wait behind the chunk before it.
    ///
    /// Passes one at a time when there is nothing to overlap: one chunk, no local stage, no
    /// remote stage, or `window` below 2.
    ///
    /// `marking`: the chunks (by index) after which every stage marks the conversation, as `step`
    /// does with `mark`.
    ///
    /// `onStep`: called with a chunk's index once every stage has read it (and marked the
    /// conversation, when asked to), in order, while later chunks are still on their way.
    public func steps(
        chunks: [[Int32]], window: Int = 2, slot: Int = 0, marking: Set<Int> = [], onStep: ((Int) -> Void)? = nil
    ) async throws -> [PipelineStep] {
        try beginShared(slot: slot)
        defer { endShared(slot: slot) }
        guard chunks.count > 1, window > 1, let hosted, let slice = localSlice else {
            var steps: [PipelineStep] = []
            for (index, ids) in chunks.enumerated() {
                steps.append(try await stepUnlocked(ids: ids, slot: slot, mark: marking.contains(index)))
                onStep?(index)
            }
            return steps
        }
        var results = [PipelineStep?](repeating: nil, count: chunks.count)
        var pending: [UInt32: (index: Int, started: UInt64)] = [:]
        // One mailbox of its own for all its chunks: another slot's pass may be on its way.
        let mailbox = Mailbox<Event>()
        var registered: [UInt32] = []
        defer { unregister(registered) }

        /// Waits for the result of one chunk on its way, whichever comes first.
        func collectOne() async throws {
            let (id, reply) = try await awaitAnyResult(mailbox) { pending[$0] != nil }
            guard let chunk = pending.removeValue(forKey: id) else { return }
            let (token, candidates, timings) = try await resolve(reply, wanted: chunk.index == chunks.count - 1)
            results[chunk.index] = PipelineStep(
                token: token, candidates: candidates, timings: timings,
                roundTripMicroseconds: (DispatchTime.now().uptimeNanoseconds - chunk.started) / 1000)
            onStep?(chunk.index)
        }

        for (index, ids) in chunks.enumerated() {
            let started = DispatchTime.now().uptimeNanoseconds
            let (requestID, firstConnection, _) = try prepareRequest()
            register(requestID, mailbox)
            registered.append(requestID)
            guard let firstConnection else { throw MeshError.notConnected }
            let (output, micros) = try await hosted.forward(
                ids: ids, positions: nil, state: nil, slot: slot, mark: marking.contains(index))
            guard case .state(let state) = output else {
                throw MeshError.protocolViolation("the local stage returned a token but remote stages follow")
            }
            let timings = [StageTiming(device: me, layers: slice.layers, computeMicroseconds: micros)]
            do {
                try await firstConnection.send(
                    .forward(
                        requestID: requestID, ids: ids, positions: nil, state: state, timings: timings, slot: UInt8(slot),
                        headAtOrigin: headAtOrigin, mark: marking.contains(index)),
                    timeout: configuration.sendTimeout)
            } catch {
                closeConnections()
                throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
            }
            pending[requestID] = (index, started)
            while pending.count >= window { try await collectOne() }
        }
        while !pending.isEmpty { try await collectOne() }
        return results.compactMap { $0 }
    }

    /// The result of whichever request on its way answers first (`isPending` tells them from late
    /// replies to abandoned requests); errors and lost links end the wait.
    private func awaitAnyResult(
        _ mailbox: Mailbox<Event>, isPending: (UInt32) -> Bool
    ) async throws -> (UInt32, Reply) {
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
                if let reply = Reply(message, isPending: isPending) {
                    switch message {
                    case .result(let id, _, _, _), .lastState(let id, _, _): return (id, reply)
                    default: break
                    }
                }
                if case .error(let id, let code, let device, let text) = message,
                   isPending(id) || id == 0 || code == .peerUnavailable {
                    if code == .peerUnavailable {
                        closeConnections()
                        throw MeshError.stageUnavailable(device: device, detail: text)
                    }
                    throw MeshError.remote(code: code, device: device, message: text)
                }
            case .closed(let link, let error):
                closeConnections()
                throw MeshError.stageUnavailable(device: device(of: link), detail: "connection lost: \(error)")
            }
        }
    }

    /// What one conversation asks for next, in `interleave`.
    public struct SlotWork: Sendable {
        /// The tokens to read: the token just chosen, or a prompt (one chunk).
        public var ids: [Int32]
        /// Start a new conversation in the slot before reading them.
        public var fresh: Bool
        /// Where the output head runs for this pass; `nil` follows `headAtOrigin`. Chosen pass by
        /// pass, it shares the head's time between this device and the last one.
        public var headAtOrigin: Bool?
        public init(ids: [Int32], fresh: Bool = false, headAtOrigin: Bool? = nil) {
            self.ids = ids
            self.fresh = fresh
            self.headAtOrigin = headAtOrigin
        }
    }

    /// Several conversations in flight at once, one per slot: while the remote stages compute a
    /// pass of one conversation, the local stage computes a pass of another, so no stage waits
    /// for the ring to come round. Each conversation still advances one pass at a time.
    ///
    /// `next(slot, previous)` is called whenever a slot has nothing on its way: first with `nil`,
    /// then with the result of the slot's last pass. It returns the slot's next pass, or `nil`
    /// when the slot is done; `interleave` returns once every slot is done. Slots are served in
    /// the order their results came back. Needs a local stage and at least one remote stage.
    public func interleave(
        slots: Int, next: (_ slot: Int, _ previous: PipelineStep?) throws -> SlotWork?
    ) async throws {
        try begin()
        defer { end() }
        guard let hosted, let slice = localSlice else {
            throw MeshError.notReady("interleaved conversations need a local stage")
        }
        var ready = Array(0..<max(1, slots))
        var last = [PipelineStep?](repeating: nil, count: ready.count)
        var pending: [UInt32: (slot: Int, started: UInt64)] = [:]
        var mailbox: Mailbox<Event>?
        while true {
            if !ready.isEmpty {
                let slot = ready.removeFirst()
                guard let work = try next(slot, last[slot]) else { continue }
                let started = DispatchTime.now().uptimeNanoseconds
                let (requestID, firstConnection, box) = try prepareRequest()
                mailbox = box
                guard let firstConnection else { throw MeshError.notReady("interleaved conversations need a remote stage") }
                do {
                    if work.fresh {
                        try await hosted.reset(slot: slot)
                        // Its `resetDone` is not waited for: the stages take messages in order.
                        try await firstConnection.send(.reset(requestID: requestID, slot: UInt8(slot)), timeout: configuration.sendTimeout)
                    }
                    let (output, micros) = try await hosted.forward(ids: work.ids, state: nil, slot: slot)
                    guard case .state(let state) = output else {
                        throw MeshError.protocolViolation("the local stage returned a token but remote stages follow")
                    }
                    let timings = [StageTiming(device: me, layers: slice.layers, computeMicroseconds: micros)]
                    try await firstConnection.send(
                        .forward(
                            requestID: requestID, ids: work.ids, positions: nil, state: state, timings: timings, slot: UInt8(slot),
                            headAtOrigin: work.headAtOrigin ?? headAtOrigin),
                        timeout: configuration.sendTimeout)
                } catch let error as MeshError {
                    throw error
                } catch {
                    closeConnections()
                    throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
                }
                pending[requestID] = (slot, started)
            } else if let box = mailbox, !pending.isEmpty {
                let (id, reply) = try await awaitAnyResult(box) { pending[$0] != nil }
                guard let pass = pending.removeValue(forKey: id) else { continue }
                let (token, candidates, timings) = try await resolve(reply)
                last[pass.slot] = PipelineStep(
                    token: token, candidates: candidates, timings: timings,
                    roundTripMicroseconds: (DispatchTime.now().uptimeNanoseconds - pass.started) / 1000)
                ready.append(pass.slot)
            } else {
                return
            }
        }
    }

    /// EXPERIMENTAL (POMMIER_BATCH_ROWS=1 on every device): `interleave`, with the conversations
    /// split into `groups` groups (about one per stage, so that every stage has a pass to work
    /// on). The conversations of a group that each continue with one token travel as ONE pass of
    /// one row each (`forwardRows`); a prompt still travels as a pass of its own. A group goes
    /// round again once every pass of it came back. The output head runs on the last stage.
    public func interleaveRows(
        slots: Int, groups: Int, next: (_ slot: Int, _ previous: PipelineStep?) throws -> SlotWork?
    ) async throws {
        try begin()
        defer { end() }
        guard let hosted, let slice = localSlice else {
            throw MeshError.notReady("interleaved conversations need a local stage")
        }
        let count = max(1, slots)
        let groupCount = min(max(1, groups), count)
        let members = (0..<groupCount).map { g in Array(stride(from: g, to: count, by: groupCount)) }
        var readyGroups = Array(0..<groupCount)
        var done = Set<Int>()
        var last = [PipelineStep?](repeating: nil, count: count)
        /// Per request: its group, its slots (in row order) and when it left.
        var pending: [UInt32: (group: Int, slots: [Int], started: UInt64)] = [:]
        var waitingPasses = [Int](repeating: 0, count: groupCount)
        var mailbox: Mailbox<Event>?

        func send(_ message: WireMessage, on connection: FramedConnection) async throws {
            do {
                try await connection.send(message, timeout: configuration.sendTimeout)
            } catch {
                closeConnections()
                throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
            }
        }

        while true {
            if !readyGroups.isEmpty {
                let group = readyGroups.removeFirst()
                var rows: [(slot: Int, token: Int32)] = []
                for slot in members[group] where !done.contains(slot) {
                    guard let work = try next(slot, last[slot]) else {
                        done.insert(slot)
                        continue
                    }
                    if !work.fresh && work.ids.count == 1 {
                        rows.append((slot, work.ids[0]))
                        continue
                    }
                    // A prompt: a pass of its own, as `interleave` sends it.
                    let started = DispatchTime.now().uptimeNanoseconds
                    let (requestID, firstConnection, box) = try prepareRequest()
                    mailbox = box
                    guard let firstConnection else { throw MeshError.notReady("interleaved conversations need a remote stage") }
                    if work.fresh {
                        try await hosted.reset(slot: slot)
                        try await send(.reset(requestID: requestID, slot: UInt8(slot)), on: firstConnection)
                    }
                    let (output, micros) = try await hosted.forward(ids: work.ids, state: nil, slot: slot)
                    guard case .state(let state) = output else {
                        throw MeshError.protocolViolation("the local stage returned a token but remote stages follow")
                    }
                    try await send(
                        .forward(
                            requestID: requestID, ids: work.ids, positions: nil, state: state,
                            timings: [StageTiming(device: me, layers: slice.layers, computeMicroseconds: micros)],
                            slot: UInt8(slot)),
                        on: firstConnection)
                    pending[requestID] = (group, [slot], started)
                    waitingPasses[group] += 1
                }
                if !rows.isEmpty {
                    let started = DispatchTime.now().uptimeNanoseconds
                    let (requestID, firstConnection, box) = try prepareRequest()
                    mailbox = box
                    guard let firstConnection else { throw MeshError.notReady("interleaved conversations need a remote stage") }
                    let (output, micros) = try await hosted.forwardRows(
                        slots: rows.map(\.slot), ids: rows.map(\.token), state: nil)
                    guard case .state(let state) = output else {
                        throw MeshError.protocolViolation("the local stage returned tokens but remote stages follow")
                    }
                    try await send(
                        .forwardRows(
                            requestID: requestID, slots: rows.map { UInt8($0.slot) }, ids: rows.map(\.token), state: state,
                            timings: [StageTiming(device: me, layers: slice.layers, computeMicroseconds: micros)]),
                        on: firstConnection)
                    pending[requestID] = (group, rows.map(\.slot), started)
                    waitingPasses[group] += 1
                }
            } else if let box = mailbox, !pending.isEmpty {
                let (id, answer) = try await awaitAnyRows(box) { pending[$0] != nil }
                guard let pass = pending.removeValue(forKey: id) else { continue }
                let roundTrip = (DispatchTime.now().uptimeNanoseconds - pass.started) / 1000
                switch answer {
                case .single(let reply):
                    let (token, candidates, timings) = try await resolve(reply)
                    last[pass.slots[0]] = PipelineStep(
                        token: token, candidates: candidates, timings: timings, roundTripMicroseconds: roundTrip)
                case .rows(let rows, let timings):
                    guard rows.count == pass.slots.count, rows.allSatisfy({ !$0.isEmpty }) else {
                        throw MeshError.protocolViolation("\(rows.count) rows answered for \(pass.slots.count) sent")
                    }
                    for (slot, row) in zip(pass.slots, rows) {
                        last[slot] = PipelineStep(
                            token: row[0].id, candidates: row, timings: timings, roundTripMicroseconds: roundTrip)
                    }
                }
                waitingPasses[pass.group] -= 1
                if waitingPasses[pass.group] == 0 { readyGroups.append(pass.group) }
            } else {
                return
            }
        }
    }

    private enum RowsAnswer {
        case single(Reply)
        case rows([[TokenCandidate]], [StageTiming])
    }

    /// `awaitAnyResult`, also taking the answers to `forwardRows`.
    private func awaitAnyRows(
        _ mailbox: Mailbox<Event>, isPending: (UInt32) -> Bool
    ) async throws -> (UInt32, RowsAnswer) {
        while true {
            let event: Event
            do {
                event = try await mailbox.next(timeout: configuration.requestTimeout)
            } catch {
                closeConnections()
                throw MeshError.timeout("no answer from the pipeline within \(configuration.requestTimeout) s")
            }
            switch event {
            case .message(let message, _):
                if case .rowResults(let id, let rows, let timings) = message, isPending(id) {
                    return (id, .rows(rows, timings))
                }
                if let reply = Reply(message, isPending: isPending) {
                    switch message {
                    case .result(let id, _, _, _), .lastState(let id, _, _): return (id, .single(reply))
                    default: break
                    }
                }
                if case .error(let id, let code, let device, let text) = message,
                   isPending(id) || id == 0 || code == .peerUnavailable {
                    if code == .peerUnavailable {
                        closeConnections()
                        throw MeshError.stageUnavailable(device: device, detail: text)
                    }
                    throw MeshError.remote(code: code, device: device, message: text)
                }
            case .closed(let link, let error):
                closeConnections()
                throw MeshError.stageUnavailable(device: device(of: link), detail: "connection lost: \(error)")
            }
        }
    }

    /// Starts a new conversation on every stage (in `slot`).
    public func reset(slot: Int = 0) async throws {
        try beginShared(slot: slot)
        defer { endShared(slot: slot) }
        try await resetUnlocked(slot: slot)
    }

    private func resetUnlocked(slot: Int = 0) async throws {
        let (requestID, firstConnection, _) = try prepareRequest()
        let mailbox = Mailbox<Event>()
        register(requestID, mailbox)
        defer { unregister([requestID]) }
        if let hosted { try await hosted.reset(slot: slot) }
        guard let firstConnection else { return }
        do {
            try await firstConnection.send(.reset(requestID: requestID, slot: UInt8(slot)), timeout: configuration.sendTimeout)
        } catch {
            closeConnections()
            throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
        }
        _ = try await awaitReply(mailbox, requestID: requestID) { message -> Bool? in
            if case .resetDone(let id) = message, id == requestID { return true }
            return nil
        }
    }

    /// Makes slot `target` a copy of the first `tokens` tokens of slot `source`'s conversation on
    /// every stage (the local one first), so that a conversation starting like another one reads
    /// only what differs. `tokens` is a count `source` was marked at (`step` with `mark`), or all
    /// it holds. Whatever `target` held is replaced. `target` may be `source` itself: the slot is
    /// then cut back to a point it was marked at (a client that takes a turn back).
    ///
    /// Throws when a stage cannot make the copy; `target` may then hold the copy on some stages
    /// only: `reset(slot:)` it before anything is read into it.
    ///
    /// `source` is only read, and its own passes may be in flight meanwhile: each stage makes the
    /// copy between two of them. It must not be reset, nor read into from a fresh conversation,
    /// until this returns: the stages could then copy from two different conversations. The caller
    /// sees to that, this call does not hold `source`.
    public func fork(from source: Int, to target: Int, keeping tokens: Int) async throws {
        guard (0...Int(UInt8.max)).contains(source), (0...Int(UInt8.max)).contains(target),
              tokens > 0, tokens <= Int(UInt32.max)
        else { throw MeshError.protocolViolation("cannot copy \(tokens) tokens of slot \(source) to slot \(target)") }
        try beginShared(slot: target)
        defer { endShared(slot: target) }
        let (requestID, firstConnection, _) = try prepareRequest()
        let mailbox = Mailbox<Event>()
        register(requestID, mailbox)
        defer { unregister([requestID]) }
        if let hosted { try await hosted.fork(from: source, to: target, keeping: tokens) }
        guard let firstConnection else { return }
        do {
            try await firstConnection.send(
                .fork(requestID: requestID, from: UInt8(source), to: UInt8(target), keeping: UInt32(tokens)),
                timeout: configuration.sendTimeout)
        } catch {
            closeConnections()
            throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
        }
        _ = try await awaitReply(mailbox, requestID: requestID) { message -> Bool? in
            if case .forkDone(let id) = message, id == requestID { return true }
            return nil
        }
    }

    /// The images of one prompt, encoded by a stage.
    public struct RemoteImages: Hashable, Sendable {
        /// The stage whose vision tower encoded them.
        public var device: DeviceID
        /// One entry per image file, in order.
        public var images: [EncodedImageRows]
        /// Preprocessing and tower on that stage; the rest of the wait is the transfer.
        public var computeMicroseconds: UInt64
        public var roundTripMicroseconds: UInt64
    }

    /// Sends the image files of one prompt to the first stage of the pipeline that holds the
    /// model's vision tower and returns its rows, as its tower produced them. Other slots' passes
    /// may be in flight meanwhile. A stage that fails, or a pipeline without a tower, throws: the
    /// prompt is never read without its images.
    public func encodeImages(_ files: [Data]) async throws -> RemoteImages {
        guard !files.isEmpty else { throw MeshError.protocolViolation("no image to encode") }
        let (requestID, firstConnection, _) = try prepareRequest()
        guard let firstConnection else {
            throw MeshError.notReady("no stage to encode the images: the pipeline has no remote stage")
        }
        let mailbox = Mailbox<Event>()
        register(requestID, mailbox)
        defer { unregister([requestID]) }
        let started = DispatchTime.now().uptimeNanoseconds
        do {
            try await firstConnection.send(.encodeImages(requestID: requestID, images: files), timeout: configuration.sendTimeout)
        } catch let error as WireError {
            // Too many or too large for one frame: nothing was sent, the pipeline is intact.
            throw MeshError.protocolViolation("the images cannot be sent: \(error)")
        } catch {
            closeConnections()
            throw MeshError.stageUnavailable(device: device(of: .first), detail: "\(error)")
        }
        let reply = try await awaitReply(mailbox, requestID: requestID) { message -> RemoteImages? in
            guard case .encodedImages(let id, let device, let images, let micros) = message, id == requestID else { return nil }
            return RemoteImages(device: device, images: images, computeMicroseconds: micros, roundTripMicroseconds: 0)
        }
        guard reply.images.count == files.count else {
            throw MeshError.protocolViolation("\(reply.images.count) images came back for \(files.count) sent")
        }
        var result = reply
        result.roundTripMicroseconds = (DispatchTime.now().uptimeNanoseconds - started) / 1000
        return result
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
