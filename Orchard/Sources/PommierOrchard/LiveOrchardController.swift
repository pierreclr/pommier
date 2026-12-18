import Foundation
import ModelStore
import PommierAPI
import PommierCore
import PommierMesh

/// The real `OrchardController`.
///
/// Where state lives:
/// - this device's membership, lent memory and last known plan: `PersistedState`, in the data
///   directory (`orchard.json`), saved on every change;
/// - other devices' state: their last `StateReport`, in memory, refreshed every few seconds;
/// - the orchard's plan (placement, goal, phase): decided by the coordinating device (where
///   Install or Start was pressed) and broadcast to every member; the newest plan wins.
///
/// The coordinating device runs `reconcile()` on every tick: it compares the plan with what the
/// hosts report (on disk, loaded, reachable) and sends what is missing (assign, load), then
/// opens the pipeline and the API server. The same loop pauses the model when a host goes
/// missing and resumes it when the host is back.
@MainActor
public final class LiveOrchardController: OrchardController {
    public private(set) var snapshot: OrchardSnapshot {
        didSet { if snapshot != oldValue { onChange?() } }
    }
    public var onChange: (@MainActor () -> Void)?

    public struct Dependencies: Sendable {
        public var transport: ControlTransport
        public var installer: SliceInstalling
        public var stageHost: StageHosting
        public var originHost: OriginHosting
        public var awake: AwakeKeeping
        /// This device's description (free disk refreshed on each call).
        public var localInfo: @Sendable () -> DeviceInfo
        /// Supported models; the first is shown.
        public var models: [SupportedModel]
        /// Vision tower bytes the origin must keep free for images (0 for a text-only directory).
        public var visionTowerBytes: @Sendable (String) -> UInt64
        public var log: @Sendable (String) -> Void
        /// Starts the API server; returns the bound port. Tests replace it.
        public var startServer: @Sendable (OrchardGenerator, Tokenizing, String, UInt16) async throws -> (port: UInt16, stop: @Sendable () -> Void)

        public init(
            transport: ControlTransport, installer: SliceInstalling, stageHost: StageHosting, originHost: OriginHosting,
            awake: AwakeKeeping, localInfo: @escaping @Sendable () -> DeviceInfo, models: [SupportedModel] = SupportedModels.all,
            visionTowerBytes: @escaping @Sendable (String) -> UInt64 = { _ in 0 }, log: @escaping @Sendable (String) -> Void = { _ in },
            startServer: (@Sendable (OrchardGenerator, Tokenizing, String, UInt16) async throws -> (port: UInt16, stop: @Sendable () -> Void))? = nil
        ) {
            self.transport = transport
            self.installer = installer
            self.stageHost = stageHost
            self.originHost = originHost
            self.awake = awake
            self.localInfo = localInfo
            self.models = models
            self.visionTowerBytes = visionTowerBytes
            self.log = log
            self.startServer = startServer ?? LiveOrchardController.startAPIServer
        }
    }

    struct Peer {
        var sighting: PeerSighting?
        var description: DeviceDescription?
        var report: StateReport?
        var lastHeard: Date?
        var knocking = false
    }

    public let configuration: OrchardConfiguration
    let deps: Dependencies
    private let stateFile: StateFile
    private(set) var persisted: PersistedState
    private var peers: [DeviceID: Peer] = [:]
    private var preparing: String?
    private var refusedSince: [DeviceID: Date] = [:]
    /// How long a member must keep refusing this device before it is forgotten.
    static let refusalConfirmation: TimeInterval = 1.0
    private var advertisingPeerToPeer = true
    private var localInfo: DeviceInfo

    // Local work.
    private var download: DownloadStatus?
    private var downloadTask: Task<Void, Never>?
    private var stage: StageStatus = .none
    private var stageStarted = Date()
    private var stageTask: Task<Void, Never>?

    // Coordinator side.
    private var session: ServingSession?
    private var sessionConnected = false
    /// The hops (by their far end) that went over a cable when the pipeline was last opened.
    private var cabledWhenConnected: Set<DeviceID> = []
    private var sessionSpec: StageSpec?
    private var server: (port: UInt16, stop: @Sendable () -> Void)?
    private var reconciling = false
    private var lastSent: [String: Date] = [:]
    private var placementFailure: PlacementFailure?
    /// DEV: layers per device, in pipeline order, used instead of the planner's placement.
    private var devSplit: [(device: DeviceID, layers: Int)] = []
    /// DEV: this device's address as its cabled peers dial it; set, a hop between two peers that
    /// have no cable to each other goes through a `StageRelay` here.
    private var devRelayHost: String?
    /// DEV: the device that holds the vision tower and encodes the images, instead of the origin.
    private var devVisionHost: DeviceID?
    private var relays: [DeviceID: StageRelay] = [:]
    private var lastGeneration: GenerationStats?
    private var networkTimes: [Double] = []
    private var localMillisecondsPerToken: Double?
    /// A development bench has the pipeline.
    private var benchRunning = false
    /// The API's generator, which knows how many requests hold a conversation now.
    private var apiGenerator: OrchardGenerator?
    /// Something is running through the pipeline: API requests, or a bench.
    private var generating: Bool { benchRunning || (apiGenerator?.running ?? 0) > 0 }
    private var loops: [Task<Void, Never>] = []
    private var started = false
    private var browsing = false
    /// Device names, readable from any thread (the API reports per-device timings by name).
    private let names = NameCache()

    public var me: DeviceID { configuration.deviceID }
    /// The orchard's current plan as this device knows it (diagnostics, development tools).
    public var currentPlan: OrchardPlan? { persisted.plan }

    public init(configuration: OrchardConfiguration, dependencies: Dependencies) {
        self.configuration = configuration
        self.deps = dependencies
        self.stateFile = StateFile(url: configuration.stateFileURL)
        self.persisted = stateFile.load()
        self.localInfo = dependencies.localInfo()
        if let forced = configuration.initialLentBytes {
            persisted.lentMemoryBytes = min(forced, localInfo.maxLendableMemoryBytes)
        } else if persisted.lentMemoryBytes == nil {
            let platform: LendableMemoryPolicy.Platform = localInfo.kind == .iPad ? .iPadOS : .macOS
            persisted.lentMemoryBytes = min(
                localInfo.maxLendableMemoryBytes,
                LendableMemoryPolicy.recommendedBytes(physicalMemoryBytes: localInfo.physicalMemoryBytes, platform: platform))
        }
        // After a restart nothing is loaded: a running plan of ours resumes through reconcile.
        if var plan = persisted.plan, plan.coordinator == configuration.deviceID, plan.isRunning {
            plan.phase = .loading
            persisted.plan = plan
        }
        snapshot = OrchardSnapshot(thisDevice: configuration.deviceID, devices: [])
        rebuild()
    }

    // MARK: - Lifecycle

    /// Starts the control listener, browsing and the periodic loop.
    public func start() async throws {
        guard !started else { return }
        started = true
        let sighting = PeerSighting(id: me, name: configuration.deviceName, kind: configuration.deviceKind)
        deps.transport.onSightings = { [weak self] list in
            Task { @MainActor in self?.sightingsChanged(list) }
        }
        try await deps.transport.start(advertising: sighting) { [weak self] envelope in
            guard let self else { return .refused(code: .failed, message: "shutting down") }
            if case .measure(let list) = envelope.message {
                return await self.measure(list, for: envelope.sender)
            }
            return await self.handle(envelope)
        }
        updateAuthorizers()
        updateBrowsing()
        deps.log("device \(me) \"\(configuration.deviceName)\": \(persisted.members.count) member(s)")
        loops.append(Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.tick()
                try? await Task.sleep(nanoseconds: UInt64(self.configuration.reportInterval * 1e9))
            }
        })
    }

    /// Stops everything this instance runs (the plan stays as it is on the other devices).
    public func shutdown() async {
        for loop in loops { loop.cancel() }
        loops.removeAll()
        await tearDownServing()
        await deps.stageHost.unload()
        downloadTask?.cancel()
        deps.transport.stop()
        deps.awake.stop()
    }

    /// One tick: reports to members, pending answers, descriptions, coordination.
    public func tick() async {
        localInfo = deps.localInfo()
        if let ms = deps.stageHost.millisecondsPerToken { localMillisecondsPerToken = ms }
        await sendReports()
        await resendPendingAnswers()
        await describeSightings()
        rebuild()
        await reconcile()
        rebuild()
    }

    // MARK: - OrchardController

    public func knock(_ device: DeviceID) {
        guard persisted.members[device] == nil else { return }
        persisted.knocksSent[device] = Date()
        save()
        let description = myDescription()
        Task {
            do {
                let answer = try await deps.transport.request(.knock(description), to: device, timeout: 5)
                if case .refused(_, let message) = answer { deps.log("knock at \(device) refused: \(message)") }
                heard(device)
            } catch {
                deps.log("knock at \(device) failed: \(error)")
            }
            rebuild()
        }
        rebuild()
    }

    public func accept(_ device: DeviceID) {
        guard var peer = peers[device], peer.knocking, let description = peer.description else { return }
        guard description.info.chip.canLendCompute else { decline(device); return }
        peer.knocking = false
        peers[device] = peer
        persisted.members[device] = PersistedState.Member(description: description, since: Date(), answerPending: true)
        persisted.knocksSent[device] = nil
        save()
        deps.log("accepted \(device)")
        rebuild()
        Task {
            await sendAnswer(to: device, accepted: true)
            await introduce(device)
        }
    }

    /// The orchard is one group: the device accepted here meets the other members, and they
    /// meet it. The owner's Accept on one device is the consent for the orchard.
    func introduce(_ newcomer: DeviceID) async {
        guard let description = persisted.members[newcomer]?.description else { return }
        let others = persisted.members.filter { $0.key != newcomer }
        for (id, member) in others {
            _ = try? await deps.transport.request(.introduce(description), to: id, timeout: 5)
            _ = try? await deps.transport.request(.introduce(member.description), to: newcomer, timeout: 5)
        }
    }

    public func decline(_ device: DeviceID) {
        peers[device]?.knocking = false
        rebuild()
        let description = myDescription()
        Task { _ = try? await deps.transport.request(.knockAnswer(accepted: false, description), to: device, timeout: 3) }
    }

    public func remove(_ device: DeviceID) {
        guard device != me, persisted.members[device] != nil else { return }
        if let plan = persisted.plan, plan.isRunning, plan.hosts.contains(device) { stop() }
        persisted.members[device] = nil
        save()
        peers[device]?.report = nil
        updateAuthorizers()
        rebuild()
        let others = Array(persisted.members.keys)
        Task {
            _ = try? await deps.transport.request(.remove, to: device, timeout: 3)
            for other in others { _ = try? await deps.transport.request(.forget(device), to: other, timeout: 3) }
        }
    }

    public func setLentMemory(_ bytes: UInt64) {
        persisted.lentMemoryBytes = min(bytes, localInfo.maxLendableMemoryBytes)
        save()
        rebuild()
        Task { await sendReports() }
    }

    public func install(model repo: String) {
        Task { await coordinate(repo, goal: .installed) }
    }

    public func start(model repo: String) {
        Task { await coordinate(repo, goal: .serving) }
    }

    public func stop() {
        Task { await stopModel() }
    }

    public func delete(model repo: String) {
        Task { await deleteModel(repo) }
    }

    /// DEVELOPMENT: moves the output head to this device's stage, or back to the last stage.
    /// DEV: `id:layers,id:layers,…` in pipeline order (this device first), or nothing to go back
    /// to the planner. Takes effect at the next start.
    public func devSplit(_ text: String?) {
        devSplit = (text ?? "").split(separator: ",").compactMap { part in
            let pieces = part.split(separator: ":")
            guard pieces.count == 2, let count = Int(pieces[1]), count > 0 else { return nil }
            return (DeviceID(String(pieces[0])), count)
        }
        deps.log("DEV: split " + (devSplit.isEmpty ? "left to the planner" : devSplit.map { "\($0.device) \($0.layers)" }.joined(separator: ", ")))
    }

    /// DEV: relay hops between two peers through this device, dialed at `host`; nothing: no relay.
    public func devRelayHost(_ host: String?) {
        devRelayHost = host
        for relay in relays.values { relay.stop() }
        relays = [:]
        deps.log("DEV: relay " + (host.map { "through this device at \($0)" } ?? "off"))
    }

    /// DEV: `<device-id>`: that device of the ring holds the vision tower and encodes the images
    /// (its model directory must hold the tower); `here`: this device must; `off` or nothing: the
    /// origin encodes when its directory holds the tower, as without the intent. Takes effect at
    /// the next start.
    public func devVision(_ text: String?) {
        switch text ?? "off" {
        case "off", "": devVisionHost = nil
        case "here": devVisionHost = me
        case let id: devVisionHost = DeviceID(id)
        }
        deps.log("DEV: vision tower " + (devVisionHost.map { $0 == me ? "on this device" : "on \($0)" } ?? "left to the origin's directory"))
    }

    public func devHeadAtOrigin(_ on: Bool, balanced: Bool = false) {
        guard let bench = session as? InterleaveBenching, !generating else { return deps.log("DEV: head needs the model loaded and idle") }
        bench.headAtOrigin = on
        bench.balanceHead = balanced
        deps.log("DEV: output head " + (balanced ? "shared between the two devices (bench only)" : on ? "on this device" : "on the last stage"))
    }

    /// DEVELOPMENT: runs the alternating-answers bench on the open pipeline (see `InterleaveBenching`).
    public func devInterleave(slots: Int, seconds: Double, answerTokens: Int, windowSeconds: Double = 30) {
        guard let bench = session as? InterleaveBenching, sessionConnected, !generating else {
            return deps.log("DEV: pair needs the pipeline open and idle")
        }
        benchRunning = true
        let log = deps.log
        Task {
            do {
                try await bench.interleaveBench(slots: slots, seconds: seconds, answerTokens: answerTokens, windowSeconds: windowSeconds)
            } catch {
                log("DEV: pair failed: \(error)")
            }
            self.benchRunning = false
        }
    }

    // MARK: - Coordination

    var memberIDs: Set<DeviceID> { Set(persisted.members.keys) }

    func updateAuthorizers() {
        deps.stageHost.updateMembers(memberIDs)
        deps.originHost.updateMembers(memberIDs)
    }

    func isReachable(_ device: DeviceID) -> Bool {
        if device == me { return true }
        guard let heard = peers[device]?.lastHeard else { return false }
        return Date().timeIntervalSince(heard) < configuration.silenceLimit
    }

    func supportedModel(_ repo: String) -> SupportedModel? {
        deps.models.first { $0.repo == repo }
    }

    /// The model as the pipeline runs it (development: its first layers only).
    func pipelineDescriptor(_ model: SupportedModel) -> PommierCore.ModelDescriptor {
        OrchardPlanner.pipelineModel(
            model.descriptor, layerLimit: configuration.developmentLayerLimit,
            diskTableOnDisk: configuration.localModelDirectory != nil)
    }

    var finalStageShortcut: Bool {
        guard let limit = configuration.developmentLayerLimit else { return false }
        return limit < (deps.models.first?.descriptor.layerCount ?? limit + 1)
    }

    /// The coordinating device: measures paths, places, publishes the plan, then reconciles.
    func coordinate(_ repo: String, goal: OrchardPlan.Goal) async {
        guard let model = supportedModel(repo) else { return }
        if let plan = persisted.plan, plan.coordinator != me, plan.isRunning, goal == .serving {
            deps.log("the model is already running from \(plan.coordinator)")
        }
        // Measuring the paths takes several seconds: the owner sees the model as installing
        // from the moment the button is pressed.
        if goal == .installed, persisted.plan?.model != repo {
            preparing = repo
            rebuild()
        }
        defer {
            if preparing != nil {
                preparing = nil
                rebuild()
            }
        }
        shareAddresses()
        // Paths to every reachable member, and between them.
        let candidates = persisted.members.keys.filter { isReachable($0) }
        var measured: [DevicePair: Double] = [:]
        for peer in candidates {
            if let path = await deps.transport.measurePath(to: peer, samples: 10) {
                measured[DevicePair(me, peer)] = OrchardPlanner.generationRoundTrip(path)
            }
        }
        for peer in candidates where candidates.count > 1 {
            let others = candidates.filter { $0 != peer }
            if case .measurements(let found)? = try? await deps.transport.request(.measure(peers: others), to: peer, timeout: 30) {
                for (other, path) in found { measured[DevicePair(peer, other)] = OrchardPlanner.generationRoundTrip(path) }
            }
        }
        rebuild()
        let descriptor = pipelineDescriptor(model)
        // With the vision tower on another device, the origin keeps nothing free for images.
        let visionElsewhere = devVisionHost != nil && devVisionHost != me
        let reserve = visionElsewhere ? 0 : OrchardPlanner.originReserve(visionTowerBytes: deps.visionTowerBytes(repo))
        var planned = OrchardPlanner.place(
            model: descriptor, devices: snapshot.devices, coordinator: me, measured: measured, originReserveBytes: reserve)
        if !devSplit.isEmpty {
            guard devSplit.first?.device == me, devSplit.reduce(0, { $0 + $1.layers }) == descriptor.layerCount else {
                deps.log("DEV: split ignored: it must start with this device and cover \(descriptor.layerCount) layers")
                return
            }
            var slices: [Placement.Slice] = []
            var first = 0
            for part in devSplit {
                slices.append(Placement.Slice(
                    device: part.device, layers: first..<(first + part.layers),
                    memoryBytes: UInt64(part.layers) * descriptor.memoryBytesPerLayer, diskBytes: 0))
                first += part.layers
            }
            planned = .success(Placement(model: descriptor.repo, slices: slices))
        }
        switch planned {
        case .failure(let failure):
            placementFailure = failure
            deps.log("no placement for \(repo): \(failure)")
            rebuild()
        case .success(let placement):
            placementFailure = nil
            var paths: [DeviceID: LinkPath] = [:]
            for host in placement.slices.map(\.device) where host != me {
                if let path = deps.transport.path(to: host) { paths[host] = path }
            }
            // Peer-to-peer on the pipeline only if a chosen hop needs the direct link.
            let hosts = placement.slices.map(\.device)
            var direct = false
            for (a, b) in zip(hosts, hosts.dropFirst()) {
                let pathKind = a == me ? paths[b]?.kind : (b == me ? paths[a]?.kind : nil)
                if pathKind == .directWireless { direct = true }
                if a != me && b != me && peers[a]?.report?.paths[b]?.kind == .directWireless { direct = true }
            }
            if let last = hosts.last, last != me, paths[last]?.kind == .directWireless { direct = true }
            let previous = persisted.plan
            let identity = localIdentity(repo) ?? previous?.identity ?? repo
            var plan = OrchardPlan(
                model: repo, coordinator: me, placement: placement, goal: goal,
                phase: goal == .serving ? .loading : .installing, pipelineLayerCount: descriptor.layerCount,
                modelLayerCount: model.descriptor.layerCount, finalStageShortcut: finalStageShortcut, identity: identity,
                peerToPeer: direct, paths: paths, revision: (previous?.revision ?? 0) + 1)
            if let devVisionHost {
                if hosts.contains(devVisionHost) {
                    plan.visionHost = devVisionHost
                } else {
                    deps.log("DEV: vision ignored: \(devVisionHost) hosts no layers in this placement")
                }
            }
            deps.log("plan \(goal.rawValue): " + placement.slices.map { "\($0.device) \($0.layers)" }.joined(separator: ", ")
                + (direct ? " (peer-to-peer links)" : "") + (plan.visionHost.map { ", vision tower on \($0)" } ?? ""))
            // A previous session of ours with another route ends here.
            if let sessionSpec, plan.slice(of: me).map(plan.stageSpec(for:)) != sessionSpec { await tearDownServing() }
            lastSent.removeAll()
            publish(plan)
            await reconcile()
        }
    }

    func localIdentity(_ repo: String) -> String? {
        deps.installer.installed().first { $0.repo == repo }?.identity
    }

    func publish(_ plan: OrchardPlan) {
        var plan = plan
        plan.updatedAt = Date()
        persisted.plan = plan
        save()
        rebuild()
        updateBrowsing()
        let members = Array(persisted.members.keys)
        Task {
            await withTaskGroup(of: Void.self) { group in
                for member in members {
                    group.addTask { [deps] in _ = try? await deps.transport.request(.plan(plan), to: member, timeout: 5) }
                }
            }
        }
    }

    /// Changes the phase of our plan, publishing only on a real change.
    func setPhase(_ phase: OrchardPlan.Phase) {
        guard var plan = persisted.plan, plan.coordinator == me, plan.phase != phase else { return }
        deps.log("phase: \(phase)")
        plan.phase = phase
        plan.revision += 1
        publish(plan)
    }

    /// Sends `message` to `device` at most once every `interval` seconds per key.
    func sendThrottled(_ key: String, _ message: ControlMessage, to device: DeviceID, every interval: TimeInterval = 15) {
        if let last = lastSent[key], Date().timeIntervalSince(last) < interval { return }
        lastSent[key] = Date()
        if device == me {
            if case .command(let command) = message { perform(command) }
            return
        }
        Task {
            do {
                _ = try await deps.transport.request(message, to: device, timeout: 5)
                heard(device)
            } catch {
                deps.log("sending to \(device) failed: \(error)")
                lastSent[key] = nil
            }
        }
    }

    func report(of device: DeviceID) -> StateReport? {
        device == me ? myReport() : peers[device]?.report
    }

    func name(of device: DeviceID) -> String {
        if device == me { return configuration.deviceName }
        return peers[device]?.report?.description.info.name ?? persisted.members[device]?.description.info.name
            ?? peers[device]?.sighting?.name ?? device.rawValue
    }

    /// Brings the orchard closer to the plan. Coordinator only; one pass at a time.
    public func reconcile() async {
        guard let plan = persisted.plan, plan.coordinator == me, plan.goal != .removed else { return }
        if case .failed = plan.phase { return }
        if plan.phase == .installed && plan.goal == .installed { return }
        guard !reconciling else { return }
        reconciling = true
        defer { reconciling = false }

        // 1. Every host reachable.
        if let missing = plan.hosts.first(where: { !isReachable($0) }) {
            if plan.goal == .serving {
                disconnectSession()
                setPhase(.paused(reason: "\(name(of: missing)) is out of reach. The model resumes when it is back."))
            }
            return
        }
        // 2. Every slice on disk.
        var installing = false
        for slice in plan.placement.slices {
            let installed = report(of: slice.device)?.description.installs.first { $0.repo == plan.model }
            if installed?.covers(slice.layers) == true { continue }
            installing = true
            let sliceReport = report(of: slice.device)
            let assignKey = "assign-\(slice.device)-\(slice.layers)"
            if let download = sliceReport?.download, download.repo == plan.model, download.layers == slice.layers {
                if let failure = download.failure, lastSent[assignKey] != nil {
                    // A report older than our last assignment still shows the old failure.
                    if let asked = lastSent[assignKey], let sent = sliceReport?.sentAt, sent <= asked { continue }
                    setPhase(.failed(message: "\(name(of: slice.device)) could not download its part: \(failure)"))
                    return
                }
                // A fresh plan (Install or Start pressed again) retries a failed download.
                if download.failure == nil { continue }
            }
            sendThrottled(
                assignKey,
                .command(.assign(SliceAssignment(repo: plan.model, layers: slice.layers, modelLayerCount: plan.modelLayerCount))),
                to: slice.device, every: 20)
        }
        if installing {
            if plan.goal == .serving, case .paused = plan.phase {} else { setPhase(.installing) }
            return
        }
        // A plan made before anything was on disk names the model by its repository: once the
        // slices are there, the identity read from their configuration replaces it.
        if let identity = localIdentity(plan.model), identity != plan.identity, var updated = persisted.plan {
            updated.identity = identity
            updated.revision += 1
            deps.log("model identity: \(identity)")
            lastSent = lastSent.filter { !$0.key.hasPrefix("load-") }
            publish(updated)
            return
        }
        if plan.goal == .installed {
            setPhase(.installed)
            return
        }
        // 3. Every other host loaded with the right stage.
        var loading = false
        for slice in plan.placement.slices where slice.device != me {
            let spec = plan.stageSpec(for: slice)
            switch peers[slice.device]?.report?.stage {
            case .loaded(let loaded, _)? where loaded == spec:
                continue
            case .failed(let failed, let message)? where failed == spec && lastSent["load-\(slice.device)-\(spec.layers)"] != nil:
                // A report older than our last load command still shows the old failure.
                if let asked = lastSent["load-\(slice.device)-\(spec.layers)"], let sent = peers[slice.device]?.report?.sentAt, sent <= asked {
                    loading = true
                    continue
                }
                disconnectSession()
                setPhase(.failed(message: "\(name(of: slice.device)) could not load its layers: \(message)"))
                return
            case .loading(let pending)? where pending == spec:
                loading = true
            default:
                loading = true
                sendThrottled("load-\(slice.device)-\(spec.layers)", .command(.load(spec)), to: slice.device, every: 20)
            }
        }
        if loading {
            if sessionConnected {
                disconnectSession()
                setPhase(.paused(reason: "A device is reloading its layers. The model resumes when it is ready."))
            } else if case .paused = plan.phase {
            } else {
                setPhase(.loading)
            }
            return
        }
        // 4. The origin: our own first slice and the pipeline.
        guard let mine = plan.slice(of: me) else {
            setPhase(.failed(message: "this device must host the first slice"))
            return
        }
        let spec = plan.stageSpec(for: mine)
        var route: [RouteHop] = []
        var previous = me
        for slice in plan.placement.slices where slice.device != me {
            route.append(RouteHop(device: slice.device, layers: slice.layers, address: stageAddress(of: slice.device, dialedFrom: previous)))
            previous = slice.device
        }
        deps.log("route: " + route.map { "\($0.device) at \($0.address)" }.joined(separator: ", "))
        let hops = pipelineHops(route: route)
        publishHops(hops)
        // A cable found after the pipeline was opened (the app was started before the link came
        // up): the open connections stay on Wi-Fi until they are dialed again. Reopen while idle.
        let cabled = Self.cabled(hops)
        if sessionConnected, !generating, cabled.isStrictSuperset(of: cabledWhenConnected) {
            deps.log("pipeline reopened: a cable now carries " + cabled.subtracting(cabledWhenConnected).map(\.rawValue).sorted().joined(separator: ", "))
            disconnectSession()
        }
        if session == nil {
            guard let directory = deps.installer.directory(repo: plan.model, covering: mine.layers) else {
                setPhase(.failed(message: "the first slice is not on this device's disk"))
                return
            }
            stage = .loading(spec)
            stageStarted = Date()
            rebuild()
            do {
                let opened = try await deps.originHost.open(spec: spec, directory: directory, me: me)
                session = opened
                sessionSpec = spec
                sessionConnected = false
                stage = .loaded(spec, memoryBytes: opened.localMemoryBytes)
                deps.awake.start()
                deps.log("loaded layers \(spec.layers) here (origin)")
                rebuild()
            } catch {
                stage = .failed(spec, message: "\(error)")
                setPhase(.failed(message: "this device could not load its layers: \(error)"))
                rebuild()
                return
            }
        }
        if !sessionConnected, let session {
            do {
                try await session.connect(route: route)
                sessionConnected = true
                cabledWhenConnected = cabled
                deps.log("pipeline open: " + ([me] + route.map(\.device)).map(\.rawValue).joined(separator: " → "))
                await probeLinks()
            } catch {
                session.disconnect()
                setPhase(.paused(reason: "The pipeline could not be opened: \(error)"))
                return
            }
        }
        // 5. The API server.
        if server == nil, let session {
            let generator = makeGenerator()
            apiGenerator = generator
            do {
                server = try await deps.startServer(generator, session.tokenizer, plan.model, configuration.apiPort)
                deps.log("API on http://127.0.0.1:\(server!.port)/v1")
            } catch {
                setPhase(.failed(message: "the local API could not start: \(error)"))
                return
            }
        }
        if !generating { setPhase(.serving) }
    }

    /// Where a host's pipeline stage listens: its Bonjour service, or a fixed address (DEV).
    ///
    /// A device joined to the one that dials it by a cable keeps its Bonjour name: the dialer
    /// pins the cabled interface (`WiredRoutes`). Any other device is dialed at the address it
    /// reported, on the usual stage port: a Bonjour record of a previous launch can stay in
    /// a peer's cache over Wi-Fi and point at a host name and a port that are gone.
    func stageAddress(of device: DeviceID, dialedFrom dialer: DeviceID) -> StageAddress {
        if let fixed = configuration.staticPeers.first(where: { $0.id == device }) {
            return .hostPort(host: fixed.host, port: fixed.stagePort)
        }
        let kind = dialer == me ? deps.transport.path(to: device)?.kind : peers[dialer]?.report?.paths[device]?.kind
        if dialer != me, kind != .wired, let host = devRelayHost, deps.transport.path(to: device)?.kind == .wired {
            // A relay that stopped carrying links (its listener failed, its target did not answer)
            // or whose target is dialed elsewhere now is not handed out again: another is made.
            let target = stageAddress(of: device, dialedFrom: me)
            if let relay = relays[device], relay.target != target || relay.needsRebuild {
                deps.log("DEV: relay to \(device) on port \(relay.port) replaced: "
                    + (relay.target != target ? "its target is now \(target)" : relay.condition))
                relay.stop()
                relays[device] = nil
            }
            if relays[device] == nil, let relay = try? StageRelay(to: target, log: deps.log), relay.start() != nil {
                relays[device] = relay
                deps.log("DEV: relay to \(device) on port \(relay.port)")
            }
            if let relay = relays[device] { return .hostPort(host: host, port: relay.port) }
        }
        if kind != .wired, kind != .directWireless, configuration.stagePort == 0,
            let host = description(of: device)?.addresses?.first
        {
            return .hostPort(host: host, port: PreferredPort.stage)
        }
        return .service(named: device.rawValue)
    }

    func disconnectSession() {
        guard sessionConnected else { return }
        session?.disconnect()
        sessionConnected = false
    }

    func probeLinks() async {
        guard let session, let measured = try? await session.probeLinks() else { return }
        for link in measured {
            deps.log(String(format: "link %@ → %@: %.2f ms (median of %d)", link.from.rawValue, link.to.rawValue, link.stats.medianMilliseconds, link.stats.samples))
        }
        guard var hops = persisted.plan?.hops, !hops.isEmpty else { return }
        // The origin measures both its first hop and the return channel: with two stages they
        // join the same pair of devices, the first measurement being the way out.
        for index in hops.indices {
            let hop = hops[index]
            let matches = measured.filter {
                ($0.from == hop.from && $0.to == hop.to) || (hop.to == me && $0.from == me && $0.to == hop.from)
            }
            if let found = index == hops.count - 1 ? matches.last : matches.first {
                hops[index].latencyMilliseconds = found.stats.medianMilliseconds
            }
        }
        publishHops(hops)
    }

    /// The far ends of the hops that travel over cables only.
    static func cabled(_ hops: [PipelineHop]) -> Set<DeviceID> {
        Set(hops.compactMap { hop in
            switch hop.route {
            case .direct(let kind): return kind == .wired ? hop.to : nil
            case .relayed(_, let inbound, let outbound): return inbound == .wired && outbound == .wired ? hop.to : nil
            }
        })
    }

    /// The ring as `route` carries it: each hop direct or through the relay of this device,
    /// then the return from the last stage to this one. Round trips are not known here.
    func pipelineHops(route: [RouteHop]) -> [PipelineHop] {
        func kind(from a: DeviceID, to b: DeviceID) -> LinkKind? {
            if a == me { return deps.transport.path(to: b)?.kind ?? persisted.plan?.paths[b]?.kind }
            if b == me { return deps.transport.path(to: a)?.kind ?? peers[a]?.report?.paths[me]?.kind }
            return peers[a]?.report?.paths[b]?.kind ?? peers[b]?.report?.paths[a]?.kind
        }
        var hops: [PipelineHop] = []
        var previous = me
        for hop in route {
            var relayed = false
            if previous != me, let relay = relays[hop.device], case .hostPort(_, let port) = hop.address, port == relay.port {
                relayed = true
            }
            hops.append(PipelineHop(
                from: previous, to: hop.device,
                route: relayed
                    ? .relayed(via: me, inbound: kind(from: previous, to: me), outbound: kind(from: me, to: hop.device))
                    : .direct(kind(from: previous, to: hop.device))))
            previous = hop.device
        }
        if previous != me { hops.append(PipelineHop(from: previous, to: me, route: .direct(kind(from: previous, to: me)))) }
        return hops
    }

    /// Puts `hops` on our plan and sends it, only on a real change. Round trips already
    /// measured stay on the hops whose route did not change.
    func publishHops(_ hops: [PipelineHop]) {
        guard var plan = persisted.plan, plan.coordinator == me else { return }
        var hops = hops
        for index in hops.indices where hops[index].latencyMilliseconds == nil {
            hops[index].latencyMilliseconds = plan.hops?.first {
                $0.from == hops[index].from && $0.to == hops[index].to && $0.route == hops[index].route
            }?.latencyMilliseconds
        }
        guard plan.hops != hops else { return }
        plan.hops = hops
        plan.revision += 1
        publish(plan)
    }

    func makeGenerator() -> OrchardGenerator {
        OrchardGenerator(
            session: { [weak self] in
                await MainActor.run { () -> Result<ServingSession, OrchardUnavailable> in
                    guard let self else { return .failure(OrchardUnavailable("stopped")) }
                    guard let plan = self.persisted.plan, plan.coordinator == self.me, plan.goal == .serving else {
                        return .failure(OrchardUnavailable("the model is not running"))
                    }
                    if case .paused(let reason) = plan.phase { return .failure(OrchardUnavailable(reason)) }
                    guard let session = self.session, self.sessionConnected else {
                        return .failure(OrchardUnavailable("the pipeline is not connected"))
                    }
                    return .success(session)
                }
            },
            capacity: { [weak self] in
                await MainActor.run { self?.session?.concurrentConversations ?? 1 }
            },
            deviceName: { [names] device in names.name(device) },
            finished: { [weak self] result in
                Task { @MainActor in self?.generationFinished(result) }
            })
    }

    func generationFinished(_ result: Result<GenerationOutcome, Error>) {
        switch result {
        case .success(let outcome):
            networkTimes.append(contentsOf: outcome.networkMilliseconds)
            if networkTimes.count > 4000 { networkTimes.removeFirst(networkTimes.count - 4000) }
            let network = RoundTrips(networkTimes)
            lastGeneration = GenerationStats(
                tokensPerSecond: outcome.tokensPerSecond,
                promptTokensPerSecond: outcome.promptSeconds > 0 ? Double(outcome.promptTokens) / outcome.promptSeconds : nil,
                tokensGenerated: (lastGeneration?.tokensGenerated ?? 0) + outcome.generatedTokens,
                networkMedianMilliseconds: networkTimes.isEmpty ? nil : network.median,
                networkP95Milliseconds: network.p95, networkSampleCount: networkTimes.count)
            if let mine = outcome.millisecondsPerToken[me] { localMillisecondsPerToken = mine }
            deps.log(String(
                format: "generation: %d prompt tokens (%d kept) in %.2f s, %d tokens at %.1f tokens/s", outcome.promptTokens,
                outcome.cachedPromptTokens, outcome.promptSeconds, outcome.generatedTokens, outcome.tokensPerSecond)
                + (outcome.draftsSent > 0
                    ? " in \(outcome.decodeSteps) passes; MTP drafts: \(outcome.draftsHeld) of \(outcome.draftsSent) held" : ""))
        case .failure(let error):
            deps.log("generation failed: \(error)")
            if !(error is OrchardUnavailable), let plan = persisted.plan, plan.coordinator == me, plan.isRunning {
                disconnectSession()
                setPhase(.paused(reason: "A device stopped answering. The model resumes when the pipeline is whole again."))
            }
        }
        rebuild()
        Task { await reconcile() }
    }

    func tearDownServing() async {
        server?.stop()
        server = nil
        if let session {
            self.session = nil
            stage = .none
            await session.shutdown()
        }
        sessionConnected = false
        sessionSpec = nil
    }

    func stopModel() async {
        guard var plan = persisted.plan else { return }
        let hosts = plan.hosts
        if plan.goal == .serving {
            plan.goal = .installed
            plan.phase = .installed
            // Whoever stops becomes the plan's author: the device that was serving tears down
            // when it adopts this newer plan.
            plan.coordinator = me
            plan.revision += 1
            publish(plan)
        }
        await tearDownServing()
        stage = .none
        await deps.stageHost.unload()
        deps.awake.stop()
        await withTaskGroup(of: Void.self) { group in
            for host in hosts where host != me {
                group.addTask { [deps] in _ = try? await deps.transport.request(.command(.unload), to: host, timeout: 5) }
            }
        }
        rebuild()
        updateBrowsing()
    }

    func deleteModel(_ repo: String) async {
        await stopModel()
        downloadTask?.cancel()
        downloadTask = nil
        download = nil
        do { try deps.installer.delete(repo: repo) } catch { deps.log("delete failed: \(error)") }
        if var plan = persisted.plan, plan.model == repo {
            plan.goal = .removed
            plan.phase = .installed
            plan.coordinator = me
            plan.revision += 1
            publish(plan)
        }
        let members = Array(persisted.members.keys)
        await withTaskGroup(of: Void.self) { group in
            for member in members {
                group.addTask { [deps] in _ = try? await deps.transport.request(.command(.delete(repo: repo)), to: member, timeout: 5) }
            }
        }
        rebuild()
    }

    // MARK: - Local work (commands)

    func perform(_ command: OrchardCommand) {
        switch command {
        case .assign(let assignment): startDownload(assignment)
        case .load(let spec): startLoad(spec)
        case .unload:
            stageTask?.cancel()
            stage = .none
            Task {
                await deps.stageHost.unload()
                if session == nil { deps.awake.stop() }
                rebuild()
                updateBrowsing()
                await sendReports()
            }
        case .delete(let repo):
            downloadTask?.cancel()
            downloadTask = nil
            download = nil
            try? deps.installer.delete(repo: repo)
        }
        rebuild()
    }

    func startDownload(_ assignment: SliceAssignment) {
        if let download, download.repo == assignment.repo, download.layers == assignment.layers, download.failure == nil { return }
        downloadTask?.cancel()
        download = DownloadStatus(repo: assignment.repo, layers: assignment.layers, fraction: 0)
        deps.log("download: \(assignment.repo) layers \(assignment.layers)")
        let installer = deps.installer
        downloadTask = Task { [weak self] in
            do {
                try await installer.install(assignment) { fraction in
                    Task { @MainActor in
                        guard let self, self.download?.layers == assignment.layers else { return }
                        self.download?.fraction = fraction
                        self.rebuild()
                    }
                }
                await MainActor.run {
                    guard let self else { return }
                    self.download = nil
                    self.deps.log("download done: layers \(assignment.layers)")
                }
            } catch is CancellationError {
                return
            } catch {
                await MainActor.run {
                    guard let self else { return }
                    self.download?.failure = "\(error.localizedDescription)"
                    self.deps.log("download failed: \(error)")
                }
            }
            await self?.afterLocalChange()
        }
        rebuild()
    }

    func startLoad(_ spec: StageSpec) {
        switch stage {
        case .loaded(let current, _) where current == spec: return
        case .loading(let current) where current == spec: return
        default: break
        }
        stageTask?.cancel()
        guard let directory = deps.installer.directory(repo: spec.repo, covering: spec.layers) else {
            stage = .failed(spec, message: "layers \(spec.layers) are not on this device's disk")
            Task { await sendReports() }
            return
        }
        if let identity = deps.installer.installed().first(where: { $0.repo == spec.repo })?.identity, identity != spec.identity {
            stage = .failed(spec, message: "the model on this device (\(identity)) is not the orchard's (\(spec.identity))")
            Task { await sendReports() }
            return
        }
        stage = .loading(spec)
        stageStarted = Date()
        deps.log("loading layers \(spec.layers)" + (spec.finalStage ? " (answering tokens: development orchard)" : ""))
        let host = deps.stageHost
        let members = memberIDs
        stageTask = Task { [weak self] in
            await host.unload()
            do {
                let loaded = try await host.load(spec, directory: directory, members: members)
                await MainActor.run {
                    guard let self, self.stage == .loading(spec) else { return }
                    self.stage = .loaded(spec, memoryBytes: loaded.memoryBytes)
                    self.deps.awake.start()
                    self.deps.log("loaded layers \(spec.layers)")
                }
            } catch {
                await MainActor.run {
                    guard let self else { return }
                    self.stage = .failed(spec, message: "\(error)")
                    self.deps.log("load failed: \(error)")
                }
            }
            await self?.afterLocalChange()
        }
        rebuild()
        updateBrowsing()
        Task { await sendReports() }
    }

    func afterLocalChange() async {
        rebuild()
        updateBrowsing()
        await sendReports()
        await reconcile()
        rebuild()
    }

    // MARK: - Incoming messages

    func handle(_ envelope: ControlEnvelope) async -> ControlMessage {
        let sender = envelope.sender
        let isMember = persisted.members[sender] != nil
        if !isMember && !envelope.message.allowedFromStrangers {
            if case .knockAnswer = envelope.message {} else {
                return .refused(code: .notMember, message: "\(sender) is not a member of this orchard")
            }
        }
        switch envelope.message {
        case .describe:
            return .description(myDescription())
        case .ping:
            return .pong
        case .knock(let description):
            guard description.id == sender else { return .refused(code: .badRequest, message: "the knock describes another device") }
            if isMember {
                // It forgot us (reinstalled): answer again.
                Task { await sendAnswer(to: sender, accepted: true) }
                return .ok
            }
            var peer = peers[sender] ?? Peer()
            peer.description = description
            peer.knocking = true
            peer.lastHeard = Date()
            peers[sender] = peer
            deps.log("\(sender) \"\(description.info.name)\" knocks")
            rebuild()
            return .ok
        case .knockAnswer(let accepted, let description):
            guard description.id == sender else { return .refused(code: .badRequest, message: "the answer describes another device") }
            guard persisted.knocksSent[sender] != nil || isMember else {
                return .refused(code: .notMember, message: "this device did not knock at \(sender)")
            }
            persisted.knocksSent[sender] = nil
            if accepted {
                persisted.members[sender] = PersistedState.Member(description: description, since: Date(), answerPending: false)
                peers[sender, default: Peer()].description = description
                heard(sender)
                updateAuthorizers()
                deps.log("\(sender) accepted this device")
                // The device that knocked joins the two sides: the devices that accepted it
                // may never have met each other.
                Task { await introduce(sender) }
            } else {
                deps.log("\(sender) declined")
            }
            save()
            rebuild()
            return .ok
        case .remove:
            persisted.members[sender] = nil
            save()
            peers[sender]?.report = nil
            updateAuthorizers()
            deps.log("\(sender) removed this device")
            rebuild()
            return .ok
        case .introduce(let description):
            let id = description.id
            if id != me, persisted.members[id] == nil {
                persisted.members[id] = PersistedState.Member(description: description, since: Date(), answerPending: false)
                persisted.knocksSent[id] = nil
                peers[id, default: Peer()].description = description
                peers[id]?.knocking = false
                save()
                updateAuthorizers()
                deps.log("\(id) \"\(description.info.name)\" joined the orchard (accepted on \(name(of: sender)))")
                rebuild()
            }
            return .ok
        case .forget(let id):
            if id != me, persisted.members[id] != nil {
                persisted.members[id] = nil
                peers[id]?.report = nil
                save()
                updateAuthorizers()
                deps.log("\(id) was removed from the orchard on \(name(of: sender))")
                rebuild()
            }
            return .ok
        case .report(let report):
            guard report.description.id == sender else { return .refused(code: .badRequest, message: "the report describes another device") }
            var peer = peers[sender] ?? Peer()
            peer.report = report
            peer.description = report.description
            peer.lastHeard = Date()
            peers[sender] = peer
            persisted.members[sender]?.description = report.description
            rebuild()
            return .ok
        case .plan(let plan):
            await adopt(plan)
            return .ok
        case .command(let command):
            // Any member may coordinate (the device where Install or Start was pressed).
            perform(command)
            return .ok
        case .measure, .measurements, .description, .pong, .ok, .refused:
            return .refused(code: .badRequest, message: "unexpected message")
        }
    }

    nonisolated func measure(_ list: [DeviceID], for sender: DeviceID) async -> ControlMessage {
        let allowed = await MainActor.run { self.persisted.members[sender] != nil }
        guard allowed else { return .refused(code: .notMember, message: "\(sender) is not a member of this orchard") }
        await MainActor.run { self.shareAddresses() }
        var found: [DeviceID: LinkPath] = [:]
        for peer in list where peer != configuration.deviceID {
            if let path = await deps.transport.measurePath(to: peer, samples: 10) { found[peer] = path }
        }
        return .measurements(found)
    }

    func adopt(_ plan: OrchardPlan) async {
        if let current = persisted.plan, !current.isSuperseded(by: plan) { return }
        let wasCoordinating = persisted.plan?.coordinator == me && session != nil
        persisted.plan = plan
        save()
        if wasCoordinating && (plan.coordinator != me || !plan.isRunning) {
            await tearDownServing()
            stage = .none
            deps.awake.stop()
        }
        if !plan.isRunning, stage != .none, session == nil {
            stageTask?.cancel()
            stage = .none
            await deps.stageHost.unload()
            deps.awake.stop()
        }
        if plan.goal == .removed {
            downloadTask?.cancel()
            downloadTask = nil
            download = nil
        }
        rebuild()
        updateBrowsing()
    }

    func sightingsChanged(_ list: [PeerSighting]) {
        let seen = Set(list.map(\.id))
        for sighting in list {
            peers[sighting.id, default: Peer()].sighting = sighting
        }
        for (id, peer) in peers where peer.sighting != nil && !seen.contains(id) {
            peers[id]?.sighting = nil
        }
        rebuild()
        Task { await describeSightings() }
    }

    // MARK: - Outgoing

    func heard(_ device: DeviceID) {
        peers[device, default: Peer()].lastHeard = Date()
    }

    func sendAnswer(to device: DeviceID, accepted: Bool) async {
        let description = myDescription()
        do {
            let answer = try await deps.transport.request(.knockAnswer(accepted: accepted, description), to: device, timeout: 5)
            if case .ok = answer, accepted {
                persisted.members[device]?.answerPending = false
                heard(device)
                save()
                updateAuthorizers()
            }
        } catch {
            deps.log("answer to \(device) not delivered yet: \(error)")
        }
        rebuild()
    }

    func resendPendingAnswers() async {
        for (id, member) in persisted.members where member.answerPending {
            await sendAnswer(to: id, accepted: true)
        }
    }

    func describeSightings() async {
        let unknown = peers.filter { $0.value.sighting != nil && $0.value.description == nil }.map(\.key)
        for id in unknown {
            if case .description(let description)? = try? await deps.transport.request(.describe, to: id, timeout: 4),
                description.id == id
            {
                peers[id]?.description = description
            }
        }
        if !unknown.isEmpty { rebuild() }
    }

    func sendReports() async {
        let report = myReport()
        let members = Array(persisted.members.keys)
        // Decided before sending: an answer or an introduction still on its way to a member
        // makes that member refuse this report, and it must not be forgotten for that.
        let settled = Set(persisted.members.filter { !$0.value.answerPending }.keys)
        let results = await withTaskGroup(of: (DeviceID, ControlMessage?).self) { group -> [(DeviceID, ControlMessage?)] in
            for member in members {
                group.addTask { [deps] in
                    (member, try? await deps.transport.request(.report(report), to: member, timeout: 3))
                }
            }
            var all: [(DeviceID, ControlMessage?)] = []
            for await result in group { all.append(result) }
            return all
        }
        for (member, answer) in results {
            switch answer {
            case .ok?:
                heard(member)
                refusedSince[member] = nil
            case .refused(.notMember, _)?:
                // It removed us while we were away: membership is mutual, forget it too. Only
                // once the refusal has lasted: right after an Accept the two sides learn of
                // each other a moment apart, and a report sent in between is refused.
                guard settled.contains(member), persisted.members[member]?.answerPending == false else { break }
                if let first = refusedSince[member], Date().timeIntervalSince(first) >= Self.refusalConfirmation {
                    deps.log("\(member) no longer counts this device as a member")
                    persisted.members[member] = nil
                    refusedSince[member] = nil
                    save()
                } else if refusedSince[member] == nil {
                    refusedSince[member] = Date()
                }
            default:
                break
            }
        }
        rebuild()
    }

    // MARK: - State

    func save() { stateFile.save(persisted) }

    func myDescription() -> DeviceDescription {
        DeviceDescription(
            info: localInfo, lentMemoryBytes: persisted.lentMemoryBytes ?? 0, installs: deps.installer.installed(),
            addresses: LocalAddresses.ipv4(), controlPort: deps.transport.boundPort == 0 ? nil : deps.transport.boundPort)
    }

    /// The latest description a member gave of itself.
    func description(of device: DeviceID) -> DeviceDescription? {
        peers[device]?.report?.description ?? peers[device]?.description ?? persisted.members[device]?.description
    }

    /// Tells the transport where each member says it is, before paths are measured.
    func shareAddresses() {
        for device in persisted.members.keys {
            guard let description = description(of: device) else { continue }
            deps.transport.setAddresses(description.addresses ?? [], controlPort: description.controlPort ?? 0, of: device)
        }
    }

    var localActivity: DeviceActivity {
        if let download {
            if let failure = download.failure { return .failed(message: "download failed: \(failure)") }
            return .downloading(fraction: download.fraction)
        }
        switch stage {
        case .none: return .idle
        case .loading(let spec):
            // No progress from the engine: an estimate at about 1.5 GB/s, never past 95 %.
            let bytes = Double(spec.layers.count) * 480e6
            let fraction = min(0.95, Date().timeIntervalSince(stageStarted) / max(2, bytes / 1.5e9))
            return .loading(fraction: fraction)
        case .loaded:
            if let ms = localMillisecondsPerToken { return .computing(millisecondsPerToken: ms) }
            return .idle
        case .failed(_, let message): return .failed(message: message)
        }
    }

    func myReport() -> StateReport {
        var used: UInt64 = 0
        if case .loaded(_, let memory) = stage { used = memory }
        var paths: [DeviceID: LinkPath] = [:]
        for member in persisted.members.keys {
            if let path = deps.transport.path(to: member) { paths[member] = path }
        }
        return StateReport(
            description: myDescription(), usedMemoryBytes: used, download: download, stage: stage, activity: localActivity,
            millisecondsPerToken: localMillisecondsPerToken, paths: paths)
    }

    func updateBrowsing() {
        // Peer-to-peer browsing degrades established links: off while a model is loaded here.
        let busy = stage != .none || session != nil || (persisted.plan?.isRunning ?? false)
        let wanted = !busy
        if wanted != browsing || !started {
            browsing = wanted
            deps.transport.setBrowsing(wanted)
        }
        // Same for advertising on peer-to-peer Wi-Fi, unless the plan runs over a direct link.
        let direct = !busy || (persisted.plan?.peerToPeer ?? true)
        if direct != advertisingPeerToPeer {
            advertisingPeerToPeer = direct
            let transport = deps.transport
            Task { await transport.setPeerToPeer(direct) }
        }
    }

    public var isBrowsing: Bool { browsing }

    /// Rebuilds the snapshot from what this device knows.
    func rebuild() {
        let plan = persisted.plan.flatMap { $0.goal == .removed ? nil : $0 }
        func layers(_ id: DeviceID) -> Range<Int>? { plan?.slice(of: id)?.layers }

        var devices: [DeviceState] = []
        var mine = DeviceState(
            info: localInfo, membership: .member, link: .thisDevice, lentMemoryBytes: persisted.lentMemoryBytes ?? 0,
            layers: layers(me), activity: localActivity)
        if case .loaded(_, let memory) = stage { mine.usedMemoryBytes = memory }
        devices.append(mine)

        let twoStages = (plan?.placement.slices.count ?? 0) == 2
        for (id, member) in persisted.members.sorted(by: { $0.key.rawValue < $1.key.rawValue }) {
            let report = peers[id]?.report
            let info = report?.description.info ?? member.description.info
            let path = deps.transport.path(to: id) ?? plan?.paths[id] ?? report?.paths[me]
            var state = DeviceState(
                info: info, membership: .member, link: path?.kind ?? .wifi, isReachable: isReachable(id),
                lentMemoryBytes: report?.description.lentMemoryBytes ?? member.description.lentMemoryBytes,
                usedMemoryBytes: report?.usedMemoryBytes ?? 0, layers: layers(id), activity: report?.activity ?? .idle,
                latencyMilliseconds: path?.medianMilliseconds, latencyP95Milliseconds: path?.p95Milliseconds,
                latencySampleCount: path?.samples)
            // With two stages, the network time of each token is the round trip to the other host.
            if twoStages, plan?.coordinator == me, layers(id) != nil, let stats = lastGeneration, let p95 = stats.networkP95Milliseconds {
                state.latencyMilliseconds = stats.networkMedianMilliseconds
                state.latencyP95Milliseconds = p95
                state.latencySampleCount = stats.networkSampleCount
            }
            if !state.isReachable { state.activity = .idle }
            devices.append(state)
        }
        for (id, peer) in peers.sorted(by: { $0.key.rawValue < $1.key.rawValue }) where persisted.members[id] == nil {
            guard let description = peer.description else { continue }
            if peer.knocking {
                devices.append(DeviceState(
                    info: description.info, membership: .knocking, link: .wifi, lentMemoryBytes: 0))
            } else if peer.sighting != nil {
                devices.append(DeviceState(
                    info: description.info, membership: .discovered, link: .wifi, lentMemoryBytes: 0))
            }
        }

        var models: [ModelState] = []
        for supported in deps.models.prefix(1) {
            var descriptor = pipelineDescriptor(supported)
            if descriptor.layerCount < supported.descriptor.layerCount {
                descriptor.displayName += " · first \(descriptor.layerCount) layers (development)"
            }
            var install = ModelInstallState.notInstalled
            var running = false
            if let plan, plan.model == supported.repo {
                running = plan.isRunning
                switch plan.phase {
                case .installing:
                    var fractions: [Double] = []
                    for slice in plan.placement.slices {
                        let report = report(of: slice.device)
                        if report?.description.installs.first(where: { $0.repo == plan.model })?.covers(slice.layers) == true {
                            fractions.append(1)
                        } else if let d = report?.download, d.layers == slice.layers {
                            fractions.append(d.fraction)
                        } else {
                            fractions.append(0)
                        }
                    }
                    install = .downloading(fraction: fractions.isEmpty ? 0 : fractions.reduce(0, +) / Double(fractions.count))
                case .failed(let message) where plan.goal == .installed:
                    install = .failed(message: message)
                default:
                    install = .installed
                }
            }
            if preparing == supported.repo, install == .notInstalled { install = .downloading(fraction: 0) }
            models.append(ModelState(
                descriptor: descriptor, install: install, localDiskBytes: deps.installer.diskBytes(repo: supported.repo),
                isRunning: running))
        }

        var endpoint: URL?
        if let server, let plan, plan.coordinator == me, plan.isRunning {
            endpoint = URL(string: "http://127.0.0.1:\(server.port)/v1")
        }
        var paused: String?
        if let plan, plan.isRunning, case .paused(let reason) = plan.phase { paused = reason }
        var starting = false
        if let plan, plan.goal == .serving {
            switch plan.phase {
            case .loading, .installing: starting = true
            default: break
            }
        }
        names.update(Dictionary(devices.map { ($0.id, $0.info.name) }, uniquingKeysWith: { a, _ in a }))
        snapshot = OrchardSnapshot(
            thisDevice: me, devices: devices, models: models, placement: plan?.placement,
            placementFailure: placementFailure, lastGeneration: lastGeneration, apiEndpoint: endpoint,
            knocksSent: Set(persisted.knocksSent.keys), pausedReason: paused,
            servedBy: (plan?.isRunning ?? false) ? plan?.coordinator : nil, isStarting: starting,
            hops: (plan?.isRunning ?? false) ? plan?.hops ?? [] : [])
    }

    // MARK: - API server

    nonisolated static func startAPIServer(
        generator: OrchardGenerator, tokenizer: Tokenizing, modelID: String, port: UInt16
    ) async throws -> (port: UInt16, stop: @Sendable () -> Void) {
        var configuration = ServerConfiguration(
            model: PommierAPI.ModelDescriptor(
                id: modelID, family: "qwen4", parameterSize: "35B", quantization: "4bit", supportsTools: true,
                supportsReasoning: true))
        configuration.port = port
        let server = PommierServer(configuration: configuration, generator: generator, tokenizer: tokenizer)
        let bound = try await server.start()
        return (bound, { server.stop() })
    }
}

final class NameCache: @unchecked Sendable {
    private let lock = NSLock()
    private var names: [DeviceID: String] = [:]
    func update(_ value: [DeviceID: String]) {
        lock.lock()
        names = value
        lock.unlock()
    }
    func name(_ device: DeviceID) -> String {
        lock.lock()
        defer { lock.unlock() }
        return names[device] ?? device.rawValue
    }
}
