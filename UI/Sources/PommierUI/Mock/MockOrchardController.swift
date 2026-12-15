import Foundation
import PommierCore

/// Situations the mock can stage, for previews, the demo and tests.
public enum MockScenario: String, CaseIterable, Identifiable, Sendable {
    /// A 16 GB laptop and a 12 GB iPad running a model together.
    case duoRunning
    /// Three devices running, one knocking, one nearby that is not compatible.
    case trioKnocking
    /// Three devices running, two cabled to this one and none to each other: the hop between
    /// them goes through this device.
    case trioRelayed
    /// Three members; the placement leaves the slowest-linked one out because two suffice.
    case memberLeftOut
    /// A model larger than the memory lent across the orchard.
    case modelTooLarge
    /// The iPad hosting half the model stopped answering.
    case deviceUnreachable
    /// Each device downloading its own slice.
    case installing
    /// Only this device, nothing installed.
    case firstLaunch
    /// The orchard has not described itself yet.
    case starting

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .duoRunning: return tr("Duo running a model")
        case .trioKnocking: return tr("Trio, one device knocking")
        case .trioRelayed: return tr("Trio, one hop relayed")
        case .memberLeftOut: return tr("One member not needed")
        case .modelTooLarge: return tr("Model too large")
        case .deviceUnreachable: return tr("Device out of reach")
        case .installing: return tr("Install in progress")
        case .firstLaunch: return tr("First launch")
        case .starting: return tr("Starting up")
        }
    }
}

/// An `OrchardController` with fictitious devices that behaves plausibly: knocks get answered,
/// downloads advance, loading ends in computing, milliseconds per token fluctuate.
/// Animation is opt-in (`startAnimating`); tests drive it with `tick()`.
@MainActor
public final class MockOrchardController: OrchardController {
    public private(set) var snapshot: OrchardSnapshot {
        didSet { if snapshot != oldValue { onChange?() } }
    }
    public var onChange: (@MainActor () -> Void)?
    /// Every call received, in order, as intents.
    public private(set) var calls: [OrchardIntent] = []
    public private(set) var scenario: MockScenario

    private var knockCountdown: [DeviceID: Int] = [:]
    /// Model a placement failure is about, to recompute it when lent memory changes.
    private var failedModel: String?
    private var random = SplitMix64(seed: 2026)
    private var animation: Task<Void, Never>?

    public init(scenario: MockScenario = .duoRunning) {
        self.scenario = scenario
        let staged = Self.stage(scenario)
        snapshot = staged.snapshot
        failedModel = staged.failedModel
    }

    /// Switches to another scenario.
    public func load(_ scenario: MockScenario) {
        self.scenario = scenario
        knockCountdown = [:]
        let staged = Self.stage(scenario)
        failedModel = staged.failedModel
        snapshot = staged.snapshot
    }

    /// Ticks on a timer until stopped.
    public func startAnimating(every interval: Duration = .milliseconds(450)) {
        animation?.cancel()
        animation = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: interval)
                guard let self else { return }
                self.tick()
            }
        }
    }

    public func stopAnimating() {
        animation?.cancel()
        animation = nil
    }

    // MARK: OrchardController

    public func knock(_ device: DeviceID) {
        calls.append(.knock(device))
        guard index(of: device).map({ snapshot.devices[$0].membership == .discovered }) == true else { return }
        knockCountdown[device] = 5
    }

    public func accept(_ device: DeviceID) {
        calls.append(.accept(device))
        update(device) { state in
            guard state.membership == .knocking else { return }
            Self.makeMember(&state)
        }
    }

    public func decline(_ device: DeviceID) {
        calls.append(.decline(device))
        var next = snapshot
        next.devices.removeAll { $0.id == device && $0.membership == .knocking }
        snapshot = next
    }

    public func remove(_ device: DeviceID) {
        calls.append(.remove(device))
        guard device != snapshot.thisDevice, let i = index(of: device) else { return }
        var next = snapshot
        let hosted = next.devices[i].layers != nil
        next.devices[i].membership = .discovered
        next.devices[i].lentMemoryBytes = 0
        next.devices[i].usedMemoryBytes = 0
        next.devices[i].layers = nil
        next.devices[i].activity = .idle
        if hosted { Self.clearPlacement(&next) }
        snapshot = next
    }

    public func setLentMemory(_ bytes: UInt64) {
        calls.append(.setLentMemory(bytes))
        guard let i = index(of: snapshot.thisDevice) else { return }
        var next = snapshot
        next.devices[i].lentMemoryBytes = min(bytes, next.devices[i].info.maxLendableMemoryBytes)
        // Re-check a model that did not fit; leave a running placement alone.
        if !next.models.contains(where: \.isRunning), let repo = failedModel ?? next.placement?.model,
            let model = next.models.first(where: { $0.id == repo }),
            model.install == .notInstalled || model.install == .installed
        {
            switch MockPlacer.place(model.descriptor, on: next.devices) {
            case .success(let placement):
                Self.apply(placement, to: &next, activity: { _ in .idle }, loadWeights: false)
                next.placementFailure = nil
                failedModel = nil
            case .failure(let failure):
                Self.clearPlacement(&next)
                next.placementFailure = failure
                failedModel = repo
            }
        }
        snapshot = next
    }

    public func install(model repo: String) {
        calls.append(.install(model: repo))
        var next = snapshot
        // The supported model joins the snapshot's list when installed, if missing.
        if !next.models.contains(where: { $0.id == repo }), repo == MockFixtures.qwen4bit.repo {
            next.models.append(ModelState(descriptor: MockFixtures.qwen4bit, install: .notInstalled))
        }
        guard let m = next.models.firstIndex(where: { $0.id == repo }), !next.models.contains(where: \.isRunning)
        else { return }
        switch MockPlacer.place(next.models[m].descriptor, on: next.devices) {
        case .failure(let failure):
            next.placementFailure = failure
            failedModel = repo
        case .success(let placement):
            Self.apply(placement, to: &next, activity: { _ in .downloading(fraction: 0) }, loadWeights: false)
            next.models[m].install = .downloading(fraction: 0)
            next.placementFailure = nil
            failedModel = nil
        }
        snapshot = next
    }

    public func delete(model repo: String) {
        calls.append(.delete(model: repo))
        guard let m = snapshot.models.firstIndex(where: { $0.id == repo }) else { return }
        var next = snapshot
        next.models[m].install = .notInstalled
        next.models[m].localDiskBytes = 0
        next.models[m].isRunning = false
        if next.placement?.model == repo { Self.clearPlacement(&next) }
        snapshot = next
    }

    public func start(model repo: String) {
        calls.append(.start(model: repo))
        guard let m = snapshot.models.firstIndex(where: { $0.id == repo }),
            snapshot.models[m].install == .installed
        else { return }
        var next = snapshot
        for i in next.models.indices { next.models[i].isRunning = false }
        switch MockPlacer.place(next.models[m].descriptor, on: next.devices) {
        case .failure(let failure):
            next.placementFailure = failure
            failedModel = repo
        case .success(let placement):
            Self.apply(placement, to: &next, activity: { _ in .loading(fraction: 0) }, loadWeights: true)
            next.models[m].isRunning = true
            next.apiEndpoint = MockFixtures.localEndpoint
            next.placementFailure = nil
            failedModel = nil
        }
        snapshot = next
    }

    public func stop() {
        calls.append(.stop)
        var next = snapshot
        for i in next.models.indices { next.models[i].isRunning = false }
        for i in next.devices.indices {
            next.devices[i].activity = .idle
            next.devices[i].usedMemoryBytes = 0
        }
        next.apiEndpoint = nil
        next.hops = []
        snapshot = next
    }

    // MARK: Animation

    /// Advances the simulation by one step.
    public func tick() {
        var next = snapshot

        for (device, remaining) in knockCountdown {
            if remaining > 1 {
                knockCountdown[device] = remaining - 1
            } else {
                knockCountdown[device] = nil
                if let i = next.devices.firstIndex(where: { $0.id == device }), next.devices[i].membership == .discovered {
                    Self.makeMember(&next.devices[i])
                }
            }
        }

        for i in next.devices.indices where next.devices[i].isReachable {
            switch next.devices[i].activity {
            case .downloading(let f):
                let step = 0.025 + 0.03 * random.nextUnit()
                next.devices[i].activity = f + step >= 1 ? .idle : .downloading(fraction: f + step)
            case .loading(let f):
                if f + 0.14 >= 1 {
                    next.devices[i].activity = .computing(millisecondsPerToken: Self.baseMilliseconds(next.devices[i]))
                } else {
                    next.devices[i].activity = .loading(fraction: f + 0.14)
                }
            case .computing:
                let base = Self.baseMilliseconds(next.devices[i])
                let jitter = 1 + (random.nextUnit() - 0.5) * 0.16
                next.devices[i].activity = .computing(millisecondsPerToken: base * jitter)
            case .idle, .failed:
                break
            }
        }

        // Install progress follows the hosts' downloads.
        if let placement = next.placement,
            let m = next.models.firstIndex(where: { $0.id == placement.model }),
            case .downloading = next.models[m].install
        {
            let hosts = next.devices.filter { d in placement.slices.contains { $0.device == d.id } }
            let fractions = hosts.map { host -> Double in
                if case .downloading(let f) = host.activity { return f }
                return 1
            }
            let overall = fractions.isEmpty ? 1 : fractions.reduce(0, +) / Double(fractions.count)
            if overall >= 1 {
                next.models[m].install = .installed
                next.models[m].localDiskBytes =
                    placement.slices.first { $0.device == next.thisDevice }?.diskBytes ?? 0
            } else {
                next.models[m].install = .downloading(fraction: overall)
            }
        }

        // Speed of the running model, from the hosts' times and the hops between them.
        if next.models.contains(where: \.isRunning) {
            let hosts = next.devices.filter { $0.layers != nil && $0.info.chip.canLendCompute }
            var total = 0.0
            var allComputing = !hosts.isEmpty
            for host in hosts {
                guard host.isReachable, case .computing(let ms) = host.activity else {
                    allComputing = false
                    break
                }
                total += ms + (host.latencyMilliseconds ?? 0)
            }
            if allComputing, total > 0 {
                let speed = 1000 / total
                let generated = (next.lastGeneration?.tokensGenerated ?? 0) + Int(speed * 0.45)
                next.lastGeneration = GenerationStats(
                    tokensPerSecond: speed, promptTokensPerSecond: speed * 9.5, tokensGenerated: generated)
            }
        }

        snapshot = next
    }

    // MARK: Helpers

    private func index(of device: DeviceID) -> Int? {
        snapshot.devices.firstIndex { $0.id == device }
    }

    private func update(_ device: DeviceID, _ change: (inout DeviceState) -> Void) {
        guard let i = index(of: device) else { return }
        var next = snapshot
        change(&next.devices[i])
        snapshot = next
    }

    private static func makeMember(_ state: inout DeviceState) {
        state.membership = .member
        state.lentMemoryBytes = LendControlModel(device: state).recommendedMaximum
        if state.latencyMilliseconds == nil { state.latencyMilliseconds = 5.3 }
    }

    static func baseMilliseconds(_ device: DeviceState) -> Double {
        MockPlacer.sliceMilliseconds(layers: device.layers?.count ?? 0, host: device)
    }

    static func apply(
        _ placement: Placement, to snapshot: inout OrchardSnapshot,
        activity: (DeviceState) -> DeviceActivity, loadWeights: Bool
    ) {
        snapshot.placement = placement
        for i in snapshot.devices.indices {
            if let slice = placement.slices.first(where: { $0.device == snapshot.devices[i].id }) {
                snapshot.devices[i].layers = slice.layers
                snapshot.devices[i].usedMemoryBytes = loadWeights ? slice.memoryBytes : 0
                snapshot.devices[i].activity = activity(snapshot.devices[i])
            } else {
                snapshot.devices[i].layers = nil
                snapshot.devices[i].usedMemoryBytes = 0
                snapshot.devices[i].activity = .idle
            }
        }
        snapshot.hops = loadWeights ? hops(for: placement, in: snapshot) : []
    }

    /// The ring of a placement as the real controller would route it: every hop direct, except
    /// between two devices that are each cabled to this one and so reach each other through it.
    static func hops(for placement: Placement, in snapshot: OrchardSnapshot) -> [PipelineHop] {
        let ring = placement.slices.map(\.device)
        guard ring.count > 1 else { return [] }
        func state(_ id: DeviceID) -> DeviceState? { snapshot.devices.first { $0.id == id } }
        return ring.indices.map { index in
            let from = ring[index], to = ring[(index + 1) % ring.count]
            if from == snapshot.thisDevice || to == snapshot.thisDevice {
                let other = state(from == snapshot.thisDevice ? to : from)
                return PipelineHop(
                    from: from, to: to, route: .direct(other?.link), latencyMilliseconds: other?.latencyMilliseconds)
            }
            let a = state(from), b = state(to)
            let sum = (a?.latencyMilliseconds ?? 0) + (b?.latencyMilliseconds ?? 0)
            if a?.link == .wired, b?.link == .wired {
                return PipelineHop(
                    from: from, to: to, route: .relayed(via: snapshot.thisDevice, inbound: .wired, outbound: .wired),
                    latencyMilliseconds: sum + 0.2)
            }
            return PipelineHop(from: from, to: to, route: .direct(.wifi), latencyMilliseconds: sum)
        }
    }

    static func clearPlacement(_ snapshot: inout OrchardSnapshot) {
        snapshot.placement = nil
        snapshot.hops = []
        for i in snapshot.models.indices { snapshot.models[i].isRunning = false }
        for i in snapshot.devices.indices {
            snapshot.devices[i].layers = nil
            snapshot.devices[i].usedMemoryBytes = 0
            snapshot.devices[i].activity = .idle
        }
        snapshot.apiEndpoint = nil
    }

    // MARK: Scenarios

    private static func member(
        _ info: DeviceInfo, link: LinkKind, lent: UInt64, latency: Double? = nil
    ) -> DeviceState {
        DeviceState(info: info, membership: .member, link: link, lentMemoryBytes: lent, latencyMilliseconds: latency)
    }

    private static func models() -> [ModelState] {
        [
            ModelState(descriptor: MockFixtures.qwen4bit, install: .installed, localDiskBytes: 11_100_000_000),
        ]
    }

    private static var duo: [DeviceState] {
        [
            member(MockFixtures.deskLaptop, link: .thisDevice, lent: 10 * MockFixtures.GiB),
            member(MockFixtures.kitchenIPad, link: .wifi, lent: 17 * MockFixtures.GiB / 2, latency: 4.2),
        ]
    }

    /// Puts the model into service on the given snapshot, every host computing.
    /// Devices in `excluded` are left out of the placement, as Core does when they are not needed.
    private static func run(_ snapshot: inout OrchardSnapshot, excluding excluded: Set<DeviceID> = []) {
        guard
            case .success(let placement) = MockPlacer.place(
                MockFixtures.qwen4bit, on: snapshot.devices.filter { !excluded.contains($0.id) })
        else { return }
        apply(placement, to: &snapshot, activity: { _ in .idle }, loadWeights: true)
        for i in snapshot.devices.indices where snapshot.devices[i].layers != nil {
            snapshot.devices[i].activity = .computing(millisecondsPerToken: baseMilliseconds(snapshot.devices[i]))
        }
        if let m = snapshot.models.firstIndex(where: { $0.id == MockFixtures.qwen4bit.repo }) {
            snapshot.models[m].isRunning = true
        }
        snapshot.apiEndpoint = MockFixtures.localEndpoint
        let total = snapshot.devices.filter { $0.layers != nil }.reduce(0.0) {
            $0 + baseMilliseconds($1) + ($1.latencyMilliseconds ?? 0)
        }
        snapshot.lastGeneration = GenerationStats(
            tokensPerSecond: 1000 / total, promptTokensPerSecond: 9500 / total, tokensGenerated: 1_284)
    }

    static func stage(_ scenario: MockScenario) -> (snapshot: OrchardSnapshot, failedModel: String?) {
        let this = MockFixtures.deskLaptop.id
        switch scenario {
        case .duoRunning:
            var s = OrchardSnapshot(thisDevice: this, devices: duo, models: models())
            run(&s)
            return (s, nil)

        case .trioKnocking:
            var devices = [
                member(MockFixtures.deskLaptop, link: .thisDevice, lent: 10 * MockFixtures.GiB),
                member(MockFixtures.studyDesktop, link: .wired, lent: 16 * MockFixtures.GiB, latency: 0.6),
                member(MockFixtures.kitchenIPad, link: .wifi, lent: 17 * MockFixtures.GiB / 2, latency: 4.8),
            ]
            devices.append(
                DeviceState(
                    info: MockFixtures.travelLaptop, membership: .knocking, link: .wifi, lentMemoryBytes: 0,
                    latencyMilliseconds: 5.6))
            devices.append(
                DeviceState(
                    info: MockFixtures.livingRoomIPad, membership: .discovered, link: .wifi, lentMemoryBytes: 0))
            devices.append(
                DeviceState(
                    info: MockFixtures.atticDesktop, membership: .discovered, link: .wifi, lentMemoryBytes: 0))
            var s = OrchardSnapshot(thisDevice: this, devices: devices, models: models())
            run(&s)
            return (s, nil)

        case .trioRelayed:
            let devices = [
                member(MockFixtures.deskLaptop, link: .thisDevice, lent: 10 * MockFixtures.GiB),
                member(MockFixtures.studyDesktop, link: .wired, lent: 16 * MockFixtures.GiB, latency: 0.4),
                member(MockFixtures.kitchenIPad, link: .wired, lent: 17 * MockFixtures.GiB / 2, latency: 0.5),
            ]
            var s = OrchardSnapshot(thisDevice: this, devices: devices, models: models())
            run(&s)
            return (s, nil)

        case .memberLeftOut:
            let devices = [
                member(MockFixtures.deskLaptop, link: .thisDevice, lent: 10 * MockFixtures.GiB),
                member(MockFixtures.studyDesktop, link: .wired, lent: 16 * MockFixtures.GiB, latency: 0.6),
                member(MockFixtures.kitchenIPad, link: .wifi, lent: 17 * MockFixtures.GiB / 2, latency: 4.6),
            ]
            var s = OrchardSnapshot(thisDevice: this, devices: devices, models: models())
            run(&s, excluding: [MockFixtures.kitchenIPad.id])
            return (s, nil)

        case .modelTooLarge:
            // The tablet lends little, so the model is short of memory.
            let devices = [
                member(MockFixtures.deskLaptop, link: .thisDevice, lent: 10 * MockFixtures.GiB),
                member(MockFixtures.kitchenIPad, link: .wifi, lent: 9 * MockFixtures.GiB / 2, latency: 4.2),
            ]
            var s = OrchardSnapshot(thisDevice: this, devices: devices, models: models())
            if case .failure(let failure) = MockPlacer.place(MockFixtures.qwen4bit, on: s.devices) {
                s.placementFailure = failure
            }
            s.lastGeneration = GenerationStats(tokensPerSecond: 24.1, tokensGenerated: 3_410)
            return (s, MockFixtures.qwen4bit.repo)

        case .deviceUnreachable:
            var s = OrchardSnapshot(thisDevice: this, devices: duo, models: models())
            run(&s)
            if let i = s.devices.firstIndex(where: { $0.id == MockFixtures.kitchenIPad.id }) {
                s.devices[i].isReachable = false
                s.devices[i].latencyMilliseconds = nil
            }
            if let i = s.devices.firstIndex(where: { $0.id == this }) {
                s.devices[i].activity = .idle
            }
            return (s, nil)

        case .installing:
            var models = models()
            models[0].install = .notInstalled
            models[0].localDiskBytes = 0
            var s = OrchardSnapshot(thisDevice: this, devices: duo, models: models)
            if case .success(let placement) = MockPlacer.place(MockFixtures.qwen4bit, on: s.devices) {
                apply(placement, to: &s, activity: { _ in .downloading(fraction: 0) }, loadWeights: false)
            }
            let fractions: [DeviceID: Double] = [this: 0.41, MockFixtures.kitchenIPad.id: 0.30]
            for i in s.devices.indices {
                if let f = fractions[s.devices[i].id] { s.devices[i].activity = .downloading(fraction: f) }
            }
            s.models[0].install = .downloading(fraction: 0.355)
            return (s, nil)

        case .firstLaunch:
            let alone = member(MockFixtures.deskLaptop, link: .thisDevice, lent: 9 * MockFixtures.GiB)
            var models = models()
            models[0].install = .notInstalled
            models[0].localDiskBytes = 0
            return (OrchardSnapshot(thisDevice: this, devices: [alone], models: models), nil)

        case .starting:
            return (OrchardSnapshot(thisDevice: this, devices: []), nil)
        }
    }
}

/// Small deterministic generator, so a test run always sees the same fluctuations.
struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    /// Uniform in 0..<1.
    mutating func nextUnit() -> Double { Double(next() >> 11) / Double(1 << 53) }
}

