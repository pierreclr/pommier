import Foundation
import ModelStore
import PommierAPI
import PommierCore
import PommierMesh
@testable import PommierOrchard

/// Shared state of a fake orchard: which stages are loaded, which devices are cut off.
final class FakeWorld: @unchecked Sendable {
    let network = InMemoryControlNetwork()
    private let lock = NSLock()
    private var loaded: [DeviceID: StageSpec] = [:]
    var stageHosts: [DeviceID: FakeStageHost] = [:]
    var installers: [DeviceID: FakeInstaller] = [:]
    var origins: [DeviceID: FakeOriginHost] = [:]

    func setLoaded(_ device: DeviceID, _ spec: StageSpec?) {
        lock.lock()
        loaded[device] = spec
        lock.unlock()
    }

    func isServing(_ device: DeviceID) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return loaded[device] != nil && network.isUp(device)
    }
}

final class FakeInstaller: SliceInstalling, @unchecked Sendable {
    private let lock = NSLock()
    private var slices: [String: [Range<Int>]] = [:]
    var failNext = false
    var installCalls: [SliceAssignment] = []
    var stepDelay: UInt64 = 2_000_000

    func installed() -> [InstalledModel] {
        lock.lock()
        defer { lock.unlock() }
        return slices.map { InstalledModel(repo: $0.key, layers: $0.value, bytesOnDisk: UInt64($0.value.count) * 1000, identity: "qwen4_moe:test") }
    }

    func install(_ assignment: SliceAssignment, progress: @escaping @Sendable (Double) -> Void) async throws {
        lock.lock()
        installCalls.append(assignment)
        let fail = failNext
        failNext = false
        lock.unlock()
        for step in 1...4 {
            try await Task.sleep(nanoseconds: stepDelay)
            if fail && step == 2 { throw ModelStoreError.offline("the test cut the network") }
            progress(Double(step) / 4)
        }
        lock.lock()
        slices[assignment.repo, default: []] = [assignment.layers]
        lock.unlock()
    }

    func directory(repo: String, covering layers: Range<Int>) -> URL? {
        lock.lock()
        defer { lock.unlock() }
        let covers = slices[repo]?.contains { $0.lowerBound <= layers.lowerBound && layers.upperBound <= $0.upperBound } ?? false
        return covers ? URL(fileURLWithPath: "/tmp/fake-slice") : nil
    }

    func delete(repo: String) throws {
        lock.lock()
        slices[repo] = nil
        lock.unlock()
    }

    func prune(repo: String, keeping keep: Range<Int>) throws {}

    func diskBytes(repo: String) -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return UInt64(slices[repo]?.count ?? 0) * 1000
    }
}

final class FakeStageHost: StageHosting, @unchecked Sendable {
    let me: DeviceID
    let world: FakeWorld
    var outOfMemory = false
    /// This device's model directory has no vision tower: it cannot be the vision host.
    var lacksVisionFiles = false
    private(set) var loads = 0
    /// The specs loaded, in order.
    private(set) var specs: [StageSpec] = []
    private(set) var members: Set<DeviceID> = []

    init(me: DeviceID, world: FakeWorld) {
        self.me = me
        self.world = world
    }

    func load(_ spec: StageSpec, directory: URL, members: Set<DeviceID>) async throws -> LoadedStage {
        try await Task.sleep(nanoseconds: 2_000_000)
        if outOfMemory { throw OrchardUnavailable("not enough memory: the layers need 9.9 GB, 1.0 GB is available") }
        if spec.visionHost == me, lacksVisionFiles {
            throw OrchardUnavailable("this device was asked to encode the images, but its model directory lacks the vision tower")
        }
        loads += 1
        specs.append(spec)
        world.setLoaded(me, spec)
        return LoadedStage(memoryBytes: UInt64(spec.layers.count) * 480_000_000)
    }

    func unload() async { world.setLoaded(me, nil) }
    func updateMembers(_ members: Set<DeviceID>) { self.members = members }
    var millisecondsPerToken: Double? { 1.5 }
}

final class FakeOriginHost: OriginHosting, @unchecked Sendable {
    let me: DeviceID
    let world: FakeWorld
    var sessions: [FakeServingSession] = []
    /// The specs the origin's sessions were opened with, in order.
    private(set) var specs: [StageSpec] = []
    init(me: DeviceID, world: FakeWorld) {
        self.me = me
        self.world = world
    }

    func open(spec: StageSpec, directory: URL, me: DeviceID) async throws -> ServingSession {
        let session = FakeServingSession(me: me, world: world, layers: spec.layers)
        sessions.append(session)
        specs.append(spec)
        world.setLoaded(me, spec)
        return session
    }

    func updateMembers(_ members: Set<DeviceID>) {}
}

struct PipelineBroken: Error, CustomStringConvertible {
    var device: DeviceID
    var description: String { "device \(device) is unavailable" }
}

/// Answers "Hello orchard" byte by byte, then the end-of-turn token.
final class FakeServingSession: ServingSession, @unchecked Sendable {
    let me: DeviceID
    let world: FakeWorld
    let layers: Range<Int>
    let tokenizer: Tokenizing = FakeTokenizer()
    private let lock = NSLock()
    private var route: [RouteHop] = []
    private var connected = false
    private var position = 0
    private(set) var connects = 0
    private(set) var shutDown = false
    static let reply = Array("Hello orchard".utf8).map(Int32.init) + [Int32(FakeTokenizer.imEnd)]

    init(me: DeviceID, world: FakeWorld, layers: Range<Int>) {
        self.me = me
        self.world = world
        self.layers = layers
    }

    var localMemoryBytes: UInt64 { UInt64(layers.count) * 480_000_000 }

    func connect(route: [RouteHop]) async throws {
        for hop in route where !world.isServing(hop.device) { throw PipelineBroken(device: hop.device) }
        lock.lock()
        self.route = route
        connected = true
        connects += 1
        lock.unlock()
    }

    func disconnect() {
        lock.lock()
        connected = false
        lock.unlock()
    }

    private func check() throws {
        lock.lock()
        let route = self.route
        let connected = self.connected
        lock.unlock()
        guard connected else { throw PipelineBroken(device: me) }
        for hop in route where !world.isServing(hop.device) {
            disconnect()
            throw PipelineBroken(device: hop.device)
        }
    }

    private func timings() -> [(device: DeviceID, microseconds: UInt64)] {
        lock.lock()
        defer { lock.unlock() }
        return [(me, 1500)] + route.map { ($0.device, 1500) }
    }

    func read(prompt: [Int32], images: [Data]) async throws -> (token: Int32, step: ServingStep, promptTokens: Int) {
        try check()
        lock.lock()
        position = 1
        lock.unlock()
        return (Self.reply[0], ServingStep(token: Self.reply[0], timings: timings(), roundTripMicroseconds: 5000, networkMicroseconds: 500), prompt.count)
    }

    func step(_ token: Int32) async throws -> ServingStep {
        try await Task.sleep(nanoseconds: 200_000)
        try check()
        lock.lock()
        let next = Self.reply[min(position, Self.reply.count - 1)]
        position += 1
        lock.unlock()
        return ServingStep(token: next, timings: timings(), roundTripMicroseconds: 4000, networkMicroseconds: 1000)
    }

    func probeLinks() async throws -> [LinkMeasurement] { [] }

    func shutdown() async {
        lock.lock()
        shutDown = true
        connected = false
        lock.unlock()
        world.setLoaded(me, nil)
    }
}

final class CountingAwake: AwakeKeeping, @unchecked Sendable {
    private(set) var active = false
    func start() { active = true }
    func stop() { active = false }
}

/// A few controllers on one in-memory network.
@MainActor
final class FakeOrchard {
    let world = FakeWorld()
    var controllers: [DeviceID: LiveOrchardController] = [:]
    var directories: [DeviceID: URL] = [:]
    var awake: [DeviceID: CountingAwake] = [:]
    let root: URL

    init() {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("orchard-tests-\(UUID().uuidString)")
    }

    deinit { try? FileManager.default.removeItem(at: root) }

    static func info(_ id: DeviceID, name: String, compute: Bool = true, kind: DeviceKind = .macLaptop) -> DeviceInfo {
        DeviceInfo(
            id: id, name: name, kind: kind, modelIdentifier: compute ? "Mac16,12" : "Macmini8,1",
            chip: compute ? ChipCatalog.resolve(.init(series: .m, generation: 4, tier: .base)) : Chip(name: "Intel Core i5", canLendCompute: false),
            osVersion: "test", physicalMemoryBytes: 16 << 30, maxLendableMemoryBytes: 11 << 30, freeDiskBytes: 400_000_000_000)
    }

    @discardableResult
    func add(_ id: String, name: String, lend: UInt64 = 1_600_000_000, compute: Bool = true, layers: Int? = 6, apiPort: UInt16 = 0) async throws -> LiveOrchardController {
        let device = DeviceID(id)
        let directory = directories[device] ?? root.appendingPathComponent(id)
        directories[device] = directory
        let installer = world.installers[device] ?? FakeInstaller()
        world.installers[device] = installer
        let stageHost = world.stageHosts[device] ?? FakeStageHost(me: device, world: world)
        world.stageHosts[device] = stageHost
        let origin = world.origins[device] ?? FakeOriginHost(me: device, world: world)
        world.origins[device] = origin
        let keep = CountingAwake()
        awake[device] = keep
        let info = Self.info(device, name: name, compute: compute)
        let configuration = OrchardConfiguration(
            dataDirectory: directory, deviceID: device, deviceName: name, deviceKind: .macLaptop, apiPort: apiPort,
            initialLentBytes: lend, developmentLayerLimit: layers, reportInterval: 3600, silenceLimit: 2.5)
        let controller = LiveOrchardController(
            configuration: configuration,
            dependencies: .init(
                transport: world.network.transport(for: device), installer: installer, stageHost: stageHost, originHost: origin,
                awake: keep, localInfo: { info },
                log: { line in
                    if ProcessInfo.processInfo.environment["POMMIER_TEST_LOG"] != nil {
                        FileHandle.standardError.write(Data("[\(id)] \(line)\n".utf8))
                    }
                }))
        try await controller.start()
        controllers[device] = controller
        return controller
    }

    func c(_ id: String) -> LiveOrchardController { controllers[DeviceID(id)]! }

    func shutdownAll() async {
        for controller in controllers.values { await controller.shutdown() }
        controllers.removeAll()
    }

    /// Ticks every running controller until `condition` holds (or fails after `rounds`).
    func settle(rounds: Int = 1500, file: StaticString = #filePath, line: UInt = #line, until condition: () -> Bool) async -> Bool {
        for _ in 0..<rounds {
            if condition() { return true }
            for controller in controllers.values { await controller.tick() }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        return condition()
    }

    /// Pairs every device with the first one (knock from each, accept on the first).
    func pairAll(with first: String) async {
        let host = c(first)
        for (id, controller) in controllers where id.rawValue != first {
            _ = await settle { controller.snapshot.devices.contains { $0.id == host.me } }
            controller.knock(host.me)
            _ = await settle { host.snapshot.devices.contains { $0.id == id && $0.membership == .knocking } }
            host.accept(id)
            _ = await settle { controller.snapshot.devices.contains { $0.id == host.me && $0.membership == .member } }
        }
    }
}
