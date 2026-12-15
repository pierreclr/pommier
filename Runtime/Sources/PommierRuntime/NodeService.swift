import Foundation
import PommierCore
import PommierEngine
import PommierMesh

/// Everything a node needs to serve one slice. Shared by `pommier node` and the iPad app.
public struct NodeSettings: Sendable {
    public var modelDirectory: URL
    public var layers: Range<Int>
    /// Default 7447; 0 picks a free port.
    public var port: UInt16
    public var deviceID: DeviceID
    public var name: String
    public var kind: DeviceKind
    public var peerToPeer: Bool
    public var access: AccessPolicy
    /// Answer with tokens even if the slice does not end at the model's last layer (tests with
    /// partial chains).
    public var finalStage: Bool
    public var chunkSize: Int
    /// Listen on one address only (e.g. "127.0.0.1"); `nil` listens everywhere.
    public var bindHost: String?
    public var advertise: Bool

    public init(
        modelDirectory: URL, layers: Range<Int>, port: UInt16 = 7447, deviceID: DeviceID, name: String,
        kind: DeviceKind, peerToPeer: Bool = true, access: AccessPolicy = .members([]), finalStage: Bool = false,
        chunkSize: Int = Chunking.defaultSize, bindHost: String? = nil, advertise: Bool = true
    ) {
        self.modelDirectory = modelDirectory
        self.layers = layers
        self.port = port
        self.deviceID = deviceID
        self.name = name
        self.kind = kind
        self.peerToPeer = peerToPeer
        self.access = access
        self.finalStage = finalStage
        self.chunkSize = chunkSize
        self.bindHost = bindHost
        self.advertise = advertise
    }
}

/// A node: loads its slice, advertises itself over Bonjour, serves its upstream neighbour and
/// forwards downstream as the origin's route dictates. Reports one-line status events.
public final class NodeService: @unchecked Sendable {
    public let settings: NodeSettings
    private let report: @Sendable (String) -> Void
    private let keepAwake = KeepAwake()
    private let stats = ConversationStats()
    private var node: PipelineNode?
    private var watcher: Task<Void, Never>?

    /// - Parameter report: receives every status line (any thread).
    public init(settings: NodeSettings, report: @escaping @Sendable (String) -> Void) {
        self.settings = settings
        self.report = report
    }

    /// Loads the slice and starts listening. Returns the port.
    @discardableResult
    public func start() async throws -> UInt16 {
        do {
            return try await startNode()
        } catch {
            report("error: \(error)")
            throw error
        }
    }

    private func startNode() async throws -> UInt16 {
        let settings = self.settings
        let report = self.report
        report(plaintextWarning)
        report("device \(settings.deviceID) \"\(settings.name)\" (\(settings.kind.rawValue))")
        report(settings.access.summary)
        let model = try ModelFiles(directory: settings.modelDirectory)
        try model.validate(layers: settings.layers)
        report("loading layers \(settings.layers) of \(model.layerCount) from \(settings.modelDirectory.path)")

        let advertisement = settings.advertise
            ? ServiceAdvertisement(device: settings.deviceID, name: settings.name, kind: settings.kind) : nil
        let configuration = PipelineNode.Configuration(
            device: settings.deviceID, port: settings.port, bindHost: settings.bindHost,
            advertisement: advertisement, tuning: LinkTuning(peerToPeer: settings.peerToPeer))
        let stats = self.stats
        let observed = ObservedRunner()
        let node = PipelineNode(
            configuration: configuration,
            authorizer: ReportingAuthorizer(settings.access.authorizer, report: report),
            executor: makeEngineExecutor(name: "pommier.node.stage")
        ) {
            let runner = try EngineStageRunner(
                model: model, layers: settings.layers, finalStage: settings.finalStage,
                chunkSize: settings.chunkSize, stats: stats)
            runner.onConversationEnd = { [weak runner] in report(Self.summary($0) + (runner?.profileSummary ?? "")) }
            report(Self.loadedLine(runner))
            observed.runner = runner
            return runner
        }
        self.node = node
        let port = try await node.start()
        keepAwake.start()
        let addresses = NetworkInterfaces.addresses().map { "\($0.interface) \($0.address)" }
        report("listening on port \(port)" + (settings.bindHost.map { " at \($0)" } ?? "")
            + (advertisement != nil ? ", advertised as \(ServiceAdvertisement.serviceType)" : ""))
        if settings.bindHost == nil, !addresses.isEmpty {
            report("addresses: " + addresses.joined(separator: ", "))
        }
        // A conversation's summary is printed when it goes quiet (or at the next reset).
        watcher = Task { [stats, observed] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                if let snapshot = stats.takeUnreported(idleFor: 3) {
                    report(Self.summary(snapshot) + (observed.runner?.profileSummary ?? ""))
                }
            }
        }
        return port
    }

    public func stop() async {
        watcher?.cancel()
        watcher = nil
        await node?.stop()
        node = nil
        keepAwake.stop()
        report("stopped")
    }

    static func loadedLine(_ runner: EngineStageRunner) -> String {
        var line = String(
            format: "loaded layers %@ (%@ stage) in %.1f s: weights %@ resident, wired limit %@, process %@",
            "\(runner.slice.layers)", runner.role.rawValue, runner.loadSeconds,
            Format.gigabytes(runner.residentWeightBytes), Format.gigabytes(runner.wiredLimitBytes),
            ProcessMemory.summary)
        #if os(iOS)
            line += ", app memory still available \(Format.gigabytes(Int(os_proc_available_memory())))"
        #endif
        return line
    }

    public static func summary(_ s: ConversationStats.Snapshot) -> String {
        var parts: [String] = []
        if s.promptTokens > 0 {
            parts.append(String(format: "read %d prompt tokens in %.2f s", s.promptTokens, Double(s.promptMicroseconds) / 1e6))
        }
        if s.decodeSteps > 0 {
            parts.append(String(format: "generated %d tokens at %.1f ms each", s.decodeSteps,
                                Double(s.decodeMicroseconds) / Double(s.decodeSteps) / 1000))
        }
        return "conversation: " + parts.joined(separator: ", ") + " (\(s.forwards) calls); process \(ProcessMemory.summary); thermal state \(ProcessInfo.processInfo.thermalState.rawValue)"
    }
}

/// The loaded runner, for the development figures printed with a conversation's summary.
private final class ObservedRunner: @unchecked Sendable { weak var runner: EngineStageRunner? }
