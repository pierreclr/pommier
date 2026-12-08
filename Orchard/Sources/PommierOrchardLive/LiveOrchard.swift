import Foundation
import ModelStore
import PommierCore
import PommierMesh
import PommierOrchard
import PommierRuntime

/// Builds the live controller of the app: network control plane, slices from the Hub (or the
/// development directory), MLX stages, keep-awake.
public enum LiveOrchard {
    @MainActor
    public static func makeController(configuration: OrchardConfiguration, log: OrchardLog) -> LiveOrchardController {
        let write: @Sendable (String) -> Void = { log.write($0) }
        let transport = NetworkControlTransport(
            port: configuration.controlPort, staticPeers: configuration.staticPeers, log: write)
        if !configuration.staticPeers.isEmpty {
            write("DEV: fixed peer addresses: " + configuration.staticPeers.map { "\($0.id)@\($0.host):\($0.controlPort)" }.joined(separator: ", "))
        }
        let installer = SliceInstaller(
            root: configuration.slicesDirectory, localModelDirectory: configuration.localModelDirectory)
        if let local = configuration.localModelDirectory {
            write("DEV SHORTCUT: using the full model directory \(local.path) instead of downloading slices")
        }
        if let limit = configuration.developmentLayerLimit {
            write("DEV: the pipeline runs the model's first \(limit) layers only; the text will be meaningless")
        }
        let me = configuration.deviceID
        let name = configuration.deviceName
        let kind = configuration.deviceKind
        let data = configuration.dataDirectory
        let localModel = configuration.localModelDirectory
        let dependencies = LiveOrchardController.Dependencies(
            transport: transport, installer: installer,
            stageHost: EngineStageHost(me: me, name: name, kind: kind, port: configuration.stagePort, log: write),
            originHost: EngineOriginHost(log: write), awake: RuntimeAwake(),
            localInfo: {
                try? FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
                return LocalDevice.info(id: me, name: name, kind: kind, storageURL: data)
            },
            visionTowerBytes: { repo in
                guard let model = SupportedModels.model(repo: repo) else { return 0 }
                if let localModel {
                    // The development directory may be the text-only twin, without a vision tower.
                    let config = (try? Data(contentsOf: localModel.appendingPathComponent("config.json"))) ?? Data()
                    let object = (try? JSONSerialization.jsonObject(with: config)) as? [String: Any]
                    return object?["vision_config"] == nil ? 0 : model.visionTowerBytes
                }
                return model.visionTowerBytes
            },
            log: write)
        return LiveOrchardController(configuration: configuration, dependencies: dependencies)
    }
}

/// Status lines: printed, and appended to `pommier.log` in the data directory.
public final class OrchardLog: @unchecked Sendable {
    private let lock = NSLock()
    private let handle: FileHandle?
    private let formatter: DateFormatter

    public init(directory: URL) {
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("pommier.log")
        if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
        handle = try? FileHandle(forWritingTo: url)
        _ = try? handle?.seekToEnd()
        formatter = DateFormatter()
        formatter.dateFormat = "HH:mm:ss.SSS"
    }

    public func write(_ line: String) {
        lock.lock()
        defer { lock.unlock() }
        let stamped = "\(formatter.string(from: Date())) \(line)\n"
        print(stamped, terminator: "")
        if let data = stamped.data(using: .utf8) { try? handle?.write(contentsOf: data) }
    }
}
