import Foundation
import PommierCore
import PommierMesh

/// Where this instance keeps its state and how it presents itself. The app reads it from launch
/// arguments (`-POMMIER_DATA_DIR /path` style, through `UserDefaults`) and the environment, so
/// several instances can run side by side on one Mac.
public struct OrchardConfiguration: Sendable {
    /// State file, device id and downloaded slices.
    public var dataDirectory: URL
    public var deviceID: DeviceID
    public var deviceName: String
    public var deviceKind: DeviceKind
    /// Local API port (default: the API package's).
    public var apiPort: UInt16
    /// Control listener port; 0 picks any (Bonjour tells peers).
    public var controlPort: UInt16
    /// Memory lent at first launch, when the owner has not chosen yet; `nil`: the recommended share.
    public var initialLentBytes: UInt64?
    /// DEV SHORTCUT: a full model directory used instead of downloading slices.
    public var localModelDirectory: URL?
    /// DEV: run only the model's first N layers, the last host answering tokens.
    public var developmentLayerLimit: Int?
    /// Seconds between state reports.
    public var reportInterval: TimeInterval
    /// A member silent for this long is out of reach.
    public var silenceLimit: TimeInterval
    /// Port of the pipeline stage listener; 0 picks any (Bonjour tells peers).
    public var stagePort: UInt16 = 0
    /// DEV: peers reached at fixed addresses instead of Bonjour (`POMMIER_DEV_PEERS`), for
    /// several instances on one Mac where Bonjour is not available to the process.
    public var staticPeers: [StaticPeer] = []

    public init(
        dataDirectory: URL, deviceID: DeviceID, deviceName: String, deviceKind: DeviceKind,
        apiPort: UInt16 = 11435, controlPort: UInt16 = 0, initialLentBytes: UInt64? = nil,
        localModelDirectory: URL? = nil, developmentLayerLimit: Int? = nil, reportInterval: TimeInterval = 2,
        silenceLimit: TimeInterval = 7
    ) {
        self.dataDirectory = dataDirectory
        self.deviceID = deviceID
        self.deviceName = deviceName
        self.deviceKind = deviceKind
        self.apiPort = apiPort
        self.controlPort = controlPort
        self.initialLentBytes = initialLentBytes
        self.localModelDirectory = localModelDirectory
        self.developmentLayerLimit = developmentLayerLimit
        self.reportInterval = reportInterval
        self.silenceLimit = silenceLimit
    }

    public var stateFileURL: URL { dataDirectory.appendingPathComponent("orchard.json") }
    public var slicesDirectory: URL { dataDirectory.appendingPathComponent("models", isDirectory: true) }

    /// The default data directory: Application Support/Pommier on macOS, Documents/Pommier on
    /// iPadOS (visible in the Files app, where the slices are).
    public static var defaultDataDirectory: URL {
        let fileManager = FileManager.default
        #if os(macOS)
            let base = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory())
        #else
            let base = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory())
        #endif
        return base.appendingPathComponent("Pommier", isDirectory: true)
    }

    /// Reads a setting from launch arguments / user defaults, then the environment.
    public static func setting(_ key: String, defaults: UserDefaults = .standard, environment: [String: String] = ProcessInfo.processInfo.environment) -> String? {
        if let value = defaults.string(forKey: key), !value.isEmpty { return value }
        if let value = environment[key], !value.isEmpty { return value }
        return nil
    }

    /// The device id stored in `directory`, created on first use.
    public static func storedDeviceID(in directory: URL, prefix: String) -> DeviceID {
        let file = directory.appendingPathComponent("device-id")
        if let text = try? String(contentsOf: file, encoding: .utf8) {
            let id = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !id.isEmpty { return DeviceID(id) }
        }
        let id = "\(prefix)-" + String(format: "%08x", UInt32.random(in: 0...UInt32.max))
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try? id.write(to: file, atomically: true, encoding: .utf8)
        return DeviceID(id)
    }

    /// Settings read by `fromLaunchSettings`:
    /// `POMMIER_DATA_DIR`, `POMMIER_DEVICE_ID`, `POMMIER_DEVICE_NAME`, `POMMIER_API_PORT`,
    /// `POMMIER_CONTROL_PORT`, `POMMIER_LEND_GB`, `POMMIER_LOCAL_MODEL_DIR` (DEV),
    /// `POMMIER_DEV_LAYERS` (DEV).
    public static func fromLaunchSettings(defaultName: String, kind: DeviceKind, idPrefix: String) -> OrchardConfiguration {
        let data = setting("POMMIER_DATA_DIR").map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath, isDirectory: true) }
            ?? defaultDataDirectory
        let id = setting("POMMIER_DEVICE_ID").map(DeviceID.init) ?? storedDeviceID(in: data, prefix: idPrefix)
        var localModel: URL?
        if let path = setting("POMMIER_LOCAL_MODEL_DIR") {
            let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath, isDirectory: true)
            if FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path) { localModel = url }
        }
        return OrchardConfiguration(
            dataDirectory: data, deviceID: id, deviceName: setting("POMMIER_DEVICE_NAME") ?? defaultName, deviceKind: kind,
            apiPort: setting("POMMIER_API_PORT").flatMap(UInt16.init) ?? 11435,
            controlPort: setting("POMMIER_CONTROL_PORT").flatMap(UInt16.init) ?? PreferredPort.ifFree(PreferredPort.control),
            initialLentBytes: setting("POMMIER_LEND_GB").flatMap(Double.init).map { UInt64($0 * 1e9) },
            localModelDirectory: localModel,
            developmentLayerLimit: setting("POMMIER_DEV_LAYERS").flatMap(Int.init))
            .with(
                stagePort: setting("POMMIER_STAGE_PORT").flatMap(UInt16.init) ?? 0,
                staticPeers: StaticPeer.parse(setting("POMMIER_DEV_PEERS") ?? "").filter { $0.id != id })
    }

    func with(stagePort: UInt16, staticPeers: [StaticPeer]) -> OrchardConfiguration {
        var copy = self
        copy.stagePort = stagePort
        copy.staticPeers = staticPeers
        return copy
    }
}

/// DEV: a peer at a fixed address. Written `id@host:controlPort:stagePort`, comma-separated.
public struct StaticPeer: Hashable, Sendable {
    public var id: DeviceID
    public var host: String
    public var controlPort: UInt16
    public var stagePort: UInt16

    public init(id: DeviceID, host: String, controlPort: UInt16, stagePort: UInt16) {
        self.id = id
        self.host = host
        self.controlPort = controlPort
        self.stagePort = stagePort
    }

    public static func parse(_ text: String) -> [StaticPeer] {
        text.split(separator: ",").compactMap { item in
            let parts = item.trimmingCharacters(in: .whitespaces).split(separator: "@", maxSplits: 1)
            guard parts.count == 2 else { return nil }
            let address = parts[1].split(separator: ":")
            guard address.count == 3, let control = UInt16(address[1]), let stage = UInt16(address[2]) else { return nil }
            return StaticPeer(id: DeviceID(String(parts[0])), host: String(address[0]), controlPort: control, stagePort: stage)
        }
    }
}
