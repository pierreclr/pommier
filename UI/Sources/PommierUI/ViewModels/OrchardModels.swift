import Foundation
import PommierCore

/// The devices of the Orchard screen, in one list. v0.1 presents only devices that can lend
/// compute (Mac and iPad with an M-series chip); others are not shown here.
public struct OrchardLayout: Equatable, Sendable {
    /// Members hosting layers first, in pipeline order, then members hosting nothing
    /// (this device first, then by name).
    public var chain: [DeviceState]
    /// How many leading entries of `chain` form the pipeline (host layers).
    public var pipelineCount: Int

    public init(snapshot: OrchardSnapshot) {
        let members = snapshot.members.filter { $0.info.chip.canLendCompute }
        let order = snapshot.placement?.slices.map(\.device) ?? []
        let hosting = members.filter { $0.layers?.isEmpty == false }.sorted { a, b in
            let ia = order.firstIndex(of: a.id) ?? Int.max
            let ib = order.firstIndex(of: b.id) ?? Int.max
            if ia != ib { return ia < ib }
            return (a.layers?.lowerBound ?? 0) < (b.layers?.lowerBound ?? 0)
        }
        let idle = members.filter { !($0.layers?.isEmpty == false) }.sorted { a, b in
            if (a.id == snapshot.thisDevice) != (b.id == snapshot.thisDevice) {
                return a.id == snapshot.thisDevice
            }
            return a.info.name.localizedStandardCompare(b.info.name) == .orderedAscending
        }
        chain = hosting + idle
        pipelineCount = hosting.count
    }

    /// Whether a model is placed across some of these devices.
    public var isPipeline: Bool { pipelineCount > 0 }

    /// Only this device in the orchard: show the invitation to pair.
    public var isAlone: Bool { chain.count <= 1 }
}

/// Who can reach the local endpoint, read from its address. The contract gives only the URL,
/// so a loopback host means "this device only" and any other host "the local network".
public enum ListeningScope: Equatable, Sendable {
    case thisDevice, localNetwork

    public init(url: URL) {
        let host = (url.host ?? "").lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
        self = host == "localhost" || host == "::1" || host.hasPrefix("127.") ? .thisDevice : .localNetwork
    }

    public var text: String {
        switch self {
        case .thisDevice: return tr("this device only")
        case .localNetwork: return tr("your local network")
        }
    }

    public var explanation: String {
        switch self {
        case .thisDevice: return tr("Only apps on this device can reach it. Nothing leaves your network.")
        case .localNetwork: return tr("Apps on other devices of your local network can reach it too. Nothing leaves your network.")
        }
    }
}

/// The endpoint as the Orchard header shows it: address, state, who can reach it.
public struct EndpointSummary: Equatable, Sendable {
    public enum State: Equatable, Sendable { case serving, starting, notServing, unavailable, servedElsewhere }

    public var state: State
    public var address: URL?
    public var modelName: String?
    /// Name of the device whose local address serves the model, when it is not this one.
    public var serverName: String?

    public init(snapshot: OrchardSnapshot) {
        address = snapshot.apiEndpoint
        switch APIStatus(snapshot: snapshot) {
        case .noModel:
            state = .notServing
            modelName = nil
        case .starting(let name):
            state = .starting
            modelName = name
        case .unavailable:
            modelName = snapshot.models.first { $0.isRunning }?.descriptor.displayName
            if let server = snapshot.servedBy, server != snapshot.thisDevice, snapshot.pausedReason == nil {
                // The orchard is serving; the address is on the device at the head of the chain.
                state = .servedElsewhere
                serverName = snapshot.devices.first { $0.id == server }?.info.name ?? server.rawValue
            } else {
                state = .unavailable
            }
        case .ready(let endpoint, _, let name):
            state = .serving
            address = endpoint
            modelName = name
        }
    }

    public var scope: ListeningScope? { address.map(ListeningScope.init(url:)) }

    public var stateText: String {
        switch state {
        case .serving: return trf("Serving %@", modelName ?? "")
        case .starting: return trf("%@ is getting ready", modelName ?? "")
        case .notServing: return tr("Not serving: no model is running")
        case .unavailable: return tr("Not answering: a device is missing")
        case .servedElsewhere: return trf("Serving %@", modelName ?? "")
        }
    }

    /// Shown in place of the address when this device has none to offer.
    public var hint: String {
        if state == .servedElsewhere, let serverName {
            return trf("%@ serves the model on its own local address: connect from that device.", serverName)
        }
        return tr("Start a model below to get an address that tools can use.")
    }
}

/// What a tool needs to connect, ready to copy.
public struct ConnectionSnippets: Equatable, Sendable {
    public var endpoint: URL
    public var modelID: String
    /// Any text works: the local server has no accounts.
    public var apiKey = "pommier"

    public init(endpoint: URL, modelID: String) {
        self.endpoint = endpoint
        self.modelID = modelID
    }

    /// OpenAI-compatible base URL, as the snapshot gives it.
    public var baseURL: String { endpoint.absoluteString }

    /// Ollama-style tools want the server root (they add `/api/...` themselves). The contract
    /// has no separate Ollama address, so this is the OpenAI endpoint's scheme, host and port.
    public var ollamaBaseURL: String {
        var parts = URLComponents()
        parts.scheme = endpoint.scheme
        parts.host = endpoint.host
        parts.port = endpoint.port
        return parts.string ?? baseURL
    }

    /// A chat completion request, ready to paste in a terminal.
    public var curl: String {
        let base = baseURL.hasSuffix("/") ? String(baseURL.dropLast()) : baseURL
        return """
            curl \(base)/chat/completions \\
              -H "Content-Type: application/json" \\
              -H "Authorization: Bearer \(apiKey)" \\
              -d '{"model": "\(modelID)",
                   "messages": [{"role": "user", "content": "Hello"}]}'
            """
    }
}

/// The header of the Orchard screen.
public struct OrchardSummaryModel: Equatable, Sendable {
    public enum ModelStatus: Equatable, Sendable { case none, stopped, starting, running, paused }

    public var lentBytes: UInt64
    public var contributingCount: Int
    public var modelName: String?
    public var modelStatus: ModelStatus
    public var lastTokensPerSecond: Double?
    public var estimatedTokensPerSecond: Double?

    public init(snapshot: OrchardSnapshot) {
        lentBytes = snapshot.lentMemoryBytes
        contributingCount = snapshot.members.filter { $0.isReachable && $0.info.chip.canLendCompute }.count
        let running = snapshot.models.first { $0.isRunning }
        let placed = snapshot.placement.flatMap { p in snapshot.models.first { $0.id == p.model } }
        if let running {
            modelName = running.descriptor.displayName
            let warming = snapshot.members.contains {
                switch $0.activity {
                case .loading, .downloading: return true
                default: return false
                }
            }
            let blocked = snapshot.members.contains { host in
                guard host.layers != nil, host.info.chip.canLendCompute else { return false }
                if !host.isReachable { return true }
                if case .failed = host.activity { return true }
                return false
            }
            modelStatus = blocked ? .paused : warming ? .starting : .running
        } else if let placed {
            modelName = placed.descriptor.displayName
            modelStatus = .stopped
        } else {
            modelName = nil
            modelStatus = .none
        }
        lastTokensPerSecond = snapshot.lastGeneration?.tokensPerSecond
        estimatedTokensPerSecond = snapshot.placement?.estimatedTokensPerSecond
    }

    public var modelStatusText: String {
        switch modelStatus {
        case .none: return tr("No model placed")
        case .stopped: return tr("Placed, not running")
        case .starting: return tr("Getting ready")
        case .running: return tr("Running")
        case .paused: return tr("Paused: a device is missing")
        }
    }

    public var lentCaption: String {
        contributingCount == 1
            ? tr("from 1 device")
            : trf("across %@ devices", Format.integer(contributingCount))
    }
}

/// A sentence above the screen content when something needs attention.
public struct Notice: Identifiable, Equatable, Sendable {
    public enum Kind: Equatable, Sendable { case problem, info }
    public var id: String
    public var kind: Kind
    public var title: String
    public var message: String

    /// What the Orchard screen should warn about.
    public static func orchard(_ snapshot: OrchardSnapshot) -> [Notice] {
        var notices: [Notice] = []
        let running = snapshot.models.contains { $0.isRunning }
        for device in snapshot.members where !device.isReachable {
            notices.append(
                Notice(
                    id: "unreachable-\(device.id)", kind: .problem,
                    title: trf("%@ is out of reach", device.info.name),
                    message: running && device.layers != nil
                        ? tr("The model is paused until it comes back. Check that it is awake and on the same network.")
                        : tr("Check that it is awake and on the same network.")))
        }
        for device in snapshot.members where device.isReachable {
            if case .failed(let message) = device.activity {
                notices.append(
                    Notice(
                        id: "failed-\(device.id)", kind: .problem,
                        title: trf("%@ stopped", device.info.name), message: message))
            }
        }
        if let reason = snapshot.pausedReason, !notices.contains(where: { $0.kind == .problem }) {
            notices.append(Notice(id: "paused", kind: .problem, title: tr("The model is paused"), message: reason))
        }
        if let failure = snapshot.placementFailure {
            notices.append(placement(failure))
        }
        return notices
    }

    public static func placement(_ failure: PlacementFailure) -> Notice {
        switch failure {
        case .notEnoughMemory(let missing):
            return Notice(
                id: "placement", kind: .problem, title: tr("Not enough memory for this model"),
                message: trf(
                    "The orchard is short by %@. Lend more memory on a device, or pair another one.",
                    Format.memory(missing)))
        case .notEnoughDisk(let missing):
            return Notice(
                id: "placement", kind: .problem, title: tr("Not enough storage"),
                message: trf("One device needs %@ more free storage for this model.", Format.disk(missing)))
        case .noComputeDevice:
            return Notice(
                id: "placement", kind: .problem, title: tr("No device can compute"),
                message: tr("Pair a Mac or an iPad with an M-series chip to run a model."))
        case .needsTwoDevices:
            return Notice(
                id: "placement", kind: .problem, title: tr("Pommier needs at least two devices"),
                message: tr("This version always shares the model between two devices or more, even when one could hold it. Pair another Mac or iPad."))
        }
    }
}
