import Foundation
import PommierCore

/// A button a row offers, with the intent it performs. Views draw buttons from this list,
/// so tests can check which control triggers which controller call.
public struct RowAction: Identifiable, Equatable, Sendable {
    public enum Style: Equatable, Sendable { case primary, secondary, destructive }
    public enum Role: String, Equatable, Sendable {
        case knock, accept, decline, remove, install, cancelInstall, retry, delete, start, stop
    }

    public var role: Role
    public var title: String
    public var style: Style
    public var intent: OrchardIntent
    public var isEnabled: Bool
    /// Destructive actions ask before acting.
    public var needsConfirmation: Bool
    public var id: String { role.rawValue }

    init(_ role: Role, _ intent: OrchardIntent, isEnabled: Bool = true) {
        self.role = role
        self.intent = intent
        self.isEnabled = isEnabled
        switch role {
        case .knock: (title, style) = (tr("Knock"), .primary)
        case .accept: (title, style) = (tr("Accept"), .primary)
        case .decline: (title, style) = (tr("Decline"), .secondary)
        case .remove: (title, style) = (tr("Remove"), .destructive)
        case .install: (title, style) = (tr("Install"), .primary)
        case .cancelInstall: (title, style) = (tr("Cancel"), .destructive)
        case .retry: (title, style) = (tr("Try again"), .primary)
        case .delete: (title, style) = (tr("Delete"), .destructive)
        case .start: (title, style) = (tr("Start"), .primary)
        case .stop: (title, style) = (tr("Stop"), .secondary)
        }
        needsConfirmation = role == .remove || role == .delete || role == .cancelInstall
    }
}

// MARK: - Pairing (knocks and nearby devices)

public struct PairingRowModel: Identifiable, Equatable, Sendable {
    public var device: DeviceState
    public var status: String?
    public var isProblem: Bool
    public var actions: [RowAction]
    public var id: DeviceID { device.id }

    /// Only devices whose chip can lend compute (M-series) can join in v0.1.
    public var isCompatible: Bool { device.info.chip.canLendCompute }

    public var detail: String {
        trf("%@ · %@ memory", device.info.chip.name, Format.memory(device.info.physicalMemoryBytes))
    }
}

public struct PairingModel: Equatable, Sendable {
    public var knocking: [PairingRowModel]
    public var nearby: [PairingRowModel]

    public init(snapshot: OrchardSnapshot, pendingKnocks: Set<DeviceID>) {
        let others = snapshot.devices.filter { $0.id != snapshot.thisDevice }
            .sorted { $0.info.name.localizedStandardCompare($1.info.name) == .orderedAscending }

        let notCompatible = tr("Not compatible: needs an M-series chip")
        // Knocks keep their arrival order: the pop-up answers them one after another.
        knocking = snapshot.devices.filter { $0.id != snapshot.thisDevice && $0.membership == .knocking }.map { device in
            guard device.info.chip.canLendCompute else {
                return PairingRowModel(
                    device: device, status: notCompatible, isProblem: false,
                    actions: [RowAction(.decline, .decline(device.id))])
            }
            return PairingRowModel(
                device: device, status: tr("Wants to join your orchard"), isProblem: false,
                actions: [RowAction(.accept, .accept(device.id)), RowAction(.decline, .decline(device.id))])
        }
        nearby = others.filter { $0.membership == .discovered }.map { device in
            guard device.info.chip.canLendCompute else {
                return PairingRowModel(device: device, status: notCompatible, isProblem: false, actions: [])
            }
            let waiting = pendingKnocks.contains(device.id)
            let status: String?
            if !device.isReachable {
                status = tr("Out of reach")
            } else if waiting {
                status = trf("Knocked. Accept on %@ to finish.", device.info.name)
            } else {
                status = nil
            }
            return PairingRowModel(
                device: device, status: status, isProblem: !device.isReachable,
                actions: [RowAction(.knock, .knock(device.id), isEnabled: !waiting && device.isReachable)])
        }
    }

    /// Nothing seen on the network and nobody knocking.
    public var isEmpty: Bool { knocking.isEmpty && nearby.isEmpty }
}

// MARK: - Models

public struct SliceRowModel: Identifiable, Equatable, Sendable {
    public var deviceName: String
    public var kind: DeviceKind
    public var layers: Range<Int>
    public var memoryBytes: UInt64
    public var diskBytes: UInt64
    public var isReachable: Bool
    /// What this device is doing with its slice: downloading, loading, computing, ready.
    public var status: String
    public var id: String { "\(deviceName)-\(layers.lowerBound)" }
}

public struct ModelRowModel: Identifiable, Equatable, Sendable {
    public var model: ModelState
    /// Memory the whole model needs once loaded, across the orchard.
    public var neededBytes: UInt64
    /// Memory lent across the orchard.
    public var lentBytes: UInt64
    /// How much is missing, when it does not fit.
    public var shortfallBytes: UInt64?
    /// Per-device slices, when the current placement is for this model.
    public var slices: [SliceRowModel]
    public var estimatedTokensPerSecond: Double?
    /// Running, but a device holding a slice is out of reach or failed: nothing is generated.
    public var isPaused: Bool
    public var id: String { model.id }

    /// Memory a model needs: every layer, plus the extras on the first and last slices.
    public static func neededMemory(_ d: ModelDescriptor) -> UInt64 {
        UInt64(d.layerCount) * d.memoryBytesPerLayer + d.firstSliceExtraMemoryBytes
            + d.lastSliceExtraMemoryBytes
    }

    /// - Parameter failureTarget: the model the snapshot's `placementFailure` is about. The
    ///   contract does not say, so the store passes the last model the user asked for.
    public init(model: ModelState, snapshot: OrchardSnapshot, failureTarget: String?) {
        self.model = model
        let placement = snapshot.placement?.model == model.id ? snapshot.placement : nil
        // Once placed, a host out of reach still holds its slice: count what the placement's
        // hosts lend, so the fit bar does not claim the model suddenly stopped fitting.
        let hosts = Set(placement?.slices.map(\.device) ?? [])
        lentBytes = snapshot.lentMemoryBytes
            + snapshot.members.filter { !$0.isReachable && hosts.contains($0.id) }.reduce(0) { $0 + $1.lentMemoryBytes }
        isPaused = model.isRunning && snapshot.devices.contains { device in
            guard hosts.contains(device.id) else { return false }
            if !device.isReachable { return true }
            if case .failed = device.activity { return true }
            return false
        }
        if let placement {
            neededBytes = placement.slices.reduce(0) { $0 + $1.memoryBytes }
            estimatedTokensPerSecond = placement.estimatedTokensPerSecond
            slices = placement.slices.map { slice in
                let device = snapshot.devices.first { $0.id == slice.device }
                let status: String
                if let device, device.isReachable, device.activity == .idle {
                    status = model.install == .installed ? tr("Ready") : tr("Waiting")
                } else {
                    status = ActivityDisplay(
                        activity: device?.activity ?? .idle, isReachable: device?.isReachable ?? false
                    ).text
                }
                return SliceRowModel(
                    deviceName: device?.info.name ?? slice.device.rawValue,
                    kind: device?.info.kind ?? .other, layers: slice.layers,
                    memoryBytes: slice.memoryBytes, diskBytes: slice.diskBytes,
                    isReachable: device?.isReachable ?? false, status: status)
            }
        } else {
            neededBytes = Self.neededMemory(model.descriptor)
            estimatedTokensPerSecond = nil
            slices = []
        }
        if placement == nil, failureTarget == model.id,
            case .notEnoughMemory(let missing)? = snapshot.placementFailure
        {
            shortfallBytes = missing
        } else if placement == nil, neededBytes > lentBytes {
            shortfallBytes = neededBytes - lentBytes
        } else {
            shortfallBytes = nil
        }
    }

    public var fits: Bool { shortfallBytes == nil }

    /// "4-bit · text and images". The contract has no modality field: v0.1 ships a single
    /// multimodal checkpoint, so "text and images" is stated here, not read from Core.
    public var capabilityText: String {
        trf("%@-bit · text and images", String(model.descriptor.quantizationBits))
    }

    /// "40 layers · 20.2 GB download"
    public var specification: String {
        let d = model.descriptor
        return trf("%@ layers · %@ download", String(d.layerCount), Format.disk(d.totalDownloadBytes))
    }

    /// "Needs 18.8 GB of memory · the orchard lends 20 GB"
    public var memoryText: String {
        trf("Needs %@ of memory · the orchard lends %@", Format.memory(neededBytes), Format.memory(lentBytes))
    }

    public var shortfallText: String? {
        shortfallBytes.map { trf("Short by %@", Format.memory($0)) }
    }

    public var statusText: String {
        if isPaused { return tr("Paused: a device is missing") }
        if model.isRunning { return tr("Running") }
        switch model.install {
        case .notInstalled: return fits ? tr("Not installed") : tr("Does not fit yet")
        case .downloading(let f): return trf("Installing · %@", Format.percent(f))
        case .installed: return tr("Installed")
        case .failed(let message): return trf("Install failed: %@", message)
        }
    }

    public var installFraction: Double? {
        if case .downloading(let f) = model.install { return f }
        return nil
    }

    public var isProblem: Bool {
        if isPaused { return true }
        if case .failed = model.install { return true }
        return false
    }

    public var actions: [RowAction] {
        let repo = model.id
        if model.isRunning { return [RowAction(.stop, .stop)] }
        switch model.install {
        case .notInstalled:
            return [RowAction(.install, .install(model: repo), isEnabled: fits)]
        case .downloading:
            return [RowAction(.cancelInstall, .delete(model: repo))]
        case .installed:
            return [RowAction(.start, .start(model: repo), isEnabled: fits), RowAction(.delete, .delete(model: repo))]
        case .failed:
            return [RowAction(.retry, .install(model: repo), isEnabled: fits), RowAction(.delete, .delete(model: repo))]
        }
    }
}

// MARK: - API

public enum APIStatus: Equatable, Sendable {
    /// No model running and nothing served.
    case noModel
    /// A model is starting; the endpoint may not answer yet.
    case starting(modelName: String)
    /// Serving.
    case ready(endpoint: URL, modelID: String, modelName: String)
    /// A model should be running but something is wrong.
    case unavailable(reason: String)

    public init(snapshot: OrchardSnapshot) {
        guard let running = snapshot.models.first(where: { $0.isRunning }) else {
            self = .noModel
            return
        }
        let hosts = snapshot.members.filter { $0.layers != nil && $0.info.chip.canLendCompute }
        if let lost = hosts.first(where: { !$0.isReachable }) {
            self = .unavailable(reason: trf("%@ is out of reach, so the model cannot answer.", lost.info.name))
            return
        }
        for host in hosts {
            if case .failed(let message) = host.activity {
                self = .unavailable(reason: trf("%@ stopped: %@", host.info.name, message))
                return
            }
        }
        let warming = hosts.contains {
            switch $0.activity {
            case .loading, .downloading: return true
            default: return false
            }
        }
        if let server = snapshot.servedBy, server != snapshot.thisDevice, snapshot.apiEndpoint == nil {
            let name = snapshot.devices.first { $0.id == server }?.info.name ?? server.rawValue
            self = .unavailable(reason: trf("%@ serves the model on its own local address: connect from that device.", name))
            return
        }
        if warming || snapshot.isStarting || snapshot.apiEndpoint == nil {
            self = .starting(modelName: running.descriptor.displayName)
            return
        }
        self = .ready(
            endpoint: snapshot.apiEndpoint!, modelID: running.descriptor.repo,
            modelName: running.descriptor.displayName)
    }
}
