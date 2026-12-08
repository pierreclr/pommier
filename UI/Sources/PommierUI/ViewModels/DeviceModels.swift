import Foundation
import PommierCore

/// The three parts of a device's memory: held by weights, lent but still free, not lent.
public struct MemoryBarModel: Equatable, Sendable {
    public enum Kind: Equatable, Sendable { case used, lentFree, notLent }
    public struct Segment: Equatable, Sendable {
        public var kind: Kind
        public var bytes: UInt64
        /// Share of the device's total memory, 0...1.
        public var fraction: Double
    }

    public let total: UInt64
    public let lent: UInt64
    public let used: UInt64

    /// Values are clamped so the segments always add up to `total`.
    public init(total: UInt64, lent: UInt64, used: UInt64) {
        self.total = total
        self.lent = min(lent, total)
        self.used = min(used, total)
    }

    public init(device: DeviceState) {
        self.init(
            total: device.info.physicalMemoryBytes, lent: device.lentMemoryBytes,
            used: device.usedMemoryBytes)
    }

    public var segments: [Segment] {
        let lentFree = lent > used ? lent - used : 0
        let notLent = total - max(lent, used)
        func segment(_ kind: Kind, _ bytes: UInt64) -> Segment {
            Segment(kind: kind, bytes: bytes, fraction: total == 0 ? 0 : Double(bytes) / Double(total))
        }
        return [segment(.used, used), segment(.lentFree, lentFree), segment(.notLent, notLent)]
    }
}

/// How a device's current activity reads.
public struct ActivityDisplay: Equatable, Sendable {
    public enum Tone: Equatable, Sendable {
        /// Nothing happening.
        case quiet
        /// Data moving: download or load, with a fraction.
        case progress
        /// Computing tokens.
        case live
        /// Failed or out of reach.
        case problem
    }

    public var tone: Tone
    public var text: String
    public var fraction: Double?
    /// SF Symbol shown before the text, so the state never relies on colour alone.
    public var symbol: String

    public init(activity: DeviceActivity, isReachable: Bool) {
        guard isReachable else {
            self.init(tone: .problem, text: tr("Out of reach"), fraction: nil, symbol: "wifi.slash")
            return
        }
        switch activity {
        case .idle:
            self.init(tone: .quiet, text: tr("Idle"), fraction: nil, symbol: "moon.zzz")
        case .downloading(let fraction):
            self.init(
                tone: .progress, text: trf("Downloading its part · %@", Format.percent(fraction)),
                fraction: fraction, symbol: "arrow.down.circle")
        case .loading(let fraction):
            self.init(
                tone: .progress, text: trf("Loading into memory · %@", Format.percent(fraction)),
                fraction: fraction, symbol: "memorychip")
        case .computing(let ms):
            self.init(
                tone: .live, text: trf("Computing · %@ per token", Format.milliseconds(ms)),
                fraction: nil, symbol: "waveform.path")
        case .failed(let message):
            self.init(
                tone: .problem, text: trf("Stopped: %@", message), fraction: nil,
                symbol: "exclamationmark.triangle")
        }
    }

    init(tone: Tone, text: String, fraction: Double?, symbol: String) {
        self.tone = tone
        self.text = text
        self.fraction = fraction
        self.symbol = symbol
    }
}

/// Everything one device card shows.
public struct DeviceCardModel: Identifiable, Equatable, Sendable {
    public var id: DeviceID { state.id }
    public let state: DeviceState
    public let isThisDevice: Bool
    /// Total layers of the model this device hosts a slice of, when known.
    public let totalLayers: Int?
    /// A model is placed, this member could compute and answers, yet the placement gives it
    /// nothing: Core judged it not needed.
    public let isLeftOut: Bool

    public init(state: DeviceState, snapshot: OrchardSnapshot) {
        self.state = state
        self.isThisDevice = state.id == snapshot.thisDevice
        if let placement = snapshot.placement,
            let model = snapshot.models.first(where: { $0.id == placement.model })
        {
            totalLayers = model.descriptor.layerCount
        } else {
            totalLayers = nil
        }
        leftOut = snapshot.placement?.leftOut.first { $0.device == state.id }
        isLeftOut = snapshot.placement.map { placement in
            state.membership == .member && state.isReachable && state.info.chip.canLendCompute
                && !placement.slices.contains { $0.device == state.id }
        } ?? false
    }

    public var name: String { state.info.name }
    public var contributes: Bool { state.info.chip.canLendCompute }

    /// "Apple M4 · 16 GB memory"
    public var specification: String {
        trf("%@ · %@ memory", state.info.chip.name, Format.memory(state.info.physicalMemoryBytes))
    }

    /// "This device", "Cable · 0.6 ms", "Wi-Fi · 4.2 ms".
    public var linkText: String {
        let kind: String
        switch state.link {
        case .thisDevice: return tr("This device")
        case .wired: kind = tr("Cable")
        case .wifi: kind = tr("Wi-Fi")
        case .directWireless: kind = tr("Direct wireless")
        }
        guard let latency = state.latencyMilliseconds, state.isReachable else { return kind }
        if let p95 = state.latencyP95Milliseconds {
            return trf("%@ · %@ (95%% under %@)", kind, Format.milliseconds(latency), Format.milliseconds(p95))
        }
        return trf("%@ · %@", kind, Format.milliseconds(latency))
    }

    public var linkSymbol: String {
        switch state.link {
        case .thisDevice: return "location"
        case .wired: return "cable.connector"
        case .wifi: return state.isReachable ? "wifi" : "wifi.slash"
        case .directWireless: return state.isReachable ? "antenna.radiowaves.left.and.right" : "wifi.slash"
        }
    }

    /// "Layers 0 to 22 of 40", or a sentence for devices that host nothing.
    ///
    /// For a member left out, the placement may say what including it would change.
    public let leftOut: Placement.LeftOut?

    public var layersText: String {
        if isLeftOut {
            if let leftOut, let speed = leftOut.estimatedTokensPerSecondIfIncluded {
                return trf(
                    "Not needed. With it: %@, and %@ freed on the others",
                    Format.tokensPerSecond(speed), Format.memory(leftOut.memoryFreedBytes))
            }
            return tr("Not needed for this model")
        }
        guard let layers = state.layers, !layers.isEmpty else { return tr("Hosts no layers") }
        return Format.layers(layers, of: totalLayers)
    }

    public var activity: ActivityDisplay {
        ActivityDisplay(activity: state.activity, isReachable: state.isReachable)
    }

    public var memoryBar: MemoryBarModel { MemoryBarModel(device: state) }

    /// The lend control, only on this device and only if it can compute.
    public var lendControl: LendControlModel? {
        guard isThisDevice, contributes else { return nil }
        return LendControlModel(device: state)
    }

    /// A member other than this device can be removed from the orchard.
    public var actions: [RowAction] {
        isThisDevice || state.membership != .member ? [] : [RowAction(.remove, .remove(state.id))]
    }

    /// One sentence for VoiceOver summarizing the card.
    public var accessibilitySummary: String {
        [name, state.info.kind.localizedName, specification, linkText, layersText, activity.text]
            .joined(separator: ", ")
    }
}

/// The slider that sets how much memory this device lends.
public struct LendControlModel: Equatable, Sendable {
    public enum Zone: Equatable, Sendable { case recommended, aboveRecommended }

    /// Share of the maximum the interface recommends: above it, the device's own apps may run
    /// short of memory. The contract only gives a hard maximum, so this is a UI choice.
    public static let recommendedShare = 0.85
    /// Slider step: half a gigabyte.
    public static let step: UInt64 = 512 << 20

    public let maximum: UInt64
    public let current: UInt64
    public let physical: UInt64

    public init(maximum: UInt64, current: UInt64, physical: UInt64) {
        self.maximum = maximum
        self.current = min(current, maximum)
        self.physical = physical
    }

    public init(device: DeviceState) {
        self.init(
            maximum: device.info.maxLendableMemoryBytes, current: device.lentMemoryBytes,
            physical: device.info.physicalMemoryBytes)
    }

    /// Upper end of the recommended zone, on a step.
    public var recommendedMaximum: UInt64 {
        let raw = UInt64(Double(maximum) * Self.recommendedShare)
        return raw / Self.step * Self.step
    }

    /// Rounds a requested amount to the nearest step and keeps it within 0...maximum.
    public func clamped(_ bytes: Double) -> UInt64 {
        guard bytes.isFinite, bytes > 0 else { return 0 }
        let steps = (bytes / Double(Self.step)).rounded()
        let rounded = UInt64(steps) * Self.step
        return min(rounded, maximum)
    }

    public func zone(for bytes: UInt64) -> Zone {
        bytes <= recommendedMaximum ? .recommended : .aboveRecommended
    }

    /// One step more or less, clamped.
    public func stepped(_ bytes: UInt64, by delta: Int) -> UInt64 {
        let target = Double(bytes) + Double(delta) * Double(Self.step)
        return clamped(target)
    }

    /// "Lending 10 GB of up to 11.5 GB"
    public func valueText(_ bytes: UInt64) -> String {
        trf("Lending %@ of up to %@", Format.memory(bytes), Format.memory(maximum))
    }

    public func zoneText(_ bytes: UInt64) -> String {
        switch zone(for: bytes) {
        case .recommended: return tr("Within the recommended range")
        case .aboveRecommended: return tr("Above the recommended range: your apps may run short of memory")
        }
    }
}
