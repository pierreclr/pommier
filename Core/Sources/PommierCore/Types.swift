import Foundation

/// Stable identifier of one device of the orchard (generated once per install).
public struct DeviceID: Hashable, Codable, Sendable, CustomStringConvertible {
    public var rawValue: String
    public init(_ rawValue: String) { self.rawValue = rawValue }
    public var description: String { rawValue }
}

public enum DeviceKind: String, Codable, Sendable, CaseIterable {
    case macLaptop, macDesktop, iPad, phone, other
}

/// What we know about an Apple chip. Unknown figures stay `nil`: never guess.
public struct Chip: Hashable, Codable, Sendable {
    /// Marketing name, e.g. "Apple M5", "Apple M3 Max", "Apple A18 Pro".
    public var name: String
    /// Unified-memory bandwidth in GB/s as published by Apple; it bounds generation speed.
    public var memoryBandwidthGBps: Double?
    public var gpuCores: Int?
    /// GPU neural accelerators (M5 and later): they speed up prompt reading, not generation.
    public var hasGPUNeuralAccelerators: Bool
    /// Only M-series chips lend compute; A-series devices may use the orchard without contributing.
    public var canLendCompute: Bool

    public init(
        name: String, memoryBandwidthGBps: Double? = nil, gpuCores: Int? = nil,
        hasGPUNeuralAccelerators: Bool = false, canLendCompute: Bool = true
    ) {
        self.name = name
        self.memoryBandwidthGBps = memoryBandwidthGBps
        self.gpuCores = gpuCores
        self.hasGPUNeuralAccelerators = hasGPUNeuralAccelerators
        self.canLendCompute = canLendCompute
    }
}

/// Static description of a device, as it announces itself.
public struct DeviceInfo: Hashable, Codable, Sendable, Identifiable {
    public var id: DeviceID
    /// Name chosen by its owner, e.g. "Studio Mac".
    public var name: String
    public var kind: DeviceKind
    /// Hardware identifier, e.g. "Mac16,12", "iPad16,8".
    public var modelIdentifier: String
    public var chip: Chip
    public var osVersion: String
    public var physicalMemoryBytes: UInt64
    /// Most memory this device can safely give to weights (below the OS kill limit, with margin).
    public var maxLendableMemoryBytes: UInt64
    public var freeDiskBytes: UInt64

    public init(
        id: DeviceID, name: String, kind: DeviceKind, modelIdentifier: String, chip: Chip,
        osVersion: String, physicalMemoryBytes: UInt64, maxLendableMemoryBytes: UInt64,
        freeDiskBytes: UInt64
    ) {
        self.id = id
        self.name = name
        self.kind = kind
        self.modelIdentifier = modelIdentifier
        self.chip = chip
        self.osVersion = osVersion
        self.physicalMemoryBytes = physicalMemoryBytes
        self.maxLendableMemoryBytes = maxLendableMemoryBytes
        self.freeDiskBytes = freeDiskBytes
    }
}

/// The path between this device and another one.
public enum LinkKind: String, Codable, Sendable {
    case thisDevice
    /// Cable: USB-C or Thunderbolt networking, Ethernet.
    case wired
    /// Wi-Fi through an access point.
    case wifi
    /// Direct wireless link between the two devices, without an access point (peer-to-peer
    /// Wi-Fi, the link AirDrop uses).
    case directWireless
}

/// Where a device stands in the orchard.
public enum Membership: String, Codable, Sendable {
    /// Seen on the network, not paired.
    case discovered
    /// It knocked: waiting for Accept or Decline here.
    case knocking
    /// Paired and trusted.
    case member
}

public enum DeviceActivity: Hashable, Codable, Sendable {
    case idle
    case downloading(fraction: Double)
    case loading(fraction: Double)
    /// Computing its layers; time spent per token on this device.
    case computing(millisecondsPerToken: Double)
    case failed(message: String)
}

/// Live state of one device, as shown in the orchard view.
public struct DeviceState: Hashable, Codable, Sendable, Identifiable {
    public var info: DeviceInfo
    public var membership: Membership
    public var link: LinkKind
    public var isReachable: Bool
    /// Memory its owner agreed to lend, 0...info.maxLendableMemoryBytes.
    public var lentMemoryBytes: UInt64
    /// Memory currently held by loaded weights.
    public var usedMemoryBytes: UInt64
    /// Layers it hosts for the running model, if any.
    public var layers: Range<Int>?
    public var activity: DeviceActivity
    /// Round-trip time to this device in milliseconds, when measured (median).
    public var latencyMilliseconds: Double?
    /// 95th percentile of the round trip, only once enough real token round trips were measured
    /// (pings alone do not give it).
    public var latencyP95Milliseconds: Double?
    /// Samples behind `latencyMilliseconds`.
    public var latencySampleCount: Int?

    public var id: DeviceID { info.id }

    public init(
        info: DeviceInfo, membership: Membership, link: LinkKind, isReachable: Bool = true,
        lentMemoryBytes: UInt64, usedMemoryBytes: UInt64 = 0, layers: Range<Int>? = nil,
        activity: DeviceActivity = .idle, latencyMilliseconds: Double? = nil,
        latencyP95Milliseconds: Double? = nil, latencySampleCount: Int? = nil
    ) {
        self.info = info
        self.membership = membership
        self.link = link
        self.isReachable = isReachable
        self.lentMemoryBytes = lentMemoryBytes
        self.usedMemoryBytes = usedMemoryBytes
        self.layers = layers
        self.activity = activity
        self.latencyMilliseconds = latencyMilliseconds
        self.latencyP95Milliseconds = latencyP95Milliseconds
        self.latencySampleCount = latencySampleCount
    }
}

/// A model the orchard can run, with the figures placement needs.
public struct ModelDescriptor: Hashable, Codable, Sendable, Identifiable {
    /// Hugging Face repository, e.g. "mlx-community/Qwen4-35B-A3B-4bit-text".
    public var repo: String
    public var displayName: String
    public var quantizationBits: Int
    public var layerCount: Int
    /// Memory one layer needs once loaded.
    public var memoryBytesPerLayer: UInt64
    /// Extra memory on the device hosting layer 0 (input embedding) and on the one hosting the last layer (output head).
    public var firstSliceExtraMemoryBytes: UInt64
    public var lastSliceExtraMemoryBytes: UInt64
    /// Disk-only data kept by the device hosting `diskTableLayer` (the n-gram table): not loaded in memory.
    public var diskTableBytes: UInt64
    public var diskTableLayer: Int?
    public var totalDownloadBytes: UInt64

    public var id: String { repo }

    public init(
        repo: String, displayName: String, quantizationBits: Int, layerCount: Int,
        memoryBytesPerLayer: UInt64, firstSliceExtraMemoryBytes: UInt64,
        lastSliceExtraMemoryBytes: UInt64, diskTableBytes: UInt64, diskTableLayer: Int?,
        totalDownloadBytes: UInt64
    ) {
        self.repo = repo
        self.displayName = displayName
        self.quantizationBits = quantizationBits
        self.layerCount = layerCount
        self.memoryBytesPerLayer = memoryBytesPerLayer
        self.firstSliceExtraMemoryBytes = firstSliceExtraMemoryBytes
        self.lastSliceExtraMemoryBytes = lastSliceExtraMemoryBytes
        self.diskTableBytes = diskTableBytes
        self.diskTableLayer = diskTableLayer
        self.totalDownloadBytes = totalDownloadBytes
    }
}

public enum ModelInstallState: Hashable, Codable, Sendable {
    case notInstalled
    /// Every hosting device downloads its own slice; overall fraction.
    case downloading(fraction: Double)
    case installed
    case failed(message: String)
}

public struct ModelState: Hashable, Codable, Sendable, Identifiable {
    public var descriptor: ModelDescriptor
    public var install: ModelInstallState
    /// Bytes this model occupies on THIS device.
    public var localDiskBytes: UInt64
    public var isRunning: Bool
    public var id: String { descriptor.id }

    public init(
        descriptor: ModelDescriptor, install: ModelInstallState, localDiskBytes: UInt64 = 0,
        isRunning: Bool = false
    ) {
        self.descriptor = descriptor
        self.install = install
        self.localDiskBytes = localDiskBytes
        self.isRunning = isRunning
    }
}

/// Which device hosts which contiguous range of layers, in pipeline order.
public struct Placement: Hashable, Codable, Sendable {
    public struct Slice: Hashable, Codable, Sendable {
        public var device: DeviceID
        public var layers: Range<Int>
        public var memoryBytes: UInt64
        public var diskBytes: UInt64
        public init(device: DeviceID, layers: Range<Int>, memoryBytes: UInt64, diskBytes: UInt64) {
            self.device = device
            self.layers = layers
            self.memoryBytes = memoryBytes
            self.diskBytes = diskBytes
        }
    }
    /// A member that could compute but that the placement does not need, with what including
    /// it would change (from a second planner run that forces it in).
    public struct LeftOut: Hashable, Codable, Sendable {
        public var device: DeviceID
        /// Estimated speed if it hosted layers too; `nil` when no placement can include it.
        public var estimatedTokensPerSecondIfIncluded: Double?
        /// Memory the hosting devices would hold less, in all, if it were included.
        public var memoryFreedBytes: UInt64
        public init(device: DeviceID, estimatedTokensPerSecondIfIncluded: Double?, memoryFreedBytes: UInt64) {
            self.device = device
            self.estimatedTokensPerSecondIfIncluded = estimatedTokensPerSecondIfIncluded
            self.memoryFreedBytes = memoryFreedBytes
        }
    }
    public var model: String
    public var slices: [Slice]
    /// Estimate from each chip's memory bandwidth; `nil` when a bandwidth is unknown.
    public var estimatedTokensPerSecond: Double?
    /// Members left out of this placement. Empty when every candidate hosts layers.
    public var leftOut: [LeftOut]

    public init(
        model: String, slices: [Slice], estimatedTokensPerSecond: Double? = nil, leftOut: [LeftOut] = []
    ) {
        self.model = model
        self.slices = slices
        self.estimatedTokensPerSecond = estimatedTokensPerSecond
        self.leftOut = leftOut
    }

    enum CodingKeys: String, CodingKey { case model, slices, estimatedTokensPerSecond, leftOut }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        model = try c.decode(String.self, forKey: .model)
        slices = try c.decode([Slice].self, forKey: .slices)
        estimatedTokensPerSecond = try c.decodeIfPresent(Double.self, forKey: .estimatedTokensPerSecond)
        leftOut = try c.decodeIfPresent([LeftOut].self, forKey: .leftOut) ?? []
    }
}

/// Why no placement exists.
public enum PlacementFailure: Error, Hashable, Codable, Sendable {
    /// Lent memory across the orchard is short by this many bytes.
    case notEnoughMemory(missingBytes: UInt64)
    /// No device has room on disk for the n-gram table.
    case notEnoughDisk(missingBytes: UInt64)
    case noComputeDevice
    /// One device could hold the whole model, but v0.1 needs at least two: the engine has no
    /// single-device path (one stage holding both the first and the last layers).
    case needsTwoDevices
}

public struct GenerationStats: Hashable, Codable, Sendable {
    public var tokensPerSecond: Double
    public var promptTokensPerSecond: Double?
    public var tokensGenerated: Int
    /// Network time per generated token (round trip minus compute, all hops), median of the
    /// token round trips measured since the model started.
    public var networkMedianMilliseconds: Double?
    /// Its 95th percentile, once at least a few hundred token round trips were measured.
    public var networkP95Milliseconds: Double?
    /// Token round trips behind the two figures above.
    public var networkSampleCount: Int?
    public init(
        tokensPerSecond: Double, promptTokensPerSecond: Double? = nil, tokensGenerated: Int,
        networkMedianMilliseconds: Double? = nil, networkP95Milliseconds: Double? = nil,
        networkSampleCount: Int? = nil
    ) {
        self.tokensPerSecond = tokensPerSecond
        self.promptTokensPerSecond = promptTokensPerSecond
        self.tokensGenerated = tokensGenerated
        self.networkMedianMilliseconds = networkMedianMilliseconds
        self.networkP95Milliseconds = networkP95Milliseconds
        self.networkSampleCount = networkSampleCount
    }
}

/// One hop of the ring a token travels: from a stage to the next one, then from the last stage
/// back to the first. It says how the hop is really carried, which is not always the direct
/// path between its two ends.
public struct PipelineHop: Hashable, Codable, Sendable {
    public enum Route: Hashable, Codable, Sendable {
        /// Straight from one end to the other, over this kind of link (`nil`: not known).
        case direct(LinkKind?)
        /// Through a third device that forwards the bytes: `inbound` is the link from the
        /// hop's start to that device, `outbound` the link from it to the hop's end.
        case relayed(via: DeviceID, inbound: LinkKind?, outbound: LinkKind?)
    }

    public var from: DeviceID
    public var to: DeviceID
    public var route: Route
    /// Round trip of the whole hop in milliseconds (median), relay included, when measured.
    public var latencyMilliseconds: Double?

    public init(from: DeviceID, to: DeviceID, route: Route, latencyMilliseconds: Double? = nil) {
        self.from = from
        self.to = to
        self.route = route
        self.latencyMilliseconds = latencyMilliseconds
    }
}

/// Everything the interface shows, in one value.
public struct OrchardSnapshot: Hashable, Codable, Sendable {
    public var thisDevice: DeviceID
    public var devices: [DeviceState]
    public var models: [ModelState]
    public var placement: Placement?
    public var placementFailure: PlacementFailure?
    /// Last generation, when one ran.
    public var lastGeneration: GenerationStats?
    /// Local OpenAI-compatible endpoint, when serving, e.g. http://127.0.0.1:8747/v1.
    public var apiEndpoint: URL?
    /// Devices this device knocked at that have not answered yet.
    public var knocksSent: Set<DeviceID>
    /// Set while a running model cannot answer (a hosting device is missing, or its slice is
    /// being reloaded), with the reason in plain words. `nil` otherwise.
    public var pausedReason: String?
    /// The device whose local endpoint serves the running model (the one where Start was
    /// pressed). Another device's `apiEndpoint` is `nil`: the endpoint is local to that device.
    public var servedBy: DeviceID?
    /// The model is starting: slices are being checked, downloaded or loaded before serving.
    public var isStarting: Bool
    /// The ring of the running model, hop by hop, as it is really carried (cables, Wi-Fi,
    /// relays). Empty when no model runs or when the route is not known yet.
    public var hops: [PipelineHop]

    public init(
        thisDevice: DeviceID, devices: [DeviceState], models: [ModelState] = [],
        placement: Placement? = nil, placementFailure: PlacementFailure? = nil,
        lastGeneration: GenerationStats? = nil, apiEndpoint: URL? = nil,
        knocksSent: Set<DeviceID> = [], pausedReason: String? = nil, servedBy: DeviceID? = nil,
        isStarting: Bool = false, hops: [PipelineHop] = []
    ) {
        self.thisDevice = thisDevice
        self.devices = devices
        self.models = models
        self.placement = placement
        self.placementFailure = placementFailure
        self.lastGeneration = lastGeneration
        self.apiEndpoint = apiEndpoint
        self.knocksSent = knocksSent
        self.pausedReason = pausedReason
        self.servedBy = servedBy
        self.isStarting = isStarting
        self.hops = hops
    }

    enum CodingKeys: String, CodingKey {
        case thisDevice, devices, models, placement, placementFailure, lastGeneration, apiEndpoint
        case knocksSent, pausedReason, servedBy, isStarting, hops
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        thisDevice = try c.decode(DeviceID.self, forKey: .thisDevice)
        devices = try c.decode([DeviceState].self, forKey: .devices)
        models = try c.decodeIfPresent([ModelState].self, forKey: .models) ?? []
        placement = try c.decodeIfPresent(Placement.self, forKey: .placement)
        placementFailure = try c.decodeIfPresent(PlacementFailure.self, forKey: .placementFailure)
        lastGeneration = try c.decodeIfPresent(GenerationStats.self, forKey: .lastGeneration)
        apiEndpoint = try c.decodeIfPresent(URL.self, forKey: .apiEndpoint)
        knocksSent = try c.decodeIfPresent(Set<DeviceID>.self, forKey: .knocksSent) ?? []
        pausedReason = try c.decodeIfPresent(String.self, forKey: .pausedReason)
        servedBy = try c.decodeIfPresent(DeviceID.self, forKey: .servedBy)
        isStarting = try c.decodeIfPresent(Bool.self, forKey: .isStarting) ?? false
        hops = try c.decodeIfPresent([PipelineHop].self, forKey: .hops) ?? []
    }

    public var members: [DeviceState] { devices.filter { $0.membership == .member } }
    /// Total memory lent by reachable members that can compute.
    public var lentMemoryBytes: UInt64 {
        members.filter { $0.isReachable && $0.info.chip.canLendCompute }
            .reduce(0) { $0 + $1.lentMemoryBytes }
    }
}
