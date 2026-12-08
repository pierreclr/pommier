import Foundation
import PommierCore

/// Fictitious devices and models for previews, the demo and tests. Names and figures are
/// invented but plausible; none refers to a real person, place or product line-up.
public enum MockFixtures {
    static let GiB: UInt64 = 1 << 30
    static let MiB: UInt64 = 1 << 20

    // MARK: Devices

    public static let deskLaptop = DeviceInfo(
        id: DeviceID("desk-laptop"), name: "Desk laptop", kind: .macLaptop, modelIdentifier: "Mac15,12",
        chip: Chip(name: "Apple M3", memoryBandwidthGBps: 100, gpuCores: 10),
        osVersion: "26.2", physicalMemoryBytes: 16 * GiB, maxLendableMemoryBytes: 12 * GiB,
        freeDiskBytes: 112_000_000_000)

    public static let kitchenIPad = DeviceInfo(
        id: DeviceID("kitchen-ipad"), name: "Kitchen iPad", kind: .iPad, modelIdentifier: "iPad16,8",
        chip: Chip(name: "Apple M4", memoryBandwidthGBps: 120, gpuCores: 9),
        osVersion: "26.2", physicalMemoryBytes: 12 * GiB, maxLendableMemoryBytes: 10 * GiB,
        freeDiskBytes: 64_000_000_000)

    public static let studyDesktop = DeviceInfo(
        id: DeviceID("study-desktop"), name: "Study desktop", kind: .macDesktop, modelIdentifier: "Mac16,11",
        chip: Chip(name: "Apple M4 Pro", memoryBandwidthGBps: 273, gpuCores: 20),
        osVersion: "26.2", physicalMemoryBytes: 24 * GiB, maxLendableMemoryBytes: 18 * GiB,
        freeDiskBytes: 410_000_000_000)

    /// An older Mac without an M-series chip: seen on the network, not compatible.
    public static let atticDesktop = DeviceInfo(
        id: DeviceID("attic-desktop"), name: "Attic desktop", kind: .macDesktop, modelIdentifier: "Macmini8,1",
        chip: Chip(name: "Intel Core i5", memoryBandwidthGBps: nil, gpuCores: nil, canLendCompute: false),
        osVersion: "15.7", physicalMemoryBytes: 16 * GiB, maxLendableMemoryBytes: 0,
        freeDiskBytes: 90_000_000_000)

    public static let travelLaptop = DeviceInfo(
        id: DeviceID("travel-laptop"), name: "Travel laptop", kind: .macLaptop, modelIdentifier: "Mac14,2",
        chip: Chip(name: "Apple M2", memoryBandwidthGBps: 100, gpuCores: 8),
        osVersion: "26.1", physicalMemoryBytes: 8 * GiB, maxLendableMemoryBytes: 9 * GiB / 2,
        freeDiskBytes: 38_000_000_000)

    public static let livingRoomIPad = DeviceInfo(
        id: DeviceID("living-room-ipad"), name: "Living-room iPad", kind: .iPad, modelIdentifier: "iPad13,16",
        chip: Chip(name: "Apple M1", memoryBandwidthGBps: 68, gpuCores: 8),
        osVersion: "26.0", physicalMemoryBytes: 8 * GiB, maxLendableMemoryBytes: 5 * GiB,
        freeDiskBytes: 22_000_000_000)

    // MARK: The supported model

    /// v0.1 runs exactly one checkpoint: the 4-bit multimodal one. The repository is a
    /// placeholder; sizes are plausible figures for a 35B mixture-of-experts model, not
    /// measurements (about 17.6 GB of memory in all).
    public static let qwen4bit = qwen(bits: 4, perLayerMiB: 420, extraMiB: 620, download: 20_180_000_000)

    private static func qwen(bits: Int, perLayerMiB: UInt64, extraMiB: UInt64, download: UInt64) -> ModelDescriptor {
        ModelDescriptor(
            repo: "example/qwen4-35b-a3b-\(bits)bit", displayName: "Qwen4-35B-A3B", quantizationBits: bits,
            layerCount: 40, memoryBytesPerLayer: perLayerMiB * MiB, firstSliceExtraMemoryBytes: extraMiB * MiB,
            lastSliceExtraMemoryBytes: extraMiB * MiB, diskTableBytes: 0, diskTableLayer: nil,
            totalDownloadBytes: download)
    }

    public static let localEndpoint = URL(string: "http://127.0.0.1:8747/v1")!
}

/// A simple stand-in for the real placement: contiguous slices proportional to lent memory.
enum MockPlacer {
    static func place(_ model: ModelDescriptor, on devices: [DeviceState]) -> Result<Placement, PlacementFailure> {
        let hosts = devices.filter {
            $0.membership == .member && $0.isReachable && $0.info.chip.canLendCompute && $0.lentMemoryBytes > 0
        }
        guard !hosts.isEmpty else { return .failure(.noComputeDevice) }
        let needed = ModelRowModel.neededMemory(model)
        let lent = hosts.reduce(0) { $0 + $1.lentMemoryBytes }
        guard needed <= lent else { return .failure(.notEnoughMemory(missingBytes: needed - lent)) }

        var slices: [Placement.Slice] = []
        var start = 0
        var cumulative: UInt64 = 0
        for (index, host) in hosts.enumerated() {
            cumulative += host.lentMemoryBytes
            let end = index == hosts.count - 1
                ? model.layerCount
                : Int((Double(model.layerCount) * Double(cumulative) / Double(lent)).rounded())
            guard end > start else { continue }
            var memory = UInt64(end - start) * model.memoryBytesPerLayer
            if start == 0 { memory += model.firstSliceExtraMemoryBytes }
            if end == model.layerCount { memory += model.lastSliceExtraMemoryBytes }
            if memory > host.lentMemoryBytes {
                return .failure(.notEnoughMemory(missingBytes: memory - host.lentMemoryBytes))
            }
            let disk = model.totalDownloadBytes * UInt64(end - start) / UInt64(model.layerCount)
            slices.append(Placement.Slice(device: host.id, layers: start..<end, memoryBytes: memory, diskBytes: disk))
            start = end
        }
        // Rough speed: each layer costs time inversely to the chip's bandwidth, plus each hop.
        var milliseconds = 0.0
        for slice in slices {
            guard let host = hosts.first(where: { $0.id == slice.device }) else { continue }
            milliseconds += sliceMilliseconds(layers: slice.layers.count, host: host)
            milliseconds += host.latencyMilliseconds ?? 0
        }
        let estimate = milliseconds > 0 ? 1000 / milliseconds : nil
        return .success(Placement(model: model.repo, slices: slices, estimatedTokensPerSecond: estimate))
    }

    static func sliceMilliseconds(layers: Int, host: DeviceState) -> Double {
        let bandwidth = host.info.chip.memoryBandwidthGBps ?? 100
        return Double(layers) * 0.95 * 100 / bandwidth
    }
}
