import Foundation
import PommierCore
import PommierMesh

/// Placement as the coordinating device computes it, with the v0.1 rules on top of Mesh's
/// `PlacementPlanner`:
/// - the coordinator hosts the first slice: it is the origin, it tokenizes the prompt and runs
///   the vision tower;
/// - the origin keeps `originReserveBytes` free for images (vision tower plus encoding peak):
///   a Metal out-of-memory while encoding aborts the process, so it is prevented here rather
///   than caught later;
/// - at least two stages (the engine has no single-device path); an orchard of one device that
///   could hold the model gets `needsTwoDevices`;
/// - members the placement does not need are reported with what including them would change.
public enum OrchardPlanner {
    /// Peak memory of the vision encoder on top of its weights, measured with a 1,000-token
    /// image on the origin (about 1 GB).
    public static let imageEncodingMarginBytes: UInt64 = 1_100_000_000

    /// Memory to keep free on the origin for images: the vision tower's weights plus the
    /// encoding margin; 0 when the model directory has no vision tower.
    public static func originReserve(visionTowerBytes: UInt64) -> UInt64 {
        visionTowerBytes > 0 ? visionTowerBytes + imageEncodingMarginBytes : 0
    }

    /// The model as the pipeline runs it: whole, or (development) only its first `limit` layers.
    public static func pipelineModel(_ model: ModelDescriptor, layerLimit: Int?, diskTableOnDisk: Bool) -> ModelDescriptor {
        var d = model
        if let limit = layerLimit, limit >= 2, limit < model.layerCount {
            d.layerCount = limit
        }
        // A full local directory already holds the n-gram table: no free space needed for it.
        if diskTableOnDisk { d.diskTableBytes = 0 }
        return d
    }

    public static func makePlanner(
        coordinator: DeviceID, measured: [DevicePair: Double]
    ) -> PlacementPlanner {
        var network = NetworkCostModel()
        network.measuredRoundTripMilliseconds = measured
        var planner = PlacementPlanner(network: network)
        planner.minimumStages = 2
        planner.requiredFirstDevice = coordinator
        return planner
    }

    /// What a measured path costs per token while a model generates. A cable costs its idle
    /// ping. A wireless link costs about two and a half times its idle ping: a pair with an
    /// 8.2 ms ping ran at 72 ms per token where the ping alone predicted 58, and three devices
    /// with two 7 ms hops ran at 86 to 93 ms where it predicted 57. Without this the app
    /// announced 16 to 17 tokens/s and delivered 8 to 14.
    public static let wirelessGenerationFactor = 2.5

    public static func generationRoundTrip(_ path: LinkPath) -> Double {
        path.kind == .wired ? path.medianMilliseconds : path.medianMilliseconds * wirelessGenerationFactor
    }

    /// Memory a loaded slice takes beyond its weights (runtime buffers, caches), measured on
    /// the real app: 0.28 to 0.30 GB on a Mac for slices of 8, 14 and 20 layers, 0.57 GB on an
    /// iPad for 18 layers. Without it an iPad lending 8.8 GB was handed 9.2 GB and computed five
    /// times slower than its chip allows.
    public static func runtimeOverheadBytes(_ kind: DeviceKind) -> UInt64 {
        kind == .iPad ? 600_000_000 : 300_000_000
    }

    /// Plans `model` over `devices` (the coordinator's entry has link `.thisDevice`).
    public static func place(
        model: ModelDescriptor, devices: [DeviceState], coordinator: DeviceID,
        measured: [DevicePair: Double] = [:], originReserveBytes: UInt64 = 0
    ) -> Result<Placement, PlacementFailure> {
        var withReserve = model
        withReserve.firstSliceExtraMemoryBytes += originReserveBytes
        let devices = devices.map { device -> DeviceState in
            var device = device
            let overhead = runtimeOverheadBytes(device.info.kind)
            device.lentMemoryBytes = device.lentMemoryBytes > overhead ? device.lentMemoryBytes - overhead : 0
            return device
        }
        let planner = makePlanner(coordinator: coordinator, measured: measured)
        let candidates = Self.candidates(devices)
        guard candidates.contains(where: { $0.id == coordinator }) else {
            return .failure(.noComputeDevice)
        }
        if candidates.count < 2 {
            var alone = planner
            alone.minimumStages = 1
            switch alone.plan(model: withReserve, devices: devices) {
            case .success: return .failure(.needsTwoDevices)
            case .failure(let failure): return .failure(failure)
            }
        }
        switch planner.planDetails(model: withReserve, devices: devices) {
        case .failure(let failure):
            return .failure(failure)
        case .success(let plan):
            var placement = plan.placement
            let hosting = Set(placement.slices.map(\.device))
            placement.leftOut = candidates.filter { !hosting.contains($0.id) }.map { candidate in
                leftOut(candidate.id, base: placement, model: withReserve, devices: devices, planner: planner)
            }
            return .success(placement)
        }
    }

    /// Devices that may host layers: reachable members (and this device) whose chip computes.
    public static func candidates(_ devices: [DeviceState]) -> [DeviceState] {
        var seen = Set<DeviceID>()
        return devices.filter {
            ($0.membership == .member || $0.link == .thisDevice) && $0.isReachable && $0.info.chip.canLendCompute
                && seen.insert($0.id).inserted
        }
    }

    /// Forces `device` in by lowering, one layer at a time, what the busiest host may hold,
    /// until a placement includes it.
    static func leftOut(
        _ device: DeviceID, base: Placement, model: ModelDescriptor, devices: [DeviceState],
        planner: PlacementPlanner
    ) -> Placement.LeftOut {
        var trial = devices
        var current = base
        for _ in 0..<model.layerCount {
            guard let busiest = current.slices.filter({ $0.device != device }).max(by: { $0.layers.count < $1.layers.count }),
                busiest.layers.count > 1,
                let index = trial.firstIndex(where: { $0.id == busiest.device })
            else { break }
            let cap = busiest.memoryBytes > model.memoryBytesPerLayer ? busiest.memoryBytes - model.memoryBytesPerLayer : 0
            trial[index].lentMemoryBytes = min(trial[index].lentMemoryBytes, cap)
            guard case .success(let next) = planner.plan(model: model, devices: trial) else { break }
            current = next
            if next.slices.contains(where: { $0.device == device }) {
                var freed: UInt64 = 0
                for slice in base.slices {
                    let after = next.slices.first { $0.device == slice.device }?.memoryBytes ?? 0
                    if slice.memoryBytes > after { freed += slice.memoryBytes - after }
                }
                return Placement.LeftOut(
                    device: device, estimatedTokensPerSecondIfIncluded: next.estimatedTokensPerSecond,
                    memoryFreedBytes: freed)
            }
        }
        return Placement.LeftOut(device: device, estimatedTokensPerSecondIfIncluded: nil, memoryFreedBytes: 0)
    }
}
