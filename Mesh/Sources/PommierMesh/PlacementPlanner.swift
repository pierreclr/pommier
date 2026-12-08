import Foundation
import PommierCore

/// Time one layer takes on a chip, inversely proportional to memory bandwidth:
/// `milliseconds per layer = millisecondsPerLayerAtOneGBps / bandwidth (GB/s)`.
///
/// The constant belongs to a model (its active bytes per layer), not to a chip.
public struct SpeedCalibration: Hashable, Codable, Sendable {
    public var millisecondsPerLayerAtOneGBps: Double

    public init(millisecondsPerLayerAtOneGBps: Double) {
        self.millisecondsPerLayerAtOneGBps = millisecondsPerLayerAtOneGBps
    }

    /// Mean of `milliseconds × bandwidth` over measurements of the same model.
    public init(measurements: [(millisecondsPerLayer: Double, bandwidthGBps: Double)]) {
        precondition(!measurements.isEmpty, "at least one measurement")
        let products = measurements.map { $0.millisecondsPerLayer * $0.bandwidthGBps }
        self.init(millisecondsPerLayerAtOneGBps: products.reduce(0, +) / Double(products.count))
    }

    /// Measured on the two-device prototype with a 4-bit 35B mixture-of-experts model:
    /// 0.96 ms per layer at 153 GB/s and 1.30 ms per layer at 120 GB/s (mean product 151.4).
    public static let prototype35B4Bit = SpeedCalibration(measurements: [(0.96, 153), (1.30, 120)])

    public func millisecondsPerLayer(bandwidthGBps: Double) -> Double {
        millisecondsPerLayerAtOneGBps / bandwidthGBps
    }
}

/// Unordered pair of devices, key of measured links.
public struct DevicePair: Hashable, Codable, Sendable {
    public let a: DeviceID
    public let b: DeviceID
    public init(_ x: DeviceID, _ y: DeviceID) {
        if x.rawValue <= y.rawValue { a = x; b = y } else { a = y; b = x }
    }
}

/// Network cost of the pipeline.
///
/// Each token travels around a ring: origin → first stage → … → last stage → origin (the last
/// stage returns the token straight to the origin). One hop costs half the round-trip time of
/// its link. With the defaults, the two-device pipeline (origin hosting the first stage) costs
/// one round trip per token: 1.1 ms over a cable, 17 ms over Wi-Fi, as measured.
public struct NetworkCostModel: Hashable, Codable, Sendable {
    /// Default round trip of a cable link (USB-C or Thunderbolt), in milliseconds.
    public var wiredRoundTripMilliseconds: Double = 1.1
    /// Default round trip of a wireless link.
    public var wirelessRoundTripMilliseconds: Double = 17
    /// Default round trip of a direct wireless link (peer-to-peer Wi-Fi): 23 to 27 ms per token
    /// measured between a Mac and an iPad.
    public var directWirelessRoundTripMilliseconds: Double = 25
    /// Link assumed between two devices that are both remote from the origin and have no
    /// measurement. Two devices each cabled to the origin are not cabled to each other, so the
    /// default is wireless.
    public var remoteToRemoteLink: LinkKind = .wifi
    /// Measured round trips (median, milliseconds); they win over the defaults.
    public var measuredRoundTripMilliseconds: [DevicePair: Double] = [:]

    public init(
        wiredRoundTripMilliseconds: Double = 1.1, wirelessRoundTripMilliseconds: Double = 17,
        remoteToRemoteLink: LinkKind = .wifi, measuredRoundTripMilliseconds: [DevicePair: Double] = [:]
    ) {
        self.wiredRoundTripMilliseconds = wiredRoundTripMilliseconds
        self.wirelessRoundTripMilliseconds = wirelessRoundTripMilliseconds
        self.remoteToRemoteLink = remoteToRemoteLink
        self.measuredRoundTripMilliseconds = measuredRoundTripMilliseconds
    }

    public func defaultRoundTrip(_ link: LinkKind) -> Double {
        switch link {
        case .thisDevice: return 0
        case .wired: return wiredRoundTripMilliseconds
        case .wifi: return wirelessRoundTripMilliseconds
        case .directWireless: return directWirelessRoundTripMilliseconds
        }
    }

    /// Adds link-probe results (their median round trip).
    public mutating func record(_ measurements: [LinkMeasurement]) {
        for measurement in measurements {
            measuredRoundTripMilliseconds[DevicePair(measurement.from, measurement.to)] =
                measurement.stats.medianMilliseconds
        }
    }
}

/// A placement with the estimate behind it.
public struct PlacementPlan: Hashable, Sendable {
    public struct Stage: Hashable, Sendable {
        public var device: DeviceID
        public var layers: Range<Int>
        public var millisecondsPerLayer: Double
        public var bandwidthKnown: Bool
        public var computeMilliseconds: Double { millisecondsPerLayer * Double(layers.count) }
    }
    public var placement: Placement
    public var stages: [Stage]
    public var networkMilliseconds: Double
    /// Compute plus network, per generated token (with the conservative stand-in for unknown
    /// bandwidths, so it is always defined; `placement.estimatedTokensPerSecond` is not).
    public var millisecondsPerToken: Double
}

/// Chooses which devices host which layers.
///
/// Rules: contiguous slices in pipeline order; each slice fits its device's lent memory (layers ×
/// memoryBytesPerLayer, plus the input embedding on the first slice and the output head on the
/// last); the device hosting `diskTableLayer` has `diskTableBytes` of free disk; only reachable
/// members whose chip lends compute host layers. Goal: the fewest milliseconds per token
/// (compute + network); ties go to fewer devices, then to the origin first, then to the device
/// order (local device, then ids), so the answer is deterministic.
///
/// The search is exact: dynamic programming over (devices used, last device, layers placed),
/// about 2^n × n² × layers steps: instant for 8 devices and 100 layers. Beyond
/// `maximumDevices` candidates, only the fastest are considered.
public struct PlacementPlanner: Sendable {
    public var calibration: SpeedCalibration
    public var network: NetworkCostModel
    /// Bandwidth assumed for a chip whose bandwidth is unknown: the slowest lending chip in the
    /// table (M1, 68 GB/s). The estimate returned is then `nil`.
    public var unknownBandwidthGBps: Double
    public var maximumDevices: Int
    /// Fewest stages a placement may have. v0.1 sets 2: the engine has no single-device path,
    /// so even a device that could hold the whole model shares it with another one.
    public var minimumStages: Int = 1
    /// The device that must host the first slice (the origin, which tokenizes the prompt).
    public var requiredFirstDevice: DeviceID?

    public init(
        calibration: SpeedCalibration = .prototype35B4Bit, network: NetworkCostModel = .init(),
        unknownBandwidthGBps: Double = 68, maximumDevices: Int = 10
    ) {
        self.calibration = calibration
        self.network = network
        self.unknownBandwidthGBps = unknownBandwidthGBps
        self.maximumDevices = maximumDevices
    }

    public func plan(model: ModelDescriptor, devices: [DeviceState]) -> Result<Placement, PlacementFailure> {
        planDetails(model: model, devices: devices).map(\.placement)
    }

    // MARK: - Candidates

    struct Candidate {
        var id: DeviceID
        var isLocal: Bool
        var link: LinkKind
        var lent: UInt64
        var freeDisk: UInt64
        var millisecondsPerLayer: Double
        var bandwidthKnown: Bool
        var bandwidth: Double
        var latency: Double?
    }

    /// Reachable members (and this device) that can lend compute, in a deterministic order.
    func candidates(_ devices: [DeviceState]) -> [Candidate] {
        let eligible = devices.filter {
            ($0.membership == .member || $0.link == .thisDevice) && $0.isReachable
                && $0.info.chip.canLendCompute
        }
        var seen = Set<DeviceID>()
        var list: [Candidate] = []
        for state in eligible where seen.insert(state.id).inserted {
            let known = state.info.chip.memoryBandwidthGBps.map { $0 > 0 } ?? false
            let bandwidth = known ? state.info.chip.memoryBandwidthGBps! : unknownBandwidthGBps
            list.append(Candidate(
                id: state.id, isLocal: state.link == .thisDevice, link: state.link,
                lent: min(state.lentMemoryBytes, state.info.maxLendableMemoryBytes),
                freeDisk: state.info.freeDiskBytes,
                millisecondsPerLayer: calibration.millisecondsPerLayer(bandwidthGBps: bandwidth),
                bandwidthKnown: known, bandwidth: bandwidth, latency: state.latencyMilliseconds))
        }
        if list.count > maximumDevices {
            list.sort { ($0.isLocal ? 1 : 0, $0.bandwidth, $0.lent) > ($1.isLocal ? 1 : 0, $1.bandwidth, $1.lent) }
            list = Array(list.prefix(maximumDevices))
        }
        list.sort { ($0.isLocal ? 0 : 1, $0.id.rawValue) < ($1.isLocal ? 0 : 1, $1.id.rawValue) }
        return list
    }

    // MARK: - Network

    /// Round trip between the origin (this device) and a candidate.
    func originRoundTrip(_ c: Candidate, origin: DeviceID?) -> Double {
        if c.isLocal { return 0 }
        if let origin, let measured = network.measuredRoundTripMilliseconds[DevicePair(origin, c.id)] {
            return measured
        }
        if let latency = c.latency { return latency }
        return network.defaultRoundTrip(c.link)
    }

    func roundTrip(_ x: Candidate, _ y: Candidate, origin: DeviceID?) -> Double {
        if x.isLocal { return originRoundTrip(y, origin: origin) }
        if y.isLocal { return originRoundTrip(x, origin: origin) }
        if let measured = network.measuredRoundTripMilliseconds[DevicePair(x.id, y.id)] { return measured }
        if x.link == .thisDevice || y.link == .thisDevice { return 0 }
        return network.defaultRoundTrip(network.remoteToRemoteLink)
    }

    // MARK: - Planning

    public func planDetails(model: ModelDescriptor, devices: [DeviceState]) -> Result<PlacementPlan, PlacementFailure> {
        let all = candidates(devices)
        guard !all.isEmpty else { return .failure(.noComputeDevice) }
        let layerCount = model.layerCount
        guard layerCount > 0 else {
            let empty = Placement(model: model.repo, slices: [], estimatedTokensPerSecond: nil)
            return .success(PlacementPlan(placement: empty, stages: [], networkMilliseconds: 0, millisecondsPerToken: 0))
        }

        if minimumStages > min(all.count, layerCount) { return .failure(.needsTwoDevices) }
        if let required = requiredFirstDevice, !all.contains(where: { $0.id == required }) {
            return .failure(.noComputeDevice)
        }
        let missingMemory = Self.missingMemoryBytes(model: model, lent: all.map(\.lent))
        if missingMemory > 0 { return .failure(.notEnoughMemory(missingBytes: missingMemory)) }

        let origin = devices.first(where: { $0.link == .thisDevice })?.id
        let diskLayer = model.diskTableBytes > 0 ? model.diskTableLayer.flatMap { (0..<layerCount).contains($0) ? $0 : nil } : nil
        let diskOK = all.map { $0.freeDisk >= model.diskTableBytes }

        if let plan = search(model: model, candidates: all, origin: origin, diskLayer: diskLayer, diskOK: diskOK) {
            return .success(plan)
        }
        // Memory fits but the disk table does not: the device that would need the least extra
        // disk (among those that could host the table's layer) says how much is missing.
        var missingDisk = UInt64.max
        if let diskLayer {
            for (index, candidate) in all.enumerated() {
                let only = all.indices.map { $0 == index }
                if search(model: model, candidates: all, origin: origin, diskLayer: diskLayer, diskOK: only) != nil {
                    missingDisk = min(missingDisk, model.diskTableBytes - min(candidate.freeDisk, model.diskTableBytes))
                }
            }
        }
        if missingDisk == UInt64.max {
            // No device can host the table's layer even with unlimited disk: should not happen
            // once memory fits; report the whole table as missing.
            missingDisk = model.diskTableBytes
        }
        return .failure(.notEnoughDisk(missingBytes: missingDisk))
    }

    /// Smallest extra memory that ONE device would have to lend for the layers to fit (0 when
    /// they fit). Considers every choice of first and last device and every device receiving
    /// the extra memory; accounts for whole layers and the first/last extras.
    static func missingMemoryBytes(model: ModelDescriptor, lent: [UInt64]) -> UInt64 {
        let perLayer = model.memoryBytesPerLayer
        let total = UInt64(model.layerCount)
        if perLayer == 0 { return 0 }
        var best = UInt64.max
        let n = lent.count
        for first in 0..<n {
            for last in 0..<n {
                // Distinct first and last devices need a layer each.
                if first != last && total < 2 { continue }
                func extras(_ i: Int) -> UInt64 {
                    (i == first ? model.firstSliceExtraMemoryBytes : 0) + (i == last ? model.lastSliceExtraMemoryBytes : 0)
                }
                func capacity(_ i: Int) -> UInt64 {
                    lent[i] >= extras(i) ? (lent[i] - extras(i)) / perLayer : 0
                }
                for target in 0..<n {
                    // A device that is both first and last runs the whole model alone.
                    if first == last && target != first { continue }
                    // Every other device that can hold a layer contributes; first and last must.
                    var others: UInt64 = 0
                    var valid = true
                    for i in 0..<n where i != target && first != last {
                        let c = capacity(i)
                        if (i == first || i == last) && c == 0 { valid = false; break }
                        others += c
                    }
                    if !valid { continue }
                    let needLayers = total > others ? total - others : 0
                    // The target must host at least one layer if it is first or last.
                    let layers = max(needLayers, (target == first || target == last) ? 1 : 0)
                    let needBytes = layers * perLayer + (layers > 0 ? extras(target) : 0)
                    let missing = needBytes > lent[target] ? needBytes - lent[target] : 0
                    best = min(best, missing)
                    if best == 0 { return 0 }
                }
            }
        }
        return best
    }

    /// Exact search. `nil` when no placement satisfies memory and disk.
    func search(
        model: ModelDescriptor, candidates c: [Candidate], origin: DeviceID?, diskLayer: Int?, diskOK: [Bool]
    ) -> PlacementPlan? {
        let k = c.count
        let total = model.layerCount
        let perLayer = model.memoryBytesPerLayer
        let width = total + 1
        let stateCount = (1 << k) * k * width
        var cost = [Double](repeating: .infinity, count: stateCount)
        var previous = [Int8](repeating: -1, count: stateCount)
        var sliceStart = [Int16](repeating: 0, count: stateCount)
        func index(_ mask: Int, _ last: Int, _ j: Int) -> Int { (mask * k + last) * width + j }

        var hop = [[Double]](repeating: [Double](repeating: 0, count: k), count: k)
        for x in 0..<k { for y in 0..<k { hop[x][y] = roundTrip(c[x], c[y], origin: origin) / 2 } }
        let openHop = c.map { originRoundTrip($0, origin: origin) / 2 }

        /// Does `n` layers starting at `j` fit on device `d`?
        func fits(_ d: Int, start j: Int, count n: Int) -> Bool {
            var need = UInt64(n) * perLayer
            if j == 0 { need += model.firstSliceExtraMemoryBytes }
            if j + n == total { need += model.lastSliceExtraMemoryBytes }
            if need > c[d].lent { return false }
            if let diskLayer, j <= diskLayer, diskLayer < j + n, !diskOK[d] { return false }
            return true
        }

        for d in 0..<k where requiredFirstDevice.map({ c[d].id == $0 }) ?? true {
            for n in 1...total where fits(d, start: 0, count: n) {
                let i = index(1 << d, d, n)
                let value = openHop[d] + Double(n) * c[d].millisecondsPerLayer
                if value < cost[i] { cost[i] = value; previous[i] = -1 }
            }
        }
        for mask in 1..<(1 << k) {
            for last in 0..<k where mask & (1 << last) != 0 {
                for j in 1..<total {
                    let here = cost[index(mask, last, j)]
                    if here == .infinity { continue }
                    for next in 0..<k where mask & (1 << next) == 0 {
                        let base = here + hop[last][next]
                        let nextMask = mask | (1 << next)
                        for n in 1...(total - j) {
                            if !fits(next, start: j, count: n) {
                                // Memory only grows with n; the disk layer, once inside, stays inside.
                                break
                            }
                            let i = index(nextMask, next, j + n)
                            let value = base + Double(n) * c[next].millisecondsPerLayer
                            if value < cost[i] { cost[i] = value; previous[i] = Int8(last); sliceStart[i] = Int16(j) }
                        }
                    }
                }
            }
        }

        // Pick the best complete pipeline: cost, then fewer devices, then device order.
        struct Finished { var cost: Double; var sequence: [(device: Int, layers: Range<Int>)] }
        var best: Finished?
        for mask in 1..<(1 << k) {
            for last in 0..<k where mask & (1 << last) != 0 {
                let finalCost = cost[index(mask, last, total)]
                if finalCost == .infinity { continue }
                let totalCost = finalCost + openHop[last]  // last stage → origin
                // Rebuild the sequence by walking back.
                var sequence: [(device: Int, layers: Range<Int>)] = []
                var (m, d, j) = (mask, last, total)
                while true {
                    let i = index(m, d, j)
                    let p = Int(previous[i])
                    let start = p < 0 ? 0 : Int(sliceStart[i])
                    sequence.insert((d, start..<j), at: 0)
                    if p < 0 { break }
                    (m, d, j) = (m & ~(1 << d), p, start)
                }
                guard sequence.first?.layers.lowerBound == 0, sequence.count >= minimumStages else { continue }
                let candidate = Finished(cost: totalCost, sequence: sequence)
                if let current = best {
                    if Self.better(candidate.cost, candidate.sequence.map(\.device), than: current.cost, current.sequence.map(\.device)) {
                        best = candidate
                    }
                } else {
                    best = candidate
                }
            }
        }
        guard let best else { return nil }

        var stages: [PlacementPlan.Stage] = []
        var slices: [Placement.Slice] = []
        var compute = 0.0
        for (position, entry) in best.sequence.enumerated() {
            let candidate = c[entry.device]
            var memory = UInt64(entry.layers.count) * perLayer
            if position == 0 { memory += model.firstSliceExtraMemoryBytes }
            if position == best.sequence.count - 1 { memory += model.lastSliceExtraMemoryBytes }
            let disk: UInt64 = diskLayer.map { entry.layers.contains($0) ? model.diskTableBytes : 0 } ?? 0
            slices.append(Placement.Slice(device: candidate.id, layers: entry.layers, memoryBytes: memory, diskBytes: disk))
            stages.append(PlacementPlan.Stage(
                device: candidate.id, layers: entry.layers,
                millisecondsPerLayer: candidate.millisecondsPerLayer, bandwidthKnown: candidate.bandwidthKnown))
            compute += candidate.millisecondsPerLayer * Double(entry.layers.count)
        }
        let allKnown = stages.allSatisfy(\.bandwidthKnown)
        let perToken = best.cost
        let placement = Placement(
            model: model.repo, slices: slices,
            estimatedTokensPerSecond: allKnown && perToken > 0 ? 1000 / perToken : nil)
        return PlacementPlan(
            placement: placement, stages: stages, networkMilliseconds: perToken - compute,
            millisecondsPerToken: perToken)
    }

    static func better(_ costA: Double, _ devicesA: [Int], than costB: Double, _ devicesB: [Int]) -> Bool {
        let tolerance = 1e-9 * max(1, abs(costA), abs(costB))
        if costA < costB - tolerance { return true }
        if costA > costB + tolerance { return false }
        if devicesA.count != devicesB.count { return devicesA.count < devicesB.count }
        return devicesA.lexicographicallyPrecedes(devicesB)
    }
}
