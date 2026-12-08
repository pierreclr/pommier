import Foundation
import PommierCore
import XCTest
@testable import PommierMesh

final class PlacementPlannerTests: XCTestCase {
    let gb: UInt64 = 1_000_000_000

    /// The 4-bit 35B model of the prototype: 40 layers of 0.48 GB, 0.29 GB of extras on the
    /// first and last slices, an 11.5 GB n-gram table read from disk by the device hosting layer 1.
    var model35B: ModelDescriptor {
        ModelDescriptor(
            repo: "example/moe-35b-4bit", displayName: "MoE 35B", quantizationBits: 4, layerCount: 40,
            memoryBytesPerLayer: 480_000_000, firstSliceExtraMemoryBytes: 290_000_000,
            lastSliceExtraMemoryBytes: 290_000_000, diskTableBytes: 11_500_000_000, diskTableLayer: 1,
            totalDownloadBytes: 31_000_000_000)
    }

    func device(
        _ id: String, chip: Chip, link: LinkKind, lent: UInt64, disk: UInt64 = 100_000_000_000,
        physical: UInt64 = 64 << 30, membership: Membership = .member, reachable: Bool = true, kind: DeviceKind = .macLaptop
    ) -> DeviceState {
        let info = DeviceInfo(
            id: DeviceID(id), name: id, kind: kind, modelIdentifier: "Test0,0", chip: chip, osVersion: "test",
            physicalMemoryBytes: physical, maxLendableMemoryBytes: physical, freeDiskBytes: disk)
        return DeviceState(info: info, membership: membership, link: link, isReachable: reachable, lentMemoryBytes: lent)
    }

    var laptopM5: DeviceState {
        device("laptop-m5", chip: ChipCatalog.resolve(.init(series: .m, generation: 5, tier: .base)),
               link: .thisDevice, lent: 11_600_000_000)
    }
    var tabletM4: DeviceState {
        device("tablet-m4", chip: ChipCatalog.resolve(.init(series: .m, generation: 4, tier: .base)),
               link: .wired, lent: 8_800_000_000, physical: 12 << 30, kind: .iPad)
    }
    func laptopM3(link: LinkKind = .wifi) -> DeviceState {
        device("laptop-m3", chip: ChipCatalog.resolve(.init(series: .m, generation: 3, tier: .base)),
               link: link, lent: 16_000_000_000, physical: 24 << 30)
    }

    func layout(_ placement: Placement) -> [String] {
        placement.slices.map { "\($0.device.rawValue) \($0.layers.lowerBound)..<\($0.layers.upperBound)" }
    }

    // MARK: - Hand-checked cases

    /// The 36 GB M3 Max (14-core, 300 GB/s) holds all 40 layers alone; v0.1 still needs two
    /// stages, so with a second member the planner returns the fastest two-device split.
    func testBigMacAloneWouldHoldEverythingButTwoStagesAreRequired() throws {
        let bigMac = device(
            "big-mac", chip: ChipCatalog.chip(
                brandString: "Apple M3 Max", modelIdentifier: nil,
                configuration: .init(physicalMemoryBytes: 36 << 30, cpuCoreCount: 14)),
            link: .thisDevice, lent: 24_000_000_000, physical: 36 << 30)
        var planner = PlacementPlanner()
        // Without the rule, one stage wins.
        let single = try planner.planDetails(model: model35B, devices: [bigMac, tabletM4]).get()
        XCTAssertEqual(single.placement.slices.count, 1)
        planner.minimumStages = 2
        let plan = try planner.planDetails(model: model35B, devices: [bigMac, tabletM4]).get()
        XCTAssertEqual(plan.placement.slices.count, 2)
        XCTAssertEqual(plan.placement.slices.first?.device, bigMac.id)
        XCTAssertEqual(plan.placement.slices.last?.layers.upperBound, 40)
        // The fastest split gives the tablet a single layer: it is the slowest chip.
        XCTAssertEqual(layout(plan.placement), ["big-mac 0..<39", "tablet-m4 39..<40"])
        // Alone, it is refused plainly.
        XCTAssertEqual(planner.plan(model: model35B, devices: [bigMac]), .failure(.needsTwoDevices))
    }

    func testRequiredFirstDeviceHostsTheFirstSlice() throws {
        var planner = PlacementPlanner()
        planner.minimumStages = 2
        var tablet = tabletM4
        tablet.link = .thisDevice
        var laptop = laptopM5
        laptop.link = .wired
        planner.requiredFirstDevice = tablet.id
        let plan = try planner.planDetails(model: model35B, devices: [laptop, tablet]).get()
        XCTAssertEqual(plan.placement.slices.first?.device, tablet.id)
        planner.requiredFirstDevice = DeviceID("nobody")
        XCTAssertEqual(planner.plan(model: model35B, devices: [laptop, tablet]), .failure(.noComputeDevice))
    }

    func testRealDuoGivesTwentyThreePlusSeventeen() throws {
        let planner = PlacementPlanner()
        let plan = try planner.planDetails(model: model35B, devices: [laptopM5, tabletM4]).get()
        XCTAssertEqual(layout(plan.placement), ["laptop-m5 0..<23", "tablet-m4 23..<40"])
        let slices = plan.placement.slices
        XCTAssertEqual(slices[0].memoryBytes, 23 * 480_000_000 + 290_000_000)
        XCTAssertEqual(slices[1].memoryBytes, 17 * 480_000_000 + 290_000_000)
        XCTAssertEqual(slices[0].diskBytes, 11_500_000_000, "layer 1 is on the laptop")
        XCTAssertEqual(slices[1].diskBytes, 0)
        // 23 × 151.44/153 + 17 × 151.44/120 + one cable round trip (1.1 ms).
        let expected = 23 * 151.44 / 153 + 17 * 151.44 / 120 + 1.1
        XCTAssertEqual(plan.millisecondsPerToken, expected, accuracy: 1e-6)
        XCTAssertEqual(plan.networkMilliseconds, 1.1, accuracy: 1e-9)
        XCTAssertEqual(plan.placement.estimatedTokensPerSecond!, 1000 / expected, accuracy: 1e-6)
        XCTAssertEqual(plan.placement.estimatedTokensPerSecond!, 22.1, accuracy: 0.1)
    }

    func testTrioLeavesTheSlowLaptopOut() throws {
        let planner = PlacementPlanner()
        for link in [LinkKind.wifi, .wired] {
            let plan = try planner.planDetails(model: model35B, devices: [laptopM3(link: link), tabletM4, laptopM5]).get()
            XCTAssertEqual(layout(plan.placement), ["laptop-m5 0..<23", "tablet-m4 23..<40"], "\(link)")
        }
    }

    func testReplanWhenTheTabletDisappears() throws {
        let planner = PlacementPlanner()
        var tablet = tabletM4
        tablet.isReachable = false
        let plan = try planner.planDetails(model: model35B, devices: [laptopM5, tablet, laptopM3()]).get()
        XCTAssertEqual(layout(plan.placement), ["laptop-m5 0..<23", "laptop-m3 23..<40"])
        // 23 × 0.99 + 17 × 1.514 + one Wi-Fi round trip (17 ms).
        XCTAssertEqual(plan.networkMilliseconds, 17, accuracy: 1e-9)
    }

    func testReplanWhenLentMemoryChanges() throws {
        let planner = PlacementPlanner()
        var laptop = laptopM5
        laptop.lentMemoryBytes = 10_000_000_000  // 20 layers + extras at most
        var tablet = tabletM4
        tablet.lentMemoryBytes = 8_800_000_000
        // 20 + 17 = 37 < 40: the M3 laptop has to join.
        let plan = try planner.planDetails(model: model35B, devices: [laptop, tablet, laptopM3()]).get()
        XCTAssertEqual(plan.placement.slices.map(\.layers.count).reduce(0, +), 40)
        XCTAssertEqual(plan.placement.slices.count, 3)
        XCTAssertEqual(plan.placement.slices.first?.device, DeviceID("laptop-m5"))
    }

    func testMeasuredLatencyReplacesTheDefaults() throws {
        var planner = PlacementPlanner()
        planner.network.record([LinkMeasurement(
            from: DeviceID("laptop-m5"), to: DeviceID("tablet-m4"),
            stats: LinkStats(samples: 10, minimumMicroseconds: 500, medianMicroseconds: 700, p95Microseconds: 1200))])
        let plan = try planner.planDetails(model: model35B, devices: [laptopM5, tabletM4]).get()
        XCTAssertEqual(plan.networkMilliseconds, 0.7, accuracy: 1e-9)
        // DeviceState.latencyMilliseconds is used when no probe result exists.
        var tablet = tabletM4
        tablet.latencyMilliseconds = 19
        let fromState = try PlacementPlanner().planDetails(model: model35B, devices: [laptopM5, tablet]).get()
        XCTAssertEqual(fromState.networkMilliseconds, 19, accuracy: 1e-9)
    }

    func testDiskTableDecidesTheOrder() throws {
        var laptop = laptopM5
        laptop.info.freeDiskBytes = 1 * gb
        var tablet = tabletM4
        tablet.info.freeDiskBytes = 20 * gb
        let plan = try PlacementPlanner().planDetails(model: model35B, devices: [laptop, tablet]).get()
        XCTAssertEqual(layout(plan.placement), ["tablet-m4 0..<17", "laptop-m5 17..<40"])
        XCTAssertEqual(plan.placement.slices[0].diskBytes, 11_500_000_000)
    }

    func testFasterDeviceTakesEverythingWhenItCan() throws {
        let phone = device("phone", chip: ChipCatalog.resolve(.init(series: .a, generation: 19, tier: .pro)),
                           link: .thisDevice, lent: 6 * gb, kind: .phone)
        let max = device("studio-m5max", chip: ChipCatalog.resolve(.init(series: .m, generation: 5, tier: .max),
                                                                   configuration: .init(physicalMemoryBytes: 128 << 30)),
                         link: .wired, lent: 90 * gb, physical: 128 << 30)
        let m1 = device("old-m1", chip: ChipCatalog.resolve(.init(series: .m, generation: 1, tier: .base)),
                        link: .wired, lent: 30 * gb)
        let plan = try PlacementPlanner().planDetails(model: model35B, devices: [phone, m1, max]).get()
        XCTAssertEqual(layout(plan.placement), ["studio-m5max 0..<40"])
        // Origin → studio → origin: one cable round trip.
        XCTAssertEqual(plan.networkMilliseconds, 1.1, accuracy: 1e-9)
    }

    func testTiesGoToFewerDevices() throws {
        let planner = PlacementPlanner(network: NetworkCostModel(wiredRoundTripMilliseconds: 0, wirelessRoundTripMilliseconds: 0,
                                                                 remoteToRemoteLink: .wired))
        let chip = Chip(name: "Apple M4", memoryBandwidthGBps: 120)
        let devices = [
            device("b-twin", chip: chip, link: .wired, lent: 40 * gb),
            device("a-twin", chip: chip, link: .wired, lent: 40 * gb),
        ]
        let plan = try planner.planDetails(model: model35B, devices: devices).get()
        XCTAssertEqual(layout(plan.placement), ["a-twin 0..<40"])
    }

    func testUnknownBandwidthGivesNoEstimate() throws {
        let mystery = device("mystery", chip: Chip(name: "Apple M3 Max"), link: .thisDevice, lent: 30 * gb)
        let plan = try PlacementPlanner().planDetails(model: model35B, devices: [mystery]).get()
        XCTAssertEqual(layout(plan.placement), ["mystery 0..<40"])
        XCTAssertNil(plan.placement.estimatedTokensPerSecond)
        // Treated as the slowest lending chip (68 GB/s) when compared with known ones.
        XCTAssertEqual(plan.stages[0].millisecondsPerLayer, 151.44 / 68, accuracy: 1e-9)
        XCTAssertFalse(plan.stages[0].bandwidthKnown)
    }

    // MARK: - Failures

    func testNotEnoughMemorySaysHowManyBytes() {
        let result = PlacementPlanner().plan(model: model35B, devices: [laptopM5])
        // 40 × 0.48 + 0.58 = 19.78 GB needed, 11.6 lent.
        XCTAssertEqual(result, .failure(.notEnoughMemory(missingBytes: 8_180_000_000)))
    }

    func testWholeLayerShortfallIsExact() {
        var tablet = tabletM4
        tablet.lentMemoryBytes = 8_400_000_000  // 16 layers + head; total lent 20 GB ≥ 19.78 GB
        let result = PlacementPlanner().plan(model: model35B, devices: [laptopM5, tablet])
        // The tablet needs 17 × 0.48 + 0.29 = 8.45 GB to take the 17th layer.
        XCTAssertEqual(result, .failure(.notEnoughMemory(missingBytes: 50_000_000)))
    }

    func testNotEnoughDiskSaysHowManyBytes() {
        var laptop = laptopM5
        laptop.info.freeDiskBytes = 10 * gb
        var tablet = tabletM4
        tablet.info.freeDiskBytes = 5 * gb
        XCTAssertEqual(PlacementPlanner().plan(model: model35B, devices: [laptop, tablet]),
                       .failure(.notEnoughDisk(missingBytes: 1_500_000_000)))
    }

    func testNoComputeDevice() {
        let phone = device("phone", chip: ChipCatalog.resolve(.init(series: .a, generation: 19, tier: .base)),
                           link: .thisDevice, lent: 6 * gb, kind: .phone)
        var stranger = tabletM4
        stranger.membership = .discovered
        var gone = laptopM3()
        gone.isReachable = false
        XCTAssertEqual(PlacementPlanner().plan(model: model35B, devices: [phone, stranger, gone]),
                       .failure(.noComputeDevice))
        XCTAssertEqual(PlacementPlanner().plan(model: model35B, devices: []), .failure(.noComputeDevice))
    }

    func testLentMemoryIsCappedByTheDeviceMaximum() {
        var laptop = laptopM5
        laptop.lentMemoryBytes = 30 * gb
        laptop.info.maxLendableMemoryBytes = 11_600_000_000
        XCTAssertEqual(PlacementPlanner().plan(model: model35B, devices: [laptop]),
                       .failure(.notEnoughMemory(missingBytes: 8_180_000_000)))
    }

    // MARK: - Properties

    func testDeterministicWhateverTheInputOrder() throws {
        let devices = [laptopM5, tabletM4, laptopM3(), laptopM3(link: .wired)]
        let reference = try PlacementPlanner().plan(model: model35B, devices: devices).get()
        for _ in 0..<20 {
            XCTAssertEqual(try PlacementPlanner().plan(model: model35B, devices: devices.shuffled()).get(), reference)
        }
    }

    struct RandomCase {
        var model: ModelDescriptor
        var devices: [DeviceState]
    }

    func randomCase(_ rng: inout some RandomNumberGenerator) -> RandomCase {
        let layers = Int.random(in: 1...9, using: &rng)
        let perLayer = UInt64.random(in: 1...4, using: &rng) * 100
        let model = ModelDescriptor(
            repo: "example/random", displayName: "r", quantizationBits: 4, layerCount: layers,
            memoryBytesPerLayer: perLayer, firstSliceExtraMemoryBytes: UInt64.random(in: 0...150, using: &rng),
            lastSliceExtraMemoryBytes: UInt64.random(in: 0...150, using: &rng),
            diskTableBytes: Bool.random(using: &rng) ? 1000 : 0, diskTableLayer: Int.random(in: 0..<layers, using: &rng),
            totalDownloadBytes: 0)
        let count = Int.random(in: 1...4, using: &rng)
        let bandwidths: [Double?] = [68, 100, 120, 153, 307, nil]
        var devices: [DeviceState] = []
        for index in 0..<count {
            let chip = Chip(name: "Apple M\(index)", memoryBandwidthGBps: bandwidths.randomElement(using: &rng)!,
                            canLendCompute: Int.random(in: 0..<6, using: &rng) != 0)
            let link: LinkKind = index == 0 && Bool.random(using: &rng) ? .thisDevice : [.wired, .wifi].randomElement(using: &rng)!
            var state = device("d\(index)", chip: chip, link: link,
                               lent: UInt64.random(in: 0...(perLayer * UInt64(layers) + 300), using: &rng),
                               disk: Bool.random(using: &rng) ? 2000 : 10)
            state.isReachable = Int.random(in: 0..<8, using: &rng) != 0
            devices.append(state)
        }
        return RandomCase(model: model, devices: devices)
    }

    /// Every ordered subset and every split, priced with the planner's own cost functions.
    func bruteForce(_ planner: PlacementPlanner, _ c: RandomCase) -> Double? {
        let candidates = planner.candidates(c.devices)
        let origin = c.devices.first(where: { $0.link == .thisDevice })?.id
        let total = c.model.layerCount
        var best: Double?
        func permutations(_ items: [Int]) -> [[Int]] {
            if items.isEmpty { return [[]] }
            return items.indices.flatMap { i -> [[Int]] in
                var rest = items
                let head = rest.remove(at: i)
                return permutations(rest).map { [head] + $0 }
            }
        }
        func compositions(_ n: Int, _ parts: Int) -> [[Int]] {
            if parts == 1 { return n >= 1 ? [[n]] : [] }
            guard n >= parts else { return [] }
            return (1...(n - parts + 1)).flatMap { first in compositions(n - first, parts - 1).map { [first] + $0 } }
        }
        for mask in 1..<(1 << candidates.count) {
            let members = (0..<candidates.count).filter { mask & (1 << $0) != 0 }
            for order in permutations(members) {
                for split in compositions(total, order.count) {
                    var start = 0
                    var ok = true
                    var cost = planner.originRoundTrip(candidates[order[0]], origin: origin) / 2
                    for (position, d) in order.enumerated() {
                        let n = split[position]
                        var need = UInt64(n) * c.model.memoryBytesPerLayer
                        if position == 0 { need += c.model.firstSliceExtraMemoryBytes }
                        if position == order.count - 1 { need += c.model.lastSliceExtraMemoryBytes }
                        if need > candidates[d].lent { ok = false; break }
                        if c.model.diskTableBytes > 0, let layer = c.model.diskTableLayer, (start..<(start + n)).contains(layer),
                           candidates[d].freeDisk < c.model.diskTableBytes { ok = false; break }
                        cost += Double(n) * candidates[d].millisecondsPerLayer
                        if position > 0 { cost += planner.roundTrip(candidates[order[position - 1]], candidates[d], origin: origin) / 2 }
                        start += n
                    }
                    if !ok { continue }
                    cost += planner.originRoundTrip(candidates[order.last!], origin: origin) / 2
                    if best == nil || cost < best! { best = cost }
                }
            }
        }
        return best
    }

    func testMatchesBruteForceOnRandomCases() throws {
        var rng = SplitMix(seed: 2026)
        let planner = PlacementPlanner()
        var feasible = 0
        for round in 0..<400 {
            let c = randomCase(&rng)
            let expected = bruteForce(planner, c)
            let result = planner.planDetails(model: c.model, devices: c.devices)
            switch result {
            case .success(let plan):
                feasible += 1
                let expectedCost = try XCTUnwrap(expected, "round \(round): planner found a plan brute force did not")
                XCTAssertEqual(plan.millisecondsPerToken, expectedCost, accuracy: 1e-9, "round \(round)")
                try checkValid(plan.placement, c)
            case .failure(let failure):
                XCTAssertNil(expected, "round \(round): \(failure) but brute force found \(expected!)")
                switch failure {
                case .notEnoughMemory(let missing):
                    XCTAssertGreaterThan(missing, 0)
                    try checkMissingMemoryIsEnough(missing, c, planner)
                case .notEnoughDisk(let missing): XCTAssertGreaterThan(missing, 0)
                case .noComputeDevice: XCTAssertTrue(planner.candidates(c.devices).isEmpty)
                case .needsTwoDevices: XCTFail("round \(round): the default planner allows one stage")
                }
            }
        }
        XCTAssertGreaterThan(feasible, 50, "the generator should produce feasible cases")
    }

    /// Adding the reported bytes to some device makes the memory fit (and one byte less does not).
    func checkMissingMemoryIsEnough(_ missing: UInt64, _ c: RandomCase, _ planner: PlacementPlanner) throws {
        let ids = planner.candidates(c.devices).map(\.id)
        func fits(adding bytes: UInt64) -> Bool {
            ids.contains { id in
                var devices = c.devices
                let i = devices.firstIndex { $0.id == id }!
                devices[i].lentMemoryBytes += bytes
                devices[i].info.maxLendableMemoryBytes = UInt64.max
                devices = devices.map { var d = $0; d.info.freeDiskBytes = .max; return d }
                if case .success = planner.plan(model: c.model, devices: devices) { return true }
                return false
            }
        }
        XCTAssertTrue(fits(adding: missing), "adding \(missing) should fit")
        XCTAssertFalse(fits(adding: missing - 1), "adding \(missing - 1) should not fit")
    }

    func checkValid(_ placement: Placement, _ c: RandomCase) throws {
        var next = 0
        let byID = Dictionary(c.devices.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        XCTAssertEqual(Set(placement.slices.map(\.device)).count, placement.slices.count, "a device appears once")
        for (position, slice) in placement.slices.enumerated() {
            XCTAssertEqual(slice.layers.lowerBound, next, "contiguous")
            XCTAssertFalse(slice.layers.isEmpty)
            next = slice.layers.upperBound
            let state = try XCTUnwrap(byID[slice.device])
            XCTAssertTrue(state.isReachable && state.info.chip.canLendCompute)
            var need = UInt64(slice.layers.count) * c.model.memoryBytesPerLayer
            if position == 0 { need += c.model.firstSliceExtraMemoryBytes }
            if position == placement.slices.count - 1 { need += c.model.lastSliceExtraMemoryBytes }
            XCTAssertEqual(slice.memoryBytes, need)
            XCTAssertLessThanOrEqual(need, state.lentMemoryBytes)
            if slice.diskBytes > 0 { XCTAssertGreaterThanOrEqual(state.info.freeDiskBytes, slice.diskBytes) }
        }
        XCTAssertEqual(next, c.model.layerCount, "every layer placed")
    }

    func testEightDevicesAndAHundredLayersAreFast() throws {
        let model = ModelDescriptor(
            repo: "example/big", displayName: "big", quantizationBits: 4, layerCount: 100,
            memoryBytesPerLayer: 1_000_000_000, firstSliceExtraMemoryBytes: 2_000_000_000,
            lastSliceExtraMemoryBytes: 2_000_000_000, diskTableBytes: 0, diskTableLayer: nil, totalDownloadBytes: 0)
        let bandwidths: [Double] = [153, 120, 100, 307, 273, 68, 200, 150]
        var devices: [DeviceState] = []
        for (index, bandwidth) in bandwidths.enumerated() {
            devices.append(device("d\(index)", chip: Chip(name: "Apple M\(index)", memoryBandwidthGBps: bandwidth),
                                  link: index == 0 ? .thisDevice : (index % 2 == 0 ? .wired : .wifi),
                                  lent: 16 * gb))
        }
        let started = Date()
        let plan = try PlacementPlanner().planDetails(model: model, devices: devices).get()
        let seconds = Date().timeIntervalSince(started)
        XCTAssertEqual(plan.placement.slices.map(\.layers.count).reduce(0, +), 100)
        XCTAssertLessThan(seconds, 5, "debug build")
        print("8 devices × 100 layers planned in \(String(format: "%.3f", seconds)) s: \(layout(plan.placement))")
    }
}

/// Small seeded generator so random cases are reproducible.
struct SplitMix: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
