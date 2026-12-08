import Foundation
import ModelStore
import PommierCore
import PommierMesh
import XCTest
@testable import PommierOrchard

final class PlanningTests: XCTestCase {
    var model: ModelDescriptor { SupportedModels.defaultModel.descriptor }

    func device(_ id: String, _ chip: Chip, lent: UInt64, link: LinkKind = .wifi, physical: UInt64 = 16 << 30) -> DeviceState {
        DeviceState(
            info: DeviceInfo(
                id: DeviceID(id), name: id, kind: .macLaptop, modelIdentifier: "Test", chip: chip, osVersion: "test",
                physicalMemoryBytes: physical, maxLendableMemoryBytes: physical, freeDiskBytes: 500_000_000_000),
            membership: .member, link: link, lentMemoryBytes: lent)
    }

    let m5 = ChipCatalog.resolve(.init(series: .m, generation: 5, tier: .base))
    let m4 = ChipCatalog.resolve(.init(series: .m, generation: 4, tier: .base))
    let m3 = ChipCatalog.resolve(.init(series: .m, generation: 3, tier: .base))
    var m3Max: Chip {
        ChipCatalog.chip(brandString: "Apple M3 Max", modelIdentifier: nil, configuration: .init(physicalMemoryBytes: 36 << 30, cpuCoreCount: 14))
    }

    func testOneDeviceThatCouldHoldEverythingIsToldToPairAnother() {
        let big = device("big-mac", m3Max, lent: 24_000_000_000, link: .thisDevice, physical: 36 << 30)
        XCTAssertEqual(m3Max.memoryBandwidthGBps, 300)
        XCTAssertEqual(OrchardPlanner.place(model: model, devices: [big], coordinator: big.id), .failure(.needsTwoDevices))
        // Too small to hold it alone: the shortfall, not the two-device rule.
        let small = device("small", m5, lent: 8_000_000_000, link: .thisDevice)
        guard case .failure(.notEnoughMemory) = OrchardPlanner.place(model: model, devices: [small], coordinator: small.id) else {
            return XCTFail("expected a memory shortfall")
        }
    }

    func testBigMacAndATabletGetTheFastestTwoDeviceSplit() throws {
        let big = device("big-mac", m3Max, lent: 24_000_000_000, link: .thisDevice, physical: 36 << 30)
        let tablet = device("tablet", m4, lent: 8_800_000_000, link: .wired, physical: 12 << 30)
        let placement = try OrchardPlanner.place(model: model, devices: [big, tablet], coordinator: big.id).get()
        XCTAssertEqual(placement.slices.count, 2)
        XCTAssertEqual(placement.slices[0].device, big.id)
        XCTAssertEqual(placement.slices[0].layers.lowerBound, 0)
        XCTAssertEqual(placement.slices[1].layers.upperBound, 40)
    }

    func testTheOriginKeepsRoomForImages() throws {
        let laptop = device("laptop", m5, lent: 11_600_000_000, link: .thisDevice)
        let tablet = device("tablet", m4, lent: 8_800_000_000, link: .wired, physical: 12 << 30)
        let third = device("third", m3, lent: 16_000_000_000, link: .wifi, physical: 24 << 30)
        let without = try OrchardPlanner.place(model: model, devices: [laptop, tablet, third], coordinator: laptop.id).get()
        let reserve = OrchardPlanner.originReserve(visionTowerBytes: SupportedModels.defaultModel.visionTowerBytes)
        XCTAssertGreaterThan(reserve, 1_900_000_000)
        let with = try OrchardPlanner.place(
            model: model, devices: [laptop, tablet, third], coordinator: laptop.id, originReserveBytes: reserve).get()
        let before = without.slices[0].layers.count
        let after = with.slices[0].layers.count
        XCTAssertLessThan(after, before, "the reservation moves layers off the origin")
        XCTAssertLessThanOrEqual(with.slices[0].memoryBytes, laptop.lentMemoryBytes)
        XCTAssertGreaterThanOrEqual(laptop.lentMemoryBytes - (with.slices[0].memoryBytes - reserve), reserve)
        XCTAssertEqual(OrchardPlanner.originReserve(visionTowerBytes: 0), 0)
    }

    func testTheCoordinatorHostsTheFirstSlice() throws {
        // The tablet presses Start: it hosts layer 0 even though the laptop is faster.
        let laptop = device("laptop", m5, lent: 12_500_000_000, link: .wired, physical: 24 << 30)
        let tablet = device("tablet", m4, lent: 8_800_000_000, link: .thisDevice, physical: 12 << 30)
        let placement = try OrchardPlanner.place(model: model, devices: [laptop, tablet], coordinator: tablet.id).get()
        XCTAssertEqual(placement.slices.first?.device, tablet.id)
    }

    func testAMemberNotNeededIsReportedWithWhatItWouldChange() throws {
        let desk = device("desk", ChipCatalog.resolve(.init(series: .m, generation: 4, tier: .pro)), lent: 18_000_000_000, link: .thisDevice, physical: 24 << 30)
        let laptop = device("laptop", m5, lent: 11_000_000_000, link: .wired)
        let tablet = device("tablet", m4, lent: 8_000_000_000, link: .wifi, physical: 12 << 30)
        let placement = try OrchardPlanner.place(model: model, devices: [desk, laptop, tablet], coordinator: desk.id).get()
        XCTAssertEqual(placement.slices.map(\.device), [desk.id, laptop.id])
        let leftOut = try XCTUnwrap(placement.leftOut.first)
        XCTAssertEqual(leftOut.device, tablet.id)
        let estimate = try XCTUnwrap(leftOut.estimatedTokensPerSecondIfIncluded)
        XCTAssertLessThan(estimate, try XCTUnwrap(placement.estimatedTokensPerSecond), "a Wi-Fi hop and a slower chip cost speed")
        XCTAssertGreaterThan(leftOut.memoryFreedBytes, 0)
    }

    func testDevelopmentPipelineUsesTheFirstLayers() {
        let partial = OrchardPlanner.pipelineModel(model, layerLimit: 6, diskTableOnDisk: true)
        XCTAssertEqual(partial.layerCount, 6)
        XCTAssertEqual(partial.diskTableBytes, 0)
        XCTAssertEqual(OrchardPlanner.pipelineModel(model, layerLimit: nil, diskTableOnDisk: false), model)
        // Three instances lending 1.6 GB each (0.3 GB of it for the runtime): two layers apiece.
        let devices = ["a", "b", "c"].enumerated().map { index, id in
            device(id, m5, lent: 1_600_000_000, link: index == 0 ? .thisDevice : .wired)
        }
        let placement = try? OrchardPlanner.place(model: partial, devices: devices, coordinator: DeviceID("a")).get()
        XCTAssertEqual(placement?.slices.map(\.layers), [0..<2, 2..<4, 4..<6])
    }
}
