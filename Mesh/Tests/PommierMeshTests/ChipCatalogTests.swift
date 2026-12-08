import Foundation
import PommierCore
import XCTest
@testable import PommierMesh

final class ChipCatalogTests: XCTestCase {
    let gib: UInt64 = 1 << 30

    func chip(_ brand: String, memoryGiB: UInt64? = nil, cores: Int? = nil) -> Chip {
        ChipCatalog.chip(brandString: brand, modelIdentifier: nil,
                         configuration: .init(physicalMemoryBytes: memoryGiB.map { $0 * gib }, cpuCoreCount: cores))
    }

    func testParsesBrandStrings() {
        XCTAssertEqual(ChipCatalog.ChipName(parsing: "Apple M3 Max")?.marketingName, "Apple M3 Max")
        XCTAssertEqual(ChipCatalog.ChipName(parsing: "M5 Pro")?.marketingName, "Apple M5 Pro")
        XCTAssertEqual(ChipCatalog.ChipName(parsing: "Apple A15 Bionic")?.marketingName, "Apple A15")
        XCTAssertEqual(ChipCatalog.ChipName(parsing: "apple m1 ultra")?.marketingName, "Apple M1 Ultra")
        XCTAssertNil(ChipCatalog.ChipName(parsing: "Intel(R) Core(TM) i7"))
        XCTAssertNil(ChipCatalog.ChipName(parsing: "Apple M5 Turbo"))
        XCTAssertNil(ChipCatalog.ChipName(parsing: "Apple A18 Max"))
    }

    func testFixedBandwidths() {
        let expected: [String: Double] = [
            "Apple M1": 68, "Apple M1 Pro": 200, "Apple M1 Max": 400, "Apple M1 Ultra": 800,
            "Apple M2": 100, "Apple M2 Pro": 200, "Apple M2 Max": 400, "Apple M2 Ultra": 800,
            "Apple M3": 100, "Apple M3 Pro": 150, "Apple M3 Ultra": 819,
            "Apple M4": 120, "Apple M4 Pro": 273,
            "Apple M5": 153, "Apple M5 Pro": 307, "Apple M5 Ultra": 1200,
        ]
        for (name, bandwidth) in expected {
            let c = chip(name)
            XCTAssertEqual(c.memoryBandwidthGBps, bandwidth, name)
            XCTAssertTrue(c.canLendCompute, name)
            XCTAssertEqual(c.name, name)
        }
    }

    func testConfigurationRules() {
        // M3 Max: 14-core CPU → 300 GB/s, 16-core → 400; memory decides only when unambiguous.
        XCTAssertEqual(chip("Apple M3 Max", memoryGiB: 64, cores: 14).memoryBandwidthGBps, 300)
        XCTAssertEqual(chip("Apple M3 Max", memoryGiB: 64, cores: 16).memoryBandwidthGBps, 400)
        XCTAssertEqual(chip("Apple M3 Max", memoryGiB: 36).memoryBandwidthGBps, 300)
        XCTAssertEqual(chip("Apple M3 Max", memoryGiB: 128).memoryBandwidthGBps, 400)
        XCTAssertNil(chip("Apple M3 Max", memoryGiB: 64).memoryBandwidthGBps)
        XCTAssertNil(chip("Apple M3 Max").memoryBandwidthGBps)
        // M4 Max: 36 GB → 410 (32 GPU cores), 48 GB and up → 546 (40).
        XCTAssertEqual(chip("Apple M4 Max", memoryGiB: 36).memoryBandwidthGBps, 410)
        XCTAssertEqual(chip("Apple M4 Max", memoryGiB: 36).gpuCores, 32)
        XCTAssertEqual(chip("Apple M4 Max", memoryGiB: 128).memoryBandwidthGBps, 546)
        XCTAssertEqual(chip("Apple M4 Max", memoryGiB: 48).gpuCores, 40)
        XCTAssertNil(chip("Apple M4 Max").memoryBandwidthGBps)
        // M5 Max: 36 GB → 460 (32), 48–128 GB → 614 (40).
        XCTAssertEqual(chip("Apple M5 Max", memoryGiB: 36).memoryBandwidthGBps, 460)
        XCTAssertEqual(chip("Apple M5 Max", memoryGiB: 64).memoryBandwidthGBps, 614)
        XCTAssertNil(chip("Apple M5 Max").memoryBandwidthGBps)
        // M6: 153 GB/s with 16 GB, 170 with 24 or 32 GB.
        XCTAssertEqual(chip("Apple M6", memoryGiB: 16).memoryBandwidthGBps, 153)
        XCTAssertEqual(chip("Apple M6", memoryGiB: 24).memoryBandwidthGBps, 170)
        XCTAssertEqual(chip("Apple M6", memoryGiB: 32).memoryBandwidthGBps, 170)
        XCTAssertNil(chip("Apple M6").memoryBandwidthGBps)
        XCTAssertEqual(chip("Apple M6", memoryGiB: 16, cores: 12).gpuCores, 12)
        XCTAssertEqual(chip("Apple M6", memoryGiB: 16, cores: 10).gpuCores, 10)
        XCTAssertEqual(chip("Apple M2 Max", memoryGiB: 96).gpuCores, 38)
        XCTAssertEqual(chip("Apple M5 Pro", memoryGiB: 64).gpuCores, 20)
    }

    func testNeuralAcceleratorsOnlyFromM5() {
        for name in ["Apple M1", "Apple M2 Max", "Apple M3 Ultra", "Apple M4", "Apple M4 Pro"] {
            XCTAssertFalse(chip(name).hasGPUNeuralAccelerators, name)
        }
        for name in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra", "Apple M6"] {
            XCTAssertTrue(chip(name).hasGPUNeuralAccelerators, name)
        }
    }

    func testASeriesNeverLendsCompute() {
        for name in ["Apple A17 Pro", "Apple A18", "Apple A18 Pro", "Apple A19", "Apple A19 Pro", "Apple A20 Pro"] {
            XCTAssertFalse(chip(name).canLendCompute, name)
        }
        XCTAssertEqual(chip("Apple A18 Pro").memoryBandwidthGBps, 60)
        XCTAssertTrue(chip("Apple A19").hasGPUNeuralAccelerators)
        XCTAssertEqual(chip("Apple A20 Pro").gpuCores, 7)
        XCTAssertNil(chip("Apple A17 Pro").gpuCores)
    }

    func testUnknownChipsHaveNoFiguresAndDoNotLend() {
        let unknown = ChipCatalog.chip(brandString: nil, modelIdentifier: "iPad99,1")
        XCTAssertFalse(unknown.canLendCompute)
        XCTAssertNil(unknown.memoryBandwidthGBps)
        XCTAssertNil(unknown.gpuCores)
        let future = chip("Apple M9 Ultra")
        XCTAssertTrue(future.canLendCompute)
        XCTAssertNil(future.memoryBandwidthGBps)
    }

    func testIPadIdentifiers() {
        let m4 = ChipCatalog.chip(brandString: nil, modelIdentifier: "iPad16,5")
        XCTAssertEqual(m4.name, "Apple M4")
        XCTAssertEqual(m4.memoryBandwidthGBps, 120)
        XCTAssertEqual(ChipCatalog.chip(brandString: nil, modelIdentifier: "iPad14,9").name, "Apple M2")
        let mini = ChipCatalog.chip(brandString: nil, modelIdentifier: "iPad16,1")
        XCTAssertEqual(mini.name, "Apple A17 Pro")
        XCTAssertFalse(mini.canLendCompute)
        // The brand string wins over the identifier.
        XCTAssertEqual(ChipCatalog.chip(brandString: "Apple M5", modelIdentifier: "iPad16,5").name, "Apple M5")
        // iPad Air with M4 (2026): the identifier of the measured iPad.
        let air = ChipCatalog.chip(brandString: nil, modelIdentifier: "iPad16,8")
        XCTAssertEqual(air.name, "Apple M4")
        XCTAssertTrue(air.canLendCompute)
        XCTAssertEqual(air.memoryBandwidthGBps, 120)
    }

    /// The two M3 Max versions, as a real Mac reports them (sysctl brand string, physical
    /// memory in bytes, CPU core count).
    func testM3MaxVariantsFromWhatTheMacReports() {
        let small = ChipCatalog.chip(
            brandString: "Apple M3 Max", modelIdentifier: "Mac15,8",
            configuration: .init(physicalMemoryBytes: 36 << 30, cpuCoreCount: 14))
        XCTAssertEqual(small.memoryBandwidthGBps, 300)
        XCTAssertEqual(small.gpuCores, 30)
        let large = ChipCatalog.chip(
            brandString: "Apple M3 Max", modelIdentifier: "Mac15,9",
            configuration: .init(physicalMemoryBytes: 48 << 30, cpuCoreCount: 16))
        XCTAssertEqual(large.memoryBandwidthGBps, 400)
        XCTAssertEqual(large.gpuCores, 40)
    }

    func testThisMac() {
        let info = LocalDevice.info(id: DeviceID("this"), name: "Test bench")
        XCTAssertEqual(info.physicalMemoryBytes, ProcessInfo.processInfo.physicalMemory)
        XCTAssertFalse(info.modelIdentifier.isEmpty)
        XCTAssertGreaterThan(info.freeDiskBytes, 0)
        XCTAssertLessThan(info.maxLendableMemoryBytes, info.physicalMemoryBytes)
        XCTAssertTrue(info.chip.name.hasPrefix("Apple"), info.chip.name)
        XCTAssertTrue(info.osVersion.hasPrefix("macOS"), info.osVersion)
    }
}

final class LendableMemoryTests: XCTestCase {
    let gb = 1e9

    func testIPadAirM4StaysInTheSafeBudget() {
        // The OS reports about 11.9 GB; killed at about 10.2 GB; safe at about 8 to 9 GB.
        let physical = UInt64(11.9 * gb)
        let maximum = Double(LendableMemoryPolicy.maximumBytes(physicalMemoryBytes: physical, platform: .iPadOS))
        XCTAssertGreaterThanOrEqual(maximum, 8.0 * gb)
        XCTAssertLessThanOrEqual(maximum, 9.0 * gb)
        XCTAssertLessThan(maximum, 10.2 * gb - 1.0 * gb, "at least 1 GB below the kill limit")
        XCTAssertEqual(maximum / gb, 8.8, accuracy: 0.05)
        let recommended = Double(LendableMemoryPolicy.recommendedBytes(physicalMemoryBytes: physical, platform: .iPadOS))
        XCTAssertLessThanOrEqual(recommended, maximum)
        XCTAssertGreaterThanOrEqual(recommended, 8.0 * gb)
    }

    func testSixteenGigabyteMac() {
        let physical: UInt64 = 16 << 30
        let maximum = Double(LendableMemoryPolicy.maximumBytes(physicalMemoryBytes: physical, platform: .macOS))
        // Tight but working at 11.6 GB: that is the edge, not beyond.
        XCTAssertEqual(maximum / gb, 11.6, accuracy: 0.05)
        let recommended = Double(LendableMemoryPolicy.recommendedBytes(physicalMemoryBytes: physical, platform: .macOS))
        // Healthy at 9 to 10 GB.
        XCTAssertGreaterThanOrEqual(recommended, 9.0 * gb)
        XCTAssertLessThanOrEqual(recommended, 10.0 * gb)
    }

    func testLargerMacsKeepACappedReserve() {
        let m24 = LendableMemoryPolicy.maximumBytes(physicalMemoryBytes: 24 << 30, platform: .macOS)
        XCTAssertEqual(Double(m24) / gb, 17.39, accuracy: 0.05)
        let m128 = LendableMemoryPolicy.maximumBytes(physicalMemoryBytes: 128 << 30, platform: .macOS)
        XCTAssertEqual(m128, 112 << 30, "reserve capped at 16 GiB")
        // Monotonic in physical memory, never above it.
        var previous: UInt64 = 0
        for size in stride(from: UInt64(8), through: 512, by: 8) {
            for platform in [LendableMemoryPolicy.Platform.macOS, .iPadOS] {
                let value = LendableMemoryPolicy.maximumBytes(physicalMemoryBytes: size << 30, platform: platform)
                XCTAssertLessThan(value, size << 30)
                XCTAssertLessThanOrEqual(
                    LendableMemoryPolicy.recommendedBytes(physicalMemoryBytes: size << 30, platform: platform), value)
            }
            let mac = LendableMemoryPolicy.maximumBytes(physicalMemoryBytes: size << 30, platform: .macOS)
            XCTAssertGreaterThan(mac, previous)
            previous = mac
        }
    }
}
