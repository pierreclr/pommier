import XCTest
@testable import PommierCore

final class TypesTests: XCTestCase {
    func testSnapshotRoundTripsThroughJSON() throws {
        let chip = Chip(name: "Apple M5", memoryBandwidthGBps: 153, gpuCores: 8, hasGPUNeuralAccelerators: true)
        let info = DeviceInfo(
            id: DeviceID("a"), name: "Desk laptop", kind: .macLaptop, modelIdentifier: "Mac0,0",
            chip: chip, osVersion: "26.6", physicalMemoryBytes: 16 << 30,
            maxLendableMemoryBytes: 11 << 30, freeDiskBytes: 40 << 30)
        let state = DeviceState(
            info: info, membership: .member, link: .thisDevice, lentMemoryBytes: 10 << 30,
            layers: 0..<23, activity: .computing(millisecondsPerToken: 22))
        let snapshot = OrchardSnapshot(thisDevice: info.id, devices: [state])
        let decoded = try JSONDecoder().decode(
            OrchardSnapshot.self, from: JSONEncoder().encode(snapshot))
        XCTAssertEqual(decoded, snapshot)
        XCTAssertEqual(decoded.lentMemoryBytes, 10 << 30)
    }

    /// Snapshots and placements written before the orchard fields existed still decode.
    func testOlderJSONDecodesWithDefaults() throws {
        // An older snapshot: today's encoding without the keys added for the live orchard.
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(OrchardSnapshot(thisDevice: DeviceID("a"), devices: [])))
                as? [String: Any])
        for key in ["knocksSent", "pausedReason", "servedBy", "isStarting"] { object[key] = nil }
        let snapshot = try JSONDecoder().decode(OrchardSnapshot.self, from: JSONSerialization.data(withJSONObject: object))
        XCTAssertEqual(snapshot.thisDevice, DeviceID("a"))
        XCTAssertTrue(snapshot.knocksSent.isEmpty)
        XCTAssertNil(snapshot.pausedReason)
        XCTAssertFalse(snapshot.isStarting)

        var full = snapshot
        full.knocksSent = [DeviceID("b")]
        full.pausedReason = "b is out of reach"
        full.servedBy = DeviceID("a")
        full.isStarting = true
        full.placement = Placement(
            model: "m", slices: [],
            leftOut: [.init(device: DeviceID("c"), estimatedTokensPerSecondIfIncluded: 30, memoryFreedBytes: 1 << 30)])
        full.lastGeneration = GenerationStats(
            tokensPerSecond: 40, tokensGenerated: 12, networkMedianMilliseconds: 3, networkP95Milliseconds: nil, networkSampleCount: 12)
        XCTAssertEqual(try JSONDecoder().decode(OrchardSnapshot.self, from: JSONEncoder().encode(full)), full)

        let placement = try JSONDecoder().decode(Placement.self, from: Data(#"{"model": "m", "slices": []}"#.utf8))
        XCTAssertTrue(placement.leftOut.isEmpty)
    }
}
