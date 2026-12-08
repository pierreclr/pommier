import Foundation
import Network
import PommierCore
import XCTest
@testable import PommierMesh

final class DiscoveryTests: XCTestCase {
    func testTXTRecordRoundTrip() {
        let ad = ServiceAdvertisement(device: DeviceID("tablet-7f3a"), name: "Kitchen tablet", kind: .iPad)
        XCTAssertEqual(ad.txtEntries, ["id": "tablet-7f3a", "name": "Kitchen tablet", "kind": "iPad", "pv": "\(WireProtocol.version)"])
        XCTAssertEqual(ServiceAdvertisement(txtEntries: ad.txtEntries), ad)
        XCTAssertEqual(ServiceAdvertisement(txtEntries: ad.txtRecord().dictionary), ad)
        XCTAssertNil(ServiceAdvertisement(txtEntries: ["name": "x", "pv": "1"]))
        XCTAssertNil(ServiceAdvertisement(txtEntries: ["id": "x", "pv": "one"]))
        XCTAssertEqual(ServiceAdvertisement(txtEntries: ["id": "x", "pv": "1", "kind": "toaster"])?.kind, .other)
        let long = ServiceAdvertisement(device: DeviceID(String(repeating: "é", count: 300)), name: "n", kind: .other)
        XCTAssertLessThanOrEqual(long.serviceName.utf8.count, 63)
        XCTAssertLessThanOrEqual(long.txtEntries["id"]!.utf8.count, 200)
    }

    /// Advertises a node and finds it with a browser on the same machine, then runs a pipeline
    /// through the Bonjour name. Needs mDNS on this machine (no other device involved).
    func testNodeIsDiscoveredAndReachableByItsServiceName() async throws {
        let nodeID = DeviceID("node-bonjour-\(UInt32.random(in: 0...UInt32.max))")
        let originID = DeviceID("origin-desk")
        let ad = ServiceAdvertisement(device: nodeID, name: "Test node", kind: .macDesktop)
        let node = PipelineNode(
            configuration: .init(device: nodeID, advertisement: ad),
            authorizer: MemberListAuthorizer(members: [originID])
        ) { FakeRunner.make(layers: 4..<10, isLast: true) }
        try await node.start()

        let browser = MeshBrowser(excluding: originID)
        let found: DiscoveredPeer? = await withTaskGroup(of: DiscoveredPeer?.self) { group in
            group.addTask {
                for await peers in browser.peers() {
                    if let peer = peers.first(where: { $0.id == nodeID }) { return peer }
                }
                return nil
            }
            group.addTask {
                try? await Task.sleep(nanoseconds: 15_000_000_000)
                return nil
            }
            let first = await group.next() ?? nil
            group.cancelAll()
            browser.stop()
            return first
        }
        let peer = try XCTUnwrap(found, "the advertised node was not discovered within 15 s")
        XCTAssertEqual(peer.advertisement, ad)
        XCTAssertTrue(peer.isCompatible)

        let origin = PipelineOrigin(
            configuration: .init(device: originID, modelRepo: "example/fake-model", modelRevision: "r1", stateWidth: 8,
                                 stateDType: .float32,
                                 route: [RouteHop(device: nodeID, layers: 4..<10, address: peer.address)]),
            authorizer: MemberListAuthorizer(members: [nodeID]),
            localRunner: { FakeRunner.make(layers: 0..<4, isLast: false) })
        try await origin.connect()
        let report = try await origin.generate(prompt: [1, 2, 3], maxTokens: 5)
        XCTAssertEqual(report.tokens, try referenceTokens(layers: 10, prompt: [1, 2, 3], maxTokens: 5))
        await origin.shutdown()
        await node.stop()
    }
}
