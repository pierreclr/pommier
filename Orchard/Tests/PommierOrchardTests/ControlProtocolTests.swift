import Foundation
import PommierCore
import XCTest
@testable import PommierOrchard

final class ControlProtocolTests: XCTestCase {
    func description(_ id: String) -> DeviceDescription {
        DeviceDescription(
            info: DeviceInfo(
                id: DeviceID(id), name: "Desk laptop", kind: .macLaptop, modelIdentifier: "Mac16,12",
                chip: Chip(name: "Apple M5", memoryBandwidthGBps: 153), osVersion: "macOS 26.2",
                physicalMemoryBytes: 16 << 30, maxLendableMemoryBytes: 11 << 30, freeDiskBytes: 1 << 40),
            lentMemoryBytes: 10 << 30,
            installs: [InstalledModel(repo: "example/model", layers: [0..<23], bytesOnDisk: 12, identity: "qwen4_moe:ab")])
    }

    func testEveryMessageRoundTrips() throws {
        let spec = StageSpec(repo: "example/model", layers: 2..<4, finalStage: true, identity: "qwen4_moe:ab", modelLayerCount: 40, peerToPeer: false)
        let messages: [ControlMessage] = [
            .describe, .description(description("a")), .knock(description("a")),
            .knockAnswer(accepted: true, description("b")), .remove, .introduce(description("c")), .forget(DeviceID("c")),
            .report(StateReport(
                description: description("a"), usedMemoryBytes: 3, download: DownloadStatus(repo: "r", layers: 0..<2, fraction: 0.5),
                stage: .loaded(spec, memoryBytes: 9), activity: .computing(millisecondsPerToken: 21),
                millisecondsPerToken: 21, paths: [DeviceID("b"): LinkPath(kind: .directWireless, medianMilliseconds: 7, samples: 10)],
                // Dates travel at millisecond precision.
                sentAt: Date(timeIntervalSince1970: 1_800_000_000.25))),
            .command(.assign(SliceAssignment(repo: "r", layers: 0..<2, modelLayerCount: 40))), .command(.load(spec)),
            .command(.load(StageSpec(
                repo: "example/model", layers: 18..<31, finalStage: false, identity: "qwen4_moe:ab", modelLayerCount: 40,
                peerToPeer: false, visionHost: DeviceID("b")))),
            .command(.unload), .command(.delete(repo: "r")), .measure(peers: [DeviceID("x")]),
            .measurements([DeviceID("x"): LinkPath(kind: .wired, medianMilliseconds: 1.1, p95Milliseconds: 2, samples: 400)]),
            .ping, .pong, .ok, .refused(code: .notMember, message: "no"),
        ]
        for message in messages {
            let envelope = ControlEnvelope(sender: DeviceID("a"), message: message)
            XCTAssertEqual(try ControlCodec.decode(frame: try ControlCodec.encode(envelope)), envelope)
        }
    }

    func testAStageSpecWithoutAVisionHostDecodesAsBefore() throws {
        // What a build from before the vision host sends: no key, so the origin encodes.
        let old = #"{"repo":"example/model","layers":[2,4],"finalStage":false,"identity":"i","modelLayerCount":40,"peerToPeer":true}"#
        let spec = try JSONDecoder().decode(StageSpec.self, from: Data(old.utf8))
        XCTAssertNil(spec.visionHost)
        XCTAssertEqual(spec.layers, 2..<4)
        var hosted = spec
        hosted.visionHost = DeviceID("b")
        XCTAssertNotEqual(hosted, spec, "a stage loaded without the tower does not pass for one loaded with it")
        XCTAssertEqual(try JSONDecoder().decode(StageSpec.self, from: try JSONEncoder().encode(hosted)), hosted)
    }

    func testFramesAreCheckedFromTheirHeader() throws {
        let frame = try ControlCodec.encode(ControlEnvelope(sender: DeviceID("a"), message: .ping))
        XCTAssertEqual(Array(frame.prefix(4)), ControlProtocol.magic)
        // Too large: refused from the header alone.
        var header = Data(ControlProtocol.magic) + Data([1, 0])
        withUnsafeBytes(of: UInt32(ControlProtocol.maxPayloadBytes + 1).littleEndian) { header.append(contentsOf: $0) }
        XCTAssertThrowsError(try ControlCodec.payloadLength(header: header)) {
            XCTAssertEqual($0 as? ControlError, .frameTooLarge(ControlProtocol.maxPayloadBytes + 1))
        }
        // Another protocol version.
        var other = frame.prefix(ControlProtocol.headerBytes)
        other[4] = 9
        XCTAssertThrowsError(try ControlCodec.payloadLength(header: Data(other))) {
            XCTAssertEqual($0 as? ControlError, .unsupportedVersion(9))
        }
        // A stranger.
        var stranger = frame.prefix(ControlProtocol.headerBytes)
        stranger[0] = 0x47
        XCTAssertThrowsError(try ControlCodec.payloadLength(header: Data(stranger))) {
            XCTAssertEqual($0 as? ControlError, .badMagic)
        }
        // Garbage payload.
        XCTAssertThrowsError(try ControlCodec.decode(payload: Data("{".utf8)))
    }

    func testOnlyDescribeKnockAndAnswersComeFromStrangers() {
        XCTAssertTrue(ControlMessage.describe.allowedFromStrangers)
        XCTAssertTrue(ControlMessage.knock(description("a")).allowedFromStrangers)
        XCTAssertFalse(ControlMessage.report(StateReport(description: description("a"))).allowedFromStrangers)
        XCTAssertFalse(ControlMessage.command(.unload).allowedFromStrangers)
        XCTAssertFalse(ControlMessage.introduce(description("a")).allowedFromStrangers)
    }

    func testModelIdentityIgnoresTheVisionTower() throws {
        let text = """
            {"model_type": "qwen4_moe", "language_model_only": true, "architectures": ["X"],
             "text_config": {"num_hidden_layers": 40, "hidden_size": 2048}, "quantization": {"bits": 4, "group_size": 64}}
            """
        let vision = """
            {"model_type": "qwen4_moe", "language_model_only": false, "architectures": ["Y"],
             "quantization": {"group_size": 64, "bits": 4},
             "text_config": {"hidden_size": 2048, "num_hidden_layers": 40}, "vision_config": {"depth": 27}}
            """
        let other = text.replacingOccurrences(of: "\"hidden_size\": 2048", with: "\"hidden_size\": 4096")
        let a = try ModelIdentity.identity(configJSON: Data(text.utf8))
        XCTAssertEqual(a, try ModelIdentity.identity(configJSON: Data(vision.utf8)))
        XCTAssertNotEqual(a, try ModelIdentity.identity(configJSON: Data(other.utf8)))
        XCTAssertTrue(a.hasPrefix("qwen4_moe:"))
        XCTAssertEqual(ModelIdentity.wireNames(a).repo, "qwen4_moe")
    }

    /// The two real configurations, when present under POMMIER_TEST_MODELS_DIR: the text-only twin and the
    /// multimodal one share their identity.
    func testRealTwinsShareTheirIdentity() throws {
        guard let root = ProcessInfo.processInfo.environment["POMMIER_TEST_MODELS_DIR"] else {
            throw XCTSkip("set POMMIER_TEST_MODELS_DIR to a folder holding both model directories")
        }
        let base = URL(fileURLWithPath: root, isDirectory: true)
        let text = base.appendingPathComponent("Qwen4-35B-A3B-4bit-text")
        let vision = base.appendingPathComponent("Qwen4-35B-A3B-4bit-vision")
        guard FileManager.default.fileExists(atPath: vision.appendingPathComponent("config.json").path),
            FileManager.default.fileExists(atPath: text.appendingPathComponent("config.json").path)
        else { throw XCTSkip("model directories not on this machine") }
        XCTAssertEqual(try ModelIdentity.identity(directory: text), try ModelIdentity.identity(directory: vision))
    }

    func testRoundTripStatisticsNeedEnoughSamplesForTheTail() {
        let few = RoundTrips([1, 2, 3, 4, 100])
        XCTAssertEqual(few.median, 3)
        XCTAssertNil(few.p95)
        let many = RoundTrips((1...400).map(Double.init))
        XCTAssertEqual(many.median, 200)
        XCTAssertEqual(many.p95, 380)
    }

    func testPlanOrdering() {
        let placement = Placement(model: "m", slices: [])
        let older = OrchardPlan(
            model: "m", coordinator: DeviceID("a"), placement: placement, goal: .installed, phase: .installed,
            pipelineLayerCount: 40, modelLayerCount: 40, finalStageShortcut: false, identity: "i", peerToPeer: false,
            revision: 5, updatedAt: Date(timeIntervalSince1970: 100))
        var newer = older
        newer.updatedAt = Date(timeIntervalSince1970: 200)
        newer.revision = 1
        XCTAssertTrue(older.isSuperseded(by: newer))
        XCTAssertFalse(newer.isSuperseded(by: older))
    }

    func testAPlanFromABuildWithoutHopsStillDecodes() throws {
        var plan = OrchardPlan(
            model: "m", coordinator: DeviceID("a"), placement: Placement(model: "m", slices: []), goal: .serving,
            phase: .serving, pipelineLayerCount: 40, modelLayerCount: 40, finalStageShortcut: false, identity: "i",
            peerToPeer: false)
        plan.hops = [
            PipelineHop(
                from: DeviceID("b"), to: DeviceID("c"), route: .relayed(via: DeviceID("a"), inbound: .wired, outbound: .wired),
                latencyMilliseconds: 1.1)
        ]
        let data = try JSONEncoder().encode(plan)
        XCTAssertEqual(try JSONDecoder().decode(OrchardPlan.self, from: data), plan)
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        object["hops"] = nil
        let older = try JSONDecoder().decode(OrchardPlan.self, from: JSONSerialization.data(withJSONObject: object))
        XCTAssertNil(older.hops)
    }

    func testFixedPeerAddressesParse() {
        let peers = StaticPeer.parse("dev-b@127.0.0.1:47002:47102, dev-c@127.0.0.1:47003:47103,broken, x@h:1")
        XCTAssertEqual(peers, [
            StaticPeer(id: DeviceID("dev-b"), host: "127.0.0.1", controlPort: 47002, stagePort: 47102),
            StaticPeer(id: DeviceID("dev-c"), host: "127.0.0.1", controlPort: 47003, stagePort: 47103),
        ])
    }
}
