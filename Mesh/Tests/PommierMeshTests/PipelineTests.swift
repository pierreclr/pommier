import Foundation
import Network
import PommierCore
import XCTest
@testable import PommierMesh

/// Loopback pipelines with fake runners. Fictitious devices only.
final class PipelineTests: XCTestCase {
    let originID = DeviceID("origin-desk")
    let model = "example/fake-model"
    let totalLayers = 10
    let prompt: [Int32] = [11, 22, 33, 44, 55]

    var members: MemberListAuthorizer {
        MemberListAuthorizer(members: [originID, DeviceID("node-a"), DeviceID("node-b"), DeviceID("node-c")])
    }

    func makeNode(
        _ id: String, layers: Range<Int>, isLast: Bool, port: UInt16 = 0, delay: TimeInterval = 0,
        authorizer: PeerAuthorizer? = nil
    ) async throws -> PipelineNode {
        let node = PipelineNode(
            configuration: .init(device: DeviceID(id), port: port, bindHost: "127.0.0.1", handshakeTimeout: 3, connectTimeout: 3),
            authorizer: authorizer ?? members
        ) { FakeRunner.make(layers: layers, isLast: isLast, delay: delay) }
        try await node.start()
        return node
    }

    func hop(_ node: PipelineNode) -> RouteHop {
        RouteHop(device: node.configuration.device, layers: node.slice!.layers,
                 address: .hostPort(host: "127.0.0.1", port: node.port!))
    }

    func makeOrigin(
        route: [RouteHop], localLayers: Range<Int>?, requestTimeout: TimeInterval = 5, tuning: LinkTuning = .init(),
        authorizer: PeerAuthorizer? = nil
    ) -> PipelineOrigin {
        let configuration = PipelineOrigin.Configuration(
            device: originID, modelRepo: model, modelRevision: "r1", stateWidth: 8, stateDType: .float32,
            route: route, tuning: tuning, connectTimeout: 3, handshakeTimeout: 3, sendTimeout: 3,
            requestTimeout: requestTimeout)
        let factory: (() throws -> StageRunner)? = localLayers.map { layers in
            { FakeRunner.make(layers: layers, isLast: layers.upperBound == self.totalLayers) }
        }
        return PipelineOrigin(configuration: configuration, authorizer: authorizer ?? members, localRunner: factory)
    }

    // MARK: - End to end

    func testThreeStagePipelineGeneratesTheReferenceSequence() async throws {
        let a = try await makeNode("node-a", layers: 3..<6, isLast: false)
        let b = try await makeNode("node-b", layers: 6..<10, isLast: true)
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
        let chain = try await origin.connect()
        XCTAssertEqual(chain, [originID, DeviceID("node-a"), DeviceID("node-b")])

        let expected = try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 24)
        let report = try await origin.generate(prompt: prompt, maxTokens: 24)
        XCTAssertEqual(report.tokens, expected)
        XCTAssertEqual(report.tokens.count, 24)
        XCTAssertEqual(report.deviceTimes.map(\.device), [originID, DeviceID("node-a"), DeviceID("node-b")])
        XCTAssertEqual(report.deviceTimes.map(\.layers), [0..<3, 3..<6, 6..<10])
        XCTAssertEqual(report.prefill.timings.count, 3)

        // A second conversation starts from scratch (reset reaches every stage).
        let again = try await origin.generate(prompt: prompt, maxTokens: 24)
        XCTAssertEqual(again.tokens, expected)

        // Stop tokens end the generation.
        let stop = expected[5]
        let stopped = try await origin.generate(prompt: prompt, maxTokens: 24, stopTokens: [stop])
        XCTAssertEqual(stopped.tokens, Array(expected.prefix(5)))
        XCTAssertEqual(stopped.stopReason, .stopToken)

        await origin.shutdown()
        await a.stop()
        await b.stop()
        XCTAssertEqual(ThreadChecker.shared.all, [])
    }

    func testImagePositionsReachEveryStage() async throws {
        FakeRunner.positionLog.clear()
        let a = try await makeNode("node-a", layers: 3..<6, isLast: false)
        let b = try await makeNode("node-b", layers: 6..<10, isLast: true)
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
        try await origin.connect()
        let positions: [Int32] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 4, 4, 4]
        try await origin.reset()
        let first = try await origin.step(ids: prompt, positions: positions)
        let next = try await origin.step(ids: [first.token])
        for layers in [0..<3, 3..<6, 6..<10] {
            XCTAssertEqual(FakeRunner.positionLog.calls(layers), [positions, nil], "\(layers)")
        }
        // The fake ignores positions: the same tokens as without them.
        let reference = try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 2)
        XCTAssertEqual([first.token, next.token], reference)
        // Not three per token: refused before anything is sent.
        do {
            _ = try await origin.step(ids: prompt, positions: [1, 2])
            XCTFail("expected a refusal")
        } catch {}
        await origin.shutdown()
        await a.stop()
        await b.stop()
    }

    func testOriginWithoutLocalStageDrivesThreeRemoteStages() async throws {
        let a = try await makeNode("node-a", layers: 0..<2, isLast: false)
        let b = try await makeNode("node-b", layers: 2..<7, isLast: false)
        let c = try await makeNode("node-c", layers: 7..<10, isLast: true)
        let origin = makeOrigin(route: [hop(a), hop(b), hop(c)], localLayers: nil)
        try await origin.connect()
        let report = try await origin.generate(prompt: prompt, maxTokens: 16)
        XCTAssertEqual(report.tokens, try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 16))
        XCTAssertEqual(report.deviceTimes.map(\.device.rawValue), ["node-a", "node-b", "node-c"])
        await origin.shutdown()
        for node in [a, b, c] { await node.stop() }
        XCTAssertEqual(ThreadChecker.shared.all, [])
    }

    func testTwoStagePipelineAnswersOnTheForwardConnection() async throws {
        let a = try await makeNode("node-a", layers: 4..<10, isLast: true)
        let origin = makeOrigin(route: [hop(a)], localLayers: 0..<4)
        try await origin.connect()
        let report = try await origin.generate(prompt: prompt, maxTokens: 12)
        XCTAssertEqual(report.tokens, try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 12))
        await origin.shutdown()
        await a.stop()
    }

    func testKeepAwakeAndInteractiveServiceClassDoNotChangeResults() async throws {
        let a = try await makeNode("node-a", layers: 3..<6, isLast: false)
        let b = try await makeNode("node-b", layers: 6..<10, isLast: true)
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3, tuning: .lowLatencyExperiment)
        try await origin.connect()
        let report = try await origin.generate(prompt: prompt, maxTokens: 30)
        XCTAssertEqual(report.tokens, try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 30))
        try await Task.sleep(nanoseconds: 100_000_000)  // let a few keep-awake pings flow
        let after = try await origin.generate(prompt: prompt, maxTokens: 5)
        XCTAssertEqual(after.tokens, try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 5))
        await origin.shutdown()
        await a.stop()
        await b.stop()
    }

    // MARK: - Failures

    func testLastNodeKilledMidGenerationGivesAClearErrorThenReconnects() async throws {
        let a = try await makeNode("node-a", layers: 3..<6, isLast: false)
        var b = try await makeNode("node-b", layers: 6..<10, isLast: true)
        let bPort = b.port!
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3, requestTimeout: 5)
        try await origin.connect()
        try await origin.reset()
        var step = try await origin.step(ids: prompt)
        for _ in 0..<5 { step = try await origin.step(ids: [step.token]) }

        await b.stop()
        let started = Date()
        do {
            _ = try await origin.step(ids: [step.token])
            XCTFail("the step should fail")
        } catch MeshError.stageUnavailable(let device, let detail) {
            XCTAssertEqual(device, DeviceID("node-b"), detail)
        }
        XCTAssertLessThan(Date().timeIntervalSince(started), 4, "no hang")
        XCTAssertFalse(origin.isConnected)
        do {
            _ = try await origin.step(ids: [1])
            XCTFail("not connected")
        } catch MeshError.notConnected {}

        // The device comes back (same port): reconnect and generate again.
        b = try await makeNode("node-b", layers: 6..<10, isLast: true, port: bPort)
        try await origin.connect()
        let report = try await origin.generate(prompt: prompt, maxTokens: 10)
        XCTAssertEqual(report.tokens, try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 10))
        await origin.shutdown()
        await a.stop()
        await b.stop()
    }

    func testMiddleNodeKilledIsNamedInTheError() async throws {
        let a = try await makeNode("node-a", layers: 3..<6, isLast: false)
        let b = try await makeNode("node-b", layers: 6..<10, isLast: true)
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3, requestTimeout: 5)
        try await origin.connect()
        let first = try await origin.step(ids: prompt)
        await a.stop()
        do {
            _ = try await origin.step(ids: [first.token])
            XCTFail("the step should fail")
        } catch MeshError.stageUnavailable(let device, _) {
            XCTAssertEqual(device, DeviceID("node-a"))
        }
        // Re-plan without the lost device: the remaining node cannot take a slice it does not
        // host, so the origin is refused with a precise reason.
        origin.updateRoute([RouteHop(device: DeviceID("node-b"), layers: 3..<10, address: hop(b).address)])
        do {
            try await origin.connect()
            XCTFail("slice mismatch expected")
        } catch MeshError.refused(let code, let device, _) {
            XCTAssertEqual(code, .sliceMismatch)
            XCTAssertEqual(device, DeviceID("node-b"))
        }
        await origin.shutdown()
        await b.stop()
    }

    func testDownstreamNodeKilledBetweenStepsIsReportedByItsUpstreamNeighbour() async throws {
        let a = try await makeNode("node-a", layers: 0..<3, isLast: false)
        let b = try await makeNode("node-b", layers: 3..<6, isLast: false)
        let c = try await makeNode("node-c", layers: 6..<10, isLast: true)
        let origin = makeOrigin(route: [hop(a), hop(b), hop(c)], localLayers: nil, requestTimeout: 5)
        try await origin.connect()
        let first = try await origin.step(ids: prompt)
        await b.stop()
        try await Task.sleep(nanoseconds: 200_000_000)
        do {
            _ = try await origin.step(ids: [first.token])
            XCTFail("the step should fail")
        } catch MeshError.stageUnavailable(let device, _) {
            XCTAssertEqual(device, DeviceID("node-b"))
        }
        await origin.shutdown()
        await a.stop()
        await c.stop()
    }

    func testHungStageTimesOutInsteadOfHanging() async throws {
        let a = try await makeNode("node-a", layers: 3..<10, isLast: true, delay: 3)
        let origin = makeOrigin(route: [hop(a)], localLayers: 0..<3, requestTimeout: 0.5)
        try await origin.connect()
        let started = Date()
        do {
            _ = try await origin.step(ids: prompt)
            XCTFail("timeout expected")
        } catch MeshError.timeout {}
        XCTAssertLessThan(Date().timeIntervalSince(started), 2)
        XCTAssertFalse(origin.isConnected)
        await origin.shutdown()
        await a.stop()
    }

    func testUnreachableStageFailsFast() async throws {
        // A port nobody listens on.
        let origin = makeOrigin(
            route: [RouteHop(device: DeviceID("node-a"), layers: 3..<10, address: .hostPort(host: "127.0.0.1", port: 9))],
            localLayers: 0..<3)
        let started = Date()
        do {
            try await origin.connect()
            XCTFail("connection should fail")
        } catch MeshError.stageUnavailable(let device, _) {
            XCTAssertEqual(device, DeviceID("node-a"))
        }
        XCTAssertLessThan(Date().timeIntervalSince(started), 4)
        await origin.shutdown()
    }

    // MARK: - Handshake refusals

    func testUnknownDeviceIsRefusedAtHandshake() async throws {
        let strict = MemberListAuthorizer(members: [DeviceID("node-b")])
        let a = try await makeNode("node-a", layers: 3..<10, isLast: true, authorizer: strict)
        let origin = makeOrigin(route: [hop(a)], localLayers: 0..<3)
        do {
            try await origin.connect()
            XCTFail("refusal expected")
        } catch MeshError.refused(let code, let device, _) {
            XCTAssertEqual(code, .unauthorized)
            XCTAssertEqual(device, DeviceID("node-a"))
        }
        await origin.shutdown()
        await a.stop()
    }

    func testOriginRefusesToUseANonMember() async throws {
        let origin = makeOrigin(
            route: [RouteHop(device: DeviceID("stranger"), layers: 3..<10, address: .hostPort(host: "127.0.0.1", port: 9))],
            localLayers: 0..<3)
        do {
            try await origin.connect()
            XCTFail("refusal expected")
        } catch MeshError.refused(let code, _, _) {
            XCTAssertEqual(code, .unauthorized)
        }
        await origin.shutdown()
    }

    func testRefusalFromFurtherDownIsRelayedToTheOrigin() async throws {
        let strict = MemberListAuthorizer(members: [originID])  // node-b does not accept node-a
        let a = try await makeNode("node-a", layers: 3..<6, isLast: false)
        let b = try await makeNode("node-b", layers: 6..<10, isLast: true, authorizer: strict)
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
        do {
            try await origin.connect()
            XCTFail("refusal expected")
        } catch MeshError.refused(let code, let device, let message) {
            XCTAssertEqual(code, .unauthorized)
            XCTAssertEqual(device, DeviceID("node-b"))
            XCTAssertTrue(message.contains("node-a"), message)
        }
        await origin.shutdown()
        await a.stop()
        await b.stop()
    }

    func testWrongProtocolVersionIsRefused() async throws {
        let a = try await makeNode("node-a", layers: 3..<10, isLast: true)
        let connection = try await FramedConnection.open(
            .hostPort(host: "127.0.0.1", port: a.port!), tuning: .init(), limits: .init(), timeout: 3)
        var frame = [UInt8](try WireCodec.encodeFrame(.hello(Hello(
            role: .pipeline, session: 1, sender: originID, modelRepo: model, modelRevision: "r1",
            stateWidth: 8, stateDType: .float32, tuning: .init(), route: [hop(a)]))))
        frame[9] = 99  // version, right after length (4), type (1) and magic (4)
        frame[10] = 0
        // Send raw bytes through the underlying connection.
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            connection.connection.send(content: Data(frame), completion: .contentProcessed { error in
                if let error { continuation.resume(throwing: error) } else { continuation.resume() }
            })
        }
        let reply = try await connection.receive(timeout: 3)
        guard case .error(_, let code, let device, let message) = reply else { return XCTFail("\(reply)") }
        XCTAssertEqual(code, .versionMismatch)
        XCTAssertEqual(device, DeviceID("node-a"))
        XCTAssertTrue(message.contains("99"), message)
        connection.close()
        await a.stop()
    }

    func testModelMismatchIsRefused() async throws {
        let a = try await makeNode("node-a", layers: 3..<10, isLast: true)
        let configuration = PipelineOrigin.Configuration(
            device: originID, modelRepo: "example/other-model", modelRevision: "r1", stateWidth: 8,
            stateDType: .float32, route: [hop(a)])
        let origin = PipelineOrigin(configuration: configuration, authorizer: members)
        do {
            try await origin.connect()
            XCTFail("refusal expected")
        } catch MeshError.refused(let code, _, _) {
            XCTAssertEqual(code, .modelMismatch)
        }
        await a.stop()
    }

    // MARK: - Link probe

    func testProbeMeasuresEveryLinkOfThePipeline() async throws {
        let a = try await makeNode("node-a", layers: 3..<6, isLast: false)
        let b = try await makeNode("node-b", layers: 6..<10, isLast: true)
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
        try await origin.connect()
        let measurements = try await origin.probeLinks(samples: 8, interval: 0.001)
        let pairs = measurements.map { "\($0.from)>\($0.to)" }
        XCTAssertEqual(pairs, ["origin-desk>node-a", "origin-desk>node-b", "node-a>node-b"])
        for m in measurements {
            XCTAssertEqual(m.stats.samples, 8)
            XCTAssertLessThanOrEqual(m.stats.minimumMicroseconds, m.stats.medianMicroseconds)
            XCTAssertLessThanOrEqual(m.stats.medianMicroseconds, m.stats.p95Microseconds)
            XCTAssertLessThan(m.stats.p95Microseconds, 200_000, "loopback")
        }
        // The pipeline still works after probing, and the planner accepts the measurements.
        let report = try await origin.generate(prompt: prompt, maxTokens: 4)
        XCTAssertEqual(report.tokens, try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 4))
        var network = NetworkCostModel()
        network.record(measurements)
        XCTAssertEqual(network.measuredRoundTripMilliseconds.count, 3)
        await origin.shutdown()
        await a.stop()
        await b.stop()
    }

    func testStandaloneLinkProbe() async throws {
        let a = try await makeNode("node-a", layers: 3..<10, isLast: true)
        let measurement = try await LinkProbe.measure(
            from: originID, to: DeviceID("node-a"), at: .hostPort(host: "127.0.0.1", port: a.port!), samples: 5, interval: 0)
        XCTAssertEqual(measurement.stats.samples, 5)
        XCTAssertGreaterThan(measurement.stats.medianMicroseconds, 0)
        do {
            _ = try await LinkProbe.measure(
                from: DeviceID("stranger"), to: DeviceID("node-a"), at: .hostPort(host: "127.0.0.1", port: a.port!))
            XCTFail("refusal expected")
        } catch MeshError.refused(let code, _, _) {
            XCTAssertEqual(code, .unauthorized)
        }
        await a.stop()
    }

    func testIPv6LoopbackAndScopedAddresses() async throws {
        // Scoped link-local literals parse (the zone is kept for the system resolver).
        XCTAssertEqual(StageAddress(parsing: "[fe80::1%en8]:4000"), .hostPort(host: "fe80::1%en8", port: 4000))
        XCTAssertNotNil(IPv6Address("fe80::1%lo0"))
        XCTAssertEqual(StageAddress(parsing: "10.0.0.2:7"), .hostPort(host: "10.0.0.2", port: 7))
        XCTAssertNil(StageAddress(parsing: "no-port"))

        let node = PipelineNode(
            configuration: .init(device: DeviceID("node-a"), bindHost: "::1"), authorizer: members
        ) { FakeRunner.make(layers: 3..<10, isLast: true) }
        let port = try await node.start()
        let origin = makeOrigin(
            route: [RouteHop(device: DeviceID("node-a"), layers: 3..<10, address: .hostPort(host: "::1", port: port))],
            localLayers: 0..<3)
        try await origin.connect()
        let report = try await origin.generate(prompt: prompt, maxTokens: 3)
        XCTAssertEqual(report.tokens, try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 3))
        await origin.shutdown()
        await node.stop()
    }
}
