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

    func makeVisionNode(_ id: String, layers: Range<Int>, isLast: Bool, vision: Bool, failing: Bool = false) async throws -> PipelineNode {
        let node = PipelineNode(
            configuration: .init(device: DeviceID(id), bindHost: "127.0.0.1", handshakeTimeout: 3, connectTimeout: 3),
            authorizer: members
        ) {
            let runner = FakeRunner.make(layers: layers, isLast: isLast)
            runner.hostsVisionTower = vision
            runner.failsImages = failing
            return runner
        }
        try await node.start()
        return node
    }

    // MARK: - Images encoded by a stage

    func testTheFirstStageWithTheTowerEncodesTheImages() async throws {
        let files = [Data([1, 2, 3]), Data([200, 100])]
        // The tower on the first hop, then on the last one: the request travels down to it and the
        // rows come back up through the stages in between.
        for towerOnFirst in [true, false] {
            let a = try await makeVisionNode("node-a", layers: 3..<6, isLast: false, vision: towerOnFirst)
            let b = try await makeVisionNode("node-b", layers: 6..<10, isLast: true, vision: !towerOnFirst)
            let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
            _ = try await origin.connect()
            let encoded = try await origin.encodeImages(files)
            XCTAssertEqual(encoded.device, DeviceID(towerOnFirst ? "node-a" : "node-b"))
            // Bit for bit what the stage's tower produced.
            XCTAssertEqual(encoded.images, files.map(FakeRunner.rows(of:)))
            XCTAssertEqual(encoded.images.map(\.tokenCount), [3, 2])
            // The pipeline still answers: the images took nothing from the conversation.
            let expected = try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 6)
            let report = try await origin.generate(prompt: prompt, maxTokens: 6)
            XCTAssertEqual(report.tokens, expected)
            await origin.shutdown()
            await a.stop()
            await b.stop()
        }
        XCTAssertEqual(ThreadChecker.shared.all, [])
    }

    func testAnImageTheStageCannotEncodeIsAnErrorAtTheOrigin() async throws {
        let a = try await makeVisionNode("node-a", layers: 3..<6, isLast: false, vision: true, failing: true)
        let b = try await makeVisionNode("node-b", layers: 6..<10, isLast: true, vision: false)
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
        _ = try await origin.connect()
        do {
            _ = try await origin.encodeImages([Data([1])])
            XCTFail("the failure of the stage must reach the caller")
        } catch MeshError.remote(let code, let device, let message) {
            XCTAssertEqual(code, .runnerFailed)
            XCTAssertEqual(device, DeviceID("node-a"))
            XCTAssertTrue(message.contains("the image could not be decoded"), message)
        }
        // The pipeline is still open for text.
        let report = try await origin.generate(prompt: prompt, maxTokens: 4)
        XCTAssertEqual(report.tokens, try referenceTokens(layers: totalLayers, prompt: prompt, maxTokens: 4))
        await origin.shutdown()
        await a.stop()
        await b.stop()
    }

    func testAPipelineWithoutATowerRefusesImages() async throws {
        let a = try await makeVisionNode("node-a", layers: 3..<6, isLast: false, vision: false)
        let b = try await makeVisionNode("node-b", layers: 6..<10, isLast: true, vision: false)
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
        _ = try await origin.connect()
        do {
            _ = try await origin.encodeImages([Data([1])])
            XCTFail("no stage holds the tower")
        } catch MeshError.remote(let code, let device, let message) {
            XCTAssertEqual(code, .notReady)
            XCTAssertEqual(device, DeviceID("node-b"))
            XCTAssertTrue(message.contains("no stage of the pipeline holds the vision tower"), message)
        }
        await origin.shutdown()
        await a.stop()
        await b.stop()

        // Without a remote stage there is nobody to ask.
        let alone = makeOrigin(route: [], localLayers: 0..<3)
        _ = try await alone.connect()
        do {
            _ = try await alone.encodeImages([Data([1])])
            XCTFail("no remote stage")
        } catch MeshError.notReady {}
        await alone.shutdown()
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

    func testOverlappedChunksGiveTheSameStepsAsOneAtATime() async throws {
        let chunks: [[Int32]] = [[11, 22], [33], [44, 55, 66], [77], [88, 99]]
        var runs: [[Int32]] = []
        for window in [1, 2, 3] {
            let a = try await makeNode("node-a", layers: 3..<6, isLast: false, delay: 0.02)
            let b = try await makeNode("node-b", layers: 6..<10, isLast: true, delay: 0.02)
            let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
            _ = try await origin.connect()
            try await origin.reset()
            let steps = try await origin.steps(chunks: chunks, window: window)
            XCTAssertEqual(steps.count, chunks.count)
            XCTAssertEqual(steps.map(\.timings.count), Array(repeating: 3, count: chunks.count))
            // The conversation continues after an overlapped reading.
            let next = try await origin.step(ids: [steps.last!.token])
            runs.append(steps.map(\.token) + [next.token])
            await origin.shutdown()
            await a.stop()
            await b.stop()
        }
        XCTAssertEqual(runs[1], runs[0])
        XCTAssertEqual(runs[2], runs[0])
    }

    func testHeadAtOriginGivesTheSameTokens() async throws {
        let chunks: [[Int32]] = [[11, 22], [33], [44, 55, 66]]
        var runs: [[Int32]] = []
        for atOrigin in [false, true] {
            let a = try await makeNode("node-a", layers: 3..<6, isLast: false)
            let b = try await makeNode("node-b", layers: 6..<10, isLast: true)
            let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
            origin.headAtOrigin = atOrigin
            _ = try await origin.connect()
            try await origin.reset()
            var tokens = [try await origin.steps(chunks: chunks).last!.token]
            for _ in 0..<4 {
                let step = try await origin.step(ids: [tokens.last!])
                // The local head is one more timing of the origin.
                XCTAssertEqual(step.timings.count, atOrigin ? 4 : 3)
                tokens.append(step.token)
            }
            var answer: [Int32] = []
            try await origin.interleave(slots: 2) { slot, previous in
                guard slot == 1 else { return nil }
                if let previous { answer.append(previous.token) }
                return answer.count < 3 ? .init(ids: previous.map { [$0.token] } ?? [7, 8, 9], fresh: previous == nil) : nil
            }
            runs.append(tokens + answer)
            await origin.shutdown()
            await a.stop()
            await b.stop()
        }
        XCTAssertEqual(runs[1], runs[0])
        XCTAssertEqual(Array(runs[0].suffix(3)), try referenceTokens(layers: 10, prompt: [7, 8, 9], maxTokens: 3))
    }

    func testInterleavedConversationsGiveTheTokensOfEachAlone() async throws {
        let prompts: [[Int32]] = [[11, 22, 33], [44, 55], [66], [77, 88, 99, 111]]
        let length = 6
        var runs: [[[Int32]]] = []
        for slots in [1, 2] {
            let a = try await makeNode("node-a", layers: 3..<6, isLast: false, delay: 0.01)
            let b = try await makeNode("node-b", layers: 6..<10, isLast: true, delay: 0.01)
            let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
            _ = try await origin.connect()
            // Each slot takes the next prompt when its answer is complete.
            var answers = [[Int32]](repeating: [], count: prompts.count)
            var current = [Int?](repeating: nil, count: slots)
            var nextPrompt = 0
            try await origin.interleave(slots: slots) { slot, previous in
                if let previous, let prompt = current[slot] {
                    XCTAssertEqual(previous.timings.count, 3)
                    answers[prompt].append(previous.token)
                    if answers[prompt].count < length { return .init(ids: [previous.token]) }
                }
                guard nextPrompt < prompts.count else { return nil }
                current[slot] = nextPrompt
                nextPrompt += 1
                return .init(ids: prompts[current[slot]!], fresh: true)
            }
            // Slot 0 still answers ordinary calls afterwards.
            try await origin.reset()
            let alone = try await origin.step(ids: prompts[0])
            XCTAssertEqual(alone.token, answers[0][0])
            runs.append(answers)
            await origin.shutdown()
            await a.stop()
            await b.stop()
        }
        XCTAssertEqual(runs[0].map(\.count), Array(repeating: length, count: prompts.count))
        XCTAssertEqual(runs[1], runs[0])
        for (prompt, answer) in zip(prompts, runs[0]) {
            XCTAssertEqual(answer, try referenceTokens(layers: 10, prompt: prompt, maxTokens: length))
        }
    }

    /// Independent callers, one per slot, each in its own task: the API serving several requests.
    func testConcurrentCallersOnTheirSlotsGiveTheTokensOfEachAlone() async throws {
        let prompts: [[Int32]] = [[11, 22, 33], [44, 55], [66]]
        let length = 8
        for headAtOrigin in [false, true] {
            let a = try await makeNode("node-a", layers: 3..<6, isLast: false, delay: 0.005)
            let b = try await makeNode("node-b", layers: 6..<10, isLast: true, delay: 0.005)
            let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
            origin.headAtOrigin = headAtOrigin
            _ = try await origin.connect()
            let answers = try await withThrowingTaskGroup(of: (Int, [Int32]).self) { group -> [[Int32]] in
                for (slot, prompt) in prompts.enumerated() {
                    group.addTask {
                        try await origin.reset(slot: slot)
                        var step = try await origin.step(ids: prompt, slot: slot)
                        var tokens = [step.token]
                        while tokens.count < length {
                            step = try await origin.step(ids: [step.token], slot: slot)
                            tokens.append(step.token)
                        }
                        return (slot, tokens)
                    }
                }
                var all = [[Int32]](repeating: [], count: prompts.count)
                for try await (slot, tokens) in group { all[slot] = tokens }
                return all
            }
            for (prompt, answer) in zip(prompts, answers) {
                XCTAssertEqual(answer, try referenceTokens(layers: 10, prompt: prompt, maxTokens: length))
            }
            // A prompt read in overlapping chunks on one slot while another slot generates.
            async let chunked = origin.steps(chunks: [[11], [22], [33]], window: 2, slot: 2)
            try await origin.reset(slot: 1)
            let other = try await origin.step(ids: prompts[1], slot: 1)
            let read = try await chunked
            XCTAssertEqual(read.count, 3)
            XCTAssertEqual(other.token, answers[1][0])
            await origin.shutdown()
            await a.stop()
            await b.stop()
        }
    }

    /// The same callers with their one-token steps gathered into row passes (EXPERIMENTAL).
    func testConcurrentCallersInRowPassesGiveTheTokensOfEachAlone() async throws {
        let prompts: [[Int32]] = [[11, 22, 33], [44, 55], [66], [77, 88], [99]]
        let length = 10
        let a = try await makeNode("node-a", layers: 3..<6, isLast: false, delay: 0.003)
        let b = try await makeNode("node-b", layers: 6..<10, isLast: true, delay: 0.003)
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
        origin.stepsInRows = true
        origin.rowGroups = 2
        _ = try await origin.connect()
        let answers = try await withThrowingTaskGroup(of: (Int, [Int32]).self) { group -> [[Int32]] in
            for (slot, prompt) in prompts.enumerated() {
                group.addTask {
                    try await origin.reset(slot: slot)
                    return (slot, try await self.answer(origin, prompt, slot: slot, length: length))
                }
            }
            var all = [[Int32]](repeating: [], count: prompts.count)
            for try await (slot, tokens) in group { all[slot] = tokens }
            return all
        }
        for (prompt, answer) in zip(prompts, answers) {
            XCTAssertEqual(answer, try referenceTokens(layers: 10, prompt: prompt, maxTokens: length))
        }
        let totals = origin.rowPassTotals
        // A one-token prompt travels as a row too.
        XCTAssertEqual(totals.rows, prompts.count * (length - 1) + prompts.filter { $0.count == 1 }.count)
        XCTAssertLessThan(totals.passes, totals.rows, "the conversations were never grouped")
        XCTAssertGreaterThan(totals.shared, 0)
        await origin.shutdown()
        await a.stop()
        await b.stop()
    }

    /// Reads `prompt` into `slot` then generates: `length` tokens in all.
    func answer(_ origin: PipelineOrigin, _ prompt: [Int32], slot: Int, length: Int) async throws -> [Int32] {
        var step = try await origin.step(ids: prompt, slot: slot)
        var tokens = [step.token]
        while tokens.count < length {
            step = try await origin.step(ids: [step.token], slot: slot)
            tokens.append(step.token)
        }
        return tokens
    }

    /// A prompt that starts like one being read takes its copy as soon as the mark is there,
    /// while the stages still read the rest of the source.
    func testACopyIsTakenWhileTheSourceStillReads() async throws {
        let shared: [Int32] = [11, 22, 33, 44]
        let a = try await makeNode("node-a", layers: 3..<6, isLast: false, delay: 0.02)
        let b = try await makeNode("node-b", layers: 6..<10, isLast: true, delay: 0.02)
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
        _ = try await origin.connect()
        try await origin.reset(slot: 0)
        let (marked, signal) = AsyncStream<Void>.makeStream()
        async let reading = origin.steps(
            chunks: [[11, 22], [33, 44], [55], [56], [57], [58]], window: 2, slot: 0, marking: [1],
            onStep: { if $0 == 1 { signal.finish() } })
        for await _ in marked {}
        try await origin.fork(from: 0, to: 1, keeping: 4)
        let forked = try await answer(origin, [66, 77], slot: 1, length: 4)
        XCTAssertEqual(forked, try referenceTokens(layers: totalLayers, prompt: shared + [66, 77], maxTokens: 4))
        // The source read on meanwhile and answers as if nothing had happened.
        var first = [try await reading[5].token]
        for _ in 0..<3 { first.append(try await origin.step(ids: [first.last!], slot: 0).token) }
        XCTAssertEqual(first, try referenceTokens(layers: totalLayers, prompt: shared + [55, 56, 57, 58], maxTokens: 4))
        await origin.shutdown()
        await a.stop()
        await b.stop()
    }

    func testAForkedConversationReadsOnlyWhatDiffers() async throws {
        let shared: [Int32] = [11, 22, 33, 44]
        for window in [1, 2] {
            FakeRunner.forkLog.clear()
            let a = try await makeNode("node-a", layers: 3..<6, isLast: false, delay: 0.005)
            let b = try await makeNode("node-b", layers: 6..<10, isLast: true, delay: 0.005)
            let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
            _ = try await origin.connect()
            // Slot 0 reads its prompt in chunks, marked after the tokens another prompt shares, then answers.
            try await origin.reset(slot: 0)
            var done: [Int] = []
            let read = try await origin.steps(
                chunks: [[11, 22], [33, 44], [55]], window: window, slot: 0, marking: [1], onStep: { done.append($0) })
            // Each chunk is reported once every stage has read it, in order.
            XCTAssertEqual(done, [0, 1, 2])
            var first = [read[2].token]
            for _ in 0..<3 { first.append(try await origin.step(ids: [first.last!], slot: 0).token) }
            XCTAssertEqual(first, try referenceTokens(layers: totalLayers, prompt: shared + [55], maxTokens: 4))

            // Slot 1 holds another conversation; it becomes a copy of slot 0's first four tokens.
            try await origin.reset(slot: 1)
            _ = try await origin.step(ids: [1, 2, 3, 4, 5, 6, 7], slot: 1)
            try await origin.fork(from: 0, to: 1, keeping: 4)
            for layers in [0..<3, 3..<6, 6..<10] {
                XCTAssertEqual(FakeRunner.forkLog.calls(layers), [[0, 1, 4]], "\(layers)")
            }
            let forked = try await answer(origin, [66, 77], slot: 1, length: 4)
            XCTAssertEqual(forked, try referenceTokens(layers: totalLayers, prompt: shared + [66, 77], maxTokens: 4))
            // The source goes on as if nothing had happened.
            var more = first
            for _ in 0..<3 { more.append(try await origin.step(ids: [more.last!], slot: 0).token) }
            XCTAssertEqual(more, try referenceTokens(layers: totalLayers, prompt: shared + [55], maxTokens: 7))
            // The copy kept the mark: a third conversation starts from the copy.
            try await origin.fork(from: 1, to: 2, keeping: 4)
            let third = try await answer(origin, [88], slot: 2, length: 3)
            XCTAssertEqual(third, try referenceTokens(layers: totalLayers, prompt: shared + [88], maxTokens: 3))
            // A slot goes back to its own mark: what it read and generated beyond it is dropped.
            try await origin.fork(from: 0, to: 0, keeping: 4)
            let again = try await answer(origin, [99], slot: 0, length: 3)
            XCTAssertEqual(again, try referenceTokens(layers: totalLayers, prompt: shared + [99], maxTokens: 3))

            // A length the source was not marked at is refused by the first stage asked, here the local one.
            do {
                try await origin.fork(from: 0, to: 3, keeping: 3)
                XCTFail("copied from a length that was not marked")
            } catch let error as MeshError {
                guard case .protocolViolation = error else { return XCTFail("\(error)") }
            }
            XCTAssertTrue(origin.isConnected)
            await origin.shutdown()
            await a.stop()
            await b.stop()
        }
        XCTAssertEqual(ThreadChecker.shared.all, [])
    }

    func testAStageThatCannotForkIsNamedAndTheSlotReadsThePromptWhole() async throws {
        FakeRunner.forkLog.clear()
        let a = try await makeNode("node-a", layers: 3..<6, isLast: false)
        // The last stage copies nothing.
        let b = PipelineNode(
            configuration: .init(device: DeviceID("node-b"), bindHost: "127.0.0.1", handshakeTimeout: 3, connectTimeout: 3),
            authorizer: members
        ) {
            let runner = FakeRunner.make(layers: 6..<10, isLast: true)
            runner.refusesForks = true
            return runner
        }
        try await b.start()
        let origin = makeOrigin(route: [hop(a), hop(b)], localLayers: 0..<3)
        _ = try await origin.connect()
        try await origin.reset(slot: 0)
        _ = try await origin.step(ids: [11, 22, 33, 44], slot: 0, mark: true)
        let first = try await origin.step(ids: [55], slot: 0)
        do {
            try await origin.fork(from: 0, to: 1, keeping: 4)
            XCTFail("the copy was refused by the last stage")
        } catch let error as MeshError {
            guard case .remote(let code, let device, let message) = error else { return XCTFail("\(error)") }
            XCTAssertEqual(code, .runnerFailed)
            XCTAssertEqual(device, DeviceID("node-b"))
            XCTAssertTrue(message.contains("fork"), message)
        }
        // The stages before it made the copy.
        XCTAssertEqual(FakeRunner.forkLog.calls(0..<3), [[0, 1, 4]])
        XCTAssertEqual(FakeRunner.forkLog.calls(3..<6), [[0, 1, 4]])
        XCTAssertEqual(FakeRunner.forkLog.calls(6..<10), [])
        // The pipeline is still up: the slot starts again and reads its whole prompt.
        XCTAssertTrue(origin.isConnected)
        try await origin.reset(slot: 1)
        let whole = try await answer(origin, [11, 22, 33, 44, 66, 77], slot: 1, length: 4)
        XCTAssertEqual(whole, try referenceTokens(layers: totalLayers, prompt: [11, 22, 33, 44, 66, 77], maxTokens: 4))
        // And the source is as it was.
        let next = try await origin.step(ids: [first.token], slot: 0)
        XCTAssertEqual([first.token, next.token], try referenceTokens(layers: totalLayers, prompt: [11, 22, 33, 44, 55], maxTokens: 2))
        await origin.shutdown()
        await a.stop()
        await b.stop()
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
