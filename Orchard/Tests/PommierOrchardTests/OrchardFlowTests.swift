import Foundation
import ModelStore
import PommierCore
import XCTest
@testable import PommierOrchard

@MainActor
final class MembershipTests: XCTestCase {
    func testKnockAcceptAndIntroductions() async throws {
        let orchard = FakeOrchard()
        let a = try await orchard.add("a", name: "Desk")
        let b = try await orchard.add("b", name: "Laptop")
        let c = try await orchard.add("c", name: "Tablet")
        // Strangers see each other, nobody is a member yet.
        let seen = await orchard.settle { a.snapshot.devices.contains { $0.id == b.me && $0.membership == .discovered } }
        XCTAssertTrue(seen)

        b.knock(a.me)
        let knocking = await orchard.settle { a.snapshot.devices.contains { $0.id == b.me && $0.membership == .knocking } }
        XCTAssertTrue(knocking)
        XCTAssertTrue(b.snapshot.knocksSent.contains(a.me))
        a.accept(b.me)
        c.knock(a.me)
        _ = await orchard.settle { a.snapshot.devices.contains { $0.id == c.me && $0.membership == .knocking } }
        a.accept(c.me)

        // One Accept: b and c meet through the introductions.
        let whole = await orchard.settle {
            [a, b, c].allSatisfy { controller in
                controller.snapshot.devices.filter { $0.membership == .member && $0.id != controller.me }.count == 2
            }
        }
        XCTAssertTrue(whole, "every device sees the two others as members")
        XCTAssertTrue(b.snapshot.knocksSent.isEmpty)
        XCTAssertEqual(orchard.world.stageHosts[c.me]?.members, [a.me, b.me])

        // Persisted on both sides: b restarts and still knows a and c.
        await b.shutdown()
        let again = try await orchard.add("b", name: "Laptop")
        XCTAssertEqual(Set(again.persisted.members.keys), [a.me, c.me])

        // Removal on a: b forgets c too, c forgets everyone.
        a.remove(c.me)
        let gone = await orchard.settle {
            again.persisted.members[c.me] == nil && c.persisted.members.isEmpty
        }
        XCTAssertTrue(gone)
        await orchard.shutdownAll()
    }

    func testDeclineAndStrangersAreRefused() async throws {
        let orchard = FakeOrchard()
        let a = try await orchard.add("a", name: "Desk")
        let b = try await orchard.add("b", name: "Laptop")
        _ = await orchard.settle { b.snapshot.devices.contains { $0.id == a.me } }
        b.knock(a.me)
        _ = await orchard.settle { a.snapshot.devices.contains { $0.id == b.me && $0.membership == .knocking } }
        a.decline(b.me)
        let declined = await orchard.settle { !b.snapshot.knocksSent.contains(a.me) }
        XCTAssertTrue(declined)
        XCTAssertTrue(a.persisted.members.isEmpty)
        XCTAssertTrue(b.persisted.members.isEmpty)

        // A stranger may describe itself and knock, nothing else.
        let stranger = orchard.world.network.transport(for: DeviceID("stranger"))
        try await stranger.start(advertising: PeerSighting(id: DeviceID("stranger"), name: "Unknown", kind: .macDesktop)) { _ in .ok }
        guard case .description = try await stranger.request(.describe, to: a.me, timeout: 2) else { return XCTFail("describe") }
        for message: ControlMessage in [.command(.unload), .command(.delete(repo: "x")), .measure(peers: []), .forget(b.me)] {
            guard case .refused(.notMember, _) = try await stranger.request(message, to: a.me, timeout: 2) else {
                return XCTFail("\(message) from a stranger must be refused")
            }
        }
        stranger.stop()
        await orchard.shutdownAll()
    }

    func testADeviceThatCannotComputeIsNotAccepted() async throws {
        let orchard = FakeOrchard()
        let a = try await orchard.add("a", name: "Desk")
        let old = try await orchard.add("old", name: "Old Mac", compute: false)
        _ = await orchard.settle { old.snapshot.devices.contains { $0.id == a.me } }
        old.knock(a.me)
        _ = await orchard.settle { a.snapshot.devices.contains { $0.id == old.me && $0.membership == .knocking } }
        a.accept(old.me)
        _ = await orchard.settle(rounds: 400) { a.persisted.members[old.me] == nil && old.persisted.members[a.me] == nil }
        XCTAssertNil(a.persisted.members[old.me])
        XCTAssertNil(old.persisted.members[a.me])
        await orchard.shutdownAll()
    }
}

@MainActor
final class CoordinationTests: XCTestCase {
    let repo = SupportedModels.defaultModel.repo

    func threeDevices() async throws -> FakeOrchard {
        let orchard = FakeOrchard()
        try await orchard.add("a", name: "Desk")
        try await orchard.add("b", name: "Laptop")
        try await orchard.add("c", name: "Tablet")
        await orchard.pairAll(with: "a")
        let whole = await orchard.settle {
            orchard.controllers.values.allSatisfy { $0.persisted.members.count == 2 }
        }
        XCTAssertTrue(whole)
        return orchard
    }

    func phase(_ controller: LiveOrchardController) -> OrchardPlan.Phase? { controller.persisted.plan?.phase }

    func post(_ endpoint: URL, stream: Bool) async throws -> (Int, String) {
        var request = URLRequest(url: endpoint.appendingPathComponent("chat/completions"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": repo, "stream": stream, "max_tokens": 32,
            "messages": [["role": "user", "content": "Say hello"]],
        ])
        request.timeoutInterval = 10
        let (data, response) = try await URLSession.shared.data(for: request)
        return ((response as? HTTPURLResponse)?.statusCode ?? 0, String(decoding: data, as: UTF8.self))
    }

    func testAOneDeviceOrchardIsToldToAddAnother() async throws {
        let orchard = FakeOrchard()
        let a = try await orchard.add("a", name: "Desk", lend: 60_000_000_000)
        a.install(model: repo)
        let told = await orchard.settle { a.snapshot.placementFailure != nil }
        XCTAssertTrue(told)
        XCTAssertEqual(a.snapshot.placementFailure, .needsTwoDevices)
        XCTAssertNil(a.persisted.plan)
        await orchard.shutdownAll()
    }

    func testInstallStartServeLoseAHostResumeStopDelete() async throws {
        let orchard = try await threeDevices()
        let a = orchard.c("a"), b = orchard.c("b"), c = orchard.c("c")

        // Install: each device downloads only its own slice.
        a.install(model: repo)
        let installed = await orchard.settle { self.phase(a) == .installed }
        XCTAssertTrue(installed)
        XCTAssertEqual(a.persisted.plan?.placement.slices.map(\.layers), [0..<2, 2..<4, 4..<6])
        for (id, layers) in [("a", 0..<2), ("b", 2..<4), ("c", 4..<6)] {
            XCTAssertEqual(orchard.world.installers[DeviceID(id)]?.installCalls.map(\.layers), [layers])
        }
        let sameEverywhere = await orchard.settle { b.persisted.plan?.revision == a.persisted.plan?.revision }
        XCTAssertTrue(sameEverywhere, "every member holds the coordinator's plan")

        // Start: the hosts load, the origin opens the pipeline and the API.
        a.start(model: repo)
        let serving = await orchard.settle { self.phase(a) == .serving && a.snapshot.apiEndpoint != nil }
        XCTAssertTrue(serving)
        XCTAssertEqual(c.persisted.plan?.stageSpec(for: try XCTUnwrap(a.persisted.plan?.slice(of: c.me))).finalStage, true)
        XCTAssertTrue(orchard.awake[a.me]?.active == true)
        XCTAssertNil(b.snapshot.apiEndpoint, "only the origin serves the endpoint")
        let quiet = await orchard.settle { b.snapshot.servedBy == a.me }
        XCTAssertTrue(quiet)
        // The ring, hop by hop, reaches every member with the plan: a → b → c → a, all direct here.
        let ring = await orchard.settle { b.snapshot.hops.count == 3 && b.snapshot.hops == a.snapshot.hops }
        XCTAssertTrue(ring)
        XCTAssertEqual(a.snapshot.hops.map(\.from), [a.me, b.me, c.me])
        XCTAssertEqual(a.snapshot.hops.map(\.to), [b.me, c.me, a.me])
        XCTAssertTrue(a.snapshot.hops.allSatisfy { if case .direct = $0.route { return true } else { return false } })
        XCTAssertFalse(orchard.world.network.transport(for: a.me).isBrowsing, "no browsing while serving")
        XCTAssertFalse(orchard.world.network.transport(for: c.me).isBrowsing, "no browsing while hosting a stage")
        let endpoint = try XCTUnwrap(a.snapshot.apiEndpoint)

        let (status, body) = try await post(endpoint, stream: false)
        XCTAssertEqual(status, 200)
        XCTAssertTrue(body.contains("Hello orchard"), body)
        let (streamStatus, streamed) = try await post(endpoint, stream: true)
        XCTAssertEqual(streamStatus, 200)
        XCTAssertTrue(streamed.contains("data: "))
        XCTAssertTrue(streamed.contains("[DONE]"))
        let stats = await orchard.settle { a.snapshot.lastGeneration != nil }
        XCTAssertTrue(stats)
        let generation = try XCTUnwrap(a.snapshot.lastGeneration)
        XCTAssertGreaterThan(generation.tokensPerSecond, 0)
        XCTAssertNotNil(generation.networkMedianMilliseconds)
        XCTAssertNil(generation.networkP95Milliseconds, "too few samples for a tail")

        // A host disappears: the model pauses and requests fail fast instead of hanging.
        orchard.world.network.cut(c.me)
        let paused = await orchard.settle { if case .paused = self.phase(a) { return true } else { return false } }
        XCTAssertTrue(paused)
        XCTAssertNotNil(a.snapshot.pausedReason)
        let started = Date()
        let (pausedStatus, _) = try await post(endpoint, stream: false)
        XCTAssertNotEqual(pausedStatus, 200)
        XCTAssertLessThan(Date().timeIntervalSince(started), 5)

        // It comes back: the model resumes by itself.
        orchard.world.network.restore(c.me)
        let resumed = await orchard.settle { self.phase(a) == .serving }
        XCTAssertTrue(resumed)
        XCTAssertNil(a.snapshot.pausedReason)
        let (again, answer) = try await post(endpoint, stream: false)
        XCTAssertEqual(again, 200)
        XCTAssertTrue(answer.contains("Hello orchard"))

        // Stop from another device: everyone unloads, the endpoint closes.
        b.stop()
        let stopped = await orchard.settle {
            a.snapshot.apiEndpoint == nil && self.phase(a) == .installed
                && !orchard.world.isServing(a.me) && !orchard.world.isServing(c.me)
        }
        XCTAssertTrue(stopped)
        XCTAssertFalse(orchard.awake[a.me]?.active == true)
        let browsing = await orchard.settle { orchard.world.network.transport(for: c.me).isBrowsing }
        XCTAssertTrue(browsing, "browsing resumes when idle")

        // Delete: every slice goes.
        c.delete(model: repo)
        let deleted = await orchard.settle {
            orchard.world.installers.values.allSatisfy { $0.installed().isEmpty }
        }
        XCTAssertTrue(deleted)
        await orchard.shutdownAll()
    }

    func testAFailedDownloadIsReportedAndCanBeRetried() async throws {
        let orchard = try await threeDevices()
        let a = orchard.c("a")
        orchard.world.installers[DeviceID("b")]?.failNext = true
        a.install(model: repo)
        let failed = await orchard.settle { if case .failed = self.phase(a) { return true } else { return false } }
        XCTAssertTrue(failed)
        guard case .failed(let message)? = phase(a) else { return XCTFail() }
        XCTAssertTrue(message.contains("Laptop"), message)

        a.install(model: repo)
        let installed = await orchard.settle { self.phase(a) == .installed }
        XCTAssertTrue(installed)
        XCTAssertEqual(orchard.world.installers[DeviceID("b")]?.installCalls.count, 2)
        await orchard.shutdownAll()
    }

    func testTheVisionTowerMovesToTheHostTheIntentNames() async throws {
        let orchard = try await threeDevices()
        let a = orchard.c("a"), b = orchard.c("b")
        let origin = try XCTUnwrap(orchard.world.origins[a.me])
        let hostB = try XCTUnwrap(orchard.world.stageHosts[b.me])
        let hostC = try XCTUnwrap(orchard.world.stageHosts[DeviceID("c")])

        // Without the intent nothing names a host: the origin encodes if its directory has a tower.
        a.start(model: repo)
        var serving = await orchard.settle { self.phase(a) == .serving }
        XCTAssertTrue(serving)
        XCTAssertNil(a.persisted.plan?.visionHost)
        XCTAssertEqual(origin.specs.map(\.visionHost), [nil])
        XCTAssertEqual(hostB.specs.map(\.visionHost), [nil])
        a.stop()
        _ = await orchard.settle { self.phase(a) == .installed }

        // `vision b`: the plan names b, b loads the tower with its layers and reports that stage as
        // loaded, the origin is opened knowing that another device encodes (it loads no tower).
        a.devVision("b")
        a.start(model: repo)
        serving = await orchard.settle { self.phase(a) == .serving }
        XCTAssertTrue(serving)
        XCTAssertEqual(a.persisted.plan?.visionHost, b.me)
        let everywhere = await orchard.settle { b.persisted.plan?.visionHost == b.me }
        XCTAssertTrue(everywhere, "every member holds the plan with the vision host")
        XCTAssertEqual(hostB.specs.last?.visionHost, b.me)
        XCTAssertEqual(hostB.specs.last?.layers, 2..<4)
        XCTAssertEqual(hostC.specs.last?.visionHost, b.me, "the other stages know who encodes, and load no tower")
        XCTAssertEqual(origin.specs.last?.visionHost, b.me)
        XCTAssertEqual(origin.specs.last?.layers, 0..<2)
        // What b tells the others: its stage is loaded with the tower.
        guard case .loaded(let reported, _)? = a.report(of: b.me)?.stage else { return XCTFail("b reports no loaded stage") }
        XCTAssertEqual(reported.visionHost, b.me)
        a.stop()
        _ = await orchard.settle { self.phase(a) == .installed }

        // A device that hosts no layers cannot hold the tower: the intent is ignored.
        a.devVision("nobody")
        a.start(model: repo)
        serving = await orchard.settle { self.phase(a) == .serving }
        XCTAssertTrue(serving)
        XCTAssertNil(a.persisted.plan?.visionHost)
        a.stop()
        _ = await orchard.settle { self.phase(a) == .installed }

        // `vision here`: this device must hold the tower; `vision off`: back to the default.
        a.devVision("here")
        a.start(model: repo)
        serving = await orchard.settle { self.phase(a) == .serving }
        XCTAssertTrue(serving)
        XCTAssertEqual(origin.specs.last?.visionHost, a.me)
        a.stop()
        _ = await orchard.settle { self.phase(a) == .installed }
        a.devVision("off")
        a.start(model: repo)
        serving = await orchard.settle { self.phase(a) == .serving }
        XCTAssertTrue(serving)
        XCTAssertNil(origin.specs.last?.visionHost)
        await orchard.shutdownAll()
    }

    func testAVisionHostWithoutTheTowerFilesFailsWithItsMessage() async throws {
        let orchard = try await threeDevices()
        let a = orchard.c("a"), b = orchard.c("b")
        orchard.world.stageHosts[b.me]?.lacksVisionFiles = true
        a.devVision("b")
        a.start(model: repo)
        let failed = await orchard.settle { if case .failed = self.phase(a) { return true } else { return false } }
        XCTAssertTrue(failed)
        guard case .failed(let message)? = phase(a) else { return XCTFail() }
        XCTAssertTrue(message.contains("lacks the vision tower"), message)
        XCTAssertNil(a.snapshot.apiEndpoint, "no endpoint that would answer images without their encoder")
        XCTAssertTrue(orchard.world.origins[a.me]?.specs.isEmpty == true, "the origin does not open a pipeline without its vision host")
        await orchard.shutdownAll()
    }

    func testOutOfMemoryOnLoadIsReportedNotACrash() async throws {
        let orchard = try await threeDevices()
        let a = orchard.c("a")
        orchard.world.stageHosts[DeviceID("c")]?.outOfMemory = true
        a.start(model: repo)
        let failed = await orchard.settle { if case .failed = self.phase(a) { return true } else { return false } }
        XCTAssertTrue(failed)
        guard case .failed(let message)? = phase(a) else { return XCTFail() }
        XCTAssertTrue(message.contains("not enough memory"), message)
        XCTAssertNil(a.snapshot.apiEndpoint)

        // Memory freed: Start again works.
        orchard.world.stageHosts[DeviceID("c")]?.outOfMemory = false
        a.start(model: repo)
        let serving = await orchard.settle { self.phase(a) == .serving }
        XCTAssertTrue(serving)
        a.stop()
        _ = await orchard.settle { self.phase(a) == .installed }
        await orchard.shutdownAll()
    }

    func testACoordinatorRestartResumesItsRunningModel() async throws {
        let orchard = try await threeDevices()
        let a = orchard.c("a")
        a.start(model: repo)
        let serving = await orchard.settle { self.phase(a) == .serving }
        XCTAssertTrue(serving)
        await a.shutdown()
        orchard.controllers[a.me] = nil
        let back = try await orchard.add("a", name: "Desk")
        let resumed = await orchard.settle { self.phase(back) == .serving && back.snapshot.apiEndpoint != nil }
        XCTAssertTrue(resumed)
        await orchard.shutdownAll()
    }
}
