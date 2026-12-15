import Foundation
import PommierCore
import XCTest

@testable import PommierUI

/// Records every controller call, to check which control triggers which call.
@MainActor
final class SpyController: OrchardController {
    var snapshot: OrchardSnapshot
    var onChange: (@MainActor () -> Void)?
    var calls: [String] = []

    init(snapshot: OrchardSnapshot) { self.snapshot = snapshot }

    func knock(_ device: DeviceID) { calls.append("knock \(device)") }
    func accept(_ device: DeviceID) { calls.append("accept \(device)") }
    func decline(_ device: DeviceID) { calls.append("decline \(device)") }
    func remove(_ device: DeviceID) { calls.append("remove \(device)") }
    func setLentMemory(_ bytes: UInt64) { calls.append("setLentMemory \(bytes)") }
    func install(model repo: String) { calls.append("install \(repo)") }
    func delete(model repo: String) { calls.append("delete \(repo)") }
    func start(model repo: String) { calls.append("start \(repo)") }
    func stop() { calls.append("stop") }
}

private let GiB: UInt64 = 1 << 30

final class FormattingTests: XCTestCase {
    override func setUp() { L10n.languageOverride = "en" }
    override func tearDown() { L10n.languageOverride = nil }

    func testMemorySizesKeepAtMostOneDecimal() {
        XCTAssertEqual(Format.memory(16 * GiB), "16 GB")
        XCTAssertEqual(Format.memory(23 * GiB / 2), "11.5 GB")
        XCTAssertEqual(Format.memory(UInt64(10.27 * Double(GiB))), "10.3 GB")
        XCTAssertEqual(Format.memory(512 << 20), "512 MB")
        XCTAssertEqual(Format.memory(0), "0 GB")
    }

    func testFrenchUnitsAndDecimalComma() {
        L10n.languageOverride = "fr"
        XCTAssertEqual(Format.memory(23 * GiB / 2), "11,5 Go")
        XCTAssertEqual(Format.disk(20_180_000_000), "20,2 Go")
        XCTAssertEqual(Format.tokensPerSecond(25.44), "25,4 tk/s")
        XCTAssertEqual(Format.layers(0..<23), "Couches 1 à 23")
    }

    func testLayersReadInHumanNumbering() {
        XCTAssertEqual(Format.layers(0..<23), "Layers 1 to 23")
        XCTAssertEqual(Format.layers(5..<6), "Layer 6")
        XCTAssertEqual(Format.layers(22..<40, of: 40), "Layers 23 to 40 of 40")
    }

    func testSpeedsPercentagesAndMilliseconds() {
        XCTAssertEqual(Format.tokensPerSecond(25.44), "25.4 tk/s")
        XCTAssertEqual(Format.percent(0.416), "42%")
        XCTAssertEqual(Format.percent(1.7), "100%")
        XCTAssertEqual(Format.milliseconds(4.24), "4.2 ms")
        XCTAssertEqual(Format.milliseconds(21.4), "21 ms")
    }
}

final class LocalizationTests: XCTestCase {
    /// Every key used in the sources exists in every language, with the same placeholders.
    func testEveryKeyIsTranslatedInEveryLanguage() throws {
        let sources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/PommierUI")
        let regex = try NSRegularExpression(pattern: #"\btrf?\(\s*"((?:[^"\\]|\\.)*)""#)
        var keys = Set<String>()
        let files = FileManager.default.enumerator(at: sources, includingPropertiesForKeys: nil)!
        for case let url as URL in files where url.pathExtension == "swift" {
            let text = try String(contentsOf: url, encoding: .utf8)
            for match in regex.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
                keys.insert(String(text[Range(match.range(at: 1), in: text)!]))
            }
        }
        XCTAssertGreaterThan(keys.count, 100)
        for language in L10n.supportedLanguages {
            let url = try XCTUnwrap(L10n.stringsFileURL(language: language), language)
            let table = try XCTUnwrap(NSDictionary(contentsOf: url) as? [String: String], language)
            for key in keys {
                let value = try XCTUnwrap(table[key], "\(language) is missing \"\(key)\"")
                XCTAssertEqual(
                    value.components(separatedBy: "%@").count, key.components(separatedBy: "%@").count,
                    "\(language): placeholders differ for \"\(key)\"")
                XCTAssertFalse(value.isEmpty)
            }
        }
    }
}

final class MemoryModelTests: XCTestCase {
    func testSegmentsAddUpToTotal() {
        let bar = MemoryBarModel(total: 16 * GiB, lent: 10 * GiB, used: 9 * GiB)
        XCTAssertEqual(bar.segments.map(\.kind), [.used, .lentFree, .notLent])
        XCTAssertEqual(bar.segments.map(\.bytes), [9 * GiB, 1 * GiB, 6 * GiB])
        XCTAssertEqual(bar.segments.reduce(0) { $0 + $1.fraction }, 1, accuracy: 1e-9)
    }

    func testOutOfRangeValuesAreClamped() {
        let bar = MemoryBarModel(total: 8 * GiB, lent: 12 * GiB, used: 3 * GiB)
        XCTAssertEqual(bar.lent, 8 * GiB)
        XCTAssertEqual(bar.segments.map(\.bytes), [3 * GiB, 5 * GiB, 0])
        let overUsed = MemoryBarModel(total: 8 * GiB, lent: 2 * GiB, used: 4 * GiB)
        XCTAssertEqual(overUsed.segments.map(\.bytes), [4 * GiB, 0, 4 * GiB])
        XCTAssertEqual(MemoryBarModel(total: 0, lent: 0, used: 0).segments.map(\.fraction), [0, 0, 0])
    }

    func testLendControlStepsClampsAndZones() {
        let lend = LendControlModel(maximum: 12 * GiB, current: 10 * GiB, physical: 16 * GiB)
        XCTAssertEqual(lend.recommendedMaximum, 10 * GiB)  // 85 % of 12 GB, on a half-gigabyte step
        XCTAssertEqual(lend.clamped(Double(10 * GiB) + 100), 10 * GiB)
        XCTAssertEqual(lend.clamped(Double(30 * GiB)), 12 * GiB)
        XCTAssertEqual(lend.clamped(-5), 0)
        XCTAssertEqual(lend.stepped(10 * GiB, by: 1), 10 * GiB + LendControlModel.step)
        XCTAssertEqual(lend.stepped(12 * GiB, by: 1), 12 * GiB)
        XCTAssertEqual(lend.zone(for: 10 * GiB), .recommended)
        XCTAssertEqual(lend.zone(for: 11 * GiB), .aboveRecommended)
    }

    func testNeededMemoryCountsLayersAndExtras() {
        XCTAssertEqual(ModelRowModel.neededMemory(MockFixtures.qwen4bit), (40 * 420 + 1240) << 20)
    }
}

@MainActor
final class StoreTests: XCTestCase {
    private func makeStore(_ scenario: MockScenario) -> (OrchardStore, SpyController) {
        let spy = SpyController(snapshot: MockOrchardController.stage(scenario).snapshot)
        return (OrchardStore(controller: spy), spy)
    }

    func testEachIntentCallsTheMatchingControllerMethod() {
        let (store, spy) = makeStore(.trioKnocking)
        let d = DeviceID("x")
        store.perform(.knock(d))
        store.perform(.accept(d))
        store.perform(.decline(d))
        store.perform(.remove(d))
        store.perform(.setLentMemory(5))
        store.perform(.install(model: "m"))
        store.perform(.delete(model: "m"))
        store.perform(.start(model: "m"))
        store.perform(.stop)
        XCTAssertEqual(
            spy.calls,
            ["knock x", "accept x", "decline x", "remove x", "setLentMemory 5", "install m", "delete m", "start m", "stop"])
    }

    func testPairingButtonsCarryTheRightIntents() {
        let (store, spy) = makeStore(.trioKnocking)
        let model = PairingModel(snapshot: store.snapshot, pendingKnocks: store.pendingKnocks)
        let knocking = model.knocking[0]
        XCTAssertEqual(knocking.actions.map(\.role), [.accept, .decline])
        XCTAssertEqual(knocking.actions.map(\.intent), [.accept(knocking.id), .decline(knocking.id)])
        let nearby = model.nearby.first { $0.id == MockFixtures.livingRoomIPad.id }!
        XCTAssertEqual(nearby.actions.map(\.intent), [.knock(nearby.id)])
        // A device without an M-series chip is shown, calmly, with nothing to press.
        let attic = model.nearby.first { $0.id == MockFixtures.atticDesktop.id }!
        XCTAssertFalse(attic.isCompatible)
        XCTAssertTrue(attic.actions.isEmpty)
        XCTAssertFalse(attic.isProblem)
        // Removing a member is on its device card; never on this device's own card.
        for device in store.snapshot.members {
            let card = DeviceCardModel(state: device, snapshot: store.snapshot)
            if device.id == store.snapshot.thisDevice {
                XCTAssertTrue(card.actions.isEmpty)
            } else {
                XCTAssertEqual(card.actions.map(\.intent), [.remove(device.id)])
                XCTAssertTrue(card.actions[0].needsConfirmation)
            }
        }
        // Pressing Knock goes through the store to the controller and is remembered.
        store.perform(nearby.actions[0].intent)
        XCTAssertEqual(spy.calls, ["knock \(nearby.id)"])
        let after = PairingModel(snapshot: store.snapshot, pendingKnocks: store.pendingKnocks)
        XCTAssertFalse(after.nearby.first { $0.id == nearby.id }!.actions[0].isEnabled)
    }

    func testModelButtonsFollowInstallAndRunState() {
        let (store, _) = makeStore(.duoRunning)
        let rows = store.snapshot.models.map {
            ModelRowModel(model: $0, snapshot: store.snapshot, failureTarget: nil)
        }
        let running = rows.first { $0.id == MockFixtures.qwen4bit.repo }!
        XCTAssertEqual(running.actions.map(\.intent), [.stop])
        XCTAssertEqual(running.slices.count, 2)
        XCTAssertEqual(rows.count, 1)

        // Not installed yet, and fits: Install is enabled.
        var fresh = store.snapshot
        fresh.models = fresh.models.map { var m = $0; m.isRunning = false; m.install = .notInstalled; return m }
        let toInstall = ModelRowModel(model: fresh.models[0], snapshot: fresh, failureTarget: nil)
        XCTAssertEqual(toInstall.actions.map(\.intent), [.install(model: toInstall.id)])
        XCTAssertTrue(toInstall.actions[0].isEnabled)

        // Stopped, the installed model offers Start and Delete.
        var stopped = store.snapshot
        stopped.models = stopped.models.map { var m = $0; m.isRunning = false; return m }
        let idle = ModelRowModel(
            model: stopped.models.first { $0.id == MockFixtures.qwen4bit.repo }!, snapshot: stopped, failureTarget: nil)
        XCTAssertEqual(idle.actions.map(\.intent), [.start(model: idle.id), .delete(model: idle.id)])
    }

    func testShortfallComesFromPlacementFailureForTheRequestedModel() {
        let (store, _) = makeStore(.modelTooLarge)
        guard case .notEnoughMemory(let missing)? = store.snapshot.placementFailure else {
            return XCTFail("scenario should fail placement")
        }
        let requested = store.snapshot.models.first { $0.id == MockFixtures.qwen4bit.repo }!
        let row = ModelRowModel(model: requested, snapshot: store.snapshot, failureTarget: requested.id)
        XCTAssertEqual(row.shortfallBytes, missing)
        XCTAssertEqual(missing, ModelRowModel.neededMemory(MockFixtures.qwen4bit) - store.snapshot.lentMemoryBytes)
    }

    func testStartingStateWhenThisDeviceIsUnknown() {
        let (store, _) = makeStore(.starting)
        XCTAssertTrue(store.isStarting)
        XCTAssertFalse(makeStore(.firstLaunch).0.isStarting)
    }
}

@MainActor
final class ScenarioTests: XCTestCase {
    func testDuoRunsAtAPlausibleSpeed() {
        let mock = MockOrchardController(scenario: .duoRunning)
        let speed = mock.snapshot.lastGeneration!.tokensPerSecond
        XCTAssertTrue((20...30).contains(speed), "\(speed)")
        let layout = OrchardLayout(snapshot: mock.snapshot)
        XCTAssertTrue(layout.isPipeline)
        XCTAssertEqual(layout.chain.map(\.id), [MockFixtures.deskLaptop.id, MockFixtures.kitchenIPad.id])
        XCTAssertEqual(layout.chain.first?.layers?.lowerBound, 0)
        XCTAssertEqual(layout.chain.last?.layers?.upperBound, MockFixtures.qwen4bit.layerCount)
        XCTAssertEqual(APIStatus(snapshot: mock.snapshot), .ready(
            endpoint: MockFixtures.localEndpoint, modelID: MockFixtures.qwen4bit.repo, modelName: "Qwen4-35B-A3B"))
    }

    func testTrioChainShowsOnlyComputeDevices() {
        let snapshot = MockOrchardController(scenario: .trioKnocking).snapshot
        let layout = OrchardLayout(snapshot: snapshot)
        XCTAssertEqual(layout.chain.count, 3)
        XCTAssertEqual(layout.pipelineCount, 3)
        XCTAssertTrue(layout.chain.allSatisfy { $0.info.chip.canLendCompute })
        XCTAssertNotNil(DeviceCardModel(state: layout.chain[0], snapshot: snapshot).lendControl)
        XCTAssertNil(DeviceCardModel(state: layout.chain[1], snapshot: snapshot).lendControl)
    }

    func testMembersWithoutLayersFollowThePipeline() {
        var snapshot = MockOrchardController(scenario: .duoRunning).snapshot
        snapshot.devices.append(
            DeviceState(info: MockFixtures.studyDesktop, membership: .member, link: .wired, lentMemoryBytes: 8 * GiB))
        // A device that cannot lend compute never appears, even as a member.
        snapshot.devices.append(
            DeviceState(info: MockFixtures.atticDesktop, membership: .member, link: .wifi, lentMemoryBytes: 0))
        let layout = OrchardLayout(snapshot: snapshot)
        XCTAssertEqual(layout.pipelineCount, 2)
        XCTAssertEqual(layout.chain.map(\.id).last, MockFixtures.studyDesktop.id)
        XCTAssertFalse(layout.chain.contains { $0.id == MockFixtures.atticDesktop.id })
    }

    func testInstallProgressesToInstalled() {
        let mock = MockOrchardController(scenario: .installing)
        var changes = 0
        mock.onChange = { changes += 1 }
        XCTAssertEqual(mock.snapshot.models[0].id, MockFixtures.qwen4bit.repo)
        var last = 0.0
        for _ in 0..<60 {
            mock.tick()
            if case .downloading(let f) = mock.snapshot.models[0].install {
                XCTAssertGreaterThanOrEqual(f, last)
                last = f
            }
        }
        XCTAssertEqual(mock.snapshot.models[0].install, .installed)
        XCTAssertGreaterThan(mock.snapshot.models[0].localDiskBytes, 0)
        XCTAssertGreaterThan(changes, 0)
    }

    func testStartLoadsThenComputesWithFluctuatingTimes() {
        let mock = MockOrchardController(scenario: .duoRunning)
        mock.stop()
        mock.start(model: MockFixtures.qwen4bit.repo)
        XCTAssertEqual(APIStatus(snapshot: mock.snapshot), .starting(modelName: "Qwen4-35B-A3B"))
        for _ in 0..<10 { mock.tick() }
        var times = Set<Double>()
        for _ in 0..<5 {
            mock.tick()
            if case .computing(let ms) = mock.snapshot.devices[0].activity { times.insert(ms) }
        }
        XCTAssertGreaterThan(times.count, 1, "milliseconds per token should fluctuate")
        mock.stop()
        XCTAssertEqual(APIStatus(snapshot: mock.snapshot), .noModel)
        XCTAssertEqual(mock.calls, [.stop, .start(model: MockFixtures.qwen4bit.repo), .stop])
    }

    func testKnockIsAnsweredAfterAWhile() {
        let mock = MockOrchardController(scenario: .trioKnocking)
        let target = MockFixtures.livingRoomIPad.id
        mock.knock(target)
        XCTAssertEqual(mock.snapshot.devices.first { $0.id == target }?.membership, .discovered)
        for _ in 0..<6 { mock.tick() }
        XCTAssertEqual(mock.snapshot.devices.first { $0.id == target }?.membership, .member)
    }

    func testAcceptDeclineAndRemove() {
        let mock = MockOrchardController(scenario: .trioKnocking)
        mock.accept(MockFixtures.travelLaptop.id)
        XCTAssertEqual(mock.snapshot.devices.first { $0.id == MockFixtures.travelLaptop.id }?.membership, .member)
        mock.load(.trioKnocking)
        mock.decline(MockFixtures.travelLaptop.id)
        XCTAssertNil(mock.snapshot.devices.first { $0.id == MockFixtures.travelLaptop.id })
        mock.remove(MockFixtures.kitchenIPad.id)
        XCTAssertEqual(mock.snapshot.devices.first { $0.id == MockFixtures.kitchenIPad.id }?.membership, .discovered)
        XCTAssertNil(mock.snapshot.placement, "removing a host clears the placement")
    }

    func testLendingMoreMemoryShrinksTheShortfall() {
        let mock = MockOrchardController(scenario: .modelTooLarge)
        guard case .notEnoughMemory(let before)? = mock.snapshot.placementFailure else { return XCTFail() }
        mock.setLentMemory(12 * GiB)
        guard case .notEnoughMemory(let after)? = mock.snapshot.placementFailure else { return XCTFail() }
        XCTAssertEqual(before - after, 2 * GiB)
        mock.setLentMemory(99 * GiB)
        XCTAssertEqual(mock.snapshot.devices[0].lentMemoryBytes, MockFixtures.deskLaptop.maxLendableMemoryBytes)
    }

    func testUnreachableDevicePausesTheModel() {
        L10n.languageOverride = "en"
        defer { L10n.languageOverride = nil }
        let snapshot = MockOrchardController(scenario: .deviceUnreachable).snapshot
        XCTAssertEqual(OrchardSummaryModel(snapshot: snapshot).modelStatus, .paused)
        XCTAssertTrue(Notice.orchard(snapshot).contains { $0.kind == .problem })
        guard case .unavailable = APIStatus(snapshot: snapshot) else { return XCTFail() }
        let ipad = snapshot.devices.first { $0.id == MockFixtures.kitchenIPad.id }!
        XCTAssertEqual(ActivityDisplay(activity: ipad.activity, isReachable: ipad.isReachable).tone, .problem)
    }

    func testFirstLaunchIsAlone() {
        let snapshot = MockOrchardController(scenario: .firstLaunch).snapshot
        XCTAssertTrue(OrchardLayout(snapshot: snapshot).isAlone)
        XCTAssertTrue(PairingModel(snapshot: snapshot, pendingKnocks: []).isEmpty)
        XCTAssertEqual(EndpointSummary(snapshot: snapshot).state, .notServing)
        XCTAssertEqual(APIStatus(snapshot: snapshot), .noModel)
    }

    func testStoreFollowsControllerChanges() {
        let mock = MockOrchardController(scenario: .duoRunning)
        let store = OrchardStore(controller: mock)
        mock.load(.firstLaunch)
        XCTAssertEqual(store.snapshot.devices.count, 1)
    }
}

final class EndpointTests: XCTestCase {
    override func setUp() { L10n.languageOverride = "en" }
    override func tearDown() { L10n.languageOverride = nil }

    func testScopeIsReadFromTheHost() {
        XCTAssertEqual(ListeningScope(url: URL(string: "http://127.0.0.1:8747/v1")!), .thisDevice)
        XCTAssertEqual(ListeningScope(url: URL(string: "http://localhost:8747/v1")!), .thisDevice)
        XCTAssertEqual(ListeningScope(url: URL(string: "http://[::1]:8747/v1")!), .thisDevice)
        XCTAssertEqual(ListeningScope(url: URL(string: "http://192.168.1.20:8747/v1")!), .localNetwork)
        XCTAssertEqual(ListeningScope(url: URL(string: "http://desk-laptop.local:8747/v1")!), .localNetwork)
    }

    @MainActor
    func testEndpointSummaryFollowsTheModel() {
        let running = EndpointSummary(snapshot: MockOrchardController(scenario: .duoRunning).snapshot)
        XCTAssertEqual(running.state, .serving)
        XCTAssertEqual(running.address, MockFixtures.localEndpoint)
        XCTAssertEqual(running.scope, .thisDevice)
        XCTAssertEqual(running.stateText, "Serving Qwen4-35B-A3B")
        let idle = EndpointSummary(snapshot: MockOrchardController(scenario: .firstLaunch).snapshot)
        XCTAssertEqual(idle.state, .notServing)
        XCTAssertNil(idle.address)
        let broken = EndpointSummary(snapshot: MockOrchardController(scenario: .deviceUnreachable).snapshot)
        XCTAssertEqual(broken.state, .unavailable)
    }

    func testSnippetsAreReadyToPaste() {
        let snippets = ConnectionSnippets(endpoint: URL(string: "http://127.0.0.1:8747/v1")!, modelID: "example/m-4bit")
        XCTAssertEqual(snippets.baseURL, "http://127.0.0.1:8747/v1")
        XCTAssertEqual(snippets.ollamaBaseURL, "http://127.0.0.1:8747")
        XCTAssertEqual(
            snippets.curl,
            """
            curl http://127.0.0.1:8747/v1/chat/completions \\
              -H "Content-Type: application/json" \\
              -H "Authorization: Bearer pommier" \\
              -d '{"model": "example/m-4bit",
                   "messages": [{"role": "user", "content": "Hello"}]}'
            """)
    }
}

@MainActor
final class SingleModelTests: XCTestCase {
    func testOneCheckpointDescribedPlainly() {
        L10n.languageOverride = "en"
        defer { L10n.languageOverride = nil }
        let snapshot = MockOrchardController(scenario: .duoRunning).snapshot
        XCTAssertEqual(snapshot.models.map(\.id), [MockFixtures.qwen4bit.repo], "v0.1 has one checkpoint")
        let row = ModelRowModel(model: snapshot.models[0], snapshot: snapshot, failureTarget: nil)
        XCTAssertEqual(row.model.descriptor.displayName, "Qwen4-35B-A3B")
        XCTAssertEqual(row.capabilityText, "4-bit · text and images")
        XCTAssertEqual(row.specification, "40 layers · 20.2 GB download")
    }

    func testRunningWithAHostOutOfReachIsPausedNotShort() {
        L10n.languageOverride = "en"
        defer { L10n.languageOverride = nil }
        let snapshot = MockOrchardController(scenario: .deviceUnreachable).snapshot
        let row = ModelRowModel(model: snapshot.models[0], snapshot: snapshot, failureTarget: nil)
        XCTAssertTrue(row.isPaused)
        XCTAssertTrue(row.isProblem)
        XCTAssertEqual(row.statusText, "Paused: a device is missing")
        XCTAssertNil(row.shortfallBytes)
        XCTAssertEqual(row.lentBytes, 10 * MockFixtures.GiB + 17 * MockFixtures.GiB / 2)
        XCTAssertEqual(row.actions.map(\.intent), [.stop])
    }

    func testCardSaysHowMuchMemoryIsMissing() {
        L10n.languageOverride = "en"
        defer { L10n.languageOverride = nil }
        let snapshot = MockOrchardController(scenario: .firstLaunch).snapshot
        let row = ModelRowModel(model: snapshot.models[0], snapshot: snapshot, failureTarget: nil)
        XCTAssertEqual(row.shortfallBytes, ModelRowModel.neededMemory(MockFixtures.qwen4bit) - 9 * MockFixtures.GiB)
        XCTAssertEqual(row.shortfallText, "Short by 8.6 GB")
        XCTAssertEqual(row.actions.map(\.intent), [.install(model: row.id)])
        XCTAssertFalse(row.actions[0].isEnabled)
    }
}

@MainActor
final class LeftOutTests: XCTestCase {
    func testAMemberThePlacementLeavesOutSaysItIsNotNeeded() {
        L10n.languageOverride = "en"
        defer { L10n.languageOverride = nil }
        let snapshot = MockOrchardController(scenario: .memberLeftOut).snapshot
        XCTAssertEqual(snapshot.members.count, 3)
        let layout = OrchardLayout(snapshot: snapshot)
        XCTAssertEqual(layout.pipelineCount, 2)
        XCTAssertEqual(layout.chain.last?.id, MockFixtures.kitchenIPad.id, "after the pipeline")
        let cards = layout.chain.map { DeviceCardModel(state: $0, snapshot: snapshot) }
        XCTAssertEqual(cards.map(\.isLeftOut), [false, false, true])
        XCTAssertEqual(cards[2].layersText, "Not needed for this model")
        XCTAssertEqual(cards[2].actions.map(\.role), [.remove])
    }

    func testNoPlacementMeansNobodyIsLeftOut() {
        let snapshot = MockOrchardController(scenario: .modelTooLarge).snapshot
        XCTAssertTrue(snapshot.members.allSatisfy { !DeviceCardModel(state: $0, snapshot: snapshot).isLeftOut })
        // An unreachable member is out of reach, not "not needed".
        let unreachable = MockOrchardController(scenario: .deviceUnreachable).snapshot
        XCTAssertTrue(unreachable.members.allSatisfy { !DeviceCardModel(state: $0, snapshot: unreachable).isLeftOut })
    }
}

@MainActor
final class KnockQueueTests: XCTestCase {
    /// Knocks pop up one after another, in arrival order; incompatible ones can only be declined.
    func testKnocksQueueAndAnswerOneByOne() {
        let mock = MockOrchardController(scenario: .trioKnocking)
        mock.load(.trioKnocking)
        let store = OrchardStore(controller: mock)
        XCTAssertEqual(store.knockQueue.map(\.id), [MockFixtures.travelLaptop.id])

        // A second knock arrives: the attic desktop, which cannot lend compute.
        var snapshot = mock.snapshot
        let stub = SpyController(snapshot: snapshot)
        if let i = snapshot.devices.firstIndex(where: { $0.id == MockFixtures.atticDesktop.id }) {
            snapshot.devices[i].membership = .knocking
        }
        stub.snapshot = snapshot
        let queued = OrchardStore(controller: stub)
        let popups = PairingModel(snapshot: queued.snapshot, pendingKnocks: []).knocking
        XCTAssertEqual(popups.map(\.id), [MockFixtures.travelLaptop.id, MockFixtures.atticDesktop.id])
        XCTAssertEqual(popups[0].actions.map(\.role), [.accept, .decline])
        XCTAssertEqual(popups[1].actions.map(\.role), [.decline])

        // Answering the first one brings up the next.
        queued.perform(popups[0].actions[0].intent)
        XCTAssertEqual(stub.calls, ["accept \(MockFixtures.travelLaptop.id)"])
        stub.snapshot.devices.removeAll { $0.id == MockFixtures.travelLaptop.id }
        queued.refresh()
        XCTAssertEqual(queued.knockQueue.map(\.id), [MockFixtures.atticDesktop.id])

        store.perform(.accept(MockFixtures.travelLaptop.id))
        XCTAssertTrue(store.knockQueue.isEmpty)
    }

    func testSlicesSayWhatEachDeviceIsDoing() {
        L10n.languageOverride = "en"
        defer { L10n.languageOverride = nil }
        let snapshot = MockOrchardController(scenario: .installing).snapshot
        let model = snapshot.models.first { $0.id == MockFixtures.qwen4bit.repo }!
        let row = ModelRowModel(model: model, snapshot: snapshot, failureTarget: nil)
        XCTAssertEqual(row.slices.map(\.status), ["Downloading its part · 41%", "Downloading its part · 30%"])
    }
}

final class MeasurementReportTests: XCTestCase {
    private func host(_ info: DeviceInfo, link: LinkKind, layers: Range<Int>, ms: Double, latency: Double?) -> DeviceState {
        DeviceState(
            info: info, membership: .member, link: link, isReachable: true, lentMemoryBytes: 8 * GiB,
            usedMemoryBytes: 6 * GiB, layers: layers, activity: .computing(millisecondsPerToken: ms),
            latencyMilliseconds: latency)
    }

    private func runningSnapshot() -> OrchardSnapshot {
        let laptop = MockFixtures.deskLaptop, pad = MockFixtures.kitchenIPad
        let model = MockFixtures.qwen4bit
        return OrchardSnapshot(
            thisDevice: laptop.id,
            devices: [
                host(laptop, link: .thisDevice, layers: 0..<23, ms: 22.5, latency: nil),
                host(pad, link: .wired, layers: 23..<model.layerCount, ms: 24, latency: 1.1),
            ],
            models: [ModelState(descriptor: model, install: .installed, isRunning: true)],
            placement: Placement(
                model: model.repo,
                slices: [
                    .init(device: laptop.id, layers: 0..<23, memoryBytes: 6 * GiB, diskBytes: 0),
                    .init(device: pad.id, layers: 23..<model.layerCount, memoryBytes: 6 * GiB, diskBytes: 0),
                ], estimatedTokensPerSecond: 20),
            lastGeneration: GenerationStats(tokensPerSecond: 19.44, promptTokensPerSecond: 167, tokensGenerated: 200))
    }

    func testNothingToShareBeforeAModelAnswered() {
        var snapshot = runningSnapshot()
        snapshot.lastGeneration = nil
        XCTAssertNil(MeasurementReport(snapshot: snapshot, appVersion: "0.2 (3)"))
    }

    func testReportHoldsHardwareAndSpeedsButNoNameOrIdentifier() throws {
        let snapshot = runningSnapshot()
        let report = try XCTUnwrap(MeasurementReport(snapshot: snapshot, appVersion: "0.2 (3)"))
        XCTAssertTrue(report.body.hasPrefix("<!-- pommier-measurement: 1 -->"))
        XCTAssertTrue(report.body.contains("- Pommier: 0.2 (3)"))
        XCTAssertTrue(report.body.contains("- Generation: 19.4 tk/s"))
        XCTAssertTrue(report.body.contains("- Prompt reading: 167.0 tk/s"))
        XCTAssertTrue(report.body.contains("| macOS 26.2 | 23 | 22.5 ms | this device |  |"))
        XCTAssertTrue(report.body.contains("| iPadOS 26.2 |"))
        XCTAssertTrue(report.body.contains("| 24.0 ms | cable | 1.10 ms |"))
        for device in snapshot.devices {
            XCTAssertTrue(report.body.contains(device.info.modelIdentifier))
            XCTAssertFalse(report.body.contains(device.info.name), "device name in the report")
            XCTAssertFalse(report.body.contains(device.id.rawValue), "device identifier in the report")
        }
        XCTAssertEqual(report.issueURL.host, "github.com")
        XCTAssertTrue(report.issueURL.absoluteString.contains("/pierreclr/pommier/issues/new?title=Measurement"))
    }
}

@MainActor
final class MeshTests: XCTestCase {
    override func setUp() { L10n.languageOverride = "en" }

    func testNoMeshWithoutARoute() {
        XCTAssertNil(MeshModel(snapshot: MockOrchardController(scenario: .firstLaunch).snapshot))
        XCTAssertNil(MeshModel(snapshot: MockOrchardController(scenario: .installing).snapshot))
        let mock = MockOrchardController(scenario: .duoRunning)
        XCTAssertNotNil(MeshModel(snapshot: mock.snapshot))
        mock.stop()
        XCTAssertNil(MeshModel(snapshot: mock.snapshot))
    }

    func testDuoSharesOneLinkBothWays() throws {
        let mesh = try XCTUnwrap(MeshModel(snapshot: MockOrchardController(scenario: .duoRunning).snapshot))
        XCTAssertEqual(mesh.nodes.map(\.order), [1, 2])
        XCTAssertEqual(mesh.edges.count, 1)
        XCTAssertEqual(mesh.edges[0].label, "Wi-Fi · 4.2 ms")
        XCTAssertEqual(mesh.edges[0].traffic, [.init(hop: 1, forward: true), .init(hop: 2, forward: false)])
        XCTAssertEqual(mesh.legs.map(\.title), ["Desk laptop → Kitchen iPad", "Kitchen iPad → Desk laptop"])
        XCTAssertTrue(mesh.isFlowing)
    }

    /// Two devices cabled to this one and not to each other: the hop between them is drawn on
    /// the two cables, through this device, and never as a link of its own.
    func testARelayedHopUsesTheTwoLinksOfTheRelay() throws {
        let snapshot = MockOrchardController(scenario: .trioRelayed).snapshot
        let desk = MockFixtures.deskLaptop.id, study = MockFixtures.studyDesktop.id, pad = MockFixtures.kitchenIPad.id
        XCTAssertEqual(snapshot.hops.map(\.from), [desk, study, pad])
        XCTAssertEqual(snapshot.hops[1].route, .relayed(via: desk, inbound: .wired, outbound: .wired))

        let mesh = try XCTUnwrap(MeshModel(snapshot: snapshot))
        XCTAssertEqual(mesh.nodes.map(\.id), [desk, study, pad])
        XCTAssertEqual(mesh.nodes[0].caption, "This device · Layers 1 to 12 of 40")
        XCTAssertEqual(mesh.edges.map(\.id), ["0-1", "0-2"], "no link between the study desktop and the iPad")
        XCTAssertTrue(mesh.edges.allSatisfy { $0.kind == .wired })
        // Hop 2 goes up the first cable and down the second one.
        XCTAssertEqual(mesh.edges[0].traffic, [.init(hop: 1, forward: true), .init(hop: 2, forward: false)])
        XCTAssertEqual(mesh.edges[1].traffic, [.init(hop: 2, forward: true), .init(hop: 3, forward: false)])
        // Each cable keeps the round trip of its own direct hop; the relayed one stays on its hop.
        XCTAssertEqual(mesh.edges.map(\.label), ["Cable · 0.4 ms", "Cable · 0.5 ms"])
        XCTAssertEqual(mesh.legs[1].relay, "Desk laptop")
        XCTAssertEqual(mesh.legs[1].detail, "Through Desk laptop (Cable + Cable) · 1.1 ms")
        XCTAssertTrue(mesh.accessibilitySummary.contains("Study desktop → Kitchen iPad: Through Desk laptop"))
    }

    func testUnknownLinksAndOutsideRelaysAreSaidPlainly() throws {
        var snapshot = MockOrchardController(scenario: .duoRunning).snapshot
        let desk = MockFixtures.deskLaptop.id, pad = MockFixtures.kitchenIPad.id, hub = DeviceID("hub")
        snapshot.hops = [
            PipelineHop(from: desk, to: pad, route: .relayed(via: hub, inbound: nil, outbound: .wifi)),
            PipelineHop(from: pad, to: desk, route: .direct(nil)),
        ]
        let mesh = try XCTUnwrap(MeshModel(snapshot: snapshot))
        XCTAssertEqual(mesh.ringCount, 2)
        XCTAssertEqual(mesh.nodes.map(\.order), [1, 2, nil])
        XCTAssertEqual(mesh.nodes[2].caption, "Relay only")
        XCTAssertEqual(mesh.edges.map(\.id), ["0-2", "1-2", "0-1"])
        XCTAssertEqual(mesh.edges.map(\.label), ["Unknown link", "Wi-Fi", "Unknown link"])
        XCTAssertEqual(mesh.legs[0].detail, "Through hub (Unknown link + Wi-Fi)")
    }

    func testSnapshotsWithoutHopsStillDecode() throws {
        let snapshot = MockOrchardController(scenario: .trioRelayed).snapshot
        let data = try JSONEncoder().encode(snapshot)
        XCTAssertEqual(try JSONDecoder().decode(OrchardSnapshot.self, from: data), snapshot)
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        object["hops"] = nil
        let older = try JSONDecoder().decode(OrchardSnapshot.self, from: JSONSerialization.data(withJSONObject: object))
        XCTAssertTrue(older.hops.isEmpty)
    }

    func testNodesGoRoundClockwiseInsideTheUnitSquare() {
        XCTAssertTrue(MeshGeometry.unitPositions(count: 0).isEmpty)
        XCTAssertEqual(MeshGeometry.unitPositions(count: 1), [CGPoint(x: 0.5, y: 0.5)])
        XCTAssertEqual(MeshGeometry.unitPositions(count: 2), [CGPoint(x: 0, y: 0.5), CGPoint(x: 1, y: 0.5)])
        for count in 3...6 {
            let points = MeshGeometry.unitPositions(count: count)
            XCTAssertEqual(points.count, count)
            XCTAssertEqual(Set(points.map { "\(($0.x * 1000).rounded()),\(($0.y * 1000).rounded())" }).count, count)
            XCTAssertTrue(points.allSatisfy { (-0.001...1.001).contains($0.x) && (-0.001...1.001).contains($0.y) })
            XCTAssertEqual(points.map(\.y).min() ?? 1, 0, accuracy: 0.001)
            XCTAssertEqual(points.map(\.x).max() ?? 0, 1, accuracy: 0.001)
            // Shoelace sum: positive with y pointing down means clockwise on screen.
            var area = 0.0
            for i in 0..<count {
                let p = points[i], q = points[(i + 1) % count]
                area += Double(p.x * q.y - q.x * p.y)
            }
            XCTAssertGreaterThan(area, 0, "\(count) nodes")
        }
        // Three: the first on top, then bottom right, then bottom left.
        let three = MeshGeometry.unitPositions(count: 3)
        XCTAssertEqual(three[0].x, 0.5, accuracy: 0.001)
        XCTAssertGreaterThan(three[1].x, three[2].x)
    }

    func testTracesStopShortOfTheNodes() throws {
        let (p, q) = try XCTUnwrap(MeshGeometry.trimmed(from: .zero, to: CGPoint(x: 100, y: 0), inset: 30))
        XCTAssertEqual(p.x, 30, accuracy: 0.001)
        XCTAssertEqual(q.x, 70, accuracy: 0.001)
        XCTAssertNil(MeshGeometry.trimmed(from: .zero, to: CGPoint(x: 50, y: 0), inset: 30))
    }
}
