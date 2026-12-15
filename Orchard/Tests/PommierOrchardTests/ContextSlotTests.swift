import PommierAPI
import PommierCore
import PommierMesh
import XCTest
@testable import PommierOrchard

/// A session that keeps `slotCount` conversations and remembers what each slot has read, like the
/// engine's: a prompt that starts with all of a slot's tokens reads only the rest.
final class SlotSession: ServingSession, @unchecked Sendable {
    let tokenizer: Tokenizing = FakeTokenizer()
    let slotCount: Int
    let concurrentConversations: Int
    var localMemoryBytes: UInt64 { 0 }
    private let lock = NSLock()
    private var fed: [Int: [Int32]] = [:]
    private var _reads: [Int] = []
    private var _released: [Int] = []
    /// When set, `step` waits until it is cleared: the generation stays in its slot.
    private var _held = false
    private var _shared: Int?

    init(slotCount: Int, concurrentConversations: Int = 2) {
        self.slotCount = slotCount
        self.concurrentConversations = concurrentConversations
    }

    /// The slot of each `read`, in order.
    var reads: [Int] { lock.withLock { _reads } }
    var released: [Int] { lock.withLock { _released } }
    var holdSteps: Bool {
        get { lock.withLock { _held } }
        set { lock.withLock { _held = newValue } }
    }

    /// The slot a new conversation would copy its start from.
    var shared: Int? {
        get { lock.withLock { _shared } }
        set { lock.withLock { _shared = newValue } }
    }

    func sharedSlot(prompt: [Int32]) -> Int? { shared }

    func connect(route: [RouteHop]) async throws {}
    func disconnect() {}
    func probeLinks() async throws -> [LinkMeasurement] { [] }
    func shutdown() async {}

    func keptTokens(prompt: [Int32], slot: Int) -> Int {
        let known = lock.withLock { fed[slot] ?? [] }
        return !known.isEmpty && prompt.count > known.count && prompt.starts(with: known) ? known.count : 0
    }

    func read(prompt: [Int32], images: [Data]) async throws -> (token: Int32, step: ServingStep, promptTokens: Int) {
        try await read(prompt: prompt, images: images, slot: 0)
    }

    func read(prompt: [Int32], images: [Data], slot: Int) async throws -> (token: Int32, step: ServingStep, promptTokens: Int) {
        let kept = keptTokens(prompt: prompt, slot: slot)
        lock.withLock {
            _reads.append(slot)
            fed[slot] = prompt
        }
        let step = ServingStep(token: 7, timings: [], roundTripMicroseconds: 0, networkMicroseconds: 0, cachedTokens: kept)
        return (7, step, prompt.count)
    }

    func step(_ token: Int32) async throws -> ServingStep { try await step(token, slot: 0) }

    func step(_ token: Int32, slot: Int) async throws -> ServingStep {
        while holdSteps { try await Task.sleep(nanoseconds: 1_000_000) }
        lock.withLock { fed[slot]?.append(token) }
        return ServingStep(token: 7, timings: [], roundTripMicroseconds: 0, networkMicroseconds: 0)
    }

    func release(slot: Int) async throws {
        lock.withLock {
            fed[slot] = nil
            _released.append(slot)
        }
    }
}

final class ContextSlotTests: XCTestCase {
    func generator(_ session: SlotSession) -> OrchardGenerator {
        OrchardGenerator(
            session: { .success(session) }, capacity: { session.concurrentConversations }, deviceName: { $0.rawValue },
            finished: { _ in })
    }

    /// Runs one request to its end; returns the cached prompt tokens it reported.
    @discardableResult
    func run(_ generator: OrchardGenerator, _ prompt: [Int], key: String? = nil, maxTokens: Int = 2) async throws -> Int? {
        var cached: Int?
        let request = GenerationRequest(promptTokenIDs: prompt, maxTokens: maxTokens, stopTokenIDs: [], cacheKey: key)
        for try await event in generator.generate(request) {
            if case .measurements(let measurements) = event { cached = measurements.cachedPromptTokens }
        }
        return cached
    }

    func testTheNextTurnGoesBackToItsSlotAndReportsWhatItKept() async throws {
        let session = SlotSession(slotCount: 4)
        let generator = generator(session)
        let first = try await run(generator, [1, 2, 3])
        XCTAssertEqual(first, 0)
        // Another conversation takes an empty slot rather than overwriting the first.
        try await run(generator, [9, 9, 9])
        XCTAssertEqual(session.reads, [0, 1])
        // The first conversation's next turn: its prompt, the token generated after it (7), more.
        let next = try await run(generator, [1, 2, 3, 7, 4, 5])
        XCTAssertEqual(session.reads, [0, 1, 0])
        XCTAssertEqual(next, 4)
        let usage = await generator.contextUsage()
        XCTAssertEqual(usage, ContextUsage(held: 2, limit: 4))
        let capacity = await generator.concurrentGenerations()
        XCTAssertEqual(capacity, 2)
    }

    func testTheLongestKeptPrefixWins() async throws {
        let session = SlotSession(slotCount: 4)
        let generator = generator(session)
        try await run(generator, [1, 2], maxTokens: 1)        // slot 0 holds [1, 2]
        try await run(generator, [1, 2, 3, 4], maxTokens: 1)  // continues slot 0: [1, 2, 3, 4]
        try await run(generator, [1, 2, 5], maxTokens: 1)     // slot 0 is no prefix of it: slot 1
        XCTAssertEqual(session.reads, [0, 0, 1])
        let cached = try await run(generator, [1, 2, 3, 4, 6], maxTokens: 1)
        XCTAssertEqual(session.reads, [0, 0, 1, 0])
        XCTAssertEqual(cached, 4)
    }

    func testWhenEverySlotHoldsSomethingTheLeastRecentlyUsedIsOverwritten() async throws {
        let session = SlotSession(slotCount: 3)
        let generator = generator(session)
        try await run(generator, [1, 1])
        try await run(generator, [2, 2])
        try await run(generator, [3, 3])
        XCTAssertEqual(session.reads, [0, 1, 2])
        // Slot 0 is used again: slot 1 is now the oldest.
        try await run(generator, [1, 1, 7, 8])
        let cached = try await run(generator, [4, 4])
        XCTAssertEqual(session.reads, [0, 1, 2, 0, 1])
        XCTAssertEqual(cached, 0)
        let usage = await generator.contextUsage()
        XCTAssertEqual(usage?.held, 3)
    }

    func testTheSlotAPromptWouldCopyFromIsOverwrittenLast() async throws {
        let session = SlotSession(slotCount: 3)
        let generator = generator(session)
        try await run(generator, [1, 1])
        try await run(generator, [2, 2])
        try await run(generator, [3, 3])
        // Slot 0 is the oldest, but the new conversation would copy its start: slot 1 goes.
        session.shared = 0
        try await run(generator, [4, 4])
        XCTAssertEqual(session.reads, [0, 1, 2, 1])
        // Without anything to copy, the oldest goes as before.
        session.shared = nil
        try await run(generator, [5, 5])
        XCTAssertEqual(session.reads, [0, 1, 2, 1, 0])
        // An empty slot is still taken before any overwrite.
        let released = await generator.releaseIdleContexts()
        XCTAssertEqual(released, 3)
        session.shared = 1
        try await run(generator, [6, 6])
        try await run(generator, [7, 7])
        XCTAssertEqual(Array(session.reads.suffix(2)), [0, 1])

        // When the source is the only idle slot, it is taken all the same.
        let small = SlotSession(slotCount: 1)
        let single = self.generator(small)
        try await run(single, [1, 1])
        small.shared = 0
        try await run(single, [2, 2])
        XCTAssertEqual(small.reads, [0, 0])
    }

    func testAKeyGoesBackToItsSlotBeforeAnyPrefix() async throws {
        let session = SlotSession(slotCount: 4)
        let generator = generator(session)
        try await run(generator, [1, 2, 3], key: "agent-a", maxTokens: 1)   // slot 0
        try await run(generator, [5, 6], key: "agent-b", maxTokens: 1)      // slot 1
        // The prompt continues slot 0's conversation, but the key is slot 1's.
        let cached = try await run(generator, [1, 2, 3, 4], key: "agent-b", maxTokens: 1)
        XCTAssertEqual(session.reads, [0, 1, 1])
        XCTAssertEqual(cached, 0)
        // An unknown key falls back to the prefix, and the slot takes the key.
        try await run(generator, [1, 2, 3, 9], key: "agent-c", maxTokens: 1)
        XCTAssertEqual(session.reads, [0, 1, 1, 0])
        let released = await generator.releaseContexts(key: "agent-a")
        XCTAssertEqual(released, 0)
        let renamed = await generator.releaseContexts(key: "agent-c")
        XCTAssertEqual(renamed, 1)
        XCTAssertEqual(session.released, [0])
    }

    func testASlotThatIsGeneratingIsNeitherTakenNorReleased() async throws {
        let session = SlotSession(slotCount: 2)
        let generator = generator(session)
        try await run(generator, [8, 8], key: "idle")   // slot 0, idle afterwards
        session.holdSteps = true
        let busy = Task { try await self.run(generator, [1, 2, 3], key: "busy", maxTokens: 3) }
        for _ in 0..<500 where generator.running == 0 { try await Task.sleep(nanoseconds: 2_000_000) }
        XCTAssertEqual(generator.running, 1)
        XCTAssertEqual(session.reads, [0, 1])
        // Same key, and its slot is generating: the request goes elsewhere (the only idle slot).
        let other = Task { try await self.run(generator, [1, 2, 3, 7, 4], key: "busy", maxTokens: 3) }
        for _ in 0..<500 where generator.running == 1 { try await Task.sleep(nanoseconds: 2_000_000) }
        XCTAssertEqual(session.reads, [0, 1, 0])
        // Both slots generate: nothing can be released, and a third request finds no slot.
        let none = await generator.releaseIdleContexts()
        XCTAssertEqual(none, 0)
        let byKey = await generator.releaseContexts(key: "busy")
        XCTAssertEqual(byKey, 0)
        do {
            try await run(generator, [4, 4])
            XCTFail("a third generation found a slot")
        } catch {
            XCTAssertTrue(error is OrchardUnavailable)
        }
        session.holdSteps = false
        _ = try await busy.value
        _ = try await other.value
        let all = await generator.releaseIdleContexts()
        XCTAssertEqual(all, 2)
        XCTAssertEqual(Set(session.released), [0, 1])
        let usage = await generator.contextUsage()
        XCTAssertEqual(usage, ContextUsage(held: 0, limit: 2))
    }

    func testReleasedSlotsAreEmptyAgain() async throws {
        let session = SlotSession(slotCount: 2)
        let generator = generator(session)
        try await run(generator, [1, 1], key: "a")
        try await run(generator, [2, 2], key: "b")
        let released = await generator.releaseContexts(key: "a")
        XCTAssertEqual(released, 1)
        let again = await generator.releaseContexts(key: "a")
        XCTAssertEqual(again, 0)
        // Slot 0 holds nothing: a new conversation goes there rather than over "b".
        try await run(generator, [3, 3])
        XCTAssertEqual(session.reads, [0, 1, 0])
        // "b" was not touched: its next turn reads only what is new.
        let cached = try await run(generator, [2, 2, 7, 5], key: "b")
        XCTAssertEqual(cached, 3)
    }
}
