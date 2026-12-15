import XCTest
@testable import PommierOrchard

/// The pipeline as `SharedContexts.read` drives it: what it was asked, in order.
private final class SharingPipeline: @unchecked Sendable {
    enum Call: Equatable {
        case fork(from: Int, to: Int, tokens: Int)
        case read(slot: Int, keeping: Int, marks: [Int])
    }

    struct Refused: Error {}

    /// A read the test holds open: it goes as far as the test says, and ends when it says.
    final class Gate: @unchecked Sendable {
        enum Command { case reach(Int), finish, fail }
        private let commands: AsyncStream<Command>
        private let continuation: AsyncStream<Command>.Continuation
        init() { (commands, continuation) = AsyncStream<Command>.makeStream() }

        /// Every stage has read `tokens` tokens of the prompt.
        func reach(_ tokens: Int) { continuation.yield(.reach(tokens)) }
        func finish() { continuation.yield(.finish) }
        func fail() { continuation.yield(.fail) }

        func run(_ progress: (Int) -> Void) async throws {
            for await command in commands {
                switch command {
                case .reach(let tokens): progress(tokens)
                case .finish: return
                case .fail: throw Refused()
                }
            }
            throw CancellationError()
        }
    }

    let sharing = SharedContexts()
    let turnEnd: Int32 = 9
    private let lock = NSLock()
    private var heldCalls: [Call] = []
    private var heldLogs: [String] = []
    private var gates: [Int: Gate] = [:]
    var calls: [Call] { lock.withLock { heldCalls } }
    var logs: [String] { lock.withLock { heldLogs } }
    /// The copies fail.
    var refusesForks = false
    /// Runs while the stages make a copy.
    var duringFork: () -> Void = {}

    /// The next read into `slot` stays open until the gate ends it.
    func hold(slot: Int) -> Gate {
        let gate = Gate()
        lock.withLock { gates[slot] = gate }
        return gate
    }

    /// What was asked for `slot`.
    func calls(slot: Int) -> [Call] {
        calls.filter {
            switch $0 {
            case .fork(_, let to, _): return to == slot
            case .read(let into, _, _): return into == slot
            }
        }
    }

    /// Reads `prompt` into `slot`; returns the tokens it did not have to read.
    @discardableResult
    func read(_ prompt: [Int32], slot: Int, kept: Int = 0) async throws -> Int {
        let (_, shared) = try await sharing.read(
            prompt: prompt, slot: slot, kept: kept, turnEnd: turnEnd, log: { line in self.lock.withLock { self.heldLogs.append(line) } },
            fork: { source, tokens in
                self.lock.withLock { self.heldCalls.append(.fork(from: source, to: slot, tokens: tokens)) }
                self.duringFork()
                if self.refusesForks { throw Refused() }
            },
            read: { keeping, marks, progress in
                let gate = self.lock.withLock { () -> Gate? in
                    self.heldCalls.append(.read(slot: slot, keeping: keeping, marks: marks))
                    return self.gates.removeValue(forKey: slot)
                }
                try await gate?.run(progress)
            })
        return shared?.tokens ?? kept
    }

    /// Waits until `condition` holds (the other tasks of a test run meanwhile).
    func until(_ what: String, _ condition: () -> Bool) async throws {
        for _ in 0..<2000 where !condition() { try await Task.sleep(nanoseconds: 1_000_000) }
        XCTAssertTrue(condition(), what)
    }
}

final class ContextSharingTests: XCTestCase {
    /// `count` tokens that end a turn: what several agents open with.
    func system(_ count: Int, _ token: Int32 = 1) -> [Int32] { [Int32](repeating: token, count: count - 1) + [9] }

    func testANewConversationCopiesTheStartAnotherSlotHolds() async throws {
        let pipeline = SharingPipeline()
        let tools = system(1100)
        // The first conversation reads everything, and its stages mark the end of its first turn.
        let first = try await pipeline.read(tools + [2, 3, 4], slot: 0)
        XCTAssertEqual(first, 0)
        XCTAssertEqual(pipeline.calls, [.read(slot: 0, keeping: 0, marks: [1100])])
        XCTAssertEqual(pipeline.sharing.source(for: tools + [5, 6])?.slot, 0)
        // The second one starts like it: a copy, then the two tokens that differ.
        let second = try await pipeline.read(tools + [5, 6], slot: 1)
        XCTAssertEqual(second, 1100)
        XCTAssertEqual(Array(pipeline.calls.dropFirst()), [.fork(from: 0, to: 1, tokens: 1100), .read(slot: 1, keeping: 1100, marks: [])])
        XCTAssertEqual(pipeline.logs, ["context shared: 1100 tokens copied from slot 0, 2 new"])
        // The copy kept the mark: once slot 0 holds something else, slot 1 is the source.
        try await pipeline.read([7, 7, 7], slot: 0)
        let third = try await pipeline.read(tools + [8], slot: 2)
        XCTAssertEqual(third, 1100)
        XCTAssertEqual(Array(pipeline.calls.suffix(2)), [.fork(from: 1, to: 2, tokens: 1100), .read(slot: 2, keeping: 1100, marks: [])])
        // A slot's own conversation is not a source for itself, and a prompt that is all of the
        // shared start leaves nothing to read: it is read whole.
        XCTAssertNil(pipeline.sharing.source(for: [7, 7, 7, 1], into: 0))
        XCTAssertNil(pipeline.sharing.source(for: tools))
    }

    func testTheNextTurnOfASlotIsNotACopy() async throws {
        let pipeline = SharingPipeline()
        let tools = system(1100)
        try await pipeline.read(tools + [2], slot: 0)
        try await pipeline.read(tools + [3], slot: 1)
        // Slot 1's own conversation goes on: nothing is copied, nothing is marked.
        let kept = try await pipeline.read(tools + [3, 7, 4], slot: 1, kept: 1102)
        XCTAssertEqual(kept, 1102)
        XCTAssertEqual(pipeline.calls.last, .read(slot: 1, keeping: 1102, marks: []))
        // And it can still be copied from its mark.
        try await pipeline.read([5], slot: 0)
        XCTAssertEqual(pipeline.sharing.source(for: tools + [6])?.slot, 1)
    }

    func testAStartShorterThanTheThresholdIsReadAgain() async throws {
        let short = [Int32](repeating: 1, count: SharedContexts.minimumTokens - 1)
        let enough = [Int32](repeating: 1, count: SharedContexts.minimumTokens)
        // A mark below the threshold is not copied from; at the threshold it is.
        let sharing = SharedContexts()
        sharing.record(slot: 0, prompt: short + [2], marks: [short.count])
        XCTAssertNil(sharing.source(for: short + [3]))
        sharing.record(slot: 1, prompt: enough + [2], marks: [enough.count])
        XCTAssertEqual(sharing.source(for: enough + [3]), sharing.source(for: enough + [3, 4]))
        XCTAssertEqual(sharing.source(for: enough + [3])?.tokens, SharedContexts.minimumTokens)
        XCTAssertEqual(sharing.source(for: enough + [3])?.slot, 1)
        // The longest start wins.
        sharing.record(slot: 2, prompt: enough + [3, 3, 3], marks: [enough.count, enough.count + 2])
        XCTAssertEqual(sharing.source(for: enough + [3, 3, 4])?.slot, 2)
        XCTAssertEqual(sharing.source(for: enough + [3, 3, 4])?.tokens, enough.count + 2)
        // A mark beyond what the prompts share is of no use.
        XCTAssertEqual(sharing.source(for: enough + [3, 5])?.tokens, enough.count)

        // Two prompts alike for less than the threshold: no mark, the third reads everything too.
        let pipeline = SharingPipeline()
        try await pipeline.read(short + [2, 2], slot: 0)
        try await pipeline.read(short + [3, 3], slot: 1)
        try await pipeline.read(short + [4, 4], slot: 2)
        XCTAssertEqual(pipeline.calls, (0..<3).map { .read(slot: $0, keeping: 0, marks: []) })
        XCTAssertEqual(pipeline.logs, [])
    }

    func testPromptsThatPartWithoutAFirstTurnAreMarkedWhereTheyPart() async throws {
        let pipeline = SharingPipeline()
        // A first turn too short for a mark of its own, then 300 tokens the prompts share.
        let start = system(40) + [Int32](repeating: 3, count: 260)
        try await pipeline.read(start + [4, 4], slot: 0)
        // The second prompt cannot copy (slot 0 has no mark) but is marked where it parts from it.
        let second = try await pipeline.read(start + [5, 5], slot: 1)
        XCTAssertEqual(second, 0)
        // The third one copies from the second.
        let third = try await pipeline.read(start + [6], slot: 2)
        XCTAssertEqual(third, 300)
        XCTAssertEqual(pipeline.calls, [
            .read(slot: 0, keeping: 0, marks: []), .read(slot: 1, keeping: 0, marks: [300]),
            .fork(from: 1, to: 2, tokens: 300), .read(slot: 2, keeping: 300, marks: []),
        ])
    }

    func testACopyNeverReachesIntoAGeneratedTurn() async throws {
        let pipeline = SharingPipeline()
        let tools = system(1100)
        let opening = tools + [Int32](repeating: 2, count: 50)
        try await pipeline.read(opening, slot: 0)
        // Its next turn: the client writes the generated turn in 400 tokens of its own (the stages
        // hold the model's, maybe not as many), then asks again. The slot keeps its conversation.
        let written = opening + [Int32](repeating: 5, count: 400) + [9]
        try await pipeline.read(written + [6, 6], slot: 0, kept: written.count)
        // A new conversation starts like all of that, generated turn included: the copy stops at
        // the mark inside the first prompt, and the read marks nothing beyond that prompt.
        let copied = try await pipeline.read(written + [7, 7], slot: 1)
        XCTAssertEqual(copied, 1100)
        XCTAssertEqual(Array(pipeline.calls.suffix(2)), [
            .fork(from: 0, to: 1, tokens: 1100), .read(slot: 1, keeping: 1100, marks: []),
        ])

        // Without a mark in the first prompt there is nothing to copy; the new conversation is
        // marked where it leaves slot 0's FIRST prompt, not where it leaves what the client wrote.
        let other = SharingPipeline()
        let first = system(40) + [Int32](repeating: 2, count: 560)
        try await other.read(first, slot: 0)
        let longer = first + [Int32](repeating: 5, count: 400) + [9]
        try await other.read(longer + [6], slot: 0, kept: longer.count)
        let none = try await other.read(longer + [7], slot: 1)
        XCTAssertEqual(none, 0)
        XCTAssertEqual(other.calls.last, .read(slot: 1, keeping: 0, marks: [first.count]))
    }

    func testACopyThatFailsIsLoggedOnceAndThePromptIsReadWhole() async throws {
        let pipeline = SharingPipeline()
        let tools = system(1100)
        try await pipeline.read(tools + [2], slot: 0)
        pipeline.refusesForks = true
        let cached = try await pipeline.read(tools + [3], slot: 1)
        XCTAssertEqual(cached, 0)
        XCTAssertEqual(Array(pipeline.calls.dropFirst()), [.fork(from: 0, to: 1, tokens: 1100), .read(slot: 1, keeping: 0, marks: [1100])])
        XCTAssertEqual(pipeline.logs.count, 1)
        XCTAssertTrue(pipeline.logs[0].hasPrefix("context not shared: copying 1100 tokens from slot 0 failed"), pipeline.logs[0])
        // Slot 0's mark is not tried again; slot 1 read the prompt itself and can be copied.
        pipeline.refusesForks = false
        let next = try await pipeline.read(tools + [4], slot: 2)
        XCTAssertEqual(next, 1100)
        XCTAssertEqual(pipeline.calls[pipeline.calls.count - 2], .fork(from: 1, to: 2, tokens: 1100))
    }

    func testACopyFromASlotThatStartedAgainMeanwhileIsNotUsed() async throws {
        let pipeline = SharingPipeline()
        let tools = system(1100)
        try await pipeline.read(tools + [2], slot: 0)
        // While the stages copy, slot 0 is released (or read into from a fresh conversation).
        pipeline.duringFork = { pipeline.sharing.forget(slot: 0) }
        let cached = try await pipeline.read(tools + [3], slot: 1)
        XCTAssertEqual(cached, 0)
        XCTAssertEqual(pipeline.calls.last, .read(slot: 1, keeping: 0, marks: [1100]))
        XCTAssertEqual(pipeline.logs.count, 1)
        // The pipeline opened again: nothing is known of any slot.
        pipeline.duringFork = {}
        pipeline.sharing.forgetAll()
        XCTAssertNil(pipeline.sharing.source(for: tools + [4]))
    }

    func testAConversationKeepsAFewMarksOnly() {
        let sharing = SharedContexts()
        let prompt = system(1100) + [Int32](repeating: 2, count: 600)
        sharing.record(slot: 0, prompt: system(1100) + [Int32](repeating: 2, count: 400) + [3], marks: [])
        // The end of the first turn and the point where the prompt leaves slot 0's.
        XCTAssertEqual(sharing.marks(reading: prompt, into: 1, from: 0, kept: [], turnEnd: 9), [1100, 1500])
        // Read from a copy of the first turn: only the second is new.
        XCTAssertEqual(sharing.marks(reading: prompt, into: 1, from: 1100, kept: [1100], turnEnd: 9), [1500])
        // No room left.
        XCTAssertEqual(
            sharing.marks(reading: prompt, into: 1, from: 1100, kept: [200, 400, 600, 800, 900, 1000, 1050, 1100], turnEnd: 9), [])
    }

    /// Three coding agents: a system prompt of 3,331 tokens, 7,380 tokens alike, 7,560 in all.
    func agent(_ task: Int32) -> [Int32] {
        system(3331) + [Int32](repeating: 2, count: 4049) + [Int32](repeating: task, count: 180)
    }

    func testTheSecondConversationOfAKindReadsLessThanAStrideAgain() async throws {
        let pipeline = SharingPipeline()
        // Nothing to compare the first prompt to: it is marked after its first turn and every
        // 1,024 tokens, the last mark being left to a copy.
        try await pipeline.read(agent(3), slot: 0)
        XCTAssertEqual(pipeline.calls, [.read(slot: 0, keeping: 0, marks: [2048, 3072, 3331, 4096, 5120, 6144, 7168])])
        // The second one shares 7,380 tokens with it: it copies 7,168 of them.
        let second = try await pipeline.read(agent(4), slot: 1)
        XCTAssertEqual(second, 7168)
        XCTAssertEqual(pipeline.calls(slot: 1), [.fork(from: 0, to: 1, tokens: 7168), .read(slot: 1, keeping: 7168, marks: [])])
        let third = try await pipeline.read(agent(5), slot: 2)
        XCTAssertEqual(third, 7168)
        XCTAssertEqual(pipeline.logs.last, "context shared: 7168 tokens copied from slot 0, 392 new")
        // A prompt that parts earlier finds the mark below: at most a stride is read again.
        let early = Array(agent(3).prefix(5000)) + [6, 6]
        XCTAssertEqual(pipeline.sharing.source(for: early)?.tokens, 4096)
    }

    func testMarksAlongThePromptAreCounted() async throws {
        // A long prompt keeps the marks nearest its end.
        let sharing = SharedContexts()
        let long = system(3331) + [Int32](repeating: 2, count: 26_669)
        XCTAssertEqual(
            sharing.marks(reading: long, into: 0, from: 0, kept: [], turnEnd: 9), [3331, 24576, 25600, 26624, 27648, 28672, 29696])
        // A conversation never keeps more than a stage accepts, the mark left to a copy included.
        XCTAssertLessThan(sharing.marks(reading: long, into: 0, from: 0, kept: [], turnEnd: 9).count, SharedContexts.markLimit)

        // Two kinds of agents, each marked along its prompt: 14 marks, which their copies share.
        let pipeline = SharingPipeline()
        try await pipeline.read(agent(3), slot: 0)
        try await pipeline.read(agent(4), slot: 1)
        try await pipeline.read([7] + agent(3), slot: 2)
        try await pipeline.read([7] + agent(4), slot: 3)
        XCTAssertEqual(pipeline.calls(slot: 2).last, .read(slot: 2, keeping: 0, marks: [2048, 3072, 3332, 4096, 5120, 6144, 7168]))
        XCTAssertEqual(pipeline.calls(slot: 3).first, .fork(from: 2, to: 3, tokens: 7168))
        // A third kind: the budget leaves it its first turn and one mark along the prompt.
        try await pipeline.read([8, 8] + agent(3), slot: 4)
        XCTAssertEqual(pipeline.calls(slot: 4), [.read(slot: 4, keeping: 0, marks: [3333, 7168])])
        // Once a kind is gone from every slot, its marks are free again.
        try await pipeline.read([1, 2, 3], slot: 0)
        try await pipeline.read([1, 2, 3], slot: 1)
        try await pipeline.read([5, 5] + agent(3), slot: 5)
        XCTAssertEqual(pipeline.calls(slot: 5), [.read(slot: 5, keeping: 0, marks: [2048, 3072, 3333, 4096, 5120, 6144, 7168])])
    }

    func testAPromptThatStartsLikeOneBeingReadWaitsForItsMark() async throws {
        let pipeline = SharingPipeline()
        let start = [Int32](repeating: 1, count: 2200)
        // Three agents at once: the first one reads, and its read is held open.
        let gate = pipeline.hold(slot: 0)
        async let first = pipeline.read(start + [2, 2], slot: 0)
        try await pipeline.until("the first read started") { pipeline.calls == [.read(slot: 0, keeping: 0, marks: [1024, 2048])] }
        // The two others wait for the first one's mark below what they share, and ask for nothing.
        XCTAssertEqual(pipeline.sharing.ahead(for: start + [3, 3], into: 1)?.tokens, 2048)
        async let second = pipeline.read(start + [3, 3], slot: 1)
        try await pipeline.until("the second waits") { pipeline.sharing.waiting == 1 }
        // Only a read under way is waited for: the third does not wait for the second, which waits.
        XCTAssertEqual(pipeline.sharing.ahead(for: start + [3, 3, 4], into: 2)?.slot, 0)
        async let third = pipeline.read(start + [3, 3, 4], slot: 2)
        try await pipeline.until("the third waits") { pipeline.sharing.waiting == 2 }
        gate.reach(1024)
        try await Task.sleep(nanoseconds: 30_000_000)
        XCTAssertEqual(pipeline.sharing.waiting, 2)
        XCTAssertEqual(pipeline.calls.count, 1)
        // The mark is there: both copy from it while the first one still reads.
        gate.reach(2048)
        let copied = try await [second, third]
        XCTAssertEqual(copied, [2048, 2048])
        XCTAssertEqual(pipeline.sharing.waiting, 0)
        XCTAssertEqual(pipeline.calls(slot: 1), [.fork(from: 0, to: 1, tokens: 2048), .read(slot: 1, keeping: 2048, marks: [])])
        XCTAssertEqual(pipeline.calls(slot: 2).first, .fork(from: 0, to: 2, tokens: 2048))
        XCTAssertEqual(pipeline.calls(slot: 0).count, 1)
        let waited = pipeline.logs.filter { $0.hasPrefix("context shared after waiting ") }
        XCTAssertEqual(waited.count, 2, "\(pipeline.logs)")
        XCTAssertTrue(waited[0].contains(" s for slot 0: 2048 tokens copied, "), waited[0])
        gate.finish()
        let whole = try await first
        XCTAssertEqual(whole, 0)
        // A prompt that comes once the mark is there copies at once.
        let late = try await pipeline.read(start + [5], slot: 3)
        XCTAssertEqual(late, 2048)
    }

    func testAWaitEndsWhenTheReadItWaitsForFails() async throws {
        let pipeline = SharingPipeline()
        let start = [Int32](repeating: 1, count: 2500)
        let gate = pipeline.hold(slot: 0)
        async let first = pipeline.read(start + [2, 2], slot: 0)
        try await pipeline.until("the first read started") { pipeline.calls.count == 1 }
        async let second = pipeline.read(start + [3, 3], slot: 1)
        try await pipeline.until("the second waits") { pipeline.sharing.waiting == 1 }
        gate.fail()
        do {
            _ = try await first
            XCTFail("the read did not fail")
        } catch {}
        // The second one reads everything itself, at once; nothing of slot 0 is copied any more.
        let copied = try await second
        XCTAssertEqual(copied, 0)
        XCTAssertEqual(pipeline.calls(slot: 1), [.read(slot: 1, keeping: 0, marks: [1024, 2048])])
        XCTAssertEqual(pipeline.logs.count, 1)
        XCTAssertTrue(pipeline.logs[0].hasPrefix("context not shared: slot 0 stopped reading after "), pipeline.logs[0])
        XCTAssertEqual(pipeline.sharing.source(for: start + [4])?.slot, 1)
    }

    func testARequestCancelledWhileItWaitsAsksForNothing() async throws {
        let pipeline = SharingPipeline()
        let start = [Int32](repeating: 1, count: 2500)
        let gate = pipeline.hold(slot: 0)
        async let first = pipeline.read(start + [2, 2], slot: 0)
        try await pipeline.until("the first read started") { pipeline.calls.count == 1 }
        let second = Task { try await pipeline.read(start + [3, 3], slot: 1) }
        try await pipeline.until("the second waits") { pipeline.sharing.waiting == 1 }
        second.cancel()
        do {
            _ = try await second.value
            XCTFail("the cancelled request went on")
        } catch is CancellationError {}
        XCTAssertEqual(pipeline.sharing.waiting, 0)
        XCTAssertEqual(pipeline.calls(slot: 1), [])
        // A request cancelled before it waits does not wait either.
        let third = Task { () -> Int in
            withUnsafeCurrentTask { $0?.cancel() }
            return try await pipeline.read(start + [4, 4], slot: 2)
        }
        do {
            _ = try await third.value
            XCTFail("the cancelled request went on")
        } catch is CancellationError {}
        XCTAssertEqual(pipeline.calls(slot: 2), [])
        // The read it waited for is not disturbed.
        gate.reach(2048)
        gate.finish()
        _ = try await first
        XCTAssertEqual(pipeline.sharing.source(for: start + [5])?.tokens, 2048)
    }

    func testASlotGoesBackToAMarkOfItsOwnConversation() async throws {
        let pipeline = SharingPipeline()
        let opening = system(1100) + [Int32](repeating: 2, count: 1500)
        try await pipeline.read(opening, slot: 0)
        XCTAssertEqual(pipeline.calls, [.read(slot: 0, keeping: 0, marks: [1100, 2048])])
        // The answer was cut short and the client does not send it back: its next prompt does not
        // continue what the stages hold (`kept` is 0), but starts like the slot's first prompt.
        let again = try await pipeline.read(opening + [5, 5], slot: 0)
        XCTAssertEqual(again, 2048)
        XCTAssertEqual(Array(pipeline.calls.dropFirst()), [.fork(from: 0, to: 0, tokens: 2048), .read(slot: 0, keeping: 2048, marks: [])])
        XCTAssertEqual(pipeline.logs, ["context kept: slot 0 taken back to the first 2048 tokens of its conversation, 554 new"])
        // The slot kept its marks: it can go back again, and be copied.
        XCTAssertEqual(pipeline.sharing.source(for: opening + [6])?.tokens, 2048)
        // Another slot that gives more is copied instead: slot 1 is marked where it parts from slot 0.
        try await pipeline.read(opening + [7], slot: 1)
        try await pipeline.read(opening + [8, 8], slot: 0)
        XCTAssertEqual(pipeline.calls(slot: 0).suffix(2), [.fork(from: 1, to: 0, tokens: 2600), .read(slot: 0, keeping: 2600, marks: [])])
        // And one that gives as much is copied rather than the slot taken back.
        let even = SharingPipeline()
        even.sharing.record(slot: 0, prompt: opening, marks: [2048])
        even.sharing.record(slot: 1, prompt: opening, marks: [2048])
        try await even.read(opening + [9], slot: 0)
        XCTAssertEqual(even.calls.first, .fork(from: 1, to: 0, tokens: 2048))

        // Stages that cannot take a slot back: the prompt is read whole, as before.
        let old = SharingPipeline()
        try await old.read(opening, slot: 0)
        old.refusesForks = true
        let none = try await old.read(opening + [5, 5], slot: 0)
        XCTAssertEqual(none, 0)
        XCTAssertEqual(old.calls.last, .read(slot: 0, keeping: 0, marks: [1100, 2048]))
        XCTAssertEqual(old.logs.count, 1)
        XCTAssertTrue(old.logs[0].hasPrefix("context not kept: taking slot 0 back to its first 2048 tokens failed"), old.logs[0])
    }
}
