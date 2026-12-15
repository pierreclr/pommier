import Foundation

/// Which conversations of the pipeline start like which: a new conversation whose prompt begins
/// like one a slot holds takes a copy of that beginning on every stage instead of reading it again
/// (several coding agents each open with the same few thousand tokens of tool definitions).
///
/// A copy can only start where the stages marked the conversation while they read it: the state
/// of the model's recurrent layers exists for the tokens read so far, not for fewer. Where a later
/// prompt will part from this one is not known while it is read, so a read leaves marks:
/// - after the prompt's first turn (the system prompt), when it is long enough to be worth a mark;
/// - where the prompt parts from another slot's, when they start alike and no mark near allowed a
///   copy;
/// - every `stride` tokens, the last ones of the prompt first: whatever the length two prompts
///   share, the second one of the kind finds a mark less than a stride below it.
///
/// A mark costs each stage the recurrent state of its linear attention layers, whatever the
/// number of tokens: for Qwen4-35B-A3B, 32 heads of 128 × 128 numbers of 4 bytes, 2.1 MB a layer,
/// 63 MB for the 30 such layers of the ring. Once: the conversations copied from one another share
/// it. So the marks are counted: `markLimit` for one conversation (what a stage accepts), and
/// `markBudget` for all of them together, beyond which a read leaves no mark of the third kind
/// (about 1 GB over the whole ring). A stage frees a conversation's marks when its slot starts
/// another conversation.
///
/// A prompt that starts like one being read right now waits for that read to reach its mark
/// rather than read the same tokens beside it: the ring reads one prompt as fast as it reads
/// three at once. Only a read that is under way is waited for, never one that waits itself, so
/// two requests never wait for each other; the wait ends when that read does, however it ends.
///
/// A slot can also go back to a mark of its own conversation, when its client's next prompt
/// drops what was generated (an answer cut short that the client does not send back).
///
/// What a slot is known to hold is the prompt of its first read only, token for token what the
/// stages read. Later turns are not followed: the stages keep the tokens the model generated,
/// which the client's next prompt may spell with other tokens (see `EngineServingSession.Fed`), so
/// that beyond the first prompt a length of the prompt is no longer a length on the stages. Every
/// mark lies within the first prompt, and a copy never reaches beyond a mark.
public final class SharedContexts: @unchecked Sendable {
    /// The shortest start worth copying, in tokens.
    public static let minimumTokens = 256
    /// The shortest first turn that gets a mark before any other prompt is known to share it.
    public static let minimumFirstTurn = 1024
    /// Marks one conversation keeps at most: as many as a stage accepts (`Stage.markLimit`). The
    /// last one is left to a conversation copied from this one, for the point where it parts.
    public static let markLimit = 8
    /// The distance between the marks a read leaves along its prompt, in tokens: the most a
    /// second conversation of the same kind reads again. A multiple of the chunk a prompt is read
    /// by, so that these marks cut no chunk short.
    public static let stride = 1024
    /// Marks all the conversations hold together beyond which a read leaves none along its
    /// prompt (those shared by copies count once).
    public static let markBudget = 16

    /// A point the stages marked a conversation at. `id` names the state the stages keep for it:
    /// a copy of the conversation shares it.
    struct Mark: Equatable, Sendable {
        var tokens: Int
        var id: UInt64
        /// A copy from it failed: it is still held, and no longer offered.
        var refused = false
    }

    /// The start of a slot's conversation that a new one can copy.
    public struct Source: Equatable, Sendable {
        public var slot: Int
        /// The length of the copy: a length the source was marked at.
        public var tokens: Int
        /// The source's marks up to `tokens`: the copy keeps them.
        var marks: [Mark]
        /// What the slot held when this was chosen (see `isCurrent`).
        var generation: UInt64
    }

    private struct Entry {
        var prompt: [Int32]
        /// Every mark of the conversation, those its read has yet to reach included.
        var marks: [Mark]
        /// The length of `prompt` every stage has read: the marks up to it can be copied from.
        var reached: Int
        /// The first read of `prompt` is under way.
        var reading = false
    }

    /// A read that waits for another slot's read to reach `tokens`.
    private struct Waiter {
        var slot: Int
        var tokens: Int
        var continuation: CheckedContinuation<Void, Never>
    }

    /// The read of `slot` that a new prompt waits for, and the mark it waits for it to reach.
    struct Ahead: Equatable {
        var slot: Int
        var tokens: Int
        var generation: UInt64
    }

    private let lock = NSLock()
    private var entries: [Int: Entry] = [:]
    /// Counts, per slot, the times its conversation was started again.
    private var generations: [Int: UInt64] = [:]
    private var waiters: [UInt64: Waiter] = [:]
    private var lastID: UInt64 = 0

    public init() {}

    /// `slot` starts another conversation (a fresh read, a release): nothing of it can be copied
    /// any more. Call it BEFORE the stages are told, so that `isCurrent` sees it first.
    public func forget(slot: Int) {
        let woken = lock.withLock { () -> [Waiter] in
            entries[slot] = nil
            generations[slot, default: 0] += 1
            return takeWaiters { $0.slot == slot }
        }
        for waiter in woken { waiter.continuation.resume() }
    }

    /// The stages hold nothing known any more (the pipeline was opened again, a bench took over).
    public func forgetAll() {
        let woken = lock.withLock { () -> [Waiter] in
            for slot in Set(entries.keys).union(generations.keys) { generations[slot, default: 0] += 1 }
            entries = [:]
            return takeWaiters { _ in true }
        }
        for waiter in woken { waiter.continuation.resume() }
    }

    /// Call with `lock` held; resume them once it is released.
    private func takeWaiters(where matches: (Waiter) -> Bool) -> [Waiter] {
        let chosen = waiters.filter { matches($0.value) }
        for id in chosen.keys { waiters[id] = nil }
        return Array(chosen.values)
    }

    /// The longest start of `prompt` that a slot other than `slot` holds up to a mark: at least
    /// `minimumTokens`, and short of the whole prompt (a token must be left to read). `nil` when
    /// there is none.
    public func source(for prompt: [Int32], into slot: Int? = nil) -> Source? {
        lock.withLock { source(for: prompt, into: slot, itself: false) }
    }

    /// Call with `lock` held. `itself`: `slot`'s own conversation counts too, when no other slot
    /// gives as much.
    private func source(for prompt: [Int32], into slot: Int?, itself: Bool) -> Source? {
        var best: Source?
        for (other, entry) in entries.sorted(by: { $0.key < $1.key }) where itself || other != slot {
            let common = Self.commonPrefix(prompt, entry.prompt)
            let limit = min(common, entry.reached)
            guard let tokens = entry.marks.filter({ !$0.refused && Self.serves($0.tokens, prompt, upTo: limit) }).map(\.tokens).max(),
                  tokens > best?.tokens ?? 0 || (tokens == best?.tokens && best?.slot == slot)
            else { continue }
            best = Source(
                slot: other, tokens: tokens, marks: entry.marks.filter { $0.tokens <= tokens },
                generation: generations[other, default: 0])
        }
        return best
    }

    /// Whether a mark at `tokens`, within the `limit` first tokens that a slot shares with
    /// `prompt`, is a start `prompt` can copy.
    private static func serves(_ tokens: Int, _ prompt: [Int32], upTo limit: Int) -> Bool {
        tokens <= limit && tokens >= minimumTokens && tokens < prompt.count
    }

    /// The read under way that will mark a longer start of `prompt` than any slot holds now (a
    /// slot other than `slot`): the one that will mark the longest.
    func ahead(for prompt: [Int32], into slot: Int) -> Ahead? {
        lock.withLock {
            var best: Ahead?
            let held = source(for: prompt, into: slot, itself: true)?.tokens ?? 0
            for (other, entry) in entries.sorted(by: { $0.key < $1.key }) where other != slot && entry.reading {
                let common = Self.commonPrefix(prompt, entry.prompt)
                guard let tokens = entry.marks.filter({ !$0.refused && Self.serves($0.tokens, prompt, upTo: common) }).map(\.tokens).max(),
                      tokens > entry.reached, tokens > best?.tokens ?? held
                else { continue }
                best = Ahead(slot: other, tokens: tokens, generation: generations[other, default: 0])
            }
            return best
        }
    }

    /// Reads that wait for another slot's read now.
    var waiting: Int { lock.withLock { waiters.count } }

    /// Returns once the read of `ahead` has reached its mark, or has ended, or the task is
    /// cancelled.
    private func wait(for ahead: Ahead) async {
        let id = lock.withLock { () -> UInt64 in
            lastID += 1
            return lastID
        }
        await withTaskCancellationHandler {
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                let waits = lock.withLock { () -> Bool in
                    // A task cancelled before this point has run its handler already: do not wait.
                    guard !Task.isCancelled, let entry = entries[ahead.slot], entry.reading,
                          generations[ahead.slot, default: 0] == ahead.generation, entry.reached < ahead.tokens
                    else { return false }
                    waiters[id] = Waiter(slot: ahead.slot, tokens: ahead.tokens, continuation: continuation)
                    return true
                }
                if !waits { continuation.resume() }
            }
        } onCancel: {
            lock.withLock { waiters.removeValue(forKey: id) }?.continuation.resume()
        }
    }

    /// Whether the slot of `source` still holds the conversation it was chosen for. Checked once
    /// the stages have made the copy: if the slot started another conversation meanwhile, some
    /// stages may have copied from the new one, and the copy is not to be used.
    func isCurrent(_ source: Source) -> Bool {
        lock.withLock { generations[source.slot, default: 0] == source.generation }
    }

    /// Where a read of `prompt` into `slot`, from its token `start` on, leaves marks (see the
    /// type's comment). `kept`: the marks the slot already holds.
    func marks(reading prompt: [Int32], into slot: Int, from start: Int, kept: [Int], turnEnd: Int32?) -> [Int] {
        lock.withLock {
            let held = kept.map { tokens -> Mark in
                lastID += 1
                return Mark(tokens: tokens, id: lastID)
            }
            return marks(reading: prompt, into: slot, from: start, kept: held, turnEnd: turnEnd)
        }
    }

    /// Call with `lock` held.
    private func marks(reading prompt: [Int32], into slot: Int, from start: Int, kept: [Mark], turnEnd: Int32?) -> [Int] {
        var marks: [Int] = []
        let held = Set(kept.map(\.tokens))
        func free(_ tokens: Int) -> Bool { tokens > start && tokens < prompt.count && !held.contains(tokens) && !marks.contains(tokens) }
        func add(_ tokens: Int) {
            guard free(tokens), kept.count + marks.count < Self.markLimit else { return }
            marks.append(tokens)
        }
        if let turnEnd, let end = prompt.firstIndex(of: turnEnd), end + 1 >= Self.minimumFirstTurn { add(end + 1) }
        let others = entries.filter { $0.key != slot }
        let common = others.map { Self.commonPrefix(prompt, $0.value.prompt) }.max() ?? 0
        if common >= start + Self.minimumTokens { add(common) }
        // Along the prompt, from its end: as many as this conversation and all of them together
        // may still keep. One that another mark follows within less than a start worth copying
        // would save nothing.
        let used = Set(others.values.flatMap { $0.marks.map(\.id) } + kept.map(\.id)).count
        var room = min(Self.markLimit - 1 - kept.count - marks.count, Self.markBudget - used - marks.count)
        var position = (prompt.count - 1) / Self.stride * Self.stride
        let near = held.union(marks)
        while room > 0, position > start {
            if free(position), !near.contains(where: { $0 > position && $0 - position < Self.minimumTokens }) {
                marks.append(position)
                room -= 1
            }
            position -= Self.stride
        }
        return marks.sorted()
    }

    /// `slot` now holds `prompt`, read from a fresh conversation or from a copy, and its stages
    /// marked it at `marks`.
    func record(slot: Int, prompt: [Int32], marks: [Int]) {
        lock.withLock {
            let marks = marks.sorted().map { tokens -> Mark in
                lastID += 1
                return Mark(tokens: tokens, id: lastID)
            }
            entries[slot] = Entry(prompt: prompt, marks: marks, reached: prompt.count)
        }
    }

    /// The copy from `source` failed: its mark is not what it was taken for.
    private func drop(_ source: Source) {
        lock.withLock {
            guard generations[source.slot, default: 0] == source.generation, let marks = entries[source.slot]?.marks else { return }
            for index in marks.indices where marks[index].tokens == source.tokens { entries[source.slot]?.marks[index].refused = true }
        }
    }

    /// The read of `slot` (`generation`) has gone as far as `reached` on every stage; `done`: it
    /// is over. Wakes the reads that waited for that much of it.
    private func advance(slot: Int, generation: UInt64, to reached: Int, done: Bool) {
        let woken = lock.withLock { () -> [Waiter] in
            guard generations[slot, default: 0] == generation, var entry = entries[slot], entry.reading else { return [] }
            entry.reached = max(entry.reached, reached)
            entry.reading = !done
            entries[slot] = entry
            return takeWaiters { $0.slot == slot && (done || $0.tokens <= entry.reached) }
        }
        for waiter in woken { waiter.continuation.resume() }
    }

    private struct SourceChanged: Error, CustomStringConvertible {
        var description: String { "the slot started another conversation meanwhile" }
    }

    /// Reads `prompt` into `slot`, whose own conversation gives `kept` tokens (`resume`).
    ///
    /// With `kept` above 0 the slot's conversation goes on: `read(kept, [])`, and what the slot is
    /// known to hold stays as it is (the stages only add to it). Otherwise the slot starts again:
    /// from a copy of another slot's start when there is one (`fork(source slot, tokens)`, then
    /// `read(tokens, marks)` for the rest), else, or when the copy fails, from nothing
    /// (`read(0, marks)`, which must reset the slot on every stage). `marks`: the lengths of
    /// `prompt` at which the read has every stage mark the conversation.
    ///
    /// When another slot is reading a prompt that starts like this one, the copy waits for that
    /// read to reach the mark it will be made from. The slot's own conversation can be the source
    /// (`fork(slot, tokens)` with the slot itself: it goes back to that mark).
    ///
    /// `read` calls its last argument as it goes, with the length of `prompt` every stage has
    /// read so far: a slot that waits for this read then takes its copy without waiting for the
    /// end.
    ///
    /// Returns what `read` returned and, when the start was copied, where from.
    public func read<Reading>(
        prompt: [Int32], slot: Int, kept: Int, turnEnd: Int32?, log: (String) -> Void,
        fork: (_ source: Int, _ tokens: Int) async throws -> Void,
        read: (_ keeping: Int, _ marks: [Int], _ progress: @escaping @Sendable (Int) -> Void) async throws -> Reading
    ) async throws -> (reading: Reading, shared: Source?) {
        if kept > 0 { return (try await read(kept, [], { _ in }), nil) }
        var waited: (slot: Int, seconds: Double)?
        if let ahead = ahead(for: prompt, into: slot) {
            let started = DispatchTime.now().uptimeNanoseconds
            await wait(for: ahead)
            try Task.checkCancellation()
            waited = (ahead.slot, Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9)
        }
        let after = waited.map { String(format: " after waiting %.1f s for slot %d", $0.seconds, $0.slot) } ?? ""
        var shared = lock.withLock { source(for: prompt, into: slot, itself: true) }
        if shared == nil, let waited {
            log(String(format: "context not shared: slot %d stopped reading after %.1f s without a start to copy; the prompt is read whole", waited.slot, waited.seconds))
        }
        forget(slot: slot)
        while let source = shared {
            let itself = source.slot == slot
            do {
                try await fork(source.slot, source.tokens)
                // The slot's own conversation is this request's: nobody else starts it again.
                guard itself || isCurrent(source) else { throw SourceChanged() }
                break
            } catch {
                if itself {
                    // Stages that cannot take a slot back to a mark still copy from another slot.
                    shared = self.source(for: prompt, into: slot)
                    log("context not kept: taking slot \(slot) back to its first \(source.tokens) tokens failed (\(error)); "
                        + (shared.map { "copying from slot \($0.slot) instead" } ?? "the prompt is read whole"))
                } else {
                    log("context not shared\(after): copying \(source.tokens) tokens from slot \(source.slot) failed (\(error)); the prompt is read whole")
                    drop(source)
                    shared = nil
                }
            }
        }
        let start = shared?.tokens ?? 0
        let copied = shared?.marks ?? []
        let (marks, generation) = lock.withLock { () -> ([Int], UInt64) in
            let marks = self.marks(reading: prompt, into: slot, from: start, kept: copied, turnEnd: turnEnd)
            let added = marks.map { tokens -> Mark in
                lastID += 1
                return Mark(tokens: tokens, id: lastID)
            }
            // Known from now on: what was copied can be copied in turn, and a prompt that starts
            // like this one can wait for the marks to come.
            entries[slot] = Entry(prompt: prompt, marks: copied + added, reached: start, reading: true)
            return (marks, generations[slot, default: 0])
        }
        let reading: Reading
        do {
            reading = try await read(start, marks) { [weak self] reached in
                self?.advance(slot: slot, generation: generation, to: reached, done: false)
            }
        } catch {
            // What the stages hold of it is not known: nothing is copied from it, nobody waits.
            if lock.withLock({ generations[slot, default: 0] == generation }) { forget(slot: slot) }
            throw error
        }
        advance(slot: slot, generation: generation, to: prompt.count, done: true)
        if let shared {
            let rest = "\(prompt.count - shared.tokens) new"
            if shared.slot == slot {
                log("context kept: slot \(slot) taken back to the first \(shared.tokens) tokens of its conversation, \(rest)")
            } else if let waited, waited.slot == shared.slot {
                log("context shared\(after): \(shared.tokens) tokens copied, \(rest)")
            } else {
                log("context shared\(after): \(shared.tokens) tokens copied from slot \(shared.slot), \(rest)")
            }
        }
        return (reading, shared)
    }

    static func commonPrefix(_ a: [Int32], _ b: [Int32]) -> Int {
        let limit = min(a.count, b.count)
        var count = 0
        while count < limit, a[count] == b[count] { count += 1 }
        return count
    }
}
