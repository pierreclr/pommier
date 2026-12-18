// DEVELOPMENT: answers generated in alternation, several conversations in flight around the ring.
//
// Each slot reads a prompt, generates an answer (most likely token every time), then takes the
// next prompt, until the time is up. Throughput and compute per device are reported window by
// window, so a chip slowing down as it heats shows in the series. With one slot this is the
// ordinary one-conversation ring, measured the same way: run both and compare.
import Foundation
import PommierCore
import PommierMesh

public enum InterleaveBench {
    public struct Options: Sendable {
        /// Conversations in flight (1 or 2).
        public var slots = 2
        public var seconds: Double = 60
        /// Longest answer; a stop token ends it sooner.
        public var answerTokens = 400
        public var windowSeconds: Double = 30
        /// Share the output head between this device and the last one, pass by pass, so that both
        /// take the same time for a token (see `HeadBalancer`). Otherwise the origin's setting holds.
        public var balanceHead = false
        /// EXPERIMENTAL (POMMIER_BATCH_ROWS=1 on every device): the conversations continuing with one
        /// token travel as one pass per group of `rowGroups` (see `PipelineOrigin.interleaveRows`).
        public var rows = false
        public var rowGroups = 3
        public init() {}
    }

    /// Chooses, pass by pass, where the output head runs so that the two devices of a ring take
    /// the same time. From running means of what was measured: this device's layers `m` and head
    /// `h`, the last device's pass with the head `withHead` and without `withoutHead`. With a
    /// share `p` of the passes' heads here, this device takes m + p·h and the last one
    /// withHead − p·(withHead − withoutHead); they are equal at
    ///     p = (withHead − m) / (h + withHead − withoutHead).
    /// A device that heats up slows down, its time grows, and the share moves away from it.
    struct HeadBalancer {
        private var layers = 0.0, head = 0.0, withHead = 0.0, withoutHead = 0.0
        private var seen = (here: 0, there: 0)
        private var owed = 0.0
        private(set) var share = 0.5
        private(set) var passesHere = 0, passes = 0

        private func mean(_ old: Double, _ new: Double, first: Bool) -> Double { first ? new : old + (new - old) / 50 }

        /// Timings of a generation pass: [this device's layers, last device, (this device's head)].
        mutating func record(_ timings: [StageTiming]) {
            guard timings.count >= 2 else { return }
            let first = seen.here + seen.there == 0
            layers = mean(layers, Double(timings[0].computeMicroseconds), first: first)
            if timings.count >= 3 {
                withoutHead = mean(withoutHead, Double(timings[1].computeMicroseconds), first: seen.here == 0)
                head = mean(head, Double(timings[2].computeMicroseconds), first: seen.here == 0)
                seen.here += 1
            } else {
                withHead = mean(withHead, Double(timings[1].computeMicroseconds), first: seen.there == 0)
                seen.there += 1
            }
            // Both placements must have been seen before the share means anything.
            guard seen.here >= 20, seen.there >= 20 else { return }
            let span = head + withHead - withoutHead
            if span > 0 { share = min(0.95, max(0.05, (withHead - layers) / span)) }
        }

        /// The next pass's placement: `true` for this device, in the proportion `share`.
        mutating func next() -> Bool {
            owed += share
            passes += 1
            guard owed >= 1 else { return false }
            owed -= 1
            passesHere += 1
            return true
        }
    }

    public struct Summary: Sendable {
        public var seconds: Double
        public var generatedTokens: Int
        public var answers: Int
        public var tokensPerSecond: Double { seconds > 0 ? Double(generatedTokens) / seconds : 0 }
    }

    /// Generation passes of one window.
    private struct Window {
        var started = DispatchTime.now().uptimeNanoseconds
        var tokens: [Int]
        var passes = 0
        var roundTrip: UInt64 = 0
        var compute: [(device: DeviceID, micros: UInt64)] = []

        init(slots: Int) { tokens = [Int](repeating: 0, count: slots) }
    }

    /// `prompts`: tokenized prompts of one chunk each, taken in turn. `report` gets one line per
    /// answer and per window.
    public static func run(
        origin: PipelineOrigin, prompts: [[Int32]], stopTokens: Set<Int32>, options: Options,
        report: @escaping @Sendable (String) -> Void
    ) async throws -> Summary {
        guard !prompts.isEmpty, prompts.allSatisfy({ !$0.isEmpty && $0.count <= Chunking.defaultSize }) else {
            throw RuntimeError.invalidArgument("the bench needs prompts of 1 to \(Chunking.defaultSize) tokens")
        }
        let slots = max(1, options.slots)
        let began = DispatchTime.now().uptimeNanoseconds
        let deadline = began + UInt64(options.seconds * 1e9)
        func seconds(since start: UInt64) -> Double { Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9 }

        var window = Window(slots: slots)
        var balancer = HeadBalancer()
        var total = 0
        var answers = 0
        var nextPrompt = 0
        /// Per slot: the prompt being answered and the answer so far; `nil` before its first prompt.
        var current = [(prompt: Int, tokens: [Int32])?](repeating: nil, count: slots)

        func closeWindow() {
            let elapsed = seconds(since: window.started)
            guard elapsed > 0, window.passes > 0 else { return }
            let passes = Double(window.passes)
            let perSlot = window.tokens.map { String(format: "%.1f", Double($0) / elapsed) }.joined(separator: " + ")
            // Per device, every pass of the window together: a head run here on some passes only
            // counts for its share.
            var devices = window.compute
                .map { String(format: "%@ %.1f ms", $0.device.rawValue, Double($0.micros) / passes / 1000) }
                .joined(separator: ", ")
            if options.balanceHead { devices += String(format: "; head here on %.0f %% of the passes", balancer.share * 100) }
            report(String(
                format: "bench window ending at %.0f s: %.1f tk/s in all (%@), %.1f ms a turn; compute per pass: %@; thermal state here %d",
                seconds(since: began), Double(window.tokens.reduce(0, +)) / elapsed, perSlot,
                Double(window.roundTrip) / passes / 1000, devices, ProcessInfo.processInfo.thermalState.rawValue))
            window = Window(slots: slots)
        }

        func finishAnswer(_ slot: Int) {
            guard let answer = current[slot] else { return }
            answers += 1
            // The same prompt must get the same answer whatever else is in flight: compare the
            // checksums of a run with one slot and of a run with two.
            let checksum = answer.tokens.reduce(UInt32(2_166_136_261)) { ($0 ^ UInt32(bitPattern: $1)) &* 16_777_619 }
            report(String(
                format: "bench answer to prompt %d (slot %d): %d tokens, checksum %08x", answer.prompt, slot,
                answer.tokens.count, checksum))
            current[slot] = nil
        }

        let nextPass: (Int, PipelineStep?) throws -> PipelineOrigin.SlotWork? = { slot, previous in
            if let previous, var answer = current[slot] {
                let token = previous.candidates.first?.id ?? previous.token
                let reading = answer.tokens.isEmpty
                answer.tokens.append(token)
                current[slot] = answer
                if !reading {
                    // A generation pass: the prompt-reading pass is left out of the windows' figures.
                    window.passes += 1
                    window.roundTrip += previous.roundTripMicroseconds
                    if options.balanceHead { balancer.record(previous.timings) }
                    // By device: this device's head adds to its layers.
                    for timing in previous.timings {
                        if let index = window.compute.firstIndex(where: { $0.device == timing.device }) {
                            window.compute[index].micros += timing.computeMicroseconds
                        } else {
                            window.compute.append((timing.device, timing.computeMicroseconds))
                        }
                    }
                }
                window.tokens[slot] += 1
                total += 1
                if seconds(since: window.started) >= options.windowSeconds { closeWindow() }
                let done = stopTokens.contains(token) || answer.tokens.count >= options.answerTokens
                if !done, DispatchTime.now().uptimeNanoseconds < deadline {
                    return .init(ids: [token], headAtOrigin: options.balanceHead ? balancer.next() : nil)
                }
                if done { finishAnswer(slot) }
            }
            guard DispatchTime.now().uptimeNanoseconds < deadline else { return nil }
            let prompt = nextPrompt
            nextPrompt += 1
            current[slot] = (prompt, [])
            return .init(ids: prompts[prompt % prompts.count], fresh: true)
        }
        if options.rows {
            try await origin.interleaveRows(slots: slots, groups: options.rowGroups, next: nextPass)
        } else {
            try await origin.interleave(slots: slots, next: nextPass)
        }
        closeWindow()
        let elapsed = seconds(since: began)
        let summary = Summary(seconds: elapsed, generatedTokens: total, answers: answers)
        report(String(
            format: "bench done: %d slot(s), %.0f s, %d tokens, %d complete answers, %.1f tk/s in all (prompt reading included)",
            slots, elapsed, total, answers, summary.tokensPerSecond))
        return summary
    }
}
