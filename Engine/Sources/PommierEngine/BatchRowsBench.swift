// EXPERIMENTAL bench: one row of several conversations in one pass, against one pass per
// conversation (what the ring's interleaving runs on each stage), on one stage of this device.
//
// Every MLX call here must come from the SAME thread.
import Foundation
import MLX

public enum BatchRowsBench {
    /// A prompt of `length` tokens, different for each conversation.
    private static func prompt(_ conversation: Int, length: Int) -> [Int32] {
        (0 ..< length).map { Int32(1000 + (conversation * 7919 + $0 * 104_729) % 150_000) }
    }

    /// Loads layers `layers` of `directory` (the output head applied after them), then for each
    /// count in `counts`: reads a different prompt into each conversation, generates `tokens`
    /// greedy tokens per conversation one pass per conversation, then again (from the same
    /// prompts) with one pass for all of them, and compares the tokens and the times.
    public static func run(
        directory: URL, layers: Range<Int>, counts: [Int], tokens: Int, report: (String) -> Void
    ) throws {
        let loadStart = Date()
        let stage = try Stage(directory: directory, first: layers.lowerBound, last: layers.upperBound)
        report(String(format: "batch-rows: layers %d..<%d loaded in %.1f s, %.2f GB resident",
                      layers.lowerBound, layers.upperBound, Date().timeIntervalSince(loadStart),
                      Double(stage.residentWeightBytes) / 1e9))
        let warmup = 3
        // The engine's own numerical floor: 8 tokens of one conversation read one per pass, then
        // in one pass of 8 rows (as a prompt chunk or a verify step reads them).
        do {
            let rows = prompt(99, length: 40)
            let next = prompt(98, length: 8)
            try stage.select(slot: 0)
            try stage.reset()
            _ = try stage.forward(ids: rows, streams: nil)
            var one = Data()
            for t in next { one.append(try stage.forward(ids: [t], streams: nil)) }
            try stage.reset()
            _ = try stage.forward(ids: rows, streams: nil)
            let eight = try stage.forward(ids: next, streams: nil)
            try stage.reset()
            let a = MLXArray(one, [8, stage.streamWidth], dtype: stage.streamDType).asType(.float32)
            let b = MLXArray(eight, [8, stage.streamWidth], dtype: stage.streamDType).asType(.float32)
            let perRow = (abs(a - b).max(axis: -1) / abs(a).max(axis: -1)).asArray(Float.self)
            report("batch-rows: floor, one conversation, 8 rows in one pass vs one per pass, per row: "
                   + perRow.map { String(format: "%.1e", $0) }.joined(separator: " "))
            // The same floor in greedy picks: 64 tokens fed one per pass, then 8 per pass.
            let fed = prompt(97, length: 64)
            func picks(chunk: Int) throws -> [Int32] {
                try stage.reset()
                _ = try stage.forward(ids: rows, streams: nil)
                var out: [Int32] = []
                for start in stride(from: 0, to: fed.count, by: chunk) {
                    let streams = try stage.forward(ids: Array(fed[start ..< (start + chunk)]), streams: nil)
                    out += try stage.candidatesOfRows(
                        streams: streams, rows: chunk, width: stage.streamWidth, dtype: stage.streamDType, count: 1
                    ).map { $0.ids[0] }
                }
                return out
            }
            // Time of the layers for k rows of ONE conversation in one pass (the ideal a pass of k
            // conversations could reach without its row-by-row part).
            var ideal: [String] = []
            for k in [1, 2, 4, 8, 16] {
                var times: [Double] = []
                try stage.reset()
                _ = try stage.forward(ids: rows, streams: nil)
                for start in stride(from: 0, to: 8 * k, by: k) {
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    _ = try stage.forward(ids: Array(prompt(96, length: 8 * k)[start ..< (start + k)]), streams: nil)
                    times.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
                }
                ideal.append(String(format: "%d rows %.1f ms", k, times.dropFirst(2).sorted()[(times.count - 2) / 2]))
            }
            report("batch-rows: one conversation, k rows in one pass, layers only: " + ideal.joined(separator: ", "))
            let single = try picks(chunk: 1)
            let chunked = try picks(chunk: 8)
            try stage.reset()
            report("batch-rows: floor, one conversation, same 64 tokens fed 8 per pass vs 1 per pass: greedy pick differs in "
                   + "\(zip(single, chunked).filter { $0 != $1 }.count)/64 steps")
        }
        for n in counts {
            guard n <= Stage.slotCount else { continue }
            let slots = Array(0 ..< n)

            /// Reads each prompt; returns each conversation's first token.
            func prefill() throws -> [Int32] {
                try slots.map { s in
                    try stage.select(slot: s)
                    try stage.reset()
                    let rows = prompt(s, length: 24 + 9 * s)  // different lengths
                    let out = try stage.forward(ids: rows, streams: nil)
                    let rowBytes = out.count / rows.count
                    return try stage.candidates(
                        streams: out.suffix(rowBytes), width: stage.streamWidth, dtype: stage.streamDType, count: 1
                    ).ids[0]
                }
            }

            // 0. The first pass after the prompts, both ways, compared value by value.
            var last = try prefill()
            var aloneRows = Data()
            var aloneHead: [(ids: [Int32], logits: [Float])] = []
            for s in slots {
                try stage.select(slot: s)
                let out = try stage.forward(ids: [last[s]], streams: nil)
                aloneRows.append(out)
                aloneHead.append(try stage.candidates(streams: out, width: stage.streamWidth, dtype: stage.streamDType, count: 2))
            }
            last = try prefill()
            let togetherRows = try stage.forwardRows(slots: slots, ids: last, streams: nil)
            let width = stage.streamWidth, dtype = stage.streamDType
            let a = MLXArray(aloneRows, [n, width], dtype: dtype).asType(.float32)
            let b = MLXArray(togetherRows, [n, width], dtype: dtype).asType(.float32)
            let relative = (abs(a - b).max() / abs(a).max()).item(Float.self)
            let perRow = (abs(a - b).max(axis: -1) / abs(a).max(axis: -1)).asArray(Float.self)
            report("batch-rows: N=\(n) first pass, per row: " + perRow.map { String(format: "%.1e", $0) }.joined(separator: " "))
            let headOnAlone = try stage.candidatesOfRows(streams: aloneRows, rows: n, width: width, dtype: dtype, count: 2)
            let headOnTogether = try stage.candidatesOfRows(streams: togetherRows, rows: n, width: width, dtype: dtype, count: 2)
            let headFlips = zip(aloneHead, headOnAlone).filter { $0.ids[0] != $1.ids[0] }.count
            let rowFlips = zip(headOnAlone, headOnTogether).filter { $0.ids[0] != $1.ids[0] }.count
            let margins = aloneHead.map { $0.logits[0] - $0.logits[1] }
            report(String(
                format: "batch-rows: N=%d first pass: streams max |diff| / max |value| = %.2e; top-1 changed by the %d-row head alone: %d/%d, by the one-pass layers: %d/%d; top-1 margins %@",
                n, relative, n, headFlips, n, rowFlips, n, margins.map { String(format: "%.3f", $0) }.joined(separator: " ")))

            // 1. One pass per conversation, one after the other.
            last = try prefill()
            var alone = slots.map { [last[$0]] }
            var aloneTimes: [Double] = []
            var aloneLayers: [Double] = []
            for step in 0 ..< (tokens + warmup) {
                let started = DispatchTime.now().uptimeNanoseconds
                var layerNanos: UInt64 = 0
                for s in slots {
                    try stage.select(slot: s)
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    let out = try stage.forward(ids: [last[s]], streams: nil)
                    layerNanos += DispatchTime.now().uptimeNanoseconds - t0
                    last[s] = try stage.candidates(
                        streams: out, width: stage.streamWidth, dtype: stage.streamDType, count: 1
                    ).ids[0]
                    alone[s].append(last[s])
                }
                if step >= warmup {
                    aloneTimes.append(Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6)
                    aloneLayers.append(Double(layerNanos) / 1e6)
                }
            }

            // 2. One pass for all conversations, fed the same tokens as above (teacher forcing):
            // each pick is compared with the pick of the conversation run alone at that step.
            last = try prefill()
            var forcedFlips = 0
            var togetherTimes: [Double] = []
            var togetherLayers: [Double] = []
            for step in 0 ..< (tokens + warmup) {
                let fed = slots.map { alone[$0][step] }
                let started = DispatchTime.now().uptimeNanoseconds
                let out = try stage.forwardRows(slots: slots, ids: fed, streams: nil)
                let layerNanos = DispatchTime.now().uptimeNanoseconds - started
                let picks = try stage.candidatesOfRows(
                    streams: out, rows: n, width: stage.streamWidth, dtype: stage.streamDType, count: 1)
                forcedFlips += slots.filter { picks[$0].ids[0] != alone[$0][step + 1] }.count
                if step >= warmup {
                    togetherTimes.append(Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6)
                    togetherLayers.append(Double(layerNanos) / 1e6)
                }
            }

            // 3. One pass for all conversations, each fed its own picks (free running): after a
            // first difference, a conversation follows another path.
            last = try prefill()
            var together = slots.map { [last[$0]] }
            for _ in 0 ..< (tokens + warmup) {
                let out = try stage.forwardRows(slots: slots, ids: last, streams: nil)
                let picks = try stage.candidatesOfRows(
                    streams: out, rows: n, width: stage.streamWidth, dtype: stage.streamDType, count: 1)
                for s in slots {
                    last[s] = picks[s].ids[0]
                    together[s].append(last[s])
                }
            }
            var firstDifference: [Int] = []
            for s in slots {
                if let first = zip(alone[s], together[s]).enumerated().first(where: { $0.element.0 != $0.element.1 })?.offset {
                    firstDifference.append(first)
                }
            }
            let compared = n * (tokens + warmup)
            func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }
            let ta = median(aloneTimes), tb = median(togetherTimes)
            report(String(
                format: "batch-rows: N=%d  per conversation: %.1f ms/round (layers %.1f) = %.1f tk/s total  |  one pass: %.1f ms/round (layers %.1f) = %.1f tk/s total  |  x%.2f",
                n, ta, median(aloneLayers), Double(n) * 1000 / ta, tb, median(togetherLayers), Double(n) * 1000 / tb, ta / tb))
            report("batch-rows: N=\(n) same tokens fed: greedy pick differs in \(forcedFlips)/\(compared) steps; free running: "
                   + (firstDifference.isEmpty ? "identical" : "\(firstDifference.count)/\(n) conversation(s) diverge, first at token \(firstDifference.min()!) (median \(firstDifference.sorted()[firstDifference.count / 2]))"))
        }
        for s in 0 ..< Stage.slotCount {
            try stage.select(slot: s)
            try stage.reset()
        }
        try stage.select(slot: 0)
    }
}
