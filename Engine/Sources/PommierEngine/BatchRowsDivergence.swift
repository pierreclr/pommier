// DEVELOPMENT: where one row per pass and several rows in one pass part, and how often it changes
// the greedy pick of the whole model.
//
// Every MLX call here must come from the SAME thread.
import Foundation
import MLX
import MLXLMCommon

public enum BatchRowsDivergence {
    // MARK: - Probes on one slice

    private final class Capture {
        var names: [String] = []
        var values: [String: [MLXArray]] = [:]
        func record(_ name: String, _ value: MLXArray) {
            if values[name] == nil { names.append(name) }
            values[name, default: []].append(value)
        }
    }

    /// Runs `body` with the layer probes on (and the layer traces off).
    private static func capture(_ body: () throws -> Void) rethrows -> Capture {
        let capture = Capture()
        Qwen4ExpProbe.record = { capture.record($0, $1) }
        defer { Qwen4ExpProbe.record = nil }
        try body()
        eval(capture.values.values.flatMap { $0 })
        return capture
    }

    /// Compares two captures of the same rows (`a`: one pass per row, in row order; `b`: one pass).
    private static func compare(_ a: Capture, _ b: Capture, report: (String) -> Void) {
        var lines: [Int: [String]] = [:]
        var order: [Int] = []
        var firstDifference: String?
        for name in a.names {
            guard let left = a.values[name], let right = b.values[name] else { continue }
            let x = concatenated(left, axis: 1)
            let y = concatenated(right, axis: 1)
            guard x.shape == y.shape else {
                report("  \(name): shapes \(x.shape) and \(y.shape)")
                continue
            }
            let layer = Int(name.dropFirst().prefix { $0 != "." })!
            let point = String(name.drop { $0 != "." }.dropFirst())
            if lines[layer] == nil { order.append(layer) }
            let text: String
            if point == "router.idx" {
                let sx = sorted(x.asType(.int32), axis: -1), sy = sorted(y.asType(.int32), axis: -1)
                let rows = (sx .!= sy).any(axis: -1).reshaped(-1).asArray(Bool.self)
                let changed = rows.filter { $0 }.count
                // The gap between the 8th and 9th router score of the rows whose set changed.
                var gaps: [String] = []
                if changed > 0, let logits = a.values["L\(layer).router.logits"] {
                    let l = concatenated(logits, axis: 1).reshaped(rows.count, -1)
                    let top = sorted(-l, axis: -1)
                    let k = x.dim(-1)
                    let gap = (top[0..., k] - top[0..., k - 1]).asArray(Float.self)
                    gaps = rows.indices.filter { rows[$0] }.map { String(format: "%.1e", gap[$0]) }
                }
                text = "experts set changed \(changed)/\(rows.count)" + (gaps.isEmpty ? "" : " (8th-9th gap \(gaps.joined(separator: ",")))")
                if changed > 0, firstDifference == nil { firstDifference = name }
            } else {
                let fx = x.asType(.float32), fy = y.asType(.float32)
                let scale = max(abs(fx).max().item(Float.self), 1e-30)
                let diff = abs(fx - fy).max().item(Float.self)
                text = diff == 0 ? "\(point) =" : "\(point) " + String(format: "%.0e", diff / scale)
                if diff > 0, firstDifference == nil { firstDifference = name }
            }
            lines[layer, default: []].append(text)
        }
        for layer in order { report("  L\(layer): " + lines[layer]!.joined(separator: " | ")) }
        report("  first difference: \(firstDifference ?? "none")")
    }

    private static func streamsDifference(_ a: Data, _ b: Data, rows: Int, width: Int, dtype: DType) -> String {
        let x = MLXArray(a, [rows, width], dtype: dtype).asType(.float32)
        let y = MLXArray(b, [rows, width], dtype: dtype).asType(.float32)
        let d = (abs(x - y).max() / abs(x).max()).item(Float.self)
        return d == 0 ? "bit-identical" : String(format: "max |diff| / max |value| %.1e", d)
    }

    /// Probes on layers `layers`: one row per pass with and without the layer traces, then
    /// 8 rows of one conversation and one row of 8 conversations, each against one row per pass.
    public static func probes(directory: URL, layers: Range<Int>, texts: [[Int32]], rows k: Int = 8, report: (String) -> Void) throws {
        let stage = try Stage(directory: directory, first: layers.lowerBound, last: layers.upperBound)
        report("divergence: layers \(layers.lowerBound)..<\(layers.upperBound), stream \(stage.streamDType)")
        let prompt = Array(texts[0][0 ..< 16])
        let fed = Array(texts[0][16 ..< (16 + k)])

        func prefill(_ slot: Int, _ ids: [Int32]) throws {
            try stage.select(slot: slot)
            try stage.reset()
            _ = try stage.forward(ids: ids, streams: nil)
        }

        // E0. One row per pass: the compiled layer traces against the plain layers.
        try prefill(0, prompt)
        var traced = Data()
        for t in fed { traced.append(try stage.forward(ids: [t], streams: nil)) }
        try prefill(0, prompt)
        var plain = Data()
        let onePerPass = try capture { for t in fed { plain.append(try stage.forward(ids: [t], streams: nil)) } }
        let width = stage.streamWidth, dtype = stage.streamDType
        report("E0 one row per pass, traces vs plain layers: " + streamsDifference(traced, plain, rows: k, width: width, dtype: dtype))

        // E1. One conversation, 8 rows in one pass (plain layers both).
        try prefill(0, prompt)
        var eight = Data()
        let onePass = try capture { eight = try stage.forward(ids: fed, streams: nil) }
        report("E1 one conversation, \(k) rows in one pass vs one per pass: "
               + streamsDifference(plain, eight, rows: k, width: width, dtype: dtype))
        compare(onePerPass, onePass, report: report)

        // E2. 8 conversations, one row each in one pass.
        let n = min(k, Stage.slotCount)
        let slots = Array(0 ..< n)
        // Beyond the texts given, a text again, a few tokens further on.
        func text(_ s: Int) -> [Int32] { Array(texts[s % texts.count].dropFirst(3 * (s / texts.count))) }
        for s in slots { try prefill(s, Array(text(s)[0 ..< 16])) }
        let next = slots.map { text($0)[16] }
        var alone = Data()
        let perConversation = try capture {
            for s in slots {
                try stage.select(slot: s)
                alone.append(try stage.forward(ids: [next[s]], streams: nil))
            }
        }
        for s in slots { try prefill(s, Array(text(s)[0 ..< 16])) }
        var together = Data()
        let rows = try capture { together = try stage.forwardRows(slots: slots, ids: next, streams: nil) }
        report("E2 \(n) conversations, one row each in one pass vs one pass each: "
               + streamsDifference(alone, together, rows: n, width: width, dtype: dtype))
        compare(perConversation, rows, report: report)
        for s in 0 ..< Stage.slotCount {
            try stage.select(slot: s)
            try stage.reset()
        }
    }

    // MARK: - Greedy picks of the whole model, slice after slice

    /// The whole model run as `slices` loaded one after the other (each freed before the next),
    /// every conversation reading `promptLength` tokens of its text then fed the next `steps`
    /// (teacher forcing), three ways: one row per pass, 8 rows of a conversation per pass, one row
    /// of every conversation per pass. Compares the greedy picks after each fed token.
    public static func fullDepth(
        directory: URL, slices: [Range<Int>], texts: [[Int32]], promptLength: Int, steps: Int,
        report: (String) -> Void
    ) throws {
        let modes = ["alone", "chunk8", "rows"]
        let slots = Array(texts.indices)
        // Per mode and conversation: the prompt's streams and each fed row's streams.
        var prompts: [String: [Data?]] = Dictionary(uniqueKeysWithValues: modes.map { ($0, slots.map { _ in nil }) })
        var rowsIn: [String: [[Data]]] = Dictionary(uniqueKeysWithValues: modes.map { ($0, slots.map { _ in [] }) })
        var width = 0
        var dtype = DType.float16
        var picks: [String: [[(ids: [Int32], logits: [Float])]]] = [:]
        for (k, range) in slices.enumerated() {
            let started = Date()
            let stage = try Stage(directory: directory, first: range.lowerBound, last: range.upperBound)
            report(String(format: "full depth: layers %d..<%d loaded in %.1f s", range.lowerBound, range.upperBound,
                          Date().timeIntervalSince(started)))
            func incoming() { if k > 0 { stage.setIncomingState(width: width, dtype: dtype) } }
            var nextWidth = 0
            var nextDType = DType.float16
            for mode in modes {
                var promptOut: [Data?] = []
                var rowsOut: [[Data]] = slots.map { _ in [] }
                let fed = slots.map { Array(texts[$0][promptLength ..< (promptLength + steps)]) }
                for s in slots {
                    try stage.select(slot: s)
                    try stage.reset()
                    incoming()
                    promptOut.append(try stage.forward(ids: Array(texts[s][0 ..< promptLength]), streams: prompts[mode]![s]))
                }
                switch mode {
                case "alone":
                    for s in slots {
                        try stage.select(slot: s)
                        for t in 0 ..< steps {
                            incoming()
                            rowsOut[s].append(try stage.forward(ids: [fed[s][t]], streams: k == 0 ? nil : rowsIn[mode]![s][t]))
                        }
                    }
                case "chunk8":
                    for s in slots {
                        try stage.select(slot: s)
                        for start in stride(from: 0, to: steps, by: 8) {
                            let end = min(start + 8, steps)
                            incoming()
                            let input = k == 0 ? nil : rowsIn[mode]![s][start ..< end].reduce(Data(), +)
                            let out = try stage.forward(ids: Array(fed[s][start ..< end]), streams: input)
                            let rowBytes = out.count / (end - start)
                            for r in 0 ..< (end - start) { rowsOut[s].append(out.subdata(in: (r * rowBytes) ..< ((r + 1) * rowBytes))) }
                        }
                    }
                default:
                    for t in 0 ..< steps {
                        incoming()
                        let input = k == 0 ? nil : slots.map { rowsIn[mode]![$0][t] }.reduce(Data(), +)
                        let out = try stage.forwardRows(slots: slots, ids: slots.map { fed[$0][t] }, streams: input)
                        let rowBytes = out.count / slots.count
                        for s in slots { rowsOut[s].append(out.subdata(in: (s * rowBytes) ..< ((s + 1) * rowBytes))) }
                    }
                }
                nextWidth = stage.streamWidth
                nextDType = stage.streamDType
                prompts[mode] = promptOut
                rowsIn[mode] = rowsOut
                if k == slices.count - 1 {
                    // The same one-row head for every mode: only the layers differ.
                    picks[mode] = try slots.map { s in
                        try rowsOut[s].map {
                            try stage.candidates(streams: $0, width: nextWidth, dtype: nextDType, count: 2)
                        }
                    }
                }
            }
            width = nextWidth
            dtype = nextDType
            for s in 0 ..< Stage.slotCount {
                try stage.select(slot: s)
                try stage.reset()
            }
            EngineMemory.releaseCachedBuffers()
        }
        let reference = picks["alone"]!
        let margins = reference.flatMap { $0.map { $0.logits[0] - $0.logits[1] } }.sorted()
        report(String(format: "full depth: top-1 minus top-2 logit, one row per pass: min %.3f, 10th pct %.3f, median %.3f (%d picks)",
                      margins[0], margins[margins.count / 10], margins[margins.count / 2], margins.count))
        for mode in ["chunk8", "rows"] {
            var differing: [String] = []
            for s in slots {
                for t in 0 ..< steps where picks[mode]![s][t].ids[0] != reference[s][t].ids[0] {
                    let r = reference[s][t], m = picks[mode]![s][t]
                    differing.append(String(format: "c%d t%d margin %.3f (%d->%d)", s, t, r.logits[0] - r.logits[1], r.ids[0], m.ids[0]))
                }
            }
            report("full depth: \(mode == "rows" ? "one row of \(slots.count) conversations per pass" : "8 rows of one conversation per pass")"
                   + " vs one row per pass: greedy pick differs in \(differing.count)/\(margins.count)"
                   + (differing.isEmpty ? "" : ": " + differing.joined(separator: "; ")))
        }
    }

    /// Token ids, one conversation per line, separated by spaces.
    public static func readTexts(_ url: URL) throws -> [[Int32]] {
        try String(contentsOf: url, encoding: .utf8).split(separator: "\n").map { line in
            line.split(separator: " ").compactMap { Int32($0) }
        }.filter { !$0.isEmpty }
    }
}
