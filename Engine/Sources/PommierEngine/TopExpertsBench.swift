// MEASUREMENT: Qwen4 with fewer routed experts per token (`Qwen4ExpStage.topExperts`).
//
// Every MLX call here must come from the SAME thread.
import Foundation
import MLX
import MLXLMCommon

public enum TopExpertsBench {
    public struct Variant: Sendable {
        public var name: String
        public var experts: Int?
        public var renormalized: Bool
        public init(name: String, experts: Int?, renormalized: Bool) {
            self.name = name
            self.experts = experts
            self.renormalized = renormalized
        }
    }

    public static let variants: [Variant] = [
        .init(name: "K=8", experts: nil, renormalized: true),
        .init(name: "K=6", experts: 6, renormalized: true),
        .init(name: "K=4", experts: 4, renormalized: true),
        .init(name: "K=2", experts: 2, renormalized: true),
        .init(name: "K=6 not renorm.", experts: 6, renormalized: false),
        .init(name: "K=4 not renorm.", experts: 4, renormalized: false),
        .init(name: "K=2 not renorm.", experts: 2, renormalized: false),
    ]

    /// The model as `slices` loaded one after the other, reading `tokens` (one conversation, in
    /// chunks of 256 rows: the same path for every variant) once per variant. After each slice:
    /// the per-row relative L2 difference of the streams against K=8 (mean, 95th percentile);
    /// after the last: the greedy pick of each row against K=8 and against the text's next token.
    /// At K=8, the share of the top-8 router weight held by experts ranked 5-8 and 7-8.
    public static func agreement(
        directory: URL, slices: [Range<Int>], tokens: [Int32], report: (String) -> Void
    ) throws {
        let chunk = 256
        var inputs: [Data?] = variants.map { _ in nil }
        var shares = (five: 0.0, seven: 0.0, count: 0)
        var inWidth = 0
        var inDType = DType.float16
        for (k, range) in slices.enumerated() {
            let stage = try Stage(directory: directory, first: range.lowerBound, last: range.upperBound)
            var outputs: [Data] = []
            var width = 0
            var dtype = DType.float16
            for (v, variant) in variants.enumerated() {
                Qwen4ExpStage.topExperts = variant.experts
                Qwen4ExpStage.topExpertsRenormalized = variant.renormalized
                if v == 0 {
                    Qwen4ExpProbe.record = { name, value in
                        guard name.hasSuffix(".router.top") else { return }
                        let w = softmax(sorted(-value.reshaped(-1, value.dim(-1)), axis: -1) * -1, axis: -1)
                        let five = w[0..., 4...].sum(axis: -1).mean().item(Float.self)
                        let seven = w[0..., 6...].sum(axis: -1).mean().item(Float.self)
                        shares.five += Double(five)
                        shares.seven += Double(seven)
                        shares.count += 1
                    }
                }
                defer { Qwen4ExpProbe.record = nil }
                try stage.reset()
                var out = Data()
                for start in stride(from: 0, to: tokens.count, by: chunk) {
                    let end = min(start + chunk, tokens.count)
                    var streams: Data? = nil
                    if let input = inputs[v] {
                        let rowBytes = input.count / tokens.count
                        streams = input.subdata(in: (start * rowBytes) ..< (end * rowBytes))
                        stage.setIncomingState(width: inWidth, dtype: inDType)
                    }
                    out.append(try stage.forward(ids: Array(tokens[start ..< end]), streams: streams))
                    width = stage.streamWidth
                    dtype = stage.streamDType
                }
                outputs.append(out)
            }
            Qwen4ExpStage.topExperts = nil
            Qwen4ExpStage.topExpertsRenormalized = true
            let rows = tokens.count
            let reference = MLXArray(outputs[0], [rows, width], dtype: dtype).asType(.float32)
            let norms = sqrt((reference * reference).sum(axis: -1))
            var line: [String] = []
            for v in 1 ..< variants.count {
                let x = MLXArray(outputs[v], [rows, width], dtype: dtype).asType(.float32)
                let d = (sqrt(((x - reference) * (x - reference)).sum(axis: -1)) / norms).asArray(Float.self).sorted()
                line.append(String(format: "%@ mean %.3f p95 %.3f", variants[v].name, d.reduce(0, +) / Float(rows), d[rows * 95 / 100]))
            }
            report("top-experts: after layer \(range.upperBound): stream difference to K=8 (relative L2 per row): " + line.joined(separator: "; "))
            if k == slices.count - 1 {
                // Greedy picks of every row: the head on 256 rows at a time, the same for every variant.
                var picks: [[Int32]] = []
                for out in outputs {
                    var row: [Int32] = []
                    for start in stride(from: 0, to: rows, by: chunk) {
                        let end = min(start + chunk, rows)
                        let rowBytes = out.count / rows
                        row += try stage.candidatesOfRows(
                            streams: out.subdata(in: (start * rowBytes) ..< (end * rowBytes)), rows: end - start,
                            width: width, dtype: dtype, count: 1
                        ).map { $0.ids[0] }
                    }
                    picks.append(row)
                }
                let truth = Array(tokens.dropFirst())
                for (v, variant) in variants.enumerated() {
                    let same = zip(picks[v], picks[0]).filter { $0 == $1 }.count
                    let right = zip(picks[v].dropLast(), truth).filter { $0 == $1 }.count
                    report(String(
                        format: "top-experts: %@ after layer %d: top-1 same as K=8 at %.1f %% of %d positions; equals the text's next token at %.1f %%",
                        variant.name, range.upperBound, 100 * Double(same) / Double(rows), rows,
                        100 * Double(right) / Double(truth.count)))
                }
            }
            inputs = outputs.map { Optional($0) }
            inWidth = width
            inDType = dtype
            for s in 0 ..< Stage.slotCount {
                try stage.select(slot: s)
                try stage.reset()
            }
            try stage.select(slot: 0)
            EngineMemory.releaseCachedBuffers()
        }
        if shares.count > 0 {
            report(String(
                format: "top-experts: at K=8, mean share of the top-8 router weight held by experts ranked 5-8: %.1f %%, ranked 7-8: %.1f %% (%d layer-chunks)",
                100 * shares.five / Double(shares.count), 100 * shares.seven / Double(shares.count), shares.count))
        }
    }

    /// Milliseconds per pass of `k` rows of one conversation on layers `layers`, with the
    /// process's `POMMIER_TOP_EXPERTS` (compiled traces keep it): median of 30 after 5.
    public static func speed(directory: URL, layers: Range<Int>, rows: [Int], tokens: [Int32], report: (String) -> Void) throws {
        let stage = try Stage(directory: directory, first: layers.lowerBound, last: layers.upperBound)
        var line: [String] = []
        for k in rows {
            try stage.reset()
            _ = try stage.forward(ids: Array(tokens[0 ..< 64]), streams: nil)
            var times: [Double] = []
            var at = 64
            for _ in 0 ..< 35 {
                let ids = Array(tokens[at ..< (at + k)])
                at += k
                let t0 = DispatchTime.now().uptimeNanoseconds
                _ = try stage.forward(ids: ids, streams: nil)
                times.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
            }
            let median = times.dropFirst(5).sorted()[15]
            line.append(String(format: "%d rows %.2f ms (%.2f ms a row)", k, median, median / Double(k)))
        }
        try stage.reset()
        report("top-experts speed, K=\(Qwen4ExpStage.topExperts.map(String.init) ?? "8"), layers \(layers): " + line.joined(separator: ", "))
    }
}
