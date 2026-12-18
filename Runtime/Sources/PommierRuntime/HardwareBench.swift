import Foundation
import PommierEngine

/// The hardware yardstick of the engine, for the command line and the apps.
public enum HardwareBench {
    public static func run(sustained: Double, only: String? = nil, report: (String) -> Void) {
        Bench.run(sustained: sustained, only: only, report: report)
    }

    /// What a hand-over between compute units costs (see `RelayBench`). `coreML`: the folder of
    /// the models compiled by scripts/relay-cost.py, or nil to skip the Core ML part.
    public static func relay(coreML: URL?, report: (String) -> Void) {
        RelayBench.run(coreML: coreML, report: report)
    }

    /// A Core ML block held on the Neural Engine, alone then with the GPU loaded (see `RelayBench.heat`).
    /// `gflopsPerCall`: nil to read them from the `models.json` beside the model.
    public static func heat(
        model: URL, gflopsPerCall: Double?, seconds: Double, withGPU: Bool = true, pause: Double = 0,
        report: @escaping (String) -> Void
    ) {
        RelayBench.heat(
            model: model, gflopsPerCall: gflopsPerCall, seconds: seconds, withGPU: withGPU, pause: pause, report: report)
    }

    /// GFLOP of one call of a block of `experts` experts over `tokens` positions.
    public static func expertGFLOP(experts: Int, tokens: Int) -> Double {
        RelayBench.expertGFLOP(experts: experts, tokens: tokens)
    }

    /// EXPERIMENTAL: one row of several conversations in one pass against one pass per
    /// conversation, on layers `layers` of this device (see `BatchRowsBench`).
    public static func batchRows(
        directory: URL, layers: Range<Int>, counts: [Int], tokens: Int, report: (String) -> Void
    ) throws {
        try BatchRowsBench.run(directory: directory, layers: layers, counts: counts, tokens: tokens, report: report)
    }

    /// DEVELOPMENT: where one row per pass and several rows in one pass part (see `BatchRowsDivergence`).
    public static func batchRowsDivergence(
        directory: URL, layers: Range<Int>?, slices: [Range<Int>], texts: URL, steps: Int, rows: Int = 8, report: (String) -> Void
    ) throws {
        let ids = try BatchRowsDivergence.readTexts(texts)
        if let layers {
            try BatchRowsDivergence.probes(directory: directory, layers: layers, texts: ids, rows: rows, report: report)
        } else {
            try BatchRowsDivergence.fullDepth(
                directory: directory, slices: slices, texts: ids, promptLength: 16, steps: steps, report: report)
        }
    }

    /// MEASUREMENT: fewer routed experts per token (see `TopExpertsBench`). `layers`: speed on that
    /// slice; otherwise agreement through `slices`. `tokens`: a file of token ids.
    public static func topExperts(
        directory: URL, layers: Range<Int>?, slices: [Range<Int>], tokens: URL, report: (String) -> Void
    ) throws {
        let ids = try BatchRowsDivergence.readTexts(tokens).flatMap { $0 }
        if let layers {
            try TopExpertsBench.speed(directory: directory, layers: layers, rows: [1, 4, 8], tokens: ids, report: report)
        } else {
            try TopExpertsBench.agreement(directory: directory, slices: slices, tokens: ids, report: report)
        }
    }

    /// A chunk handed GPU -> Core ML -> GPU, each part timed (see `RelayBench.chunk`).
    public static func chunkRelay(model: URL, rounds: Int, report: (String) -> Void) {
        RelayBench.chunk(model: model, rounds: rounds, report: report)
    }
}
