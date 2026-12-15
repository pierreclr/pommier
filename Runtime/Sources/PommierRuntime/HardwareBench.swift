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

    /// A chunk handed GPU -> Core ML -> GPU, each part timed (see `RelayBench.chunk`).
    public static func chunkRelay(model: URL, rounds: Int, report: (String) -> Void) {
        RelayBench.chunk(model: model, rounds: rounds, report: report)
    }
}
