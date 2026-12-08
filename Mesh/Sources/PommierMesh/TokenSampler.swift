import Foundation

/// How the origin draws the next token among the last stage's candidates.
public struct SamplingOptions: Hashable, Sendable {
    /// 0 always takes the most likely token (greedy). 1 follows the model's own probabilities.
    public var temperature: Double
    /// Only the `topK` most likely tokens are considered (at most what the last stage sends).
    public var topK: Int
    /// Among them, only the most likely ones whose probabilities add up to `topP`.
    public var topP: Double
    /// Lowers the score of every token already generated in this answer, to break repetitions.
    public var presencePenalty: Double
    /// With a seed, the same request draws the same answer. Without, each answer differs.
    public var seed: UInt64?

    public init(temperature: Double, topK: Int, topP: Double, presencePenalty: Double = 0, seed: UInt64? = nil) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.presencePenalty = presencePenalty
        self.seed = seed
    }

    public static let greedy = SamplingOptions(temperature: 0, topK: 1, topP: 1)

    public var isGreedy: Bool { temperature <= 0 || topK <= 1 }
}

/// Draws tokens for one answer. Not thread-safe: one sampler per generation.
public struct TokenSampler: Sendable {
    /// Candidates the last stage sends back with every token: an upper bound on `topK`.
    public static let candidateCount = 64

    public let options: SamplingOptions
    private var state: UInt64
    private var seen: Set<Int32> = []

    public init(options: SamplingOptions) {
        self.options = options
        state = options.seed ?? UInt64.random(in: .min ... .max)
    }

    /// The next token: drawn among `candidates` (best first), or `fallback` when there are none.
    public mutating func pick(candidates: [TokenCandidate], fallback: Int32) -> Int32 {
        let token = draw(candidates: candidates, fallback: fallback)
        seen.insert(token)
        return token
    }

    private mutating func draw(candidates: [TokenCandidate], fallback: Int32) -> Int32 {
        guard let best = candidates.first else { return fallback }
        if options.isGreedy && options.presencePenalty == 0 { return best.id }
        var scored = candidates.map { candidate -> (id: Int32, logit: Double) in
            let penalty = seen.contains(candidate.id) ? options.presencePenalty : 0
            return (candidate.id, Double(candidate.logit) - penalty)
        }
        scored.sort { $0.logit > $1.logit }
        if options.isGreedy { return scored[0].id }
        scored = Array(scored.prefix(max(1, options.topK)))
        // Softmax at the temperature, shifted by the best score so that nothing overflows.
        let top = scored[0].logit
        var weights = scored.map { exp(($0.logit - top) / options.temperature) }
        let total = weights.reduce(0, +)
        guard total.isFinite, total > 0 else { return scored[0].id }
        // Nucleus: keep the most likely tokens until their probabilities reach topP.
        if options.topP < 1 {
            var cumulative = 0.0
            var kept = 0
            for weight in weights {
                kept += 1
                cumulative += weight / total
                if cumulative >= options.topP { break }
            }
            weights = Array(weights.prefix(kept))
        }
        let kept = weights.reduce(0, +)
        var target = nextUnit() * kept
        for (index, weight) in weights.enumerated() {
            target -= weight
            if target < 0 { return scored[index].id }
        }
        return scored[weights.count - 1].id
    }

    /// SplitMix64: small, fast, and the same on every device for a given seed.
    private mutating func nextUnit() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z ^= z >> 31
        return Double(z >> 11) / Double(1 << 53)
    }
}
