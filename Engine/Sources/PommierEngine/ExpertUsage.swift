// DEVELOPMENT: how often each expert of each layer is chosen while a stage reads tokens.
// Same thread as every other MLX call of the stage.
import MLX
import MLXLMCommon

public enum ExpertUsage {
    /// Starts counting: from now on every router keeps the experts it chose.
    public static func start() { Qwen4ExpStage.routedExperts = [] }

    /// Stops counting. `[layer][expert]`: times that expert was chosen, for a stage of `layers`
    /// layers called in order at every pass.
    public static func stop(layers: Int, experts: Int = 256) -> [[Int]] {
        let chosen = Qwen4ExpStage.routedExperts ?? []
        Qwen4ExpStage.routedExperts = nil
        var counts = [[Int]](repeating: [Int](repeating: 0, count: experts), count: layers)
        for (call, indices) in chosen.enumerated() {
            for expert in indices.asType(.int32).asArray(Int32.self) where expert >= 0 && Int(expert) < experts {
                counts[call % layers][Int(expert)] += 1
            }
        }
        return counts
    }

    /// DEVELOPMENT: starts (or restarts) the per-side timing of the layers reading a chunk.
    public static func startChunkProfile() { Qwen4ExpStage.chunkProfile = (0, 0, 0) }

    /// Time per layer and chunk on the attention side and on the MoE side since the start.
    public static var chunkProfileSummary: String {
        guard let profile = Qwen4ExpStage.chunkProfile, profile.calls > 0 else { return "" }
        let n = Double(profile.calls) * 1e6
        return String(format: "; reading per layer and chunk: attention side %.2f ms, MoE side %.2f ms (%d calls)",
                      Double(profile.attention) / n, Double(profile.moe) / n, profile.calls)
    }
}
