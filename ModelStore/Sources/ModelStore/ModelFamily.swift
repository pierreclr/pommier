import Foundation

/// How a checkpoint is quantized, as its `config.json` and tensors say.
public struct QuantizationInfo: Codable, Hashable, Sendable {
    /// Default bits of the quantized layers; 16 for an unquantized bf16/fp16 checkpoint, 8 for FP8.
    public var bits: Int
    public var groupSize: Int?
    /// `affine`, `mxfp4`, `nvfp4`, `mxfp8`, ... (`nil` when not quantized).
    public var mode: String?
    /// Every bit width used by some module (the default and the per-module overrides).
    public var bitWidths: [Int]
    /// Number of modules quantized differently from the default.
    public var overrideCount: Int
    /// Whether the weights are FP8 blocks the engine expands to bf16 when loading.
    public var isFP8: Bool

    /// A short label for people: "4-bit", "mixed 4–8-bit", "bf16", "fp8", "mxfp4".
    public var label: String {
        if isFP8 { return "fp8" }
        guard let mode else { return bits == 16 ? "bf16" : "\(bits)-bit" }
        let prefix = mode == "affine" ? "" : "\(mode) "
        if bitWidths.count > 1, let low = bitWidths.min(), let high = bitWidths.max() {
            return "\(prefix)mixed \(low)–\(high)-bit"
        }
        return mode == "affine" ? "\(bits)-bit" : mode
    }
}

/// A model architecture the engine can run, described as data so that adding one is one entry.
public struct ModelFamily: Sendable {
    public var id: String
    /// Top-level `model_type` values the engine accepts (the engine checks the top-level value).
    public var modelTypes: Set<String>
    /// Substring naming the tensors of the n-gram table, kept on disk rather than in memory.
    public var diskTableMarker: String?
    /// Keys the engine decodes without a default from the text configuration.
    public var requiredTextKeys: [String]
    /// What makes the engine's fast kernels run: 4-bit affine with one of these group sizes.
    public var fastKernelBits: Int
    public var fastKernelGroupSizes: Set<Int>
    public var fastKernelMode: String
    /// Tensor name fragments of the modules the fast kernels cover.
    public var fastKernelModules: [String]
    /// Extra checks beyond required keys; returns the problems found.
    public var validate: @Sendable (_ text: [String: Any]) -> [String]

    /// The text part of a configuration: `text_config` when present (multimodal and
    /// transformers-style text configs), the top level otherwise.
    public static func textConfiguration(_ config: [String: Any]) -> [String: Any] {
        (config["text_config"] as? [String: Any]) ?? config
    }

    public func layerCount(_ config: [String: Any]) -> Int? {
        Self.textConfiguration(config)["num_hidden_layers"] as? Int
    }

    /// The quantization the engine reads: the `quantization` key (not `quantization_config`),
    /// with per-module overrides interleaved.
    public func quantization(_ config: [String: Any], tensorDTypes: Set<String>) -> QuantizationInfo {
        let isFP8 = tensorDTypes.contains { $0.hasPrefix("F8") }
        guard let quantization = config["quantization"] as? [String: Any], let bits = quantization["bits"] as? Int else {
            let float32Only = tensorDTypes.subtracting(["F32"]).isEmpty
            return QuantizationInfo(
                bits: isFP8 ? 8 : (float32Only ? 32 : 16), groupSize: nil, mode: nil,
                bitWidths: [isFP8 ? 8 : 16], overrideCount: 0, isFP8: isFP8)
        }
        let groupSize = quantization["group_size"] as? Int
        let mode = quantization["mode"] as? String ?? "affine"
        var widths: Set<Int> = [bits]
        var overrides = 0
        for (key, value) in quantization where !["group_size", "bits", "mode", "quant_method", "linear_class", "quantization_mode"].contains(key) {
            if let module = value as? [String: Any] {
                let moduleBits = module["bits"] as? Int ?? bits
                let moduleGroup = module["group_size"] as? Int ?? groupSize
                let moduleMode = module["mode"] as? String ?? mode
                if moduleBits != bits || moduleGroup != groupSize || moduleMode != mode {
                    overrides += 1
                    widths.insert(moduleBits)
                }
            } else if value as? Bool == false {
                overrides += 1
            }
        }
        return QuantizationInfo(
            bits: bits, groupSize: groupSize, mode: mode, bitWidths: widths.sorted(),
            overrideCount: overrides, isFP8: isFP8)
    }

    /// The effective quantization of one module (a tensor name without `.weight`/`.scales`/`.biases`).
    func moduleQuantization(_ module: String, config: [String: Any]) -> (bits: Int, groupSize: Int?, mode: String)? {
        guard let quantization = config["quantization"] as? [String: Any], let bits = quantization["bits"] as? Int else {
            return nil
        }
        let groupSize = quantization["group_size"] as? Int
        let mode = quantization["mode"] as? String ?? "affine"
        if let override = quantization[module] as? [String: Any] {
            return (override["bits"] as? Int ?? bits, override["group_size"] as? Int ?? groupSize,
                override["mode"] as? String ?? mode)
        }
        if quantization[module] as? Bool == false { return nil }
        return (bits, groupSize, mode)
    }

    func runsFastKernels(_ q: (bits: Int, groupSize: Int?, mode: String)?) -> Bool {
        guard let q, let group = q.groupSize else { return false }
        return q.bits == fastKernelBits && q.mode == fastKernelMode && fastKernelGroupSizes.contains(group)
    }
}

extension ModelFamily {
    /// The hybrid linear-attention MoE with hyper-connections and an n-gram embedding table
    /// (`qwen4_moe`, its text-only `qwen4_moe_text`, and `qwen4_exp`).
    ///
    /// The rules mirror the engine's configuration decoder and validator: required keys, layer
    /// kinds, PLE layers, indexer and n-gram constraints. The fast Metal kernels (MoE block,
    /// hyper-connection mixer, n-gram lookup) only run on 4-bit affine weights with group size
    /// 32, 64 or 128; other quantizations load and take the generic path.
    public static let qwen4Hybrid = ModelFamily(
        id: "qwen4-hybrid",
        modelTypes: ["qwen4_moe", "qwen4_moe_text", "qwen4_exp"],
        diskTableMarker: "ngram_embedding",
        requiredTextKeys: [
            "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "head_dim", "vocab_size", "rms_norm_eps", "rope_parameters", "eos_token_id",
            "num_experts", "num_experts_per_tok", "moe_intermediate_size",
            "shared_expert_intermediate_size", "linear_num_key_heads", "linear_num_value_heads",
            "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim", "hc_count",
            "hc_lowrank", "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim",
            "indexer_budget", "indexer_compress_ratio", "ngram_size", "heads_per_ngram",
            "ngram_vocab_size_base", "ple_embed_dim", "ple_layer_ids",
        ],
        fastKernelBits: 4, fastKernelGroupSizes: [32, 64, 128], fastKernelMode: "affine",
        fastKernelModules: [
            ".mlp.switch_mlp.", ".mlp.experts.", ".mlp.shared_expert.", ".mlp.shared_expert_gate",
            "hyper_connection", "input_mix_weight", "ngram_embedding",
        ],
        validate: { text in
            var problems: [String] = []
            let layers = text["num_hidden_layers"] as? Int ?? 0
            let interval = text["full_attention_interval"] as? Int ?? 4
            var kinds = (text["layer_types"] as? [String]) ?? []
            if kinds.isEmpty, interval > 0 {
                kinds = (0 ..< layers).map { ($0 + 1) % interval == 0 ? "full_attention" : "linear_attention" }
            }
            kinds = kinds.map { $0 == "indexed_attention" ? "full_attention" : $0 }
            if kinds.count != layers {
                problems.append("layer_types has \(kinds.count) entries for \(layers) layers")
            }
            if Set(kinds) != ["linear_attention", "full_attention"] {
                problems.append("layer_types must mix linear_attention and full_attention")
            }
            for id in text["ple_layer_ids"] as? [Int] ?? [] {
                if !(1 ... max(layers, 1)).contains(id) || kinds.indices.contains(id - 1) && kinds[id - 1] != "linear_attention" {
                    problems.append("ple_layer_ids entry \(id) is not a linear_attention layer (1-based)")
                }
            }
            if let experts = text["num_experts"] as? Int, let perToken = text["num_experts_per_tok"] as? Int,
                !(1 ... max(experts, 1)).contains(perToken)
            {
                problems.append("num_experts_per_tok must be between 1 and num_experts")
            }
            if let kv = text["indexer_kv_heads"] as? Int, kv != 1 {
                problems.append("indexer_kv_heads must be 1, got \(kv)")
            }
            if let ratio = text["indexer_compress_ratio"] as? Int, let budget = text["indexer_budget"] as? Int,
                ratio <= 0 || budget < ratio
            {
                problems.append("indexer_budget must hold at least one indexer_compress_ratio block")
            }
            if let n = text["ngram_size"] as? Int, let heads = text["heads_per_ngram"] as? Int {
                if n < 2 || heads <= 0 {
                    problems.append("ngram_size must be at least 2 and heads_per_ngram positive")
                } else if let dim = text["ple_embed_dim"] as? Int, dim % ((n - 1) * heads) != 0 {
                    problems.append("ple_embed_dim must divide into \((n - 1) * heads) n-gram heads")
                }
            }
            if let rope = text["rope_parameters"] as? [String: Any] {
                if !(rope["rope_theta"] is NSNumber) {
                    problems.append("rope_parameters needs a numeric rope_theta")
                }
                if let section = rope["mrope_section"] as? [Any], section.count != 3 {
                    problems.append("rope_parameters.mrope_section must have 3 entries")
                }
            }
            switch text["eos_token_id"] {
            case is Int: break
            case let ids as [Int] where !ids.isEmpty: break
            default: problems.append("eos_token_id must be an integer or a nonempty integer list")
            }
            return problems
        })

    /// The families the engine supports today.
    public static let supported: [ModelFamily] = [.qwen4Hybrid]
}
