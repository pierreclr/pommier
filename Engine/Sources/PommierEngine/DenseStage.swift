// A dense stage: layers [first, last) of a plain Qwen3 decoder, hidden state in, hidden state out.
//
// For models whose backbone is a Qwen3 decoder but whose inputs and outputs are not one token per
// step (MOSS-TTS: one text token and 32 audio codes in, 33 heads out). The device that owns the
// embeddings and the heads sends the hidden state of each new row; the stage runs its layers with
// its own key-value cache and returns the hidden state.
//
// Every call must come from the SAME thread: MLX binds its execution stream to the calling thread.
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The decoder's shape, from `language_config` (or the top level) of the model's `config.json`.
public struct DenseConfiguration: Sendable, Equatable {
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var attentionHeads: Int
    public var kvHeads: Int
    public var headDim: Int
    public var hiddenLayers: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var modelType: String

    public init(configFile: URL) throws {
        let root = (try JSONSerialization.jsonObject(with: Data(contentsOf: configFile)) as? [String: Any]) ?? [:]
        let config = (root["language_config"] as? [String: Any]) ?? root
        func int(_ key: String) throws -> Int {
            guard let value = (config[key] as? NSNumber)?.intValue else {
                throw StageError.unsupportedModel("config.json has no \(key)")
            }
            return value
        }
        modelType = (config["model_type"] as? String) ?? ""
        guard modelType == "qwen3" else { throw StageError.unsupportedModel(modelType) }
        let kinds = (config["layer_types"] as? [String]) ?? []
        guard kinds.allSatisfy({ $0 == "full_attention" }) else {
            throw StageError.unsupportedModel("qwen3 with sliding attention layers")
        }
        hiddenSize = try int("hidden_size")
        intermediateSize = try int("intermediate_size")
        attentionHeads = try int("num_attention_heads")
        kvHeads = try int("num_key_value_heads")
        hiddenLayers = try int("num_hidden_layers")
        headDim = (config["head_dim"] as? NSNumber)?.intValue ?? hiddenSize / attentionHeads
        rmsNormEps = (config["rms_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6
        ropeTheta = (config["rope_theta"] as? NSNumber)?.floatValue ?? 1_000_000
    }
}

private final class DenseAttention: Module {
    let heads: Int
    let kvHeads: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    let rope: RoPE

    init(_ c: DenseConfiguration) {
        heads = c.attentionHeads
        kvHeads = c.kvHeads
        scale = pow(Float(c.headDim), -0.5)
        _wq.wrappedValue = Linear(c.hiddenSize, c.attentionHeads * c.headDim, bias: false)
        _wk.wrappedValue = Linear(c.hiddenSize, c.kvHeads * c.headDim, bias: false)
        _wv.wrappedValue = Linear(c.hiddenSize, c.kvHeads * c.headDim, bias: false)
        _wo.wrappedValue = Linear(c.attentionHeads * c.headDim, c.hiddenSize, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
        rope = RoPE(dimensions: c.headDim, traditional: false, base: c.ropeTheta)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCacheSimple)
        -> MLXArray
    {
        let (b, l) = (x.dim(0), x.dim(1))
        var queries = qNorm(wq(x).reshaped(b, l, heads, -1)).transposed(0, 2, 1, 3)
        var keys = kNorm(wk(x).reshaped(b, l, kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = wv(x).reshaped(b, l, kvHeads, -1).transposed(0, 2, 1, 3)
        let offset = cache.offset
        queries = rope(queries, offset: offset)
        keys = rope(keys, offset: offset)
        let (allKeys, allValues) = cache.update(keys: keys, values: values)
        let output = MLXFast.scaledDotProductAttention(
            queries: queries, keys: allKeys, values: allValues, scale: scale, mask: mask)
        return wo(output.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }
}

private final class DenseMLP: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear

    init(_ c: DenseConfiguration) {
        _gate.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _down.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: false)
        _up.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { down(silu(gate(x)) * up(x)) }
}

private final class DenseBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: DenseAttention
    let mlp: DenseMLP
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm

    init(_ c: DenseConfiguration) {
        _attention.wrappedValue = DenseAttention(c)
        mlp = DenseMLP(c)
        _inputNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCacheSimple)
        -> MLXArray
    {
        let h = x + attention(inputNorm(x), mask: mask, cache: cache)
        return h + mlp(postAttentionNorm(h))
    }
}

private final class DenseLayers: Module {
    let layers: [DenseBlock]
    init(_ c: DenseConfiguration, count: Int) {
        layers = (0 ..< count).map { _ in DenseBlock(c) }
    }
}

public final class DenseStage {
    public let first: Int
    public let last: Int
    public let configuration: DenseConfiguration
    /// Values per row of the state, in and out.
    public var width: Int { configuration.hiddenSize }
    /// Bytes of weights this stage holds.
    public private(set) var weightBytes = 0

    private let model: DenseLayers
    private var cache: [KVCacheSimple]
    private let dtype: DType

    /// Loads layers `[first, last)` from the safetensors files of `directory`, which also holds
    /// the model's `config.json`. Tensors are named `<prefix><layer>.<…>`; the other tensors of
    /// the files are never read.
    public init(directory: URL, first: Int, last: Int, prefix: String = "language_model.layers.") throws {
        configuration = try DenseConfiguration(configFile: directory.appendingPathComponent("config.json"))
        guard first >= 0, first < last, last <= configuration.hiddenLayers else {
            throw StageError.unsupportedModel("layers \(first)..<\(last) of \(configuration.hiddenLayers)")
        }
        self.first = first
        self.last = last
        model = DenseLayers(configuration, count: last - first)

        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
        var weights: [String: MLXArray] = [:]
        for file in files {
            for (name, array) in try loadArrays(url: file) {
                let name = name.hasPrefix("model.") ? String(name.dropFirst("model.".count)) : name
                guard name.hasPrefix(prefix) else { continue }
                let rest = name.dropFirst(prefix.count)
                guard let dot = rest.firstIndex(of: "."), let index = Int(rest[..<dot]),
                    (first ..< last).contains(index)
                else { continue }
                weights["layers.\(index - first)" + rest[dot...]] = array
            }
        }
        let expected = model.parameters().flattened().count
        guard weights.count == expected else {
            throw StageError.unsupportedModel(
                "found \(weights.count) tensors for layers \(first)..<\(last), expected \(expected)")
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        model.train(false)
        let parameters = model.parameters().flattened()
        eval(parameters.map(\.1))
        weightBytes = parameters.reduce(0) { $0 + $1.1.nbytes }
        dtype = parameters.first { $0.0.hasSuffix("q_proj.weight") }?.1.dtype ?? .float32
        cache = (first ..< last).map { _ in KVCacheSimple() }
        // Above its memory limit MLX waits for each operation to end before starting the next.
        Memory.memoryLimit = 1 << 40
    }

    /// Forgets the rows read so far.
    public func reset() {
        cache = (first ..< last).map { _ in KVCacheSimple() }
        Memory.clearCache()
    }

    /// Rows read since the last reset.
    public var position: Int { cache.first?.offset ?? 0 }

    /// Runs the layers on `rows` new rows. `state`: their hidden states as Float32, row by row.
    /// Returns the hidden states after the last layer of the stage, in the same format.
    public func forward(rows: Int, state: Data) throws -> Data {
        let expected = rows * width * MemoryLayout<Float32>.size
        guard rows > 0, state.count == expected else {
            throw StageError.badStreams(expected: expected, got: state.count)
        }
        var h = MLXArray(state, [1, rows, width], dtype: .float32).asType(dtype)
        let mask = createAttentionMask(h: h, cache: cache[0])
        for (layer, cache) in zip(model.layers, cache) {
            h = layer(h, mask: mask, cache: cache)
        }
        let output = h.asType(.float32)
        eval(output, cache.flatMap { $0.state })
        return output.asData(access: .copy).data
    }
}
