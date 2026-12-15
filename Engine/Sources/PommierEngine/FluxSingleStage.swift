// A stage of single-stream blocks of a FLUX-family image transformer (Chroma): blocks
// [first, last) of `single_blocks`, hidden state in, hidden state out.
//
// The device that owns the rest of the model sends, for each pass, the joint text+image hidden
// state, the rotary position table and the modulation vectors of this stage's blocks. Nothing
// is kept between passes.
//
// Every call must come from the SAME thread: MLX binds its execution stream to the calling thread.
import Foundation
import MLX
import MLXNN

private final class FluxQKNorm: Module {
    @ModuleInfo(key: "query_norm") var queryNorm: RMSNorm
    @ModuleInfo(key: "key_norm") var keyNorm: RMSNorm

    init(_ dimensions: Int) {
        _queryNorm.wrappedValue = RMSNorm(dimensions: dimensions, eps: 1e-5)
        _keyNorm.wrappedValue = RMSNorm(dimensions: dimensions, eps: 1e-5)
    }
}

private final class FluxSingleBlock: Module {
    let hiddenSize: Int
    let heads: Int
    let linear1: Linear
    let linear2: Linear
    let norm: FluxQKNorm
    @ModuleInfo(key: "pre_norm") var preNorm: LayerNorm

    init(hiddenSize: Int, heads: Int, mlpRatio: Int) {
        self.hiddenSize = hiddenSize
        self.heads = heads
        let mlp = hiddenSize * mlpRatio
        linear1 = Linear(hiddenSize, hiddenSize * 3 + mlp)
        linear2 = Linear(hiddenSize + mlp, hiddenSize)
        norm = FluxQKNorm(hiddenSize / heads)
        _preNorm.wrappedValue = LayerNorm(dimensions: hiddenSize, eps: 1e-6, affine: false)
    }

    /// Rotates pairs of values by the position table `pe` `[1, 1, L, D/2, 2, 2]`.
    private func rotate(_ x: MLXArray, _ pe: MLXArray) -> MLXArray {
        let shape = x.shape
        let pairs = x.reshaped(shape.dropLast() + [-1, 1, 2])
        let rotated = pairs[.ellipsis, 0] * pe[.ellipsis, 0] + pairs[.ellipsis, 1] * pe[.ellipsis, 1]
        return rotated.reshaped(shape)
    }

    /// `shift`, `scale`, `gate`: `[1, 1, hidden]`.
    func callAsFunction(_ x: MLXArray, shift: MLXArray, scale: MLXArray, gate: MLXArray, pe: MLXArray) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let modulated = (1 + scale) * preNorm(x) + shift
        let parts = split(linear1(modulated), indices: [hiddenSize, 2 * hiddenSize, 3 * hiddenSize], axis: -1)
        func headed(_ a: MLXArray) -> MLXArray { a.reshaped(b, l, heads, -1).transposed(0, 2, 1, 3) }
        let dtype = x.dtype
        let q = rotate(norm.queryNorm(headed(parts[0])).asType(dtype), pe)
        let k = rotate(norm.keyNorm(headed(parts[1])).asType(dtype), pe)
        let v = headed(parts[2])
        let scaleFactor = pow(Float(hiddenSize / heads), -0.5)
        let attention = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scaleFactor, mask: nil)
            .transposed(0, 2, 1, 3).reshaped(b, l, -1)
        let y = linear2(concatenated([attention, geluApproximate(parts[3])], axis: 2))
        return x + gate * y
    }
}

private final class FluxSingleBlocks: Module {
    @ModuleInfo(key: "single_blocks") var blocks: [FluxSingleBlock]
    init(count: Int, hiddenSize: Int, heads: Int, mlpRatio: Int) {
        _blocks.wrappedValue = (0 ..< count).map { _ in
            FluxSingleBlock(hiddenSize: hiddenSize, heads: heads, mlpRatio: mlpRatio)
        }
    }
}

public final class FluxSingleStage {
    public private(set) var first: Int
    public let last: Int
    public let hiddenSize: Int
    public let heads: Int
    /// Values per position of the rotary table: head size / 2 pairs, each a 2 × 2 rotation.
    public var positionWidth: Int { hiddenSize / heads / 2 * 4 }
    /// Values of modulation per pass: shift, scale and gate for each block.
    public var modulationCount: Int { (last - first) * 3 * hiddenSize }
    public private(set) var weightBytes = 0

    private var blocks: [FluxSingleBlock]
    private let directory: URL
    private let mlpRatio: Int
    private let dtype: DType

    /// Loads `single_blocks.<first ..< last>` from the safetensors files of `directory`
    /// (original FLUX key names, with or without the `model.diffusion_model.` prefix).
    public init(directory: URL, first: Int, last: Int, hiddenSize: Int = 3072, heads: Int = 24, mlpRatio: Int = 4) throws {
        guard first >= 0, first < last else {
            throw StageError.unsupportedModel("single blocks \(first)..<\(last)")
        }
        self.first = first
        self.last = last
        self.hiddenSize = hiddenSize
        self.heads = heads
        self.directory = directory
        self.mlpRatio = mlpRatio
        blocks = try Self.load(directory: directory, range: first ..< last, hiddenSize: hiddenSize, heads: heads, mlpRatio: mlpRatio)
        let parameters = blocks[0].parameters().flattened()
        dtype = parameters.first { $0.0.hasSuffix("linear1.weight") }?.1.dtype ?? .float32
        weightBytes = Self.bytes(blocks)
        Memory.memoryLimit = 1 << 40
    }

    private static func bytes(_ blocks: [FluxSingleBlock]) -> Int {
        blocks.reduce(0) { $0 + $1.parameters().flattened().reduce(0) { $0 + $1.1.nbytes } }
    }

    private static func load(directory: URL, range: Range<Int>, hiddenSize: Int, heads: Int, mlpRatio: Int) throws -> [FluxSingleBlock] {
        let model = FluxSingleBlocks(count: range.count, hiddenSize: hiddenSize, heads: heads, mlpRatio: mlpRatio)
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
        let prefix = "single_blocks."
        var weights: [String: MLXArray] = [:]
        for file in files {
            for (name, array) in try loadArrays(url: file) {
                var name = name
                if name.hasPrefix("model.diffusion_model.") { name.removeFirst("model.diffusion_model.".count) }
                guard name.hasPrefix(prefix) else { continue }
                let rest = name.dropFirst(prefix.count)
                guard let dot = rest.firstIndex(of: "."), let index = Int(rest[..<dot]), range.contains(index)
                else { continue }
                var tail = String(rest[dot...])
                // The checkpoint calls the RMS norm's weight "scale".
                if tail.hasSuffix(".scale") { tail = String(tail.dropLast(".scale".count)) + ".weight" }
                weights["single_blocks.\(index - range.lowerBound)" + tail] = array
            }
        }
        let expected = model.parameters().flattened().count
        guard weights.count == expected else {
            throw StageError.unsupportedModel(
                "found \(weights.count) tensors for single blocks \(range), expected \(expected)")
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        model.train(false)
        eval(model.parameters().flattened().map(\.1))
        return model.blocks
    }

    /// Moves the start of the stage: a lower `newFirst` reads the missing blocks from disk, a
    /// higher one frees the leading blocks. The other blocks stay in memory untouched.
    public func move(first newFirst: Int) throws {
        guard newFirst >= 0, newFirst < last else {
            throw StageError.unsupportedModel("single blocks \(newFirst)..<\(last)")
        }
        if newFirst < first {
            let added = try Self.load(
                directory: directory, range: newFirst ..< first, hiddenSize: hiddenSize, heads: heads, mlpRatio: mlpRatio)
            blocks = added + blocks
        } else if newFirst > first {
            blocks.removeFirst(newFirst - first)
            Memory.clearCache()
        }
        first = newFirst
        weightBytes = Self.bytes(blocks)
    }

    /// One pass over `positions` joint text+image positions. All values are Float32:
    /// `state` `[positions, hidden]`, `rotary` `[positions, positionWidth]`,
    /// `modulation` `[blocks, 3, hidden]` (shift, scale, gate per block).
    public func forward(positions: Int, state: Data, rotary: Data, modulation: Data) throws -> Data {
        let size = MemoryLayout<Float32>.size
        guard positions > 0, state.count == positions * hiddenSize * size else {
            throw StageError.badStreams(expected: positions * hiddenSize * size, got: state.count)
        }
        guard rotary.count == positions * positionWidth * size else {
            throw StageError.badStreams(expected: positions * positionWidth * size, got: rotary.count)
        }
        guard modulation.count == modulationCount * size else {
            throw StageError.badStreams(expected: modulationCount * size, got: modulation.count)
        }
        var x = MLXArray(state, [1, positions, hiddenSize], dtype: .float32).asType(dtype)
        let pe = MLXArray(rotary, [1, 1, positions, positionWidth / 4, 2, 2], dtype: .float32).asType(dtype)
        let mods = MLXArray(modulation, [last - first, 3, hiddenSize], dtype: .float32).asType(dtype)
        for (index, block) in blocks.enumerated() {
            func vector(_ k: Int) -> MLXArray { mods[index, k].reshaped(1, 1, hiddenSize) }
            x = block(x, shift: vector(0), scale: vector(1), gate: vector(2), pe: pe)
            // Evaluate block by block so the graph of a whole pass is never held at once.
            eval(x)
        }
        let output = x.asType(.float32)
        eval(output)
        Memory.clearCache()
        return output.asData(access: .copy).data
    }
}
