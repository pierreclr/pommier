// EXPERIMENTAL (POMMIER_NE_SEGMENT_DIR): segment A of the linear-attention layers on the Neural
// Engine while a prompt is read in chunks. The folder holds `layer<N>-segA.mlmodelc`, built by
// scripts/ane/convert-segment.py for chunks of a fixed size; other chunks and layers stay in MLX.
//
// Same thread as every other MLX call of the stage.
import CoreML
import Foundation
import MLX
import MLXLMCommon

public enum NESegment {
    private final class Segment {
        let model: MLModel
        let input: String
        let output: String
        let channels: Int
        let outChannels: Int
        let tokens: Int
        /// Page-aligned output memory, Core ML's output backing, read by MLX in place.
        let memory: UnsafeMutableRawPointer
        let options = MLPredictionOptions()

        init?(_ url: URL) {
            let configuration = MLModelConfiguration()
            configuration.computeUnits = .cpuAndNeuralEngine
            guard let model = try? MLModel(contentsOf: url, configuration: configuration),
                let input = model.modelDescription.inputDescriptionsByName.first,
                let output = model.modelDescription.outputDescriptionsByName.first,
                let inShape = input.value.multiArrayConstraint?.shape.map(\.intValue),
                let outShape = output.value.multiArrayConstraint?.shape.map(\.intValue),
                inShape.count == 4, outShape.count == 4, inShape[3] == outShape[3]
            else { return nil }
            self.model = model
            (self.input, self.output) = (input.key, output.key)
            (channels, outChannels, tokens) = (inShape[1], outShape[1], inShape[3])
            let bytes = outChannels * tokens * 2
            let page = 16384
            memory = UnsafeMutableRawPointer.allocate(byteCount: (bytes + page - 1) / page * page, alignment: page)
            let strides = [outChannels * tokens, tokens, tokens, 1].map { NSNumber(value: $0) }
            guard let backing = try? MLMultiArray(
                dataPointer: memory, shape: outShape.map { NSNumber(value: $0) }, dataType: .float16,
                strides: strides, deallocator: nil)
            else { return nil }
            options.outputBackings = [output.key: backing]
            // One call on zeros: the first one prepares the Neural Engine.
            guard let zeros = try? MLMultiArray(shape: inShape.map { NSNumber(value: $0) }, dataType: .float16),
                let features = try? MLDictionaryFeatureProvider(dictionary: [input.key: zeros]),
                (try? model.prediction(from: features, options: options)) != nil
            else { return nil }
        }

        deinit { memory.deallocate() }
    }

    nonisolated(unsafe) private static var segments: [Int: Segment?] = [:]
    nonisolated(unsafe) private static var directory: URL?
    /// Calls, and nanoseconds spent before, inside and after the prediction.
    nonisolated(unsafe) private static var stats = (calls: 0, toCoreML: UInt64(0), predict: UInt64(0), back: UInt64(0))
    nonisolated(unsafe) private static var notes: [String] = []

    /// Installs the hook when POMMIER_NE_SEGMENT_DIR is set, and loads the segments of `layers`.
    public static func installIfAsked(layers: Range<Int>) {
        guard let path = ProcessInfo.processInfo.environment["POMMIER_NE_SEGMENT_DIR"], !path.isEmpty
        else { return }
        directory = URL(fileURLWithPath: path)
        Qwen4ExpStage.segmentA = { layer, h in run(layer, h) }
        for layer in layers { _ = segment(layer) }
    }

    /// Restarts the timing (model loads are not timed in it).
    public static func resetStats() { stats = (0, 0, 0, 0) }

    /// Load notes and the time per call since the last reset, or "" without calls.
    public static var summary: String {
        var lines = notes
        if stats.calls > 0 {
            let n = Double(stats.calls) * 1e6
            lines.append(String(
                format: "ne segment A per call: to Core ML %.2f ms, prediction %.2f ms, back to MLX %.2f ms (%d calls)",
                Double(stats.toCoreML) / n, Double(stats.predict) / n, Double(stats.back) / n, stats.calls))
        }
        return lines.joined(separator: "\n")
    }

    private static func segment(_ layer: Int) -> Segment? {
        if let loaded = segments[layer] { return loaded }
        guard let directory else { return nil }
        let url = directory.appendingPathComponent("layer\(layer)-segA.mlmodelc")
        var loaded: Segment?
        if FileManager.default.fileExists(atPath: url.path) {
            let started = DispatchTime.now().uptimeNanoseconds
            loaded = Segment(url)
            notes.append(String(
                format: "ne segment A layer %d: %@ in %.2f s", layer, loaded == nil ? "NOT loaded" : "loaded",
                Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9))
        }
        segments[layer] = .some(loaded)
        return loaded
    }

    private static func run(_ layer: Int, _ h: MLXArray) -> MLXArray? {
        guard h.ndim == 3, h.dim(0) == 1, let segment = segment(layer),
            h.dim(1) == segment.tokens, h.dim(2) == segment.channels
        else { return nil }
        let (tokens, outChannels) = (segment.tokens, segment.outChannels)
        let start = DispatchTime.now().uptimeNanoseconds
        // [1, channels, tokens] float16, contiguous: the Core ML input points at MLX's buffer.
        let t = h.transposed(0, 2, 1).asType(.float16).contiguous()
        eval(t)
        let data = t.asData(access: .noCopy).data
        let packed = [segment.channels * tokens, tokens, tokens, 1].map { NSNumber(value: $0) }
        let shape = [1, segment.channels, 1, tokens].map { NSNumber(value: $0) }
        guard let base = data.withUnsafeBytes({ $0.baseAddress }),
            let array = try? MLMultiArray(
                dataPointer: UnsafeMutableRawPointer(mutating: base), shape: shape, dataType: .float16,
                strides: packed, deallocator: nil),
            let features = try? MLDictionaryFeatureProvider(dictionary: [segment.input: array])
        else { return nil }
        let mid = DispatchTime.now().uptimeNanoseconds
        guard (try? segment.model.prediction(from: features, options: segment.options)) != nil else {
            notes.append("ne segment A layer \(layer): prediction failed, MLX path taken")
            return nil
        }
        let predicted = DispatchTime.now().uptimeNanoseconds
        withExtendedLifetime(t) {}
        // A copy in the streams' type: the next call overwrites the backing memory.
        let y = MLXArray(rawPointer: segment.memory, [outChannels, tokens], dtype: .float16) {}
        let out = y.transposed(1, 0).asType(h.dtype).reshaped(1, tokens, outChannels)
        eval(out)
        let end = DispatchTime.now().uptimeNanoseconds
        stats.calls += 1
        stats.toCoreML += mid - start
        stats.predict += predicted - mid
        stats.back += end - predicted
        return out
    }
}
