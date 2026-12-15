// What one hand-over between compute units costs on this chip, against the time of a GPU layer.
// The Swift twin of scripts/relay-cost.py, so that an iPad can run it.
//
// A "pass" is one token through synthetic layers of Qwen4's expert sizes (8 routed + 1 shared
// expert, 2048 -> 512 -> 2048, 4-bit weights) on the GPU. It is timed whole, then with each kind
// of hand-over added: the GPU stopped and started again, one operation on the CPU stream, one
// Core ML call (models compiled by scripts/relay-cost.py, when their folder is given).
//
// Every MLX call here must come from the SAME thread.
import CoreML
import CoreVideo
import Foundation
import MLX

public enum RelayBench {
    private static let hidden = 2048
    private static let inner = 512
    private static let experts = 9

    private struct Matrix {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?

        init(_ out: Int, _ inp: Int) {
            let dense = (MLXRandom.normal([out, inp]) * Float(1 / Double(inp).squareRoot())).asType(.float16)
            let q = quantized(dense, groupSize: 64, bits: 4)
            (weight, scales, biases) = (q.wq, q.scales, q.biases)
            eval(weight, scales)
            if let biases { eval(biases) }
        }

        func callAsFunction(_ x: MLXArray, _ stream: StreamOrDevice) -> MLXArray {
            quantizedMatmul(x, weight, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 4, stream: stream)
        }
    }

    private struct Expert {
        let gate = Matrix(inner, hidden)
        let up = Matrix(inner, hidden)
        let down = Matrix(hidden, inner)

        func callAsFunction(_ x: MLXArray, _ stream: StreamOrDevice = .default) -> MLXArray {
            let g = gate(x, stream)
            return down(multiply(multiply(g, sigmoid(g, stream: stream), stream: stream), up(x, stream), stream: stream), stream)
        }
    }

    private struct Layer {
        let all = (0 ..< experts).map { _ in Expert() }

        func callAsFunction(_ x: MLXArray, sharedOn: StreamOrDevice = .default) -> MLXArray {
            // The constant must not widen the state: everything after it would run in float32.
            let y = (x * rsqrt(mean(square(x), axis: -1, keepDims: true) + 1e-6)).asType(.float16)
            var sum = all[0](y, sharedOn)
            for expert in all.dropFirst() { sum = sum + expert(y) }
            return (x + sum).asType(.float16)
        }
    }

    /// Median and 95th percentile of `step`, in milliseconds.
    private static func timed(_ reps: Int, _ step: () -> Void) -> (median: Double, p95: Double) {
        var times: [Double] = []
        for i in 0 ..< reps + 40 {
            let started = DispatchTime.now().uptimeNanoseconds
            step()
            if i >= 40 { times.append(Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6) }
        }
        times.sort()
        return (times[times.count / 2], times[Int(Double(times.count) * 0.95)])
    }

    /// The unit Core ML says it prefers for the operations of a compiled model.
    private static func placement(_ url: URL, _ configuration: MLModelConfiguration) -> String {
        guard #available(macOS 14.4, iOS 17.4, *) else { return "not known on this system" }
        let done = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var answer = "plan not read"
        Task.detached {
            defer { done.signal() }
            guard let plan = try? await MLComputePlan.load(contentsOf: url, configuration: configuration),
                case .program(let program) = plan.modelStructure, let main = program.functions["main"]
            else { return }
            var counts: [String: Int] = [:]
            for operation in main.block.operations {
                guard let usage = plan.deviceUsage(for: operation) else { continue }
                let name: String
                switch usage.preferred {
                case .cpu: name = "CPU"
                case .gpu: name = "GPU"
                case .neuralEngine: name = "NeuralEngine"
                @unknown default: name = "other"
                }
                counts[name, default: 0] += 1
            }
            answer = counts.keys.sorted().joined(separator: "+")
        }
        done.wait()
        return answer
    }

    /// `coreML`: the folder holding `experts<k>-tokens<t>.mlmodelc`, or nil to skip Core ML.
    public static func run(layers count: Int = 20, reps: Int = 300, coreML: URL? = nil, report: (String) -> Void) {
        let layers = (0 ..< count).map { _ in Layer() }
        let x = MLXRandom.normal([1, 1, hidden]).asType(.float16)
        eval(x)
        let half = count / 2
        let one = MLXArray(Float(1)).asType(.float16)
        report(String(
            format: "relay: %d layers of %d experts, 4-bit, %.2f GB of weights on the GPU, thermal %d", count, experts,
            Double(Memory.activeMemory) / 1e9, ProcessInfo.processInfo.thermalState.rawValue))

        func pass(splitEvery: Int = 0, cpuHops: Set<Int> = [], cpuShared: Set<Int> = []) {
            var h = x
            for (i, layer) in layers.enumerated() {
                h = layer(h, sharedOn: cpuShared.contains(i) ? .cpu : .default)
                if cpuHops.contains(i) { h = multiply(h, one, stream: .cpu) }
                if splitEvery > 0, (i + 1) % splitEvery == 0, i + 1 < count { eval(h) }
            }
            eval(h)
        }

        let whole = timed(reps) { pass() }
        report(String(format: "relay: pass whole %.3f ms (p95 %.3f), %.3f ms per layer", whole.median, whole.p95, whole.median / Double(count)))
        // The same pass, with the time to describe it (no computation yet) taken apart from the time to run it.
        var describing: [Double] = []
        var running: [Double] = []
        for i in 0 ..< reps + 40 {
            let started = DispatchTime.now().uptimeNanoseconds
            var h = x
            for layer in layers { h = layer(h) }
            let described = DispatchTime.now().uptimeNanoseconds
            eval(h)
            if i >= 40 {
                describing.append(Double(described - started) / 1e6)
                running.append(Double(DispatchTime.now().uptimeNanoseconds - described) / 1e6)
            }
        }
        describing.sort()
        running.sort()
        report(String(
            format: "relay: of which describing the pass %.3f ms, running it %.3f ms (medians)", describing[describing.count / 2],
            running[running.count / 2]))
        func line(_ label: String, _ t: (median: Double, p95: Double), _ handOvers: Int) {
            report(String(
                format: "relay: %@ %.3f ms (p95 %.3f) -> %+.3f ms per hand-over", label, t.median, t.p95,
                (t.median - whole.median) / Double(handOvers)))
        }
        for every in [half, 5, 1] {
            line("GPU stopped and started, eval every \(every) layers:", timed(reps) { pass(splitEvery: every) }, (count - 1) / every)
        }
        for hops in [Set([half - 1]), Set(0 ..< count - 1)] {
            line("\(hops.count) trivial hop(s) to the CPU stream:", timed(reps) { pass(cpuHops: hops) }, hops.count)
        }
        let expert = layers[0].all[0]
        let onGPU = timed(reps) { eval(expert(x)) }
        let onCPU = timed(reps) { eval(expert(x, .cpu)) }
        report(String(format: "relay: one expert alone %.3f ms on the GPU, %.3f ms on the CPU stream (same weights)", onGPU.median, onCPU.median))
        for shared in [Set([half]), Set(0 ..< count)] {
            line("shared expert on the CPU stream in \(shared.count) layer(s):", timed(reps) { pass(cpuShared: shared) }, shared.count)
        }

        guard let coreML else { return report("relay: done (no Core ML folder)") }
        let split = timed(reps) { pass(splitEvery: half) }
        var engine: [Int: Double] = [:]
        for (k, tokens) in [(1, 1), (4, 1), (16, 1), (1, 64), (1, 512)] {
            let url = coreML.appendingPathComponent("experts\(k)-tokens\(tokens).mlmodelc")
            guard FileManager.default.fileExists(atPath: url.path) else {
                report("relay: \(url.lastPathComponent) is missing")
                continue
            }
            var text = "relay: Core ML \(k) expert(s) x \(tokens) token(s):"
            for (label, units) in [("Neural Engine", MLComputeUnits.cpuAndNeuralEngine), ("CPU", .cpuOnly)] {
                let configuration = MLModelConfiguration()
                configuration.computeUnits = units
                let started = Date()
                guard let model = try? MLModel(contentsOf: url, configuration: configuration),
                    let input = try? MLMultiArray(shape: [1, NSNumber(value: hidden), 1, NSNumber(value: tokens)], dataType: .float16)
                else {
                    text += " asked \(label): not loaded;"
                    continue
                }
                let values = input.dataPointer.bindMemory(to: Float16.self, capacity: hidden * tokens)
                for i in 0 ..< hidden * tokens { values[i] = Float16(Float(i % 97) * 0.01 - 0.5) }
                guard let features = try? MLDictionaryFeatureProvider(dictionary: ["x": input]) else { continue }
                _ = try? model.prediction(from: features)
                let loaded = Date().timeIntervalSince(started)
                let call = timed(reps) { _ = try? model.prediction(from: features) }
                let place = placement(url, configuration)
                text += String(format: " asked %@: %.3f ms (p95 %.3f, first call %.2f s, runs on %@);", label, call.median, call.p95, loaded, place)
                guard units == .cpuAndNeuralEngine, tokens == 1 else { continue }
                if place == "NeuralEngine" { engine[k] = call.median }
                // The same call between two halves of the GPU pass: GPU -> Core ML -> GPU.
                let relay = timed(reps) {
                    var h = x
                    for layer in layers[..<half] { h = layer(h) }
                    let state = h.asType(.float32).asArray(Float.self)
                    for i in 0 ..< hidden { values[i] = Float16(state[i]) }
                    var back = [Float](repeating: 0, count: hidden)
                    if let output = try? model.prediction(from: features).featureValue(for: "y")?.multiArrayValue {
                        // The output's layout is not assumed: the conversion follows its strides.
                        back = MLShapedArray<Float>(converting: output).scalars
                    }
                    h = h + MLXArray(back).reshaped(1, 1, hidden).asType(.float16) * 0
                    for layer in layers[half...] { h = layer(h) }
                    eval(h)
                }
                text += String(
                    format: " between two halves of the pass: %.3f ms -> %+.3f over the whole pass, %+.3f over the pass split once;",
                    relay.median, relay.median - whole.median, relay.median - split.median)
            }
            report(text)
        }
        if let four = engine[4], let sixteen = engine[16] {
            let each = (sixteen - four) / 12
            report(String(format: "relay: on the Neural Engine, one token: %.3f ms per expert, %.3f ms for the call itself", each, four - 4 * each))
        }
        report("relay: done, thermal \(ProcessInfo.processInfo.thermalState.rawValue)")
    }

    // MARK: - Core ML blocks at chunk scale

    /// Physical footprint of this process in MB: what the system charges it for.
    public static func footprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Double(info.phys_footprint) / 1e6 : 0
    }

    /// GFLOP of one call of a block of `experts` experts (2048 -> 512 -> 2048) over `tokens` positions.
    public static func expertGFLOP(experts: Int, tokens: Int) -> Double {
        2.0 * 3 * Double(hidden * inner * experts * tokens) / 1e9
    }

    /// GFLOP of one call of `url`, from the `models.json` beside it (`flops_per_call` under the
    /// model's file name), or nil.
    public static func listedGFLOP(_ url: URL) -> Double? {
        let list = url.deletingLastPathComponent().appendingPathComponent("models.json")
        guard let data = try? Data(contentsOf: list),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let entry = root[url.lastPathComponent] as? [String: Any],
            let flops = entry["flops_per_call"] as? NSNumber
        else { return nil }
        return flops.doubleValue / 1e9
    }

    private struct Loaded {
        let model: MLModel
        let input: String
        let shape: [Int]
        /// The float16 input, filled, and the features holding it.
        let array: MLMultiArray
        let features: MLDictionaryFeatureProvider
        let output: String
    }

    /// Loads `url` for the Neural Engine and calls it once. Reports the footprint before and after,
    /// the time of load + first call and the unit Core ML prefers for its operations.
    private static func load(_ url: URL, label: String, report: (String) -> Void) -> Loaded? {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        let before = footprintMB()
        let started = DispatchTime.now().uptimeNanoseconds
        guard let model = try? MLModel(contentsOf: url, configuration: configuration) else {
            report("\(label): \(url.lastPathComponent) not loaded")
            return nil
        }
        guard let entry = model.modelDescription.inputDescriptionsByName.first,
            let constraint = entry.value.multiArrayConstraint, constraint.dataType == .float16,
            let array = try? MLMultiArray(shape: constraint.shape, dataType: .float16),
            let features = try? MLDictionaryFeatureProvider(dictionary: [entry.key: array]),
            let output = model.modelDescription.outputDescriptionsByName.keys.first
        else {
            report("\(label): \(url.lastPathComponent) has no float16 multi-array input")
            return nil
        }
        let count = array.count
        array.withUnsafeMutableBytes { bytes, _ in
            let values = bytes.bindMemory(to: Float16.self)
            for i in 0 ..< count { values[i] = Float16(Float(i % 97) * 0.01 - 0.5) }
        }
        guard (try? model.prediction(from: features)) != nil else {
            report("\(label): \(url.lastPathComponent) failed its first call")
            return nil
        }
        let seconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
        let after = footprintMB()
        let shape = constraint.shape.map(\.intValue)
        report(String(
            format: "%@: %@, input %@ %@, load + first call %.2f s, footprint %.0f -> %.0f MB (%+.0f MB), runs on %@",
            label, url.lastPathComponent, entry.key, "\(shape)", seconds, before, after, after - before,
            placement(url, configuration)))
        return Loaded(model: model, input: entry.key, shape: shape, array: array, features: features, output: output)
    }

    /// Heat with the flops of an expert block (see `expertGFLOP`).
    public static func heat(model url: URL, experts: Int, tokens: Int, seconds: Double, report: @escaping (String) -> Void) {
        heat(model: url, gflopsPerCall: expertGFLOP(experts: experts, tokens: tokens), seconds: seconds, report: report)
    }

    /// Heat: a Core ML block (any float16 input, read from the model) run without pause on the
    /// Neural Engine for `seconds`, alone, then together with the GPU yardstick. Windows of ten
    /// seconds, in GFLOPS, with the thermal state. `gflopsPerCall`: nil to read `models.json`.
    /// `withGPU: false` stops after the first part: for a block held while something else (a
    /// pipeline stage) already loads the GPU.
    /// `pause`: seconds slept after each call, for a block used now and then (a transcription
    /// following speech) rather than without rest.
    public static func heat(
        model url: URL, gflopsPerCall: Double?, seconds: Double, withGPU: Bool = true, pause: Double = 0,
        report: @escaping (String) -> Void
    ) {
        guard let perCall = gflopsPerCall ?? listedGFLOP(url) else {
            return report("heat: flops per call of \(url.lastPathComponent) unknown: give them, or put models.json beside it")
        }
        guard let loaded = load(url, label: "heat", report: report) else { return }
        let (model, features) = (loaded.model, loaded.features)
        report(String(format: "heat: %.2f GFLOP per call, thermal %d", perCall, ProcessInfo.processInfo.thermalState.rawValue))

        /// Calls for `window` seconds; returns GFLOPS.
        func engine(_ window: Double) -> Double {
            let started = Date()
            var calls = 0
            while Date().timeIntervalSince(started) < window {
                _ = try? model.prediction(from: features)
                calls += 1
                if pause > 0 { Thread.sleep(forTimeInterval: pause) }
            }
            return perCall * Double(calls) / Date().timeIntervalSince(started)
        }
        var started = Date()
        while Date().timeIntervalSince(started) < seconds {
            let value = engine(10)
            report(String(
                format: "heat: Neural Engine alone t=%3.0f s %.0f GFLOPS thermal %d", Date().timeIntervalSince(started), value,
                ProcessInfo.processInfo.thermalState.rawValue))
        }
        guard withGPU else { return report("heat: done, footprint \(Int(footprintMB())) MB") }
        // Both at once: the Neural Engine on its own thread, the GPU yardstick on this one.
        started = Date()
        while Date().timeIntervalSince(started) < seconds {
            let done = DispatchSemaphore(value: 0)
            nonisolated(unsafe) var side = 0.0
            let thread = Thread {
                side = engine(10)
                done.signal()
            }
            thread.start()
            let gpu = Bench.gpu(dtype: .float16, n: 4096, seconds: 10)
            done.wait()
            report(String(
                format: "heat: both t=%3.0f s Neural Engine %.0f GFLOPS, GPU float16 %.0f GFLOPS thermal %d",
                Date().timeIntervalSince(started), side, gpu, ProcessInfo.processInfo.thermalState.rawValue))
        }
        report("heat: done, footprint \(Int(footprintMB())) MB")
    }

    /// One chunk handed GPU -> Core ML -> GPU, as a layer would during prompt reading. A round:
    /// (1) a GPU segment making the model's input, held as [1, tokens, channels] bfloat16; (2) its
    /// copy into the Core ML input [1, channels, 1, tokens] float16; (3) the prediction; (4) the
    /// output back into an MLXArray; (5) a GPU segment reading all of it. Each part is timed, and
    /// the whole set against the two GPU segments alone and the prediction alone.
    ///
    /// Modes: "copy" (one CPU copy each way), "copy, GPU busy" (tiny products on the GPU while the
    /// Neural Engine works, as a stage's thread does between tokens), "shared" (the input points
    /// at MLX's buffer, the output is written into page-aligned memory that MLX reads in place),
    /// "surface" (the same with the output in an IOSurface-backed pixel buffer).
    public static func chunk(model url: URL, rounds: Int = 200, report: (String) -> Void) {
        guard let loaded = load(url, label: "chunk", report: report) else { return }
        let model = loaded.model
        let name = loaded.output
        guard loaded.shape.count == 4, loaded.shape[0] == 1, loaded.shape[2] == 1 else {
            return report("chunk: the input must be [1, channels, 1, tokens], is \(loaded.shape)")
        }
        let (channels, tokens) = (loaded.shape[1], loaded.shape[3])
        guard let probe = try? model.prediction(from: loaded.features).featureValue(for: name)?.multiArrayValue,
            probe.shape.count == 4, probe.shape[0] == 1, probe.shape[2] == 1, probe.shape[3].intValue == tokens,
            probe.dataType == .float16, loaded.array.strides[3].intValue == 1, probe.strides[3].intValue == 1
        else { return report("chunk: the output must be float16 [1, channels, 1, \(tokens)]") }
        let outChannels = probe.shape[1].intValue
        let row = tokens * 2
        let gflop = listedGFLOP(url)
        report(String(
            format: "chunk: %d -> %d channels x %d tokens, %.1f MB in, %.1f MB out (float16), output strides %@, thermal %d",
            channels, outChannels, tokens, Double(channels * row) / 1e6, Double(outChannels * row) / 1e6,
            "\(probe.strides.map(\.intValue))", ProcessInfo.processInfo.thermalState.rawValue))

        // The GPU side: a persistent input, the first segment a multiply-add on it, the second a
        // product of the first 2048 channels with a 2048 x 2048 weight plus a sum over all of them.
        let source = MLXRandom.normal([1, tokens, channels]).asType(.bfloat16)
        let scale = (MLXRandom.normal([channels]) * 0.1 + 1).asType(.bfloat16)
        let shift = (MLXRandom.normal([channels]) * 0.1).asType(.bfloat16)
        let k = min(outChannels, hidden)
        let weight = (MLXRandom.normal([k, hidden]) * Float(1 / Double(k).squareRoot())).asType(.bfloat16)
        // Stands for the Neural Engine's output when the GPU runs both segments back to back.
        let standIn = MLXRandom.normal([outChannels, tokens]).asType(.float16)
        let busy = MLXArray.ones([64, 64], dtype: .float16)
        eval(source, scale, shift, weight, standIn, busy)

        func first() -> MLXArray {
            let h = source * scale + shift
            eval(h)
            return h
        }
        /// `y`: the output as Core ML lays it out, [channels, tokens] float16.
        func second(_ y: MLXArray) {
            let x = y.reshaped(1, outChannels, tokens).transposed(0, 2, 1).asType(.bfloat16)
            eval(matmul(x[.ellipsis, 0 ..< k], weight) + x.sum(axis: -1, keepDims: true))
        }
        /// The first segment's result as Core ML wants it: [1, channels, tokens] float16, contiguous.
        func toHalf(_ h: MLXArray) -> MLXArray {
            let t = h.transposed(0, 2, 1).asType(.float16).contiguous()
            eval(t)
            return t
        }
        func predict(_ features: MLFeatureProvider, _ options: MLPredictionOptions, warm: Bool) -> MLMultiArray? {
            guard warm else { return try? model.prediction(from: features, options: options).featureValue(for: name)?.multiArrayValue }
            // The call on another thread; this one keeps the GPU busy until it returns.
            let done = DispatchSemaphore(value: 0)
            nonisolated(unsafe) var result: MLMultiArray?
            DispatchQueue.global(qos: .userInitiated).async {
                result = try? model.prediction(from: features, options: options).featureValue(for: name)?.multiArrayValue
                done.signal()
            }
            while done.wait(timeout: .now()) == .timedOut { eval(matmul(busy, busy)) }
            return result
        }

        var mark = DispatchTime.now().uptimeNanoseconds
        func lap() -> Double {
            let now = DispatchTime.now().uptimeNanoseconds
            defer { mark = now }
            return Double(now - mark) / 1e6
        }
        /// 10 rounds unmeasured, then `rounds`; each returns its parts in ms. Sorted, part by part.
        func measure(_ round: () -> [Double]?) -> [[Double]]? {
            var all: [[Double]] = []
            for i in 0 ..< rounds + 10 {
                guard let parts = round() else { return nil }
                if i >= 10 { all.append(parts) }
            }
            return (0 ..< all[0].count).map { j in all.map { $0[j] }.sorted() }
        }
        func median(_ s: [Double]) -> Double { s[s.count / 2] }
        func text(_ s: [Double]) -> String { String(format: "%.2f (p95 %.2f)", median(s), s[Int(Double(s.count) * 0.95)]) }

        guard let gpu = measure({
            _ = lap()
            _ = first()
            let a = lap()
            second(standIn)
            let b = lap()
            return [a, b, a + b]
        }) else { return }
        report("chunk: GPU only, ms: first segment \(text(gpu[0])), second \(text(gpu[1])), both \(text(gpu[2]))")
        let none = MLPredictionOptions()
        guard let alone = measure({
            _ = lap()
            guard predict(loaded.features, none, warm: false) != nil else { return nil }
            return [lap()]
        }) else { return report("chunk: prediction failed") }
        report(
            "chunk: Neural Engine alone, ms: \(text(alone[0]))"
                + (gflop.map { String(format: ", %.0f GFLOPS", $0 / median(alone[0]) * 1e3) } ?? ""))

        // Copy mode: the Core ML input is written from MLX's bytes, the output read into a new MLXArray.
        let inRow = loaded.array.strides[1].intValue
        func write(_ t: MLXArray) {
            let data = t.asData(access: .noCopyIfContiguous).data
            data.withUnsafeBytes { (from: UnsafeRawBufferPointer) in
                loaded.array.withUnsafeMutableBytes { to, _ in
                    if inRow == tokens { return to.baseAddress!.copyMemory(from: from.baseAddress!, byteCount: channels * row) }
                    for c in 0 ..< channels {
                        (to.baseAddress! + c * inRow * 2).copyMemory(from: from.baseAddress! + c * row, byteCount: row)
                    }
                }
            }
        }
        func read(_ array: MLMultiArray) -> MLXArray {
            let outRow = array.strides[1].intValue
            return array.withUnsafeBytes { from in
                if outRow == tokens {
                    let data = Data(
                        bytesNoCopy: UnsafeMutableRawPointer(mutating: from.baseAddress!), count: outChannels * row, deallocator: .none)
                    return MLXArray(data, [outChannels, tokens], dtype: .float16)
                }
                var packed = Data(count: outChannels * row)
                packed.withUnsafeMutableBytes { to in
                    for c in 0 ..< outChannels {
                        (to.baseAddress! + c * row).copyMemory(from: from.baseAddress! + c * outRow * 2, byteCount: row)
                    }
                }
                return MLXArray(packed, [outChannels, tokens], dtype: .float16)
            }
        }

        // Shared mode: page-aligned memory for the output, given to Core ML as its backing and
        // wrapped by MLX without a copy.
        let outBytes = outChannels * row
        let page = 16384
        let memory = UnsafeMutableRawPointer.allocate(byteCount: (outBytes + page - 1) / page * page, alignment: page)
        defer { memory.deallocate() }
        let packedOut: [NSNumber] = [outChannels * tokens, tokens, tokens, 1].map { NSNumber(value: $0) }
        let packedIn: [NSNumber] = [channels * tokens, tokens, tokens, 1].map { NSNumber(value: $0) }
        let backing = try? MLMultiArray(
            dataPointer: memory, shape: probe.shape, dataType: .float16, strides: packedOut, deallocator: nil)
        let shared = MLPredictionOptions()
        if let backing { shared.outputBackings = [name: backing] }

        // Surface mode: the output in a pixel buffer of one float16 channel, tokens wide.
        var pixels: CVPixelBuffer?
        let attributes: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](), kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        CVPixelBufferCreate(nil, tokens, outChannels, kCVPixelFormatType_OneComponent16Half, attributes as CFDictionary, &pixels)
        let surface = MLPredictionOptions()
        var surfaceNote = "no pixel buffer"
        if let pixels {
            let perRow = CVPixelBufferGetBytesPerRow(pixels)
            if perRow == row {
                surface.outputBackings = [name: MLMultiArray(pixelBuffer: pixels, shape: probe.shape)]
                surfaceNote = ""
            } else {
                surfaceNote = "pixel rows of \(perRow) bytes, not \(row)"
            }
        }

        enum Mode: String { case copy, warm = "copy, GPU busy", shared, surface }
        /// One round; `inspect` sees the output as MLX holds it, before the second segment.
        func round(_ mode: Mode, _ inspect: ((MLXArray) -> Void)? = nil) -> [Double]? {
            _ = lap()
            let h = first()
            let t1 = lap()
            let t = toHalf(h)
            let features: MLFeatureProvider
            if mode == .shared || mode == .surface {
                // The input points at MLX's own buffer: no CPU copy.
                let data = t.asData(access: .noCopy).data
                guard let base = data.withUnsafeBytes({ $0.baseAddress }),
                    let array = try? MLMultiArray(
                        dataPointer: UnsafeMutableRawPointer(mutating: base), shape: loaded.shape.map { NSNumber(value: $0) },
                        dataType: .float16, strides: packedIn, deallocator: nil),
                    let provider = try? MLDictionaryFeatureProvider(dictionary: [loaded.input: array])
                else { return nil }
                features = provider
            } else {
                write(t)
                features = loaded.features
            }
            let t2 = lap()
            guard let out = predict(features, mode == .shared ? shared : mode == .surface ? surface : none, warm: mode == .warm)
            else { return nil }
            let t3 = lap()
            let y: MLXArray
            switch mode {
            case .copy, .warm:
                y = read(out)
            case .shared:
                y = MLXArray(rawPointer: memory, [outChannels, tokens], dtype: .float16) {}
            case .surface:
                CVPixelBufferLockBaseAddress(pixels!, .readOnly)
                y = MLXArray(rawPointer: CVPixelBufferGetBaseAddress(pixels!)!, [outChannels, tokens], dtype: .float16) {}
            }
            eval(y)
            let t4 = lap()
            inspect?(y)
            _ = lap()
            second(y)
            if mode == .surface { CVPixelBufferUnlockBaseAddress(pixels!, .readOnly) }
            let t5 = lap()
            withExtendedLifetime(t) {}
            return [t1, t2, t3, t4, t5, t1 + t2 + t3 + t4 + t5]
        }

        // The reference output, by the copy path, to check the other modes against.
        var captured: MLXArray?
        guard round(.copy, { captured = $0.asType(.float32); eval(captured!) }) != nil, let reference = captured else {
            return report("chunk: copy round failed")
        }
        let gpuBoth = median(gpu[2])
        for mode in [Mode.copy, .warm, .shared, .surface] {
            if mode == .shared, backing == nil { report("chunk[shared]: no backing array, skipped"); continue }
            if mode == .surface, !surfaceNote.isEmpty { report("chunk[surface]: \(surfaceNote), skipped"); continue }
            var difference: Float = .nan
            guard round(mode, { difference = abs($0.asType(.float32) - reference).max().item(Float.self) }) != nil,
                let parts = measure({ round(mode) })
            else {
                report("chunk[\(mode.rawValue)]: a round failed")
                continue
            }
            let crossing = median(parts[5]) - median(alone[0]) - gpuBoth
            report(
                "chunk[\(mode.rawValue)] ms: GPU \(text(parts[0])) | to Core ML \(text(parts[1])) | Neural Engine \(text(parts[2]))"
                    + " | back to MLX \(text(parts[3])) | GPU \(text(parts[4])) | total \(text(parts[5]))"
                    + String(format: " -> crossing %.2f ms (total - NE alone - GPU only), output max diff vs copy %g", crossing, difference))
        }

        // Spacing: does the Neural Engine slow down after idle time, or after heavy GPU work?
        // Shared-mode rounds, each preceded by a filler; only the prediction time is kept.
        if backing == nil { report("chunk[spacing]: no backing array, skipped") } else {
            spacing(url: url, loaded: loaded, rounds: rounds, report: report, text: text) { round(.shared) }
        }
        report(String(format: "chunk: done, footprint %.0f MB, thermal %d", footprintMB(), ProcessInfo.processInfo.thermalState.rawValue))
    }

    /// A flag and a counter shared with a background thread.
    private final class Keeper: @unchecked Sendable {
        private let lock = NSLock()
        private var stopped = false
        private var count = 0
        var stop: Bool { lock.withLock { stopped } }
        var calls: Int { lock.withLock { count } }
        func halt() { lock.withLock { stopped = true } }
        func called() { lock.withLock { count += 1 } }
    }

    /// The spacing series of `chunk`. `round` runs one shared-mode round and returns its parts
    /// (index 2: the prediction). Case counts scale with `rounds` (100 and 40 at the default 200).
    private static func spacing(
        url: URL, loaded: Loaded, rounds: Int, report: (String) -> Void, text: ([Double]) -> String, round: () -> [Double]?
    ) {
        let many = max(10, rounds / 2)
        let few = max(10, rounds / 5)
        // Heavy GPU load: chained products of a persistent 2048 x 2048 float16 array.
        let n = 2048
        let heavy = (MLXRandom.normal([n, n]) * Float(1 / Double(n).squareRoot())).asType(.float16)
        eval(heavy)
        var products = 0
        func gpuWork(_ ms: Double) {
            let start = DispatchTime.now().uptimeNanoseconds
            let end = start + UInt64(ms * 1e6)
            var last: UInt64 = 0
            repeat {
                let before = DispatchTime.now().uptimeNanoseconds
                let a = matmul(heavy, heavy)
                eval(matmul(a, heavy))
                products += 2
                let now = DispatchTime.now().uptimeNanoseconds
                last = now - before
                // Stop when one more eval would overshoot by more than half of it.
                if now + last / 2 >= end { break }
            } while true
        }
        func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

        /// `count` measured groups (after 3 unmeasured) of `calls` rounds back to back, `filler` before each group.
        func run(_ label: String, _ count: Int, calls: Int = 1, gpu: Bool = false, _ filler: () -> Void) {
            var fill: [Double] = []
            var engine = [[Double]](repeating: [], count: calls)
            let products0 = products
            var fillAll = 0.0
            for i in 0 ..< count + 3 {
                let started = now()
                filler()
                let f = Double(now() - started) / 1e6
                fillAll += f
                for c in 0 ..< calls {
                    guard let parts = round() else { return report("chunk[spacing] \(label): a round failed") }
                    if i >= 3 { engine[c].append(parts[2]) }
                }
                if i >= 3 { fill.append(f) }
            }
            fill.sort()
            var line = "chunk[spacing] \(label), ms: Neural Engine "
            if calls == 1 {
                line += text(engine[0].sorted())
            } else {
                line += engine.enumerated().map { "call \($0.offset + 1) \(text($0.element.sorted()))" }.joined(separator: ", ")
            }
            line += " | filler \(text(fill))"
            if gpu, fillAll > 0 {
                let flop = Double(products - products0) * 2 * Double(n * n * n)
                line += String(format: " (%.1f TFLOPS)", flop / (fillAll / 1e3) / 1e12)
            }
            report(line + ", n=\(count)")
        }

        report("chunk[spacing]: shared mode, filler before each round; \(many) rounds, \(few) for the 100 and 350 ms cases")
        for ms in [5.0, 20, 100, 350] {
            run(String(format: "idle %.0f ms", ms), ms >= 100 ? few : many) { Thread.sleep(forTimeInterval: ms / 1e3) }
        }
        for ms in [20.0, 100] {
            run(String(format: "GPU work %.0f ms", ms), ms >= 100 ? few : many, gpu: true) { gpuWork(ms) }
        }
        run("GPU work 20 ms then idle 5 ms", many, gpu: true) {
            gpuWork(20)
            Thread.sleep(forTimeInterval: 0.005)
        }
        run("three calls then GPU work 350 ms", few, calls: 3, gpu: true) { gpuWork(350) }

        // A second MLModel instance, called in a loop on its own thread (its own instance, so
        // that no question of concurrent calls on one instance arises).
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        guard let other = try? MLModel(contentsOf: url, configuration: configuration) else {
            return report("chunk[spacing] NE kept warm: second instance not loaded")
        }
        let features = loaded.features  // Only the background thread uses these from here on.
        let keeper = Keeper()
        let finished = DispatchSemaphore(value: 0)
        let thread = Thread {
            while !keeper.stop {
                _ = try? other.prediction(from: features)
                keeper.called()
                Thread.sleep(forTimeInterval: 0.001)
            }
            finished.signal()
        }
        thread.start()
        Thread.sleep(forTimeInterval: 0.2)
        let calls0 = keeper.calls
        let started = now()
        run("NE kept warm (2nd instance, 1 ms sleep) + GPU work 20 ms", many, gpu: true) { gpuWork(20) }
        let seconds = Double(now() - started) / 1e9
        keeper.halt()
        finished.wait()
        report(String(
            format: "chunk[spacing]: background thread made %d calls (%.0f per s) during the warm case",
            keeper.calls - calls0, Double(keeper.calls - calls0) / seconds))
    }
}
