import Foundation
import PommierEngine
import PommierMesh

/// Compares a first stage's state for one prompt read in a single pass and read in chunks.
/// The two should agree up to floating-point rounding.
public enum ChunkCheck {
    public struct Result: Sendable {
        public var tokens: Int
        public var width: Int
        public var dtype: StateDType
        public var chunkSize: Int
        public var singlePassSeconds: Double
        public var chunkedSeconds: Double
        public var identicalValues: Int
        public var totalValues: Int
        public var maxAbsoluteDifference: Float
        public var meanAbsoluteDifference: Double
        public var largestMagnitude: Float
        /// Largest difference on the last row (the only one the next token depends on directly).
        public var lastRowMaxAbsoluteDifference: Float
        public var nonFiniteValues: Int
        /// `[layer][expert]`: times each expert was chosen during the chunked reading (when asked).
        public var expertCounts: [[Int]]? = nil
        /// Sum of the absolute values of the chunked reading's state: the same for two runs that agree.
        public var checksum: Double = 0
    }

    public static func run(
        model: ModelFiles, layers: Range<Int>, prompt: [Int32], chunkSize: Int, countExperts: Bool = false
    ) async throws -> Result {
        let executor = makeEngineExecutor(name: "pommier.check.stage")
        defer { executor.shutdown() }
        return try await executor.run {
            let stage = try Stage(directory: model.directory, first: layers.lowerBound, last: layers.upperBound)
            var started = Date()
            // POMMIER_CHECK_REWIND: compare one row at a time with two-row passes whose second row is
            // taken back each time (what a refused draft does), instead of one pass with chunks.
            let rewinding = ProcessInfo.processInfo.environment["POMMIER_CHECK_REWIND"] != nil
            var single = Data()
            if rewinding {
                for id in prompt { single.append(try stage.forward(ids: [id], streams: nil)) }
            } else {
                single = try stage.forward(ids: prompt, streams: nil)
            }
            let singleSeconds = Date().timeIntervalSince(started)
            try stage.reset()
            if countExperts { ExpertUsage.start() }
            if ProcessInfo.processInfo.environment["POMMIER_PROFILE"] != nil { ExpertUsage.startChunkProfile() }
            started = Date()
            var chunked = Data()
            if rewinding {
                for index in prompt.indices {
                    if index + 1 < prompt.count {
                        let both = try stage.forward(ids: [prompt[index], prompt[index + 1]], streams: nil)
                        chunked.append(both.prefix(both.count / 2))
                        try stage.rewindLastRow()
                    } else {
                        chunked.append(try stage.forward(ids: [prompt[index]], streams: nil))
                    }
                }
            } else {
                // POMMIER_CHECK_PAUSE_MS: idle that long between chunks, as a stage does while the others
                // compute; the time reported is then the computing time alone.
                let pause = Double(ProcessInfo.processInfo.environment["POMMIER_CHECK_PAUSE_MS"] ?? "") ?? 0
                var computing = 0.0
                for range in Chunking.ranges(count: prompt.count, size: chunkSize) {
                    if pause > 0 {
                        // POMMIER_CHECK_PAUSE_KIND: sleep (default), spin (CPU busy) or gpu (GPU kept busy).
                        let deadline = Date().addingTimeInterval(pause / 1000)
                        switch ProcessInfo.processInfo.environment["POMMIER_CHECK_PAUSE_KIND"] ?? "sleep" {
                        case "spin": while Date() < deadline {}
                        case "gpu": Stage.keepWarm(until: deadline, size: Int(ProcessInfo.processInfo.environment["POMMIER_WARM_SIZE"] ?? "") ?? 256)
                        default: Thread.sleep(forTimeInterval: pause / 1000)
                        }
                    }
                    let before = Date()
                    chunked.append(try stage.forward(ids: Array(prompt[range]), streams: nil))
                    computing += Date().timeIntervalSince(before)
                }
                if pause > 0 { started = Date().addingTimeInterval(-computing) }
            }
            let chunkedSeconds = Date().timeIntervalSince(started)
            if !ExpertUsage.chunkProfileSummary.isEmpty { print("profile" + ExpertUsage.chunkProfileSummary) }
            if !NESegment.summary.isEmpty { print(NESegment.summary) }
            let expertCounts = countExperts ? ExpertUsage.stop(layers: layers.count) : nil
            guard let dtype = StateDType(rawValue: Stage.code(of: stage.streamDType)) else {
                throw RuntimeError.unsupported("state number type")
            }
            let width = stage.streamWidth
            guard single.count == chunked.count, single.count == prompt.count * width * dtype.byteSize else {
                throw RuntimeError.invalidModel("single pass gave \(single.count) bytes, chunks gave \(chunked.count)")
            }
            let a = values(single, dtype)
            let b = values(chunked, dtype)
            var identical = 0
            var maxDiff: Float = 0
            var sumDiff = 0.0
            var largest: Float = 0
            var lastRowMax: Float = 0
            var nonFinite = 0
            let lastRowStart = (prompt.count - 1) * width
            for index in 0..<a.count {
                let x = a[index], y = b[index]
                if !x.isFinite || !y.isFinite { nonFinite += 1; continue }
                if x.bitPattern == y.bitPattern { identical += 1 }
                let diff = abs(x - y)
                maxDiff = max(maxDiff, diff)
                sumDiff += Double(diff)
                largest = max(largest, abs(x))
                if index >= lastRowStart { lastRowMax = max(lastRowMax, diff) }
            }
            return Result(
                tokens: prompt.count, width: width, dtype: dtype, chunkSize: chunkSize,
                singlePassSeconds: singleSeconds, chunkedSeconds: chunkedSeconds, identicalValues: identical,
                totalValues: a.count, maxAbsoluteDifference: maxDiff,
                meanAbsoluteDifference: a.isEmpty ? 0 : sumDiff / Double(a.count), largestMagnitude: largest,
                lastRowMaxAbsoluteDifference: lastRowMax, nonFiniteValues: nonFinite, expertCounts: expertCounts,
                checksum: b.reduce(0.0) { $0 + Double(abs($1)) })
        }
    }

    static func values(_ data: Data, _ dtype: StateDType) -> [Float] {
        data.withUnsafeBytes { raw -> [Float] in
            switch dtype {
            case .float32:
                return Array(raw.bindMemory(to: Float.self))
            case .bfloat16:
                return raw.bindMemory(to: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }
            case .float16:
                return raw.bindMemory(to: UInt16.self).map { Float(Float16(bitPattern: $0)) }
            }
        }
    }
}
