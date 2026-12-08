import Foundation
import PommierEngine
import PommierMesh

/// Checks the first stage's image path on this device, without any other device:
/// the vision tower's output, a mixed prompt read in one pass and in chunks, and the logits after
/// the stage against the library's own multimodal prompt path on the same weights.
public enum VisionCheck {
    public struct Image: Sendable {
        public var reading: ImageReading
        public var featureRows: Int
        public var featureWidth: Int
        public var nonFiniteFeatures: Int
    }

    public struct Result: Sendable {
        public var loadSeconds: Double
        public var residentWeightBytes: Int
        public var visionTowerBytes: Int
        public var activeBytesAfterLoad: Int
        public var images: [Image]
        public var encoding: ImageEncoding
        public var promptTokens: Int
        public var imageTokens: Int
        public var stateWidth: Int
        public var chunkSize: Int
        /// One pass versus chunks, on the state the next stage receives.
        public var identicalValues: Int
        public var totalValues: Int
        public var maxAbsoluteDifference: Float
        public var nonFiniteValues: Int
        public var largestMagnitude: Float
        /// Logits after the last row, one pass: this stage's path versus `Qwen4MoE.prepare`.
        public var referenceMaxAbsoluteDifference: Float
        public var referenceLargestMagnitude: Float
        public var referenceTop5: [Int]
        public var stageTop5: [Int]
        /// The same, when the stage is given text positions instead of the image's: shows that
        /// the comparison sees the positions.
        public var textPositionsMaxAbsoluteDifference: Float
        /// The library's path run twice: the noise floor of the comparison.
        public var referenceRepeatMaxAbsoluteDifference: Float
        /// Both paths reading the prompt in the same chunks of `chunkSize`.
        public var chunkedReferenceMaxAbsoluteDifference: Float
        /// This stage's logits, chunks of `chunkSize` versus one pass.
        public var chunkedVersusOnePassMaxAbsoluteDifference: Float
        public var peakBytes: Int
    }

    public static func run(
        model: ModelFiles, layers: Range<Int>, tokenizer: TextTokenizer, message: String, images: [Data],
        chunkSize: Int
    ) async throws -> Result {
        let executor = makeEngineExecutor(name: "pommier.check.vision")
        defer { executor.shutdown() }
        return try await executor.run {
            let loadStarted = Date()
            let stage = try Stage(directory: model.directory, first: layers.lowerBound, last: layers.upperBound)
            let loadSeconds = Date().timeIntervalSince(loadStarted)
            guard let tokens = stage.visionTokens else {
                throw RuntimeError.unsupported(
                    "\(model.directory.path) has no vision tower (vision_config, vision tensors and preprocessor_config.json)")
            }
            let activeAfterLoad = Stage.activeMemoryBytes
            let (encoded, encoding) = try ImageEncoding.measure { try stage.encodeImages(images) }
            let checked = zip(encoded, encoding.images).map { image, reading -> Image in
                let values = image.featureValues()
                return Image(
                    reading: reading, featureRows: values.count / max(1, image.featureWidth),
                    featureWidth: image.featureWidth, nonFiniteFeatures: values.count { !$0.isFinite })
            }
            Stage.resetPeakMemory()
            let rendered = tokenizer.encode(ChatPrompt.qwen4SingleUser(message, images: images.count))
            let prompt = try ImagePlaceholders.expand(
                rendered, counts: encoded.map(\.tokenCount), image: tokens.imageToken, start: tokens.visionStart,
                end: tokens.visionEnd)
            let positions = try stage.positions(prompt: prompt, images: encoded)

            // One pass, then chunks, from a fresh conversation each.
            try stage.reset()
            stage.queueImages(encoded)
            let single = try stage.forward(ids: prompt, streams: nil, positions: positions)
            try stage.reset()
            stage.queueImages(encoded)
            var chunked = Data()
            for range in Chunking.ranges(count: prompt.count, size: chunkSize) {
                chunked.append(try stage.forward(
                    ids: Array(prompt[range]), streams: nil,
                    positions: Array(positions[(3 * range.lowerBound)..<(3 * range.upperBound)])))
            }
            try stage.reset()
            guard let dtype = StateDType(rawValue: Stage.code(of: stage.streamDType)) else {
                throw RuntimeError.unsupported("state number type")
            }
            let width = stage.streamWidth
            guard single.count == chunked.count, single.count == prompt.count * width * dtype.byteSize else {
                throw RuntimeError.invalidModel("one pass gave \(single.count) bytes, chunks gave \(chunked.count)")
            }
            let a = ChunkCheck.values(single, dtype)
            let b = ChunkCheck.values(chunked, dtype)
            var identical = 0, nonFinite = 0
            var maxDiff: Float = 0, largest: Float = 0
            for index in a.indices {
                let x = a[index], y = b[index]
                if !x.isFinite || !y.isFinite { nonFinite += 1; continue }
                if x.bitPattern == y.bitPattern { identical += 1 }
                maxDiff = max(maxDiff, abs(x - y))
                largest = max(largest, abs(x))
            }

            // Logits after the last row: the library's path, this stage's, and this stage's
            // with text positions.
            // The library reads the prompt in chunks up to the last token, then the last token
            // alone (`reserving: 1`); this stage reads the same chunks, so that the arithmetic is
            // the same.
            func libraryChunks(_ step: Int) -> [Range<Int>] {
                Chunking.ranges(count: prompt.count - 1, size: step) + [(prompt.count - 1)..<prompt.count]
            }
            let whole = prompt.count
            let reference = try stage.referenceLastLogits(prompt: prompt, images: encoded, stepSize: whole)
            let mine = try stage.lastLogits(prompt: prompt, images: encoded, positions: positions, chunks: libraryChunks(whole))
            let referenceAgain = try stage.referenceLastLogits(prompt: prompt, images: encoded, stepSize: whole)
            let textPositions = try stage.lastLogits(prompt: prompt, images: encoded, positions: nil, chunks: libraryChunks(whole))
            let chunkedReference = try stage.referenceLastLogits(prompt: prompt, images: encoded, stepSize: chunkSize)
            let chunkedMine = try stage.lastLogits(
                prompt: prompt, images: encoded, positions: positions, chunks: libraryChunks(chunkSize))
            func maxDifference(_ x: [Float], _ y: [Float]) -> Float {
                zip(x, y).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            }
            func top5(_ x: [Float]) -> [Int] { Array(x.indices.sorted { x[$0] > x[$1] }.prefix(5)) }
            return Result(
                loadSeconds: loadSeconds, residentWeightBytes: stage.residentWeightBytes,
                visionTowerBytes: stage.visionTowerBytes, activeBytesAfterLoad: activeAfterLoad, images: checked, encoding: encoding,
                promptTokens: prompt.count, imageTokens: prompt.count { $0 == tokens.imageToken }, stateWidth: width,
                chunkSize: chunkSize, identicalValues: identical, totalValues: a.count, maxAbsoluteDifference: maxDiff,
                nonFiniteValues: nonFinite, largestMagnitude: largest,
                referenceMaxAbsoluteDifference: reference.count == mine.count ? maxDifference(reference, mine) : .infinity,
                referenceLargestMagnitude: reference.map(abs).max() ?? 0, referenceTop5: top5(reference),
                stageTop5: top5(mine), textPositionsMaxAbsoluteDifference: maxDifference(reference, textPositions),
                referenceRepeatMaxAbsoluteDifference: maxDifference(reference, referenceAgain),
                chunkedReferenceMaxAbsoluteDifference: maxDifference(chunkedReference, chunkedMine),
                chunkedVersusOnePassMaxAbsoluteDifference: maxDifference(chunkedMine, mine),
                peakBytes: Stage.peakMemoryBytes)
        }
    }
}
