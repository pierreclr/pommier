import Foundation
import PommierCore
import PommierEngine
import PommierMesh

/// One reading of the prompt through the whole pipeline.
public struct PromptReading: Sendable {
    public var seconds: Double
    public var chunks: Int
    /// Compute per stage, summed over the chunks, in pipeline order.
    public var computeMicroseconds: [(device: DeviceID, layers: Range<Int>, micros: UInt64)]
    public var networkMicroseconds: UInt64
    /// The most likely tokens after the prompt, best first (see `PipelineStep.candidates`).
    public var candidates: [TokenCandidate] = []
}

/// What `OriginSession.generate` measured.
public struct RunReport: Sendable {
    public struct DeviceTime: Sendable {
        public var device: DeviceID
        public var layers: Range<Int>
        public var millisecondsPerToken: Double
    }

    /// Tokens of the prompt read, image placeholders expanded.
    public var promptTokens: Int
    /// The images of the prompt, in order.
    public var images: ImageEncoding?
    /// One entry per reading pass (the first is cold, later ones warm).
    public var readings: [PromptReading]
    public var tokens: [Int32]
    public var stoppedOnStopToken: Bool
    public var decodeSteps: Int
    public var decodeSeconds: Double
    public var deviceTimes: [DeviceTime]
    /// Round trip minus compute, per generated token: network, copies and queueing.
    public var networkMillisecondsPerToken: Double
    public var tokensPerSecond: Double { decodeSeconds > 0 ? Double(decodeSteps) / decodeSeconds : 0 }
}

/// One image run through the origin's vision tower.
public struct ImageReading: Sendable {
    /// Placeholders the image takes in the prompt.
    public var tokens: Int
    public var sourceWidth: Int
    public var sourceHeight: Int
    public var resizedWidth: Int
    public var resizedHeight: Int
}

/// The images of one prompt, encoded together.
public struct ImageEncoding: Sendable {
    public var images: [ImageReading]
    public var seconds: Double
    /// MLX peak memory while encoding, above the use before.
    public var peakBytesAboveBefore: Int

    /// Runs `encode` and measures it.
    static func measure(_ encode: () throws -> [EncodedImage]) rethrows -> ([EncodedImage], ImageEncoding) {
        let before = Stage.activeMemoryBytes
        Stage.resetPeakMemory()
        let started = DispatchTime.now().uptimeNanoseconds
        let encoded = try encode()
        let seconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
        let readings = encoded.map {
            ImageReading(
                tokens: $0.tokenCount, sourceWidth: $0.sourceWidth, sourceHeight: $0.sourceHeight,
                resizedWidth: $0.resizedWidth, resizedHeight: $0.resizedHeight)
        }
        return (encoded, ImageEncoding(images: readings, seconds: seconds, peakBytesAboveBefore: Stage.peakMemoryBytes - before))
    }
}

/// A prompt whose images were encoded by the origin: the expanded ids, their rotary positions,
/// and the images' features, kept on the origin's stage thread.
public final class ImagePrompt: @unchecked Sendable {
    public let ids: [Int32]
    public let positions: [Int32]
    public let encoding: ImageEncoding
    fileprivate let images: [EncodedImage]

    fileprivate init(ids: [Int32], positions: [Int32], encoding: ImageEncoding, images: [EncodedImage]) {
        self.ids = ids
        self.positions = positions
        self.encoding = encoding
        self.images = images
    }
}

/// The origin side of a run: this device hosts the first slice, reads the prompt through the
/// pipeline in chunks, then generates token by token.
public final class OriginSession: @unchecked Sendable {
    public let model: ModelFiles
    public let origin: PipelineOrigin
    public let chunkSize: Int
    private let runnerBox = RunnerBox()
    private let executor: StageExecutor?

    /// - Parameters:
    ///   - layers: the local slice (starting at 0), or `nil` when this device hosts no layers.
    ///   - route: the remote stages, in order.
    ///   - authorizer: who may be downstream; by default, the devices of `route` only (the app
    ///     passes its member list, so a later route among members is allowed too).
    public init(
        model: ModelFiles, me: DeviceID, layers: Range<Int>?, route: [RouteHop], tuning: LinkTuning,
        chunkSize: Int = Chunking.defaultSize, requestTimeout: TimeInterval = 120,
        stateDType: StateDType? = nil, authorizer: PeerAuthorizer? = nil
    ) {
        self.model = model
        self.chunkSize = chunkSize
        let box = runnerBox
        var factory: (() throws -> StageRunner)?
        if let layers {
            factory = {
                let runner = try EngineStageRunner(model: model, layers: layers, chunkSize: chunkSize)
                box.runner = runner
                return runner
            }
        }
        // Only the devices of the route the user typed are allowed downstream.
        let authorizer = authorizer ?? MemberListAuthorizer(members: Set(route.map(\.device)))
        let executor = layers == nil ? nil : makeEngineExecutor(name: "pommier.origin.stage")
        self.executor = executor
        origin = PipelineOrigin(
            configuration: .init(
                device: me, modelRepo: model.repo, modelRevision: model.revision, stateWidth: model.stateWidth,
                stateDType: stateDType ?? model.stateDType, route: route, tuning: tuning,
                requestTimeout: requestTimeout),
            authorizer: authorizer,
            executor: executor,
            localRunner: factory)
    }

    /// The local runner once loaded (read its figures only; never call it from here).
    public var localRunner: EngineStageRunner? { runnerBox.runner }

    @discardableResult
    public func connect() async throws -> [DeviceID] { try await origin.connect() }

    /// Closes the pipeline and frees the local slice's weights.
    public func shutdown() async {
        await origin.shutdown()
        runnerBox.runner = nil
    }

    /// Encodes `images` (file bytes) with the local first stage's vision tower, expands their
    /// placeholders in `prompt` (one `<|vision_start|><|image_pad|><|vision_end|>` per image, in
    /// order) and computes the prompt's rotary positions. Call after `connect()`.
    public func prepareImages(prompt: [Int32], images: [Data]) async throws -> ImagePrompt {
        guard let executor, let runner = runnerBox.runner else {
            throw RuntimeError.unsupported("images need the first slice on this device (--layers 0..<k), loaded")
        }
        guard let tokens = runner.visionTokens else {
            throw RuntimeError.unsupported(
                "the model directory has no vision tower (vision_config, vision tensors and preprocessor_config.json)")
        }
        return try await executor.run {
            let (encoded, encoding) = try ImageEncoding.measure { try runner.encodeImages(images) }
            let ids = try ImagePlaceholders.expand(
                prompt, counts: encoded.map(\.tokenCount), image: tokens.imageToken, start: tokens.visionStart,
                end: tokens.visionEnd)
            let positions = try runner.positions(prompt: ids, images: encoded)
            return ImagePrompt(ids: ids, positions: positions, encoding: encoding, images: encoded)
        }
    }

    /// Reads the prompt once from a fresh conversation; returns the token that follows it.
    /// With `images`, `prompt` must be its expanded ids.
    public func read(prompt: [Int32], images: ImagePrompt? = nil) async throws -> (Int32, PromptReading) {
        try await origin.reset()
        if let images, let executor, let runner = runnerBox.runner {
            guard images.ids == prompt else { throw RuntimeError.invalidArgument("the prompt is not the image prompt's") }
            try await executor.run { runner.queueImages(images.images) }
        }
        let started = DispatchTime.now().uptimeNanoseconds
        var token: Int32 = 0
        var candidates: [TokenCandidate] = []
        var compute: [(DeviceID, Range<Int>, UInt64)] = []
        var network: UInt64 = 0
        let ranges = Chunking.ranges(count: prompt.count, size: chunkSize)
        for range in ranges {
            let positions = images.map { Array($0.positions[(3 * range.lowerBound)..<(3 * range.upperBound)]) }
            let step = try await origin.step(ids: Array(prompt[range]), positions: positions)
            token = step.token
            candidates = step.candidates
            network += step.networkMicroseconds
            for (index, timing) in step.timings.enumerated() {
                if index < compute.count {
                    compute[index].2 += timing.computeMicroseconds
                } else {
                    compute.append((timing.device, timing.layers, timing.computeMicroseconds))
                }
            }
        }
        let seconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
        return (token, PromptReading(
            seconds: seconds, chunks: ranges.count,
            computeMicroseconds: compute.map { (device: $0.0, layers: $0.1, micros: $0.2) },
            networkMicroseconds: network, candidates: candidates))
    }

    /// Reads the prompt `readPasses` times (each from a fresh conversation; the first pass is
    /// cold, the others warm), then generates from the last reading. With `images` (from
    /// `prepareImages`), the prompt read is the image prompt's expanded ids.
    public func generate(
        prompt: [Int32], images: ImagePrompt? = nil, maxTokens: Int, readPasses: Int = 1,
        stopTokens: Set<Int32>, onToken: (Int32) -> Void
    ) async throws -> RunReport {
        let prompt = images?.ids ?? prompt
        guard !prompt.isEmpty else { throw RuntimeError.invalidArgument("empty prompt") }
        var readings: [PromptReading] = []
        var current: Int32 = 0
        for _ in 0..<max(1, readPasses) {
            let (token, reading) = try await read(prompt: prompt, images: images)
            current = token
            readings.append(reading)
        }
        var tokens: [Int32] = []
        var steps = 0
        var compute: [(DeviceID, Range<Int>, UInt64)] = []
        var network: UInt64 = 0
        var stopped = false
        let started = DispatchTime.now().uptimeNanoseconds
        while tokens.count < maxTokens {
            if stopTokens.contains(current) { stopped = true; break }
            tokens.append(current)
            onToken(current)
            if tokens.count >= maxTokens { break }
            let step = try await origin.step(ids: [current])
            steps += 1
            network += step.networkMicroseconds
            for (index, timing) in step.timings.enumerated() {
                if index < compute.count {
                    compute[index].2 += timing.computeMicroseconds
                } else {
                    compute.append((timing.device, timing.layers, timing.computeMicroseconds))
                }
            }
            current = step.token
        }
        let seconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
        let perStep = { (micros: UInt64) in steps > 0 ? Double(micros) / Double(steps) / 1000 : 0 }
        return RunReport(
            promptTokens: prompt.count, images: images?.encoding, readings: readings, tokens: tokens, stoppedOnStopToken: stopped,
            decodeSteps: steps, decodeSeconds: seconds,
            deviceTimes: compute.map { .init(device: $0.0, layers: $0.1, millisecondsPerToken: perStep($0.2)) },
            networkMillisecondsPerToken: perStep(network))
    }
}

private final class RunnerBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: EngineStageRunner?
    var runner: EngineStageRunner? {
        get { lock.lock(); defer { lock.unlock() }; return value }
        set { lock.lock(); value = newValue; lock.unlock() }
    }
}
