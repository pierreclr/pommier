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
    /// DEVELOPMENT: MTP drafts sent with a pass, and those that held (two tokens for the pass).
    public var draftsSent = 0
    public var draftsHeld = 0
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
    /// Tokens after the first per second of decoding (a pass may give two tokens when a draft holds).
    public var tokensPerSecond: Double { decodeSeconds > 0 ? Double(max(0, tokens.count - 1)) / decodeSeconds : 0 }
}

/// One image run through the vision tower (the origin's, or another stage's).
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
    /// From the image files to their rows on this device: with the tower on another stage, the
    /// transfer both ways is included.
    public var seconds: Double
    /// MLX peak memory while encoding, above the use before (0 when another stage encoded).
    public var peakBytesAboveBefore: Int
    /// The stage whose tower encoded the images; `nil`: this device.
    public var device: DeviceID? = nil
    /// Preprocessing and tower alone on that stage (`nil` when this device encoded: `seconds`).
    public var towerSeconds: Double? = nil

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

/// A prompt whose images were encoded (by the origin or, for it, by another stage): the expanded ids, their rotary positions,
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
    /// Another stage of the route holds the vision tower and encodes the images for this device.
    public let visionElsewhere: Bool

    /// - Parameters:
    ///   - layers: the local slice (starting at 0), or `nil` when this device hosts no layers.
    ///   - route: the remote stages, in order.
    ///   - authorizer: who may be downstream; by default, the devices of `route` only (the app
    ///     passes its member list, so a later route among members is allowed too).
    ///   - vision: `.automatic`: this device encodes the images when its directory holds the
    ///     vision tower; `.host`: it must; `.elsewhere`: a stage of the route does, the tower is
    ///     not loaded here, and `prepareImages` sends that stage the image files.
    public init(
        model: ModelFiles, me: DeviceID, layers: Range<Int>?, route: [RouteHop], tuning: LinkTuning,
        chunkSize: Int = Chunking.defaultSize, requestTimeout: TimeInterval = 120,
        stateDType: StateDType? = nil, authorizer: PeerAuthorizer? = nil, vision: VisionLoading = .automatic
    ) {
        self.model = model
        self.chunkSize = chunkSize
        visionElsewhere = vision == .elsewhere
        let box = runnerBox
        var factory: (() throws -> StageRunner)?
        if let layers {
            factory = {
                let runner = try EngineStageRunner(model: model, layers: layers, chunkSize: chunkSize, vision: vision)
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
    ///
    /// With the tower on another stage (`visionElsewhere`), the image files go to that stage,
    /// which preprocesses and encodes them; its rows come back as its tower produced them and are
    /// used here exactly as local ones. A failure there is thrown: the prompt is never read
    /// without its images.
    public func prepareImages(prompt: [Int32], images: [Data]) async throws -> ImagePrompt {
        guard let executor, let runner = runnerBox.runner else {
            throw RuntimeError.unsupported("images need the first slice on this device (--layers 0..<k), loaded")
        }
        if visionElsewhere {
            guard let tokens = runner.visionTokens else {
                throw RuntimeError.unsupported(
                    "another device encodes the images, but this device's config.json has no vision_config to place them in the prompt")
            }
            let started = DispatchTime.now().uptimeNanoseconds
            let remote = try await origin.encodeImages(images)
            return try await executor.run {
                let encoded = try runner.images(from: remote.images)
                let seconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
                let readings = encoded.map {
                    ImageReading(
                        tokens: $0.tokenCount, sourceWidth: $0.sourceWidth, sourceHeight: $0.sourceHeight,
                        resizedWidth: $0.resizedWidth, resizedHeight: $0.resizedHeight)
                }
                let encoding = ImageEncoding(
                    images: readings, seconds: seconds, peakBytesAboveBefore: 0, device: remote.device,
                    towerSeconds: Double(remote.computeMicroseconds) / 1e6)
                let ids = try ImagePlaceholders.expand(
                    prompt, counts: encoded.map(\.tokenCount), image: tokens.imageToken, start: tokens.visionStart,
                    end: tokens.visionEnd)
                let positions = try runner.positions(prompt: ids, images: encoded)
                return ImagePrompt(ids: ids, positions: positions, encoding: encoding, images: encoded)
            }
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
    ///
    /// `keeping`: the first tokens of `prompt` that the stages have already read, in this order and
    /// with nothing after them, since the last fresh conversation. The conversation is then kept
    /// and only the rest of the prompt is read (text prompts only; at least one token must be new).
    ///
    /// `slot`: the conversation read into. Readings of different slots may overlap, each from its
    /// own caller.
    ///
    /// The same holds when the slot did not read those tokens itself but took a copy of them from
    /// another slot (`fork`).
    ///
    /// `marks`: lengths of `prompt` (beyond `kept`, short of all of it) at which every stage marks
    /// the conversation, so that another slot can later start as a copy of that much of it. A
    /// chunk ends at each of them. Text prompts only.
    ///
    /// `progress`: called as the read goes with the length of `prompt` that every stage has read
    /// so far, marks included: from then on another slot can take a copy up to a mark below it.
    public func read(
        prompt: [Int32], images: ImagePrompt? = nil, keeping kept: Int = 0, slot: Int = 0, marks: [Int] = [],
        progress: ((Int) -> Void)? = nil
    ) async throws -> (Int32, PromptReading) {
        let kept = images == nil && kept < prompt.count ? max(0, kept) : 0
        if kept == 0 { try await origin.reset(slot: slot) }
        let cuts = images == nil ? Set(marks.filter { $0 > kept && $0 < prompt.count }) : []
        if let images, let executor, let runner = runnerBox.runner {
            guard images.ids == prompt else { throw RuntimeError.invalidArgument("the prompt is not the image prompt's") }
            try await executor.run { try runner.queueImages(images.images, slot: slot) }
        }
        let started = DispatchTime.now().uptimeNanoseconds
        var token: Int32 = 0
        var candidates: [TokenCandidate] = []
        var compute: [(DeviceID, Range<Int>, UInt64)] = []
        var network: UInt64 = 0
        var ranges: [Range<Int>] = []
        var start = kept
        for end in cuts.sorted() + [prompt.count] {
            ranges += Chunking.ranges(count: end - start, size: chunkSize).map { ($0.lowerBound + start) ..< ($0.upperBound + start) }
            start = end
        }
        let marking = Set(ranges.indices.filter { cuts.contains(ranges[$0].upperBound) })
        // A text prompt of several chunks is read with the stages overlapping: this device computes
        // the next chunk while the others work on the one before. POMMIER_READ_WINDOW=1 reads one
        // chunk at a time, as before; a prompt with images always does.
        let window = Int(ProcessInfo.processInfo.environment["POMMIER_READ_WINDOW"] ?? "") ?? 2
        var steps: [PipelineStep] = []
        if images == nil, ranges.count > 1, window > 1 {
            steps = try await origin.steps(
                chunks: ranges.map { Array(prompt[$0]) }, window: window, slot: slot, marking: marking,
                onStep: progress.map { progress in { progress(ranges[$0].upperBound) } })
        }
        for (index, range) in ranges.enumerated() {
            let positions = images.map { Array($0.positions[(3 * range.lowerBound)..<(3 * range.upperBound)]) }
            let step: PipelineStep
            if index < steps.count {
                step = steps[index]
            } else {
                step = try await origin.step(ids: Array(prompt[range]), positions: positions, slot: slot, mark: marking.contains(index))
                progress?(range.upperBound)
            }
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

    /// Makes slot `target` a copy of the first `tokens` tokens of slot `source` on every stage
    /// (see `PipelineOrigin.fork`); `read(prompt:keeping:slot:)` then reads the rest into it.
    public func fork(from source: Int, to target: Int, keeping tokens: Int) async throws {
        try await origin.fork(from: source, to: target, keeping: tokens)
    }

    /// DEVELOPMENT: drafts sent and drafts that held in the last `generate`.
    public private(set) var speculation = (drafted: 0, held: 0)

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
        // DEVELOPMENT: with a last stage that drafts (see `Speculation`), a pass carries the next
        // token and the draft of the one after; when the draft holds, the pass gives two tokens.
        // POMMIER_DRAFTS=off ignores the drafts; =refuse sends them and takes every one back (a test of the rewind).
        let mode = ProcessInfo.processInfo.environment["POMMIER_DRAFTS"] ?? "on"
        var draft = mode == "off" ? nil : readings.last.flatMap { Speculation.unpack($0.candidates).drafts.first }
        var rewind = false
        var drafted = 0, held = 0
        // POMMIER_TRACE=path: one line per token chosen (id, gap between the two best scores, rows of the pass).
        var trace: [String] = []
        let tracePath = ProcessInfo.processInfo.environment["POMMIER_TRACE"]
        func note(_ row: [TokenCandidate], _ rows: Int) {
            guard tracePath != nil, row.count > 1 else { return }
            trace.append("\(row[0].id) \(row[0].logit - row[1].logit) \(row[1].id) \(rows)")
        }
        while tokens.count < maxTokens {
            if stopTokens.contains(current) { stopped = true; break }
            tokens.append(current)
            onToken(current)
            if tokens.count >= maxTokens { break }
            var ids = [current]
            let sent = draft
            if let sent { ids = [Speculation.draftCount(1), current, sent]; drafted += 1 }
            if rewind { ids.insert(Speculation.rewindMarker, at: 0) }
            let step = try await origin.step(ids: ids)
            let reply = Speculation.unpack(step.candidates)
            rewind = false
            draft = nil
            if let sent, reply.rows.count == 2, let first = reply.rows[0].first?.id, let second = reply.rows[1].first?.id {
                note(reply.rows[0], 2)
                if first == sent, mode != "refuse" {
                    held += 1
                    // Two tokens for this pass: the draft, then the one after it.
                    if stopTokens.contains(first) || tokens.count + 1 >= maxTokens {
                        current = first
                    } else {
                        tokens.append(first)
                        onToken(first)
                        note(reply.rows[1], 2)
                        current = second
                        draft = reply.drafts.first
                    }
                } else {
                    // The draft was wrong: its row is taken back with the next pass, which carries the
                    // draft the last stage made from the right token.
                    current = first
                    rewind = true
                    draft = mode == "refuse" ? nil : reply.drafts.first
                }
            } else {
                note(reply.rows[0], 1)
                current = reply.rows[0].first?.id ?? step.token
                draft = mode == "off" ? nil : reply.drafts.first
            }
            steps += 1
            network += step.networkMicroseconds
            for (index, timing) in step.timings.enumerated() {
                if index < compute.count {
                    compute[index].2 += timing.computeMicroseconds
                } else {
                    compute.append((timing.device, timing.layers, timing.computeMicroseconds))
                }
            }
        }
        speculation = (drafted, held)
        if let tracePath { try? trace.joined(separator: "\n").write(toFile: tracePath, atomically: true, encoding: .utf8) }
        let seconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
        let perStep = { (micros: UInt64) in steps > 0 ? Double(micros) / Double(steps) / 1000 : 0 }
        var report = RunReport(
            promptTokens: prompt.count, images: images?.encoding, readings: readings, tokens: tokens, stoppedOnStopToken: stopped,
            decodeSteps: steps, decodeSeconds: seconds,
            deviceTimes: compute.map { .init(device: $0.0, layers: $0.1, millisecondsPerToken: perStep($0.2)) },
            networkMillisecondsPerToken: perStep(network))
        report.draftsSent = drafted
        report.draftsHeld = held
        return report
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
