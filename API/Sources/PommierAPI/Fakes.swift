import Foundation

/// A small tokenizer for tests and the demo. It is not a real model tokenizer:
/// - ids 0...255 are single bytes (so a character can be split across ids);
/// - ids from 1000 are the special tokens below;
/// - ids from 2000 are the `pieces` given at creation (whole words, for readable streams).
public struct FakeTokenizer: Tokenizing {
    public static let specialTokens = [
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
        "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
    ]
    public static let imStart = 1000
    public static let imEnd = 1001
    public static let endOfText = 1002
    public static let thinkStart = 1003
    public static let thinkEnd = 1004
    public static let visionStart = 1005
    public static let imagePad = 1006
    public static let visionEnd = 1007

    public let pieces: [String]

    public init(pieces: [String] = []) {
        self.pieces = pieces
    }

    public var stopTokenIDs: Set<Int> { [Self.imEnd, Self.endOfText] }

    public func encode(_ text: String, allowSpecialTokens: Bool) throws -> [Int] {
        var ids: [Int] = []
        var rest = Substring(text)
        outer: while !rest.isEmpty {
            if allowSpecialTokens {
                for (index, special) in Self.specialTokens.enumerated() where rest.hasPrefix(special) {
                    ids.append(1000 + index)
                    rest = rest.dropFirst(special.count)
                    continue outer
                }
            }
            var bestPiece: Int?
            for (index, piece) in pieces.enumerated() where !piece.isEmpty && rest.hasPrefix(piece) {
                if bestPiece == nil || piece.count > pieces[bestPiece!].count { bestPiece = index }
            }
            if let bestPiece {
                ids.append(2000 + bestPiece)
                rest = rest.dropFirst(pieces[bestPiece].count)
                continue
            }
            let character = rest.removeFirst()
            ids += String(character).utf8.map(Int.init)
        }
        return ids
    }

    public func decode(_ ids: [Int]) throws -> String {
        var bytes: [UInt8] = []
        for id in ids {
            switch id {
            case 0...255: bytes.append(UInt8(id))
            case Self.thinkStart, Self.thinkEnd: bytes += Array(Self.specialTokens[id - 1000].utf8)
            case 1000..<1000 + Self.specialTokens.count: continue
            case 2000..<2000 + pieces.count: bytes += Array(pieces[id - 2000].utf8)
            default: continue
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Splits text into word pieces (each word with its leading space), for `pieces`.
    public static func wordPieces(of text: String) -> [String] {
        var result: [String] = []
        var current = ""
        for character in text {
            if character.isWhitespace && !current.isEmpty && !current.allSatisfy(\.isWhitespace) {
                result.append(current)
                current = ""
            }
            current.append(character)
        }
        if !current.isEmpty { result.append(current) }
        return Array(Set(result))
    }
}

/// A generator that "generates" a fixed list of token ids, one every `delay`, then a stop
/// token. It records what it was asked and whether it was cancelled.
public final class ScriptedGenerator: TextGenerating, @unchecked Sendable {
    public let script: [Int]
    public let delay: Duration
    public let promptReadDelay: Duration
    /// When set, the stream fails with this error after `failAfter` tokens.
    public var failure: (any Error)?
    public var failAfter = 0
    public var deviceNames: [String]
    /// When set, each image costs this many prompt tokens: the single `<|image_pad|>` counts
    /// as that many in the reported `promptTokens`, like a real vision preprocessor.
    public var tokensPerImage: Int?
    /// When set, every generation reports this many prompt tokens as not read again.
    public var cachedPromptTokens: Int?
    /// When set, the generator keeps this many contexts at most: one per `prompt_cache_key` it
    /// was asked with, until released.
    public var contextLimit: Int?

    private let lock = NSLock()
    private var _keptKeys: Set<String> = []
    private var _requests: [GenerationRequest] = []
    private var _cancellations = 0
    private var _active = 0
    private var _maxActive = 0
    private var _completions = 0

    public init(
        script: [Int],
        delay: Duration = .zero,
        promptReadDelay: Duration = .zero,
        deviceNames: [String] = ["Mac", "iPad"]
    ) {
        self.script = script
        self.delay = delay
        self.promptReadDelay = promptReadDelay
        self.deviceNames = deviceNames
    }

    /// A generator that streams `text`, tokenized with `tokenizer`.
    public convenience init(text: String, tokenizer: Tokenizing, delay: Duration = .zero, promptReadDelay: Duration = .zero) {
        let ids = (try? tokenizer.encode(text, allowSpecialTokens: true)) ?? []
        self.init(script: ids, delay: delay, promptReadDelay: promptReadDelay)
    }

    public var requests: [GenerationRequest] { lock.withLock { _requests } }
    /// Streams stopped before their natural end (stop sequence, disconnected client).
    public var cancellations: Int { lock.withLock { _cancellations } }
    /// Streams currently running.
    public var active: Int { lock.withLock { _active } }
    /// The most streams ever running at the same time.
    public var maxActive: Int { lock.withLock { _maxActive } }
    /// Streams that ran to their end.
    public var completions: Int { lock.withLock { _completions } }
    /// Keys whose context is kept.
    public var keptKeys: Set<String> { lock.withLock { _keptKeys } }

    public func contextUsage() async -> ContextUsage? {
        contextLimit.map { ContextUsage(held: keptKeys.count, limit: $0) }
    }

    public func releaseContexts(key: String) async -> Int {
        lock.withLock { _keptKeys.remove(key) == nil ? 0 : 1 }
    }

    public func releaseIdleContexts() async -> Int {
        lock.withLock {
            defer { _keptKeys = [] }
            return _keptKeys.count
        }
    }

    public func generate(_ request: GenerationRequest) -> AsyncThrowingStream<GenerationEvent, Error> {
        lock.withLock {
            _requests.append(request)
            if let key = request.cacheKey { _keptKeys.insert(key) }
            _active += 1
            _maxActive = max(_maxActive, _active)
        }
        let script = script
        let delay = delay
        let promptReadDelay = promptReadDelay
        let failure = failure
        let failAfter = failAfter
        let deviceNames = deviceNames
        let cachedPromptTokens = cachedPromptTokens
        let promptTokens = tokensPerImage.map { perImage in
            request.promptTokenIDs.count + request.images.count * (perImage - 1)
        }
        return AsyncThrowingStream { continuation in
            let task = Task {
                let started = ContinuousClock.now
                var firstTokenAt = started
                var produced = 0
                func measurements() -> GenerationMeasurements {
                    let elapsed = ContinuousClock.now - firstTokenAt
                    let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
                    let read = firstTokenAt - started
                    let readSeconds = Double(read.components.seconds) + Double(read.components.attoseconds) / 1e18
                    let perToken = produced > 1 && seconds > 0 ? seconds / Double(produced - 1) : 0
                    let share = deviceNames.isEmpty ? 0 : perToken * 1000 * 0.9 / Double(deviceNames.count)
                    return GenerationMeasurements(
                        promptReadSeconds: readSeconds,
                        tokensPerSecond: perToken > 0 ? 1 / perToken : 0,
                        devices: deviceNames.map { DeviceTiming(name: $0, millisecondsPerToken: share) },
                        networkMillisecondsPerToken: perToken * 1000 * 0.1,
                        promptTokens: promptTokens,
                        cachedPromptTokens: cachedPromptTokens
                    )
                }
                do {
                    if promptReadDelay > .zero { try await Task.sleep(for: promptReadDelay) }
                    firstTokenAt = ContinuousClock.now
                    for (index, id) in (script + [FakeTokenizer.imEnd]).enumerated() {
                        if index >= request.maxTokens { break }
                        if let failure, index == failAfter { throw failure }
                        if index > 0, delay > .zero { try await Task.sleep(for: delay) }
                        try Task.checkCancellation()
                        continuation.yield(.token(id))
                        produced += 1
                        // Cumulative measurements along the way, so a stream cut short by the
                        // server still reports device timings.
                        if produced > 1 { continuation.yield(.measurements(measurements())) }
                        if request.stopTokenIDs.contains(id) { break }
                    }
                    continuation.yield(.measurements(measurements()))
                    self.lock.withLock { self._completions += 1 }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { termination in
                task.cancel()
                self.lock.withLock {
                    self._active -= 1
                    if case .cancelled = termination { self._cancellations += 1 }
                }
            }
        }
    }
}
