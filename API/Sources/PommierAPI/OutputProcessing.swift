import Foundation

// Turning generated token ids into the text a client sees: incremental decoding that never
// shows half a character, the split between reasoning and answer, stop sequences, and holding
// back tool calls until they can be parsed.

/// Decodes generated ids incrementally. Text is released only when it ends on a whole
/// character: a character whose bytes are split across tokens decodes to U+FFFD until its last
/// byte arrives. Decoding works on a short window of recent ids, not the whole output.
struct IncrementalDecoder {
    private var ids: [Int] = []
    private var prefixOffset = 0
    private var readOffset = 0

    /// Adds one id and returns the newly completed text (possibly empty).
    mutating func append(_ id: Int, tokenizer: Tokenizing) throws -> String {
        ids.append(id)
        let prefixText = try tokenizer.decode(Array(ids[prefixOffset..<readOffset]))
        let fullText = try tokenizer.decode(Array(ids[prefixOffset...]))
        guard fullText.utf8.count > prefixText.utf8.count, !fullText.hasSuffix("\u{FFFD}") else {
            return ""
        }
        let delta = Self.suffix(of: fullText, after: prefixText)
        prefixOffset = readOffset
        readOffset = ids.count
        return delta
    }

    /// Text still pending at the end of generation, without a trailing incomplete character.
    mutating func flush(tokenizer: Tokenizing) throws -> String {
        guard readOffset < ids.count else { return "" }
        let prefixText = try tokenizer.decode(Array(ids[prefixOffset..<readOffset]))
        var fullText = try tokenizer.decode(Array(ids[prefixOffset...]))
        while fullText.hasSuffix("\u{FFFD}") { fullText.removeLast() }
        readOffset = ids.count
        guard fullText.utf8.count > prefixText.utf8.count else { return "" }
        return Self.suffix(of: fullText, after: prefixText)
    }

    private static func suffix(of text: String, after prefix: String) -> String {
        if text.hasPrefix(prefix) {
            return String(text.dropFirst(prefix.count))
        }
        let bytes = Array(text.utf8)
        return String(decoding: bytes[min(prefix.utf8.count, bytes.count)...], as: UTF8.self)
    }
}

/// Which part of the answer a piece of text belongs to.
enum OutputChannel: Equatable, Sendable {
    case reasoning
    case content
}

/// Splits generated text into reasoning and content at the reasoning end marker, holding back
/// any text that could be the start of the marker.
struct ReasoningSplitter {
    private let marker: String
    private(set) var inReasoning: Bool
    private var pending = ""
    private var contentStarted = false

    init(startsInReasoning: Bool, marker: String) {
        self.inReasoning = startsInReasoning
        self.marker = marker
    }

    mutating func feed(_ text: String) -> [(OutputChannel, String)] {
        guard inReasoning else { return content(text) }
        pending += text
        if let range = pending.range(of: marker) {
            let reasoning = String(pending[..<range.lowerBound])
            let rest = String(pending[range.upperBound...])
            pending = ""
            inReasoning = false
            var output: [(OutputChannel, String)] = []
            if !reasoning.isEmpty { output.append((.reasoning, reasoning)) }
            return output + content(rest)
        }
        let keep = longestSuffixThatPrefixes(pending, [marker])
        let ready = String(pending.dropLast(keep))
        pending = String(pending.suffix(keep))
        return ready.isEmpty ? [] : [(.reasoning, ready)]
    }

    mutating func flush() -> [(OutputChannel, String)] {
        defer { pending = "" }
        return pending.isEmpty ? [] : [(.reasoning, pending)]
    }

    /// The answer usually starts with a blank line after the marker: drop leading whitespace.
    private mutating func content(_ text: String) -> [(OutputChannel, String)] {
        var text = Substring(text)
        if !contentStarted {
            text = text.drop(while: { $0.isWhitespace })
            if text.isEmpty { return [] }
            contentStarted = true
        }
        return [(.content, String(text))]
    }
}

/// Finds stop sequences in streamed text. Text that might be the beginning of a stop sequence
/// is held back until it is known not to be; the stop sequence itself is never released.
struct StopSequenceMatcher {
    private let stops: [String]
    private var pending = ""
    private(set) var stopped = false

    init(stops: [String]) {
        self.stops = stops.filter { !$0.isEmpty }
    }

    /// Returns the text that is safe to release.
    mutating func feed(_ text: String) -> String {
        guard !stopped else { return "" }
        guard !stops.isEmpty else { return text }
        pending += text
        var earliest: Range<String.Index>?
        for stop in stops {
            if let range = pending.range(of: stop), earliest == nil || range.lowerBound < earliest!.lowerBound {
                earliest = range
            }
        }
        if let earliest {
            stopped = true
            let ready = String(pending[..<earliest.lowerBound])
            pending = ""
            return ready
        }
        let keep = longestSuffixThatPrefixes(pending, stops)
        let ready = String(pending.dropLast(keep))
        pending = String(pending.suffix(keep))
        return ready
    }

    mutating func flush() -> String {
        defer { pending = "" }
        return stopped ? "" : pending
    }
}

/// Holds back content from the tool call marker on, so tool calls are returned as structured
/// `tool_calls` instead of text.
struct ToolCallHoldback {
    private let marker: String
    private var pending = ""
    private(set) var capturing = false
    private(set) var captured = ""

    init(marker: String) {
        self.marker = marker
    }

    mutating func feed(_ text: String) -> String {
        if capturing {
            captured += text
            return ""
        }
        pending += text
        if let range = pending.range(of: marker) {
            let ready = String(pending[..<range.lowerBound])
            captured = String(pending[range.lowerBound...])
            pending = ""
            capturing = true
            return ready
        }
        let keep = longestSuffixThatPrefixes(pending, [marker])
        let ready = String(pending.dropLast(keep))
        pending = String(pending.suffix(keep))
        return ready
    }

    /// Text held back without becoming a tool call.
    mutating func flushPending() -> String {
        defer { pending = "" }
        return pending
    }
}

/// Length, in characters, of the longest suffix of `text` that is a proper prefix of one of
/// `patterns`.
func longestSuffixThatPrefixes(_ text: String, _ patterns: [String]) -> Int {
    var best = 0
    for pattern in patterns {
        let limit = min(pattern.count - 1, text.count)
        guard limit > best else { continue }
        for length in stride(from: limit, to: best, by: -1) where text.hasSuffix(pattern.prefix(length)) {
            best = length
            break
        }
    }
    return best
}
