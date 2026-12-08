import XCTest
@testable import PommierAPI

final class OutputProcessingTests: XCTestCase {
    func testDecoderWaitsForWholeCharacters() throws {
        let tokenizer = FakeTokenizer()
        var decoder = IncrementalDecoder()
        var pieces: [String] = []
        for byte in Array("é🍎a".utf8) {
            pieces.append(try decoder.append(Int(byte), tokenizer: tokenizer))
        }
        XCTAssertFalse(pieces.contains { $0.contains("\u{FFFD}") })
        XCTAssertEqual(pieces.joined(), "é🍎a")
        XCTAssertEqual(pieces.filter { !$0.isEmpty }, ["é", "🍎", "a"])
    }

    func testDecoderFlushDropsIncompleteCharacter() throws {
        let tokenizer = FakeTokenizer()
        var decoder = IncrementalDecoder()
        var text = try decoder.append(Int(UInt8(ascii: "a")), tokenizer: tokenizer)
        text += try decoder.append(0xC3, tokenizer: tokenizer)
        text += try decoder.flush(tokenizer: tokenizer)
        XCTAssertEqual(text, "a")
    }

    func testStopSequenceAcrossChunks() {
        var matcher = StopSequenceMatcher(stops: ["END"])
        var out = matcher.feed("Hello E")
        out += matcher.feed("N")
        XCTAssertEqual(out, "Hello ")
        out += matcher.feed("D and more")
        XCTAssertTrue(matcher.stopped)
        XCTAssertEqual(out, "Hello ")
        XCTAssertEqual(matcher.flush(), "")
    }

    func testFalseStopPrefixIsReleased() {
        var matcher = StopSequenceMatcher(stops: ["END"])
        var out = matcher.feed("The EN")
        out += matcher.feed("D? no: ENT")
        out += matcher.flush()
        XCTAssertEqual(out, "The ")  // "END" appeared: cut there.
        var other = StopSequenceMatcher(stops: ["END"])
        XCTAssertEqual(other.feed("The EN") + other.feed("TRY") + other.flush(), "The ENTRY")
    }

    func testEarliestOfSeveralStops() {
        var matcher = StopSequenceMatcher(stops: ["world", "lo w"])
        XCTAssertEqual(matcher.feed("Hello world"), "Hel")
    }

    func testReasoningSplit() {
        var splitter = ReasoningSplitter(startsInReasoning: true, marker: "</think>")
        var parts = splitter.feed("Let me th")
        parts += splitter.feed("ink.</th")
        parts += splitter.feed("ink>\n\nAnswer")
        parts += splitter.feed(".")
        parts += splitter.flush()
        let reasoning = parts.filter { $0.0 == .reasoning }.map(\.1).joined()
        let content = parts.filter { $0.0 == .content }.map(\.1).joined()
        XCTAssertEqual(reasoning, "Let me think.")
        XCTAssertEqual(content, "Answer.")
    }

    func testToolHoldback() {
        var holdback = ToolCallHoldback(marker: "<tool_call>")
        var out = holdback.feed("Sure. <tool")
        out += holdback.feed("_call>\n<function=f>")
        XCTAssertEqual(out, "Sure. ")
        XCTAssertTrue(holdback.capturing)
        XCTAssertEqual(holdback.captured, "<tool_call>\n<function=f>")
    }

    func testJSONRoundTripKeepsOrder() throws {
        let text = #"{"z":1,"a":[true,null,"é\n"],"m":{"y":-2.5e3}}"#
        let value = try JSONValue.parse(text)
        XCTAssertEqual(value.serialized(), #"{"z":1,"a":[true,null,"é\n"],"m":{"y":-2500.0}}"#)
        XCTAssertThrowsError(try JSONValue.parse(String(repeating: "[", count: 200) + String(repeating: "]", count: 200)))
        XCTAssertThrowsError(try JSONValue.parse("{\"a\":1,}"))
    }
}
