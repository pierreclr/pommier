import Foundation
import PommierCore
import XCTest
@testable import PommierMesh

final class WireProtocolTests: XCTestCase {
    let samples: [WireMessage] = [
        .hello(Hello(
            role: .pipeline, session: 0xDEAD_BEEF_0123, sender: DeviceID("origin-desk"),
            modelRepo: "example/fake-model", modelRevision: "abc123", stateWidth: 2048, stateDType: .bfloat16,
            tuning: LinkTuning(peerToPeer: true, interactiveServiceClass: true, keepAwakeIntervalMilliseconds: 20,
                               keepAwakeIdleMilliseconds: 1500),
            route: [
                RouteHop(device: DeviceID("node-a"), layers: 0..<23, address: .hostPort(host: "fe80::1%en8", port: 4000)),
                RouteHop(device: DeviceID("node-b"), layers: 23..<40, address: .service(named: "node-b")),
            ])),
        .welcome(version: 1, responder: DeviceID("node-a"), chain: [DeviceID("node-a"), DeviceID("node-b")]),
        .reset(requestID: 7),
        .resetDone(requestID: 7),
        .forward(requestID: 9, ids: [1, -2, 300_000], positions: nil, state: nil, timings: []),
        .forward(requestID: 10, ids: [5, 6], positions: nil, state: StageState(width: 2, dtype: .float16, bytes: Data(0..<8)),
                 timings: [StageTiming(device: DeviceID("origin-desk"), layers: 0..<3, computeMicroseconds: 1234)]),
        .forward(requestID: 11, ids: [7, 248_056], positions: [3, 3, 3, 4, 5, -6], state: nil, timings: []),
        .forward(requestID: 12, ids: [8], positions: [9, 9, 9], state: StageState(width: 1, dtype: .float32, bytes: Data(0..<4)),
                 timings: [StageTiming(device: DeviceID("origin-desk"), layers: 0..<3, computeMicroseconds: 1)]),
        .result(requestID: 11, token: 7, candidates: [], timings: []),
        .result(requestID: 10, token: 42, candidates: [TokenCandidate(id: 42, logit: 12.5), TokenCandidate(id: -3, logit: -0.25)], timings: [
            StageTiming(device: DeviceID("node-a"), layers: 0..<23, computeMicroseconds: 22_000),
            StageTiming(device: DeviceID("node-b"), layers: 23..<40, computeMicroseconds: 21_000),
        ]),
        .ping(nonce: 99),
        .pong(nonce: 99),
        .error(requestID: 3, code: .peerUnavailable, device: DeviceID("node-b"), message: "gone: é ✓"),
        .probe(requestID: 4, samples: 10, intervalMicroseconds: 20_000, measurements: [
            LinkMeasurement(from: DeviceID("node-a"), to: DeviceID("node-b"),
                            stats: LinkStats(samples: 10, minimumMicroseconds: 500, medianMicroseconds: 700, p95Microseconds: 900)),
        ]),
        .probeResult(requestID: 4, measurements: []),
    ]

    func decodeAll(_ data: Data, limits: WireLimits = .init()) throws -> [WireMessage] {
        var decoder = FrameDecoder(limits: limits)
        decoder.append(data)
        var out: [WireMessage] = []
        while let message = try decoder.next() { out.append(message) }
        return out
    }

    func testEveryMessageRoundTrips() throws {
        for message in samples {
            let frame = try WireCodec.encodeFrame(message)
            XCTAssertEqual(try decodeAll(frame), [message], "\(message)")
        }
    }

    func testFramesAreLittleEndianAndLengthPrefixed() throws {
        let frame = [UInt8](try WireCodec.encodeFrame(.ping(nonce: 0x0102_0304_0506_0708)))
        XCTAssertEqual(frame, [9, 0, 0, 0, 7, 8, 7, 6, 5, 4, 3, 2, 1])
    }

    func testByteByByteStreamDecodesTheSameMessages() throws {
        var stream = Data()
        for message in samples { stream.append(try WireCodec.encodeFrame(message)) }
        var decoder = FrameDecoder()
        var out: [WireMessage] = []
        for byte in stream {
            decoder.append([byte])
            while let message = try decoder.next() { out.append(message) }
        }
        XCTAssertEqual(out, samples)
        XCTAssertEqual(decoder.bufferedByteCount, 0)
    }

    func testTruncatedFramesWaitForMoreBytesAndTruncatedBodiesFail() throws {
        for message in samples {
            let frame = [UInt8](try WireCodec.encodeFrame(message))
            // Any strict prefix of a frame is incomplete, not an error.
            for cut in 0..<frame.count {
                var decoder = FrameDecoder()
                decoder.append(Array(frame[0..<cut]))
                XCTAssertNil(try decoder.next())
            }
            // A body cut short but with a matching length field is a truncated frame.
            let body = Array(frame[4...])
            for cut in 1..<body.count {
                XCTAssertThrowsError(try WireCodec.decodeBody(Array(body[0..<cut])), "\(message) cut at \(cut)")
            }
        }
    }

    func testOversizedLengthIsRefusedBeforeBuffering() throws {
        var limits = WireLimits()
        limits.maxFrameBytes = 1024
        var decoder = FrameDecoder(limits: limits)
        decoder.append([0xFF, 0xFF, 0xFF, 0xFF])  // 4 GiB announced, nothing else sent
        XCTAssertThrowsError(try decoder.next()) { error in
            XCTAssertEqual(error as? WireError, .frameTooLarge(length: 0xFFFF_FFFF, limit: 1024))
        }
        // The sender refuses to build an oversized frame too.
        let big = WireMessage.forward(requestID: 1, ids: [1], positions: nil, state: StageState(width: 1, dtype: .float32, bytes: Data(count: 4096)), timings: [])
        XCTAssertThrowsError(try WireCodec.encodeFrame(big, limits: limits))
        XCTAssertThrowsError(try decodeAll(Data([0, 0, 0, 0]))) { XCTAssertEqual($0 as? WireError, .emptyFrame) }
    }

    func testCountsLargerThanTheFrameAreRefusedWithoutAllocating() throws {
        // forward claiming 1 billion ids in a 13-byte body.
        var w = ByteWriter()
        w.u8(5)
        w.u32(1)
        w.u32(1_000_000_000)
        w.u32(0)
        XCTAssertThrowsError(try WireCodec.decodeBody(w.bytes)) { XCTAssertEqual($0 as? WireError, .truncated) }
        // State claiming 4 GiB of bytes.
        var s = ByteWriter()
        s.u8(5); s.u32(1); s.u32(0); s.u8(1); s.u32(8); s.u8(0); s.u32(0xFFFF_FFFF)
        XCTAssertThrowsError(try WireCodec.decodeBody(s.bytes)) { XCTAssertEqual($0 as? WireError, .truncated) }
        // A route of 200 hops is over the limit.
        var h = ByteWriter()
        h.u8(1); h.raw(WireProtocol.magic); h.u16(WireProtocol.version); h.u8(0); h.u64(1)
        try h.string("x", limit: 10); try h.string("m", limit: 10); try h.string("r", limit: 10)
        h.u32(8); h.u8(0); h.u8(1); h.u16(0); h.u16(0); h.u8(200)
        XCTAssertThrowsError(try WireCodec.decodeBody(h.bytes)) { XCTAssertEqual($0 as? WireError, .tooManyItems(200)) }
        // A string longer than the limit.
        var e = ByteWriter()
        e.u8(9); e.u32(0); e.u16(1); e.u16(60_000)
        XCTAssertThrowsError(try WireCodec.decodeBody(e.bytes)) { XCTAssertEqual($0 as? WireError, .stringTooLong(60_000)) }
    }

    func testWrongVersionAndBadMagicAreRefused() throws {
        var frame = [UInt8](try WireCodec.encodeFrame(samples[0]))
        frame[9] = 1
        XCTAssertThrowsError(try decodeAll(Data(frame))) { XCTAssertEqual($0 as? WireError, .unsupportedVersion(1)) }
        frame = [UInt8](try WireCodec.encodeFrame(samples[0]))
        frame[5] = UInt8(ascii: "X")
        XCTAssertThrowsError(try decodeAll(Data(frame))) { XCTAssertEqual($0 as? WireError, .badMagic) }
    }

    func testUnknownTypeTrailingBytesAndBadEnumsAreRefused() throws {
        XCTAssertThrowsError(try WireCodec.decodeBody([200])) { XCTAssertEqual($0 as? WireError, .unknownMessageType(200)) }
        XCTAssertThrowsError(try WireCodec.decodeBody([7, 1, 0, 0, 0, 0, 0, 0, 0, 0xAA])) {
            XCTAssertEqual($0 as? WireError, .trailingBytes(1))
        }
        // forward with an unknown flag
        XCTAssertThrowsError(try WireCodec.decodeBody([5, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0]))
        // Inverted layer range in a timing.
        var w = ByteWriter()
        w.u8(6); w.u32(1); w.i32(5); w.u8(1)
        try w.string("a", limit: 10); w.u32(9); w.u32(3); w.u64(1)
        XCTAssertThrowsError(try WireCodec.decodeBody(w.bytes))
    }

    func testRandomBytesNeverCrashTheDecoder() {
        var generator = SystemRandomNumberGenerator()
        var limits = WireLimits()
        limits.maxFrameBytes = 4096
        for round in 0..<3000 {
            var decoder = FrameDecoder(limits: limits)
            let count = Int.random(in: 0...300, using: &generator)
            var bytes = (0..<count).map { _ in UInt8.random(in: 0...255, using: &generator) }
            if round % 2 == 0, bytes.count >= 5 {
                // Plausible header to reach the body decoders.
                let length = UInt32(bytes.count - 4)
                bytes[0] = UInt8(length & 0xFF); bytes[1] = UInt8(length >> 8); bytes[2] = 0; bytes[3] = 0
                bytes[4] = UInt8.random(in: 1...11, using: &generator)
            }
            decoder.append(bytes)
            while true {
                do { if try decoder.next() == nil { break } } catch { break }
            }
        }
        // Mutated valid frames.
        for message in samples {
            guard let frame = try? [UInt8](WireCodec.encodeFrame(message)) else { continue }
            for _ in 0..<300 {
                var mutated = frame
                let index = Int.random(in: 4..<mutated.count, using: &generator)
                mutated[index] = UInt8.random(in: 0...255, using: &generator)
                _ = try? WireCodec.decodeBody(Array(mutated[4...]))
            }
        }
    }

    func testTextForwardKeepsTheFirstVersionLayout() throws {
        // id, count, ids, flags (state only), state, no timings: what version 1 sent.
        let frame = [UInt8](try WireCodec.encodeFrame(
            .forward(requestID: 1, ids: [2], positions: nil, state: StageState(width: 1, dtype: .float16, bytes: Data([7, 8])), timings: [])))
        XCTAssertEqual(frame, [26, 0, 0, 0, 5, 1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1, 1, 0, 0, 0, 0, 2, 0, 0, 0, 7, 8, 0])
    }

    func testPositionsMustBeThreePerToken() throws {
        XCTAssertThrowsError(try WireCodec.encodeFrame(
            .forward(requestID: 1, ids: [1, 2], positions: [0, 0, 0], state: nil, timings: [])))
        // Flag 2 with fewer position bytes than 3 per id.
        var w = ByteWriter()
        w.u8(5); w.u32(1); w.u32(1); w.i32(4); w.u8(2); w.i32(0); w.i32(0)
        XCTAssertThrowsError(try WireCodec.decodeBody(w.bytes)) { XCTAssertEqual($0 as? WireError, .truncated) }
    }

    func testLongErrorMessagesAreCutNotRefused() throws {
        let long = String(repeating: "é", count: 10_000)
        let frame = try WireCodec.encodeFrame(.error(requestID: 1, code: .runnerFailed, device: DeviceID("a"), message: long))
        guard case .error(_, _, _, let message) = try decodeAll(frame)[0] else { return XCTFail() }
        XCTAssertLessThanOrEqual(message.utf8.count, WireLimits().maxErrorMessageBytes)
        XCTAssertTrue(long.hasPrefix(message))
    }

    func testLinkStatsPercentiles() {
        let stats = LinkStats(roundTripsMicroseconds: (1...100).map { UInt64($0) * 100 })!
        XCTAssertEqual(stats.minimumMicroseconds, 100)
        XCTAssertEqual(stats.medianMicroseconds, 5000)
        XCTAssertEqual(stats.p95Microseconds, 9500)
        XCTAssertEqual(stats.medianMilliseconds, 5)
        XCTAssertNil(LinkStats(roundTripsMicroseconds: []))
        let one = LinkStats(roundTripsMicroseconds: [700])!
        XCTAssertEqual([one.minimumMicroseconds, one.medianMicroseconds, one.p95Microseconds], [700, 700, 700])
    }
}
