import CoreGraphics
import Foundation
import ImageIO
import PommierMesh
import UniformTypeIdentifiers
import XCTest

@testable import PommierRuntime

final class RuntimeTests: XCTestCase {
    func testLayerRanges() {
        XCTAssertEqual(LayerRange.parse("2..<4"), 2..<4)
        XCTAssertEqual(LayerRange.parse(" 0..<40 "), 0..<40)
        XCTAssertEqual(LayerRange.parse("2...3"), 2..<4)
        XCTAssertNil(LayerRange.parse("4..<4"))
        XCTAssertNil(LayerRange.parse("2..4"))
        XCTAssertNil(LayerRange.parse("-1..<3"))
        XCTAssertNil(LayerRange.parse("a..<b"))
    }

    func testChunks() {
        XCTAssertEqual(Chunking.ranges(count: 0, size: 256), [])
        XCTAssertEqual(Chunking.ranges(count: 10, size: 256), [0..<10])
        XCTAssertEqual(Chunking.ranges(count: 600, size: 256), [0..<256, 256..<512, 512..<600])
        XCTAssertEqual(Chunking.ranges(count: 512, size: 256), [0..<256, 256..<512])
        XCTAssertEqual(Chunking.ranges(count: 3, size: 0), [0..<1, 1..<2, 2..<3])
    }

    func testPeerSpecs() {
        XCTAssertEqual(PeerSpec(parsing: "127.0.0.1:7501"), .address(.hostPort(host: "127.0.0.1", port: 7501)))
        XCTAssertEqual(PeerSpec(parsing: "[fe80::1%en6]:7447"), .address(.hostPort(host: "fe80::1%en6", port: 7447)))
        XCTAssertEqual(PeerSpec(parsing: "ipad-0a1b2c3d"), .bonjour("ipad-0a1b2c3d"))
        XCTAssertEqual(PeerSpec(parsing: "iPad Air"), .bonjour("iPad Air"))
        XCTAssertEqual(PeerSpec.list("a:1, b ,,").count, 2)
    }

    func testHostedLayersFromRefusal() {
        XCTAssertEqual(RouteResolver.parseHostedLayers("this device hosts layers 2..<4, not 0..<0"), 2..<4)
        XCTAssertNil(RouteResolver.parseHostedLayers("something else"))
    }

    func testPrompt() {
        XCTAssertEqual(
            ChatPrompt.qwen4SingleUser("Hi"),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>")
    }

    func testPromptWithImages() {
        XCTAssertEqual(
            ChatPrompt.qwen4SingleUser("What is it?", images: 2),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
                + "<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>What is it?<|im_end|>\n"
                + "<|im_start|>assistant\n<think></think>")
        XCTAssertEqual(ChatPrompt.qwen4SingleUser("Hi", images: 0), ChatPrompt.qwen4SingleUser("Hi"))
    }

    func testImagePlaceholderExpansion() throws {
        let (s, p, e): (Int32, Int32, Int32) = (8, 9, 10)
        func expand(_ ids: [Int32], _ counts: [Int]) throws -> [Int32] {
            try ImagePlaceholders.expand(ids, counts: counts, image: p, start: s, end: e)
        }
        XCTAssertEqual(try expand([1, s, p, e, 2, s, p, e, 3], [3, 1]), [1, s, p, p, p, e, 2, s, p, e, 3])
        XCTAssertEqual(try expand([1, 2], []), [1, 2])
        // Placeholders and images must agree in number, and each placeholder sits between the markers.
        XCTAssertThrowsError(try expand([s, p, e], []))
        XCTAssertThrowsError(try expand([s, p, e], [4, 4]))
        XCTAssertThrowsError(try expand([1, p, e], [4]))
        XCTAssertThrowsError(try expand([s, p, p, e], [4, 4]))
    }

    /// Opt-in, needs a model directory with the vision tower in `POMMIER_VISION_MODEL` (about
    /// 4 GB of memory): encodes a generated image with layers 0..<4 and checks the stage against
    /// the library's own multimodal prompt path.
    func testVisionStageMatchesTheLibraryPath() async throws {
        guard let path = ProcessInfo.processInfo.environment["POMMIER_VISION_MODEL"] else {
            throw XCTSkip("set POMMIER_VISION_MODEL to a model directory holding the vision tower")
        }
        let model = try ModelFiles(directory: URL(fileURLWithPath: path))
        let tokenizer = try await TextTokenizer.load(model: model)
        let result = try await VisionCheck.run(
            model: model, layers: 0..<4, tokenizer: tokenizer, message: "What is this?",
            images: [try Self.generatedPNG(width: 640, height: 320)], chunkSize: 48)
        // 640×320 keeps its size: 20 × 10 tokens of 32×32 pixels.
        XCTAssertEqual(result.images.map(\.reading.tokens), [200])
        XCTAssertEqual(result.images.map(\.featureWidth), [2048])
        XCTAssertEqual(result.images.map(\.nonFiniteFeatures), [0])
        XCTAssertEqual(result.nonFiniteValues, 0)
        XCTAssertEqual(result.referenceMaxAbsoluteDifference, 0)
        XCTAssertEqual(result.chunkedReferenceMaxAbsoluteDifference, 0)
        XCTAssertGreaterThan(result.textPositionsMaxAbsoluteDifference, 0)
    }

    /// A red disc on white, drawn here.
    static func generatedPNG(width: Int, height: Int) throws -> Data {
        let context = try XCTUnwrap(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.setFillColor(CGColor(red: 0.9, green: 0.1, blue: 0.1, alpha: 1))
        context.fillEllipse(in: CGRect(x: width / 4, y: height / 4, width: width / 2, height: height / 2))
        let data = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, try XCTUnwrap(context.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return data as Data
    }

    func testModelFiles() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try #"{"model_type":"qwen4_moe","eos_token_id":[1,2],"text_config":{"num_hidden_layers":40,"hidden_size":2048,"hc_count":4,"dtype":"bfloat16"}}"#
            .write(to: folder.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try #"{"eos_token_id":[248046,248044]}"#
            .write(to: folder.appendingPathComponent("generation_config.json"), atomically: true, encoding: .utf8)
        let model = try ModelFiles(directory: folder)
        XCTAssertEqual(model.layerCount, 40)
        XCTAssertEqual(model.stateWidth, 8192)
        XCTAssertEqual(model.stateDType, .bfloat16)
        XCTAssertEqual(model.stopTokenIDs, [248046, 248044])
        XCTAssertEqual(model.repo, "qwen4_moe")
        XCTAssertEqual(model.revision.count, 16)
        XCTAssertThrowsError(try model.validate(layers: 38..<41))
        XCTAssertNoThrow(try model.validate(layers: 38..<40))
    }

    func testAccessSummaryRefusesEveryoneByDefault() {
        XCTAssertTrue(AccessPolicy.members([]).summary.contains("refuses every device"))
        XCTAssertFalse(AccessPolicy.members([]).authorizer.authorize(.init("x"), direction: .inbound))
        XCTAssertTrue(AccessPolicy.anyDevice.authorizer.authorize(.init("x"), direction: .inbound))
    }

    func testEngineExecutorHasLargeStack() async throws {
        let executor = makeEngineExecutor()
        defer { executor.shutdown() }
        let size = try await executor.run { Thread.current.stackSize }
        XCTAssertGreaterThanOrEqual(size, engineStackSize)
    }
}
