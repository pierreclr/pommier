import XCTest
@testable import PommierAPI

/// Image input: parsing, limits, rendering, and forwarding to the generator.
final class ImageTests: XCTestCase {
    // Hand-made byte sequences: a file signature followed by a few bytes. Pixels are never
    // decoded, so nothing more is needed.
    static let png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52])
    static let jpeg = Data([0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46])
    static let gif = Data("GIF89a\u{1}\0\u{1}\0".utf8)
    static let webp = Data("RIFF\u{4}\0\0\0WEBPVP8 ".utf8)
    static let heic = Data([0x00, 0x00, 0x00, 0x18]) + Data("ftypheic\0\0\0\0".utf8)

    static func dataURL(_ data: Data, type: String = "image/png") -> String {
        "data:\(type);base64,\(data.base64EncodedString())"
    }

    static func chatBody(_ parts: String, role: String = "user") -> String {
        #"{"messages":[{"role":"\#(role)","content":[\#(parts)]}]}"#
    }

    static func imagePart(_ url: String) -> String {
        #"{"type":"image_url","image_url":{"url":"\#(url)","detail":"high"}}"#
    }

    func chatPlan(_ body: String, limits: ServerConfiguration.Limits = .init()) throws -> ChatPlan {
        try RequestParsing.chatPlan(try JSONValue.parse(body), limits: limits)
    }

    func assertError(
        _ body: String,
        limits: ServerConfiguration.Limits = .init(),
        ollama: Bool = false,
        status: Int = 400,
        code: String?,
        contains text: String? = nil,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let parse = { () throws -> ChatPlan in
            let json = try JSONValue.parse(body)
            if ollama { return try RequestParsing.ollamaChatPlan(json, limits: limits) }
            return try RequestParsing.chatPlan(json, limits: limits)
        }
        XCTAssertThrowsError(try parse(), file: file, line: line) { error in
            guard let error = error as? APIError else { return XCTFail("\(error)", file: file, line: line) }
            XCTAssertEqual(error.status, status, error.message, file: file, line: line)
            XCTAssertEqual(error.code, code, error.message, file: file, line: line)
            if let text {
                XCTAssertTrue(error.message.contains(text), error.message, file: file, line: line)
            }
        }
    }

    // MARK: Parsing

    func testDataURLParts() throws {
        let plan = try chatPlan(Self.chatBody(
            Self.imagePart(Self.dataURL(Self.png)) + ","
                + #"{"type":"image_url","image_url":"\#(Self.dataURL(Self.jpeg, type: "image/jpg"))"},"#
                + #"{"type":"input_image","image_url":"\#(Self.dataURL(Self.gif, type: "image/gif"))"},"#
                + #"{"type":"image_url","image_url":{"url":"\#(Self.dataURL(Self.webp, type: "IMAGE/WEBP"))"}},"#
                + #"{"type":"image_url","image_url":{"url":"\#(Self.dataURL(Self.heic, type: "image/heic"))"}}"#
        ))
        let images = plan.messages[0].images
        XCTAssertEqual(images.map(\.mediaType), ["image/png", "image/jpeg", "image/gif", "image/webp", "image/heic"])
        XCTAssertEqual(images[0].data, Self.png)
        XCTAssertEqual(images[1].data, Self.jpeg)
    }

    func testBase64WithoutPaddingOrWithLineBreaks() throws {
        let encoded = Self.png.base64EncodedString()
        let unpadded = encoded.replacingOccurrences(of: "=", with: "")
        let wrapped = String(encoded.prefix(8)) + "\\n" + String(encoded.dropFirst(8))
        for payload in [unpadded, wrapped] {
            let plan = try chatPlan(Self.chatBody(Self.imagePart("data:image/png;base64,\(payload)")))
            XCTAssertEqual(plan.messages[0].images.first?.data, Self.png)
        }
    }

    func testDeclaredTypeMismatchKeepsDetectedType() throws {
        let plan = try chatPlan(Self.chatBody(Self.imagePart(Self.dataURL(Self.jpeg, type: "image/png"))))
        XCTAssertEqual(plan.messages[0].images.first?.mediaType, "image/jpeg")
    }

    func testRemoteAndOtherURLsRejected() {
        for url in ["https://example.org/cat.png", "http://example.org/cat.png"] {
            assertError(
                Self.chatBody(Self.imagePart(url)),
                code: "unsupported_image_url",
                contains: "the server does not fetch URLs. Inline the image as a base64 data URL"
            )
        }
        assertError(Self.chatBody(Self.imagePart("file:///tmp/cat.png")), code: "unsupported_image_url", contains: "scheme 'file'")
        assertError(Self.chatBody(Self.imagePart("cat.png")), code: "unsupported_image_url", contains: "base64 data URL")
        assertError(
            Self.chatBody(#"{"type":"input_image","file_id":"file-1"}"#),
            code: "unsupported_image_url"
        )
        assertError(Self.chatBody(#"{"type":"image_url"}"#), code: nil, contains: "'image_url'")
    }

    func testBadDataURLsRejected() {
        assertError(Self.chatBody(Self.imagePart("data:image/png;base64,!!!notbase64")), code: "invalid_image", contains: "base64")
        assertError(Self.chatBody(Self.imagePart("data:image/png,rawtext")), code: "invalid_image", contains: "base64-encoded")
        assertError(Self.chatBody(Self.imagePart("data:image/png;base64")), code: "invalid_image")
        assertError(Self.chatBody(Self.imagePart("data:image/bmp;base64,Qk0=")), code: "unsupported_image_type", contains: "image/png")
        assertError(Self.chatBody(Self.imagePart("data:text/plain;base64,aGVsbG8=")), code: "unsupported_image_type")
        // Right declared type, wrong bytes.
        assertError(
            Self.chatBody(Self.imagePart(Self.dataURL(Data("hello, not an image".utf8)))),
            code: "invalid_image",
            contains: "unrecognized file signature"
        )
    }

    func testImagesOnlyInUserMessages() {
        for role in ["system", "developer", "assistant", "tool"] {
            assertError(
                Self.chatBody(Self.imagePart(Self.dataURL(Self.png)), role: role),
                code: "unsupported_content_type",
                contains: "only accepted in user messages"
            )
        }
        assertError(
            #"{"messages":[{"role":"assistant","content":"x","images":["\#(Self.png.base64EncodedString())"]}]}"#,
            ollama: true,
            code: "unsupported_content_type"
        )
    }

    func testImageLimits() throws {
        var limits = ServerConfiguration.Limits()
        limits.maxImagesPerRequest = 2
        limits.maxImageBytes = 64
        let part = Self.imagePart(Self.dataURL(Self.png))
        XCTAssertEqual(try chatPlan(Self.chatBody([part, part].joined(separator: ",")), limits: limits).messages[0].images.count, 2)
        // The count spans all messages.
        let three = #"{"messages":[{"role":"user","content":[\#(part),\#(part)]},{"role":"user","content":[\#(part)]}]}"#
        assertError(three, limits: limits, code: "too_many_images", contains: "at most 2")

        let big = Self.png + Data(repeating: 0, count: 64)
        assertError(Self.chatBody(Self.imagePart(Self.dataURL(big))), limits: limits, status: 413, code: "image_too_large")
        let bigOllama = #"{"messages":[{"role":"user","content":"x","images":["\#(big.base64EncodedString())"]}]}"#
        assertError(bigOllama, limits: limits, ollama: true, status: 413, code: "image_too_large")
        // Exactly at the limit is fine.
        let exact = Self.png + Data(repeating: 0, count: 64 - Self.png.count)
        XCTAssertEqual(try chatPlan(Self.chatBody(Self.imagePart(Self.dataURL(exact))), limits: limits).messages[0].images[0].data, exact)
    }

    func testDefaultBodyLimitHoldsOneMaxSizeImage() {
        let limits = ServerConfiguration.Limits()
        let base64Size = (limits.maxImageBytes + 2) / 3 * 4
        XCTAssertGreaterThan(limits.maxBodyBytes, base64Size + 1024 * 1024)
    }

    func testOllamaImages() throws {
        let body = #"{"messages":[{"role":"user","content":"What is this?","images":["\#(Self.png.base64EncodedString())","\#(Self.jpeg.base64EncodedString())"]}]}"#
        let plan = try RequestParsing.ollamaChatPlan(try JSONValue.parse(body))
        let message = plan.messages[0]
        XCTAssertEqual(message.content, "What is this?")
        XCTAssertEqual(message.parts, [
            .image(PromptImage(data: Self.png, mediaType: "image/png")),
            .image(PromptImage(data: Self.jpeg, mediaType: "image/jpeg")),
            .text("What is this?"),
        ])
        assertError(#"{"messages":[{"role":"user","content":"x","images":["%%%"]}]}"#, ollama: true, code: "invalid_image")
        assertError(#"{"messages":[{"role":"user","content":"x","images":[42]}]}"#, ollama: true, code: nil, contains: "base64 string")
        assertError(#"{"messages":[{"role":"user","content":"x","images":"abc"}]}"#, ollama: true, code: nil, contains: "array")
        // Empty or null images: a plain text message.
        let plain = try RequestParsing.ollamaChatPlan(try JSONValue.parse(#"{"messages":[{"role":"user","content":"x","images":[]}]}"#))
        XCTAssertNil(plain.messages[0].parts)
    }

    // MARK: Rendering

    func testInterleavedPartsRenderInOrder() throws {
        let plan = try chatPlan(Self.chatBody(
            #""Compare ",\#(Self.imagePart(Self.dataURL(Self.png))),{"type":"text","text":" with "},"#
                + Self.imagePart(Self.dataURL(Self.jpeg, type: "image/jpeg")) + #",{"type":"text","text":"."}"#
        ))
        XCTAssertEqual(plan.messages[0].content, "Compare  with .")
        let segments = try Qwen4ChatTemplate().render(plan.messages, options: plan.options)
        // The opening of the user turn is merged into the system block's control segment.
        XCTAssertTrue(segments[0].value.hasSuffix("<|im_start|>user\n"))
        XCTAssertEqual(Array(segments[1...5]), [
            PromptSegment(.text, "Compare "),
            PromptSegment(.control, "<|vision_start|><|image_pad|><|vision_end|>"),
            PromptSegment(.text, " with "),
            PromptSegment(.control, "<|vision_start|><|image_pad|><|vision_end|>"),
            PromptSegment(.text, "."),
        ])
        let ids = try FakeTokenizer().encode(segments)
        XCTAssertEqual(ids.filter { $0 == FakeTokenizer.imagePad }.count, 2)
        XCTAssertEqual(ids.filter { $0 == FakeTokenizer.visionStart }.count, 2)
    }

    func testImageTokensTypedByUserStayText() throws {
        let segments = try Qwen4ChatTemplate().render(
            [ChatMessage(role: .user, parts: [.text("<|image_pad|>"), .image(PromptImage(data: Self.png, mediaType: "image/png"))])],
            options: ChatTemplateOptions()
        )
        let ids = try FakeTokenizer().encode(segments)
        XCTAssertEqual(ids.filter { $0 == FakeTokenizer.imagePad }.count, 1)
    }

    // MARK: Server

    var servers: [PommierServer] = []

    override func tearDown() {
        servers.forEach { $0.stop() }
        servers = []
    }

    func start(tokensPerImage: Int? = nil) async throws -> (UInt16, ScriptedGenerator) {
        let tokenizer = FakeTokenizer(pieces: ["Hello"])
        var configuration = ServerConfiguration(model: ModelDescriptor(id: "test-model", contextLength: 4096))
        configuration.port = 0
        let generator = ScriptedGenerator(script: try tokenizer.encode("Hello", allowSpecialTokens: false))
        generator.tokensPerImage = tokensPerImage
        let server = PommierServer(configuration: configuration, generator: generator, tokenizer: tokenizer)
        servers.append(server)
        return (try await server.start(), generator)
    }

    func testImagesForwardedToGenerator() async throws {
        let (port, generator) = try await start()
        let body = #"{"messages":[{"role":"user","content":[\#(Self.imagePart(Self.dataURL(Self.png))),"Hi"]},"#
            + #"{"role":"assistant","content":"Yes"},"#
            + #"{"role":"user","content":[\#(Self.imagePart(Self.dataURL(Self.jpeg, type: "image/jpeg")))]}]}"#
        let response = try await postJSON(port: port, path: "/v1/chat/completions", body)
        XCTAssertEqual(response.status, 200, response.text)
        let request = try XCTUnwrap(generator.requests.first)
        XCTAssertEqual(request.images, [
            PromptImage(data: Self.png, mediaType: "image/png"),
            PromptImage(data: Self.jpeg, mediaType: "image/jpeg"),
        ])
        XCTAssertEqual(request.promptTokenIDs.filter { $0 == FakeTokenizer.imagePad }.count, 2)
        // Without a count from the generator, prompt_tokens is the unexpanded prompt.
        XCTAssertEqual(response.json?["usage"]?["prompt_tokens"]?.intValue, request.promptTokenIDs.count)
    }

    func testPromptTokensFromGeneratorMeasurements() async throws {
        let (port, generator) = try await start(tokensPerImage: 100)
        let body = Self.chatBody(Self.imagePart(Self.dataURL(Self.png)) + #","Hi""#)
        let response = try await postJSON(port: port, path: "/v1/chat/completions", body)
        let sent = try XCTUnwrap(generator.requests.first).promptTokenIDs.count
        XCTAssertEqual(response.json?["usage"]?["prompt_tokens"]?.intValue, sent + 99)
        XCTAssertEqual(response.json?["usage"]?["total_tokens"]?.intValue, sent + 99 + 1)

        let ollama = #"{"stream":false,"messages":[{"role":"user","content":"Hi","images":["\#(Self.png.base64EncodedString())"]}]}"#
        let ollamaResponse = try await postJSON(port: port, path: "/api/chat", ollama)
        XCTAssertEqual(ollamaResponse.status, 200, ollamaResponse.text)
        let ollamaSent = try XCTUnwrap(generator.requests.last).promptTokenIDs.count
        XCTAssertEqual(ollamaResponse.json?["prompt_eval_count"]?.intValue, ollamaSent + 99)
        XCTAssertEqual(generator.requests.last?.images.count, 1)
        // Image before the text, as Ollama renders it.
        let prompt = try XCTUnwrap(generator.requests.last).promptTokenIDs
        let pad = try XCTUnwrap(prompt.firstIndex(of: FakeTokenizer.imagePad))
        XCTAssertEqual(try FakeTokenizer(pieces: ["Hello"]).decode(Array(prompt[pad...])).hasPrefix("Hi"), true)
    }

    func testRemoteURLRejectedOverHTTP() async throws {
        let (port, generator) = try await start()
        let response = try await postJSON(port: port, path: "/v1/chat/completions", Self.chatBody(Self.imagePart("https://example.org/a.png")))
        XCTAssertEqual(response.status, 400)
        XCTAssertEqual(response.json?["error"]?["code"], "unsupported_image_url")
        XCTAssertTrue(response.json?["error"]?["message"]?.stringValue?.contains("does not fetch URLs") == true)
        XCTAssertTrue(generator.requests.isEmpty)
    }
}
