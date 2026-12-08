import Foundation
import PommierAPI

// Serves the Pommier API with a fake generator that streams a canned text, so the server can
// be tried with curl and a browser without any model.
//
//   swift run pommier-api-demo [--port 11435] [--delay-ms 40] [--lan] [--api-key KEY]
//                              [--allow-origin https://example.org] [--no-page]

let cannedAnswer = """
Pommier pools the memory of your Apple devices to run one large model, split by layers \
across them. This answer is canned: the demo server has no model.

```swift
let orchard = ["Mac", "iPad"]
print(orchard.joined(separator: " + "))
```

Accents and emoji survive token boundaries: café, crème brûlée, 🍎.
"""

let cannedReasoning = "The demo has no model, so this reasoning is canned too. "

var arguments = Array(CommandLine.arguments.dropFirst())
func value(after flag: String) -> String? {
    guard let index = arguments.firstIndex(of: flag), index + 1 < arguments.count else { return nil }
    return arguments[index + 1]
}

var configuration = ServerConfiguration(model: ModelDescriptor(
    id: "pommier-demo",
    family: "qwen4",
    parameterSize: "0B",
    quantization: "none",
    contextLength: 32768
))
if let port = value(after: "--port").flatMap(UInt16.init) { configuration.port = port }
if arguments.contains("--lan") { configuration.binding = .localNetwork }
if let key = value(after: "--api-key") { configuration.apiKey = key }
if let origin = value(after: "--allow-origin") { configuration.allowedOrigins = [origin] }
if arguments.contains("--no-page") { configuration.testPageEnabled = false }
let delayMilliseconds = value(after: "--delay-ms").flatMap(Int.init) ?? 40

/// Streams the canned answer; when the prompt asks for reasoning (it does not end with an
/// empty think block), streams a canned reasoning first.
struct DemoGenerator: TextGenerating {
    let tokenizer: FakeTokenizer
    let delay: Duration

    func generate(_ request: GenerationRequest) -> AsyncThrowingStream<GenerationEvent, Error> {
        let closedThink = (try? tokenizer.encode("<think></think>", allowSpecialTokens: true)) ?? []
        let reasoningOff = request.promptTokenIDs.suffix(closedThink.count) == closedThink[...]
        let text = reasoningOff ? cannedAnswer : cannedReasoning + "</think>\n\n" + cannedAnswer
        let generator = ScriptedGenerator(text: text, tokenizer: tokenizer, delay: delay, promptReadDelay: delay * 3)
        return generator.generate(request)
    }
}

let tokenizer = FakeTokenizer(pieces: (FakeTokenizer.wordPieces(of: cannedReasoning) + FakeTokenizer.wordPieces(of: cannedAnswer)).filter { piece in
    // Keep accented words and emoji as bytes, so the multi-byte path is exercised.
    piece.utf8.count == piece.count
})
let server = PommierServer(
    configuration: configuration,
    generator: DemoGenerator(tokenizer: tokenizer, delay: .milliseconds(delayMilliseconds)),
    tokenizer: tokenizer,
    log: { line in print(line) }
)

let port = try await server.start()
let host = configuration.binding == .loopback ? "127.0.0.1" : "0.0.0.0"
print("Pommier demo API listening on http://\(host):\(port)/ (fake generator, \(delayMilliseconds) ms per token)")
setvbuf(stdout, nil, _IOLBF, 0)

signal(SIGINT, SIG_IGN)
signal(SIGTERM, SIG_IGN)
let stopSources = [SIGINT, SIGTERM].map { signalNumber -> DispatchSourceSignal in
    let source = DispatchSource.makeSignalSource(signal: signalNumber, queue: .main)
    source.setEventHandler {
        server.stop()
        print("stopped")
        exit(0)
    }
    source.resume()
    return source
}
_ = stopSources
while true {
    try await Task.sleep(for: .seconds(3600))
}
