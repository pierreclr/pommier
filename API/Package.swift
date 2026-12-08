// swift-tools-version: 6.0
import PackageDescription

// Local HTTP API of Pommier: OpenAI-compatible and Ollama-compatible endpoints, the chat
// template, and a built-in test page. Token generation and tokenization sit behind protocols
// (`TextGenerating`, `Tokenizing`), so this package depends on Apple frameworks only.
let package = Package(
    name: "PommierAPI",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "PommierAPI", targets: ["PommierAPI"]),
        .executable(name: "pommier-api-demo", targets: ["pommier-api-demo"]),
    ],
    targets: [
        .target(name: "PommierAPI"),
        .executableTarget(name: "pommier-api-demo", dependencies: ["PommierAPI"]),
        .testTarget(name: "PommierAPITests", dependencies: ["PommierAPI"]),
    ],
    swiftLanguageModes: [.v5]
)
