// swift-tools-version: 6.2
// Pommier's runtime: plugs the MLX engine into the mesh. A real `StageRunner` over
// `PommierEngine.Stage`, the tokenizer and prompt, chunked prompt reading, the node service
// shared by the command-line tool and the iPad app, route resolution and keep-awake.
//
// Build with xcodebuild (MLX's Metal shaders are not compiled by `swift build`).
// Dependencies: run `../Engine/fetch-deps.sh` first.
import PackageDescription

let package = Package(
    name: "PommierRuntime",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "PommierRuntime", targets: ["PommierRuntime"])
    ],
    dependencies: [
        .package(path: "../Core"),
        .package(path: "../Engine"),
        .package(path: "../Mesh"),
        // The same checkout the engine uses, for MLXLMCommon's `Tokenizer` protocol.
        .package(path: "../Engine/.deps/mlx-swift-lm", traits: []),
        // mlx-swift-lm ships the tokenizer protocol only; this is the implementation it documents.
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
    ],
    targets: [
        .target(
            name: "PommierRuntime",
            dependencies: [
                .product(name: "PommierCore", package: "Core"),
                .product(name: "PommierEngine", package: "Engine"),
                .product(name: "PommierMesh", package: "Mesh"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "PommierRuntimeTests",
            dependencies: ["PommierRuntime"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
