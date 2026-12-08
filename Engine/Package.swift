// swift-tools-version: 6.2
// Pommier's engine: one slice of a model's layers, run with MLX on this device.
// Build with xcodebuild (MLX's Metal shaders are not compiled by `swift build`).
// Dependencies: run `./fetch-deps.sh` first.
import PackageDescription

let package = Package(
    name: "PommierEngine",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "PommierEngine", type: .static, targets: ["PommierEngine"])
    ],
    dependencies: [
        .package(path: ".deps/mlx-swift-lm", traits: [])
    ],
    targets: [
        .target(
            name: "PommierEngine",
            dependencies: [
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        )
    ]
)
