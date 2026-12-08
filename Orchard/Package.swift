// swift-tools-version: 6.2
// The orchard: the real `OrchardController` behind the interface, and the control plane it
// needs between devices (describe, knock and membership, state reports, orchard commands).
//
// Two targets:
// - `PommierOrchard`: control plane, membership, coordination, serving glue. Depends on Core,
//   Mesh, ModelStore and API only, and reaches the engine through small protocols, so it builds
//   and tests with plain `swift test`.
// - `PommierOrchardLive`: the engine side of those protocols (MLX slices, pipeline origin,
//   tokenizer) over PommierRuntime. Build it with xcodebuild (Metal shaders).
import PackageDescription

let package = Package(
    name: "PommierOrchard",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "PommierOrchard", targets: ["PommierOrchard"]),
        .library(name: "PommierOrchardLive", targets: ["PommierOrchardLive"]),
    ],
    dependencies: [
        .package(path: "../Core"),
        .package(path: "../Mesh"),
        .package(path: "../ModelStore"),
        .package(path: "../API"),
        .package(path: "../Runtime"),
    ],
    targets: [
        .target(
            name: "PommierOrchard",
            dependencies: [
                .product(name: "PommierCore", package: "Core"),
                .product(name: "PommierMesh", package: "Mesh"),
                .product(name: "ModelStore", package: "ModelStore"),
                .product(name: "PommierAPI", package: "API"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .target(
            name: "PommierOrchardLive",
            dependencies: [
                "PommierOrchard",
                .product(name: "PommierCore", package: "Core"),
                .product(name: "PommierMesh", package: "Mesh"),
                .product(name: "ModelStore", package: "ModelStore"),
                .product(name: "PommierAPI", package: "API"),
                .product(name: "PommierRuntime", package: "Runtime"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "PommierOrchardTests",
            dependencies: ["PommierOrchard"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
