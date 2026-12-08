// swift-tools-version: 6.0
import PackageDescription

// Networking and placement layer of Pommier: chip table, placement planner, wire protocol,
// N-stage pipeline over Network.framework, Bonjour discovery. The model computation itself sits
// behind the `StageRunner` protocol, so this package builds and tests with plain SwiftPM.
let package = Package(
    name: "PommierMesh",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [.library(name: "PommierMesh", targets: ["PommierMesh"])],
    dependencies: [.package(path: "../Core")],
    targets: [
        .target(
            name: "PommierMesh",
            dependencies: [.product(name: "PommierCore", package: "Core")]),
        .testTarget(name: "PommierMeshTests", dependencies: ["PommierMesh"]),
    ],
    swiftLanguageModes: [.v5]
)
