// swift-tools-version: 6.0
import PackageDescription

// Shared vocabulary of Pommier: plain value types and the controller protocol every other
// module (Mesh, API, UI, App) agrees on. No dependencies, no I/O.
let package = Package(
    name: "PommierCore",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [.library(name: "PommierCore", targets: ["PommierCore"])],
    targets: [
        .target(name: "PommierCore"),
        .testTarget(name: "PommierCoreTests", dependencies: ["PommierCore"]),
    ],
    swiftLanguageModes: [.v5]
)
