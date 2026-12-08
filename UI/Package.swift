// swift-tools-version: 6.0
import PackageDescription

// The interface of Pommier: SwiftUI views for Mac and iPad that render an `OrchardSnapshot`
// and act only through the `OrchardController` protocol of PommierCore.
let package = Package(
    name: "PommierUI",
    defaultLocalization: "en",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "PommierUI", targets: ["PommierUI"]),
        .executable(name: "PommierUIDemo", targets: ["PommierUIDemo"]),
    ],
    dependencies: [.package(path: "../Core")],
    targets: [
        .target(
            name: "PommierUI",
            dependencies: [.product(name: "PommierCore", package: "Core")],
            resources: [.process("Resources")]
        ),
        // macOS-only demo: opens the interface on mock data, or renders screenshots offscreen.
        .executableTarget(name: "PommierUIDemo", dependencies: ["PommierUI"]),
        .testTarget(name: "PommierUITests", dependencies: ["PommierUI"]),
    ],
    swiftLanguageModes: [.v5]
)
