// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "ModelStore",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "ModelStore", targets: ["ModelStore"])
    ],
    dependencies: [
        .package(path: "../Core")
    ],
    targets: [
        .target(name: "ModelStore", dependencies: [.product(name: "PommierCore", package: "Core")]),
        .testTarget(name: "ModelStoreTests", dependencies: ["ModelStore"]),
    ],
    swiftLanguageModes: [.v5]
)
