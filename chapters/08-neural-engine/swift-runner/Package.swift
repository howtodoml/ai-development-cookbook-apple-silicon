// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "RunEmbedder",
    platforms: [.macOS("27.0")],
    targets: [
        .executableTarget(name: "RunEmbedder", path: "Sources/RunEmbedder")
    ]
)
