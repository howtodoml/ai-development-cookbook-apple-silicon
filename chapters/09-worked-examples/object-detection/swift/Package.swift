// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "DetectStream",
    platforms: [.macOS("15.0")],
    targets: [
        .executableTarget(name: "DetectStream", path: "Sources/DetectStream")
    ]
)
