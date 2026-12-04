// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Rockbot",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "Rockbot", targets: ["Rockbot"]),
        .library(name: "RockbotKit", targets: ["RockbotKit"]),
    ],
    targets: [
        // The data layer: the server protocol, teleop, episodes and runs. It has no UI, so the tests can cover it.
        .target(name: "RockbotKit"),
        // The Mac app.
        .executableTarget(name: "Rockbot", dependencies: ["RockbotKit"]),
        .testTarget(name: "RockbotKitTests", dependencies: ["RockbotKit"]),
    ],
    swiftLanguageModes: [.v5]
)
