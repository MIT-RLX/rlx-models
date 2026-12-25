// swift-tools-version:5.10
// Swift wrapper over rlx-speech-ffi: speech recognition and synthesis on the device.
// Build the binary first: crates/rlx-speech-ffi/scripts/build-xcframework.sh
import PackageDescription

let package = Package(
    name: "RlxSpeech",
    platforms: [.iOS(.v15), .macOS(.v12)],
    products: [
        .library(name: "RlxSpeech", targets: ["RlxSpeech"]),
    ],
    targets: [
        .binaryTarget(name: "RlxSpeechFFI", path: "RlxSpeechFFI.xcframework"),
        .target(
            name: "RlxSpeech",
            dependencies: ["RlxSpeechFFI"],
            // All but Accelerate and c++ are for the `metal` and `coreml` features: a static
            // library cannot name the frameworks it needs.
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("CoreML"),
                .linkedFramework("Foundation"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
                .linkedFramework("MetalPerformanceShadersGraph"),
                .linkedLibrary("c++"),
                .linkedLibrary("objc"),
            ]
        ),
    ]
)
