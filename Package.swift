// swift-tools-version: 6.2
import PackageDescription

// mlx-gemx-swift — NVIDIA GEM-X (NVlabs/GEM-X @ 4aef145) video to body motion, on MLX. Steps 2 to 5 of the port plan
// (AB-P-0022): from a video file to a .vrma clip.
//   • GEMXMotion — plain Swift, no MLX, 64-bit: observations, decoding, the skeleton of a build, the way through the
//     room, the foot step (contacts + inverse kinematics) step 1's rules (smoothing, path, height), and the .vrma clip
//   • GEMXNetwork — the 12-layer motion model on MLX
//   • GEMXImages — the 2D-point model and the pose model on MLX: DINOv3 ViT-H/16+ twice, each with its own small head
//   • GEMXVideo — a video file on a 30-a-second timeline, the person found (Apple's Vision) and followed, the cut-outs, and all of it joined
//   • gemx — that on the command line
//   • GEMXConvert — NVIDIA's files → safetensors on the user's Mac, checked and in 16 bits, never mirrored
//   • MLXGEMX — the MLXEngine package: fetches, converts, reports progress, can be cancelled. A stand-in on `videoAnalysis` until
//     the engine has a capability for motion (step 7 of the plan)
//   • TorchCheckpoint — reads `.ckpt` files as data; our own code (MIT or Apache-2.0), also in mlx-flito-swift
//   • gemx-smoke — the parity gates against results of NVIDIA's own code (Tools/dump.py)
let package = Package(
    name: "mlx-gemx-swift",
    platforms: [.macOS(.v26)],
    products: [
        .library(name: "GEMXMotion", targets: ["GEMXMotion"]),
        .library(name: "GEMXNetwork", targets: ["GEMXNetwork"]),
        .library(name: "GEMXImages", targets: ["GEMXImages"]),
        .library(name: "GEMXConvert", targets: ["GEMXConvert"]),
        .library(name: "GEMXVideo", targets: ["GEMXVideo"]),
        .library(name: "MLXGEMX", targets: ["MLXGEMX"]),
        .executable(name: "gemx", targets: ["GEMXTool"]),
        .executable(name: "gemx-smoke", targets: ["GEMXSmoke"]),
    ],
    dependencies: [
        .package(url: "https://github.com/xocialize/mlx-swift", "0.33.2" ..< "0.34.0"),
        .package(url: "https://github.com/xocialize/mlx-engine-swift", from: "0.87.0"),
    ],
    targets: [
        .target(name: "TorchCheckpoint", exclude: ["LICENSE-MIT"]),
        .target(name: "GEMXMotion"),
        .target(name: "GEMXConvert", dependencies: ["TorchCheckpoint"], resources: [.copy("Resources/skeleton.safetensors")]),
        .target(
            name: "GEMXNetwork",
            dependencies: [
                "GEMXMotion",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .target(
            name: "GEMXImages",
            dependencies: [
                "GEMXMotion",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .target(
            name: "GEMXVideo",
            dependencies: ["GEMXMotion", "GEMXNetwork", "GEMXImages", "TorchCheckpoint", .product(name: "MLX", package: "mlx-swift")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .target(
            name: "MLXGEMX",
            dependencies: ["GEMXVideo", "GEMXMotion", "GEMXConvert", .product(name: "MLXToolKit", package: "mlx-engine-swift"), .product(name: "MLX", package: "mlx-swift")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(name: "GEMXTool", dependencies: ["GEMXVideo"], path: "Sources/Tool", swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(
            name: "GEMXSmoke",
            dependencies: [
                "GEMXMotion", "GEMXNetwork", "GEMXImages", "GEMXVideo", "GEMXConvert", "MLXGEMX", "TorchCheckpoint",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
            ],
            path: "Sources/Smoke",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(name: "GEMXMotionTests", dependencies: ["GEMXMotion"]),
        .testTarget(name: "GEMXVideoTests", dependencies: ["GEMXVideo", "GEMXMotion"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(
            name: "MLXGEMXTests",
            dependencies: ["MLXGEMX", "GEMXConvert", "TorchCheckpoint", .product(name: "MLXToolKit", package: "mlx-engine-swift"), .product(name: "MLXServeCore", package: "mlx-engine-swift"), .product(name: "MLXServeConformance", package: "mlx-engine-swift")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
