// swift-tools-version: 6.2
import PackageDescription

// mlx-gemx-swift — NVIDIA GEM-X (NVlabs/GEM-X @ 4aef145) video to body motion, on MLX. Steps 2 to 4 of the port plan
// (AB-P-0022): from a video file to moving joints. The clip writer comes later.
//   • GEMXMotion — plain Swift, no MLX, 64-bit: observations, decoding, the skeleton of a build, the way through the
//     room, the foot step (contacts + inverse kinematics) and step 1's rules (smoothing, path, height)
//   • GEMXNetwork — the 12-layer motion model on MLX
//   • GEMXImages — the 2D-point model and the pose model on MLX: DINOv3 ViT-H/16+ twice, each with its own small head
//   • GEMXVideo — a video file on a 30-a-second timeline, the person found (Apple's Vision) and followed, the cut-outs, and all of it joined
//   • gemx — that on the command line
//   • GEMXConvert — NVIDIA's checkpoint and statistics → safetensors on the user's Mac, never mirrored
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
        .executable(name: "gemx", targets: ["GEMXTool"]),
        .executable(name: "gemx-smoke", targets: ["GEMXSmoke"]),
    ],
    dependencies: [
        .package(url: "https://github.com/xocialize/mlx-swift", "0.33.2" ..< "0.34.0"),
    ],
    targets: [
        .target(name: "TorchCheckpoint", exclude: ["LICENSE-MIT"]),
        .target(name: "GEMXMotion"),
        .target(name: "GEMXConvert", dependencies: ["TorchCheckpoint"]),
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
        .executableTarget(name: "GEMXTool", dependencies: ["GEMXVideo"], path: "Sources/Tool", swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(
            name: "GEMXSmoke",
            dependencies: [
                "GEMXMotion", "GEMXNetwork", "GEMXImages", "GEMXVideo", "GEMXConvert", "TorchCheckpoint",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Sources/Smoke",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(name: "GEMXMotionTests", dependencies: ["GEMXMotion"]),
        .testTarget(name: "GEMXVideoTests", dependencies: ["GEMXVideo", "GEMXMotion"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
