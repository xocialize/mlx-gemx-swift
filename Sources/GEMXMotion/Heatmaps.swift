import Foundation

/// From the 2D-point model's 77 maps to points in the picture (gem/common/pose2d/native77.py).
public enum Heatmaps {
    public static let width = 48, height = 64

    /// Which joint each one becomes in a mirrored picture.
    public static let mirrored: [Int] = {
        var m = Array(0 ..< Joints.count)
        for (a, b) in [(9, 10)] + (11 ..< 39).map({ ($0, $0 + 28) }) + (67 ..< 72).map({ ($0, $0 + 5) }) { m[a] = b; m[b] = a }
        return m
    }()

    /// `maps`: frames x 77 x 64 x 48. `boxes`: middle x, middle y, size. Gives x, y and the map's highest value. The
    /// highest cell, then a quarter of a cell towards the higher neighbour: both are yes/nos, so this stays in 32 bits
    /// and in NVIDIA's order.
    public static func points(_ maps: [Float], boxes: [Float]) -> [Float] {
        let cells = width * height, frames = boxes.count / 3
        precondition(maps.count == frames * Joints.count * cells)
        var out = [Float](repeating: 0, count: frames * Joints.count * 3)
        maps.withUnsafeBufferPointer { m in
            for t in 0 ..< frames {
                let size = boxes[3 * t + 2], sx = size * 24 / 32 / 200, sy = size / 200
                for j in 0 ..< Joints.count {
                    let at = (t * Joints.count + j) * cells
                    var top = 0
                    for i in 1 ..< cells where m[at + i] > m[at + top] { top = i }
                    let (ix, iy) = (top % width, top / width)
                    var x = Float(ix), y = Float(iy)
                    if ix > 1, ix < width - 1 { x += 0.25 * sign(m[at + top + 1] - m[at + top - 1]) }
                    if iy > 1, iy < height - 1 { y += 0.25 * sign(m[at + top + width] - m[at + top - width]) }
                    let o = 3 * (t * Joints.count + j)
                    out[o] = x / Float(width - 1) * (sx * 200) + boxes[3 * t] - sx * 100
                    out[o + 1] = y / Float(height - 1) * (sy * 200) + boxes[3 * t + 1] - sy * 100
                    out[o + 2] = m[at + top]
                }
            }
        }
        return out
    }

    static func sign(_ v: Float) -> Float { v > 0 ? 1 : v < 0 ? -1 : 0 }
}
