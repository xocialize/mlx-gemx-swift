import CoreVideo
import GEMXMotion

/// The square round the person, scaled to what each image model reads. Plain bilinear sampling with black outside the picture; OpenCV, which
/// NVIDIA uses, rounds on top of that, and leaving the rounding out changed the joints of six films by 0.04 cm on average (step 1).
public enum CutOut {
    static let mean: [Float] = [0.485, 0.456, 0.406], spread: [Float] = [0.229, 0.224, 0.225]

    /// 3 x 256 x 192 for the 2D points: the square's edges fall on the middle of the first and last of 256 pixels, and the middle 192 columns are kept.
    public static func points(_ p: CVPixelBuffer, box: ArraySlice<Float>) -> [Float] { sample(p, box, step: 255, columns: 32 ..< 224) }
    /// 3 x 256 x 256 for the pose features: the square is 256 pixels wide.
    public static func pose(_ p: CVPixelBuffer, box: ArraySlice<Float>) -> [Float] { sample(p, box, step: 256, columns: 0 ..< 256) }

    static func sample(_ p: CVPixelBuffer, _ box: ArraySlice<Float>, step parts: Double, columns: Range<Int>) -> [Float] {
        precondition(CVPixelBufferGetPixelFormatType(p) == kCVPixelFormatType_32BGRA && box.count == 3)
        let b = box.map(Double.init), step = b[2] / parts, x0 = b[0] - b[2] / 2, y0 = b[1] - b[2] / 2, w = columns.count, rows = 256
        let W = CVPixelBufferGetWidth(p), H = CVPixelBufferGetHeight(p), stride = CVPixelBufferGetBytesPerRow(p)
        CVPixelBufferLockBaseAddress(p, .readOnly); defer { CVPixelBufferUnlockBaseAddress(p, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(p)!.assumingMemoryBound(to: UInt8.self)
        let across = columns.map { c -> (Int, Double) in let x = x0 + Double(c) * step, i = x.rounded(.down); return (Int(i), x - i) }
        return [Float](unsafeUninitializedCapacity: 3 * rows * w) { out, count in
            for r in 0 ..< rows {
                let y = y0 + Double(r) * step, i = y.rounded(.down), fy = y - i, top = Int(i)
                let up = top >= 0 && top < H ? base + top * stride : nil, down = top + 1 >= 0 && top + 1 < H ? base + (top + 1) * stride : nil
                for (c, (left, fx)) in across.enumerated() {
                    let l = left >= 0 && left < W, m = left + 1 >= 0 && left + 1 < W
                    for k in 0 ..< 3 {
                        func at(_ row: UnsafePointer<UInt8>?, _ ok: Bool, _ x: Int) -> Double { ok ? row.map { Double($0[4 * x + 2 - k]) } ?? 0 : 0 }  // stored blue first
                        let v = (at(up, l, left) * (1 - fx) + at(up, m, left + 1) * fx) * (1 - fy) + (at(down, l, left) * (1 - fx) + at(down, m, left + 1) * fx) * fy
                        out[(k * rows + r) * w + c] = (Float(v) / 255 - mean[k]) / spread[k]
                    }
                }
            }
            count = 3 * rows * w
        }
    }
}
