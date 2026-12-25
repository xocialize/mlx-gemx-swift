/// The square round the person that both image models look at: middle x, middle y, size. Step 1's rule for following somebody.
public enum Square {
    /// Round a box (left, top, right, bottom), `k` times its height or 4/3 of its width.
    public static func round<T: BinaryFloatingPoint>(_ b: [T], times k: T) -> [Float] {
        [Float((b[0] + b[2]) / 2), Float((b[1] + b[3]) / 2), Float(max(b[3] - b[1], (b[2] - b[0]) / 0.75) * k)]
    }

    /// Round 77 points (x, y, how sure), leaving out the unsure ones unless hardly any are sure.
    public static func round(points p: ArraySlice<Float>) -> [Float] {
        let all = stride(from: p.startIndex, to: p.endIndex, by: 3), sure = all.filter { p[$0 + 2] > 0.3 }, used = sure.count > 8 ? sure : Array(all)
        let x = used.map { p[$0] }, y = used.map { p[$0 + 1] }
        return round([x.min()!, y.min()!, x.max()!, y.max()!], times: 1.5)
    }

    /// Each frame's square averaged with two on either side.
    public static func smoothed(_ s: [Float]) -> [Float] {
        let n = s.count / 3
        return (0 ..< n).flatMap { t in (0 ..< 3).map { k in (t - 2 ... t + 2).reduce(Float(0)) { $0 + s[3 * min(max($1, 0), n - 1) + k] } / 5 } }
    }
}
