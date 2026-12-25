import Foundation

/// Smoothing over a whole clip with a bell curve that looks both ways, so nothing lags. The first and last values are
/// repeated past the ends. The same as SciPy's `gaussian_filter1d(mode: "nearest")`.
public struct BellCurve: Sendable {
    let weights: [Double]
    let reach: Int

    /// `single`: GEM-X rounds the weights to 32 bits; step 1's rules did not.
    public init(frames sigma: Double, single: Bool = false) {
        reach = Int(4 * sigma + 0.5)
        let w = (-reach ... reach).map { exp(-0.5 * Double($0 * $0) / (sigma * sigma)) }, sum = w.reduce(0, +)
        weights = w.map { single ? Double(Float($0 / sum)) : $0 / sum }
    }

    public func callAsFunction(_ x: [Double]) -> [Double] { smooth(x, zero: 0) { $0 + $1 * $2 } }
    public func callAsFunction(_ x: [Vec3]) -> [Vec3] { smooth(x, zero: .zero) { $0 + $1 * $2 } }
    public func callAsFunction(_ x: [Quat]) -> [Quat] { smooth(x, zero: .zero) { $0 + $1 * $2 } }

    private func smooth<T>(_ x: [T], zero: T, add: (T, Double, T) -> T) -> [T] {
        let last = x.count - 1
        return x.indices.map { t in
            var sum = zero
            for (i, w) in weights.enumerated() { sum = add(sum, w, x[min(max(t + i - reach, 0), last)]) }
            return sum
        }
    }
}

func median(_ x: [Double]) -> Double {
    let s = x.sorted(), n = s.count
    return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
}
