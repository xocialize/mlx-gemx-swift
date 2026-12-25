import Foundation
import simd

public typealias Vec3 = SIMD3<Double>
public typealias Mat3 = simd_double3x3
/// A quaternion as (w, x, y, z), the order GEM-X uses.
public typealias Quat = SIMD4<Double>

/// GEM-X's rotation helpers (gem/common/geometry/rotations.py), in 64 bits. NVIDIA runs them in 32: near no turn and near
/// a half turn that loses up to 0.03° a call, which adds up wherever turns are chained.
public enum Rotation {
    public static let identity = matrix_identity_double3x3

    public static func matrix(_ q: Quat) -> Mat3 {
        let s = 2 / simd_length_squared(q), (r, i, j, k) = (q.x, q.y, q.z, q.w)
        return Mat3(rows: [
            Vec3(1 - s * (j * j + k * k), s * (i * j - k * r), s * (i * k + j * r)),
            Vec3(s * (i * j + k * r), 1 - s * (i * i + k * k), s * (j * k - i * r)),
            Vec3(s * (i * k - j * r), s * (j * k + i * r), 1 - s * (i * i + j * j)),
        ])
    }

    /// From the largest of the four parts, so it holds at a half turn too. The real part is never negative.
    public static func quaternion(_ m: Mat3) -> Quat {
        let (a, b, c) = (m.columns.0, m.columns.1, m.columns.2)
        let (m00, m10, m20, m01, m11, m21, m02, m12, m22) = (a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z)
        let q = [1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22].map { $0 > 0 ? $0.squareRoot() : 0 }
        var best = 0
        for i in 1 ..< 4 where q[i] > q[best] { best = i }
        let sq = q[best] * q[best]
        let row: Quat
        switch best {
        case 0: row = Quat(sq, m21 - m12, m02 - m20, m10 - m01)
        case 1: row = Quat(m21 - m12, sq, m10 + m01, m02 + m20)
        case 2: row = Quat(m02 - m20, m10 + m01, sq, m12 + m21)
        default: row = Quat(m10 - m01, m20 + m02, m21 + m12, sq)
        }
        let out = row / (2 * max(q[best], 0.1))
        return out.x < 0 ? -out : out
    }

    public static func matrix(turn v: Vec3) -> Mat3 {
        let angle = simd_length(v), k = abs(angle) < 1e-6 ? 0.5 - angle * angle / 48 : sin(0.5 * angle) / angle
        return matrix(Quat(cos(0.5 * angle), v.x * k, v.y * k, v.z * k))
    }

    /// The turn as an axis times its angle, in radians.
    public static func turn(_ m: Mat3) -> Vec3 {
        let q = quaternion(m), v = Vec3(q.y, q.z, q.w), half = atan2(simd_length(v), q.x)
        return v / (0.5 * (half == 0 ? 1 : sin(half) / half))
    }

    /// Two direction rows, made square: the first two ROWS of the matrix (Zhou et al.).
    public static func matrix(sixD d: ArraySlice<Double>) -> Mat3 {
        let i = d.startIndex, a = Vec3(d[i], d[i + 1], d[i + 2]), b = Vec3(d[i + 3], d[i + 4], d[i + 5])
        let r0 = unit(a), r1 = unit(b - simd_dot(r0, b) * r0)
        return Mat3(rows: [r0, r1, simd_cross(r0, r1)])
    }

    public static func unit(_ v: Vec3) -> Vec3 { v / max(simd_length(v), 1e-12) }

    /// The angle between two turns, in degrees; good for tiny ones.
    public static func degrees(_ a: Mat3, _ b: Mat3) -> Double {
        let d = a - b, n = simd_length_squared(d.columns.0) + simd_length_squared(d.columns.1) + simd_length_squared(d.columns.2)
        return 2 * asin(min(1, (n / 8).squareRoot())) * 180 / .pi
    }

    static func multiply(_ a: Quat, _ b: Quat) -> Quat {
        let q = Quat(
            a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w, a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
            a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y, a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x)
        return q.x < 0 ? -q : q
    }
}
