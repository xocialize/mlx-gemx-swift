import Foundation
import simd

/// NVIDIA SOMA's 77 joints, hips first. (The body files have one more, a still root under the hips.)
public enum Joints {
    public static let count = 77
    public static let parents: [Int] = [
        -1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 3, 11, 12, 13, 14, 15, 16, 17, 14, 19, 20, 21, 22, 14, 24, 25, 26, 27, 14, 29, 30, 31, 32, 14, 34, 35, 36, 37,
        3, 39, 40, 41, 42, 43, 44, 45, 42, 47, 48, 49, 50, 42, 52, 53, 54, 55, 42, 57, 58, 59, 60, 42, 62, 63, 64, 65, 0, 67, 68, 69, 70, 0, 72, 73, 74, 75,
    ]
    public static let hips = 0, chest = 3, neck = 4, head = 6
    /// Shoulder, upper arm, forearm, hand.
    public static let leftArm = [11, 12, 13, 14], rightArm = [39, 40, 41, 42]
    /// Thigh, shin, foot, toes, toe ends.
    public static let leftLeg = [67, 68, 69, 70, 71], rightLeg = [72, 73, 74, 75, 76]
}

/// Four small tables from SOMA's body files (Tools/skeleton_table.py) that give the skeleton of any build exactly as
/// NVIDIA's code does with 52 MB of meshes. Joint places are a weighted sum of mesh points, mesh points are a straight
/// line in the 128 body numbers, and so are the sums each bone's turn is worked out from.
/// Row 0 of a table is the average body, rows 1...128 are what one unit of each body number adds.
public struct SkeletonTable: Sendable {
    static let rows = 129, joints = 78
    let rest: [Float], sums: [Float], first: [Float], second: [Float]  // (129, 78, 3), (129, S, 3, 3), (129, S, 3) x 2
    let oldFirst: [Vec3], oldSecond: [Vec3], oldRest: [Vec3], oldTurn: [Mat3]
    let fitted: [Int], scaled: [Int], parents: [Int], children: [[Int]]
    /// How each joint's axes lie in the T-pose. GEM-X's turns are relative to it.
    public let orient: [Mat3]

    public enum TableError: Error { case shape(String), build(joint: Int) }

    /// `read` gives a named table's numbers, row by row.
    public init(_ read: (String) throws -> [Float]) throws {
        func points(_ n: String) throws -> [Vec3] { let v = try read(n).map(Double.init); return stride(from: 0, to: v.count, by: 3).map { Vec3(v[$0], v[$0 + 1], v[$0 + 2]) } }
        func turns(_ n: String) throws -> [Mat3] { let p = try points(n); return stride(from: 0, to: p.count, by: 3).map { Mat3(rows: [p[$0], p[$0 + 1], p[$0 + 2]]) } }
        rest = try read("rest"); sums = try read("sums"); first = try read("first"); second = try read("second")
        oldFirst = try points("old_first"); oldSecond = try points("old_second"); oldRest = try points("old_rest"); oldTurn = try turns("old_turn"); orient = try turns("orient")
        fitted = try read("fitted").map(Int.init); scaled = try read("scaled").map(Int.init); parents = try read("parents").map(Int.init)
        let s = fitted.count, j = Self.joints
        guard rest.count == Self.rows * j * 3, sums.count == Self.rows * s * 9, first.count == Self.rows * s * 3, second.count == first.count, oldFirst.count == s, oldSecond.count == s,
              oldRest.count == j, oldTurn.count == j, orient.count == j, scaled.count == 60, parents.count == j, parents.dropFirst().map({ $0 - 1 }) == Joints.parents
        else { throw TableError.shape("the skeleton table is not the one this code was written for") }
        let p = parents
        children = (0 ..< j).map { a in (0 ..< j).filter { $0 != a && p[$0] == a } }
    }

    private func at(_ table: [Float], _ width: Int, _ build: [Double]) -> [Double] {
        var out = table[0 ..< width].map(Double.init)
        table.withUnsafeBufferPointer { t in
            for (i, b) in build.enumerated() where b != 0 { let o = (i + 1) * width; for k in 0 ..< width { out[k] += b * Double(t[o + k]) } }
        }
        return out
    }

    /// `identity`: the 128 body numbers. `lengths`: how much longer than the build's own each of 56 bones is (1 = as it is).
    public func skeleton(identity: [Double], lengths: [Double]) throws -> Skeleton {
        guard identity.count == 128, lengths.count == 56 else { throw TableError.shape("128 body numbers and 56 lengths are needed") }
        func points(_ v: [Double]) -> [Vec3] { stride(from: 0, to: v.count, by: 3).map { Vec3(v[$0], v[$0 + 1], v[$0 + 2]) } }
        let s = fitted.count, place = points(at(rest, Self.joints * 3, identity)), h = points(at(sums, s * 9, identity)), a = points(at(first, s * 3, identity)), b = points(at(second, s * 3, identity))
        var turn = oldTurn
        for (n, j) in fitted.enumerated() {
            // from the mesh round the bone, then from where the next joints are
            let sum = Mat3(rows: [h[3 * n], h[3 * n + 1], h[3 * n + 2]]) + Self.normal(a[n], b[n], oldFirst[n], oldSecond[n])
            guard let skin = Self.nearestTurn(sum) else { throw TableError.build(joint: j) }
            let new = children[j].map { place[$0] - place[j] }, old = children[j].map { skin * (oldRest[$0] - oldRest[j]) }, bones: Mat3
            if new.count == 1 { bones = Self.shortestTurn(from: old[0], to: new[0]) } else {
                var c = Self.normal(new[0], new[1], old[0], old[1])
                for (p, q) in zip(new, old) { c += Mat3(columns: (p * q.x, p * q.y, p * q.z)) }
                guard let r = Self.nearestTurn(c) else { throw TableError.build(joint: j) }
                bones = r
            }
            turn[j] = bones * skin * oldTurn[j]
        }
        for j in 1 ..< Self.joints where children[j].isEmpty { turn[j] = turn[parents[j]] }
        var length = [Double](repeating: 1, count: Self.joints)
        for (i, j) in scaled.enumerated() where i < 56 { length[j] = lengths[i] }
        let offsets = (0 ..< Self.joints).map { turn[parents[$0]].transpose * (place[$0] - place[parents[$0]]) * length[$0] }
        return Skeleton(offsets: Array(offsets.dropFirst()), orient: orient)
    }

    /// One more pair of points, square to the first two, so that a flat set still has one answer.
    private static func normal(_ p: Vec3, _ q: Vec3, _ a: Vec3, _ b: Vec3) -> Mat3 {
        let n = simd_cross(p, q), m = simd_cross(a, b), ln = simd_length(n), lm = simd_length(m)
        guard ln > 1e-9, lm > 1e-9 else { return Mat3() }
        let u = n * simd_length(p) / (ln + 1e-8), v = m * simd_length(a) / (lm + 1e-8)
        return Mat3(columns: (u * v.x, u * v.y, u * v.z))
    }

    /// The turn nearest to a 3x3 sum, by NVIDIA's 30 Newton-Schulz rounds. Nil if the sum is a mirror image, where NVIDIA
    /// changes to another method; no build has done that (gemx-smoke skeleton).
    private static func nearestTurn(_ sum: Mat3) -> Mat3? {
        func size(_ m: Mat3) -> Double { let c = abs(m.columns.0) + abs(m.columns.1) + abs(m.columns.2); return max(c.max(), 1e-8) }
        let s = size(sum), flat = min(max((1e-6 - abs(sum.determinant) / (s * s * s)) / 1e-6, 0), 1), h = sum + Mat3(diagonal: Vec3(repeating: 0.05 * flat * s))
        guard h.determinant > 0 else { return nil }
        var r = h * (1 / size(h))
        for _ in 0 ..< 30 { r = r * (Mat3(diagonal: Vec3(repeating: 3)) - r.transpose * r) * 0.5 }
        return r
    }

    static func shortestTurn(from a: Vec3, to b: Vec3) -> Mat3 {
        let u = a / max(simd_length(a), 1e-8), v = b / max(simd_length(b), 1e-8), c = min(max(simd_dot(u, v), -1), 1)
        if c < -1 + 1e-6 {
            let w = simd_normalize(simd_cross(u, abs(u.x) > 0.6 ? Vec3(0, 1, 0) : Vec3(1, 0, 0)))
            return Mat3(columns: (2 * w * w.x, 2 * w * w.y, 2 * w * w.z)) - Rotation.identity
        }
        let k = simd_cross(u, v), m = Mat3(rows: [Vec3(0, -k.z, k.y), Vec3(k.z, 0, -k.x), Vec3(-k.y, k.x, 0)])
        return Rotation.identity + m + m * m * (1 / (1 + c))
    }
}

/// One person's bones: where each joint sits in its parent's axes, in metres.
public struct Skeleton: Sendable {
    public let offsets: [Vec3]
    let orient: [Mat3], parentOrient: [Mat3]  // 77 each; the second is the parent's, turned back

    /// `offsets`: 77, hips first (its own is never used). `orient`: 78, the root's first.
    public init(offsets: [Vec3], orient all: [Mat3]) {
        self.offsets = offsets
        orient = Array(all.dropFirst())
        parentOrient = Joints.parents.map { all[$0 + 1].transpose }
    }

    /// Every joint's axes and place in the room, from GEM-X's turns (relative to the T-pose) and where the hips are.
    public func pose(_ turns: [Mat3], hips: Vec3) -> (axes: [Mat3], places: [Vec3]) {
        var axes = [Mat3](repeating: Rotation.identity, count: Joints.count), places = [Vec3](repeating: hips, count: Joints.count)
        for (j, p) in Joints.parents.enumerated() {
            let own = parentOrient[j] * turns[j] * orient[j]
            axes[j] = p < 0 ? own : axes[p] * own
            if p >= 0 { places[j] = places[p] + axes[p] * offsets[j] }
        }
        return (axes, places)
    }

    /// Back from a joint's turn in its parent's axes to GEM-X's own, relative to the T-pose.
    func relative(_ own: Mat3, _ j: Int) -> Mat3 { parentOrient[j].transpose * own * orient[j].transpose }
}

/// A clip: each frame's 77 turns relative to the T-pose (the hips' in the room, or in the camera) and the hips' place.
public struct BodyMotion: Sendable {
    public var turns: [[Mat3]]
    public var hips: [Vec3]
    public init(turns: [[Mat3]], hips: [Vec3]) { self.turns = turns; self.hips = hips }
    public var frames: Int { hips.count }
}
