import Foundation
import simd

/// Step 1's rules (GEM-X-trial/step1: filters, pnp, rules, floor, final), instead of GEM-X's foot step: the joints
/// smoothed lightly, the way through the room read off the still camera, and the height corrected slowly so that whatever
/// carries the body is on the floor. They use nothing but GEM-X's own output. For a camera that stands still.
public enum Tidy {
    public struct Clip: Sendable {
        /// Each frame's 77 turns away from the T-pose, in the room, facing the camera's -z.
        public var turns: [[Mat3]]
        /// The hips, above the floor; the clip starts over the origin.
        public var hips: [Vec3]
        /// The T-pose, hips at the origin.
        public var tPose: [Vec3]
        /// How far, in cm, GEM-X's own path strays sideways from what the camera sees, and which way was used.
        public var stray: Double, usedOwnDistance: Bool
        /// The camera's tilt, degrees below level.
        public var tilt: Double

        public init(turns: [[Mat3]], hips: [Vec3], tPose: [Vec3], stray: Double, usedOwnDistance: Bool, tilt: Double) {
            self.turns = turns; self.hips = hips; self.tPose = tPose; self.stray = stray; self.usedOwnDistance = usedOwnDistance; self.tilt = tilt
        }

        /// Where the 77 joints are in the room in one frame.
        public func places(_ t: Int) -> [Vec3] { Tidy.places(turns[t], tPose).map { $0 + hips[t] } }
    }

    static let body = [0, 3, 4, 6, 12, 13, 14, 40, 41, 42, 67, 68, 69, 70, 72, 73, 74, 75]
    static let mostStray = 10.0

    public static func clip(room: BodyMotion, camera: BodyMotion, contacts: [[Double]], skeleton: Skeleton, conditions c: Conditions) -> Clip {
        let n = room.frames, still = skeleton.pose(.init(repeating: Rotation.identity, count: Joints.count), hips: .zero), tPose = still.places
        // the camera's axes in GEM-X's room, and the turn that makes it look along -z
        let view = (0 ..< n).map { room.turns[$0][0] * camera.turns[$0][0].transpose }, look = view.map(\.columns.2)
        let tilt = median(look.map { asin(-$0.y) * 180 / .pi }), turn = about(y: .pi - median(unwrapped(look.map { atan2($0.x, $0.z) })))
        let raw = zip(room.turns, room.hips).map { t, h in let a = skeleton.pose(t, hips: h).axes; return (0 ..< Joints.count).map { turn * a[$0] * still.axes[$0].transpose } }
        let own = room.hips.map { turn * ($0 - room.hips[0]) }
        let turns = smoothed(raw, BellCurve(frames: 1))

        // where the body must be for its joints to fall on the 2D points
        let seen = (0 ..< n).map { t -> Vec3 in
            let toCamera = view[t].transpose * turn.transpose, p = places(turns[t], tPose)
            return stand(body.map { toCamera * p[$0] }, t, c, from: camera.hips[t])
        }
        let r = tilt * .pi / 180, ahead = Vec3(0, -sin(r), -cos(r)), down = Vec3(0, -cos(r), sin(r)), right = simd_cross(down, ahead)
        let toRoom = { (v: Vec3) in right * v.x + down * v.y + ahead * v.z }, q = seen.map(toRoom), smooth = BellCurve(frames: 1.3)
        let side = (0 ..< n).map { own[$0].x - (q[$0].x - q[0].x) }, middle = side.reduce(0, +) / Double(n)
        let stray = 100 * (side.map { ($0 - middle) * ($0 - middle) }.reduce(0, +) / Double(n)).squareRoot(), good = stray < mostStray
        // along the line of sight, at the distance GEM-X's own path gives if it can be trusted
        let shift = median((0 ..< n).map { own[$0].z - q[$0].z })
        var way = smooth(good ? (0 ..< n).map { let u = toRoom(simd_normalize(seen[$0])); return u * ((shift - own[$0].z) / -u.z) } : q)
        way = way.map { [way] in $0 - way[0] }

        // the height, slowly, while a foot is said to stand still
        let low = BellCurve(frames: 1)(turns.map { lowest(places($0, tPose), tPose) }), slow = BellCurve(frames: 8)
        let weight = contacts.map { f in min(max(((f[0 ..< 4].map { 1 / (1 + exp(-$0)) }.max()!) - 0.3) / 0.4, 0), 1) + 1e-3 }
        let need = slow((0 ..< n).map { weight[$0] * (low[$0] - way[$0].y) }), sum = slow(weight)
        for t in 0 ..< n { way[t].y += need[t] / sum[t] }
        return Clip(turns: turns, hips: way.map { [x = way[0].x, z = way[0].z] in Vec3($0.x - x, $0.y, $0.z - z) }, tPose: tPose, stray: stray, usedOwnDistance: good, tilt: tilt)
    }

    static func about(y a: Double) -> Mat3 { Mat3(rows: [Vec3(cos(a), 0, sin(a)), Vec3(0, 1, 0), Vec3(-sin(a), 0, cos(a))]) }

    /// Angles without jumps of a whole turn.
    static func unwrapped(_ a: [Double]) -> [Double] {
        var out = a
        for t in a.indices.dropFirst() { out[t] = out[t - 1] + remainder(a[t] - a[t - 1], 2 * .pi) }
        return out
    }

    static func places(_ turns: [Mat3], _ tPose: [Vec3]) -> [Vec3] {
        var out = [Vec3](repeating: .zero, count: turns.count)
        for (j, p) in Joints.parents.enumerated() where p >= 0 { out[j] = out[p] + turns[p] * (tPose[j] - tPose[p]) }
        return out
    }

    /// Each joint's turn in its parent, smoothed as a quaternion kept on one side.
    static func smoothed(_ turns: [[Mat3]], _ curve: BellCurve) -> [[Mat3]] {
        var own = turns.map { f in Joints.parents.enumerated().map { j, p in p < 0 ? f[j] : f[p].transpose * f[j] } }
        for j in 0 ..< Joints.count {
            var q = own.map { Rotation.quaternion($0[j]) }
            for t in q.indices.dropFirst() where simd_dot(q[t], q[t - 1]) < 0 { q[t] = -q[t] }
            for (t, s) in curve(q).enumerated() { own[t][j] = Rotation.matrix(s) }
        }
        return own.map { f in var w = f; for (j, p) in Joints.parents.enumerated() where p >= 0 { w[j] = w[p] * f[j] }; return w }
    }

    /// Translation only: twelve rounds of least squares in which points that miss by more than about 8 pixels count less.
    static func stand(_ joints: [Vec3], _ t: Int, _ c: Conditions, from start: Vec3) -> Vec3 {
        var p = start, trust = [Double](repeating: 1, count: joints.count)
        let f = Double(c.lens.focal), seen = body.map { j -> Vec3 in
            let o = 3 * (t * Joints.count + j)
            return Vec3((Double(c.points[o]) - Double(c.lens.x)) / f, (Double(c.points[o + 1]) - Double(c.lens.y)) / f, Double(c.points[o + 2]))
        }
        for _ in 0 ..< 12 {
            var a = Mat3(), b = Vec3.zero
            for (i, j) in joints.enumerated() {
                let w = seen[i].z * trust[i] / (j.z + p.z)
                for (row, value) in [(Vec3(1, 0, -seen[i].x), seen[i].x * j.z - j.x), (Vec3(0, 1, -seen[i].y), seen[i].y * j.z - j.y)] {
                    let r = row * w; a += Mat3(columns: (r * r.x, r * r.y, r * r.z)); b += r * (value * w)
                }
            }
            p = a.inverse * b
            for (i, j) in joints.enumerated() {
                let q = j + p, miss = f * ((q.x / q.z - seen[i].x) * (q.x / q.z - seen[i].x) + (q.y / q.z - seen[i].y) * (q.y / q.z - seen[i].y)).squareRoot()
                trust[i] = 1 / (1 + miss * miss / 64).squareRoot()
            }
        }
        return p
    }

    /// How high the hips are when the lowest of feet, toes, knees and seat touches the floor.
    static func lowest(_ p: [Vec3], _ tPose: [Vec3], seat: Double = 0.10, knee: Double = 0.05) -> Double {
        let base = tPose.map(\.y).min()!
        var low = -seat
        for leg in [Joints.leftLeg, Joints.rightLeg] {
            for j in leg[2 ... 4] { low = min(low, p[j].y - (tPose[j].y - base)) }
            low = min(low, p[leg[1]].y - knee)
        }
        return -low
    }
}
