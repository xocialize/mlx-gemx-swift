import Foundation
import simd

/// GEM-X's last step (gem/motion/postprocess/contact.py): where the model says a foot or hand holds still, the body is
/// moved so that it does, then each leg and arm is bent to reach it. Six contacts: left ankle and toes, right ankle and
/// toes, left hand, right hand.
public enum FootStep {
    static let contacts = [69, 70, 74, 75, 14, 42]

    struct Rigid { var r: Mat3; var p: Vec3 }

    public static func correct(_ motion: BodyMotion, contacts logits: [[Double]], skeleton: Skeleton) -> BodyMotion {
        guard motion.frames > 1 else { return motion }
        let posed = zip(motion.turns, motion.hips).map { skeleton.pose($0, hips: $1) }
        let hips = move(motion.hips, places: posed.map(\.places), logits)
        // the poses again from the new place, and where each contact should be
        let places = zip(posed, zip(hips, motion.hips)).map { f, h in f.places.map { $0 + (h.0 - h.1) } }
        var goal = contacts.map { places[0][$0] }, out = motion
        out.hips = hips
        for t in 0 ..< motion.frames {
            if t > 0 { for (i, j) in contacts.enumerated() { let c = 1 / (1 + exp(-logits[t - 1][i])); goal[i] = goal[i] * c + places[t][j] * (1 - c) } }
            var own = Joints.parents.enumerated().map { j, p in
                p < 0 ? Rigid(r: posed[t].axes[j], p: places[t][j]) : seen(from: Rigid(r: posed[t].axes[p], p: places[t][p]), Rigid(r: posed[t].axes[j], p: places[t][j]))
            }
            bend(&own, [0, 67, 68, 69, 70], [(3, goal[0]), (4, goal[1])])
            bend(&own, [0, 72, 73, 74, 75], [(3, goal[2]), (4, goal[3])])
            bend(&own, [3, 11, 12, 13, 14], [(4, goal[4])])
            bend(&own, [3, 39, 40, 41, 42], [(4, goal[5])])
            for j in 1 ..< Joints.count { out.turns[t][j] = skeleton.relative(own[j].r, j) }
        }
        return out
    }

    /// The hips' way with the contacts' own movement taken off it, smoothed over the floor, lowest joint at height 0.
    static func move(_ hips: [Vec3], places: [[Vec3]], _ logits: [[Double]]) -> [Vec3] {
        var out = hips
        for t in 1 ..< hips.count {
            let on = logits[t - 1].map { $0 > 0 }
            var slip = Vec3.zero
            if on.contains(true) {
                let top = zip(logits[t - 1], on).filter(\.1).map(\.0).max()!, w = zip(logits[t - 1], on).map { $1 ? exp($0 - top) : 0 }, sum = w.reduce(0, +)
                for (i, j) in contacts.enumerated() { slip += (places[t][j] - places[t - 1][j]) * (w[i] / sum) }
            }
            out[t] = out[t - 1] + (hips[t] - hips[t - 1] - slip)
        }
        let s = BellCurve(frames: 3, single: true), x = s(out.map(\.x)), z = s(out.map(\.z))
        for t in out.indices { out[t].x = x[t]; out[t].z = z[t] }
        let floor = out.indices.map { t in places[t].map(\.y).min()! - hips[t].y + out[t].y }.min()!
        for t in out.indices { out[t].y -= floor }
        return out
    }

    static func squared(_ m: Mat3) -> Mat3 {
        let c = m.columns
        return Mat3(columns: (c.0 / (simd_length(c.0) + 1e-9), c.1 / (simd_length(c.1) + 1e-9), c.2 / (simd_length(c.2) + 1e-9)))
    }

    static func seen(from a: Rigid, _ b: Rigid) -> Rigid {
        let back = a.r.inverse, r = squared(back)
        return Rigid(r: squared(r * b.r), p: r * b.p - back * a.p)
    }

    /// Two rounds from the root of a limb to its end, each joint turning a growing share of the way to the goals.
    static func bend(_ own: inout [Rigid], _ chain: [Int], _ goals: [(Int, Vec3)]) {
        var world: [Rigid] = [], local = chain.map { own[$0] }
        // the chain's first joint, in the room
        var up = [chain[0]]
        while Joints.parents[up.last!] >= 0 { up.append(Joints.parents[up.last!]) }
        var root = own[up.last!]
        for j in up.dropLast().reversed() { root = Rigid(r: squared(root.r * own[j].r), p: root.r * own[j].p + root.p) }
        local[0] = root
        func forward() {
            world = [local[0]]
            for i in 1 ..< local.count { let a = world[i - 1]; world.append(Rigid(r: squared(a.r * local[i].r), p: a.r * local[i].p + a.p)) }
        }
        forward()
        for _ in 0 ..< 2 {
            for i in 1 ..< chain.count - 1 {
                let here = world[i], q = Rotation.quaternion(here.r), share = Double(i + 1) / Double(chain.count)
                var x = Vec3.zero, y = Vec3.zero, n = 0.0
                for (end, goal) in goals where i < end {
                    let r = Rotation.matrix(part(q, Rotation.multiply(between(world[end].p - here.p, goal - here.p), q), share))
                    x += r.columns.0; y += r.columns.1; n += 1
                }
                guard n > 0 else { continue }
                x = Rotation.unit(x / n); y = Rotation.unit(y / n)
                local[i].r = seen(from: Rigid(r: world[i - 1].r, p: .zero), Rigid(r: Mat3(columns: (x, y, simd_cross(x, y))), p: .zero)).r
                forward()
            }
        }
        for i in 1 ..< chain.count { own[chain[i]].r = local[i].r }
    }

    /// NVIDIA's blend: under 0.06° it takes half of each, whatever the share.
    static func part(_ a: Quat, _ b: Quat, _ share: Double) -> Quat {
        var c = simd_dot(a, b), b = b
        if c < 0 { b = -b; c = -c }
        if c >= 1 { return a }
        let s = (1 - c * c).squareRoot(), angle = acos(c)
        return s < 0.001 ? 0.5 * a + 0.5 * b : sin((1 - share) * angle) / s * a + sin(share * angle) / s * b
    }

    static func between(_ a: Vec3, _ b: Vec3) -> Quat {
        var v = simd_cross(a, b)
        let s = (simd_length_squared(a) * simd_length_squared(b)).squareRoot() + simd_dot(a, b)
        if simd_length(v) == 0, abs(s) <= 1e-4 { v = Vec3(0, 1, 0) }
        let q = Quat(s, v.x, v.y, v.z)
        return q / max(simd_length(q), 1e-8)
    }
}
