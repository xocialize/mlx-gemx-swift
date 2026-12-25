import Foundation
import simd

/// The spread and middle of each of the 655 numbers in NVIDIA's training data (motion_stats_raw.npz).
public struct Statistics: Sendable {
    let mean: [Double], spread: [Double]
    /// `spread` as in NVIDIA's file; nothing goes below 0.01, as in NVIDIA's code.
    public init(mean: [Float], rawSpread: [Float]) {
        precondition(mean.count == Prediction.width && rawSpread.count == Prediction.width)
        self.mean = mean.map(Double.init)
        spread = rawSpread.map { Double(max($0, 0.01)) }
    }
}

/// The model's numbers as a moving body.
public struct Decoded: Sendable {
    /// 128 body numbers and 56 bone lengths: one build for the clip.
    public var identity: [Double], lengths: [Double]
    /// The body as the camera sees it, and in the room (y up).
    public var camera: BodyMotion, room: BodyMotion
    public var contacts: [[Double]]

    public init(_ p: Prediction, _ c: Conditions, _ s: Statistics) {
        let n = c.frames, w = Prediction.width
        var seen: [Mat3] = [], level: [Mat3] = [], steps: [Vec3] = [], joints: [[Mat3]] = [], place: [Vec3] = []
        identity = .init(repeating: 0, count: 128); lengths = .init(repeating: 0, count: 56)
        for t in 0 ..< n {
            let v = (0 ..< w).map { Double(p.motion[t * w + $0]) * s.spread[$0] + s.mean[$0] }
            joints.append((0 ..< 76).map { Rotation.matrix(sixD: v[6 * $0 ..< 6 * $0 + 6]) })
            for i in 0 ..< 128 { identity[i] += v[456 + i] / Double(n) }
            for i in 0 ..< 56 { lengths[i] += exp(v[584 + i]) / Double(n) }
            seen.append(Rotation.matrix(sixD: v[640 ..< 646])); level.append(Rotation.matrix(sixD: v[646 ..< 652])); steps.append(Vec3(v[652], v[653], v[654]))
            // from the size in the square to a place in front of the lens
            let (k, x, y) = (Double(p.camera[3 * t]), Double(p.camera[3 * t + 1]), Double(p.camera[3 * t + 2])), size = k * Double(c.boxes[3 * t + 2]) + 1e-9
            place.append(Vec3(x + 2 * Double(c.boxes[3 * t] - c.lens.x) / size, y + 2 * Double(c.boxes[3 * t + 1] - c.lens.y) / size, 2 * Double(c.lens.focal) / size))
        }
        let way = Self.room(level: level, seen: seen, steps: steps, cameraTurns: c.cameraTurns)
        camera = BodyMotion(turns: zip(seen, joints).map { [$0] + $1 }, hips: place)
        room = BodyMotion(turns: zip(way.turns, joints).map { [$0] + $1 }, hips: way.hips)
        contacts = (0 ..< n).map { t in p.contacts[6 * t ..< 6 * t + 6].map(Double.init) }
    }

    /// gem/motion/codec/world.py. The model gives the hips' turn level with gravity but facing the camera, so the camera's
    /// own turning about the vertical is added up and put back; the steps, in the hips' own axes, are added up after it.
    /// NVIDIA does this in 32 bits, where a camera that stands perfectly still seems to turn by up to 0.03° in a third
    /// of the frames. In 64 bits it stands still.
    static func room(level: [Mat3], seen: [Mat3], steps: [Vec3], cameraTurns: [Float]?) -> (turns: [Mat3], hips: [Vec3]) {
        func settle(_ m: Mat3) -> Mat3 { simd_length(Rotation.turn(m)) < 1e-5 ? Rotation.identity : m }
        func flat(_ v: Vec3) -> Vec3 { Rotation.unit(Vec3(v.x, 0, v.z)) }
        var turning = [Vec3](repeating: .zero, count: level.count)
        if let c = cameraTurns {
            for t in level.indices {
                let next = settle(Rotation.matrix(sixD: c[6 * t ..< 6 * t + 6].map(Double.init)[...])), up = level[t] * seen[t].transpose
                let a = flat(up.columns.2), b = flat((up * next.transpose).columns.2)
                turning[t] = Rotation.unit(simd_cross(b, a)) * acos(min(max(simd_dot(a, b), -1), 1))
            }
            turning = BellCurve(frames: 3, single: true)(turning)
        }
        var total = Rotation.identity, turns: [Mat3] = [], hips = [Vec3.zero]
        let about = Rotation.matrix(turn: Vec3(0, 0, Double(Float(Double.pi))))  // the model's y points down
        for t in level.indices {
            if t > 0 { total = total * Rotation.matrix(turn: turning[t]).transpose }
            let g = settle(total) * level[t]
            turns.append(about * g)
            if t + 1 < level.count { hips.append(hips[t] + g * steps[t]) }
        }
        return (turns, hips.map { about * $0 })
    }
}
