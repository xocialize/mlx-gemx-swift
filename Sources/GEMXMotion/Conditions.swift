import Foundation

/// The camera's lens in pixels: focal length and where the middle of the view is.
public struct Lens: Sendable {
    public var focal: Float, x: Float, y: Float
    public init(focal: Float, x: Float, y: Float) { self.focal = focal; self.x = x; self.y = y }
}

/// What the motion model is given for a clip of one person, at 30 frames a second.
public struct Conditions: Sendable {
    public var frames: Int
    /// The pose model's 1024 numbers a frame.
    public var features: [Float]
    /// The 77 points a frame: x, y in the picture's pixels, and how sure the detector is.
    public var points: [Float]
    /// The square round the person: middle x, middle y, size.
    public var boxes: [Float]
    public var lens: Lens
    /// The camera's turn from each frame to the next, as the first two rows of the matrix. Nil for a still camera.
    public var cameraTurns: [Float]?

    public init(frames: Int, features: [Float], points: [Float], boxes: [Float], lens: Lens, cameraTurns: [Float]? = nil) {
        self.frames = frames; self.features = features; self.points = points; self.boxes = boxes; self.lens = lens; self.cameraTurns = cameraTurns
    }

    static let still: [Float] = [1, 0, 0, 0, 1, 0]
    public func cameraTurn(_ t: Int) -> [Float] { cameraTurns.map { Array($0[6 * t ..< 6 * t + 6]) } ?? Self.still }

    /// The points as the model wants them: -1...1 across the square, and not trusted outside it. In 32 bits, in NVIDIA's
    /// order, because the edge of the square is a yes/no.
    public func observations() -> [Float] {
        var out = [Float](repeating: 0, count: frames * Joints.count * 3)
        for t in 0 ..< frames {
            let (cx, cy, size) = (boxes[3 * t], boxes[3 * t + 1], boxes[3 * t + 2]), h = size / 2
            for j in 0 ..< Joints.count {
                let o = 3 * (t * Joints.count + j), (x, y, sure) = (points[o], points[o + 1], points[o + 2])
                let outside = x < cx - h || x > cx + h || y < cy - h || y > cy + h
                out[o] = 2 * (x - cx) / size; out[o + 1] = 2 * (y - cy) / size; out[o + 2] = outside ? 0 : sure
            }
        }
        return out
    }

    /// Where the square is, and how large, in focal lengths.
    public func placement() -> [Float] {
        (0 ..< frames).flatMap { t in [(boxes[3 * t] - lens.x) / lens.focal, (boxes[3 * t + 1] - lens.y) / lens.focal, boxes[3 * t + 2] / lens.focal] }
    }

    public func scaledCameraTurns() -> [Float] {
        let spread: [Float] = [0.001, 0.1, 0.1, 0.1, 0.001, 0.1]
        return (0 ..< frames).flatMap { t in let c = cameraTurn(t); return (0 ..< 6).map { (c[$0] - Self.still[$0]) / spread[$0] } }
    }
}

/// What the motion model gives back, frame by frame.
public struct Prediction: Sendable {
    /// 655 numbers a frame: 76 joints' turns, the body's build, the bones' lengths, the hips' turns and their movement.
    public var motion: [Float]
    /// Size and shift of the body in the square.
    public var camera: [Float]
    /// How sure it is that each of the six contacts holds still until the next frame (above 0: more likely than not).
    public var contacts: [Float]
    public init(motion: [Float], camera: [Float], contacts: [Float]) { self.motion = motion; self.camera = camera; self.contacts = contacts }
    public static let width = 655
}
