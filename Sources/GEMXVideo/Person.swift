import CoreVideo
import GEMXImages
import GEMXMotion
import MLX
import Vision

/// Where the person is in every frame, and their 77 points.
public struct Person: Sendable {
    public var points: [Float], boxes: [Float]
    /// The frame the following began in.
    public var start: Int
    /// Frames in which the points are so unsure that the person may be lost.
    public var doubtful: [Int]

    public enum Problem: Error, CustomStringConvertible {
        case nobody
        public var description: String { "nobody was found in the video" }
    }

    /// The largest person Apple's Vision sees in a picture, in pixels: left, top, right, bottom.
    public static func largest(in p: CVPixelBuffer) throws -> [Double]? {
        let q = VNDetectHumanRectanglesRequest(); q.upperBodyOnly = false
        try VNImageRequestHandler(cvPixelBuffer: p).perform([q])
        let w = Double(CVPixelBufferGetWidth(p)), h = Double(CVPixelBufferGetHeight(p))
        let found = (q.results ?? []).map { r in let b = r.boundingBox; return [b.minX * w, (1 - b.maxY) * h, b.maxX * w, (1 - b.minY) * h] }
        return found.max { area($0) < area($1) }
    }
    static func area(_ b: [Double]) -> Double { (b[2] - b[0]) * (b[3] - b[1]) }

    /// Step 1's rule: start in the frame where the person is largest, and follow them both ways by their own points. One frame at a time, since each needs the last.
    public static func follow(_ video: any Pictures, seen: [Int: [Double]], model: PointsModel, progress: (Int) -> Void = { _ in }) throws -> Person {
        guard let (start, box) = seen.min(by: { (-area($0.value), $0.key) < (-area($1.value), $1.key) }) else { throw Problem.nobody }
        let n = video.count, w = 3 * Joints.count
        var points = [Float](repeating: 0, count: n * w), done = 0
        func read(_ p: CVPixelBuffer, _ box: [Float]) throws -> [Float] { try Task.checkCancellation(); return model.points(MLXArray(CutOut.points(p, box: box[...]), [1, 3, 256, 192]), boxes: box) }
        func keep(_ t: Int, _ v: [Float]) { points.replaceSubrange(t * w ..< (t + 1) * w, with: v); done += 1; progress(done) }
        try video.forward(start ..< start + 1) { t, p in
            var b = Square.round(box, times: 1.44)
            for _ in 0 ..< 2 { b = Square.round(points: try read(p, b)[...]) }
            keep(t, try read(p, b))
        }
        var last = Array(points[start * w ..< (start + 1) * w])
        let first = last, step = { (t: Int, p: CVPixelBuffer) in last = try read(p, Square.round(points: last[...])); keep(t, last) }
        try video.forward(start + 1 ..< n, step)
        last = first
        try video.backward(0 ..< start, step)
        let boxes = Square.smoothed((0 ..< n).flatMap { Square.round(points: points[$0 * w ..< ($0 + 1) * w]) })
        return Person(points: points, boxes: boxes, start: start, doubtful: (0 ..< n).filter { t in stride(from: t * w + 2, to: (t + 1) * w, by: 3).reduce(Float(0)) { $0 + points[$1] } / Float(Joints.count) < 0.25 })
    }

    /// The points in squares that are given, for comparing with NVIDIA's detector.
    public static func read(_ video: any Pictures, boxes: [Float], model: PointsModel, batch: Int = 4, progress: (Int) -> Void = { _ in }) throws -> Person {
        var points: [Float] = [], crops: [Float] = [], from = 0
        try video.forward(0 ..< video.count) { t, p in
            crops += CutOut.points(p, box: boxes[3 * t ..< 3 * t + 3])
            if t + 1 - from == batch || t + 1 == video.count { try Task.checkCancellation(); points += model.points(MLXArray(crops, [t + 1 - from, 3, 256, 192]), boxes: Array(boxes[3 * from ..< 3 * t + 3])); crops = []; from = t + 1; progress(from) }
        }
        return Person(points: points, boxes: boxes, start: 0, doubtful: [])
    }

    /// The pose model's 1024 numbers a frame.
    public func features(_ video: any Pictures, lens: Lens, model: PoseModel, batch: Int = 4, progress: (Int) -> Void = { _ in }) throws -> [Float] {
        let place = Conditions(frames: video.count, features: [], points: [], boxes: boxes, lens: lens).placement()
        var out: [Float] = [], crops: [Float] = [], from = 0
        try video.forward(0 ..< video.count) { t, p in
            crops += CutOut.pose(p, box: boxes[3 * t ..< 3 * t + 3])
            if t + 1 - from == batch || t + 1 == video.count { try Task.checkCancellation(); out += model(MLXArray(crops, [t + 1 - from, 3, 256, 256]), placement: Array(place[3 * from ..< 3 * t + 3])).asArray(Float.self); crops = []; from = t + 1; progress(from) }
        }
        return out
    }
}
