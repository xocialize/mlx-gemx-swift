import Foundation
import GEMXImages
import GEMXMotion
import GEMXNetwork
import MLX
import TorchCheckpoint

extension Lens {
    /// `upAndDown`: how much the lens sees from top to bottom, in degrees. Not known: GEM-X's own guess, a focal length as long as the picture's diagonal.
    public init(width: Int, height: Int, upAndDown: Double? = nil) {
        let w = Double(width), h = Double(height)
        self.init(focal: Float(upAndDown.map { h / 2 / tan($0 * .pi / 360) } ?? hypot(w, h)), x: Float(w / 2), y: Float(h / 2))
    }
}

/// From a video file to joints: the person found and followed, the pose features, the motion model, and step 1's rules. For one person and a camera that stands still.
public struct BodyFromVideo: Sendable {
    /// Holds points, pose, motion and skeleton (.safetensors), as the converter and Tools/skeleton_table.py make them.
    public var weights: URL
    public init(weights: URL) { self.weights = weights }
    func file(_ n: String) -> URL { weights.appending(path: n + ".safetensors") }

    public struct Result: Sendable {
        public var person: Person, seen: [Int: [Double]], lens: Lens, features: [Float], contacts: [[Double]], clip: Tidy.Clip
        /// The same as a clip for other programs (.vrma).
        public var motion: MotionClip { MotionClip(clip, contacts: contacts) }
    }
    public struct Job {
        public let name: String, video: any Pictures, seen: [Int: [Double]], lens: Lens
        /// The squares to use instead of finding and following somebody.
        public var boxes: [Float]?
        public init(_ url: URL, upAndDown: Double? = nil, boxes: [Float]? = nil) async throws {
            var seen: [Int: [Double]] = [:]
            let video = try await VideoFile(url) { t, p in if boxes == nil { seen[t] = try Person.largest(in: p) } }
            if boxes == nil && seen.isEmpty { throw Person.Problem.nobody }
            for t in video.times.indices.dropFirst() where video.times[t] == video.times[t - 1] { seen[t] = seen[t - 1] }  // the same picture shown again
            name = url.deletingPathExtension().lastPathComponent; self.seen = seen; self.boxes = boxes; self.video = video
            lens = Lens(width: video.width, height: video.height, upAndDown: upAndDown)
        }
        /// Pictures from elsewhere, with where somebody was seen in them.
        public init(_ pictures: any Pictures, name: String, seen: [Int: [Double]], upAndDown: Double? = nil, boxes: [Float]? = nil) {
            self.name = name; video = pictures; self.seen = seen; self.boxes = boxes; lens = Lens(width: pictures.width, height: pictures.height, upAndDown: upAndDown)
        }
    }

    /// One image model in memory at a time, so several videos go through each together. `report` is told what is being done.
    public func callAsFunction(_ jobs: [Job], report: (String) -> Void = { _ in }) throws -> [Result] {
        func timed<T>(_ what: String, _ frames: Int, _ f: () throws -> T) rethrows -> T { let a = Date(); defer { report(String(format: "%@: %d frames, %.0f ms each", what, frames, -1000 * a.timeIntervalSinceNow / Double(frames))) }; return try f() }
        // the small files first: nobody should wait for the image models to learn that one of these is missing
        let read = try SafetensorsReader(url: file("skeleton")), table = try SkeletonTable { try read.floats($0) }
        let model = try Device.withDefaultDevice(.cpu) { try MotionModel(file: file("motion")) }
        for n in ["points", "pose"] where !FileManager.default.isReadableFile(atPath: file(n).path) { throw CocoaError(.fileReadNoSuchFile, userInfo: [NSFilePathErrorKey: file(n).path]) }
        let people: [Person] = try { let m = try PointsModel(file: file("points")); return try jobs.map { j in try timed("\(j.name) 2D points", j.video.count) { try j.boxes.map { try Person.read(j.video, boxes: $0, model: m) } ?? Person.follow(j.video, seen: j.seen, model: m) } } }()
        Memory.clearCache()
        let features: [[Float]] = try { let m = try PoseModel(file: file("pose")); return try zip(jobs, people).map { j, p in try timed("\(j.name) pose features", j.video.count) { try p.features(j.video, lens: j.lens, model: m) } } }()
        Memory.clearCache()
        return try Device.withDefaultDevice(.cpu) {
            try zip(jobs, zip(people, features)).map { j, made in
                try timed("\(j.name) motion", j.video.count) {
                    let c = Conditions(frames: j.video.count, features: made.1, points: made.0.points, boxes: made.0.boxes, lens: j.lens), d = Decoded(model(c), c, model.statistics)
                    return Result(person: made.0, seen: j.seen, lens: j.lens, features: made.1, contacts: d.contacts, clip: Tidy.clip(room: d.room, camera: d.camera, contacts: d.contacts, skeleton: try table.skeleton(identity: d.identity, lengths: d.lengths), conditions: c))
                }
            }
        }
    }
}

extension SafetensorsReader {
    /// A tensor's numbers, from 32-bit or 64-bit floats or 32-bit whole numbers.
    func floats(_ name: String) throws -> [Float] {
        guard let kind = entries[name]?.dtype else { throw ReadError.bad("\(name) isn't in the file") }
        let b = try bytes(name)
        func all<T>(_: T.Type) -> [T] { b.withUnsafeBytes { p in (0 ..< p.count / MemoryLayout<T>.size).map { p.loadUnaligned(fromByteOffset: $0 * MemoryLayout<T>.size, as: T.self) } } }
        switch kind {
        case "F32": return all(Float.self)
        case "F64": return all(Double.self).map { Float($0) }
        case "I32": return all(Int32.self).map { Float($0) }
        default: throw ReadError.bad("\(name) is \(kind), not 32-bit floats")
        }
    }
}

extension BodyFromVideo.Result {
    /// Every number, for other programs: `turns` (frames x 77 x 3 x 3, each joint's axes in the room), `hips` and `tpose` in metres, y up, the camera
    /// looking along -z, the lowest point of the body on the floor at 0; also `places`, `points`, `boxes`, `features`, `contacts`, and `seen`, the box
    /// Apple's detector gave in each frame (zeros where it saw nobody).
    public func write(to url: URL) throws {
        func pack<T>(_ v: [T]) -> Data { v.withUnsafeBytes { Data($0) } }
        let n = clip.hips.count, w = Joints.count, three = { (v: [Vec3]) in v.flatMap { [$0.x, $0.y, $0.z] } }
        let turns = clip.turns.flatMap { $0.flatMap { m in (0 ..< 3).flatMap { r in (0 ..< 3).map { m[$0][r] } } } }
        func t(_ name: String, _ d: TorchDType, _ shape: [Int], _ data: Data) -> SafetensorsWriter.Tensor { .init(name: name, dtype: d, shape: shape) { data } }
        try SafetensorsWriter.write([
            t("turns", .float64, [n, w, 3, 3], pack(turns)), t("hips", .float64, [n, 3], pack(three(clip.hips))), t("tpose", .float64, [w, 3], pack(three(clip.tPose))),
            t("places", .float64, [n, w, 3], pack(three((0 ..< n).flatMap { clip.places($0) }))), t("contacts", .float64, [n, 6], pack(contacts.flatMap { $0 })),
            t("points", .float32, [n, w, 3], pack(person.points)), t("boxes", .float32, [n, 3], pack(person.boxes)), t("features", .float32, [n, 1024], pack(features)),
            t("seen", .float64, [n, 4], pack((0 ..< n).flatMap { seen[$0] ?? [0, 0, 0, 0] })), t("lens", .float32, [3], pack([lens.focal, lens.x, lens.y])),
        ], metadata: ["start": "\(person.start)", "doubtful": person.doubtful.map(String.init).joined(separator: " "), "stray_cm": "\(clip.stray)", "distance": clip.usedOwnDistance ? "own path" : "2D points", "camera_down_degrees": "\(clip.tilt)"], to: url)
    }
}
