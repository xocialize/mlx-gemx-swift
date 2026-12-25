// Step 4's parts against step 1's Python (Tools/video_ref.py): the cut-outs, the squares, and the frame the following begins in.
import CoreVideo
import Foundation
import GEMXMotion
import GEMXVideo
import TorchCheckpoint
import simd

let step4 = root.deletingLastPathComponent().appending(path: "step4")

/// Red, green, blue rows as a picture of Apple's
func picture(_ rgb: Data, _ w: Int, _ h: Int) -> CVPixelBuffer {
    var p: CVPixelBuffer?; CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, nil, &p); CVPixelBufferLockBaseAddress(p!, [])
    let to = CVPixelBufferGetBaseAddress(p!)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRow(p!), from = [UInt8](rgb)
    for y in 0 ..< h { for x in 0 ..< w { let o = 3 * (y * w + x); for k in 0 ..< 3 { to[y * row + 4 * x + 2 - k] = from[o + k] }; to[y * row + 4 * x + 3] = 255 } }
    CVPixelBufferUnlockBaseAddress(p!, []); return p!
}

func videoParts() async throws {
    let r = try Ref("../step4/cutouts"); var off = [0.0, 0]
    for n in Set(r.file.entries.keys.map { String($0.split(separator: ".")[0]) }).sorted() {
        let s = r.file.entries[n + ".frame"]!.shape, p = picture(try r.file.bytes(n + ".frame"), s[1], s[0]), b = try r.floats(n + ".boxes")
        let made = [(0 ..< 4).flatMap { CutOut.points(p, box: b[3 * $0 ..< 3 * $0 + 3]) }, (0 ..< 4).flatMap { CutOut.pose(p, box: b[3 * $0 ..< 3 * $0 + 3]) }]
        off = [max(off[0], worst(made[0], try r.floats(n + ".points"))), max(off[1], worst(made[1], try r.floats(n + ".pose")))]
    }
    check("cut-outs for the 2D points, 32 squares", off[0], 1e-5, "(one grey level is 0.017)"); check("cut-outs for the pose features, 32 squares", off[1], 1e-5, "(one grey level is 0.017)")
    var squares = 0.0, wrong: [String] = [], boxes = 0.0; let trial = root.deletingLastPathComponent()
    for f in try FileManager.default.contentsOfDirectory(atPath: step4.appending(path: "follow").path).filter({ $0.hasSuffix(".safetensors") }).sorted() {
        let n = String(f.dropLast(12)), r = try Ref("../step4/follow/" + n), p = try r.floats("points"), w = 231
        squares = max(squares, worst(Square.smoothed(stride(from: 0, to: p.count, by: w).flatMap { Square.round(points: p[$0 ..< $0 + w]) }), try r.floats("boxes")))
        for folder in ["out/norm", "out2/norm", "real/gem/norm"] {
            let u = trial.appending(path: "\(folder)/\(n).mp4"); guard FileManager.default.fileExists(atPath: u.path) else { continue }
            var seen: [Int: [Double]] = [:]; let v = try await VideoFile(u) { t, p in seen[t] = try Person.everybody(in: p).first }, area = { (b: [Double]) in (b[2] - b[0]) * (b[3] - b[1]) }
            let best = seen.min { (-area($0.value), $0.key) < (-area($1.value), $1.key) }!, start = Int(try r.numbers("start")[0]), there = try r.numbers("box"), d = seen[start].map { zip($0, there).map { abs($0 - $1) }.max()! } ?? .infinity
            boxes = max(boxes, d); if best.key != start || v.count != p.count / w { wrong.append("\(n): frame \(best.key), step 1 \(start); \(v.count) frames, step 1 \(p.count / w)") }
        }
    }
    check("squares made from step 1's points, 24 films", squares, 1e-3, "px"); check("Vision's box in the frame step 1 began in", boxes, 1, "px"); check("films that begin in another frame or have another length", Double(wrong.count), 0, "of 24"); wrong.forEach { print("      " + $0) }
}

/// Files with another frame rate, uneven times, turned or mirrored: the pictures against ffmpeg's own (`fps=30`, turned upright), forwards and backwards. Needs ffmpeg.
func oddFiles() async throws {
    for f in try FileManager.default.contentsOfDirectory(atPath: step4.appending(path: "odd").path).filter({ $0.hasSuffix(".mp4") || $0.hasSuffix(".mov") }).sorted() {
        let u = step4.appending(path: "odd/" + f)
        do {
            let v = try await VideoFile(u), raw = FileManager.default.temporaryDirectory.appending(path: "gemx-\(f).raw"), q = Process(); defer { try? FileManager.default.removeItem(at: raw) }
            q.executableURL = URL(fileURLWithPath: "/usr/bin/env"); q.arguments = ["ffmpeg", "-loglevel", "error", "-nostdin", "-y", "-i", u.path, "-vf", "fps=30", "-pix_fmt", "bgra", "-f", "rawvideo", raw.path]; try q.run(); q.waitUntilExit()
            let d = try Data(contentsOf: raw, options: .alwaysMapped), size = 4 * v.width * v.height, theirs = d.count / size; var most = 0.0, shifted = 0, back: [Int] = [], seen = 0
            func off(_ p: CVPixelBuffer, _ t: Int) -> Double {  // every 7th pixel of the green
                guard t >= 0, t < theirs else { return .infinity }
                CVPixelBufferLockBaseAddress(p, .readOnly); defer { CVPixelBufferUnlockBaseAddress(p, .readOnly) }
                let b = CVPixelBufferGetBaseAddress(p)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRow(p); var s = 0, n = 0
                d.withUnsafeBytes { r in for y in stride(from: 0, to: v.height, by: 3) { for x in stride(from: y % 7, to: v.width, by: 7) { s += abs(Int(b[y * row + 4 * x + 1]) - Int(r[t * size + 4 * (y * v.width + x) + 1])); n += 1 } } }
                return Double(s) / Double(n)
            }
            try v.forward(0 ..< v.count) { t, p in let here = off(p, t); most = max(most, here); seen += 1; if off(p, t - 1) < here || off(p, t + 1) < here { shifted += 1 } }
            try v.backward(0 ..< v.count) { t, p in back.append(t); most = max(most, off(p, t)) }
            print("\(f): \(v.width) x \(v.height), \(v.count) frames, ffmpeg \(theirs)")
            check("\(f), frames ffmpeg has more or fewer", Double(abs(v.count - theirs)), 0, ""); check("\(f), frames nearer to ffmpeg's neighbouring one", Double(shifted), 0, "of \(seen)"); check("\(f), worst frame's average difference", most, f.contains("hdr") ? 40 : 3, "grey levels")
            check("\(f), backwards in order", back == Array((0 ..< v.count).reversed()) ? 0 : 1, 0, "")
        } catch { print("\(f): refused: \(error)") }
    }
}

/// Pictures from a file of tightly packed BGRA, as OpenCV read them.
struct RawPictures: Pictures {
    let width: Int, height: Int, data: Data
    var count: Int { data.count / (4 * width * height) }
    func picture(_ t: Int) -> CVPixelBuffer {
        var p: CVPixelBuffer?; CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &p); CVPixelBufferLockBaseAddress(p!, []); defer { CVPixelBufferUnlockBaseAddress(p!, []) }
        let to = CVPixelBufferGetBaseAddress(p!)!, row = CVPixelBufferGetBytesPerRow(p!), w = 4 * width
        data.withUnsafeBytes { d in for y in 0 ..< height { memcpy(to + y * row, d.baseAddress! + (t * height + y) * w, w) } }
        return p!
    }
    func forward(_ range: Range<Int>, _ body: (Int, CVPixelBuffer) throws -> Void) throws { for t in range { try autoreleasepool { try body(t, picture(t)) } } }
    func backward(_ range: Range<Int>, _ body: (Int, CVPixelBuffer) throws -> Void) throws { for t in range.reversed() { try autoreleasepool { try body(t, picture(t)) } } }
}

/// The whole way from OpenCV's pictures ($GEMX_RAW/<film>.raw, 1280 x 720), in the squares of NVIDIA's detector and following the person: what is left between Swift and Python when both
/// read the same pictures.  -> step4/raw-boxes, step4/raw-follow
func fromRaw() throws {
    let raw = URL(fileURLWithPath: ProcessInfo.processInfo.environment["GEMX_RAW"]!), run = BodyFromVideo(weights: step4.appending(path: "weights"))
    let films = try FileManager.default.contentsOfDirectory(atPath: raw.path).filter { $0.hasSuffix(".raw") }.map { String($0.dropLast(4)) }.sorted()
    let sources = try films.map { RawPictures(width: 1280, height: 720, data: try Data(contentsOf: raw.appending(path: $0 + ".raw"), options: .alwaysMapped)) }
    let given = try zip(films, sources).map { n, p in BodyFromVideo.Job(p, name: n, seen: [:], upAndDown: 35, boxes: try Data(contentsOf: step4.appending(path: "boxes/\(n).f32")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }) }
    let followed = try zip(films, sources).map { n, p in let r = try Ref("../step4/follow/" + n); return BodyFromVideo.Job(p, name: n, seen: [Int(try r.numbers("start")[0]): try r.numbers("box")], upAndDown: 35) }
    // `raw boxes NAME`: only in the given squares, -> step4/NAME
    for (folder, jobs) in args.contains("boxes") ? [(args.last!, given)] : [("raw-boxes", given), ("raw-follow", followed)] {
        let to = step4.appending(path: folder); try FileManager.default.createDirectory(at: to, withIntermediateDirectories: true)
        for (j, r) in zip(jobs, try run(jobs, report: { print($0) })) { try r.write(to: to.appending(path: j.name + ".safetensors")) }
    }
}

/// clip FOLDER OUT: the clips (.vrma, .contacts.json) of a folder of gemx's numbers (.safetensors), without the models. Tools/clip_check.py sets them against the Python converter's.
func writeClips(_ from: URL, _ to: URL) throws {
    try FileManager.default.createDirectory(at: to, withIntermediateDirectories: true)
    for f in try FileManager.default.contentsOfDirectory(at: from, includingPropertiesForKeys: nil).filter({ $0.pathExtension == "safetensors" }).sorted(by: { $0.path < $1.path }) {
        let file = try SafetensorsReader(url: f), name = f.deletingPathExtension().lastPathComponent
        func numbers(_ n: String) throws -> [Double] { try file.bytes(n).withUnsafeBytes { p in (0 ..< p.count / 8).map { p.loadUnaligned(fromByteOffset: 8 * $0, as: Double.self) } } }
        func points(_ v: ArraySlice<Double>) -> [Vec3] { stride(from: v.startIndex, to: v.endIndex, by: 3).map { Vec3(v[$0], v[$0 + 1], v[$0 + 2]) } }
        let hips = points(try numbers("hips")[...]), rows = points(try numbers("turns")[...]), w = Joints.count, logits = try numbers("contacts")
        let turns = hips.indices.map { t in (0 ..< w).map { j in let o = 3 * (t * w + j); return Mat3(rows: [rows[o], rows[o + 1], rows[o + 2]]) } }
        let clip = Tidy.Clip(turns: turns, hips: hips, tPose: points(try numbers("tpose")[...]), stray: 0, usedOwnDistance: true, tilt: 0)
        let m = MotionClip(clip, contacts: hips.indices.map { Array(logits[6 * $0 ..< 6 * $0 + 6]) })
        try m.vrma(name: name).write(to: to.appending(path: name + ".vrma")); try m.contactsFile().write(to: to.appending(path: name + ".contacts.json"))
    }
}

/// The same pictures with the blue of one pixel in a hundred changed by one level of 255: nothing anybody could see.
struct Nudged: Pictures {
    let video: any Pictures
    var width: Int { video.width }; var height: Int { video.height }; var count: Int { video.count }
    func nudge(_ t: Int, _ p: CVPixelBuffer) -> CVPixelBuffer {
        var made: CVPixelBuffer?; CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &made); let q = made!
        CVPixelBufferLockBaseAddress(p, .readOnly); CVPixelBufferLockBaseAddress(q, []); defer { CVPixelBufferUnlockBaseAddress(p, .readOnly); CVPixelBufferUnlockBaseAddress(q, []) }
        let from = CVPixelBufferGetBaseAddress(p)!, to = CVPixelBufferGetBaseAddress(q)!.assumingMemoryBound(to: UInt8.self), a = CVPixelBufferGetBytesPerRow(p), b = CVPixelBufferGetBytesPerRow(q)
        for y in 0 ..< height { memcpy(to + y * b, from + y * a, 4 * width); for x in stride(from: (y * 37 + t * 11) % 100, to: width, by: 100) { to[y * b + 4 * x] ^= 1 } }
        return q
    }
    func forward(_ range: Range<Int>, _ body: (Int, CVPixelBuffer) throws -> Void) throws { try video.forward(range) { try body($0, nudge($0, $1)) } }
    func backward(_ range: Range<Int>, _ body: (Int, CVPixelBuffer) throws -> Void) throws { try video.backward(range) { try body($0, nudge($0, $1)) } }
}

/// nudged WEIGHTS OUT film ...: gemx's numbers from pictures changed that little, with the person found in the unchanged ones
func nudged(_ list: [String]) async throws {
    let to = URL(fileURLWithPath: list[1]); try FileManager.default.createDirectory(at: to, withIntermediateDirectories: true); var jobs: [BodyFromVideo.Job] = []
    for f in list.dropFirst(2) { let j = try await BodyFromVideo.Job(URL(fileURLWithPath: f)); jobs.append(.init(Nudged(video: j.video), name: j.name, seen: j.seen)) }
    for (j, r) in zip(jobs, try BodyFromVideo(weights: URL(fileURLWithPath: list[0]))(jobs)) { try r.write(to: to.appending(path: j.name + ".safetensors")) }
}
