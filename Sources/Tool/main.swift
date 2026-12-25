// gemx: a video of one person, up to 60 seconds, to the motion of 77 joints.
//   gemx --weights FOLDER [--fov DEGREES] [--boxes FOLDER] --out FOLDER film.mp4 ...
// --fov: how much the lens sees from top to bottom, if known. --boxes: <film>.f32 with a square (x, y, size) a frame, to skip finding the person.
import Foundation
import GEMXVideo

setvbuf(stdout, nil, _IOLBF, 0); setenv("MLX_ENABLE_TF32", "0", 1)
func stop(_ s: String) -> Never { FileHandle.standardError.write(Data((s + "\n").utf8)); exit(1) }
func ranges(_ v: [Int]) -> String {
    var out: [ClosedRange<Int>] = []
    for t in v { if let l = out.last, l.upperBound == t - 1 { out[out.count - 1] = l.lowerBound ... t } else { out.append(t ... t) } }
    return out.map { $0.count == 1 ? "\($0.lowerBound)" : "\($0.lowerBound)-\($0.upperBound)" }.joined(separator: ", ")
}
var options: [String: String] = [:], films: [URL] = [], rest = CommandLine.arguments.dropFirst()
while let a = rest.popFirst() {
    if a.hasPrefix("--") { guard ["--weights", "--fov", "--boxes", "--out"].contains(a), let v = rest.popFirst() else { stop("gemx --weights FOLDER [--fov DEGREES] [--boxes FOLDER] --out FOLDER film.mp4 ...") }; options[a] = v } else { films.append(URL(fileURLWithPath: a)) }
}
guard let weights = options["--weights"], let out = options["--out"].map({ URL(fileURLWithPath: $0) }), !films.isEmpty else { stop("gemx --weights FOLDER [--fov DEGREES] [--boxes FOLDER] --out FOLDER film.mp4 ...") }
let fov = options["--fov"].map { v -> Double in guard let d = Double(v), d > 1, d < 170 else { stop("--fov takes degrees") }; return d }
var jobs: [BodyFromVideo.Job] = [], bad = false
for f in films {
    do {
        let name = f.deletingPathExtension().lastPathComponent, boxes = try options["--boxes"].map { d in try Data(contentsOf: URL(fileURLWithPath: d).appending(path: name + ".f32")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }, start = Date()
        let j = try await BodyFromVideo.Job(f, upAndDown: fov, boxes: boxes); jobs.append(j)
        if let b = boxes, b.count != 3 * j.video.count { stop("\(name): \(b.count / 3) squares for \(j.video.count) frames") }
        print("\(name): \(j.video.width) x \(j.video.height), \(j.video.count) frames, read in \(String(format: "%.1f", -start.timeIntervalSinceNow)) s" + (boxes == nil ? ", somebody seen in \(j.seen.count)" : ""))
    } catch { print("\(f.lastPathComponent): \(error)"); bad = true }
}
if !jobs.isEmpty {
    do {
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        for (j, r) in zip(jobs, try BodyFromVideo(weights: URL(fileURLWithPath: weights))(jobs, report: { print($0) })) {
            try r.write(to: out.appending(path: j.name + ".safetensors"))
            print("\(j.name): started in frame \(r.person.start)" + (r.person.doubtful.isEmpty ? "" : ", may have lost the person in \(r.person.doubtful.count) of \(j.video.count) frames: \(ranges(r.person.doubtful))") + (r.clip.usedOwnDistance ? "" : ", distance from the 2D points"))
        }
    } catch { stop("\(error)") }
}
exit(bad ? 1 : 0)
