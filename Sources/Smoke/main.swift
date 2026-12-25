// gemx-smoke: the port against NVIDIA's own code. Reference results come from Tools/dump.py, skeleton_table.py and
// rules_ref.py, in $GEMX_REF (default: the trial folder's step2). Every number is the worst over all frames and joints.
//   convert   NVIDIA's checkpoint -> motion.safetensors      skeleton  the skeleton tables, on all clips and 200 random builds
//   network   the motion model, on the CPU (--gpu: on the graphics card)
//   geometry  everything after it, fed NVIDIA's own network output, against NVIDIA's functions in 64 bits
//   whole     saved inputs -> joints, all of it ours         rules     step 1's smoothing, path and height
// The image models (Images.swift; results from Tools/images_ref.py in step3 beside it), on the graphics card (--cpu: on the CPU):
//   convert-images   both checkpoints -> safetensors         stages    every stage of two frames, no limits
//   parts            each part fed NVIDIA's own input        eight     step 1's eight frames, from cut-out to points and features
//   clips            six whole clips, through to the joints flips     how many points move when the cut-outs are moved by 1e-7
//   video            step 4's parts: cut-outs, squares, the frame somebody is found in (results from Tools/video_ref.py, in step4)
//   cuts VIDEO ...  where each video changes to another shot, and what looking for that costs
//   weights FROM OUT [--32]  NVIDIA's files, checked and converted as the engine package does it, in 16 bits
//   engine ...       the engine package through a real MLXServeEngine: see Engine.swift
//   nudged WEIGHTS OUT film ...  how far the joints move when the pictures change by next to nothing
//   clip FOLDER OUT  the .vrma clips of a folder of gemx's numbers, for Tools/clip_check.py
import Foundation
import GEMXConvert
import GEMXImages
import GEMXMotion
import GEMXNetwork
import MLX
import TorchCheckpoint
import simd

setvbuf(stdout, nil, _IOLBF, 0)
setenv("MLX_ENABLE_TF32", "0", 1)
let args = CommandLine.arguments.dropFirst(), mode = args.first ?? "all", gpu = args.contains("--gpu")
let root = URL(fileURLWithPath: ProcessInfo.processInfo.environment["GEMX_REF"] ?? "GEM-X-trial/step2")
let weights = root.appending(path: "motion.safetensors")
var failed: [String] = []
func check(_ what: String, _ value: Double, _ limit: Double, _ unit: String) {
    let ok = value <= limit
    if !ok { failed.append(what) }
    print("\(ok ? "PASS" : "FAIL")  \(what): \(String(format: "%.6g", value)) \(unit) (limit \(String(format: "%g", limit)))")
}

func finish() -> Never { print(failed.isEmpty ? "ALL PASS" : "FAILED: \(failed.joined(separator: "; "))"); exit(failed.isEmpty ? 0 : 1) }

struct Ref: @unchecked Sendable {
    let name: String, file: SafetensorsReader
    init(_ path: String) throws { name = String(path.split(separator: "/").last!); file = try SafetensorsReader(url: root.appending(path: path + ".safetensors")) }
    func numbers(_ n: String) throws -> [Double] {
        let e = file.entries[n], b = try file.bytes(n)
        func all<T>(_: T.Type) -> [T] { b.withUnsafeBytes { p in (0 ..< p.count / MemoryLayout<T>.size).map { p.loadUnaligned(fromByteOffset: $0 * MemoryLayout<T>.size, as: T.self) } } }
        switch e?.dtype {
        case "F64": return all(Double.self)
        case "F32": return all(Float.self).map(Double.init)
        case "I32": return all(Int32.self).map(Double.init)
        default: throw CocoaError(.fileReadCorruptFile)
        }
    }
    func floats(_ n: String) throws -> [Float] { try numbers(n).map { Float($0) } }
    func points(_ n: String) throws -> [Vec3] { let v = try numbers(n); return stride(from: 0, to: v.count, by: 3).map { Vec3(v[$0], v[$0 + 1], v[$0 + 2]) } }
    /// 4x4 matrices of 78 joints a frame -> the 77 joints' axes
    func axes(_ n: String) throws -> [[Mat3]] {
        let v = try numbers(n), t = v.count / (78 * 16)
        return (0 ..< t).map { f in (1 ..< 78).map { j in let o = (f * 78 + j) * 16; return Mat3(rows: [Vec3(v[o], v[o + 1], v[o + 2]), Vec3(v[o + 4], v[o + 5], v[o + 6]), Vec3(v[o + 8], v[o + 9], v[o + 10])]) } }
    }
    var frames: Int { file.entries["bbx_xys"]!.shape[1] }
    func conditions() throws -> Conditions {
        let k = try floats("K_fullimg"), c = try floats("cam_angvel")
        for t in 0 ..< frames where Array(k[9 * t ..< 9 * t + 9]) != Array(k[0 ..< 9]) || k[0] != k[4] { throw CocoaError(.featureUnsupported) }
        let still = stride(from: 0, to: c.count, by: 6).allSatisfy { Array(c[$0 ..< $0 + 6]) == [1, 0, 0, 0, 1, 0] }
        return Conditions(frames: frames, features: try floats("f_imgseq"), points: try floats("kp2d_native77"), boxes: try floats("bbx_xys"), lens: Lens(focal: k[0], x: k[2], y: k[5]), cameraTurns: still ? nil : c)
    }
    func prediction() throws -> Prediction { Prediction(motion: try floats("pred_x"), camera: try floats("pred_cam"), contacts: try floats("static_conf_logits")) }
    /// The parameters NVIDIA saved, 32-bit: w the room, c the camera
    func motion(_ p: String) throws -> BodyMotion {
        let g = try points(p + "_global_orient"), b = try points(p + "_body_pose")
        return BodyMotion(turns: g.indices.map { t in ([g[t]] + b[76 * t ..< 76 * t + 76]).map { Rotation.matrix(turn: $0) } }, hips: try points(p + "_transl"))
    }
}
func worst(_ a: [Float], _ b: [Float]) -> Double { a.count == b.count ? zip(a, b).map { Double(abs($0 - $1)) }.max() ?? 0 : .infinity }
struct Off { var mm = 0.0, degrees = 0.0
    static func most(_ a: [Off]) -> Off { Off(mm: a.map(\.mm).max() ?? 0, degrees: a.map(\.degrees).max() ?? 0) }
    var text: String { String(format: "%9.5f mm %8.5f°", mm, degrees) }
}
func compare(_ m: BodyMotion, _ s: Skeleton, _ places: [Vec3], _ axes: [[Mat3]]) -> Off {
    var o = Off()
    for t in 0 ..< m.frames { let p = s.pose(m.turns[t], hips: m.hips[t]); for j in 0 ..< 77 { o.mm = max(o.mm, 1000 * simd_distance(p.places[j], places[77 * t + j])); o.degrees = max(o.degrees, Rotation.degrees(p.axes[j], axes[t][j])) } }
    return o
}
func each<T>(_ refs: [Ref], _ f: @escaping (Ref) throws -> T) -> [T] {
    var out = [T?](repeating: nil, count: refs.count); let lock = NSLock()
    DispatchQueue.concurrentPerform(iterations: refs.count) { i in
        do { let v = try f(refs[i]); lock.withLock { out[i] = v } } catch { fatalError("\(refs[i].name): \(error)") }
    }
    return out.map { $0! }
}
func pad(_ s: String) -> String { s.padding(toLength: 20, withPad: " ", startingAt: 0) }

if mode == "convert" {
    let w = root.deletingLastPathComponent().appending(path: "weights")
    print("tensors written:", try MotionConverter.convert(checkpoint: w.appending(path: "motion_native77_e774_s292175.ckpt"), statistics: w.appending(path: "motion_stats_raw.npz"), to: weights)); exit(0)
}
if mode == "convert-images" { try convertImages(); exit(0) }
if mode == "nudged" { try await nudged(Array(args.dropFirst())); exit(0) }
if mode == "engine" { try await throughEngine(Array(args.dropFirst())); finish() }
if mode == "weights" {
    let p = args.dropFirst().filter { !$0.hasPrefix("--") }.map { URL(fileURLWithPath: $0) }, start = Date(); guard p.count == 2 else { print("weights FROM OUT"); exit(2) }
    try Conversion.run(Dictionary(uniqueKeysWithValues: Conversion.sources.map { ($0.name, p[0].appending(path: $0.name)) }), to: p[1], half: !args.contains("--32"))
    print(String(format: "checked and converted in %.1f s", -start.timeIntervalSinceNow)); exit(0)
}
let extra: Set = ["long", "two", "one"]
let refs = try FileManager.default.contentsOfDirectory(atPath: root.appending(path: "ref").path).filter { $0.hasSuffix(".safetensors") }.map { String($0.dropLast(12)) }
    .filter { !["fixed", "builds"].contains($0) }.sorted { (extra.contains($0) ? 1 : 0, $0) < (extra.contains($1) ? 1 : 0, $1) }.map { try Ref("ref/" + $0) }
let saved = refs.filter { !extra.contains($0.name) }, fixed = try Ref("ref/fixed"), tableFile = try Ref("skeleton"), table = try SkeletonTable { try tableFile.floats($0) }
let statistics = Statistics(mean: try fixed.floats("stats_mean"), rawSpread: try fixed.floats("stats_raw_std"))
let long = refs.filter { $0.frames > 120 }.count
print("\(saved.count) saved runs and \(refs.count - saved.count) made from them; \(long) longer than 120 frames, \(refs.count - long) not")
/// The clip's skeleton as NVIDIA's code built it
func theirs(_ r: Ref) throws -> Skeleton { Skeleton(offsets: Array(try r.points("offsets").dropFirst()), orient: table.orient) }

if mode == "video" { try await videoParts(); finish() }
if mode == "cuts" { try await cutsIn(Array(args.dropFirst())); exit(0) }
if mode == "odd" { try await oddFiles(); finish() }
if mode == "raw" { try fromRaw(); finish() }
if mode == "clip" { let p = Array(args.dropFirst()); guard p.count == 2 else { print("clip FOLDER OUT"); exit(2) }; try writeClips(URL(fileURLWithPath: p[0]), URL(fileURLWithPath: p[1])); finish() }
if ["stages", "parts", "eight", "clips", "flips"].contains(mode) { try images(mode); finish() }

if mode == "skeleton" || mode == "all" {
    let clips = each(refs) { r -> Double in
        let d = Decoded(try r.prediction(), try r.conditions(), statistics), s = try table.skeleton(identity: d.identity, lengths: d.lengths), o = try r.points("offsets")
        return (1 ..< 77).map { 1000 * simd_distance(s.offsets[$0], o[$0 + 1]) }.max()!
    }
    let b = try Ref("ref/builds"), id = try b.numbers("identity"), len = try b.numbers("scales"), off = try b.points("offsets")
    var most = 0.0, refused = 0
    for i in 0 ..< off.count / 78 {
        guard let s = try? table.skeleton(identity: Array(id[128 * i ..< 128 * i + 128]), lengths: Array(len[57 * i + 1 ..< 57 * i + 57])) else { refused += 1; continue }
        most = max(most, (1 ..< 77).map { 1000 * simd_distance(s.offsets[$0], off[78 * i + $0 + 1]) }.max()!)
    }
    check("skeleton, bones of all clips", clips.max()!, 0.01, "mm")
    check("skeleton, bones of \(off.count / 78) random builds", most, 0.02, "mm"); check("skeleton, builds refused", Double(refused), 0, "builds")
}

var ours: [String: Prediction] = [:]
if ["network", "whole", "all"].contains(mode) {
    try Device.withDefaultDevice(gpu ? .gpu : .cpu) {
        let model = try MotionModel(file: weights)
        check("network, statistics against NVIDIA's", worst(try fixed.floats("stats_mean"), try Ref("motion").floats("stats.mean")) + worst(try fixed.floats("stats_raw_std"), try Ref("motion").floats("stats.std")), 0, "")
        var top = [0.0, 0, 0, 0, 0], flips = [0, 0, 0, 0], frames = 0, seconds = 0.0
        for r in refs {
            let c = try r.conditions(), p = try r.prediction(), seen = c.observations(), theirsSeen = try r.floats("in_obs"), start = Date(), o = model(c)
            seconds += -start.timeIntervalSinceNow; frames += r.frames; ours[r.name] = o
            let d = [worst(seen, theirsSeen), worst(model.condition(c), try r.floats("condition")), worst(o.motion, p.motion), worst(o.camera, p.camera), worst(o.contacts, p.contacts)]
            top = zip(top, d).map(max)
            flips[0] += zip(o.contacts, p.contacts).filter { ($0 > 0) != ($1 > 0) }.count
            flips[1] += stride(from: 2, to: seen.count, by: 3).filter { (seen[$0] > 0.5) != (theirsSeen[$0] > 0.5) }.count
            flips[2] += stride(from: 0, to: o.camera.count, by: 3).filter { (o.camera[$0] == 0.25) != (p.camera[$0] == 0.25) }.count
            flips[3] += c.frames
            if mode == "network" { print(pad(r.name), String(format: "%5d", r.frames), zip(["points", "condition", "motion", "camera", "contacts"], d).map { "\($0) \(String(format: "%.1e", $1))" }.joined(separator: "  ")) }
        }
        let k = gpu ? 10.0 : 1
        check("network, points", top[0], 0, "of the square"); check("network, condition", top[1], 1e-4 * k, "of about \(3)"); check("network, motion", top[2], 1e-3 * k, "standard deviations")
        check("network, camera", top[3], 1e-4 * k, ""); check("network, contacts", top[4], 1e-3 * k, "")
        check("network, yes/no switches that differ (contact, seen, size limit)", Double(flips[0] + flips[1] + flips[2]), 0, "of \(flips[3] * 84)")
        print(String(format: "      %@: %.1f ms a clip second", gpu ? "graphics card" : "CPU", 1000 * seconds / Double(frames) * 30))
    }
}

func geometry(_ title: String, _ rows: [(before: Off, after: Off, before32: Off, after32: Off)]) {
    let b = Off.most(rows.map(\.before)), a = Off.most(rows.map(\.after)), real = zip(refs, rows).filter { !extra.contains($0.0.name) }.map(\.1), b32 = Off.most(real.map(\.before32)), a32 = Off.most(real.map(\.after32))
    check("\(title), before the foot step", b.mm, 0.1, "mm"); check("\(title), before the foot step, turns", b.degrees, 0.01, "°")
    check("\(title), after the foot step", a.mm, 0.1, "mm"); check("\(title), after the foot step, turns", a.degrees, 0.01, "°")
    print("      against NVIDIA's \(real.count) saved 32-bit results: before \(b32.text), after \(a32.text)")
}
typealias Row = (before: Off, after: Off, before32: Off, after32: Off)
func row(_ r: Ref, _ d: Decoded, _ s: Skeleton) throws -> Row {
    let foot = FootStep.correct(d.room, contacts: d.contacts, skeleton: s)
    if r.frames == 1 { return (Off(), Off(), compare(d.room, s, try r.points("joints"), try r.axes("transforms")), Off()) }
    return (compare(d.room, s, try r.points("f64_joints"), try r.axes("f64_transforms")), compare(foot, s, try r.points("f64_post_joints"), try r.axes("f64_post_transforms")),
            compare(d.room, s, try r.points("joints"), try r.axes("transforms")), compare(foot, s, try r.points("post_joints"), try r.axes("post_transforms")))
}
func show(_ rows: [Row]) { for (r, v) in zip(refs, rows) { print(pad(r.name), String(format: "%5d", r.frames), "| 64 bits: before", v.before.text, "after", v.after.text, "| 32 bits: before", v.before32.text, "after", v.after32.text) } }

if mode == "geometry" || mode == "all" {
    let rows = each(refs) { r in try row(r, Decoded(try r.prediction(), try r.conditions(), statistics), try theirs(r)) }
    if mode == "geometry" { show(rows) }
    geometry("geometry", rows)
    // piece by piece from NVIDIA's 32-bit numbers: the chain, the place before the lens, the foot step
    let parts = each(refs) { r -> (chain: Off, lens: Double, foot: Off) in
        let s = try theirs(r), m = try r.motion("w"), d = Decoded(try r.prediction(), try r.conditions(), statistics), logits = d.contacts, f = FootStep.correct(m, contacts: logits, skeleton: s)
        return (compare(m, s, try r.points("joints"), try r.axes("transforms")), zip(d.camera.hips, try r.points("c_transl")).map { 1000 * simd_distance($0, $1) }.max()!,
                r.frames > 1 ? compare(f, s, try r.points("post_joints"), try r.axes("post_transforms")) : Off())
    }
    let chain = Off.most(parts.map(\.chain)), foot = Off.most(parts.map(\.foot))
    check("joints from NVIDIA's own turns, 32 bits", chain.mm, 0.1, "mm"); check("joints from NVIDIA's own turns, 32 bits, turns", chain.degrees, 0.01, "°")
    check("place in front of the lens, 32 bits", parts.map(\.lens).max()!, 0.1, "mm")
    print("      the foot step alone, from NVIDIA's 32-bit turns, against its 32-bit result: \(foot.text)")
}
if mode == "whole" || mode == "all" {
    let mine = ours
    let rows = each(refs) { r -> Row in
        let d = Decoded(mine[r.name]!, try r.conditions(), statistics); return try row(r, d, try table.skeleton(identity: d.identity, lengths: d.lengths))
    }
    if mode == "whole" { show(rows) }
    geometry("whole", rows)
    // step 1's rules on our own output, against step 1's on NVIDIA's
    let list = refs.filter { !["one", "two"].contains($0.name) }
    let tidy = each(list) { r -> (Double, Double, Bool) in
        let c = try r.conditions(), d = Decoded(mine[r.name]!, c, statistics), k = try Ref("rules/" + r.name), g = try k.points("G"), h = try k.points("hips"), v = try k.numbers("gap_tilt")
        let o = Tidy.clip(room: d.room, camera: d.camera, contacts: d.contacts, skeleton: try table.skeleton(identity: d.identity, lengths: d.lengths), conditions: c)
        var turns = 0.0
        for t in 0 ..< r.frames { for j in 0 ..< 77 { let i = 3 * (77 * t + j); turns = max(turns, Rotation.degrees(o.turns[t][j], Mat3(rows: [g[i], g[i + 1], g[i + 2]]))) } }
        return (turns, zip(o.hips, h).map { 1000 * simd_distance($0, $1) }.max()!, o.usedOwnDistance == (v[0] < 10))
    }
    print(String(format: "      the finished motion against step 1's, which began from the 32-bit results: turns %.3f°, hips %.2f mm, other path chosen in %d of %d", tidy.map(\.0).max()!, tidy.map(\.1).max()!, tidy.filter { !$0.2 }.count, tidy.count))
}
if mode == "rules" || mode == "all" {
    let list = refs.filter { !["one", "two"].contains($0.name) }
    let rows = each(list) { r -> (turns: Double, hips: Double, pose: Double, stray: Double, tilt: Double, same: Bool) in
        let k = try Ref("rules/" + r.name), logits = try r.numbers("static_conf_logits")
        let c = Tidy.clip(room: try r.motion("w"), camera: try r.motion("c"), contacts: (0 ..< r.frames).map { Array(logits[6 * $0 ..< 6 * $0 + 6]) }, skeleton: try theirs(r), conditions: try r.conditions())
        let g = try k.points("G"), h = try k.points("hips"), p = try k.points("tpose"), v = try k.numbers("gap_tilt")
        var turns = 0.0
        for t in 0 ..< r.frames { for j in 0 ..< 77 { let o = 3 * (77 * t + j); turns = max(turns, Rotation.degrees(c.turns[t][j], Mat3(rows: [g[o], g[o + 1], g[o + 2]]))) } }
        return (turns, zip(c.hips, h).map { 1000 * simd_distance($0, $1) }.max()!, zip(c.tPose, p).map { 1000 * simd_distance($0, $1) }.max()!, abs(c.stray - v[0]), abs(c.tilt - v[1]), c.usedOwnDistance == (v[0] < 10))
    }
    if mode == "rules" { for (r, v) in zip(list, rows) { print(pad(r.name), String(format: "%5d  turns %.6f°  hips %.5f mm  T-pose %.5f mm  stray %.1e cm  tilt %.1e°", r.frames, v.turns, v.hips, v.pose, v.stray, v.tilt), v.same ? "" : "OTHER PATH") } }
    check("rules, turns", rows.map(\.turns).max()!, 0.01, "°"); check("rules, hips", rows.map(\.hips).max()!, 0.1, "mm"); check("rules, path choices that differ", Double(rows.filter { !$0.same }.count), 0, "of \(rows.count)")
}
finish()
