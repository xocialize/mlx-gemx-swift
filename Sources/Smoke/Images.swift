// Step 3: the two image models against NVIDIA's own (Tools/images_ref.py). Limits from the port plan, set before any result.
import Foundation
import GEMXConvert
import GEMXImages
import GEMXMotion
import GEMXNetwork
import MLX
import TorchCheckpoint
import simd

let step3 = root.deletingLastPathComponent().appending(path: "step3")
let onCPU = CommandLine.arguments.contains("--cpu")

func convertImages() throws {
    let w = root.deletingLastPathComponent().appending(path: "weights")
    DispatchQueue.concurrentPerform(iterations: 2) { i in
        let m = ImageConverter.Model.allCases[i], start = Date()
        do { let n = try ImageConverter.convert(m, checkpoint: w.appending(path: m.rawValue), to: step3.appending(path: "\(m).safetensors")); print("\(m): \(n) tensors, \(String(format: "%.1f", -start.timeIntervalSinceNow)) s") } catch { fatalError("\(m): \(error)") }
    }
}

extension Ref {
    func array(_ n: String) throws -> MLXArray { MLXArray(try floats(n), file.entries[n]!.shape) }
}
/// Size of the difference over size of the reference
func relative(_ a: MLXArray, _ b: MLXArray) -> Double { let a = a.asType(.float32), b = b.asType(.float32); return Double((sqrt(square(a - b).sum()) / sqrt(square(b).sum())).item(Float.self)) }
func furthest(_ a: MLXArray, _ b: MLXArray) -> Double { Double(abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)) }

/// Points more than 0.1 px away, of all and of those the reference is sure of; the rest's worst; and "seen" switches that differ
struct PointsOff {
    var far = 0, farSure = 0, all = 0, sure = 0, near = 0.0, seen = 0, most = 0.0
    init(_ a: [Float], _ b: [Float]) {
        for o in stride(from: 0, to: b.count, by: 3) {
            let d = Double(hypotf(a[o] - b[o], a[o + 1] - b[o + 1])), s = b[o + 2] > 0.5
            all += 1; sure += s ? 1 : 0; seen += (a[o + 2] > 0.5) != s ? 1 : 0; most = max(most, d)
            if d > 0.1 { far += 1; farSure += s ? 1 : 0 } else { near = max(near, d) }
        }
    }
    static func + (a: PointsOff, b: PointsOff) -> PointsOff { var c = a; c.far += b.far; c.farSure += b.farSure; c.all += b.all; c.sure += b.sure; c.near = max(a.near, b.near); c.seen += b.seen; c.most = max(a.most, b.most); return c }
    var text: String { String(format: "%d of %d points moved (sure ones: %d of %d; up to %.1f px), the rest within %.4f px, %d seen/unseen differ", far, all, farSure, sure, most, near, seen) }
}

func images(_ mode: String) throws {
    print("on the \(onCPU ? "CPU" : "graphics card"), 32 bits")
    try Device.withDefaultDevice(onCPU ? .cpu : .gpu) {
        let points = try PointsModel(file: step3.appending(path: "points.safetensors")), pose = try PoseModel(file: step3.appending(path: "pose.safetensors"))
        switch mode {
        case "stages": try stages(points, pose)
        case "parts": try parts(points, pose)
        case "eight": try eight(points, pose)
        case "flips": try flips(points)
        default: try clips(points, pose)
        }
    }
}

func stages(_ points: PointsModel, _ pose: PoseModel) throws {
    for name in ["points.wave-40", "points.r69-60", "pose.wave-40", "pose.r69-60"] {
        let r = try Ref("../step3/taps/" + name), isPoints = name.hasPrefix("points"), rotary: Rotary = isPoints ? .bfloat16 : .plain, columns = isPoints ? 12 : 16
        print(name)
        let periods = try Ref("../step3/" + (isPoints ? "points" : "pose")).floats("encoder.periods"), t = rotary.table(rows: 16, columns: columns, periods: periods)
        print(String(format: "  position table         most %.2e", max(worst(t.cos, try r.floats("cos")), worst(t.sin, try r.floats("sin")))), isPoints ? "(must be 0)" : "")
        let type: DType = isPoints ? .bfloat16 : .float32, a = (cos: try r.array("cos").asType(type), sin: try r.array("sin").asType(type))
        print(String(format: "  turning NVIDIA's own queries and keys  most %.2e", max(furthest(rotary.turned(try r.array("q0"), a), try r.array("q0_turned")), furthest(rotary.turned(try r.array("k0"), a), try r.array("k0_turned")))), isPoints ? "(must be 0)" : "")
        func see(_ n: String, _ x: MLXArray) {
            guard r.file.entries[n] != nil else { return }
            let b = try! r.array(n), x = x.reshaped(b.shape)
            print("  \(n.padding(toLength: 10, withPad: " ", startingAt: 0))", String(format: "relative %.2e  most %.2e", relative(x, b), furthest(x, b)))
        }
        if isPoints { points.stages(try r.array("input"), see: see) } else {
            let k = try r.floats("K"), box = try r.floats("box"), c = Conditions(frames: 1, features: [], points: [], boxes: box, lens: Lens(focal: k[0], x: k[2], y: k[5]))
            print(String(format: "  placement  most %.2e", worst(c.placement(), try r.floats("cliff"))))
            pose.stages(try r.array("input"), placement: c.placement(), see: see)
        }
    }
}

/// Each part alone, so that nothing one part does is blown up by the next. The limit is the plan's for the encoder.
func parts(_ points: PointsModel, _ pose: PoseModel) throws {
    var table = 0.0, turned = 0.0, layers = [Double](repeating: 0, count: 32), head = 0.0, plain = 0.0, decoder = 0.0
    let unrounded = try PointsModel(file: step3.appending(path: "points.safetensors"), rotary: .plain)
    for n in ["wave-40", "r69-60"] {
        let r = try Ref("../step3/taps/parts." + n), t = try Ref("../step3/taps/points." + n), p = try Ref("../step3/taps/pose." + n), angles = Rotary.bfloat16.table(rows: 16, columns: 12, periods: try Ref("../step3/points").floats("encoder.periods"))
        table = max(table, worst(angles.cos, try t.floats("cos")), worst(angles.sin, try t.floats("sin")))
        let a = (cos: try t.array("cos").asType(.bfloat16), sin: try t.array("sin").asType(.bfloat16))
        for k in ["q0", "k0"] { turned = max(turned, furthest(Rotary.bfloat16.turned(try t.array(k), a), try t.array(k + "_turned"))) }
        var x = try r.array("layer-1")
        for i in 0 ..< 32 { let y = try r.array("layer\(i)"); layers[i] = max(layers[i], relative(points.layer(i, x), y)); x = y }
        head = max(head, relative(points.maps(tokens: try r.array("normed")[0..., 5...]), try r.array("maps")))
        let f = unrounded.features(try t.array("input")[0 ..< 1]).transposed(0, 2, 1); plain = max(plain, relative(f, try r.array("plain").reshaped(f.shape)))
        decoder = max(decoder, relative(pose.decode(tokens: try p.array("normed")[0..., 5...], placement: try p.floats("cliff")).reshaped(-1), try p.array("decoder5").reshaped(-1)))
    }
    print("      each layer alone:", layers.map { String(format: "%.0e", $0) }.joined(separator: " "))
    check("parts, 16-bit position table", table, 0, ""); check("parts, 16-bit turning of queries and keys", turned, 0, "")
    check("parts, worst of the 2D-point encoder's 32 layers, each fed NVIDIA's input", layers.max()!, 1e-4, "relative"); check("parts, 2D-point encoder whole, without the 16-bit rounding", plain, 1e-4, "relative")
    check("parts, map head fed NVIDIA's features", head, 1e-4, "relative"); check("parts, pose decoder fed NVIDIA's features", decoder, 1e-4, "relative")
}

/// The same as images_ref.py's flips: sure points that move when the cut-outs are moved by 1e-7 of themselves, three tries
func flips(_ points: PointsModel) throws {
    let model = try Device.withDefaultDevice(.cpu) { try MotionModel(file: weights) }
    for seed in 1 ... 3 {
        var all = PointsOff([], []), each: [String] = []; var key = MLXRandom.key(UInt64(seed))
        for n in ["getup", "kick", "sit", "walk", "pickup", "r69"] {
            let p = try Ref("../step3/clips/\(n).points"), box = try p.floats("bbx_xys"), x = try p.array("crop77"); var mine: [Float] = []
            let (a, b) = MLXRandom.split(key: key); key = a
            let y = x * (1 + 1e-7 * MLXRandom.normal(x.shape, key: b)); eval(y)
            for s in stride(from: 0, to: p.frames, by: 4) { let e = min(s + 4, p.frames); mine += points.points(y[s ..< e], boxes: Array(box[3 * s ..< 3 * e])) }
            let o = PointsOff(mine, try p.floats("points77")); all = all + o
            // the joints these points give, with NVIDIA's own pose features; beside it the same for NVIDIA's try with this number
            let token = try Ref("../step3/clips/\(n).pose").floats("pose_token"), right = try joints(p, points: try p.floats("points77"), features: token, model), ours = try joints(p, points: mine, features: token, model)
            let theirs = try joints(p, points: try Ref("../step3/tries/\(n).\(seed)").floats("points77"), features: token, model)
            each.append(String(format: "%@ %d (joints %.2f mm at worst, %.2f on average; NVIDIA %.2f, %.2f)", n, o.farSure, apart(ours.tidy, right.tidy), usual(ours.tidy, right.tidy), apart(theirs.tidy, right.tidy), usual(theirs.tidy, right.tidy)))
        }
        print("try \(seed): \(all.farSure) of \(all.sure) sure points moved\n   ", each.joined(separator: "\n    "))
    }
}

func eight(_ points: PointsModel, _ pose: PoseModel) throws {
    var top = [0.0, 0, 0, 0], off = PointsOff([], []), decoding = 0.0
    for n in try FileManager.default.contentsOfDirectory(atPath: root.appending(path: "../step1/references").path).filter({ $0.hasSuffix(".safetensors") }).sorted() {
        let r = try Ref("../step1/references/" + n.dropLast(12)), box = try r.floats("box"), k = try r.floats("K"), x = try r.array("crop77").expandedDimensions(axis: 0), z = try r.array("crop_pose").expandedDimensions(axis: 0)
        let theirs = try r.floats("points77"), maps = points.heatmaps(x), tokens = pose(z, placement: Conditions(frames: 1, features: [], points: [], boxes: box, lens: Lens(focal: k[0], x: k[2], y: k[5])).placement())
        let f = points.features(x).transposed(0, 2, 1), b = try r.array("backbone77").reshaped(f.shape), g = pose.features(z).transposed(0, 2, 1), h = try r.array("backbone_pose").reshaped(g.shape)
        let d = [max(relative(f[0], b[0]), relative(f[1], b[1])), relative(g, h), furthest(maps[0], try r.array("heatmaps_joined")), relative(tokens.reshaped(-1), try r.array("pose_token").reshaped(-1))]
        let o = PointsOff(Heatmaps.points(maps.asArray(Float.self), boxes: box), theirs); top = zip(top, d).map(max); off = off + o
        decoding = max(decoding, worst(Heatmaps.points(try r.floats("heatmaps_joined"), boxes: box), theirs))
        print(pad(r.name), String(format: "encoder %.1e, maps %.1e | encoder %.1e, pose features %.1e |", d[0], d[2], d[1], d[3]), o.text)
    }
    check("eight frames, points from NVIDIA's own maps", decoding, 0, "px"); check("eight frames, 2D-point encoder", top[0], 1e-4, "relative"); check("eight frames, pose encoder", top[1], 1e-4, "relative")
    check("eight frames, points that didn't move", off.near, 0.1, "px")
    print(String(format: "      maps %.1e at most, pose features %.1e relative; ", top[2], top[3]) + off.text)
}

/// A clip's joints from its 2D points and pose features, before the foot step and after step 1's rules
func joints(_ r: Ref, points: [Float], features: [Float], _ model: MotionModel) throws -> (raw: [Vec3], tidy: [Vec3], ownDistance: Bool) {
    let k = try r.floats("K_fullimg"), turns = try r.floats("cam_angvel"), still = stride(from: 0, to: turns.count, by: 6).allSatisfy { Array(turns[$0 ..< $0 + 6]) == [1, 0, 0, 0, 1, 0] }
    let c = Conditions(frames: r.frames, features: features, points: points, boxes: try r.floats("bbx_xys"), lens: Lens(focal: k[0], x: k[2], y: k[5]), cameraTurns: still ? nil : turns)
    let d = Decoded(Device.withDefaultDevice(.cpu) { model(c) }, c, statistics), s = try table.skeleton(identity: d.identity, lengths: d.lengths), t = Tidy.clip(room: d.room, camera: d.camera, contacts: d.contacts, skeleton: s, conditions: c)
    let raw = (0 ..< r.frames).flatMap { s.pose(d.room.turns[$0], hips: d.room.hips[$0]).places }
    let tidy = (0 ..< r.frames).flatMap { t.places($0) }
    return (raw, tidy, t.usedOwnDistance)
}
func usual(_ a: [Vec3], _ b: [Vec3]) -> Double { zip(a, b).map { 1000 * simd_distance($0, $1) }.reduce(0, +) / Double(a.count) }
func apart(_ a: [Vec3], _ b: [Vec3]) -> Double { zip(a, b).map { 1000 * simd_distance($0, $1) }.max()! }

func clips(_ points: PointsModel, _ pose: PoseModel) throws {
    let model = try Device.withDefaultDevice(.cpu) { try MotionModel(file: weights) }, batch = 4
    var ours = PointsOff([], []), nvidia = ours, encoders = [0.0, 0], floors = [0.0, 0], tokens = [0.0, 0], raw = [0.0, 0], tidy = [0.0, 0], paths = 0, decoding = 0.0, seconds = [0.0, 0], frames = 0, average = [0.0, 0], alone = [0.0, 0]
    for n in ["getup", "kick", "sit", "walk", "pickup", "r69"] {
        let p = try Ref("../step3/clips/\(n).points"), q = try Ref("../step3/clips/\(n).pose"), fp = try Ref("../step3/floor/\(n).points"), fq = try Ref("../step3/floor/\(n).pose"), box = try p.floats("bbx_xys"), k = try p.floats("K_fullimg")
        let x = try p.array("crop77"), z = try q.array("crop_pose"), place = Conditions(frames: p.frames, features: [], points: [], boxes: box, lens: Lens(focal: k[0], x: k[2], y: k[5])).placement(), theirs = try p.floats("points77")
        var mine: [Float] = [], token: [Float] = [], maps = 0.0
        let refMaps = try p.array("heatmaps"), rf = try p.array("features"), rg = try q.array("features"); eval(x, z, refMaps, rf, rg)
        for s in stride(from: 0, to: p.frames, by: batch) {
            let e = min(s + batch, p.frames)
            var start = Date(); let m = points.heatmaps(x[s ..< e]); eval(m); seconds[0] -= start.timeIntervalSinceNow
            start = Date(); let t = pose(z[s ..< e], placement: Array(place[3 * s ..< 3 * e])); eval(t); seconds[1] -= start.timeIntervalSinceNow
            maps = max(maps, furthest(m, refMaps[s ..< e])); mine += Heatmaps.points(m.asArray(Float.self), boxes: Array(box[3 * s ..< 3 * e])); token += t.asArray(Float.self)
        }
        frames += p.frames; decoding = max(decoding, worst(Heatmaps.points(try p.floats("heatmaps"), boxes: box), theirs))
        var enc = [0.0, 0], floor = [0.0, 0]; let ff = try fp.array("features"), fg = try fq.array("features")
        for (i, f) in stride(from: 0, to: p.frames, by: 8).enumerated() {
            let a = points.features(x[f ..< f + 1])[0].transposed(1, 0), b = pose.features(z[f ..< f + 1])[0].transposed(1, 0)
            enc = [max(enc[0], relative(a, rf[i].reshaped(a.shape))), max(enc[1], relative(b, rg[i].reshaped(b.shape)))]
            floor = [max(floor[0], relative(ff[i], rf[i])), max(floor[1], relative(fg[i], rg[i]))]
        }
        let rt = try q.floats("pose_token"), ft = try fq.floats("pose_token"), fpts = try fp.floats("points77")
        func worstToken(_ a: [Float]) -> Double { (0 ..< p.frames).map { f in let u = a[1024 * f ..< 1024 * f + 1024], v = rt[1024 * f ..< 1024 * f + 1024]; return Double(sqrt(zip(u, v).map { ($0 - $1) * ($0 - $1) }.reduce(0, +) / v.map { $0 * $0 }.reduce(0, +))) }.max()! }
        let a = try joints(p, points: mine, features: token, model), b = try joints(p, points: theirs, features: rt, model), c = try joints(p, points: fpts, features: ft, model)
        let onlyToken = try joints(p, points: theirs, features: token, model), onlyPoints = try joints(p, points: mine, features: rt, model)
        alone = [max(alone[0], apart(onlyToken.raw, b.raw), apart(onlyToken.tidy, b.tidy)), max(alone[1], apart(onlyPoints.raw, b.raw), apart(onlyPoints.tidy, b.tidy))]
        let o = PointsOff(mine, theirs), w = PointsOff(fpts, theirs), rows = [apart(a.raw, b.raw), apart(c.raw, b.raw)], ends = [apart(a.tidy, b.tidy), apart(c.tidy, b.tidy)], tk = [worstToken(token), worstToken(ft)]
        average[0] += Double(p.frames) * usual(a.tidy, b.tidy); average[1] += Double(p.frames) * usual(c.tidy, b.tidy)
        ours = ours + o; nvidia = nvidia + w; encoders = zip(encoders, enc).map(max); floors = zip(floors, floor).map(max); tokens = zip(tokens, tk).map(max); raw = zip(raw, rows).map(max); tidy = zip(tidy, ends).map(max); paths += a.ownDistance != b.ownDistance ? 1 : 0
        print(pad(n), String(format: "%4d frames", p.frames))
        print(String(format: "   Swift              encoders %.1e %.1e, maps %.1e, pose features %.1e, joints %.3f mm, after step 1's rules %.3f mm; ", enc[0], enc[1], maps, tk[0], rows[0], ends[0]) + o.text)
        print(String(format: "   NVIDIA on the GPU  encoders %.1e %.1e, pose features %.1e, joints %.3f mm, after step 1's rules %.3f mm; ", floor[0], floor[1], tk[1], rows[1], ends[1]) + w.text)
    }
    check("clips, points from NVIDIA's own maps", decoding, 0, "px"); check("clips, 2D-point encoder", encoders[0], 1e-4, "relative"); check("clips, pose encoder", encoders[1], 1e-4, "relative")
    check("clips, points that didn't move", ours.near, 0.1, "px"); check("clips, sure points that moved", 1000 * Double(ours.farSure) / Double(ours.sure), 1, "in 1,000")
    check("clips, joints before the foot step", raw[0], 1, "mm"); check("clips, joints after step 1's rules", tidy[0], 1, "mm"); check("clips, path choices that differ", Double(paths), 0, "of 6")
    check("clips, joints with Swift's pose features and NVIDIA's 2D points", alone[0], 1, "mm")
    print(String(format: "      joints with Swift's 2D points and NVIDIA's pose features: %.3f mm", alone[1]))
    // not the plan's: a limit the port can meet, so that a mistake shows
    func scatter(_ what: String, _ a: Double, _ b: Double) { check("clips, \(what), against NVIDIA's own scatter", a / b, 1.5, "times") }
    scatter("2D-point encoder", encoders[0], floors[0]); scatter("pose encoder", encoders[1], floors[1]); scatter("sure points that moved", Double(ours.farSure), Double(nvidia.farSure))
    scatter("joints before the foot step", raw[0], raw[1]); scatter("joints after step 1's rules", tidy[0], tidy[1])
    print("      Swift: \(ours.text); pose features \(String(format: "%.1e", tokens[0]))")
    print("      NVIDIA's graphics card against its CPU: \(nvidia.text); encoders \(String(format: "%.1e %.1e, pose features %.1e, joints %.3f mm, after step 1's rules %.3f mm", floors[0], floors[1], tokens[1], raw[1], tidy[1]))")
    print(String(format: "      joints after step 1's rules, average over all frames: Swift %.3f mm, NVIDIA's graphics card %.3f mm", average[0] / Double(frames), average[1] / Double(frames)))
    print(String(format: "      GPU memory at most %.1f GB, with both models and the reference results loaded", Double(GPU.peakMemory) / 1e9))
    print(String(format: "      %.0f and %.0f ms a frame, %d at a time (a measurement only under `bridge gpu run`)", 1000 * seconds[0] / Double(frames), 1000 * seconds[1] / Double(frames), batch))
}
