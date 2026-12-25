import Foundation
import Testing
import simd
@testable import GEMXMotion

/// A .vrma read back from its bytes and played, sharing nothing with the writer.
struct Played {
    let json: [String: Any], times: [Float], keys: [[SIMD4<Float>]], hips: [SIMD3<Float>], rest: [Vec3], parent: [Int], names: [String]
    init(_ d: Data) throws {
        func word(_ at: Int) -> Int { Int(d.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: at, as: UInt32.self)) }) }
        #expect(word(0) == 0x4654_6C67 && word(4) == 2 && word(8) == d.count && word(16) == 0x4E4F_534A && word(12) % 4 == 0)
        let bin = 28 + word(12); #expect(word(bin - 4) == 0x004E_4942 && bin + word(bin - 8) == d.count)
        let j = try #require(try JSONSerialization.jsonObject(with: d[20 ..< 20 + word(12)]) as? [String: Any]); json = j
        let acc = j["accessors"] as! [[String: Any]], views = j["bufferViews"] as! [[String: Any]], anim = (j["animations"] as! [[String: Any]])[0], samplers = anim["samplers"] as! [[String: Any]]
        func floats(_ a: Int) -> [Float] {
            let v = views[acc[a]["bufferView"] as! Int], start = bin + (v["byteOffset"] as! Int)
            return stride(from: 0, to: v["byteLength"] as! Int, by: 4).map { o in d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: start + o, as: Float.self) } }
        }
        let nodes = j["nodes"] as! [[String: Any]]; names = nodes.map { $0["name"] as! String }
        rest = nodes.map { let t = $0["translation"] as! [Double]; return Vec3(t[0], t[1], t[2]) }
        var up = [Int](repeating: -1, count: nodes.count); for (i, n) in nodes.enumerated() { for c in n["children"] as? [Int] ?? [] { up[c] = i } }; parent = up
        var k = [[SIMD4<Float>]](repeating: [], count: nodes.count), h: [SIMD3<Float>] = []
        for c in anim["channels"] as! [[String: Any]] {
            let t = c["target"] as! [String: Any], node = t["node"] as! Int, v = floats(samplers[c["sampler"] as! Int]["output"] as! Int)
            if t["path"] as! String == "rotation" { k[node] = stride(from: 0, to: v.count, by: 4).map { SIMD4(v[$0], v[$0 + 1], v[$0 + 2], v[$0 + 3]) } } else { #expect(node == 0); h = stride(from: 0, to: v.count, by: 3).map { SIMD3(v[$0], v[$0 + 1], v[$0 + 2]) } }
        }
        keys = k; hips = h; times = floats(samplers[0]["input"] as! Int)
    }
    /// Each bone's turn and place in the room.
    func pose(_ t: Int) -> (turns: [Mat3], places: [Vec3]) {
        var r: [Mat3] = [], p: [Vec3] = []
        for b in names.indices {
            let q = keys[b][t], own = Mat3(simd_quatd(ix: Double(q.x), iy: Double(q.y), iz: Double(q.z), r: Double(q.w)).normalized)
            if parent[b] < 0 { r.append(own); p.append(Vec3(hips[t])) } else { r.append(r[parent[b]] * own); p.append(p[parent[b]] + r[parent[b]] * rest[b]) }
        }
        return (r, p)
    }
}

/// Standing in a T-pose: arms out, legs down, the neck in two pieces.
let body: [Vec3] = {
    var p = [Vec3](repeating: .zero, count: 77)
    for j in 1 ..< 77 {
        let step: Vec3 = switch j { case 11 ... 38: Vec3(0.12, 0, 0); case 39 ... 66: Vec3(-0.12, 0, 0); case 67: Vec3(0.1, -0.05, 0); case 72: Vec3(-0.1, -0.05, 0); case 70, 71, 75, 76: Vec3(0, -0.03, 0.08); case 68, 69, 73, 74: Vec3(0, -0.4, 0); default: Vec3(0, 0.1, 0.01) }
        p[j] = p[Joints.parents[j]] + step
    }
    return p
}()
func clip(_ turns: [[Mat3]], hips: (Int) -> Vec3 = { _ in Vec3(0, 1, 0) }) -> Tidy.Clip { Tidy.Clip(turns: turns, hips: turns.indices.map(hips), tPose: body, stray: 0, usedOwnDistance: true, tilt: 0) }
let quiet = [Mat3](repeating: Rotation.identity, count: 77)
func contacts(_ n: Int) -> [[Double]] { .init(repeating: [8, -8, 0, 1, 2, 3], count: n) }

@Test func halfTurnsSurviveTheFile() throws {
    // every bone in turn, by exactly half a turn, alone and carrying all that hangs from it
    let axes = [Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1), simd_normalize(Vec3(1, 1, 0)), simd_normalize(Vec3(-1, 0, 1)), simd_normalize(Vec3(1, -2, 3))]
    var frames: [[Mat3]] = []
    for b in MotionClip.bones { for a in axes { for carried in [false, true] {
        let half = 2 * Mat3(columns: (a * a.x, a * a.y, a * a.z)) - Rotation.identity  // exact: no sine or cosine in it
        var f = quiet; for j in 0 ..< 77 { var up = j; while carried && up > b.joint { up = Joints.parents[up] }; if up == b.joint { f[j] = half } }; frames.append(f)
    } } }
    let c = clip(frames), read = try Played(MotionClip(c, contacts: contacts(frames.count)).vrma(name: "half")); var worst = 0.0, off = 0.0
    for t in frames.indices {
        let p = read.pose(t), whole = c.places(t)
        for (b, bone) in MotionClip.bones.enumerated() {
            if b != MotionClip.neck { worst = max(worst, Rotation.degrees(p.turns[b], frames[t][bone.joint])) }
            // the head sits right wherever the neck isn't bent in the middle; then one bone can only point at it
            if bone.name != "head" || Rotation.degrees(frames[t][4], frames[t][5]) < 1e-9 { off = max(off, simd_distance(p.places[b], whole[bone.joint])) }
        }
        for b in read.keys.indices where t > 0 { #expect(simd_dot(read.keys[b][t], read.keys[b][t - 1]) >= 0) }
    }
    #expect(worst < 0.001, "turns off by \(worst) degrees"); #expect(off < 1e-4, "places off by \(off) m")
}

@Test func spinningNeverGoesTheLongWayRound() throws {
    let n = 150, turns = (0 ..< n).map { t in [Mat3](repeating: Tidy.about(y: Double(t) * 2 * .pi / 40), count: 77) }
    let read = try Played(MotionClip(clip(turns), contacts: contacts(n)).vrma(name: "spin"))
    for t in 1 ..< n { #expect(simd_dot(read.keys[0][t], read.keys[0][t - 1]) > 0.99) }
}

@Test func theFileSaysWhatItMust() throws {
    let still = MotionClip(clip([quiet, quiet, quiet]) { Vec3(3 + Double($0), 1, 5) }, contacts: contacts(3))
    let read = try Played(still.vrma(name: "Ann & \"Bo\" /1", credit: .init(license: "LicenseRef-X", notice: "N", attribution: "Built with Y")))
    let asset = read.json["asset"] as! [String: Any], mes = (asset["extras"] as! [String: Any])["mes"] as! [String: Any]
    #expect(asset["copyright"] as? String == "Built with Y. LicenseRef-X" && mes["ai_generated"] as? Bool == true && mes["model"] as? String == "NVIDIA GEM-X" && mes["notice"] as? String == "N")
    let vrm = (read.json["extensions"] as! [String: Any])["VRMC_vrm_animation"] as! [String: Any], human = (vrm["humanoid"] as! [String: Any])["humanBones"] as! [String: [String: Int]]
    #expect(human.count == 22 && human.allSatisfy { read.names[$1["node"]!] == $0 })
    #expect(!human.keys.contains { n in ["Thumb", "Index", "Middle", "Ring", "Little", "Eye", "jaw"].contains { n.contains($0) } })
    #expect(read.times == [0, Float(1) / 30, Float(2) / 30] && read.hips[0] == SIMD3(0, 1, 0) && read.hips[2] == SIMD3(2, 1, 0))
    #expect(abs(read.rest[0].y + body.map(\.y).min()!) < 1e-6)
    // unless told otherwise it has the terms of NVIDIA's weights
    let own = try Played(still.vrma(name: "x")).json["asset"] as! [String: Any], said = (own["extras"] as! [String: Any])["mes"] as! [String: Any]
    #expect(own["copyright"] as? String == "Licensed by NVIDIA Corporation under the NVIDIA Open Model License. Built with DINOv3. LicenseRef-NVIDIA-Open-Model" && (said["notice"] as? String)?.contains("SAM License") == true)
    // told of none, it names the model and claims none
    let bare = try Played(still.vrma(name: "x", credit: .init())).json["asset"] as! [String: Any]
    #expect(bare["copyright"] == nil && (((bare["extras"] as! [String: Any])["mes"]) as! [String: Any]).keys.sorted() == ["ai_generated", "model"])
    // one picture is held for two keys
    #expect(try Played(MotionClip(clip([quiet]), contacts: contacts(1)).vrma(name: "one")).times.count == 2)
    let c = try JSONSerialization.jsonObject(with: still.contactsFile()) as! [String: Any], rows = c["still"] as! [[Double]]
    #expect(c["bones"] as? [String] == ["leftFoot", "leftToes", "rightFoot", "rightToes", "leftHand", "rightHand"] && rows.count == 3 && rows[0] == [0.9997, 0.0003, 0.5, 0.7311, 0.8808, 0.9526])
}

@Test func aNeckBentInTheMiddlePointsAtTheHead() throws {
    // SOMA bends its upper neck joint, which VRM doesn't have: the head must lie that way and keep its own turn
    let bends = [Vec3(0.7, 0, 0), Vec3(0, 0, -0.5), Vec3(0.3, 0.9, 0.2)], lean = Rotation.matrix(turn: Vec3(0.2, 0.4, 0))
    let frames = bends.map { b in (0 ..< 77).map { j in j == 5 ? lean * Rotation.matrix(turn: b) : j == 6 ? Rotation.matrix(turn: -b) : j < 5 ? lean : Rotation.identity } }
    let c = clip(frames), read = try Played(MotionClip(c, contacts: contacts(3)).vrma(name: "neck")), head = 5
    for t in frames.indices {
        let p = read.pose(t), whole = c.places(t), way = simd_normalize(whole[6] - whole[4]), mine = simd_normalize(p.places[head] - p.places[MotionClip.neck])
        #expect(simd_distance(way, mine) < 1e-5 && Rotation.degrees(p.turns[head], frames[t][6]) < 0.001)
        // one bone can't get shorter, so the head is as far past the real one as the bend shortens the neck, and no further
        #expect(simd_distance(p.places[head], whole[6]) < 0.02)
    }
}
