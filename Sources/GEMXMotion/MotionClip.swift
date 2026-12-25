import Foundation
import simd

/// One person's motion as a clip other programs can play: a VRM Animation 1.0 file (.vrma), and beside it how sure GEM-X is that each foot and hand stands still.
///
/// SOMA and VRM share their axes (y up, +x the person's left, facing +z, metres) and their T-pose, so a bone's turn away from the T-pose is its joint's. A bone the
/// model doesn't read well enough isn't in the file at all, so whoever plays it keeps their own: fingers, eyes, jaw. What a player does with the hips is scale
/// their way by its own hips' height over the one in the file, which is this person's.
public struct MotionClip: Sendable {
    /// VRM's name, which bone it hangs from (by place in this list), and SOMA's joint. SOMA's second neck joint has no bone: see `neck`.
    public static let bones: [(name: String, parent: Int, joint: Int)] = {
        var out = [("hips", -1, 0), ("spine", 0, 1), ("chest", 1, 2), ("upperChest", 2, 3), ("neck", 3, 4), ("head", 4, 6)]
        for (side, arm, leg) in [("left", Joints.leftArm, Joints.leftLeg), ("right", Joints.rightArm, Joints.rightLeg)] {
            for (hangsFrom, names, joints) in [(3, ["Shoulder", "UpperArm", "LowerArm", "Hand"], arm), (0, ["UpperLeg", "LowerLeg", "Foot", "Toes"], leg)] {
                for (i, n) in names.enumerated() { out.append((side + n, i == 0 ? hangsFrom : out.count - 1, joints[i])) }
            }
        }
        return out
    }()
    static let neck = 4
    /// The bones GEM-X's six contacts are about, in its order.
    public static let contactBones = FootStep.contacts.map { j in bones.first { $0.joint == j }!.name }
    public static let framesPerSecond = 30

    /// Each bone's place in the T-pose from the bone it hangs from; the hips' from the floor.
    public let rest: [Vec3]
    /// Each bone's turn in the bone it hangs from, away from the T-pose: [bone][frame], (w, x, y, z), neighbours always on the same side.
    public let turns: [[Quat]]
    /// Where the hips are, above the floor; the clip starts over the origin.
    public let hips: [Vec3]
    /// [frame][6], 0 to 1: how sure GEM-X is that the bone stays where it is until the next frame.
    public let contacts: [[Double]]

    public init(_ clip: Tidy.Clip, contacts logits: [[Double]]) {
        let t = clip.tPose, table = Self.bones, start = clip.hips.first ?? .zero
        rest = table.map { $0.parent < 0 ? Vec3(0, -(t.map(\.y).min() ?? 0), 0) : t[$0.joint] - t[table[$0.parent].joint] }
        let room = clip.turns.map { f in table.indices.map { $0 == Self.neck ? Self.neck(f, t) : f[table[$0].joint] } }
        turns = table.indices.map { b in
            var q = room.map { f in Rotation.quaternion(table[b].parent < 0 ? f[b] : f[table[b].parent].transpose * f[b]) }
            for i in q.indices.dropFirst() where simd_dot(q[i], q[i - 1]) < 0 { q[i] = -q[i] }  // or a player turns it the long way round
            return q
        }
        hips = clip.hips.map { Vec3($0.x - start.x, $0.y, $0.z - start.z) }
        contacts = logits.map { $0.map { 1 / (1 + exp(-$0)) } }
    }

    /// Two neck joints as one bone: the first one's turn, swung the shortest way so that the head is where the second one puts it.
    static func neck(_ f: [Mat3], _ t: [Vec3]) -> Mat3 {
        let (lower, upper, head) = (Joints.neck, Joints.neck + 1, Joints.head)
        return between(f[lower] * (t[head] - t[lower]), f[lower] * (t[upper] - t[lower]) + f[upper] * (t[head] - t[upper])) * f[lower]
    }

    /// The shortest turn from one direction to another. Between opposite ones every way round is as short: one of them.
    static func between(_ a: Vec3, _ b: Vec3) -> Mat3 {
        let a = Rotation.unit(a), b = Rotation.unit(b), way = simd_cross(a, b), w = 1 + simd_dot(a, b)
        if w < 1e-12 { return Rotation.matrix(turn: Rotation.unit(simd_cross(a, abs(a.x) < 0.9 ? Vec3(1, 0, 0) : Vec3(0, 1, 0))) * .pi) }
        return Rotation.matrix(Quat(w, way.x, way.y, way.z))
    }

    /// What a file says about who made it and under whose terms. `gemx` is what is true of NVIDIA's weights, and what a clip carries unless told otherwise.
    public struct Credit: Sendable {
        public var model: String, license: String?, notice: String?, attribution: String?
        public init(model: String = "NVIDIA GEM-X", license: String? = nil, notice: String? = nil, attribution: String? = nil) {
            self.model = model; self.license = license; self.notice = notice; self.attribution = attribution
        }

        /// The terms of GEM-X's weights. None of the three asks for a mark on what the model makes; a clip has it so that whoever gets the clip knows.
        /// SAM's terms are kept to in case the image models come from SAM 3D Body, which NVIDIA doesn't state.
        public static let gemx = Credit(
            license: "LicenseRef-NVIDIA-Open-Model",
            notice: "GEM-X is licensed by NVIDIA Corporation under the NVIDIA Open Model License: commercial use is allowed. "
                + "Built with DINOv3: its image models are further-trained versions of Meta's DINOv3, under the DINOv3 License "
                + "(ai.meta.com/resources/models-and-libraries/dinov3-license). They may also come from Meta's SAM 3D Body, which NVIDIA "
                + "doesn't state, so keep to the SAM License as well: not for military or warfare purposes, nuclear industries or "
                + "applications, espionage, or the development or use of guns or illegal weapons. The weights are fetched from NVIDIA's own "
                + "page and converted on the user's Mac, never passed on.",
            attribution: "Licensed by NVIDIA Corporation under the NVIDIA Open Model License. Built with DINOv3")
    }

    /// The .vrma: a glTF 2.0 binary with the bones as nodes that rest unturned in the T-pose, and a key for every frame.
    public func vrma(name: String, credit: Credit = .gemx) throws -> Data {
        let table = Self.bones, n = hips.count
        guard n > 0 else { throw CocoaError(.fileWriteUnknown, userInfo: [NSLocalizedDescriptionKey: "a clip needs a frame"]) }
        let keys = n == 1 ? [0, 0] : Array(0 ..< n)  // a single picture is held: a player that loops one key divides by a length of nought
        var bin = Data(), views: [GLTF.View] = [], accessors: [GLTF.Accessor] = []
        func add(_ v: [Float], _ type: String, _ width: Int, range: Bool = false) -> Int {
            views.append(.init(byteOffset: bin.count, byteLength: 4 * v.count))
            for x in v { withUnsafeBytes(of: x.bitPattern.littleEndian) { bin.append(contentsOf: $0) } }
            accessors.append(.init(bufferView: views.count - 1, count: v.count / width, type: type, min: range ? [Double(v.min()!)] : nil, max: range ? [Double(v.max()!)] : nil))
            return accessors.count - 1
        }
        let times = add(keys.indices.map { Float($0) / Float(Self.framesPerSecond) }, "SCALAR", 1, range: true)
        var samplers = [GLTF.Sampler(input: times, output: add(keys.flatMap { [Float(hips[$0].x), Float(hips[$0].y), Float(hips[$0].z)] }, "VEC3", 3))]
        var channels = [GLTF.Channel(sampler: 0, target: .init(node: 0, path: "translation"))]
        for b in table.indices {
            channels.append(.init(sampler: samplers.count, target: .init(node: b, path: "rotation")))
            samplers.append(.init(input: times, output: add(keys.flatMap { k -> [Float] in let q = turns[b][k]; return [Float(q.y), Float(q.z), Float(q.w), Float(q.x)] }, "VEC4", 4)))
        }
        let nodes = table.indices.map { b -> GLTF.Node in
            let hang = table.indices.filter { table[$0].parent == b }, r = rest[b]
            return .init(name: table[b].name, translation: [r.x, r.y, r.z].map { ($0 * 1e6).rounded() / 1e6 }, children: hang.isEmpty ? nil : hang)
        }
        let credits = [credit.attribution, credit.license].compactMap { $0 }
        let file = GLTF(
            asset: .init(copyright: credits.isEmpty ? nil : credits.joined(separator: ". "), extras: .init(mes: .init(ai_generated: true, model: credit.model, license: credit.license, notice: credit.notice, attribution: credit.attribution))),
            nodes: nodes, animations: [.init(name: name, samplers: samplers, channels: channels)], accessors: accessors, bufferViews: views, buffers: [.init(byteLength: bin.count)],
            extensions: .init(VRMC_vrm_animation: .init(humanoid: .init(humanBones: Dictionary(uniqueKeysWithValues: table.indices.map { (table[$0].name, .init(node: $0)) })))))
        var json = try Self.encoder.encode(file)
        while json.count % 4 != 0 { json.append(0x20) }
        var out = Data()
        for x in [0x4654_6C67, 2, UInt32(12 + 8 + json.count + 8 + bin.count), UInt32(json.count), 0x4E4F_534A] { withUnsafeBytes(of: x.littleEndian) { out.append(contentsOf: $0) } }
        out.append(json)
        for x in [UInt32(bin.count), 0x004E_4942] { withUnsafeBytes(of: x.littleEndian) { out.append(contentsOf: $0) } }
        return out + bin
    }

    /// The contacts as JSON: `still[frame][i]`, how sure GEM-X is that `bones[i]` stays where it is from this frame to the next, 0 to 1.
    public func contactsFile() throws -> Data {
        struct File: Encodable { let fps: Int, frames: Int, bones: [String], still: [[Double]] }
        return try Self.encoder.encode(File(fps: Self.framesPerSecond, frames: contacts.count, bones: Self.contactBones, still: contacts.map { $0.map { ($0 * 1e4).rounded() / 1e4 } }))
    }

    static var encoder: JSONEncoder { let e = JSONEncoder(); e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]; return e }
}

/// The parts of glTF 2.0 and VRMC_vrm_animation 1.0 a clip needs.
private struct GLTF: Encodable {
    struct Mes: Encodable { let ai_generated: Bool, model: String, license: String?, notice: String?, attribution: String? }
    struct Extras: Encodable { let mes: Mes }
    struct Asset: Encodable { var version = "2.0", generator = "mlx-gemx-swift", copyright: String?, extras: Extras }
    struct Scene: Encodable { var nodes = [0] }
    struct Node: Encodable { let name: String, translation: [Double], children: [Int]? }
    struct Sampler: Encodable { let input: Int, output: Int; var interpolation = "LINEAR" }
    struct Target: Encodable { let node: Int, path: String }
    struct Channel: Encodable { let sampler: Int, target: Target }
    struct Animation: Encodable { let name: String, samplers: [Sampler], channels: [Channel] }
    struct Accessor: Encodable { let bufferView: Int; var componentType = 5126; let count: Int, type: String, min: [Double]?, max: [Double]? }
    struct View: Encodable { var buffer = 0; let byteOffset: Int, byteLength: Int }
    struct Buffer: Encodable { let byteLength: Int }
    struct Bone: Encodable { let node: Int }
    struct Humanoid: Encodable { let humanBones: [String: Bone] }
    struct VRMAnimation: Encodable { var specVersion = "1.0"; let humanoid: Humanoid }
    struct Extensions: Encodable { let VRMC_vrm_animation: VRMAnimation }

    let asset: Asset
    var extensionsUsed = ["VRMC_vrm_animation"], scene = 0, scenes = [Scene()]
    let nodes: [Node], animations: [Animation], accessors: [Accessor], bufferViews: [View], buffers: [Buffer], extensions: Extensions
}
