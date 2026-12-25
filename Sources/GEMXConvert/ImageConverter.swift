import Foundation
import TorchCheckpoint

/// NVIDIA's two image checkpoints as safetensors, tensor by tensor, so the 3.5 GB are never in memory at once. Layouts stay
/// PyTorch's; the models turn them when loading. `half`: the encoder in 16 bits, which is all but 0.03 of the 1.7 billion numbers; the small head after it stays in 32.
public enum ImageConverter {
    public enum Model: String, CaseIterable, Sendable { case points = "vitpose.pth", pose = "body_s240000.ckpt" }

    public static func convert(_ model: Model, checkpoint: URL, to out: URL, half: Bool = false) throws -> Int {
        let file = try TorchCheckpoint(url: checkpoint), encoder = model == .points ? "backbone." : "backbone.encoder."
        let all = Dictionary(uniqueKeysWithValues: TorchCheckpoint.tensors(in: file.root["state_dict"])); var used: Set<String> = []
        var tensors: [SafetensorsWriter.Tensor] = []
        func bad(_ s: String) -> MotionConverter.ConvertError { .bad(s) }
        func floats(_ k: String) throws -> [Float] {
            guard let t = all[k], t.dtype == .float32 else { throw bad(k) }
            used.insert(k); return try file.bytes(of: t).withUnsafeBytes { p in (0 ..< p.count / 4).map { p.loadUnaligned(fromByteOffset: 4 * $0, as: Float.self) } }
        }
        func data(_ v: [Float]) -> Data { v.withUnsafeBytes { Data($0) } }
        func add(_ to: String, _ shape: [Int], _ bytes: @escaping () throws -> Data) {
            let small = half && to.hasPrefix("encoder.")
            tensors.append(.init(name: to, dtype: small ? .float16 : .float32, shape: shape) { try Task.checkCancellation(); return small ? try halved(bytes(), to) : try bytes() })
        }
        func copy(_ from: String, _ to: String, _ shape: [Int]) throws {
            guard let t = all[from], t.dtype == .float32, t.shape == shape else { throw bad("\(from): \(all[from]?.shape ?? [])") }
            used.insert(from); add(to, shape) { try file.bytes(of: t) }
        }
        func join(_ from: [String], _ to: String, _ shape: [Int]) throws {
            let v = try from.flatMap(floats)
            guard v.count == shape.reduce(1, *) else { throw bad(to) }
            let d = data(v); add(to, shape) { d }
        }
        func pair(_ from: String, _ to: String, _ i: Int, _ o: Int, bias: Bool = true) throws { try copy(from + ".weight", to + ".weight", [o, i]); if bias { try copy(from + ".bias", to + ".bias", [o]) } }
        func norm(_ from: String, _ to: String, _ n: Int) throws { try copy(from + ".weight", to + ".weight", [n]); try copy(from + ".bias", to + ".bias", [n]) }

        try copy(encoder + "patch_embed.proj.weight", "encoder.patch.weight", [1280, 3, 16, 16]); try copy(encoder + "patch_embed.proj.bias", "encoder.patch.bias", [1280])
        try join([encoder + "cls_token", encoder + "storage_tokens"], "encoder.first_tokens", [1, 5, 1280]); used.insert(encoder + "mask_token")  // for training only
        try norm(encoder + "norm", "encoder.norm", 1280)
        guard let p = all[encoder + "rope_embed.periods"], p.shape == [16] else { throw bad("periods") }
        used.insert(encoder + "rope_embed.periods")
        let raw = try file.bytes(of: p), periods: Data = p.dtype == .float32 ? raw : data(raw.withUnsafeBytes { b in (0 ..< 16).map { Float(bitPattern: UInt32(b.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self)) << 16) } })
        guard p.dtype == (model == .points ? .bfloat16 : .float32) else { throw bad("periods are \(p.dtype)") }
        tensors.append(.init(name: "encoder.periods", dtype: .float32, shape: [16]) { periods })
        for i in 0 ..< 32 {
            let a = "\(encoder)blocks.\(i).", b = "encoder.blocks.\(i)."
            try norm(a + "norm1", b + "norm1", 1280); try norm(a + "norm2", b + "norm2", 1280); try copy(a + "ls1.gamma", b + "scale1", [1280]); try copy(a + "ls2.gamma", b + "scale2", [1280])
            try copy(a + "attn.qkv.weight", b + "attn.qkv.weight", [3840, 1280]); try pair(a + "attn.proj", b + "attn.proj", 1280, 1280)
            // the bias counts only where its mask is 1; in both files both are 0 throughout
            guard zip(try floats(a + "attn.qkv.bias"), try floats(a + "attn.qkv.bias_mask")).allSatisfy({ $0 * $1 == 0 }) else { throw bad("\(a)attn.qkv has a bias") }
            try pair(a + "mlp.w1", b + "mlp.w1", 1280, 5120); try pair(a + "mlp.w2", b + "mlp.w2", 1280, 5120); try pair(a + "mlp.w3", b + "mlp.w3", 5120, 1280)
        }
        switch model {
        case .points:
            for (i, from) in [1280, 256].enumerated() {
                let h = "keypoint_head.deconv_layers.", u = "upsamplers.\(i)."
                try copy("\(h)\(3 * i).weight", u + "up.weight", [from, 256, 4, 4])
                for (k, to) in [("weight", "weight"), ("bias", "bias"), ("running_mean", "mean"), ("running_var", "variance")] { try copy("\(h)\(3 * i + 1).\(k)", u + to, [256]) }
                used.insert("\(h)\(3 * i + 1).num_batches_tracked")
            }
            try copy("keypoint_head.final_layer.weight", "final.weight", [77, 256, 1, 1]); try copy("keypoint_head.final_layer.bias", "final.bias", [77])
        case .pose:
            let h = "soma_head."
            try join([h + "init_pose", h + "init_shape", h + "init_cam"], "start", [1, 649]); try pair(h + "init_to_token", "start_linear", 652, 1024); try copy(h + "transformer.pos_embedding", "place", [1, 1, 1024])
            for i in 0 ..< 6 {
                let a = "\(h)transformer.transformer.layers.\(i).", b = "layers.\(i)."
                try norm(a + "0.norm", b + "own.norm", 1024); try norm(a + "1.norm", b + "picture.norm", 1024); try norm(a + "2.norm", b + "norm", 1024)
                guard let t = all[a + "0.fn.to_qkv.weight"], t.shape == [1536, 1024], t.dtype == .float32 else { throw bad("to_qkv") }
                used.insert(a + "0.fn.to_qkv.weight")
                let cut = 512 * 1024 * 4
                tensors.append(.init(name: b + "own.q.weight", dtype: .float32, shape: [512, 1024]) { Data(try file.bytes(of: t).prefix(cut)) })
                tensors.append(.init(name: b + "own.kv.weight", dtype: .float32, shape: [1024, 1024]) { Data(try file.bytes(of: t).dropFirst(cut)) })
                try pair(a + "1.fn.to_q", b + "picture.q", 1024, 512, bias: false); try pair(a + "1.fn.to_kv", b + "picture.kv", 1280, 1024, bias: false)
                try pair(a + "0.fn.to_out.0", b + "own.out", 512, 1024); try pair(a + "1.fn.to_out.0", b + "picture.out", 512, 1024)
                try pair(a + "2.fn.net.0", b + "first", 1024, 1024); try pair(a + "2.fn.net.3", b + "second", 1024, 1024)
            }
            for k in all.keys where ["decpose.", "decshape.", "deccam."].contains(where: { k.hasPrefix(h + $0) }) { used.insert(k) }  // see PoseModel
        }
        let left = Set(all.keys).subtracting(used)
        guard left.isEmpty else { throw bad("unexpected tensors: \(left.sorted().prefix(5))") }
        try SafetensorsWriter.write(tensors, metadata: ["source": "nvidia GEM-X \(model.rawValue)"], to: out)
        return tensors.count
    }

    /// 32-bit numbers rounded to 16, ties to even. None of NVIDIA's is too large for it.
    static func halved(_ d: Data, _ name: String) throws -> Data {
        let n = d.count / 4; var out = Data(count: 2 * n), largest: Float16 = 0
        d.withUnsafeBytes { a in out.withUnsafeMutableBytes { b in
            let from = a.bindMemory(to: Float.self), to = b.bindMemory(to: Float16.self)
            for i in 0 ..< n { let v = Float16(from[i]); to[i] = v; largest = Swift.max(largest, v.magnitude) }
        } }
        guard largest.isFinite else { throw MotionConverter.ConvertError.bad("\(name) has a number too large for 16 bits") }
        return out
    }
}
