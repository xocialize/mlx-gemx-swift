import Foundation
import TorchCheckpoint

/// NVIDIA's motion checkpoint and its statistics as one safetensors file. The names stay NVIDIA's, but for the numbered
/// parts, which get words. The two copies of the sine table are left out but for the one row the model ever reads.
public enum MotionConverter {
    public enum ConvertError: Error { case bad(String) }

    public static func convert(checkpoint: URL, statistics: URL, to out: URL) throws -> Int {
        let file = try TorchCheckpoint(url: checkpoint), prefix = "pipeline.denoiser3d."
        var tensors: [SafetensorsWriter.Tensor] = [], tables: [Data] = []
        for (name, t) in TorchCheckpoint.tensors(in: file.root["state_dict"]) {
            guard name.hasPrefix(prefix), t.dtype == .float32 else { throw ConvertError.bad("unexpected tensor \(name)") }
            let key = String(name.dropFirst(prefix.count))
            if key.hasSuffix("sequence_pos_encoder.pe") {
                guard t.shape == [5000, 1, 512] else { throw ConvertError.bad("sine table \(t.shape)") }
                tables.append(try file.bytes(of: t)); continue
            }
            tensors.append(.init(name: rename(key), dtype: .float32, shape: t.shape) { try file.bytes(of: t) })
        }
        guard tables.count == 2, tables[0] == tables[1] else { throw ConvertError.bad("two equal sine tables expected") }
        let row = tables[0].subdata(in: 999 * 2048 ..< 1000 * 2048)
        tensors.append(.init(name: "denoiser.time_row", dtype: .float32, shape: [512]) { row })
        let stats = try ZipArchive(url: statistics)
        guard String(decoding: try stats.bytes("layout_name.npy").filter { $0 != 0 }, as: UTF8.self).contains("soma_native_fixed_gs1_v1_655") else { throw ConvertError.bad("statistics of another layout") }
        for n in ["mean", "std"] {
            let d = Data(try stats.bytes("\(n).npy")), start = 10 + Int(d[8]) + Int(d[9]) << 8, head = String(decoding: d[10 ..< start], as: UTF8.self)
            guard d[6] == 1, head.contains("'<f4'"), head.contains("(655,)"), d.count == start + 655 * 4 else { throw ConvertError.bad("statistics file \(n)") }
            let body = d.subdata(in: start ..< d.count)
            tensors.append(.init(name: "stats.\(n)", dtype: .float32, shape: [655]) { body })
        }
        try SafetensorsWriter.write(tensors, metadata: ["source": "nvidia GEM-X motion_native77_e774_s292175.ckpt + motion_stats_raw.npz"], to: out)
        return tensors.count
    }

    static func rename(_ key: String) -> String {
        for (a, b) in [("embed_timestep.time_embed.0", "time_embed.first"), ("embed_timestep.time_embed.2", "time_embed.second"), ("cliffcam_embedder.0", "cliffcam_embedder.first"),
                       ("cliffcam_embedder.3", "cliffcam_embedder.second"), ("cam_angvel_embedder.0", "cam_angvel_embedder.first"), ("cam_angvel_embedder.3", "cam_angvel_embedder.second"),
                       ("imgseq_embedder.0", "imgseq_embedder.norm"), ("imgseq_embedder.1", "imgseq_embedder.linear")] where key.contains(a) { return key.replacingOccurrences(of: a, with: b) }
        return key
    }
}
