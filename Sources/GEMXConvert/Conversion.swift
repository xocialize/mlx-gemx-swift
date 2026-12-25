import CryptoKit
import Foundation

/// NVIDIA's release to the folder `gemx` and the engine package read: points, pose, motion and skeleton (.safetensors). Each of NVIDIA's files is checked against the hash it had when this was written.
public enum Conversion {
    public static let repo = "nvidia/GEM-X", revision = "b111f2dcf3ebcf57965fd53499cb645dfa5ba25c"

    public struct Source: Sendable { public let name: String, bytes: Int, sha256: String }
    public static let motion = Source(name: "motion_native77_e774_s292175.ckpt", bytes: 187_134_331, sha256: "c7790f4587e518bcea40cb8281c9be2233d37f6caa668835462542760dcf82aa")
    public static let statistics = Source(name: "motion_stats_raw.npz", bytes: 21_320, sha256: "b7719b634e0fc1f001005605d117d77448c8d4a110923149df58529c68112ed6")
    public static let points = Source(name: ImageConverter.Model.points.rawValue, bytes: 3_388_483_384, sha256: "8e3eec71dbd6bb745eba8c6debe3e4b97bcfd1d01f300099f2eedf50b9a80c8e")
    public static let pose = Source(name: ImageConverter.Model.pose.rawValue, bytes: 3_538_753_341, sha256: "e244d27f2834eb6382c5f6b9cbf2a38681b685514a1b2e86f8f3d2592d614959")
    public static let sources = [motion, statistics, points, pose]

    public static let made = ["points", "pose", "motion", "skeleton"].map { $0 + ".safetensors" }
    public static func isWhole(_ folder: URL) -> Bool { made.allSatisfy { FileManager.default.isReadableFile(atPath: folder.appending(path: $0).path) } }

    public enum Problem: Error, CustomStringConvertible {
        case missing(String), changed(String)
        public var description: String {
            switch self {
            case .missing(let f): return "\(f) isn't there"
            case .changed(let f): return "\(f) isn't the file NVIDIA published at \(repo)@\(revision.prefix(7)): it is damaged or another version. Delete it and fetch it again."
            }
        }
    }

    /// `files`: where each source is, by name. The folder appears only when it is whole. Can be cancelled.
    public static func run(_ files: [String: URL], to folder: URL, half: Bool = true) throws {
        for s in sources { try check(s, files[s.name]) }
        let fm = FileManager.default, parent = folder.deletingLastPathComponent(), work = parent.appending(path: ".converting-\(UUID().uuidString)")
        try fm.createDirectory(at: work, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: work) }
        func to(_ n: String) -> URL { work.appending(path: n + ".safetensors") }
        guard let skeleton = Bundle.module.url(forResource: "skeleton", withExtension: "safetensors") else { throw Problem.missing("skeleton.safetensors, which comes with this package,") }
        try fm.copyItem(at: skeleton, to: to("skeleton"))
        _ = try MotionConverter.convert(checkpoint: files[motion.name]!, statistics: files[statistics.name]!, to: to("motion"))
        for (m, s, n) in [(ImageConverter.Model.points, points, "points"), (.pose, pose, "pose")] { _ = try ImageConverter.convert(m, checkpoint: files[s.name]!, to: to(n), half: half) }
        try Task.checkCancellation()
        if fm.fileExists(atPath: folder.path) { try fm.removeItem(at: folder) }  // one that isn't whole
        try fm.moveItem(at: work, to: folder)
    }

    static func check(_ s: Source, _ file: URL?) throws {
        guard let file, let h = try? FileHandle(forReadingFrom: file) else { throw Problem.missing(s.name) }
        defer { try? h.close() }
        guard try h.seekToEnd() == UInt64(s.bytes) else { throw Problem.changed(s.name) }
        try h.seek(toOffset: 0)
        var hash = SHA256(), more = true
        while more { try Task.checkCancellation(); more = try autoreleasepool { guard let d = try h.read(upToCount: 16 << 20), !d.isEmpty else { return false }; hash.update(data: d); return true } }
        guard hash.finalize().map({ String(format: "%02x", $0) }).joined() == s.sha256 else { throw Problem.changed(s.name) }
    }
}
