import Foundation
import GEMXConvert
import MLXToolKit

/// Where the weights are (C9). They come from NVIDIA's own page, `nvidia/GEM-X` at one fixed version (four files, 7.1 GB), and are never mirrored. The first `load()` converts them on this Mac
/// (`Conversion`: each file checked by its SHA-256, no pickle code is run) into `<store>/models--nvidia--GEM-X/mlx-gemx/<version>/`, 3.7 GB beside the download, so removing the model removes both.
///
/// A folder given here wins over the store and never touches the network.
public struct GEMXConfiguration: PackageConfiguration, ModelStorable {
    /// The conversion's folder under NVIDIA's: the release, and the number this package gives its own format.
    static let made = "mlx-gemx/b111f2d-fp16-1"

    /// A finished conversion (`Conversion.run`, or `gemx-smoke weights`). Not saved with the configuration: it belongs to one Mac.
    public var converted: URL?
    /// A folder with NVIDIA's four files.
    public var downloads: URL?
    /// Set by the engine. Not saved either.
    public var modelsRootDirectory: URL?

    public init(converted: URL? = nil, downloads: URL? = nil, modelsRootDirectory: URL? = nil) { self.converted = converted; self.downloads = downloads; self.modelsRootDirectory = modelsRootDirectory }
    private enum CodingKeys: CodingKey {}
    public init(from decoder: Decoder) throws { self.init() }
    public func encode(to encoder: Encoder) throws { _ = encoder.container(keyedBy: CodingKeys.self) }

    /// Where the conversion is or will be.
    func target(_ root: URL? = nil) -> URL? { converted ?? ModelStore(root: root ?? modelsRootDirectory).directory(for: Conversion.repo)?.appending(path: Self.made) }
    func ready(_ root: URL? = nil) -> URL? { target(root).flatMap { Conversion.isWhole($0) ? $0 : nil } }

    /// NVIDIA's files by name, those that are there: in the hub client's snapshot, or as the engine lays them down.
    func sources(_ root: URL? = nil) -> [String: URL] {
        let store = ModelStore(root: root ?? modelsRootDirectory)
        let places = downloads.map { [$0] } ?? [store.snapshotDirectory(for: Conversion.repo, revision: Conversion.revision), store.directory(for: Conversion.repo)].compactMap { $0 }
        return Dictionary(uniqueKeysWithValues: Conversion.sources.compactMap { s in places.map { $0.appending(path: s.name) }.first { FileManager.default.fileExists(atPath: $0.path) }.map { (s.name, $0) } })
    }
}

extension GEMXConfiguration: WeightSourcing {
    public var weightSources: [WeightSource] { [WeightSource(role: "gem-x", repo: Conversion.repo, revision: Conversion.revision, matching: Conversion.sources.map(\.name))] }
    /// Nothing is missing once the conversion is there, even if NVIDIA's files are gone.
    public func missingWeightSources(storeRoot: URL?) -> [WeightSource] { ready(storeRoot) != nil || sources(storeRoot).count == Conversion.sources.count ? [] : weightSources }
}

extension GEMXConfiguration: WeightPrewarming { public var prewarmPaths: [URL] { ready().map { [$0] } ?? [] } }
/// One lane: the image encoders in 16 bits, the rest in 32.
extension GEMXConfiguration: QuantConfigured { public var quant: Quant { .fp16 } }

extension GEMXConfiguration: WorkloadDeclaring {
    /// Frames at 30 a second, of the part that is read.
    public func workloadUnits(for request: any CapabilityRequest) -> Double? {
        guard let r = request as? MotionCaptureRequest, let end = r.end ?? r.video.durationSeconds else { return nil }
        return max(0, (end - (r.start ?? 0)) * 30).rounded()
    }
}
