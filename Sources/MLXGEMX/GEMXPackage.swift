import Foundation
import GEMXConvert
import GEMXMotion
import GEMXVideo
import MLX
import MLXToolKit

public enum GEMXPackageError: Error, CustomStringConvertible {
    case noWeights
    public var description: String {
        "GEM-X's weights aren't there. The engine fetches them from NVIDIA's page into its models folder and this package converts them on this Mac; without a models folder, set `downloads` or `converted` in GEMXConfiguration."
    }
}

/// NVIDIA GEM-X for the engine: a video of one person, up to 60 seconds and filmed by a camera that stands still, to the motion of their body as a VRM Animation (`.vrma`). No fingers, no face.
///
/// **It answers `videoAnalysis` for now, and only to the prompt `motion.capture`** (`MotionCapture`): the engine has no capability for motion. It shouldn't be offered in an app before it does.
///
/// One image model is in memory at a time: `load()` keeps only the small motion model, and a run reads each image model from disk and lets it go. Progress comes as four stages with their frames:
/// reading and finding the person, 2D points, pose features (all `encode`), and the motion (`generate`). A cancelled task stops at the next frame.
///
/// The measured accuracy is with `MLX_ENABLE_TF32=0`, which is the host's to set (see `processEnvironment` in the manifest).
@InferenceActor
public final class GEMXPackage: ModelPackage {
    public typealias Configuration = GEMXConfiguration
    let configuration: GEMXConfiguration
    var running: (body: BodyFromVideo, small: BodyFromVideo.Small)?

    public nonisolated init(configuration: GEMXConfiguration) { self.configuration = configuration }

    public func load() async throws {
        guard running == nil else { return }
        let body = BodyFromVideo(weights: try Self.weights(configuration))
        running = (body, try body.small())
    }
    public func unload() async { running = nil; Memory.clearCache() }

    /// The conversion, made first if it isn't there.
    nonisolated static func weights(_ c: GEMXConfiguration) throws -> URL {
        if let there = c.ready() { return there }
        let sources = c.sources()
        guard let target = c.target(), sources.count == Conversion.sources.count else { throw GEMXPackageError.noWeights }
        try Conversion.run(sources, to: target)
        return target
    }

    public func run(_ request: any CapabilityRequest) async throws -> any CapabilityResponse {
        try Task.checkCancellation()
        guard let running else { throw PackageError.notLoaded }
        guard let r = request as? VideoAnalysisRequest else { throw PackageError.unsupportedCapability(request.capability) }
        let fov = try Self.fov(r)
        let file = FileManager.default.temporaryDirectory.appending(path: "gemx-\(UUID().uuidString).\(r.video.format.rawValue)")
        try r.video.data.write(to: file); defer { try? FileManager.default.removeItem(at: file) }
        func tell(_ s: Stage, _ done: Int, _ of: Int) { RunProgress.report(s == .motion ? .generate : .encode, step: done, totalSteps: of, stage: s.rawValue, totalStages: Stage.allCases.count) }
        var size = (0, 0)
        do {
            let job = try await BodyFromVideo.Job(file, across: fov) { tell(.reading, $0, $1); size = ($0, $1) }
            let made = try running.body([job], small: running.small) { tell($0, $1, $2) }[0], m = made.motion
            try Task.checkCancellation()
            let lost = made.person.doubtful, out = MotionCapture.Result(vrma: try m.vrma(name: "motion"), contacts: try m.contactsFile(), frames: job.video.count, bones: MotionClip.bones.map(\.name), fov: job.lens.across, guessed: fov == nil,
                                                                        warnings: lost.isEmpty ? [] : [.init(code: "person_lost", frames: MotionCapture.spans(lost))])
            tell(.motion, job.video.count, job.video.count)
            return try Self.answer(out)
        } catch Person.Problem.nobody {
            return try Self.answer(.init(vrma: nil, contacts: nil, frames: size.0, bones: [], fov: fov, guessed: fov == nil, warnings: [.init(code: "person_not_found", frames: [])]))
        } catch let p as VideoFile.Problem {
            throw PackageError.unsupportedRequestFeature("GEM-X: \(p)")
        }
    }

    nonisolated static func answer(_ r: MotionCapture.Result) throws -> VideoAnalysisResponse {
        let e = JSONEncoder(); e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]; return VideoAnalysisResponse(text: String(decoding: try e.encode(r), as: UTF8.self))
    }

    /// The camera's angle, after refusing what GEM-X can't do.
    nonisolated static func fov(_ r: VideoAnalysisRequest) throws -> Double? {
        func no(_ s: String) -> PackageError { .unsupportedRequestFeature("GEM-X: " + s) }
        guard r.prompt == MotionCapture.prompt else { throw no("it only turns a video into motion, for the prompt \"\(MotionCapture.prompt)\"; it can't answer questions about a video") }
        if let m = r.mode { throw no("it has no mode \"\(m.rawValue)\"") }
        var fov: Double?
        for (k, v) in r.metaData.sorted(by: { $0.key < $1.key }) {
            switch (k, v) {
            case (_, .null): continue
            case ("fov_x_deg", .double(let d)) where d > 1 && d < 170: fov = d
            case ("fov_x_deg", .int(let d)) where d > 1 && d < 170: fov = Double(d)
            case ("fov_x_deg", _): throw no("fov_x_deg must be a number of degrees between 1 and 170")
            default: throw no("it doesn't know \"\(k)\"; it takes fov_x_deg")
            }
        }
        return fov
    }
}

extension GEMXPackage {
    public nonisolated static var registration: PackageRegistration { .of(GEMXPackage.self) }

    public nonisolated static var manifest: PackageManifest {
        PackageManifest(
            license: LicenseDeclaration(
                weightLicense: .nvidiaOpenModel, additionalWeightLicenses: [.dinov3, .apache2], portCodeLicense: .apache2,
                notices: [
                    LicenseNotice(text: "Licensed by NVIDIA Corporation under the NVIDIA Open Model License. The weights are fetched from NVIDIA's own page and converted on this Mac, never passed on.", display: .informational, license: .nvidiaOpenModel,
                                  termsURL: "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/"),
                    LicenseNotice(text: "Built with DINOv3. Both of GEM-X's image models are further-trained versions of Meta's DINOv3.", display: .informational, license: .dinov3, termsURL: "https://ai.meta.com/resources/models-and-libraries/dinov3-license/"),
                ]),
            provenance: Provenance(sourceRepo: Conversion.repo, revision: Conversion.revision, tier: 3),
            requirements: RequirementsManifest(footprints: footprints, requiredBackends: [.metalGPU], os: OSRequirement(minMacOS: SemanticVersion(major: 26, minor: 0, patch: 0)), chipFloor: nil, processEnvironment: ["MLX_ENABLE_TF32": "0"]),
            specialties: [],
            surfaces: [VideoAnalysisContract.descriptor(name: "gem-x-motion-capture", summary: "NVIDIA GEM-X: the body motion of the one person in a video (up to 60 s, camera standing still) as a VRM Animation. Only for the prompt \"\(MotionCapture.prompt)\"; it doesn't describe videos. A stand-in until the engine has a capability for motion.")])
    }

    /// Measured through MLXServeEngine on 2026-12-25 (`gemx-smoke engine`, M5 Max, release build, mlx-swift 0.33.2, mlx-engine-swift 0.87.0), each in a process of its own, the most memory the system ever counted for it:
    ///
    ///     5 s of 1080p  3.73 GB      60 s of 1080p  4.12 GB      60 s of 4K  4.13 GB      between runs  0.2 to 0.7 GB
    ///
    /// The rest is reserved with a fifth on top. More than 1,800 frames (60 s) is refused by the engine before anything is read, if the request says how long the video is, and otherwise by this package.
    nonisolated static var footprints: [QuantFootprint] {
        [QuantFootprint(quant: .fp16, residentBytes: 700_000_000, peakActivationBytes: 4_100_000_000, expectedWeightReadBytesPerRun: 3_547_616_320,
                        activationScaling: ActivationScaling(axis: .frames, baseBytes: 3_640_000_000, bytesPerUnit: 250_000, measuredCeiling: Double(VideoFile.longest)))]
    }
}
