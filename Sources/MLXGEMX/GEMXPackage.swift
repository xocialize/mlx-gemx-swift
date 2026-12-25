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

/// NVIDIA GEM-X for the engine's `motionCapture`: a video of one person, up to 60 seconds of it and filmed by a camera that stands still, to the motion of their body as a VRM Animation (`.vrma`). No fingers, no face.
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
        guard let r = request as? MotionCaptureRequest else { throw PackageError.unsupportedCapability(request.capability) }
        try Self.check(r)
        let file = FileManager.default.temporaryDirectory.appending(path: "gemx-\(UUID().uuidString).\(r.video.format.rawValue)"), start = r.start ?? 0
        try r.video.data.write(to: file); defer { try? FileManager.default.removeItem(at: file) }
        func tell(_ s: Stage, _ done: Int, _ of: Int) { RunProgress.report(s == .motion ? .generate : .encode, step: done, totalSteps: of, stage: s.rawValue, totalStages: Stage.allCases.count) }
        func seconds(_ frames: Int) -> Double { start + Double(frames) / VideoFile.rate }
        var read = 0
        do {
            let job = try await BodyFromVideo.Job(file, from: start, to: r.end, point: r.subject.map { ($0.time ?? start, $0.x, $0.y) }, across: r.fieldOfViewDegrees) { tell(.reading, $0, $1); read = $0 }
            // a clip has at least two moments
            guard job.video.count > 1 else { throw PackageError.unsupportedRequestFeature("GEM-X: that is less than a fifteenth of a second of video") }
            let made = try running.body([job], small: running.small) { tell($0, $1, $2) }[0], m = made.motion, n = job.video.count
            try Task.checkCancellation()
            let out = MotionCaptureResponse(
                motion: Motion(data: try m.vrma(name: "motion"), fps: VideoFile.rate, frames: n, bones: MotionClip.bones.map(\.name)),
                contacts: try JSONDecoder().decode(MotionContacts.self, from: try m.contactsFile()), span: .seconds(start, r.end ?? seconds(n)),
                fieldOfViewDegrees: r.fieldOfViewDegrees ?? job.lens.across, fieldOfViewAssumed: r.fieldOfViewDegrees == nil,
                lost: Self.spans(made.person.doubtful).map { .seconds(seconds($0[0]), min(seconds($0[1] + 1), r.end ?? .infinity)) }, severalPeople: job.several, cutFound: !job.cuts.isEmpty)
            tell(.motion, n, n)
            return out
        } catch Person.Problem.nobody {
            return MotionCaptureResponse(motion: nil, span: .seconds(start, r.end ?? seconds(read)), fieldOfViewDegrees: r.fieldOfViewDegrees, fieldOfViewAssumed: false)
        } catch let p as VideoFile.Problem {
            throw PackageError.unsupportedRequestFeature("GEM-X: \(p)")
        }
    }

    /// Runs of frames that follow one another, as first and last.
    nonisolated static func spans(_ frames: [Int]) -> [[Int]] {
        frames.reduce(into: []) { out, t in if let l = out.last, l[1] == t - 1 { out[out.count - 1][1] = t } else { out.append([t, t]) } }
    }

    /// Refuses what GEM-X can't do. The engine has refused most of it already; a package can also be driven without one.
    nonisolated static func check(_ r: MotionCaptureRequest) throws {
        func no(_ s: String) -> PackageError { .unsupportedRequestFeature("GEM-X: " + s) }
        if let why = controls.refusal(for: r) { throw no(why) }
        if let m = r.mode { throw no("it has no mode \"\(m.rawValue)\"") }
        if let k = r.metaData.filter({ $0.value != .null }).keys.min() { throw no("it doesn't know \"\(k)\"") }
        if let f = r.fieldOfViewDegrees, !(1 ... 170).contains(f) { throw no("fieldOfViewDegrees must be between 1 and 170") }
    }

    /// What it can do. It notices hard cuts and says so, but doesn't start afresh after one: it may then follow somebody else.
    public nonisolated static let controls = MotionCaptureControls(maxSeconds: Double(VideoFile.longest) / VideoFile.rate, cameras: [.still], subject: true, fieldOfView: true, fingers: false, contacts: true, worldPath: true, cuts: true, deterministic: true)
}

extension GEMXPackage {
    /// What a clip made with NVIDIA's weights says about their terms, for a host to repeat.
    public nonisolated static let credit = MotionClip.Credit.gemx

    public nonisolated static var registration: PackageRegistration { .of(GEMXPackage.self) }

    public nonisolated static var manifest: PackageManifest {
        PackageManifest(
            license: LicenseDeclaration(
                weightLicense: .nvidiaOpenModel, additionalWeightLicenses: [.dinov3, .sam, .apache2], portCodeLicense: .apache2,
                notices: [
                    LicenseNotice(text: "Licensed by NVIDIA Corporation under the NVIDIA Open Model License. The weights are fetched from NVIDIA's own page and converted on the user's Mac, never passed on.", display: .informational, license: .nvidiaOpenModel,
                                  termsURL: "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/"),
                    LicenseNotice(text: "Built with DINOv3. Both of GEM-X's image models are further-trained versions of Meta's DINOv3.", display: .informational, license: .dinov3, termsURL: "https://ai.meta.com/resources/models-and-libraries/dinov3-license/"),
                    LicenseNotice(text: "Meta's SAM License is kept to as well: the image models may come from SAM 3D Body, which NVIDIA doesn't state. Not for military or warfare purposes, nuclear industries or applications, espionage, or the development or use of guns or illegal weapons.", display: .informational, license: .sam, termsURL: "https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE"),
                ]),
            provenance: Provenance(sourceRepo: Conversion.repo, revision: Conversion.revision, tier: 3),
            requirements: RequirementsManifest(footprints: footprints, requiredBackends: [.metalGPU], os: OSRequirement(minMacOS: SemanticVersion(major: 26, minor: 0, patch: 0)), chipFloor: nil, processEnvironment: ["MLX_ENABLE_TF32": "0"]),
            specialties: [],
            surfaces: [MotionCaptureContract.descriptor(name: "gem-x-motion-capture", summary: "NVIDIA GEM-X: the body motion of one person in a video (up to 60 s, camera standing still, one shot) as a VRM Animation. No fingers, no face.", controls: controls)])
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
