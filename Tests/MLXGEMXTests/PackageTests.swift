import CryptoKit
import Foundation
import MLXServeConformance
import MLXServeCore
import MLXToolKit
import Testing
@testable import GEMXConvert
@testable import MLXGEMX

/// An empty folder, gone again afterwards
func inFolder<T>(_ f: (URL) async throws -> T) async throws -> T {
    let u = FileManager.default.temporaryDirectory.appending(path: "gemx-test-\(UUID().uuidString)"); try FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: u) }; return try await f(u)
}
private func touch(_ folder: URL, _ names: [String]) throws { try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true); for n in names { try Data([0]).write(to: folder.appending(path: n)) } }
private let clip = Video(format: .mp4, data: Data(), durationSeconds: 10)

@Test func enginesChecks() async throws {
    try await inFolder { f in
        try touch(f, Conversion.made)
        let weights = MaterializationConformance.check(freshConfiguration: GEMXConfiguration(), satisfiedConfiguration: GEMXConfiguration(converted: f)); #expect(weights.passed, "\(weights.summary)")
    }
    let cancel = await CancellationConformance.checkRun(package: GEMXPackage(configuration: .init()), request: MotionCaptureRequest(video: clip)); #expect(cancel.passed, "\(cancel.summary)")
    let often = CancellationConformance.checkCadence(manifest: GEMXPackage.manifest, posture: .cadence([.init(phase: .encode, unit: .frame, reportsRunProgress: true)])); #expect(often.passed, "\(often.summary)")
    let memory = FootprintConformance.check(manifest: GEMXPackage.manifest, configuration: GEMXConfiguration()); #expect(memory.passed, "\(memory.summary)")
}

@Test func licencesAreDeclaredAndAdmitted() async throws {
    let l = GEMXPackage.manifest.license
    #expect(l.weightLicenses == [.nvidiaOpenModel, .dinov3, .sam, .apache2] && l.portCodeLicense == .apache2 && l.missingRequiredDisplayNotices.isEmpty)
    #expect(l.notices?.compactMap(\.license) == [.nvidiaOpenModel, .dinov3, .sam] && GEMXPackage.credit.license == SPDXLicense.nvidiaOpenModel.identifier)
    _ = try await MLXServeEngine(policy: .permissiveOnly, licenseEnforcement: .blocking).register(GEMXPackage.registration, configuration: GEMXConfiguration())
}

@Test func findsNvidiasFilesAndItsOwnConversion() async throws {
    try await inFolder { root in
        let c = GEMXConfiguration(modelsRootDirectory: root), home = root.appending(path: "models--nvidia--GEM-X"), names = Conversion.sources.map(\.name)
        #expect(c.missingWeightSources(storeRoot: nil).flatMap { $0.matching ?? [] } == names)
        try touch(home, Array(names.dropLast())); #expect(c.missingWeightSources(storeRoot: root).count == 1)  // one of the four isn't there
        try touch(home, names); #expect(c.missingWeightSources(storeRoot: root).isEmpty && c.sources().count == 4 && c.ready() == nil)
        try FileManager.default.removeItem(at: home)
        try touch(home.appending(path: GEMXConfiguration.made), Array(Conversion.made.dropLast())); #expect(c.ready() == nil && c.missingWeightSources(storeRoot: root).count == 1)  // half a conversion is none
        try touch(home.appending(path: GEMXConfiguration.made), Conversion.made); #expect(c.ready() != nil && c.missingWeightSources(storeRoot: root).isEmpty)  // NVIDIA's files may go
        let saved = try JSONEncoder().encode(c); #expect(String(decoding: saved, as: UTF8.self) == "{}")
    }
}

@Test func saysWhatItCanDo() throws {
    let s = try #require(GEMXPackage.manifest.surfaces.first), c = try #require(s.motionCaptureControls)
    #expect(GEMXPackage.manifest.surfaces.count == 1 && s.capability == .motionCapture && s.controlsMatchCapability && c.declarationProblems.isEmpty)
    #expect(c.maxSeconds == 60 && c.cameras == [.still] && c.subject && c.fieldOfView && c.contacts && c.worldPath && c.cuts && !c.fingers)
}

@Test func refusesWhatItCantDo() throws {
    func ok(_ r: MotionCaptureRequest) throws { try GEMXPackage.check(r) }
    try ok(.init(video: clip)); try ok(.init(video: clip, start: 1, end: 4, subject: .init(time: 2, x: 0.5, y: 0.5), camera: .still, fieldOfViewDegrees: 60, metaData: ["note": .null]))
    for r: MotionCaptureRequest in [.init(video: clip, camera: .free), .init(video: clip, fieldOfViewDegrees: 0.5), .init(video: clip, fieldOfViewDegrees: 171), .init(video: clip, fieldOfViewDegrees: .nan), .init(video: clip, mode: "fast"),
                                    .init(video: clip, metaData: ["fov_x_deg": .double(60)]), .init(video: clip, start: 4, end: 2), .init(video: clip, end: 11), .init(video: Video(format: .mp4, data: Data()), end: 61)] { #expect(throws: PackageError.self) { try ok(r) } }
}

@Test func tellsTheEngineHowMuchIsRead() {
    let c = GEMXConfiguration(), unsaid = Video(format: .mp4, data: Data())
    #expect(c.workloadUnits(for: MotionCaptureRequest(video: clip)) == 300 && c.workloadUnits(for: MotionCaptureRequest(video: clip, start: 2, end: 4)) == 60 && c.workloadUnits(for: MotionCaptureRequest(video: unsaid, start: 2, end: 4)) == 60)
    #expect(c.workloadUnits(for: MotionCaptureRequest(video: unsaid)) == nil && c.workloadUnits(for: VideoAnalysisRequest(video: clip, prompt: "?")) == nil)
}

@Test func namesTheStretchesItLost() { #expect(GEMXPackage.spans([3, 4, 5, 9, 11, 12]) == [[3, 5], [9, 9], [11, 12]] && GEMXPackage.spans([]).isEmpty) }

@Test func roundsToSixteenBits() throws {
    let v: [Float] = [1, 1 / 3, 1 + 1 / 2048, 1 + 3 / 2048, -65504, 1e-9, 0], h = try ImageConverter.halved(v.withUnsafeBytes { Data($0) }, "x").withUnsafeBytes { p in (0 ..< v.count).map { p.loadUnaligned(fromByteOffset: 2 * $0, as: Float16.self) } }
    #expect(h == [1, 0.33325195, 1, 1.001953125, -65504, 0, 0])  // halves go to the even one
    #expect(throws: (any Error).self) { try ImageConverter.halved(Float(70000).bitPattern.littleEndian.bytes, "x") }
}
private extension UInt32 { var bytes: Data { withUnsafeBytes(of: self) { Data($0) } } }

@Test func refusesAnotherFileThanNvidias() async throws {
    try await inFolder { f in
        let good = Data((0 ..< 40_000_000).map { UInt8(truncatingIfNeeded: $0 &* 31) }), sum = SHA256.hash(data: good).map { String(format: "%02x", $0) }.joined(), s = Conversion.Source(name: "a", bytes: good.count, sha256: sum), u = f.appending(path: "a")
        try good.write(to: u); try Conversion.check(s, u)
        var bad = good; bad[39_999_999] ^= 1; try bad.write(to: u); #expect(throws: Conversion.Problem.self) { try Conversion.check(s, u) }
        try good.dropLast().write(to: u); #expect(throws: Conversion.Problem.self) { try Conversion.check(s, u) }
        #expect(throws: Conversion.Problem.self) { try Conversion.check(s, nil) }
        try touch(f.appending(path: "downloads"), Conversion.sources.map(\.name))
        #expect(throws: Conversion.Problem.self) { try GEMXPackage.weights(GEMXConfiguration(converted: f.appending(path: "made"), downloads: f.appending(path: "downloads"))) }
        #expect(!FileManager.default.fileExists(atPath: f.appending(path: "made").path)); #expect(throws: GEMXPackageError.self) { try GEMXPackage.weights(GEMXConfiguration()) }
    }
}
