// The engine package through a real MLXServeEngine.
//   engine (--store FOLDER | --converted FOLDER) [--fov DEGREES] [--from SECONDS] [--to SECONDS] [--point X,Y[,SECONDS]] [--same FOLDER] [--out FOLDER] [--cancel] [--cancel-load] film.mp4 ...
// --store: the engine's models folder; it fetches NVIDIA's files into it and the package converts them. --same: gemx's own clips, to compare byte for byte.
// --cancel: also stop a run of the first film in every stage, then run it again. --cancel-load: stop the conversion half way first (needs NVIDIA's files in the store and no conversion).
import Foundation
import GEMXConvert
import MLX
import MLXGEMX
import MLXServeCore
import MLXToolKit
import Synchronization

/// Memory as the system counts it for this process, GB: now, and the most it has ever been
func memory() -> (now: Double, most: Double) {
    var i = task_vm_info_data_t(), n = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    _ = withUnsafeMutablePointer(to: &i) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &n) } }
    return (Double(i.phys_footprint) / 1e9, Double(i.ledger_phys_footprint_peak) / 1e9)
}

/// Every report of a run with its time, and something to do at one of them
final class Watch: Sendable {
    let seen = Mutex<[(Date, RunPhaseReport)]>([]), act: @Sendable (RunPhaseReport) -> Void
    init(_ act: @escaping @Sendable (RunPhaseReport) -> Void = { _ in }) { self.act = act }
    func callAsFunction(_ r: RunPhaseReport) { seen.withLock { $0.append((Date(), r)) }; act(r) }
}

func throughEngine(_ list: [String]) async throws {
    var o: [String: String] = [:], flags: Set<String> = [], films: [URL] = [], rest = list[...]
    while let a = rest.popFirst() { if ["--cancel", "--cancel-load"].contains(a) { flags.insert(a) } else if a.hasPrefix("--") { o[a] = rest.popFirst() } else { films.append(URL(fileURLWithPath: a)) } }
    let engine = MLXServeEngine(hfTokenProvider: { nil }), config = GEMXConfiguration(converted: o["--converted"].map { URL(fileURLWithPath: $0) }), fov = o["--fov"].flatMap(Double.init)
    let point = o["--point"]?.split(separator: ",").compactMap { Double($0) }, subject = point.map { MotionCaptureSubject(time: $0.count > 2 ? $0[2] : nil, x: $0[0], y: $0[1]) }
    let store = o["--store"].map { URL(fileURLWithPath: $0) }
    if let store { try FileManager.default.createDirectory(at: store, withIntermediateDirectories: true); await engine.useModelStore(ModelStore(root: store)); print("missing before: \(config.missingWeightSources(storeRoot: store).flatMap { $0.matching ?? [] })") }
    let id = try await engine.register(GEMXPackage.registration, configuration: config)
    print("licences noted: \(await engine.licenseAdvisories.map(\.summary)); environment: \(await engine.processEnvironmentFindings)")
    func folder() -> [String] { ((try? FileManager.default.contentsOfDirectory(atPath: store!.appending(path: "models--nvidia--GEM-X/mlx-gemx").path)) ?? []).sorted() }

    if flags.contains("--cancel-load"), store != nil {
        // while it checks NVIDIA's files, and while it writes
        for wait in [0.6, 2.5, 3.5] {
            let t = Task { _ = try await engine.prepare(.motionCapture, package: id) }
            try await Task.sleep(for: .seconds(wait)); let a = Date(); t.cancel()
            var kind = "it finished"; do { try await t.value } catch is CancellationError { kind = "" } catch { kind = "\(error)" }
            check("conversion stopped after \(wait) s: time to stop", -a.timeIntervalSinceNow, 1, "s \(kind)"); check("  stopped as cancelled, and nothing half made", kind.isEmpty && folder().isEmpty ? 0 : 1, 0, "\(folder())")
        }
    }
    let said = Task { var last = ""; for await e in engine.preparation.events() { let now = "\(e.phase)".prefix { $0 != "(" }; if now != last { print("  preparing: \(now)"); last = String(now) } } }
    var start = Date(); _ = try await engine.prepare(.motionCapture, package: id); print(String(format: "prepared in %.1f s; %.2f GB", -start.timeIntervalSinceNow, memory().now)); said.cancel()
    if store != nil { print("  in the store: \(folder())") }

    func ask(_ u: URL) throws -> MotionCaptureRequest { MotionCaptureRequest(video: Video(format: u.pathExtension.lowercased() == "mov" ? .mov : .mp4, data: try Data(contentsOf: u, options: .alwaysMapped)), start: o["--from"].flatMap(Double.init), end: o["--to"].flatMap(Double.init), subject: subject, fieldOfViewDegrees: fov) }
    func once(_ u: URL, _ w: Watch) async throws -> MotionCaptureResponse { let r = try ask(u); return try await RunProgress.$sink.withValue({ w($0) }) { try await engine.run(r, package: id) } as! MotionCaptureResponse }
    /// The clip's numbers and everything said about it
    func whole(_ r: MotionCaptureResponse) throws -> Data { let e = JSONEncoder(); e.outputFormatting = .sortedKeys; return try e.encode(r) }
    let base = memory().now
    for u in films {
        let name = u.deletingPathExtension().lastPathComponent, w = Watch(); start = Date()
        let r = try await once(u, w), frames = r.motion?.frames ?? 0, took = -start.timeIntervalSinceNow, all = w.seen.withLock { $0 }, m = memory()
        print(String(format: "%@: %d frames in %.1f s, %.2f s for each second; memory %.2f GB now, %.2f at most; %.1f degrees%@; %d reports; %@", name, frames, took, took * 30 / Double(max(frames, 1)), m.now, m.most, r.fieldOfViewDegrees ?? 0, r.fieldOfViewAssumed ? " (assumed)" : "", all.count, (r.foundNobody ? ["nobody found"] : []).joined() + (r.severalPeople ? "several people " : "") + (r.cutFound ? "a cut " : "") + r.lost.map { String(format: "lost %.2f to %.2f s", $0.start, $0.end) }.joined(separator: ", ")))
        let wrong = GEMXPackage.controls.responseProblems(r, for: try ask(u)); check("  what the contract finds wrong with the result", Double(wrong.count), 0, "\(wrong)")
        let times = [start] + all.map(\.0) + [Date()]; check("  longest without a report", zip(times, times.dropFirst()).map { $1.timeIntervalSince($0) }.max()!, 3, "s")
        let begun = (1 ... 4).map { s in all.first { $0.1.stage == s }?.0 } + [Date()]; print("  seconds in each stage: " + (0 ..< 4).map { i in begun[i].map { a in String(format: "%.2f", begun[(i + 1)...].compactMap { $0 }.first!.timeIntervalSince(a)) } ?? "-" }.joined(separator: ", "))
        var back = 0, last = (0, -1); for (_, p) in all { let now = (p.stage ?? 0, p.step ?? 0); if now.0 < last.0 || now.0 == last.0 && now.1 < last.1 { back += 1 }; last = now }
        let ends = r.foundNobody ? [] : (1 ... 4).filter { s in let last = all.last { $0.1.stage == s }?.1; return last == nil || last!.step != last!.totalSteps || last!.totalSteps != frames }
        check("  reports that go backwards, stages that don't end on the last frame", Double(back + ends.count), 0, "\(ends)")
        if let s = o["--same"] {
            let f = URL(fileURLWithPath: s), a = try? Data(contentsOf: f.appending(path: name + ".vrma")), c = try? Data(contentsOf: f.appending(path: name + ".contacts.json"))
            // the clip's name is the film's in one and "motion" in the other, so only the numbers after the JSON are compared
            func numbers(_ d: Data?) -> Data? { d.map { d in let n = d.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: 12, as: UInt32.self)) }; return Data(d[(d.startIndex + 20 + n)...]) } }
            check("  the clip and contacts gemx gives", numbers(a) != nil && numbers(a) == numbers(r.motion?.data) && c.flatMap { try? JSONDecoder().decode(MotionContacts.self, from: $0) } == r.contacts ? 0 : 1, 0, "")
        }
        if let to = o["--out"].map({ URL(fileURLWithPath: $0) }) { try FileManager.default.createDirectory(at: to, withIntermediateDirectories: true); try r.motion?.data.write(to: to.appending(path: name + ".vrma")); try r.contacts.map { try JSONEncoder().encode($0) }?.write(to: to.appending(path: name + ".contacts.json")) }
    }
    if flags.contains("--cancel"), let u = films.first {
        let before = try await once(u, Watch()), n = before.motion?.frames ?? 0, settled = memory().now
        // (stage, frame): 0 is before the stage's model is read
        for (what, stage, at) in [("reading", 1, n / 3), ("reading the first image model", 2, 0), ("2D points, forwards or first", 2, 2), ("2D points, near the end", 2, n - 5), ("reading the second image model", 3, 0), ("pose features", 3, n / 2), ("motion", 4, 0)] {
            for wait in at == 0 && stage < 4 ? [0, 0.25] : [0.0] {
                let box = Mutex<(Task<MotionCaptureResponse, Error>?, Date?)>((nil, nil)), gate = AsyncStream.makeStream(of: Void.self)
                let w = Watch { r in if r.stage == stage, r.step ?? 0 >= at { box.withLock { b in if b.1 == nil { b.1 = Date(); let t = b.0; if wait == 0 { t?.cancel() } else { DispatchQueue.global().asyncAfter(deadline: .now() + wait) { box.withLock { $0.1 = Date() }; t?.cancel() } } } } } }
                let t = Task { for await _ in gate.stream { break }; return try await once(u, w) }
                box.withLock { $0.0 = t }; gate.continuation.yield(); gate.continuation.finish()
                var kind = "it finished"; do { _ = try await t.value } catch is CancellationError { kind = "" } catch { kind = "\(error)" }
                let took = box.withLock { $0.1.map { -$0.timeIntervalSinceNow } ?? .infinity }
                check("cancelled in \(what)\(wait > 0 ? ", \(wait) s in" : ""): time to stop", took, 1, "s \(kind)"); // MLX lets go at once; the system takes the pages back a moment later
                let from = Date(), more = memory().now - settled; while memory().now - settled > 0.1, -from.timeIntervalSinceNow < 5 { try await Task.sleep(for: .milliseconds(10)) }
                check("  as cancelled, time until memory is back within 0.1 GB", kind.isEmpty ? -from.timeIntervalSinceNow : 9, 1, String(format: "s (%.2f GB more at first)", max(0, more)))
            }
        }
        let again = try await once(u, Watch()); check("a run after all that gives the same clip", try whole(again) == whole(before) ? 0 : 1, 0, "")
    }
    // what it must refuse; --too-long: a file over 60 seconds, without saying so
    if let u = films.first {
        let v = try ask(u).video
        for (what, r) in [("a question", VideoAnalysisRequest(video: v, prompt: "What is in this video?") as any CapabilityRequest), ("a mode", MotionCaptureRequest(video: v, mode: "fast")), ("a parameter it doesn't know", MotionCaptureRequest(video: v, metaData: ["fingers": .bool(true)])),
                          ("a camera that moves", MotionCaptureRequest(video: v, camera: .free)), ("a part past the end, which only the file knows", MotionCaptureRequest(video: v, start: 500, end: 510)), ("an end past the video's", MotionCaptureRequest(video: v, end: 59)),
                          ("a wrong angle", MotionCaptureRequest(video: v, fieldOfViewDegrees: 200)), ("an angle GEM-X has no use for", MotionCaptureRequest(video: v, fieldOfViewDegrees: 175)), ("61 seconds, as the request says", MotionCaptureRequest(video: Video(format: .mp4, data: v.data, durationSeconds: 61))), ("something that isn't a video", MotionCaptureRequest(video: Video(format: .mp4, data: Data("not a video".utf8))))] {
            do { _ = try await engine.run(r, package: id); check("refuses \(what)", 1, 0, "") } catch { check("refuses \(what)", error is PackageError || error is EngineError ? 0 : 1, 0, "\(error)") }
        }
    }
    if let f = o["--too-long"] { do { _ = try await once(URL(fileURLWithPath: f), Watch()); check("refuses a file that is too long", 1, 0, "") } catch { check("refuses a file that is too long", error is PackageError ? 0 : 1, 0, "\(error)") } }
    await engine.evict(package: id); Memory.clearCache(); print(String(format: "memory %.2f GB before the first run, %.2f after unloading", base, memory().now))
}
