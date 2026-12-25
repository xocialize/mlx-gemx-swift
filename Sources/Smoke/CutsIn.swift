import CoreVideo
import Foundation
import GEMXVideo

/// One line a video, with tabs: its path, frames, the first frame of each new shot, and the milliseconds a picture that taking it in and looking at the end cost.
/// A longer video is read a minute at a time; a cut within three frames of where one minute meets the next isn't seen.
func cutsIn(_ files: [String]) async throws {
    for f in files {
        var spent = 0.0, pictures = 0, found: [Int] = [], shares: [String] = [], frames = 0, minute = 0
        while true {
            var shots = Cuts(); let look = { (t: Int, p: CVPixelBuffer) in let a = Date(); shots.add(t, p); spent -= a.timeIntervalSinceNow; pictures += 1 }, u = URL(fileURLWithPath: f), start = Double(60 * minute)
            do {
                let v: VideoFile
                do { v = try await VideoFile(u, from: start, look: look) } catch VideoFile.Problem.tooLong { v = try await VideoFile(u, from: start, to: start + 60, look: look); minute += 1 } catch VideoFile.Problem.outside where minute > 0 { break }
                let a = Date(); found += shots.found.map { $0 + 1800 * Int(start / 60) }; shares += shots.all.map { String(format: "%d:%.2f", $0.slot + 1800 * Int(start / 60), $0.share) }; spent -= a.timeIntervalSinceNow; frames += v.count
                if v.count < 1800 || minute == Int(start / 60) { break }
            } catch { print("\(f)\t\(error)"); break }
        }
        print([f, "\(frames)", found.map(String.init).joined(separator: " "), String(format: "%.2f", 1000 * spent / Double(max(pictures, 1))), shares.joined(separator: " ")].joined(separator: "\t"))
    }
}
