import Foundation
import GEMXMotion
import GEMXVideo
import MLXToolKit

/// What goes in and comes out, as the draft operation `motion.capture` has it. The engine has no capability for motion yet, so it travels as the prompt and the text of `videoAnalysis`;
/// once there is one, only `request` and `init(_:)` below change.
public enum MotionCapture {
    /// The one prompt this package answers. Anything else is refused, so that nobody who asks what is in a video is given a motion file.
    public static let prompt = "motion.capture"

    /// - Parameter fov: how much the camera sees from side to side, in degrees. Left out: GEM-X's own guess, given back in the result.
    public static func request(_ video: Video, fov: Double? = nil) -> VideoAnalysisRequest {
        VideoAnalysisRequest(video: video, prompt: prompt, metaData: fov.map { ["fov_x_deg": .double($0)] } ?? [:])
    }

    public struct Result: Codable, Sendable, Equatable {
        /// The clip, VRM Animation 1.0. Nil when nobody was found.
        public var vrma: Data?
        /// The contacts file, JSON.
        public var contacts: Data?
        public var frames: Int, fps: Int, bones: [String]
        /// The camera's angle that was used, in degrees from side to side, and whether it was guessed. No angle when nobody was found and none was given.
        public var fov_x_deg: Double?, fov_guessed: Bool
        public var warnings: [Warning]
        public init(_ response: VideoAnalysisResponse) throws { self = try JSONDecoder().decode(Self.self, from: Data(response.text.utf8)) }
        init(vrma: Data?, contacts: Data?, frames: Int, bones: [String], fov: Double?, guessed: Bool, warnings: [Warning]) {
            self.vrma = vrma; self.contacts = contacts; self.frames = frames; fps = MotionClip.framesPerSecond; self.bones = bones; fov_x_deg = fov; fov_guessed = guessed; self.warnings = warnings
        }
    }
    public struct Warning: Codable, Sendable, Equatable {
        /// `person_not_found`, or `person_lost` with the frames it holds for, first and last.
        public var code: String, frames: [[Int]]
    }

    /// Runs of frames that follow one another, as first and last.
    static func spans(_ frames: [Int]) -> [[Int]] {
        frames.reduce(into: []) { out, t in if let l = out.last, l[1] == t - 1 { out[out.count - 1][1] = t } else { out.append([t, t]) } }
    }
}
