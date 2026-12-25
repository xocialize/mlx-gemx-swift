import Accelerate
import AVFoundation

/// Pictures on a timeline of 30 a second, upright, in 8-bit BGRA. What the models read from: a video file, or for the checks pictures made elsewhere.
public protocol Pictures {
    var width: Int { get }
    var height: Int { get }
    var count: Int { get }
    /// The pictures of `range`, in order.
    func forward(_ range: Range<Int>, _ body: (Int, CVPixelBuffer) throws -> Void) throws
    /// The same from the last to the first.
    func backward(_ range: Range<Int>, _ body: (Int, CVPixelBuffer) throws -> Void) throws
}

/// A video on a timeline of 30 pictures a second, upright, as GEM-X wants it. NVIDIA's code writes such a file with ffmpeg
/// first (gem/inference/video.py: `fps=30`, turned upright, compressed again); here the pictures are picked from the file itself.
/// Every reading decodes afresh, so a minute of video is never held in memory.
public final class VideoFile: Pictures {
    public enum Problem: Error, CustomStringConvertible {
        case noVideo(String), tooLong(Double), outside(Double), empty, slanted, unreadable(String)
        public var description: String {
            switch self {
            case .noVideo(let f): return "\(f) has no video that can be read"
            case .tooLong(let s): return String(format: "that is %.1f seconds of video; GEM-X takes 60 at most", s)
            case .outside(let s): return String(format: "the video is %.2f seconds long, and the part asked for isn't in it", s)
            case .empty: return "the video has no pictures"
            case .slanted: return "the video is stored at a slant or stretched, which isn't supported"
            case .unreadable(let w): return "the video can't be read: \(w)"
            }
        }
    }
    public static let rate = 30.0, longest = 1800

    /// Of the upright picture.
    public let width: Int, height: Int
    /// The time in the file of the picture shown in each thirtieth of a second.
    let times: [CMTime]
    public var count: Int { times.count }

    let asset: AVURLAsset, track: AVAssetTrack, turn: Turn

    /// Reads the file through once, or only the part from `start` to `end`, in seconds of the video: the same pictures the whole file's timeline has there. `look` is given every picture the timeline uses, with its first place on it; `progress` the frames read so far and how many there will be.
    public init(_ url: URL, from start: Double = 0, to end: Double? = nil, progress: (Int, Int) -> Void = { _, _ in }, look: (Int, CVPixelBuffer) throws -> Void = { _, _ in }) async throws {
        asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
        guard let t = try? await asset.loadTracks(withMediaType: .video).first else { throw Problem.noVideo(url.lastPathComponent) }
        track = t
        let (size, transform, length, segments) = try await t.load(.naturalSize, .preferredTransform, .timeRange, .segments)
        // a file whose picture starts late gives a filler picture first
        let opens = segments.first { !$0.isEmpty }?.timeMapping.target.start ?? .zero, begins = opens - CMTime(value: 1, timescale: 500), whole = length.duration.seconds, slack = 0.05
        if start < 0 || start >= whole || (end ?? whole) <= start || (end ?? 0) > whole + slack { throw Problem.outside(whole) }
        let asked = min(end ?? whole, whole) - start
        if asked > Double(Self.longest) / Self.rate + slack { throw Problem.tooLong(asked) }
        guard let turn = Turn(transform) else { throw Problem.slanted }
        self.turn = turn
        // which picture is shown when: the latest whose time, rounded to a thirtieth, has come (ffmpeg's fps filter)
        let origin = start > 0 ? opens + CMTime(seconds: start, preferredTimescale: 60000) : nil, wanted = end.map { Self.slot(CMTime(seconds: $0 - start, preferredTimescale: 60000)) }
        let expected = wanted ?? Self.slot(CMTime(seconds: asked, preferredTimescale: 60000))
        var slots: [CMTime] = [], held: (time: CMTime, buffer: CVPixelBuffer, slot: Int)?, first: CMTime?, shape = (0, 0)
        func close(_ upTo: Int) throws {
            guard let h = held, h.slot < upTo else { return }
            try look(slots.count, h.buffer)
            while slots.count < upTo { slots.append(h.time) }
            progress(slots.count, max(expected, slots.count))
        }
        // a second early: the first picture of a part is the one that was already there when it began
        try Self.read(asset, track, turn, origin.map { CMTimeRange(start: max(.zero, $0 - CMTime(value: 1, timescale: 1)), duration: .positiveInfinity) }) { p, time in
            if time < begins { return true }
            if first == nil { first = origin ?? time; shape = (CVPixelBufferGetWidth(p), CVPixelBufferGetHeight(p)) }
            let slot = max(0, Self.slot(time - first!))
            try close(min(slot, wanted ?? slot))
            if let wanted, slot >= wanted { held = nil; return false }
            held = (time, p, slot)
            return true
        }
        guard let f = first else { throw Problem.empty }
        let last = Self.slot(length.end - f)
        try close(max(min(last, wanted ?? last), slots.count + (slots.isEmpty ? 1 : 0)))
        if slots.count > Self.longest { throw Problem.tooLong(Double(slots.count) / Self.rate) }
        (width, height) = shape; times = slots; progress(slots.count, slots.count)
        // pixels that aren't square would make everybody thinner or wider
        let stored = turn.quarters % 2 == 0 ? shape : (shape.1, shape.0)
        if abs(size.width / size.height / (Double(stored.0) / Double(stored.1)) - 1) > 0.02 { throw Problem.slanted }
    }

    /// The nearest thirtieth of a second, halves up. In whole numbers: at 60 pictures a second every other one is exactly a half.
    static func slot(_ t: CMTime) -> Int { let n = 60 * t.value + Int64(t.timescale), d = 2 * Int64(t.timescale); return Int(n >= 0 ? n / d : (n - d + 1) / d) }

    /// The pictures of `range`, in order.
    public func forward(_ range: Range<Int>, _ body: (Int, CVPixelBuffer) throws -> Void) throws {
        guard !range.isEmpty else { return }
        var next = range.lowerBound
        let span = CMTimeRange(start: times[range.lowerBound], end: times[range.upperBound - 1] + CMTime(value: 1, timescale: 1000))
        try Self.read(asset, track, turn, span) { p, time in
            while next < range.upperBound, abs((times[next] - time).seconds) < 1e-4 { try body(next, p); next += 1 }
            return next < range.upperBound
        }
        if next < range.upperBound { throw Problem.unreadable("picture \(next) didn't come back on the second reading") }
    }

    /// The pictures of `range` from the last to the first. A video only decodes forwards, so it is read in pieces of at most half a gigabyte.
    public func backward(_ range: Range<Int>, _ body: (Int, CVPixelBuffer) throws -> Void) throws {
        let piece = min(max((512 << 20) / (4 * width * height), 8), 64)
        var end = range.upperBound
        while end > range.lowerBound {
            let start = max(range.lowerBound, end - piece); var kept: [(Int, CVPixelBuffer)] = []
            try forward(start ..< end) { kept.append(($0, $1)) }
            while let (t, p) = kept.popLast() { try Task.checkCancellation(); try body(t, p) }
            end = start
        }
    }

    /// Apple's own conversion to 8-bit BGRA: within about 1 of 255 of the colours NVIDIA's code sees, also where the file doesn't name its colours.
    private static func read(_ asset: AVAsset, _ track: AVAssetTrack, _ turn: Turn, _ span: CMTimeRange?, _ body: (CVPixelBuffer, CMTime) throws -> Bool) throws {
        let r = try AVAssetReader(asset: asset), o = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        o.alwaysCopiesSampleData = false; r.add(o)
        if let span { r.timeRange = span }
        guard r.startReading() else { throw Problem.unreadable(r.error?.localizedDescription ?? "unknown") }
        var more = true
        while more {
            try Task.checkCancellation()
            more = try autoreleasepool {
                guard let s = o.copyNextSampleBuffer() else { return false }
                guard let p = CMSampleBufferGetImageBuffer(s) else { return true }
                return try body(turn.upright(p), CMSampleBufferGetPresentationTimeStamp(s))
            }
        }
        if r.status == .failed { throw Problem.unreadable(r.error?.localizedDescription ?? "unknown") }
        r.cancelReading()
    }
}

/// How a phone held the picture: quarter turns clockwise, after a flip left to right.
struct Turn {
    let quarters: Int, flipped: Bool

    init?(_ t: CGAffineTransform) {
        flipped = t.a * t.d - t.b * t.c < 0
        let a = flipped ? -t.a : t.a, b = flipped ? -t.b : t.b
        guard abs(a * a + b * b - 1) < 1e-3, abs(t.c * t.c + t.d * t.d - 1) < 1e-3, min(abs(a), abs(b)) < 1e-3 else { return nil }
        quarters = a > 0.5 ? 0 : b > 0.5 ? 1 : a < -0.5 ? 2 : 3
    }

    func upright(_ p: CVPixelBuffer) throws -> CVPixelBuffer {
        if quarters == 0 && !flipped { return p }
        let w = CVPixelBufferGetWidth(p), h = CVPixelBufferGetHeight(p), (W, H) = quarters % 2 == 0 ? (w, h) : (h, w)
        var made: CVPixelBuffer?
        CVPixelBufferCreate(nil, W, H, kCVPixelFormatType_32BGRA, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &made)
        guard let q = made else { throw VideoFile.Problem.unreadable("no memory for a picture") }
        CVBufferPropagateAttachments(p, q)
        CVPixelBufferLockBaseAddress(p, .readOnly); CVPixelBufferLockBaseAddress(q, [])
        defer { CVPixelBufferUnlockBaseAddress(p, .readOnly); CVPixelBufferUnlockBaseAddress(q, []) }
        var from = vImage_Buffer(data: CVPixelBufferGetBaseAddress(p), height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: CVPixelBufferGetBytesPerRow(p))
        var to = vImage_Buffer(data: CVPixelBufferGetBaseAddress(q), height: vImagePixelCount(H), width: vImagePixelCount(W), rowBytes: CVPixelBufferGetBytesPerRow(q))
        let black: [UInt8] = [0, 0, 0, 255], quarter = UInt8((4 - quarters) % 4)  // vImage counts the other way round
        guard flipped else { vImageRotate90_ARGB8888(&from, &to, quarter, black, 0); return q }
        var middle = try vImage_Buffer(width: w, height: h, bitsPerPixel: 32); defer { middle.free() }
        vImageHorizontalReflect_ARGB8888(&from, &middle, 0); vImageRotate90_ARGB8888(&middle, &to, quarter, black, 0)
        return q
    }
}
