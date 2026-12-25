import AVFoundation
import CoreMedia
import CoreVideo
import Testing
import simd
@testable import GEMXMotion
@testable import GEMXVideo

/// A picture whose pixel at (x, y) has red x, green y, blue 7.
private func picture(_ w: Int, _ h: Int) -> CVPixelBuffer {
    var p: CVPixelBuffer?; CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, nil, &p); CVPixelBufferLockBaseAddress(p!, []); defer { CVPixelBufferUnlockBaseAddress(p!, []) }
    let b = CVPixelBufferGetBaseAddress(p!)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRow(p!)
    for y in 0 ..< h { for x in 0 ..< w { b[y * row + 4 * x] = 7; b[y * row + 4 * x + 1] = UInt8(y); b[y * row + 4 * x + 2] = UInt8(x); b[y * row + 4 * x + 3] = 255 } }
    return p!
}
private func at(_ p: CVPixelBuffer, _ x: Int, _ y: Int) -> [UInt8] {
    CVPixelBufferLockBaseAddress(p, .readOnly); defer { CVPixelBufferUnlockBaseAddress(p, .readOnly) }
    let b = CVPixelBufferGetBaseAddress(p)!.assumingMemoryBound(to: UInt8.self) + y * CVPixelBufferGetBytesPerRow(p) + 4 * x; return [b[2], b[1]]
}

@Test func slotsRoundHalvesUp() {
    // 60 a second: every other picture lies exactly between two thirtieths
    #expect((0 ..< 8).map { VideoFile.slot(CMTime(value: $0, timescale: 60)) } == [0, 1, 1, 2, 2, 3, 3, 4])
    #expect((0 ..< 6).map { VideoFile.slot(CMTime(value: 1001 * $0, timescale: 24000)) } == [0, 1, 3, 4, 5, 6])
    #expect(VideoFile.slot(CMTime(value: -1, timescale: 60)) == 0 && VideoFile.slot(CMTime(value: -2, timescale: 60)) == -1)
}

@Test func turnsAPhonesPictureUpright() throws {
    let p = picture(20, 10)
    // the top left corner of the stored picture, after a quarter turn clockwise, is the top right
    let quarter = try #require(Turn(CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: 10, ty: 0))), q = try quarter.upright(p)
    #expect(CVPixelBufferGetWidth(q) == 10 && CVPixelBufferGetHeight(q) == 20 && at(q, 9, 0) == [0, 0] && at(q, 9, 19) == [19, 0] && at(q, 0, 0) == [0, 9])
    let half = try #require(Turn(CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: 20, ty: 10))), h = try half.upright(p); #expect(at(h, 0, 0) == [19, 9])
    let back = try #require(Turn(CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: 20))), b = try back.upright(p); #expect(at(b, 0, 19) == [0, 0] && at(b, 0, 0) == [19, 0])
    let mirror = try #require(Turn(CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: 20, ty: 0))), m = try mirror.upright(p); #expect(at(m, 0, 0) == [19, 0] && at(m, 19, 9) == [0, 9])
    #expect(Turn(CGAffineTransform(rotationAngle: 0.3)) == nil)
}

@Test func cutOutSamplesBetweenPixelsAndIsBlackOutside() {
    let p = picture(100, 80), red = { (v: Float) in (v / 255 - 0.485) / 0.229 }, green = { (v: Float) in (v / 255 - 0.456) / 0.224 }
    // a square of 256 round (128, 128) has one step a pixel and starts at the corner
    let c = CutOut.pose(p, box: [128, 128, 256])
    #expect(abs(c[10 * 256 + 20] - red(20)) < 1e-6 && abs(c[256 * 256 + 10 * 256 + 20] - green(10)) < 1e-6)
    #expect(abs(c[10 * 256 + 100] - red(0)) < 1e-6 && abs(c[90 * 256 + 20] - red(0)) < 1e-6)
    // half a pixel further right and down
    let d = CutOut.pose(p, box: [128.5, 128.5, 256]); #expect(abs(d[10 * 256 + 20] - red(20.5)) < 1e-6 && abs(d[10 * 256 + 99] - red(99 * 0.5)) < 1e-6)
    // the 2D points: 255 steps from edge to edge, and only the middle 192 columns
    let e = CutOut.points(p, box: [127.5, 127.5, 255]); #expect(e.count == 3 * 256 * 192 && abs(e[10 * 192 + 5] - red(37)) < 1e-6)
}

@Test func squaresFollowThePointsThatAreSure() {
    var p = [Float](repeating: 0, count: 231); for j in 0 ..< 77 { p[3 * j] = 1000; p[3 * j + 1] = 1000; p[3 * j + 2] = 0.1 }
    for j in 0 ..< 10 { p[3 * j] = Float(100 + 10 * j); p[3 * j + 1] = Float(200 + 40 * j); p[3 * j + 2] = 0.9 }
    #expect(Square.round(points: p[...]) == [145, 380, 540])
    for j in 8 ..< 10 { p[3 * j + 2] = 0.2 }  // eight sure points are too few: all of them count
    #expect(Square.round(points: p[...])[0] == 550)
    #expect(Square.round([0.0, 0, 300, 100], times: 1.5) == [150, 50, 600])  // wide: 4/3 of the width
    #expect(Square.smoothed([0, 0, 0, 0, 0, 5, 0, 0, 0]) == [0, 0, 1, 0, 0, 1, 0, 0, 1])
}

@Test func choosesWhomToFollow() {
    // pictures of 100 x 100; somebody large on the left, somebody small on the right, who isn't seen in frame 10
    let big = [0.0, 0, 50, 100], small = [70.0, 40, 90, 80], all = [8: [big, small], 9: [big, small], 10: [big], 11: [big, small], 40: [big, small]]
    func at(_ t: Int, _ x: Double, _ y: Double) -> [Int: [Double]] { Person.chosen(all, at: .init(frame: t, x: x, y: y), width: 100, height: 100) }
    #expect(Person.chosen(all, at: nil, width: 100, height: 100) == all.mapValues { $0[0] })
    #expect(at(9, 0.8, 0.6) == [9: small] && at(9, 0.25, 0.5) == [9: big] && at(10, 0.8, 0.6) == [9: small])  // the nearest frame with somebody there, the earlier one first
    #expect(at(9, 0.6, 0.6).isEmpty && at(25, 0.8, 0.6) == [11: small] && at(70, 0.25, 0.5).isEmpty)
    // where two overlap, the one whose middle is nearer
    #expect(Person.chosen([0: [[0, 0, 100, 100], [60, 0, 100, 100]]], at: .init(frame: 0, x: 0.8, y: 0.5), width: 100, height: 100) == [0: [60, 0, 100, 100]])
    #expect(Person.several(all, frames: 60) && !Person.several(all, frames: 100) && !Person.several([1: [big, small], 2: [big, small]], frames: 5) && !Person.several([:], frames: 0))
}

@Test func readsAPartOfAVideoAsTheWholeHasIt() async throws {
    // 40 pictures of 25 a second, each of one brightness: a part must have the pictures the whole timeline has there
    let u = FileManager.default.temporaryDirectory.appending(path: "gemx-part-\(UUID().uuidString).mov"); defer { try? FileManager.default.removeItem(at: u) }
    try await film(u, pictures: 40, rate: 25)
    let whole = try await VideoFile(u); #expect(whole.count == 48)
    for (from, to) in [(0.0, 0.5), (0.5, 1.0), (0.31, 1.2), (1.0, nil), (0.0, 1.6), (1.5, 1.64)] as [(Double, Double?)] {
        var looked: [Int] = []; let part = try await VideoFile(u, from: from, to: to) { t, _ in looked.append(t) }, first = Int((from * 30).rounded())
        #expect(part.count == min(Int((((to ?? 1.6) - from) * 30).rounded()), 48 - first), "\(from) \(String(describing: to)): \(part.count)")
        let off = zip(part.times, whole.times[first...]).map { abs(($0 - $1).seconds) }.max()!; #expect(from * 30 == (from * 30).rounded() ? off < 1e-4 : off < 0.041, "\(from): \(off)")
        #expect(looked.first == 0 && looked == looked.sorted() && looked.allSatisfy { $0 < part.count }, "\(from) \(String(describing: to)): \(looked) of \(part.count)")
        var back: [Int] = []; try part.forward(0 ..< part.count) { t, _ in back.append(t) }; #expect(back == Array(0 ..< part.count))
    }
    for (from, to) in [(1.6, nil), (2.0, 3.0), (0.0, 1.7), (1.0, 1.0), (-1.0, nil)] as [(Double, Double?)] { await #expect(throws: VideoFile.Problem.self) { try await VideoFile(u, from: from, to: to) } }
}

/// A film of 64 x 48 whose pictures get brighter.
private func film(_ u: URL, pictures: Int, rate: Int32) async throws {
    let w = try AVAssetWriter(outputURL: u, fileType: .mov), i = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 64, AVVideoHeightKey: 48]); i.expectsMediaDataInRealTime = false
    let a = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: i, sourcePixelBufferAttributes: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: 64, kCVPixelBufferHeightKey as String: 48])
    w.add(i); w.startWriting(); w.startSession(atSourceTime: .zero)
    for n in 0 ..< pictures {
        while !i.isReadyForMoreMediaData { try await Task.sleep(for: .milliseconds(2)) }
        var p: CVPixelBuffer?; CVPixelBufferPoolCreatePixelBuffer(nil, a.pixelBufferPool!, &p); CVPixelBufferLockBaseAddress(p!, [])
        memset(CVPixelBufferGetBaseAddress(p!)!, Int32(40 + 4 * n), CVPixelBufferGetDataSize(p!)); CVPixelBufferUnlockBaseAddress(p!, [])
        a.append(p!, withPresentationTime: CMTime(value: CMTimeValue(n), timescale: rate))
    }
    i.markAsFinished(); w.endSession(atSourceTime: CMTime(value: CMTimeValue(pictures), timescale: rate)); await w.finishWriting()
}
