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
