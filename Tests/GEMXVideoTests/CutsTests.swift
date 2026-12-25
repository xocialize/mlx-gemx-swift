import CoreVideo
import Testing
@testable import GEMXVideo

/// A scene of 160 x 90: a few soft hills of colour, moved sideways by `x` pixels, all of it `light` times as bright and `more` brighter
private func scene(_ seed: Int, x move: Int = 0, light: Double = 1, more: Double = 0) -> CVPixelBuffer {
    var p: CVPixelBuffer?; CVPixelBufferCreate(nil, 160, 90, kCVPixelFormatType_32BGRA, nil, &p); CVPixelBufferLockBaseAddress(p!, []); defer { CVPixelBufferUnlockBaseAddress(p!, []) }
    let b = CVPixelBufferGetBaseAddress(p!)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRow(p!), s = Double(seed)
    for y in 0 ..< 90 { for x in 0 ..< 160 { for c in 0 ..< 3 {
        let u = Double(x + move) / 160, v = Double(y) / 90, k = Double(c)
        let w = 110 + 50 * sin(u * (7 + 3 * s) + k + s) * cos(v * (6 + 2 * s) + 2 * s) + 30 * sin((u * (3 + s) + v * 9) * 2 + k * s); b[y * row + 4 * x + c] = UInt8(min(max(w * light + more, 0), 255))
    } } }
    return p!
}
/// The same with a caption: a white bar with dark marks over the lowest quarter
private func captioned(_ p: CVPixelBuffer) -> CVPixelBuffer {
    CVPixelBufferLockBaseAddress(p, []); defer { CVPixelBufferUnlockBaseAddress(p, []) }
    let b = CVPixelBufferGetBaseAddress(p)!.assumingMemoryBound(to: UInt8.self), row = CVPixelBufferGetBytesPerRow(p)
    for y in 66 ..< 88 { for x in 10 ..< 150 { for c in 0 ..< 3 { b[y * row + 4 * x + c] = (x / 5) % 2 == 0 && (72 ..< 82).contains(y) ? 10 : 250 } } }
    return p
}
private func cuts(_ all: [CVPixelBuffer], every: Int = 1) -> [Int] { var c = Cuts(); for (n, p) in all.enumerated() { c.add(n * every, p) }; return c.found }

@Test func findsWhereAnotherShotBegins() {
    let a = (0 ..< 20).map { scene(1, x: $0) }, b = (0 ..< 20).map { scene(2, x: -$0) }, c = (0 ..< 20).map { _ in scene(3) }
    #expect(cuts(a + b + c) == [20, 40] && cuts(a + b, every: 2) == [40])
}

@Test func leavesOneShotAlone() {
    let still = (0 ..< 20).map { _ in scene(1) }
    #expect(cuts((0 ..< 40).map { scene(1, x: 3 * $0) }).isEmpty)  // a camera that pans
    #expect(cuts(still + (0 ..< 20).map { _ in scene(1, light: 0.6, more: 40) }).isEmpty)  // the light changes at once
    #expect(cuts(still + (0 ..< 20).map { _ in captioned(scene(1)) }).isEmpty)  // a caption appears
    #expect(cuts(still + (0 ..< 20).map { _ in captioned(scene(2)) }) == [20])  // another shot, with a caption
    #expect(cuts(still + [scene(2)] + still).isEmpty)  // one strange picture, as a flash makes
    #expect(cuts(still + [scene(2), scene(2)]).isEmpty && cuts([]).isEmpty && cuts(Array(still.prefix(3))).isEmpty)  // too short to be a shot
}
