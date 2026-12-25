import Foundation
import Testing
import simd
@testable import GEMXMotion

// What can be checked without NVIDIA's files. The comparison with NVIDIA's code is gemx-smoke.

/// A plain skeleton: every joint 10 cm above its parent, legs down.
let stick = Skeleton(offsets: (0 ..< 77).map { Vec3(0, $0 >= 67 ? -0.1 : 0.1, 0) }, orient: .init(repeating: Rotation.identity, count: 78))
func still(_ n: Int, hips: (Int) -> Vec3) -> BodyMotion { BodyMotion(turns: .init(repeating: .init(repeating: Rotation.identity, count: 77), count: n), hips: (0 ..< n).map(hips)) }

@Test func halfTurnsKeepTheirAxis() {
    for axis in [Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1), simd_normalize(Vec3(1, -2, 3)), simd_normalize(Vec3(-1, 1, 0))] {
        for angle in [Double.pi, .pi - 1e-9, .pi - 1e-4, 1e-9, 1e-7, 0.5] {
            let m = Rotation.matrix(turn: axis * angle)
            #expect(Rotation.degrees(Rotation.matrix(turn: Rotation.turn(m)), m) < 1e-6)
            #expect(Rotation.degrees(Rotation.matrix(Rotation.quaternion(m)), m) < 1e-6)
        }
    }
}

@Test func aStillCameraDoesNotTurnTheBody() {
    let n = 200, level = Rotation.matrix(turn: Vec3(0.2, 1.1, -0.3)), seen = Rotation.matrix(turn: Vec3(3.0, 0.1, 0.2))
    let row = Conditions.still, w = Decoded.room(level: .init(repeating: level, count: n), seen: .init(repeating: seen, count: n), steps: .init(repeating: .zero, count: n), cameraTurns: (0 ..< n).flatMap { _ in row })
    #expect(w.turns.allSatisfy { Rotation.degrees($0, w.turns[0]) < 1e-9 })
    let none = Decoded.room(level: .init(repeating: level, count: n), seen: .init(repeating: seen, count: n), steps: .init(repeating: .zero, count: n), cameraTurns: nil)
    #expect(zip(w.turns, none.turns).allSatisfy { Rotation.degrees($0, $1) < 1e-9 })
}

@Test func aFootThatSlidesIsHeldStill() {
    // the body glides 1 cm a frame while the left ankle and toes are said to stand still: it stops
    let on = [[Double]](repeating: [8, 8, -8, -8, -8, -8], count: 60), m = still(60) { Vec3(0.01 * Double($0), 1, 0) }
    let out = FootStep.correct(m, contacts: on, skeleton: stick)
    #expect(abs(out.hips[59].x - out.hips[0].x) < 1e-9)
    // nothing touches: it glides on
    let off = FootStep.correct(m, contacts: .init(repeating: .init(repeating: -8, count: 6), count: 60), skeleton: stick)
    #expect(abs(off.hips[45].x - off.hips[15].x - 0.3) < 1e-6)
    // either way the lowest joint is on the floor
    for r in [out, off] { #expect(abs((0 ..< 60).flatMap { t in stick.pose(r.turns[t], hips: r.hips[t]).places.map(\.y) }.min()!) < 1e-3) }
}

@Test func smoothingKeepsAFlatLineAndTheSum() {
    let s = BellCurve(frames: 3)
    #expect(s([Double](repeating: 2, count: 5)).allSatisfy { abs($0 - 2) < 1e-12 })
    var x = [Double](repeating: 0, count: 61); x[30] = 1
    #expect(abs(s(x).reduce(0, +) - 1) < 1e-12)
}

@Test func anglesUnwrap() {
    let a = (0 ..< 50).map { 0.3 * Double($0) }, w = Tidy.unwrapped(a.map { atan2(sin($0), cos($0)) })
    #expect(zip(a, w).allSatisfy { abs($0 - $1) < 1e-9 })
}

@Test func pointsOutsideTheSquareAreNotTrusted() {
    var p = [Float](repeating: 0, count: 77 * 3)
    for j in 0 ..< 77 { p[3 * j] = 100; p[3 * j + 1] = 100; p[3 * j + 2] = 0.9 }
    p[0] = 150; p[3] = 151  // on the edge, and past it
    let c = Conditions(frames: 1, features: [], points: p, boxes: [100, 100, 100], lens: Lens(focal: 1000, x: 100, y: 100)).observations()
    #expect(c[2] == 0.9 && c[0] == 1 && c[5] == 0 && c[8] == 0.9)
}

@Test func mirroringTwiceChangesNothing() {
    #expect(Heatmaps.mirrored.count == 77 && Heatmaps.mirrored.indices.allSatisfy { Heatmaps.mirrored[Heatmaps.mirrored[$0]] == $0 })
    #expect(Heatmaps.mirrored[9] == 10 && Heatmaps.mirrored[11] == 39 && Heatmaps.mirrored[71] == 76 && Heatmaps.mirrored[0] == 0)
}

@Test func aMapsPeakBecomesAPoint() {
    // a square of 470 px round (500, 400): a cell is 7.5 px across and 470 / 63 px down
    var maps = [Float](repeating: 0, count: 77 * 64 * 48)
    func put(_ j: Int, _ x: Int, _ y: Int, _ v: Float) { maps[(j * 64 + y) * 48 + x] = v }
    put(0, 20, 30, 0.9); put(0, 21, 30, 0.5); put(0, 20, 29, 0.4)  // leans right and up
    put(1, 0, 63, 0.8); put(1, 1, 63, 0.7)  // in the corner: no quarter step
    let p = Heatmaps.points(maps, boxes: [500, 400, 470])
    #expect(abs(p[0] - (500 - 176.25 + 7.5 * 20.25)) < 1e-3 && abs(p[1] - (400 - 235 + 470 / 63 * 29.75)) < 1e-3 && p[2] == 0.9)
    #expect(abs(p[3] - 323.75) < 1e-3 && abs(p[4] - 635) < 1e-3 && p[5] == 0.8)
}
