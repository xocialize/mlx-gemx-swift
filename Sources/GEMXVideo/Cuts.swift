import CoreVideo

/// Finds hard cuts: places where the picture becomes another shot from one moment to the next. Fades and dissolves aren't found, nor a jump inside a shot that changes little, nor many of the cuts between shots that are mostly black.
///
/// A picture is kept as 48 cells across its short side, its colours evened out: each channel gets the same mean and spread, so a change of light or of colouring alone isn't a new shot. Two pictures are as unlike as their 8 x 8 blocks are, on average and in grey levels, when each block may be found up to 4 cells away: so a camera that pans or a
/// person who moves makes little difference. A cut is where every picture just after is unlike every picture just before, far more than the pictures on either side are unlike each other (a flash comes back, a shaking camera is
/// restless on both sides), and nothing like it happens within 8 pictures (a car passing close to the lens goes on for a while).
/// At least 40 % of the blocks must change too: a caption that appears changes fewer. The limits were set on 114 stock clips and joins between them, the last one on 15 edited videos.
public struct Cuts {
    static let short = 48, block = 8, reach = 4, least: Float = 6, over: Float = 2.2, alone: Float = 2, round = 8, edge = 3, most: Float = 0.4
    private(set) var across = 0, down = 0
    /// Each picture's first place on the timeline, and its cells: blue, green and red of each, row by row, evened out.
    private var slots: [Int] = [], cells: [[UInt8]] = []

    public init() {}

    /// Takes the next picture of the video (32-bit BGRA), with its first place on the timeline.
    public mutating func add(_ slot: Int, _ p: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(p, .readOnly); defer { CVPixelBufferUnlockBaseAddress(p, .readOnly) }
        let w = CVPixelBufferGetWidth(p), h = CVPixelBufferGetHeight(p), row = CVPixelBufferGetBytesPerRow(p), from = CVPixelBufferGetBaseAddress(p)!.assumingMemoryBound(to: UInt8.self)
        if down == 0 { let k = Double(Self.short) / Double(min(w, h)) / 8; across = max(1, Int((Double(w) * k).rounded())) * 8; down = max(1, Int((Double(h) * k).rounded())) * 8 }
        // each cell is the mean of at most 8 x 8 pixels spread over it
        func spread(_ cell: Int, _ cells: Int, _ size: Int) -> [Int] { let a = cell * size / cells, b = max(a + 1, (cell + 1) * size / cells), n = min(8, b - a); return (0 ..< n).map { a + (2 * $0 + 1) * (b - a) / (2 * n) } }
        let xs = (0 ..< across).map { spread($0, across, w).map { 4 * $0 } }; var made = [UInt8](repeating: 0, count: across * down * 3)
        for y in 0 ..< down {
            let ys = spread(y, down, h)
            for x in 0 ..< across {
                var b = 0, g = 0, r = 0
                for v in ys { let line = from + v * row; for u in xs[x] { b += Int(line[u]); g += Int(line[u + 1]); r += Int(line[u + 2]) } }
                let n = ys.count * xs[x].count, o = 3 * (y * across + x); made[o] = UInt8((2 * b + n) / (2 * n)); made[o + 1] = UInt8((2 * g + n) / (2 * n)); made[o + 2] = UInt8((2 * r + n) / (2 * n))
            }
        }
        Self.even(&made); slots.append(slot); cells.append(made)
    }

    /// The first place on the timeline of each new shot.
    public var found: [Int] { all.filter { $0.share >= Self.most }.map(\.slot) }

    /// Where the picture changes at once and for good, and the share of its blocks that do.
    public var all: [(slot: Int, share: Float)] {
        var known: [[Int]: Float] = [:]
        /// How unlike picture `b` is to an earlier one, `a`
        func unlike(_ a: Int, _ b: Int) -> Float { if let k = known[[a, b]] { return k }; let v = Self.unlike(cells[a], cells[b], across, down).unlike; known[[a, b]] = v; return v }
        /// The two pictures after `t` against the two before: the least unlike pair
        func apart(_ t: Int) -> Float { [(t - 1, t), (t - 2, t), (t - 1, t + 1), (t - 2, t + 1)].filter { $0.0 >= 0 && $0.1 < cells.count }.map { unlike($0.0, $0.1) }.min() ?? 0 }
        let n = cells.count; var out: [(slot: Int, share: Float)] = []
        // most pictures are ruled out without looking for the blocks elsewhere, which can only make two pictures more alike
        guard n > 2 * Self.edge else { return [] }
        for t in Self.edge ... n - Self.edge where Self.plain(cells[t - 1], cells[t]) > Self.least {
            let a = apart(t); guard a > Self.least, a > Self.over * (max(unlike(t - 2, t - 1), unlike(t, t + 1)) + 1) else { continue }
            if (max(1, t - Self.round) ... min(n - 1, t + Self.round)).allSatisfy({ $0 == t || Self.alone * apart($0) < a }) { out.append((slots[t], [(t - 1, t), (t - 2, t + 1)].map { Self.unlike(Self.matched(cells[$0.0], to: cells[$0.1]), cells[$0.1], across, down).share }.min()!)) }
        }
        return out
    }

    /// Gives each channel a mean of 128 and a spread of 48. A nearly plain picture isn't stretched more than three times.
    static func even(_ v: inout [UInt8]) {
        let n = Float(v.count / 3)
        for c in 0 ..< 3 {
            var sum = 0, squares = 0; for i in stride(from: c, to: v.count, by: 3) { let x = Int(v[i]); sum += x; squares += x * x }
            let mean = Float(sum) / n, spread = max(0, Float(squares) / n - mean * mean).squareRoot(), times = 48 / max(spread, 16)
            for i in stride(from: c, to: v.count, by: 3) { v[i] = UInt8(min(max((Float(v[i]) - mean) * times + 128, 0), 255).rounded()) }
        }
    }

    /// `a` with the colours of `b`, by what most of the picture does: each channel is stretched and moved so that the middle of its dark third and of its bright third fall on theirs. A caption shifts the mean of a whole picture, but not these.
    static func matched(_ a: [UInt8], to b: [UInt8]) -> [UInt8] {
        var out = a; let n = a.count / 3
        for c in 0 ..< 3 {
            let order = (0 ..< n).sorted { a[3 * $0 + c] < a[3 * $1 + c] }
            func middle(_ part: ArraySlice<Int>, _ v: [UInt8]) -> Float { Float(part.map { v[3 * $0 + c] }.sorted()[part.count / 2]) }
            let low = order.prefix(n / 3), high = order.suffix(n / 3), a0 = middle(low, a), a1 = middle(high, a), b0 = middle(low, b), b1 = middle(high, b)
            let k = a1 - a0 < 8 ? 1 : min(max((b1 - b0) / (a1 - a0), 0.5), 2), move = (b0 + b1 - k * (a0 + a1)) / 2
            for i in 0 ..< n { out[3 * i + c] = UInt8(min(max(k * Float(a[3 * i + c]) + move, 0), 255).rounded()) }
        }
        return out
    }

    static func plain(_ a: [UInt8], _ b: [UInt8]) -> Float { var s = 0; for i in a.indices { s += abs(Int(a[i]) - Int(b[i])) }; return Float(s) / Float(a.count) }

    /// How unlike two pictures are, and the share of blocks more unlike than `least`
    static func unlike(_ a: [UInt8], _ b: [UInt8], _ w: Int, _ h: Int) -> (unlike: Float, share: Float) {
        var total = 0, changed = 0; let limit = Int(least) * block * block * 3
        a.withUnsafeBufferPointer { a in b.withUnsafeBufferPointer { b in
            for by in stride(from: 0, to: h, by: block) { for bx in stride(from: 0, to: w, by: block) {
                var best = Int.max
                for dy in -reach ... reach { for dx in -reach ... reach {
                    var s = 0
                    for y in by ..< by + block {
                        let v = min(max(y + dy, 0), h - 1) * w
                        for x in bx ..< bx + block { let i = 3 * (v + min(max(x + dx, 0), w - 1)), j = 3 * (y * w + x); s += abs(Int(a[i]) - Int(b[j])) + abs(Int(a[i + 1]) - Int(b[j + 1])) + abs(Int(a[i + 2]) - Int(b[j + 2])) }
                        if s >= best { break }
                    }
                    best = min(best, s)
                } }
                total += best; if best > limit { changed += 1 }
            } }
        } }
        return (Float(total) / Float(w * h * 3), Float(changed * block * block) / Float(w * h))
    }
}
