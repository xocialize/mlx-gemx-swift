import Foundation
import MLX
import MLXFast
import MLXNN

// Meta's DINOv3 ViT-H/16+ as GEM-X uses it (gem/common/backbones/dinov3.py round Hugging Face's DINOv3ViTModel): 32
// layers, 1280 wide, 20 heads, a gated MLP, 4 extra tokens. The last layer's picture tokens after one final norm.
//
// The rotary periods are the rounded ones saved in the checkpoint (1.3359375, 1.78125, ...), not powers of 100. Queries,
// keys and values have no bias here: it is zero in both checkpoints, and the converter refuses a file where it would count.

/// How the positions are worked out.
public enum Rotary: Sendable {
    /// In 32 bits (the pose model).
    case plain
    /// Every step rounded to bfloat16, and queries and keys rounded too (the 2D-point model, which was trained so).
    case bfloat16

    /// Rounded to bfloat16, ties to even, and back.
    static func rounded(_ v: Float) -> Float {
        let b = v.bitPattern, low = b & 0xFFFF, up = low > 0x8000 || (low == 0x8000 && b & 0x10000 != 0)
        return Float(bitPattern: (b & 0xFFFF_0000) &+ (up ? 0x10000 : 0))
    }

    /// cos and sin for each cell of the picture, 64 a cell: rows then columns, twice.
    public func table(rows: Int, columns: Int, periods: [Float]) -> (cos: [Float], sin: [Float]) {
        let r: (Float) -> Float = self == .plain ? { $0 } : Self.rounded, turn = Float(2 * Double.pi)
        func angles(_ i: Int, of n: Int) -> [Float] {
            let place = r(2 * r((Float(i) + 0.5) / Float(n)) - 1), full = r(turn * place)
            return periods.map { self == .plain ? full * (1 / $0) : r(full / $0) }
        }
        let y = (0 ..< rows).map { angles($0, of: rows) }, x = (0 ..< columns).map { angles($0, of: columns) }
        var c: [Float] = [], s: [Float] = []
        for i in 0 ..< rows { for j in 0 ..< columns { let a = y[i] + x[j]; for _ in 0 ..< 2 { c += a.map { r(cosf($0)) }; s += a.map { r(sinf($0)) } } } }
        return (c, s)
    }

    /// Turns the picture tokens of queries or keys (pictures x heads x tokens x 64); the 5 tokens before them are only rounded.
    public func turned(_ v: MLXArray, _ angles: (cos: MLXArray, sin: MLXArray)) -> MLXArray {
        let v = self == .bfloat16 ? v.asType(.bfloat16) : v, first = v.dim(2) - angles.cos.dim(0), half = v.dim(3) / 2
        let p = v[0..., 0..., first..., 0...], other = concatenated([-p[.ellipsis, half...], p[.ellipsis, 0 ..< half]], axis: -1)
        return concatenated([v[0..., 0..., 0 ..< first, 0...], p * angles.cos + other * angles.sin], axis: 2)
    }
}

final class EncoderAttention: Module {
    static let heads = 20
    let qkv: Linear, proj: Linear
    init(_ width: Int) { qkv = Linear(width, 3 * width, bias: false); proj = Linear(width, width) }

    func callAsFunction(_ x: MLXArray, _ angles: (cos: MLXArray, sin: MLXArray), _ rotary: Rotary) -> MLXArray {
        let (b, n, w) = (x.dim(0), x.dim(1), x.dim(2)), depth = w / Self.heads
        let all = qkv(x).reshaped(b, n, 3, Self.heads, depth).transposed(2, 0, 3, 1, 4), v = all[2]
        let q = rotary.turned(all[0], angles).asType(v.dtype), k = rotary.turned(all[1], angles).asType(v.dtype)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(depth).squareRoot(), mask: .none)
        return proj(out.transposed(0, 2, 1, 3).reshaped(b, n, w))
    }
}

final class GatedMLP: Module {
    let w1: Linear, w2: Linear, w3: Linear
    init(_ width: Int) { w1 = Linear(width, 4 * width); w2 = Linear(width, 4 * width); w3 = Linear(4 * width, width) }
    func callAsFunction(_ x: MLXArray) -> MLXArray { w3(silu(w1(x)) * w2(x)) }
}

final class EncoderLayer: Module {
    let norm1: LayerNorm, attn: EncoderAttention, norm2: LayerNorm, mlp: GatedMLP
    @ParameterInfo(key: "scale1") var scale1: MLXArray
    @ParameterInfo(key: "scale2") var scale2: MLXArray
    init(_ width: Int, eps: Float) {
        norm1 = LayerNorm(dimensions: width, eps: eps); norm2 = LayerNorm(dimensions: width, eps: eps)
        attn = EncoderAttention(width); mlp = GatedMLP(width)
        super.init()
        scale1 = zeros([width]); scale2 = zeros([width])
    }
    func callAsFunction(_ x: MLXArray, _ angles: (cos: MLXArray, sin: MLXArray), _ rotary: Rotary) -> MLXArray {
        let h = x + attn(norm1(x), angles, rotary) * scale1
        return h + mlp(norm2(h)) * scale2
    }
}

/// Pictures in (pictures x 3 x height x width, normalised), picture tokens out (pictures x cells x 1280). It works in the numbers its weights are in, 32 or 16 bits, and takes and gives 32.
final class ImageEncoder: Module {
    static let width = 1280, patch = 16
    let patch: Conv2d, blocks: [EncoderLayer], norm: LayerNorm
    @ParameterInfo(key: "first_tokens") var firstTokens: MLXArray
    @ParameterInfo(key: "periods") var periods: MLXArray
    let rotary: Rotary

    init(rotary: Rotary, eps: Float, layers: Int = 32) {
        let w = Self.width
        patch = Conv2d(inputChannels: 3, outputChannels: w, kernelSize: 16, stride: 16)
        blocks = (0 ..< layers).map { _ in EncoderLayer(w, eps: eps) }; norm = LayerNorm(dimensions: w, eps: eps); self.rotary = rotary
        super.init()
        firstTokens = zeros([1, 5, w]); periods = zeros([16])
    }

    func angles(rows: Int, columns: Int) -> (cos: MLXArray, sin: MLXArray) {
        let t = rotary.table(rows: rows, columns: columns, periods: periods.asArray(Float.self)), type: DType = rotary == .bfloat16 ? .bfloat16 : .float32
        return (MLXArray(t.cos, [rows * columns, 64]).asType(type), MLXArray(t.sin, [rows * columns, 64]).asType(type))
    }

    func callAsFunction(_ pictures: MLXArray, see: (String, MLXArray) -> Void = { _, _ in }) -> MLXArray {
        let b = pictures.dim(0), rows = pictures.dim(2) / Self.patch, columns = pictures.dim(3) / Self.patch, a = angles(rows: rows, columns: columns)
        var x = concatenated([broadcast(firstTokens, to: [b, 5, Self.width]), patch(pictures.transposed(0, 2, 3, 1).asType(firstTokens.dtype)).reshaped(b, rows * columns, Self.width)], axis: 1)
        see("embedded", x)
        for (i, layer) in blocks.enumerated() { x = layer(x, a, rotary); see("layer\(i)", x) }
        x = norm(x); see("normed", x)
        return x[0..., 5..., 0...].asType(.float32)
    }

    /// One layer alone, on all the tokens of pictures of `rows` x `columns` cells.
    func layer(_ i: Int, _ x: MLXArray, rows: Int, columns: Int) -> MLXArray { blocks[i](x, angles(rows: rows, columns: columns), rotary) }
}
