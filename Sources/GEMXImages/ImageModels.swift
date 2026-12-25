import Foundation
import GEMXMotion
import MLX
import MLXFast
import MLXNN

extension Module {
    /// Brings the weights into memory a few at a time, so that a cancelled task needn't wait for all of them.
    func fetch() throws { for (_, v) in parameters().flattened() { try Task.checkCancellation(); eval(v) } }
}

// MARK: The 2D points

/// Doubles the picture's size, then a fixed normalisation (batch norm with its saved averages) and a ReLU.
final class Upsampler: Module {
    let up: ConvTransposed2d
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "bias") var bias: MLXArray
    @ParameterInfo(key: "mean") var mean: MLXArray
    @ParameterInfo(key: "variance") var variance: MLXArray
    init(_ input: Int) {
        up = ConvTransposed2d(inputChannels: input, outputChannels: 256, kernelSize: 4, stride: 2, padding: 1, bias: false)
        super.init()
        weight = zeros([256]); bias = zeros([256]); mean = zeros([256]); variance = zeros([256])
    }
    func callAsFunction(_ x: MLXArray, _ i: Int, _ see: (String, MLXArray) -> Void) -> MLXArray {
        let h = up(x); see("head\(3 * i)", h.transposed(0, 3, 1, 2))
        let y = (h - mean) * (weight / sqrt(variance + 1e-5)) + bias; see("head\(3 * i + 1)", y.transposed(0, 3, 1, 2))
        return relu(y)
    }
}

final class PointsNetwork: Module {
    let encoder: ImageEncoder, upsamplers: [Upsampler], final: Conv2d
    init(rotary: Rotary) {
        encoder = ImageEncoder(rotary: rotary, eps: 1e-6); upsamplers = [Upsampler(ImageEncoder.width), Upsampler(256)]
        final = Conv2d(inputChannels: 256, outputChannels: Joints.count, kernelSize: 1)
    }
    /// pictures x 77 x 64 x 48
    func callAsFunction(_ x: MLXArray, see: (String, MLXArray) -> Void = { _, _ in }) -> MLXArray {
        maps(encoder(x, see: see), rows: x.dim(2) / 16, columns: x.dim(3) / 16, see: see)
    }
    func maps(_ tokens: MLXArray, rows: Int, columns: Int, see: (String, MLXArray) -> Void = { _, _ in }) -> MLXArray {
        var h = tokens.reshaped(tokens.dim(0), rows, columns, ImageEncoder.width)
        for (i, u) in upsamplers.enumerated() { h = u(h, i, see) }
        let m = final(h).transposed(0, 3, 1, 2); see("maps", m)
        return m
    }
}

/// 77 points for each cut-out of a person.
public final class PointsModel {
    let network: PointsNetwork
    /// `rotary`: anything but `.bfloat16` is for tests; the model was trained with the rounding.
    public init(file: URL, rotary: Rotary = .bfloat16) throws {
        network = PointsNetwork(rotary: rotary)
        var a = try loadArrays(url: file)
        for k in ["encoder.patch.weight", "final.weight"] { a[k] = a[k]?.transposed(0, 2, 3, 1) }
        for k in ["upsamplers.0.up.weight", "upsamplers.1.up.weight"] { a[k] = a[k]?.transposed(1, 2, 3, 0) }  // in, out, h, w -> out, h, w, in
        try network.update(parameters: ModuleParameters.unflattened(a), verify: [.all]); try network.fetch()
    }

    /// `crops`: pictures x 3 x 256 x 192. Each is read as it is and mirrored, and the two are averaged.
    public func heatmaps(_ crops: MLXArray) -> MLXArray {
        let b = crops.dim(0), m = network(concatenated([crops, crops[.ellipsis, .stride(by: -1)]]))
        return (m[0 ..< b] + m[b...].take(MLXArray(Heatmaps.mirrored), axis: 1)[.ellipsis, .stride(by: -1)]) * 0.5
    }

    public func points(_ crops: MLXArray, boxes: [Float]) -> [Float] { Heatmaps.points(heatmaps(crops).asType(.float32).asArray(Float.self), boxes: boxes) }
    public func stages(_ x: MLXArray, see: (String, MLXArray) -> Void) { _ = network(x, see: see) }
    public func layer(_ i: Int, _ tokens: MLXArray) -> MLXArray { network.encoder.layer(i, tokens, rows: 16, columns: 12) }
    public func maps(tokens: MLXArray) -> MLXArray { network.maps(tokens, rows: 16, columns: 12) }
    /// The picture tokens of the cut-outs and of their mirror images.
    public func features(_ crops: MLXArray) -> MLXArray { network.encoder(concatenated([crops, crops[.ellipsis, .stride(by: -1)]])) }
}

// MARK: The pose features

final class DecoderAttention: Module {
    static let heads = 8, depth = 64
    let norm: LayerNorm, q: Linear, kv: Linear, out: Linear
    init(_ width: Int, reads: Int) {
        let inner = Self.heads * Self.depth
        norm = LayerNorm(dimensions: width, eps: 1e-5); q = Linear(width, inner, bias: false); kv = Linear(reads, 2 * inner, bias: false); out = Linear(inner, width)
    }
    /// Without `context` it reads its own input.
    func callAsFunction(_ x: MLXArray, context: MLXArray? = nil) -> MLXArray {
        let h = norm(x), split = { (v: MLXArray) in v.reshaped(v.dim(0), v.dim(1), Self.heads, Self.depth).transposed(0, 2, 1, 3) }, pair = kv(context ?? h).split(parts: 2, axis: -1)
        let o = MLXFast.scaledDotProductAttention(queries: split(q(h)), keys: split(pair[0]), values: split(pair[1]), scale: 1 / Float(Self.depth).squareRoot(), mask: .none)
        return out(o.transposed(0, 2, 1, 3).reshaped(x.dim(0), x.dim(1), Self.heads * Self.depth))
    }
}

final class DecoderLayer: Module {
    let own: DecoderAttention, picture: DecoderAttention, norm: LayerNorm, first: Linear, second: Linear
    init(_ width: Int) {
        own = DecoderAttention(width, reads: width); picture = DecoderAttention(width, reads: ImageEncoder.width)
        norm = LayerNorm(dimensions: width, eps: 1e-5); first = Linear(width, width); second = Linear(width, width)
    }
    func callAsFunction(_ x: MLXArray, _ tokens: MLXArray) -> MLXArray {
        var h = own(x) + x
        h = picture(h, context: tokens) + h
        return second(gelu(first(norm(h)))) + h
    }
}

final class PoseNetwork: Module {
    static let width = 1024
    let encoder: ImageEncoder, layers: [DecoderLayer]
    @ModuleInfo(key: "start_linear") var startLinear: Linear
    @ParameterInfo(key: "start") var start: MLXArray
    @ParameterInfo(key: "place") var place: MLXArray

    override init() {
        encoder = ImageEncoder(rotary: .plain, eps: 1e-5); layers = (0 ..< 6).map { _ in DecoderLayer(Self.width) }
        super.init()
        startLinear = Linear(652, Self.width); start = zeros([1, 649]); place = zeros([1, 1, Self.width])
    }
    func callAsFunction(_ x: MLXArray, placement: MLXArray, see: (String, MLXArray) -> Void = { _, _ in }) -> MLXArray {
        decode(encoder(x, see: see), placement: placement, see: see)
    }
    func decode(_ tokens: MLXArray, placement: MLXArray, see: (String, MLXArray) -> Void = { _, _ in }) -> MLXArray {
        let begin = startLinear(concatenated([broadcast(start, to: [tokens.dim(0), 649]), placement], axis: -1)); see("token_in", begin)
        var h = begin.expandedDimensions(axis: 1) + place
        for (i, l) in layers.enumerated() { h = l(h, tokens); see("decoder\(i)", h) }
        return h[0..., 0]
    }
}

/// 1024 numbers about the pose for each cut-out of a person. NVIDIA's model also reads a pose, a build and a camera out of
/// them; the motion model never sees those, so they are left out.
public final class PoseModel {
    let network = PoseNetwork()
    public init(file: URL) throws {
        var a = try loadArrays(url: file)
        a["encoder.patch.weight"] = a["encoder.patch.weight"]?.transposed(0, 2, 3, 1)
        try network.update(parameters: ModuleParameters.unflattened(a), verify: [.all]); try network.fetch()
    }
    /// `crops`: pictures x 3 x 256 x 256. `placement`: where each square is and how large, in focal lengths (`Conditions.placement`).
    public func callAsFunction(_ crops: MLXArray, placement: [Float]) -> MLXArray { network(crops, placement: MLXArray(placement, [crops.dim(0), 3])) }
    public func stages(_ x: MLXArray, placement: [Float], see: (String, MLXArray) -> Void) { _ = network(x, placement: MLXArray(placement, [x.dim(0), 3]), see: see) }
    public func features(_ crops: MLXArray) -> MLXArray { network.encoder(crops) }
    public func decode(tokens: MLXArray, placement: [Float]) -> MLXArray { network.decode(tokens, placement: MLXArray(placement, [tokens.dim(0), 3])) }
}
