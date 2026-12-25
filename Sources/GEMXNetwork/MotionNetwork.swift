import Foundation
import GEMXMotion
import MLX
import MLXFast
import MLXNN

// The motion model (gem/motion/network): 12 layers, 512 wide, 8 heads. Exact GELU everywhere but in the layers' own MLPs.

// It runs on the processor, so its activations are plain operations with MLXNN's formulas. MLXNN's own are `compile`d: on
// the processor MLX then builds a library while running and loads it, which macOS refuses in a signed app with the hardened
// runtime (a Gaea plugin's worker), and the process ends.
private func plainSilu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }
private func plainGelu(_ x: MLXArray) -> MLXArray { x * (1 + erf(x / sqrt(2))) / 2 }
private func plainGeluApproximate(_ x: MLXArray) -> MLXArray { 0.5 * x * (1 + tanh(sqrt(2 / Float.pi) * (x + 0.044715 * x ** 3))) }

final class Projection: Module {
    let fc1: Linear, fc2: Linear, approximate: Bool
    init(_ input: Int, _ hidden: Int, _ output: Int, approximate: Bool = false) { fc1 = Linear(input, hidden); fc2 = Linear(hidden, output); self.approximate = approximate }
    func callAsFunction(_ x: MLXArray) -> MLXArray { let h = fc1(x); return fc2(approximate ? plainGeluApproximate(h) : plainGelu(h)) }
}

final class SmoothPair: Module {
    let first: Linear, second: Linear
    init(_ input: Int, _ width: Int) { first = Linear(input, width); second = Linear(width, width) }
    func callAsFunction(_ x: MLXArray) -> MLXArray { second(plainSilu(first(x))) }
}

final class ScaledInput: Module {
    let norm: LayerNorm, linear: Linear
    init(_ input: Int, _ width: Int) { norm = LayerNorm(dimensions: input, eps: 1e-5); linear = Linear(input, width) }
    func callAsFunction(_ x: MLXArray) -> MLXArray { linear(norm(x)) }
}

final class Attention: Module {
    let query: Linear, key: Linear, value: Linear, proj: Linear, heads: Int
    init(_ width: Int, heads: Int) { query = Linear(width, width); key = Linear(width, width); value = Linear(width, width); proj = Linear(width, width); self.heads = heads }

    func callAsFunction(_ x: MLXArray, angles: (cos: MLXArray, sin: MLXArray), mask: MLXArray?) -> MLXArray {
        let (b, n, w) = (x.dim(0), x.dim(1), x.dim(2)), split = { (v: MLXArray) in v.reshaped(b, n, self.heads, w / self.heads).transposed(0, 2, 1, 3) }
        // neighbouring numbers are a pair that turns with time
        func turned(_ v: MLXArray) -> MLXArray {
            let p = v.reshaped(b, heads, n, w / heads / 2, 2), a = p[.ellipsis, 0], c = p[.ellipsis, 1]
            return stacked([a * angles.cos - c * angles.sin, c * angles.cos + a * angles.sin], axis: -1).reshaped(b, heads, n, w / heads)
        }
        let out = MLXFast.scaledDotProductAttention(queries: turned(split(query(x))), keys: turned(split(key(x))), values: split(value(x)), scale: 1 / Float(w / heads).squareRoot(), mask: mask)
        return proj(out.transposed(0, 2, 1, 3).reshaped(b, n, w))
    }
}

final class Layer: Module {
    let norm1: LayerNorm, attn: Attention, norm2: LayerNorm, mlp: Projection
    @ParameterInfo(key: "gate_msa") var attentionGate: MLXArray
    @ParameterInfo(key: "gate_mlp") var mlpGate: MLXArray
    init(_ width: Int, heads: Int) {
        norm1 = LayerNorm(dimensions: width, eps: 1e-6); norm2 = LayerNorm(dimensions: width, eps: 1e-6)
        attn = Attention(width, heads: heads); mlp = Projection(width, 4 * width, width, approximate: true)
        super.init()
        attentionGate = zeros([1, 1, width]); mlpGate = zeros([1, 1, width])
    }
    func callAsFunction(_ x: MLXArray, angles: (cos: MLXArray, sin: MLXArray), mask: MLXArray?) -> MLXArray {
        let h = x + attentionGate * attn(norm1(x), angles: angles, mask: mask)
        return h + mlpGate * mlp(norm2(h))
    }
}

final class Core: Module {
    static let window = 120, output = Prediction.width
    let blocks: [Layer]
    @ModuleInfo(key: "time_embed") var time: SmoothPair
    @ParameterInfo(key: "time_row") var timeRow: MLXArray
    @ModuleInfo(key: "add_cond_linear") var mix: Linear
    @ModuleInfo(key: "final_layer") var motion: Projection
    @ModuleInfo(key: "pred_cam_head") var camera: Projection
    @ModuleInfo(key: "static_conf_head") var contacts: Projection
    @ModuleInfo(key: "cliffcam_embedder") var placement: SmoothPair
    @ModuleInfo(key: "cam_angvel_embedder") var cameraTurn: SmoothPair
    @ModuleInfo(key: "imgseq_embedder") var features: ScaledInput

    init(width: Int = 512, layers: Int = 12, heads: Int = 8) {
        blocks = (0 ..< layers).map { _ in Layer(width, heads: heads) }
        super.init()
        time = SmoothPair(width, width); timeRow = zeros([width]); mix = Linear(Self.output + width, width)
        motion = Projection(width, width, Self.output); camera = Projection(width, width, 3); contacts = Projection(width, width, 6)
        placement = SmoothPair(3, width); cameraTurn = SmoothPair(6, width); features = ScaledInput(1024, width)
    }

    func callAsFunction(_ condition: MLXArray) -> (motion: MLXArray, camera: MLXArray, contacts: MLXArray) {
        let n = condition.dim(1), half = 32
        var x = condition + time(timeRow)
        x = mix(concatenated([x, zeros([1, n, Self.output])], axis: -1))
        let rate = 1 / pow(MLXArray(Float(10000)), MLXArray(stride(from: 0, to: 2 * half, by: 2).map { Float($0) / Float(2 * half) }))
        let angle = MLXArray((0 ..< n).map(Float.init)).reshaped(n, 1) * rate
        let angles = (cos: cos(angle), sin: sin(angle)), mask = Self.mask(n)
        for b in blocks { x = b(x, angles: angles, mask: mask) }
        // one build for the whole clip
        let m = motion(x), build = broadcast(m[0..., 0..., 456 ..< 640].sum(axis: 1, keepDims: true) / Float(n), to: [1, n, 184])
        var c = camera(x) * MLXArray([0.1784, 0.0956, 0.0764] as [Float]) + MLXArray([1.0606, -0.0027, 0.2702] as [Float])
        c = concatenated([maximum(c[.ellipsis, 0 ..< 1], MLXArray(Float(0.25))), c[.ellipsis, 1...]], axis: -1)
        return (concatenated([m[.ellipsis, 0 ..< 456], build, m[.ellipsis, 640...]], axis: -1), c, contacts(x))
    }

    /// Above 120 frames, each frame sees the 120 round it (at the ends, the first or last 120).
    static func mask(_ n: Int) -> MLXArray? {
        guard n > window else { return nil }
        var seen = [Bool](repeating: false, count: n * n)
        for i in 0 ..< n { for j in min(n - window, max(0, i - window / 2)) ..< max(window, min(n, i + window / 2)) { seen[i * n + j] = true } }
        return MLXArray(seen, [1, 1, n, n])
    }
}

final class MotionNetwork: Module {
    @ModuleInfo(key: "learned_pos_linear") var point: Linear
    @ParameterInfo(key: "learned_pos_params") var unseen: MLXArray
    @ModuleInfo(key: "embed_noisyobs") var points: Projection
    let denoiser: Core

    override init() {
        denoiser = Core()
        super.init()
        point = Linear(2, 32); unseen = zeros([Joints.count, 32]); points = Projection(Joints.count * 32, 1024, 512)
    }

    /// Everything the model is told about each frame, as one row of 512.
    func condition(_ c: Conditions) -> MLXArray {
        let n = c.frames, seen = MLXArray(c.observations(), [1, n, Joints.count, 3]), sure = seen[.ellipsis, 2 ..< 3] .> 0.5
        let each = which(sure, point(which(sure, seen[.ellipsis, 0 ..< 2], MLXArray(Float(0)))), unseen).reshaped(1, n, -1)
        return points(each) + denoiser.placement(MLXArray(c.placement(), [1, n, 3])) + denoiser.cameraTurn(MLXArray(c.scaledCameraTurns(), [1, n, 6]))
            + denoiser.features(MLXArray(c.features, [1, n, 1024]))
    }
}

/// The motion model with its weights: conditions in, 655 numbers a frame out.
public final class MotionModel {
    let network = MotionNetwork()
    public let statistics: Statistics

    /// `file`: what GEMXConvert writes. Every weight must be there, and nothing else.
    public init(file: URL) throws {
        var a = try loadArrays(url: file)
        guard let mean = a.removeValue(forKey: "stats.mean"), let spread = a.removeValue(forKey: "stats.std") else { throw CocoaError(.fileReadCorruptFile) }
        statistics = Statistics(mean: mean.asArray(Float.self), rawSpread: spread.asArray(Float.self))
        try network.update(parameters: ModuleParameters.unflattened(a), verify: [.all])
        eval(network)
    }

    public func condition(_ c: Conditions) -> [Float] { network.condition(c).asArray(Float.self) }

    public func callAsFunction(_ c: Conditions) -> Prediction {
        let o = network.denoiser(network.condition(c))
        eval(o.motion, o.camera, o.contacts)
        return Prediction(motion: o.motion.asArray(Float.self), camera: o.camera.asArray(Float.self), contacts: o.contacts.asArray(Float.self))
    }
}
