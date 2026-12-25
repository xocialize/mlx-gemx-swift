// Copyright 2026 Xocialize LLC
// SPDX-License-Identifier: MIT OR Apache-2.0

import Foundation

/// A PyTorch zip checkpoint (`torch.save`, Lightning `.ckpt`) read as data: the pickled object tree with every tensor
/// as a `TorchTensorRef` into the memory-mapped archive. No pickle code runs, so an untrusted file can only fail to
/// parse, never act.
public final class TorchCheckpoint {
    public let archive: ZipArchive
    /// The archive's top folder (`archive/`, or the file's stem in older torch versions).
    public let prefix: String
    public let root: PickleValue

    public init(url: URL) throws {
        archive = try ZipArchive(url: url)
        guard let pkl = archive.entries.keys.filter({ $0.hasSuffix("/data.pkl") }).min(by: { $0.count < $1.count })
        else { throw PickleError.malformed("no data.pkl in \(url.lastPathComponent)") }
        prefix = String(pkl.dropLast("data.pkl".count))
        if let order = try? archive.bytes(prefix + "byteorder"), String(decoding: order, as: UTF8.self) != "little" {
            throw PickleError.refused("big-endian checkpoint")
        }
        root = try PickleReader.read(archive.bytes(pkl))
    }

    /// The bytes of a tensor, densely packed in row-major order (a strided view is gathered).
    public func bytes(of t: TorchTensorRef) throws -> Data {
        // A hostile file can name any shape: every size is checked so bad arithmetic throws instead of trapping.
        guard t.offset >= 0, t.storage.numel >= 0, t.shape.count == t.stride.count,
              t.shape.allSatisfy({ $0 >= 0 }), t.stride.allSatisfy({ $0 >= 0 })
        else { throw PickleError.malformed("tensor with a negative size, stride or offset") }
        var n = 1
        for d in t.shape {
            let (m, o) = n.multipliedReportingOverflow(by: d)
            guard !o, m <= Int(Int32.max) * 64 else { throw PickleError.malformed("tensor too large") }
            n = m
        }
        let storage = try archive.bytes(prefix + "data/" + t.storage.key)
        let es = t.dtype.byteSize
        guard t.storage.numel <= storage.count / es else { throw PickleError.malformed("storage \(t.storage.key) short") }
        if t.count == 0 { return Data() }
        if t.isContiguous {
            let start = storage.startIndex + t.offset * es
            guard t.offset <= storage.count / es - t.count else { throw PickleError.malformed("tensor past its storage") }
            let end = start + t.count * es
            guard end <= storage.endIndex else { throw PickleError.malformed("tensor past its storage") }
            return Data(storage[start ..< end])
        }
        var out = Data(count: t.count * es)
        var maxIndex = t.offset
        for (d, s) in zip(t.shape, t.stride) {
            let (step, o1) = (d - 1).multipliedReportingOverflow(by: s)
            let (sum, o2) = maxIndex.addingReportingOverflow(step)
            guard !o1, !o2 else { throw PickleError.malformed("strided tensor too large") }
            maxIndex = sum
        }
        guard maxIndex < storage.count / es else { throw PickleError.malformed("strided tensor past its storage") }
        storage.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
            out.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
                var index = [Int](repeating: 0, count: t.shape.count)
                for n in 0 ..< t.count {
                    var e = t.offset
                    for k in 0 ..< index.count { e += index[k] * t.stride[k] }
                    memcpy(dst.baseAddress! + n * es, src.baseAddress! + e * es, es)
                    var k = index.count - 1
                    while k >= 0 {
                        index[k] += 1
                        if index[k] < t.shape[k] { break }
                        index[k] = 0
                        k -= 1
                    }
                }
            }
        }
        return out
    }

    /// Every tensor under a dict of tensors (e.g. `root["state_dict"]`), by key.
    public static func tensors(in value: PickleValue?) -> [(String, TorchTensorRef)] {
        guard let d = value?.dict else { return [] }
        return d.stringItems.compactMap { k, v in v.tensor.map { (k, $0) } }
    }
}
