// Copyright 2026 Xocialize LLC
// SPDX-License-Identifier: MIT OR Apache-2.0

// Reads a safetensors file as data: the JSON header's table, and each tensor's bytes from a memory-mapped file.

import Foundation

public final class SafetensorsReader {
    public struct Entry: Sendable { public let dtype: String; public let shape: [Int]; public let range: Range<Int> }
    public enum ReadError: Error, CustomStringConvertible {
        case bad(String)
        public var description: String { switch self { case .bad(let s): return "safetensors: \(s)" } }
    }

    public let entries: [String: Entry]
    let data: Data
    let base: Int

    public init(url: URL) throws {
        data = try Data(contentsOf: url, options: .alwaysMapped)
        guard data.count >= 8 else { throw ReadError.bad("too short") }
        let n = data.prefix(8).enumerated().reduce(0) { $0 | Int($1.element) << (8 * $1.offset) }
        guard n > 0, 8 + n <= data.count,
              let json = try JSONSerialization.jsonObject(with: data.subdata(in: 8 ..< 8 + n)) as? [String: Any] else {
            throw ReadError.bad("bad header")
        }
        base = 8 + n
        var e: [String: Entry] = [:]
        for (k, v) in json where k != "__metadata__" {
            guard let d = v as? [String: Any], let dtype = d["dtype"] as? String, let shape = d["shape"] as? [Int],
                  let off = d["data_offsets"] as? [Int], off.count == 2, off[0] <= off[1], base + off[1] <= data.count else {
                throw ReadError.bad("bad entry \(k)")
            }
            e[k] = Entry(dtype: dtype, shape: shape, range: off[0] ..< off[1])
        }
        entries = e
    }

    public func bytes(_ name: String) throws -> Data {
        guard let e = entries[name] else { throw ReadError.bad("no tensor \(name)") }
        return data.subdata(in: base + e.range.lowerBound ..< base + e.range.upperBound)
    }
}
