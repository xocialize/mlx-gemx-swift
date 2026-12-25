// Copyright 2026 Xocialize LLC
// SPDX-License-Identifier: MIT OR Apache-2.0

import Foundation

/// Writes tensors as a safetensors file (an 8-byte header length, a JSON header, then the packed data), streaming the
/// data so a multi-gigabyte file is never held in memory.
public enum SafetensorsWriter {
    public struct Tensor {
        public let name: String
        public let dtype: TorchDType
        public let shape: [Int]
        public let bytes: () throws -> Data

        public init(name: String, dtype: TorchDType, shape: [Int], bytes: @escaping () throws -> Data) {
            self.name = name
            self.dtype = dtype
            self.shape = shape
            self.bytes = bytes
        }
    }

    static func code(_ d: TorchDType) -> String {
        switch d {
        case .float32: return "F32"
        case .float16: return "F16"
        case .bfloat16: return "BF16"
        case .float64: return "F64"
        case .int64: return "I64"
        case .int32: return "I32"
        case .int16: return "I16"
        case .int8: return "I8"
        case .uint8: return "U8"
        case .bool: return "BOOL"
        }
    }

    public static func write(_ tensors: [Tensor], metadata: [String: String] = [:], to url: URL) throws {
        let sorted = tensors.sorted { $0.name < $1.name }
        var header: [String: Any] = [:]
        if !metadata.isEmpty { header["__metadata__"] = metadata }
        var offset = 0
        for t in sorted {
            let n = t.shape.reduce(1, *) * t.dtype.byteSize
            header[t.name] = ["dtype": code(t.dtype), "shape": t.shape, "data_offsets": [offset, offset + n]] as [String: Any]
            offset += n
        }
        var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while (8 + json.count) % 8 != 0 { json.append(0x20) }  // pad with spaces to 8-byte alignment
        let tmp = url.appendingPathExtension("partial")
        FileManager.default.createFile(atPath: tmp.path, contents: nil)
        let fh = try FileHandle(forWritingTo: tmp)
        var len = UInt64(json.count).littleEndian
        try fh.write(contentsOf: Data(bytes: &len, count: 8))
        try fh.write(contentsOf: json)
        for t in sorted {
            // One tensor at a time: without the pool, the bridged buffers FileHandle writes stay alive until the
            // whole file is done (a 3.5 GB conversion peaked at 6.85 GB).
            try autoreleasepool {
                let d = try t.bytes()
                let n = t.shape.reduce(1, *) * t.dtype.byteSize
                guard d.count == n else { throw PickleError.malformed("\(t.name): \(d.count) bytes, expected \(n)") }
                try fh.write(contentsOf: d)
            }
        }
        try fh.close()
        if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
        try FileManager.default.moveItem(at: tmp, to: url)
    }
}
