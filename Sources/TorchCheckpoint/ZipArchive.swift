// Copyright 2026 Xocialize LLC
// SPDX-License-Identifier: MIT OR Apache-2.0

import Foundation

/// A read-only view of the zip archive `torch.save` writes (PyTorch's "zip" serialization). Only stored (method 0)
/// entries are read, which is all `torch.save` writes; ZIP64 sizes and offsets are supported, so files over 4 GB work.
/// The file is memory-mapped, and an entry's bytes are a slice of the map: nothing is decompressed or copied.
public final class ZipArchive {
    public struct Entry {
        public let name: String
        public let size: Int
        /// Offset of the entry's data (past its local header) in the file.
        public let dataOffset: Int
    }

    public enum ZipError: Error, CustomStringConvertible {
        case notAZip(String)
        case unsupported(String)
        case missing(String)

        public var description: String {
            switch self {
            case .notAZip(let s): return "not a zip archive: \(s)"
            case .unsupported(let s): return "unsupported zip feature: \(s)"
            case .missing(let s): return "no such entry: \(s)"
            }
        }
    }

    public let url: URL
    public let data: Data
    public private(set) var entries: [String: Entry] = [:]

    public init(url: URL) throws {
        self.url = url
        self.data = try Data(contentsOf: url, options: .alwaysMapped)
        try readCentralDirectory()
    }

    public func entry(_ name: String) throws -> Entry {
        guard let e = entries[name] else { throw ZipError.missing(name) }
        return e
    }

    /// The entry's bytes, a slice of the memory map (no copy).
    public func bytes(_ name: String) throws -> Data {
        let e = try entry(name)
        return data[data.startIndex + e.dataOffset ..< data.startIndex + e.dataOffset + e.size]
    }

    // MARK: - Little-endian reads

    private func u16(_ o: Int) -> Int {
        let b = data.startIndex + o
        return Int(data[b]) | Int(data[b + 1]) << 8
    }

    private func u32(_ o: Int) -> Int {
        let b = data.startIndex + o
        return Int(data[b]) | Int(data[b + 1]) << 8 | Int(data[b + 2]) << 16 | Int(data[b + 3]) << 24
    }

    private func u64(_ o: Int) -> Int {
        var v: UInt64 = 0
        let b = data.startIndex + o
        for i in 0 ..< 8 { v |= UInt64(data[b + i]) << (8 * UInt64(i)) }
        return Int(v)
    }

    // MARK: - Central directory

    private func readCentralDirectory() throws {
        let n = data.count
        guard n >= 22 else { throw ZipError.notAZip("too short") }
        // End of central directory: the last record with signature 0x06054b50 (a comment can follow it).
        var eocd = -1
        var o = n - 22
        let lowest = max(0, n - 22 - 65_535)
        while o >= lowest {
            if u32(o) == 0x0605_4B50 { eocd = o; break }
            o -= 1
        }
        guard eocd >= 0 else { throw ZipError.notAZip("no end-of-central-directory record") }
        var count = u16(eocd + 10)
        var cdSize = u32(eocd + 12)
        var cdOffset = u32(eocd + 16)
        if count == 0xFFFF || cdSize == 0xFFFF_FFFF || cdOffset == 0xFFFF_FFFF {
            // ZIP64: the locator sits just before the EOCD and points at the ZIP64 EOCD record.
            let loc = eocd - 20
            guard loc >= 0, u32(loc) == 0x0706_4B50 else { throw ZipError.notAZip("ZIP64 locator missing") }
            let z = u64(loc + 8)
            guard z + 56 <= n, u32(z) == 0x0606_4B50 else { throw ZipError.notAZip("ZIP64 end record missing") }
            count = u64(z + 32)
            cdSize = u64(z + 40)
            cdOffset = u64(z + 48)
        }
        guard cdOffset + cdSize <= n else { throw ZipError.notAZip("central directory out of range") }
        var p = cdOffset
        for _ in 0 ..< count {
            guard p + 46 <= n, u32(p) == 0x0201_4B50 else { throw ZipError.notAZip("bad central directory entry") }
            let flags = u16(p + 8)
            let method = u16(p + 10)
            var compSize = u32(p + 20)
            var size = u32(p + 24)
            let nameLen = u16(p + 28)
            let extraLen = u16(p + 30)
            let commentLen = u16(p + 32)
            var localOffset = u32(p + 42)
            let nameStart = data.startIndex + p + 46
            guard let name = String(data: data[nameStart ..< nameStart + nameLen], encoding: .utf8) else {
                throw ZipError.notAZip("entry name is not UTF-8")
            }
            // ZIP64 extended information (header id 1) holds the 0xFFFFFFFF fields, in this order.
            var e = p + 46 + nameLen
            let extraEnd = e + extraLen
            while e + 4 <= extraEnd {
                let id = u16(e)
                let len = u16(e + 2)
                if id == 0x0001 {
                    var f = e + 4
                    if size == 0xFFFF_FFFF { size = u64(f); f += 8 }
                    if compSize == 0xFFFF_FFFF { compSize = u64(f); f += 8 }
                    if localOffset == 0xFFFF_FFFF { localOffset = u64(f); f += 8 }
                }
                e += 4 + len
            }
            if flags & 0x1 != 0 { throw ZipError.unsupported("encrypted entry \(name)") }
            if method != 0 { throw ZipError.unsupported("compressed entry \(name) (method \(method))") }
            if compSize != size { throw ZipError.unsupported("stored entry \(name) with differing sizes") }
            guard localOffset + 30 <= n, u32(localOffset) == 0x0403_4B50 else {
                throw ZipError.notAZip("bad local header for \(name)")
            }
            let dataOffset = localOffset + 30 + u16(localOffset + 26) + u16(localOffset + 28)
            guard dataOffset + size <= n else { throw ZipError.notAZip("entry \(name) out of range") }
            entries[name] = Entry(name: name, size: size, dataOffset: dataOffset)
            p += 46 + nameLen + extraLen + commentLen
        }
    }
}
