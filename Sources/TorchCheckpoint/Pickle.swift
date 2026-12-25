// Copyright 2026 Xocialize LLC
// SPDX-License-Identifier: MIT OR Apache-2.0

import Foundation

/// A value read from a pickle stream. Nothing in a pickle is ever executed: a `GLOBAL` becomes a `.global` name, and
/// calling it (`REDUCE`, `NEWOBJ`) builds an inert `.object` that records the callable and its arguments, except for the
/// few torch and stdlib callables `PickleReader` knows how to read as data (tensors, `OrderedDict`, `set`).
public indirect enum PickleValue: CustomStringConvertible {
    case none
    case bool(Bool)
    case int(Int)
    case bigInt(Data)  // LONG1/LONG4 too wide for Int: little-endian two's complement
    case float(Double)
    case string(String)
    case bytes(Data)
    case list(PickleList)
    case tuple([PickleValue])
    case dict(PickleDict)
    case set([PickleValue])
    case global(module: String, name: String)
    case object(PickleObject)
    case storage(TorchStorageRef)
    case tensor(TorchTensorRef)

    public var description: String {
        switch self {
        case .none: return "None"
        case .bool(let b): return b ? "True" : "False"
        case .int(let i): return "\(i)"
        case .bigInt(let d): return "<int \(d.count) bytes>"
        case .float(let f): return "\(f)"
        case .string(let s): return "'\(s)'"
        case .bytes(let d): return "<bytes \(d.count)>"
        case .list(let l): return "[\(l.items.count) items]"
        case .tuple(let t): return "(\(t.map(\.description).joined(separator: ", ")))"
        case .dict(let d): return "{\(d.items.count) items}"
        case .set(let s): return "set(\(s.count))"
        case .global(let m, let n): return "\(m).\(n)"
        case .object(let o): return "<\(o.callable) object>"
        case .storage(let s): return "<storage \(s.key) \(s.dtype)>"
        case .tensor(let t): return "<tensor \(t.dtype) \(t.shape)>"
        }
    }

    public var string: String? { if case .string(let s) = self { return s }; return nil }
    public var int: Int? { if case .int(let i) = self { return i }; return nil }
    public var dict: PickleDict? { if case .dict(let d) = self { return d }; return nil }
    public var tensor: TorchTensorRef? { if case .tensor(let t) = self { return t }; return nil }

    public var double: Double? {
        switch self {
        case .float(let f): return f
        case .int(let i): return Double(i)
        default: return nil
        }
    }

    /// The value under `key` when this is a dict with string keys.
    public subscript(key: String) -> PickleValue? { dict?[key] }
}

/// A list, by reference: pickles append to a list after it is memoized.
public final class PickleList {
    public var items: [PickleValue] = []
}

/// A dict, by reference, keeping insertion order (Python dicts are ordered).
public final class PickleDict {
    public private(set) var keys: [PickleValue] = []
    public private(set) var values: [PickleValue] = []
    private var stringIndex: [String: Int] = [:]

    public var items: [(PickleValue, PickleValue)] { Array(zip(keys, values)) }

    public func set(_ key: PickleValue, _ value: PickleValue) {
        if case .string(let s) = key, let i = stringIndex[s] {
            values[i] = value
            return
        }
        if case .string(let s) = key { stringIndex[s] = keys.count }
        keys.append(key)
        values.append(value)
    }

    public subscript(key: String) -> PickleValue? {
        guard let i = stringIndex[key] else { return nil }
        return values[i]
    }

    /// The (string key, value) pairs, in order; non-string keys are skipped.
    public var stringItems: [(String, PickleValue)] {
        zip(keys, values).compactMap { k, v in k.string.map { ($0, v) } }
    }
}

/// An object the pickle would have built by calling `callable`, recorded instead of built.
public final class PickleObject {
    public let callable: String
    public let args: [PickleValue]
    public var state: PickleValue?
    public var listItems: [PickleValue] = []
    public var dictItems: [(PickleValue, PickleValue)] = []

    init(callable: String, args: [PickleValue]) {
        self.callable = callable
        self.args = args
    }
}

/// A tensor's element type, from its storage class (`torch.FloatStorage`, ...).
public enum TorchDType: String, CustomStringConvertible {
    case float32, float16, bfloat16, float64, int64, int32, int16, int8, uint8, bool

    public var description: String { rawValue }

    public var byteSize: Int {
        switch self {
        case .float64, .int64: return 8
        case .float32, .int32: return 4
        case .float16, .bfloat16, .int16: return 2
        case .int8, .uint8, .bool: return 1
        }
    }

    init?(storageClass: String) {
        switch storageClass {
        case "FloatStorage": self = .float32
        case "HalfStorage": self = .float16
        case "BFloat16Storage": self = .bfloat16
        case "DoubleStorage": self = .float64
        case "LongStorage": self = .int64
        case "IntStorage": self = .int32
        case "ShortStorage": self = .int16
        case "CharStorage": self = .int8
        case "ByteStorage": self = .uint8
        case "BoolStorage": self = .bool
        default: return nil
        }
    }
}

/// A storage named by a persistent id: the bytes are the archive's `data/<key>` entry.
public struct TorchStorageRef {
    public let key: String
    public let dtype: TorchDType
    public let numel: Int
}

/// A tensor view into a storage (`torch._utils._rebuild_tensor_v2`).
public struct TorchTensorRef {
    public let storage: TorchStorageRef
    public let offset: Int  // in elements
    public let shape: [Int]
    public let stride: [Int]

    public var dtype: TorchDType { storage.dtype }
    public var count: Int { shape.reduce(1, *) }

    public var isContiguous: Bool {
        var expected = 1
        for (dim, st) in zip(shape, stride).reversed() {
            if dim != 1 && st != expected { return false }
            expected *= dim
        }
        return true
    }
}

public enum PickleError: Error, CustomStringConvertible {
    case truncated
    case unknownOpcode(UInt8, Int)
    case malformed(String)
    case refused(String)

    public var description: String {
        switch self {
        case .truncated: return "pickle is truncated"
        case .unknownOpcode(let op, let at): return String(format: "unsupported pickle opcode 0x%02x at %d", op, at)
        case .malformed(let s): return "malformed pickle: \(s)"
        case .refused(let s): return "refused: \(s)"
        }
    }
}

/// A pickle reader that never executes anything (protocols 0-5, the opcodes `torch.save` and Lightning emit).
/// Persistent ids become `TorchStorageRef`s, `_rebuild_tensor_v2` and `_rebuild_parameter` become `TorchTensorRef`s,
/// and every other call is recorded as an inert `PickleObject`.
public struct PickleReader {
    private let bytes: [UInt8]
    private var pos = 0
    private var stack: [PickleValue] = []
    private var marks: [Int] = []
    private var memo: [Int: PickleValue] = [:]

    public init(_ data: Data) {
        bytes = [UInt8](data)
    }

    public static func read(_ data: Data) throws -> PickleValue {
        var r = PickleReader(data)
        return try r.run()
    }

    // MARK: - Byte reads

    private mutating func take(_ n: Int) throws -> ArraySlice<UInt8> {
        guard n >= 0, pos + n <= bytes.count else { throw PickleError.truncated }
        defer { pos += n }
        return bytes[pos ..< pos + n]
    }

    private mutating func u8() throws -> Int { Int(try take(1).first!) }

    private mutating func le(_ n: Int) throws -> UInt64 {
        var v: UInt64 = 0
        for (i, b) in try take(n).enumerated() { v |= UInt64(b) << (8 * UInt64(i)) }
        return v
    }

    private mutating func line() throws -> String {
        guard let nl = bytes[pos...].firstIndex(of: 0x0A) else { throw PickleError.truncated }
        defer { pos = nl + 1 }
        return String(decoding: bytes[pos ..< nl], as: UTF8.self)
    }

    private mutating func pop() throws -> PickleValue {
        guard let v = stack.popLast() else { throw PickleError.malformed("stack underflow at \(pos)") }
        return v
    }

    private mutating func popMark() throws -> [PickleValue] {
        guard let m = marks.popLast(), m <= stack.count else { throw PickleError.malformed("no mark at \(pos)") }
        defer { stack.removeSubrange(m...) }
        return Array(stack[m...])
    }

    private func utf8(_ s: ArraySlice<UInt8>) -> String { String(decoding: s, as: UTF8.self) }

    // MARK: - The machine

    public mutating func run() throws -> PickleValue {
        while true {
            let at = pos
            let op = try u8()
            switch op {
            case 0x80: _ = try u8()  // PROTO
            case 0x95: _ = try le(8)  // FRAME
            case 0x2E: return try pop()  // STOP
            case 0x28: marks.append(stack.count)  // MARK
            case 0x30: _ = try pop()  // POP
            case 0x31: _ = try popMark()  // POP_MARK
            case 0x32: stack.append(stack.last ?? .none)  // DUP

            // constants and numbers
            case 0x4E: stack.append(.none)
            case 0x88: stack.append(.bool(true))
            case 0x89: stack.append(.bool(false))
            case 0x4A: stack.append(.int(Int(Int32(truncatingIfNeeded: try le(4)))))  // BININT
            case 0x4B: stack.append(.int(try u8()))  // BININT1
            case 0x4D: stack.append(.int(Int(try le(2))))  // BININT2
            case 0x8A, 0x8B:  // LONG1, LONG4
                let n = op == 0x8A ? try u8() : Int(try le(4))
                let b = try take(n)
                if n == 0 {
                    stack.append(.int(0))
                } else if n <= 8 {
                    var v: UInt64 = 0
                    for (i, x) in b.enumerated() { v |= UInt64(x) << (8 * UInt64(i)) }
                    if b.last! & 0x80 != 0 && n < 8 { v |= ~UInt64(0) << (8 * UInt64(n)) }
                    stack.append(.int(Int(Int64(bitPattern: v))))
                } else {
                    stack.append(.bigInt(Data(b)))
                }
            case 0x47:  // BINFLOAT (big-endian)
                var v: UInt64 = 0
                for x in try take(8) { v = v << 8 | UInt64(x) }
                stack.append(.float(Double(bitPattern: v)))
            case 0x49:  // INT (text)
                let s = try line()
                if s == "01" { stack.append(.bool(true)) } else if s == "00" { stack.append(.bool(false)) } else {
                    guard let i = Int(s) else { throw PickleError.malformed("INT \(s)") }
                    stack.append(.int(i))
                }
            case 0x46:  // FLOAT (text)
                guard let f = Double(try line()) else { throw PickleError.malformed("FLOAT") }
                stack.append(.float(f))

            // strings and bytes
            case 0x58: stack.append(.string(utf8(try take(Int(try le(4))))))  // BINUNICODE
            case 0x8C: stack.append(.string(utf8(try take(try u8()))))  // SHORT_BINUNICODE
            case 0x8D: stack.append(.string(utf8(try take(Int(try le(8))))))  // BINUNICODE8
            case 0x54: stack.append(.string(utf8(try take(Int(try le(4))))))  // BINSTRING (py2 str)
            case 0x55: stack.append(.string(utf8(try take(try u8()))))  // SHORT_BINSTRING
            case 0x42: stack.append(.bytes(Data(try take(Int(try le(4))))))  // BINBYTES
            case 0x43: stack.append(.bytes(Data(try take(try u8()))))  // SHORT_BINBYTES
            case 0x8E: stack.append(.bytes(Data(try take(Int(try le(8))))))  // BINBYTES8
            case 0x96: stack.append(.bytes(Data(try take(Int(try le(8))))))  // BYTEARRAY8

            // containers
            case 0x5D: stack.append(.list(PickleList()))  // EMPTY_LIST
            case 0x7D: stack.append(.dict(PickleDict()))  // EMPTY_DICT
            case 0x29: stack.append(.tuple([]))  // EMPTY_TUPLE
            case 0x8F: stack.append(.set([]))  // EMPTY_SET
            case 0x6C:  // LIST
                let l = PickleList(); l.items = try popMark(); stack.append(.list(l))
            case 0x74: stack.append(.tuple(try popMark()))  // TUPLE
            case 0x85: stack.append(.tuple([try pop()]))  // TUPLE1
            case 0x86: let b = try pop(); let a = try pop(); stack.append(.tuple([a, b]))  // TUPLE2
            case 0x87: let c = try pop(); let b = try pop(); let a = try pop(); stack.append(.tuple([a, b, c]))
            case 0x64:  // DICT
                let items = try popMark()
                let d = PickleDict()
                var i = 0
                while i + 1 < items.count { d.set(items[i], items[i + 1]); i += 2 }
                stack.append(.dict(d))
            case 0x91: stack.append(.set(try popMark()))  // FROZENSET
            case 0x61:  // APPEND
                let v = try pop()
                try append(to: stack.count - 1, [v])
            case 0x65:  // APPENDS
                let vs = try popMark()
                try append(to: stack.count - 1, vs)
            case 0x73:  // SETITEM
                let v = try pop(); let k = try pop()
                try setItems(at: stack.count - 1, [k, v])
            case 0x75:  // SETITEMS
                let kvs = try popMark()
                try setItems(at: stack.count - 1, kvs)
            case 0x90:  // ADDITEMS
                let vs = try popMark()
                guard case .set(let s) = try pop() else { throw PickleError.malformed("ADDITEMS on a non-set") }
                stack.append(.set(s + vs))

            // memo
            case 0x71: memo[try u8()] = stack.last  // BINPUT
            case 0x72: memo[Int(try le(4))] = stack.last  // LONG_BINPUT
            case 0x94: memo[memo.count] = stack.last  // MEMOIZE
            case 0x70: guard let i = Int(try line()) else { throw PickleError.malformed("PUT") }; memo[i] = stack.last
            case 0x68, 0x6A, 0x67:  // BINGET, LONG_BINGET, GET
                let i = op == 0x68 ? try u8() : op == 0x6A ? Int(try le(4)) : (Int(try line()) ?? -1)
                guard let v = memo[i] else { throw PickleError.malformed("memo \(i) missing") }
                stack.append(v)

            // names and calls (recorded, never run)
            case 0x63:  // GLOBAL
                let module = try line(); let name = try line()
                stack.append(.global(module: module, name: name))
            case 0x93:  // STACK_GLOBAL
                let name = try pop(); let module = try pop()
                guard let m = module.string, let n = name.string else { throw PickleError.malformed("STACK_GLOBAL") }
                stack.append(.global(module: m, name: n))
            case 0x52:  // REDUCE
                let args = try pop(); let callable = try pop()
                guard case .tuple(let a) = args else { throw PickleError.malformed("REDUCE args") }
                stack.append(try call(callable, a))
            case 0x81:  // NEWOBJ
                let args = try pop(); let cls = try pop()
                guard case .tuple(let a) = args else { throw PickleError.malformed("NEWOBJ args") }
                stack.append(try call(cls, a))
            case 0x92:  // NEWOBJ_EX
                _ = try pop(); let args = try pop(); let cls = try pop()
                guard case .tuple(let a) = args else { throw PickleError.malformed("NEWOBJ_EX args") }
                stack.append(try call(cls, a))
            case 0x62:  // BUILD
                let state = try pop()
                guard let target = stack.last else { throw PickleError.malformed("BUILD on empty stack") }
                switch target {
                case .object(let o): o.state = state
                case .dict(let d):
                    // `dict.__setstate__` doesn't exist; a dict subclass's state is its __dict__: keep it alongside.
                    if case .dict(let s) = state { for (k, v) in s.items { d.set(k, v) } }
                default: break  // e.g. a tensor's BUILD of its python attributes (an empty OrderedDict)
                }
            case 0x51:  // BINPERSID
                stack.append(try persistent(try pop()))
            case 0x50:  // PERSID (text)
                stack.append(try persistent(.string(try line())))
            case 0x69, 0x6F:  // INST, OBJ (protocol 0/1 class instantiation)
                throw PickleError.refused("old-style INST/OBJ at \(at)")
            default:
                throw PickleError.unknownOpcode(UInt8(op), at)
            }
        }
    }

    private mutating func append(to index: Int, _ values: [PickleValue]) throws {
        guard index >= 0 else { throw PickleError.malformed("APPEND on empty stack") }
        switch stack[index] {
        case .list(let l): l.items.append(contentsOf: values)
        case .object(let o): o.listItems.append(contentsOf: values)
        default: throw PickleError.malformed("APPEND on \(stack[index])")
        }
    }

    private mutating func setItems(at index: Int, _ kvs: [PickleValue]) throws {
        guard index >= 0 else { throw PickleError.malformed("SETITEM on empty stack") }
        var i = 0
        switch stack[index] {
        case .dict(let d):
            while i + 1 < kvs.count { d.set(kvs[i], kvs[i + 1]); i += 2 }
        case .object(let o):
            while i + 1 < kvs.count { o.dictItems.append((kvs[i], kvs[i + 1])); i += 2 }
        default: throw PickleError.malformed("SETITEM on \(stack[index])")
        }
    }

    /// `persistent_load` for torch's zip format: `('storage', <torch.XStorage>, key, location, numel)`.
    private func persistent(_ pid: PickleValue) throws -> PickleValue {
        guard case .tuple(let t) = pid, t.count >= 5, t[0].string == "storage" else {
            throw PickleError.refused("persistent id \(pid)")
        }
        var cls = ""
        if case .global(_, let n) = t[1] { cls = n }
        // torch >= 2: `torch.storage.UntypedStorage` would carry no dtype; typed classes are what `torch.save` writes.
        guard let dtype = TorchDType(storageClass: cls) else { throw PickleError.refused("storage type \(cls)") }
        guard let key = t[2].string ?? t[2].int.map(String.init), let numel = t[4].int else {
            throw PickleError.malformed("storage id \(pid)")
        }
        return .storage(TorchStorageRef(key: key, dtype: dtype, numel: numel))
    }

    /// The callables read as data; every other one is recorded, not called.
    private func call(_ callable: PickleValue, _ args: [PickleValue]) throws -> PickleValue {
        guard case .global(let module, let name) = callable else {
            return .object(PickleObject(callable: "\(callable)", args: args))
        }
        switch (module, name) {
        case ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_tensor"):
            // (storage, storage_offset, size, stride, requires_grad, backward_hooks[, metadata])
            guard args.count >= 4, case .storage(let s) = args[0], let off = args[1].int,
                  case .tuple(let size) = args[2], case .tuple(let stride) = args[3]
            else { throw PickleError.malformed("_rebuild_tensor_v2 args") }
            let shape = try size.map { v -> Int in guard let i = v.int else { throw PickleError.malformed("size") }; return i }
            let st = try stride.map { v -> Int in guard let i = v.int else { throw PickleError.malformed("stride") }; return i }
            return .tensor(TorchTensorRef(storage: s, offset: off, shape: shape, stride: st))
        case ("torch._tensor", "_rebuild_from_type_v2"):
            // (func, new_type, func_args, state): a tensor subclass (e.g. a Parameter) built by `func(*func_args)`.
            // Read as the inner rebuild; the subclass and its python state are dropped.
            guard args.count >= 3, case .tuple(let inner) = args[2] else {
                throw PickleError.malformed("_rebuild_from_type_v2 args")
            }
            return try call(args[0], inner)
        case ("torch._utils", "_rebuild_parameter"), ("torch._utils", "_rebuild_parameter_with_state"):
            guard let data = args.first else { throw PickleError.malformed("_rebuild_parameter") }
            return data
        case ("collections", "OrderedDict"), ("builtins", "dict"), ("__builtin__", "dict"):
            let d = PickleDict()
            if case .list(let l) = args.first {
                for item in l.items { if case .tuple(let kv) = item, kv.count == 2 { d.set(kv[0], kv[1]) } }
            }
            return .dict(d)
        case ("builtins", "set"), ("__builtin__", "set"), ("builtins", "frozenset"):
            if case .list(let l) = args.first { return .set(l.items) }
            return .set([])
        case ("builtins", "list"):
            let l = PickleList()
            if case .list(let src) = args.first { l.items = src.items }
            return .list(l)
        default:
            return .object(PickleObject(callable: "\(module).\(name)", args: args))
        }
    }
}
