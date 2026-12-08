import Foundation

/// One tensor as a safetensors header describes it.
public struct SafetensorsTensor: Equatable, Sendable {
    public var name: String
    /// The header entry as written (`dtype`, `shape`, `data_offsets`, in source order).
    public var entry: [JSONMember]
    /// Byte range relative to the start of the data section.
    public var dataRange: Range<Int64>
}

/// The parsed header of a safetensors file.
public struct SafetensorsHeader: Equatable, Sendable {
    public var metadata: [JSONMember]?
    public var tensors: [SafetensorsTensor]
    /// Where the data section starts: 8 + header length.
    public var dataStart: Int64

    /// Headers larger than this are rejected (the format's own limit is 100 MB).
    public static let maximumHeaderLength: UInt64 = 100_000_000

    /// The header length announced by the first 8 bytes of a file.
    public static func headerLength(prefix: [UInt8]) throws -> Int64 {
        guard prefix.count >= 8 else {
            throw ModelStoreError.invalidSafetensors(file: "", reason: "shorter than 8 bytes")
        }
        var length: UInt64 = 0
        for index in (0 ..< 8).reversed() { length = length << 8 | UInt64(prefix[index]) }
        guard length <= maximumHeaderLength else {
            throw ModelStoreError.invalidSafetensors(file: "", reason: "header of \(length) bytes")
        }
        return Int64(length)
    }

    /// Parses a header from the first `8 + length` bytes of a file.
    public static func parse(prefix: [UInt8], file: String, fileSize: Int64? = nil) throws -> SafetensorsHeader {
        let length = try headerLength(prefix: prefix)
        guard Int64(prefix.count) >= 8 + length else {
            throw ModelStoreError.invalidSafetensors(file: file, reason: "truncated header")
        }
        guard case .object(let members) = try JSONValue.parse(prefix[8 ..< 8 + Int(length)]) else {
            throw ModelStoreError.invalidSafetensors(file: file, reason: "header is not an object")
        }
        var header = SafetensorsHeader(metadata: nil, tensors: [], dataStart: 8 + length)
        for member in members {
            if member.key == "__metadata__" {
                header.metadata = member.value.members ?? []
                continue
            }
            guard case .object(let entry) = member.value,
                let offsets = member.value["data_offsets"]?.arrayValue, offsets.count == 2,
                let begin = offsets[0].int64Value, let end = offsets[1].int64Value,
                begin >= 0, end >= begin
            else {
                throw ModelStoreError.invalidSafetensors(file: file, reason: "bad entry for \(member.key)")
            }
            if let fileSize, header.dataStart + end > fileSize {
                throw ModelStoreError.invalidSafetensors(
                    file: file, reason: "\(member.key) ends past the end of the file")
            }
            header.tensors.append(SafetensorsTensor(name: member.key, entry: entry, dataRange: begin ..< end))
        }
        return header
    }
}

/// Builds the header of a single-file slice exactly as the reference packing script does:
/// `{"__metadata__": <metadata of all shards merged>, <kept tensors in order>}` with the data
/// offsets recomputed back to back, encoded compactly, padded with spaces to a multiple of 8,
/// preceded by its length as a little-endian UInt64.
public enum SliceHeaderWriter {
    /// Returns the bytes before the data section and the new data range of each tensor.
    public static func build(metadata: [JSONMember], tensors: [SafetensorsTensor])
        -> (prefix: [UInt8], ranges: [Range<Int64>])
    {
        var offset: Int64 = 0
        var members = [JSONMember("__metadata__", .object(metadata))]
        var ranges: [Range<Int64>] = []
        for tensor in tensors {
            let size = tensor.dataRange.upperBound - tensor.dataRange.lowerBound
            let range = offset ..< offset + size
            var entry = tensor.entry
            let offsets = JSONValue.array([.integer(range.lowerBound), .integer(range.upperBound)])
            if let position = entry.firstIndex(where: { $0.key == "data_offsets" }) {
                entry[position].value = offsets
            } else {
                entry.append(JSONMember("data_offsets", offsets))
            }
            members.append(JSONMember(tensor.name, .object(entry)))
            ranges.append(range)
            offset += size
        }
        var encoded = JSONValue.object(members).pythonCompactEncoded()
        let padding = (8 - encoded.count % 8) % 8
        encoded.append(contentsOf: [UInt8](repeating: 0x20, count: padding))
        var length = UInt64(encoded.count)
        var prefix = [UInt8]()
        prefix.reserveCapacity(8 + encoded.count)
        for _ in 0 ..< 8 {
            prefix.append(UInt8(length & 0xFF))
            length >>= 8
        }
        prefix.append(contentsOf: encoded)
        return (prefix, ranges)
    }

    /// Merges metadata like Python's `dict.update`: later values win, first positions stay.
    public static func merge(_ metadata: inout [JSONMember], with other: [JSONMember]) {
        for member in other {
            if let position = metadata.firstIndex(where: { $0.key == member.key }) {
                metadata[position].value = member.value
            } else {
                metadata.append(member)
            }
        }
    }
}

extension SliceSource {
    /// Reads the header of a safetensors file and nothing else: a first read of `probeBytes`
    /// (at least the 8-byte length), then the rest of the header if it is longer.
    public func readSafetensorsHeader(
        repo: String, commit: String, path: String, size: Int64, probeBytes: Int64 = 8
    ) async throws -> SafetensorsHeader {
        guard size >= 8 else { throw ModelStoreError.invalidSafetensors(file: path, reason: "too small") }
        var prefix = try await read(repo: repo, commit: commit, path: path, range: 0 ..< min(size, max(8, probeBytes)))
        let length: Int64
        do {
            length = try SafetensorsHeader.headerLength(prefix: prefix)
        } catch {
            throw ModelStoreError.invalidSafetensors(file: path, reason: "\(error)")
        }
        guard 8 + length <= size else {
            throw ModelStoreError.invalidSafetensors(file: path, reason: "header longer than the file")
        }
        if Int64(prefix.count) < 8 + length {
            prefix += try await read(repo: repo, commit: commit, path: path, range: Int64(prefix.count) ..< 8 + length)
        }
        return try SafetensorsHeader.parse(prefix: prefix, file: path, fileSize: size)
    }
}
