import Foundation

/// A shard of the source checkpoint.
public struct ShardInfo: Codable, Equatable, Sendable {
    public var path: String
    public var size: Int64
    /// Where the data section of the shard starts.
    public var dataStart: Int64
}

/// A tensor the slice keeps.
public struct PlannedTensor: Equatable, Sendable {
    public var name: String
    public var category: TensorCategory
    public var layer: Int?
    public var shard: String
    /// Absolute byte range in the shard file.
    public var sourceRange: Range<Int64>
    /// Absolute byte range in the slice's `model.safetensors`.
    public var destinationRange: Range<Int64>

    public var size: Int64 { sourceRange.upperBound - sourceRange.lowerBound }
}

/// One HTTP range request: a span of a shard, and where its pieces go in the slice file.
public struct DownloadChunk: Codable, Equatable, Sendable {
    public struct Segment: Codable, Equatable, Sendable {
        public var offsetInChunk: Int64
        public var length: Int64
        public var destinationOffset: Int64
    }

    public var index: Int
    public var shard: String
    /// Absolute byte range in the shard file.
    public var sourceRange: Range<Int64>
    public var segments: [Segment]

    public var length: Int64 { sourceRange.upperBound - sourceRange.lowerBound }
}

/// Tensor count and bytes of one category.
public struct CategoryTotal: Codable, Equatable, Sendable {
    public var tensors: Int = 0
    public var bytes: Int64 = 0
}

/// Everything known about a slice before any weight is downloaded.
public struct SlicePlan: Sendable {
    public var request: SliceRequest
    /// The commit every byte is read from.
    public var commit: String
    public var shards: [ShardInfo]
    public var tensors: [PlannedTensor]
    /// The side files to copy, with their sizes.
    public var sideFiles: [RemoteFile]
    /// The bytes of `model.safetensors` before its data section.
    public var headerPrefix: [UInt8]
    public var chunks: [DownloadChunk]
    /// Count and bytes per category, over the whole checkpoint and over the kept tensors.
    public var checkpointTotals: [TensorCategory: CategoryTotal]
    public var keptTotals: [TensorCategory: CategoryTotal]

    /// The size of the slice's `model.safetensors`.
    public var weightsFileSize: Int64 { Int64(headerPrefix.count) + tensorBytes }
    /// The bytes of the kept tensors.
    public var tensorBytes: Int64 { tensors.reduce(0) { $0 + $1.size } }
    /// The bytes still to download: every range request plus every side file. (The shard
    /// headers, read while planning, are not counted.)
    public var downloadBytes: Int64 {
        chunks.reduce(0) { $0 + $1.length } + sideFiles.reduce(0) { $0 + $1.size }
    }
    /// The disk space the finished slice takes.
    public var installedBytes: Int64 { weightsFileSize + sideFiles.reduce(0) { $0 + $1.size } }

    /// Identifies the plan, so that a resumed download only reuses bytes of the same plan.
    public var fingerprint: String {
        var hash = FNV1a()
        hash.add(commit)
        hash.add(headerPrefix)
        for chunk in chunks {
            hash.add("\(chunk.shard):\(chunk.sourceRange.lowerBound)-\(chunk.sourceRange.upperBound)")
            for segment in chunk.segments {
                hash.add("\(segment.offsetInChunk),\(segment.length),\(segment.destinationOffset)")
            }
        }
        for file in sideFiles { hash.add("\(file.path):\(file.size)") }
        return String(hash.value, radix: 16)
    }
}

struct FNV1a {
    var value: UInt64 = 0xcbf2_9ce4_8422_2325

    mutating func add(_ bytes: some Sequence<UInt8>) {
        for byte in bytes {
            value ^= UInt64(byte)
            value = value &* 0x100_0000_01b3
        }
        value ^= 0xFF
        value = value &* 0x100_0000_01b3
    }

    mutating func add(_ string: String) { add(string.utf8) }
}

/// Reads the shard headers and decides what a slice downloads.
public struct SlicePlanner: Sendable {
    public struct Options: Sendable {
        /// Kept tensors whose bytes are at most this far apart in a shard are fetched by one
        /// request, the gap included. 0 downloads only bytes the slice keeps.
        public var maximumGapBytes: Int64 = 0
        /// No range request is longer than this.
        public var maximumRequestBytes: Int64 = 16 << 20
        /// The first read of each shard; a longer header costs a second read.
        public var headerProbeBytes: Int64 = 96 << 10
        /// When set, the slice keeps only the tensors of these categories that the request would
        /// keep. `[.vision]` fetches the vision encoder alone, to add it to a slice installed
        /// without it.
        public var onlyCategories: Set<TensorCategory>? = nil

        public init() {}
    }

    public var source: SliceSource
    public var options: Options

    public init(source: SliceSource, options: Options = Options()) {
        self.source = source
        self.options = options
    }

    public static let indexFileName = "model.safetensors.index.json"

    public func plan(_ request: SliceRequest) async throws -> SlicePlan {
        try request.validate()
        guard options.maximumRequestBytes > 0, options.maximumGapBytes >= 0 else {
            throw ModelStoreError.invalidRequest("bad planner options")
        }
        let commit = try await source.resolveRevision(repo: request.repo, revision: request.revision)
        let files = try await source.listFiles(repo: request.repo, commit: commit)
        let sizes = Dictionary(files.map { ($0.path, $0.size) }, uniquingKeysWith: { first, _ in first })

        // Side files.
        var sideFiles: [RemoteFile] = []
        for name in request.sideFiles.required {
            guard let size = sizes[name] else { throw ModelStoreError.missingFile(name) }
            sideFiles.append(RemoteFile(path: name, size: size))
        }
        for name in request.sideFiles.optional where !request.sideFiles.required.contains(name) {
            if let size = sizes[name] { sideFiles.append(RemoteFile(path: name, size: size)) }
        }

        // The configuration: the layer count and whether the embeddings are tied.
        guard sizes["config.json"] != nil else { throw ModelStoreError.missingFile("config.json") }
        let configData = try await source.readWhole(repo: request.repo, commit: commit, path: "config.json")
        let config = try ModelConfigSummary(configData)
        if let layers = config.hiddenLayers, layers != request.totalLayers {
            throw ModelStoreError.invalidRequest(
                "the model has \(layers) layers, the request says \(request.totalLayers)")
        }

        // Shards, in the order the reference script reads them (file names sorted).
        let shardNames = try await shardNames(request: request, commit: commit, sizes: sizes)
        guard !shardNames.isEmpty else { throw ModelStoreError.missingFile("*.safetensors") }

        var headers: [(shard: ShardInfo, header: SafetensorsHeader)] = []
        for name in shardNames {
            let size = sizes[name]!
            let header = try await readHeader(repo: request.repo, commit: commit, path: name, size: size)
            headers.append((ShardInfo(path: name, size: size, dataStart: header.dataStart), header))
        }
        // Without an output head in the checkpoint, the head reuses the input embedding.
        let hasOutputHead = headers.contains { item in
            item.header.tensors.contains { TensorSelector.classify($0.name).category == .outputHead }
        }
        let selector = TensorSelector(
            layers: request.layers, totalLayers: request.totalLayers, policy: request.policy,
            tiedEmbeddings: config.tiedEmbeddings || !hasOutputHead, includeVision: request.includeVision)
        var metadata: [JSONMember] = []
        var kept: [(shard: ShardInfo, tensor: SafetensorsTensor)] = []
        var seen = Set<String>()
        var checkpointTotals: [TensorCategory: CategoryTotal] = [:]
        for (shard, header) in headers {
            SliceHeaderWriter.merge(&metadata, with: header.metadata ?? [])
            for tensor in header.tensors {
                guard seen.insert(tensor.name).inserted else {
                    throw ModelStoreError.duplicateTensor(tensor.name)
                }
                let category = TensorSelector.classify(tensor.name).category
                checkpointTotals[category, default: CategoryTotal()].tensors += 1
                checkpointTotals[category, default: CategoryTotal()].bytes +=
                    tensor.dataRange.upperBound - tensor.dataRange.lowerBound
                if selector.keeps(tensor.name), options.onlyCategories?.contains(category) ?? true {
                    kept.append((shard, tensor))
                }
            }
        }
        let shards = headers.map(\.shard)

        let (prefix, ranges) = SliceHeaderWriter.build(metadata: metadata, tensors: kept.map(\.tensor))
        let dataStart = Int64(prefix.count)
        var keptTotals: [TensorCategory: CategoryTotal] = [:]
        let tensors = zip(kept, ranges).map { item, range -> PlannedTensor in
            let classification = TensorSelector.classify(item.tensor.name)
            let start = item.shard.dataStart + item.tensor.dataRange.lowerBound
            let size = item.tensor.dataRange.upperBound - item.tensor.dataRange.lowerBound
            keptTotals[classification.category, default: CategoryTotal()].tensors += 1
            keptTotals[classification.category, default: CategoryTotal()].bytes += size
            return PlannedTensor(
                name: item.tensor.name, category: classification.category, layer: classification.layer,
                shard: item.shard.path, sourceRange: start ..< start + size,
                destinationRange: dataStart + range.lowerBound ..< dataStart + range.upperBound)
        }

        return SlicePlan(
            request: request, commit: commit, shards: shards, tensors: tensors, sideFiles: sideFiles,
            headerPrefix: prefix,
            chunks: Self.chunks(
                for: tensors, shardOrder: shardNames, maximumGap: options.maximumGapBytes,
                maximumRequest: options.maximumRequestBytes),
            checkpointTotals: checkpointTotals, keptTotals: keptTotals)
    }

    private func shardNames(request: SliceRequest, commit: String, sizes: [String: Int64]) async throws -> [String] {
        var names: [String]
        if sizes[Self.indexFileName] != nil {
            let data = try await source.readWhole(repo: request.repo, commit: commit, path: Self.indexFileName)
            guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                let map = object["weight_map"] as? [String: String]
            else { throw ModelStoreError.invalidJSON(Self.indexFileName) }
            names = Array(Set(map.values))
        } else {
            names = sizes.keys.filter { $0.hasSuffix(".safetensors") && !$0.contains("/") }
        }
        for name in names where sizes[name] == nil { throw ModelStoreError.missingFile(name) }
        // Python sorts strings by code point, which is the order of their UTF-8 bytes.
        return names.sorted { $0.utf8.lexicographicallyPrecedes($1.utf8) }
    }

    private func readHeader(repo: String, commit: String, path: String, size: Int64) async throws -> SafetensorsHeader {
        try await source.readSafetensorsHeader(
            repo: repo, commit: commit, path: path, size: size, probeBytes: options.headerProbeBytes)
    }

    /// Groups the kept tensors into range requests: tensors that follow each other in a shard
    /// (with at most `maximumGap` bytes between them) share a request, then requests are cut to
    /// at most `maximumRequest` bytes. The destination order does not matter: each request
    /// carries where each of its pieces goes.
    public static func chunks(
        for tensors: [PlannedTensor], shardOrder: [String], maximumGap: Int64, maximumRequest: Int64
    ) -> [DownloadChunk] {
        var spans: [DownloadChunk] = []
        let byShard = Dictionary(grouping: tensors.filter { $0.size > 0 }, by: \.shard)
        for shard in shardOrder {
            let sorted = (byShard[shard] ?? []).sorted {
                ($0.sourceRange.lowerBound, $0.destinationRange.lowerBound)
                    < ($1.sourceRange.lowerBound, $1.destinationRange.lowerBound)
            }
            var current: DownloadChunk?
            for tensor in sorted {
                if var chunk = current,
                    tensor.sourceRange.lowerBound - chunk.sourceRange.upperBound <= maximumGap
                {
                    chunk.segments.append(
                        .init(
                            offsetInChunk: tensor.sourceRange.lowerBound - chunk.sourceRange.lowerBound,
                            length: tensor.size, destinationOffset: tensor.destinationRange.lowerBound))
                    chunk.sourceRange = chunk.sourceRange.lowerBound
                        ..< max(chunk.sourceRange.upperBound, tensor.sourceRange.upperBound)
                    current = chunk
                } else {
                    if let chunk = current { spans.append(chunk) }
                    current = DownloadChunk(
                        index: 0, shard: shard, sourceRange: tensor.sourceRange,
                        segments: [
                            .init(offsetInChunk: 0, length: tensor.size,
                                destinationOffset: tensor.destinationRange.lowerBound)
                        ])
                }
            }
            if let chunk = current { spans.append(chunk) }
        }

        var result: [DownloadChunk] = []
        for span in spans {
            var start = span.sourceRange.lowerBound
            while start < span.sourceRange.upperBound {
                let end = min(start + maximumRequest, span.sourceRange.upperBound)
                var segments: [DownloadChunk.Segment] = []
                for segment in span.segments {
                    let segmentStart = span.sourceRange.lowerBound + segment.offsetInChunk
                    let low = max(segmentStart, start)
                    let high = min(segmentStart + segment.length, end)
                    guard low < high else { continue }
                    segments.append(
                        .init(offsetInChunk: low - start, length: high - low,
                            destinationOffset: segment.destinationOffset + (low - segmentStart)))
                }
                if !segments.isEmpty {
                    // Trim gap bytes at the edges of a cut.
                    let first = segments.map(\.offsetInChunk).min()!
                    let last = segments.map { $0.offsetInChunk + $0.length }.max()!
                    for position in segments.indices { segments[position].offsetInChunk -= first }
                    result.append(
                        DownloadChunk(
                            index: result.count, shard: span.shard,
                            sourceRange: start + first ..< start + last, segments: segments))
                }
                start = end
            }
        }
        return result
    }
}

/// The few configuration values slicing depends on.
struct ModelConfigSummary {
    var hiddenLayers: Int?
    var tiedEmbeddings: Bool

    init(_ data: Data) throws {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ModelStoreError.invalidJSON("config.json")
        }
        let text = object["text_config"] as? [String: Any]
        hiddenLayers = (text?["num_hidden_layers"] ?? object["num_hidden_layers"]) as? Int
        // A text configuration's value wins over the top-level one.
        tiedEmbeddings = (text?["tie_word_embeddings"] ?? object["tie_word_embeddings"]) as? Bool ?? false
    }
}
