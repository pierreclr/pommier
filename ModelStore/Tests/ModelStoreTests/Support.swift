import Foundation
import XCTest

@testable import ModelStore

/// A tiny fictitious checkpoint: 4 layers in 2 shards, with an n-gram table under layer 1, an
/// input embedding, a final norm, an output head and an empty tensor. Header keys are sorted,
/// data is laid out in another order, and entries list `dtype`, `shape`, `data_offsets` in that
/// order, so that tests notice any reordering.
struct FakeModel {
    struct Tensor {
        var name: String
        var bytes: [UInt8]
    }

    struct Shard {
        var name: String
        var metadataJSON: String
        /// In header order.
        var tensors: [Tensor]
        /// Positions in `tensors`, in data order.
        var dataOrder: [Int]
    }

    static let repo = "example-org/tiny-model"
    static let commit = "0123456789abcdef0123456789abcdef01234567"

    var shards: [Shard]
    var config: Data
    var tokenizer: Data

    static func make() -> FakeModel {
        func tensor(_ name: String, _ count: Int) -> Tensor {
            var state = UInt32(truncatingIfNeeded: name.utf8.reduce(17) { $0 &* 31 &+ Int($1) })
            let bytes = (0 ..< count).map { _ -> UInt8 in
                state = state &* 1_664_525 &+ 1_013_904_223
                return UInt8(truncatingIfNeeded: state >> 24)
            }
            return Tensor(name: name, bytes: bytes)
        }
        let first = Shard(
            name: "model-00001-of-00002.safetensors",
            metadataJSON: #"{"format":"mlx","note":"caf\u00e9"}"#,
            tensors: [
                tensor("model.embed_tokens.weight", 1000),
                tensor("model.layers.0.mlp.weight", 333),
                tensor("model.layers.0.norm.weight", 64),
                tensor("model.layers.1.mlp.weight", 517),
                tensor("model.layers.1.ple.ple_embedding.ngram_embedding.0.weight", 2048),
                tensor("model.layers.1.ple.ple_embedding.ngram_embedding.1.weight", 1500),
            ],
            dataOrder: [3, 0, 4, 1, 5, 2])
        let second = Shard(
            name: "model-00002-of-00002.safetensors",
            metadataJSON: #"{"format":"mlx","extra":"x"}"#,
            tensors: [
                tensor("lm_head.weight", 900),
                tensor("model.layers.1.norm.weight", 64),
                tensor("model.layers.10.unused", 8),
                tensor("model.layers.2.empty", 0),
                tensor("model.layers.2.mlp.weight", 777),
                tensor("model.layers.2.norm.weight", 64),
                tensor("model.layers.3.mlp.weight", 401),
                tensor("model.norm.weight", 48),
            ],
            dataOrder: [4, 5, 1, 3, 6, 2, 7, 0])
        let config = Data(#"{"model_type":"tiny","text_config":{"num_hidden_layers":4,"tie_word_embeddings":false}}"#.utf8)
        return FakeModel(shards: [first, second], config: config, tokenizer: Data(#"{"tokens":["a","b"]}"#.utf8))
    }

    /// The safetensors bytes of a shard.
    func bytes(of shard: Shard) -> Data {
        var offsets = [Int: (Int, Int)]()
        var position = 0
        for index in shard.dataOrder {
            let count = shard.tensors[index].bytes.count
            offsets[index] = (position, position + count)
            position += count
        }
        var json = #"{"__metadata__":"# + shard.metadataJSON
        for (index, tensor) in shard.tensors.enumerated() {
            let (begin, end) = offsets[index]!
            json += #","\#(tensor.name)":{"dtype":"U8","shape":[\#(tensor.bytes.count)],"data_offsets":[\#(begin),\#(end)]}"#
        }
        json += "}"
        var data = Data()
        var length = UInt64(json.utf8.count)
        for _ in 0 ..< 8 {
            data.append(UInt8(length & 0xFF))
            length >>= 8
        }
        data.append(contentsOf: Array(json.utf8))
        for index in shard.dataOrder { data.append(contentsOf: shard.tensors[index].bytes) }
        return data
    }

    var files: [String: Data] {
        var files = ["config.json": config, "tokenizer.json": tokenizer, "README.md": Data("readme".utf8)]
        for shard in shards { files[shard.name] = bytes(of: shard) }
        return files
    }

    /// The slice the reference packing script would write, built independently of the library:
    /// kept tensors in shard order then header order, metadata merged, offsets back to back,
    /// compact JSON padded with spaces to a multiple of 8.
    func expectedSlice(keeping keep: (String) -> Bool) -> Data {
        var json = #"{"__metadata__":{"format":"mlx","note":"caf\u00e9","extra":"x"}"#
        var data = [UInt8]()
        for shard in shards {
            for tensor in shard.tensors where keep(tensor.name) {
                json += #","\#(tensor.name)":{"dtype":"U8","shape":[\#(tensor.bytes.count)],"data_offsets":[\#(data.count),\#(data.count + tensor.bytes.count)]}"#
                data += tensor.bytes
            }
        }
        json += "}"
        json += String(repeating: " ", count: (8 - json.utf8.count % 8) % 8)
        var output = Data()
        var length = UInt64(json.utf8.count)
        for _ in 0 ..< 8 {
            output.append(UInt8(length & 0xFF))
            length >>= 8
        }
        output.append(contentsOf: Array(json.utf8))
        output.append(contentsOf: data)
        return output
    }

    /// The reference rule: drop layer tensors outside the range, keep everything else.
    static func referenceKeeps(_ layers: Range<Int>) -> (String) -> Bool {
        { name in
            guard let match = name.firstMatch(of: #/^model\.layers\.(\d+)\./#) else { return true }
            return layers.contains(Int(match.1)!)
        }
    }
}

// MARK: - HTTP stub

struct LoggedRequest: Sendable {
    var url: String
    var range: String?
    var userAgent: String?
    var authorization: String?
}

/// A fake hub (`hub.test`) whose file URLs redirect to a fake CDN (`cdn.test`) that honours
/// `Range`. The redirect deliberately drops the `Range` header: the client must put it back.
final class StubServer: @unchecked Sendable {
    static let shared = StubServer()

    private let lock = NSLock()
    private var _files: [String: Data] = [:]
    private var _log: [LoggedRequest] = []
    private var _failShardRequestsAfter: Int?
    private var _shardRequests = 0
    private var _delay: TimeInterval = 0
    private var _ignoreRange = false

    func reset(files: [String: Data]) {
        lock.withLock {
            _files = files
            _log = []
            _failShardRequestsAfter = nil
            _shardRequests = 0
            _delay = 0
            _ignoreRange = false
        }
    }

    var log: [LoggedRequest] { lock.withLock { _log } }
    func clearLog() { lock.withLock { _log = [] } }
    var delay: TimeInterval {
        get { lock.withLock { _delay } }
        set { lock.withLock { _delay = newValue } }
    }
    var ignoreRange: Bool {
        get { lock.withLock { _ignoreRange } }
        set { lock.withLock { _ignoreRange = newValue } }
    }
    /// After this many range requests on shard files, the CDN answers 500.
    func failShardRequests(after count: Int?) {
        lock.withLock {
            _failShardRequestsAfter = count
            _shardRequests = 0
        }
    }

    enum Answer {
        case response(status: Int, headers: [String: String], body: Data)
        case redirect(URL)
    }

    func answer(_ request: URLRequest) -> Answer {
        let url = request.url!
        let path = url.path
        return lock.withLock {
            _log.append(
                LoggedRequest(
                    url: url.absoluteString, range: request.value(forHTTPHeaderField: "Range"),
                    userAgent: request.value(forHTTPHeaderField: "User-Agent"),
                    authorization: request.value(forHTTPHeaderField: "Authorization")))
            let notFound = Answer.response(status: 404, headers: [:], body: Data())
            if url.host == "hub.test" {
                let repo = FakeModel.repo
                if path == "/api/models/\(repo)/revision/main" || path == "/api/models/\(repo)/revision/\(FakeModel.commit)" {
                    return .response(status: 200, headers: [:], body: Data(#"{"id":"\#(repo)","sha":"\#(FakeModel.commit)"}"#.utf8))
                }
                if path == "/api/models/\(repo)/tree/\(FakeModel.commit)" {
                    let entries = _files.keys.sorted().map { name -> [String: Any] in
                        let size = _files[name]!.count
                        if name.hasSuffix(".safetensors") {
                            return ["type": "file", "path": name, "size": 134, "lfs": ["oid": "x", "size": size]]
                        }
                        return ["type": "file", "path": name, "size": size]
                    }
                    let body = try! JSONSerialization.data(withJSONObject: entries + [["type": "directory", "path": "sub", "size": 0]])
                    return .response(status: 200, headers: [:], body: body)
                }
                let prefix = "/\(repo)/resolve/\(FakeModel.commit)/"
                if path.hasPrefix(prefix) {
                    return .redirect(URL(string: "https://cdn.test/\(FakeModel.commit)/\(path.dropFirst(prefix.count))?signature=abc")!)
                }
                return notFound
            }
            if url.host == "cdn.test" {
                let name = String(path.dropFirst("/\(FakeModel.commit)/".count))
                guard let data = _files[name] else { return notFound }
                if let header = request.value(forHTTPHeaderField: "Range"), !_ignoreRange {
                    if name.hasSuffix(".safetensors") {
                        _shardRequests += 1
                        if let limit = _failShardRequestsAfter, _shardRequests > limit {
                            return .response(status: 500, headers: [:], body: Data())
                        }
                    }
                    let bounds = header.dropFirst("bytes=".count).split(separator: "-").map { Int($0)! }
                    let end = min(bounds[1], data.count - 1)
                    let body = data.subdata(in: bounds[0] ..< end + 1)
                    return .response(
                        status: 206,
                        headers: ["Content-Range": "bytes \(bounds[0])-\(end)/\(data.count)", "Content-Length": "\(body.count)"],
                        body: body)
                }
                return .response(status: 200, headers: ["Content-Length": "\(data.count)"], body: data)
            }
            return notFound
        }
    }
}

final class StubURLProtocol: URLProtocol, @unchecked Sendable {
    private let stopped = NSLock()
    private var isStopped = false

    override class func canInit(with request: URLRequest) -> Bool {
        ["hub.test", "cdn.test"].contains(request.url?.host ?? "")
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let delay = StubServer.shared.delay
        DispatchQueue.global().asyncAfter(deadline: .now() + delay) { [self] in
            guard !stopped.withLock({ isStopped }) else { return }
            let answer = StubServer.shared.answer(request)
            switch answer {
            case .redirect(let location):
                let response = HTTPURLResponse(
                    url: request.url!, statusCode: 302, httpVersion: "HTTP/1.1",
                    headerFields: ["Location": location.absoluteString])!
                // A plain new request: the Range header is not copied here.
                client?.urlProtocol(self, wasRedirectedTo: URLRequest(url: location), redirectResponse: response)
            case .response(let status, let headers, let body):
                let response = HTTPURLResponse(
                    url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
                // Deliver in pieces, as a network would.
                var offset = 0
                while offset < body.count {
                    let end = min(offset + 700, body.count)
                    client?.urlProtocol(self, didLoad: body.subdata(in: offset ..< end))
                    offset = end
                }
                client?.urlProtocolDidFinishLoading(self)
            }
        }
    }

    override func stopLoading() {
        stopped.withLock { isStopped = true }
    }
}

func makeStubSource(token: String? = nil) -> HubSource {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [StubURLProtocol.self]
    return HubSource(endpoint: URL(string: "https://hub.test")!, token: token, configuration: configuration)
}

func makeTemporaryDirectory() throws -> URL {
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("ModelStoreTests-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

final class Box<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var _value: T
    init(_ value: T) { _value = value }
    var value: T {
        get { lock.withLock { _value } }
        set { lock.withLock { _value = newValue } }
    }
}
