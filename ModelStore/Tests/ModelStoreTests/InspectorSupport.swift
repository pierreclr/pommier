import Foundation
import XCTest

@testable import ModelStore

/// Builds a safetensors file whose data is zeros: inspection tests only read headers.
func makeSafetensors(_ tensors: [(name: String, dtype: String, size: Int)]) -> (data: Data, headerEnd: Int) {
    var json = #"{"__metadata__":{"format":"mlx"}"#
    var offset = 0
    for tensor in tensors {
        json += #","\#(tensor.name)":{"dtype":"\#(tensor.dtype)","shape":[\#(tensor.size)],"data_offsets":[\#(offset),\#(offset + tensor.size)]}"#
        offset += tensor.size
    }
    json += "}"
    var data = Data()
    var length = UInt64(json.utf8.count)
    for _ in 0 ..< 8 {
        data.append(UInt8(length & 0xFF))
        length >>= 8
    }
    data.append(contentsOf: Array(json.utf8))
    let headerEnd = data.count
    data.append(Data(count: offset))
    return (data, headerEnd)
}

/// A fictitious checkpoint of the supported family: 4 layers, an n-gram table under layer 1.
struct FakeHybridModel {
    enum Layout { case text, multimodal }

    var layout: Layout = .text
    var quantization: [String: Any]? = ["group_size": 64, "bits": 4, "mode": "affine"]
    var modelType = "qwen4_moe"
    var dropLayer: Int? = nil
    var dropTable = false
    var textOverrides: [String: Any] = [:]

    // Sizes, chosen so every figure is easy to check.
    static let expertBytes = 1000, expertScales = 100, attentionBytes = 300
    static let pleExtra = 40, tableBytes = 5000, tableScales = 500
    static let embedBytes = 2000, headBytes = 1800, mixerBytes = 64
    static let visionBytes = 7000, mtpBytes = 900

    static var layerBytes: [UInt64] {
        (0 ..< 4).map { UInt64(expertBytes + 2 * expertScales + attentionBytes + ($0 == 1 ? pleExtra : 0)) }
    }
    static var tensorBytes: UInt64 {
        layerBytes.reduce(0, +) + UInt64(2 * tableBytes + 2 * tableScales + embedBytes + headBytes + mixerBytes)
    }

    var textConfig: [String: Any] {
        var text: [String: Any] = [
            "model_type": modelType + "_text", "hidden_size": 64, "num_hidden_layers": 4,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "vocab_size": 100,
            "rms_norm_eps": 1e-6, "rope_parameters": ["rope_theta": 10000, "mrope_section": [11, 11, 10]],
            "eos_token_id": 5, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4,
            "hc_count": 4, "hc_lowrank": 8, "indexer_n_heads": 2, "indexer_kv_heads": 1,
            "indexer_head_dim": 8, "indexer_budget": 64, "indexer_compress_ratio": 4, "ngram_size": 3,
            "heads_per_ngram": 2, "ngram_vocab_size_base": 1000, "ple_embed_dim": 64,
            "ple_layer_ids": [2],
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "tie_word_embeddings": false,
        ]
        for (key, value) in textOverrides { text[key] = value }
        return text
    }

    var config: Data {
        var object: [String: Any] = ["model_type": modelType, "text_config": textConfig]
        if layout == .multimodal { object["vision_config"] = ["depth": 2] }
        if let quantization { object["quantization"] = quantization }
        return try! JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    }

    /// Two shards, and where each shard's header ends (no read may go past it).
    var shards: [(name: String, data: Data, headerEnd: Int)] {
        let p = layout == .multimodal ? "language_model." : ""
        var first: [(String, String, Int)] = [("\(p)model.embed_tokens.weight", "U32", Self.embedBytes)]
        var second: [(String, String, Int)] = []
        for layer in 0 ..< 4 where layer != dropLayer {
            var tensors = [
                ("\(p)model.layers.\(layer).mlp.switch_mlp.gate_proj.weight", "U32", Self.expertBytes),
                ("\(p)model.layers.\(layer).mlp.switch_mlp.gate_proj.scales", "BF16", Self.expertScales),
                ("\(p)model.layers.\(layer).mlp.switch_mlp.gate_proj.biases", "BF16", Self.expertScales),
                ("\(p)model.layers.\(layer).self_attn.q_proj.weight", "U32", Self.attentionBytes),
            ]
            if layer == 1 {
                tensors.append(("\(p)model.layers.1.ple.key_proj.weight", "U32", Self.pleExtra))
                if !dropTable {
                    for i in 0 ..< 2 {
                        tensors.append(("\(p)model.layers.1.ple.ple_embedding.ngram_embedding.\(i).weight", "U32", Self.tableBytes))
                        tensors.append(("\(p)model.layers.1.ple.ple_embedding.ngram_embedding.\(i).scales", "BF16", Self.tableScales))
                    }
                }
            }
            if layer < 2 { first += tensors } else { second += tensors }
        }
        second.append(("\(p)model.hyper_connection_mixer.hc_norm.weight", "BF16", Self.mixerBytes))
        second.append(("\(p)lm_head.weight", "U32", Self.headBytes))
        if layout == .multimodal {
            second.append(("vision_tower.blocks.0.attn.weight", "BF16", Self.visionBytes))
            second.append(("mtp.layers.0.mlp.weight", "U32", Self.mtpBytes))
        }
        return [("model-00001-of-00002.safetensors", first), ("model-00002-of-00002.safetensors", second)].map {
            let built = makeSafetensors($0.1.map { (name: $0.0, dtype: $0.1, size: $0.2) })
            return ($0.0, built.data, built.headerEnd)
        }
    }

    var files: [String: Data] {
        var files = ["config.json": config, "tokenizer.json": Data(repeating: 1, count: 120), "README.md": Data("x".utf8)]
        for shard in shards { files[shard.name] = shard.data }
        return files
    }
}

// MARK: - Stub hub with several repositories (file lists, files, ranges)

struct StubRepository {
    var id: String
    var sha: String
    var files: [String: Data]
}

final class HubStub: @unchecked Sendable {
    static let shared = HubStub()
    private let lock = NSLock()
    private var _repos: [StubRepository] = []
    private var _log: [LoggedRequest] = []
    private var _offline = false
    private var _rateLimited = false

    func reset(_ repos: [StubRepository]) {
        lock.withLock {
            _repos = repos
            _log = []
            _offline = false
            _rateLimited = false
        }
    }

    func update(_ id: String, _ change: (inout StubRepository) -> Void) {
        lock.withLock {
            if let index = _repos.firstIndex(where: { $0.id == id }) { change(&_repos[index]) }
        }
    }

    var log: [LoggedRequest] { lock.withLock { _log } }
    func clearLog() { lock.withLock { _log = [] } }
    var offline: Bool {
        get { lock.withLock { _offline } }
        set { lock.withLock { _offline = newValue } }
    }
    var rateLimited: Bool {
        get { lock.withLock { _rateLimited } }
        set { lock.withLock { _rateLimited = newValue } }
    }

    enum Answer {
        case response(Int, [String: String], Data)
        case redirect(URL)
        case failure(URLError)
    }

    func answer(_ request: URLRequest) -> Answer {
        let url = request.url!
        return lock.withLock {
            _log.append(LoggedRequest(url: url.absoluteString, range: request.value(forHTTPHeaderField: "Range"),
                userAgent: request.value(forHTTPHeaderField: "User-Agent"), authorization: nil))
            if _offline { return .failure(URLError(.notConnectedToInternet)) }
            if _rateLimited { return .response(429, ["Retry-After": "30"], Data()) }
            let path = url.path
            let notFound = Answer.response(404, [:], Data())
            if url.host == "models.test" {
                for repo in _repos {
                    if path == "/api/models/\(repo.id)/tree/\(repo.sha)" {
                        let entries = repo.files.keys.sorted().map { ["type": "file", "path": $0, "size": repo.files[$0]!.count] as [String: Any] }
                        return .response(200, [:], try! JSONSerialization.data(withJSONObject: entries))
                    }
                    if path == "/api/models/\(repo.id)/revision/main" {
                        return .response(200, [:], Data(#"{"sha":"\#(repo.sha)"}"#.utf8))
                    }
                    let prefix = "/\(repo.id)/resolve/\(repo.sha)/"
                    if path.hasPrefix(prefix) {
                        return .redirect(URL(string: "https://cdn.models.test/\(repo.id)/\(repo.sha)/\(path.dropFirst(prefix.count))")!)
                    }
                }
                return notFound
            }
            if url.host == "cdn.models.test" {
                for repo in _repos {
                    let prefix = "/\(repo.id)/\(repo.sha)/"
                    guard path.hasPrefix(prefix), let data = repo.files[String(path.dropFirst(prefix.count))] else { continue }
                    if let header = request.value(forHTTPHeaderField: "Range") {
                        let bounds = header.dropFirst(6).split(separator: "-").map { Int($0)! }
                        let end = min(bounds[1], data.count - 1)
                        return .response(206, ["Content-Range": "bytes \(bounds[0])-\(end)/\(data.count)"], data.subdata(in: bounds[0] ..< end + 1))
                    }
                    return .response(200, ["Content-Length": "\(data.count)"], data)
                }
                return notFound
            }
            return notFound
        }
    }
}

final class HubStubProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool {
        ["models.test", "cdn.models.test"].contains(request.url?.host ?? "")
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        DispatchQueue.global().async { [self] in
            switch HubStub.shared.answer(request) {
            case .failure(let error):
                client?.urlProtocol(self, didFailWithError: error)
            case .redirect(let location):
                let response = HTTPURLResponse(url: request.url!, statusCode: 302, httpVersion: "HTTP/1.1", headerFields: ["Location": location.absoluteString])!
                client?.urlProtocol(self, wasRedirectedTo: URLRequest(url: location), redirectResponse: response)
            case .response(let status, let headers, let body):
                let response = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: body)
                client?.urlProtocolDidFinishLoading(self)
            }
        }
    }

    override func stopLoading() {}
}

func makeStubHub() -> HubSource {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [HubStubProtocol.self]
    return HubSource(endpoint: URL(string: "https://models.test")!, configuration: configuration)
}
