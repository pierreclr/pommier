import CryptoKit
import Foundation
import PommierMesh

public enum RuntimeError: Error, CustomStringConvertible {
    case invalidModel(String)
    case invalidArgument(String)
    case unsupported(String)
    case peer(String)

    public var description: String {
        switch self {
        case .invalidModel(let text): return "model: \(text)"
        case .invalidArgument(let text): return text
        case .unsupported(let text): return "unsupported: \(text)"
        case .peer(let text): return text
        }
    }
}

/// What every device must agree on about a model, read from its directory without loading any
/// weights: layer count, the shape of the state passed between stages, identity and stop tokens.
public struct ModelFiles: Sendable {
    public var directory: URL
    public var modelType: String
    public var layerCount: Int
    /// Values per token in the state passed between stages (hyper-connection streams × hidden size).
    public var stateWidth: Int
    /// Number type of the state, from the configuration's `dtype`. The first stage checks it
    /// against what the engine really produces.
    public var stateDType: StateDType
    /// Identity announced in the pipeline handshake. Derived from the files, not from the folder
    /// name, so the same model copied to another device (e.g. an iPad's `Documents/model`)
    /// matches.
    public var repo: String
    public var revision: String
    /// End-of-generation tokens (`generation_config.json`, else `config.json`).
    public var stopTokenIDs: [Int32]

    public init(directory: URL) throws {
        self.directory = directory
        let configURL = directory.appendingPathComponent("config.json")
        guard let configData = try? Data(contentsOf: configURL) else {
            throw RuntimeError.invalidModel("cannot read \(configURL.path)")
        }
        guard let root = try JSONSerialization.jsonObject(with: configData) as? [String: Any] else {
            throw RuntimeError.invalidModel("config.json is not a JSON object")
        }
        let text = (root["text_config"] as? [String: Any]) ?? root
        func int(_ key: String) -> Int? { (text[key] as? NSNumber)?.intValue ?? (root[key] as? NSNumber)?.intValue }
        guard let layers = int("num_hidden_layers"), let hidden = int("hidden_size") else {
            throw RuntimeError.invalidModel("config.json lacks num_hidden_layers or hidden_size")
        }
        modelType = (root["model_type"] as? String) ?? (text["model_type"] as? String) ?? "unknown"
        layerCount = layers
        stateWidth = (int("hc_count") ?? 1) * hidden
        let dtypeName = (text["dtype"] as? String) ?? (text["torch_dtype"] as? String)
            ?? (root["dtype"] as? String) ?? (root["torch_dtype"] as? String) ?? "bfloat16"
        switch dtypeName {
        case "float16": stateDType = .float16
        case "float32": stateDType = .float32
        default: stateDType = .bfloat16
        }

        var hasher = SHA256()
        hasher.update(data: configData)
        // Only config.json: a device holding one slice has a repacked weights file and no shard
        // index, and must still announce the same identity as a device holding the full model.
        repo = modelType
        revision = hasher.finalize().prefix(8).map { String(format: "%02x", $0) }.joined()

        var stops: [Int32] = []
        if let generation = try? Data(contentsOf: directory.appendingPathComponent("generation_config.json")),
            let object = try? JSONSerialization.jsonObject(with: generation) as? [String: Any]
        {
            stops = Self.tokenIDs(object["eos_token_id"])
        }
        if stops.isEmpty { stops = Self.tokenIDs(root["eos_token_id"] ?? text["eos_token_id"]) }
        stopTokenIDs = stops
    }

    static func tokenIDs(_ value: Any?) -> [Int32] {
        if let number = value as? NSNumber { return [number.int32Value] }
        if let list = value as? [NSNumber] { return list.map(\.int32Value) }
        return []
    }

    /// The slice description a stage announces for `layers`.
    public func slice(layers: Range<Int>, stateDType: StateDType? = nil) -> StageSlice {
        StageSlice(
            modelRepo: repo, modelRevision: revision, layers: layers, stateWidth: stateWidth,
            stateDType: stateDType ?? self.stateDType)
    }

    /// Checks that `layers` is a non-empty part of the model.
    public func validate(layers: Range<Int>) throws {
        guard layers.lowerBound >= 0, layers.upperBound <= layerCount, !layers.isEmpty else {
            throw RuntimeError.invalidArgument("layers \(layers) are outside the model's 0..<\(layerCount)")
        }
    }
}

/// Parses layer ranges written `2..<4` (half-open) or `2...3` (closed).
public enum LayerRange {
    public static func parse(_ text: String) -> Range<Int>? {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        if let split = trimmed.range(of: "..<") {
            guard let low = Int(trimmed[..<split.lowerBound]), let high = Int(trimmed[split.upperBound...]),
                low >= 0, high > low
            else { return nil }
            return low..<high
        }
        if let split = trimmed.range(of: "...") {
            guard let low = Int(trimmed[..<split.lowerBound]), let high = Int(trimmed[split.upperBound...]),
                low >= 0, high >= low
            else { return nil }
            return low..<(high + 1)
        }
        return nil
    }
}
