import CryptoKit
import Foundation

/// Identity of the language model in a model directory, the same for every copy that computes
/// the same thing.
///
/// The text-only twin of the supported checkpoint and the multimodal repository share their
/// language-model tensors but not their `config.json`: the multimodal one adds `vision_config`
/// (and the text twin may differ in bookkeeping keys). Hashing the whole file would make the two
/// refuse each other at the pipeline handshake. This hashes only what defines the language
/// model's computation: `model_type`, `text_config` (or the root when there is none),
/// `quantization` and `tie_word_embeddings`, re-serialized with sorted keys. Devices compare
/// this identity in the stage spec and announce it as the pipeline's model revision.
public enum ModelIdentity {
    public static let keys = ["model_type", "text_config", "quantization", "tie_word_embeddings"]

    /// "qwen4_moe:3f2a…" from a `config.json`'s bytes.
    public static func identity(configJSON data: Data) throws -> String {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ControlError.malformed("config.json is not a JSON object")
        }
        var kept: [String: Any] = [:]
        for key in keys where root[key] != nil { kept[key] = root[key] }
        if root["text_config"] == nil {
            // A flat configuration: everything but vision and bookkeeping keys.
            for (key, value) in root where !excluded.contains(key) { kept[key] = value }
        }
        let canonical = try JSONSerialization.data(withJSONObject: kept, options: [.sortedKeys])
        let digest = SHA256.hash(data: canonical).prefix(8).map { String(format: "%02x", $0) }.joined()
        let type = (root["model_type"] as? String) ?? "unknown"
        return "\(type):\(digest)"
    }

    static let excluded: Set<String> = [
        "vision_config", "language_model_only", "transformers_version", "architectures",
        "image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id",
    ]

    public static func identity(directory: URL) throws -> String {
        try identity(configJSON: Data(contentsOf: directory.appendingPathComponent("config.json")))
    }

    /// The (repo, revision) pair announced in the pipeline handshake for an identity.
    public static func wireNames(_ identity: String) -> (repo: String, revision: String) {
        let parts = identity.split(separator: ":", maxSplits: 1).map(String.init)
        return parts.count == 2 ? (parts[0], parts[1]) : (identity, "")
    }
}
