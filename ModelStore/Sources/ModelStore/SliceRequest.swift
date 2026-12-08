import Foundation

/// The non-weight files a slice directory receives, copied as they are.
public struct SideFiles: Codable, Equatable, Sendable {
    /// Files that must exist in the repository.
    public var required: [String]
    /// Files copied when the repository has them.
    public var optional: [String]

    public init(required: [String], optional: [String] = []) {
        self.required = required
        self.optional = optional
    }

    /// What the reference packing script copies: the model configuration only.
    public static let configOnly = SideFiles(required: ["config.json"])

    /// The configuration plus the tokenizer and generation files, for the slice that tokenizes
    /// the prompt and detokenizes the output.
    public static let configAndTokenizer = SideFiles(
        required: ["config.json"],
        optional: [
            "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
            "tokenizer.model", "chat_template.jinja", "chat_template.json",
        ])

    /// The configuration, the tokenizer and the image and video preprocessor settings, for the
    /// slice that receives the prompt and its images.
    public static let configTokenizerAndProcessors = SideFiles(
        required: configAndTokenizer.required,
        optional: configAndTokenizer.optional + [
            "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
        ])

    /// The tokenizer and the image settings go with the first slice, which receives the prompt.
    public static func defaults(forLayers layers: Range<Int>) -> SideFiles {
        layers.lowerBound == 0 ? .configTokenizerAndProcessors : .configOnly
    }
}

/// One slice to fetch: a contiguous range of layers of one model.
public struct SliceRequest: Codable, Equatable, Sendable {
    /// Repository id, for example `organization/model-name`.
    public var repo: String
    /// Branch, tag or commit. The planner resolves it to a commit and only reads that commit.
    public var revision: String
    /// The layers the slice hosts, `first..<last`.
    public var layers: Range<Int>
    /// The number of layers of the whole model, checked against `config.json`.
    public var totalLayers: Int
    /// The directory the finished slice is moved to. It must not exist yet.
    public var destination: URL
    public var sideFiles: SideFiles
    public var policy: SelectionPolicy
    /// Whether the slice downloads the vision encoder. By default the first slice does: it
    /// receives the images. Other slices never need it.
    public var includeVision: Bool

    public init(
        repo: String, revision: String = "main", layers: Range<Int>, totalLayers: Int,
        destination: URL, sideFiles: SideFiles? = nil,
        policy: SelectionPolicy = .referenceCompatible, includeVision: Bool? = nil
    ) {
        self.repo = repo
        self.revision = revision
        self.layers = layers
        self.totalLayers = totalLayers
        self.destination = destination
        self.sideFiles = sideFiles ?? .defaults(forLayers: layers)
        self.policy = policy
        self.includeVision = includeVision ?? (layers.lowerBound == 0)
    }

    func validate() throws {
        guard !repo.isEmpty, !repo.hasPrefix("/"), !repo.contains("..") else {
            throw ModelStoreError.invalidRequest("bad repository id \(repo)")
        }
        guard !revision.isEmpty else { throw ModelStoreError.invalidRequest("empty revision") }
        guard layers.lowerBound >= 0, !layers.isEmpty, layers.upperBound <= totalLayers else {
            throw ModelStoreError.invalidRequest(
                "layer range \(layers) is not inside 0..<\(totalLayers)")
        }
        guard destination.isFileURL else {
            throw ModelStoreError.invalidRequest("destination must be a file URL")
        }
    }
}
