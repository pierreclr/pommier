import Foundation

/// The model the server presents to clients.
public struct ModelDescriptor: Sendable, Equatable {
    /// The id clients see in `/v1/models` and responses.
    public var id: String
    /// Model family, for Ollama clients (`qwen4`).
    public var family: String
    /// Human-readable size (`35B`) and quantization (`4bit`), for Ollama clients.
    public var parameterSize: String
    public var quantization: String
    /// Context window, in tokens (prompt plus generated).
    public var contextLength: Int
    /// Unix time shown as the model's creation date.
    public var created: Int
    /// Supports tool definitions and tool calls.
    public var supportsTools: Bool
    /// Supports reasoning (thinking) output.
    public var supportsReasoning: Bool

    public init(
        id: String,
        family: String = "qwen4",
        parameterSize: String = "",
        quantization: String = "",
        contextLength: Int = 32768,
        created: Int = Int(Date().timeIntervalSince1970),
        supportsTools: Bool = true,
        supportsReasoning: Bool = true
    ) {
        self.id = id
        self.family = family
        self.parameterSize = parameterSize
        self.quantization = quantization
        self.contextLength = contextLength
        self.created = created
        self.supportsTools = supportsTools
        self.supportsReasoning = supportsReasoning
    }
}

/// Everything that can be configured about the server.
public struct ServerConfiguration: Sendable {
    public enum Binding: Sendable, Equatable {
        /// 127.0.0.1 only: reachable from this device alone. The default.
        case loopback
        /// All interfaces: reachable from the local network. Set an API key when using it.
        case localNetwork
    }

    public struct Limits: Sendable {
        /// Largest accepted request head (request line and headers).
        public var maxHeaderBytes = 32 * 1024
        /// Largest accepted request body (413 beyond). Room for one image of `maxImageBytes`
        /// in base64 (4/3 of its size) plus the conversation.
        public var maxBodyBytes = 32 * 1024 * 1024
        /// Images accepted in one request, all messages together (400 beyond).
        public var maxImagesPerRequest = 8
        /// Largest accepted image, decoded (413 beyond).
        public var maxImageBytes = 20 * 1024 * 1024
        /// A connection that sends nothing for this long is dropped. Browsers open speculative
        /// connections that never send a request.
        public var idleTimeout: TimeInterval = 5
        /// A request must be fully received within this time.
        public var requestTimeout: TimeInterval = 30
        /// Simultaneous connections; more are closed at once.
        public var maxConnections = 64

        public init() {}
    }

    public var binding: Binding = .loopback
    /// TCP port; 0 picks a free one (see `PommierServer.port`).
    public var port: UInt16 = 11435
    public var model: ModelDescriptor
    /// Generated tokens when the request sets no limit.
    public var defaultMaxTokens = 4096
    /// How tokens are drawn when the request does not say: what Qwen recommends for this model
    /// family. A request's `temperature`, `top_p`, `top_k`, `presence_penalty` and `seed` each
    /// replace the matching value.
    public var defaultSampling = Sampling(temperature: 0.7, topP: 0.8, topK: 20, presencePenalty: 0)

    /// When set, every API request must carry `Authorization: Bearer <apiKey>`.
    /// When `nil`, no key is required and any key is accepted.
    public var apiKey: String?

    /// Origins allowed to call the API from a web page of another site (CORS). Empty by
    /// default: no `Access-Control-Allow-Origin` header is ever sent.
    ///
    /// There is deliberately no `*` wildcard. A server on loopback is not private to the user's
    /// own programs: any web page the user visits runs in their browser, on their machine, and
    /// could call `http://127.0.0.1:<port>`. With `Access-Control-Allow-Origin: *`, every web
    /// site could use the user's model, read its answers and keep the devices busy. List exact
    /// origins (`https://example.org`) instead.
    public var allowedOrigins: [String] = []

    /// Host names accepted in the `Host` header, besides `localhost`, `127.0.0.1` and `[::1]`.
    /// On loopback, any other host is refused: this defeats DNS rebinding, where a hostile
    /// site makes its own domain resolve to 127.0.0.1. On the local network the check is
    /// skipped unless this list is not empty.
    public var allowedHosts: [String] = []

    /// Serve the built-in test page at `GET /`.
    public var testPageEnabled = true

    /// Generation requests served at once, unless the generator says how many it can hold
    /// (`TextGenerating.concurrentGenerations`). One by default.
    public var maxConcurrentGenerations = 1
    /// Generation requests that may wait while those are running. One more gets 429.
    public var maxQueuedRequests = 4
    /// `Retry-After` value, in seconds, sent with 429.
    public var retryAfterSeconds = 2

    /// Version reported by `GET /api/version`. Ollama clients check it against a minimum.
    public var ollamaCompatibilityVersion = "0.12.0"

    public var limits = Limits()

    public init(model: ModelDescriptor) {
        self.model = model
    }
}
