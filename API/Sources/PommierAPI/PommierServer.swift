import CryptoKit
import Foundation
import Network

/// The local API server: OpenAI-compatible and Ollama-compatible endpoints over HTTP/1.1, on
/// Network.framework.
///
/// Generation requests are served one at a time, in arrival order. While one runs, up to
/// `configuration.maxQueuedRequests` more wait in line (the client simply waits for its
/// response); one more gets `429 Too Many Requests` with `Retry-After`. Other endpoints
/// (models, health, page) answer at once, even during a generation.
///
/// Endpoints: `GET /health`, `GET /v1/models`, `GET /v1/models/{id}`,
/// `POST /v1/chat/completions`, `POST /v1/completions`, `DELETE /v1/contexts` (frees every idle
/// kept context), `DELETE /v1/contexts/{key}` (frees the one kept for that `prompt_cache_key`);
/// Ollama: `GET /api/version`, `GET /api/tags`, `POST /api/show`, `POST /api/chat`.
public final class PommierServer: @unchecked Sendable {
    public let configuration: ServerConfiguration
    let generator: TextGenerating
    let tokenizer: Tokenizing
    let template: ChatTemplate
    let gate: GenerationGate
    let log: @Sendable (String) -> Void

    private let lock = NSLock()
    private let queue = DispatchQueue(label: "pommier.http.listener")
    private var listener: NWListener?
    private var openConnections = 0
    private var boundPort: UInt16?

    public init(
        configuration: ServerConfiguration,
        generator: TextGenerating,
        tokenizer: Tokenizing,
        template: ChatTemplate = Qwen4ChatTemplate(),
        log: @escaping @Sendable (String) -> Void = { _ in }
    ) {
        self.configuration = configuration
        self.generator = generator
        self.tokenizer = tokenizer
        self.template = template
        self.gate = GenerationGate(maxWaiting: configuration.maxQueuedRequests, permits: configuration.maxConcurrentGenerations)
        self.log = log
    }

    /// The port the server listens on, once started.
    public var port: UInt16? { lock.withLock { boundPort } }

    /// Starts listening and returns the bound port.
    @discardableResult
    public func start() async throws -> UInt16 {
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true
        let requestedPort = NWEndpoint.Port(rawValue: configuration.port) ?? .any
        let listener: NWListener
        switch configuration.binding {
        case .loopback:
            parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: requestedPort)
            listener = try NWListener(using: parameters)
        case .localNetwork:
            listener = try NWListener(using: parameters, on: requestedPort)
        }
        listener.newConnectionHandler = { [weak self] connection in
            self?.accept(connection)
        }
        let port: UInt16 = try await withCheckedThrowingContinuation { continuation in
            let resumed = ResumeOnce()
            listener.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    if resumed.claim() { continuation.resume(returning: listener.port?.rawValue ?? 0) }
                case let .failed(error):
                    if resumed.claim() { continuation.resume(throwing: error) }
                    listener.cancel()
                case .cancelled:
                    if resumed.claim() { continuation.resume(throwing: CancellationError()) }
                default:
                    break
                }
            }
            listener.start(queue: queue)
        }
        lock.withLock {
            self.listener = listener
            self.boundPort = port
        }
        return port
    }

    /// Stops accepting connections. Requests in progress finish on their own.
    public func stop() {
        let listener = lock.withLock { () -> NWListener? in
            defer { self.listener = nil }
            return self.listener
        }
        listener?.cancel()
    }

    // MARK: Connections

    private func accept(_ connection: NWConnection) {
        let admitted = lock.withLock { () -> Bool in
            guard openConnections < configuration.limits.maxConnections else { return false }
            openConnections += 1
            return true
        }
        guard admitted else {
            connection.cancel()
            return
        }
        let http = HTTPConnection(connection: connection)
        http.start()
        Task {
            await self.serve(http)
            self.lock.withLock { self.openConnections -= 1 }
        }
    }

    private func serve(_ http: HTTPConnection) async {
        switch await http.readRequest(limits: configuration.limits) {
        case .idle:
            http.cancel()
        case let .invalid(error):
            let apiError = APIError(status: error.status, type: "invalid_request_error", code: "malformed_request", message: error.message)
            log("HTTP \(error.status) \(error.message)")
            await http.send(.json(error.status, apiError.json))
        case let .request(request):
            http.watchForDisconnect()
            let task = Task { await self.handle(request, on: http) }
            http.onDisconnect { task.cancel() }
            await task.value
        }
    }

    // MARK: Routing

    struct Context {
        let request: HTTPRequest
        let http: HTTPConnection
        /// Headers added to every response (CORS, security).
        var headers: [(String, String)]
        let ollama: Bool
    }

    private func handle(_ request: HTTPRequest, on http: HTTPConnection) async {
        let started = ContinuousClock.now
        let ollama = request.path.hasPrefix("/api/")
        var context = Context(
            request: request,
            http: http,
            headers: [("X-Content-Type-Options", "nosniff"), ("Cache-Control", "no-store")],
            ollama: ollama
        )

        // DNS rebinding: a hostile page whose domain resolves to 127.0.0.1 would be
        // "same-origin" with us. Refuse host names we do not answer to.
        if let host = request.header("host"), !hostAllowed(host) {
            await respond(context, error: APIError(status: 421, type: "invalid_request_error", code: "host_not_allowed",
                                                   message: "Host '\(host)' is not served here."))
            return
        }

        // Cross-origin requests: allowed only from listed origins (see `allowedOrigins`).
        let origin = request.header("origin")
        var crossOriginAllowed = false
        if let origin, !isSameOrigin(origin, host: request.header("host")) {
            if configuration.allowedOrigins.contains(origin) {
                crossOriginAllowed = true
                context.headers += [
                    ("Access-Control-Allow-Origin", origin),
                    ("Vary", "Origin"),
                    ("Access-Control-Expose-Headers", "Retry-After, X-Pommier-Ignored"),
                ]
            } else {
                await respond(context, error: APIError(status: 403, type: "permission_error", code: "origin_not_allowed",
                                                       message: "Requests from origin '\(origin)' are not allowed."))
                return
            }
        }

        if request.method == "OPTIONS" {
            var headers = context.headers + [("Allow", "GET, HEAD, POST, DELETE, OPTIONS")]
            if crossOriginAllowed {
                let requested = request.header("access-control-request-headers") ?? "authorization, content-type"
                headers += [
                    ("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"),
                    ("Access-Control-Allow-Headers", requested),
                    ("Access-Control-Max-Age", "600"),
                ]
            }
            await http.send(HTTPResponse(status: 204, headers: headers))
            return
        }

        let publicPaths: Set<String> = ["/", "/health", "/favicon.svg"]
        if let key = configuration.apiKey, !publicPaths.contains(request.path), !authorized(request, key: key) {
            await respond(context, error: .unauthorized)
            return
        }

        do {
            try await route(context)
        } catch let error as APIError {
            await respond(context, error: error)
        } catch is CancellationError {
            http.cancel()
        } catch {
            await respond(context, error: .server("Internal error: \(error)"))
        }
        let elapsed = CompletionEngine.seconds(ContinuousClock.now - started)
        log(String(format: "%@ %@ %.3f s", request.method, request.path, elapsed))
    }

    private func route(_ context: Context) async throws {
        let request = context.request
        let method = request.method == "HEAD" ? "GET" : request.method
        let headOnly = request.method == "HEAD"
        let path = request.path

        func expect(_ allowed: String) throws {
            guard method == allowed else {
                var error = APIError(status: 405, type: "invalid_request_error", code: "method_not_allowed",
                                     message: "Use \(allowed) for \(path).")
                error.headers["Allow"] = allowed == "GET" ? "GET, HEAD" : allowed
                throw error
            }
        }

        switch path {
        case "/":
            try expect("GET")
            if configuration.testPageEnabled {
                await send(context, HTTPResponse(
                    status: 200,
                    headers: [
                        ("Content-Type", "text/html; charset=utf-8"),
                        ("Content-Security-Policy", TestPage.contentSecurityPolicy),
                        ("Referrer-Policy", "no-referrer"),
                        ("X-Frame-Options", "DENY"),
                    ],
                    body: Data(TestPage.html.utf8)
                ), headOnly: headOnly)
            } else {
                await send(context, .text(200, "Pommier is running.\n"), headOnly: headOnly)
            }
        case "/favicon.svg":
            try expect("GET")
            await send(context, .text(200, TestPage.iconSVG, contentType: "image/svg+xml"), headOnly: headOnly)
        case "/health":
            try expect("GET")
            let busy = await gate.isBusy
            let running = await gate.inFlight
            let waiting = await gate.waiting
            // What a client that starts several agents needs to pace itself: how many requests
            // generate at once, and how many conversations stay in memory between their turns.
            let capacity = await generator.concurrentGenerations() ?? configuration.maxConcurrentGenerations
            var health: JSONValue = [
                "status": "ok", "model": .string(configuration.model.id), "busy": .bool(busy), "running": .int(running),
                "waiting": .int(waiting), "capacity": .int(max(1, capacity)),
            ]
            if let usage = await generator.contextUsage() {
                health = health.setting("contexts", .int(usage.held)).setting("max_contexts", .int(usage.limit))
            }
            await send(context, .json(200, health), headOnly: headOnly)
        case "/v1/models":
            try expect("GET")
            await send(context, .json(200, ["object": "list", "data": [modelObject()]]), headOnly: headOnly)
        case "/v1/contexts":
            try expect("DELETE")
            await send(context, .json(200, ["released": .int(await generator.releaseIdleContexts())]))
        case "/v1/chat/completions":
            try expect("POST")
            try await chatCompletions(context)
        case "/v1/completions":
            try expect("POST")
            try await completions(context)
        case "/api/version":
            try expect("GET")
            await send(context, .json(200, ["version": .string(configuration.ollamaCompatibilityVersion)]), headOnly: headOnly)
        case "/api/tags":
            try expect("GET")
            await send(context, .json(200, ["models": [ollamaModelEntry()]]), headOnly: headOnly)
        case "/api/show":
            try expect("POST")
            await send(context, .json(200, ollamaShow()))
        case "/api/chat":
            try expect("POST")
            try await ollamaChat(context)
        default:
            if path.hasPrefix("/v1/models/") {
                try expect("GET")
                let id = String(path.dropFirst("/v1/models/".count)).removingPercentEncoding ?? ""
                guard id == configuration.model.id else {
                    throw APIError.notFound("The model '\(id)' does not exist. This server serves '\(configuration.model.id)'.", code: "model_not_found")
                }
                await send(context, .json(200, modelObject()), headOnly: headOnly)
                return
            }
            if path.hasPrefix("/v1/contexts/") {
                try expect("DELETE")
                // The key is the request's `prompt_cache_key`. An unknown key releases nothing:
                // the context may have been overwritten since, which is no error for the caller.
                let key = String(path.dropFirst("/v1/contexts/".count)).removingPercentEncoding ?? ""
                await send(context, .json(200, ["released": .int(await generator.releaseContexts(key: key))]))
                return
            }
            throw APIError.notFound("No endpoint at \(path).", code: "unknown_url")
        }
    }

    // MARK: Responses

    func send(_ context: Context, _ response: HTTPResponse, headOnly: Bool = false) async {
        await context.http.send(response, extraHeaders: context.headers, headOnly: headOnly)
    }

    func respond(_ context: Context, error: APIError) async {
        let body: JSONValue = context.ollama ? ["error": .string(error.message)] : error.json
        let headers = error.headers.sorted { $0.key < $1.key }.map { ($0.key, $0.value) }
        log("HTTP \(error.status) \(context.request.method) \(context.request.path): \(error.message)")
        await send(context, .json(error.status, body, headers: headers))
    }

    // MARK: Checks

    func hostAllowed(_ host: String) -> Bool {
        let name = Self.hostName(host)
        if configuration.allowedHosts.contains(where: { $0.lowercased() == name }) { return true }
        if ["localhost", "127.0.0.1", "[::1]"].contains(name) { return true }
        return configuration.binding == .localNetwork && configuration.allowedHosts.isEmpty
    }

    static func hostName(_ host: String) -> String {
        let lowered = host.lowercased()
        if lowered.hasPrefix("["), let end = lowered.firstIndex(of: "]") {
            return String(lowered[...end])
        }
        if let colon = lowered.lastIndex(of: ":") {
            return String(lowered[..<colon])
        }
        return lowered
    }

    func isSameOrigin(_ origin: String, host: String?) -> Bool {
        guard let host else { return false }
        return origin.lowercased() == "http://\(host.lowercased())"
    }

    func authorized(_ request: HTTPRequest, key: String) -> Bool {
        guard let header = request.header("authorization") else { return false }
        let parts = header.split(separator: " ", maxSplits: 1)
        guard parts.count == 2, parts[0].lowercased() == "bearer" else { return false }
        return Self.constantTimeEquals(String(parts[1]).trimmingCharacters(in: .whitespaces), key)
    }

    /// Compares SHA-256 digests byte by byte without early exit, so the time taken reveals
    /// neither the matching prefix nor the key's length.
    static func constantTimeEquals(_ a: String, _ b: String) -> Bool {
        let left = Array(SHA256.hash(data: Data(a.utf8)))
        let right = Array(SHA256.hash(data: Data(b.utf8)))
        var difference: UInt8 = 0
        for index in 0..<left.count { difference |= left[index] ^ right[index] }
        return difference == 0
    }

    // MARK: Model descriptions

    func modelObject() -> JSONValue {
        [
            "id": .string(configuration.model.id),
            "object": "model",
            "created": .int(configuration.model.created),
            "owned_by": "pommier",
            // Not part of OpenAI's model object; coding agents read it to size their prompts.
            "context_length": .int(configuration.model.contextLength),
        ]
    }

    func ollamaDetails() -> JSONValue {
        let model = configuration.model
        return [
            "parent_model": "",
            "format": "safetensors",
            "family": .string(model.family),
            "families": [.string(model.family)],
            "parameter_size": .string(model.parameterSize),
            "quantization_level": .string(model.quantization),
        ]
    }

    func ollamaModelEntry() -> JSONValue {
        [
            "name": .string(configuration.model.id),
            "model": .string(configuration.model.id),
            "modified_at": .string(Self.iso8601(Date(timeIntervalSince1970: TimeInterval(configuration.model.created)))),
            "size": 0,
            "digest": "",
            "details": ollamaDetails(),
        ]
    }

    func ollamaShow() -> JSONValue {
        let model = configuration.model
        var capabilities: [JSONValue] = ["completion"]
        if model.supportsTools { capabilities.append("tools") }
        if model.supportsReasoning { capabilities.append("thinking") }
        return [
            "modelfile": "",
            "parameters": "",
            "template": "",
            "details": ollamaDetails(),
            "model_info": .object([
                ("general.architecture", .string(model.family)),
                ("\(model.family).context_length", .int(model.contextLength)),
            ]),
            "capabilities": .array(capabilities),
        ]
    }

    static func iso8601(_ date: Date) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter.string(from: date)
    }

    // MARK: Generation helpers

    /// Renders and tokenizes a chat plan, and fits the token budget into the context window.
    func prepare(_ plan: ChatPlan) throws -> CompletionJob {
        let segments: [PromptSegment]
        do {
            segments = try template.render(plan.messages, options: plan.options)
        } catch let error as ChatTemplateError {
            throw APIError.invalidRequest(error.message, param: error.parameter)
        }
        let ids: [Int]
        do {
            ids = try tokenizer.encode(segments)
        } catch {
            throw APIError.server("Tokenization failed: \(error)")
        }
        return CompletionJob(
            promptTokenIDs: ids,
            // The template keeps message order, so this is the order of the placeholders.
            images: plan.messages.flatMap(\.images),
            maxTokens: try budget(promptTokens: ids.count, requested: plan.maxTokens),
            sampling: plan.sampling.resolved(defaults: configuration.defaultSampling),
            cacheKey: plan.cacheKey,
            stopSequences: plan.stop,
            startsInReasoning: template.outputStartsInReasoning(options: plan.options),
            reasoningEndMarker: template.reasoningEndMarker,
            toolCallMarker: plan.parseTools ? template.toolCallStartMarker : nil,
            tools: plan.options.tools
        )
    }

    func budget(promptTokens: Int, requested: Int?) throws -> Int {
        let remaining = configuration.model.contextLength - promptTokens
        guard remaining > 0 else {
            throw APIError.invalidRequest(
                "The prompt is \(promptTokens) tokens long; the model's context window is \(configuration.model.contextLength) tokens.",
                param: "messages",
                code: "context_length_exceeded"
            )
        }
        return min(requested ?? configuration.defaultMaxTokens, remaining)
    }

    /// Waits for the model. Throws 429 when the waiting line is full.
    func acquireModel() async throws {
        do {
            try await gate.acquire(permits: await generator.concurrentGenerations())
        } catch is GenerationGate.GateFull {
            throw APIError.busy(retryAfter: configuration.retryAfterSeconds)
        }
        // Granted just as the client left: give the model back at once.
        if Task.isCancelled {
            await gate.release()
            throw CancellationError()
        }
    }

    /// Runs `job` while holding the model.
    func generate(
        _ job: CompletionJob,
        emit: (CompletionDelta) async throws -> Void
    ) async throws -> CompletionOutcome {
        let engine = CompletionEngine(generator: generator, tokenizer: tokenizer, template: template)
        do {
            let outcome = try await engine.run(job, emit: emit)
            await gate.release()
            return outcome
        } catch {
            await gate.release()
            throw error
        }
    }

    func measurementsJSON(_ outcome: CompletionOutcome) -> JSONValue {
        let m = outcome.measurements
        return [
            "prompt_read_seconds": .rounded(m.promptReadSeconds),
            "tokens_per_second": .rounded(m.tokensPerSecond, places: 2),
            "devices": .array(m.devices.map { ["name": .string($0.name), "ms_per_token": .rounded($0.millisecondsPerToken)] }),
            "network_ms_per_token": m.networkMillisecondsPerToken.map { .rounded($0) } ?? .null,
            "total_seconds": .rounded(Double(outcome.totalNanoseconds) / 1e9),
        ]
    }

    func ignoredHeader(_ ignored: [String]) -> [(String, String)] {
        ignored.isEmpty ? [] : [("X-Pommier-Ignored", ignored.joined(separator: ", "))]
    }
}

/// Lets a continuation be resumed only once from repeated callbacks.
final class ResumeOnce: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false

    func claim() -> Bool {
        lock.withLock {
            if done { return false }
            done = true
            return true
        }
    }
}
