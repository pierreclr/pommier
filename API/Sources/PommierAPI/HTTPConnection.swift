import Foundation
import Network

/// One client connection: reads a single request, writes a single response, then closes
/// (`Connection: close`). All callbacks run on the connection's own serial queue.
final class HTTPConnection: @unchecked Sendable {
    struct Closed: Error {}

    enum ReadOutcome {
        case request(HTTPRequest)
        /// The client sent nothing (speculative browser connection) or went away.
        case idle
        case invalid(HTTPParseError)
    }

    let connection: NWConnection
    let queue: DispatchQueue
    private var buffer: [UInt8] = []
    private var closed = false
    private var disconnectHandlers: [() -> Void] = []
    private var watching = false

    init(connection: NWConnection) {
        self.connection = connection
        self.queue = DispatchQueue(label: "pommier.http.connection")
    }

    func start() {
        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled:
                self?.markClosed()
            default:
                break
            }
        }
        connection.start(queue: queue)
    }

    /// Called once when the peer goes away (or the connection is closed).
    func onDisconnect(_ handler: @escaping () -> Void) {
        queue.async {
            if self.closed {
                handler()
            } else {
                self.disconnectHandlers.append(handler)
            }
        }
    }

    private func markClosed() {
        // Runs on `queue`.
        guard !closed else { return }
        closed = true
        let handlers = disconnectHandlers
        disconnectHandlers = []
        handlers.forEach { $0() }
    }

    // MARK: Reading

    private func receiveChunk() async -> (Data?, Bool) {
        await withCheckedContinuation { continuation in
            connection.receive(minimumIncompleteLength: 1, maximumLength: 64 * 1024) { data, _, isComplete, error in
                continuation.resume(returning: (data, isComplete || error != nil))
            }
        }
    }

    /// Reads one request. A connection that sends no byte within `idleTimeout`, or does not
    /// complete its request within `requestTimeout`, is dropped.
    func readRequest(limits: ServerConfiguration.Limits) async -> ReadOutcome {
        let state = TimeoutState()
        let idleTimer = DispatchWorkItem { [weak self] in
            guard let self, !state.receivedAnything else { return }
            state.timedOut = true
            self.connection.cancel()
        }
        let requestTimer = DispatchWorkItem { [weak self] in
            state.timedOut = true
            self?.connection.cancel()
        }
        queue.asyncAfter(deadline: .now() + limits.idleTimeout, execute: idleTimer)
        queue.asyncAfter(deadline: .now() + limits.requestTimeout, execute: requestTimer)
        defer {
            idleTimer.cancel()
            requestTimer.cancel()
        }

        var head: HTTPRequestHead?
        var bodyStart = 0
        var sentContinue = false
        while true {
            if head == nil {
                if let end = HTTPParser.headEnd(in: buffer) {
                    guard end <= limits.maxHeaderBytes else {
                        return .invalid(HTTPParseError(status: 431, message: "The request head is larger than \(limits.maxHeaderBytes) bytes."))
                    }
                    do {
                        head = try HTTPParser.parseHead(buffer[0..<end], maxBodyBytes: limits.maxBodyBytes)
                    } catch let error as HTTPParseError {
                        return .invalid(error)
                    } catch {
                        return .invalid(HTTPParseError(status: 400, message: "Malformed request."))
                    }
                    bodyStart = end
                } else if buffer.count > limits.maxHeaderBytes {
                    return .invalid(HTTPParseError(status: 431, message: "The request head is larger than \(limits.maxHeaderBytes) bytes."))
                }
            }
            if let head {
                let received = buffer.count - bodyStart
                if received >= head.contentLength {
                    let body = Data(buffer[bodyStart..<bodyStart + head.contentLength])
                    return .request(HTTPRequest(
                        method: head.method,
                        target: head.target,
                        path: head.path,
                        version: head.version,
                        headers: head.headers,
                        body: body
                    ))
                }
                if head.expectsContinue && !sentContinue {
                    sentContinue = true
                    try? await write(Data("HTTP/1.1 100 Continue\r\n\r\n".utf8))
                }
            }
            let (data, ended) = await receiveChunk()
            if let data, !data.isEmpty {
                state.receivedAnything = true
                buffer += data
                continue
            }
            if ended || data == nil {
                if state.timedOut && state.receivedAnything {
                    return .invalid(HTTPParseError(status: 408, message: "The request was not received in time."))
                }
                return .idle
            }
        }
    }

    /// After the request is read, watches the connection: any further read that ends means the
    /// client closed its side, which (with `Connection: close` and no pipelining) means it gave
    /// up on the response.
    func watchForDisconnect() {
        queue.async {
            guard !self.watching, !self.closed else { return }
            self.watching = true
            self.armWatch()
        }
    }

    private func armWatch() {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 4096) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            if isComplete || error != nil || data == nil {
                self.markClosed()
            } else {
                self.armWatch()  // Unexpected extra bytes: ignore them.
            }
        }
    }

    // MARK: Writing

    func write(_ data: Data) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            connection.send(content: data, completion: .contentProcessed { error in
                if error != nil {
                    continuation.resume(throwing: Closed())
                } else {
                    continuation.resume()
                }
            })
        }
    }

    func send(_ response: HTTPResponse, extraHeaders: [(String, String)] = [], headOnly: Bool = false) async {
        let head = HTTPStatus.head(status: response.status, headers: response.headers + extraHeaders, contentLength: response.body.count)
        try? await write(headOnly ? head : head + response.body)
        await close()
    }

    /// Ends the response: sends FIN after pending data, then releases the connection.
    func close() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            connection.send(content: nil, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { _ in
                continuation.resume()
            })
        }
        connection.cancel()
    }

    func cancel() {
        connection.cancel()
    }

    private final class TimeoutState: @unchecked Sendable {
        var receivedAnything = false
        var timedOut = false
    }
}
