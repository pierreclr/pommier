import Foundation

/// A parsed HTTP/1.x request.
public struct HTTPRequest: Sendable {
    public var method: String
    /// The request target as sent (`/v1/models?x=1`).
    public var target: String
    /// The path, without the query string.
    public var path: String
    public var version: String
    /// Header fields in order; names lowercased.
    public var headers: [(name: String, value: String)]
    public var body: Data

    public func header(_ name: String) -> String? {
        let name = name.lowercased()
        let values = headers.filter { $0.name == name }.map(\.value)
        return values.isEmpty ? nil : values.joined(separator: ", ")
    }
}

/// The head of a request, before its body has been read.
struct HTTPRequestHead {
    var method: String
    var target: String
    var path: String
    var version: String
    var headers: [(name: String, value: String)]
    var contentLength: Int
    var expectsContinue: Bool
}

/// A request that cannot be served, detected while reading it.
struct HTTPParseError: Error, Equatable {
    var status: Int
    var message: String
}

enum HTTPParser {
    static let headerTerminator: [UInt8] = [0x0D, 0x0A, 0x0D, 0x0A]

    /// Index just past the blank line ending the head, if the buffer holds it.
    static func headEnd(in buffer: [UInt8]) -> Int? {
        guard buffer.count >= 4 else { return nil }
        var index = 0
        while index + 4 <= buffer.count {
            if buffer[index] == 0x0D, buffer[index + 1] == 0x0A, buffer[index + 2] == 0x0D, buffer[index + 3] == 0x0A {
                return index + 4
            }
            index += 1
        }
        return nil
    }

    private static let tokenCharacters = Set("!#$%&'*+-.^_`|~0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ".utf8)

    static func parseHead(_ bytes: ArraySlice<UInt8>, maxBodyBytes: Int) throws -> HTTPRequestHead {
        guard let text = String(bytes: bytes, encoding: .utf8) else {
            throw HTTPParseError(status: 400, message: "The request head is not valid UTF-8.")
        }
        var lines = text.components(separatedBy: "\r\n")
        // Tolerate empty lines before the request line (RFC 9112, section 2.2).
        while lines.first == "" { lines.removeFirst() }
        guard let requestLine = lines.first, !requestLine.isEmpty else {
            throw HTTPParseError(status: 400, message: "Missing request line.")
        }
        let parts = requestLine.split(separator: " ", omittingEmptySubsequences: false)
        guard parts.count == 3 else {
            throw HTTPParseError(status: 400, message: "Malformed request line.")
        }
        let method = String(parts[0])
        let target = String(parts[1])
        let version = String(parts[2])
        guard !method.isEmpty, method.utf8.allSatisfy({ tokenCharacters.contains($0) }) else {
            throw HTTPParseError(status: 400, message: "Malformed method.")
        }
        guard version == "HTTP/1.1" || version == "HTTP/1.0" else {
            if version.hasPrefix("HTTP/") {
                throw HTTPParseError(status: 505, message: "Only HTTP/1.0 and HTTP/1.1 are supported.")
            }
            throw HTTPParseError(status: 400, message: "Malformed request line.")
        }
        guard target.hasPrefix("/") || (method == "OPTIONS" && target == "*") else {
            throw HTTPParseError(status: 400, message: "The request target must be an absolute path.")
        }
        guard !target.utf8.contains(where: { $0 < 0x21 || $0 == 0x7F }) else {
            throw HTTPParseError(status: 400, message: "Malformed request target.")
        }

        var headers: [(name: String, value: String)] = []
        for line in lines.dropFirst() where !line.isEmpty {
            if line.first == " " || line.first == "\t" {
                throw HTTPParseError(status: 400, message: "Folded header lines are not accepted.")
            }
            guard let colon = line.firstIndex(of: ":") else {
                throw HTTPParseError(status: 400, message: "Malformed header line.")
            }
            let name = String(line[..<colon])
            guard !name.isEmpty, name.utf8.allSatisfy({ tokenCharacters.contains($0) }) else {
                throw HTTPParseError(status: 400, message: "Malformed header name.")
            }
            let value = line[line.index(after: colon)...].trimmingCharacters(in: CharacterSet(charactersIn: " \t"))
            guard !value.unicodeScalars.contains(where: { ($0.value < 0x20 && $0 != "\t") || $0.value == 0x7F }) else {
                throw HTTPParseError(status: 400, message: "Malformed header value.")
            }
            headers.append((name.lowercased(), value))
        }

        if headers.contains(where: { $0.name == "transfer-encoding" }) {
            // Chunked request bodies are rare from API clients; refusing them keeps the parser
            // small and closes the door on length-confusion attacks.
            throw HTTPParseError(status: 501, message: "Transfer-Encoding is not supported for requests; send a Content-Length.")
        }
        let lengths = Set(headers.filter { $0.name == "content-length" }.flatMap {
            $0.value.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        })
        var contentLength = 0
        if lengths.count > 1 {
            throw HTTPParseError(status: 400, message: "Conflicting Content-Length headers.")
        }
        if let length = lengths.first {
            guard !length.isEmpty, length.count <= 18, length.utf8.allSatisfy({ (0x30...0x39).contains($0) }),
                  let value = Int(length)
            else {
                throw HTTPParseError(status: 400, message: "Malformed Content-Length.")
            }
            contentLength = value
        }
        if contentLength > maxBodyBytes {
            throw HTTPParseError(status: 413, message: "The request body is larger than \(maxBodyBytes) bytes.")
        }
        if version == "HTTP/1.1", !headers.contains(where: { $0.name == "host" }) {
            throw HTTPParseError(status: 400, message: "Missing Host header.")
        }
        let expectsContinue = headers.contains { $0.name == "expect" && $0.value.lowercased() == "100-continue" }
        let path = target.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false).first.map(String.init) ?? target
        return HTTPRequestHead(
            method: method,
            target: target,
            path: path,
            version: version,
            headers: headers,
            contentLength: contentLength,
            expectsContinue: expectsContinue
        )
    }
}

/// A complete response with a body.
public struct HTTPResponse: Sendable {
    public var status: Int
    public var headers: [(String, String)]
    public var body: Data

    public init(status: Int, headers: [(String, String)] = [], body: Data = Data()) {
        self.status = status
        self.headers = headers
        self.body = body
    }

    static func json(_ status: Int, _ value: JSONValue, headers: [(String, String)] = []) -> HTTPResponse {
        HTTPResponse(
            status: status,
            headers: [("Content-Type", "application/json")] + headers,
            body: value.serializedData()
        )
    }

    static func text(_ status: Int, _ text: String, contentType: String = "text/plain; charset=utf-8") -> HTTPResponse {
        HTTPResponse(status: status, headers: [("Content-Type", contentType)], body: Data(text.utf8))
    }
}

enum HTTPStatus {
    static func reason(_ status: Int) -> String {
        switch status {
        case 100: return "Continue"
        case 200: return "OK"
        case 204: return "No Content"
        case 400: return "Bad Request"
        case 401: return "Unauthorized"
        case 403: return "Forbidden"
        case 404: return "Not Found"
        case 405: return "Method Not Allowed"
        case 408: return "Request Timeout"
        case 413: return "Content Too Large"
        case 415: return "Unsupported Media Type"
        case 421: return "Misdirected Request"
        case 429: return "Too Many Requests"
        case 431: return "Request Header Fields Too Large"
        case 500: return "Internal Server Error"
        case 501: return "Not Implemented"
        case 503: return "Service Unavailable"
        case 505: return "HTTP Version Not Supported"
        default: return "Status \(status)"
        }
    }

    /// The status line and headers. Every response closes its connection.
    static func head(status: Int, headers: [(String, String)], contentLength: Int?) -> Data {
        var text = "HTTP/1.1 \(status) \(reason(status))\r\n"
        for (name, value) in headers {
            text += "\(name): \(value)\r\n"
        }
        if let contentLength {
            text += "Content-Length: \(contentLength)\r\n"
        }
        text += "Connection: close\r\n\r\n"
        return Data(text.utf8)
    }
}
