import Foundation
@testable import PommierAPI

/// A blocking TCP client on POSIX sockets, so tests control every byte sent (malformed
/// requests, early disconnects) and see every byte received.
final class RawClient: @unchecked Sendable {
    let descriptor: Int32

    init(port: UInt16) throws {
        descriptor = socket(AF_INET, SOCK_STREAM, 0)
        guard descriptor >= 0 else { throw POSIXError(.EIO) }
        var noSigPipe: Int32 = 1
        setsockopt(descriptor, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        let result = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(descriptor, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard result == 0 else {
            Darwin.close(descriptor)
            throw POSIXError(.ECONNREFUSED)
        }
        setTimeout(10)
    }

    func setTimeout(_ seconds: Double) {
        var timeout = timeval(tv_sec: Int(seconds), tv_usec: Int32((seconds - Double(Int(seconds))) * 1e6))
        setsockopt(descriptor, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
    }

    func send(_ data: Data) {
        data.withUnsafeBytes { buffer in
            var offset = 0
            while offset < buffer.count {
                let sent = Darwin.send(descriptor, buffer.baseAddress! + offset, buffer.count - offset, 0)
                if sent <= 0 { return }
                offset += sent
            }
        }
    }

    func send(_ text: String) { send(Data(text.utf8)) }

    /// Reads until the peer closes, or the timeout.
    func readAll() -> Data {
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 65536)
        while true {
            let count = recv(descriptor, &buffer, buffer.count, 0)
            if count <= 0 { break }
            data.append(contentsOf: buffer[0..<count])
        }
        return data
    }

    /// Reads until `marker` has been received.
    func read(until marker: String) -> Data {
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while !String(decoding: data, as: UTF8.self).contains(marker) {
            let count = recv(descriptor, &buffer, buffer.count, 0)
            if count <= 0 { break }
            data.append(contentsOf: buffer[0..<count])
        }
        return data
    }

    func close() {
        Darwin.close(descriptor)
    }
}

struct RawResponse {
    var status: Int
    var headers: [String: String]
    var body: Data
    var raw: Data

    var text: String { String(decoding: body, as: UTF8.self) }
    var json: JSONValue? { try? JSONValue.parse(body) }

    init(_ raw: Data) {
        self.raw = raw
        let bytes = [UInt8](raw)
        let end = HTTPParser.headEnd(in: bytes) ?? bytes.count
        let head = String(decoding: bytes[0..<end], as: UTF8.self)
        let lines = head.components(separatedBy: "\r\n")
        status = Int(lines.first?.split(separator: " ").dropFirst().first ?? "") ?? 0
        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else { continue }
            headers[line[..<colon].lowercased()] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        self.headers = headers
        body = Data(bytes[end...])
    }

    /// The JSON payloads of the `data:` events of an SSE body, `[DONE]` excluded.
    var events: [JSONValue] {
        text.components(separatedBy: "\n\n").compactMap { event in
            guard event.hasPrefix("data: "), event != "data: [DONE]" else { return nil }
            return try? JSONValue.parse(String(event.dropFirst(6)))
        }
    }
}

func rawRequest(
    port: UInt16,
    method: String = "GET",
    path: String,
    headers: [String: String] = [:],
    body: String? = nil
) async throws -> RawResponse {
    let client = try RawClient(port: port)
    defer { client.close() }
    var text = "\(method) \(path) HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n"
    for (name, value) in headers { text += "\(name): \(value)\r\n" }
    if let body { text += "Content-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\n" }
    text += "\r\n"
    if let body { text += body }
    let request = text
    return await Task.detached {
        client.send(request)
        return RawResponse(client.readAll())
    }.value
}

func postJSON(port: UInt16, path: String, _ body: String, headers: [String: String] = [:]) async throws -> RawResponse {
    try await rawRequest(port: port, method: "POST", path: path, headers: headers, body: body)
}

/// Polls `condition` until it holds or `timeout` passes.
func eventually(timeout: Double = 3, _ condition: () async -> Bool) async -> Bool {
    let deadline = Date().addingTimeInterval(timeout)
    while Date() < deadline {
        if await condition() { return true }
        try? await Task.sleep(for: .milliseconds(20))
    }
    return await condition()
}
