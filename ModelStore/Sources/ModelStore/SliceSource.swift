import Foundation

/// A file of a model repository at one commit.
public struct RemoteFile: Codable, Equatable, Sendable {
    public var path: String
    public var size: Int64

    public init(path: String, size: Int64) {
        self.path = path
        self.size = size
    }
}

/// Where slice bytes come from. Every read is addressed by an immutable commit id.
public protocol SliceSource: Sendable {
    /// The commit a branch, tag or commit id points to.
    func resolveRevision(repo: String, revision: String) async throws -> String
    /// The files at the top level of the repository at `commit`, with their sizes.
    func listFiles(repo: String, commit: String) async throws -> [RemoteFile]
    /// Exactly the bytes `range` of a file. Never more.
    func read(repo: String, commit: String, path: String, range: Range<Int64>) async throws -> [UInt8]
    /// A whole (small) file.
    func readWhole(repo: String, commit: String, path: String) async throws -> Data
}

// MARK: - Hugging Face Hub

/// Reads a repository of the Hugging Face Hub over HTTPS.
///
/// File bytes come from `<endpoint>/<repo>/resolve/<commit>/<path>`, which redirects to a CDN; the
/// `Range` header is carried over every redirect, and a response that does not honour it is
/// cancelled before its body is read.
public final class HubSource: SliceSource, @unchecked Sendable {
    public let endpoint: URL
    private let session: URLSession
    private let token: String?
    private let userAgent: String

    public static let defaultEndpoint = URL(string: "https://huggingface.co")!
    public static let defaultUserAgent = "ModelStore/0.1 (Swift; URLSession)"

    /// - Parameters:
    ///   - token: an access token for gated or private repositories; it is only sent to the
    ///     endpoint host, never to the CDN the files redirect to.
    ///   - configuration: the session configuration (tests install a `URLProtocol` here).
    public init(
        endpoint: URL = HubSource.defaultEndpoint, token: String? = nil,
        configuration: URLSessionConfiguration = .default,
        userAgent: String = HubSource.defaultUserAgent
    ) {
        self.endpoint = endpoint
        self.token = token
        self.userAgent = userAgent
        let delegate = RedirectDelegate(endpointHost: endpoint.host)
        session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
    }

    deinit {
        session.finishTasksAndInvalidate()
    }

    private static func encodePath(_ path: String) -> String {
        var allowed = CharacterSet.urlPathAllowed
        allowed.remove(charactersIn: "/?#;")
        return path.split(separator: "/", omittingEmptySubsequences: false)
            .map { $0.addingPercentEncoding(withAllowedCharacters: allowed) ?? String($0) }
            .joined(separator: "/")
    }

    private func url(_ suffix: String) throws -> URL {
        var base = endpoint.absoluteString
        if base.hasSuffix("/") { base.removeLast() }
        guard let url = URL(string: base + "/" + suffix) else {
            throw ModelStoreError.invalidRequest("cannot build a URL for \(suffix)")
        }
        return url
    }

    func fileURL(repo: String, commit: String, path: String) throws -> URL {
        try url(
            "\(Self.encodePath(repo))/resolve/\(Self.encodePath(commit))/\(Self.encodePath(path))")
    }

    private func request(_ url: URL) -> URLRequest {
        var request = URLRequest(url: url)
        request.setValue(userAgent, forHTTPHeaderField: "User-Agent")
        if let token { request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        return request
    }

    private func getJSON(_ url: URL) async throws -> Any {
        let data = try await readAll(request(url))
        do {
            return try JSONSerialization.jsonObject(with: data)
        } catch {
            throw ModelStoreError.invalidJSON("response of \(url.absoluteString)")
        }
    }

    private func readAll(_ request: URLRequest) async throws -> Data {
        let (data, response) = try await cancellable { try await self.session.data(for: request) }
        try Self.check(response, url: request.url, accepting: [200])
        return data
    }

    private static func check(_ response: URLResponse, url: URL?, accepting: Set<Int>) throws {
        guard let http = response as? HTTPURLResponse else {
            throw ModelStoreError.httpStatus(0, url: url?.absoluteString ?? "")
        }
        guard accepting.contains(http.statusCode) else {
            if http.statusCode == 429 {
                throw ModelStoreError.rateLimited(
                    retryAfterSeconds: http.value(forHTTPHeaderField: "Retry-After").flatMap { Int($0) })
            }
            throw ModelStoreError.httpStatus(http.statusCode, url: url?.absoluteString ?? "")
        }
    }

    static let offlineCodes: Set<URLError.Code> = [
        .notConnectedToInternet, .networkConnectionLost, .cannotFindHost, .cannotConnectToHost,
        .dnsLookupFailed, .timedOut, .internationalRoamingOff, .dataNotAllowed,
    ]

    /// Reports task cancellation as `CancellationError` and a missing network as `.offline`,
    /// whatever URLSession throws.
    private func cancellable<T>(_ body: () async throws -> T) async throws -> T {
        do {
            return try await body()
        } catch {
            if Task.isCancelled || (error as? URLError)?.code == .cancelled {
                throw CancellationError()
            }
            if let urlError = error as? URLError, Self.offlineCodes.contains(urlError.code) {
                throw ModelStoreError.offline(urlError.localizedDescription)
            }
            throw error
        }
    }

    public func resolveRevision(repo: String, revision: String) async throws -> String {
        let url = try url(
            "api/models/\(Self.encodePath(repo))/revision/"
                + (revision.addingPercentEncoding(withAllowedCharacters: .alphanumerics) ?? revision))
        guard let object = try await getJSON(url) as? [String: Any],
            let sha = object["sha"] as? String, !sha.isEmpty
        else { throw ModelStoreError.invalidJSON("no commit id for \(repo)@\(revision)") }
        return sha
    }

    public func listFiles(repo: String, commit: String) async throws -> [RemoteFile] {
        let url = try url("api/models/\(Self.encodePath(repo))/tree/\(Self.encodePath(commit))")
        guard let entries = try await getJSON(url) as? [[String: Any]] else {
            throw ModelStoreError.invalidJSON("file list of \(repo)@\(commit)")
        }
        return entries.compactMap { entry in
            guard entry["type"] as? String == "file", let path = entry["path"] as? String else {
                return nil
            }
            // For LFS files, `size` is the size of the file itself, not of its pointer.
            let lfs = entry["lfs"] as? [String: Any]
            let size = (lfs?["size"] as? NSNumber)?.int64Value
                ?? (entry["size"] as? NSNumber)?.int64Value ?? 0
            return RemoteFile(path: path, size: size)
        }
    }

    public func read(repo: String, commit: String, path: String, range: Range<Int64>) async throws -> [UInt8] {
        guard !range.isEmpty else { return [] }
        let url = try fileURL(repo: repo, commit: commit, path: path)
        var request = request(url)
        request.setValue("bytes=\(range.lowerBound)-\(range.upperBound - 1)", forHTTPHeaderField: "Range")
        return try await cancellable {
            let (bytes, response) = try await session.bytes(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw ModelStoreError.httpStatus(0, url: url.absoluteString)
            }
            let expected = range.upperBound - range.lowerBound
            switch http.statusCode {
            case 206:
                guard let contentRange = http.value(forHTTPHeaderField: "Content-Range"),
                    contentRange.hasPrefix("bytes \(range.lowerBound)-\(range.upperBound - 1)/")
                else {
                    bytes.task.cancel()
                    throw ModelStoreError.rangeNotHonoured(url: url.absoluteString)
                }
            case 200 where range.lowerBound == 0 && http.expectedContentLength == expected:
                break  // the range is the whole file
            case 200:
                bytes.task.cancel()
                throw ModelStoreError.rangeNotHonoured(url: url.absoluteString)
            default:
                bytes.task.cancel()
                try Self.check(http, url: url, accepting: [])
            }
            var buffer = [UInt8]()
            buffer.reserveCapacity(Int(expected))
            for try await byte in bytes {
                buffer.append(byte)
                if buffer.count > expected {
                    bytes.task.cancel()
                    break
                }
            }
            guard Int64(buffer.count) == expected else {
                throw ModelStoreError.unexpectedLength(
                    url: url.absoluteString, expected: expected, received: Int64(buffer.count))
            }
            return buffer
        }
    }

    public func readWhole(repo: String, commit: String, path: String) async throws -> Data {
        let url = try fileURL(repo: repo, commit: commit, path: path)
        return try await readAll(request(url))
    }
}

/// Keeps the `Range` and `User-Agent` headers across redirects, and drops the credentials when a
/// redirect leaves the endpoint host.
private final class RedirectDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    let endpointHost: String?

    init(endpointHost: String?) { self.endpointHost = endpointHost }

    func urlSession(
        _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void
    ) {
        var redirected = request
        let original = task.originalRequest
        for header in ["Range", "User-Agent"] {
            if let value = original?.value(forHTTPHeaderField: header) {
                redirected.setValue(value, forHTTPHeaderField: header)
            }
        }
        if redirected.url?.host != endpointHost {
            redirected.setValue(nil, forHTTPHeaderField: "Authorization")
        }
        completionHandler(redirected)
    }
}

// MARK: - Local directory

/// Reads a model stored in a local directory (for example a complete download), so that a slice
/// can be cut from local files with exactly the same code path.
public struct LocalDirectorySource: SliceSource {
    public var directory: URL
    /// The commit id reported for the directory.
    public var commit: String

    public init(directory: URL, commit: String = "local") {
        self.directory = directory
        self.commit = commit
    }

    public func resolveRevision(repo: String, revision: String) async throws -> String { commit }

    public func listFiles(repo: String, commit: String) async throws -> [RemoteFile] {
        let names = try FileManager.default.contentsOfDirectory(atPath: directory.path)
        return try names.compactMap { name in
            let url = directory.appendingPathComponent(name)
            let values = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            guard values.isRegularFile == true else { return nil }
            return RemoteFile(path: name, size: Int64(values.fileSize ?? 0))
        }
    }

    public func read(repo: String, commit: String, path: String, range: Range<Int64>) async throws -> [UInt8] {
        try Task.checkCancellation()
        let url = directory.appendingPathComponent(path)
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw ModelStoreError.io("cannot open \(url.path)") }
        defer { close(fd) }
        let count = Int(range.upperBound - range.lowerBound)
        var buffer = [UInt8](repeating: 0, count: count)
        var done = 0
        try buffer.withUnsafeMutableBytes { raw in
            while done < count {
                let n = pread(fd, raw.baseAddress! + done, count - done, off_t(range.lowerBound) + off_t(done))
                if n <= 0 { throw ModelStoreError.io("short read from \(url.path)") }
                done += n
            }
        }
        return buffer
    }

    public func readWhole(repo: String, commit: String, path: String) async throws -> Data {
        try Data(contentsOf: directory.appendingPathComponent(path))
    }
}
