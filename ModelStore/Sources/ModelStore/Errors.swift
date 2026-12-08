import Foundation

public enum ModelStoreError: Error, LocalizedError, Equatable {
    case invalidRequest(String)
    case invalidJSON(String)
    case invalidSafetensors(file: String, reason: String)
    case duplicateTensor(String)
    case missingFile(String)
    case httpStatus(Int, url: String)
    case rangeNotHonoured(url: String)
    case unexpectedLength(url: String, expected: Int64, received: Int64)
    case destinationExists(String)
    case insufficientDiskSpace(required: Int64, available: Int64)
    case verificationFailed(String)
    case io(String)
    case notAnInstalledSlice(String)
    /// The repository is not one of the supported models, or no longer matches its entry.
    case unsupportedModel(repo: String, reasons: [String])
    /// The network cannot be reached.
    case offline(String)
    /// The server asked to slow down (HTTP 429), with its `Retry-After` in seconds when given.
    case rateLimited(retryAfterSeconds: Int?)

    public var errorDescription: String? {
        switch self {
        case .invalidRequest(let reason): return "Invalid slice request: \(reason)"
        case .invalidJSON(let reason): return "Invalid JSON: \(reason)"
        case .invalidSafetensors(let file, let reason): return "Invalid safetensors file \(file): \(reason)"
        case .duplicateTensor(let name): return "Tensor \(name) appears in more than one shard"
        case .missingFile(let name): return "The repository has no file named \(name)"
        case .httpStatus(let status, let url): return "HTTP \(status) for \(url)"
        case .rangeNotHonoured(let url): return "The server ignored the byte range requested from \(url)"
        case .unexpectedLength(let url, let expected, let received):
            return "Expected \(expected) bytes from \(url), received \(received)"
        case .destinationExists(let path): return "A slice is already installed at \(path)"
        case .insufficientDiskSpace(let required, let available):
            return "Not enough free disk space: \(required) bytes needed, \(available) available"
        case .verificationFailed(let reason): return "Verification failed: \(reason)"
        case .io(let reason): return "File error: \(reason)"
        case .notAnInstalledSlice(let path): return "\(path) is not an installed slice"
        case .unsupportedModel(let repo, let reasons):
            return "\(repo) is not a supported model: " + reasons.joined(separator: "; ")
        case .offline(let reason): return "The network is unreachable: \(reason)"
        case .rateLimited(let seconds):
            return "Hugging Face is rate limiting requests"
                + (seconds.map { "; retry in \($0) seconds" } ?? "; retry later")
        }
    }
}
