import Foundation

/// An error returned to the client, in OpenAI's shape:
/// `{"error":{"message":...,"type":...,"param":...,"code":...}}`.
public struct APIError: Error, Equatable, Sendable {
    public var status: Int
    public var type: String
    public var code: String?
    public var message: String
    public var param: String?
    public var headers: [String: String] = [:]

    public init(status: Int, type: String, code: String?, message: String, param: String? = nil) {
        self.status = status
        self.type = type
        self.code = code
        self.message = message
        self.param = param
    }

    public var json: JSONValue {
        .object([
            ("error", .object([
                ("message", .string(message)),
                ("type", .string(type)),
                ("param", param.map(JSONValue.string) ?? .null),
                ("code", code.map(JSONValue.string) ?? .null),
            ])),
        ])
    }

    static func invalidRequest(_ message: String, param: String? = nil, code: String? = nil) -> APIError {
        APIError(status: 400, type: "invalid_request_error", code: code, message: message, param: param)
    }

    static func unsupported(_ param: String, _ message: String) -> APIError {
        APIError(status: 400, type: "invalid_request_error", code: "unsupported_parameter", message: message, param: param)
    }

    static func notFound(_ message: String, code: String = "not_found") -> APIError {
        APIError(status: 404, type: "not_found_error", code: code, message: message)
    }

    static func server(_ message: String) -> APIError {
        APIError(status: 500, type: "server_error", code: "internal_error", message: message)
    }

    static func busy(retryAfter: Int) -> APIError {
        var error = APIError(
            status: 429,
            type: "rate_limit_error",
            code: "server_busy",
            message: "The model is busy with other requests and the waiting line is full. Retry in \(retryAfter) s."
        )
        error.headers["Retry-After"] = String(retryAfter)
        return error
    }

    static let unauthorized: APIError = {
        var error = APIError(
            status: 401,
            type: "authentication_error",
            code: "invalid_api_key",
            message: "Missing or invalid API key. Send it as 'Authorization: Bearer <key>'."
        )
        error.headers["WWW-Authenticate"] = "Bearer"
        return error
    }()
}
