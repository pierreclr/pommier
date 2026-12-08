import Foundation
import PommierCore

public enum MeshError: Error, Hashable, Sendable, CustomStringConvertible {
    /// No answer in time.
    case timeout(String)
    /// The connection to a device could not be opened.
    case connectionFailed(String)
    /// An open connection ended.
    case connectionClosed(String)
    /// A stage of the pipeline is gone or stopped answering.
    case stageUnavailable(device: DeviceID, detail: String)
    /// A peer refused us, or sent something we cannot accept.
    case refused(code: WireErrorCode, device: DeviceID, message: String)
    /// A stage reported an error while working.
    case remote(code: WireErrorCode, device: DeviceID, message: String)
    case protocolViolation(String)
    case notConnected
    case notReady(String)
    /// The origin is already running a call: calls must not overlap.
    case busy
    case shutDown

    public var description: String {
        switch self {
        case .timeout(let what): return "timed out: \(what)"
        case .connectionFailed(let what): return "connection failed: \(what)"
        case .connectionClosed(let what): return "connection closed: \(what)"
        case .stageUnavailable(let device, let detail): return "device \(device) is unavailable: \(detail)"
        case .refused(let code, let device, let message): return "refused by \(device) (\(code)): \(message)"
        case .remote(let code, let device, let message): return "error on \(device) (\(code)): \(message)"
        case .protocolViolation(let what): return "protocol violation: \(what)"
        case .notConnected: return "not connected"
        case .notReady(let what): return "not ready: \(what)"
        case .busy: return "another call is in progress"
        case .shutDown: return "shut down"
        }
    }
}
