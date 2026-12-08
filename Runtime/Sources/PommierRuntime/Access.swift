import Foundation
import PommierCore
import PommierMesh

/// One-line reminder printed at startup until pairing and encryption exist (see
/// `Mesh/Sources/PommierMesh/PeerAuthorizer.swift`).
public let plaintextWarning =
    "warning: links are plaintext TCP and device ids are not authenticated; use only on a network you trust"

/// Allows every device. For a private network during development only.
public struct AllowAnyAuthorizer: PeerAuthorizer {
    public init() {}
    public func authorize(_ device: DeviceID, direction: PeerDirection) -> Bool { true }
}

/// Who a node accepts.
public enum AccessPolicy: Sendable, Equatable {
    case anyDevice
    /// Only these ids; an empty list refuses everyone.
    case members(Set<DeviceID>)

    public var authorizer: PeerAuthorizer {
        switch self {
        case .anyDevice: return AllowAnyAuthorizer()
        case .members(let ids): return MemberListAuthorizer(members: ids)
        }
    }

    public var summary: String {
        switch self {
        case .anyDevice:
            return "access: any device may connect (--allow-any)"
        case .members(let ids) where ids.isEmpty:
            return "access: this node refuses every device (no --members list and no --allow-any)"
        case .members(let ids):
            return "access: members only: " + ids.map(\.rawValue).sorted().joined(separator: ", ")
                + " (the upstream device and the next stage must both be listed)"
        }
    }
}

/// Reports every authorization decision as a status line: the only place a node learns that a
/// peer said hello, since the mesh does not expose connection events.
final class ReportingAuthorizer: PeerAuthorizer, @unchecked Sendable {
    private let base: PeerAuthorizer
    private let report: @Sendable (String) -> Void

    init(_ base: PeerAuthorizer, report: @escaping @Sendable (String) -> Void) {
        self.base = base
        self.report = report
    }

    func authorize(_ device: DeviceID, direction: PeerDirection) -> Bool {
        let allowed = base.authorize(device, direction: direction)
        switch (direction, allowed) {
        case (.inbound, true): report("peer \(device) connected")
        case (.inbound, false): report("refused peer \(device): not a member")
        case (.outbound, true): report("connecting to next stage \(device)")
        case (.outbound, false): report("refused to forward to \(device): not a member")
        }
        return allowed
    }
}
