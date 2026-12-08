import Foundation
import PommierCore

// SECURITY SEAM — READ THIS BEFORE SHIPPING.
//
// There is NO encryption and NO authentication in this package yet. Every connection is
// plaintext TCP on the local network. The device id a peer claims in its hello is taken at its
// word: anyone on the same network who knows (or sniffs) a member's id can claim it, read the
// hidden states and tokens passing by, and inject their own. Pairing and encryption are being
// designed separately and must plug in here:
//
//   - `PeerAuthorizer` is the ONE place deciding whether a device id may talk to us, called by a
//     node when a hello arrives (inbound) and by a node or the origin before using a downstream
//     device (outbound). Today it only compares the CLAIMED id with a member list.
//   - `MeshTransport.parameters(tuning:)` is the one place building connection parameters; TLS
//     (or another channel security) would be configured there, so the claimed id can be bound to
//     a verified key.

public enum PeerDirection: Sendable {
    /// A peer connected to us and claims this id.
    case inbound
    /// We are about to connect to this device.
    case outbound
}

/// Decides whether a device may be part of our pipeline.
public protocol PeerAuthorizer: Sendable {
    /// `true` to allow. The id is CLAIMED by the peer and not verified (see the seam note above).
    func authorize(_ device: DeviceID, direction: PeerDirection) -> Bool
}

/// Allows only the ids of a member list; denies everything else.
public final class MemberListAuthorizer: PeerAuthorizer, @unchecked Sendable {
    private let lock = NSLock()
    private var members: Set<DeviceID>

    public init(members: Set<DeviceID>) { self.members = members }

    /// Replace the list, e.g. when a member is added or removed.
    public func update(members: Set<DeviceID>) {
        lock.lock()
        self.members = members
        lock.unlock()
    }

    public func authorize(_ device: DeviceID, direction: PeerDirection) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return members.contains(device)
    }
}
