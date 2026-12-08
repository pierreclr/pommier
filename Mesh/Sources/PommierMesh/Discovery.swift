import Foundation
import Network
import PommierCore

/// What a device announces over Bonjour: a `_pommier._tcp` service whose TXT record carries
/// its id, name, kind and protocol version. Nothing here is authenticated.
public struct ServiceAdvertisement: Hashable, Sendable {
    public static let serviceType = "_pommier._tcp"

    public var device: DeviceID
    public var name: String
    public var kind: DeviceKind
    public var protocolVersion: UInt16

    public init(device: DeviceID, name: String, kind: DeviceKind, protocolVersion: UInt16 = WireProtocol.version) {
        self.device = device
        self.name = name
        self.kind = kind
        self.protocolVersion = protocolVersion
    }

    /// Bonjour instance name: the device id, unique and stable (the display name is in the TXT).
    public var serviceName: String { Self.truncated(device.rawValue, to: 63) }

    public var txtEntries: [String: String] {
        ["id": Self.truncated(device.rawValue, to: 200), "name": Self.truncated(name, to: 200),
         "kind": kind.rawValue, "pv": String(protocolVersion)]
    }

    public func txtRecord() -> NWTXTRecord { NWTXTRecord(txtEntries) }

    /// Parses TXT entries; `nil` when the id or protocol version is missing or malformed.
    public init?(txtEntries entries: [String: String]) {
        guard let id = entries["id"], !id.isEmpty, let pv = entries["pv"].flatMap(UInt16.init) else { return nil }
        self.init(
            device: DeviceID(id), name: entries["name"] ?? id,
            kind: entries["kind"].flatMap(DeviceKind.init(rawValue:)) ?? .other, protocolVersion: pv)
    }

    /// Cuts to at most `limit` UTF-8 bytes without splitting a character.
    static func truncated(_ text: String, to limit: Int) -> String {
        var result = text
        while result.utf8.count > limit { result.removeLast() }
        return result
    }
}

/// A device seen on the network. Summary only: chip and memory come later, from the device
/// itself, once it is a member.
public struct DiscoveredPeer: Hashable, Sendable {
    public var advertisement: ServiceAdvertisement
    public var serviceName: String
    public var endpoint: NWEndpoint
    public var id: DeviceID { advertisement.device }
    public var isCompatible: Bool { advertisement.protocolVersion == WireProtocol.version }
    /// Address to put in a route: the Bonjour name, resolved by whoever connects.
    public var address: StageAddress {
        if case .service(let name, let type, let domain, _) = endpoint {
            return .service(name: name, type: type, domain: domain)
        }
        return .service(named: serviceName)
    }
}

/// Browses for `_pommier._tcp` services and yields the current list of peers on each change.
public final class MeshBrowser: @unchecked Sendable {
    private let browser: NWBrowser
    private let queue = DispatchQueue(label: "pommier.browser")
    private let excluded: DeviceID?

    /// - Parameters:
    ///   - excluding: this device's id, so it does not see itself.
    ///   - peerToPeer: also browse over peer-to-peer Wi-Fi (on by default).
    public init(excluding: DeviceID? = nil, peerToPeer: Bool = true) {
        let parameters = NWParameters()
        parameters.includePeerToPeer = peerToPeer
        browser = NWBrowser(
            for: .bonjourWithTXTRecord(type: ServiceAdvertisement.serviceType, domain: nil), using: parameters)
        excluded = excluding
    }

    /// Starts browsing. The stream ends when `stop()` is called or browsing fails.
    public func peers() -> AsyncStream<[DiscoveredPeer]> {
        AsyncStream { continuation in
            browser.browseResultsChangedHandler = { [excluded] results, _ in
                var peers: [DiscoveredPeer] = []
                for result in results {
                    guard case .bonjour(let txt) = result.metadata,
                        let advertisement = ServiceAdvertisement(txtEntries: txt.dictionary),
                        advertisement.device != excluded
                    else { continue }
                    var name = advertisement.serviceName
                    if case .service(let serviceName, _, _, _) = result.endpoint { name = serviceName }
                    peers.append(DiscoveredPeer(advertisement: advertisement, serviceName: name, endpoint: result.endpoint))
                }
                // One entry per device (a device may appear on several interfaces).
                var seen = Set<DeviceID>()
                peers = peers.sorted { $0.id.rawValue < $1.id.rawValue }.filter { seen.insert($0.id).inserted }
                continuation.yield(peers)
            }
            browser.stateUpdateHandler = { state in
                switch state {
                case .failed, .cancelled: continuation.finish()
                default: break
                }
            }
            continuation.onTermination = { [browser] _ in browser.cancel() }
            browser.start(queue: queue)
        }
    }

    public func stop() { browser.cancel() }
}
