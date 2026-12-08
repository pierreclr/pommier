import Foundation
import Network
import PommierCore
import PommierMesh

/// A device found over Bonjour, with the details `pommier discover` shows.
public struct ScannedDevice: Sendable {
    public var advertisement: ServiceAdvertisement
    /// Bonjour instance name (the device id).
    public var serviceName: String
    /// Interfaces the service was seen on, e.g. "en0", "awdl0".
    public var interfaces: [String]
    /// Resolved addresses, "host:port" (IPv6 with its zone).
    public var addresses: [String]
    /// Seen over peer-to-peer Wi-Fi (AWDL).
    public var overPeerToPeer: Bool { interfaces.contains { $0.hasPrefix("awdl") || $0.hasPrefix("llw") } }
    public var id: DeviceID { advertisement.device }
    public var address: StageAddress { .service(named: serviceName) }
}

/// Browses `_pommier._tcp` for a while and resolves what it finds. Unlike `MeshBrowser`, it keeps
/// each interface a service was seen on, to tell peer-to-peer from infrastructure Wi-Fi.
public enum DeviceScanner {
    public static func scan(seconds: TimeInterval, peerToPeer: Bool = true, resolve: Bool = true) async -> [ScannedDevice] {
        let parameters = NWParameters()
        parameters.includePeerToPeer = peerToPeer
        let browser = NWBrowser(
            for: .bonjourWithTXTRecord(type: ServiceAdvertisement.serviceType, domain: nil), using: parameters)
        let queue = DispatchQueue(label: "pommier.scanner")
        let box = ResultBox()
        browser.browseResultsChangedHandler = { results, _ in box.set(Array(results)) }
        browser.start(queue: queue)
        try? await Task.sleep(nanoseconds: UInt64(seconds * 1e9))
        browser.cancel()

        var devices: [DeviceID: ScannedDevice] = [:]
        var endpoints: [DeviceID: [(NWEndpoint, NWInterface?)]] = [:]
        for result in box.get() {
            guard case .bonjour(let txt) = result.metadata,
                let advertisement = ServiceAdvertisement(txtEntries: txt.dictionary)
            else { continue }
            var serviceName = advertisement.serviceName
            if case .service(let name, _, _, _) = result.endpoint { serviceName = name }
            var device = devices[advertisement.device]
                ?? ScannedDevice(advertisement: advertisement, serviceName: serviceName, interfaces: [], addresses: [])
            let names = result.interfaces.map(\.name)
            for name in names where !device.interfaces.contains(name) { device.interfaces.append(name) }
            devices[advertisement.device] = device
            let interfaces: [NWInterface?] = result.interfaces.isEmpty ? [nil] : result.interfaces
            for interface in interfaces { endpoints[advertisement.device, default: []].append((result.endpoint, interface)) }
        }
        if resolve {
            for (id, list) in endpoints {
                for (endpoint, interface) in list {
                    if let address = await Self.resolve(endpoint, interface: interface, peerToPeer: peerToPeer),
                        !(devices[id]?.addresses.contains(address) ?? true)
                    {
                        devices[id]?.addresses.append(address)
                    }
                }
            }
        }
        return devices.values.sorted { $0.id.rawValue < $1.id.rawValue }
    }

    /// Finds a device by id or display name (case-insensitive).
    public static func find(_ text: String, seconds: TimeInterval, peerToPeer: Bool) async -> ScannedDevice? {
        let deadline = Date().addingTimeInterval(seconds)
        var waited = min(1.5, seconds)
        while true {
            let devices = await scan(seconds: waited, peerToPeer: peerToPeer, resolve: false)
            if let match = devices.first(where: {
                $0.id.rawValue == text || $0.advertisement.name.caseInsensitiveCompare(text) == .orderedSame
            }) {
                return match
            }
            if Date() >= deadline { return nil }
            waited = min(2, max(0.5, deadline.timeIntervalSinceNow))
        }
    }

    /// Opens a TCP connection to the service on `interface` just long enough to learn the
    /// address it resolves to. The node drops it after its handshake timeout.
    static func resolve(_ endpoint: NWEndpoint, interface: NWInterface?, peerToPeer: Bool) async -> String? {
        let parameters = NWParameters.tcp
        parameters.includePeerToPeer = peerToPeer
        if let interface { parameters.requiredInterface = interface }
        let connection = NWConnection(to: endpoint, using: parameters)
        let queue = DispatchQueue(label: "pommier.scanner.resolve")
        return await withCheckedContinuation { (continuation: CheckedContinuation<String?, Never>) in
            let once = OnceFlag()
            let finish: @Sendable (String?) -> Void = { value in
                guard once.take() else { return }
                connection.cancel()
                continuation.resume(returning: value)
            }
            connection.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    if case .hostPort(let host, let port) = connection.currentPath?.remoteEndpoint {
                        finish(Self.text(host: host, port: port.rawValue))
                    } else {
                        finish(nil)
                    }
                case .failed, .cancelled, .waiting:
                    finish(nil)
                default: break
                }
            }
            connection.start(queue: queue)
            queue.asyncAfter(deadline: .now() + 3) { finish(nil) }
        }
    }

    static func text(host: NWEndpoint.Host, port: UInt16) -> String {
        switch host {
        case .ipv6(let address):
            var text = "\(address)"
            if let interface = address.interface, !text.contains("%") { text += "%\(interface.name)" }
            return "[\(text)]:\(port)"
        case .ipv4(let address):
            let text = "\(address)"
            return "\(text.split(separator: "%").first.map(String.init) ?? text):\(port)"
        case .name(let name, _): return "\(name):\(port)"
        @unknown default: return "\(host):\(port)"
        }
    }
}

private final class ResultBox: @unchecked Sendable {
    private let lock = NSLock()
    private var results: [NWBrowser.Result] = []
    func set(_ value: [NWBrowser.Result]) { lock.lock(); results = value; lock.unlock() }
    func get() -> [NWBrowser.Result] { lock.lock(); defer { lock.unlock() }; return results }
}

final class OnceFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false
    func take() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if done { return false }
        done = true
        return true
    }
}
