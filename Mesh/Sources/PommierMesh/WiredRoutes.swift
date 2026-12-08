import Foundation
import Network

/// Cabled interfaces on which peers' Bonjour services are visible.
///
/// A connection to a Bonjour service with no interface named goes over Wi-Fi even when a cable
/// joins the two devices: the USB-C or Thunderbolt link only carries link-local addresses, so
/// the system never picks it by itself. Naming the interface in the endpoint does use the
/// cable. This registry remembers, per service, the cabled interface it was last seen on;
/// `MeshTransport.endpoint` and the control transport read it.
///
/// `refresh` browses for about a second. Call it before opening connections (measuring paths,
/// loading a stage), not while a model is generating: browsing disturbs Wi-Fi latency.
public final class WiredRoutes: @unchecked Sendable {
    public static let shared = WiredRoutes()

    private let lock = NSLock()
    private var routes: [String: NWInterface] = [:]

    private static func key(_ name: String, _ type: String) -> String {
        name + "|" + type.trimmingCharacters(in: CharacterSet(charactersIn: "."))
    }

    /// The cabled interface `name` was last seen on, if any.
    public func interface(name: String, type: String) -> NWInterface? {
        lock.lock()
        defer { lock.unlock() }
        return routes[Self.key(name, type)]
    }

    /// Browses `types` and replaces what is known about them. Returns "service over interface"
    /// lines for the log.
    @discardableResult
    public func refresh(types: [String], seconds: TimeInterval = 1.0) async -> [String] {
        let found = Found()
        var browsers: [NWBrowser] = []
        for type in types {
            let parameters = NWParameters()
            parameters.includePeerToPeer = false
            let browser = NWBrowser(for: .bonjour(type: type, domain: nil), using: parameters)
            browser.browseResultsChangedHandler = { results, _ in
                for result in results {
                    guard case .service(let name, _, _, _) = result.endpoint,
                        let cable = result.interfaces.first(where: { $0.type == .wiredEthernet })
                    else { continue }
                    found.set(Self.key(name, type), cable)
                }
            }
            browser.start(queue: .global(qos: .userInitiated))
            browsers.append(browser)
        }
        try? await Task.sleep(nanoseconds: UInt64(seconds * 1e9))
        for browser in browsers { browser.cancel() }
        let fresh = found.get()
        replace(types: types, with: fresh)
        return fresh.map { "\($0.key.replacingOccurrences(of: "|", with: " ")) over \($0.value.name)" }.sorted()
    }

    private func replace(types: [String], with fresh: [String: NWInterface]) {
        let suffixes = types.map { "|" + $0.trimmingCharacters(in: CharacterSet(charactersIn: ".")) }
        lock.lock()
        defer { lock.unlock() }
        routes = routes.filter { entry in !suffixes.contains { entry.key.hasSuffix($0) } }
        routes.merge(fresh) { _, new in new }
    }

    private final class Found: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [String: NWInterface] = [:]
        func set(_ key: String, _ value: NWInterface) {
            lock.lock()
            values[key] = value
            lock.unlock()
        }
        func get() -> [String: NWInterface] {
            lock.lock()
            defer { lock.unlock() }
            return values
        }
    }
}
