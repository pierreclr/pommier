import Foundation

/// Pommier's usual ports, used whenever they are free.
///
/// A listener on a random port changes port at every launch. A device whose Bonjour cache
/// still holds the previous port then fails to connect over Wi-Fi, and only the direct
/// wireless link (which resolves afresh) works: seen on a real orchard, where a stale record
/// survived for more than twenty minutes. With a stable port a stale record is still right.
public enum PreferredPort {
    public static let control: UInt16 = 11436
    public static let stage: UInt16 = 11437

    /// `port` when nothing listens on it, else 0 (any port; a second instance on one machine).
    ///
    /// Waits up to `patience` seconds for it: an instance that was just quit can hold the port
    /// for a moment, and a relaunch must not drift to a random port for that.
    public static func ifFree(_ port: UInt16, patience: TimeInterval = 3) -> UInt16 {
        let deadline = Date().addingTimeInterval(patience)
        while true {
            if probe(port) != 0 { return port }
            if Date() >= deadline { return 0 }
            Thread.sleep(forTimeInterval: 0.25)
        }
    }

    private static func probe(_ port: UInt16) -> UInt16 {
        let descriptor = socket(AF_INET6, SOCK_STREAM, 0)
        guard descriptor >= 0 else { return 0 }
        defer { close(descriptor) }
        var yes: Int32 = 1
        setsockopt(descriptor, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        var address = sockaddr_in6()
        address.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
        address.sin6_family = sa_family_t(AF_INET6)
        address.sin6_port = port.bigEndian
        address.sin6_addr = in6addr_any
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(descriptor, $0, socklen_t(MemoryLayout<sockaddr_in6>.size)) }
        }
        return bound == 0 ? port : 0
    }
}
