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

    /// `port` when nothing answers on it, else 0 (any port; a second instance on one machine).
    ///
    /// The test is a connection to the port on this machine, not a trial bind: right after an
    /// instance quits, a trial bind keeps failing for a long time (more than fifteen seconds
    /// seen on a Mac) although nothing listens any more, and a relaunch then drifted to a
    /// random port that the other devices did not know. Waits up to `patience` seconds for an
    /// instance that is still quitting.
    public static func ifFree(_ port: UInt16, patience: TimeInterval = 5) -> UInt16 {
        let deadline = Date().addingTimeInterval(patience)
        while true {
            if !isServed(port) { return port }
            if Date() >= deadline { return 0 }
            Thread.sleep(forTimeInterval: 0.25)
        }
    }

    /// Whether something on this machine accepts connections on `port`.
    public static func isServed(_ port: UInt16) -> Bool {
        let descriptor = socket(AF_INET, SOCK_STREAM, 0)
        guard descriptor >= 0 else { return false }
        defer { close(descriptor) }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        address.sin_addr = in_addr(s_addr: UInt32(0x7F00_0001).bigEndian)
        let connected = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(descriptor, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        return connected == 0
    }
}
