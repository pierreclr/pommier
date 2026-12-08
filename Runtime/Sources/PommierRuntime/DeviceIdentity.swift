import Foundation
import PommierCore
import PommierMesh

#if os(macOS)
    import IOKit.ps
#elseif canImport(UIKit)
    import UIKit
#endif

/// This install's stable device id, display name and kind.
public enum DeviceIdentity {
    /// The id stored in Application Support, created on first use (8 random hex digits).
    public static func storedID() -> DeviceID {
        let fileManager = FileManager.default
        let folder = (fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())).appendingPathComponent("Pommier", isDirectory: true)
        let file = folder.appendingPathComponent("device-id")
        if let text = try? String(contentsOf: file, encoding: .utf8) {
            let id = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !id.isEmpty { return DeviceID(id) }
        }
        let prefix = LocalDevice.modelIdentifier.hasPrefix("iPad") ? "ipad" : "mac"
        let id = "\(prefix)-" + String(format: "%08x", UInt32.random(in: 0...UInt32.max))
        try? fileManager.createDirectory(at: folder, withIntermediateDirectories: true)
        try? id.write(to: file, atomically: true, encoding: .utf8)
        return DeviceID(id)
    }

    /// The name the owner gave this device.
    public static var defaultName: String {
        #if os(macOS)
            return Host.current().localizedName ?? ProcessInfo.processInfo.hostName
        #elseif canImport(UIKit)
            return MainActor.assumeIsolated { UIDevice.current.name }
        #else
            return ProcessInfo.processInfo.hostName
        #endif
    }

    public static var kind: DeviceKind {
        #if os(macOS)
            let guessed = LocalDevice.guessKind(modelIdentifier: LocalDevice.modelIdentifier)
            if guessed != .other { return guessed }
            // Apple silicon Macs report "MacNN,N": tell laptops by their battery.
            return hasBattery ? .macLaptop : .macDesktop
        #else
            return LocalDevice.guessKind(modelIdentifier: LocalDevice.modelIdentifier)
        #endif
    }

    #if os(macOS)
        private static var hasBattery: Bool { IOPowerSources.internalBatteryPresent }
    #endif
}

#if os(macOS)
    enum IOPowerSources {
        static var internalBatteryPresent: Bool {
            guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
                let list = IOPSCopyPowerSourcesList(info)?.takeRetainedValue() as? [CFTypeRef]
            else { return false }
            for source in list {
                if let description = IOPSGetPowerSourceDescription(info, source)?.takeUnretainedValue() as? [String: Any],
                    description[kIOPSTypeKey] as? String == kIOPSInternalBatteryType
                {
                    return true
                }
            }
            return false
        }
    }
#endif

/// Addresses of this device's network interfaces that peers may use.
public enum NetworkInterfaces {
    public static func addresses() -> [(interface: String, address: String)] {
        var result: [(String, String)] = []
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0 else { return result }
        defer { freeifaddrs(list) }
        var cursor = list
        while let entry = cursor {
            defer { cursor = entry.pointee.ifa_next }
            guard let address = entry.pointee.ifa_addr else { continue }
            let family = Int32(address.pointee.sa_family)
            guard family == AF_INET || family == AF_INET6 else { continue }
            let flags = Int32(entry.pointee.ifa_flags)
            guard flags & IFF_UP != 0, flags & IFF_LOOPBACK == 0 else { continue }
            // Ethernet, Wi-Fi, USB and Thunderbolt networking, and peer-to-peer Wi-Fi; VPN
            // tunnels and cellular are left out.
            let name = String(cString: entry.pointee.ifa_name)
            guard ["en", "awdl", "bridge"].contains(where: name.hasPrefix) else { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            if getnameinfo(address, socklen_t(address.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 {
                result.append((name, String(cString: host)))
            }
        }
        return result
    }
}

/// Formatting shared by status lines.
public enum Format {
    public static func gigabytes(_ bytes: Int) -> String { String(format: "%.2f GB", Double(bytes) / 1e9) }
    public static func gigabytes(_ bytes: UInt64) -> String { gigabytes(Int(bytes)) }
    public static func milliseconds(_ micros: UInt64) -> String { String(format: "%.1f ms", Double(micros) / 1000) }
    public static func milliseconds(_ value: Double) -> String { String(format: "%.1f ms", value) }
}
