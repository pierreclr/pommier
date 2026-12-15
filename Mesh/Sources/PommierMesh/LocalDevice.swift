import Foundation
import PommierCore

/// How much memory a device may lend to model weights.
///
/// The rule, from measurements on real devices:
/// - **iPadOS / iOS**: an app on a 12 GB iPad Air M4 (the OS reports about 11.9 GB) is killed
///   after about 10.2 GB of GPU memory, i.e. about 86 % of physical memory; about 8 to 9 GB is
///   safe. The maximum is **74 % of physical memory** (8.8 GB on that iPad, 1.4 GB below the
///   kill limit). The recommended default is the maximum: Pommier runs in the
///   foreground on an iPad, so no other app is competing for that memory.
/// - **macOS**: a 16 GB MacBook Air stays healthy with about 9 to 10 GB of weights and gets tight
///   at 11.6 GB, which still runs. The maximum keeps a reserve of **32.4 % of physical memory,
///   capped at 16 GiB** (11.6 GB on 16 GB, 17.4 GB on 24 GB, 112 GiB on 128 GiB). The
///   recommended default is **58 %** of physical memory (10.0 GB on 16 GB), at most the maximum.
///
/// Larger iPads and larger Macs were not measured: the same proportions are an extrapolation.
public enum LendableMemoryPolicy {
    public enum Platform: String, Sendable { case macOS, iPadOS }

    public static let iPadMaximumFraction = 0.74
    /// 32.4 % and not 32.5 %: on a 16 GB Mac the 23rd layer of the default model, with the runtime
    /// overhead, needs 11.607 GB; at 32.5 % the pair of a 16 GB Mac and a 12 GB iPad was refused for 10 MB.
    public static let macReserveFraction = 0.324
    public static let macReserveCapBytes: UInt64 = 16 << 30
    public static let macRecommendedFraction = 0.58

    /// Most memory the device can lend to weights, close to the edge that still works.
    public static func maximumBytes(physicalMemoryBytes: UInt64, platform: Platform) -> UInt64 {
        switch platform {
        case .iPadOS:
            return UInt64(Double(physicalMemoryBytes) * iPadMaximumFraction)
        case .macOS:
            let reserve = min(UInt64(Double(physicalMemoryBytes) * macReserveFraction), macReserveCapBytes)
            return physicalMemoryBytes - reserve
        }
    }

    /// A comfortable default to offer the owner, with room for other apps.
    public static func recommendedBytes(physicalMemoryBytes: UInt64, platform: Platform) -> UInt64 {
        let maximum = maximumBytes(physicalMemoryBytes: physicalMemoryBytes, platform: platform)
        switch platform {
        case .iPadOS:
            // The app only works in the foreground, so nothing else is using the iPad while it
            // lends: it offers all it can by default.
            return maximum
        case .macOS:
            return min(maximum, UInt64(Double(physicalMemoryBytes) * macRecommendedFraction))
        }
    }

    public static var current: Platform {
        #if os(macOS)
            return .macOS
        #else
            return .iPadOS
        #endif
    }
}

/// Builds this device's `DeviceInfo` from sysctl and ProcessInfo (no UIKit, works on macOS and iOS).
public enum LocalDevice {

    /// `DeviceInfo` of the device running this code.
    /// - Parameters:
    ///   - id: stable id of this install (generated and stored by the app).
    ///   - name: name chosen by the owner.
    ///   - kind: the app knows better (a Mac's hardware identifier does not tell laptop from
    ///     desktop); when `nil`, guessed from the identifier, `.other` if it cannot tell.
    ///   - chip: overrides the chip table, for devices it does not know yet.
    ///   - storageURL: volume where models are stored; defaults to the home directory.
    public static func info(
        id: DeviceID, name: String, kind: DeviceKind? = nil, chip: Chip? = nil, storageURL: URL? = nil
    ) -> DeviceInfo {
        let identifier = modelIdentifier
        let physical = ProcessInfo.processInfo.physicalMemory
        let resolvedChip = chip ?? ChipCatalog.chip(
            brandString: cpuBrandString, modelIdentifier: identifier,
            configuration: .init(physicalMemoryBytes: physical, cpuCoreCount: ProcessInfo.processInfo.processorCount))
        return DeviceInfo(
            id: id, name: name, kind: kind ?? guessKind(modelIdentifier: identifier),
            modelIdentifier: identifier, chip: resolvedChip, osVersion: osVersion,
            physicalMemoryBytes: physical,
            maxLendableMemoryBytes: LendableMemoryPolicy.maximumBytes(
                physicalMemoryBytes: physical, platform: LendableMemoryPolicy.current),
            freeDiskBytes: freeDiskBytes(at: storageURL))
    }

    /// Hardware identifier, e.g. "Mac17,3" or "iPad16,3".
    public static var modelIdentifier: String {
        #if os(macOS)
            return sysctlString("hw.model") ?? "unknown"
        #else
            if let simulated = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] {
                return simulated
            }
            return sysctlString("hw.machine") ?? "unknown"
        #endif
    }

    /// CPU brand string, e.g. "Apple M5"; `nil` where the OS does not report one.
    public static var cpuBrandString: String? {
        guard let value = sysctlString("machdep.cpu.brand_string"), !value.isEmpty else { return nil }
        return value
    }

    public static var osVersion: String {
        let version = ProcessInfo.processInfo.operatingSystemVersion
        #if os(macOS)
            let system = "macOS"
        #else
            let system = "iPadOS"
        #endif
        return "\(system) \(version.majorVersion).\(version.minorVersion).\(version.patchVersion)"
    }

    /// Free space for important data on the volume holding `url` (home directory by default).
    public static func freeDiskBytes(at url: URL? = nil) -> UInt64 {
        let target = url ?? URL(fileURLWithPath: NSHomeDirectory())
        let values = try? target.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return UInt64(max(0, values?.volumeAvailableCapacityForImportantUsage ?? 0))
    }

    public static func guessKind(modelIdentifier: String) -> DeviceKind {
        if modelIdentifier.hasPrefix("iPad") { return .iPad }
        if modelIdentifier.hasPrefix("iPhone") { return .phone }
        if modelIdentifier.hasPrefix("MacBook") { return .macLaptop }
        if ["Macmini", "MacPro", "iMac"].contains(where: modelIdentifier.hasPrefix) { return .macDesktop }
        return .other
    }

    static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0, size < 4096 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
        return String(cString: buffer)
    }
}

/// This device's addresses on the local network.
public enum LocalAddresses {
    /// IPv4 addresses of the Ethernet-like interfaces (`en*`: Wi-Fi and Ethernet), without
    /// loopback, link-local (169.254) and tunnel addresses.
    public static func ipv4() -> [String] {
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0, let first = list else { return [] }
        defer { freeifaddrs(list) }
        var found: [String] = []
        var cursor: UnsafeMutablePointer<ifaddrs>? = first
        while let entry = cursor {
            defer { cursor = entry.pointee.ifa_next }
            let flags = Int32(entry.pointee.ifa_flags)
            guard let address = entry.pointee.ifa_addr, address.pointee.sa_family == sa_family_t(AF_INET),
                flags & IFF_UP != 0, flags & IFF_LOOPBACK == 0,
                String(cString: entry.pointee.ifa_name).hasPrefix("en")
            else { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            guard getnameinfo(address, socklen_t(address.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0
            else { continue }
            let text = String(cString: host)
            if !text.hasPrefix("169.254."), !found.contains(text) { found.append(text) }
        }
        return found
    }
}
