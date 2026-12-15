import Foundation

/// What the development logs say about this device, from public interfaces only.
public enum DeviceFacts {
    /// Model identifier, cores by performance level, memory, thermal state and low power mode.
    public static func describe() -> String {
        func number(_ name: String) -> Int {
            var value: Int64 = 0
            var size = MemoryLayout<Int64>.size
            return sysctlbyname(name, &value, &size, nil, 0) == 0 ? Int(value) : -1
        }
        func text(_ name: String) -> String {
            var size = 0
            sysctlbyname(name, nil, &size, nil, 0)
            var buffer = [CChar](repeating: 0, count: max(size, 1))
            sysctlbyname(name, &buffer, &size, nil, 0)
            return String(cString: buffer)
        }
        let info = ProcessInfo.processInfo
        return "machine \(text("hw.machine")) cores \(number("hw.perflevel0.physicalcpu"))P+\(number("hw.perflevel1.physicalcpu"))E"
            + " memory \(info.physicalMemory / 1_048_576) MB thermal \(info.thermalState.rawValue)"
            + " lowPower \(info.isLowPowerModeEnabled)"
    }
}
