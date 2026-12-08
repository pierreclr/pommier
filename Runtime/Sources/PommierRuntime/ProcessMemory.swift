import Darwin
import Foundation
import PommierEngine

/// Memory this process really holds. MLX's own "active memory" counts the memory-mapped,
/// on-disk lookup table of some models as active, which overstates it by gigabytes; the
/// physical footprint is what the system charges the process for.
public enum ProcessMemory {
    public struct Figures: Sendable {
        public var footprintBytes: Int
        public var peakFootprintBytes: Int
    }

    public static func current() -> Figures {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return Figures(footprintBytes: 0, peakFootprintBytes: 0) }
        return Figures(
            footprintBytes: Int(info.phys_footprint), peakFootprintBytes: Int(info.ledger_phys_footprint_peak))
    }

    /// Returns MLX's cached buffers to the system, after a stage or a session is unloaded.
    public static func releaseCachedBuffers() {
        EngineMemory.releaseCachedBuffers()
    }

    /// "footprint 1.62 GB (peak 1.70 GB)".
    public static var summary: String {
        let figures = current()
        return "footprint \(Format.gigabytes(figures.footprintBytes)) (peak \(Format.gigabytes(figures.peakFootprintBytes)))"
    }
}
