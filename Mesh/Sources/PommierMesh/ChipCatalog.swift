import Foundation
import PommierCore

/// Table of Apple chips, built from `docs/research/apple-chips-2026-12.md`.
///
/// Only figures that document marks as verified on an Apple page, or clearly as a secondary
/// source, are used. Everything else stays `nil`. When a figure depends on the configuration
/// (memory size, CPU core count), the rule the document gives is encoded in `resolve`; when the
/// configuration cannot be told apart, the figure stays `nil`.
public enum ChipCatalog {

    /// Chip family and tier, parsed from a name such as "Apple M3 Max" or "Apple A18 Pro".
    public struct ChipName: Hashable, Sendable {
        public enum Series: String, Sendable { case m = "M", a = "A" }
        public enum Tier: String, Sendable, CaseIterable { case base = "", pro = "Pro", max = "Max", ultra = "Ultra" }
        public var series: Series
        public var generation: Int
        public var tier: Tier

        public init(series: Series, generation: Int, tier: Tier) {
            self.series = series
            self.generation = generation
            self.tier = tier
        }

        /// Marketing name, e.g. "Apple M5 Pro".
        public var marketingName: String {
            let base = "Apple \(series.rawValue)\(generation)"
            return tier == .base ? base : "\(base) \(tier.rawValue)"
        }

        /// Parses "Apple M3 Max", "M3 Max", "Apple A18 Pro", "Apple A15 Bionic" (case-insensitive).
        public init?(parsing text: String) {
            var words = text.split(whereSeparator: { $0 == " " || $0 == "\t" }).map(String.init)
            if let first = words.first, first.lowercased() == "apple" { words.removeFirst() }
            guard let head = words.first, head.count >= 2 else { return nil }
            let letter = head.prefix(1).uppercased()
            guard let series = Series(rawValue: letter),
                let generation = Int(head.dropFirst()), generation > 0
            else { return nil }
            var tier = Tier.base
            if words.count >= 2 {
                let word = words[1].lowercased()
                if let match = Tier.allCases.first(where: { $0 != .base && $0.rawValue.lowercased() == word }) {
                    tier = match
                } else if word != "bionic" {
                    return nil
                }
            }
            // A-series chips only come in base and Pro tiers.
            if series == .a && (tier == .max || tier == .ultra) { return nil }
            self.init(series: series, generation: generation, tier: tier)
        }
    }

    /// Facts about the device that some rules need. Unknown facts stay `nil`.
    public struct Configuration: Hashable, Sendable {
        /// Physical memory as reported by the OS.
        public var physicalMemoryBytes: UInt64?
        /// Total CPU core count (Apple silicon has one thread per core).
        public var cpuCoreCount: Int?

        public init(physicalMemoryBytes: UInt64? = nil, cpuCoreCount: Int? = nil) {
            self.physicalMemoryBytes = physicalMemoryBytes
            self.cpuCoreCount = cpuCoreCount
        }

        /// Memory in whole GiB, the unit configurations are sold in ("36 GB" is 36 GiB).
        var memoryGiB: Int? {
            physicalMemoryBytes.map { Int((Double($0) / Double(1 << 30)).rounded()) }
        }
    }

    /// The chip for this device. The CPU brand string wins when it names a known chip (macOS
    /// reports e.g. "Apple M5"); otherwise the hardware identifier is looked up (iPadOS).
    /// Unknown chips get a `Chip` with no figures that does not lend compute.
    public static func chip(
        brandString: String?, modelIdentifier: String?, configuration: Configuration = .init()
    ) -> Chip {
        if let brandString, let name = ChipName(parsing: brandString) {
            return resolve(name, configuration: configuration)
        }
        if let modelIdentifier, let name = chipName(forModelIdentifier: modelIdentifier) {
            return resolve(name, configuration: configuration)
        }
        let label = brandString ?? modelIdentifier ?? "unknown"
        return Chip(name: "Unknown chip (\(label))", canLendCompute: false)
    }

    /// Chip names of iPad hardware identifiers. iPadOS does not report a CPU brand string, so
    /// identifiers are the only way to tell the chip there.
    ///
    /// These identifiers are NOT in `docs/research/apple-chips-2026-12.md`: they come from public identifier lists
    /// and are unverified here. Identifiers missing from this table (for example the 2026 iPad Air
    /// with M4) yield an unknown chip; the app can pass the chip explicitly to `LocalDevice`.
    public static let iPadIdentifiers: [String: ChipName] = {
        var table: [String: ChipName] = [:]
        func add(_ prefix: String, _ numbers: ClosedRange<Int>, _ name: ChipName) {
            for number in numbers { table["\(prefix),\(number)"] = name }
        }
        let m1 = ChipName(series: .m, generation: 1, tier: .base)
        let m2 = ChipName(series: .m, generation: 2, tier: .base)
        let m3 = ChipName(series: .m, generation: 3, tier: .base)
        let m4 = ChipName(series: .m, generation: 4, tier: .base)
        add("iPad13", 4...11, m1)  // iPad Pro 11" (3rd gen) and 12.9" (5th gen), 2021
        add("iPad13", 16...17, m1)  // iPad Air (5th gen), 2022
        add("iPad14", 3...6, m2)  // iPad Pro 2022
        add("iPad14", 8...11, m2)  // iPad Air 11" and 13", 2024
        add("iPad15", 3...6, m3)  // iPad Air 11" and 13", 2025
        add("iPad16", 3...6, m4)  // iPad Pro 11" and 13", 2024
        // iPad Air 11" and 13" with M4, 2026. iPad16,8 is the identifier the iPad Air M4 used for
        // the measurements reports; 16,9 to 16,11 follow the usual Wi-Fi / cellular, 11" / 13"
        // numbering and are unverified.
        add("iPad16", 8...11, m4)
        // iPad Pro 11" and 13" with M5, 2025: from public identifier lists, unverified.
        add("iPad17", 1...4, ChipName(series: .m, generation: 5, tier: .base))
        add("iPad16", 1...2, ChipName(series: .a, generation: 17, tier: .pro))  // iPad mini (A17 Pro)
        add("iPad15", 7...8, ChipName(series: .a, generation: 16, tier: .base))  // iPad (A16)
        return table
    }()

    public static func chipName(forModelIdentifier identifier: String) -> ChipName? {
        iPadIdentifiers[identifier]
    }

    /// Figures for one chip, with the configuration rules of `docs/research/apple-chips-2026-12.md`.
    public static func resolve(_ name: ChipName, configuration: Configuration = .init()) -> Chip {
        let memory = configuration.memoryGiB
        let cores = configuration.cpuCoreCount
        var bandwidth: Double?
        var gpu: Int?
        var accelerators = false

        switch (name.series, name.generation, name.tier) {
        // M1. Apple publishes no bandwidth for the base M1: 68 GB/s is a secondary figure.
        case (.m, 1, .base): bandwidth = 68  // 7 or 8 GPU cores: not distinguishable
        case (.m, 1, .pro): bandwidth = 200  // 14 or 16 GPU cores
        case (.m, 1, .max): bandwidth = 400  // 24 or 32 GPU cores
        case (.m, 1, .ultra): bandwidth = 800  // 64 [verified] vs 48 [secondary]: left nil
        // M2
        case (.m, 2, .base): bandwidth = 100  // 8 or 10 GPU cores
        case (.m, 2, .pro): bandwidth = 200  // 16 or 19
        case (.m, 2, .max):
            bandwidth = 400
            if memory == 96 { gpu = 38 }  // "96 GB only with 38 GPU cores"
        case (.m, 2, .ultra): bandwidth = 800  // 60 or 76
        // M3
        case (.m, 3, .base): bandwidth = 100  // 8 or 10 (Mac), 9 (iPad Air): not distinguishable
        case (.m, 3, .pro): bandwidth = 150  // 14 or 18
        case (.m, 3, .max):
            // Two versions: 14-core CPU / 30-core GPU (36–96 GB) and 16-core CPU / 40-core GPU
            // (48–128 GB); bandwidth "300 or 400 GB/s depending on the version", listed in the
            // same order. Core count decides; memory only when it belongs to one version.
            if cores == 14 || (cores == nil && memory == 36) { bandwidth = 300; gpu = 30 }
            if cores == 16 || (cores == nil && memory == 128) { bandwidth = 400; gpu = 40 }
        case (.m, 3, .ultra): bandwidth = 819  // 60 or 80
        // M4
        case (.m, 4, .base): bandwidth = 120  // 8, 9 or 10 GPU cores depending on the device
        case (.m, 4, .pro): bandwidth = 273  // 16 or 20
        case (.m, 4, .max):
            // 14-core CPU / 32-core GPU with 36 GB, 16-core CPU / 40-core GPU with 48–128 GB;
            // bandwidth "410 or 546 GB/s", same order.
            let small = cores == 14 || (cores == nil && memory == 36)
            let large = cores == 16 || (cores == nil && (memory.map { $0 >= 48 } ?? false))
            if small { bandwidth = 410; gpu = 32 }
            if large { bandwidth = 546; gpu = 40 }
        // M5: GPU neural accelerators on every M5 chip.
        case (.m, 5, .base):
            bandwidth = 153; accelerators = true  // 8 or 10 GPU cores (13" Air): left nil
        case (.m, 5, .pro):
            bandwidth = 307; accelerators = true  // "307 GB/s for every version"
            if memory == 64 { gpu = 20 }  // 64 GB only with the 20-core GPU
        case (.m, 5, .max):
            accelerators = true
            // 32-core GPU with 36 GB at 460 GB/s; 40-core GPU with 48–128 GB at 614 GB/s.
            if memory == 36 { bandwidth = 460; gpu = 32 }
            if let memory, memory >= 48 { bandwidth = 614; gpu = 40 }
        case (.m, 5, .ultra):
            bandwidth = 1200; accelerators = true  // "1.2 TB/s for both versions"; 64 or 80 GPU cores
        // M6: 153 GB/s with 16 GB, 170 GB/s with 24 or 32 GB (Mac mini and MacBook Pro sheets).
        // The iMac says "up to 170" without detail: a 16 GB iMac gets the conservative 153.
        case (.m, 6, .base):
            accelerators = true
            if memory == 16 { bandwidth = 153 }
            if memory == 24 || memory == 32 { bandwidth = 170 }
            if cores == 12 { gpu = 12 }
            if cores == 10 { gpu = 10 }  // entry iMac: 10-core CPU, 10-core GPU
        // A-series (secondary in the document). They never lend compute.
        case (.a, 18, .pro):
            bandwidth = 60  // verified for the MacBook Neo; 5 GPU cores there, 6 in iPhone 16 Pro
        case (.a, 19, .base):
            gpu = 5; accelerators = true  // secondary source
        case (.a, 19, .pro):
            accelerators = true  // 6 GPU cores, or 5 in iPhone Air: left nil
        case (.a, 20, .pro):
            gpu = 7  // GPU neural accelerators claimed by the press only: left false
        default:
            break
        }
        return Chip(
            name: name.marketingName, memoryBandwidthGBps: bandwidth, gpuCores: gpu,
            hasGPUNeuralAccelerators: accelerators, canLendCompute: name.series == .m)
    }
}
