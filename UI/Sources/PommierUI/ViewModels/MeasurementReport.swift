import Foundation
import PommierCore

/// What "Share your measurements" sends: the orchard as it runs and its measured speed, as the
/// text of a GitHub issue. Always in English and in a fixed layout (format 1, described in
/// docs/measurements/README.md), so reports can be compared and copied into the tables.
///
/// It holds hardware models, system versions and figures. It never holds a device name, a
/// device identifier, an address or anything that was sent to the model.
public struct MeasurementReport: Equatable, Sendable {
    public static let format = 1
    public static let projectURL = URL(string: "https://github.com/pierreclr/pommier")!
    public static let measurementsURL = URL(string: "https://github.com/pierreclr/pommier/tree/main/docs/measurements")!

    public var title: String
    public var body: String

    /// `nil` until a model runs here and has answered at least one request.
    public init?(snapshot: OrchardSnapshot, appVersion: String) {
        guard let placement = snapshot.placement, let stats = snapshot.lastGeneration,
            let model = snapshot.models.first(where: \.isRunning)?.descriptor
        else { return nil }
        let hosts = placement.slices.compactMap { slice in
            snapshot.devices.first { $0.id == slice.device }.map { (slice, $0) }
        }
        guard hosts.count == placement.slices.count, !hosts.isEmpty else { return nil }

        var lines = [
            "<!-- pommier-measurement: \(Self.format) -->",
            "- Pommier: \(appVersion)",
            "- Model: \(model.repo), \(model.quantizationBits)-bit, \(model.layerCount) layers",
            "- Generation: \(Self.number(stats.tokensPerSecond)) tokens/s",
        ]
        if let reading = stats.promptTokensPerSecond {
            lines.append("- Prompt reading: \(Self.number(reading)) tokens/s")
        }
        if let median = stats.networkMedianMilliseconds {
            var line = "- Network per token: \(Self.number(median)) ms median"
            if let p95 = stats.networkP95Milliseconds { line += ", \(Self.number(p95)) ms at the 95th percentile" }
            if let count = stats.networkSampleCount { line += " (\(count) samples)" }
            lines.append(line)
        }
        lines.append("")
        lines.append("| # | Device | Chip | Memory | System | Layers | Time per token | Link to the reporting device | Round trip |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for (index, (slice, device)) in hosts.enumerated() {
            let info = device.info
            var compute = ""
            if case .computing(let milliseconds) = device.activity { compute = "\(Self.number(milliseconds)) ms" }
            let memory = Int((Double(info.physicalMemoryBytes) / 1_073_741_824).rounded())
            lines.append(
                "| \(index + 1) | \(info.modelIdentifier) | \(info.chip.name) | \(memory) GB | \(Self.system(info)) "
                    + "| \(slice.layers.count) | \(compute) | \(Self.link(device.link)) "
                    + "| \(device.latencyMilliseconds.map { Self.number($0) + " ms" } ?? "") |")
        }
        lines.append("")
        lines.append("Notes (cables, network, anything unusual):")
        lines.append("")
        body = lines.joined(separator: "\n")
        title = "Measurement: " + hosts.map { $0.1.info.modelIdentifier }.joined(separator: " + ")
    }

    /// The page that opens a new issue with this report filled in. Nothing is sent until the
    /// person submits it there.
    public var issueURL: URL {
        var components = URLComponents(url: Self.projectURL.appendingPathComponent("issues/new"), resolvingAgainstBaseURL: false)!
        components.queryItems = [
            URLQueryItem(name: "title", value: title),
            URLQueryItem(name: "body", value: body),
        ]
        return components.url!
    }

    private static func number(_ value: Double) -> String {
        String(format: value < 10 ? "%.2f" : "%.1f", locale: Locale(identifier: "en_US_POSIX"), value)
    }

    /// "macOS 26.2": the version alone does not say which system.
    private static func system(_ info: DeviceInfo) -> String {
        switch info.kind {
        case .macLaptop, .macDesktop: "macOS " + info.osVersion
        case .iPad: "iPadOS " + info.osVersion
        case .phone: "iOS " + info.osVersion
        case .other: info.osVersion
        }
    }

    private static func link(_ kind: LinkKind) -> String {
        switch kind {
        case .thisDevice: "this device"
        case .wired: "cable"
        case .wifi: "Wi-Fi"
        case .directWireless: "direct wireless"
        }
    }
}
