import PommierCore
import SwiftUI

/// Last on the page: offer to publish this orchard's measured speed in the project's public
/// tables. Shows the exact text first; sending is a GitHub issue the person submits themselves.
struct ShareMeasurementsSection: View {
    let store: OrchardStore
    @State private var showsReport = false
    @State private var copied: String?
    @Environment(\.openURL) private var openURL

    var body: some View {
        let report = MeasurementReport(snapshot: store.snapshot, appVersion: Self.appVersion)
        VStack(alignment: .leading, spacing: 14) {
            SectionHeading(title: tr("Share your measurements"))
            VStack(alignment: .leading, spacing: 14) {
                Text(tr("Pommier is an open project. Its speed tables are filled in by people who measure their own devices. Yours can help someone decide what to plug in."))
                    .font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(alignment: .top, spacing: 6) {
                    Image(systemName: "lock").accessibilityHidden(true)
                    Text(tr("Pommier sends nothing by itself. The button opens a GitHub page in your browser with the text below, which you can edit before you submit it. It holds device models, system versions and speeds; no device name, no address, nothing you asked the model."))
                        .fixedSize(horizontal: false, vertical: true)
                }
                .font(.caption)
                .foregroundStyle(Theme.secondaryInk)

                if let report {
                    Button {
                        withAnimation(.easeOut(duration: 0.15)) { showsReport.toggle() }
                    } label: {
                        Label(
                            showsReport ? tr("Hide what is sent") : tr("See what is sent"),
                            systemImage: showsReport ? "chevron.up" : "chevron.down")
                    }
                    .buttonStyle(.trace(.secondary))
                    if showsReport {
                        ScrollView(.horizontal) {
                            Text(verbatim: report.body)
                                .font(.system(.caption, design: .monospaced))
                                .textSelection(.enabled)
                                .padding(12)
                        }
                        .background(RoundedRectangle(cornerRadius: 8).fill(Theme.wash))
                        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Theme.ink.opacity(0.55), lineWidth: 1))
                    }
                    HStack(spacing: 10) {
                        Button {
                            openURL(report.issueURL)
                        } label: {
                            Label(tr("Open on GitHub"), systemImage: "arrow.up.right")
                        }
                        .buttonStyle(.trace(.primary))
                        CopyButton(text: report.body, label: tr("Copy the measurements"), copied: $copied, compact: true)
                    }
                } else {
                    Text(tr("Start a model and send it a request: the measurements appear here."))
                        .font(.callout)
                        .foregroundStyle(Theme.secondaryInk)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Link(tr("Measurements already published"), destination: MeasurementReport.measurementsURL)
                    .font(.callout)
                    .underline()
            }
            .engravedCard()
        }
    }

    /// "0.1 (2)", from the app that embeds the interface.
    static var appVersion: String {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "dev"
        let build = info?["CFBundleVersion"] as? String
        return build.map { "\(version) (\($0))" } ?? version
    }
}
