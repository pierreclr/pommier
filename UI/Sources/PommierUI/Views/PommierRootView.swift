import PommierCore
import SwiftUI

/// The whole interface: one scrolling page, top to bottom: the endpoint to plug a tool into,
/// the devices, the model. Knocks from other devices pop up over the page.
public struct PommierRootView: View {
    let store: OrchardStore
    let showsConnectionDetails: Bool
    /// Width under which sections stack (iPad split view, small Mac windows).
    nonisolated public static let compactWidth: CGFloat = 760

    /// - Parameter showsConnectionDetails: opens "How to connect" from the start.
    public init(store: OrchardStore, showsConnectionDetails: Bool = false) {
        self.store = store
        self.showsConnectionDetails = showsConnectionDetails
    }

    public var body: some View {
        GeometryReader { geo in
            let compact = geo.size.width < Self.compactWidth
            ZStack {
                ScrollView {
                    OrchardPage(store: store, showsConnectionDetails: showsConnectionDetails)
                        .padding(.horizontal, compact ? 16 : 40)
                        .padding(.vertical, compact ? 20 : 32)
                        .frame(maxWidth: 1100, alignment: .leading)
                        .frame(maxWidth: .infinity)
                }
                if let knock = PairingModel(snapshot: store.snapshot, pendingKnocks: []).knocking.first {
                    KnockPopup(
                        model: knock, waiting: store.knockQueue.count - 1, perform: store.perform)
                        .transition(.opacity)
                }
            }
            .environment(\.isCompactLayout, compact)
        }
        .background(Theme.paper)
        .foregroundStyle(Theme.ink)
        .tint(Theme.ink)
        .environment(\.locale, L10n.locale)
    }
}

/// The page itself.
private struct OrchardPage: View {
    let store: OrchardStore
    let showsConnectionDetails: Bool
    @Environment(\.isCompactLayout) private var compact

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 32 : 44) {
            PageHeader()
            if store.isStarting {
                StateView(
                    kind: .loading, title: tr("Getting this device ready"),
                    message: tr("Pommier is measuring this device's memory and looking for your other devices."))
            } else {
                let notices = Notice.orchard(store.snapshot)
                if !notices.isEmpty {
                    VStack(spacing: 10) { ForEach(notices) { NoticeView(notice: $0) } }
                }
                EndpointSection(store: store, showsDetails: showsConnectionDetails)
                DevicesSection(store: store)
                ModelSection(store: store)
                ShareMeasurementsSection(store: store)
            }
        }
    }
}

private struct PageHeader: View {
    var body: some View {
        HStack(alignment: .center, spacing: 14) {
            PommierMark().frame(width: 44, height: 44)
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: "Pommier")
                    .font(.system(.largeTitle, design: .default, weight: .light))
                    .accessibilityAddTraits(.isHeader)
                Text(tr("Your devices pool their memory to run one model that none of them could hold alone."))
                    .font(.callout)
                    .foregroundStyle(Theme.secondaryInk)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .accessibilityElement(children: .combine)
    }
}
