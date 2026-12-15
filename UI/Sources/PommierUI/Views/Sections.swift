import PommierCore
import SwiftUI

// MARK: - 1. Endpoint

/// The access point, first on the page: the address to plug a tool into, its state, who can
/// reach it, the links between devices, and how to connect.
struct EndpointSection: View {
    let store: OrchardStore
    @State private var showsDetails: Bool
    @State private var copied: String?
    @Environment(\.isCompactLayout) private var compact

    init(store: OrchardStore, showsDetails: Bool) {
        self.store = store
        _showsDetails = State(initialValue: showsDetails)
    }

    var body: some View {
        let snapshot = store.snapshot
        let endpoint = EndpointSummary(snapshot: snapshot)
        VStack(alignment: .leading, spacing: 14) {
            SectionHeading(title: tr("Local endpoint"))
            VStack(alignment: .leading, spacing: 16) {
                HStack(spacing: 8) {
                    stateMark(endpoint.state)
                    Text(endpoint.stateText)
                        .font(.body.weight(.medium))
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)

                if let address = endpoint.address {
                    let layout = compact
                        ? AnyLayout(VStackLayout(alignment: .leading, spacing: 10))
                        : AnyLayout(HStackLayout(alignment: .center, spacing: 14))
                    layout {
                        Text(address.absoluteString)
                            .font(.system(compact ? .title3 : .title2, design: .monospaced))
                            .textSelection(.enabled)
                            .lineLimit(1)
                            .minimumScaleFactor(0.6)
                            .accessibilityLabel(trf("Address: %@", address.absoluteString))
                        CopyButton(text: address.absoluteString, label: tr("Copy address"), copied: $copied)
                    }
                    if let scope = endpoint.scope {
                        HStack(alignment: .top, spacing: 6) {
                            Image(systemName: scope == .thisDevice ? "lock" : "network")
                                .accessibilityHidden(true)
                            Text(scope.explanation).fixedSize(horizontal: false, vertical: true)
                        }
                        .font(.caption)
                        .foregroundStyle(Theme.secondaryInk)
                    }
                } else {
                    Text(endpoint.hint)
                        .font(.callout)
                        .foregroundStyle(Theme.secondaryInk)
                        .fixedSize(horizontal: false, vertical: true)
                }

                // While a model runs, the mesh as it is used replaces the per-device links.
                if let mesh = MeshModel(snapshot: snapshot) {
                    MeshView(model: mesh)
                } else {
                    NetworkLine(snapshot: snapshot)
                }

                if case .ready(let url, let modelID, _) = APIStatus(snapshot: snapshot) {
                    Button {
                        withAnimation(.easeOut(duration: 0.15)) { showsDetails.toggle() }
                    } label: {
                        Label(
                            showsDetails ? tr("Hide how to connect") : tr("How to connect a tool"),
                            systemImage: showsDetails ? "chevron.up" : "chevron.down")
                    }
                    .buttonStyle(.trace(.secondary))
                    if showsDetails {
                        ConnectionDetails(snippets: ConnectionSnippets(endpoint: url, modelID: modelID), copied: $copied)
                    }
                }
            }
            .engravedCard(emphasized: endpoint.state == .serving)
        }
    }

    @ViewBuilder private func stateMark(_ state: EndpointSummary.State) -> some View {
        switch state {
        case .serving, .servedElsewhere: LiveDot()
        case .starting: Image(systemName: "hourglass").accessibilityHidden(true)
        case .notServing: Pad(style: .ring, diameter: 10).frame(width: 16)
        case .unavailable: Image(systemName: "exclamationmark.triangle").accessibilityHidden(true)
        }
    }
}

/// Which link each other device uses, with its latency.
private struct NetworkLine: View {
    let snapshot: OrchardSnapshot

    var body: some View {
        let others = OrchardLayout(snapshot: snapshot).chain.filter { $0.id != snapshot.thisDevice }
        if !others.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Text(tr("Network")).engravedLabel()
                ForEach(others) { device in
                    let card = DeviceCardModel(state: device, snapshot: snapshot)
                    HStack(spacing: 8) {
                        DeviceGlyph(kind: device.info.kind, dashed: !device.isReachable).frame(width: 22)
                        Text(card.name).font(.callout)
                        Rectangle().fill(Theme.hairline).frame(width: 18, height: 1).accessibilityHidden(true)
                        Image(systemName: card.linkSymbol).font(.caption).accessibilityHidden(true)
                        Text(device.isReachable ? card.linkText : tr("Out of reach"))
                            .font(.callout.weight(device.isReachable ? .regular : .semibold))
                            .monospacedDigit()
                    }
                    .accessibilityElement(children: .combine)
                }
            }
        }
    }
}

/// The three values, the Ollama address and a curl command, each with a copy button.
private struct ConnectionDetails: View {
    var snippets: ConnectionSnippets
    @Binding var copied: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(tr("Most tools ask for three values. Copy them from here:"))
                .font(.callout)
                .fixedSize(horizontal: false, vertical: true)
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 16, verticalSpacing: 12) {
                FieldRow(name: tr("Base URL"), value: snippets.baseURL, copied: $copied)
                FieldRow(
                    name: tr("API key"), value: snippets.apiKey,
                    note: tr("Any text works: there is no account."), copied: $copied)
                FieldRow(name: tr("Model"), value: snippets.modelID, copied: $copied)
                FieldRow(
                    name: tr("Ollama base URL"), value: snippets.ollamaBaseURL,
                    note: tr("For tools that expect an Ollama server instead."), copied: $copied)
            }
            .padding(16)
            .background(RoundedRectangle(cornerRadius: 8).fill(Theme.wash))
            Text(tr("Try it from a terminal: this sends one short question to the model."))
                .font(.callout)
                .fixedSize(horizontal: false, vertical: true)
            SnippetBlock(text: snippets.curl, label: tr("Copy command"), copied: $copied)
        }
    }
}

// MARK: - 2. Devices

/// The devices of the orchard with their memory and lend control, then nearby devices.
struct DevicesSection: View {
    let store: OrchardStore

    var body: some View {
        let snapshot = store.snapshot
        let layout = OrchardLayout(snapshot: snapshot)
        let summary = OrchardSummaryModel(snapshot: snapshot)
        let pairing = PairingModel(snapshot: snapshot, pendingKnocks: store.pendingKnocks)
        VStack(alignment: .leading, spacing: 14) {
            SectionHeading(
                title: tr("Devices"),
                trailing: trf("%@ lent %@", Format.memory(summary.lentBytes), summary.lentCaption))
            if layout.isPipeline {
                Text(tr("Each token passes through these devices from top to bottom, each one computing its own layers."))
                    .font(.callout)
                    .foregroundStyle(Theme.secondaryInk)
                    .fixedSize(horizontal: false, vertical: true)
            }
            ChainView(
                cards: layout.chain.map { DeviceCardModel(state: $0, snapshot: snapshot) },
                pipelineCount: layout.pipelineCount, perform: store.perform)

            if !pairing.nearby.isEmpty {
                Text(tr("Nearby")).engravedLabel().padding(.top, 8)
                VStack(spacing: 10) {
                    ForEach(pairing.nearby) { PairingRow(model: $0, perform: store.perform) }
                }
            } else if layout.isAlone {
                HStack(spacing: 14) {
                    PadsPulse().frame(width: 72, height: 14)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(tr("Your orchard has a single tree")).font(.body.weight(.medium))
                        Text(tr("Open Pommier on your other Mac or iPad, on the same network. It will appear here with a Knock button."))
                            .font(.callout)
                            .foregroundStyle(Theme.secondaryInk)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .engravedCard(dashed: true)
            }
        }
    }
}

// MARK: - 3. Model

/// The one supported model: per-device install state, memory fit, placement, speed,
/// Install, Start, Stop and Delete.
struct ModelSection: View {
    let store: OrchardStore
    @Environment(\.isCompactLayout) private var compact

    var body: some View {
        let snapshot = store.snapshot
        let summary = OrchardSummaryModel(snapshot: snapshot)
        let models = snapshot.models.map {
            ModelRowModel(model: $0, snapshot: snapshot, failureTarget: store.lastRequestedModel)
        }
        VStack(alignment: .leading, spacing: 14) {
            SectionHeading(title: tr("Model"))
            let readouts = [
                Readout(
                    label: tr("Status"), figure: summary.modelName ?? tr("None"), caption: summary.modelStatusText,
                    isLive: summary.modelStatus == .running),
                Readout(
                    label: tr("Last speed"),
                    figure: summary.lastTokensPerSecond.map(Format.tokensPerSecond) ?? "—",
                    caption: summary.lastTokensPerSecond == nil ? tr("No answer yet") : tr("Measured on the last answer")),
                Readout(
                    label: tr("Estimated speed"),
                    figure: summary.estimatedTokensPerSecond.map(Format.tokensPerSecond) ?? "—",
                    caption: summary.estimatedTokensPerSecond == nil
                        ? tr("Once a model is placed") : tr("For this placement")),
            ]
            if compact {
                LazyVGrid(
                    columns: [GridItem(.adaptive(minimum: 150), spacing: 16, alignment: .topLeading)],
                    alignment: .leading, spacing: 16
                ) { ForEach(readouts.indices, id: \.self) { readouts[$0] } }
            } else {
                HStack(alignment: .top, spacing: 0) {
                    ForEach(readouts.indices, id: \.self) { i in
                        if i > 0 {
                            Rectangle().fill(Theme.hairline).frame(width: 1).padding(.horizontal, 18)
                                .accessibilityHidden(true)
                        }
                        readouts[i]
                    }
                }
                .fixedSize(horizontal: false, vertical: true)
            }
            if models.isEmpty {
                Text(tr("The model appears here once the orchard has started."))
                    .font(.callout)
                    .foregroundStyle(Theme.secondaryInk)
                    .fixedSize(horizontal: false, vertical: true)
                    .engravedCard(dashed: true)
            } else {
                ForEach(models) { ModelCard(model: $0, perform: store.perform) }
            }
        }
    }
}

// MARK: - Knock pop-up

/// Shown over the page while a device knocks. Answering brings up the next knock, if any.
struct KnockPopup: View {
    var model: PairingRowModel
    /// Other knocks queued behind this one.
    var waiting: Int
    var perform: (OrchardIntent) -> Void

    var body: some View {
        let info = model.device.info
        ZStack {
            Color.black.opacity(0.38).ignoresSafeArea().accessibilityHidden(true)
            VStack(spacing: 14) {
                DeviceGlyph(kind: info.kind).frame(width: 96)
                Text(trf("%@ is knocking", info.name))
                    .font(.title2.weight(.medium))
                    .multilineTextAlignment(.center)
                    .accessibilityAddTraits(.isHeader)
                Text(info.kind.localizedName + " · " + model.detail)
                    .font(.callout)
                    .foregroundStyle(Theme.secondaryInk)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                Text(
                    model.isCompatible
                        ? tr("Accept to let it join your orchard and lend its memory.")
                        : tr("Not compatible: needs an M-series chip")
                )
                .font(.callout)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 10) {
                    ForEach(model.actions.reversed()) { action in
                        Button(action.title) { perform(action.intent) }
                            .buttonStyle(.trace(action.style == .primary ? .primary : .secondary))
                            .accessibilityLabel(trf("%@: %@", action.title, info.name))
                            .keyboardShortcut(action.role == .accept ? .defaultAction : .cancelAction)
                    }
                }
                .padding(.top, 4)
                if waiting > 0 {
                    Text(trf("%@ more waiting", Format.integer(waiting)))
                        .font(.caption)
                        .foregroundStyle(Theme.secondaryInk)
                }
            }
            .padding(28)
            .frame(maxWidth: 420)
            .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Theme.paper))
            .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(Theme.ink, lineWidth: 1.5))
            .padding(24)
            .accessibilityElement(children: .contain)
            .accessibilityAddTraits(.isModal)
        }
    }
}
