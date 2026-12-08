import PommierCore
import SwiftUI

/// One device of the orchard: drawing, name, chip, link, layers, activity, memory, and on
/// this device the control to lend memory.
struct DeviceCard: View {
    var model: DeviceCardModel
    var perform: (OrchardIntent) -> Void
    @Environment(\.isCompactLayout) private var compact

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            if compact {
                identity
                status
                if model.contributes { MemoryBar(model: model.memoryBar) }
            } else {
                HStack(alignment: .top, spacing: 24) {
                    VStack(alignment: .leading, spacing: 14) {
                        identity
                        status
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    if model.contributes {
                        MemoryBar(model: model.memoryBar)
                            .frame(width: 260)
                            .padding(.top, 4)
                    }
                }
            }
            if !model.actions.isEmpty {
                ActionButtons(actions: model.actions, subject: model.name, perform: perform)
            }
            if let lend = model.lendControl {
                Rectangle().fill(Theme.hairline).frame(height: 1).accessibilityHidden(true)
                LendControl(model: lend) { perform(.setLentMemory($0)) }
            }
        }
        .engravedCard(emphasized: model.isThisDevice, dashed: !model.state.isReachable)
        .accessibilityElement(children: .contain)
    }

    private var identity: some View {
        HStack(alignment: .top, spacing: 14) {
            DeviceGlyph(kind: model.state.info.kind, dashed: !model.state.isReachable)
                .frame(width: compact ? 50 : 62)
            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(model.name)
                        .font(.headline)
                        .fixedSize(horizontal: false, vertical: true)
                    if model.isThisDevice { Tag(text: tr("This device")) }
                }
                Text(model.specification)
                    .font(.subheadline)
                    .foregroundStyle(Theme.secondaryInk)
                    .fixedSize(horizontal: false, vertical: true)
                if !model.isThisDevice {
                    HStack(spacing: 5) {
                        Image(systemName: model.linkSymbol).font(.caption).accessibilityHidden(true)
                        Text(model.linkText).font(.caption).monospacedDigit()
                    }
                    .foregroundStyle(Theme.secondaryInk)
                }
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(model.accessibilitySummary)
    }

    private var status: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: model.contributes ? "square.stack.3d.up" : "person.crop.circle")
                    .font(.caption)
                    .accessibilityHidden(true)
                Text(model.layersText)
                    .font(.callout)
                    .monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true)
            }
            ActivityLine(display: model.activity)
        }
    }
}

/// A small outlined label.
struct Tag: View {
    var text: String

    var body: some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .textCase(.uppercase)
            .tracking(0.8)
            .lineLimit(1)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .overlay(Capsule(style: .circular).strokeBorder(Theme.ink, lineWidth: 1))
            .fixedSize()
    }
}
