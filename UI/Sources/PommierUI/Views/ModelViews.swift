import PommierCore
import SwiftUI

/// The one supported model: name, precision and modalities, memory fit, per-device slices
/// and the actions its state allows.
struct ModelCard: View {
    var model: ModelRowModel
    var perform: (OrchardIntent) -> Void
    @Environment(\.isCompactLayout) private var compact

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            VStack(alignment: .leading, spacing: 8) {
                MemoryFitBar(needed: model.neededBytes, lent: model.lentBytes)
                Text(model.memoryText)
                    .font(.callout)
                    .monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true)
                if let shortfall = model.shortfallText {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Image(systemName: "exclamationmark.triangle").accessibilityHidden(true)
                            Text(shortfall).monospacedDigit()
                        }
                        .font(.callout.weight(.semibold))
                        Text(tr("Lend more memory, or pair another device."))
                            .font(.callout)
                            .foregroundStyle(Theme.secondaryInk)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
            if let fraction = model.installFraction {
                VStack(alignment: .leading, spacing: 6) {
                    ProgressTrace(fraction: fraction)
                    Text(tr("Each device downloads only its own slice."))
                        .font(.caption)
                        .foregroundStyle(Theme.secondaryInk)
                }
            }
            if !model.slices.isEmpty {
                SliceTable(slices: model.slices, estimated: model.estimatedTokensPerSecond)
            }
            if !model.actions.isEmpty {
                ActionButtons(
                    actions: model.actions, subject: model.model.descriptor.displayName, perform: perform)
            }
        }
        .engravedCard(emphasized: model.model.isRunning && !model.isPaused)
        .accessibilityElement(children: .contain)
    }

    private var header: some View {
        let layout = compact
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 6))
            : AnyLayout(HStackLayout(alignment: .firstTextBaseline, spacing: 12))
        return layout {
            VStack(alignment: .leading, spacing: 3) {
                Text(model.model.descriptor.displayName)
                    .font(.title3.weight(.medium))
                    .accessibilityAddTraits(.isHeader)
                Text(model.capabilityText)
                    .font(.callout.weight(.medium))
                Text(model.specification)
                    .font(.subheadline)
                    .foregroundStyle(Theme.secondaryInk)
                    .monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true)
                Text(model.model.descriptor.repo)
                    .font(.caption.monospaced())
                    .foregroundStyle(Theme.secondaryInk)
                    .textSelection(.enabled)
            }
            if !compact { Spacer(minLength: 8) }
            HStack(spacing: 6) {
                statusMark
                Text(model.statusText)
                    .font(.callout.weight(.medium))
                    .monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    @ViewBuilder private var statusMark: some View {
        if model.isProblem {
            Image(systemName: "exclamationmark.triangle").accessibilityHidden(true)
        } else if model.model.isRunning {
            LiveDot()
        } else {
            switch model.model.install {
            case .installed: Pad(style: .solid, diameter: 8)
            case .downloading: Image(systemName: "arrow.down.circle").accessibilityHidden(true)
            default: Pad(style: .ring, diameter: 8)
            }
        }
    }
}

/// Needed memory against lent memory: the lent amount is the outlined capacity, the need
/// fills it; whatever does not fit runs past the end, hatched with a dashed outline.
struct MemoryFitBar: View {
    var needed: UInt64
    var lent: UInt64

    var body: some View {
        GeometryReader { geo in
            let scale = Double(max(needed, lent, 1))
            let w = geo.size.width
            let lentW = w * lent.ratio(to: scale)
            let neededW = w * needed.ratio(to: scale)
            ZStack(alignment: .leading) {
                Rectangle().fill(Theme.ink).frame(width: min(neededW, lentW), height: 10)
                RoundedRectangle(cornerRadius: 2.5)
                    .strokeBorder(Theme.ink, lineWidth: 1)
                    .frame(width: lentW, height: 10)
                if neededW > lentW {
                    Rectangle().fill(Theme.ink).frame(width: 1.5, height: 18).offset(x: lentW - 0.75)
                    Hatch(spacing: 4)
                        .stroke(Theme.ink, lineWidth: 1)
                        .frame(width: neededW - lentW, height: 10)
                        .clipped()
                        .overlay(
                            RoundedRectangle(cornerRadius: 2.5)
                                .strokeBorder(Theme.ink, style: StrokeStyle(lineWidth: 1, dash: [3, 2])))
                        .offset(x: lentW)
                }
            }
            .frame(maxHeight: .infinity)
        }
        .frame(height: 14)
        .accessibilityHidden(true)
    }
}

private extension UInt64 {
    func ratio(to scale: Double) -> CGFloat { CGFloat(Double(self) / scale) }
}

/// Which device holds which layers of this model.
struct SliceTable: View {
    var slices: [SliceRowModel]
    var estimated: Double?
    @Environment(\.isCompactLayout) private var compact

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionHeading(
                title: tr("Slices"),
                trailing: estimated.map { trf("About %@", Format.tokensPerSecond($0)) })
            if compact {
                // Narrow: one small block per device, nothing cut.
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(slices) { slice in
                        HStack(alignment: .top, spacing: 8) {
                            DeviceGlyph(kind: slice.kind, dashed: !slice.isReachable).frame(width: 24)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(slice.deviceName).font(.callout.weight(.medium))
                                Text(Format.layers(slice.layers) + " · " + trf("%@ memory", Format.memory(slice.memoryBytes)))
                                    .font(.caption)
                                    .monospacedDigit()
                                    .foregroundStyle(Theme.secondaryInk)
                                Text(slice.status).font(.caption).monospacedDigit()
                            }
                            .fixedSize(horizontal: false, vertical: true)
                        }
                        .accessibilityElement(children: .combine)
                    }
                }
            } else {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                    ForEach(slices) { slice in
                        GridRow {
                            HStack(spacing: 8) {
                                DeviceGlyph(kind: slice.kind, dashed: !slice.isReachable).frame(width: 24)
                                Text(slice.deviceName).font(.callout).lineLimit(1)
                            }
                            Text(Format.layers(slice.layers)).font(.callout).monospacedDigit()
                            Text(trf("%@ memory", Format.memory(slice.memoryBytes)))
                                .font(.callout)
                                .monospacedDigit()
                                .foregroundStyle(Theme.secondaryInk)
                            Text(slice.status).font(.callout).monospacedDigit()
                            Text(trf("%@ on disk", Format.disk(slice.diskBytes)))
                                .font(.callout)
                                .monospacedDigit()
                                .foregroundStyle(Theme.secondaryInk)
                        }
                        .accessibilityElement(children: .combine)
                    }
                }
            }
        }
    }
}
