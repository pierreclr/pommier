import PommierCore
import SwiftUI

/// A device seen on the network, or knocking: drawing, name, chip, status, buttons.
struct PairingRow: View {
    var model: PairingRowModel
    var perform: (OrchardIntent) -> Void
    @Environment(\.isCompactLayout) private var compact

    var body: some View {
        let layout = compact
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 12))
            : AnyLayout(HStackLayout(alignment: .center, spacing: 14))
        layout {
            HStack(alignment: .center, spacing: 14) {
                DeviceGlyph(kind: model.device.info.kind, dashed: !model.device.isReachable)
                    .frame(width: 44)
                VStack(alignment: .leading, spacing: 3) {
                    Text(model.device.info.name).font(.headline)
                    Text(model.detail)
                        .font(.subheadline)
                        .foregroundStyle(Theme.secondaryInk)
                        .fixedSize(horizontal: false, vertical: true)
                    if let status = model.status {
                        HStack(spacing: 5) {
                            if model.isProblem {
                                Image(systemName: "wifi.slash").font(.caption).accessibilityHidden(true)
                            } else if !model.isCompatible {
                                Image(systemName: "cpu").font(.caption).accessibilityHidden(true)
                            }
                            Text(status)
                                .font(.caption.weight(model.isProblem ? .semibold : .regular))
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
            }
            .accessibilityElement(children: .combine)
            if !compact { Spacer(minLength: 8) }
            if !model.actions.isEmpty {
                ActionButtons(actions: model.actions, subject: model.device.info.name, perform: perform)
            }
        }
        .padding(.vertical, 12)
        .padding(.horizontal, 14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .overlay(
            RoundedRectangle(cornerRadius: Theme.cornerRadius, style: .continuous)
                .strokeBorder(
                    model.device.membership == .knocking && model.isCompatible ? Theme.ink : Theme.ink.opacity(0.45),
                    style: StrokeStyle(
                        lineWidth: model.device.membership == .knocking ? 1.5 : 1,
                        dash: model.device.isReachable ? [] : [5, 4]))
        )
    }
}
