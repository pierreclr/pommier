import SwiftUI

/// A device's memory as one engraved bar: solid where weights sit, hatched where memory is
/// lent but still free, empty where it is not lent. A tick marks the end of what is lent.
struct MemoryBar: View {
    var model: MemoryBarModel
    var height: CGFloat = 12

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            GeometryReader { geo in
                let w = geo.size.width
                let segments = model.segments
                let usedW = w * segments[0].fraction
                let lentW = w * (segments[0].fraction + segments[1].fraction)
                ZStack(alignment: .leading) {
                    Rectangle().fill(Theme.ink).frame(width: usedW)
                    Hatch(spacing: 4)
                        .stroke(Theme.ink, lineWidth: 1)
                        .frame(width: max(0, lentW - usedW))
                        .clipped()
                        .offset(x: usedW)
                    RoundedRectangle(cornerRadius: 2.5).strokeBorder(Theme.ink, lineWidth: 1)
                    if model.lent > 0, model.lent < model.total {
                        Rectangle().fill(Theme.ink)
                            .frame(width: 1.5, height: height + 8)
                            .offset(x: lentW - 0.75)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 2.5))
                .frame(height: height)
                .frame(maxHeight: .infinity)
            }
            .frame(height: height + 8)
            MemoryLegend(model: model)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(tr("Memory"))
        .accessibilityValue(
            trf(
                "%@ used, %@ lent, %@ not lent, out of %@", Format.memory(model.used), Format.memory(model.lent),
                Format.memory(model.total - model.lent), Format.memory(model.total)))
    }
}

struct MemoryLegend: View {
    var model: MemoryBarModel

    var body: some View {
        let items = [
            LegendItem(kind: .used, text: trf("Used %@", Format.memory(model.used))),
            LegendItem(kind: .lentFree, text: trf("Lent %@", Format.memory(model.lent))),
            LegendItem(kind: .notLent, text: trf("Not lent %@", Format.memory(model.total - model.lent))),
        ]
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 14) { ForEach(items) { $0 } }
            VStack(alignment: .leading, spacing: 4) { ForEach(items) { $0 } }
        }
    }
}

struct LegendItem: View, Identifiable {
    var kind: MemoryBarModel.Kind
    var text: String
    var id: String { text }

    var body: some View {
        HStack(spacing: 6) {
            Swatch(kind: kind)
            Text(text)
                .font(.caption)
                .monospacedDigit()
                .foregroundStyle(Theme.secondaryInk)
                .lineLimit(1)
                .fixedSize()
        }
    }
}

/// A small sample of a bar segment's pattern.
struct Swatch: View {
    var kind: MemoryBarModel.Kind

    var body: some View {
        ZStack {
            switch kind {
            case .used: Rectangle().fill(Theme.ink)
            case .lentFree: Hatch(spacing: 3).stroke(Theme.ink, lineWidth: 1).clipped()
            case .notLent: Color.clear
            }
            RoundedRectangle(cornerRadius: 1.5).strokeBorder(Theme.ink, lineWidth: 1)
        }
        .frame(width: 16, height: 9)
        .clipShape(RoundedRectangle(cornerRadius: 1.5))
        .accessibilityHidden(true)
    }
}
