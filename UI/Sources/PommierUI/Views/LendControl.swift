import SwiftUI

/// Sets how much memory this device lends: a drawn slider bounded by the device's safe
/// maximum, with the recommended range marked below the track, and step buttons for
/// keyboard and precise use. Accessibility sees a standard slider.
struct LendControl: View {
    var model: LendControlModel
    var commit: (UInt64) -> Void

    @State private var draft: UInt64?
    @State private var isDragging = false

    private var value: UInt64 { draft ?? model.current }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(tr("Memory this device lends")).engravedLabel()
            HStack(alignment: .center, spacing: 10) {
                Text(model.valueText(value))
                    .font(.body.weight(.medium))
                    .monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 8)
                StepButton(symbol: "minus", label: tr("Lend less memory")) { send(model.stepped(value, by: -1)) }
                    .disabled(value == 0)
                StepButton(symbol: "plus", label: tr("Lend more memory")) { send(model.stepped(value, by: 1)) }
                    .disabled(value >= model.maximum)
            }
            LendTrack(model: model, value: value) { bytes in
                isDragging = true
                draft = bytes
            } onEnd: { bytes in
                isDragging = false
                send(bytes)
            }
            .accessibilityRepresentation {
                Slider(
                    value: Binding(
                        get: { Double(value) },
                        set: { send(model.clamped($0)) }),
                    in: 0...Double(max(model.maximum, 1)), step: Double(LendControlModel.step)
                ) {
                    Text(tr("Memory this device lends"))
                }
                .accessibilityValue(model.valueText(value) + ". " + model.zoneText(value))
            }
            HStack(alignment: .top, spacing: 6) {
                Image(systemName: model.zone(for: value) == .recommended ? "checkmark.circle" : "exclamationmark.triangle")
                    .font(.caption.weight(.semibold))
                    .accessibilityHidden(true)
                Text(model.zoneText(value))
                    .font(.caption)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .foregroundStyle(model.zone(for: value) == .recommended ? Theme.secondaryInk : Theme.ink)
        }
        .onChange(of: model.current) { _, _ in
            if !isDragging { draft = nil }
        }
    }

    private func send(_ bytes: UInt64) {
        draft = bytes
        commit(bytes)
    }
}

private struct StepButton: View {
    var symbol: String
    var label: String
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.caption.weight(.bold))
                .frame(width: 26, height: 26)
                .overlay(Circle().strokeBorder(Theme.ink, lineWidth: 1))
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(Theme.ink)
        .accessibilityLabel(label)
    }
}

/// The drawn track: lent amount as a heavy trace, the thumb as a pad, the recommended
/// range as a solid bracket and the range above it as a dashed one.
private struct LendTrack: View {
    var model: LendControlModel
    var value: UInt64
    var onChange: (UInt64) -> Void
    var onEnd: (UInt64) -> Void

    private let inset: CGFloat = 11

    var body: some View {
        GeometryReader { geo in
            let width = max(1, geo.size.width - inset * 2)
            let maxBytes = Double(max(model.maximum, 1))
            let x = { (bytes: UInt64) -> CGFloat in inset + width * CGFloat(Double(bytes) / maxBytes) }
            let xValue = x(value)
            let xRec = x(model.recommendedMaximum)
            let xMax = x(model.maximum)

            ZStack(alignment: .topLeading) {
                // Track.
                Path { p in
                    p.move(to: CGPoint(x: inset, y: 12))
                    p.addLine(to: CGPoint(x: xMax, y: 12))
                }
                .stroke(Theme.hairline, style: StrokeStyle(lineWidth: 2, lineCap: .round))
                Path { p in
                    p.move(to: CGPoint(x: inset, y: 12))
                    p.addLine(to: CGPoint(x: xValue, y: 12))
                }
                .stroke(Theme.ink, style: StrokeStyle(lineWidth: 3.5, lineCap: .round))
                // Ticks every gigabyte.
                Path { p in
                    let gib = Double(1 << 30)
                    var g = 0.0
                    while g <= maxBytes + 1 {
                        let tx = inset + width * CGFloat(g / maxBytes)
                        p.move(to: CGPoint(x: tx, y: 19))
                        p.addLine(to: CGPoint(x: tx, y: 22))
                        g += gib
                    }
                }
                .stroke(Theme.secondaryInk, lineWidth: 1)
                // Recommended bracket, then the dashed range above it.
                Path { p in
                    p.move(to: CGPoint(x: inset, y: 24))
                    p.addLine(to: CGPoint(x: inset, y: 28))
                    p.addLine(to: CGPoint(x: xRec, y: 28))
                    p.addLine(to: CGPoint(x: xRec, y: 24))
                }
                .stroke(Theme.ink, lineWidth: 1.25)
                Path { p in
                    p.move(to: CGPoint(x: xRec, y: 28))
                    p.addLine(to: CGPoint(x: xMax, y: 28))
                }
                .stroke(Theme.ink, style: StrokeStyle(lineWidth: 1.25, dash: [2.5, 2.5]))
                Text(tr("Recommended"))
                    .font(.caption2)
                    .foregroundStyle(Theme.secondaryInk)
                    .fixedSize()
                    .offset(x: inset, y: 31)
                Text(tr("Tight"))
                    .font(.caption2)
                    .foregroundStyle(Theme.secondaryInk)
                    .fixedSize()
                    .offset(x: xRec + 4, y: 31)
                    .opacity(xMax - xRec > 34 ? 1 : 0)
                // Thumb.
                ZStack {
                    Circle().fill(Theme.paper)
                    Circle().strokeBorder(Theme.ink, lineWidth: 1.5)
                    Pad(style: .solid, diameter: 7)
                }
                .frame(width: 22, height: 22)
                .offset(x: xValue - 11, y: 1)
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { g in onChange(bytes(at: g.location.x, width: width, maxBytes: maxBytes)) }
                    .onEnded { g in onEnd(bytes(at: g.location.x, width: width, maxBytes: maxBytes)) }
            )
        }
        .frame(height: 48)
    }

    private func bytes(at x: CGFloat, width: CGFloat, maxBytes: Double) -> UInt64 {
        model.clamped(Double((x - inset) / width) * maxBytes)
    }
}
