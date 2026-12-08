import PommierCore
import SwiftUI

/// Line drawing of a device kind, in the etched style of the app icon. Drawn, not an image:
/// it scales and follows light and dark.
struct DeviceGlyph: View {
    var kind: DeviceKind
    /// Draws the outline dashed, for devices out of reach.
    var dashed = false

    /// Design space every glyph is drawn in.
    static let designSize = CGSize(width: 64, height: 46)

    var body: some View {
        Canvas { context, size in
            let scale = min(size.width / Self.designSize.width, size.height / Self.designSize.height)
            let offset = CGPoint(
                x: (size.width - Self.designSize.width * scale) / 2,
                y: (size.height - Self.designSize.height * scale) / 2)
            context.translateBy(x: offset.x, y: offset.y)
            context.scaleBy(x: scale, y: scale)
            let lineWidth = max(1.1 / scale, 1.6)
            let style = StrokeStyle(
                lineWidth: lineWidth, lineCap: .round, lineJoin: .round,
                dash: dashed ? [3, 2.5] : [])
            let parts = Self.parts(for: kind)
            context.stroke(parts.lines, with: .color(Theme.ink), style: style)
            context.fill(parts.pads, with: .color(Theme.ink))
        }
        .aspectRatio(Self.designSize.width / Self.designSize.height, contentMode: .fit)
        .accessibilityHidden(true)
    }

    /// Stroked outlines and filled pads, in design space.
    static func parts(for kind: DeviceKind) -> (lines: Path, pads: Path) {
        var lines = Path()
        var pads = Path()
        func roundRect(_ x0: CGFloat, _ y0: CGFloat, _ x1: CGFloat, _ y1: CGFloat, _ r: CGFloat) {
            lines.addRoundedRect(
                in: CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0),
                cornerSize: CGSize(width: r, height: r), style: .continuous)
        }
        func line(_ points: [CGPoint]) {
            lines.addLines(points)
        }
        func pad(_ x: CGFloat, _ y: CGFloat, _ r: CGFloat) {
            pads.addEllipse(in: CGRect(x: x - r, y: y - r, width: r * 2, height: r * 2))
        }

        switch kind {
        case .macLaptop:
            roundRect(11, 4, 53, 34, 3)
            roundRect(14, 7, 50, 31, 1)
            var base = Path()
            base.move(to: CGPoint(x: 3, y: 35.5))
            base.addLine(to: CGPoint(x: 61, y: 35.5))
            base.addLine(to: CGPoint(x: 58.5, y: 40.5))
            base.addLine(to: CGPoint(x: 5.5, y: 40.5))
            base.closeSubpath()
            lines.addPath(base)
            line([CGPoint(x: 27, y: 35.5), CGPoint(x: 28.5, y: 37.5), CGPoint(x: 35.5, y: 37.5), CGPoint(x: 37, y: 35.5)])
            pad(32, 5.6, 0.7)
        case .macDesktop:
            roundRect(5, 3, 59, 35, 3)
            roundRect(8, 6, 56, 29, 1)
            line([CGPoint(x: 28, y: 35), CGPoint(x: 26.5, y: 42.5)])
            line([CGPoint(x: 36, y: 35), CGPoint(x: 37.5, y: 42.5)])
            line([CGPoint(x: 21, y: 42.5), CGPoint(x: 43, y: 42.5)])
            pad(32, 32.2, 0.9)
        case .iPad:
            roundRect(15, 1.5, 49, 44.5, 4)
            roundRect(18.5, 5, 45.5, 41, 1.5)
            pad(32, 3.3, 0.75)
        case .phone, .other:
            // v0.1 presents only Mac and iPad; anything else is drawn as a bare chip.
            roundRect(16, 11, 48, 33, 3)
            for x in stride(from: CGFloat(21), through: 43, by: 5.5) {
                line([CGPoint(x: x, y: 11), CGPoint(x: x, y: 6)])
                line([CGPoint(x: x, y: 33), CGPoint(x: x, y: 38)])
            }
            pad(42, 28, 1.2)
        }
        return (lines, pads)
    }
}

extension DeviceKind {
    /// Spoken name of the kind, for accessibility and captions.
    var localizedName: String {
        switch self {
        case .macLaptop: return tr("Laptop Mac")
        case .macDesktop: return tr("Desktop Mac")
        case .iPad: return tr("iPad")
        case .phone, .other: return tr("Other device")
        }
    }
}
