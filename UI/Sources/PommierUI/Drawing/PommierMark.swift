import SwiftUI

/// The app's mark, redrawn from the icon: an apple tree of circuit traces growing out of a chip.
struct PommierMark: View {
    var lineScale: CGFloat = 1

    // Coordinates from Design/pommier-icon.svg (inner group, before its transform).
    private static let traces: [[CGPoint]] = [
        [p(624, 830), p(624, 700), p(744, 580), p(862, 580)],
        [p(596, 830), p(596, 650), p(726, 520), p(812, 520), p(884, 448)],
        [p(726, 520), p(726, 470)],
        [p(568, 830), p(568, 600), p(678, 490), p(678, 420), p(788, 310)],
        [p(678, 420), p(678, 370)],
        [p(540, 830), p(540, 540), p(600, 480), p(600, 300), p(680, 220)],
        [p(600, 380), p(640, 340)],
        [p(512, 280), p(562, 230)],
        [p(726, 470), p(776, 420)],
        [p(400, 830), p(400, 700), p(280, 580), p(162, 580)],
        [p(428, 830), p(428, 650), p(298, 520), p(212, 520), p(140, 448)],
        [p(298, 520), p(298, 470)],
        [p(456, 830), p(456, 600), p(346, 490), p(346, 420), p(236, 310)],
        [p(346, 420), p(346, 370)],
        [p(484, 830), p(484, 540), p(424, 480), p(424, 300), p(344, 220)],
        [p(424, 380), p(384, 340)],
        [p(512, 280), p(462, 230)],
        [p(298, 470), p(248, 420)],
        [p(512, 830), p(512, 170)],
        [p(392, 906), p(392, 944)], [p(432, 906), p(432, 944)], [p(472, 906), p(472, 944)],
        [p(512, 906), p(512, 944)], [p(552, 906), p(552, 944)], [p(592, 906), p(592, 944)],
        [p(632, 906), p(632, 944)],
    ]
    private static let solidPads: [CGPoint] = [
        p(862, 580), p(788, 310), p(680, 220), p(776, 420), p(162, 580), p(236, 310), p(344, 220),
        p(248, 420), p(512, 170),
    ]
    private static let ringPads: [CGPoint] = [
        p(884, 448), p(678, 370), p(640, 340), p(562, 230), p(140, 448), p(346, 370), p(384, 340),
        p(462, 230),
    ]
    private static let bounds = CGRect(x: 100, y: 130, width: 824, height: 824)

    private static func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x, y: y) }

    var body: some View {
        Canvas { context, size in
            let scale = min(size.width / Self.bounds.width, size.height / Self.bounds.height)
            context.translateBy(
                x: (size.width - Self.bounds.width * scale) / 2 - Self.bounds.minX * scale,
                y: (size.height - Self.bounds.height * scale) / 2 - Self.bounds.minY * scale)
            context.scaleBy(x: scale, y: scale)
            // Keep lines legible when tiny.
            let width = max(20, 1.2 / scale) * lineScale
            var lines = Path()
            for trace in Self.traces { lines.addLines(trace) }
            lines.addRoundedRect(
                in: CGRect(x: 352, y: 830, width: 320, height: 76), cornerSize: CGSize(width: 14, height: 14))
            let style = StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round)
            context.stroke(lines, with: .color(Theme.ink), style: style)
            for pad in Self.solidPads {
                context.fill(Path(ellipseIn: CGRect(x: pad.x - 34, y: pad.y - 34, width: 68, height: 68)), with: .color(Theme.ink))
            }
            for pad in Self.ringPads {
                let ring = Path(ellipseIn: CGRect(x: pad.x - 17, y: pad.y - 17, width: 34, height: 34))
                context.fill(ring, with: .color(Theme.paper))
                context.stroke(ring, with: .color(Theme.ink), lineWidth: 13 * lineScale)
            }
            context.fill(Path(ellipseIn: CGRect(x: 615, y: 859, width: 18, height: 18)), with: .color(Theme.ink))
        }
        .aspectRatio(1, contentMode: .fit)
        .accessibilityHidden(true)
    }
}

/// A round pad, as at the tips of the icon's branches: solid, or a ring.
struct Pad: View {
    enum Style { case solid, ring, live }
    var style: Style = .solid
    var diameter: CGFloat = 10

    var body: some View {
        ZStack {
            switch style {
            case .solid:
                Circle().fill(Theme.ink)
            case .ring:
                Circle().fill(Theme.paper)
                Circle().strokeBorder(Theme.ink, lineWidth: max(1.2, diameter * 0.18))
            case .live:
                Circle().fill(Theme.live)
            }
        }
        .frame(width: diameter, height: diameter)
        .accessibilityHidden(true)
    }
}

/// Diagonal hatching filling its rectangle, for "lent but unused" and for shortfalls.
struct Hatch: Shape {
    var spacing: CGFloat = 4

    func path(in rect: CGRect) -> Path {
        var path = Path()
        var x = rect.minX - rect.height
        while x < rect.maxX {
            path.move(to: CGPoint(x: x, y: rect.maxY))
            path.addLine(to: CGPoint(x: x + rect.height, y: rect.minY))
            x += spacing
        }
        return path
    }
}
