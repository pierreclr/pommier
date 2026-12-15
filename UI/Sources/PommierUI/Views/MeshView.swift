import PommierCore
import SwiftUI

/// The mesh as it is used: the drawing (devices, links, numbered arrows for each hop of the
/// ring) and the same ring in words, one line per hop.
struct MeshView: View {
    var model: MeshModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(tr("Mesh")).engravedLabel()
                Text(tr("The path of each token, hop by hop, over the links really used."))
                    .font(.caption)
                    .foregroundStyle(Theme.secondaryInk)
                    .fixedSize(horizontal: false, vertical: true)
            }
            MeshDiagram(model: model)
                .frame(maxWidth: 620)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 8) {
                ForEach(model.legs) { leg in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        HopNumber(number: leg.id)
                            .alignmentGuide(.firstTextBaseline) { $0[.bottom] - 3 }
                        VStack(alignment: .leading, spacing: 2) {
                            Text(leg.title).font(.callout)
                            HStack(alignment: .firstTextBaseline, spacing: 5) {
                                Image(systemName: leg.symbol).font(.caption2).accessibilityHidden(true)
                                Text(leg.detail).font(.caption).monospacedDigit()
                            }
                            .foregroundStyle(Theme.secondaryInk)
                        }
                        .fixedSize(horizontal: false, vertical: true)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
        }
    }
}

/// The number of a hop or of a device in the ring: paper digits on an ink disc.
private struct HopNumber: View {
    var number: Int
    var diameter: CGFloat = 16

    var body: some View {
        Text(verbatim: "\(number)")
            .font(.system(size: diameter * 0.62, weight: .semibold))
            .monospacedDigit()
            .foregroundStyle(Theme.paper)
            .frame(width: diameter, height: diameter)
            .background(Theme.ink, in: Circle())
    }
}

/// The drawing: nodes on a ring in the order tokens travel, clockwise; a trace per link (solid
/// for a cable, dashed for a radio link, dotted when unknown) with its kind in words; and on
/// each trace an arrow per hop that crosses it, numbered like the lines below.
private struct MeshDiagram: View {
    var model: MeshModel

    private static let glyph = CGSize(width: 46, height: 33)
    private static let labelSize = CGSize(width: 150, height: 34)
    /// Distance from a node's centre at which its traces stop.
    private static let clearance: CGFloat = 32

    private var height: CGFloat { model.nodes.count <= 2 ? 96 : 264 }

    var body: some View {
        GeometryReader { geo in
            let points = Self.points(count: model.nodes.count, in: geo.size)
            ZStack {
                ForEach(model.edges) { edge in
                    if let (p, q) = MeshGeometry.trimmed(from: points[edge.a], to: points[edge.b], inset: Self.clearance) {
                        trace(edge, from: p, to: q)
                    }
                }
                ForEach(Array(model.nodes.enumerated()), id: \.element.id) { index, node in
                    nodeView(node, at: points[index], labelAbove: Self.labelAbove(points[index], in: geo.size, count: model.nodes.count))
                }
            }
        }
        .frame(height: height)
    }

    /// Node centres: the unit layout mapped inside margins that leave room for the labels.
    static func points(count: Int, in size: CGSize) -> [CGPoint] {
        let marginX = min(labelSize.width / 2 + 2, size.width / 4)
        if count <= 2 {
            return MeshGeometry.unitPositions(count: count).map {
                CGPoint(x: marginX + $0.x * (size.width - marginX * 2), y: glyph.height / 2 + 12)
            }
        }
        let marginY = glyph.height / 2 + labelSize.height + 10
        return MeshGeometry.unitPositions(count: count).map {
            CGPoint(x: marginX + $0.x * (size.width - marginX * 2), y: marginY + $0.y * (size.height - marginY * 2))
        }
    }

    static func labelAbove(_ point: CGPoint, in size: CGSize, count: Int) -> Bool {
        count > 2 && point.y < size.height / 2
    }

    @ViewBuilder private func nodeView(_ node: MeshModel.Node, at point: CGPoint, labelAbove: Bool) -> some View {
        DeviceGlyph(kind: node.kind, dashed: !node.isReachable)
            .frame(width: Self.glyph.width, height: Self.glyph.height)
            .position(point)
        VStack(spacing: 1) {
            HStack(spacing: 5) {
                if let order = node.order { HopNumber(number: order, diameter: 15) }
                Text(node.name)
                    .font(.callout.weight(node.isThisDevice ? .semibold : .regular))
                    .lineLimit(1)
            }
            Text(node.caption)
                .font(.caption)
                .foregroundStyle(Theme.secondaryInk)
                .monospacedDigit()
                .lineLimit(1)
                .minimumScaleFactor(0.75)
        }
        .frame(width: Self.labelSize.width, height: Self.labelSize.height, alignment: labelAbove ? .bottom : .top)
        .position(
            x: point.x,
            y: point.y + (labelAbove ? -1 : 1) * (Self.glyph.height / 2 + 5 + Self.labelSize.height / 2))
    }

    @ViewBuilder private func trace(_ edge: MeshModel.Edge, from p: CGPoint, to q: CGPoint) -> some View {
        let radio = edge.kind == .wifi || edge.kind == .directWireless
        Path { path in
            path.move(to: p)
            path.addLine(to: q)
        }
        .stroke(
            Theme.ink,
            style: StrokeStyle(
                lineWidth: Theme.traceWidth, lineCap: .round,
                dash: edge.kind == nil ? [1.5, 4] : (radio ? [5, 4] : [])))

        // One arrow per hop, on the right-hand side of its direction of travel, nearer its start.
        let forward = edge.traffic.filter(\.forward)
        let backward = edge.traffic.filter { !$0.forward }
        ForEach(Array(forward.enumerated()), id: \.element.hop) { rank, traffic in
            HopArrow(number: traffic.hop, from: p, to: q, rank: rank, live: model.isFlowing)
        }
        ForEach(Array(backward.enumerated()), id: \.element.hop) { rank, traffic in
            HopArrow(number: traffic.hop, from: q, to: p, rank: rank, live: model.isFlowing)
        }

        // A link between two devices that are not neighbours on the ring crosses the middle:
        // its label sits off-centre so that two such links do not write over each other.
        let ring = model.ringCount
        let neighbours = edge.b - edge.a == 1 || (edge.a == 0 && edge.b == ring - 1)
        let t: CGFloat = neighbours || ring < 4 ? 0.5 : 0.3
        HStack(spacing: 4) {
            Image(systemName: edge.symbol).font(.caption2)
            Text(edge.label).font(.caption).monospacedDigit().lineLimit(1)
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background(Theme.paper, in: Capsule())
        .overlay(Capsule().strokeBorder(Theme.hairline, lineWidth: 1))
        .fixedSize()
        .position(x: p.x + (q.x - p.x) * t, y: p.y + (q.y - p.y) * t)
    }
}

/// An arrowhead on a trace, pointing the way the hop travels, with the hop's number beside it.
/// Green while tokens flow; the shape and the number say the same without colour.
private struct HopArrow: View {
    var number: Int
    var from: CGPoint
    var to: CGPoint
    /// 0 for the first hop travelling this way on this trace, 1 for the next.
    var rank: Int
    var live: Bool

    var body: some View {
        let length = max(1, hypot(to.x - from.x, to.y - from.y))
        let ux = (to.x - from.x) / length, uy = (to.y - from.y) / length
        // Right-hand side of the direction of travel (y grows downwards).
        let nx = -uy, ny = ux
        let along = min(length * 0.5 - 8, 22 + CGFloat(rank) * 26)
        let point: (CGFloat, CGFloat) -> CGPoint = { distance, side in
            CGPoint(x: from.x + ux * distance + nx * side, y: from.y + uy * distance + ny * side)
        }
        let color = live ? Theme.live : Theme.ink
        // A short shaft, then the head: the direction reads even at this size.
        Path { path in
            path.move(to: point(along - 10, 8))
            path.addLine(to: point(along + 3, 8))
        }
        .stroke(color, style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
        Path { path in
            path.move(to: point(along + 10, 8))
            path.addLine(to: point(along + 1, 12))
            path.addLine(to: point(along + 1, 4))
            path.closeSubpath()
        }
        .fill(color)
        Text(verbatim: "\(number)")
            .font(.system(size: 10, weight: .semibold))
            .monospacedDigit()
            .foregroundStyle(Theme.ink)
            .position(x: from.x + ux * along + nx * 20, y: from.y + uy * along + ny * 20)
    }
}

#Preview("Relayed hop") {
    if let model = MeshModel(snapshot: MockOrchardController(scenario: .trioRelayed).snapshot) {
        MeshView(model: model).padding(24).frame(width: 640).background(Theme.paper)
    }
}
