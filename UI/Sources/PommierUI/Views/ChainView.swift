import PommierCore
import SwiftUI

/// A labelled figure: engraved label, light number, caption.
struct Readout: View {
    var label: String
    var figure: String
    var caption: String
    var isLive = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label).engravedLabel()
            Text(figure)
                .readoutFigure()
                .lineLimit(2)
                .minimumScaleFactor(0.75)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 6) {
                if isLive { LiveDot() }
                Text(caption)
                    .font(.caption)
                    .foregroundStyle(Theme.secondaryInk)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }
}

// MARK: - Chain

/// Cards joined by a trunk trace on their leading side, like branches off the icon's stem.
struct ChainView: View {
    var cards: [DeviceCardModel]
    /// The first `pipelineCount` cards host layers and are joined by the trunk.
    var pipelineCount: Int
    var perform: (OrchardIntent) -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private static let gutter: CGFloat = 30
    private static let padY: CGFloat = 38

    private var flowing: Bool {
        pipelineCount > 0 && cards.prefix(pipelineCount).allSatisfy { $0.activity.tone == .live }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(cards.enumerated()), id: \.element.id) { index, card in
                let inPipeline = index < pipelineCount
                DeviceCard(model: card, perform: perform)
                    .padding(.leading, Self.gutter)
                    .padding(.bottom, index == cards.count - 1 ? 0 : 18)
                    .background(alignment: .topLeading) {
                        ChainGutter(
                            isFirst: index == 0 || !inPipeline, isLast: index == pipelineCount - 1 || !inPipeline,
                            padY: Self.padY,
                            width: Self.gutter,
                            dashedAbove: !card.state.isReachable
                                || (index > 0 && !cards[index - 1].state.isReachable),
                            dashedBelow: !card.state.isReachable
                                || (index < cards.count - 1 && !cards[index + 1].state.isReachable),
                            hosting: inPipeline, connected: inPipeline,
                            flowing: flowing && !reduceMotion)
                    }
            }
        }
    }
}

/// The trunk segment beside one card, with a pad and a branch into the card.
struct ChainGutter: View {
    static let trunkX: CGFloat = 9
    var isFirst: Bool
    var isLast: Bool
    var padY: CGFloat
    var width: CGFloat
    var dashedAbove: Bool
    var dashedBelow: Bool
    var hosting: Bool
    var connected: Bool
    /// Tokens are flowing: a live pad runs down the trunk below this card.
    var flowing = false

    var body: some View {
        GeometryReader { geo in
            let x = Self.trunkX
            ZStack(alignment: .topLeading) {
                if flowing && !isLast {
                    TimelineView(.animation(minimumInterval: 1 / 30)) { context in
                        let span = max(1, geo.size.height - padY)
                        let t = context.date.timeIntervalSinceReferenceDate
                        let y = padY + CGFloat((t * 80).truncatingRemainder(dividingBy: Double(span)))
                        Pad(style: .live, diameter: 7).position(x: x, y: y)
                    }
                    .zIndex(1)
                }
                if connected {
                    if !isFirst {
                        Path { p in
                            p.move(to: CGPoint(x: x, y: 0))
                            p.addLine(to: CGPoint(x: x, y: padY))
                        }
                        .stroke(Theme.ink, style: StrokeStyle(lineWidth: Theme.traceWidth, dash: dashedAbove ? [4, 3] : []))
                    }
                    if !isLast {
                        Path { p in
                            p.move(to: CGPoint(x: x, y: padY))
                            p.addLine(to: CGPoint(x: x, y: geo.size.height))
                        }
                        .stroke(Theme.ink, style: StrokeStyle(lineWidth: Theme.traceWidth, dash: dashedBelow ? [4, 3] : []))
                    }
                }
                // Branch: a short run, a 45° bend, into the card's edge.
                Path { p in
                    p.move(to: CGPoint(x: x, y: padY))
                    p.addLine(to: CGPoint(x: x + 8, y: padY))
                    p.addLine(to: CGPoint(x: x + 14, y: padY - 6))
                    p.addLine(to: CGPoint(x: width, y: padY - 6))
                }
                .stroke(Theme.ink, style: StrokeStyle(lineWidth: Theme.traceWidth, lineJoin: .round))
                Pad(style: hosting ? .solid : .ring, diameter: 11)
                    .position(x: x, y: padY)
            }
        }
        .frame(width: width)
        .accessibilityHidden(true)
    }
}
