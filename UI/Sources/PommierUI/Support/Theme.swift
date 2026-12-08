import SwiftUI

#if canImport(AppKit)
    import AppKit
#elseif canImport(UIKit)
    import UIKit
#endif

/// The etched look: black line work on white, its inverse in dark mode, one restrained
/// accent reserved for live activity. Every colour here is paired with a shape or a word,
/// so nothing is conveyed by colour alone.
enum Theme {
    /// Line work and primary text.
    static let ink = Color.dynamic(light: 0x0A0A0A, dark: 0xF2F2F2)
    /// Secondary text; above 4.5:1 on paper in both appearances.
    static let secondaryInk = Color.dynamic(light: 0x585858, dark: 0xA6A6A6)
    /// Hairlines and inactive traces.
    static let hairline = Color.dynamic(light: 0xD4D4D4, dark: 0x3A3A3A)
    /// A very light wash for wells and code blocks.
    static let wash = Color.dynamic(light: 0xF5F5F4, dark: 0x1A1A1A)
    /// The page.
    static let paper = Color.dynamic(light: 0xFFFFFF, dark: 0x0F0F0F)
    /// Live activity only (computing, data moving). Always paired with text.
    static let live = Color.dynamic(light: 0x1C7A43, dark: 0x5CCB8A)

    static let cornerRadius: CGFloat = 12
    static let traceWidth: CGFloat = 1.5
}

extension Color {
    /// A colour that follows the light or dark appearance.
    static func dynamic(light: UInt32, dark: UInt32) -> Color {
        #if canImport(AppKit)
            return Color(
                nsColor: NSColor(name: nil) { appearance in
                    let isDark = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
                    return NSColor(hex: isDark ? dark : light)
                })
        #else
            return Color(
                uiColor: UIColor { traits in
                    UIColor(hex: traits.userInterfaceStyle == .dark ? dark : light)
                })
        #endif
    }
}

#if canImport(AppKit)
    extension NSColor {
        convenience init(hex: UInt32) {
            self.init(
                srgbRed: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
                blue: CGFloat(hex & 0xFF) / 255, alpha: 1)
        }
    }
#else
    extension UIColor {
        convenience init(hex: UInt32) {
            self.init(
                red: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
                blue: CGFloat(hex & 0xFF) / 255, alpha: 1)
        }
    }
#endif

// MARK: - Typography

extension View {
    /// Small engraved caption: uppercase, tracked, secondary.
    func engravedLabel() -> some View {
        self.font(.caption.weight(.semibold))
            .tracking(1.1)
            .textCase(.uppercase)
            .foregroundStyle(Theme.secondaryInk)
    }

    /// Large light figure for readouts.
    func readoutFigure() -> some View {
        self.font(.system(.title2, design: .default, weight: .light))
            .monospacedDigit()
            .foregroundStyle(Theme.ink)
    }
}

// MARK: - Engraved card

struct EngravedCard: ViewModifier {
    var emphasized = false
    var dashed = false

    func body(content: Content) -> some View {
        content
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: Theme.cornerRadius, style: .continuous)
                    .fill(Theme.paper)
            )
            .overlay(
                RoundedRectangle(cornerRadius: Theme.cornerRadius, style: .continuous)
                    .strokeBorder(
                        emphasized ? Theme.ink : Theme.ink.opacity(0.55),
                        style: StrokeStyle(
                            lineWidth: emphasized ? 1.5 : 1, dash: dashed ? [5, 4] : []))
            )
    }
}

extension View {
    func engravedCard(emphasized: Bool = false, dashed: Bool = false) -> some View {
        modifier(EngravedCard(emphasized: emphasized, dashed: dashed))
    }
}

// MARK: - Buttons

/// Outlined, filled or quiet buttons drawn with the same line work as the rest.
struct TraceButtonStyle: ButtonStyle {
    enum Kind { case primary, secondary, destructive }
    var kind: Kind = .secondary
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        let filled = kind == .primary
        return configuration.label
            .font(.callout.weight(.medium))
            .lineLimit(1)
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
            .foregroundStyle(filled ? Theme.paper : Theme.ink)
            .background(filled ? Theme.ink : Theme.paper, in: Capsule(style: .circular))
            .clipShape(Capsule(style: .circular))
            .overlay(
                Capsule(style: .circular).strokeBorder(
                    Theme.ink,
                    style: StrokeStyle(lineWidth: 1, dash: kind == .destructive ? [3, 2.5] : []))
            )
            .opacity(isEnabled ? (configuration.isPressed ? 0.65 : 1) : 0.38)
            .contentShape(Capsule(style: .circular))
    }
}

extension ButtonStyle where Self == TraceButtonStyle {
    static var trace: TraceButtonStyle { TraceButtonStyle() }
    static func trace(_ kind: TraceButtonStyle.Kind) -> TraceButtonStyle { TraceButtonStyle(kind: kind) }
}
