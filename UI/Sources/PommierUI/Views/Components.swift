import PommierCore
import SwiftUI

// MARK: - Layout width

private struct CompactLayoutKey: EnvironmentKey {
    static let defaultValue = false
}

extension EnvironmentValues {
    /// True on narrow windows: content stacks instead of sitting side by side.
    var isCompactLayout: Bool {
        get { self[CompactLayoutKey.self] }
        set { self[CompactLayoutKey.self] = newValue }
    }
}

/// An engraved section heading with a hairline that runs to the edge.
struct SectionHeading: View {
    var title: String
    var trailing: String? = nil

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text(title).engravedLabel()
                .accessibilityAddTraits(.isHeader)
            Rectangle().fill(Theme.hairline).frame(height: 1)
                .alignmentGuide(.firstTextBaseline) { d in d[VerticalAlignment.center] }
                .accessibilityHidden(true)
            if let trailing {
                Text(trailing).font(.caption).foregroundStyle(Theme.secondaryInk).monospacedDigit()
            }
        }
    }
}

// MARK: - Empty, loading and error states

struct StateView: View {
    enum Kind { case empty, loading, error }
    var kind: Kind
    var title: String
    var message: String
    var actionTitle: String? = nil
    var action: (() -> Void)? = nil

    var body: some View {
        VStack(spacing: 14) {
            Group {
                switch kind {
                case .empty:
                    PommierMark().frame(width: 72, height: 72).opacity(0.9)
                case .loading:
                    PadsPulse().frame(height: 18)
                case .error:
                    Image(systemName: "exclamationmark.triangle")
                        .font(.system(size: 30, weight: .light))
                        .accessibilityHidden(true)
                }
            }
            .padding(.bottom, 4)
            Text(title)
                .font(.title3.weight(.medium))
                .multilineTextAlignment(.center)
            Text(message)
                .font(.body)
                .foregroundStyle(Theme.secondaryInk)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: 440)
            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .buttonStyle(.trace(.primary))
                    .padding(.top, 6)
            }
        }
        .padding(.vertical, 36)
        .padding(.horizontal, 20)
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .contain)
    }
}

/// Three pads lighting in turn: the loading indicator, in the icon's language.
struct PadsPulse: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.35)) { context in
            let phase = reduceMotion ? 0 : Int(context.date.timeIntervalSinceReferenceDate / 0.35) % 3
            HStack(spacing: 0) {
                ForEach(0..<3) { i in
                    if i > 0 { Rectangle().fill(Theme.ink).frame(width: 18, height: 1.5) }
                    Pad(style: i == phase ? .solid : .ring, diameter: 12)
                }
            }
        }
        .accessibilityElement()
        .accessibilityLabel(tr("Loading"))
    }
}

// MARK: - Notices

struct NoticeView: View {
    var notice: Notice

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: notice.kind == .problem ? "exclamationmark.triangle" : "info.circle")
                .font(.body.weight(.medium))
                .frame(width: 20)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(notice.title).font(.body.weight(.semibold))
                Text(notice.message)
                    .font(.callout)
                    .foregroundStyle(Theme.secondaryInk)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: Theme.cornerRadius, style: .continuous).fill(Theme.wash)
        )
        .overlay(
            // A heavy rule on the leading edge marks a problem without relying on colour.
            HStack {
                Rectangle().fill(Theme.ink).frame(width: notice.kind == .problem ? 3 : 0)
                Spacer()
            }
            .clipShape(RoundedRectangle(cornerRadius: Theme.cornerRadius, style: .continuous))
        )
        .accessibilityElement(children: .combine)
        .accessibilityLabel(
            (notice.kind == .problem ? tr("Problem") + ": " : "") + notice.title + ". " + notice.message)
    }
}

// MARK: - Progress and activity

/// A thin progress trace ending in a pad.
struct ProgressTrace: View {
    var fraction: Double
    var height: CGFloat = 2

    var body: some View {
        GeometryReader { geo in
            let f = min(max(fraction, 0), 1)
            ZStack(alignment: .leading) {
                Rectangle().fill(Theme.hairline).frame(height: 1)
                Rectangle().fill(Theme.ink).frame(width: geo.size.width * f, height: height)
                Pad(style: .solid, diameter: 7)
                    .offset(x: max(0, geo.size.width * f - 3.5))
            }
            .frame(maxHeight: .infinity)
        }
        .frame(height: 8)
        .accessibilityElement()
        .accessibilityLabel(tr("Progress"))
        .accessibilityValue(Format.percent(fraction))
    }
}

/// The status line of a device: glyph, words, and a trace for progress.
struct ActivityLine: View {
    var display: ActivityDisplay

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                if display.tone == .live {
                    LiveDot()
                } else {
                    Image(systemName: display.symbol)
                        .font(.callout.weight(display.tone == .problem ? .semibold : .regular))
                        .frame(width: 16)
                        .accessibilityHidden(true)
                }
                Text(display.text)
                    .font(.callout.weight(display.tone == .problem ? .semibold : .regular))
                    .monospacedDigit()
                    .fixedSize(horizontal: false, vertical: true)
            }
            .foregroundStyle(display.tone == .quiet ? Theme.secondaryInk : Theme.ink)
            if let fraction = display.fraction {
                ProgressTrace(fraction: fraction).accessibilityHidden(true)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

/// The only coloured mark in the interface: a pad that breathes while tokens flow.
struct LiveDot: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 15, paused: reduceMotion)) { context in
            let t = context.date.timeIntervalSinceReferenceDate
            let pulse = reduceMotion ? 0 : (sin(t * 4) + 1) / 2
            ZStack {
                Circle().stroke(Theme.live.opacity(0.35 * (1 - pulse)), lineWidth: 1.5)
                    .frame(width: 10 + 6 * pulse, height: 10 + 6 * pulse)
                Pad(style: .live, diameter: 9)
            }
            .frame(width: 16, height: 16)
        }
        .accessibilityHidden(true)
    }
}

// MARK: - Row actions

/// Draws a row's actions as buttons, confirming destructive ones first.
struct ActionButtons: View {
    var actions: [RowAction]
    var subject: String
    var perform: (OrchardIntent) -> Void
    @State private var pending: RowAction?

    var body: some View {
        HStack(spacing: 8) {
            ForEach(actions) { action in
                Button(action.title) {
                    if action.needsConfirmation { pending = action } else { perform(action.intent) }
                }
                .buttonStyle(.trace(style(action.style)))
                .disabled(!action.isEnabled)
                .accessibilityLabel(trf("%@: %@", action.title, subject))
            }
        }
        .confirmationDialog(
            pending.map { trf("%@: %@?", $0.title, subject) } ?? "",
            isPresented: Binding(get: { pending != nil }, set: { if !$0 { pending = nil } }),
            titleVisibility: .visible
        ) {
            if let pending {
                Button(pending.title, role: .destructive) { perform(pending.intent) }
            }
            Button(tr("Keep"), role: .cancel) {}
        } message: {
            if let pending { Text(confirmationMessage(pending)) }
        }
    }

    private func style(_ style: RowAction.Style) -> TraceButtonStyle.Kind {
        switch style {
        case .primary: return .primary
        case .secondary: return .secondary
        case .destructive: return .destructive
        }
    }

    private func confirmationMessage(_ action: RowAction) -> String {
        switch action.role {
        case .remove: return tr("It leaves the orchard and stops lending memory. It can knock again later.")
        case .cancelInstall, .delete: return tr("Each device deletes its part of the model. You can install it again later.")
        default: return ""
        }
    }
}
