import PommierCore
import SwiftUI

#if canImport(AppKit)
    import AppKit
#elseif canImport(UIKit)
    import UIKit
#endif

/// A block of code with its own copy button.
struct SnippetBlock: View {
    var text: String
    var label: String
    @Binding var copied: String?

    var body: some View {
        VStack(alignment: .trailing, spacing: 0) {
            ScrollView(.horizontal) {
                Text(text)
                    .font(.system(.callout, design: .monospaced))
                    .textSelection(.enabled)
                    .fixedSize(horizontal: true, vertical: true)
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .scrollIndicators(.hidden)
            CopyButton(text: text, label: label, copied: $copied, compact: false)
                .padding([.trailing, .bottom], 10)
        }
        .background(RoundedRectangle(cornerRadius: 8).fill(Theme.wash))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Theme.ink.opacity(0.55), lineWidth: 1))
    }
}

struct FieldRow: View {
    var name: String
    var value: String
    var note: String? = nil
    @Binding var copied: String?

    var body: some View {
        GridRow {
            Text(name).engravedLabel()
            VStack(alignment: .leading, spacing: 3) {
                Text(value)
                    .font(.system(.callout, design: .monospaced))
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                if let note {
                    Text(note)
                        .font(.caption)
                        .foregroundStyle(Theme.secondaryInk)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            CopyButton(text: value, label: trf("Copy %@", name), copied: $copied, compact: true)
        }
    }
}

struct CopyButton: View {
    var text: String
    var label: String
    @Binding var copied: String?
    var compact = false

    var body: some View {
        let done = copied == text
        Button {
            Pasteboard.copy(text)
            copied = text
        } label: {
            if compact {
                Image(systemName: done ? "checkmark" : "doc.on.doc")
                    .frame(width: 16)
            } else {
                Label(done ? tr("Copied") : tr("Copy"), systemImage: done ? "checkmark" : "doc.on.doc")
            }
        }
        .buttonStyle(.trace(compact ? .secondary : .primary))
        .accessibilityLabel(label)
        .accessibilityValue(done ? tr("Copied") : "")
    }
}

enum Pasteboard {
    @MainActor static func copy(_ text: String) {
        #if canImport(AppKit)
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
        #elseif canImport(UIKit)
            UIPasteboard.general.string = text
        #endif
    }
}
