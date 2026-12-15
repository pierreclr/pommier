import Foundation
import PommierCore

/// Locale-aware formatting of the figures the interface shows.
public enum Format {
    /// Memory sizes, binary units as the system shows RAM ("16 GB", "11,5 Go").
    /// At most one decimal, dropped when it is zero.
    public static func memory(_ bytes: UInt64, locale: Locale = L10n.locale) -> String {
        size(Double(bytes), base: 1024, locale: locale)
    }

    /// Download and disk sizes, decimal units as Finder shows them.
    public static func disk(_ bytes: UInt64, locale: Locale = L10n.locale) -> String {
        size(Double(bytes), base: 1000, locale: locale)
    }

    private static func size(_ bytes: Double, base: Double, locale: Locale) -> String {
        let gb = bytes / (base * base * base)
        if gb >= 1 {
            let value = gb >= 100 ? gb.rounded() : (gb * 10).rounded() / 10
            return trf("%@ GB", number(value, digits: value == value.rounded() ? 0 : 1, locale: locale))
        }
        let mb = bytes / (base * base)
        if mb >= 1 { return trf("%@ MB", number(mb.rounded(), digits: 0, locale: locale)) }
        return bytes == 0 ? trf("%@ GB", number(0, digits: 0, locale: locale)) : trf("%@ KB", number(max(1, (bytes / base).rounded()), digits: 0, locale: locale))
    }

    /// A fraction 0...1 as a whole percentage ("42 %" in French).
    public static func percent(_ fraction: Double, locale: Locale = L10n.locale) -> String {
        let clamped = min(max(fraction.isFinite ? fraction : 0, 0), 1)
        return clamped.formatted(.percent.precision(.fractionLength(0)).locale(locale))
    }

    /// A decimal number with a fixed count of fraction digits.
    public static func number(_ value: Double, digits: Int, locale: Locale = L10n.locale) -> String {
        value.formatted(.number.precision(.fractionLength(digits)).locale(locale))
    }

    /// An integer with grouping ("12,480" / "12 480").
    public static func integer(_ value: Int, locale: Locale = L10n.locale) -> String {
        value.formatted(.number.locale(locale))
    }

    /// Generation speed, one decimal ("24.6 tk/s").
    public static func tokensPerSecond(_ value: Double) -> String {
        trf("%@ tokens/s", number(value, digits: 1))
    }

    /// Milliseconds: one decimal below 10 ms, none above ("4.2 ms", "21 ms").
    public static func milliseconds(_ value: Double) -> String {
        trf("%@ ms", number(value, digits: value < 10 ? 1 : 0))
    }

    /// Human numbering of a layer range, counted from 1: `0..<23` reads "Layers 1 to 23".
    public static func layers(_ range: Range<Int>) -> String {
        if range.count <= 1 {
            return trf("Layer %@", String(range.lowerBound + 1))
        }
        return trf("Layers %@ to %@", String(range.lowerBound + 1), String(range.upperBound))
    }

    /// Same, with the model's total ("Layers 1 to 23 of 40"), so the last device ends on the total.
    public static func layers(_ range: Range<Int>, of total: Int?) -> String {
        guard let total else { return layers(range) }
        if range.count <= 1 {
            return trf("Layer %@ of %@", String(range.lowerBound + 1), String(total))
        }
        return trf(
            "Layers %@ to %@ of %@", String(range.lowerBound + 1), String(range.upperBound),
            String(total))
    }
}
