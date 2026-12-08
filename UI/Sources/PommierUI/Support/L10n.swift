import Foundation

/// Localization entry points. Every user-visible string goes through `tr` or `trf` with a
/// literal key, so a test can check that each key exists in every language.
public enum L10n {
    /// Forces a language ("en" or "fr") for renderings and tests; `nil` follows the system.
    nonisolated(unsafe) public static var languageOverride: String?

    /// Languages shipped in the package.
    public static let supportedLanguages = ["en", "fr"]

    /// The bundle holding the strings, narrowed to one language when overridden.
    public static var bundle: Bundle {
        if let language = languageOverride,
            let path = Bundle.module.path(forResource: language, ofType: "lproj"),
            let localized = Bundle(path: path)
        {
            return localized
        }
        return Bundle.module
    }

    /// Locale used to format numbers, sizes and durations, consistent with the language shown.
    public static var locale: Locale {
        switch languageOverride {
        case "fr": return Locale(identifier: "fr_FR")
        case "en": return Locale(identifier: "en_US")
        default:
            // Follow the language the bundle actually picked, with the user's region.
            let language = Bundle.module.preferredLocalizations.first ?? "en"
            if Locale.current.language.languageCode?.identifier == language { return .current }
            return Locale(identifier: language)
        }
    }

    /// Path of the strings file for one language, for tests.
    public static func stringsFileURL(language: String) -> URL? {
        Bundle.module.url(
            forResource: "Localizable", withExtension: "strings", subdirectory: nil,
            localization: language)
    }
}

/// Looks up a plain string.
func tr(_ key: String) -> String {
    L10n.bundle.localizedString(forKey: key, value: nil, table: nil)
}

/// Looks up a format string and fills it. Arguments are already formatted strings (`%@`).
func trf(_ key: String, _ arguments: String...) -> String {
    String(format: tr(key), locale: L10n.locale, arguments: arguments.map { $0 as CVarArg })
}
