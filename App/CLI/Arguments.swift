import Foundation

/// A minimal parser: `--name value`, `--flag`, nothing positional.
struct Arguments {
    private var values: [String: String] = [:]
    /// Every value of each option, in order, for repeatable options.
    private var lists: [String: [String]] = [:]
    private var flags: Set<String> = []
    private(set) var used: Set<String> = []

    init(_ arguments: [String], flags known: Set<String>) throws {
        var index = 0
        while index < arguments.count {
            let argument = arguments[index]
            guard argument.hasPrefix("--") else { throw CLIError.usage("unexpected argument \"\(argument)\"") }
            let name = String(argument.dropFirst(2))
            if let equal = name.firstIndex(of: "=") {
                let key = String(name[..<equal]), value = String(name[name.index(after: equal)...])
                values[key] = value
                lists[key, default: []].append(value)
            } else if known.contains(name) {
                flags.insert(name)
            } else {
                guard index + 1 < arguments.count else { throw CLIError.usage("--\(name) needs a value") }
                values[name] = arguments[index + 1]
                lists[name, default: []].append(arguments[index + 1])
                index += 1
            }
            index += 1
        }
    }

    mutating func flag(_ name: String) -> Bool {
        used.insert(name)
        return flags.contains(name)
    }

    mutating func string(_ name: String) -> String? {
        used.insert(name)
        return values[name]
    }

    /// Every value of a repeatable option (`--image a.png --image b.png`).
    mutating func strings(_ name: String) -> [String] {
        used.insert(name)
        return lists[name] ?? []
    }

    mutating func required(_ name: String) throws -> String {
        guard let value = string(name) else { throw CLIError.usage("missing --\(name)") }
        return value
    }

    mutating func int(_ name: String, default fallback: Int) throws -> Int {
        guard let text = string(name) else { return fallback }
        guard let value = Int(text) else { throw CLIError.usage("--\(name) expects a number, got \"\(text)\"") }
        return value
    }

    mutating func double(_ name: String, default fallback: Double) throws -> Double {
        guard let text = string(name) else { return fallback }
        guard let value = Double(text) else { throw CLIError.usage("--\(name) expects a number, got \"\(text)\"") }
        return value
    }

    /// Fails on options nobody read (typos).
    func checkAllUsed() throws {
        let unknown = Set(values.keys).union(flags).subtracting(used)
        if let first = unknown.sorted().first { throw CLIError.usage("unknown option --\(first)") }
    }
}

enum CLIError: Error, CustomStringConvertible {
    case usage(String)
    var description: String {
        switch self {
        case .usage(let text): return text
        }
    }
}
