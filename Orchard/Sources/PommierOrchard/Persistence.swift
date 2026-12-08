import Foundation
import PommierCore

/// What this device remembers between launches, in one JSON file of its data directory:
/// its members (mutual: both sides store each other), the knocks it sent, the memory it lends,
/// and the last orchard plan it knows.
public struct PersistedState: Codable, Equatable, Sendable {
    public struct Member: Codable, Equatable, Sendable {
        public var description: DeviceDescription
        public var since: Date
        /// This device accepted the member's knock but the member has not heard the answer yet:
        /// the answer is sent again until it gets through.
        public var answerPending: Bool
    }

    public var members: [DeviceID: Member] = [:]
    public var knocksSent: [DeviceID: Date] = [:]
    public var lentMemoryBytes: UInt64?
    public var plan: OrchardPlan?

    public init() {}
}

/// Reads and writes `PersistedState` atomically.
public final class StateFile: @unchecked Sendable {
    public let url: URL
    private let lock = NSLock()

    public init(url: URL) { self.url = url }

    public func load() -> PersistedState {
        lock.lock()
        defer { lock.unlock() }
        guard let data = try? Data(contentsOf: url) else { return PersistedState() }
        return (try? ControlCodec.decoder.decode(PersistedState.self, from: data)) ?? PersistedState()
    }

    public func save(_ state: PersistedState) {
        lock.lock()
        defer { lock.unlock() }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .millisecondsSince1970
        guard let data = try? encoder.encode(state) else { return }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? data.write(to: url, options: .atomic)
    }
}
