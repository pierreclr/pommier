import Foundation

#if canImport(UIKit)
    import UIKit
#endif

/// Keeps the device awake while a stage is loaded. iPadOS cuts GPU access to apps that leave the
/// foreground, so the screen must stay on there; macOS only needs to stay out of idle sleep.
public final class KeepAwake: @unchecked Sendable {
    private let lock = NSLock()
    #if os(macOS)
        private var activity: NSObjectProtocol?
    #endif
    private var active = false

    public init() {}

    deinit { stop() }

    public func start(reason: String = "A Pommier stage is loaded") {
        lock.lock()
        defer { lock.unlock() }
        guard !active else { return }
        active = true
        #if os(macOS)
            activity = ProcessInfo.processInfo.beginActivity(
                options: [.idleSystemSleepDisabled, .userInitiated], reason: reason)
        #elseif canImport(UIKit)
            DispatchQueue.main.async { UIApplication.shared.isIdleTimerDisabled = true }
        #endif
    }

    public func stop() {
        lock.lock()
        defer { lock.unlock() }
        guard active else { return }
        active = false
        #if os(macOS)
            if let activity { ProcessInfo.processInfo.endActivity(activity) }
            activity = nil
        #elseif canImport(UIKit)
            DispatchQueue.main.async { UIApplication.shared.isIdleTimerDisabled = false }
        #endif
    }
}
