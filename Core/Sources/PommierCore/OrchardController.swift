import Foundation

/// What the interface can ask of the orchard. The app provides the real implementation;
/// previews and tests use a mock. All calls come from the main actor.
@MainActor
public protocol OrchardController: AnyObject {
    /// Current state. Implementations publish changes through `onChange`.
    var snapshot: OrchardSnapshot { get }
    /// Called on the main actor after every change of `snapshot`.
    var onChange: (@MainActor () -> Void)? { get set }

    /// This device knocks at a discovered device's door.
    func knock(_ device: DeviceID)
    /// Answer a device that knocked here.
    func accept(_ device: DeviceID)
    func decline(_ device: DeviceID)
    /// Remove a member, at any time.
    func remove(_ device: DeviceID)
    /// Set how much memory THIS device lends (other devices decide for themselves).
    func setLentMemory(_ bytes: UInt64)

    /// Every hosting device downloads its own slice.
    func install(model repo: String)
    func delete(model repo: String)
    func start(model repo: String)
    func stop()
}
