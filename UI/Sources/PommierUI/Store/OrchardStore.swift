import Foundation
import Observation
import PommierCore

/// Everything a control can ask of the orchard. Each case maps to exactly one
/// `OrchardController` call; views never call the controller directly.
public enum OrchardIntent: Hashable, Sendable {
    case knock(DeviceID)
    case accept(DeviceID)
    case decline(DeviceID)
    case remove(DeviceID)
    case setLentMemory(UInt64)
    case install(model: String)
    case delete(model: String)
    case start(model: String)
    case stop
}

/// Observable bridge between a controller and the views: mirrors its snapshot and keeps the
/// little state the contract does not carry (knocks sent from here).
@MainActor
@Observable
public final class OrchardStore {
    public private(set) var snapshot: OrchardSnapshot
    /// Devices this device knocked at and that have not answered yet. The contract has no
    /// "knock sent" state, so the interface remembers it until the device becomes a member
    /// or disappears.
    public private(set) var pendingKnocks: Set<DeviceID> = []
    /// Last model the user asked to install or start; used to attribute a placement failure.
    public private(set) var lastRequestedModel: String?

    @ObservationIgnored public let controller: any OrchardController

    public init(controller: any OrchardController) {
        self.controller = controller
        self.snapshot = controller.snapshot
        controller.onChange = { [weak self] in self?.refresh() }
    }

    /// Reads the controller's snapshot again.
    public func refresh() {
        snapshot = controller.snapshot
        let stillWaiting = Set(
            snapshot.devices.filter { $0.membership == .discovered }.map(\.id))
        // A controller that reports the knocks it sent is the reference; the interface's own
        // memory only covers controllers that do not.
        pendingKnocks.formUnion(snapshot.knocksSent)
        pendingKnocks.formIntersection(stillWaiting)
    }

    /// Performs one intent through the controller.
    public func perform(_ intent: OrchardIntent) {
        switch intent {
        case .knock(let device):
            pendingKnocks.insert(device)
            controller.knock(device)
        case .accept(let device): controller.accept(device)
        case .decline(let device): controller.decline(device)
        case .remove(let device): controller.remove(device)
        case .setLentMemory(let bytes): controller.setLentMemory(bytes)
        case .install(let repo):
            lastRequestedModel = repo
            controller.install(model: repo)
        case .delete(let repo): controller.delete(model: repo)
        case .start(let repo):
            lastRequestedModel = repo
            controller.start(model: repo)
        case .stop: controller.stop()
        }
    }

    // MARK: Derived state shared by several screens

    /// The device running this interface, once it has described itself.
    public var thisDevice: DeviceState? {
        snapshot.devices.first { $0.id == snapshot.thisDevice }
    }

    /// The orchard is still starting: not even this device is in the snapshot yet. The
    /// contract has no explicit "loading" flag, so this is the loading state of every screen.
    public var isStarting: Bool { thisDevice == nil }

    public var runningModel: ModelState? { snapshot.models.first { $0.isRunning } }

    /// Devices knocking here, in the order they arrived. The pop-up shows the first one;
    /// answering it brings up the next.
    public var knockQueue: [DeviceState] { snapshot.devices.filter { $0.membership == .knocking } }
}
