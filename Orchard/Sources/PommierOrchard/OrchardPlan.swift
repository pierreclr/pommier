import Foundation
import PommierCore

/// What the orchard is doing with a model, decided by the coordinating device (the one where
/// Install or Start was pressed) and sent to every member, so every device shows the same page.
public struct OrchardPlan: Codable, Hashable, Sendable {
    public enum Goal: String, Codable, Hashable, Sendable {
        /// Every hosting device has its slice on disk.
        case installed
        /// The model answers on the coordinator's local endpoint.
        case serving
        /// The model was deleted: nothing placed, nothing on disk.
        case removed
    }

    public enum Phase: Codable, Hashable, Sendable {
        /// Hosts are downloading their slices.
        case installing
        /// Every slice is on disk; nothing loaded.
        case installed
        /// Hosts are loading their slices; the pipeline is being connected.
        case loading
        case serving
        /// Serving was asked for, but a host is missing or reloading. Resumes by itself.
        case paused(reason: String)
        /// Needs the user: a download or a load failed (Try again or Stop).
        case failed(message: String)
    }

    /// Supported model repository.
    public var model: String
    public var coordinator: DeviceID
    public var placement: Placement
    public var goal: Goal
    public var phase: Phase
    /// Layers the pipeline runs (the model's count, or fewer in a development orchard).
    public var pipelineLayerCount: Int
    /// The model's real layer count.
    public var modelLayerCount: Int
    /// The last stage answers with tokens before the model's last layer (development).
    public var finalStageShortcut: Bool
    /// Identity of the language model every stage must share.
    public var identity: String
    /// Peer-to-peer Wi-Fi on the pipeline links: on only when a chosen path is the direct link.
    public var peerToPeer: Bool
    /// Path chosen per host, as the coordinator measured it.
    public var paths: [DeviceID: LinkPath]
    /// The ring as the coordinator routed it, hop by hop (direct or through a relay), with the
    /// round trips it measured. Nothing until the route is built, or from an older build.
    public var hops: [PipelineHop]?
    /// The host that holds the vision tower and encodes the images for the origin (DEVELOPMENT:
    /// the `vision` intent). `nil`: the origin encodes when its directory holds the tower.
    public var visionHost: DeviceID?
    /// Grows with every change; the newest plan wins.
    public var revision: UInt64
    public var updatedAt: Date

    public init(
        model: String, coordinator: DeviceID, placement: Placement, goal: Goal, phase: Phase,
        pipelineLayerCount: Int, modelLayerCount: Int, finalStageShortcut: Bool, identity: String,
        peerToPeer: Bool, paths: [DeviceID: LinkPath] = [:], revision: UInt64 = 1, updatedAt: Date = Date()
    ) {
        self.model = model
        self.coordinator = coordinator
        self.placement = placement
        self.goal = goal
        self.phase = phase
        self.pipelineLayerCount = pipelineLayerCount
        self.modelLayerCount = modelLayerCount
        self.finalStageShortcut = finalStageShortcut
        self.identity = identity
        self.peerToPeer = peerToPeer
        self.paths = paths
        self.revision = revision
        self.updatedAt = updatedAt
    }

    /// Is `other` newer than this plan?
    public func isSuperseded(by other: OrchardPlan) -> Bool {
        if other.updatedAt != updatedAt { return other.updatedAt > updatedAt }
        if other.revision != revision { return other.revision > revision }
        return other.coordinator.rawValue > coordinator.rawValue
    }

    public var hosts: [DeviceID] { placement.slices.map(\.device) }

    public func slice(of device: DeviceID) -> Placement.Slice? {
        placement.slices.first { $0.device == device }
    }

    /// The stage a host must load.
    public func stageSpec(for slice: Placement.Slice) -> StageSpec {
        StageSpec(
            repo: model, layers: slice.layers,
            finalStage: finalStageShortcut && slice.layers.upperBound == pipelineLayerCount,
            identity: identity, modelLayerCount: modelLayerCount, peerToPeer: peerToPeer, visionHost: visionHost)
    }

    public var isRunning: Bool {
        guard goal == .serving else { return false }
        switch phase {
        case .loading, .serving, .paused: return true
        case .failed, .installing, .installed: return false
        }
    }
}
