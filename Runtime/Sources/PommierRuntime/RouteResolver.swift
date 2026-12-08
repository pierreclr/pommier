import Foundation
import PommierCore
import PommierMesh

/// How a peer is named on the command line.
public enum PeerSpec: Equatable, Sendable {
    /// "host:port", "[v6]:port", "[fe80::1%en6]:port".
    case address(StageAddress)
    /// A Bonjour device id or display name.
    case bonjour(String)

    public init(parsing text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        if let address = StageAddress(parsing: trimmed) {
            self = .address(address)
        } else {
            self = .bonjour(trimmed)
        }
    }

    /// Splits a comma-separated route. Commas never appear in addresses or ids.
    public static func list(_ text: String) -> [PeerSpec] {
        text.split(separator: ",").map { PeerSpec(parsing: String($0)) }.filter {
            if case .bonjour(let name) = $0 { return !name.isEmpty }
            return true
        }
    }
}

/// Turns the peers named on the command line into route hops: device id, address, layers.
///
/// The wire protocol has no "describe yourself" message yet, so a hop's id and layers are
/// learnt from the node's own refusals, which carry them: a probe addressed to nobody is
/// refused with the node's id, and a pipeline hello for layers 0..<0 is refused with the layers
/// it hosts. Both refusals happen before any session is touched, so describing a node does not
/// disturb a conversation it is serving.
public struct RouteResolver: Sendable {
    public var me: DeviceID
    public var model: ModelFiles
    public var tuning: LinkTuning
    public var bonjourSeconds: TimeInterval
    public var report: @Sendable (String) -> Void

    public init(
        me: DeviceID, model: ModelFiles, tuning: LinkTuning, bonjourSeconds: TimeInterval = 5,
        report: @escaping @Sendable (String) -> Void
    ) {
        self.me = me
        self.model = model
        self.tuning = tuning
        self.bonjourSeconds = bonjourSeconds
        self.report = report
    }

    /// Resolves every peer and checks that the layers follow on from `after` (the origin's
    /// own slice end, or `nil` to skip that check).
    public func resolve(_ specs: [PeerSpec], after: Int?) async throws -> [RouteHop] {
        var hops: [RouteHop] = []
        for spec in specs {
            hops.append(try await resolve(spec))
        }
        var expected = after
        for hop in hops {
            if let start = expected, hop.layers.lowerBound != start {
                throw RuntimeError.peer(
                    "device \(hop.device) hosts layers \(hop.layers), but the route needs a stage starting at layer \(start)")
            }
            expected = hop.layers.upperBound
        }
        return hops
    }

    public func resolve(_ spec: PeerSpec) async throws -> RouteHop {
        let address: StageAddress
        var knownID: DeviceID?
        switch spec {
        case .address(let value):
            address = value
        case .bonjour(let name):
            guard let found = await DeviceScanner.find(name, seconds: bonjourSeconds, peerToPeer: tuning.peerToPeer)
            else {
                throw RuntimeError.peer("no device named \"\(name)\" found over Bonjour within \(Int(bonjourSeconds)) s")
            }
            address = found.address
            knownID = found.id
        }
        let device: DeviceID
        if let knownID {
            device = knownID
        } else {
            device = try await identify(address)
        }
        let layers = try await layersHosted(by: device, at: address)
        let hop = RouteHop(device: device, layers: layers, address: address)
        report("route: \(device) at \(address) hosts layers \(layers)")
        return hop
    }

    /// The id of the node at `address`.
    func identify(_ address: StageAddress) async throws -> DeviceID {
        do {
            _ = try await LinkProbe.measure(
                from: me, to: DeviceID("pommier.describe"), at: address, samples: 1, tuning: tuning, timeout: 5)
        } catch MeshError.refused(let code, let device, let message) {
            if code == .unauthorized { throw Self.notMember(device, me: me) }
            if code == .sliceMismatch { return device }
            throw RuntimeError.peer("\(address) refused: \(message)")
        } catch {
            throw RuntimeError.peer("cannot reach \(address): \(error)")
        }
        throw RuntimeError.peer("\(address) answered a probe addressed to nobody")
    }

    /// The layers the node `device` at `address` hosts.
    func layersHosted(by device: DeviceID, at address: StageAddress) async throws -> Range<Int> {
        let origin = PipelineOrigin(
            configuration: .init(
                device: me, modelRepo: model.repo, modelRevision: model.revision, stateWidth: model.stateWidth,
                stateDType: model.stateDType, route: [RouteHop(device: device, layers: 0..<0, address: address)],
                tuning: tuning),
            authorizer: AllowAnyAuthorizer())
        defer { origin.disconnect() }
        do {
            _ = try await origin.connect()
        } catch MeshError.refused(let code, let from, let message) {
            switch code {
            case .sliceMismatch:
                if let layers = Self.parseHostedLayers(message) { return layers }
                throw RuntimeError.peer("\(from) refused: \(message)")
            case .unauthorized:
                throw Self.notMember(from, me: me)
            case .modelMismatch:
                throw RuntimeError.peer("\(from) serves another model: \(message)")
            default:
                throw RuntimeError.peer("\(from) refused: \(message)")
            }
        } catch {
            throw RuntimeError.peer("cannot reach \(device) at \(address): \(error)")
        }
        throw RuntimeError.peer("\(device) accepted a route for layers 0..<0")
    }

    static func notMember(_ device: DeviceID, me: DeviceID) -> RuntimeError {
        .peer("device \(device) refuses this device (\(me)): start it with --allow-any or add \(me) to its --members")
    }

    /// Reads "…hosts layers 2..<4…" from a node's slice refusal.
    static func parseHostedLayers(_ message: String) -> Range<Int>? {
        guard let marker = message.range(of: "hosts layers ") else { return nil }
        let rest = message[marker.upperBound...]
        let token = rest.prefix { !$0.isWhitespace && $0 != "," }
        return LayerRange.parse(String(token))
    }
}
