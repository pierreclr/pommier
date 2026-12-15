import CoreGraphics
import Foundation
import PommierCore

/// The mesh as tokens really cross it: one node per device of the ring, one edge per physical
/// link in use, and the ring hop by hop. A hop carried through a third device uses the two
/// links that meet on that device; it never appears as a link between its two ends.
public struct MeshModel: Equatable, Sendable {
    public struct Node: Identifiable, Equatable, Sendable {
        public var id: DeviceID
        public var name: String
        public var kind: DeviceKind
        /// Place in the ring, from 1 (the device tokens leave from and come back to). `nil` for
        /// a device that only forwards.
        public var order: Int?
        public var isThisDevice: Bool
        public var isReachable: Bool
        /// "This device · Layers 1 to 14", "Layers 15 to 28", "Relay only".
        public var caption: String
    }

    /// One hop passing over an edge.
    public struct Traffic: Equatable, Sendable {
        /// Number of the hop, from 1.
        public var hop: Int
        /// Travels from the edge's `a` to its `b`; otherwise from `b` to `a`.
        public var forward: Bool
    }

    public struct Edge: Identifiable, Equatable, Sendable {
        /// Indices of its two ends in `nodes`, `a` before `b`.
        public var a: Int
        public var b: Int
        /// `nil`: the kind of link is not known.
        public var kind: LinkKind?
        /// Round trip of the hop that uses this link alone, when measured.
        public var latencyMilliseconds: Double?
        public var traffic: [Traffic]

        public var id: String { "\(a)-\(b)" }

        /// "Cable · 0.6 ms", "Wi-Fi".
        public var label: String { MeshModel.linkText(kind, latency: latencyMilliseconds) }
        public var symbol: String { MeshModel.linkSymbol(kind) }
    }

    /// One hop of the ring, in words.
    public struct Leg: Identifiable, Equatable, Sendable {
        /// Number of the hop, from 1.
        public var id: Int
        public var from: String
        public var to: String
        /// Name of the device that forwards this hop, if any.
        public var relay: String?
        /// "Cable · 0.6 ms", "Through Desk laptop (Cable + Cable) · 1.1 ms".
        public var detail: String
        public var symbol: String

        /// "Desk laptop → Study desktop"
        public var title: String { trf("%@ → %@", from, to) }
    }

    public var nodes: [Node]
    public var edges: [Edge]
    public var legs: [Leg]
    /// Every device of the ring is computing: tokens are going round.
    public var isFlowing: Bool

    /// `nil` when the snapshot gives no route (no model running, or route not built yet).
    public init?(snapshot: OrchardSnapshot) {
        let hops = snapshot.hops
        guard !hops.isEmpty else { return nil }
        let total = snapshot.placement.flatMap { placement in
            snapshot.models.first { $0.id == placement.model }?.descriptor.layerCount
        }

        // Nodes: the ring in the order tokens travel, then devices that only forward.
        var ids: [DeviceID] = []
        func add(_ id: DeviceID) { if !ids.contains(id) { ids.append(id) } }
        for hop in hops { add(hop.from) }
        for hop in hops { add(hop.to) }
        let ringCount = ids.count
        for hop in hops { if case .relayed(let via, _, _) = hop.route { add(via) } }

        var flowing = true
        nodes = ids.enumerated().map { index, id in
            let state = snapshot.devices.first { $0.id == id }
            let inRing = index < ringCount
            var parts: [String] = []
            if id == snapshot.thisDevice { parts.append(tr("This device")) }
            if state?.isReachable == false {
                parts.append(tr("Out of reach"))
            } else if let layers = state?.layers, !layers.isEmpty {
                parts.append(Format.layers(layers, of: total))
            } else if !inRing {
                parts.append(tr("Relay only"))
            }
            if inRing {
                if case .computing = state?.activity, state?.isReachable == true {} else { flowing = false }
            }
            return Node(
                id: id, name: state?.info.name ?? id.rawValue, kind: state?.info.kind ?? .other,
                order: inRing ? index + 1 : nil, isThisDevice: id == snapshot.thisDevice,
                isReachable: state?.isReachable ?? true, caption: parts.joined(separator: " · "))
        }
        isFlowing = flowing

        // Edges: the links each hop really uses.
        var built: [Edge] = []
        func use(_ from: DeviceID, _ to: DeviceID, _ kind: LinkKind?, _ latency: Double?, hop: Int) {
            guard let i = ids.firstIndex(of: from), let j = ids.firstIndex(of: to), i != j else { return }
            let known = kind == .thisDevice ? nil : kind
            let traffic = Traffic(hop: hop, forward: i < j)
            if let e = built.firstIndex(where: { $0.a == min(i, j) && $0.b == max(i, j) }) {
                built[e].kind = built[e].kind ?? known
                built[e].latencyMilliseconds = built[e].latencyMilliseconds ?? latency
                built[e].traffic.append(traffic)
            } else {
                built.append(Edge(a: min(i, j), b: max(i, j), kind: known, latencyMilliseconds: latency, traffic: [traffic]))
            }
        }
        var described: [Leg] = []
        func name(_ id: DeviceID) -> String { snapshot.devices.first { $0.id == id }?.info.name ?? id.rawValue }
        for (index, hop) in hops.enumerated() {
            let number = index + 1
            switch hop.route {
            case .direct(let kind):
                let known = kind == .thisDevice ? nil : kind
                use(hop.from, hop.to, kind, hop.latencyMilliseconds, hop: number)
                described.append(Leg(
                    id: number, from: name(hop.from), to: name(hop.to), relay: nil,
                    detail: Self.linkText(known, latency: hop.latencyMilliseconds), symbol: Self.linkSymbol(known)))
            case .relayed(let via, let inbound, let outbound):
                // The measured round trip covers both links: it belongs to the hop, not to either.
                use(hop.from, via, inbound, nil, hop: number)
                use(via, hop.to, outbound, nil, hop: number)
                let path = trf("Through %@ (%@ + %@)", name(via), Self.linkName(inbound), Self.linkName(outbound))
                described.append(Leg(
                    id: number, from: name(hop.from), to: name(hop.to), relay: name(via),
                    detail: hop.latencyMilliseconds.map { trf("%@ · %@", path, Format.milliseconds($0)) } ?? path,
                    symbol: "arrow.triangle.branch"))
            }
        }
        edges = built
        legs = described
    }

    /// How many devices form the ring (the others only forward).
    public var ringCount: Int { nodes.filter { $0.order != nil }.count }

    /// One sentence per hop, for VoiceOver.
    public var accessibilitySummary: String {
        legs.map { trf("%@: %@", $0.title, $0.detail) }.joined(separator: ". ")
    }

    static func linkName(_ kind: LinkKind?) -> String {
        switch kind {
        case .wired: return tr("Cable")
        case .wifi: return tr("Wi-Fi")
        case .directWireless: return tr("Direct wireless")
        case .thisDevice, nil: return tr("Unknown link")
        }
    }

    static func linkText(_ kind: LinkKind?, latency: Double?) -> String {
        guard let latency else { return linkName(kind) }
        return trf("%@ · %@", linkName(kind), Format.milliseconds(latency))
    }

    static func linkSymbol(_ kind: LinkKind?) -> String {
        switch kind {
        case .wired: return "cable.connector"
        case .wifi: return "wifi"
        case .directWireless: return "antenna.radiowaves.left.and.right"
        case .thisDevice, nil: return "questionmark"
        }
    }
}

/// Where the nodes of a mesh go: on a ring, in the order tokens travel, clockwise.
public enum MeshGeometry {
    /// Positions in the unit square (y down) for `count` nodes: two side by side, three as a
    /// triangle with the first on top, four as a rectangle from the top-left corner, more on
    /// an ellipse. The set always spans the whole square, except for a single node (centre).
    public static func unitPositions(count: Int) -> [CGPoint] {
        guard count > 1 else { return count == 1 ? [CGPoint(x: 0.5, y: 0.5)] : [] }
        if count == 2 { return [CGPoint(x: 0, y: 0.5), CGPoint(x: 1, y: 0.5)] }
        let start = count == 4 ? -135.0 : -90.0
        let raw = (0..<count).map { index -> CGPoint in
            let angle = (start + 360.0 * Double(index) / Double(count)) * .pi / 180
            return CGPoint(x: cos(angle), y: sin(angle))
        }
        let xs = raw.map(\.x), ys = raw.map(\.y)
        let (minX, maxX, minY, maxY) = (xs.min()!, xs.max()!, ys.min()!, ys.max()!)
        return raw.map { CGPoint(x: ($0.x - minX) / (maxX - minX), y: ($0.y - minY) / (maxY - minY)) }
    }

    /// The part of the segment from `p` to `q` left once `inset` is cut off at each end, or
    /// `nil` when nothing is left.
    public static func trimmed(from p: CGPoint, to q: CGPoint, inset: CGFloat) -> (CGPoint, CGPoint)? {
        let length = hypot(q.x - p.x, q.y - p.y)
        guard length > inset * 2 + 1 else { return nil }
        let ux = (q.x - p.x) / length, uy = (q.y - p.y) / length
        return (CGPoint(x: p.x + ux * inset, y: p.y + uy * inset), CGPoint(x: q.x - ux * inset, y: q.y - uy * inset))
    }
}
