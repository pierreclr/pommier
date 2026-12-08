import Foundation
import ModelStore
import PommierCore

/// Slices on this device: downloaded ones under `root` (one directory per slice, see
/// `SliceStore`), plus, as a DEVELOPMENT SHORTCUT, a full local model directory that covers
/// every layer and is never downloaded nor deleted.
public final class SliceInstaller: SliceInstalling, @unchecked Sendable {
    public let store: SliceStore
    /// DEV SHORTCUT (`POMMIER_LOCAL_MODEL_DIR`): a full model directory used instead of downloads.
    public let localModelDirectory: URL?
    /// Repository the local directory stands for.
    public let localRepo: String
    private let source: @Sendable () -> SliceSource
    private let lock = NSLock()
    private var localLayerCount: Int?
    private var localIdentity: String?

    public init(
        root: URL, localModelDirectory: URL? = nil, localRepo: String = SupportedModels.defaultModel.repo,
        source: @escaping @Sendable () -> SliceSource = { HubSource() }
    ) {
        self.store = SliceStore(root: root)
        self.localModelDirectory = localModelDirectory
        self.localRepo = localRepo
        self.source = source
        if let localModelDirectory {
            localIdentity = try? ModelIdentity.identity(directory: localModelDirectory)
            localLayerCount = Self.layerCount(localModelDirectory)
        }
    }

    static func layerCount(_ directory: URL) -> Int? {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        let text = (root["text_config"] as? [String: Any]) ?? root
        return (text["num_hidden_layers"] as? NSNumber)?.intValue ?? (root["num_hidden_layers"] as? NSNumber)?.intValue
    }

    public func installed() -> [InstalledModel] {
        var byRepo: [String: InstalledModel] = [:]
        if localModelDirectory != nil, let count = localLayerCount {
            byRepo[localRepo] = InstalledModel(
                repo: localRepo, layers: [0..<count], bytesOnDisk: 0, identity: localIdentity, fromLocalDirectory: true)
        }
        for slice in (try? store.installedSlices()) ?? [] {
            let repo = slice.manifest.repo
            var entry = byRepo[repo] ?? InstalledModel(repo: repo, layers: [], bytesOnDisk: 0)
            entry.layers.append(slice.manifest.layers)
            entry.bytesOnDisk += UInt64(max(0, slice.bytesOnDisk))
            if entry.identity == nil { entry.identity = try? ModelIdentity.identity(directory: slice.directory) }
            byRepo[repo] = entry
        }
        return byRepo.values.sorted { $0.repo < $1.repo }
    }

    public func directory(repo: String, covering layers: Range<Int>) -> URL? {
        if let local = localModelDirectory, repo == localRepo, let count = localLayerCount, layers.upperBound <= count {
            return local
        }
        let slices = (try? store.installedSlices()) ?? []
        return slices.first {
            $0.manifest.repo == repo && $0.manifest.layers.lowerBound <= layers.lowerBound
                && layers.upperBound <= $0.manifest.layers.upperBound
                // The first slice must carry the tokenizer and processors: only a slice that
                // starts at layer 0 was downloaded with them.
                && (layers.lowerBound != 0 || $0.manifest.layers.lowerBound == 0)
        }?.directory
    }

    public func install(_ assignment: SliceAssignment, progress: @escaping @Sendable (Double) -> Void) async throws {
        if directory(repo: assignment.repo, covering: assignment.layers) != nil {
            progress(1)
            return
        }
        let source = source()
        // Refuse anything that is not a supported model, or no longer matches its entry.
        let inspected = try await SupportedModels.verify(repo: assignment.repo, source: source)
        let destination = store.directory(repo: assignment.repo, layers: assignment.layers)
        try FileManager.default.createDirectory(at: store.root, withIntermediateDirectories: true)
        let request = SliceRequest(
            repo: assignment.repo, revision: inspected.commit, layers: assignment.layers,
            totalLayers: assignment.modelLayerCount, destination: destination)
        let plan = try await SlicePlanner(source: source).plan(request)
        try await SliceDownloader(source: source).download(plan) { value in
            progress(value.fractionCompleted)
        }
        try prune(repo: assignment.repo, keeping: assignment.layers)
    }

    public func delete(repo: String) throws {
        for slice in (try? store.installedSlices()) ?? [] where slice.manifest.repo == repo {
            try store.delete(slice)
        }
        let prefix = repo.replacingOccurrences(of: "/", with: "--")
        for partial in (try? store.partialDownloads()) ?? [] where partial.destination.lastPathComponent.hasPrefix(prefix) {
            try store.discard(partial)
        }
    }

    public func prune(repo: String, keeping keep: Range<Int>) throws {
        for slice in (try? store.installedSlices()) ?? [] where slice.manifest.repo == repo {
            let layers = slice.manifest.layers
            let covers = layers.lowerBound <= keep.lowerBound && keep.upperBound <= layers.upperBound
            if !covers { try store.delete(slice) }
        }
    }

    public func diskBytes(repo: String) -> UInt64 {
        let prefix = repo.replacingOccurrences(of: "/", with: "--")
        let slices = ((try? store.installedSlices()) ?? []).filter { $0.manifest.repo == repo }.reduce(Int64(0)) { $0 + $1.bytesOnDisk }
        let partial = ((try? store.partialDownloads()) ?? []).filter { $0.destination.lastPathComponent.hasPrefix(prefix) }
            .reduce(Int64(0)) { $0 + $1.bytesOnDisk }
        return UInt64(max(0, slices + partial))
    }
}
