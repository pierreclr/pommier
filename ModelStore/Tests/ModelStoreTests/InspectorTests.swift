import Foundation
import PommierCore
import XCTest

@testable import ModelStore

final class InspectorTests: XCTestCase {
    var directory: URL!

    override func setUpWithError() throws {
        directory = try makeTemporaryDirectory()
        HubStub.shared.reset([])
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    private func repository(_ id: String, _ model: FakeHybridModel, sha: String = "sha-1") -> StubRepository {
        StubRepository(id: id, sha: sha, files: model.files)
    }

    private func inspect(_ model: FakeHybridModel, id: String = "example-org/hybrid") async throws -> CheckpointInspector.Outcome {
        HubStub.shared.reset([repository(id, model)])
        return try await CheckpointInspector(source: makeStubHub()).inspect(repo: id, commit: "sha-1")
    }

    private func accepted(_ outcome: CheckpointInspector.Outcome, file: StaticString = #filePath, line: UInt = #line) throws -> InspectedCheckpoint {
        guard case .accepted(let entry) = outcome else {
            XCTFail("rejected: \(outcome)", file: file, line: line)
            throw XCTSkip()
        }
        return entry
    }

    private func rejection(_ outcome: CheckpointInspector.Outcome) -> String? {
        if case .rejected(let rejected) = outcome { return rejected.reason }
        return nil
    }

    // MARK: Family rules

    func testFamilyValidation() {
        let family = ModelFamily.qwen4Hybrid
        let good = FakeHybridModel().textConfig
        XCTAssertEqual(family.validate(good), [])
        XCTAssertEqual(family.layerCount(["text_config": good]), 4)
        XCTAssertEqual(family.layerCount(good), 4, "a text-only config without text_config")

        func problems(_ change: [String: Any]) -> [String] {
            var model = FakeHybridModel()
            model.textOverrides = change
            return family.validate(model.textConfig)
        }
        XCTAssertEqual(problems(["ple_layer_ids": [4]]), ["ple_layer_ids entry 4 is not a linear_attention layer (1-based)"])
        XCTAssertEqual(problems(["indexer_kv_heads": 2]), ["indexer_kv_heads must be 1, got 2"])
        XCTAssertEqual(problems(["layer_types": ["linear_attention", "linear_attention", "linear_attention", "linear_attention"]]),
            ["layer_types must mix linear_attention and full_attention"])
        XCTAssertEqual(problems(["layer_types": ["linear_attention", "full_attention"]]),
            ["layer_types has 2 entries for 4 layers", "ple_layer_ids entry 2 is not a linear_attention layer (1-based)"])
        XCTAssertEqual(problems(["ple_embed_dim": 30]), ["ple_embed_dim must divide into 4 n-gram heads"])
        XCTAssertEqual(problems(["eos_token_id": [Int]()]), ["eos_token_id must be an integer or a nonempty integer list"])
        XCTAssertEqual(problems(["rope_parameters": ["rope_theta": 1, "mrope_section": [1, 2]]]), ["rope_parameters.mrope_section must have 3 entries"])
        // `indexed_attention` counts as full attention, and an absent layer_types is derived.
        XCTAssertEqual(problems(["layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"]]), [])
        var derived = FakeHybridModel().textConfig
        derived["layer_types"] = nil
        XCTAssertEqual(family.validate(derived), [])
    }

    func testQuantizationLabels() {
        let family = ModelFamily.qwen4Hybrid
        XCTAssertEqual(family.quantization(["quantization": ["bits": 4, "group_size": 64, "mode": "affine"]], tensorDTypes: ["U32"]).label, "4-bit")
        XCTAssertEqual(family.quantization(["quantization": ["bits": 8, "group_size": 64]], tensorDTypes: ["U32"]).label, "8-bit")
        let mixed = family.quantization(
            ["quantization": ["bits": 4, "group_size": 64, "mode": "affine", "model.layers.0.mlp.gate": ["bits": 8, "group_size": 64, "mode": "affine"],
                "model.layers.1.mlp.gate": ["bits": 4, "group_size": 64, "mode": "affine"]]], tensorDTypes: ["U32"])
        XCTAssertEqual(mixed.label, "mixed 4–8-bit")
        XCTAssertEqual(mixed.overrideCount, 1)
        XCTAssertEqual(family.quantization(["quantization": ["bits": 4, "group_size": 32, "mode": "mxfp4"]], tensorDTypes: ["U8"]).label, "mxfp4")
        XCTAssertEqual(family.quantization([:], tensorDTypes: ["BF16"]).label, "bf16")
        XCTAssertEqual(family.quantization([:], tensorDTypes: ["BF16", "F8_E4M3"]).label, "fp8")
    }

    // MARK: Inspection

    func testTextCheckpointFigures() async throws {
        let model = FakeHybridModel()
        let entry = try accepted(try await inspect(model))
        let d = entry.descriptor
        XCTAssertEqual(d.repo, "example-org/hybrid")
        XCTAssertEqual(d.displayName, "hybrid · 4-bit · text")
        XCTAssertEqual(d.quantizationBits, 4)
        XCTAssertEqual(d.layerCount, 4)
        XCTAssertEqual(entry.layerMemoryBytes, FakeHybridModel.layerBytes)
        XCTAssertEqual(d.memoryBytesPerLayer, (FakeHybridModel.layerBytes.reduce(0, +) + 3) / 4)
        XCTAssertEqual(d.diskTableBytes, UInt64(2 * (FakeHybridModel.tableBytes + FakeHybridModel.tableScales)))
        XCTAssertEqual(d.diskTableLayer, 1)
        XCTAssertEqual(d.firstSliceExtraMemoryBytes, UInt64(FakeHybridModel.embedBytes))
        XCTAssertEqual(d.lastSliceExtraMemoryBytes, UInt64(FakeHybridModel.headBytes + FakeHybridModel.mixerBytes))
        XCTAssertEqual(d.totalDownloadBytes, FakeHybridModel.tensorBytes + UInt64(model.config.count + 120))
        XCTAssertEqual(entry.fastKernels.level, .full)
        XCTAssertTrue(entry.isTextOnly)
        XCTAssertEqual(entry.unusedBytes, 0)
        XCTAssertEqual(entry.visionTowerBytes, 0)
        XCTAssertEqual(entry.commit, "sha-1")

        // Only headers were read: no range reaches tensor data.
        let headerEnds = Dictionary(uniqueKeysWithValues: model.shards.map { ($0.name, $0.headerEnd) })
        let ranged = HubStub.shared.log.filter { $0.range != nil && $0.url.contains("cdn.models.test") }
        XCTAssertEqual(ranged.count, 4)  // length, then header, for each shard
        for request in ranged {
            let shard = headerEnds.keys.first { request.url.hasSuffix($0) }!
            let end = Int(request.range!.split(separator: "-").last!)!
            XCTAssertLessThan(end, headerEnds[shard]!, request.url)
        }
        XCTAssertFalse(HubStub.shared.log.contains { $0.url.contains(".safetensors") && $0.range == nil })
    }

    func testMultimodalCheckpointCountsItsVisionEncoderApart() async throws {
        var model = FakeHybridModel()
        model.layout = .multimodal
        let entry = try accepted(try await inspect(model))
        let text = try accepted(try await inspect(FakeHybridModel()))
        // Same language model: same figures; the vision encoder is counted apart, the MTP head
        // is never downloaded.
        XCTAssertEqual(entry.layerMemoryBytes, text.layerMemoryBytes)
        XCTAssertEqual(entry.descriptor.diskTableBytes, text.descriptor.diskTableBytes)
        XCTAssertEqual(entry.descriptor.firstSliceExtraMemoryBytes, text.descriptor.firstSliceExtraMemoryBytes)
        XCTAssertEqual(entry.descriptor.lastSliceExtraMemoryBytes, text.descriptor.lastSliceExtraMemoryBytes)
        XCTAssertFalse(entry.isTextOnly)
        XCTAssertEqual(entry.visionTowerBytes, UInt64(FakeHybridModel.visionBytes))
        XCTAssertEqual(entry.unusedBytes, UInt64(FakeHybridModel.mtpBytes))
        XCTAssertEqual(
            entry.descriptor.totalDownloadBytes - UInt64(model.config.count),
            text.descriptor.totalDownloadBytes - UInt64(FakeHybridModel().config.count) + UInt64(FakeHybridModel.visionBytes))
        XCTAssertEqual(entry.descriptor.displayName, "hybrid · 4-bit")

        // Slices of such a checkpoint keep their layers; only the first keeps the vision encoder,
        // none keeps the MTP head.
        let first = TensorSelector(layers: 0 ..< 2, totalLayers: 4, policy: .referenceCompatible, includeVision: true)
        XCTAssertTrue(first.keeps("vision_tower.blocks.0.attn.weight"))
        XCTAssertFalse(first.keeps("mtp.layers.0.mlp.weight"))
        let selector = TensorSelector(layers: 2 ..< 4, totalLayers: 4, policy: .referenceCompatible)
        XCTAssertTrue(selector.keeps("language_model.model.layers.2.mlp.switch_mlp.gate_proj.weight"))
        XCTAssertFalse(selector.keeps("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"))
        XCTAssertFalse(selector.keeps("vision_tower.blocks.0.attn.weight"))
        XCTAssertFalse(selector.keeps("mtp.layers.0.mlp.weight"))
        XCTAssertEqual(TensorSelector.classify("model.language_model.layers.7.x.weight"), TensorClassification(category: .layer, layer: 7))
        XCTAssertEqual(TensorSelector.classify("language_model.lm_head.weight").category, .outputHead)
    }

    func testOtherQuantizationsAreKeptAndFlagged() async throws {
        var eight = FakeHybridModel()
        eight.quantization = ["group_size": 64, "bits": 8, "mode": "affine"]
        let slow = try accepted(try await inspect(eight))
        XCTAssertEqual(slow.descriptor.quantizationBits, 8)
        XCTAssertEqual(slow.fastKernels.level, .none)
        XCTAssertTrue(slow.notes.contains { $0.contains("generic path") })

        var mixed = FakeHybridModel()
        mixed.quantization = ["group_size": 64, "bits": 4, "mode": "affine",
            "model.layers.0.mlp.switch_mlp.gate_proj": ["group_size": 64, "bits": 8, "mode": "affine"]]
        let partial = try accepted(try await inspect(mixed))
        XCTAssertEqual(partial.fastKernels.level, .partial)
        let kernelBytes = Double(4 * (FakeHybridModel.expertBytes + 2 * FakeHybridModel.expertScales) + 2 * (FakeHybridModel.tableBytes + FakeHybridModel.tableScales))
        let slowBytes = Double(FakeHybridModel.expertBytes + 2 * FakeHybridModel.expertScales)
        XCTAssertEqual(partial.fastKernels.fraction, (kernelBytes - slowBytes) / kernelBytes, accuracy: 1e-9)
        XCTAssertEqual(partial.quantization.label, "mixed 4–8-bit")

        var oddGroup = FakeHybridModel()
        oddGroup.quantization = ["group_size": 16, "bits": 4, "mode": "affine"]
        let odd = try accepted(try await inspect(oddGroup))
        XCTAssertEqual(odd.fastKernels.level, .none)
    }

    func testRejections() async throws {
        var other = FakeHybridModel()
        other.modelType = "llama"
        let outcomeOther = try await inspect(other)
        XCTAssertEqual(rejection(outcomeOther), "model_type llama is not supported by the engine")
        XCTAssertFalse(HubStub.shared.log.contains { $0.range != nil }, "no header read for an unsupported type")

        var missingLayer = FakeHybridModel()
        missingLayer.dropLayer = 2
        let outcomeMissinglayer = try await inspect(missingLayer)
        XCTAssertEqual(rejection(outcomeMissinglayer), "no weights for layers 2")

        var missingTable = FakeHybridModel()
        missingTable.dropTable = true
        let outcomeMissingtable = try await inspect(missingTable)
        XCTAssertEqual(rejection(outcomeMissingtable), "no n-gram table for PLE layers [1]")

        var missingKey = FakeHybridModel()
        missingKey.textOverrides = ["hc_count": NSNull()]
        let outcomeMissingkey = try await inspect(missingKey)
        XCTAssertEqual(rejection(outcomeMissingkey), "config.json lacks hc_count")

        HubStub.shared.reset([StubRepository(id: "example-org/no-weights", sha: "s", files: ["config.json": FakeHybridModel().config])])
        let outcome = try await CheckpointInspector(source: makeStubHub()).inspect(repo: "example-org/no-weights", commit: nil)
        XCTAssertEqual(rejection(outcome), "no safetensors weights")
    }

    // MARK: Supported models

    func testBuiltInList() {
        XCTAssertEqual(SupportedModels.defaultModel.repo, "mlx-community/Qwen4-35B-A3B-4bit")
        XCTAssertEqual(SupportedModels.all.count, 1)
        XCTAssertGreaterThan(SupportedModels.defaultModel.visionTowerBytes, 0)
        XCTAssertNil(SupportedModels.model(repo: "mlx-community/Qwen4-35B-A3B-4bit-text"))
        XCTAssertEqual(SupportedModels.all.filter(\.isDefault).count, 1)
        XCTAssertEqual(Set(SupportedModels.all.map(\.repo)).count, SupportedModels.all.count)
        for model in SupportedModels.all {
            let d = model.descriptor
            XCTAssertEqual(d.layerCount, 40, model.repo)
            XCTAssertGreaterThan(d.memoryBytesPerLayer, 0, model.repo)
            XCTAssertGreaterThan(d.diskTableBytes, 0, model.repo)
            XCTAssertEqual(d.diskTableLayer, 1, model.repo)
            XCTAssertGreaterThan(d.totalDownloadBytes, model.weightBytes, model.repo)
            XCTAssertEqual(model.fastKernels == .full, model.support == .measured, model.repo)
            XCTAssertTrue(model.repo.hasPrefix("mlx-community/Qwen4-35B-A3B-"), model.repo)
        }
        XCTAssertNil(SupportedModels.model(repo: "mlx-community/Qwen3.8-Flash-Next-4bit"))
    }

    func testVerificationRefusesUnknownAndMismatchingRepositories() async throws {
        do {
            _ = try await SupportedModels.verify(repo: "example-org/hybrid", source: makeStubHub())
            XCTFail("expected an error")
        } catch {
            XCTAssertEqual(error as? ModelStoreError, .unsupportedModel(repo: "example-org/hybrid", reasons: ["not in the list of supported models"]))
        }

        // A repository under a supported name whose content is something else.
        let repo = SupportedModels.defaultModel.repo
        HubStub.shared.reset([repository(repo, FakeHybridModel())])
        do {
            _ = try await SupportedModels.verify(repo: repo, source: makeStubHub())
            XCTFail("expected an error")
        } catch {
            guard case .unsupportedModel(_, let reasons) = error as? ModelStoreError else { return XCTFail("\(error)") }
            XCTAssertTrue(reasons.contains("layer count: expected 40, found 4"), "\(reasons)")
            XCTAssertTrue(reasons.contains { $0.hasPrefix("memory per layer:") })
        }

        // Rejected by the inspector (another architecture): the reason is passed on.
        var other = FakeHybridModel()
        other.modelType = "llama"
        HubStub.shared.reset([repository(repo, other)])
        do {
            _ = try await SupportedModels.verify(repo: repo, source: makeStubHub())
            XCTFail("expected an error")
        } catch {
            XCTAssertEqual(error as? ModelStoreError, .unsupportedModel(repo: repo, reasons: ["model_type llama is not supported by the engine"]))
        }
    }

    func testDifferencesOfAMatchingCheckpoint() async throws {
        let inspected = try accepted(try await inspect(FakeHybridModel()))
        var model = SupportedModels.defaultModel
        model.descriptor = inspected.descriptor
        model.weightBytes = inspected.descriptor.totalDownloadBytes - inspected.sideFileBytes
        model.descriptor.layerCount = inspected.descriptor.layerCount
        model.visionTowerBytes = inspected.visionTowerBytes
        XCTAssertEqual(SupportedModels.differences(model, inspected), [])
        model.visionTowerBytes = 1
        model.fastKernels = .none
        XCTAssertEqual(SupportedModels.differences(model, inspected), ["vision encoder bytes: expected 1, found 0", "fast kernels: expected none, found full"])
    }
}
