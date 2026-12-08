import Foundation
import XCTest

@testable import ModelStore

final class SelectionTests: XCTestCase {
    func testClassification() {
        let cases: [(String, TensorCategory, Int?)] = [
            ("model.layers.7.mlp.experts.gate_proj.weight", .layer, 7),
            ("model.layers.12.self_attn.q_proj.scales", .layer, 12),
            ("model.layers.1.ple.ple_embedding.ngram_embedding.3.weight", .ngramTable, 1),
            ("model.ngram_embedding.weight", .ngramTable, nil),
            ("model.embed_tokens.weight", .inputEmbedding, nil),
            ("lm_head.biases", .outputHead, nil),
            ("model.norm.weight", .finalNorm, nil),
            ("model.hyper_connection_mixer.hc_norm.weight", .finalNorm, nil),
            ("model.layers.x.weight", .other, nil),
            ("model.layersX.1.weight", .other, nil),
            ("vision_tower.patch_embed.weight", .vision, nil), ("mtp.layers.0.weight", .mtp, nil),
        ]
        for (name, category, layer) in cases {
            XCTAssertEqual(TensorSelector.classify(name), TensorClassification(category: category, layer: layer), name)
        }
    }

    func testReferenceCompatibleRule() {
        let middle = TensorSelector(layers: 23 ..< 40, totalLayers: 40, policy: .referenceCompatible)
        XCTAssertTrue(middle.keeps("model.layers.23.mlp.weight"))
        XCTAssertTrue(middle.keeps("model.layers.39.mlp.weight"))
        XCTAssertFalse(middle.keeps("model.layers.22.mlp.weight"))
        XCTAssertFalse(middle.keeps("model.layers.40.mlp.weight"))
        // Every non-layer tensor goes everywhere, as in the reference script.
        XCTAssertTrue(middle.keeps("model.embed_tokens.weight"))
        XCTAssertTrue(middle.keeps("lm_head.weight"))
        XCTAssertTrue(middle.keeps("model.hyper_connection_mixer.hc_norm.weight"))
        XCTAssertTrue(middle.keeps("model.ngram_embedding.weight"))
    }

    /// The n-gram rule: a table under a layer follows that layer, whatever the policy.
    func testNgramTablesFollowTheirLayer() {
        let ngram = "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"
        for policy in SelectionPolicy.allCases {
            XCTAssertTrue(TensorSelector(layers: 0 ..< 23, totalLayers: 40, policy: policy).keeps(ngram))
            XCTAssertTrue(TensorSelector(layers: 1 ..< 2, totalLayers: 40, policy: policy).keeps(ngram))
            XCTAssertFalse(TensorSelector(layers: 0 ..< 1, totalLayers: 40, policy: policy).keeps(ngram))
            XCTAssertFalse(TensorSelector(layers: 2 ..< 40, totalLayers: 40, policy: policy).keeps(ngram))
            XCTAssertFalse(TensorSelector(layers: 23 ..< 40, totalLayers: 40, policy: policy).keeps(ngram))
        }
        // A table outside the layers: everywhere for the reference rule, first slice only otherwise.
        XCTAssertTrue(TensorSelector(layers: 23 ..< 40, totalLayers: 40, policy: .referenceCompatible).keeps("model.ngram_embedding.w"))
        XCTAssertFalse(TensorSelector(layers: 23 ..< 40, totalLayers: 40, policy: .minimal).keeps("model.ngram_embedding.w"))
        XCTAssertTrue(TensorSelector(layers: 0 ..< 23, totalLayers: 40, policy: .minimal).keeps("model.ngram_embedding.w"))
    }

    func testMinimalRule() {
        let first = TensorSelector(layers: 0 ..< 23, totalLayers: 40, policy: .minimal)
        let middle = TensorSelector(layers: 10 ..< 20, totalLayers: 40, policy: .minimal)
        let last = TensorSelector(layers: 23 ..< 40, totalLayers: 40, policy: .minimal)
        let whole = TensorSelector(layers: 0 ..< 40, totalLayers: 40, policy: .minimal)

        XCTAssertTrue(first.keeps("model.embed_tokens.weight"))
        XCTAssertFalse(first.keeps("lm_head.weight"))
        XCTAssertFalse(first.keeps("model.hyper_connection_mixer.hc_norm.weight"))

        XCTAssertFalse(middle.keeps("model.embed_tokens.weight"))
        XCTAssertFalse(middle.keeps("lm_head.weight"))
        XCTAssertFalse(middle.keeps("model.norm.weight"))
        XCTAssertTrue(middle.keeps("some.unknown.tensor"))

        XCTAssertFalse(last.keeps("model.embed_tokens.weight"))
        XCTAssertTrue(last.keeps("lm_head.weight"))
        XCTAssertTrue(last.keeps("model.hyper_connection_mixer.hc_norm.weight"))

        for name in ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"] {
            XCTAssertTrue(whole.keeps(name))
        }

        // Tied embeddings: the last slice needs the embedding to compute the logits.
        let tiedLast = TensorSelector(layers: 23 ..< 40, totalLayers: 40, policy: .minimal, tiedEmbeddings: true)
        XCTAssertTrue(tiedLast.keeps("model.embed_tokens.weight"))
    }

    func testPythonCompatibleJSON() throws {
        let source = #"{"b":1,"a":{"z":[1,-0,2.50],"y":"caf\u00e9 \ud83d\ude00 \"q\" \\ \/ \n\t\u0001\u007f"},"b":3,"c":null,"d":true}"#
        let value = try JSONValue.parse(Array(source.utf8))
        // Python: json.dumps(json.loads(source), separators=(",", ":"))
        let expected = #"{"b":3,"a":{"z":[1,0,2.5],"y":"caf\u00e9 \ud83d\ude00 \"q\" \\ / \n\t\u0001\u007f"},"c":null,"d":true}"#
        XCTAssertEqual(String(decoding: value.pythonCompactEncoded(), as: UTF8.self), expected)
    }

    func testChunkCoalescingAndSplitting() {
        func tensor(_ name: String, _ source: Range<Int64>, _ destination: Int64) -> PlannedTensor {
            PlannedTensor(
                name: name, category: .layer, layer: 0, shard: "s", sourceRange: source,
                destinationRange: destination ..< destination + Int64(source.count))
        }
        // Adjacent in the source, in another order in the destination.
        let tensors = [
            tensor("a", 100 ..< 150, 1000), tensor("b", 50 ..< 100, 1050), tensor("c", 150 ..< 160, 900),
            tensor("d", 200 ..< 210, 1100), tensor("empty", 210 ..< 210, 1110),
        ]
        let merged = SlicePlanner.chunks(for: tensors, shardOrder: ["s"], maximumGap: 0, maximumRequest: 1 << 20)
        XCTAssertEqual(merged.map(\.sourceRange), [50 ..< 160, 200 ..< 210])
        XCTAssertEqual(
            merged[0].segments,
            [
                .init(offsetInChunk: 0, length: 50, destinationOffset: 1050),
                .init(offsetInChunk: 50, length: 50, destinationOffset: 1000),
                .init(offsetInChunk: 100, length: 10, destinationOffset: 900),
            ])

        let gapped = SlicePlanner.chunks(for: tensors, shardOrder: ["s"], maximumGap: 40, maximumRequest: 1 << 20)
        XCTAssertEqual(gapped.map(\.sourceRange), [50 ..< 210])

        let split = SlicePlanner.chunks(for: tensors, shardOrder: ["s"], maximumGap: 0, maximumRequest: 32)
        XCTAssertEqual(split.map(\.sourceRange), [50 ..< 82, 82 ..< 114, 114 ..< 146, 146 ..< 160, 200 ..< 210])
        XCTAssertEqual(split.map(\.index), [0, 1, 2, 3, 4])
        // Every kept byte lands exactly once at the right place.
        var placed = [Int64: Int64]()
        for chunk in split {
            for segment in chunk.segments {
                for offset in 0 ..< segment.length {
                    XCTAssertNil(placed[segment.destinationOffset + offset])
                    placed[segment.destinationOffset + offset] = chunk.sourceRange.lowerBound + segment.offsetInChunk + offset
                }
            }
        }
        for tensor in tensors {
            for offset in 0 ..< Int64(tensor.sourceRange.count) {
                XCTAssertEqual(placed[tensor.destinationRange.lowerBound + offset], tensor.sourceRange.lowerBound + offset)
            }
        }
    }
}
