import XCTest
@testable import PommierMesh

final class TokenSamplerTests: XCTestCase {
    private let candidates = [
        TokenCandidate(id: 10, logit: 5), TokenCandidate(id: 11, logit: 4.5),
        TokenCandidate(id: 12, logit: 4), TokenCandidate(id: 13, logit: -20),
    ]

    func testGreedyTakesTheBestAndFallsBackWithoutCandidates() {
        var sampler = TokenSampler(options: .greedy)
        XCTAssertEqual(sampler.pick(candidates: candidates, fallback: 99), 10)
        XCTAssertEqual(sampler.pick(candidates: [], fallback: 99), 99)
        var hot = TokenSampler(options: SamplingOptions(temperature: 1, topK: 20, topP: 0.95, seed: 1))
        XCTAssertEqual(hot.pick(candidates: [], fallback: 99), 99)
    }

    func testSameSeedSameDrawsAndSeveralTokensAreDrawn() {
        let options = SamplingOptions(temperature: 1, topK: 20, topP: 1, seed: 42)
        var a = TokenSampler(options: options), b = TokenSampler(options: options)
        let first = (0..<200).map { _ in a.pick(candidates: candidates, fallback: 0) }
        let second = (0..<200).map { _ in b.pick(candidates: candidates, fallback: 0) }
        XCTAssertEqual(first, second)
        XCTAssertEqual(Set(first), [10, 11, 12])  // 13 is e^-25 less likely: never in 200 draws
        XCTAssertGreaterThan(first.filter { $0 == 10 }.count, first.filter { $0 == 12 }.count)
    }

    func testTopKAndTopPCutTheTail() {
        var topK = TokenSampler(options: SamplingOptions(temperature: 1, topK: 2, topP: 1, seed: 7))
        XCTAssertTrue((0..<200).allSatisfy { _ in [10, 11].contains(topK.pick(candidates: candidates, fallback: 0)) })
        // Probabilities are about 0.51, 0.31, 0.19: 0.5 keeps the first only, 0.8 the first two.
        var half = TokenSampler(options: SamplingOptions(temperature: 1, topK: 20, topP: 0.5, seed: 7))
        XCTAssertTrue((0..<100).allSatisfy { _ in half.pick(candidates: candidates, fallback: 0) == 10 })
        var most = TokenSampler(options: SamplingOptions(temperature: 1, topK: 20, topP: 0.8, seed: 7))
        XCTAssertEqual(Set((0..<200).map { _ in most.pick(candidates: candidates, fallback: 0) }), [10, 11])
    }

    func testPresencePenaltyMovesAwayFromTokensAlreadyUsed() {
        var sampler = TokenSampler(options: SamplingOptions(temperature: 0, topK: 1, topP: 1, presencePenalty: 0.8))
        XCTAssertEqual(sampler.pick(candidates: candidates, fallback: 0), 10)
        XCTAssertEqual(sampler.pick(candidates: candidates, fallback: 0), 11)  // 10 fell to 4.2
        XCTAssertEqual(sampler.pick(candidates: candidates, fallback: 0), 10)  // 10 at 4.2, 11 at 3.7, 12 at 4
    }
}
