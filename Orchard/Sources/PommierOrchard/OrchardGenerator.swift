import Foundation
import PommierAPI
import PommierCore
import PommierMesh

/// Why the orchard cannot generate right now.
public struct OrchardUnavailable: Error, CustomStringConvertible, LocalizedError {
    public var reason: String
    public init(_ reason: String) { self.reason = reason }
    public var description: String { "the orchard cannot answer: \(reason)" }
    public var errorDescription: String? { description }
}

/// What one generation measured, for the snapshot.
public struct GenerationOutcome: Sendable {
    public var promptTokens: Int
    public var promptSeconds: Double
    public var generatedTokens: Int
    public var decodeSteps: Int
    public var decodeSeconds: Double
    /// Mean compute per generated token, per device.
    public var millisecondsPerToken: [DeviceID: Double]
    /// Network time of each generated token (round trip minus compute), milliseconds.
    public var networkMilliseconds: [Double]

    public var tokensPerSecond: Double { decodeSeconds > 0 ? Double(decodeSteps) / decodeSeconds : 0 }
}

/// The API server's generator: runs requests through the orchard's pipeline, one at a time
/// (the server serializes them), drawing each token among the last stage's candidates as the
/// request's sampling says, and stops promptly when the client goes away.
public final class OrchardGenerator: TextGenerating, @unchecked Sendable {
    /// The session to use now, or the reason there is none (paused, stopped).
    private let session: @Sendable () async -> Result<ServingSession, OrchardUnavailable>
    private let deviceName: @Sendable (DeviceID) -> String
    private let finished: @Sendable (Result<GenerationOutcome, Error>) -> Void

    public init(
        session: @escaping @Sendable () async -> Result<ServingSession, OrchardUnavailable>,
        deviceName: @escaping @Sendable (DeviceID) -> String,
        finished: @escaping @Sendable (Result<GenerationOutcome, Error>) -> Void
    ) {
        self.session = session
        self.deviceName = deviceName
        self.finished = finished
    }

    public func generate(_ request: GenerationRequest) -> AsyncThrowingStream<GenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let outcome = try await self.run(request, continuation: continuation)
                    self.finished(.success(outcome))
                    continuation.finish()
                } catch {
                    if !(error is CancellationError) { self.finished(.failure(error)) }
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func run(
        _ request: GenerationRequest, continuation: AsyncThrowingStream<GenerationEvent, Error>.Continuation
    ) async throws -> GenerationOutcome {
        let session: ServingSession
        switch await self.session() {
        case .success(let value): session = value
        case .failure(let unavailable): throw unavailable
        }
        let prompt = request.promptTokenIDs.map { Int32(clamping: $0) }
        let stops = Set(request.stopTokenIDs.map { Int32(clamping: $0) })
        let started = DispatchTime.now().uptimeNanoseconds
        var sampler = TokenSampler(options: SamplingOptions(
            temperature: request.sampling.temperature, topK: request.sampling.topK, topP: request.sampling.topP,
            presencePenalty: request.sampling.presencePenalty, seed: request.sampling.seed))
        let (likeliest, firstStep, promptTokens) = try await session.read(prompt: prompt, images: request.images.map(\.data))
        let first = sampler.pick(candidates: firstStep.candidates, fallback: likeliest)
        let promptSeconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9

        var current = first
        var generated = 0
        var steps = 0
        var compute: [DeviceID: UInt64] = [:]
        var order: [DeviceID] = []
        var network: [Double] = []
        let decodeStarted = DispatchTime.now().uptimeNanoseconds
        func measurements() -> GenerationMeasurements {
            let seconds = Double(DispatchTime.now().uptimeNanoseconds - decodeStarted) / 1e9
            let devices = order.map { device in
                DeviceTiming(
                    name: deviceName(device),
                    millisecondsPerToken: steps > 0 ? Double(compute[device] ?? 0) / Double(steps) / 1000 : 0)
            }
            let networkMean = network.isEmpty ? nil : network.reduce(0, +) / Double(network.count)
            return GenerationMeasurements(
                promptReadSeconds: promptSeconds, tokensPerSecond: seconds > 0 ? Double(steps) / seconds : 0,
                devices: devices, networkMillisecondsPerToken: networkMean, promptTokens: promptTokens)
        }
        while generated < request.maxTokens {
            try Task.checkCancellation()
            continuation.yield(.token(Int(current)))
            generated += 1
            if stops.contains(current) || generated >= request.maxTokens { break }
            let step = try await session.step(current)
            steps += 1
            for timing in step.timings {
                if compute[timing.device] == nil { order.append(timing.device) }
                compute[timing.device, default: 0] += timing.microseconds
            }
            network.append(Double(step.networkMicroseconds) / 1000)
            current = sampler.pick(candidates: step.candidates, fallback: step.token)
            if steps % 16 == 0 { continuation.yield(.measurements(measurements())) }
        }
        continuation.yield(.measurements(measurements()))
        let decodeSeconds = Double(DispatchTime.now().uptimeNanoseconds - decodeStarted) / 1e9
        return GenerationOutcome(
            promptTokens: promptTokens, promptSeconds: promptSeconds, generatedTokens: generated, decodeSteps: steps,
            decodeSeconds: decodeSeconds,
            millisecondsPerToken: compute.mapValues { steps > 0 ? Double($0) / Double(steps) / 1000 : 0 },
            networkMilliseconds: network)
    }
}
