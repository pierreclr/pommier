// DEVELOPMENT: serves a dense stage (hidden state in, hidden state out) over TCP.
//
// A prototype outside the orchard: no admission, no placement. The caller proves it knows the
// token given at start, then sends rows of hidden states and reads them back after this device's
// layers. The link is not encrypted: use it over a cable, between your own devices.
//
// Wire format, little endian. The client first sends the token as one line ending in "\n".
//   request   op: UInt8 ("F" forward, "R" reset, "I" info, "X" image pass, "M" move the image stage's start to block `rows`), rows: UInt32, then
//             for "F" rows × width Float32; for "X" (a stage of FLUX single-stream blocks) the
//             state rows × width, the rotary table rows × positionWidth and the modulation
//             vectors blocks × 3 × width, all Float32
//   answer    status: UInt32 (0 ok, 1 error), a: UInt32, b: UInt32, length: UInt32, payload
//             "F": a = compute time in microseconds, b = rows read since the reset, payload = state
//             "I": a = first layer, b = last layer (excluded), payload = width as UInt32
//             error: payload = message (UTF-8)
import Foundation
import Network
import PommierEngine
import PommierMesh

public final class DenseService: @unchecked Sendable {
    private let executor = StageExecutor(name: "pommier.dense")
    private let report: @Sendable (String) -> Void
    private let token: String
    private let queue = DispatchQueue(label: "pommier.dense.network")
    private var listener: NWListener?
    private var stage: DenseStage?
    private var flux: FluxSingleStage?
    private var layers = 0 ..< 0
    private var width = 0

    public init(token: String, report: @escaping @Sendable (String) -> Void) {
        self.token = token
        self.report = report
    }

    /// Loads layers `[first, last)` of the model in `directory`, then listens on `port`
    /// (advertised as `_pommier-dense._tcp`).
    public func start(directory: URL, first: Int, last: Int, port: UInt16) async throws {
        let started = Date()
        let (bytes, width) = try await executor.run { [self] in
            let made = try DenseStage(directory: directory, first: first, last: last)
            stage = made
            return (made.weightBytes, made.width)
        }
        layers = first ..< last
        self.width = width
        report(
            String(
                format: "dense: layers %d..<%d loaded in %.1f s, %.2f GB of weights, MLX active %.2f GB",
                first, last, Date().timeIntervalSince(started), Double(bytes) / 1e9,
                Double(Stage.activeMemoryBytes) / 1e9))

        try listen(port: port)
    }

    /// Thermal state (0 nominal … 3 critical) in the low byte, low power mode in bit 8:
    /// returned with every image pass so the caller can see a device being throttled.
    static func deviceState() -> UInt32 {
        let info = ProcessInfo.processInfo
        return UInt32(info.thermalState.rawValue) | (info.isLowPowerModeEnabled ? 256 : 0)
    }

    /// GPU core count from the hardware registry, or -1. DEVELOPMENT ONLY on iOS: the registry is
    /// reached through symbols that are not public API there, so this must not ship in a store build.
    static func gpuCoreCount() -> Int {
        guard let kit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW) else { return -1 }
        typealias Matching = @convention(c) (UnsafePointer<CChar>) -> Unmanaged<CFMutableDictionary>?
        typealias GetService = @convention(c) (UInt32, CFDictionary) -> UInt32
        typealias Property = @convention(c) (UInt32, CFString, CFAllocator?, UInt32) -> Unmanaged<CFTypeRef>?
        typealias Release = @convention(c) (UInt32) -> Int32
        guard let matching = dlsym(kit, "IOServiceMatching"), let get = dlsym(kit, "IOServiceGetMatchingService"),
            let property = dlsym(kit, "IORegistryEntryCreateCFProperty"), let release = dlsym(kit, "IOObjectRelease")
        else { return -1 }
        guard let query = unsafeBitCast(matching, to: Matching.self)("AGXAccelerator") else { return -1 }
        // The lookup consumes the query's reference.
        let service = unsafeBitCast(get, to: GetService.self)(0, query.takeUnretainedValue())
        guard service != 0 else { return -2 }
        defer { _ = unsafeBitCast(release, to: Release.self)(service) }
        let value = unsafeBitCast(property, to: Property.self)(service, "gpu-core-count" as CFString, nil, 0)
        if let count = (value?.takeRetainedValue() as? NSNumber)?.intValue { return count }
        // Not on the accelerator itself: look at its parents in the registry (the device tree node).
        typealias Search = @convention(c) (UInt32, UnsafePointer<CChar>, CFString, CFAllocator?, UInt32) -> Unmanaged<CFTypeRef>?
        guard let search = dlsym(kit, "IORegistryEntrySearchCFProperty") else { return -3 }
        let found = unsafeBitCast(search, to: Search.self)(service, "IOService", "gpu-core-count" as CFString, nil, 3)?
            .takeRetainedValue()
        if let number = found as? NSNumber { return number.intValue }
        if let data = found as? Data, let byte = data.first { return Int(byte) }
        return found == nil ? -3 : -4
    }

    /// Cores by performance level, memory and model identifier of this device.
    public static func deviceFacts() -> String {
        func number(_ name: String) -> Int {
            var value: Int64 = 0
            var size = MemoryLayout<Int64>.size
            return sysctlbyname(name, &value, &size, nil, 0) == 0 ? Int(value) : -1
        }
        func text(_ name: String) -> String {
            var size = 0
            sysctlbyname(name, nil, &size, nil, 0)
            var buffer = [CChar](repeating: 0, count: max(size, 1))
            sysctlbyname(name, &buffer, &size, nil, 0)
            return String(cString: buffer)
        }
        let info = ProcessInfo.processInfo
        return "machine \(text("hw.machine")) cores \(number("hw.perflevel0.physicalcpu"))P+\(number("hw.perflevel1.physicalcpu"))E gpuCores \(gpuCoreCount())"
            + " memory \(info.physicalMemory / 1_048_576) MB thermal \(info.thermalState.rawValue)"
            + " lowPower \(info.isLowPowerModeEnabled)"
    }

    /// Loads `single_blocks.<first ..< last>` of a FLUX-family image transformer in `directory`,
    /// then listens on `port`.
    public func startFlux(directory: URL, first: Int, last: Int, port: UInt16) async throws {
        let started = Date()
        let (bytes, width) = try await executor.run { [self] in
            let made = try FluxSingleStage(directory: directory, first: first, last: last)
            flux = made
            return (made.weightBytes, made.hiddenSize)
        }
        layers = first ..< last
        self.width = width
        report(
            String(
                format: "flux: single blocks %d..<%d loaded in %.1f s, %.2f GB of weights, MLX active %.2f GB",
                first, last, Date().timeIntervalSince(started), Double(bytes) / 1e9,
                Double(Stage.activeMemoryBytes) / 1e9))
        try listen(port: port)
    }

    private func listen(port: UInt16) throws {
        let parameters = NWParameters.tcp
        (parameters.defaultProtocolStack.transportProtocol as? NWProtocolTCP.Options)?.noDelay = true
        let listener = try NWListener(using: parameters, on: NWEndpoint.Port(rawValue: port)!)
        listener.service = NWListener.Service(type: "_pommier-dense._tcp")
        listener.newConnectionHandler = { [weak self] connection in self?.accept(connection) }
        listener.stateUpdateHandler = { [report] state in
            switch state {
            case .ready: report("dense: listening on port \(port); device \(DenseService.deviceFacts())")
            case .failed(let error): report("dense: listener failed: \(error)")
            default: break
            }
        }
        listener.start(queue: queue)
        self.listener = listener
    }

    public func stop() async {
        listener?.cancel()
        listener = nil
        _ = try? await executor.run { [self] in
            stage = nil
            flux = nil
        }
        EngineMemory.releaseCachedBuffers()
        report("dense: stopped")
    }

    // MARK: - Connection

    private func accept(_ connection: NWConnection) {
        report("dense: connection from \(connection.endpoint)")
        connection.start(queue: queue)
        Task { [self] in
            do {
                try await serve(connection)
            } catch {
                report("dense: connection ended: \(error)")
            }
            connection.cancel()
        }
    }

    private func serve(_ connection: NWConnection) async throws {
        // The token line, read byte by byte (it is short and comes once).
        var line = Data()
        while line.last != 0x0A {
            guard line.count < 256 else { throw MeshError.protocolViolation("token line too long") }
            line.append(try await read(connection, 1))
        }
        guard String(decoding: line.dropLast(), as: UTF8.self) == token else {
            throw MeshError.protocolViolation("wrong token")
        }
        while true {
            let header = try await read(connection, 5)
            let op = header[header.startIndex]
            let rows = Int(header.dropFirst().withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }.littleEndian)
            do {
                switch op {
                case UInt8(ascii: "F"):
                    guard rows > 0, rows <= 8192 else { throw MeshError.protocolViolation("\(rows) rows") }
                    let state = try await read(connection, rows * width * 4)
                    let (output, micros, position) = try await executor.run { [self] in
                        guard let stage else { throw MeshError.notReady("no dense stage loaded") }
                        let started = DispatchTime.now().uptimeNanoseconds
                        let output = try stage.forward(rows: rows, state: state)
                        return (output, (DispatchTime.now().uptimeNanoseconds - started) / 1000, stage.position)
                    }
                    try await answer(connection, status: 0, a: UInt32(clamping: micros), b: UInt32(position), output)
                case UInt8(ascii: "X"):
                    guard rows > 0, rows <= 32768 else { throw MeshError.protocolViolation("\(rows) rows") }
                    guard let shape = flux.map({ ($0.positionWidth, $0.modulationCount) }) else {
                        throw MeshError.notReady("no image stage loaded")
                    }
                    let state = try await read(connection, rows * width * 4)
                    let rotary = try await read(connection, rows * shape.0 * 4)
                    let modulation = try await read(connection, shape.1 * 4)
                    let (output, micros) = try await executor.run { [self] in
                        guard let flux else { throw MeshError.notReady("no image stage loaded") }
                        let started = DispatchTime.now().uptimeNanoseconds
                        let output = try flux.forward(
                            positions: rows, state: state, rotary: rotary, modulation: modulation)
                        return (output, (DispatchTime.now().uptimeNanoseconds - started) / 1000)
                    }
                    try await answer(connection, status: 0, a: UInt32(clamping: micros / 1000), b: DenseService.deviceState(), output)
                case UInt8(ascii: "M"):
                    // Move the start of the image stage to block `rows`.
                    let started = Date()
                    let (range, bytes) = try await executor.run { [self] in
                        guard let flux else { throw MeshError.notReady("no image stage loaded") }
                        try flux.move(first: rows)
                        return (flux.first ..< flux.last, flux.weightBytes)
                    }
                    layers = range
                    report(
                        String(
                            format: "flux: now single blocks %d..<%d, %.2f GB of weights, moved in %.2f s",
                            range.lowerBound, range.upperBound, Double(bytes) / 1e9, Date().timeIntervalSince(started)))
                    try await answer(
                        connection, status: 0, a: UInt32(range.lowerBound), b: UInt32(range.upperBound), Data())
                case UInt8(ascii: "R"):
                    try await executor.run { [self] in stage?.reset() }
                    try await answer(connection, status: 0, a: 0, b: 0, Data())
                case UInt8(ascii: "I"):
                    var w = UInt32(width).littleEndian
                    try await answer(
                        connection, status: 0, a: UInt32(layers.lowerBound), b: UInt32(layers.upperBound),
                        Data(bytes: &w, count: 4))
                default:
                    throw MeshError.protocolViolation("unknown operation \(op)")
                }
            } catch let error as MeshError {
                throw error
            } catch {
                try await answer(connection, status: 1, a: 0, b: 0, Data("\(error)".utf8))
            }
        }
    }

    private func answer(_ connection: NWConnection, status: UInt32, a: UInt32, b: UInt32, _ payload: Data) async throws {
        var message = Data(capacity: 16 + payload.count)
        for value in [status, a, b, UInt32(payload.count)] {
            var v = value.littleEndian
            message.append(Data(bytes: &v, count: 4))
        }
        message.append(payload)
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            connection.send(
                content: message,
                completion: .contentProcessed { error in
                    if let error { continuation.resume(throwing: error) } else { continuation.resume() }
                })
        }
    }

    private func read(_ connection: NWConnection, _ count: Int) async throws -> Data {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Data, Error>) in
            connection.receive(minimumIncompleteLength: count, maximumLength: count) { data, _, _, error in
                if let data, data.count == count {
                    continuation.resume(returning: data)
                } else {
                    continuation.resume(throwing: error ?? MeshError.protocolViolation("connection closed"))
                }
            }
        }
    }
}

/// The hardware yardstick of the engine, for the command line and the apps.
public enum HardwareBench {
    public static func run(sustained: Double, only: String? = nil, report: (String) -> Void) {
        Bench.run(sustained: sustained, only: only, report: report)
    }

    /// What a hand-over between compute units costs (see `RelayBench`). `coreML`: the folder of
    /// the models compiled by scripts/relay-cost.py, or nil to skip the Core ML part.
    public static func relay(coreML: URL?, report: (String) -> Void) {
        RelayBench.run(coreML: coreML, report: report)
    }

    /// A Core ML block held on the Neural Engine, alone then with the GPU loaded (see `RelayBench.heat`).
    /// `gflopsPerCall`: nil to read them from the `models.json` beside the model.
    public static func heat(
        model: URL, gflopsPerCall: Double?, seconds: Double, withGPU: Bool = true, pause: Double = 0,
        report: @escaping (String) -> Void
    ) {
        RelayBench.heat(
            model: model, gflopsPerCall: gflopsPerCall, seconds: seconds, withGPU: withGPU, pause: pause, report: report)
    }

    /// GFLOP of one call of a block of `experts` experts over `tokens` positions.
    public static func expertGFLOP(experts: Int, tokens: Int) -> Double {
        RelayBench.expertGFLOP(experts: experts, tokens: tokens)
    }

    /// A chunk handed GPU -> Core ML -> GPU, each part timed (see `RelayBench.chunk`).
    public static func chunkRelay(model: URL, rounds: Int, report: (String) -> Void) {
        RelayBench.chunk(model: model, rounds: rounds, report: report)
    }
}
