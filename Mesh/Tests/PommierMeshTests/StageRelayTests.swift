import Foundation
import Network
import XCTest
@testable import PommierMesh

/// A stage's stand-in on the loopback interface: sends back what it receives.
private final class EchoServer: @unchecked Sendable {
    private let listener: NWListener
    private let queue = DispatchQueue(label: "pommier.tests.echo")

    /// `port` 0: any free port.
    init(port: UInt16 = 0) throws {
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port) ?? .any)
        listener = try NWListener(using: parameters)
    }

    func start() throws -> UInt16 {
        let ready = DispatchSemaphore(value: 0)
        listener.stateUpdateHandler = { state in
            switch state {
            case .ready, .failed, .cancelled: ready.signal()
            default: break
            }
        }
        listener.newConnectionHandler = { [queue] connection in
            connection.start(queue: queue)
            Self.echo(connection)
        }
        listener.start(queue: queue)
        guard ready.wait(timeout: .now() + 3) == .success, let port = listener.port?.rawValue, port != 0 else {
            throw MeshError.connectionFailed("the echo server did not start")
        }
        return port
    }

    /// Stops listening and waits until the port is free.
    func stop() {
        let done = DispatchSemaphore(value: 0)
        listener.stateUpdateHandler = { if case .cancelled = $0 { done.signal() } }
        listener.cancel()
        _ = done.wait(timeout: .now() + 3)
    }

    private static func echo(_ connection: NWConnection) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { data, _, finished, error in
            if let data, !data.isEmpty { connection.send(content: data, completion: .contentProcessed { _ in }) }
            if finished || error != nil { connection.cancel() } else { echo(connection) }
        }
    }
}

final class StageRelayTests: XCTestCase {
    /// Dials `port` on the loopback interface, sends `text` and returns what comes back; `nil`
    /// when the link is refused or closed before an answer.
    func exchange(_ text: String, port: UInt16, timeout: TimeInterval = 3) async -> String? {
        let connection = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!, using: .tcp)
        let queue = DispatchQueue(label: "pommier.tests.dialer")
        defer { connection.cancel() }
        return await withCheckedContinuation { (continuation: CheckedContinuation<String?, Never>) in
            // Owned by `queue`.
            var answered = false
            func answer(_ value: String?) {
                guard !answered else { return }
                answered = true
                continuation.resume(returning: value)
            }
            connection.stateUpdateHandler = { state in
                switch state {
                case .waiting, .failed, .cancelled: answer(nil)
                default: break
                }
            }
            connection.start(queue: queue)
            connection.send(content: Data(text.utf8), completion: .contentProcessed { if $0 != nil { answer(nil) } })
            connection.receive(minimumIncompleteLength: text.utf8.count, maximumLength: 1 << 16) { data, _, _, _ in
                answer(data.flatMap { $0.isEmpty ? nil : String(data: $0, encoding: .utf8) })
            }
            queue.asyncAfter(deadline: .now() + timeout) { answer(nil) }
        }
    }

    func testARelayCarriesALinkToItsTarget() async throws {
        let stage = try EchoServer()
        let relay = try StageRelay(to: .hostPort(host: "127.0.0.1", port: try stage.start()))
        let port = try XCTUnwrap(relay.start())
        XCTAssertEqual(relay.port, port)
        XCTAssertFalse(relay.needsRebuild)
        let first = await exchange("first", port: port)
        let second = await exchange("second", port: port)
        XCTAssertEqual(first, "first")
        XCTAssertEqual(second, "second")
        XCTAssertFalse(relay.needsRebuild)
        relay.stop()
        stage.stop()
    }

    /// The relay is made before the stage it reaches listens: whoever dials in is closed at once,
    /// the relay says it must be made again, and the next dial goes through once the stage is up.
    func testARelayWhoseTargetDoesNotAnswerClosesTheDialerAndAsksToBeRebuilt() async throws {
        // A port nothing listens on: taken, then given back.
        let placeholder = try EchoServer()
        let target = try placeholder.start()
        placeholder.stop()
        let logged = Logged()
        let relay = try StageRelay(to: .hostPort(host: "127.0.0.1", port: target), connectTimeout: 2) { logged.add($0) }
        let port = try XCTUnwrap(relay.start())
        let started = Date()
        let refused = await exchange("anyone", port: port, timeout: 10)
        XCTAssertNil(refused)
        XCTAssertLessThan(Date().timeIntervalSince(started), 5, "the dialer was left to its own timeout")
        XCTAssertTrue(relay.needsRebuild)
        XCTAssertTrue(relay.condition.contains("could not reach"), relay.condition)
        XCTAssertEqual(logged.lines.count, 1, "\(logged.lines)")

        // The stage listens now: the same relay dials it anew for the next link, and is in order again.
        let stage = try EchoServer(port: target)
        XCTAssertEqual(try stage.start(), target)
        let carried = await exchange("hello", port: port)
        XCTAssertEqual(carried, "hello")
        XCTAssertFalse(relay.needsRebuild)
        relay.stop()
        stage.stop()
    }

    func testARelayThatNoLongerListensAsksToBeRebuilt() async throws {
        let stage = try EchoServer()
        let relay = try StageRelay(to: .hostPort(host: "127.0.0.1", port: try stage.start()))
        let port = try XCTUnwrap(relay.start())
        relay.stop()
        // The listener ends on its own queue.
        for _ in 0..<100 where !relay.needsRebuild { try await Task.sleep(nanoseconds: 20_000_000) }
        XCTAssertTrue(relay.needsRebuild)
        XCTAssertTrue(relay.condition.contains("listener"), relay.condition)
        let refused = await exchange("anyone", port: port, timeout: 2)
        XCTAssertNil(refused)
        stage.stop()
    }
}

private final class Logged: @unchecked Sendable {
    private let lock = NSLock()
    private var held: [String] = []
    func add(_ line: String) { lock.withLock { held.append(line) } }
    var lines: [String] { lock.withLock { held } }
}
