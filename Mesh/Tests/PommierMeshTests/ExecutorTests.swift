import Foundation
import XCTest
@testable import PommierMesh

final class ExecutorTests: XCTestCase {
    func testEveryJobRunsOnTheSameDedicatedThread() async throws {
        let executor = StageExecutor(name: "test.stage")
        let first = try await executor.run { currentThreadID() }
        XCTAssertNotEqual(first, currentThreadID())
        let ids = try await withThrowingTaskGroup(of: UInt64.self) { group in
            for _ in 0..<200 { group.addTask { try await executor.run { currentThreadID() } } }
            return try await group.reduce(into: Set<UInt64>()) { $0.insert($1) }
        }
        XCTAssertEqual(ids, [first])
        executor.shutdown()
    }

    func testJobsRunOneAtATimeInOrder() async throws {
        let executor = StageExecutor()
        final class Box: @unchecked Sendable { var values: [Int] = []; var running = 0; var overlap = false }
        let box = Box()
        for i in 0..<50 {
            try await executor.run {
                box.running += 1
                if box.running > 1 { box.overlap = true }
                box.values.append(i)
                box.running -= 1
            }
        }
        XCTAssertEqual(box.values, Array(0..<50))
        XCTAssertFalse(box.overlap)
        executor.shutdown()
    }

    func testRunnerIsCreatedAndCalledOnlyOnItsThread() async throws {
        let hosted = HostedRunner(executor: StageExecutor())
        _ = try await hosted.load { FakeRunner.make(layers: 0..<4, isLast: false) }
        await withTaskGroup(of: Void.self) { group in
            for i in 0..<20 {
                group.addTask {
                    _ = try? await hosted.forward(ids: [Int32(i)], state: nil)
                    if i % 5 == 0 { try? await hosted.reset() }
                }
            }
        }
        await hosted.unload()
        hosted.executor.shutdown()
        XCTAssertEqual(ThreadChecker.shared.all, [])
    }

    func testFakeRunnerDetectsAWrongThread() throws {
        // The checker itself works: a runner created here and called from another thread is caught.
        let runner = FakeRunner.make(layers: 0..<1, isLast: true)
        let before = ThreadChecker.shared.all.count
        let done = expectation(description: "called")
        Thread.detachNewThread {
            _ = try? runner.forward(ids: [1], state: nil)
            done.fulfill()
        }
        wait(for: [done], timeout: 5)
        XCTAssertEqual(ThreadChecker.shared.all.count, before + 1)
        // Clean up so other tests see an empty list.
        ThreadChecker.shared.removeLast()
    }

    func testShutDownExecutorRefusesWork() async {
        let executor = StageExecutor()
        executor.shutdown()
        do {
            _ = try await executor.run { 1 }
            XCTFail("expected refusal")
        } catch {
            XCTAssertEqual(error as? MeshError, .shutDown)
        }
    }
}
