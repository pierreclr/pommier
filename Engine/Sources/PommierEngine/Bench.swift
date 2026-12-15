// A hardware yardstick: the same matrix work on the GPU (MLX) and on the CPU (Accelerate), a
// memory copy, and a sustained GPU run that shows how a device slows down as it heats up.
//
// Every MLX call here must come from the SAME thread.
import Accelerate
import Foundation
import MLX

public enum Bench {
    /// Billions of floating point operations per second of `count` products of two n × n matrices.
    private static func gflops(n: Int, count: Int, seconds: Double) -> Double {
        2 * pow(Double(n), 3) * Double(count) / seconds / 1e9
    }

    private static func thermal() -> Int { ProcessInfo.processInfo.thermalState.rawValue }

    /// Matrix products on the GPU for about `seconds`, in `dtype`; returns GFLOPS.
    static func gpu(dtype: DType, n: Int, seconds: Double) -> Double {
        let ramp = MLXArray(0 ..< Int32(n * n)).reshaped(n, n)
        let a = ((ramp % 97).asType(.float32) * 0.01 - 0.5).asType(dtype)
        let b = ((ramp % 89).asType(.float32) * 0.0001).asType(dtype)
        eval(a, b)
        eval(matmul(a, b))  // warm up: compiles the kernel
        let started = Date()
        var count = 0
        while Date().timeIntervalSince(started) < seconds {
            // Four products per evaluation, so the cost of launching work does not dominate.
            eval(matmul(a, b), matmul(b, a), matmul(a, a), matmul(b, b))
            count += 4
        }
        return gflops(n: n, count: count, seconds: Date().timeIntervalSince(started))
    }

    /// Matrix products on the CPU cores (Accelerate, single precision) for about `seconds`.
    static func cpu(n: Int, seconds: Double) -> Double {
        var a = [Float](repeating: 0, count: n * n)
        var b = [Float](repeating: 0, count: n * n)
        var c = [Float](repeating: 0, count: n * n)
        for i in 0 ..< n * n {
            a[i] = Float(i % 97) * 0.01
            b[i] = Float(i % 89) * 0.01
        }
        let started = Date()
        var count = 0
        while Date().timeIntervalSince(started) < seconds {
            vDSP_mmul(&a, 1, &b, 1, &c, 1, vDSP_Length(n), vDSP_Length(n), vDSP_Length(n))
            count += 1
        }
        return gflops(n: n, count: count, seconds: Date().timeIntervalSince(started))
    }

    /// Copies a 512 MB buffer on one core; returns GB/s.
    static func memoryCopy() -> Double {
        let size = 512 << 20
        let source = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 16384)
        let target = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 16384)
        defer {
            source.deallocate()
            target.deallocate()
        }
        memset(source, 1, size)
        memset(target, 2, size)
        let started = Date()
        let rounds = 8
        var check = 0
        for round in 0 ..< rounds {
            // Change one byte and read one back, so no copy can be skipped.
            source.storeBytes(of: UInt8(round), toByteOffset: round * 4096, as: UInt8.self)
            memcpy(target, source, size)
            check += Int(target.load(fromByteOffset: round * 4096, as: UInt8.self))
        }
        let seconds = Date().timeIntervalSince(started)
        return check >= 0 ? Double(size * rounds) / seconds / 1e9 : 0
    }

    /// The whole yardstick. `sustained` seconds of continuous GPU work at the end, reported in
    /// windows of ten seconds with the thermal state (0 nominal … 3 critical).
    public static func run(sustained: Double, only: String? = nil, report: (String) -> Void) {
        report("bench: thermal \(thermal()) at start")
        if only == "cpu" {
            // Sustained CPU work alone, in windows of ten seconds.
            let started = Date()
            while Date().timeIntervalSince(started) < sustained {
                let value = cpu(n: 2048, seconds: 10)
                report(
                    String(
                        format: "bench: sustained t=%3.0f s CPU float32 %.0f GFLOPS thermal %d",
                        Date().timeIntervalSince(started), value, thermal()))
            }
            report("bench: done")
            return
        }
        if only == nil {
        report(String(format: "bench: memory copy %.1f GB/s (one core)", memoryCopy()))
        report(String(format: "bench: CPU float32 %.0f GFLOPS (n=1024)", cpu(n: 1024, seconds: 4)))
        report(String(format: "bench: CPU float32 %.0f GFLOPS (n=2048)", cpu(n: 2048, seconds: 4)))
        for (name, dtype) in [("float32", DType.float32), ("float16", .float16), ("bfloat16", .bfloat16)] {
            report(String(format: "bench: GPU %@ %.0f GFLOPS (n=4096)", name, gpu(dtype: dtype, n: 4096, seconds: 5)))
        }
        }
        let started = Date()
        while Date().timeIntervalSince(started) < sustained {
            let value = gpu(dtype: .float16, n: 4096, seconds: 10)
            report(
                String(
                    format: "bench: sustained t=%3.0f s GPU float16 %.0f GFLOPS thermal %d",
                    Date().timeIntervalSince(started), value, thermal()))
        }
        report("bench: done")
    }
}
