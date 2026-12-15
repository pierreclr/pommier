// The app's state, shared by the Mac and iPad apps: configuration from launch settings, the
// live orchard controller and the store the interface observes. Development tools (driving
// the orchard from a text file, offscreen snapshots) are off unless a launch setting asks.
import Foundation
import ModelStore
import PommierCore
import PommierOrchard
import PommierOrchardLive
import PommierRuntime
import PommierUI
#if canImport(UIKit)
    import UIKit
#endif

@MainActor
final class PommierAppModel {
    let configuration: OrchardConfiguration
    let log: OrchardLog
    let controller: LiveOrchardController
    let store: OrchardStore
    private var started = false
    private var devTools: DevTools?

    init() {
        let configuration = OrchardConfiguration.fromLaunchSettings(
            defaultName: DeviceIdentity.defaultName, kind: DeviceIdentity.kind,
            idPrefix: DeviceIdentity.kind == .iPad ? "ipad" : "mac")
        self.configuration = configuration
        log = OrchardLog(directory: configuration.dataDirectory)
        controller = LiveOrchard.makeController(configuration: configuration, log: log)
        store = OrchardStore(controller: controller)
    }

    func start() {
        guard !started else { return }
        started = true
        log.write("Pommier \(ControlProtocol.appVersion): data in \(configuration.dataDirectory.path)")
        Task {
            do {
                try await controller.start()
            } catch {
                log.write("error: the orchard could not start: \(error)")
            }
        }
        if OrchardConfiguration.setting("POMMIER_DEV_INTENTS") != nil {
            let tools = DevTools(model: self)
            devTools = tools
            tools.start()
        }
    }

    func shutdown() async {
        await controller.shutdown()
    }
}

/// DEVELOPMENT ONLY (`-POMMIER_DEV_INTENTS 1`): reads `dev-intent.txt` in the data directory,
/// one intent per line, and writes `dev-state.json` (snapshot and plan) every second. Used
/// to drive several instances on one Mac without touching their windows.
///
///     knock <device-id> | accept <device-id> | decline <device-id> | remove <device-id>
///     lend <GB> | install | start | stop | delete | snapshot <file.png> [dark] [width] | diskspeed | quit
///     bench [seconds] | relay [folder] | heat <model> [<experts> <tokens> | <GFLOP>g] [seconds]
///     chunkrelay <model> [rounds]
///     pair [slots] [seconds] [answer tokens] [window seconds] | head 1|0|auto
///     dense <folder> <first> <last> <token> [port] | flux <folder> <first> <last> <token> [port] | dense-stop
@MainActor
final class DevTools {
    weak var model: PommierAppModel?
    private var timer: Timer?
    private let intents: URL
    private let state: URL
    /// The dense stage served for development (`dense` intent).
    private var dense: DenseService?

    init(model: PommierAppModel) {
        self.model = model
        intents = model.configuration.dataDirectory.appendingPathComponent("dev-intent.txt")
        state = model.configuration.dataDirectory.appendingPathComponent("dev-state.json")
    }

    func start() {
        model?.log.write("DEV: reading intents from \(intents.path)")
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.poll() }
        }
    }

    private func poll() {
        guard let model else { return }
        if let text = try? String(contentsOf: intents, encoding: .utf8), !text.isEmpty {
            try? Data().write(to: intents)
            for line in text.split(separator: "\n") {
                perform(line.split(separator: " ").map(String.init), model: model)
            }
        }
        writeState(model)
    }

    private func perform(_ words: [String], model: PommierAppModel) {
        guard let verb = words.first else { return }
        let argument = words.dropFirst().first
        let repo = SupportedModels.defaultModel.repo
        let controller = model.controller
        model.log.write("DEV intent: " + words.joined(separator: " "))
        switch verb {
        case "knock": if let argument { model.store.perform(.knock(DeviceID(argument))) }
        case "accept": if let argument { controller.accept(DeviceID(argument)) }
        case "decline": if let argument { controller.decline(DeviceID(argument)) }
        case "remove": if let argument { controller.remove(DeviceID(argument)) }
        case "lend": if let gb = argument.flatMap(Double.init) { controller.setLentMemory(UInt64(gb * 1e9)) }
        case "install": controller.install(model: repo)
        case "start": controller.start(model: repo)
        case "stop": controller.stop()
        case "delete": controller.delete(model: repo)
        case "snapshot":
            #if os(macOS)
                if let argument {
                    let width = words.dropFirst(2).compactMap(Double.init).first ?? 1280
                    LiveSnapshot.render(
                        store: model.store, to: URL(fileURLWithPath: argument), dark: words.contains("dark"),
                        width: width, log: model.log)
                }
            #else
                // On iPad: the window as it is on screen, into the data folder.
                if let argument,
                    let window = UIApplication.shared.connectedScenes
                        .compactMap({ $0 as? UIWindowScene }).flatMap(\.windows).first(where: \.isKeyWindow)
                {
                    let style: UIUserInterfaceStyle = words.contains("dark") ? .dark : .light
                    window.overrideUserInterfaceStyle = style
                    let target = model.configuration.dataDirectory.appendingPathComponent(argument)
                    let log = model.log
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) {
                        let image = UIGraphicsImageRenderer(bounds: window.bounds).image { _ in
                            window.drawHierarchy(in: window.bounds, afterScreenUpdates: true)
                        }
                        try? image.pngData()?.write(to: target)
                        window.overrideUserInterfaceStyle = .unspecified
                        log.write("DEV: snapshot written to \(target.lastPathComponent)")
                    }
                }
            #endif
        case "diskspeed":
            // Reads up to 2 GiB of the largest file of the data folder, file cache bypassed.
            let directory = model.configuration.dataDirectory
            let log = model.log
            DispatchQueue.global(qos: .userInitiated).async {
                var largest: (url: URL, size: Int)?
                let keys: [URLResourceKey] = [.fileSizeKey, .isRegularFileKey]
                for case let url as URL in FileManager.default.enumerator(at: directory, includingPropertiesForKeys: keys) ?? .init() {
                    guard let values = try? url.resourceValues(forKeys: Set(keys)), values.isRegularFile == true,
                        let size = values.fileSize, size > (largest?.size ?? 0)
                    else { continue }
                    largest = (url, size)
                }
                guard let largest, largest.size > 64 << 20 else {
                    log.write("DEV: diskspeed needs a large file in the data folder (install the model first)")
                    return
                }
                let descriptor = open(largest.url.path, O_RDONLY)
                guard descriptor >= 0 else { return log.write("DEV: diskspeed cannot open \(largest.url.lastPathComponent)") }
                defer { close(descriptor) }
                _ = fcntl(descriptor, F_NOCACHE, 1)
                let block = 8 << 20
                let buffer = UnsafeMutableRawPointer.allocate(byteCount: block, alignment: 16384)
                defer { buffer.deallocate() }
                let limit = min(largest.size, 2 << 30)
                var total = 0
                let started = DispatchTime.now().uptimeNanoseconds
                while total < limit {
                    let count = read(descriptor, buffer, block)
                    if count <= 0 { break }
                    total += count
                }
                let seconds = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e9
                log.write(String(
                    format: "DEV: diskspeed read %.2f GiB of %@ (%.1f GiB) in %.2f s: %.0f MB/s",
                    Double(total) / 1_073_741_824, largest.url.lastPathComponent, Double(largest.size) / 1_073_741_824,
                    seconds, Double(total) / 1e6 / seconds))
            }
        case "bench":
            // bench [seconds of sustained GPU work]: the hardware yardstick, on its own thread.
            let log = model.log
            let seconds = Double(argument ?? "") ?? 60
            #if os(iOS)
                UIApplication.shared.isIdleTimerDisabled = true
            #endif
            log.write("DEV: device " + DenseService.deviceFacts())
            #if os(iOS)
                UIDevice.current.isBatteryMonitoringEnabled = true
                log.write("DEV: battery state \(UIDevice.current.batteryState.rawValue) (1 unplugged, 2 charging, 3 full) level \(UIDevice.current.batteryLevel)")
            #endif
            let thread = Thread { HardwareBench.run(sustained: seconds) { log.write($0) } }
            thread.stackSize = 16 << 20
            thread.start()
        case "relay":
            // relay [folder in the data directory]: what a hand-over between compute units costs;
            // the folder holds the Core ML models compiled by scripts/relay-cost.py.
            let log = model.log
            let models = argument.map { model.configuration.dataDirectory.appendingPathComponent($0, isDirectory: true) }
            #if os(iOS)
                UIApplication.shared.isIdleTimerDisabled = true
            #endif
            log.write("DEV: device " + DenseService.deviceFacts())
            let thread = Thread { HardwareBench.relay(coreML: models) { log.write($0) } }
            thread.stackSize = 16 << 20
            thread.start()
        case "heat":
            // heat <model.mlmodelc in the data directory> [<experts> <tokens> | <GFLOP per call>g] [seconds]:
            // that block on the Neural Engine without pause, alone then with the GPU loaded. Without
            // experts and tokens nor GFLOP, the flops come from the models.json beside the model.
            guard let argument else { return model.log.write("DEV: heat <model> [<experts> <tokens> | <GFLOP>g] [seconds]") }
            // A last word "alone" skips the part with the GPU yardstick.
            let alone = words.last == "alone"
            // A word "p<seconds>" sleeps that long after each call.
            let pause = words.first { $0.hasPrefix("p") && Double($0.dropFirst()) != nil }.flatMap { Double($0.dropFirst()) } ?? 0
            let rest = Array(words.dropFirst(2)).filter { $0 != "alone" && !($0.hasPrefix("p") && Double($0.dropFirst()) != nil) }
            let given = rest.first { $0.hasSuffix("g") }.flatMap { Double($0.dropLast()) }
            let numbers = rest.filter { !$0.hasSuffix("g") }.compactMap { Double($0) }
            var gflops = given
            var seconds = numbers.first ?? 120
            if given == nil, numbers.count >= 2 {
                gflops = HardwareBench.expertGFLOP(experts: Int(numbers[0]), tokens: Int(numbers[1]))
                seconds = numbers.count > 2 ? numbers[2] : 120
            }
            let log = model.log
            let url = model.configuration.dataDirectory.appendingPathComponent(argument, isDirectory: true)
            #if os(iOS)
                UIApplication.shared.isIdleTimerDisabled = true
            #endif
            let thread = Thread {
                HardwareBench.heat(model: url, gflopsPerCall: gflops, seconds: seconds, withGPU: !alone, pause: pause) { log.write($0) }
            }
            thread.stackSize = 16 << 20
            thread.start()
        case "chunkrelay":
            // chunkrelay <model.mlmodelc in the data directory> [rounds]: one chunk handed
            // GPU -> Core ML -> GPU, each part timed, in several ways of passing the tensors.
            guard let argument else { return model.log.write("DEV: chunkrelay <model> [rounds]") }
            let rounds = words.dropFirst(2).first.flatMap { Int($0) } ?? 200
            let log = model.log
            let url = model.configuration.dataDirectory.appendingPathComponent(argument, isDirectory: true)
            #if os(iOS)
                UIApplication.shared.isIdleTimerDisabled = true
            #endif
            log.write("DEV: device " + DenseService.deviceFacts())
            let thread = Thread { HardwareBench.chunkRelay(model: url, rounds: rounds) { log.write($0) } }
            thread.stackSize = 16 << 20
            thread.start()
        case "name":
            // name WORDS…: the name this device shows to the others, kept for the next launches.
            let name = words.dropFirst().joined(separator: " ")
            UserDefaults.standard.set(name.isEmpty ? nil : name, forKey: "POMMIER_DEVICE_NAME")
            model.log.write("DEV: device name at the next launch: " + (name.isEmpty ? "the system's" : name))
        case "split":
            // split id:layers,id:layers,… | split: a fixed placement, or back to the planner.
            controller.devSplit(argument)
        case "relay-host":
            // relay-host ADDRESS | relay-host: hops between two peers go through this device.
            controller.devRelayHost(argument)
        case "vision":
            // vision DEVICE-ID|here|off: the device of the ring that holds the vision tower and encodes
            // the images (its model directory must hold the tower), this device, or back to the
            // default (the origin, when its directory holds the tower). Takes effect at the next start.
            controller.devVision(argument)
        case "head":
            // head 1|0|auto: the output head on this device's stage (1), on the last stage (0), or
            // shared between the two pass by pass by the bench (auto).
            controller.devHeadAtOrigin(argument == "1", balanced: argument == "auto")
        case "pair":
            // pair [slots] [seconds] [answer tokens] [window seconds]: answers generated in alternation on the open
            // pipeline, `slots` conversations in flight (2 by default; 1 is the ordinary ring).
            let numbers = words.dropFirst().compactMap { Double($0) }
            controller.devInterleave(
                slots: numbers.count > 0 ? Int(numbers[0]) : 2, seconds: numbers.count > 1 ? numbers[1] : 60,
                answerTokens: numbers.count > 2 ? Int(numbers[2]) : 400, windowSeconds: numbers.count > 3 ? numbers[3] : 30)
        case "dense", "flux":
            // dense|flux <folder in the data directory> <first> <last> <token> [port]
            let image = verb == "flux"
            let numbers = words.dropFirst(2).prefix(2).compactMap { Int($0) }
            guard let argument, numbers.count == 2, words.count >= 5 else {
                return model.log.write("DEV: dense <folder> <first> <last> <token> [port]")
            }
            let log = model.log
            let directory = model.configuration.dataDirectory.appendingPathComponent(argument, isDirectory: true)
            let port = words.count > 5 ? UInt16(words[5]) ?? 7448 : 7448
            let service = DenseService(token: words[4]) { log.write($0) }
            let previous = dense
            dense = service
            #if os(iOS)
                UIApplication.shared.isIdleTimerDisabled = true
            #endif
            log.write("DEV: addresses " + Self.addresses().joined(separator: " "))
            log.write("DEV: device " + DenseService.deviceFacts())
            Task {
                await previous?.stop()
                do {
                    if image {
                        try await service.startFlux(directory: directory, first: numbers[0], last: numbers[1], port: port)
                    } else {
                        try await service.start(directory: directory, first: numbers[0], last: numbers[1], port: port)
                    }
                } catch {
                    log.write("DEV: dense failed: \(error)")
                }
            }
        case "dense-stop":
            let previous = dense
            dense = nil
            Task { await previous?.stop() }
        case "quit":
            Task {
                await model.shutdown()
                exit(0)
            }
        default: model.log.write("DEV: unknown intent \(verb)")
        }
    }

    private func writeState(_ model: PommierAppModel) {
        struct State: Encodable {
            var snapshot: OrchardSnapshot
            var plan: OrchardPlan?
            var residentBytes: UInt64
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let value = State(snapshot: model.controller.snapshot, plan: model.controller.currentPlan, residentBytes: Self.residentBytes())
        if let data = try? encoder.encode(value) { try? data.write(to: state, options: .atomic) }
    }

    /// This device's addresses, one per interface: "en2=fe80::1%en2".
    static func addresses() -> [String] {
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0 else { return [] }
        defer { freeifaddrs(list) }
        var found: [String] = []
        var cursor = list
        while let entry = cursor {
            defer { cursor = entry.pointee.ifa_next }
            guard let address = entry.pointee.ifa_addr,
                [AF_INET, AF_INET6].contains(Int32(address.pointee.sa_family)),
                entry.pointee.ifa_flags & UInt32(IFF_LOOPBACK) == 0
            else { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            let length = socklen_t(address.pointee.sa_len)
            if getnameinfo(address, length, &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 {
                found.append(String(cString: entry.pointee.ifa_name) + "=" + String(cString: host))
            }
        }
        return found
    }

    /// Physical footprint of this process (what Activity Monitor calls Memory).
    static func residentBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? info.phys_footprint : 0
    }
}
