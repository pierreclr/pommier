import Foundation
import PommierCore
import PommierMesh
import PommierRuntime

/// Waits until SIGINT or SIGTERM, then runs `cleanup` and exits.
func runUntilInterrupted(cleanup: @escaping @Sendable () async -> Void) async -> Never {
    var sources: [DispatchSourceSignal] = []
    for number in [SIGINT, SIGTERM] {
        signal(number, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
        source.setEventHandler {
            Task {
                await cleanup()
                exit(0)
            }
        }
        source.resume()
        sources.append(source)
    }
    withExtendedLifetime(sources) {}
    while true { try? await Task.sleep(nanoseconds: 3_600_000_000_000) }
}

enum NodeCommand {
    static func run(_ a: inout Arguments) async throws {
        let model = try modelDescriptor(try a.required("model"))
        let range = try layers(try a.required("layers"))
        let port = try a.int("port", default: 7447)
        guard (0...65535).contains(port) else { throw CLIError.usage("--port must be 0 to 65535") }
        let name = a.string("name") ?? DeviceIdentity.defaultName
        let id = deviceID(&a)
        let peerToPeer = !a.flag("no-peer-to-peer")
        let allowAny = a.flag("allow-any")
        let members = a.string("members")
        let final = a.flag("final")
        let bind = a.string("bind")
        let advertise = !a.flag("no-advertise")
        let chunkSize = try a.int("chunk-size", default: Chunking.defaultSize)
        try a.checkAllUsed()
        if allowAny && members != nil { throw CLIError.usage("use either --members or --allow-any") }
        let access: AccessPolicy = allowAny
            ? .anyDevice
            : .members(Set((members ?? "").split(separator: ",").map {
                DeviceID($0.trimmingCharacters(in: .whitespaces)) }))

        let settings = NodeSettings(
            modelDirectory: model.directory, layers: range, port: UInt16(port), deviceID: id, name: name,
            kind: DeviceIdentity.kind, peerToPeer: peerToPeer, access: access, finalStage: final,
            chunkSize: chunkSize, bindHost: bind, advertise: advertise)
        let service = NodeService(settings: settings) { stamped($0) }
        do {
            try await service.start()
        } catch {
            exit(1)
        }
        await runUntilInterrupted { await service.stop() }
    }
}

enum RunCommand {
    static func run(_ a: inout Arguments) async throws {
        let model = try modelDescriptor(try a.required("model"))
        let local = try layers(try a.required("layers"))
        guard local.lowerBound == 0 else { throw CLIError.usage("the origin hosts the first slice: --layers 0..<k") }
        try model.validate(layers: local)
        let routeText = try a.required("route")
        var promptText = a.string("prompt")
        if let file = a.string("prompt-file") {
            promptText = try String(contentsOfFile: (file as NSString).expandingTildeInPath, encoding: .utf8)
        }
        guard let promptText, !promptText.isEmpty else { throw CLIError.usage("missing --prompt or --prompt-file") }
        let maxTokens = try a.int("max-tokens", default: 64)
        let readPasses = try a.int("read-passes", default: 1)
        let lowLatency = a.flag("low-latency")
        let peerToPeer = !a.flag("no-peer-to-peer")
        let chunkSize = try a.int("chunk-size", default: Chunking.defaultSize)
        let timeout = try a.double("timeout", default: 120)
        let bonjourSeconds = try a.double("bonjour-seconds", default: 5)
        let imagePaths = a.strings("image")
        let me = deviceID(&a)
        // DEVELOPMENT: --bench-slots N runs the alternating-answers bench instead of one answer, each
        // line of the prompt a prompt of its own; --bench-rows sends the conversations by groups in
        // one pass (EXPERIMENTAL, POMMIER_BATCH_ROWS=1 on every device).
        let benchSlots = try a.int("bench-slots", default: 0)
        let benchSeconds = try a.double("bench-seconds", default: 60)
        let benchRows = a.flag("bench-rows")
        let benchGroups = try a.int("bench-groups", default: 3)
        try a.checkAllUsed()
        let images = try imagePaths.map { try readImage($0) }
        guard maxTokens >= 1, readPasses >= 1, chunkSize >= 1 else {
            throw CLIError.usage("--max-tokens, --read-passes and --chunk-size must be at least 1")
        }
        let specs = PeerSpec.list(routeText)
        guard !specs.isEmpty else { throw CLIError.usage("--route names no peer") }

        var tuning = lowLatency ? LinkTuning.lowLatencyExperiment : LinkTuning()
        tuning.peerToPeer = peerToPeer
        say(plaintextWarning)
        stamped("origin \(me): layers \(local) of \(model.layerCount), model \(model.repo)@\(model.revision)"
            + (lowLatency ? ", low-latency link settings" : "") + (peerToPeer ? "" : ", no peer-to-peer"))

        let tokenizer = try await TextTokenizer.load(model: model)
        let prompt = tokenizer.encode(ChatPrompt.qwen4SingleUser(promptText, images: images.count))

        let resolver = RouteResolver(me: me, model: model, tuning: tuning, bonjourSeconds: bonjourSeconds) { stamped($0) }
        let route = try await resolver.resolve(specs, after: local.upperBound)
        if let end = route.last?.layers.upperBound, end != model.layerCount {
            stamped("note: the route ends at layer \(end) of \(model.layerCount); its last node must run with --final, and the text will not be meaningful")
        }

        let session = OriginSession(
            model: model, me: me, layers: local, route: route, tuning: tuning, chunkSize: chunkSize,
            requestTimeout: timeout)
        do {
            stamped("loading layers \(local)")
            let chain = try await session.connect()
            if let runner = session.localRunner {
                stamped(String(
                    format: "loaded layers %@ in %.1f s: weights %@ resident, process %@",
                    "\(local)", runner.loadSeconds, Format.gigabytes(runner.residentWeightBytes),
                    ProcessMemory.summary))
            }
            var imagePrompt: ImagePrompt?
            if !images.isEmpty {
                let prepared = try await session.prepareImages(prompt: prompt, images: images)
                for (path, image) in zip(imagePaths, prepared.encoding.images) { say(describe(image, path)) }
                say(describe(prepared.encoding))
                if let runner = session.localRunner {
                    say("vision tower weights: \(Format.gigabytes(runner.visionTowerBytes)) of the resident weights")
                }
                imagePrompt = prepared
            }
            let promptCount = imagePrompt?.ids.count ?? prompt.count
            stamped("pipeline: " + chain.map { $0.rawValue }.joined(separator: " → ")
                + "; prompt of \(promptCount) tokens in chunks of \(chunkSize)")

            if benchSlots > 0 {
                var options = InterleaveBench.Options()
                options.slots = benchSlots
                options.seconds = benchSeconds
                options.answerTokens = maxTokens
                options.windowSeconds = benchSeconds
                options.rows = benchRows
                options.rowGroups = benchGroups
                let prompts = promptText.split(separator: "\n").map { tokenizer.encode(ChatPrompt.qwen4SingleUser(String($0), images: 0)) }
                _ = try await InterleaveBench.run(
                    origin: session.origin, prompts: prompts, stopTokens: tokenizer.stopTokenIDs, options: options
                ) { stamped($0) }
                await session.shutdown()
                return
            }
            var decoder = tokenizer.makeDecoder()
            print("")
            let report = try await session.generate(
                prompt: prompt, images: imagePrompt, maxTokens: maxTokens, readPasses: readPasses,
                stopTokens: tokenizer.stopTokenIDs
            ) { token in
                let text = decoder.append(token)
                if !text.isEmpty {
                    print(text, terminator: "")
                    fflush(stdout)
                }
            }
            print(decoder.finish())
            print("")
            printReport(report, chunkSize: chunkSize)
            if let links = try? await session.origin.probeLinks(samples: 10, interval: 0.01), !links.isEmpty {
                say("network time per hop (round trip, median of 10 pings):")
                for link in links {
                    say("  \(link.from) → \(link.to): \(Format.milliseconds(UInt64(link.stats.medianMicroseconds)))")
                }
            }
            if let runner = session.localRunner {
                say("memory held here: weights \(Format.gigabytes(runner.residentWeightBytes)) resident, process \(ProcessMemory.summary); each node prints its own")
            }
        } catch {
            print("")
            await session.shutdown()
            throw error
        }
        await session.shutdown()
    }

    static func printReport(_ report: RunReport, chunkSize: Int) {
        for (index, reading) in report.readings.enumerated() {
            let label = report.readings.count == 1 ? "prompt" : (index == 0 ? "prompt, first pass" : "prompt, warm pass \(index)")
            say(String(
                format: "%@: %d tokens in %d chunk(s) of up to %d, read in %.2f s (%.0f tokens/s)",
                label, report.promptTokens, reading.chunks, chunkSize, reading.seconds,
                reading.seconds > 0 ? Double(report.promptTokens) / reading.seconds : 0))
            let parts = reading.computeMicroseconds.map { "\($0.device) \(Format.milliseconds($0.micros))" }
            say("  compute: " + parts.joined(separator: ", ") + "; network and copies \(Format.milliseconds(reading.networkMicroseconds))")
        }
        say(String(
            format: "generated: %d tokens, %.1f tokens/s over %d steps (%@)", report.tokens.count,
            report.tokensPerSecond, report.decodeSteps, report.stoppedOnStopToken ? "stop token" : "token limit"))
        if report.draftsSent > 0 {
            say("MTP drafts: \(report.draftsHeld) of \(report.draftsSent) held")
        }
        if !report.deviceTimes.isEmpty {
            say("time per token per device:")
            for time in report.deviceTimes {
                say("  \(time.device) layers \(time.layers): \(Format.milliseconds(time.millisecondsPerToken))")
            }
            say("  network and copies, all hops: \(Format.milliseconds(report.networkMillisecondsPerToken))")
        }
    }
}

func readImage(_ path: String) throws -> Data {
    let expanded = (path as NSString).expandingTildeInPath
    guard let data = FileManager.default.contents(atPath: expanded) else {
        throw CLIError.usage("cannot read the image \(path)")
    }
    return data
}

func describe(_ image: ImageReading, _ path: String) -> String {
    String(
        format: "image %@: %d×%d px, resized to %d×%d, %d tokens", (path as NSString).lastPathComponent,
        image.sourceWidth, image.sourceHeight, image.resizedWidth, image.resizedHeight, image.tokens)
}

func describe(_ encoding: ImageEncoding) -> String {
    String(
        format: "vision tower: %d image(s), %d tokens, encoded in %.2f s, MLX peak +%@ above the use before",
        encoding.images.count, encoding.images.reduce(0) { $0 + $1.tokens }, encoding.seconds,
        Format.gigabytes(encoding.peakBytesAboveBefore))
}

enum CheckVisionCommand {
    static func run(_ a: inout Arguments) async throws {
        let model = try modelDescriptor(try a.required("model"))
        let range = try layers(a.string("layers") ?? "0..<4")
        let paths = a.strings("image")
        let message = a.string("prompt") ?? "What does this image show?"
        let chunkSize = try a.int("chunk-size", default: 64)
        try a.checkAllUsed()
        guard range.lowerBound == 0 else { throw CLIError.usage("check-vision runs a first stage: --layers 0..<k") }
        guard !paths.isEmpty else { throw CLIError.usage("missing --image") }
        guard chunkSize >= 1 else { throw CLIError.usage("--chunk-size must be at least 1") }
        try model.validate(layers: range)
        let images = try paths.map { try readImage($0) }
        let tokenizer = try await TextTokenizer.load(model: model)
        stamped("layers \(range) with the vision tower, \(images.count) image(s), chunks of \(chunkSize)")
        let r = try await VisionCheck.run(
            model: model, layers: range, tokenizer: tokenizer, message: message, images: images, chunkSize: chunkSize)
        say(String(
            format: "loaded in %.1f s: weights %@ resident, of which vision tower %@; MLX active after load %@",
            r.loadSeconds, Format.gigabytes(r.residentWeightBytes), Format.gigabytes(r.visionTowerBytes),
            Format.gigabytes(r.activeBytesAfterLoad)))
        for (path, image) in zip(paths, r.images) {
            say(describe(image.reading, path))
            say("  features \(image.featureRows) × \(image.featureWidth), non-finite \(image.nonFiniteFeatures)")
        }
        say(describe(r.encoding))
        say("prompt: \(r.promptTokens) tokens, of which \(r.imageTokens) image placeholders; state width \(r.stateWidth)")
        say(String(
            format: "one pass versus chunks of %d: identical %d of %d values, largest difference %.6g, largest magnitude %.6g, non-finite %d",
            r.chunkSize, r.identicalValues, r.totalValues, r.maxAbsoluteDifference, r.largestMagnitude, r.nonFiniteValues))
        say(String(
            format: "logits after the stage versus the library's multimodal path (one pass, then the last token, on both sides): largest difference %.6g (largest logit magnitude %.6g); top 5 %@ versus %@",
            r.referenceMaxAbsoluteDifference, r.referenceLargestMagnitude, "\(r.stageTop5)", "\(r.referenceTop5)"))
        say(String(format: "the library's path run twice: largest difference %.6g", r.referenceRepeatMaxAbsoluteDifference))
        say(String(format: "same with text positions instead of the image's: largest difference %.6g", r.textPositionsMaxAbsoluteDifference))
        say(String(
            format: "in chunks of %d: versus the library's path in the same chunks %.6g; versus one pass %.6g", r.chunkSize,
            r.chunkedReferenceMaxAbsoluteDifference, r.chunkedVersusOnePassMaxAbsoluteDifference))
        say("MLX peak while reading the prompts: \(Format.gigabytes(r.peakBytes)); process \(ProcessMemory.summary)")
    }
}

enum DiscoverCommand {
    static func run(_ a: inout Arguments) async throws {
        let seconds = try a.double("seconds", default: 3)
        let peerToPeer = !a.flag("no-peer-to-peer")
        try a.checkAllUsed()
        say("browsing \(ServiceAdvertisement.serviceType) for \(seconds) s" + (peerToPeer ? " (peer-to-peer included)" : ""))
        let devices = await DeviceScanner.scan(seconds: seconds, peerToPeer: peerToPeer)
        if devices.isEmpty {
            say("no device found")
            return
        }
        for device in devices {
            let ad = device.advertisement
            say("\(device.id)  \"\(ad.name)\"  \(ad.kind.rawValue)  protocol \(ad.protocolVersion)"
                + (ad.protocolVersion == WireProtocol.version ? "" : " (incompatible)"))
            say("    interfaces: \(device.interfaces.joined(separator: ", "))  seen over peer-to-peer Wi-Fi: \(device.overPeerToPeer ? "yes" : "no")")
            say("    addresses: \(device.addresses.isEmpty ? "(not resolved)" : device.addresses.joined(separator: "  "))")
        }
    }
}

enum ProbeCommand {
    static func run(_ a: inout Arguments) async throws {
        let model = try modelDescriptor(try a.required("model"))
        let specs = PeerSpec.list(try a.required("route"))
        let samples = try a.int("samples", default: 20)
        let peerToPeer = !a.flag("no-peer-to-peer")
        let bonjourSeconds = try a.double("bonjour-seconds", default: 5)
        let me = deviceID(&a)
        try a.checkAllUsed()
        guard !specs.isEmpty else { throw CLIError.usage("--route names no peer") }
        guard (1...1000).contains(samples) else { throw CLIError.usage("--samples must be 1 to 1000") }
        say(plaintextWarning)
        var base = LinkTuning()
        base.peerToPeer = peerToPeer
        let resolver = RouteResolver(me: me, model: model, tuning: base, bonjourSeconds: bonjourSeconds) { stamped($0) }
        let route = try await resolver.resolve(specs, after: nil)
        var low = LinkTuning.lowLatencyExperiment
        low.peerToPeer = peerToPeer
        for (label, tuning) in [("default link settings", base), ("--low-latency (interactive service class, 20 ms keep-awake pings)", low)] {
            let session = OriginSession(model: model, me: me, layers: nil, route: route, tuning: tuning)
            do {
                try await session.connect()
                let links = try await session.origin.probeLinks(samples: UInt16(samples), interval: 0.02)
                say("\(label):")
                for link in links {
                    let s = link.stats
                    say(String(
                        format: "  %@ → %@: min %.2f ms, median %.2f ms, p95 %.2f ms (%d samples)",
                        link.from.rawValue, link.to.rawValue, Double(s.minimumMicroseconds) / 1000,
                        Double(s.medianMicroseconds) / 1000, Double(s.p95Microseconds) / 1000, s.samples))
                }
            } catch {
                await session.shutdown()
                throw error
            }
            await session.shutdown()
        }
    }
}

enum CheckChunksCommand {
    static func run(_ a: inout Arguments) async throws {
        let model = try modelDescriptor(try a.required("model"))
        let range = try layers(a.string("layers") ?? "0..<2")
        let tokens = try a.int("tokens", default: 4000)
        let chunkSize = try a.int("chunk-size", default: Chunking.defaultSize)
        let promptFile = a.string("prompt-file")  // a text of your own in place of the repeated paragraph
        let countFile = a.string("count-experts")  // writes [layer][expert] choice counts as JSON
        try a.checkAllUsed()
        guard range.lowerBound == 0 else { throw CLIError.usage("check-chunks runs a first stage: --layers 0..<k") }
        try model.validate(layers: range)
        let tokenizer = try await TextTokenizer.load(model: model)
        let paragraph = """
            The orchard keeps a record of every tree: when it was planted, which variety it bears, how much \
            fruit it gave each autumn and which branches were pruned. Seasons follow one another, and the \
            notes grow longer each year, with numbers like 1987, 2004 and 3.75 kilograms per branch.

            """
        var text = ""
        var ids: [Int32] = []
        if let promptFile {
            ids = tokenizer.encode(ChatPrompt.qwen4SingleUser(try String(contentsOfFile: promptFile, encoding: .utf8)))
        }
        while promptFile == nil, ids.count < tokens {
            text += paragraph
            ids = tokenizer.encode(ChatPrompt.qwen4SingleUser(text))
        }
        let prompt = Array(ids.prefix(tokens))
        stamped("layers \(range): \(prompt.count) tokens, one pass versus chunks of \(chunkSize)")
        let r = try await ChunkCheck.run(
            model: model, layers: range, prompt: prompt, chunkSize: chunkSize, countExperts: countFile != nil)
        if let countFile, let counts = r.expertCounts {
            try JSONSerialization.data(withJSONObject: ["tokens": prompt.count, "layers": counts]).write(to: URL(fileURLWithPath: countFile))
            say("expert choices of \(counts.count) layers written to \(countFile)")
        }
        say(String(format: "state: %d tokens × %d values (%@)", r.tokens, r.width, "\(r.dtype)"))
        say(String(format: "time: one pass %.2f s, chunks %.2f s", r.singlePassSeconds, r.chunkedSeconds))
        say(String(format: "checksum of the chunked state: %.6f", r.checksum))
        say(String(
            format: "identical values: %d of %d (%.2f %%)", r.identicalValues, r.totalValues,
            100 * Double(r.identicalValues) / Double(max(1, r.totalValues))))
        say(String(
            format: "largest difference %.6g, mean difference %.6g, largest magnitude %.6g, last row largest difference %.6g, non-finite %d",
            r.maxAbsoluteDifference, r.meanAbsoluteDifference, r.largestMagnitude, r.lastRowMaxAbsoluteDifference,
            r.nonFiniteValues))
    }
}

enum TokenizeCommand {
    static func run(_ a: inout Arguments) async throws {
        let model = try modelDescriptor(try a.required("model"))
        let text = try a.required("text")
        let chat = a.flag("chat")
        try a.checkAllUsed()
        let tokenizer = try await TextTokenizer.load(model: model)
        let ids = tokenizer.encode(chat ? ChatPrompt.qwen4SingleUser(text) : text)
        say("\(ids.count) tokens: " + ids.map(String.init).joined(separator: " "))
        say("decoded: \(tokenizer.decode(ids).debugDescription)")
        say("stop tokens: " + tokenizer.stopTokenIDs.sorted().map { "\($0) \(tokenizer.decode([$0]).debugDescription)" }.joined(separator: ", "))
    }
}
