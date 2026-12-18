// pommier: command-line tool of Pommier. See `pommier help`.
import Foundation
import PommierCore
import PommierMesh
import PommierRuntime

setvbuf(stdout, nil, _IOLBF, 0)

let usage = """
    pommier: pool the memory of your Apple devices to run one large language model.

    usage:
      pommier node --model <dir> --layers <first>..<last> [--port N] [--name "…"] [--id ID]
                   [--no-peer-to-peer] [--members id,id | --allow-any] [--final] [--bind HOST]
                   [--chunk-size N]
          Load layers first..<last (last excluded), advertise over Bonjour and serve them.
          Without --members or --allow-any, the node refuses every device.
          --final answers with tokens although the slice does not end at the model's last layer.

      pommier run --model <dir> --layers 0..<k --route <peer>,<peer>,… --prompt "…"
                  [--prompt-file PATH] [--max-tokens N] [--read-passes N] [--low-latency]
                  [--no-peer-to-peer] [--chunk-size N] [--id ID] [--timeout S] [--image PATH]…
          This device hosts the first slice and drives the generation. A peer is host:port
          ("[fe80::1%en6]:7447" for IPv6 link-local) or a Bonjour device id or name.
          --image (repeatable) puts an image before the prompt's text; the model directory
          must hold the vision tower and preprocessor_config.json.

      pommier discover [--seconds N] [--no-peer-to-peer]
          List the devices advertising Pommier on the network.

      pommier probe --model <dir> --route <peer>,… [--samples N] [--no-peer-to-peer]
          Link round trips per hop, with the default link settings and with --low-latency.
          Probing opens a new pipeline session, which ends any conversation in progress.

      pommier check-chunks --model <dir> [--layers 0..<2] [--tokens N] [--chunk-size N]
                           [--prompt-file PATH] [--count-experts FILE.json]
          Compare a first stage's state for a long prompt read in one pass and in chunks.

      pommier check-vision --model <dir> --image PATH [--image PATH]… [--layers 0..<4]
                           [--prompt "…"] [--chunk-size N]
          Encode images with the vision tower and read a prompt holding them with a first
          stage: feature shapes, one pass versus chunks, and the logits after the stage
          against the library's own multimodal prompt path.

      pommier tokenize --model <dir> --text "…" [--chat]
          Show the token ids of a text (--chat: wrapped in the single-message chat prompt).

    Layer ranges are written first..<last (last excluded) or first...last (last included).
    """

let knownFlags: Set<String> = ["bench-rows", "allow-any", "no-peer-to-peer", "low-latency", "final", "no-advertise", "chat", "help"]

func say(_ line: String) {
    print(line)
}

/// Status lines of long-running commands carry a time stamp.
func stamped(_ line: String) {
    let formatter = DateFormatter()
    formatter.dateFormat = "HH:mm:ss.SSS"
    print("[\(formatter.string(from: Date()))] \(line)")
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write("error: \(message)\n".data(using: .utf8)!)
    exit(1)
}

func layers(_ text: String) throws -> Range<Int> {
    guard let range = LayerRange.parse(text) else {
        throw CLIError.usage("layers \"\(text)\": write first..<last (last excluded), e.g. 2..<4")
    }
    return range
}

func modelDescriptor(_ path: String) throws -> ModelFiles {
    let expanded = (path as NSString).expandingTildeInPath
    return try ModelFiles(directory: URL(fileURLWithPath: expanded, isDirectory: true))
}

func deviceID(_ arguments: inout Arguments) -> DeviceID {
    arguments.string("id").map(DeviceID.init) ?? DeviceIdentity.storedID()
}

var commandLine = Array(CommandLine.arguments.dropFirst())
guard let command = commandLine.first, !["help", "--help", "-h"].contains(command) else {
    print(usage)
    exit(commandLine.isEmpty ? 1 : 0)
}
commandLine.removeFirst()

do {
    var arguments = try Arguments(commandLine, flags: knownFlags)
    switch command {
    case "node": try await NodeCommand.run(&arguments)
    case "bench":
        // pommier bench [--seconds N] [--only cpu|gpu]: N seconds of sustained GPU work after the short measures.
        let seconds = try arguments.int("seconds", default: 60)
        let only = arguments.string("only")  // "cpu" or "gpu": that sustained run alone
        let models = arguments.string("relay")  // folder of scripts/relay-cost.py's Core ML models, or "none"
        if let heat = arguments.string("heat") {
            // pommier bench --heat <model.mlmodelc>[,<experts>,<tokens> | ,<GFLOP>g]: that block held on
            // the Neural Engine. Without the flops, they come from the models.json beside the model.
            let parts = heat.split(separator: ",").map(String.init)
            var gflops: Double?
            if parts.count == 3, let experts = Int(parts[1]), let tokens = Int(parts[2]) {
                gflops = HardwareBench.expertGFLOP(experts: experts, tokens: tokens)
            } else if parts.count == 2, parts[1].hasSuffix("g"), let value = Double(parts[1].dropLast()) {
                gflops = value
            } else if parts.count != 1 {
                fail("--heat <model.mlmodelc>[,<experts>,<tokens> | ,<GFLOP>g]")
            }
            try arguments.checkAllUsed()
            HardwareBench.heat(model: URL(fileURLWithPath: parts[0]), gflopsPerCall: gflops, seconds: Double(seconds)) { stamped($0) }
            break
        }
        if let directory = arguments.string("top-experts") {
            // pommier bench --top-experts <model dir> --texts <ids file> (--layers 0..<14 | --slices a..<b,...):
            // speed with the process's POMMIER_TOP_EXPERTS, or agreement of K = 8, 6, 4, 2 (MEASUREMENT).
            let texts = try arguments.required("texts")
            let range = try arguments.string("layers").map { try layers($0) }
            let slices = try (arguments.string("slices") ?? "0..<7,7..<14,14..<20,20..<27,27..<34,34..<40").split(separator: ",").map { try layers(String($0)) }
            try arguments.checkAllUsed()
            try HardwareBench.topExperts(
                directory: URL(fileURLWithPath: (directory as NSString).expandingTildeInPath, isDirectory: true),
                layers: range, slices: slices, tokens: URL(fileURLWithPath: texts)) { stamped($0) }
            break
        }
        if let directory = arguments.string("batch-divergence") {
            // pommier bench --batch-divergence <model dir> --texts <ids file> (--layers 0..<8 | --slices 0..<14,14..<27,27..<40 [--tokens 40]):
            // probes on one slice, or greedy picks of the whole model slice after slice (DEVELOPMENT).
            let texts = try arguments.required("texts")
            let range = try arguments.string("layers").map { try layers($0) }
            let slices = try (arguments.string("slices") ?? "0..<14,14..<27,27..<40").split(separator: ",").map { try layers(String($0)) }
            let steps = try arguments.int("tokens", default: 40)
            let rows = try arguments.int("rows", default: 8)
            try arguments.checkAllUsed()
            try HardwareBench.batchRowsDivergence(
                directory: URL(fileURLWithPath: (directory as NSString).expandingTildeInPath, isDirectory: true),
                layers: range, slices: slices, texts: URL(fileURLWithPath: texts), steps: steps, rows: rows) { stamped($0) }
            break
        }
        if let directory = arguments.string("batch-rows") {
            // pommier bench --batch-rows <model dir> [--layers 0..<8] [--conversations 1,2,4,8] [--tokens 32]:
            // one row of several conversations in one pass, against one pass per conversation (EXPERIMENTAL).
            let range = try layers(arguments.string("layers") ?? "0..<8")
            let counts = (arguments.string("conversations") ?? "1,2,4,8").split(separator: ",").compactMap { Int($0) }
            let tokens = try arguments.int("tokens", default: 32)
            try arguments.checkAllUsed()
            try HardwareBench.batchRows(
                directory: URL(fileURLWithPath: (directory as NSString).expandingTildeInPath, isDirectory: true),
                layers: range, counts: counts, tokens: tokens) { stamped($0) }
            break
        }
        if let model = arguments.string("chunk-relay") {
            // pommier bench --chunk-relay <model.mlmodelc> [--rounds N]: a chunk handed GPU -> Core ML -> GPU.
            let rounds = try arguments.int("rounds", default: 200)
            try arguments.checkAllUsed()
            HardwareBench.chunkRelay(model: URL(fileURLWithPath: model), rounds: rounds) { stamped($0) }
            break
        }
        try arguments.checkAllUsed()
        if let models {
            // pommier bench --relay <folder|none>: the cost of a hand-over between compute units.
            HardwareBench.relay(coreML: models == "none" ? nil : URL(fileURLWithPath: models)) { stamped($0) }
            break
        }
        HardwareBench.run(sustained: Double(seconds), only: only) { stamped($0) }
    case "run": try await RunCommand.run(&arguments)
    case "discover": try await DiscoverCommand.run(&arguments)
    case "probe": try await ProbeCommand.run(&arguments)
    case "check-chunks": try await CheckChunksCommand.run(&arguments)
    case "check-vision": try await CheckVisionCommand.run(&arguments)
    case "tokenize": try await TokenizeCommand.run(&arguments)
    default: throw CLIError.usage("unknown command \"\(command)\"; see pommier help")
    }
} catch let error as CLIError {
    fail("\(error) (see: pommier help)")
} catch {
    fail("\(error)")
}
