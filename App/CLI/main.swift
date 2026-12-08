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

let knownFlags: Set<String> = ["allow-any", "no-peer-to-peer", "low-latency", "final", "no-advertise", "chat", "help"]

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
