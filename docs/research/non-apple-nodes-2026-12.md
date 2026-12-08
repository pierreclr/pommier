# Nodes that are not Apple devices (2026-12-08)

**Question.** Pommier v0.1 runs on Macs and iPads, with MLX. Could a Linux or Windows machine with a CUDA card join an orchard? Could a llama.cpp node?

This is a desk study. Nothing below was built or run on non-Apple hardware. Claims are tagged as described in [`docs/README.md`](../README.md#writing-a-study): **[C]** read in this repository, **[K]** from memory and not checked again, **[I]** inference to test.

## Short answer

1. **The network side is already engine-neutral.** What crosses a link is a frame of raw numbers with a declared width and number format. Nothing in it is specific to MLX or to Apple [C].
2. **The hard part is the engine, not the protocol.** A node must run *layers a to b* of the model on a state it receives, and keep its own conversation cache. MLX lets us do that with a small patch. llama.cpp has no such entry point in its public API [K]; PyTorch does it in a few lines [K].
3. **The easiest first non-Apple node is a small PyTorch program, not llama.cpp** [I]. It can read the same weight files as the Apple devices, so the whole orchard computes one and the same model.
4. **A llama.cpp node means mixing two quantizations of the model.** GGUF files and MLX files do not hold the same numbers [K]. Mixing them along the layers should work in principle, as a model quantized differently per layer [I], but the quality has to be measured before anyone relies on it.
5. **Three things in Pommier must change first**: a written protocol specification with test vectors, placement from measured speed instead of the Apple chip table, and a model identity that can say "same model, different quantization".
6. **Where it pays off**: a gaming PC with an 8 to 16 GB card next to a Mac. A 24 GB card holds this whole model alone and needs no orchard [I].

## What a node has to do

A node that hosts a slice does four things [C]:

| Duty | Where it is defined | Tied to Apple? |
|---|---|---|
| Be found and approved, report what it holds, receive the plan | Control protocol: a 10-byte header then JSON, over TCP (`ControlProtocol.swift`) | Only the discovery (Bonjour) |
| Fetch its slice of the weights | HTTP range requests to Hugging Face (`ModelStore/`) | No |
| Receive a state, run its layers, pass the state on | Pipeline protocol: length-prefixed binary frames over TCP (`WireProtocol.swift`) | No |
| Keep its own part of the conversation cache | Inside the engine (`Engine/`) | The engine is MLX |

The state of a token is `width` values (4,096 for the supported model) in a declared format: `float16`, `bfloat16` or `float32` [C]. The handshake carries a protocol version, a model identity and the route; a peer with another identity is refused [C].

Three roles are heavier than the others, and a first non-Apple node should avoid them [I]:

- **The first device** tokenizes the request, encodes images, serves the local API and coordinates the orchard. Keep it on a Mac.
- **The last device** holds the output head and picks the token. This one is simple (an argmax in v0.1) and a non-Apple node could do it.
- **A middle device** only runs layers. This is the easiest role to implement elsewhere.

## The protocols

Both protocols are plain TCP with little-endian integers, described in comments at the top of their source files [C]. They are not yet a specification: nobody outside this code base has implemented them, there are no published test vectors, and the JSON messages of the control protocol are defined by Swift's `Codable` synthesis (for example a Swift `Range` is encoded as a two-element array) [C].

**Discovery.** Devices find each other with Bonjour (`_pommier-ctl._tcp` and `_pommier._tcp`) [C]. Linux has Avahi and Windows resolves mDNS natively or with Apple's Bonjour service [K], so a non-Apple node can advertise itself. Since v0.1 devices also exchange plain IPv4 addresses and use fixed ports (11436 and 11437) once they know each other [C], so a node could also be added by address, with no Bonjour at all. That needs a small addition to the interface.

**What does not carry over**: the direct wireless link between Apple devices (AWDL) and the cable-interface selection are Apple-only [C]. A non-Apple node is reachable over Ethernet or the access point's Wi-Fi. Ethernet is the link we recommend anyway.

**The Swift code itself does not port.** Swift runs on Linux and Windows, but the transport is written against Apple's Network framework and the engine against MLX and Metal [C]. A non-Apple node is a second implementation of the two protocols, in whatever language its engine speaks. That is why the specification comes first.

## The engine

### PyTorch on CUDA

In Hugging Face `transformers`, a model's decoder layers are a plain list. Running layers a to b on a given state, with a per-layer cache, is a short loop [K]. A node of a few hundred lines of Python could speak the pipeline protocol and run a slice on a CUDA card [I].

The weights are the open point. Three options [I]:

- **Read the MLX 4-bit files directly.** MLX quantization stores, for each group of weights, packed integers plus a scale and a bias [K]. A custom PyTorch linear layer can compute with them, either unpacking on the fly or once at load. The node then computes the same model as the Apple devices, and the model identity can stay as it is. This is the option to try first.
- **Load the original 16-bit weights.** Exact, but about four times larger: 35 billion parameters at 16 bits is about 70 GB for the whole model, so about 1.7 GB per layer. A 12 GB card would host six or seven layers. Usable for a first correctness test, not as a product.
- **Use another 4-bit scheme** (bitsandbytes and similar). Same caveat as llama.cpp below: different numbers.

The supported model keeps a large lookup table on disk and touches little of it per token [C]. Whatever the engine, a node needs an equivalent of that (memory-mapped weights), or it must hold the table in memory. This was not examined for PyTorch.

### llama.cpp

llama.cpp is what most people outside the Apple world run, on CUDA, Vulkan, or plain CPUs. Two obstacles:

1. **No public way to run a range of layers on an injected state** [K]. Its API goes from tokens to logits. Projects that split a model across machines either patch its internals (prima.cpp) or split at a lower level: llama.cpp's own RPC backend ships tensors of the compute graph to remote workers, which moves far more data per token than a 16 KB state [K]. A Pommier node on llama.cpp means maintaining a patch to its decode loop, as we already do for `mlx-swift-lm`.
2. **GGUF weights are not MLX weights** [K]. Both are "4-bit", but the schemes differ, so layer 20 computed from a GGUF file is not the same function as layer 20 from the MLX file.

Mixing is not absurd [I]. The state between two layers means the same thing whatever the quantization of the layers before it: each quantized layer approximates the same original layer. A chain with MLX layers 0 to 20 and GGUF layers 20 to 40 is a model quantized differently in its two halves, and per-layer mixed quantization is common practice. The risks are specific details that must match exactly: where the normalization sits at a slice boundary, how rotary positions are passed for image tokens, the number format at the boundary. And the quality of the mix is unknown until measured.

Whether llama.cpp supports this model family at all on the date of this study was not checked.

### Numerical agreement

Even with identical weights, Metal and CUDA will not produce identical bits [K]. Pommier never needed bit equality: each device keeps its own cache, and only the state crosses the link. What matters is that the final distribution stays close. The test is the one already on the roadmap for the 4-bit conversion: compare the output distribution of the mixed chain with a single-engine reference (KL divergence over a fixed set of prompts), and check that greedy decoding gives the same text on a few hundred tokens.

## What must change in Pommier first

1. **A protocol specification** (`docs/protocol.md`), with frames captured as test vectors, and the control messages given an explicit JSON shape. Today the Swift types are the specification [C].
2. **Placement by measurement.** The planner estimates a device's speed from a table of Apple chips: milliseconds per layer is about 151 divided by the chip's memory bandwidth in GB/s, a rule fitted on three chips [C]. It says nothing about a CUDA card. A node must be able to report a measured time per layer, and the planner must use it. This is already a roadmap item; it becomes a prerequisite.
3. **Model identity.** Today it is a hash of the parts of `config.json` that define the computation, quantization included [C]. A mixed orchard needs two levels: same base model (required), same quantization (reported, and the mix shown to the user as such).
4. **A device kind that is neither Mac nor iPad**, for the memory rules (how much to leave to the system, runtime overhead per slice) [C]. On a CUDA node the lent memory is video memory, a different budget from the machine's RAM.
5. **A headless node.** The app is SwiftUI. A non-Apple node is a command-line program approved from an Apple device's interface, or with a pre-shared code once pairing exists.

## Is it worth it?

- **Yes, for the small-card case** [I]. Cards with 8 to 16 GB are the common ones, and they are fast: video memory bandwidth is several times that of a base M-series chip [K]. Under Pommier's placement rule, the fastest device is loaded first, so such a node would take as many layers as its memory allows and shorten the time per token of the whole chain.
- **No, for a big card** [I]. With 24 GB the model fits on the card alone, which will always beat a chain.
- **It changes what the project says about itself.** v0.1 is "your Apple devices". Opening it is a different promise, with a second code base to keep in step. That argues for doing it as a reference node outside the app, driven by the specification, rather than inside the Swift packages.

## Suggested order

1. Write the protocol specification and capture test vectors from a running orchard.
2. A PyTorch middle node on CPU, reading the MLX 4-bit files, on any machine. Compare its output state with an MLX device's for the same input: this validates the protocol and the weight reading with no GPU involved.
3. The same node on CUDA. Measure time per layer; add measured placement.
4. Only then, a llama.cpp node and the mixed-quantization quality measurement.

Steps 1 and 2 need no hardware we do not own.

## Not verified in this study

- The current state of llama.cpp's API, of prima.cpp, and their support for this model family.
- The exact layout of MLX's quantized tensors, beyond what the engine already relies on.
- Any speed figure for a CUDA card on this model.
- Whether the on-disk lookup table of this model family has a ready equivalent in PyTorch.
