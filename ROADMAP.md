# Roadmap

Pommier is a proof of concept: it serves one model across a few Apple devices on a port. Everything below is open for anyone to pick up. Items are grouped by theme, not ordered by priority. Last reviewed on 15 December 2026, after the work described on the [project page](https://pierreclr.github.io/pommier/).

## Done since v0.1

- **Several conversations at once**: one in flight per device, the others queue; sixteen contexts kept per device, the least recently used one is dropped first.
- **Tool calls** survive on the ring, and a coding agent (opencode) runs on the API.
- **A conversation resumes between two requests**, and conversations that start with the same text read it once: each device takes a snapshot of its state every 1,024 tokens of a first prompt, and a new conversation starts from the nearest one. The API reports `cached_tokens`; `DELETE /v1/contexts` clears the contexts.
- **The image encoder on one device only**, which need not be the one that receives the request.
- **A relay through a cabled neighbour**: a Mac passes the state on between two devices it is cabled to. Set with a development command for now.
- **The GPU stays at speed between tokens**, and the weights stay in memory while the model is idle.
- **The pipeline reopens on the cable** when a cable appears after it was opened over Wi-Fi.
- **Cables measured**: Thunderbolt between two Macs 0.7 ms per hop, USB-C to an iPad about 1 ms.

## Serving several conversations

- **Let the app choose what was set by hand.** The three-device split, the relay and the device that hosts the image encoder are set with development commands. The app should decide them from what it measures.
- **Two conversations per pass on each device.** Measured at 1.1 to 1.25 times the cost of one pass, which would double the conversations in flight.
- **Admission by measurement.** The origin already times every device at every token; use it to decide how many conversations to admit instead of a fixed number per device.
- **A low-priority queue** for work that can wait (a batch endpoint), served only when a place is free and the chips are cool.
- **Pace by heat.** Ten minutes flat out cost a third of the throughput on three fanless devices. Spread the load, or slow down before the system does.
- **Context condensed by the ring itself**, in its spare slots (see Under study), so that a conversation has no maximum length.
- **Rebuild a context from the origin** when a device leaves: today unplugging a device loses the conversations it held a part of.
- **Snapshots beyond the first prompt.** Only the first prompt of a conversation is marked; a later turn cut short is read again from there. Snapshots cannot be dropped one by one either: that needs a message in the wire protocol.
- **Speech to text on the Neural Engine**, as a service of the orchard: measured apart (Whisper), to build with WhisperKit and a transcription route in the API.
- **See the mesh in the app.** A view of the real hops (direct, relayed, cable or Wi-Fi) is coded and tested in logic; check it on the devices.

## Memory and device sharing

- **Lending profiles.** v0.1 has one setting per device: how much memory it lends. Add presets that match how a device is used: dedicated (lend almost everything), shared (stay comfortable for daily use), occasional (lend a little).
- **Hand layers over under load.** When a machine's owner needs memory, it passes some of its layers to the rest of the orchard instead of dropping out, and takes them back when idle.
- **Fleet mode.** Many machines on an office network: admission by policy rather than device by device, several orchards serving several models, usage and energy figures per machine.
- **Adaptive lending.** Watch memory pressure and give memory back to the device's owner when they need it, then re-plan the placement; take it again when the device is idle.
- **Unload after inactivity.** Release the weights after a configurable idle time and reload on the next request, so an orchard does not hold memory all day.
- **Schedules.** Lend more at night or while charging; lend nothing on battery.
- **Read long prompts in chunks** so a device close to its limit does not run out of working memory on a large context.

## Trust and network

- **Return the token through the chain when the origin's Wi-Fi is the noisy one.** The last stage answers the origin directly; when the origin is cabled to its neighbour and its own Wi-Fi has latency spikes, going back through the cable may be faster.
- **Quiet the system's own peer-to-peer Wi-Fi.** With Pommier closed, one of the test Macs still showed 70 to 110 ms spikes to the access point (AirDrop, Handoff and similar services use the same radio). Document what the owner can turn off, and measure the gain.
- **A faster wireless transport.** This is the main lever on speed: the direct wireless hop costs 17 to 27 ms per token while a ping on the same link takes 7 ms, so most of the cost is latency spikes. Explore Wi-Fi Aware, datagram transports, traffic classes, keeping the radio on one channel, and per-pair path selection by measured tail latency.
- **Send less per token.** The state crossing each hop is 16 KB per token, uncompressed. Compressing it would cut both the per-token cost and the transfer of long prompts, and make slower links usable.
- **Suggest the cabling.** The app knows each device's ports and the measured cost of each link. Have it say which cables to plug where to get the fastest orchard from the devices present ("plug the second iPad into the other Mac"), and what a cable is limiting (a charging cable negotiates 480 Mb/s where the devices could do 10 Gb/s).
- **Authenticated, encrypted links** built on the system's frameworks (system TLS, Keychain, Secure Enclave keys). v0.1 asks for manual approval of each device but sends data in plaintext and does not prove a device's identity.
- **Automatic pairing of one person's devices** through iCloud Keychain, keeping "knock at the door" for other people's devices.
- **Benchmark the links**: home Wi-Fi, direct peer-to-peer Wi-Fi, USB-C, Thunderbolt. Find out whether keeping the radio awake brings Wi-Fi from about 18 ms per round trip to the 5 ms it achieves at best. Thunderbolt and USB-C are measured (see Done); Ethernet through a switch is not.
- **Spare devices and redundancy.** Show a device that is in the orchard but not needed ("left out: adding it would slow generation from 20 to 14 tk/s and free 4 GB on the Mac"), and let it keep a slice ready so it can take over when another device leaves.
- **Re-plan live** when a device leaves or joins, without restarting the conversation.
- **Background GPU on iPad** with the continued-processing entitlement, so the app need not stay on screen.

## Models

- **More model families.** Slicing is written per architecture; only Qwen 4 mixture-of-experts is supported today. Dense models, other mixture-of-experts families, coding and agent-oriented models.
- **Pick a model for your orchard.** Rank the compatible models by what this set of devices can do with them: estimated tokens per second for the memory each device lends. Filters: "at least N tokens per second", "at most X % of every device", "fits the sliders as they are".
- **Beyond language models**: speech, vision, embeddings, image generation, wherever a layer-wise split makes sense. First experiments (a stage for a voice model, blocks of an image model) are on the `prototypes` branch.
- **Batching.** Tool calls, concurrent requests, sampling settings and the reasoning mode are in.
- **Upstream the slicing hooks** to `mlx-swift-lm` so the patch in `Engine/patches/` is no longer needed.

## Speed

- **Compute ahead**: let a device start the next token's work while the others finish the current one.
- **Compiled decoding path** and less copying between MLX and the network.
- **Placement by measurement**: time each device per layer at first run rather than estimating from the chip's memory bandwidth.

## Under study

Ideas worth a look, with no decision taken and no work started.

- **Orchards that are not all Apple.** Pommier is written in Swift on MLX, so every device has to be a Mac or an iPad with an M-series chip. A mixed orchard (a PC with an NVIDIA or AMD card next to a Mac) would need a second engine behind the same ring protocol: the protocol only carries the hidden state between layers, so in principle a slice could be computed by anything that loads the same weights and produces the same numbers. Open questions: which engine (a C++ one that builds for CUDA, HIP and Metal is the obvious candidate), whether two engines agree closely enough on a quantized model for the output to stay coherent, and whether the name still fits. A nearer variant: a graphics card plugged into a Mac. Since April 2026 a third-party driver approved by Apple (TinyGPU, from Tiny Corp) runs AMD and NVIDIA cards on M-series Macs over USB4 or Thunderbolt, for compute only and with the tinygrad engine only; MLX goes through Metal and does not see the card. The card would therefore be one more device of the orchard with its own engine, not extra memory for the Mac.
- **Keep the experts a conversation uses, leave the rest on disk.** A mixture-of-experts model calls a few experts per token, and the same ones come back. Single-machine engines such as [Strata](https://github.com/Niko1221/Strata) (MIT) fit a model larger than memory by caching the most-used experts and reading the others from the SSD as needed. The two approaches add up: each device in an orchard could hold more layers than its lent memory allows. Read from its documentation and installer only, not run: on a Mac it offers Qwen3.8-Flash-Next packs of 37.6 GB and more, measured down to 32 GB of memory, so there is no like-for-like figure against an orchard yet.
- **Draft, then check.** Qwen 4 ships a small draft layer (MTP) that guesses the next few tokens; one pass of the full model checks them all and keeps the ones it agrees with, for the same output in fewer passes. In an orchard a pass is a full trip round the ring, so each accepted draft saves a whole round of hops: the gain should be larger here than on one machine. Measured on a pair on 11 December: 56 to 94 % of the drafts are accepted, with no net gain in speed (20 to 28 tk/s against 23 to 28). Left off.
- **Place whole models, not only slices.** A speech-to-text model fits on any one device, so slicing it buys nothing. What helps is deciding which device of the orchard holds it: the least used one, the one on mains power, the one with memory to spare. The orchard then serves several models at once (speech on the iPad, the language model across the Macs) behind the same local API, `/v1/audio/transcriptions` next to `/v1/chat/completions`. Slicing becomes one placement strategy among others.
- **Load the model the request names.** Today the orchard serves the one model it was started with and ignores the `model` field. Make that field decide: the orchard keeps a catalogue of the models its devices hold on disk (`/v1/models` lists them), and a request for one that is not loaded triggers a plan (which devices, whole or sliced, what has to be unloaded to make room), the load, then the answer. The caller only sees a slower first reply. Open questions: how long a caller waits before an error, which model gets evicted when memory is short, and whether a device may refuse to drop what its owner is using.
- **Pommier as a library.** Discovery, admission, lending and placement packaged as a Swift package that another app embeds, so that its own copies on a person's devices find each other and send work to the best placed one, without the person opening a second app. Open questions: what the embedded surface is (probably "run this request on the best device" rather than "here is a ring"), how two apps embedding it on the same device share memory instead of each loading its own copy of a model, and what an app without the library has to speak to join (the wire protocol, documented).
- **Reach your orchard from outside the local network.** A phone on mobile data asks the Mac left at home to do the work. Needs everything in "authenticated, encrypted links" first, then a way to reach a device behind a home router: a direct connection when the network allows it, a relay that only sees encrypted traffic otherwise. Only whole requests make sense over such a link (an audio clip in, a text out), never a ring hop per token.
- **Lending compute only.** A device that runs a request for another one receives its input in clear, whatever encrypts the link. So "it only lends compute" is safe between one person's devices, and a matter of trust between different people's. To be written down before any automatic admission.
- **Use the waiting device, and split inside the layers.** A ring is pipeline parallelism: the devices take turns, so two chips are no faster than one (Apple's own figures for two Macs: 15.7 tk/s in pipeline, 25.0 with tensor parallelism, where each machine holds half of every layer and both compute at once). Two directions. First, give the device that waits independent work: read a long prompt as a chain (the first device starts chunk two while the second reads chunk one), generate several takes at once, run the two passes of a guided image step on two devices. Second, tensor parallelism through MLX's own `mx.distributed`: its fast transport needs Thunderbolt 5 Macs and macOS 26.2, its `ring` transport runs over any network link. The exchange per layer costs about as much as the layer for text (2 to 4 ms), so it should only pay where a layer is heavy: image and video models, between two Macs of similar power. Not measured yet.
- **Rebalance while running.** Today the plan is fixed when the model loads. Every device could keep the whole model on disk and only the layers it serves in memory, so a boundary can move by one or two layers at a time: the receiver reads those layers from its own disk (measured: about 0.2 s per 230 MB block), the plan's index moves, the sender frees them. Signals: free memory and memory pressure, measured time per layer on each device, thermal state. Rule: fill the fastest device up to what is really free right now, spill the rest, and only slow down when no device can take another layer. Stateless models (diffusion) can move between two passes; token-by-token models must hand over the layer's cache or wait for the end of the request. Needs hysteresis so layers do not bounce. Measured on one image model: a saturated Mac ran its share in 44 s, the same share in 1.3 s once memory was free.
- **Place by compute unit, not only by device.** An Apple chip has three places to run a model: the GPU (what MLX uses), the Neural Engine (small fixed-shape models through Core ML, very little power) and the CPU cores (nearly idle during inference: measured under 20 % on the busiest core). A model that fits the Neural Engine should go there, so the GPU and its memory stay free for the large model: speech recognition is the first candidate (its encoder runs there). The plan would then say, for each device, what each unit carries. Not tried yet. Studied on 14 and 15 December: the language model stays on the GPU (generation is limited by memory speed, and the Neural Engine keeps its own copy of the weights); the Neural Engine suits a small separate model. See `docs/research/trois-puces-2026-12.md`.
- **One copy of what everyone needs.** Two sides of the same question. Services: a model every device wants (speech recognition first) should run once in the orchard, on the device that can best afford it, and the others call it; with a fallback when that device sleeps or leaves. Files: the orchard should know which device holds which model file, keep as many copies as it needs to survive a departure (not one per device), move a file to the device that will serve it, and free the copies nobody needs. General-purpose storage (an S3-compatible store) is a different product and stays out of scope here. Done for the image encoder; measured, not built, for speech recognition.
- **A stage contract, several engines behind it.** A stage does three things: load some layers, take a hidden state, return a hidden state. The rest of the ring does not care how it computes. Making that an explicit interface lets other engines host stages next to MLX: Core ML for the Neural Engine (closed source, driven through its public API; needs the model converted ahead of time, with fixed shapes), and a non-MLX engine for nodes that are not Apple devices. The planner would then see each compute unit of each device as a slot, with its own measured speed. Measured so far: a speech recogniser on the Neural Engine does not slow a loaded GPU. On chips before the M5, whose GPU has no neural accelerators, the Neural Engine may be the faster unit: to measure.
- **One model name, a pipeline behind it.** The client asks for `pommier` and does not know what runs. Behind the name: the largest language model the orchard can host at an acceptable speed, spread over the GPUs, and small models on the Neural Engines left free (context summarising, question cleaning, routing or choosing the thinking effort, one speech recogniser for the whole orchard). The planner picks each of them from the devices present. Every stage must show its gain on a fixed set of questions before it joins the pipeline, and must be switchable off: a small model can damage a question or keep one it answers badly.
- **The model's own draft module (MTP).** Qwen4 ships a one-layer multi-token prediction module (2B parameters, retrained upstream on 7 December 2026) that proposes the next tokens for the model to verify in one step; the text is unchanged, only faster. MLX has the verify-and-rewind code and MTP builds of the weights exist, but Pommier leaves the module out. Using it across devices means sending several positions through the ring in one round and rewinding the recurrent caches of every stage on a rejected draft.

- **Context condensed by the ring itself, in its spare slots.** A conversation's context is rewritten shorter by the same model, as one more conversation in the ring: with fewer conversations in flight than stages, a slot is free and the others keep their speed (measured on three devices: 31 tk/s each at one, two and three in flight). Run it when a slot is free and the devices are cool (thermal state 0), pause it when they heat up or when a user's request arrives, so that it takes the idle and cool time rather than the users' speed. The rewritten context has to be read again from the start (it is short). Open: which conversation to condense first, how to check that the summary lost nothing the user needs, and whether this work can replace the small product that keeps a waiting GPU awake.

## Measurements wanted

We only own a MacBook Air M5 (16 GB), a MacBook Air M3 (24 GB) and an iPad Air M4 (12 GB). Numbers from other hardware are the most useful contribution:

- Time per layer on M1, M2, M4 Pro/Max, M5 Pro/Max/Ultra, M6, and on iPad Pro.
- How much memory an app can really use on each iPad before the system stops it.
- Orchards of four devices or more, and mixed cable and Wi-Fi chains.

- Memory of a long context per conversation slot, per thousand tokens and per device, before promising several long conversations at once (short ones cost about 0.05 GB on a pair).
- What a dropped conversation costs when it comes back (sixteen are kept per device; the least recently used goes first).
- **GPU occupation, measured.** It is only computed today from the time each device spends on a token and the total speed: about 30 % with one conversation, 75 to 90 % with three (the M5 is the busiest). Read it with `powermetrics` during a burst, on each Mac, and put it on the architecture diagram.
- **Ten minutes flat out on the current version.** The run of 15 December was spoiled by builds on the same Mac; the figure kept (56 tk/s for three conversations) is from the morning.
- **What the 4-bit weights lose** against the full-precision model, on a public benchmark.
- **Power with a wall meter.** 26 W idle and 27 to 54 W while serving were read on the charger, which refreshes every 30 to 60 seconds.
- **The converted image encoder on the M3**, with the ring unloaded (see Known defects).
- **Reading settings**: chunk size and overlap when a prompt is read while others generate.

## Distribution

- Signed and notarized Mac builds; TestFlight for iPad.
- A command-line node for headless Macs.

## Known defects

- **An agent sometimes reads part of its conversation again** instead of resuming where it stopped: 14 calls out of 61 in the last trial with three coding agents, 7 to 19 s each. Cause not found (all sixteen contexts were taken; the client rewriting a turn is the other suspect).
- **A response cut by `max_tokens` in the middle of a tool call** makes the next request read from the last snapshot of the first prompt, not from where it stopped.
- **A relay opened before its target listens**: the fix (rebuild a relay that failed) is covered by unit tests only, the case did not come up again on the devices.
- **Answers differ when the same prompt is read in different chunks**: rounding, on 4-bit weights. A conversation started from a snapshot gives, word for word, the answer of a full read cut at the same place.
- **A Mac froze (watchdog panic)** when a Core ML measurement ran while it served its stage with its GPU memory limit raised by hand. Do not run a second heavy job on a device that serves with a raised limit.

- **Quitting while a slice is loading crashes the app.** Seen once on a Mac: the app was asked to quit 1.4 s after it started loading its layers, and it crashed in the weight loader (a segmentation fault in MLX's evaluation, while the shutdown was unloading the stage). No data is lost, the next launch is normal, but the system shows a crash report. The shutdown should wait for the load to end, or leave without unloading.
- **A device's identity is not checked.** Two copies of the app run one after the other on the same Mac, with different identities, answer on the same address; the other devices then took the second for the first and dropped it from the orchard. Goes away with authenticated links.
- **The speed estimate is optimistic** on a three-device orchard: 13.2 tk/s announced, 10 to 11 measured.
- **A cabled hop can still go over Wi-Fi.** With two iPads plugged into one Mac, the control link to the second iPad used the cable (0.9 ms) while the pipeline hop from that iPad back to the Mac used Wi-Fi (7.4 ms).
- **The speed estimate ignores memory pressure.** A Mac lending 11 of its 16 GB was announced at 17 tk/s with two iPads and measured at 7.0 to 7.7.
- **The Mac icon sits inside a second rounded square in the Dock.** The Mac app ships the same artwork as the iPad app, a white rounded tile, and macOS draws it on its own grey plate. The Mac needs its own icon, drawn edge to edge the way macOS expects (the iPad one is fine).
