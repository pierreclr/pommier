# Roadmap

Pommier v0.1 is a proof of concept: it serves one model across a few Apple devices on a port, and stops there. Everything below is open for anyone to pick up. Items are grouped by theme, not ordered by priority.

## Memory and device sharing

- **Lending profiles.** v0.1 has one setting per device: how much memory it lends. Add presets that match how a device is used: dedicated (lend almost everything), shared (stay comfortable for daily use), occasional (lend a little).
- **Hand layers over under load.** When a machine's owner needs memory, it passes some of its layers to the rest of the orchard instead of dropping out, and takes them back when idle.
- **Fleet mode.** Many machines on an office network: admission by policy rather than device by device, several orchards serving several models, usage and energy figures per machine.
- **Adaptive lending.** Watch memory pressure and give memory back to the device's owner when they need it, then re-plan the placement; take it again when the device is idle.
- **Unload after inactivity.** Release the weights after a configurable idle time and reload on the next request, so an orchard does not hold memory all day.
- **Schedules.** Lend more at night or while charging; lend nothing on battery.
- **Read long prompts in chunks** so a device close to its limit does not run out of working memory on a large context.

## Trust and network

- **Keep the GPU at speed between tokens.** In the three-device orchard the M5 took 2.1 ms per layer against 1.0 ms in a cabled pair running at 19.5 tk/s. The likely cause, not verified yet: the GPU slows down while a device waits for the token to come back. If so, every millisecond saved on the network is also saved on compute, and a light keep-warm load during the wait may pay for itself.
- **Return the token through the chain when the origin's Wi-Fi is the noisy one.** The last stage answers the origin directly; when the origin is cabled to its neighbour and its own Wi-Fi has latency spikes, going back through the cable may be faster.
- **Quiet the system's own peer-to-peer Wi-Fi.** With Pommier closed, one of the test Macs still showed 70 to 110 ms spikes to the access point (AirDrop, Handoff and similar services use the same radio). Document what the owner can turn off, and measure the gain.
- **A faster wireless transport.** This is the main lever on speed: the direct wireless hop costs 17 to 27 ms per token while a ping on the same link takes 7 ms, so most of the cost is latency spikes. Explore Wi-Fi Aware, datagram transports, traffic classes, keeping the radio on one channel, and per-pair path selection by measured tail latency.
- **Send less per token.** The state crossing each hop is 16 KB per token, uncompressed. Compressing it would cut both the per-token cost and the transfer of long prompts, and make slower links usable.
- **Relay through a cabled neighbour.** An iPad has one port, so two iPads plugged into the same Mac are not cabled to each other, and a hop between them falls back to Wi-Fi. Let a Mac pass the state on between two devices it is cabled to, and let the placement order the devices by the real cost of each hop. With that, a star of cables around one or two Macs is enough: nobody needs a full mesh.
- **Suggest the cabling.** The app knows each device's ports and the measured cost of each link. Have it say which cables to plug where to get the fastest orchard from the devices present ("plug the second iPad into the other Mac"), and what a cable is limiting (a charging cable negotiates 480 Mb/s where the devices could do 10 Gb/s).
- **Authenticated, encrypted links** built on the system's frameworks (system TLS, Keychain, Secure Enclave keys). v0.1 asks for manual approval of each device but sends data in plaintext and does not prove a device's identity.
- **Automatic pairing of one person's devices** through iCloud Keychain, keeping "knock at the door" for other people's devices.
- **Benchmark the links**: home Wi-Fi, direct peer-to-peer Wi-Fi, USB-C, Thunderbolt. Find out whether keeping the radio awake brings Wi-Fi from about 18 ms per round trip to the 5 ms it achieves at best.
- **Spare devices and redundancy.** Show a device that is in the orchard but not needed ("left out: adding it would slow generation from 20 to 14 tk/s and free 4 GB on the Mac"), and let it keep a slice ready so it can take over when another device leaves.
- **Re-plan live** when a device leaves or joins, without restarting the conversation.
- **Background GPU on iPad** with the continued-processing entitlement, so the app need not stay on screen.

## Models

- **More model families.** Slicing is written per architecture; only Qwen 4 mixture-of-experts is supported today. Dense models, other mixture-of-experts families, coding and agent-oriented models.
- **Pick a model for your orchard.** Rank the compatible models by what this set of devices can do with them: estimated tokens per second for the memory each device lends. Filters: "at least N tokens per second", "at most X % of every device", "fits the sliders as they are".
- **Beyond language models**: speech, vision, embeddings, image generation, wherever a layer-wise split makes sense.
- **Tool calls, concurrent requests and batching.** Sampling settings and the reasoning mode are in.
- **Upstream the slicing hooks** to `mlx-swift-lm` so the patch in `Engine/patches/` is no longer needed.

## Speed

- **Compute ahead**: let a device start the next token's work while the others finish the current one.
- **Compiled decoding path** and less copying between MLX and the network.
- **Placement by measurement**: time each device per layer at first run rather than estimating from the chip's memory bandwidth.

## Under study

Ideas worth a look, with no decision taken and no work started.

- **Orchards that are not all Apple.** Pommier is written in Swift on MLX, so every device has to be a Mac or an iPad with an M-series chip. A mixed orchard (a PC with an NVIDIA or AMD card next to a Mac) would need a second engine behind the same ring protocol: the protocol only carries the hidden state between layers, so in principle a slice could be computed by anything that loads the same weights and produces the same numbers. Open questions: which engine (a C++ one that builds for CUDA, HIP and Metal is the obvious candidate), whether two engines agree closely enough on a quantized model for the output to stay coherent, and whether the name still fits.
- **Keep the experts a conversation uses, leave the rest on disk.** A mixture-of-experts model calls a few experts per token, and the same ones come back. Single-machine engines such as [Strata](https://github.com/Niko1221/Strata) (MIT) fit a model larger than memory by caching the most-used experts and reading the others from the SSD as needed. The two approaches add up: each device in an orchard could hold more layers than its lent memory allows. Read from its documentation and installer only, not run: on a Mac it offers Qwen3.8-Flash-Next packs of 37.6 GB and more, measured down to 32 GB of memory, so there is no like-for-like figure against an orchard yet.
- **Draft, then check.** Qwen 4 ships a small draft layer (MTP) that guesses the next few tokens; one pass of the full model checks them all and keeps the ones it agrees with, for the same output in fewer passes. In an orchard a pass is a full trip round the ring, so each accepted draft saves a whole round of hops: the gain should be larger here than on one machine.

## Measurements wanted

We only own a MacBook Air M5 (16 GB), a MacBook Air M3 (24 GB) and an iPad Air M4 (12 GB). Numbers from other hardware are the most useful contribution:

- Time per layer on M1, M2, M4 Pro/Max, M5 Pro/Max/Ultra, M6, and on iPad Pro.
- How much memory an app can really use on each iPad before the system stops it.
- Orchards of four devices or more, and mixed cable and Wi-Fi chains.

## Distribution

- Signed and notarized Mac builds; TestFlight for iPad.
- A command-line node for headless Macs.

## Known defects

- **Quitting while a slice is loading crashes the app.** Seen once on a Mac: the app was asked to quit 1.4 s after it started loading its layers, and it crashed in the weight loader (a segmentation fault in MLX's evaluation, while the shutdown was unloading the stage). No data is lost, the next launch is normal, but the system shows a crash report. The shutdown should wait for the load to end, or leave without unloading.
- **A device's identity is not checked.** Two copies of the app run one after the other on the same Mac, with different identities, answer on the same address; the other devices then took the second for the first and dropped it from the orchard. Goes away with authenticated links.
- **The speed estimate is optimistic** on a three-device orchard: 13.2 tk/s announced, 10 to 11 measured.
- **A cabled hop can still go over Wi-Fi.** With two iPads plugged into one Mac, the control link to the second iPad used the cable (0.9 ms) while the pipeline hop from that iPad back to the Mac used Wi-Fi (7.4 ms).
- **The speed estimate ignores memory pressure.** A Mac lending 11 of its 16 GB was announced at 17 tk/s with two iPads and measured at 7.0 to 7.7.
- **The Mac icon sits inside a second rounded square in the Dock.** The Mac app ships the same artwork as the iPad app, a white rounded tile, and macOS draws it on its own grey plate. The Mac needs its own icon, drawn edge to edge the way macOS expects (the iPad one is fine).
