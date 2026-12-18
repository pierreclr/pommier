<p align="center"><img src="Design/pommier-icon-256.png" width="128" alt="Pommier icon: an apple tree drawn as circuit traces growing out of a chip"></p>

# Pommier

*[Lire en français](README.fr.md)*

**Project page: <https://pierreclr.github.io/pommier/>**: the approach, the measurements, and a 3D apple tree written by coding agents plugged into Pommier.

**Pool the memory of your Apple devices to run a language model that none of them could load alone.**

A 35-billion-parameter model needs about 20 GB of memory. A 16 GB MacBook Air cannot load it. Neither can a 12 GB iPad. Together they can: Pommier cuts the model into slices of layers, gives each device one slice, and passes the computation from device to device for every token.

Pommier (French for *apple tree*) is a proof of concept in support of local, frugal AI: use the hardware you already own, keep your data at home, download nothing you do not need.

> **Status: proof of concept.** The engine and the numbers below are real and measured. The app works end to end on three devices: discovery, knock at the door, download, serving. Links are not encrypted yet. Do not expose it outside a network you trust.

<p align="center"><img src="docs/assets/trio-architecture.svg" width="860" alt="Diagram: a MacBook Air M5 in the middle holds layers 1 to 18, the local API and the n-gram table; it is cabled to a MacBook Air M3 holding layers 19 to 31 and the image encoder, and to an iPad Air M4 holding layers 32 to 40 and the output head. A timeline shows one device busy at a time with one conversation, all three busy with three."></p>

*Three entry-level devices on cables, 15 December 2026: what each one holds, and why three conversations cost almost nothing more than one.*

## Why

Personal devices carry remarkable chips that sit idle most of the day. A recent iPad has a laptop-class processor and 12 GB of memory, and for many people it is used a few hours a week. Data centres run their chips close to full load around the clock; the machines in our bags and on our desks do almost nothing most of the time. That is compute already built, already paid for, and wasted.

Meanwhile, modest open-weight models have become good enough for modest work: sorting documents, drafting replies, secretarial tasks. Those tasks are routinely sent to frontier models running on enormous clusters, which they do not need.

Pommier is a small argument for another path: pool what you already own, run a model sized for the task, keep the data at home. Hardware improves fast, and the models that fit on a few personal devices will keep getting better. Sharing memory between devices is one way to make that frugal.

The hardware here is entry-level on purpose: the smallest MacBook Air M5 on sale, a MacBook Air M3 with more memory, an iPad Air. No Pro, no Max, no fan. A large language model is the demonstrator because it is the hard case, too big for any of these devices alone. The idea is wider: smaller models (speech, images, search) are loaded today by each app on each device, and could be loaded once, on whichever chip is free, and shared by the devices around.

### The idea beyond this prototype

Pommier is a proof of concept, and also a small technical manifesto. Frontier models are worth using for hard problems. Most everyday work does not need them, and more and more of it will run locally. If local AI is where much of this is heading, it should be thought of as *distributed* local AI from the start.

An organisation that already owns a fleet of recent machines owns an inference cluster it is not using. What matters is the chips and the links between them: recent Apple silicon with fast memory, on a good wired network. Such a fleet could serve a decent model for everyday tasks with no data centre involved, no resources burnt on the other side of the world, and some return on hardware that mostly sits idle.

A single machine can host a model like this one only by being dedicated to it, or by being brought to its knees. Spread over several machines, each one gives a share and stays usable. None of the three devices this was built on can decently hold the model alone. Together they can.

**What this prototype shows, and what it does not.** It shows that a modest model can be spread over a few machines without crippling them for daily use: each lends part of its memory and stays usable. That is the main point. Qwen 4 is only an example; the same approach is aimed, in time, at much larger models, the kind that need several hundred gigabytes of memory and that no desktop machine holds alone. A mixed fleet of a few well-equipped machines could host one. None of that is measured here. One caveat is already known: every machine added is one more network hop per token, so few machines are better, unless the network is very fast.

It is also a bet on where hardware is going. Personal chips get faster every year and are increasingly built for neural networks. Open source and open weights are what make an AI that is replicable, frugal and close to the people who use it possible at all; this project is a small contribution to that.

That is why v0.1 is deliberately narrow: one model, three kinds of link, known limits. It demonstrates an approach. The [roadmap](ROADMAP.md) lists where it could go.

## What it does

- **Runs one model across several devices.** Macs and iPads with an M-series chip each host a contiguous range of the model's layers.
- **Each device downloads only its own slice**, straight from Hugging Face. An iPad hosting 17 of 40 layers fetches 8.7 GB, not 31 GB.
- **Decides who hosts what.** Placement follows each device's lent memory and its chip's memory bandwidth: faster chips get more layers.
- **Serves a local OpenAI-compatible API**, so any tool that speaks that format can use your orchard.
- **Serves several conversations at once**: one in flight per device. With three devices, three people wait as long as one; a fourth request queues instead of slowing the others.
- **Keeps the context between two requests.** A conversation resumes where it stopped, and two conversations that start with the same text (an agent's tools, for instance) read it only once. The API reports the tokens it did not read again in `usage.prompt_tokens_details.cached_tokens`; `DELETE /v1/contexts` clears the kept contexts.
- **Reads images**, with an image encoder that can be hosted by another device than the one receiving the request.
- **Nothing else.** Pommier hosts inference. It is not a chat app, an agent framework or a harness.

<p align="center">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/app-trio-dark.png">
<img src="docs/assets/app-trio-light.png" width="760" alt="The Pommier app on a Mac: the local API address, three devices with their layers and lent memory, and the model being served.">
</picture>
</p>

*The app on three devices, in an earlier capture (M3 on Wi-Fi, one conversation, 10.6 tokens per second on the last answer).*

## What to expect

### Three devices on cables (15 December 2026)

MacBook Air M5 16 GB (18 layers, API), MacBook Air M3 24 GB (13 layers, image encoder), iPad Air M4 12 GB (9 layers, output head). Thunderbolt between the two Macs, USB-C to the iPad, 0.7 to 1.3 ms per hop.

| Requests sent together | Speed in all | Each request takes (300 tokens) |
|---|---|---|
| 1 | 32 tk/s | 9.3 s |
| 3 | 93 tk/s | 9.6 s |
| 4 | the fourth waits its turn | |

- **At the rhythm of real use** (bursts of 14 s, 28 s of rest), three conversations hold 95 tk/s in all. **Flat out for ten minutes**, they fall to 56: the limit is heat in three fanless devices.
- **What is left for the owner** during a burst: 87 % of the CPU and 23 % of the memory on the M5, 91 % and 60 % on the M3.
- **Power** for the whole set, read on the charger: 26 W idle, 27 to 54 W while serving.
- **Two images** (2,200 tokens) are encoded in 5 to 6 s on the M3 and come back to the M5 in a few hundredths of a second.

This three-way split and the relay between the M3 and the iPad were set by hand, with development commands; the app does not choose them on its own yet.

### Drafts from the model's own head (17 December 2026, experimental)

Qwen4 comes with a small multi-token-prediction (MTP) head that guesses the next tokens. Pommier runs it on the last device and sends its guesses as extra rows of the next pass: every guess the model agrees with saves a full trip around the ring, and a wrong guess is thrown away. The head is **mtp2**, retrained by Damien Schaerer for his engine [qengine](https://github.com/NoxalisLab/qengine) ([weights](https://huggingface.co/noxalis/qengine-mtp2), Apache 2.0), converted to MLX. Up to three drafts per pass, and, as in qengine, the head stops guessing when it is not confident enough.

Same trio, split 15/13/12, text only, one conversation, greedy:

| | Without drafts | With drafts | |
|---|---|---|---|
| Code, 12 tasks in 12 languages | 33.7 tk/s | **48.9 tk/s** | +45 % |
| Rewriting an existing file | 34.5 tk/s | **56 tk/s** | +62 % |
| Prose (English, French) | 34.5 tk/s | 34 to 35 tk/s | no loss |

With coding agents ([opencode](https://opencode.ai), a small Python project to fix and extend, drafts with up to three conversations, shared passes above): one agent writes at 42.9 tk/s instead of 27.6; three agents finish in 196 s instead of 252 s. Every agent passed its tests in every run. Each extra row of a pass costs about 30 % on these chips (each token reads its own experts), so drafts pay when they are right and the gate keeps them off when they are not. The method, every table and the limits: [`docs/research/mtp-drafts-2026-12-17.md`](docs/research/mtp-drafts-2026-12-17.md).

### The real trial: coding agents

Three [opencode](https://opencode.ai) agents plugged into the API wrote a Three.js apple tree together, in six passes. That is what exposed the defects the benchmarks did not show (lost tool calls, a context read again at every turn, the same prompt start read three times). The story, the numbers of each pass and the tree: [project page](https://pierreclr.github.io/pommier/); the agents' code: [`docs/demo/apple-tree/`](docs/demo/apple-tree/src); the measurements in detail: [`docs/research/concurrent-serving-2026-12-15.md`](docs/research/concurrent-serving-2026-12-15.md) (in French).

To do the same on your own orchard: [`examples/opencode/`](examples/opencode/) holds the configuration file that declares Pommier as an opencode provider, the script that launches three agents, and the project they worked on. Read its warning first: the agents edit files and run commands without asking.

### Earlier measurements (8 to 10 December, one conversation)

These measurements predate serving several conversations at once: a single request ran, with no parallelism, and several links went over Wi-Fi. They are kept for the record; the numbers to remember are those of 15 December above, on cables.

Measured on real devices with Qwen 4 35B-A3B, 4-bit, 40 layers. Generation speed after warm-up; prompt reading is far faster (about 167 tk/s on the Mac and iPad pair).

| Orchard | Link | Speed | Time per token |
|---|---|---|---|
| MacBook Air M5 16 GB (23 layers) + iPad Air M4 12 GB (17 layers) | USB-C cable | 19 to 30 tk/s | Mac 22 to 25 ms, iPad 22 to 26 ms, network 1.1 ms |
| Same Mac and iPad | Direct wireless link, no cable (the link AirDrop uses) | 13.5 to 15.2 tk/s | Mac 21 to 24 ms, iPad 22 to 23 ms, network 23 to 27 ms |
| MacBook Air M5 16 GB (23 layers) + MacBook Air M3 24 GB (17 layers) | Wi-Fi | 14.5 to 14.8 tk/s | M5 24 to 26 ms, M3 26 to 27 ms, network 17 ms |
| MacBook Air M5 16 GB (12 layers) + iPad Air M4 12 GB (11 layers) + MacBook Air M3 24 GB (17 layers) | USB-C cable, then Wi-Fi | 13.3 to 13.6 tk/s | M5 15 ms, iPad 14 ms, M3 26 ms, cable 1.1 ms, Wi-Fi 18 to 19 ms |

The rows above were measured with the engine alone. Through the app, from discovery to the local API, on the same three devices lending only part of their memory (7 GB, 8.8 GB and 8 GB):

| Orchard (app, end to end) | Link | Speed | Time per token |
|---|---|---|---|
| MacBook Air M5 (20 layers) + MacBook Air M3 (20 layers) | Wi-Fi | 13.8 tk/s | not broken down |
| MacBook Air M5 (13 layers) + iPad Air M4 (17 layers) + MacBook Air M3 (10 layers) | USB-C cable, then Wi-Fi | 10.7 to 11.6 tk/s | M5 26 ms, iPad 24 ms, M3 22 ms, network 10 ms median, 74 ms at the 95th percentile |
| Same three, with the image encoder (9 + 17 + 14 layers) (earlier measurement, one conversation) | USB-C cable, then Wi-Fi | 8.1 to 8.5 tk/s | M5 25 ms, iPad 22 ms, M3 34 ms, network 19 ms median, 131 ms at the 95th percentile |

In that last orchard a 1280 × 800 screenshot (1,036 prompt tokens) was read in 7.3 s and its text returned correctly.

Three things learnt on the way, all in the code now: a device given more than it lends collapses (the iPad took 127 ms per token with 18 layers and 24 ms with 17, so the placement counts the runtime memory of a slice, not only its weights); the direct wireless link must not be mixed with the access point (the same trio ran at 2.1 to 2.6 tk/s when one hop used it, with the Wi-Fi round trip at 112 ms on average during generation); and browsing or advertising on peer-to-peer Wi-Fi disturbs the radio (28 ms average round trip to the access point with spikes at 357 ms, against 3.4 ms once the app stops both while it serves).

Every figure, device by device, with the method to add your own: [`docs/measurements/`](docs/measurements/README.md).

**Fast links are only partly measured.** A Thunderbolt cable between two Macs gives 0.7 ms per hop, a plain USB-C cable to an iPad about 1 ms. Ethernet through a switch has not been tried.

**The network is the part to improve.** Pommier works out of the box without a cable: devices find each other and talk directly, with no access point needed. That wireless hop currently costs 17 to 27 ms per token, against about 1 ms over a cable, so a wireless pair runs at roughly two thirds of the cabled speed. For the best performance today, connect the devices directly (USB-C or Thunderbolt) or put them on a fast wired network. A faster wireless transport is the first item on the roadmap; v0.1 does not attempt it.

Memory used: 11.6 GB on the device hosting the first 23 layers (plus an 11.5 GB lookup table that stays on disk), 8.8 GB on the device hosting the last 17. With three devices the load spreads out: 6.3 GB on the M5 (12 layers), 6.0 GB on the iPad (11 layers), 8.8 GB on the M3. Three devices are slower than two here, because the third adds a Wi-Fi hop and the slowest chip; the gain is memory left free on each machine.

**Be clear-eyed about speed.** A single machine with enough memory and a faster chip will beat an orchard of small ones: independent benchmarks put one M5 Max above 100 tk/s on a model this size. Pommier does not make modest hardware fast. It lets modest hardware run a model it otherwise could not run at all.

Two things set the speed:

1. **Memory bandwidth of each chip.** Time per layer follows it closely: 0.96 ms per layer at 153 GB/s (M5), 1.30 ms at 120 GB/s (M4), 1.55 ms at 100 GB/s (M3). Devices compute one after another, so times add up; a slow device only costs for the layers it hosts.
2. **The link between devices.** Only 16 KB cross the link per token, so bandwidth is irrelevant and latency is everything. A plain USB-C charging cable gives about 1 ms per token; Wi-Fi gave 17 ms on a good network.

## How it works

<p align="center"><img src="docs/assets/how-it-works.svg" width="820" alt="Three devices in a ring: each runs its own layers and passes a 16 KB state to the next; the last sends the next token back to the first."></p>

- The first device turns token ids into a hidden state and runs its layers.
- Each following device receives the state, runs its layers, and passes it on.
- The last device picks the next token and sends it back to the first.
- Every device keeps its own part of the conversation cache, so only the new token's state travels.

The computation uses [MLX](https://github.com/ml-explore/mlx), Apple's array framework for Apple silicon.

## Inside each chip

<p align="center"><img src="docs/assets/chip-units.svg" width="820" alt="Diagram: one Apple chip holds a CPU, a GPU and a Neural Engine over one shared memory. Pommier runs the API and the n-gram table lookups on the CPU, the model's layers on the GPU, and leaves the Neural Engine free for a small separate model such as speech to text."></p>

An Apple chip is not one processor. It holds a CPU, a GPU and a Neural Engine, and all three work on the same memory. I measured what each one is good for before deciding who does what.

**The language model stays on the GPU.** Generating a token is limited by how fast the chip reads its memory, not by how fast it computes. The three units share that memory, so putting a second unit on the same model adds no tokens per second. I tried anyway: blocks of the model converted for the Neural Engine run fast alone (about five times the iPad's GPU on small blocks) and lose inside the chain. The Neural Engine wants fixed shapes, keeps its own copy of the weights, and every hand-over between two units costs a fixed delay. That path is closed, with the numbers in the research notes.

**The Neural Engine is free, so it can take another model.** While the GPU serves the language model, the Neural Engine does nothing. A small separate model fits there, and speech to text is the obvious one. Whisper transcribes 7 seconds of audio in 0.67 s on the M5's Neural Engine, and in 0.80 to 0.87 s when the GPU is fully loaded; the GPU keeps its speed. The same Whisper on the GPU takes 4.4 to 6.5 s under load and costs the GPU up to 45 %. On the ring, Whisper's encoder running at the rhythm of dictation on the iPad's Neural Engine cost 5 to 10 % of the speed of three conversations. This is measured, not yet built into the app.

**The image encoder lives on one device only.** The model reads images through a separate encoder of 0.9 GB. It is only needed when an image arrives, so there is no reason to load it on every device, nor on the one that receives the request. It first sat on the 16 GB Mac, which was left with 8 % of its memory free. It now sits on the 24 GB Mac: the image travels over the cable, is encoded there (5 to 6 s for two images) while that Mac's layers keep their pace, and the result comes back in a few hundredths of a second. The 16 GB Mac is back to 24 % free. On the Neural Engine the same encoder was slower (3.4 s against 1.5 s) and less accurate (9.7 % error against 0.7 %), so it stays on a GPU.

That is the rule Pommier follows: a model is loaded once in the orchard, on the chip that has room for it, and the other devices reach it over the cable.

## Requirements

- **To lend compute:** a Mac or iPad with an M-series chip (M1 or later).
- **To use an orchard without contributing:** any device that can call the API.
- macOS 14 or later, iPadOS 17 or later. GPU neural accelerators (M5 and later) need macOS 26.2 or later to be used by MLX.
- On iPad, the app must stay on screen: iPadOS stops GPU work in the background. Pommier keeps the screen awake while a model runs.

## Supported models

| Model | Quantization | Memory needed | Status |
|---|---|---|---|
| Qwen 4 35B-A3B | 4-bit | about 20 GB, plus 11.5 GB on disk | Measured on two and three devices |

**One model, on purpose.** v0.1 supports this single checkpoint so that there is one thing to keep working. If the approach holds for it, it can hold for others. Image input works: the device at the head of the chain encodes the image (0.9 GB more memory there, about 1 GB more while encoding) and the rest of the chain is unchanged. A 640×480 image costs 300 prompt tokens, a full-HD screenshot about 1,200. On a 16 GB Mac hosting 23 layers this is at the limit: a 300-token image passed, a 1,000-token one ran out of memory; give that device fewer layers when using images. Since 15 December the encoder can also be hosted by another device of the orchard.

Slicing is specific to a model architecture, so models are added one family at a time. Mixture-of-experts models with on-disk lookup tables suit this approach best: little memory is touched per token.

## Repository layout

| Folder | What it is | State |
|---|---|---|
| `Core/` | Shared types: devices, models, placement, controller protocol | Done, tested |
| `Engine/` | Runs one slice of layers with MLX | Works, used for the measurements above |
| `ModelStore/` | Downloads one slice with HTTP range requests; lists and deletes slices | Done, tested |
| `Mesh/` | Pipeline between devices: wire protocol, transport, cable detection | Works, tested |
| `Orchard/` | Control plane: discovery, knock at the door, placement, plan | Works, tested |
| `Runtime/` | Ties the engine to the pipeline on a device | Works |
| `API/` | Local OpenAI-compatible server | Works, tested |
| `UI/` | SwiftUI interface for Mac and iPad | Works |
| `App/` | The Mac app, the iPad app and a command-line tool | Works |
| `Design/` | Icon and visual language | Icon done |
| `scripts/` | Builds the Mac disk image; chat page to try an orchard (`scripts/chat/`) | |
| `examples/` | [`examples/opencode/`](examples/opencode/): coding agents on an orchard, with the configuration and a worked project | |
| `docs/` | The [project page](https://pierreclr.github.io/pommier/) (`docs/index.html`, `docs/fr/`), the tree the agents wrote (`docs/demo/`), reference documentation, diagrams, and dated studies in `docs/research/`. Start at [`docs/README.md`](docs/README.md) | |

Experiments with other models (a stage for a voice model, blocks of an image model, a test page) live on the [`prototypes`](https://github.com/pierreclr/pommier/tree/prototypes) branch, outside `main`.

## Known limits

- **No encryption yet.** A device joins only after someone accepts its knock at the door, but devices then talk in plaintext on the local network and a device's identity is claimed, not proven. Encrypted, authenticated links built on Apple's system frameworks are on the roadmap. Until then, use it only on a network you trust.
- **Wireless links are slow and uneven.** Each wireless hop adds 17 to 27 ms per token, mostly from latency spikes. The cleanest setup is wired: every device on Ethernet through a switch, or Thunderbolt between Macs. A few desktop Macs on an office switch should make the network cost negligible (about 1 ms per hop measured over USB-C; Ethernet and Thunderbolt are not measured yet). Gigabit is enough for generation; faster links only help when reading very long prompts, where about 16 KB per prompt token crosses every hop.
- **One conversation in flight per device.** Extra requests wait their turn. The next token is drawn at random among the likely ones (temperature 0.7, top-p 0.8, top-k 20 unless the request sets `temperature`, `top_p`, `top_k`, `presence_penalty` or `seed`), so the same question does not always get the same answer; `temperature: 0` or a `seed` makes it repeatable.
- **Sustained speed is set by heat.** Ten minutes flat out cost a third of the throughput with three conversations.
- **The three-device split with a relay is set with development commands**, not by the app yet.
- **An agent sometimes reads part of its conversation again** instead of resuming where it stopped: about one call in four in the last trial, 7 to 19 s lost each time. Cause not found.
- Speech to text on the Neural Engine is measured on the side, not built into the app.
- **Drafts and shared passes are experimental** and off by default (`POMMIER_MTP_DIR` on the last device, `POMMIER_BATCH_ROWS=1` on every device). With the draft head on board, the iPad peaks at 8.7 GB with six agents, above what it can lend safely.
- **The quality of the 4-bit weights** against the full-precision model was not measured here.
- **The model's reasoning mode is off unless asked for** (`reasoning_effort`: `low`, `high` or `xhigh`). It makes answers better on hard questions and much slower: the model can think for thousands of tokens.
- **The first request after loading pays a warm-up** of several seconds on the first device.
- **A device short on memory stalls.** With 23 layers on a 16 GB Mac, free memory drops to about 10% and a request after a pause can wait several seconds.
- **Qwen 4 support depends on an unmerged pull request** of `mlx-swift-lm`, plus a small patch in `Engine/patches/`.
- **iPad builds cannot be downloaded directly**: Apple requires TestFlight or the App Store.

## Building

The engine needs Xcode (Metal shaders are compiled by `xcodebuild`, not by plain SwiftPM).

```sh
cd Engine && ./fetch-deps.sh     # fetches mlx-swift-lm at the pinned revision and applies the patch
cd ../Core && swift test
cd ../ModelStore && swift test
```

The Mac app (needs [XcodeGen](https://github.com/yonaskolb/XcodeGen)):

```sh
cd App && xcodegen generate
cd .. && scripts/make-dmg.sh     # produces build/Pommier-0.1.dmg, ad hoc signed
```

The iPad app builds from `App/Pommier.xcodeproj` (target `PommierNode`) with your own signing team.

**Trying it.** Open the app on two devices on the same network, or joined by a USB-C cable. On one, click "Knock" next to the other; accept on the other. Then "Install" and "Start": each device downloads its part of the model from Hugging Face, and the app shows the address of the local API. No compiled build is distributed yet; the App Store release is being prepared (`docs/release/app-store.md`).

**Chat with the orchard.** Once the orchard is serving, a small chat page lets you try it and shows, under each answer, the time to the first token and the speed:

```sh
python3 scripts/chat/server.py   # opens http://127.0.0.1:11480/
```

It renders Markdown, takes pasted or dropped images, and has a menu for the thinking level and a **Sampling** panel (temperature, top-p, top-k, presence penalty, seed) to try settings without writing a request.

## Contributing

This started as a one-day build. If you can make it better, please do: more model families, faster links, better placement, measurements on chips we do not own. Open an issue with your device, chip, memory and the numbers you measured.

Much of this code was written with a coding agent, and contributions made the same way are welcome: each package is small, has its own tests, and can be worked on in isolation. Say in the pull request what you verified on real devices and what you did not.

## License

Apache License 2.0. See [LICENSE](LICENSE).

The draft head Pommier uses, mtp2, is the work of Damien Schaerer for [qengine](https://github.com/NoxalisLab/qengine) (Apache 2.0); its weights are not in this repository, and `scripts/mtp/convert-mtp2.py` converts them. The confidence gate on drafts is also his idea.
