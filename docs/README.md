# Documentation

What lives where, so that a new note has an obvious home.

| Path | What goes there |
|---|---|
| [`../README.md`](../README.md) | What Pommier is, what to expect, how to build. The only page a newcomer must read. Written in English; French in [`../README.fr.md`](../README.fr.md). |
| [`../ROADMAP.md`](../ROADMAP.md) | Everything v0.1 does not do. An idea goes there, not into the code. |
| [`docs/index.html`](index.html), [`docs/fr/`](fr/) | The project page, served at <https://pierreclr.github.io/pommier/> (English) and `/fr/` (French). It and the README tell the same story with the same numbers and diagrams: update them together. |
| [`docs/demo/`](demo/) | What the page shows running: the apple tree written by coding agents, with their code, specifications and test. |
| `docs/` (this folder) | Reference documentation: how the project works **today**. Updated when the code changes. |
| [`docs/measurements/`](measurements/) | Measured speeds per device and per orchard, with the method. Rows are added, never edited; contributions welcome. |
| [`docs/research/`](research/) | Studies: a question, what was found, a verdict. Dated, **not** updated afterwards. |
| [`docs/assets/`](assets/) | Diagrams used by the documentation. |
| `Design/` | The icon and the visual language of the app. |
| `UI/Screenshots/` | Screenshots rendered from the interface's preview states. |

## Reference

- [How it works](../README.md#how-it-works), with the [diagram](assets/how-it-works.svg).
- What each device holds: [diagram](assets/trio-architecture.svg) ([French](assets/trio-architecture.fr.svg)). The three compute units of a chip: [diagram](assets/chip-units.svg) ([French](assets/chip-units.fr.svg)). A diagram's French version is generated from the English one: change both.
- Pipeline protocol (hidden states and tokens between devices): described at the top of [`WireProtocol.swift`](../Mesh/Sources/PommierMesh/WireProtocol.swift).
- Control protocol (discovery, knock, plan): described at the top of [`ControlProtocol.swift`](../Orchard/Sources/PommierOrchard/ControlProtocol.swift).

## Studies

| Study | Question |
|---|---|
| [Nodes that are not Apple devices](research/non-apple-nodes-2026-12.md) | Could a Linux or Windows machine with a CUDA card, or a llama.cpp node, join an orchard? |
| [Wireless links](research/wireless-links.md) | Why is the wireless hop slow, and what can an app do about it? |
| [Apple chips](research/apple-chips-2026-12.md) (in French) | Memory bandwidth and memory sizes of M1 to M6, the basis of the placement rule. |
| [Model survey](research/model-survey-2026-12.md) | Which open-weight models suit layer-wise sharing? |
| [Model sweep](research/model-sweep-2026-12.md) | Candidates measured or ruled out. |
| [What really limits speed](research/hardware-yardstick-2026-12.md) | Memory pressure, heat, cables and compute units on three devices, measured with a voice, an image and a speech model. |
| [Where a ring loses its speed](research/ring-speed-2026-12.md) | Why a pair ran at 8 tokens/s instead of 28: unwired weights, a GPU that idles between tokens, weights taken back during a pause, a chat read again at each turn; and the model's draft head. |
| [Open leads, December 2026](research/open-leads-2026-12.md) | What was left open when work paused: a smaller quantization, the draft head in the app, three devices, the origin under memory pressure. |
| [Three chips](research/trois-puces-2026-12.md) (in French) | What are the CPU, the GPU and the Neural Engine of one chip each good for, next to a large model? |
| [Neural Engine strategies](research/ne-strategies-2026-12-15.md) | Ideas to use the Neural Engine, ranked, with what was rejected and why. |
| [Serving several conversations](research/concurrent-serving-2026-12-15.md) (in French) | Three devices, three conversations at once, shared prompt starts, the image encoder on another device, and the trial with coding agents. |
| [DFlash2 drafts](research/dflash2-2026-12-18.md) | Can a separate block drafter replace the MTP head on three devices? Not yet: it wins on edits only. |
| [Beyond text](research/beyond-text-2026-12.md) | Does the approach extend to speech, vision, image generation? |

## Writing a study

Name it `topic-YYYY-MM.md`. Start with the question and a short answer, then the evidence. Tag every claim with where it comes from:

- **[C]** read in this repository's code, or measured with it (say on which devices);
- **[D]** documented by the vendor or the project concerned, with the URL;
- **[T]** reported by a third party, with the URL;
- **[K]** known to the author from memory, not checked again for this study;
- **[I]** the author's inference: a hypothesis to test.

End with what would have to be built or measured to settle the open points. A study records what was known on its date; when things change, write a new one and link back.

## Diagrams

Black on white, no colour, the same line weight and rounded shapes as the icon. Plain SVG written by hand, text in a system sans-serif, a white background so it reads in dark mode.
