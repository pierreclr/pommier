# Devices

One row per device. See [how to measure](README.md#how-to-measure) and [what makes a row trustworthy](README.md#what-makes-a-row-trustworthy).

Time per layer is for Qwen 4 35B-A3B, 4-bit, during generation.

| Device | Chip | Memory | System | Time per layer | Disk read | Pommier | Date | By |
|---|---|---|---|---|---|---|---|---|
| MacBook Air | M5 | 16 GB | macOS 26.3.1 | 0.96 ms | 4.8 to 4.9 GB/s | 0.1 (`909dfe4`) | 2026-12 | @pierreclr |
| iPad Air 11-inch | M4 | 12 GB | iPadOS 26.6.1 | 1.30 ms | 1.19 GB/s (one run) | 0.1 (`909dfe4`) | 2026-12 | @pierreclr |
| MacBook Air | M3 | 24 GB | macOS 26.6 | 1.55 ms | 2.25 GB/s (one run) | 0.1 (`909dfe4`) | 2026-12 | @pierreclr |
| iPad Air 11-inch | M2 | 8 GB | iPadOS 27.0.1 | not measured alone (see notes) | not measured | 0.1 (`2b3db06`) | 2026-12 | @pierreclr |

Notes:

- Time per layer was measured earlier in December 2026 with the engine alone, before the app existed; it follows the memory bandwidth Apple gives for each chip (153, 120 and 100 GB/s).
- The iPad Air M2 lends 5.9 GB at most. Hosting the last 6 layers and the output head, it appeared to take about 60 ms per token (what remains of the token time once the other devices and the network are counted, not a direct measurement): far more than its chip's memory bandwidth predicts.
- A device given more layers than its lent memory holds collapses: the iPad above took 127 ms per token with 18 layers and 24 ms with 17.
