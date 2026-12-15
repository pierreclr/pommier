# Orchards

One row per orchard. See [how to measure](README.md#how-to-measure) and [what makes a row trustworthy](README.md#what-makes-a-row-trustworthy).

Model: Qwen 4 35B-A3B, 4-bit, 40 layers, unless the row says otherwise. Devices are listed in pipeline order with the layers each hosts; the device details are in [`devices.md`](devices.md).

## Engine alone

| Orchard | Links | Generation | Time per token | Date | By |
|---|---|---|---|---|---|
| MacBook Air M5 16 GB (23) + iPad Air M4 12 GB (17) | USB-C cable | 19 to 30 tk/s | Mac 22 to 25 ms, iPad 22 to 26 ms, network 1.1 ms | 2026-12 | @pierreclr |
| Same pair | Direct wireless link (the one AirDrop uses) | 13.5 to 15.2 tk/s | Mac 21 to 24 ms, iPad 22 to 23 ms, network 23 to 27 ms | 2026-12 | @pierreclr |
| MacBook Air M5 16 GB (23) + MacBook Air M3 24 GB (17) | Wi-Fi | 14.5 to 14.8 tk/s | M5 24 to 26 ms, M3 26 to 27 ms, network 17 ms | 2026-12 | @pierreclr |
| MacBook Air M5 (12) + iPad Air M4 (11) + MacBook Air M3 (17) | USB-C cable, then Wi-Fi | 13.3 to 13.6 tk/s | M5 15 ms, iPad 14 ms, M3 26 ms, cable 1.1 ms, Wi-Fi 18 to 19 ms | 2026-12 | @pierreclr |

## Through the app, end to end

From discovery to the local API, devices lending part of their memory (7 GB, 8.8 GB and 8 GB).

| Orchard | Links | Generation | Time per token | Date | By |
|---|---|---|---|---|---|
| MacBook Air M5 (20) + MacBook Air M3 (20) | Wi-Fi | 13.8 tk/s | not broken down | 2026-12 | @pierreclr |
| MacBook Air M5 (13) + iPad Air M4 (17) + MacBook Air M3 (10) | USB-C cable, then Wi-Fi | 10.7 to 11.6 tk/s | M5 26 ms, iPad 24 ms, M3 22 ms, network 10 ms median, 74 ms at the 95th percentile | 2026-12 | @pierreclr |
| Same three, with the image encoder (9 + 17 + 14) | USB-C cable, then Wi-Fi | 8.1 to 8.5 tk/s | M5 25 ms, iPad 22 ms, M3 34 ms, network 19 ms median, 131 ms at the 95th percentile | 2026-12 | @pierreclr |
| Same three, with the image encoder (9 + 17 + 14), sampling on | Wi-Fi on both hops (7.8 and 8.3 ms round trip) | 10.5 to 11.6 tk/s | not broken down | 2026-12 | @pierreclr |
| MacBook Air M5 16 GB (17) + iPad Air M4 12 GB (17) + iPad Air M2 8 GB (6), with the image encoder, sampling on | Both iPads on USB 2 cables to the Mac (0.7 and 0.9 ms round trip), but the hops iPad to iPad and iPad M2 to Mac went over Wi-Fi (7.7 and 7.4 ms) | 7.0 to 7.7 tk/s | M5 31 ms, iPad M4 26 ms, iPad M2 not reported, network 15 ms median, 154 ms at the 95th percentile | 2026-12 | @pierreclr |
| MacBook Air M5 16 GB (18) + MacBook Air M3 24 GB (13, image encoder) + iPad Air M4 12 GB (9, output head), one conversation | Thunderbolt between the Macs (0.7 ms), USB-C to the iPad (0.8 ms), the hop from the M3 to the iPad relayed by the M5 (1.3 ms); split and relay set with development commands | 32 tk/s | M5 9.6 ms, M3 8.1 ms, iPad 8.5 ms | 2026-12-15 | @pierreclr |
| Same three, three conversations at once | Same | 93 tk/s in all (31 each); 95 with bursts of 14 s and 28 s of rest; 56 after ten minutes flat out | Same per pass | 2026-12-15 | @pierreclr |

The last row is slower than the row above it although it has one cable more: the Mac held 17 layers with 13% of its memory free and ran at 1.8 ms per layer instead of 0.96, and the 8 GB iPad was slow. The estimate announced 17 tk/s. Offered both, the placement picks the M3 and leaves the iPad Air M2 out.

## Not measured yet

- Thunderbolt between two Macs.
- Ethernet through a switch.
- Any chip other than M3, M4 and M5; any Pro, Max or Ultra chip.
