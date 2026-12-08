# Measurements

What real devices and real orchards do, measured, so that anyone can compare a setup with theirs before plugging anything in. Add yours: one row, one pull request.

| File | What it holds |
|---|---|
| [`devices.md`](devices.md) | One row per device: time per layer, disk read speed. |
| [`orchards.md`](orchards.md) | One row per orchard: which devices, which links, tokens per second. |

## The quick way: from the app

At the bottom of the app's page, **Share your measurements** shows a report of the orchard as it runs and opens a GitHub issue with it filled in. Nothing is sent by the app: you read the text, edit it if you wish, and submit it yourself. A maintainer then copies it into the tables.

### What the report holds (format 1)

    <!-- pommier-measurement: 1 -->
    - Pommier: 0.2 (3)
    - Model: mlx-community/Qwen4-35B-A3B-4bit, 4-bit, 40 layers
    - Generation: 11.2 tokens/s
    - Prompt reading: 180.0 tokens/s
    - Network per token: 10.0 ms median, 74.0 ms at the 95th percentile (512 samples)

    | # | Device | Chip | Memory | System | Layers | Time per token | Link to the reporting device | Round trip |
    |---|---|---|---|---|---|---|---|---|
    | 1 | Mac17,3 | Apple M5 | 16 GB | macOS 26.3.1 | 9 | 25.0 ms | this device |  |
    | 2 | iPad16,8 | Apple M4 | 12 GB | iPadOS 26.6.1 | 17 | 22.0 ms | cable | 1.10 ms |

    Notes (cables, network, anything unusual):

One row per device that hosts layers, in pipeline order. The speeds are those of the last request answered. It never holds a device name, a device identifier, an address, or anything sent to the model; the code is [`MeasurementReport.swift`](../../UI/Sources/PommierUI/ViewModels/MeasurementReport.swift) and a test checks it. The format number changes if the layout does.

The same layout is the [issue template](../../.github/ISSUE_TEMPLATE/measurement.md), for measurements written by hand.

## What makes a row trustworthy

A row is accepted when someone else could reproduce it:

- **The exact hardware**: model, chip, memory (for example "MacBook Air M5, 16 GB"), and the system version.
- **The exact software**: the Pommier commit or released version, the model and its quantization.
- **How it was measured**: one of the methods below. A figure from another tool or from a vendor sheet goes in the notes, labelled as such, never in a measured column.
- **A range, not the best run**: give the lowest and highest of at least three runs after warm-up.
- **The date**, as year and month.
- **Who**: a GitHub handle, so questions have somewhere to go.

Rows are not edited afterwards. A new measurement on the same hardware is a new row.

Do not paste device identifiers, host names, IP addresses or log files: the figures are enough.

## How to measure

### Generation speed and time per token

Start the orchard, wait until it serves, send the same short request three times and read the log (`~/Library/Application Support/Pommier/pommier.log` on the Mac that receives the requests):

    curl -s http://127.0.0.1:11435/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"x","messages":[{"role":"user","content":"Write ten sentences about autumn."}],"max_tokens":200}'

The log then holds one line per request:

    generation: 33 prompt tokens in 0.46 s, 28 tokens at 11.6 tokens/s

and, when the orchard starts, one line per link (`link … → …: 7.88 ms (median of 10)`) and the layers each device hosts. The chat page (`python3 scripts/chat/server.py`) shows the same speed under each answer.

### Time per layer

Time spent by a device per token, divided by the number of layers it hosts. It is the figure that best predicts what a device will add to an orchard.

### Disk read speed

On a Mac:

    python3 scripts/measure-disk.py

It reads up to 2 GiB of the largest file of Pommier's data folder with the file cache bypassed.

On an iPad, with a development build launched with `-POMMIER_DEV_INTENTS 1`: write the word `diskspeed` into `Documents/Pommier/dev-intent.txt` of the app's container (`xcrun devicectl device copy to`), then read the line `diskspeed read …` in `Documents/Pommier/pommier.log`. Same method: 2 GiB, 8 MiB blocks, cache bypassed.

This is sequential reading. The lookup table Qwen 4 keeps on disk is read a few rows at a time, which this does not measure.
