# Measurements

What real devices and real orchards do, measured, so that anyone can compare a setup with theirs before plugging anything in. Add yours: one row, one pull request.

| File | What it holds |
|---|---|
| [`devices.md`](devices.md) | One row per device: time per layer, disk read speed. |
| [`orchards.md`](orchards.md) | One row per orchard: which devices, which links, tokens per second. |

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
