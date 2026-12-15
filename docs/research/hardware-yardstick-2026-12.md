# What really limits speed on three devices

10 December 2026. One day of measurements on a MacBook Air M5, a MacBook Air M3 and an iPad Air M4, with a dense voice model, an image model and a speech recogniser, to find out what a placement algorithm must look at. Not updated afterwards.

**Verdict.** Raw compute is rarely the limit. In order of weight: a device whose memory is full (30 times slower), a device that heats up (down to 60 % of its speed, or less), the link when the state is large, and only then the chip. None of it shows in a spec sheet, and the system's thermal state says "nominal" through most of it: only the measured rate tells.

## Devices

| | MacBook Air M5 | MacBook Air M3 | iPad Air M4 |
|---|---|---|---|
| Identifier | Mac17,3 | Mac15,12 | iPad16,8 |
| CPU cores (fast + efficient) | 4 + 6 | 4 + 4 | 3 + 5 |
| GPU cores | 8 | 10 | 9 (Apple's sheet; the system does not expose it) |
| Memory | 16 GB | 24 GB | 12 GB |
| Cooling | fanless | fanless | fanless |

All three had Low Power Mode off.

## The yardstick

`pommier bench [--seconds N] [--only cpu|gpu]` (code: `Engine/Sources/PommierEngine/Bench.swift`). Products of two square matrices, the basic operation of a neural network, in billions of floating point operations per second (GFLOPS): 4096 × 4096 in 16-bit floats on the GPU through MLX, 2048 × 2048 in 32-bit floats on the CPU through Accelerate. Then continuous GPU work reported in windows of ten seconds, with the thermal state. The CPU and GPU rows do not use the same precision: compare devices along a row, not rows between them.

The memory copy figure the tool prints is not reliable yet (it gave more for the iPad than for the M3) and is left out.

### Cold, and after sustained load

| | M5 (mains) | M3 (battery) | iPad M4 (plugged, full) |
|---|---|---|---|
| GPU float16, cold | 10,560 | 3,110 | 3,070 |
| GPU bfloat16, cold | 10,500 | 3,105 | 2,650 |
| GPU float32, cold | 6,490 | 2,770 | 2,660 |
| GPU float16 after 2 to 3 minutes | 9,500 | 2,790 | 1,930 |
| Loss under sustained load | 10 % | 10 % | 37 %, reached after 35 s |
| CPU float32 | 2,100 | 1,500 | 1,910 |

- The M5's GPU does 3.4 times the work of the M3's or the M4's with fewer cores than either: core counts only compare chips of one generation.
- The iPad loses more than a third within 35 seconds while its thermal state still reads 0.
- On the hot iPad, the CPU (1,910) matches the GPU (1,930).
- The iPad is 13 % slower in bfloat16, the type of most published weights, than in float16. The two Macs show no difference.

### The same Mac on battery and on mains

M3, continuous GPU load, GFLOPS:

| Time | On battery | On mains, charging (56 %) | On mains, charging (72 %), system idle |
|---|---|---|---|
| cold | 3,110 | 3,106 | 3,100 |
| 1 min | 3,030 | 2,700 | 2,650 |
| 1 min 30 | 2,920 | 1,069 | 1,209 |
| 2 min 30 | 2,870 | 1,900 | 1,966 |
| 3 min | 2,790 | 1,824 | 1,877 |

Cold figures are identical. Plugged in and charging, the rate collapses after about a minute and settles near 60 %. A second run on mains fell to 266 for one window. Background services of the system (photo analysis, indexing) start when the Mac is plugged in, but the third column was taken with them stopped and shows the same curve, so they are not the cause. The likely cause is the heat of charging in a fanless case; the run with a full battery on mains, which would settle it, was not done. The thermal state read 0 throughout.

Later the same day, on mains with the battery full (no charging): 3,107 at 11 s, 3,105 at 46 s, 3,070 at 69 s, 3,014 at 81 s, 2,968 at 92 s. No collapse in the window where the charging runs fell to 1,069 and 1,209, which supports charging heat as the cause. The figures after 92 s of that run were lost to a formatting mistake.

### Power

M3 on battery, power drawn by the whole machine (battery gauge): 23.2 W under CPU load for 1,450 GFLOPS, 22.7 W under GPU load for 2,800. At equal power the GPU does about twice the work.

## An image model (Chroma1-HD, 8.9B, 768 × 768, 20 steps, two passes per step)

| Setup | Memory of the Mac | Time per step |
|---|---|---|
| M5 alone, 8-bit | under pressure (browser open) | 46 s |
| M5 alone, 8-bit | free at the start | 8 to 13 s |
| M5 + iPad, full precision, 34 single blocks on the iPad | under pressure | 97 s |
| M5 + iPad, the Mac's share in 8-bit | free | 23 s |
| M5 + iPad, full precision, equal shares | free | 25 s |
| M5 + iPad, full precision, boundary moved automatically | on the edge | 30 to 35 s once settled |

- The Mac's share of a pass (19 double blocks, 9.1 GB) took 43.8 s with its memory under pressure and 1.3 s once it was free.
- Same code and data on both devices: 66 ms per single block on the M5, 240 ms on the iPad cold, 320 to 400 ms after a minute.
- The link cost 1.5 s per pass for 60 MB: the cable negotiated USB 2 (480 Mb/s) although the iPad's port does 10 Gb/s.
- Full precision and 8-bit gave pictures that could not be told apart on the test prompt.
- Splitting the model across the two devices never beat the Mac alone in 8-bit: it makes a model fit, it does not make it fast.

The prototype that moves the boundary (`chroma_split.py --adapt`, on the `prototypes` branch) takes two blocks from the slower device while this one stays faster, gives four back when its own time per block doubles, and remembers that limit. It detected saturation in one step both times. It can only move single blocks, so it could not relieve a Mac that was already full with its double blocks.

## A voice model (MOSS-TTS 8B voice acting, full precision, 17 GB)

Layers 0 to 15, the input and output heads and the codec on the M5 (9.3 GB), layers 16 to 35 on the iPad (7.7 GB, read from its disk in 5 to 8 s): 4.5 to 5.8 steps per second, 0.26 to 0.35 times real time. Per step: iPad 88 to 94 ms, Mac 53 to 70 ms, cable 3 to 5 ms. The codec (7 GB) and the backbone are loaded in turn: loading both at once on a 16 GB Mac ran eight times slower.

## Speech recognition next to a large model (Whisper large-v3 turbo, Core ML)

Full transcription of 7 s of audio on the M5 (`scripts/whisper/whisper_coreml.py`):

| Where it runs | Alone | While the GPU is fully loaded |
|---|---|---|
| Neural Engine | 0.67 s | 0.80 to 0.87 s |
| GPU | 0.82 s | 4.4 to 6.5 s |
| CPU | 1.6 s | not measured |

With the recogniser on the Neural Engine, the GPU load kept its rate (9,450 to 10,250 GFLOPS). With the recogniser on the GPU, the load lost up to 45 %. First load on the Neural Engine: 93 s (prepared once by the system, then cached: 0.4 s).

## A small language model on each compute unit (Qwen3 1.7B converted for the Neural Engine, Core ML)

Generation, one token at a time, 97 to 120 tokens (`scripts/ane/llm_coreml.py`):

| Unit | MacBook Air M5 | MacBook Air M3 |
|---|---|---|
| Neural Engine | 27.3 tk/s | 25.2 tk/s |
| CPU | 19.2 tk/s | 15.3 tk/s |
| GPU through Core ML | 13.1 tk/s | 13.3 tk/s |
| Neural Engine while the GPU is fully loaded | 27.1 tk/s (GPU load unchanged) | not measured |

First load on the Neural Engine: 38 s on the M5, 43 s on the M3, then 0.2 s. The Neural Engine is nearly as fast on the M3 as on the M5, while their GPUs differ by 3.4 times: on chips before the M5 it is a relatively stronger unit. The GPU row is Core ML running a model laid out for the Neural Engine, not MLX; the same model under MLX was not measured.

## What a placement algorithm should take from this

1. Place by memory that is free now, not by installed memory, and keep a margin: the cliff is steep.
2. Start from a cold yardstick, then correct with the rate observed on every pass; move layers away from a device whose rate drops.
3. Do not trust the thermal state. Do treat "charging" and "fanless" as reasons to expect the sustained figure, not the cold one.
4. Fill the fastest device first; give the others only what does not fit.
5. Small whole models belong on the Neural Engine, where they do not compete with the large model.
6. Check the negotiated speed of a cable, not the port's.

## Limits of these measurements

One unit of each device, one day, room temperature not recorded. Sustained runs of three minutes at most. The battery-versus-mains comparison lacks the run on mains with a full battery. Power was read from the battery gauge of one Mac only. The image and voice timings come from prototype code that was never optimised.
