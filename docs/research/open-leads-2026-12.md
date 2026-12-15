# Open leads, December 2026

Work on the ring paused on 11 December 2026. This page lists what was left open, in the order
it would be picked up again. Measurements and method are in
[Where a ring loses its speed](ring-speed-2026-12.md).

## Where things stand

- At the pause the work sat on a local branch, unpushed: the draft head (MTP) in the command line,
  context kept between turns, a GPU kept busy between tokens, a heartbeat while a slice is
  loaded, and the study.
- A 16 GB Mac and a 12 GB tablet serve the 4-bit model at 27 to 28 tokens/s with the Mac idle,
  and anywhere from 20 to 30 tokens/s with the Mac in ordinary use.
- That pair has no memory to spare: the Mac wires 11.6 GB of 16 GB, the rest of the system is
  compressed or swapped (the animated wallpaper went black until the app quit), and the
  tablet's slice is larger than its Metal working set.

## Leads, most promising first

1. **A smaller quantization with the draft head.** A 3-bit build that ships the head is about
   31 GB instead of 32 GB plus a separate head. It would give the origin slack and bring the
   head into the pair (it is 0.8 GB short today). Not downloaded; quality at 3 bits not judged.
2. **The draft head in the app.** Today only `pommier run` (greedy) uses it. Missing: dedicated
   protocol fields (version 4) in place of the in-band markers, the sampling loop of the app,
   the orchard hosting the head (files, memory, placement), batched prompt reading for the head.
   Measured on two Macs over Wi-Fi: 20 to 28 tokens/s; drafts held 56 % (story) to 94 % (list).
   The text is not word-for-word the one produced without the head (batch-size numerics).
3. **Three devices.** A 24 GB Mac as last stage relieves both others. Not measured over
   Thunderbolt; over Wi-Fi each hop costs about 9 ms.
4. **Origin under memory pressure.** The run-to-run spread follows the origin's swap traffic.
   Worth trying: a placement that leaves the origin a fixed margin for the system, and showing
   the pressure in the app so the cause is visible.
5. **Smaller items.** Move the output head off the last device; image encoder on the Neural
   Engine; "ms per token" per device in the interface; the `route:` line logged every 2 s;
   a time limit on every wait in the measuring scripts.

## Closed

- **Parallel compute across two Macs (mx.distributed).** Not worth it for a single stream: at
  least 40 exchanges per token for about 2.4 ms to gain.
- **Wiring 99 % of the working set on the tablet.** The app stops answering within seconds.
- **A higher thread priority for the stage.** No gain.

## Before anything is pushed

- Done: `gpuCoreCount` (non-public on iPad) is removed.
- Done: the dense-stage and image-block prototypes, with their `_pommier-dense._tcp` service, moved to the `prototypes` branch. `main` holds the language-model ring only.
