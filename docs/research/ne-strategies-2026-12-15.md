# Ranked plan for tonight: Neural Engine and the rest

## Headline

- **No Neural Engine (NE) idea survives the skeptics with a clearly positive expected gain.** The best one, the dense sandwich on the iPad, is centred on x1.05 for prompt reading (range x0.73 to x1.32) for 1-2+ weeks of work, and the only weight format that fits in memory is a second lossy quantization.
- **The NE work worth doing tonight is one gate experiment (rank 7)** that decides whether the sandwich stays alive at all.
- **The cheap, likely gains are on the GPU and in scheduling:** MLX command-buffer thresholds, the iPad chunk size, and using the Mac's 17 ms of idle time per token.
- **Baselines used below.** Generation: 30 ms per token (Mac 12 + cable 1 + iPad 12.7 + head 3.4 + pick ~1), 33-36 tk/s. Reading: 4 000 tokens in 6.25 s, the iPad alone 5.9 s (82 us per token-layer).
- **What I checked in the sources tonight (read-only):**
  - `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER` exist (`mlx/utils.h` lines 188-194), with defaults 40 ops / 40 MB for base chips (`backend/metal/device.cpp` lines 704-706).
  - `gather_qmm_rhs` uses `bm = 16, bn = 32, bk = 32` under the comment "TODO: Tune the block sizes" (`backend/metal/quantized.cpp` lines 2078-2080). The sorted kernel is taken only when `B >= 16 && B / E >= 4` (line 2426).
  - `POMMIER_READ_WINDOW` is read in `Runtime/Sources/PommierRuntime/OriginSession.swift` line 193, default 2.
  - `POMMIER_WARM_SIZE` exists (`Engine/Sources/PommierEngine/Stage.swift` line 678).
  - `check-chunks` flags are `--layers`, `--tokens`, `--chunk-size`, `--prompt-file`, `--count-experts`.
- I did no web research. The web-sourced claims below are the proposers' own, with their stated solidity.

## 1. Ideas worth testing, best first

Ranked by (realistic gain x probability) / effort. Gains are after the skeptics' corrections; "deduced" means arithmetic on measured numbers, "guess" means no measurement behind it.

| # | Idea | Phase | Device, unit | Realistic gain | Memory | Exactness | Effort |
|---|---|---|---|---|---|---|---|
| 1 | MLX command-buffer thresholds (env sweep) | generation | both GPUs | 0-2.5 ms of 30, centre ~1 ms (+3-4 %); upper bound 4 ms (guess) | none in generation; check the reading peak | bit-identical | minutes (Mac), ~1 h (iPad) |
| 2 | iPad chunk-size sweep and per-block time profile, then coalescing to 512-1 024 on the iPad only | prompt reading | iPad GPU | 0-21 % of 5.9 s; centre 5-14 % (5.1-5.6 s). Deduced; the two skeptics disagree on the mechanism | +tens of MB at 1 024; watch the 9.22 GB peak | numerically close (0.016 mean, as today) | half a day to measure, ~1 day for coalescing |
| 3 | Parameter listing at `Stage.init`, then drop `lm_head` on a non-last stage | memory, gates 4, 12, 14 | Mac | -286 MB wired on the Mac (deduced from 11.60 = 23 x 0.479 + 2 x 0.286 GB); ~0 tk/s | -0.29 GB Mac | bit-identical | minutes for the listing, half a day for the change |
| 4 | Hit rate of a next-token guess (layer-23 lens top-1 and top-2, prompt lookup), to fill the Mac's 17 ms idle | generation | Mac GPU and CPU | cycle = 30 - 12p + (1-p) ms: p = 0.2 gives +6 %, p = 0.5 gives +22 %. p is a guess | 0 if `lm_head` is already on the Mac | bit-identical (wrong guesses discarded) | half a day to measure p; 2-4 days for the mechanism |
| 5 | No output head on non-final chunks | prompt reading | iPad GPU | text: 16 x 3.4-4.4 ms = 55-70 ms of 5.9 s (1 %); 0.21-0.27 s at 16 000 tokens; image prompts ~30 ms per chunk (deduced from code) | none | bit-identical | half a day |
| 6 | Cold-prompt benchmark, then n-gram row prefetch | prompt reading | Mac CPU threads, SSD | warm: 0. Fresh 4 000-token prompt: 0 to -1.7 s today (deduced from 0.56-2.18 s per 2 000 tokens); more once the iPad gets faster | less page-cache churn | bit-identical | hours |
| 7 | NE gate: weight format, memory accounting, burst rate | prompt and image reading | iPad NE | 0 direct; decides whether 8 is alive | measured by the test | measured by the test | small to medium, one iPad session |
| 8 | Dense sandwich (static blocks of each iPad layer on the NE) | prompt reading | iPad NE and GPU | x0.73-1.32, centre x1.05; after 1 024 chunks x0.93-1.43 (deduced) | +0.38 GB if 4-bit stays compressed (unknown), 1.51 GB in fp16 (does not fit) | fp16: close; 4-bit palettized: lossy | 1-2+ weeks, only if 2 and 7 pass |
| 9 | Image encoder: attention in slices, weights streamed block by block, overlapped read for image prompts | image reading | Mac GPU, SSD | makes the measure possible on the pair; first token ~4.1 s as the code stands, ~3.3 s with overlap (deduced) | reserve 2.0 -> ~0.3 GB transient | numerically close | half a day for attention, 1-2 days for streaming |
| 10 | Prefix snapshots (system prompt, tools, a document) | prompt reading | both, disk | a 3 000-token shared prefix removes ~4.4 s of 5.9 s (deduced); nothing without a recurring prefix | 145 MB at 4 000 tokens, 328 MB at 16 000, on disk | bit-identical with the same chunking | several days; check for an existing mechanism first |
| 11 | Retune the 16-row tile of the sorted gather kernel (bm = 8) | prompt reading | both GPUs | up to ~-17 % of iPad time if one skeptic's tile model holds (43 us routed, fill 0.47 -> ~0.7); overlaps with 2 | none | should be bit-identical (to verify) | 1-2 days, a patch to the mlx-swift checkout |
| 12 | Output head moved to the Mac | generation | Mac GPU | -0.7 to -0.9 ms (+2-3 %, deduced); up to -4/-5 ms when the iPad is hot | iPad -286 MB; Mac 0 if `lm_head` is already there | numerically close | 1-2 days; conflicts with 3 and 14 |
| 13 | Enqueue-to-start timestamps, then non-blocking keep-warm | generation | both GPUs | 0-1 ms (0-3 %), mostly jitter | none | bit-identical | half a day |
| 14 | MTP draft head on the pair (pruned draft experts) | generation | iPad GPU | story -2 to +9 %, French +3 to +15 %, code or list +20 to +35 %, greedy only, before pruning losses | +170-227 MB against 200 MB spare | same status as MTP today | 1-2 days of engine work plus the app and protocol work |
| 15 | Fewer kernel launches per decode layer | generation | both GPUs | whatever 1 leaves unexplained, at most +3-5 % | none | bit-identical | 1-2 days per kernel |
| 16 | 3-bit build | all | both | ~39-43 tk/s, reading ~3.6 s (all deduced) | gives the Mac real slack | a different model | the user's decision (a download) |

## 2. First experiment for each of the top 8

Give the memory brief before each test, as the project rule requires. Run the cold-prompt benchmark early: `scripts/measure-speed.py` rereads fixed prompts, so today's first-token figures are warm-table figures.

### 1. Command-buffer thresholds

1. Mac alone: `MLX_MAX_MB_PER_BUFFER=<v> MLX_MAX_OPS_PER_BUFFER=<w> POMMIER_CHECK_PAUSE_MS=17 POMMIER_CHECK_PAUSE_KIND=gpu pommier check-chunks --model <dir> --layers 0..<23 --tokens 200 --chunk-size 1`.
2. Sweep v in {40, 450, 1000, 2000, 100000} and w in {40, 150, 1000}; add w = 1 for sensitivity in the other direction.
3. Alternate each setting with the default, three pairs, as was done for the n-gram fix.
4. iPad: pass both variables at launch through `devicectl`, or `setenv` before the first MLX call. First check that `config::get` does not cache the value.
5. Read the iPad ms per token in `dev-state.json` over a normal `measure-speed.py` run.

- **Confirms:** at least 0.5 ms less on the Mac's ~12 ms, or at least 0.8 ms less on the iPad's 12.7 ms, on every pair.
- **Kills:** no setting moves either device by more than 3 %.
- **Caveat:** if adopted, keep today's values during reading until the 16 000-token peak is rechecked.

### 2. iPad chunk sweep and block profile

1. On the iPad through the dev intents: `check-chunks --layers 23..<40 --prompt-file <unseen 4 000-token text> --chunk-size N --count-experts <file>` for N = 128, 256, 512, 1 024.
2. Do not fit on N = 64: it takes another kernel (B / E < 4).
3. Run each N cold and after 3 minutes of load, and note the peak memory from `dev-state.json` next to each time. The cold/hot pair also measures the thermal lever (3 070 against 1 930 GFLOPS, x1.6).
4. Fit time per chunk-layer = a + b x N.
5. Repeat at 256 and 1 024 with temporary skip switches for the routed experts and for the attention block, to get time shares.
6. Mac comparison: `--layers 0..<23` at the same N. The 31 us reference was taken at 512 on a repetitive prompt.

- **Confirms:** 256 -> 1 024 saves at least 10 % per token-layer on the iPad. Then coalesce on the iPad only: `POMMIER_READ_WINDOW=4` plus a merge in `EngineStageRunner.chunks`, which today can split but not merge.
- **Kills:** less than 5 %.
- **Also decides:** if the static dense share is under 40 % of time, the sandwich ceiling is below x1.7 and idea 8 drops further. If the tile model holds (per-token time falls as tiles fill), idea 11 becomes the alternative with no memory or pipelining cost.

### 3. Parameter listing

1. Print at `Stage.init` (`Engine/Sources/PommierEngine/Stage.swift`) the name, size and file-backed status of every parameter matching `lm_head`, `embed_tokens`, `ple_*`, n-gram.
2. One normal load on each device, no run needed.

- **Confirms:** `lm_head` (286 MB) is wired on the Mac and `embed_tokens` is file-backed. That means idea 12 costs the Mac nothing, and the MTP head needs 510 MB instead of 796 MB.
- **Kills the drop:** the 0.57 GB residue is something else.
- **Hold the drop itself** until idea 4 has spoken: ideas 4 and 12 need that head on the Mac.

### 4. Guess hit rate

1. Add a dev flag on the iPad last stage that applies `stageLogits` to the incoming streams before running its layers.
2. Log whether its top-1 and top-2 contain the token finally chosen. This costs 3.4 ms per token during the test only.
3. Run the four usual prompts (story, French explanation, Python, list) through `scripts/measure-speed.py`, greedy and with the app's sampler.
4. Offline on the same outputs, CPU only: how often does a match of the last n tokens against the context predict the next token (match rate m, acceptance a)?
   - A two-row pass costs ~36 ms, so the mean is (36m + 30(1 - m)) / (1 + m x a).
   - m = 0.3, a = 0.8 gives 25.6 ms (+17 %); m = 0.1 gives +6 %.

- **Confirms:** lens top-1 at or above 30 % (cycle 27.1 ms or less), or m x a at or above 0.1 on code and lists.
- **Kills the lens:** under 25 % raw and under 30 % after an offline low-rank fit on a few thousand dumped pairs.
- **Ceiling of any such scheme:** max(Mac 12, iPad 17) = 17 ms = 59 tk/s.

### 5. Head only on the last chunk

1. Add a flag from the origin (`OriginSession.read` / `PipelineOrigin.steps` know the last chunk).
2. Use it in `Runtime/Sources/PommierRuntime/EngineStageRunner.swift` so the `.last` role skips `forwardToCandidates` on the other chunks.
3. Extend the existing overlap test to check identical answers.

- **Confirms:** iPad read time at 16 000 tokens down by ~0.2 s, identical text.
- **Kills:** nothing to kill; it is small and certain. Do it when the protocol is next touched.
- **On image prompts**, check the 64-row projection per chunk first; that is worth ~0.15 s of ~1.8 s.

### 6. Cold table

1. Add one never-seen 4 000-token prompt per run to `scripts/measure-speed.py`.
2. `pommier check-chunks --layers 0..<2 --prompt-file <unseen text>` in a fresh process, with `vm_stat` file-backed pages before and after.
3. Then a ~30-line prefetch: after tokenizing, hash all n-grams (`Qwen4ExpNGramHash`) and touch every row from ~32 threads while chunk 0 computes.

- **Confirms:** ~1 GB of file pages added per 2 000 cold tokens, and the prefetch brings cold within 0.2 s of warm.
- **Kills prefetch and repacking:** rereads stay slow with the pages resident (the cause is then elsewhere).
- **Hold** the 72-byte repack and `F_NOCACHE` until this speaks.

### 7. NE gate

1. On the Mac, coremltools only: build four variants of the existing wide16-512 block from `scripts/relay-cost.py`:
   - fp16;
   - 8-bit per-channel;
   - 4-bit palettized (`OpPalettizerConfig nbits=4`);
   - the exact encoding: integer codes behind one shared 16-entry table, grouped 1x1 conv with 32 groups, then per-group scale and bias.
2. On the iPad, run the `heat` order on each for 120 s.
3. For each variant record:
   - GFLOPS, both sustained and over the first 6 s (a 4 000-token read lasts 6 s, and the first minute was measured at 2 600-4 500);
   - app footprint in `dev-state.json` before and after;
   - system free memory;
   - iPad ms per token afterwards (is the unwired 0.55 GB being compressed?);
   - output error against fp16.
4. Load 8-16 programs at once to see the activation-buffer cost.
5. Repeat on one real segment A (hyper-connection + `in_proj`, 8 192 channels).

- **Confirms:** a 4-bit variant holds at least 4 500 GFLOPS in the first 6 s, adds 25 MB or less per layer, and its error is at the level of the existing 0.016 chunk-size difference.
- **Kills:** the footprint grows by the fp16 size (~100 MB for the block), or the rate is under 3 500, or the palettized error reaches the router picks.
- **If killed,** only a 5-8 layer fp16 sandwich remains (x0.97-1.12): stop there.

### 8. Sandwich, only if 2 and 7 pass

1. Extend `pommier bench --relay` (`Engine/Sources/PommierEngine/RelayBench.swift`) with a chunk-level pass: 512 tokens, GPU segment -> NE segment -> GPU segment at real sizes (8.4 MB in, 12.7 MB out).
2. Run it with and without `warmBurst` during the NE call.

- **Confirms:** crossing-pair overhead under 2 ms at p95, and no re-clock penalty on the GPU segment that follows.
- **Kills:** p95 above 4 ms, or the GPU segment more than 15 % slower after its rest.
- **Only then** write V1 (segment A, 17 calls per chunk) in `Engine/patches/qwen4-stage.patch`.

## 3. Rejected

- **Shared expert alone on the NE (experts-on-ne-2):** 0.65-0.7 ms at stake per chunk-layer against a call plus sync of 0.5-5.4 ms; net -6 % to +1.5 %. It also undoes fused kernels.
- **Padded hot-expert bank on the NE (experts-on-ne-3):** hot experts are the ones the GPU already serves on full tiles; net -4 % to +5 % for 0.8 GB and lossy weights.
- **Text-type banks (experts-on-ne-4):** multiplies a term that is about zero.
- **Bit-plane head with certificate (head-and-sides-4):** the L1 bound is ~45x looser than the typical error, so it falls back on nearly every token (5.3 ms against 3.4 ms).
- **Sketch head (non-ne-baseline-3):** really 127 MB, not 71 MB; +4-6 %, approximate, +127 MB on the iPad. Wait for the head's location.
- **Image encoder on the iPad NE (head-and-sides-7):** 1.2 s at best against 1.3-1.5 s on the M5 GPU; lossy; 0.22-0.89 GB on the iPad.
- **Partial-sort pick (half of head-and-sides-2):** already refuted, the 1 ms is a profiling sync (35.5 against 35.2 tk/s).
- **Single-eval draft (other half of head-and-sides-2):** +2-6 %, only once MTP runs on the pair.
- **Layer moves with the 4-bit files (non-ne-baseline-8):** nothing fits on the Mac.
- **Dense hot experts, all experts, router, recurrence or attention core on the NE:** each loses on arithmetic (see the dead ends supplied).
- **Any NE or CPU hand-over during generation:** a call plus sync (0.5-5.4 ms on the iPad) costs more than a layer (0.75 ms).
- **Output head on the NE:** memory-bound, and a 1.02 GB fp16 copy.
- **MTP head on the NE or the iPad CPU:** the wrong shapes for the NE, and its problem is memory.
- **Expert bank on the Mac NE:** slower than its GPU (6 350 against 10 560 GFLOPS) and no memory.
- **Weights as NE inputs, gather or top-k in the NE graph, multifunction models, MLState for caches:** see the dead ends supplied.
- **Cold experts file-backed to free Mac memory:** the first analysis gives +3 ms per token; the unwired-mmap variant depends on Metal not wiring the whole buffer, which is untested. Keep it in the ROADMAP.
- **Borrowed layers for reading (29/11):** needs 0.5 GB of transient memory on a Mac that has none.
- **Third draft row, chained drafts, multi-guess batches, speculative n-gram prefetch in generation, wire compression:** after MTP exists, or no gain.

## 4. Draft placement table

| Phase | Mac M5 GPU | Mac CPU and SSD | Mac NE | iPad GPU | iPad NE | iPad CPU |
|---|---|---|---|---|---|---|
| Image reading | Encoder, 27 blocks. Proven: 1.3-1.5 s for 1 260 tokens (`check-vision`, layers 0..<4). Hypothetical: sliced attention and streamed weights so that it fits the pair (reserve 2.0 -> 0.3 GB) | Stream the block weights (hypothetical) | Nothing: no time gain (7.3 TFLOP / 6 350 = 1.15 s, deduced) and a second copy of the weights | Its 17 layers on the image tokens | Nothing: 1.2 s at best, lossy weights, no room | Nothing |
| Prompt reading | Layers 0..<23, pipelined one chunk ahead. Proven: 6.25 s at 4 000 tokens, Mac alone 3.2 s | N-gram rows. Hypothetical: whole-prompt prefetch from threads | Nothing: slower than its GPU (measured), and the Mac is not the limit | Layers 23..<40; sets the time (5.9 s, measured). Hypothetical: 512-1 024-token compute chunks (0-21 %), head on the last chunk only (1 %) | Hypothetical only: static dense blocks (x0.73-1.32). Proven: 6 000 GFLOPS sustained on 16 experts x 512, not additive with the GPU | Nothing: MLX CPU streams are 13x slower (measured) |
| Generation | Layers 0..<23, ~12 ms. Hypothetical: a speculative pass on a guessed token during the 17 ms of waiting, instead of the warm product | N-gram rows by plain threads. Proven: +3-5 % | Nothing: generation is byte-bound, a relay costs 0.15-0.2 ms | Layers 23..<40 + head, 16 ms. Hypothetical: larger command buffers on both GPUs (0-8 %); head moved to the Mac (+2-3 %, more when hot) | Nothing: a call plus sync costs more than a layer (measured) | Nothing: moving the pick to the CPU gave no gain (measured) |

**Proven tonight:** pipelined reading, n-gram rows by threads, the NE call and relay costs, the NE rate on expert-shaped blocks, uneven expert usage.

**Still a guess:** the NE rate on 8 192-channel blocks and in short bursts, whether palettized weights stay compressed and where their memory is counted, the split of an iPad layer's reading time, the cost of a command-buffer boundary, and every hit rate.
