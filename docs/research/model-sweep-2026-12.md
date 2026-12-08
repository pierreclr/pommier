# Model sweep, 20–58 GB of MLX layer weights (2026-12-08)

All facts were looked up on 2026-12-08 through the Hugging Face API, the local source tree, Artificial Analysis (AA) and arena.ai. Nothing comes from memory. **Estimate** marks anything computed rather than measured. **Publisher claim** marks a figure the model's own publisher reported.

---

## 0. Short answer

1. **Nothing at 4 bits or more that the Swift library loads today beats the baseline on any independent index.**
   - On AA Intelligence Index v5.0.2 the baseline scores **24.7**.
   - The best mid-size models that load are all lower: Nanbeige4.3-33B (20.4), Qwen3.8-27B (20.1) and Inkling 2 Mini (20.1). The last one is in fact *smaller* than the window.
   - Every model in the window that scores higher on AA is a giant squeezed to 2–3 bits. Qwen3.8-Flash-Next (AA 28.5) is the only one of those the engine can already slice.
2. **The largest "smarter" gain inside the window is probably the baseline itself, quantised better.**
   - A third-party KL-divergence table ([Xylolabs, BENCHMARKS.md](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-MLX-8bit/blob/main/BENCHMARKS.md)) measures the repo the project uses, `mlx-community/Qwen4-35B-A3B-4bit`. Against BF16 it gets **KL 0.398 and 75.0 % top-1 agreement**.
   - Other 4-bit conversions of the same model score KL 0.054 (90.4 %), the 6-bit 0.030 (93.2 %) and the 8-bit 0.027 (93.4 %).
   - This is one source, measured with Python mlx-lm, by an uploader who publishes competing quants. Re-measure it locally before acting on it.
3. **Faster than the baseline:** only new architectures read fewer bytes per token, and none of them loads in Swift today:
   - Recursive *flint* (40B, 2.5B active);
   - Aleph Alpha *Bienenelfe 1.1* (75B, 3.44B active), at 3 bits;
   - Marin-Snowball (67B, 2B active, research release).
4. **Engine constraint.** `Engine/Sources/PommierEngine/Stage.swift:124` accepts only `qwen4_moe`, `qwen4_moe_text` and `qwen4_exp`, and only `Qwen4Exp`/`Qwen4MoE` expose a `stageForward`. **Every model except Qwen4 and Qwen3.8-Flash-Next therefore needs new slicing code, even when the library loads its architecture.**
5. **Best European option:** Bienenelfe 1.1, formerly Kolibri 1.1 (Aleph Alpha, Germany).
   - Apache-2.0. 42.9 GB of layer weights at 4-bit. About 1.15× the baseline's bytes per token (*estimate*).
   - It is not in the Swift library or in Python mlx-lm, and has no independent benchmark.
   - Best French option: Mistral's 24B dense line (Magistral Small 1.2 / Devstral Small 2 / Mistral Small 3.2). It loads in Swift (`mistral3`) at 8-bit, 23.6 GB of layers, but is clearly weaker than the baseline and about 15× slower (*estimate*).

---

## 1. Method

### Enumeration
- I queried `https://huggingface.co/api/models?library=mlx&num_parameters=min:14B,max:260B` with `expand[]=safetensors,config,baseModels,tags,…` in three passes, paging with the `Link` cursor:
  - created in 2026, newest first;
  - modified in 2026;
  - top 3,000 by downloads, to catch older repos still in use.
- That returned **67,328 unique repos**: 62,209 created in 2026 and 66,307 modified in 2026. **8,759** of them are MLX-tagged and not GGUF.
- Hugging Face reports *logical* (unpacked) parameter counts for MLX repos. I therefore estimated each repo's size as `params × (bits + 32/group_size) / 8`, reading `bits` and `group_size` from `config.json`.
- **6,243 repos** fall at an estimated 15–70 GB. They name 1,075 distinct listed base models and form 268 (architecture, size) classes, because most repos are fine-tunes of a few roots.
- Raw files are in `(working files, not kept)/data/`: `mlx2.jsonl`, `window.jsonl` and `classes.txt` (the grouping, sorted by downloads).

### Sizes
- **Layer weights** for **225 representative repos** were measured by reading every safetensors header over HTTP range requests and summing the `*.layers.N.*` tensors. N-gram/Engram tables, MTP, vision, embeddings and lm_head are counted apart.
- When Hugging Face started rate-limiting file downloads (HTTP 429), I took a further 72 repos as **repo totals only** from `/api/models/<repo>/tree/main`. These are marked "total".
- For text-only models, layers ≈ total − (embed + lm_head), usually 0.5–2.5 GB.
- The estimate was wrong in some cases, and the measured or tree sizes override it:
  - Inkling 2 Mini ships its experts in NVFP4, so its "8-bit" repos weigh 18 GB, not 28 GB.
  - Several GLM-5.3-Flash repos report wrong parameter counts; they are really 148–181 GB.

### Bytes read per token (*estimate*)
- Formula: `rel = A × (b + 0.5) / (3 × 4.5)`. A is the active parameters in billions, b the weight bits; the +0.5 is the affine scale and bias per group of 64.
- The baseline is 3B × 4.5 bits ≈ 1.69 GB per token, so rel = 1.0.
- Dense models use their total parameter count. Inkling 2 Mini uses its 5.4B "effective active" (looped layers are re-read). MXFP4 counts as 4.25 bits.
- The formula ignores KV cache, routing imbalance, hops and kernels. It is a ranking aid, not a speed prediction.

### Benchmarks
- AA data was parsed from the JSON embedded in [artificialanalysis.ai/leaderboards/models](https://artificialanalysis.ai/leaderboards/models) and in the model pages (`/models/<slug>`), read 2026-12-08. That covers 182 open-weight entries.
- **AA II v5.0.2** has 9 evaluations in 4 categories at 25 % each ([methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking), v5.0.2 dated "November 2026 to current"). Sub-scores used here:
  - FC2: FrontierCode-AA 2.0;
  - TB4.1: Terminal-Bench 4.1;
  - HLE-D: HLE-Diamond;
  - AutoB: AutomationBench-AA;
  - Halluc.: the AA-Omniscience hallucination rate, lower is better.
- AA model pages also carry a **"progressIndex"** field ("Prog."), which exists for old and new models alike. The methodology page does not document it, so treat it only as a cross-generation hint.
- Older models only have pre-v5 sub-scores (GPQA, HLE, Terminal-Bench Hard). These cannot be compared with v5.
- **Agent Arena** ([arena.ai/leaderboard/agent](https://arena.ai/leaderboard/agent), snapshot 2026-12-04) gives the baseline 1,087 ±30, rank 46/78, from 4,502 sessions. The only other candidate shown is MiMo-V2.6-Flash at 1,080. Text Arena (2026-11-22) shows ranks only: Gemma 4 31B #84, Gemma 4 26B-A4B #107, GLM-4.7-Flash #212, gpt-oss-120b #227, Nemotron 3.5 Lightning #226 and Super VL #149. The pages are rendered client-side, so I could not get the full lists.

---

## 2. What the local Swift library can load

Source: `Engine/.deps/mlx-swift-lm`, commit `e6f025a`, 2026-12-08.

### `model_type` registry, `Libraries/MLXLLM/LLMModelFactory.swift` (lines 52–126), exact keys
`mistral mixtral llama phi phi3 phimoe gemma gemma2 gemma3 gemma3_text gemma3n gemma4 gemma4_unified gemma4_text qwen2 qwen3 qwen3_moe qwen3_next qwen3_5 qwen3_5_moe qwen3_5_text qwen3_8 qwen3_8_moe qwen3_8_text qwen4_exp qwen4_moe qwen4_moe_text prism_hadamard_qwen35 nanbeige minicpm starcoder2 cohere openelm internlm2 deepseek_v2 deepseek_v3 granite helium granitemoehybrid mimo mimo_v2_flash minimax glm4 glm4_moe glm4_moe_lite acereason falcon_h1 bitnet smollm3 ernie4_5 lfm2 lfm3 baichuan_m1 exaone4 gpt_oss lille-130m olmoe olmo2 olmo3 mellum bailing_moe lfm2_moe nanochat nemotron_h nemotron_h_puzzle afmoe jamba mamba2 mistral3 apertus hunyuan_v1_dense nemotron_labs_diffusion ricursive`

### `model_type` registry, `Libraries/MLXVLM/VLMModelFactory.swift` (lines 90–117), exact keys
`paligemma qwen2_vl qwen2_5_vl qwen3_vl qwen3_vl_moe qwen3_5 qwen3_5_moe qwen3_8 qwen3_8_moe prism_hadamard_qwen35 idefics3 gemma3 gemma4 gemma4_unified diffusion_gemma smolvlm fastvlm llava_qwen2 pixtral mistral3 lfm3_vl lfm2_vl lfm2-vl glm_ocr muse_glimmer inkling2 inkling2_loop qwen4_moe`

### Notable gaps (checked in the model files)
- `Ernie4_5.swift`, `Hunyuan.swift`, `Mistral3Text.swift` and `Cohere.swift` contain no experts.
  - So ERNIE-4.5-21B-A3B (`ernie4_5_moe`), Hunyuan-A13B (`hunyuan_v1_moe`) and Mistral Small 4 (`mistral4` text model) **do not load**.
  - Cohere's North (`cohere2_moe`) does not load either.
- Not registered at all:
  - `kimi_linear`, `flint`, `laguna`, `kolibri1(_1)`, `gigachat4`, `seed_oss`;
  - `bailing_hybrid`/`bailing_moe_v3(_vl)`, `hy_v3`, `hy_v4_flash`, `glm5_next`, `deepseek_v4`;
  - `nemotron-nas`, `nemotron`, `apertus1p5`, `exaone4_5`, `minicpmv4_7`, `k2_horizon`;
  - `joyai_llm_flash`, `alice_ai`, `grug_moe`, `raon1_mini`, `xing4_0`, `g9v3`, `telechat3`, `iquestcoder`, `sarvam_*`.

### Fast paths that depend on quantisation
- **Qwen4 kernels** (`Libraries/MLXLMCommon/Models/Qwen4ExpKernels.swift`) run only when the weights are **plain 4-bit affine**:
  - the fused MoE decode (l. 1092–1118) needs routed gate/up/down *and* the shared-expert projections all at 4-bit with one group size;
  - the hyper-connection mixer (l. 385) needs its low-rank down/up at 4-bit;
  - the n-gram embedding lookup (l. 867–879) needs 4-bit tables.
  - Consequence: the better-quality *mixed* 4-bit conversions of Qwen4 (Xylolabs, unsloth and mlx-community oQ4e all keep the shared expert, hyper-connections and linear attention at 8-bit and `down_proj` at 5-bit) **lose the fused MoE and hyper-connection kernels**. They keep the n-gram one.
- **Inkling 2 kernels** (`MLXVLM/Models/Inkling2Kernels.swift:1840`) accept affine, nvfp4, mxfp4 or mxfp8, at 4 or 8 bits.
- **Generic paths:**
  - fused router top-k (`MoERouterTopK.swift`), used by Mixtral, OlmoE, Qwen3MoE, GraniteMoeHybrid and Jamba;
  - the gated-delta kernel (`GatedDelta.swift`), used by Qwen3.5/3.6/3.8 and Qwen3-Next;
  - the quantised vocabulary projection, affine 4/6/8-bit (`QuantizedVocabularyProjection.swift:13`).

### Python mlx-lm
On `main`, read 2026-12-08 through the git tree API: 128 modules. Relevant ones present:
- Qwen and Gemma: `qwen4_exp`, `qwen3_next`, `qwen3_5`, `gemma4`;
- new families: `flint`, `laguna`, `kimi_linear`, `mistral4`, `seed_oss`, `olmo3`;
- Ling and Hunyuan: `bailing_moe_v3`, `bailing_hybrid`, `hunyuan`;
- others: `ernie4_5_moe`, `nemotron_h`, `nemotron_nas`, `longcat_flash_ngram`, `step3p5`, `muse_glimmer`, `deepseek_v41`.

Absent: `qwen4_moe`, `kolibri*`, `gigachat4`, `glm5_next`, `deepseek_v4`, `hy_v3`, `hy_v4_flash`, `cohere2_moe`.

The Kolibri, GigaChat4, K2-Horizon, Marin and Ripple MLX repos ship their own model `.py` files.

---

## 3. Baseline row (same format as the tables below)

| Model | Publisher, date, licence | Total / active, type, layers | MLX repo: layers GB (extras) | Swift / mlx-lm | rel B/tok | Modality | AA II v5.0.2 · FC2 · TB4.1 · HLE-D · AutoB · Halluc. · Prog. |
|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | Alibaba, 2026-12-04, Apache-2.0 | 35B (+20B n-gram, +2B MTP) / 3B, MoE 256 experts top-8 + 1 shared, 40 layers | `mlx-community/Qwen4-35B-A3B-4bit`: **19.17** (+11.52 n-gram, 0.89 vision, 0.58 embed+head) | Yes: `qwen4_moe` (VLM `Qwen4MoE.swift`, LLM `Qwen4Exp.swift`), sliceable / not in mlx-lm `main` | 1.0 | text + image | **24.7** · 16.1 · 21.2 · 11.1 · 57.9 · 20.4 % · 299.7 ([AA](https://artificialanalysis.ai/models/qwen4-35b-a3b)); Agent Arena 1,087 ±30 |

**Same model, other conversions.** Measured layer and n-gram sizes; KL from the Xylolabs table, 2026-12, *third party*.

| Repo | Layers GB | N-gram GB | KL vs BF16 (WikiText-2) / top-1 | Qwen4 4-bit kernels? | rel B/tok (*est.*) |
|---|---|---|---|---|---|
| `mlx-community/Qwen4-35B-A3B-4bit` (current) | 19.17 | 11.52 | **0.398 / 75.0 %** | yes | 1.0 |
| `Xylolabs/Qwen4-35B-A3B-MLX-4bit` | 22.21 | 11.52 | 0.054 / 90.4 % | **no** (mixed 4/5/8) | ≈1.16 (layer ratio) |
| `unsloth/Qwen4-35B-A3B-MLX-4bit` | not measured (total 34.90) | – | 0.055 / 90.5 % | no (mixed) | ≈1.15 |
| `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | 20.05 (+0.51 MTP) | 12.80 | 0.068 / 89.7 % | no (mixed) | ≈1.05 |
| `mlx-community/Qwen4-35B-A3B-6bit` / `Xylolabs/…-MLX-6bit` | 27.67 / 28.44 | 16.64 | – / 0.030 (93.2 %) | no | 1.44 |
| `mlx-community/Qwen4-35B-A3B-8bit` / `Xylolabs/…-MLX-8bit` | 36.14 / 36.50 | 21.76 | – / 0.027 (93.4 %) | no | 1.89 |

---

## 4. Family by family: what exists, and what fits

"Fits" means some MLX variant has 20–58 GB of **layer** weights. Sizes are measured layers unless marked "total".

| Family | What exists (2025–2026 open weights) | What fits 20–58 GB, and in what form |
|---|---|---|
| **Qwen** | Qwen4-35B-A3B (12/2026); Qwen3.8-Flash-Next 125B+51B n-gram / 6B (08/2026, Qwen Community License); Qwen3.8-27B dense; Qwen3.8-2.4T; Qwen3.6-35B-A3B and 27B; Qwen-AgentWorld-35B-A3B; Qwen3.5-397B/122B/35B/27B; Qwen3-Coder-Next 80B-A3B; Qwen3-Next-80B-A3B (2025-09); Qwen3-Coder-30B-A3B (2025) | Qwen4 6-bit 27.7 / 8-bit 36.1; Qwen3.6-35B-A3B 8-bit 35.75; Qwen3.8-27B 8-bit 25.88; Qwen3-Next and Coder-Next 4-bit 44.49, 5-bit 54.37; Qwen3.5-122B only at 2-bit (45.08) or 3-bit (55.67); Qwen3.8-Flash-Next only at 2-bit (47.1 + 32 GB n-gram) or as a 3-bit pruned REAP variant (35.6). The 4-bit is 77.8 GB: out. Qwen3-Coder-30B and Qwen3-30B-A3B at 8-bit: about 32 GB total. Qwen3.8-2.4T and 397B: out |
| **DeepSeek** | V4-Flash 284B/13B (2026-04) with 0731 and Vision-Exp updates; V4-Pro 1.6T; V4.1-Flash 552B; V3.2 685B; **no Lite, mini or new distill found** (deepseek-ai org listing and [web search](https://thenewstack.io/deepseek-v4-flash-open-weights/)); old R1-Distill-Qwen-32B and Llama-70B (2025-01) | R1-Distill-Qwen-32B 8-bit 33.16 (`qwen2`, loads); R1-Distill-Llama-70B 4-bit 38.51 (`llama`, loads), dense and slow; V4-Flash smallest MLX 96.5 GB total: out |
| **Kimi / Moonshot** | K3.1 Pro 2.8T, K3, K2.7-Code, K2.6, K2.5 (all ≈1T+); Kimi-Linear-48B-A3B (2025-10); Kimi-Dev-72B (2025-06, Qwen2.5 dense); Kimi-VL-A3B 16B; Moonlight-16B | Kimi-Linear 4-bit 27.22 (total 27.64), 5-bit 33.8 total, 6-bit 39.9 total, 8-bit 52.2 total: **not in Swift**. Kimi-Dev-72B 4-bit 39.50 (`qwen2`, loads, dense). Nothing else |
| **GLM / Zhipu** | GLM-5.3 / 5.3-Flash (320B / 18B active, 2026-08), 5.2, 5.1, 5; GLM-4.7-Flash 31B-A3B (2026-01); GLM-4.7 358B; GLM-4.6V 108B; GLM-4.5-Air 106B (2025-07); **no GLM-5 Air or small Flash** (zai-org listing) | GLM-4.7-Flash 8-bit 31.8 total (`glm4_moe_lite`, loads); GLM-4.5-Air 3-bit 46.8 total, 4-bit 60.1 total (`glm4_moe`, loads); GLM-5.3-Flash smallest MLX 148 GB: out |
| **Gemma** | Gemma 4: 31B dense, 26B-A4B, 12B, E4B, E2B (2026-03/04); DiffusionGemma 26B-A4B; MedGemma-2 26B-A4B; Gemma 3 27B; TranslateGemma 27B | Gemma 4 31B 8-bit 31.12, 6-bit 23.80; 26B-A4B 8-bit 26.03; DiffusionGemma 8-bit 26.03; Gemma 3 27B 8-bit ≈ 29 total. All load (`gemma4`, `gemma3`, `diffusion_gemma`) |
| **Mistral** | Small 4 119B MoE (2026-01, 6.5B active per AA); Medium 3.5 128B dense (2026-03, modified MIT: no rights above US$20M monthly revenue); Devstral 2 123B dense, Devstral Small 2 24B (2025-12); Magistral Small 1.2 24B; Ministral 3 14B/8B/3B; Mistral Small 3.2 24B; Voxtral 24B; Codestral: nothing new found | 24B line at 8-bit: 23.62 (`mistral3`, loads); Small 4 only at 2–3-bit (45.8–48.3 total; 4-bit 67.75): **`mistral4` not in Swift**; Medium 3.5 only at 2–3-bit (dense, very slow); Devstral 2 123B: 4-bit ≈ 69 GB, out |
| **Llama / Meta** | Llama 3.3 70B (2024); Llama 4 Scout 109B and Maverick; Meta's newer Muse Glimmer 30B (dense, 2026-08, Apache-2.0) and Muse Spark Open 816B | Llama 3.3 70B 4-bit 39.69 total, 6-bit 57.33 total; Muse Glimmer 8-bit 33.4 total, 6-bit 26.4 total (`muse_glimmer`, loads); Scout 4-bit 61.1 total: out |
| **Phi / Microsoft** | Phi-4 14B, Phi-4-reasoning(-vision) 15B; Fara1.5-27B, AesCode-32B (Qwen-based) | **Nothing native fits.** Phi at 8-bit is about 15 GB. AesCode-32B is a Qwen3-VL fine-tune |
| **Granite / IBM** | Granite 4.2 30B dense (2026-08), 4.1 30B; granite-switch-4.1-30b; 4.0-H-Small 32B-A9B | 4.2 30B 8-bit 30.23 (`granite`, loads); 4.0-H-Small 8-bit 33.79 (`granitemoehybrid`, loads) |
| **Nemotron / NVIDIA** | 3.5 Lightning 30B-A3B (2026-08); 3.5 Bolt 74B-A9B (2026-10); 3.5 Super VL 120B-A12B; 3 Nano Omni 30B; Cascade 2 30B; Labs Puzzle 75B; 3 Ultra 550B; Llama-3.3-Nemotron-Super-49B (2025) | Lightning 8-bit 33.6 total (`nemotron_h`, loads); Bolt 4-bit 43.3 total (`nemotron_h_puzzle` loads; official type is `nemotron_h_omni`); Super VL 3-bit 42.8 total; Super-49B 8-bit 50.75 (`nemotron-nas`: not in Swift) |
| **MiniMax** | M3.1-Flash 220B, M3 427B, M2.x 229B; H3 is a video model | **Nothing fits.** M2.5 4-bit is 128.7 GB; the REAP-pruned community variants are 2–3-bit |
| **Xiaomi MiMo** | V2.6-Flash 310B, V2.6-Pro 1T, V2.5; only small 7B MiMo otherwise | **Nothing fits** |
| **Tencent Hunyuan** | Hy4 774B; Hy4-flash 220B incl. 64B Engram / 12B active (2026-11); Hy3 299B; Hy-MT2/3 and Hy-Memory 30B-A3B (`hy_v3`); Hunyuan-A13B 80B (2025-06) | Hy4-flash 3.1-bit 49.8 total (+35.6 GB Engram GGUF), not in Swift or mlx-lm; 4-bit 132 GB; Hunyuan-A13B 4-bit 44.93, 5-bit 54.91 (`hunyuan_v1_moe`: not in Swift); Hy 30B-A3B 8-bit ≈ 32 (`hy_v3`: not in Swift) |
| **Baidu ERNIE** | ERNIE 5.5 Flash Preview 280–300B (2026-11); ERNIE 4.5 21B-A3B, VL-28B-A3B, 300B (2025) | ERNIE-4.5-21B-A3B 8-bit 22.91 (`ernie4_5_moe`: not in Swift); 5.5 Flash 2-bit 92.7: out |
| **Ling / InclusionAI** | Ling-3.2-air 124B / 5.5B (2026-11, MIT); Ling-3.2/3.1-flash 560B; Ling-3.0-flash 124B; Ling-2.6-flash 107B; LLaDA2.x (diffusion) | Ling-3.2-air only at 2.5–3-bit (39.9–57.6 total); Ling-2.6/3.0-flash 4-bit ≈ 60–65 (est.). None in Swift (`bailing_moe` v2 only) |
| **LFM / Liquid** | LFM2.5-24B-A2B (2026-10), LFM2-24B-A2B; LFM3 small only | 8-bit 25.21 (`lfm2_moe`, loads). Licence **LFM 1.0**: no commercial use above US$10M annual revenue |
| **Cohere** | Command A+ 218B (2026-05); North Mini Code 30B-A3B (2026-06); North-Small-Translate 218B; Command A 111B (2025) | North Mini Code 5–8-bit 21.8–32.7 (`cohere2_moe`: not in Swift or mlx-lm); Command A+ out |
| **Reka** | Reka Flash 3 / 3.1 21B (2025) | Only 4/6-bit community MLX repos (≈12–17 GB, single-digit downloads); 8-bit would be ≈ 22 GB (*estimate*); Swift support not checked |
| **AI21** | Jamba2 Mini 52B / 12B (2026-01, Apache-2.0); Jamba 1.7 Large 398B | Jamba2 Mini 4-bit 28.71, 6-bit 41.47, 8-bit 54.23 (`jamba`, loads) |
| **Apple** | SimpleSD-30B-instruct (`qwen3_moe`, 2026-03, **apple-amlr licence: research only**); otherwise only small models | 4-bit ≈ 17 GB (community MLX); 8-bit not found |
| **OpenAI** | gpt-oss-120b / 20b and the safeguard variants (2025-08). **No successor found** (openai org listing, [search](https://openai.com/index/introducing-gpt-oss/)) | 120b MXFP4 63.4 total: just over; HyperNova-60B (Multiverse, compressed 120b) 4-bit 31.0 (`gpt_oss`, loads) |
| **Inkling / Thinking Machines** | Inkling 2 Mini 26.4B (3.4B active, 5.4B effective, looped, 2026-11, Apache-2.0); Inkling 2 Small 594B; Inkling 952B | **Inkling 2 Mini is below the window**: its experts ship in NVFP4, so every MLX repo is 16.9–18.1 GB total. Loads in Swift (`inkling2_loop`) |
| **Found by the enumeration** | Recursive **flint** 40B-A2.5B (2026-10, Apache-2.0); poolside **Laguna XS 2.1** 33B-A3B and **Laguna S 2.1** 118B-A8B (OpenMDW); Aleph Alpha **Bienenelfe 1.1 / Kolibri 1.1** 75B-A3.44B; Ricursive **Ripple-65B** dense; Sber **GigaChat4-37B-A4B** (noncommercial); IFM K2-Horizon MoVA 36B-A4B; Nanbeige4.3-33B dense; Seed-OSS-36B; Olmo 3.1 32B; Trinity Mini 26B-A3B; Xing4.0-29B-A4B; G9v3-39A5B; Raon-1-mini 29B; TeleChat3-36B; IQuest-Coder 40B; JoyAI-LLM-Flash 49B; Marin-Snowball 67B-A2B; AliceAI-80B-A3B (base only); Apertus v1.5 70B; EuroLLM-22B; ALIA-40B; Luciole-23B | Sizes are in the next table |

---

## 5. Candidate table: base models with a variant whose layer weights fit 20–58 GB

The column "Swift" means the library registers the architecture; in every case except Qwen4 and Qwen3.8-Flash-Next the engine still needs new slicing code. In the "rel B/tok" column, 2–3-bit variants are flagged "last resort".

| Model | Publisher · date · licence | Total / active · type · layers | Best-fitting MLX repo (bits): layers GB | Swift (file) / mlx-lm | rel B/tok (*est.*) | Modal. | Independent benchmarks (AA v5.0.2 unless stated; read 2026-12-08) |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B at 6/8-bit | see §3 | see §3 | `Xylolabs/Qwen4-35B-A3B-MLX-6bit` 28.44 (+16.64 n-gram); `…-MLX-8bit` 36.50 (+21.76) | Yes (`Qwen4MoE.swift`) / no | 1.44 / 1.89, no fused kernels | T+I | Same as baseline; KL 0.030 / 0.027 (Xylolabs) |
| **Qwen3.8-Flash-Next** | Alibaba · 2026-08-26 · **Qwen Community License** (MaaS restriction; name display above 100M MAU) | 125B + 51B n-gram / 6B · MoE 512 experts · 48 layers | `mlx-community/Qwen3.8-Flash-Next-OptiQ-2bit` (mixed ≈3.1 bpw): 47.1 (+32 GB n-gram); `Litwein/…-REAP320-oQ3e…` (pruned) 35.59. **Last resort (2–3-bit)** | Yes (`Qwen4Exp.swift`, sliceable today) / yes | ≈1.4 | T+I | **II 28.5** · FC2 27.1 · TB4.1 24.2 · HLE-D 16.3 · AutoB 55.9 · Halluc. 46.8 % · Prog. 313.5 |
| Qwen3.6-35B-A3B | Alibaba · 2026-04-16 · Apache-2.0 | 36B / 3B · MoE · 40 | `mlx-community/Qwen3.6-35B-A3B-8bit` 35.75 | Yes (`Qwen35MoE.swift`) / yes | 1.89 | T+I | II n/a · TB4.1 0.0 · HLE-D 6.9 · AutoB 5.2 · Prog. 260.3 |
| Qwen3.8-27B | Alibaba · 2026-08-14 · Apache-2.0 | 27.8B dense · 64 | `mlx-community/Qwen3.8-27B-8bit` 25.88 | Yes (`Qwen35.swift`) / yes | **17** | T+I | II 20.1 · FC2 14.9 · TB4.1 5.6 · HLE-D 15.3 · AutoB 48.2 · Halluc. 28.6 % · Prog. 298.3 |
| Qwen3-Next-80B-A3B / Qwen3-Coder-Next | Alibaba · 2025-09 / 2026-02-03 · Apache-2.0 | 80B / 3B · hybrid linear-attention MoE 512 · 48 | `mlx-community/Qwen3-Coder-Next-4bit` 44.49; `…-5bit` 54.37 | Yes (`Qwen3Next.swift`) / yes | 1.0 / 1.22 | T | Coder-Next: TB4.1 0.0 · HLE-D 4.3 · AutoB 1.1 · Prog. 227.3; Next-80B (R) Prog. 225.4 |
| Qwen3.5-122B-A10B | Alibaba · 2026-02-24 · Apache-2.0 | 125B / 10B · MoE · 48 | `mlx-community/Qwen3.5-122B-A10B-OptiQ-2bit` 45.08; `scottlowry/…-oQ3e-mtp` 55.67. **Last resort** | Yes / yes | 2.3–2.6 | T+I | TB4.1 0.0 · HLE-D 7.3 · AutoB 5.5 · Prog. 261.4 |
| Nanbeige4.3-33B | Nanbeige · 2026-10-24 · Apache-2.0 | 33B dense · 52 | `a-gordo/Nanbeige4.3-33B-oQ8e` 32.65; `fcmeyer/…-MLX-8bit` 35.19 total | Yes (`llama`/`nanbeige`) / yes | **20.8** | T | II 20.4 · FC2 10.7 · **TB4.1 29.3** · HLE-D 6.9 · AutoB 53.1 · Halluc. 18.2 % · Prog. 299.0 |
| Gemma 4 26B-A4B | Google · 2026-04-02 · Apache-2.0 | 25.2B / 3.8B · MoE 128 · 30 | `mlx-community/gemma-4-26b-a4b-it-8bit` 26.03 | Yes (`Gemma4Text.swift`, VLM `Gemma4.swift`) / yes | 2.4 | T+I | II 4.0 · FC2 0 · TB4.1 0 · HLE-D 6.2 · Prog. 243.0; Text Arena #107 |
| Gemma 4 31B | Google · 2026-04-02 · Apache-2.0 | 30.7B dense · 60 | `mlx-community/gemma-4-31b-it-8bit` 31.12 | Yes / yes | 19.3 | T+I | II 4.4 · HLE-D 7.2 · Prog. 252.7; Text Arena #84 |
| GLM-4.7-Flash | Zhipu · 2026-01-19 · MIT | 31.2B / 3B · MoE 64 + 1 shared, MLA · 47 | `mlx-community/GLM-4.7-Flash-8bit` 31.8 total | Yes (`GLM4MOELite.swift`) / yes | 1.89 | T | Pre-v5 only: GPQA 58.1 · HLE 7.6 · TB-Hard 22.0 · Prog. 227.6; Text Arena #212 |
| GLM-4.5-Air | Zhipu · 2025-07-20 · MIT | 106B / 12B · MoE 128 · 46 + MTP | `mlx-community/GLM-4.5-Air-3bit` 46.8 total. **Last resort** | Yes (`GLM4MOE.swift`) / yes | 3.1 | T | Pre-v5: GPQA 73.3 · HLE 7.0 · Prog. 215.2 |
| Nemotron 3.5 Lightning 30B-A3B | NVIDIA · 2026-08 · OpenMDW-1.1 | 31.6B / 3.6B · Mamba-2 + attention MoE · 52 | `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-8bit` 33.6 total | Yes (`NemotronH.swift`) / yes | 2.3 | T | II 5.5 · FC2 0 · TB4.1 0.5 · HLE-D 4.5 · Prog. 230.6; Text Arena #226 |
| Nemotron 3.5 Bolt 74B-A9B | NVIDIA · 2026-10-15 · OpenMDW-1.1 | 74B / 9B · hybrid, heterogeneous experts · 88 | `rapid-mlx/…-Bolt-74B-A9B-MLX-4bit` 43.3 total (prior survey: 41.61 layers) | Yes as `nemotron_h_puzzle` / PR only | 3.0 | T+I | II n/a · TB4.1 0.0 · AutoB 15.5 · Prog. 265.5. Publisher claim: GPQA 88.8, HLE 28.7 |
| Nemotron 3.5 Super VL | NVIDIA · 2026-10 · OpenMDW-1.1 | 120B / 12B · 88 | `rapid-mlx/…-MLX-3bit` 42.75 total. **Last resort** | Yes (`nemotron_h`) / yes | 3.1 | T+I | II 13.6 · FC2 6.1 · TB4.1 0 · Prog. 282.1 |
| LFM2.5-24B-A2B | Liquid · 2026-10-12 · **LFM 1.0** (≤ US$10M revenue) | 24B / ≈2.3B · hybrid conv-attention MoE 64 · 40 | `LiquidAI/LFM2.5-24B-A2B-MLX-8bit` 25.21 | Yes (`LFM2MoE.swift`) / yes | 1.45 | T | LFM2 24B (previous version): GPQA 47.4 · HLE 4.2 · Prog. 151.9; 2.5 not on AA |
| Muse Glimmer 30B | Meta · 2026-08-10 · Apache-2.0 | 30B dense | `mlx-community/Muse-Glimmer-30B-8bit` 33.4 total | Yes (VLM `MuseGlimmer.swift`) / yes | 18.9 | T+I | II 6.3 · Prog. 267.7 |
| K2 Horizon MoVA 36B-A4B | IFM · 2026-09-03 · Apache-2.0 | 36B / 4B | `mlx-community/K2-Horizon-MoVA-36B-A4B-8bit` 38.44 | **No** / own `.py` | 2.5 | T | II 13.8 · FC2 4.5 · TB4.1 0 · Prog. 275.1 |
| **flint** | Recursive · 2026-10-21 (v1.1 2026-12-01) · Apache-2.0 | 39.8B / 2.5B · MoE 256 top-6 + shared · 49 (2 dense + 47 MoE) | `mlx-community/flint-oQ8e` 41.63; `lmstudio-community/flint-v1.1-MLX-6bit` 31.86; `nativ-community/flint-v1.1-5bit` 26.94 | **No** / yes (`flint`) | 1.57 (8-bit) · 1.20 (6-bit) · 1.02 (5-bit) | T | **Not on AA.** Publisher claims: SWE-bench Verified 74.2, SWE-bench Pro v2 89.7, Terminal-Bench 2.1 54.9 ([card](https://huggingface.co/RecursiveSI/flint)); "not independently reproduced" ([techjacksolutions](https://techjacksolutions.com/?p=99389)) |
| Laguna XS 2.1 | poolside · 2026-06/07 · OpenMDW-1.1 | 33B / 3B · MoE 256 top-8 · 40 | `mlx-community/Laguna-XS-2.1-8bit` 35.5 total; `-6bit` 27.2 total | **No** / yes (`laguna`) | 1.89 / 1.44 | T | Not on AA; publisher table only (SWE-bench Verified/Pro, TB 2.0) |
| Laguna S 2.1 | poolside · 2026-07-13 · OpenMDW-1.1 | 118B / ≈8B · 48 | `mlx-community/Laguna-S-2.1-oQ3e` 49.2 total. **Last resort** | **No** / yes | 2.1 | T | Not on AA |
| **Bienenelfe 1.1 (= Kolibri 1.1)** | Aleph Alpha (DE) · 2026-11-23 · Apache-2.0 | 75.1B / 3.44B · 2 dense + 48 MoE (384 top-6 + shared), sparse attention · 50 | `Xylolabs/Kolibri-1.1-MLX-4bit` **42.92**; `here-be-dragons-ai/Kolibri-1.1-MLX-3bit` 33.37 | **No** / no (repo ships `kolibri1_1.py`) | 1.15 (4-bit) · 0.89 (3-bit) | T | **Not on AA.** Publisher claim, own aggregate: 73.2 vs Qwen3.8-27B 77.2, Qwen3.6-35B-A3B 67.3, Qwen3.8-Flash-Next 80.1 ([card](https://huggingface.co/Aleph-Alpha/Bienenelfe-1.1)). Quantisation KL 0.049 at 4-bit (Xylolabs) |
| GigaChat4-37B-A4B | Sber · 2026-11-20 · **Noncommercial License 1.0** | 38B / 4B | `Xylolabs/GigaChat4-37B-A4B-MLX-8bit` 39.14 | **No** / no | 2.5 | T | Not on AA |
| Ripple-65B Preview | Ricursive · 2026-11-04 · Apache-2.0 | 65B dense · 80 | `frogggias/Ripple-65B-Preview-MLX-4bit` 35.86 | **Yes** (`Ricursive.swift`) / no | **21.7** | T | Not on AA. Publisher claims: GPQA 85.2, Terminal-Bench 2.1 80.5 |
| Kimi-Linear-48B-A3B | Moonshot · 2025-10-30 · MIT | 49B / 3B · linear attention · 27 | `mlx-community/Kimi-Linear-48B-A3B-Instruct-4bit` 27.22; 8-bit 52.2 total | **No** / yes | 1.0 (4-bit) | T | Pre-v5: GPQA 41.2 · HLE 2.5 · Prog. 175.5 |
| Mistral Small 4 | Mistral · 2026-01/03 · Apache-2.0 | 119B / 6.5B · MoE 128 top-4 · 36 | `exalandru/…-Mixed-3bit-MLX` 48.3 total (4-bit 67.75: out). **Last resort** | **No** (`mistral4` text) / yes | 1.7 | T+I | II 4.3 · Prog. 220.2 |
| Magistral Small 1.2 / Devstral Small 2 / Mistral Small 3.2 | Mistral · 2025-06 to 12 · Apache-2.0 | 24B dense · 40 | `lmstudio-community/Magistral-Small-2509-MLX-8bit` 23.62; `mlx-community/Devstral-Small-2-24B-Instruct-2512-8bit` 23.62 | Yes (`mistral3`) / yes | 15.1 | T+I | Magistral Prog. 202.4; Devstral Small 2 Prog. 186.7, GPQA 53.2 |
| Llama 3.3 70B / R1-Distill-Llama-70B / Kimi-Dev-72B | Meta (Llama 3.3 licence, 700M MAU clause) / DeepSeek MIT / Moonshot MIT | 70–72B dense · 80 | `mlx-community/Llama-3.3-70B-Instruct-4bit` 39.69 total; `…R1-Distill-Llama-70B-4bit` 38.51; `…Kimi-Dev-72B-4bit-DWQ` 39.50 | Yes (`llama`, `qwen2`) / yes | 23–24 | T | Llama 3.3: GPQA 49.8 · Prog. 164.4 |
| DeepSeek-R1-Distill-Qwen-32B | DeepSeek · 2025-01 · MIT | 32B dense · 64 | `mlx-community/DeepSeek-R1-Distill-Qwen-32B-MLX-8Bit` 33.16 | Yes (`qwen2`) / yes | 20.9 | T | Old; no v5 score |
| HyperNova-60B | Multiverse (ES) · 2026-01/05 · Apache-2.0 | 58.7B / 4.8B · `gpt_oss` · 32 | `ncls-p/HyperNova-60B-mlx-8Bit` (MXFP4) 31.03 | Yes (`GPTOSS.swift`) / yes | 1.5 | T | GPQA 73.3 · HLE 16.6 · TB4.1 0 · Prog. 225.0 |
| Granite 4.2 30B / 4.0-H-Small | IBM · 2026-08 / 2025-09 · Apache-2.0 | 30B dense · 64 / 32B-A9B hybrid | `lmstudio-community/granite-4.2-30b-MLX-8bit` 30.23; `platforms-aisg/granite-4.0-h-small-mlx-8Bit` 33.79 | Yes / yes | 18.9 / 5.7 | T | Granite 4.2: TB4.1 0 · HLE-D 4.3 · Prog. 227.8; 4.0-H-Small Prog. 153.2 |
| Jamba2 Mini | AI21 · 2026-01-06 · Apache-2.0 | 52B / 12B · Mamba + attention MoE 16 top-2 · 32 | `ncls-p/AI21-Jamba2-Mini-mlx-6Bit` 41.47; 8-bit 54.23 | Yes (`Jamba.swift`) / yes | 5.8 (6-bit) | T | Not on AA (Jamba 1.7 Mini: Prog. 115.4) |
| Trinity Mini | Arcee · 2025-12-01 · OpenMDW-1.1 | 26B / 3B · 32 | `mlx-community/Trinity-Mini-8bit` 26.89 | Yes (`AfMoE.swift`) / yes | 1.89 | T | Not on AA |
| North Mini Code | Cohere · 2026-06-05 · Apache-2.0 | 30.5B / 3B · 49 | `aaronmwelborn/North-Mini-Code-1.0-8bit` 32.70 | **No** / no | 1.89 | T | II 3.4 · Prog. 226.3 |
| ERNIE-4.5-21B-A3B | Baidu · 2025-06 · Apache-2.0 | 21.8B / 3B · 28 | `lmstudio-community/ERNIE-4.5-21B-A3B-MLX-8bit` 22.91 | **No** (dense only) / yes | 1.89 | T | No v5 score |
| Hunyuan-A13B | Tencent · 2025-06 · Tencent licence | 80B / 13B · 32 | `mlx-community/Hunyuan-A13B-Instruct-4bit` 44.93 | **No** (dense only) / yes | 4.3 | T | Not on AA |
| Ling-3.2-air | InclusionAI · 2026-11-23 · MIT | 124B / 5.5B · hybrid linear · 42 + MTP | `OsaurusAI/Ling-3.2-Air-JANGHT2.5` 39.9 total; `studio-rizi/Ling-3.2-Air-MLX-oQ3e` 55.83 layers. **Last resort** | **No** / partly (`bailing_moe_v3`, VL checkpoint uncertain) | 1.2–1.4 | T+I | II 23.4 · FC2 8.1 · **TB4.1 27.3** · HLE-D 10.6 · AutoB 60.8 · Prog. 307.4 |
| Tencent Hy4-flash | Tencent · 2026-11-16 · Tencent Hy licence | 220B incl. 64B Engram / 12B | `nace-ai/Hy4-flash-MLX-3.1bit` 49.8 total (+35.6 GB Engram GGUF). **Last resort** | **No** / no | ≈3.2 | T+I | II 24.3 · FC2 20.0 · TB4.1 17.2 · HLE-D 17.9 · **Halluc. 92.4 %** · Prog. 310.6 |
| Others in the window, all not in Swift | Seed-OSS-36B (ByteDance, Apache-2.0); TeleChat3-36B; IQuest-Coder-V1-40B (own licence); Xing4.0-29B-A4B; G9v3-39A5B; Raon-1-mini; JoyAI-LLM-Flash 49B (no licence on the card); Marin-Snowball-67B-A2B (OpenMDW, research); Olmo 3.1 32B (Swift **yes**, `olmo3`) | dense, or MoE with small A | Seed-OSS 8-bit 36.72; TeleChat3 8-bit 36.79; IQuest 8-bit 41.45; Xing 8-bit 30.39; G9v3 4-bit 22.23; Raon 8-bit 29.19; JoyAI 8-bit 52.0 total; Marin 4-bit 38.6 total; Olmo 3.1 32B 8-bit 33.16 | see left | Marin ≈0.67; G9v3 ≈1.67; dense ones ≈ 20–23 | T | G9v3: GPQA 80.5 · Prog. 255.5; Olmo 3.1 32B Think: Prog. 203.7; the others are not on AA |
| European dense options | EuroLLM-22B (EU consortium, 2025-11, Apache-2.0); ALIA-40B (BSC, Spain, 2026-05, Apache-2.0); Apertus v1.5 70B (Swiss AI, 2026-07, Apache-2.0); Luciole-23B (OpenLLM-France, 2026-07, Apache-2.0) | dense | EuroLLM `mlx-community/EuroLLM-22B-Instruct-2512-mlx-8bit` 22.38; ALIA `tonidurans/ALIA-40b-instruct-2605-mlx-q4` 20.39; Apertus `sbaechler/Apertus-v1.5-70B-FP6-mlx` 59.2 total (just over); Luciole only 4-bit, 12.18 (below) | EuroLLM, ALIA **yes** (`llama`); Apertus 1.5 **no** (`apertus1p5`); Luciole **no** (`nemotron`) | 13.5–35 | T | Only Apertus v1 70B is on AA: GPQA 27.2, Prog. 120.2 |

---

## 6. Plain answers

### (a) Models between the baseline and the giants: a bit bigger, 4 bits or more, loadable in Swift today
Layer sizes are measured unless marked "total".
- **Qwen4-35B-A3B, less compressed or quantised better:**
  - 6-bit: 27.7–28.4 GB;
  - 8-bit: 36.1–36.5 GB;
  - mixed 4-bit: 22.2 GB.
  - This is the only option that also runs in the engine without new slicing code.
- **Qwen3.6-35B-A3B** at 8-bit: 35.8 GB.
- **Qwen3-Next-80B-A3B and Qwen3-Coder-Next** at 4 or 5 bits: 44.5 or 54.4 GB.
- **Qwen3.8-27B** at 8-bit: 25.9 GB.
- **Nanbeige4.3-33B** at 8-bit: 32.7 GB.
- **Gemma 4:** 26B-A4B and 31B at 8-bit, 26.0 and 31.1 GB.
- **GLM-4.7-Flash** at 8-bit: about 31.8 GB total.
- **Nemotron 3.5:** Lightning at 8-bit (33.6 GB total) and Bolt at 4-bit (about 41.6 GB).
- **LFM2.5-24B-A2B** at 8-bit: 25.2 GB.
- **Muse Glimmer** at 8-bit: 33.4 GB total.
- **Granite:** 4.2 30B at 8-bit (30.2 GB) and 4.0-H-Small (33.8 GB).
- **Jamba2 Mini** at 4 or 6 bits: 28.7 or 41.5 GB.
- **Trinity Mini** at 8-bit: 26.9 GB.
- **HyperNova-60B** in MXFP4: 31.0 GB.
- **Ripple-65B** at 4-bit: 35.9 GB.
- **Dense models already listed in §5:**
  - Mistral 24B line at 8-bit: 23.6 GB;
  - Llama 3.3 70B, R1-Distill-Llama-70B and Kimi-Dev-72B at 4-bit: 38.5–39.7 GB;
  - R1-Distill-Qwen-32B and Olmo 3.1 32B at 8-bit: 33.2 GB each;
  - EuroLLM-22B at 8-bit: 22.4 GB;
  - ALIA-40B at 4-bit: 20.4 GB.

### (b) Which of them is likely smarter than the baseline, and by how much
- **On independent benchmarks: none of them.**
- With an AA II v5 score:
  - Nanbeige4.3-33B: 20.4 (−4.3);
  - Qwen3.8-27B: 20.1 (−4.6);
  - Lightning: 5.5;
  - Gemma 4: 4.0–4.4;
  - Mistral Small 4: 4.3.
- On single sub-scores:
  - **Nanbeige4.3-33B** beats the baseline on Terminal-Bench 4.1 (29.3 vs 21.2, +8.1) and hallucinates less (18.2 vs 20.4 %). It is far worse on FrontierCode-AA 2.0 (10.7 vs 16.1) and HLE-Diamond (6.9 vs 11.1).
  - **Qwen3.8-27B** beats the baseline on HLE-Diamond (15.3 vs 11.1, +4.2) and loses on Terminal-Bench (5.6 vs 21.2).
- AA "Prog." places the baseline at 299.7, Nanbeige at 299.0, Qwen3.8-27B at 298.3 and everything else in the list below 283.
- **The candidate most likely to be smarter in practice is the baseline with better quantisation.** The current repo's KL to BF16 is about 7× worse than other 4-bit conversions and 15× worse than the 8-bit (Xylolabs, third party). That is a fidelity measurement, not a benchmark; there are no task scores for the quantised variants.
- **If 2–3 bits are acceptable:**
  - **Qwen3.8-Flash-Next** beats the baseline on AA by +3.8 II (28.5 vs 24.7), +11.0 FrontierCode-AA 2.0, +3.0 Terminal-Bench 4.1 and +5.2 HLE-Diamond, but hallucinates more (46.8 vs 20.4 %). Those scores are for the full-precision model.
  - **Ling-3.2-air** is +6.1 on Terminal-Bench 4.1 but −1.3 II.

### (c) Which is likely faster
These are bytes-per-token estimates, not measurements.
- **Fewer bytes than the baseline:**
  - Marin-Snowball 4-bit (≈0.67);
  - flint 4-bit (≈0.83) or 5-bit (≈1.02);
  - Bienenelfe 1.1 3-bit (≈0.89).
  - **None of these loads in Swift.**
- **About equal:**
  - Qwen3-Next / Coder-Next 4-bit and Kimi-Linear 4-bit (≈1.0);
  - Bienenelfe 4-bit (≈1.15);
  - the mixed Qwen4 4-bit (≈1.16), which also loses the fused kernels.
- **Every loadable option at 6–8 bits reads more:**
  - LFM2.5 at 1.45;
  - Qwen4 at 1.44 (6-bit) or 1.89 (8-bit);
  - GLM-4.7-Flash and Qwen3.6 at 1.89;
  - Gemma 4 26B at 2.4.
- **Dense models read 13–24× the baseline's bytes**, so they are much slower.
- The baseline also has 4-bit-only Qwen4 kernels that no other candidate gets. Real gaps are likely larger than these ratios.

### (d) Which would need new slicing code
- **All of them, except Qwen4 (any conversion) and Qwen3.8-Flash-Next.** `Stage.swift:124` rejects every other `model_type`.
- **Library loads the architecture, but the engine still needs a Stage port:**
  - Qwen3.5, 3.6 and 3.8 (dense and MoE), Qwen3-Next;
  - Gemma 4;
  - GLM-4.7-Flash, GLM-4.5-Air;
  - Nemotron-H and Bolt (puzzle);
  - LFM2-MoE, Granite, Jamba, Trinity (`afmoe`), gpt-oss/HyperNova, Muse Glimmer;
  - Nanbeige, Llama, Mistral3, Olmo3, Ripple;
  - Inkling 2 (below the window).
- **Structurally harder to slice:**
  - Inkling 2: the middle 12 layers loop three times, so a split inside the loop crosses devices three times per token.
  - Nemotron-H and Jamba: Mamba state to carry.
  - Bolt: experts of unequal size per layer, so equal-layer splits are unbalanced.
  - Qwen3-Next / 3.5+: gated-delta state.
  - Qwen3.8-Flash-Next: like Qwen4, but with a 32 GB n-gram table.
- **Architecture missing from the Swift library altogether:** flint, Laguna, Bienenelfe/Kolibri, Kimi-Linear, Mistral Small 4, GigaChat4, Ling 3.x, Hy4-flash, Hunyuan-A13B, ERNIE-4.5 MoE, North (`cohere2_moe`), Seed-OSS, K2-Horizon, Apertus 1.5, Luciole, Nemotron-Super-49B, plus the long-tail types listed in §2.

### (e) Best French or European option
- **European: Bienenelfe 1.1** (Aleph Alpha, Heidelberg; formerly Kolibri 1.1, and `Aleph-Alpha/Kolibri-1.1` redirects to `Aleph-Alpha/Bienenelfe-1.1`).
  - Apache-2.0, 75B total / 3.44B active.
  - 42.9 GB of layer weights at 4-bit (33.4 GB at 3-bit). Quantisation KL at 4-bit is 0.049 (Xylolabs).
  - Speed is likely close to the baseline (≈1.15×, *estimate*).
  - It needs a full port: the library has no Kolibri code and the MLX repo ships `kolibri1_1.py`.
  - Its own aggregate places it below Qwen3.8-27B (73.2 vs 77.2, *publisher claim*), so it is probably below the baseline.
- **French:** the Mistral 24B dense line (Magistral Small 1.2, Devstral Small 2, Mistral Small 3.2) at 8-bit, 23.6 GB of layers.
  - It loads in Swift today (`mistral3`).
  - It is far weaker (AA Prog. 187–202 vs 299.7) and about 15× the bytes per token.
- **Mistral Small 4** at 3-bit (48.3 GB total) is weaker still on AA (II 4.3) and is not in Swift.
- **Luciole-23B** (OpenLLM-France) has only a 12 GB 4-bit MLX conversion and is not in Swift.
- **Other European options:** EuroLLM-22B (8-bit, 22.4 GB, loads), ALIA-40B (4-bit, 20.4 GB, loads) and HyperNova-60B (Multiverse, Spain; gpt-oss derived; 31 GB; loads). All are weak or slow.

---

## 7. Ranked shortlists

"Per device" assumes the layers are split evenly, plus embeddings or n-gram on the first device and lm_head on the last. Numbers are measured, except that splits are arithmetic.

### Pool ≈ 30 GB (three devices; layers should stay ≤ about 24 GB to leave room for KV cache)

1. **Qwen4-35B-A3B, better 4-bit conversion** (`Xylolabs/Qwen4-35B-A3B-MLX-4bit` or `unsloth/…-MLX-4bit`).
   - Size: 22.2 GB of layers, about 7.4 GB per device over three, plus 11.5 GB of n-gram tables on the first stage (same as today).
   - Gain: KL 0.054 vs 0.398.
   - Main risk: the gain rests on one third-party KL table, and the mixed precision (5-bit `down_proj`, 8-bit shared expert and hyper-connections) **disables the fused Qwen4 MoE and hyper-connection kernels**. It may well be slower than today.
   - Variant: re-quantise from BF16 to **uniform** 4-bit affine with a better method (DWQ/AWQ) to keep the kernels. This is an untested idea.
2. **Keep the baseline and verify it.**
   - Run a KL / top-1 check of `mlx-community/Qwen4-35B-A3B-4bit` against BF16 on one machine (the Mac with 36 GB can run the 4-bit; BF16 needs a reference elsewhere).
   - Main risk: none; it costs time only.
3. **LFM2.5-24B-A2B 8-bit** (`LiquidAI/LFM2.5-24B-A2B-MLX-8bit`).
   - Size: 25.2 GB, about 8.4 GB per device.
   - Speed: about 1.45× the bytes. The Swift library loads it.
   - Main risks: needs a Stage port; quality is far below the baseline (the LFM2 predecessor scores Prog. 151.9); the licence stops at US$10M revenue.
   - It is listed only as the "fast and loadable" fallback.

*Not recommended for 30 GB:*
- flint 5-bit (26.9 GB, ≈1.0× bytes) would be the most interesting fast option. It needs a new architecture port and has no independent benchmark.
- Qwen3.8-27B 8-bit and Nanbeige 8-bit are close on AA but 17–21× the bytes per token.

### Pool ≈ 58 GB (four devices, including the 36 GB MacBook Pro)

1. **Qwen4-35B-A3B at 6-bit** (`Xylolabs/Qwen4-35B-A3B-MLX-6bit`).
   - Size: 28.4 GB of layers, about 7.1 GB per device over four, plus 16.6 GB of n-gram tables on the first device (or 11.5 GB if the 4-bit tables are kept, through a custom conversion).
   - Quality: KL 0.030.
   - Main risk: about 1.44× the bytes per token and no 4-bit kernels, so maybe half the speed or worse. This is unmeasured.
   - **8-bit** (36.5 + 21.8 GB = 58 GB) only fits if the n-gram tables live on SSD or stay at 4-bit.
2. **Qwen3.8-Flash-Next, 2-bit mixed** (`mlx-community/Qwen3.8-Flash-Next-OptiQ-2bit`).
   - Size: 47.1 GB of layers, about 11.8 GB per device, plus a **32 GB n-gram table**.
   - It is the only candidate that is clearly smarter on AA (+3.8 II), and the engine already slices `qwen4_exp`.
   - Main risks: the 32 GB n-gram table does not fit in RAM beside the layers (it needs SSD paging); 2-bit quality loss is unmeasured; the licence is restrictive; and it hallucinates more.
3. **Bienenelfe 1.1, 4-bit** (`Xylolabs/Kolibri-1.1-MLX-4bit`).
   - Size: 42.9 GB, about 10.7 GB per device.
   - Speed: about 1.15× the bytes. It is the European option.
   - Main risks: a full architecture port (sparse attention, 384 experts); no independent score; probably below the baseline on its own publisher's chart.
4. **flint 8-bit** (`mlx-community/flint-oQ8e` or `lmstudio-community/flint-v1.1-MLX-8bit`).
   - Size: 41.6 GB, about 10.4 GB per device.
   - Speed: about 1.57× the bytes; 6-bit (31.9 GB) is about 1.2×. It is built for coding agents.
   - Main risks: an architecture port (`flint` exists in Python mlx-lm, so there is a reference) and only publisher benchmarks.
5. **Ling-3.2-air 3-bit** (`studio-rizi/Ling-3.2-Air-MLX-oQ3e`). *Last resort.*
   - Size: 55.8 GB of layers, about 14 GB per device, which is tight.
   - Quality: best Terminal-Bench 4.1 in range (27.3), AA II 23.4.
   - Main risks: a port (hybrid linear attention, VL checkpoint); a 3-bit loss that has not been measured.

---

## 8. What I could not verify
1. **The baseline's quantisation problem** rests on one table, by Xylolabs, an uploader of competing quants, measured with Python mlx-lm on CUDA/Metal. I did not reproduce it. The 4-bit/6-bit/8-bit task-level gap is not measured anywhere I found.
2. **No independent benchmark at all** exists for flint, Laguna XS/S 2.1, Bienenelfe/Kolibri 1.1, GigaChat4, Ripple-65B, Jamba2 Mini, Trinity Mini, Seed-OSS, LFM2.5, Raon, Xing, TeleChat3, IQuest, JoyAI or Marin. All their figures are publisher claims, and several of those use different harnesses or benchmark versions.
3. **AA "progressIndex"** is not documented on AA's methodology page, so I used it only as a hint. AA II v5 is missing for many older models; their pre-v5 sub-scores cannot be compared with v5.
4. **All AA and Arena figures are for full-precision, vendor-served models**, not the MLX quantisations.
5. **Layer sizes:** about 70 repos (marked "total") were sized from repo totals only, after Hugging Face rate-limited file downloads (HTTP 429). Among the 6,243 window repos, the size of anything not in the 225 header-measured or 72 tree-measured repos is an estimate from logical parameters × bits. That estimate is wrong for repos with natively FP4 experts (Inkling 2) and for a few with mis-reported parameter counts (GLM-5.3-Flash).
6. **Bytes per token** are first-order estimates. Active-parameter counts come from AA or model cards; for Raon-1-mini and JoyAI-LLM-Flash they are unverified, and for Laguna S (≈8B) and LFM2.5 (≈2.3B) they are approximate.
7. **Inkling 2 Mini's "effective active" 5.4B** (publisher) assumes looped weights are re-read every pass. Whether they stay cached in a chip's memory was not checked.
8. **Agent Arena and Text Arena:** the pages render client-side and refuse scripted downloads, so I have only the baseline's score (1,087) and a handful of ranks.
9. **Licences:**
   - Read in full: none.
   - Checked by excerpt: LFM 1.0 (US$10M revenue threshold), Mistral Medium 3.5 (US$20M monthly revenue cap), EXAONE (non-commercial), GigaChat4 (Noncommercial 1.0), apple-amlr (research only).
   - Taken from the HF tag only: the rest. JoyAI-LLM-Flash has no licence tag.
10. **Python mlx-lm loading** was checked by module name only; I did not test whether each MLX repo actually loads (for example Ling-3.2-air's VL checkpoint, or Bolt's `nemotron_h_omni`).
11. **The Reka Flash 3.1 architecture**, and whether Swift loads it, was not checked. EXAONE 4.5 33B has no MLX conversion found.
12. **The DeepSeek, GLM and gpt-oss "no small successor" findings** rest on the publishers' Hugging Face org listings and a web search on 2026-12-08. A release outside Hugging Face would be missed.
