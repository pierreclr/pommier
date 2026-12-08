# Second reference model: open-weight candidates with 20–50 GB of MLX layer weights

Survey date: 2026-12-08. All facts below were checked on the web or the Hugging Face / GitHub APIs on that day, unless marked *estimate* or *publisher claim*.

## How sizes were measured
- "Layer weights" means the bytes of the `model.layers.N.*` tensors. I read them from the safetensors headers of each MLX repo (HTTP range requests on `https://huggingface.co/<repo>/resolve/main/<file>`). Embeddings, lm_head, vision tower, MTP and n-gram/Engram lookup tables are counted separately. "Repo total" is the sum of `*.safetensors` sizes from `https://huggingface.co/api/models/<repo>/tree/main`.
- Calibration: `mlx-community/Qwen4-35B-A3B-4bit` has a repo total of 32.15 GB, made up of **19.17 GB of layer weights**, 11.52 GB of n-gram embedding tables, 0.89 GB vision, 0.29 GB embed and 0.29 GB lm_head. The layer figure matches the 19 GB the project measured, so the 20–50 GB window is applied to layer weights, not to repo totals.
- **Bytes read per token** (*estimate*) = active parameters × average bits ÷ 8. The baseline reads about 1.7 GB per token (3B active at roughly 4.5 bits per weight, scales included). This is a first-order proxy only. It ignores KV cache, routing imbalance and the number of network hops.

## Benchmark scale used
- **Artificial Analysis Intelligence Index v5.0.2** (AA II). Since the v5 change, most of the index runs on private test sets and open-weight scores dropped sharply ([Cybernews](https://cybernews.com/ai-news/artificial-analysis-leaderboard-update-open-weight-ai-ranking-hit/)). On this scale gpt-oss-120b scores 4 and the best open model with published weights is around 32, so these numbers cannot be compared with pre-v5 figures.
- SWE-bench Verified, Aider polyglot and LiveBench: I found no current (late-2026) figures for any candidate. Publishers now report other benchmarks (DeepSWE, SWE-bench Pro, Terminal-Bench 4.1).
- LMArena: I could not reach a current snapshot.
- All AA and publisher figures are for full-precision or vendor-served models, **not** the 4-bit (or lower) MLX weights.

### Baseline: Qwen4-35B-A3B on AA v5.0.2
Source: [AA model page](https://artificialanalysis.ai/models/qwen4-35b-a3b), read 2026-12-08.

| Metric | Score |
|---|---|
| AA II | **25** |
| FrontierCode-AA 2.0 | 16.1 % |
| Terminal-Bench 4.1 | 21.2 % |
| HLE-Diamond | 11.1 % |
| AutomationBench-AA | 57.9 % |
| AA-Omniscience accuracy | 18.9 % |
| AA-Omniscience non-hallucination | 79.6 % |
| CritPt v2 (hard subset) | 13.5 % |
| GDP.pdf | 15.6 % |
| AA-Briefcase | 1485 Elo |

Publisher claims ([model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)): DeepSWE 61.8, GPQA Diamond 86.9, Terminal-Bench 4.1 21.2.

---

## Ranked shortlist

The window holds no clearly **faster** model. Every MoE in it activates at least 3B parameters per token. The only 3B-active models in the window are Qwen3-Next-80B-A3B and Qwen3-Coder-Next. They read about the same number of bytes per token as the baseline and are much weaker on AA. So the shortlist is about being **smarter**, ideally without getting much slower.

1. **Qwen3.8-Flash-Next, `mlx-community/Qwen3.8-Flash-Next-OptiQ-2bit` (47.1 GB of layers)**
   - Smarter than the baseline by 3 AA II points (28 vs 25), by 11 points on FrontierCode-AA (27.1 vs 16.1 %), by 3 on Terminal-Bench 4.1 (24.2 vs 21.2 %) and by 5 on HLE-Diamond (16.3 vs 11.1 %).
   - It has 6B active parameters but only about 3 bits per weight on average, so it should read about 2.3 GB per token (*estimate*), roughly 1.35 times the baseline.
   - It uses the same architecture family as Qwen4: n-gram tables, hyper-connections and MTP. The project already handles these.
   - Caveats: it is a low-bit mixed quant (quality loss not measured anywhere I found), it needs a 32 GB n-gram table on disk, and the Qwen Community License is more restrictive than Apache 2.0.
2. **Ling-3.2-air (InclusionAI, MIT), for example `hermitdave/Ling-3.2-air-MLX-RCO-2.75bpw` (43.1 GB of layers)**
   - Lower AA II than the baseline (23 vs 25), but better on agentic tasks: Terminal-Bench 4.1 27.3 vs 21.2 %, AutomationBench 60.8 vs 57.9 %, CritPt 28.0 vs 13.5 %. Much worse on FrontierCode-AA (8.1 vs 16.1 %).
   - 5.5B active at about 2.75 bits per weight gives about 1.9 GB per token (*estimate*), close to the baseline.
   - Pick it only if terminal or agent work matters more than coding. It has the most permissive licence on this list.
3. **Qwen4-35B-A3B at 8 bits, `mlx-community/Qwen4-35B-A3B-8bit` (36.1 GB of layers, plus 21.8 GB of n-gram tables)**
   - The same model with less quantisation loss, and no new integration work.
   - Expect about 1.9 times the bytes per token, so roughly half the speed (*estimate*).
   - No benchmark measures the 4-bit versus 8-bit gap.
4. **NVIDIA Nemotron 3.5 Bolt 74B-A9B, 4-bit (`rapid-mlx/…-MLX-4bit`, 41.6 GB of layers)**
   - Strong publisher claims: GPQA 88.8, HLE 28.7, Terminal-Bench 2.1 53.9, from NVIDIA's own table.
   - The independent data is poor or missing: no AA II; AA shows Terminal-Bench 4.1 at 0.0 % and AutomationBench at 15.5 %.
   - With 9B active it reads about 3 times the bytes per token (*estimate*).
   - It has 88 hybrid Mamba/attention layers whose expert counts differ from layer to layer, so equal-layer splits will be unbalanced.
   - mlx-swift-lm supports it; Python mlx-lm only through an open PR.
   - Include it only as a "test the claims" candidate.

Not shortlisted but worth knowing:
- **Tencent Hy4-flash** at 3.1 bits (48.9 GB of layers): AA II 24, a hallucination rate of about 92 % on AA-Omniscience, 12B active, and no upstream MLX support.
- **Qwen3.5-122B-A10B**, 2-bit (45.1 GB of layers): no AA II and weak AA sub-scores.

### Important caveat on the baseline itself
Upstream support for the baseline is not merged yet:
- Python **mlx-lm** `main` has no `qwen4_moe` model ([PR #2140 "Add Qwen4 MoE"](https://github.com/ml-explore/mlx-lm/pull/2140) is open, created 2026-12-04).
- **mlx-swift-lm** `main` has no Qwen4 MoE either ([PR #870](https://github.com/ml-explore/mlx-swift-lm/pull/870) is open; #871 was closed without being merged).

The project presumably runs a branch. By contrast, `qwen4_exp` (Qwen3.8-Flash-Next) **is** merged in mlx-lm ([PR #1788](https://github.com/ml-explore/mlx-lm/pull/1788), merged 2026-11-16) and in mlx-swift-lm (`Qwen4Exp.swift`, `qwen4_exp` registered in `LLMModelFactory.swift`).

---

## Full table

Notes on the columns:
- **Layers (GB)**: layer weights only, measured from safetensors headers.
- **Repo total**: from the HF tree API.
- **B/tok**: estimated bytes read per token, relative to the baseline.
- Support was checked on 2026-12-08 against [mlx-lm `mlx_lm/models/`](https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models) plus the `MODEL_REMAPPING` table in `utils.py`, and against [mlx-swift-lm `LLMModelFactory.swift`](https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXLLM/LLMModelFactory.swift).

### Models inside, or at the edge of, the window

| Model | Publisher, date, licence | Total / active, layers | MLX repo (bits) | Layers GB / repo total | B/tok | mlx-lm / mlx-swift-lm | Split complications | Benchmarks (source, date) |
|---|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (baseline) | Alibaba, 2026-12-04, Apache-2.0 | 35B (+20B n-gram, +2B MTP) / 3B; 40 layers, 256 experts, 8+1 active | `mlx-community/Qwen4-35B-A3B-4bit` (4) | 19.17 / 32.15 | 1.0× | **Not in main** (PR #2140 open) / **not in main** (PR #870 open) | n-gram tables (11.5 GB at 4-bit) on layer 1/2; hyper-connections (`hc_count 4`); 1 MTP layer (in the `-mtp` repos); vision tower; hybrid linear/full attention (3:1) | AA II 25 and sub-scores above ([AA](https://artificialanalysis.ai/models/qwen4-35b-a3b), 12/2026) |
| Qwen4-35B-A3B 8-bit | same | same | `mlx-community/Qwen4-35B-A3B-8bit` (8) | 36.14 / 59.88 | ~1.9× | same | same; n-gram tables 21.8 GB | same model; no benchmark of the quantisation gap |
| **Qwen3.8-Flash-Next** | Alibaba, Aug 2026 (AA: 2026-08-26), **Qwen Community License 1.0**: separate licence needed before commercial use for "Model as a Service" or "AI Work Assistant" businesses; model-name display above 100M MAU or US$20M per month | 125B main (+51B n-gram, +4B MTP; AA lists 176B) / 6B; 48 layers, 512 experts, 10+1 active | `mlx-community/Qwen3.8-Flash-Next-OptiQ-2bit` (mixed, ~3.1 bpw avg, *estimate*) | **47.14** / 80.76 | ~1.35× | **Yes** (`qwen4_exp`, merged 2026-11-16) / **Yes** (`Qwen4Exp.swift`) | n-gram tables **32 GB** (same at 2-bit and 4-bit); hyper-connections; MTP; vision tower | AA II **28**; FrontierCode 27.1 %; Terminal-Bench 4.1 24.2 %; HLE-Diamond 16.3 %; AutomationBench 55.9 %; Omniscience acc. 23.5 % / non-halluc. 53.2 % ([AA](https://artificialanalysis.ai/models/qwen3-8-flash-next), 12/2026). Publisher claims: DeepSWE 58.7, SWE-bench Pro 62.5, GPQA 91.7, HLE 35.9, LiveCodeBench v6 91.9 ([card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)) |
| Qwen3.8-Flash-Next 4-bit | same | same | `mlx-community/Qwen3.8-Flash-Next-4bit` | 77.82 / 111.52 | ~1.9× | same | same | **Outside the window** (78 GB of layers) |
| **Ling-3.2-air** | InclusionAI, 2026-11-23, **MIT** | 124B / 5.5B (AA); 42 layers + 1 MTP, 512 experts, 8 active | `hermitdave/Ling-3.2-air-MLX-RCO-2.75bpw` (2.75); `OsaurusAI/Ling-3.2-Air-JANGHT2.5` (2.5, 39.92 GB total, layers not measured); `studio-rizi/Ling-3.2-Air-MLX-oQ3e` (3-bit, 55.83 GB layers, over the window) | 43.12 / 43.97 | ~1.1× | Partly: `bailing_hybrid` exists and is remapped to `bailing_moe_v3` for `BailingMoeV3ForCausalLM`, but the official checkpoint is `BailingMoeV3VLForConditionalGeneration`; whether the VL checkpoint loads directly is **unknown** / **No** (`bailing_moe` v2 only) | hybrid linear attention (`A_log`); MTP layer stored as layer index 42; vision tower in the official and VL repos | AA II 23; FrontierCode 8.1 %; Terminal-Bench 4.1 **27.3 %**; HLE-Diamond 10.6 %; AutomationBench 60.8 %; CritPt 28.0 %; Omniscience 24.0 % / 50.7 % ([AA](https://artificialanalysis.ai/models/ling-3-2-air), 12/2026) |
| **Nemotron 3.5 Bolt 74B-A9B** | NVIDIA, 2026-10-15, OpenMDW-1.1 (card: "ready for commercial or non-commercial use") | 74B / 9B; 88 layers (from the MLX header), hybrid Mamba-2/attention "LatentMoE", expert count varies per layer, top-9 | `rapid-mlx/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-MLX-4bit` (4); `nativ-community/…-4bit` 43.15 GB; `rapid-mlx/…-MLX-3bit` 31.65 GB | 41.61 / 43.26 | ~3× | **No in main** (PR #1982 open) / **Yes** (`nemotron_h_puzzle`) | layers of unequal size (heterogeneous experts); Mamba state cache; C-RADIO vision encoder on the official checkpoint; DFlash drafter is separate | AA II **N/A**; AA Terminal-Bench 4.1 0.0 %, AutomationBench 15.5 %, SciCode 39.7 %, AA-LCR 69.7 % ([AA](https://artificialanalysis.ai/models/nemotron-3-5-bolt-74b-a9b), 12/2026). Publisher claims: GPQA 88.8, HLE 28.7, Terminal-Bench 2.1 53.9, SciCode 44.5 ([card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16)) |
| Nemotron 3.5 Super VL 120B-A12B | NVIDIA, Oct 2026 (HF 2026-10-12), licence "other" on HF (not checked further) | 120B / 12B; 88 layers, 512 experts, top-22 | `rapid-mlx/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MLX-3bit` (3) | 41.10 / 42.75 | ~3× | Yes (`nemotron_h`) / Yes (`nemotron_h`) | Mamba hybrid; vision | AA II **14** ([AA open-source page](https://artificialanalysis.ai/models/open-source), 12/2026): weaker than the baseline |
| **Tencent Hy4-flash** | Tencent, AA: 2026-11-16, **Tencent Hy License**: worldwide grant, but a separate licence is needed for MaaS above US$50M revenue or 100M MAU; no territorial exclusion found | 220B incl. 64B Engram (155.5B excluding Engram, ViT and drafter) / 12B; 42 layers, 512 experts, 16+1 active | `nace-ai/Hy4-flash-MLX-3.1bit` (3.1) | 48.92 / 49.81 (+35.6 GB `engram-iq4nl.gguf` outside safetensors) | ~3× | **No** (`hy_v4_flash` absent; the repo ships its own `hy_v4_flash.py`) / **No** | Engram hash tables at layers 1/11/21/31 (stored as GGUF); 4-stream hyper-connections; DFly2 drafter; vision | AA II 24; FrontierCode 20.0 %; Terminal-Bench 4.1 17.2 %; HLE-Diamond 17.9 %; Omniscience acc. 35.2 % but non-hallucination **7.6 %** ([AA](https://artificialanalysis.ai/models/tencent-hy4-flash), 12/2026) |
| Qwen3.5-122B-A10B | Alibaba, 2026-02-24, Apache-2.0 | 125B (AA) / 10B; 48 layers, 256 experts, 8 active, 1 MTP | `mlx-community/Qwen3.5-122B-A10B-OptiQ-2bit` (mixed) | 45.08 / 46.84 (4-bit repo total: 69.59) | ~2.2× | Yes (`qwen3_5_moe` → `qwen3_5`) / Yes | MTP; vision | AA II N/A; Terminal-Bench 4.1 0.0 %, AutomationBench 5.5 %, HLE-Diamond 7.3 % ([AA](https://artificialanalysis.ai/models/qwen3-5-122b-a10b), 12/2026) |
| Mistral Small 4 (119B, 2603) | Mistral, HF 2026-01-23 (repo name 2603), Apache-2.0 | 119B / active **not verified**; 36 layers, 128 experts, 4 active | `exalandru/Mistral-Small-4-119B-2603-Mixed-3bit-MLX`; `mlx-community/…-OptiQ-2bit` 45.80 GB total; `-4bit` 67.75 (out) | 46.58 / 48.31 | unknown | Yes (`mistral4`) / unknown (only `mistral3` registered; the text model type is `mistral4`) | vision tower | AA II 4 (from the [AA leaderboard page](https://artificialanalysis.ai/leaderboards/models) extraction; not confirmed on the model page) |
| Qwen3-Coder-Next | Alibaba, 2026-02-03, Apache-2.0 | 79.7B / 3B; 48 layers, 512 experts, 10 active | `mlx-community/Qwen3-Coder-Next-4bit` | ≈44.5 (same shapes as Qwen3-Next) / 44.84 | ~1.0× | Yes (`qwen3_next`) / Yes | hybrid linear attention | AA II N/A; Terminal-Bench 4.1 0.0 %, AutomationBench 1.1 %, HLE-Diamond 4.3 % ([AA](https://artificialanalysis.ai/models/qwen3-coder-next), 12/2026) |
| Qwen3-Next-80B-A3B (Instruct / Thinking) | Alibaba, 2025-09, Apache-2.0 | 80B / 3B; 48 layers, 512 experts, 10 active | `mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit`, `…-Thinking-4bit` | 44.49 / 44.84 | ~1.0× | Yes / Yes | hybrid linear attention | No AA II found; ranked below Qwen4-35B on AA's "Progress Index" (225 vs 300, [AA medium page](https://artificialanalysis.ai/models/open-source/medium)) |
| HyperNova 60B | Multiverse Computing (compressed from gpt-oss-120b), 2026 (MLX repos from 2026-01-04); licence not checked | 58.7B / 4.8B (AA); 32 layers, 80 experts, 4 active | `ncls-p/HyperNova-60B-mlx-4Bit` | 30.61 / 31.26 | ~1.6× | Yes (`gpt_oss`) / Yes | none special | AA II not found; AA Progress Index 225 ([AA medium page](https://artificialanalysis.ai/models/open-source/medium)); parent gpt-oss-120b scores AA II 4 |
| GLM-4.5-Air | Zhipu (zai-org), 2025-07-20, MIT | 110.5B on HF; active **not verified**; 46 layers, 128 experts, 8 active, 1 MTP | `mlx-community/GLM-4.5-Air-3bit` | ≈46 (layers not measured) / 46.79 | unknown | Yes (`glm4_moe`) / Yes | MTP layer | no v5 figures found; old (2025) |
| Kimi-Linear-48B-A3B | Moonshot, 2025-10-30, MIT | 48B / 3B (from the name) | `mlx-community/Kimi-Linear-48B-A3B-Instruct-4bit` | layers not measured / 27.64 | ~1.0× | Yes (`kimi_linear`) / unknown (not registered) | linear attention | no v5 figures found |
| K2 Horizon MoVA 36B-A4B | IFM, 2026-09-01, Apache-2.0 | 36B / 4B | `mlx-community/K2-Horizon-MoVA-36B-A4B-4bit` / `-8bit` | not measured / 26.40 (4-bit), 39.80 (8-bit) | ~1.3× (4-bit) | unknown / unknown | unknown | AA II 14 ([AA leaderboard](https://artificialanalysis.ai/leaderboards/models)) |
| Dense ~30B at 8-bit: Qwen3.8-27B, Nanbeige4.3-33B, Gemma 4 31B, Muse Glimmer 30B (Meta) | Alibaba 2026-08-14, Apache-2.0; Nanbeige 2026-10, Apache-2.0; Google 2026-04, Apache-2.0; Meta 2026-08, Apache-2.0 | dense 27–33B; 64 / 52 / 60 / ? layers | `mlx-community/Qwen3.8-27B-8bit` 29.50; `fcmeyer/Nanbeige4.3-33B-MLX-8bit` 35.19; `mlx-community/gemma-4-31b-it-8bit` 33.76; `mlx-community/Muse-Glimmer-30B-8bit` 33.38 (repo totals) | ≈ repo total | **~17–20×** | Yes for all four (`qwen3_5`, `nanbeige`/llama, `gemma4`, `muse_glimmer`) / Yes (Qwen35, Nanbeige, Gemma4, MuseGlimmer VLM) | dense; Gemma 4 and Muse have vision | AA II: Qwen3.8-27B **20** ([AA](https://artificialanalysis.ai/models/qwen3-8-27b)); Nanbeige4.3-33B 20; Gemma 4 31B 4; Muse Glimmer 6 ([AA leaderboard](https://artificialanalysis.ai/leaderboards/models)). All are below the baseline and much slower |
| Llama 3.3 70B Instruct | Meta, 2024-12, Llama 3.3 Community Licence (restrictive: 700M MAU clause, acceptable-use policy) | 70B dense; 80 layers | `mlx-community/Llama-3.3-70B-Instruct-4bit` | ≈39 / 39.69 | **~23×** | Yes / Yes | none | outdated; no v5 figures found |

### Excluded (do not fit the window, or no variant does)
- **DeepSeek V4-Flash**: 284B total / 13B active, MIT ([NVIDIA card](https://build.nvidia.com/deepseek-ai/deepseek-v4-flash/modelcard), [Raschka](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-flash/)). NVIDIA lists the 0731 update at 304B, a discrepancy I did not resolve. The smallest MLX conversion, `DeepSeek-V4-Flash-2bit-DQ`, is 96.5 GB; at 4-bit it is 151.5 GB.
- **DeepSeek V4.1 Flash**: 552B / 16B (AA). `DeepSeek-V4.1-Flash-MLX-2bit` is 238.8 GB and the 4-bit is 552.9 GB. No variant fits.
- **gpt-oss-120b**: 117B / 5.1B, Apache-2.0, AA II 4 ([AA](https://artificialanalysis.ai/models/gpt-oss-120b)). Native MXFP4 MLX repos are 62.3–65.8 GB. It does not fit, is weak on v5, and I found no successor.
- **GLM-5.3-Flash** (AA II 28): 204 GB at 4-bit. **MiniMax-M3.1-Flash** (AA II 29): 248 GB at 4-bit, 186 GB at 3-bit. **MiMo-V2.6-Flash** (AA II 27): 174 GB at 4-bit. All far too large.
- **Kimi K2.x / K3 / K3.1 Pro**: 1T+ total parameters (K3.1 Pro: 2.8T per AA). Out. Cybernews reports K3.1 Pro weights are not even released.
- **Mistral Medium 3.5**: 128B dense, 78 GB at 4-bit, and slow because it is dense. **Mistral Large 4**: 1.1T. Out.
- **Llama 4 Scout**: 61.1 GB at 4-bit. **Llama 4 Maverick**: larger. Out.
- **Nemotron 3 Super 120B** (v3): 68 GB at 4-bit; superseded by 3.5 Super VL, which is in the table at 3-bit.
- **Qwen3.6-35B-A3B and Qwen3.5-35B-A3B**: same size class as the baseline and weaker. **Inkling 2 Mini** (17.3 GB at 4-bit, AA II 20), **GLM-4.7-Flash** (16.9 GB) and **Gemma 4 31B at 4-bit** (18.4 GB) are below the window.
- **Inkling 2 Small** (594B), **Tencent Hy4** (774B), **Ling 3.2 Flash** (560B), **Amazon Ergo** (1.1T), **Beam 1.0** (501B): all far over 50 GB.

---

## What I could not verify
1. **Quality loss at low bit-widths.** I found no measurements of the quality loss of `Qwen3.8-Flash-Next-OptiQ-2bit`, the Ling-3.2-air 2.5–2.75 bpw quants, or Qwen3.5-122B 2-bit. Rankings 1 and 2 rest on full-precision AA scores and could drop materially after quantisation. Test them locally (for example an mlx-lm perplexity or eval run) before committing.
2. **Bytes per token and speed** are first-order estimates (active × bits). They are not measurements on the cluster.
3. **SWE-bench Verified, Aider polyglot, LiveBench and LMArena.** I found no current (late-2026) figures for any candidate; AA v5.0.2 is the only independent source used. AA pages give no per-figure date beyond "Updated"; I read them on 2026-12-08.
4. **Nemotron 3.5 Bolt's AA sub-scores** (Terminal-Bench 0.0 %, no AA II) contradict NVIDIA's own figures. This could be an evaluation or configuration problem at AA; unresolved.
5. **AA II for Mistral Small 4 and Gemma 4 31B (both 4), Nanbeige (20), Muse Glimmer (6) and K2 Horizon MoVA (14)** came from a text extraction of the AA leaderboard page, not from each model's own page.
6. **Active-parameter counts for Mistral Small 4 and GLM-4.5-Air**, and the layer count for Muse Glimmer, were not verified, so the cells are left blank or marked unknown.
7. **Whether mlx-lm loads the official Ling-3.2-air VL checkpoint** (`BailingMoeV3VLForConditionalGeneration`) directly. The text remap only covers `BailingMoeV3ForCausalLM`. Third-party MLX conversions exist, but I did not check which code they need.
8. **mlx-swift-lm support for Mistral 4 and Kimi-Linear** is unknown. Neither model type is registered in `LLMModelFactory.swift`.
9. **Licences:** the HF tag "other" for Nemotron 3.5 Super VL was not read in full. OpenMDW-1.1 (Bolt) was summarised from the model card, not read in full.
10. **Qwen3.8-Flash-Next total parameters** differ between sources: 125B main + 51B n-gram + 4B MTP on the card, 176B on AA, 180B in HF safetensors metadata. They are consistent once the components are counted separately.
11. **Release date of Qwen3-Next-80B-A3B** is taken from HF repo creation (2025-09-09), not from an announcement.
