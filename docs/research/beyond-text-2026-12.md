# Beyond language models: which open-weight models suit layer-wise memory pooling on Apple silicon (state at 2026-12-08)

All facts below come from web sources consulted on 2026-12-08 (listed per section). Anything computed is marked **est.**; anything I could not confirm at a primary source is flagged.

## 0. Method, formulas and assumptions

- Activation crossing one cut, per forward pass: **S = T × d × b** (T tokens in flight, d hidden width at the cut, b bytes per element; b = 2 for bf16/fp16).
- Network time per hop per pass (assumptions from the brief): **cable = 1 ms + 8·S / 1 Gbit/s**, **Wi-Fi = 20 ms + 8·S / 100 Mbit/s**. (1 Gbit/s is pessimistic for Thunderbolt. Apple now ships RDMA over Thunderbolt 5 in macOS 26.2+, but only between Macs with TB5 ports.)
- Weight read time per pass = bytes of weights touched / 150 GB/s. The base M5 is 153 GB/s ([Apple ML research](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)).
- Compute time per pass (**est.**) ≈ 2 × active params × T / F_eff, plus attention ≈ 4·T²·d·layers. I take **F_eff ≈ 11.5 TFLOPS** for a base M5. This is a lower bound derived from Apple's claim of a TTFT under 10 s for a dense 14B model on a 4,096-token prompt: 2·14e9·4096 = 1.15e14 FLOP in under 10 s. Pre-M5 chips are about 3.5–4× slower on compute-bound work, per the same Apple page: a 3.3–4.1× TTFT gain and "more than 3.8×" for FLUX-dev 1024² on M5 vs M4.
- The key distinction that runs through the whole report:
  - **LLM decode (today's case):** T = 1, so the pass is bound by bandwidth, and the network hop (16 KiB) costs roughly one weight read.
  - **Diffusion (image and video):** T = thousands to tens of thousands, so the pass is bound by compute. Hops are 30 MB to 800 MB, yet still small next to compute time (seconds to minutes per step). Pooling memory makes these models *possible*. It does not make them fast, and a plain sequential pipeline brings no speed-up.

Baseline for comparison (the working case): 35B-A3B MoE, 16 KiB/hop → cable 1.13 ms, Wi-Fi 21.3 ms. Weights read about 1.5–1.7 GB at 4-bit → about 11 ms per token on 150 GB/s.

---

## (a) Top 5 non-LLM candidates, ranked

### 1. Large mixture-of-experts vision-language and omni models (the "thinker" pooled, encoders and speech decoder kept local)
Examples:
- **Qwen3-Omni-30B-A3B** (Alibaba, Apache 2.0). Thinker 30B-A3B MoE, talker 3B-A0.3B MoE, MTP 80M, code2wav 200M, audio encoder 650M, SigLIP2 vision encoder 540M. Codec at 12.5 Hz; first audio packet in 234 ms ([paper](https://arxiv.org/html/2509.17765v1), [card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)).
- Larger open multimodal MoEs of late 2026: **Nemotron 3.5 Super VL** 120B-A12B (Oct 15), **MiniCPM-V 4.7** 35B-A3B (Oct 15), **Muse Spark Open** 816B-A42B (Meta, Oct 15, restrictive licence), **Hy4** 770B-A49B (Tencent, Nov 20), **Kimi K3.1 Pro** 2.8T-A104B (Nov 5), Qwen3.5-397B-A17B ([ThursdAI Oct](https://thursdai.news/releases/2026-10), [Nov](https://thursdai.news/releases/2026-11)).

**Why it fits.** The decoder is literally the LLM that already works: per-token traffic of 2–16 KiB, the same MoE sparsity, the same KV-cache-per-device layout. The vision and audio encoders (≤1B) run once per input on the first device. An image prefill of about 1,000 vision tokens at d = 4096 crosses once: 8.4 MB → about 68 ms on cable, 0.7 s on Wi-Fi. For speech output the talker and vocoder sit on the last device. They need only a few thinker text tokens per second to keep pace with speech, so even a Wi-Fi hop (about 21 ms per token) fits within the 80 ms codec frame budget.

**Main obstacle.** MLX coverage. mlx-vlm 0.8.1 (2026-11-23) handles many VLMs and some "any-out" omni models (MiniCPM-o, LFM3-Omni), but I found no confirmed MLX path for Qwen3-Omni speech output. Placing the multi-model graph (encoder → thinker → talker → codec) also adds orchestration work. At the small end (30B-A3B, about 18 GB at 4-bit) a single 24–36 GB device already holds it, so pooling only pays at 8-bit/bf16 or for the 120B+ models.

### 2. Block-diffusion language models (non-autoregressive): LLaDA2.x-flash
- **LLaDA2.0-flash / 2.1-flash / 2.2-flash** (inclusionAI, Ant Group; Apache 2.0). 100B total / 6.1B active MoE, 32 layers, 32k context. Recommended block_length = 32 ([card](https://huggingface.co/inclusionAI/LLaDA2.0-flash), [paper 2.0](https://www.alphaxiv.org/abs/2512.15745)).
- LLaDA2.1 (Feb 2026) adds token editing. It averages **3.64 tokens per forward (TPF) in quality mode and 5.93 in speed mode** ([LLaDA2.1 paper](https://arxiv.org/html/2602.08676v3)).
- DiffusionGemma (Google, June 2026, Apache 2.0) is 26B-A3.8B, too small to need pooling at 4-bit ([search summary](https://openclawdc.com/blog/open-text-diffusion-models-local/)).

**Why it fits.** Each pass carries a block of 32 tokens. That is S = 32 × 4096 (est.) × 2 = 256 KiB → 3.1 ms on cable, **41 ms on Wi-Fi**. But it yields about 4–6 tokens, so per-token network cost on Wi-Fi drops to about 7–11 ms per hop, versus 21 ms for autoregressive decoding. This is the one architecture that *amortises wireless latency* by design. 100B parameters is about 55 GB at 4-bit and about 30 GB at 2-bit, so pooling is mandatory on 16–36 GB devices. A community **MLX 2-bit LLaDA2.2-flash** exists, run through mlx-optiq's block-diffusion loop ([HF](https://huggingface.co/mlx-community/LLaDA2.2-flash-OptiQ-2bit)).

**Main obstacle.**
- Stock mlx-lm cannot run the `llada2_moe` architecture, so the decode loop has to be written.
- A 32-token block routes to the *union* of the experts its tokens pick. The weights read per pass therefore rise to an estimated 3–5× the active set (**est.**). That eats into the gain on bandwidth-bound chips.
- Quality in speed mode drops slightly (72.3 vs 73.5 average score).

### 3. FLUX.2 [dev] (BFL, Nov 2025): component split plus layer split
- 32B rectified-flow DiT: 8 double-stream + 48 single-stream blocks, hidden 6,144 ([NVIDIA NeMo coverage](https://docs.nvidia.com/nemo/automodel/model-coverage/diffusion/black-forest-labs/FLUX.2-dev)).
- Single 24B Mistral Small 3.x text encoder (sources disagree between 3.1 and 3.2).
- FLUX Non-Commercial licence. 28–50 steps ([card](https://huggingface.co/black-forest-labs/FLUX.2-dev)).
- A native **Swift MLX** port exists, with the DiT at 17.3 GB in 4-bit and 33 GB in 8-bit, and the text encoder at about 25 GB in 8-bit ([flux-2-swift-mlx](https://github.com/VincentGourbin/flux-2-swift-mlx)). mflux covers only the 4B/9B FLUX.2 klein and FLUX 3 Image Klein 5.6B ([mflux](https://github.com/filipstrand/mflux)).

**Why it fits.**
- The whole pipeline is about 31 GB even at 4-bit and about 58 GB at 8-bit, so it does not fit a 16–24 GB device and pooling is genuinely needed.
- The cleanest first cut is by *component*: text encoder on device B, DiT on device A. Device B runs once per image and sends about 512 × 15,360 × 2 = 15.7 MB once → 0.13 s on cable, 1.3 s on Wi-Fi. That costs almost nothing.
- MMDiT has no skip connections and no cross-attention (text tokens travel through the stream), so a layer cut inside the DiT is clean.

**Main obstacle.**
- Compute: about 26 s per step (**est.**, base M5) and about 63 s per step measured at bf16 on an M2 Ultra (third-party, [modelfit.io](https://modelfit.io/image/flux-2-dev/), unverified). That makes 12–30 minutes per 1024² image.
- Each layer cut moves 56.6 MB per step: 0.45 s on cable, 4.5 s on Wi-Fi, or 13 s / 127 s over 28 steps.
- The licence is non-commercial.

### 4. HunyuanImage 3.0 / 3.0-Instruct (Tencent): an 80B MoE unified autoregressive-plus-diffusion image model
- 80B total (Hub: 83B), about 13B active, 64 experts top-8, 32 layers, hidden 4,096 ([card](https://huggingface.co/tencent/HunyuanImage-3.0), [config](https://huggingface.co/tencent/HunyuanImage-3.0/raw/main/config.json)).
- Base released 2025-09-28. Instruct and Instruct-Distil released 2026-01-26; Distil runs 8 steps instead of 50.

**Why it fits.** This is the image model that most clearly *needs* pooling: about 45 GB even at 4-bit, so no 16–36 GB device can hold it. Its structure is an LLM stack: a uniform hidden width at every layer, a KV cache per device, and reasoning text tokens generated per token like the current LLM path. A 1024² image is about 4,100 image tokens (**est.**, 16-pixel tokens) plus the prompt, so S ≈ 42 MB → 0.33 s on cable, 3.4 s on Wi-Fi per step. Per step: about 12 s compute (**est.**) and about 0.3 s of 4-bit weight reads, because thousands of tokens touch all experts. With the 8-step Distil, an image takes about 1.5–2 minutes plus 2.7 s (cable) or 27 s (Wi-Fi) of network per cut.

**Main obstacles.**
- **The licence territory explicitly excludes the EU, UK and South Korea** ([ScanCode copy of the licence](https://scancode-licensedb.aboutcode.org/tencent-hunyuan-image-3.0-cla.html)). That blocks use inside the EU.
- I found no MLX port.

### 5. Video diffusion: LTX-2 / LTX-2.5 (Lightricks), and Wan 2.2 A14B split by expert
**LTX-2.x**
- LTX-2: 19B, a 14B video stream plus a 5B audio stream (the conclusion says 3B). 48 blocks; video width 4,096 (32 × 128), audio width 2,048 (32 × 64). Gemma 3 12B text encoder through cross-attention ([config](https://huggingface.co/Lightricks/LTX-2/raw/main/transformer/config.json), [paper](https://arxiv.org/html/2601.03233v1)).
- LTX-2.5: 22B, released 2026-08-11, LTX-2.x Community Licence (free under $10M revenue), Gemma 4 12B encoder listed.
- MLX ports: [mlx-video](https://github.com/Blaizzy/mlx-video), [ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx), and an LTX-2.5 MLX port with a Swift consumer ([HF](https://huggingface.co/mlx-community/ltx-2.5-mlx)).
- The VAE of LTX-Video packs 32 × 32 × 8 pixels into one 128-channel token ([LTX-Video](https://arxiv.org/html/2501.00103v1); **assumed** to carry over to LTX-2). A 720p, 121-frame clip is then about 14,700 tokens → 121 MB per hop → 0.97 s on cable, 9.7 s on Wi-Fi per step. The distilled model needs 8 steps.

**Wan 2.2 A14B** (Alibaba, Apache 2.0)
- Two 14B experts, one for high noise and one for low noise: 27B total, one expert active per step. 40 layers, dim 5,120, umT5 cross-attention ([config](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B/raw/main/high_noise_model/config.json)).
- It offers a **perfect non-layer cut**: device A runs the high-noise steps, device B the low-noise steps, and only the 9.7 MB latent crosses, once.
- Later Wan releases (2.5–3.0) are API-only, not open ([thundercompute](https://www.thundercompute.com/blog/best-open-source-ai-video-generation-models)).

**Why it fits.** At bf16 the weights plus text encoder (about 68 GB for LTX-2.5, 54 GB for Wan) exceed any single small device.

**Main obstacle.** Compute, by a wide margin. On an H100, LTX-2 runs at 1.22 s per step and Wan 2.2 at 22.3 s per step (121 frames, 720p). On a base M5 that is about 1 minute per step for LTX (**est.**) and about 10 minutes per step for Wan (**est.**). Hops of 120–775 MB are a second-order cost.

---

## (b) Poor fits (one line each)

- **Speech recognition:** leaders are 0.45–2B (Qwen3-ASR-1.7B, Cohere Transcribe 2 at 2B, Granite Speech 5.0 at 2B), and even Nemotron 3.5 Transcribe 30B-A4B fits one device at 4-bit ([the-decoder](https://the-decoder.com/coheres-transcribe-2-tops-open-weight-speech-recognition-benchmarks/), [micdrop](https://micdrop.dev/blog/top-open-source-speech-to-text-models)).
- **Text-to-speech:** best open models are 1.7–5B (Qwen3-TTS 1.7B, Voxtral TTS 4B, Fish Audio S2 Pro 5B, Breeze TTS 2), so nothing to pool ([aiwiki](https://aiwiki.ai/wiki/best_open_weight_tts_models)).
- **Full-duplex speech-to-speech (Moshi lineage, PersonaPlex, NemotronLabs VoiceChat, Haru-4B):** small models with an 80 ms frame budget; two Wi-Fi hops per frame would consume half of it ([VoiceChat](https://arxiv.org/pdf/2609.21967)). The exception is the omni "thinker" split in (a)1.
- **Music and audio generation:** ACE-Step 1.5 (LM 0.6–4B plus DiT, under 4 GB) and HeartMuLa 3B/7B fit one device ([ACE-Step 1.5](https://arxiv.org/abs/2602.00744)).
- **Document/OCR:** state of the art is about 1B (GLM-OCR 0.9B, OvisOCR2 0.8B, Qianfan-OCR 4B) ([RITS](https://rits.shanghai.nyu.edu/ai/glm-ocr-z-ais-0-9b-model-takes-the-top-spot-on-document-understanding-benchmarks/)).
- **Embeddings and rerankers:** 0.6–8B is typical (Qwen3-Embedding-8B, Nemotron 3 Embed 8B). The largest, harrier-oss-v1-27b (MIT), fits a 36 GB device at 8-bit, and the work is throughput-bound batch encoding better served by data parallelism ([Modal](https://modal.com/blog/mteb-leaderboard-article)).
- **VLA robot policies:** 3–7B (FLUX 3 Action 7B, LingBot-VLA, MR0) with 10–50 Hz control loops, where Wi-Fi hop jitter is unacceptable ([NYU RITS](https://rits.shanghai.nyu.edu/ai/black-forest-labs-releases-flux-3-action-an-open-weight-robot-model)).
- **Interactive world models:** LingBot-World is built on Wan 2.2 (28B MoE claimed, unverified) and Matrix-Game 3.0 is smaller. Both are real-time only on datacentre GPUs, so they would be far from real time on Apple silicon whatever the memory ([LingBot-World](https://arxiv.org/html/2601.20540v1)).
- **Time-series and tabular:** TimesFM 2.5 at 200M, Chronos-2 at 28–120M, TabPFN-2.5 small, so pooling is pointless ([TimesFM docs](https://huggingface.co/docs/transformers/model_doc/timesfm2_5)).
- **Protein and science:** most are under 3B. Evo 2 40B (Arc Institute, dense StripedHyena 2, 1M context) is the exception that *does* need pooling at 8-bit or above. Being dense, it reads 22–80 GB per nucleotide, which gives about 2–7 nt/s at 150 GB/s (**est.**). That is a niche use, with no MLX port found ([Arc](https://arcinstitute.org/news/evo2), [NVIDIA](https://docs.nvidia.com/bionemo-framework/latest/models/evo2/)).
- **Code-specialised models:** these are LLMs (Beam 501B-A23B, Flint 39.8B-A2.5B, DeepSeek V4.1-Flash), so they are *already* covered by the current path rather than a new modality.
- **Small image models** (Z-Image 6B, FLUX.2 klein 4B/9B, FLUX 3 Image Klein 5.6B, Qwen-Image 2.1 7.1B, Krea 2 12B, Ideogram 4 9B): they fit one device; at most the text encoder could move to another device.

---

## (c) Figures table

Per hop, per pass, bf16 activations, one cut. Time columns use the brief's formulas. **est.** marks a computed value; ? marks an unverified input.

| Model (publisher, date, licence) | Params (total / active) and memory bf16 / 8-bit / 4-bit | Architecture and cut notes | MLX | Exceeds one 16–36 GB device? | Passes per output | Tokens × width per pass → S | Cable per hop | Wi-Fi per hop | Weights read per pass → time at 150 GB/s | Compute per pass on base M5 (est.) |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline LLM 35B-A3B | 35B/3B; ~70/35/~19 GB | MoE decoder | yes | yes at 8-bit+ | 1 per token | 1 × ~8k → 16 KiB | 1.1 ms | 21 ms | ~1.6 GB (4-bit) → ~11 ms | small |
| FLUX.2 [dev] (BFL, 2025-11, non-commercial) | DiT 32B: 64/33/17.3 GB; + Mistral 24B text encoder 48/25/~13 GB | MMDiT 8 double + 48 single blocks; text encoder runs once | Swift (flux-2-swift-mlx) | yes (~31 GB total at 4-bit) | 28–50 steps × 1 | (4096 img + 512 txt) × 6144 → 56.6 MB | 0.45 s | 4.5 s | 64/33/17 GB → 0.43/0.22/0.12 s | ~26 s (M2 Ultra bf16 measured ~63 s?) |
| Qwen-Image 20B (Alibaba, 2025-08, Apache 2.0) | 20B: 40/20/~11 GB; + Qwen2.5-VL 7B encoder | MMDiT 60 layers, d 3072; true classifier-free guidance (CFG) = 2 branches | mflux (Python) | marginal (fits 36 GB at 8-bit) | ~50 steps × 2 (CFG) | 2 × ~4350 × 3072 → 2 × 26.7 MB | 0.21 s per branch | 2.2 s per branch | 40/20/11 GB → 0.27/0.13/0.07 s | ~30 s |
| HunyuanImage 3.0 (Tencent, 2025-09 / Instruct 2026-01; excludes EU/UK/KR) | 80B/13B: ~160/80/~45 GB | MoE, 32 layers, d 4096, 64 experts top-8; prompt KV cache per device | none found | yes, at any precision | 50 steps (Distil: 8) | ~5,100? × 4096 → ~42 MB | 0.33 s | 3.4 s | all experts touched → 160/80/45 GB → 1.07/0.53/0.30 s | ~12 s |
| LTX-2.5 (Lightricks, 2026-08, community licence) | 22B: 44/22/~12 GB; + 12B Gemma text encoder 24/12/~7 GB | dual-stream DiT, 48 blocks, video 4096 / audio 2048, A/V cross-attention every block (cut both streams at the same index); text cross-attention | Python + Swift | yes at bf16 (~68 GB); borderline at 8-bit (~34 GB) | 8 steps (distilled) | ~14,700? × 4096 + ~126 × 2048 → ~121 MB (720p, 121 frames) | 0.97 s | 9.7 s | 44/22/12 GB → 0.29/0.15/0.08 s | ~60 s |
| Wan 2.2 T2V A14B (Alibaba, 2025-07, Apache 2.0) | 27B total, 14B per step: 54/27/~15 GB; + umT5-XXL | 2 experts × 40 layers, d 5120; text cross-attention; **expert split: latent crosses once, 9.7 MB** | mlx-video (Python) | yes at bf16 | 40 steps × 2 (CFG) | 720p×81f: 75,600? × 5120 → 774 MB (480p: 335 MB) | 6.2 s (480p 2.7 s) | 62 s (480p 27 s) | 28/14/8 GB → 0.19/0.09/0.05 s | ~10 min (H100: 22.3 s) |
| LLaDA2.x-flash (inclusionAI, 2025-12 → 2026, Apache 2.0) | 100B/6.1B: ~200/~103/~55 GB; 2-bit ~30 GB | MoE, 32 layers; block diffusion, 32-token blocks; KV cache per device | community (mlx-optiq) | yes | 1 pass per 3.6–5.9 tokens | 32 × 4096? → 256 KiB | 3.1 ms (~0.6 ms per token) | 41 ms (~9 ms per token) | expert union, ~3–5× active (est.) → 4-bit 9–15 GB → 60–100 ms | small |
| Qwen3-Omni 30B-A3B (Alibaba, 2025-09, Apache 2.0) | 35B incl. talker: ~70/35/~19 GB | thinker MoE + talker MoE + MTP + codec; encoders on first device, talker on last | partial (mlx-vlm, mlx-audio; speech out unconfirmed) | only at 8-bit+ | 1 per text token; talker local at 12.5 Hz | 1 × 2048? → 4 KiB (image prefill ~8 MB once) | 1.0 ms | 20 ms | ~1.7 GB (4-bit) → ~11 ms | small |
| Nemotron 3.5 Super VL (NVIDIA, 2026-10) | 120B/12B: ~240/120/~65 GB | MoE VLM | not checked | yes | 1 per token | 1 × d? → ~8–16 KiB | ~1 ms | ~21 ms | ~6.5 GB (4-bit) → ~43 ms | small |
| Evo 2 40B (Arc Institute, 2025-02 / Nature 2026, open) | 40B dense: 80/40/~22 GB | StripedHyena 2 (convolution state per layer, stays local) | none found | yes at 8-bit+ | 1 per nucleotide | 1 × 8192? → 16 KiB | 1.1 ms | 21 ms | 80/40/22 GB → 0.53/0.27/0.15 s | small (bandwidth-bound) |
| harrier-oss-v1-27b embedder (Microsoft, MIT) | 27B: 54/27/~15 GB | dense encoder use; one pass per batch | not checked | only at bf16 | 1 per batch | 512 × ~5k? → ~5 MB per document | 43 ms | 0.44 s | 54/27/15 GB → 0.36/0.18/0.10 s | ~2.4 s per 512-token document |

### Network share of a whole output (1 cut, **est.**)
| Model | Compute per output (base M5) | Network, cable | Network, Wi-Fi |
|---|---|---|---|
| FLUX.2 [dev], 28 steps | ~12 min | 13 s (~2%) | 127 s (~15%) |
| HunyuanImage 3.0 Distil, 8 steps | ~1.6 min | 2.7 s (~3%) | 27 s (~22%) |
| LTX-2.5, 8 steps, 720p, 5 s clip | ~8 min | 7.8 s (~2%) | 78 s (~14%) |
| Wan 2.2 A14B, expert split | hours (720p) | ~0.08 s, once | ~0.8 s, once |
| LLaDA2.x-flash, per token | ~15–25 ms of weight reads | ~0.6 ms | ~9 ms |

### What breaks a clean cut between layers
- **U-Net skip connections** (SD 1.5, SDXL): cut by component (text encoder / U-Net / VAE) instead, which is what Cake does ([Cake](https://github.com/evilsocket/cake)). Current DiT and MMDiT models have no such skips.
- **Cross-attention to a text encoder** (Wan, LTX, video DiTs in general): every device needs the encoder output. Send it once per generation (4–16 MB) and keep it resident.
- **LTX-2 bidirectional audio-video cross-attention in every block:** both streams must be cut at the same block index, and each hop carries both.
- **CFG:** two branches per step. This *helps*, because the two branches form natural micro-batches that keep a two-stage pipeline busy.
- **KV caches:** prompt caches (HunyuanImage, omni, LLaDA prefix blocks) stay with the layers that own them. Nothing to move, but memory per device grows with context.
- **MTP and multi-codebook heads** (Qwen3-Omni talker/MTP, multi-token-prediction LLMs): keep them on the last device with the final norm and head.
- **Hyena/state-space convolution state** (Evo 2): stays local per layer, like a KV cache.
- **Two-expert timestep MoE** (Wan 2.2, LingBot-World): split by expert, not by layer.

---

## Research landscape: splitting inference across heterogeneous devices

**Systems**
- **Petals** (2022): splits by layer over the internet. It compresses hidden states with dynamic blockwise 8-bit quantisation, which "halves the bandwidth requirements without any noticeable effect on generation quality" (author claim, no separate ablation found) ([arXiv 2209.01188](https://arxiv.org/pdf/2209.01188)).
- **exo:** pipeline and tensor parallel. The macOS app needs macOS 26.2 or later, RDMA needs Thunderbolt 5 links between every pair of devices, and OS versions must match exactly. It claims 1.8× on 2 devices and 3.2× on 4 with tensor parallelism (self-reported) ([exo docs](https://docsearch.algolia.com/mcp/docs/repo/exo-explore/exo)).
- **MLX distributed / JACCL:**
  - Apple's WWDC26 session 233 covers RDMA over Thunderbolt 5 since macOS 26.2, topology-aware collectives, a `--pipeline` flag and request batching ([WWDC26](https://developer.apple.com/videos/play/wwdc2026/233/)).
  - Apple's earlier write-up: pipelined *decode* runs at about single-machine speed; *prefill* at 65,536 tokens is up to about 1.8× faster through chunk overlap ([Apple](https://machinelearning.apple.com/research/mlx-distributed-inference)).
  - A user reports that a Thunderbolt 4 M3 Max cannot do RDMA, so it is ring-only ([Apple Discussions](https://discussions.apple.com/thread/256279343)).
- **prima.cpp** (ICLR 2026): the **Halda** solver assigns layers to devices (an NP-hard problem) using compute, memory, disk and link speed, with a pipelined ring. It reports 70B at 674 ms per token on 4 home devices, 32B plus speculative decoding at 26 tok/s, and 5–17× lower time per output token than llama.cpp, exo and dllama ([arXiv 2504.08791](https://arxiv.org/html/2504.08791v2)).
- **Parallax** (Gradient/HKUST): two-phase scheduler for heterogeneous, low-bandwidth peers; only activations cross the pipeline; MLX backend on Macs ([arXiv 2509.26182](https://arxiv.org/pdf/2509.26182), [repo](https://github.com/gradientHQ/parallax)).
- **distributed-llama:** tensor parallel over Ethernet, requires a power-of-two node count ([repo](https://github.com/b4rtaz/distributed-llama)).
- **llama.cpp RPC:** remote backends, layers split in proportion to memory; warns against open networks ([README](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/tools/rpc/README.md)). stable-diffusion.cpp also has an RPC mode ([doc](https://raw.githubusercontent.com/leejet/stable-diffusion.cpp/master/docs/rpc.md)).
- **Cake** (Rust/Candle): LLMs plus Stable Diffusion split *by component* across iOS, macOS and other devices; experimental ([repo](https://github.com/evilsocket/cake)).
- Newer 2026 projects: **OdyssAI-X**, MLX pipeline and tensor parallel over JACCL/RDMA or TCP ([repo](https://github.com/Odyssai-eu/OdyssAI-X)), and **Superfluid**, evaluated on a 12-node Mac Studio cluster ([arXiv 2611.17753](https://arxiv.org/pdf/2611.17753)).

**Where to cut**
- For transformers the activation size is the same at every layer boundary, so the cut is chosen by memory and compute balance plus link speed. That is what EdgePipe's dynamic program ([arXiv 2110.14895](https://ar5iv.labs.arxiv.org/html/2110.14895)) and prima.cpp's Halda do.
- For diffusion pipelines, cut first between components (text encoder | DiT | VAE), then by layers.
- Cut on structural seams where they exist: Wan's experts, an omni model's encoder/thinker/talker.

**Diffusion-specific parallelism**
- **PipeFusion / xDiT** split the layers *and* the latent patches. They reuse stale activations from the previous step (consecutive steps are similar), so P2P traffic overlaps compute and K/V memory per device drops to about 1/N. Tested on FLUX.1, SD3 and PixArt on 8×L40 ([arXiv 2405.14430](https://arxiv.org/html/2405.14430v4), [xDiT](https://arxiv.org/pdf/2411.01738)).
- **DistriFusion** (all-gather of stale activations) is its predecessor.
- These are the published route to making a multi-device DiT both fit *and* run faster.

**Activation compression (measured)**
- **PipeAxes:** Walsh–Hadamard rotation plus INT4 shrinks Qwen3-8B hand-off from **16 KiB to 2.13 KiB per token**, with WikiText-2 perplexity **8.6860 vs 8.6882** at bf16 ([arXiv 2611.34615](https://arxiv.org/pdf/2611.34615)).
- **RAC:** naive global INT4 blows perplexity up to 215–16,933; INT8 is closer but inconsistent ([RAC](https://bytez.com/docs/arxiv/2608.04991/paper)).
- **Intel AI PC fleet study:** naive INT8 of the 4,096-dim hidden state *corrupted* generation, and compressing 16 KB on a LAN gave nothing because TCP scheduling, not bandwidth, was the bottleneck ([arXiv 2608.19147](https://arxiv.org/pdf/2608.19147)).
- Lesson: compression matters for the 30–800 MB diffusion hops, not for 16 KiB LLM hops. It needs rotation, grouping or outlier handling.
- Also relevant: latent-representation compression for distributed inference ([arXiv 2609.30413](https://arxiv.org/pdf/2609.30413)).

**Hiding latency**
- **Speculative decoding across links:**
  - PicoSpec (asynchronous, does not wait for verification) ([arXiv 2603.19133](https://arxiv.org/html/2603.19133v2)).
  - SpecEdge: 11.2% lower inter-token latency ([arXiv 2505.17052](https://arxiv.org/html/2505.17052v2)).
  - FlowSpec: pipeline-parallel tree speculation; gains shrink when requests are sparse ([arXiv 2507.02620](https://arxiv.org/abs/2507.02620v2)).
  - Decentralised speculative decoding ([arXiv 2511.11733](https://arxiv.org/abs/2511.11733v1)).
- **Early exit:**
  - LayerSkip: self-speculation from early layers, 1.34–2.16× ([arXiv 2404.16710](https://www.arxiv.org/pdf/2404.16710)). Naturally, the *first* device could draft with its own layers.
  - Edge-cloud early-exit drafting: −35% latency, then a further 11% ([arXiv 2505.21594](https://arxiv.org/html/2505.21594v1)).
  - PPSD: pipelines early-exit drafting with verification ([arXiv 2509.19368](https://arxiv.org/html/2509.19368v1)).
- **Batching:** in inference, micro-batching fills pipeline bubbles and raises throughput at some latency cost (Llama 3 paper, [arXiv 2407.21783](https://arxiv.org/pdf/2407.21783)). For diffusion, the CFG pair and multi-image batches are free micro-batches.

---

## (d) Directions most likely to matter in 2027

1. **Larger memory per device shrinks the need for pooling at the top end and keeps it alive at the bottom.** The Mac Studio M5 Max reaches 128 GB at 614 GB/s and the M5 Ultra 512 GB at 1.2 TB/s (Aug 2026) ([MacRumors](https://macrumors.com/2026/08/25/apple-announces-new-mac-studio-with-m5-ultra-chip/), [Apple support](https://support.apple.com/128107)). Pooling remains valuable for 8–36 GB iPads and Macs, and for the 80–800B MoE multimodal models.
2. **Neural accelerators in the GPU (M5 onward)** change diffusion from impractical to slow-but-usable: about 3.8× on FLUX, about 4× on prefill ([Apple](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)). Since image and video work is compute-bound, this matters more for them than bandwidth gains do, and pooled image models on M5-class devices become plausible. MLX's use of the accelerators requires macOS 26.2 or later.
3. **RDMA over Thunderbolt 5** (macOS 26.2+) makes the tens-of-MB DiT hops cheap between Macs. iPads and Thunderbolt 4 devices stay on TCP, so compression and patch pipelining remain needed there.
4. **Architectures friendlier to distribution:**
   - MoE in image models (HunyuanImage 3.0) and expert-per-timestep video (Wan 2.2, LingBot-World), which allow structural cuts.
   - Few-step distillation (8 steps for LTX-2.5 and HunyuanImage Distil), which divides hop counts by 4–6.
   - High-compression VAEs (LTX at 1:192), which shrink tokens per hop.
   - Block-diffusion LLMs (3.6–5.9 tokens per pass), which amortise Wi-Fi latency.
   - Unified multimodal backbones (FLUX 3 family announced as an image/video/audio/action flow model; only Action 7B and Image Klein 5.6B released so far) ([VentureBeat](https://venturebeat.com/ai/black-forest-labs-launches-flux-3-capable-of-generating-images-and-20-second-video-with-audio-but-in-limited-release-to-start/), [Unite.AI](https://www.unite.ai/new-5-6b-parameter-flux-3-image-klein-debuts-as-open-weights-release/)).
5. **Systems techniques ready to adopt:** a Halda-style placement solver; rotated INT4 activation codecs; PipeFusion-style stale-activation patch pipelining for DiTs; CFG and multi-request micro-batching; early-exit or speculative drafting on the first device.

---

## (e) Not verified

- **Hidden widths:** LLaDA2.x-flash (4,096 assumed), Qwen3-Omni thinker (2,048 assumed), Evo 2 40B (8,192 assumed), harrier-27b and Nemotron 3.5 Super VL. Every S value that uses them is an estimate.
- **Token geometry:** HunyuanImage 3.0's latent token count at 1024², and LTX-2/2.5's VAE ratio (taken from LTX-Video v1). I also did not reopen Wan 2.2's VAE strides (4×8×8 plus 1×2×2 patch, from known Wan design).
- **FLUX.2 [dev] details:** text-encoder version (Mistral Small 3.1 vs 3.2), and whether one pass per step holds (guidance-distilled), which I did not confirm on the card.
- **Measured times:** the M2 Ultra time for FLUX.2 [dev] is a third-party figure. All M5 compute times are estimates from one Apple TTFT claim. Real MLX utilisation on DiT and attention-heavy workloads may be 2–5× lower.
- **Model lineup sources:** many late-2026 entries (Nemotron 3.5 Super VL/Transcribe, Hy4, Muse Spark Open, Kimi K3.1, LLaDA2.2, DiffusionGemma, LTX-2.5, Pika H3 Flex) come from aggregators (ThursdAI, NYU RITS, blogs), not model cards.
- **Open-weight status and parameter counts:** not established for Qwen3.5-Omni, Pika H3 Flex or MiniMax H3-Image.
- **LLaDA2.x-flash:** no MLX tokens-per-second figure, and my 3–5× expert-union multiplier for 32-token blocks is unmeasured.
- **Not found:** any published measurement of a *layer-split DiT over Wi-Fi* between consumer devices, or any MLX or exo benchmark of multi-request micro-batching across Macs.
- **Unconfirmed:** that mlx-vlm 0.8.1 produces speech output for Qwen3-Omni. Licences of several 2026 releases (Nemotron 3.5 family, MiniCPM-V 4.7, EmbeddingGemma 2) were not stated in the sources.
