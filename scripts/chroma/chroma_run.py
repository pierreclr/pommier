"""Chroma1-HD on one Mac with MLX: text encoder, transformer and VAE loaded in turn.

Uses the model code of mlx-chroma (a port of Apple's mlx-examples FLUX), read before use, with
local files only. The text encoder (9.5 GB) leaves before the transformer comes; the transformer
is quantized block by block so the full-precision weights are never all resident.

  chroma_run.py --prompt "…" --out image.png [--neg "…"] [--size 768x768] [--steps 20]
                [--cfg 4] [--seed 1] [--bits 8 | --bits 0]
"""
import argparse
import os
import gc
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "mlx-chroma"))

from chroma.chroma import ChromaPipeline  # noqa: E402
from chroma.chromamodel import Chroma  # noqa: E402
from chroma.chromasampler import ChromaSampler  # noqa: E402
from chroma.utils import configs, load_ae, load_t5, load_t5_tokenizer, strip_prefix  # noqa: E402

MODEL = Path(os.environ.get("CHROMA_MODEL_DIR", HERE / "Chroma1-HD"))  # the model folder


def gb(n):
    return f"{n / 1e9:.1f} GB"


def encode(prompt, negative):
    t0 = time.time()
    tokenizer = load_t5_tokenizer("chroma", file_path=str(MODEL / "tokenizer"))
    t5 = load_t5("chroma", file_path=str(MODEL / "text_encoder"))
    out = []
    for text in (prompt, negative):
        txt = t5(tokenizer.encode(text, pad=False))
        mx.eval(txt)
        out.append(txt)
    print(f"text encoder: {time.time() - t0:.1f} s, MLX peak {gb(mx.get_peak_memory())}", flush=True)
    del t5
    gc.collect()
    mx.clear_cache()
    return out


def load_flow(bits):
    t0 = time.time()
    flow = Chroma(configs["chroma"].params)
    weights = strip_prefix(mx.load(str(MODEL / "Chroma1-HD.safetensors")), "model.diffusion_model.")
    flow.load_weights(list(flow.sanitize(weights).items()))
    del weights
    if bits:
        # Block by block: quantize, evaluate, and let the full-precision weights go.
        for _, child in flow.children().items():
            blocks = child if isinstance(child, list) else [child]
            for block in blocks:
                if isinstance(block, nn.Module):
                    nn.quantize(block, bits=bits, group_size=64)
                    mx.eval(block.parameters())
        mx.clear_cache()
    else:
        mx.eval(flow.parameters())
    print(
        f"transformer ({'%d-bit' % bits if bits else 'full precision'}): {time.time() - t0:.1f} s, "
        f"MLX active {gb(mx.get_active_memory())}, peak {gb(mx.get_peak_memory())}",
        flush=True,
    )
    return flow


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--neg", default="low quality, ugly, unfinished, out of focus, deformed, disfigured, blurry, smudged")
    p.add_argument("--out", required=True)
    p.add_argument("--size", default="768x768")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--cfg", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--bits", type=int, default=8)
    a = p.parse_args()
    width, height = (int(v) // 16 * 16 for v in a.size.split("x"))
    latent = (height // 8, width // 8)

    txt, neg = encode(a.prompt, a.neg)
    mx.reset_peak_memory()

    pipe = ChromaPipeline.__new__(ChromaPipeline)
    pipe.dtype = mx.bfloat16
    pipe.sampler = ChromaSampler("chroma")
    pipe.flow = load_flow(a.bits)

    mx.random.seed(a.seed)
    x, x_ids = pipe._prepare_latent_images(pipe.sampler.sample_prior((1, *latent, 16), dtype=mx.bfloat16))
    ids = lambda t: mx.zeros((1, t.shape[1], 3), dtype=mx.int32)  # noqa: E731
    t0 = time.time()
    last = t0
    for i, x in enumerate(
        pipe._denoising_loop(
            x, x_ids, txt, ids(txt), neg, ids(neg), num_steps=a.steps, guidance=0.0,
            first_n_steps_without_cfg=0, cfg=a.cfg,
        )
    ):
        mx.eval(x)
        now = time.time()
        if i < 2 or (i + 1) % 5 == 0:
            print(f"step {i + 1}/{a.steps}: {now - last:.1f} s", flush=True)
        last = now
    print(
        f"denoising: {time.time() - t0:.1f} s for {a.steps} steps at {width}x{height}, "
        f"MLX peak {gb(mx.get_peak_memory())}",
        flush=True,
    )
    pipe.flow = None
    gc.collect()
    mx.clear_cache()

    pipe.ae = load_ae("chroma", file_path=str(HERE / "vae"))
    image = pipe.decode(x, latent)
    mx.eval(image)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.array((image[0] * 255).astype(mx.uint8))).save(a.out)
    print(f"{a.out}: {width}x{height}")


if __name__ == "__main__":
    main()
