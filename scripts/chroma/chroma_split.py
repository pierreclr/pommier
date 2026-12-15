"""Chroma1-HD in full precision, split between this Mac and a Pommier stage of single blocks.

This Mac keeps the text encoder, the 19 double blocks, the first single blocks, the final layer
and the VAE. Single blocks S..38 run on another device (`pommier dense --single-blocks`, or the
iPad app's `flux` intent). The two passes of each step (prompt, negative prompt) overlap: while
the other device finishes the first, this Mac starts the second.

  check  HOST:PORT TOKEN
  run    HOST:PORT TOKEN --prompt "…" --out image.png [--neg "…"] [--size 768x768] [--steps 20]
         [--cfg 4] [--seed 1]
"""
import argparse
import gc
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "mlx-chroma"))

from chroma.chroma import ChromaPipeline  # noqa: E402
from chroma.chromalayers import timestep_embedding  # noqa: E402
from chroma.chromamodel import Chroma  # noqa: E402
from chroma.chromasampler import ChromaSampler  # noqa: E402
from chroma.utils import configs, load_ae, strip_prefix  # noqa: E402
from chroma_run import MODEL, encode, gb  # noqa: E402


class Remote:
    def __init__(self, address, token):
        host, _, port = address.rpartition(":")
        info = socket.getaddrinfo(host.strip("[]"), int(port), type=socket.SOCK_STREAM)[0]
        self.sock = socket.socket(info[0], socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect(info[4])
        self.sock.sendall(token.encode() + b"\n")
        self.first, self.last, _ = self._call(b"I", 0)
        self.compute_s = 0.0
        self.wait_s = 0.0
        self.state = 0
        self.last_s = 0.0

    def _read(self, n):
        buffer = bytearray(n)
        view, got = memoryview(buffer), 0
        while got < n:
            count = self.sock.recv_into(view[got:], n - got)
            if not count:
                raise ConnectionError("the stage closed the connection")
            got += count
        return bytes(buffer)

    def _call(self, op, rows, payload=b""):
        self.sock.sendall(op + struct.pack("<I", rows) + payload)
        status, a, b, length = struct.unpack("<IIII", self._read(16))
        body = self._read(length)
        if status != 0:
            raise RuntimeError(f"stage: {body.decode(errors='replace')}")
        return a, b, body

    def move(self, first):
        """Asks the stage to start at block `first`: it reads or frees only the blocks that change."""
        self.first, self.last, _ = self._call(b"M", first)

    def forward(self, state, rotary, modulation):
        """state [L, hidden], rotary [L, D/2, 2, 2], modulation [blocks, 3, hidden], float32."""
        t0 = time.perf_counter()
        payload = b"".join(a.astype("<f4").tobytes() for a in (state, rotary, modulation))
        millis, self.state, body = self._call(b"X", state.shape[0], payload)
        self.last_s = millis / 1000
        self.wait_s += time.perf_counter() - t0
        self.compute_s += millis / 1000
        return np.frombuffer(body, dtype="<f4").reshape(state.shape)


def head(flow, split, img, img_ids, txt, txt_ids, t):
    """Everything before single block `split`: returns what the remote stage needs."""
    img = flow.img_in(img)
    dtype = img.dtype
    n = 344
    step = timestep_embedding(t, 16).astype(dtype)
    guidance = timestep_embedding(mx.zeros_like(t), 16).astype(dtype)
    index = timestep_embedding(mx.arange(n, dtype=mx.float32), 32).astype(dtype)[None]
    both = mx.broadcast_to(mx.concatenate([step, guidance], axis=1)[:, None, :], (1, n, 32))
    mods = flow.distilled_guidance_layer(mx.concatenate([both, index], axis=-1).astype(dtype)).astype(dtype)
    txt = flow.txt_in(txt).astype(dtype)
    pe = flow.pe_embedder(mx.concatenate([txt_ids, img_ids], axis=1)).astype(dtype)
    for i, block in enumerate(flow.double_blocks):
        vec = (flow.get_modulations(mods, "double_img", idx=i), flow.get_modulations(mods, "double_txt", idx=i))
        img, txt = block(img=img, txt=txt, vec=vec, pe=pe)
        mx.eval(img, txt)
    x = mx.concatenate([txt, img], axis=1)
    for i in range(split):
        x = flow.single_blocks[i](x, vec=flow.get_modulations(mods, "single", idx=i), pe=pe)
        mx.eval(x)
    return x, pe, mods, txt.shape[1]


def pack(flow, x, pe, mods, first, last):
    rows = []
    for i in range(first, last):
        m = flow.get_modulations(mods, "single", idx=i)
        rows.append(mx.concatenate([m.shift, m.scale, m.gate], axis=1))
    modulation = np.array(mx.concatenate(rows, axis=0).astype(mx.float32))
    return np.array(x[0].astype(mx.float32)), np.array(pe[0, 0].astype(mx.float32)), modulation


def tail(flow, x, mods, txt_len, dtype):
    img = mx.array(x)[None].astype(dtype)[:, txt_len:, :]
    return flow.final_layer(img, flow.get_modulations(mods, "final"))


def load_flow(split, keep_from=None, bits=0):
    flow = Chroma(configs["chroma"].params)
    weights = strip_prefix(mx.load(str(MODEL / "Chroma1-HD.safetensors")), "model.diffusion_model.")
    flow.load_weights(list(flow.sanitize(weights).items()))
    del weights
    if keep_from is None:
        del flow.single_blocks[split:]
    if bits:
        import mlx.nn as nn
        for block in list(flow.double_blocks) + list(flow.single_blocks):
            nn.quantize(block, bits=bits, group_size=64)
            mx.eval(block.parameters())
    gc.collect()
    mx.clear_cache()
    return flow


def check(address, token):
    remote = Remote(address, token)
    first, last = remote.first, remote.last
    print(f"remote: single blocks {first}..<{last}")
    flow = load_flow(first, keep_from=first)
    mx.random.seed(3)
    dtype = mx.bfloat16
    rows, cols, text = 8, 8, 12
    x = mx.random.normal((1, text + rows * cols, 3072)).astype(dtype)
    mods = (mx.random.normal((1, 344, 3072)) * 0.2).astype(dtype)
    j, k = mx.meshgrid(mx.arange(rows), mx.arange(cols), indexing="ij")
    img_ids = mx.stack([mx.zeros((rows, cols), dtype=mx.int32), j, k], axis=-1).reshape(1, rows * cols, 3)
    pe = flow.pe_embedder(mx.concatenate([mx.zeros((1, text, 3), dtype=mx.int32), img_ids], axis=1)).astype(dtype)
    here = x
    for i in range(first, last):
        here = flow.single_blocks[i](here, vec=flow.get_modulations(mods, "single", idx=i), pe=pe)
    here = np.array(here[0].astype(mx.float32))
    there = remote.forward(*pack(flow, x, pe, mods, first, last))
    cosine = float((here * there).sum() / (np.linalg.norm(here) * np.linalg.norm(there)))
    print(f"max |difference| {np.abs(here - there).max():.4f} for values up to {np.abs(here).max():.1f}, cosine {cosine:.6f}")
    print("OK" if cosine > 0.999 else "MISMATCH")


def run(a):
    width, height = (int(v) // 16 * 16 for v in a.size.split("x"))
    latent = (height // 8, width // 8)
    remote = Remote(a.address, a.token)
    split = remote.first
    print(f"remote: single blocks {remote.first}..<{remote.last}; double blocks and single 0..<{split} here")

    txt, neg = encode(a.prompt, a.neg)
    mx.reset_peak_memory()
    flow = load_flow(split, keep_from=0 if a.adapt else None, bits=a.bits)
    print(f"local part loaded ({a.bits or 16} bits): MLX active {gb(mx.get_active_memory())}", flush=True)
    pipe = ChromaPipeline.__new__(ChromaPipeline)
    pipe.dtype = mx.bfloat16
    pipe.sampler = ChromaSampler("chroma")

    mx.random.seed(a.seed)
    x_t, x_ids = pipe._prepare_latent_images(pipe.sampler.sample_prior((1, *latent, 16), dtype=mx.bfloat16))
    ids = lambda t: mx.zeros((1, t.shape[1], 3), dtype=mx.int32)  # noqa: E731
    steps = pipe.sampler.timesteps(a.steps, x_t.shape[1])
    here_s = 0.0
    t0 = time.time()
    last = t0
    best = None  # best time seen here per block, in "single block" units (a double block counts 2)
    ceiling = remote.last - 1  # highest boundary believed safe for this Mac's memory
    hold = 0  # steps to wait before the next move
    for i in range(a.steps):
        split = remote.first
        here_before, remote_before = here_s, remote.compute_s
        t, t_prev = steps[i], steps[i + 1]
        tt = mx.full((1,), t, dtype=mx.bfloat16)
        results = {}

        def remote_pass(name, packed):
            results[name] = remote.forward(*packed)

        threads, kept = [], {}
        for name, cond in (("pos", txt), ("neg", neg)):
            s0 = time.perf_counter()
            x, pe, mods, txt_len = head(flow, split, x_t, x_ids, cond, ids(cond), tt)
            packed = pack(flow, x, pe, mods, remote.first, remote.last)
            kept[name] = (mods, txt_len, x.dtype)
            here_s += time.perf_counter() - s0
            # The two remote passes run one after the other; this Mac goes on meanwhile.
            previous = threads[-1] if threads else None

            def job(name=name, packed=packed, previous=previous):
                if previous is not None:
                    previous.join()
                remote_pass(name, packed)

            thread = threading.Thread(target=job)
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
        pred = tail(flow, results["pos"], *kept["pos"])
        pred_neg = tail(flow, results["neg"], *kept["neg"])
        x_t = pipe.sampler.step(pred_neg + (pred - pred_neg) * a.cfg, x_t, t, t_prev)
        mx.eval(x_t)
        now = time.time()
        units = 2 * len(flow.double_blocks) + split
        here_ms = 1000 * (here_s - here_before) / 2 / units
        there_ms = 1000 * (remote.compute_s - remote_before) / 2 / (remote.last - remote.first)
        if a.adapt or i < 2 or (i + 1) % 5 == 0:
            print(
                f"step {i + 1}/{a.steps}: {now - last:5.1f} s | here: singles 0..<{split}, {here_ms:4.0f} ms/block | "
                f"remote: {remote.first}..<{remote.last}, {there_ms:4.0f} ms/block, thermal {remote.state & 255}",
                flush=True,
            )
        last = now
        if a.adapt:
            moved = False
            if hold > 0:
                hold -= 1  # a step that follows a move pays for reading blocks: never judged
            else:
                best = here_ms if best is None else min(best, here_ms)
                if here_ms > 2.0 * best and split > 0:
                    # This Mac is struggling (memory pressure): give blocks back and remember the limit.
                    ceiling = max(0, split - 4)
                    target, hold, moved = ceiling, 3, True
                elif there_ms > 1.2 * here_ms and split + 2 <= ceiling:
                    target, hold, moved = split + 2, 1, True
            if moved:
                if target < split:
                    remote.move(target)  # the other device reads the blocks first
                    fresh = load_flow(0, keep_from=0)
                    for j in range(target, split):
                        flow.single_blocks[j] = fresh.single_blocks[j]  # lazy again: frees this Mac's copy
                    del fresh
                    gc.collect()
                    mx.clear_cache()
                else:
                    remote.move(target)
                print(f"  -> boundary moves from {split} to {target} (limit {ceiling})", flush=True)
    total = time.time() - t0
    passes = 2 * a.steps
    print(
        f"denoising: {total:.1f} s for {a.steps} steps at {width}x{height} ({total / a.steps:.1f} s per step); "
        f"per pass: here {here_s / passes:.1f} s, remote {remote.compute_s / passes:.1f} s, "
        f"link {(remote.wait_s - remote.compute_s) / passes:.2f} s; MLX peak {gb(mx.get_peak_memory())}",
        flush=True,
    )
    del flow
    gc.collect()
    mx.clear_cache()
    pipe.ae = load_ae("chroma", file_path=str(HERE / "vae"))
    image = pipe.decode(x_t, latent)
    mx.eval(image)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.array((image[0] * 255).astype(mx.uint8))).save(a.out)
    print(f"{a.out}: {width}x{height}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "run"])
    p.add_argument("address")
    p.add_argument("token")
    p.add_argument("--prompt")
    p.add_argument("--neg", default="low quality, ugly, unfinished, out of focus, deformed, disfigured, blurry, smudged")
    p.add_argument("--out")
    p.add_argument("--size", default="768x768")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--cfg", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--adapt", action="store_true", help="move the boundary from measured times")
    p.add_argument("--bits", type=int, default=0, help="quantize the local part (0 = full precision)")
    args = p.parse_args()
    check(args.address, args.token) if args.mode == "check" else run(args)
