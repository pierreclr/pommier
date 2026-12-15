"""MOSS-TTS (8B delay model) with its backbone split between this Mac and a Pommier dense stage.

This Mac keeps the embeddings, the first K layers, the final norm, the 33 heads, the sampler and
the codec. Layers K..36 run on another device (`pommier dense`, or the iPad app), which receives
the hidden state of each new row and returns it after its layers.

  check  MODEL_DIR  HOST:PORT  TOKEN
      Compare the remote stage with the same layers run here, on random states.
  run    MODEL_DIR  JOBS.json  OUT_DIR  HOST:PORT  TOKEN
      Generate every job (see moss_batch.py for the job format), then decode them all.

HOST may be an IPv6 link-local address with its interface: fe80::1%en7
"""
import gc
import json
import socket
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np


def gb(n):
    return f"{n / 1e9:.1f} GB"


class Remote:
    def __init__(self, address, token):
        host, _, port = address.rpartition(":")
        host = host.strip("[]")
        info = socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM)[0]
        self.sock = socket.socket(info[0], socket.SOCK_STREAM)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.connect(info[4])
        self.sock.sendall(token.encode() + b"\n")
        first, last, payload = self._call(b"I", 0)
        self.first, self.last = first, last
        self.width = struct.unpack("<I", payload)[0]
        self.compute_us = 0
        self.wait_s = 0.0
        self.calls = 0

    def _read(self, n):
        chunks = []
        while n:
            chunk = self.sock.recv(min(n, 1 << 20))
            if not chunk:
                raise ConnectionError("the dense stage closed the connection")
            chunks.append(chunk)
            n -= len(chunk)
        return b"".join(chunks)

    def _call(self, op, rows, payload=b""):
        self.sock.sendall(op + struct.pack("<I", rows) + payload)
        status, a, b, length = struct.unpack("<IIII", self._read(16))
        body = self._read(length)
        if status != 0:
            raise RuntimeError(f"dense stage: {body.decode(errors='replace')}")
        return a, b, body

    def reset(self):
        self._call(b"R", 0)
        self.compute_us, self.wait_s, self.calls = 0, 0.0, 0

    def forward(self, state):
        """state: float32 numpy [rows, width] -> same shape, after the remote layers."""
        t0 = time.perf_counter()
        micros, _, body = self._call(b"F", state.shape[0], state.astype("<f4").tobytes())
        self.wait_s += time.perf_counter() - t0
        self.compute_us += micros
        self.calls += 1
        return np.frombuffer(body, dtype="<f4").reshape(state.shape)


class SplitBackbone:
    """Stands in for the model's Qwen3 backbone: local layers, then the remote ones, then the norm."""

    def __init__(self, backbone, remote):
        from mlx_audio.lm.models.base import create_attention_mask

        self._mask = create_attention_mask
        self.embed_tokens = backbone.embed_tokens
        self.layers = backbone.layers[: remote.first]
        self.norm = backbone.norm
        self.remote = remote
        self.local_s = 0.0
        if remote.last != len(backbone.layers):
            raise ValueError(f"the remote stage ends at layer {remote.last}, the model has {len(backbone.layers)}")

    def __call__(self, inputs, cache=None, input_embeddings=None):
        t0 = time.perf_counter()
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        mask = self._mask(h, cache[0])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        dtype = h.dtype
        state = np.array(h[0].astype(mx.float32))
        self.local_s += time.perf_counter() - t0
        out = self.remote.forward(state)
        return self.norm(mx.array(out)[None].astype(dtype))


def load_split(model_dir, remote):
    from mlx_audio.tts import load

    model = load(model_dir, lazy=True)
    backbone = model.language_model
    model.language_model = SplitBackbone(backbone, remote)
    del backbone.layers[remote.first :]
    gc.collect()
    return model


def check(model_dir, address, token):
    """The remote layers against the same layers here, on a prompt of 6 rows then 3 single rows."""
    from mlx_audio.lm.models.base import create_attention_mask
    from mlx_audio.lm.models.cache import KVCache
    from mlx_audio.tts import load

    remote = Remote(address, token)
    remote.reset()
    print(f"remote: layers {remote.first}..<{remote.last}, width {remote.width}")
    model = load(model_dir, lazy=True)
    layers = model.language_model.layers[remote.first : remote.last]
    cache = [KVCache() for _ in layers]
    mx.random.seed(7)
    worst = 0.0
    for rows in (6, 1, 1, 1):
        x = mx.random.normal((1, rows, remote.width)).astype(mx.bfloat16)
        h = x
        mask = create_attention_mask(h, cache[0])
        for layer, c in zip(layers, cache):
            h = layer(h, mask, c)
        here = np.array(h[0].astype(mx.float32))
        there = remote.forward(np.array(x[0].astype(mx.float32)))
        diff = float(np.abs(here - there).max())
        scale = float(np.abs(here).max())
        cosine = float((here * there).sum() / (np.linalg.norm(here) * np.linalg.norm(there)))
        worst = max(worst, diff / scale)
        print(f"{rows} rows: max |difference| {diff:.4f} for values up to {scale:.1f}, cosine {cosine:.6f}")
    print("OK" if worst < 0.02 else "MISMATCH")


def run(model_dir, jobs_path, out_dir, address, token):
    from mlx_audio.audio_io import write as audio_write

    jobs = json.loads(Path(jobs_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    remote = Remote(address, token)
    print(f"remote: layers {remote.first}..<{remote.last}")
    t0 = time.time()
    model = load_split(model_dir, remote)
    processor = model._processor()
    split = model.language_model
    print(f"load: {time.time() - t0:.1f} s, layers 0..<{remote.first} here", flush=True)

    generated = []
    for job in jobs:
        fields = {"text": job["text"], "language": job.get("language"), "instruction": job.get("instruction")}
        voice = job.get("voice")
        if voice:
            fields["reference"] = [mx.array(np.load(voice), dtype=mx.int32)]
        batch = processor([[processor.build_user_message(**fields)]], mode="generation")
        remote.reset()
        split.local_s = 0.0
        t0 = time.time()
        outputs = model.generate_delay_pattern_ids(
            batch["input_ids"],
            max_new_tokens=int(job.get("max_tokens", 600)),
            text_temperature=1.5,
            text_top_p=1.0,
            text_top_k=50,
            audio_temperature=float(job.get("temperature", 1.0 if voice else 0.8)),
            audio_top_p=0.95,
            audio_top_k=25,
            audio_repetition_penalty=float(job.get("repetition_penalty", 1.1)),
        )
        outputs = [(start, np.array(ids)) for start, ids in outputs]
        dt = time.time() - t0
        steps = remote.calls
        remote_ms = remote.compute_us / 1000 / steps
        link_ms = (remote.wait_s * 1000 - remote.compute_us / 1000) / steps
        print(
            f"{job['name']}: {steps} steps in {dt:.1f} s ({steps / dt:.1f} steps/s); per step: "
            f"here {split.local_s * 1000 / steps:.1f} ms, remote {remote_ms:.1f} ms, link {link_ms:.1f} ms; "
            f"MLX active {gb(mx.get_active_memory())}, peak {gb(mx.get_peak_memory())}",
            flush=True,
        )
        generated.append((job, outputs, dt))

    model.language_model = None
    model.emb_ext = None
    model.lm_heads = None
    del split
    gc.collect()
    mx.clear_cache()
    print(f"backbone released: MLX active {gb(mx.get_active_memory())}", flush=True)

    for job, outputs, dt in generated:
        audio, _ = model._decode_generated_audio([(start, mx.array(ids)) for start, ids in outputs])
        mx.eval(audio)
        seconds = audio.shape[0] / model.sample_rate
        path = out / f"{job['name']}.wav"
        audio_write(str(path), audio, model.sample_rate)
        print(f"{path}: {seconds:.1f} s of audio, generated in {dt:.1f} s ({seconds / dt:.2f}x realtime)", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(*sys.argv[2:5])
    else:
        run(*sys.argv[2:7])
