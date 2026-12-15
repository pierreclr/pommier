#!/usr/bin/env python3
"""Segment A of one Qwen4 linear-attention layer as a Core ML program for the Neural Engine.

Segment A is the static, stateless start of the layer's attention side for a chunk of 512
tokens, as the library's chunk path computes it:

    h [1, 8192, 1, 512]  (the 4 hyper-connection streams x 2048, float16)
      -> group RMSNorm (4 groups of 2048) * hc_norm.weight            = normed
      -> input_mix_weight_down (8192 -> 260): 256 gate rows + 4 inject rows
      -> input_mix_weight_up(silu(gate / 4)) (256 -> 8192), mean over the streams of
         sigmoid(up) * normed                                         = x [2048]
      -> in_proj_qkv (8192), in_proj_z (4096), in_proj_b (32), in_proj_a (32)
    y [1, 12356, 1, 512] = concat(qkv, z, b, a, inject) on the channels.

MLX keeps the rest: the depthwise conv and its state, the recurrence, the gated norm, out_proj,
injectResidual (which reads `inject`) and the MoE side.

The group RMSNorm runs in float16: each group is first divided by its largest magnitude, so the
sum of squares stays below 2048 whatever the streams hold. The weights are MLX's 4-bit affine
weights dequantized exactly, then stored as float16 or as int8 per output channel.

    python convert-segment.py --layer 0 --text FILE [--model DIR] [--out DIR] [--formats int8,fp16]
    python convert-segment.py --layer 0 --no-check [--model DIR] [--out DIR]

The default model and output folders are under $POMMIER_MODELS (default ~/models).

Writes OUT/<format>/layer<N>-segA.mlmodelc (the folder to give POMMIER_NE_SEGMENT_DIR), prints
where Core ML places each op (CPU + Neural Engine) and, unless --no-check, the error of each
output against MLX (bfloat16, as the library runs it) and against float32, on the first 512
tokens of a real text.
"""
import argparse
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import coremltools as ct
import coremltools.optimize.coreml as cto
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

TOKENS = int(__import__('os').environ.get('SEGMENT_TOKENS', '512'))  # chunk size of the built segment
TARGET = ct.target.iOS18
# POMMIER_MODELS: the folder that holds the model directories (default ~/models).
MODELS = Path(os.environ.get("POMMIER_MODELS", str(Path.home() / "models")))
DEFAULT_MODEL = MODELS / "Qwen4-35B-A3B-4bit-text"
DEFAULT_OUT = MODELS / "qwen4-segment-coreml"


class Checkpoint:
    """Tensors of a safetensors checkpoint, read by hand (memory-mapped, one at a time)."""

    def __init__(self, directory):
        self.directory = Path(directory)
        index = json.loads((self.directory / "model.safetensors.index.json").read_text())
        self.files = index["weight_map"]
        self.headers = {}

    def raw(self, name):
        file = self.directory / self.files[name]
        if file not in self.headers:
            with open(file, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.headers[file] = (8 + n, json.loads(f.read(n)))
        start, header = self.headers[file]
        entry = header[name]
        dtype = {"BF16": np.uint16, "U32": np.uint32, "F32": np.float32, "F16": np.float16}[entry["dtype"]]
        begin, end = entry["data_offsets"]
        data = np.memmap(file, dtype=np.uint8, mode="r", offset=start + begin, shape=(end - begin,))
        return data.view(dtype).reshape(entry["shape"]), entry["dtype"]

    def float32(self, name):
        value, dtype = self.raw(name)
        if dtype == "BF16":
            return (value.astype(np.uint32) << 16).view(np.float32)
        return value.astype(np.float32)

    def dequantized(self, prefix, rows=None):
        """MLX's 4-bit affine weight (groups of 64 inputs): scale * q + bias, float32 [out, in].
        Packed 8 values per uint32, lowest bits first."""
        packed, _ = self.raw(prefix + ".weight")
        scales, biases = self.float32(prefix + ".scales"), self.float32(prefix + ".biases")
        if rows is not None:
            packed, scales, biases = packed[rows], scales[rows], biases[rows]
        shifts = np.arange(8, dtype=np.uint32) * 4
        q = ((packed[..., None] >> shifts) & 0xF).reshape(packed.shape[0], -1).astype(np.float32)
        group = q.shape[1] // scales.shape[1]
        return q * np.repeat(scales, group, axis=1) + np.repeat(biases, group, axis=1)


def layer_weights(ckpt, layer):
    p = "model.layers.%d." % layer
    hc, la = p + "attn_hyper_connection.", p + "linear_attn."
    if hc + "block_inject_weight.weight" in ckpt.files:
        sys.exit("this checkpoint keeps the block inject apart: not handled")
    if la + "in_proj_qkv.weight" not in ckpt.files:
        sys.exit("layer %d is not a linear-attention layer" % layer)
    return {
        "norm": ckpt.float32(hc + "hc_norm.weight"),
        "down": ckpt.dequantized(hc + "input_mix_weight_down"),
        "up": ckpt.dequantized(hc + "input_mix_weight_up"),
        "qkv": ckpt.dequantized(la + "in_proj_qkv"),
        "z": ckpt.dequantized(la + "in_proj_z"),
        "b": ckpt.dequantized(la + "in_proj_b"),
        "a": ckpt.dequantized(la + "in_proj_a"),
    }


def conv_weight(w):
    return w.astype(np.float16)[:, :, None, None]


def program(w, hc, d, lowrank, eps):
    width = hc * d

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, width, 1, TOKENS), dtype=types.fp16)], opset_version=TARGET)
    def segment(h):
        # Group RMSNorm, pre-scaled by each group's largest magnitude: safe in float16.
        g = mb.reshape(x=h, shape=[1, hc, d, TOKENS], name="groups")
        peak = mb.reduce_max(x=mb.abs(x=g, name="magnitude"), axes=[2], keep_dims=True, name="peak")
        peak = mb.maximum(x=peak, y=np.float16(2.0 ** -14), name="peak_floor")
        y = mb.real_div(x=g, y=peak, name="scaled")
        mean = mb.reduce_mean(x=mb.mul(x=y, y=y, name="squares"), axes=[2], keep_dims=True, name="mean_square")
        # eps / peak^2 as (sqrt(eps) / peak)^2: no overflow for a small peak. On the Neural
        # Engine, mul(t, t) of that term came out 16x too large; square(t) is right.
        small = mb.mul(x=mb.inverse(x=peak, epsilon=np.float16(0), name="inv_peak"),
                       y=np.float16(np.sqrt(eps)), name="eps_root")
        mean = mb.add(x=mean, y=mb.square(x=small, name="eps_scaled"), name="mean_eps")
        g = mb.mul(x=y, y=mb.rsqrt(x=mean, name="inv_rms"), name="grouped_norm")
        normed = mb.mul(x=mb.reshape(x=g, shape=[1, width, 1, TOKENS], name="ungrouped"),
                        y=w["norm"].astype(np.float16).reshape(1, width, 1, 1), name="normed")

        down = mb.conv(x=normed, weight=conv_weight(w["down"]), name="mix_down")
        gate = mb.slice_by_index(x=down, begin=[0, 0, 0, 0], end=[1, lowrank, 1, TOKENS], name="mix_gate")
        inject = mb.slice_by_index(x=down, begin=[0, lowrank, 0, 0], end=[1, lowrank + hc, 1, TOKENS], name="inject")
        gate = mb.silu(x=mb.mul(x=gate, y=np.float16(1.0 / hc), name="gate_scaled"), name="gate_silu")
        up = mb.conv(x=gate, weight=conv_weight(w["up"]), name="mix_up")
        mixed = mb.mul(x=mb.sigmoid(x=up, name="up_sigmoid"), y=normed, name="weighted")
        mixed = mb.reshape(x=mixed, shape=[1, hc, d, TOKENS], name="weighted_groups")
        x = mb.reduce_mean(x=mixed, axes=[1], keep_dims=False, name="streams_mean")
        x = mb.reshape(x=x, shape=[1, d, 1, TOKENS], name="x")

        outs = [mb.conv(x=x, weight=conv_weight(w[k]), name="in_proj_" + k) for k in ("qkv", "z", "b", "a")]
        return mb.concat(values=outs + [inject], axis=1, name="y")

    return segment


def convert(prog):
    # coremltools 9.0 fails in this pass on a program written with the builder.
    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes({"common::remove_redundant_ops"})
    return ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=TARGET,
                      compute_precision=ct.precision.FLOAT16, pass_pipeline=pipeline)


def int8(model):
    # The convs only: the norm weight stays float16.
    config = cto.OptimizationConfig(op_type_configs={"conv": cto.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2048)})
    return cto.linear_quantize_weights(model, config)


def save_compile(model, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    pkg, mlc = folder / (name + ".mlpackage"), folder / (name + ".mlmodelc")
    for path in (pkg, mlc):
        if path.exists():
            shutil.rmtree(path)
    model.save(str(pkg))
    compiled = Path(ct.utils.compile_model(str(pkg), str(mlc)))
    shutil.rmtree(pkg)
    return compiled


def placement(mlc):
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(path=str(mlc), compute_units=ct.ComputeUnit.CPU_AND_NE)
    counts, elsewhere = {}, []
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:
            continue
        kind = type(usage.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
        counts[kind] = counts.get(kind, 0) + 1
        if kind != "NeuralEngine":
            elsewhere.append("%s %s" % (op.operator_name, [o.name for o in op.outputs]))
    return counts, elsewhere


def prompt_ids(model_dir, text_file):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    ids = tokenizer.encode(Path(text_file).read_text()).ids
    if len(ids) < TOKENS:
        sys.exit("the text has fewer than %d tokens" % TOKENS)
    return np.array(ids[:TOKENS])


def references(ckpt, w, ids, hc, d, lowrank, eps):
    """Layer 0's input streams for `ids`, and segment A's output computed by MLX in bfloat16 (the
    library's chunk path) and in float32 (numpy, same dequantized weights)."""
    import mlx.core as mx
    embed = ckpt.dequantized("model.embed_tokens", rows=ids)  # rows, float32
    h32 = np.tile(embed, (1, hc))  # [T, hc * d]

    def bf16(name):
        value, _ = ckpt.raw(name)
        return mx.array(np.ascontiguousarray(value)).view(mx.bfloat16)

    def linear(x, prefix):
        packed, _ = ckpt.raw(prefix + ".weight")
        return mx.quantized_matmul(x, mx.array(np.ascontiguousarray(packed)), bf16(prefix + ".scales"),
                                   bf16(prefix + ".biases"), transpose=True, group_size=64, bits=4)

    p = "model.layers.%d." % LAYER
    hcp, la = p + "attn_hyper_connection.", p + "linear_attn."
    embed_bf = mx.array(embed).astype(mx.bfloat16)
    h = mx.tile(embed_bf, (1, hc))
    normed = mx.fast.rms_norm(h.reshape(TOKENS, hc, d), None, eps).reshape(TOKENS, hc * d) * bf16(hcp + "hc_norm.weight")
    down = linear(normed, hcp + "input_mix_weight_down")
    up = linear(mx.sigmoid(down[:, :lowrank] / hc) * down[:, :lowrank] / hc, hcp + "input_mix_weight_up")
    x = (mx.sigmoid(up).reshape(TOKENS, hc, d) * normed.reshape(TOKENS, hc, d)).mean(axis=1)
    outs = [linear(x, la + "in_proj_" + k) for k in ("qkv", "z", "b", "a")] + [down[:, lowrank:]]
    mlx_out = np.array(mx.concatenate(outs, axis=1).astype(mx.float32))

    g = h32.reshape(TOKENS, hc, d)
    n32 = (g / np.sqrt((g * g).mean(axis=2, keepdims=True) + eps)).reshape(TOKENS, hc * d) * w["norm"]
    down32 = n32 @ w["down"].T
    gate = down32[:, :lowrank] / hc
    up32 = (gate / (1 + np.exp(-gate))) @ w["up"].T
    x32 = ((1 / (1 + np.exp(-up32))).reshape(TOKENS, hc, d) * n32.reshape(TOKENS, hc, d)).mean(axis=1)
    ref32 = np.concatenate([x32 @ w[k].T for k in ("qkv", "z", "b", "a")] + [down32[:, lowrank:]], axis=1)
    return h32, mlx_out, ref32


def errors(out, ref, sizes):
    """Mean abs error / mean abs of the reference, and max abs error, per output."""
    result, start = {}, 0
    for name, size in sizes:
        a, b = out[:, start:start + size], ref[:, start:start + size]
        result[name] = "rel %.4f max %.4g" % (np.mean(np.abs(a - b)) / np.mean(np.abs(b)), np.max(np.abs(a - b)))
        start += size
    return result


LAYER = 0


def main():
    global LAYER
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--formats", default="int8,fp16")
    ap.add_argument("--text", help="a text file of at least %d tokens, read for the check" % TOKENS)
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()
    LAYER = args.layer
    if not args.no_check and not args.text:
        ap.error("--text FILE is required unless --no-check is given")

    config = json.loads((Path(args.model) / "config.json").read_text())
    text = config.get("text_config", config)
    hc, d, lowrank, eps = text["hc_count"], text["hidden_size"], text["hc_lowrank"], text["rms_norm_eps"]
    if text["layer_types"][args.layer] != "linear_attention":
        sys.exit("layer %d is a %s layer: only linear-attention layers have a segment A here"
                 % (args.layer, text["layer_types"][args.layer]))

    ckpt = Checkpoint(args.model)
    started = time.perf_counter()
    w = layer_weights(ckpt, args.layer)
    sizes = [("qkv", w["qkv"].shape[0]), ("z", w["z"].shape[0]), ("b", w["b"].shape[0]),
             ("a", w["a"].shape[0]), ("inject", hc)]
    print("layer %d weights read and dequantized in %.1f s; output channels %s = %d"
          % (args.layer, time.perf_counter() - started, sizes, sum(s for _, s in sizes)), flush=True)

    base = convert(program(w, hc, d, lowrank, eps))
    check = None
    if not args.no_check:
        h32, mlx_out, ref32 = references(ckpt, w, prompt_ids(args.model, args.text), hc, d, lowrank, eps)
        print("MLX bfloat16 vs float32:", errors(mlx_out, ref32, sizes), flush=True)
        check = (h32.T.astype(np.float16)[None, :, None, :], mlx_out, ref32)

    name = "layer%d-segA" % args.layer
    for fmt in args.formats.split(","):
        started = time.perf_counter()
        model = {"fp16": lambda: base, "int8": lambda: int8(base)}[fmt]()
        mlc = save_compile(model, Path(args.out) / fmt, name)
        size = sum(f.stat().st_size for f in mlc.rglob("*") if f.is_file())
        counts, elsewhere = placement(mlc)
        print("%s: %s, %.1f MB, built in %.1f s, ops: %s" % (fmt, mlc, size / 1e6, time.perf_counter() - started, counts))
        for op in elsewhere:
            print("  not on the Neural Engine: " + op)
        if check:
            compiled = ct.models.CompiledMLModel(str(mlc), ct.ComputeUnit.CPU_AND_NE)
            compiled.predict({"h": check[0]})
            started = time.perf_counter()
            y = np.asarray(compiled.predict({"h": check[0]})["y"], dtype=np.float32)[0, :, 0, :].T
            print("  one call %.1f ms (Python)" % ((time.perf_counter() - started) * 1e3))
            print("  vs MLX bfloat16:", errors(y, check[1], sizes))
            print("  vs float32:     ", errors(y, check[2], sizes), flush=True)


if __name__ == "__main__":
    main()
