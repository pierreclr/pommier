#!/usr/bin/env python3
"""The vision tower of Qwen4-35B-A3B as a Core ML program for the Neural Engine, one image size.

The tower (Qwen3VLVision.VisionModel in mlx-swift-lm) is rebuilt with the MIL builder from the
local weights (bfloat16 in the checkpoint, not quantized: widened to float32 exactly, then stored
as float16):

    image [1, 3, H, W] float16, already resized and normalised ((x / 255 - 0.5) / 0.5, RGB)
      -> patch embedding: conv 16x16 stride 16. The checkpoint's kernel covers 2 frames; a still
         image is the same frame twice, so the two temporal halves of the kernel are summed.
      -> + position embedding: the 48x48 table interpolated to the grid (bilinear), a constant
      -> 27 blocks on [1, 1152, 1, S]: layer norm, qkv as a 1x1 conv, 2-D rotary positions
         (constants), attention over the whole image, 1x1 conv; layer norm, MLP as 1x1 convs
      -> merger: layer norm, then 2x2 merge + linear as one conv 2x2 stride 2, GELU, 1x1 conv
    features [1, 2048, H/32, W/32]: one column per image token, rows of the image in order,
    which is the order of the image placeholders in the prompt.

The library orders the patches by 2x2 block; here they stay in raster order all along, which the
attention does not see (positions travel with each token), and the merger's 2x2 conv picks the
same four patches per token as the library's reshape.

Layer norms run in float16: the centred values are first divided by their largest magnitude, so
the sum of squares cannot overflow.

    python convert-vision.py convert [--height 896 --width 1408] [--out DIR]
    python convert-vision.py plan                       where Core ML places each op
    python convert-vision.py reference --image PATH     MLX features (bfloat16 and float32)
    python convert-vision.py check [--unit ne]          Core ML against the MLX references
    python convert-vision.py time --unit ne|gpu|cpu [--runs 5]

Default size 1408x896: what the processor (1,280-token budget, multiples of 32) gives a
2560x1664 full-screen capture of a 13-inch MacBook Air: 88x56 patches, 1,232 image tokens.

Needs coremltools 9, mlx, numpy and PIL. The default weights and output folders are under
$POMMIER_MODELS (default ~/models).
"""
import argparse
import ctypes
import json
import math
import os
import resource
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

MODELS = Path(os.environ.get("POMMIER_MODELS", str(Path.home() / "models")))
DEFAULT_WEIGHTS = MODELS / "Qwen4-35B-A3B-4bit-vision-files/model.safetensors"
DEFAULT_OUT = MODELS / "qwen4-vision-coreml"
PREFIX = "model.vision_tower."
EPS = 1e-6


# ---------------------------------------------------------------- weights and constants

class Weights:
    """Tensors of the tower's safetensors file, memory-mapped, widened to float32."""

    def __init__(self, file):
        self.file = Path(file)
        with open(self.file, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.start = 8 + n

    def __call__(self, name):
        entry = self.header[PREFIX + name]
        begin, end = entry["data_offsets"]
        data = np.memmap(self.file, dtype=np.uint8, mode="r", offset=self.start + begin, shape=(end - begin,))
        if entry["dtype"] == "BF16":
            # bfloat16 is the top half of a float32: exact.
            return (data.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(entry["shape"])
        if entry["dtype"] in ("F32", "F16"):
            return data.view({"F32": np.float32, "F16": np.float16}[entry["dtype"]]).astype(np.float32).reshape(entry["shape"])
        sys.exit("%s is stored as %s: quantized towers are not handled" % (name, entry["dtype"]))


def vision_config(weights_file):
    return json.loads((Path(weights_file).parent / "config.json").read_text())["vision_config"]


def position_table(table, gh, gw):
    """The learned [side*side, C] table interpolated to the grid, raster order: [gh*gw, C] float32."""
    side = int(math.isqrt(table.shape[0]))
    hs = np.arange(gh, dtype=np.float32) * np.float32(side - 1) / np.float32(max(1, gh - 1))
    ws = np.arange(gw, dtype=np.float32) * np.float32(side - 1) / np.float32(max(1, gw - 1))
    hf, wf = hs.astype(np.int32), ws.astype(np.int32)
    hc, wc = np.minimum(hf + 1, side - 1), np.minimum(wf + 1, side - 1)
    dh, dw = (hs - hf)[:, None], (ws - wf)[None, :]
    out = np.zeros((gh * gw, table.shape[1]), dtype=np.float32)
    for hi, wi, weight in ((hf, wf, (1 - dh) * (1 - dw)), (hf, wc, (1 - dh) * dw),
                           (hc, wf, dh * (1 - dw)), (hc, wc, dh * dw)):
        index = (hi[:, None] * side + wi[None, :]).reshape(-1)
        out += table[index] * weight.reshape(-1, 1).astype(np.float32)
    return out


def rotary_angles(gh, gw, head_dim):
    """Angles [gh*gw, head_dim] of the 2-D rotary positions, raster order: (row, column) angles,
    then the same again (the library tiles cos and sin twice over the head)."""
    dim = head_dim // 2
    inv = 1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))
    table = np.outer(np.arange(max(gh, gw), dtype=np.float32), inv).astype(np.float32)
    rows, cols = np.repeat(np.arange(gh), gw), np.tile(np.arange(gw), gh)
    angles = np.concatenate([table[rows], table[cols]], axis=1)
    return np.tile(angles, (1, 2))


# ---------------------------------------------------------------- Core ML program

def build_program(w, cfg, height, width, head_groups):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    patch, merge = cfg["patch_size"], cfg["spatial_merge_size"]
    d, heads, depth = cfg["hidden_size"], cfg["num_heads"], cfg["depth"]
    head_dim = d // heads
    gh, gw = height // patch, width // patch
    s = gh * gw
    f16 = lambda a: np.ascontiguousarray(a, dtype=np.float16)
    conv_w = lambda a: f16(a)[:, :, None, None]

    angles = rotary_angles(gh, gw, head_dim)                       # [S, head_dim]
    # The attention scale head_dim^-0.5 is shared between the queries and the keys.
    root = np.float32(head_dim) ** np.float32(-0.25)
    cos = f16((np.cos(angles) * root).T.reshape(1, 1, head_dim, s))
    sign = np.concatenate([-np.ones(head_dim // 2), np.ones(head_dim // 2)]).astype(np.float32)
    sin = f16((np.sin(angles) * sign[None, :] * root).T.reshape(1, 1, head_dim, s))
    positions = f16(position_table(w("pos_embed.weight"), gh, gw).T.reshape(1, d, gh, gw))
    kernel = w("patch_embed.proj.weight").reshape(d, cfg["in_channels"], cfg["temporal_patch_size"], patch, patch)

    def layer_norm(x, prefix, name):
        centred = mb.sub(x=x, y=mb.reduce_mean(x=x, axes=[1], keep_dims=True, name=name + "_mean"), name=name + "_centred")
        peak = mb.reduce_max(x=mb.abs(x=centred, name=name + "_abs"), axes=[1], keep_dims=True, name=name + "_peak")
        peak = mb.maximum(x=peak, y=np.float16(2.0 ** -14), name=name + "_peak_floor")
        y = mb.real_div(x=centred, y=peak, name=name + "_scaled")
        var = mb.reduce_mean(x=mb.mul(x=y, y=y, name=name + "_squares"), axes=[1], keep_dims=True, name=name + "_var")
        # eps / peak^2 as (sqrt(eps) / peak)^2; square(), not mul(t, t) (wrong on the Neural Engine).
        small = mb.mul(x=mb.inverse(x=peak, epsilon=np.float16(0), name=name + "_inv_peak"),
                       y=np.float16(np.sqrt(EPS)), name=name + "_eps_root")
        var = mb.add(x=var, y=mb.square(x=small, name=name + "_eps"), name=name + "_var_eps")
        # centred / (peak * std) as (centred / sqrt(peak)) * (1 / (sqrt(peak) * std)): next to a
        # channel in the thousands, centred / peak would put the ordinary channels among the
        # float16 subnormals (below 6e-5), where they lose their precision or are flushed to zero.
        inv_root = mb.rsqrt(x=peak, name=name + "_inv_root_peak")
        y = mb.mul(x=mb.mul(x=centred, y=inv_root, name=name + "_half_scaled"),
                   y=mb.mul(x=inv_root, y=mb.rsqrt(x=var, name=name + "_inv_std"), name=name + "_factor"), name=name + "_unit")
        y = mb.mul(x=y, y=f16(w(prefix + ".weight")).reshape(1, -1, 1, 1), name=name + "_gain")
        return mb.add(x=y, y=f16(w(prefix + ".bias")).reshape(1, -1, 1, 1), name=name)

    def rotate(x, name):
        # x * cos + rotate_half(x) * sin, the sign of rotate_half folded into `sin`.
        a, b = mb.split(x=x, num_splits=2, axis=2, name=name + "_halves")
        swapped = mb.concat(values=[b, a], axis=2, name=name + "_swapped")
        return mb.add(x=mb.mul(x=x, y=cos, name=name + "_cos"), y=mb.mul(x=swapped, y=sin, name=name + "_sin"), name=name + "_rot")

    def attention(x, p, name):
        qkv = mb.conv(x=x, weight=conv_w(w(p + "qkv.weight")), bias=f16(w(p + "qkv.bias")), name=name + "_qkv")
        q, k, v = mb.split(x=qkv, num_splits=3, axis=1, name=name + "_split")
        q = rotate(mb.reshape(x=q, shape=[1, heads, head_dim, s], name=name + "_q"), name + "_q")
        k = rotate(mb.reshape(x=k, shape=[1, heads, head_dim, s], name=name + "_k"), name + "_k")
        v = mb.reshape(x=v, shape=[1, heads, head_dim, s], name=name + "_v")

        def attend(q, k, v, name):
            scores = mb.matmul(x=q, y=k, transpose_x=True, name=name + "_scores")      # [1, h, S, S]
            probs = mb.softmax(x=scores, axis=-1, name=name + "_probs")
            return mb.matmul(x=v, y=probs, transpose_y=True, name=name + "_mix")       # [1, h, head_dim, S]

        if head_groups == 1:
            out = attend(q, k, v, name)
        else:
            parts = [mb.split(x=t, num_splits=head_groups, axis=1, name=name + "_" + n + "_groups")
                     for t, n in ((q, "q"), (k, "k"), (v, "v"))]
            out = mb.concat(values=[attend(parts[0][g], parts[1][g], parts[2][g], "%s_g%d" % (name, g))
                                    for g in range(head_groups)], axis=1, name=name + "_heads")
        out = mb.reshape(x=out, shape=[1, d, 1, s], name=name + "_merged")
        return mb.conv(x=out, weight=conv_w(w(p + "proj.weight")), bias=f16(w(p + "proj.bias")), name=name + "_proj")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, height, width), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def tower(image):
        x = mb.conv(x=image, weight=f16(kernel.sum(axis=2)), bias=f16(w("patch_embed.proj.bias")),
                    strides=[patch, patch], name="patch_embed")
        x = mb.add(x=x, y=positions, name="positioned")
        x = mb.reshape(x=x, shape=[1, d, 1, s], name="tokens")
        for i in range(depth):
            p, n = "blocks.%d." % i, "b%d" % i
            x = mb.add(x=x, y=attention(layer_norm(x, p + "norm1", n + "_norm1"), p + "attn.", n + "_attn"), name=n + "_after_attn")
            h = layer_norm(x, p + "norm2", n + "_norm2")
            h = mb.conv(x=h, weight=conv_w(w(p + "mlp.linear_fc1.weight")), bias=f16(w(p + "mlp.linear_fc1.bias")), name=n + "_fc1")
            h = mb.gelu(x=h, mode="TANH_APPROXIMATION", name=n + "_gelu")
            h = mb.conv(x=h, weight=conv_w(w(p + "mlp.linear_fc2.weight")), bias=f16(w(p + "mlp.linear_fc2.bias")), name=n + "_fc2")
            x = mb.add(x=x, y=h, name=n + "_out")
        x = layer_norm(x, "merger.norm", "merger_norm")
        x = mb.reshape(x=x, shape=[1, d, gh, gw], name="merger_grid")
        # A merged token is its four patches (row, column within the block) side by side.
        fc1 = w("merger.linear_fc1.weight")
        fc1 = fc1.reshape(fc1.shape[0], merge, merge, d).transpose(0, 3, 1, 2)
        x = mb.conv(x=x, weight=f16(fc1), bias=f16(w("merger.linear_fc1.bias")), strides=[merge, merge], name="merger_fc1")
        x = mb.gelu(x=x, mode="EXACT", name="merger_gelu")
        return mb.conv(x=x, weight=conv_w(w("merger.linear_fc2.weight")), bias=f16(w("merger.linear_fc2.bias")), name="features")

    return tower


def model_name(height, width):
    return "qwen4-vision-%dx%d" % (width, height)


def convert(args):
    import coremltools as ct
    w, cfg = Weights(args.weights), vision_config(args.weights)
    if cfg.get("deepstack_visual_indexes"):
        sys.exit("deepstack mergers are not handled")
    factor = cfg["patch_size"] * cfg["spatial_merge_size"]
    if args.height % factor or args.width % factor:
        sys.exit("height and width must be multiples of %d" % factor)
    t0 = time.perf_counter()
    prog = build_program(w, cfg, args.height, args.width, args.head_groups)
    # coremltools 9.0 fails in this pass on a program written with the builder.
    pipeline = ct.PassPipeline.DEFAULT
    # fuse_elementwise_to_batchnorm turns the layer norms' gain and bias into a batch_norm with
    # mismatched types (float16 gain, float32 mean) and stops the conversion.
    pipeline.remove_passes({"common::remove_redundant_ops", "common::fuse_elementwise_to_batchnorm"})
    model = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                       compute_precision=ct.precision.FLOAT16, pass_pipeline=pipeline)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = model_name(args.height, args.width)
    pkg, mlc = out / (name + ".mlpackage"), out / (name + ".mlmodelc")
    for path in (pkg, mlc):
        if path.exists():
            shutil.rmtree(path)
    model.save(str(pkg))
    del model, prog
    ct.utils.compile_model(str(pkg), str(mlc))
    shutil.rmtree(pkg)
    size = sum(f.stat().st_size for f in mlc.rglob("*") if f.is_file())
    tokens = (args.height // factor) * (args.width // factor)
    print("%s: image %dx%d, %d patches, %d image tokens, %.0f MB, built in %.0f s, peak RSS %.2f GB" % (
        mlc, args.width, args.height, tokens * cfg["spatial_merge_size"] ** 2, tokens, size / 1e6,
        time.perf_counter() - t0, peak_rss() / 1e9), flush=True)


# ---------------------------------------------------------------- measures

def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def footprint():
    """phys_footprint of this process (what Activity Monitor calls memory), in bytes."""
    buffer = (ctypes.c_uint64 * 64)()
    libc = ctypes.CDLL("/usr/lib/libSystem.dylib")
    if libc.proc_pid_rusage(os.getpid(), 2, buffer) != 0:  # RUSAGE_INFO_V2
        return 0
    return buffer[9]  # ri_phys_footprint: after the 16-byte uuid and 7 uint64 fields


def units(name):
    import coremltools as ct
    return {"ne": ct.ComputeUnit.CPU_AND_NE, "gpu": ct.ComputeUnit.CPU_AND_GPU,
            "cpu": ct.ComputeUnit.CPU_ONLY, "all": ct.ComputeUnit.ALL}[name]


def compiled_path(args):
    return Path(args.out) / (model_name(args.height, args.width) + ".mlmodelc")


def plan(args):
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan
    t0 = time.perf_counter()
    p = MLComputePlan.load_from_path(path=str(compiled_path(args)), compute_units=units(args.unit))
    counts, elsewhere = {}, {}
    for op in p.model_structure.program.functions["main"].block.operations:
        usage = p.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:
            continue
        kind = type(usage.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
        counts[kind] = counts.get(kind, 0) + 1
        if kind != "NeuralEngine":
            elsewhere.setdefault(kind, {}).setdefault(op.operator_name, []).append(op.outputs[0].name)
    print("plan for %s (%.0f s): preferred device per op %s" % (args.unit, time.perf_counter() - t0, counts))
    for kind, ops in elsewhere.items():
        for operator, names in ops.items():
            print("  %s: %d x %s, e.g. %s" % (kind, len(names), operator, names[:3]))


def load_image(path, height, width):
    """[3, H, W] float32, resized (bicubic, to exactly the model's size) and normalised."""
    from PIL import Image
    image = Image.open(path).convert("RGB").resize((width, height), Image.BICUBIC)
    return ((np.asarray(image, dtype=np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)


def mlx_features(args, pixels, dtype_name):
    """The library's tower, line for line (patches ordered by 2x2 block, fused attention with
    the head padded from 72 to 80), on its bfloat16 weights or on the same widened to float32."""
    import mlx.core as mx
    import mlx.nn as nn
    cfg = vision_config(args.weights)
    dtype = {"bf16": mx.bfloat16, "f32": mx.float32}[dtype_name]
    raw = mx.load(str(args.weights))
    w = lambda name: raw[PREFIX + name].astype(dtype)
    patch, merge, tp = cfg["patch_size"], cfg["spatial_merge_size"], cfg["temporal_patch_size"]
    d, heads = cfg["hidden_size"], cfg["num_heads"]
    head_dim = d // heads
    gh, gw = args.height // patch, args.width // patch

    # QwenVL.patchify: the image repeated over the temporal patch, rows ordered by merge block.
    frames = np.stack([pixels] * tp)                                           # [T, C, H, W]
    rows = frames.reshape(1, tp, 3, gh // merge, merge, patch, gw // merge, merge, patch)
    rows = rows.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gh * gw, 3 * tp * patch * patch)
    x = mx.array(rows).astype(dtype)

    def linear(x, prefix):
        return mx.addmm(w(prefix + ".bias"), x, w(prefix + ".weight").T)

    def norm(x, prefix):
        return mx.fast.layer_norm(x, w(prefix + ".weight"), w(prefix + ".bias"), EPS)

    def block_order(a):  # raster [gh*gw, n] -> the library's order
        n = a.shape[-1]
        return a.reshape(gh // merge, merge, gw // merge, merge, n).transpose(0, 2, 1, 3, 4).reshape(-1, n)

    x = linear(x, "patch_embed.proj")
    # Bilinear weights in the weights' dtype, as the library computes them.
    table = raw[PREFIX + "pos_embed.weight"].astype(mx.float32)
    if dtype_name == "bf16":
        side = int(math.isqrt(table.shape[0]))
        hs = np.arange(gh, dtype=np.float32) * np.float32(side - 1) / np.float32(max(1, gh - 1))
        ws = np.arange(gw, dtype=np.float32) * np.float32(side - 1) / np.float32(max(1, gw - 1))
        hf, wf = hs.astype(np.int32), ws.astype(np.int32)
        hc, wc = np.minimum(hf + 1, side - 1), np.minimum(wf + 1, side - 1)
        dh, dw = (hs - hf)[:, None], (ws - wf)[None, :]
        pos = mx.zeros((gh * gw, d), dtype=dtype)
        for hi, wi, weight in ((hf, wf, (1 - dh) * (1 - dw)), (hf, wc, (1 - dh) * dw),
                               (hc, wf, dh * (1 - dw)), (hc, wc, dh * dw)):
            index = mx.array((hi[:, None] * side + wi[None, :]).reshape(-1))
            pos = pos + w("pos_embed.weight")[index] * mx.array(weight.reshape(-1, 1)).astype(dtype)
    else:
        pos = mx.array(position_table(np.array(table), gh, gw))
    x = x + mx.array(block_order(np.array(pos.astype(mx.float32)))).astype(dtype)

    angles = mx.array(block_order(rotary_angles(gh, gw, head_dim)))           # [S, head_dim]
    cos, sin = mx.cos(angles)[None, :, None, :], mx.sin(angles)[None, :, None, :]

    def rotate(t):  # [1, S, heads, head_dim]
        half = head_dim // 2
        rotated = mx.concatenate([-t[..., half:], t[..., :half]], axis=-1)
        return (t * cos + rotated * sin).astype(t.dtype)

    largest = 0.0
    pad = [(0, 0), (0, 0), (0, 0), (0, 80 - head_dim)]
    for i in range(cfg["depth"]):
        p = "blocks.%d." % i
        qkv = linear(norm(x, p + "norm1"), p + "attn.qkv").reshape(1, -1, 3, heads, head_dim)
        q, k, v = rotate(qkv[:, :, 0]), rotate(qkv[:, :, 1]), qkv[:, :, 2]
        q, k, v = (mx.pad(t.transpose(0, 2, 1, 3), pad) for t in (q, k, v))
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim ** -0.5, mask=None)[..., :head_dim]
        x = x + linear(a.transpose(0, 2, 1, 3).reshape(-1, d), p + "attn.proj")
        h = linear(norm(x, p + "norm2"), p + "mlp.linear_fc1")
        # gelu_pytorch_tanh
        h = 0.5 * h * (1 + mx.tanh(math.sqrt(2 / math.pi) * (h + 0.044715 * h ** 3)))
        x = x + linear(h, p + "mlp.linear_fc2")
        mx.eval(x)
        largest = max(largest, mx.abs(x.astype(mx.float32)).max().item())
    x = norm(x, "merger.norm").reshape(-1, d * merge * merge)
    x = linear(nn.gelu(linear(x, "merger.linear_fc1")), "merger.linear_fc2")
    out = np.array(x.astype(mx.float32))
    return out, largest, mx.get_peak_memory()


def reference(args):
    pixels = load_image(args.image, args.height, args.width)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    saved = {"pixels": pixels}
    for name in ("f32", "bf16"):
        t0 = time.perf_counter()
        saved[name], largest, peak = mlx_features(args, pixels, name)
        print("MLX %s: features %s, largest hidden magnitude in the blocks %.1f, %.1f s, MLX peak %.2f GB" % (
            name, saved[name].shape, largest, time.perf_counter() - t0, peak / 1e9), flush=True)
    np.savez(out / (model_name(args.height, args.width) + "-reference.npz"), **saved)
    compare("MLX bf16 against MLX f32", saved["bf16"], saved["f32"])


def compare(label, a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    diff = np.abs(a - b)
    cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    print("%s: non-finite %d; max abs diff %.4g (largest reference magnitude %.4g, so %.3g of it); "
          "relative error ||a-b||/||b|| %.4g; mean abs diff %.4g; cosine per token: mean %.6f, min %.6f; whole %.6f" % (
              label, int((~np.isfinite(a)).sum()), diff.max(), np.abs(b).max(), diff.max() / np.abs(b).max(),
              np.linalg.norm(a - b) / np.linalg.norm(b), diff.mean(), cos.mean(), cos.min(),
              (a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b))), flush=True)


def predict(model, pixels):
    out = model.predict({"image": pixels[None].astype(np.float16)})["features"]
    return out.reshape(out.shape[1], -1).T.astype(np.float32)                 # [tokens, 2048]


def check(args):
    import coremltools as ct
    ref = np.load(Path(args.out) / (model_name(args.height, args.width) + "-reference.npz"))
    t0 = time.perf_counter()
    model = ct.models.CompiledMLModel(str(compiled_path(args)), units(args.unit))
    t1 = time.perf_counter()
    out = predict(model, ref["pixels"])
    print("Core ML on %s: load %.1f s, first image %.2f s, features %s" % (
        args.unit, t1 - t0, time.perf_counter() - t1, out.shape), flush=True)
    compare("Core ML fp16 (%s) against MLX f32" % args.unit, out, ref["f32"])
    compare("Core ML fp16 (%s) against MLX bf16" % args.unit, out, ref["bf16"])
    np.save(Path(args.out) / (model_name(args.height, args.width) + "-coreml-%s.npy" % args.unit), out)


def timing(args):
    import coremltools as ct
    reference_file = Path(args.out) / (model_name(args.height, args.width) + "-reference.npz")
    if reference_file.exists():
        pixels = np.load(reference_file)["pixels"]
    else:
        pixels = np.random.default_rng(0).uniform(-1, 1, (3, args.height, args.width)).astype(np.float32)
    before = footprint()
    t0 = time.perf_counter()
    model = ct.models.CompiledMLModel(str(compiled_path(args)), units(args.unit))
    load = time.perf_counter() - t0
    loaded = footprint()
    t0 = time.perf_counter()
    predict(model, pixels)
    first = time.perf_counter() - t0
    runs = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        predict(model, pixels)
        runs.append(time.perf_counter() - t0)
    print("%s, %dx%d: load %.1f s; first image %.2f s; then %d images: median %.3f s, min %.3f, max %.3f; "
          "process footprint %.2f GB before load, %.2f GB loaded, %.2f GB after the runs; peak RSS %.2f GB" % (
              args.unit, args.width, args.height, load, first, args.runs, float(np.median(runs)), min(runs), max(runs),
              before / 1e9, loaded / 1e9, footprint() / 1e9, peak_rss() / 1e9), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=["convert", "plan", "reference", "check", "time"])
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--height", type=int, default=896)
    p.add_argument("--width", type=int, default=1408)
    p.add_argument("--head-groups", type=int, default=1, help="attention computed in this many groups of heads")
    p.add_argument("--unit", default="ne", choices=["ne", "gpu", "cpu", "all"])
    p.add_argument("--image")
    p.add_argument("--runs", type=int, default=5)
    args = p.parse_args()
    if args.command == "reference" and not args.image:
        sys.exit("reference needs --image")
    {"convert": convert, "plan": plan, "reference": reference, "check": check, "time": timing}[args.command](args)


if __name__ == "__main__":
    main()
