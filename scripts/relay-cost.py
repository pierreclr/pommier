#!/usr/bin/env python3
"""What one hand-over between compute units costs on this chip, against the time of a GPU layer.

    python3 scripts/relay-cost.py [--reps 300] [--layers 20] [--work DIR]

A "pass" is one token through LAYERS synthetic layers of Qwen4's expert sizes (8 routed + 1 shared
expert, 2048 -> 512 -> 2048, 4-bit weights) on the GPU through MLX. The script times that pass
whole, then with each kind of hand-over added, and reports the extra time per hand-over:

  - the GPU stopped and started again (`mx.eval` in the middle of the pass);
  - one operation sent to the CPU stream in the middle of the pass, trivial then real;
  - one Core ML call on the Neural Engine, alone at several sizes, then between two halves of
    the pass.

Needs mlx, coremltools and numpy. Nothing is downloaded; a few small Core ML models (60 MB in
all) are written to the work folder.
"""
import argparse
import statistics
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

HIDDEN, INNER, EXPERTS = 2048, 512, 9


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(HIDDEN, INNER, bias=False)
        self.up = nn.Linear(HIDDEN, INNER, bias=False)
        self.down = nn.Linear(INNER, HIDDEN, bias=False)

    def __call__(self, x):
        return self.down(nn.silu(self.gate(x)) * self.up(x))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = [Expert() for _ in range(EXPERTS)]

    def __call__(self, x, shared_on=None):
        y = mx.fast.rms_norm(x, None, 1e-6)
        routed = sum(e(y) for e in self.experts[1:])
        if shared_on is None:
            shared = self.experts[0](y)
        else:
            with mx.stream(shared_on):
                shared = self.experts[0](y)
        return x + routed + shared


def timed(step, reps, warm=40):
    """Median and 95th percentile of `step`, in milliseconds."""
    times = []
    for i in range(reps + warm):
        started = time.perf_counter()
        step()
        if i >= warm:
            times.append((time.perf_counter() - started) * 1000)
    times.sort()
    return statistics.median(times), times[int(len(times) * 0.95)]


def build_coreml(work, experts, tokens):
    """A chain of `experts` experts over `tokens` positions, laid out for the Neural Engine
    (1 x C x 1 x T, float16, 1 x 1 convolutions). Returns the compiled model's path."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    rng = np.random.default_rng(0)

    def weight(out, inp):
        return (rng.standard_normal((out, inp, 1, 1)) / np.sqrt(inp)).astype(np.float16)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, HIDDEN, 1, tokens), dtype=types.fp16)],
                opset_version=ct.target.iOS17)
    def program(x):
        for i in range(experts):
            gate = mb.conv(x=x, weight=weight(INNER, HIDDEN), name="gate%d" % i)
            up = mb.conv(x=x, weight=weight(INNER, HIDDEN), name="up%d" % i)
            x = mb.conv(x=mb.mul(x=mb.silu(x=gate), y=up), weight=weight(HIDDEN, INNER),
                        name="y" if i == experts - 1 else "down%d" % i)
        return x

    # coremltools 9.0 fails in this clean-up pass on a program written with the builder.
    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes({"common::remove_redundant_ops"})
    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
                       compute_precision=ct.precision.FLOAT16, pass_pipeline=pipeline)
    name = str(Path(work) / ("experts%d-tokens%d" % (experts, tokens)))
    model.save(name + ".mlpackage")
    return str(ct.utils.compile_model(name + ".mlpackage", name + ".mlmodelc"))


def placement(path, unit):
    """Where Core ML says it will run each operation: {"NeuralEngine": 3, ...}."""
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(path=path, compute_units=unit)
    counts = {}
    for operation in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
        if usage is None:
            continue
        kind = type(usage.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reps", type=int, default=300)
    parser.add_argument("--layers", type=int, default=20)
    parser.add_argument("--work", default=None, help="folder for the Core ML models (default: a temporary one)")
    parser.add_argument("--skip-coreml", action="store_true")
    arguments = parser.parse_args()
    count, reps = arguments.layers, arguments.reps
    half = count // 2

    layers = [Layer() for _ in range(count)]
    for layer in layers:
        layer.set_dtype(mx.float16)
        nn.quantize(layer, group_size=64, bits=4)
        mx.eval(layer.parameters())
    x = mx.random.normal((1, 1, HIDDEN)).astype(mx.float16)
    mx.eval(x)
    print("mlx %s, %d layers of %d experts, 4-bit, %.2f GB of weights on the GPU"
          % (mx.__version__, count, EXPERTS, mx.get_active_memory() / 1e9))

    def run(split_every=0, cpu_hops=(), cpu_shared=()):
        h = x
        for i, layer in enumerate(layers):
            h = layer(h, mx.cpu if i in cpu_shared else None)
            if i in cpu_hops:
                h = mx.multiply(h, mx.array(1.0, dtype=mx.float16), stream=mx.cpu)
            if split_every and (i + 1) % split_every == 0 and i + 1 < count:
                mx.eval(h)
        mx.eval(h)
        return h

    whole, whole95 = timed(run, reps)
    print("\npass whole: %.3f ms (p95 %.3f), %.3f ms per layer" % (whole, whole95, whole / count))

    def report(label, value, p95, hand_overs):
        print("  %-46s %.3f ms (p95 %.3f)  -> %+.3f ms per hand-over"
              % (label, value, p95, (value - whole) / hand_overs))

    print("\nGPU stopped and started again (mx.eval inside the pass):")
    for every in (half, 5, 2, 1):
        extra = (count - 1) // every
        report("eval every %d layers (%d extra)" % (every, extra), *timed(lambda: run(split_every=every), reps), extra)

    print("\none trivial operation on the CPU stream between two GPU layers:")
    for hops in ((half - 1,), tuple(range(4, count - 1, 5)), tuple(range(count - 1))):
        report("%d hop(s) to the CPU and back" % len(hops), *timed(lambda: run(cpu_hops=hops), reps), len(hops))

    print("\nthe shared expert of a layer on the CPU stream, the 8 routed ones on the GPU:")
    expert = layers[0].experts[0]
    on_gpu, _ = timed(lambda: mx.eval(expert(x)), reps)
    def expert_on_cpu():
        with mx.stream(mx.cpu):
            y = expert(x)
        mx.eval(y)
    on_cpu, _ = timed(expert_on_cpu, reps)
    print("  one expert alone: %.3f ms on the GPU, %.3f ms on the CPU (same 4-bit weights, no copy)" % (on_gpu, on_cpu))
    for shared in ((half,), tuple(range(count))):
        report("in %d layer(s)" % len(shared), *timed(lambda: run(cpu_shared=shared), reps), len(shared))

    if arguments.skip_coreml:
        return
    import coremltools as ct
    work = arguments.work or tempfile.mkdtemp(prefix="relay-cost-")
    Path(work).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    print("\nCore ML calls (coremltools %s, from Python: a call includes the wrapping of its arrays)." % ct.__version__)
    print("Core ML chooses the unit itself: a model too small stays on the CPU whatever is asked.")
    models, on_engine = {}, {}
    for experts, tokens in ((1, 1), (4, 1), (16, 1), (1, 64), (1, 512)):
        path = build_coreml(work, experts, tokens)
        sample = rng.standard_normal((1, HIDDEN, 1, tokens)).astype(np.float16)
        row = "  %2d expert(s) x %3d token(s):" % (experts, tokens)
        for label, unit in (("Neural Engine", ct.ComputeUnit.CPU_AND_NE), ("CPU", ct.ComputeUnit.CPU_ONLY)):
            started = time.perf_counter()
            model = ct.models.CompiledMLModel(path, unit)
            model.predict({"x": sample})
            loaded = time.perf_counter() - started
            median, p95 = timed(lambda: model.predict({"x": sample}), reps)
            try:
                where = "+".join(sorted(placement(path, unit)))
            except Exception as error:  # the plan is a check, not the measurement
                where = "plan not read (%s)" % type(error).__name__
            row += "  asked %s: %.3f ms (p95 %.3f, first call %.2f s, runs on %s)" % (label, median, p95, loaded, where)
            if label == "Neural Engine":
                models[experts, tokens] = model
                if where == "NeuralEngine":
                    on_engine[experts, tokens] = median
        print(row, flush=True)
    if (4, 1) in on_engine and (16, 1) in on_engine:
        each = (on_engine[16, 1] - on_engine[4, 1]) / 12
        print("  -> on the Neural Engine, one token: %.3f ms per expert, %.3f ms for the call itself"
              % (each, on_engine[4, 1] - 4 * each))

    print("\na Core ML call between two halves of the GPU pass (GPU -> numpy -> Core ML -> MLX -> GPU):")
    def relay(model):
        h = x
        for layer in layers[:half]:
            h = layer(h)
        handed = np.asarray(h.astype(mx.float32)).reshape(1, HIDDEN, 1, 1).astype(np.float16)
        back = model.predict({"x": handed})["y"]
        h = h + mx.array(back.reshape(1, 1, HIDDEN)).astype(mx.float16) * 0
        for layer in layers[half:]:
            h = layer(h)
        mx.eval(h)
    split, _ = timed(lambda: run(split_every=half), reps)
    for key in ((1, 1), (4, 1)):
        median, p95 = timed(lambda: relay(models[key]), reps)
        print("  %-46s %.3f ms (p95 %.3f)  -> %+.3f ms over the whole pass, %+.3f over the pass split once"
              % ("%d expert(s), asked for the Neural Engine" % key[0], median, p95, median - whole, median - split))


if __name__ == "__main__":
    main()
