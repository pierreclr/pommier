# Converts the mtp2 draft head of qengine to the layout and the mixed quantization of an MLX MTP head.
#
# mtp2 is a retrained multi-token-prediction head for Qwen4-35B-A3B by Damien Schaerer, published
# with qengine (https://github.com/NoxalisLab/qengine) under the Apache 2.0 licence. Its weights are
# not part of this repository: download `mtp2.safetensors` from https://huggingface.co/noxalis/qengine-mtp2
#
#   python3 convert-mtp2.py HEAD_DIR mtp2.safetensors OUT_DIR
#
# HEAD_DIR is the head folder Pommier already loads with POMMIER_MTP_DIR (config.json, mtp.safetensors
# and embed.safetensors, here taken from mlx-community/Qwen4-35B-A3B-oQ4e-mtp). Every tensor of mtp2 is
# quantized like its counterpart there (4 bits, 8 bits for the parts the mixed quantization keeps at 8);
# the few tensors mtp2 does not have are kept from HEAD_DIR. OUT_DIR gets the same three files.
# Needs mlx (pip install mlx).
import json, sys, shutil, pathlib
import mlx.core as mx
old_dir, new_file, out_dir = map(pathlib.Path, sys.argv[1:4])
cfg = json.load(open(old_dir / "config.json"))
q = cfg["quantization"]
old = mx.load(str(old_dir / "mtp.safetensors"))
new = mx.load(str(new_file))
src = {}
for k, v in new.items():
    if k.endswith("mlp.experts.gate_up_proj"):
        base = k.replace("experts.gate_up_proj", "switch_mlp.")
        half = v.shape[1] // 2
        src[base + "gate_proj"] = v[:, :half, :]
        src[base + "up_proj"] = v[:, half:, :]
    elif k.endswith("mlp.experts.down_proj"):
        src[k.replace("experts.down_proj", "switch_mlp.down_proj")] = v
    else:
        src[k[:-len(".weight")] if k.endswith(".weight") else k] = v
out = {}
report = []
for name in sorted({k.rsplit(".", 1)[0] for k in old}):
    if name + ".scales" in old:
        spec = q.get(name, {"bits": q["bits"], "group_size": q["group_size"]})
        b, g = spec["bits"], spec["group_size"]
        ref = mx.dequantize(old[name + ".weight"], old[name + ".scales"], old[name + ".biases"], group_size=g, bits=b).astype(mx.float32)
        if name in src:
            w = src[name].astype(mx.bfloat16)
            assert w.shape == ref.shape, (name, w.shape, ref.shape)
            wq, s, bi = mx.quantize(w, group_size=g, bits=b)
            out[name + ".weight"], out[name + ".scales"], out[name + ".biases"] = wq, s.astype(mx.bfloat16), bi.astype(mx.bfloat16)
            rel = (mx.linalg.norm((w.astype(mx.float32) - ref).flatten()) / mx.linalg.norm(ref.flatten())).item()
            report.append((name, f"{b}b", rel))
        else:
            for s in (".weight", ".scales", ".biases"):
                out[name + s] = old[name + s]
            report.append((name, "kept from old", None))
    else:
        key = name + ".weight"
        if name in src:
            w = src[name].astype(old[key].dtype)
            assert w.shape == old[key].shape, (name, w.shape, old[key].shape)
            out[key] = w
            a, r = w.astype(mx.float32), old[key].astype(mx.float32)
            report.append((name, "plain", (mx.linalg.norm((a - r).flatten()) / mx.linalg.norm(r.flatten())).item()))
        else:
            out[key] = old[key]
            report.append((name, "kept from old", None))
unused = set(src) - {r[0] for r in report}
for r in report:
    print(f"{r[0]:70s} {r[1]:14s} {'' if r[2] is None else f'rel diff {r[2]:.4f}'}")
print("unused mtp2 tensors:", sorted(unused))
assert set(out) == set(old), set(old) ^ set(out)
out_dir.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(out_dir / "mtp.safetensors"), out, metadata={"format": "mlx"})
for f in ("config.json", "embed.safetensors"):
    shutil.copy2(old_dir / f, out_dir / f)
print("written", out_dir)
