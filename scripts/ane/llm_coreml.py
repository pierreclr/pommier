"""A small LLM converted for the Neural Engine (ANEMLL layout), driven token by token.

  llm_coreml.py MODEL_DIR [--unit ne|gpu|cpu|all] [--tokens 120] [--prompt "…"]
"""
import argparse, time, glob
from pathlib import Path
import numpy as np
import coremltools as ct
from tokenizers import Tokenizer

UNITS = {"ne": ct.ComputeUnit.CPU_AND_NE, "gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu": ct.ComputeUnit.CPU_ONLY, "all": ct.ComputeUnit.ALL}
p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("--unit", default="ne"); p.add_argument("--tokens", type=int, default=120)
p.add_argument("--prompt", default="Explique en trois phrases pourquoi les pommiers fleurissent au printemps.")
p.add_argument("--context", type=int, default=2048)
a = p.parse_args()
d = Path(a.model); unit = UNITS[a.unit]
t0 = time.perf_counter()
embed = ct.models.CompiledMLModel(str(next(d.glob("*_embeddings.mlmodelc"))), unit)
chunks = [ct.models.CompiledMLModel(c, unit, function_name="infer") for c in sorted(glob.glob(str(d / "*_chunk_*.mlmodelc")))]
head = ct.models.CompiledMLModel(str(next(d.glob("*_lm_head*.mlmodelc"))), unit)
print(f"load on {a.unit}: {time.perf_counter() - t0:.1f} s, {len(chunks)} chunks", flush=True)
tok = Tokenizer.from_file(str(d / "tokenizer.json"))
ids = tok.encode(f"<|im_start|>user\n{a.prompt} /no_think<|im_end|>\n<|im_start|>assistant\n").ids
state = chunks[0].make_state()

def step(token, pos):
    h = embed.predict({"input_ids": np.array([[token]], dtype=np.int32)})["hidden_states"].astype(np.float16)
    mask = np.full((1, 1, 1, a.context), -np.inf, dtype=np.float16); mask[..., : pos + 1] = 0
    position = np.array([pos], dtype=np.int32)
    for chunk in chunks:
        h = chunk.predict({"hidden_states": h, "position_ids": position, "causal_mask": mask, "current_pos": position}, state)["output_hidden_states"].astype(np.float16)
    out = head.predict({"hidden_states": h})
    logits = np.concatenate([out[f"logits{i}"].reshape(-1) for i in range(1, 17)])
    return int(np.argmax(logits))

t1 = time.perf_counter()
for pos, token in enumerate(ids):
    nxt = step(token, pos)
t2 = time.perf_counter()
out, pos = [], len(ids)
eos = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
while len(out) < a.tokens and nxt not in eos:
    out.append(nxt); nxt = step(nxt, pos); pos += 1
t3 = time.perf_counter()
print(f"prompt: {len(ids)} tokens in {t2 - t1:.2f} s ({len(ids) / (t2 - t1):.1f} tk/s, one at a time)")
print(f"generation: {len(out)} tokens in {t3 - t2:.2f} s = {len(out) / (t3 - t2):.1f} tk/s")
print("text:", tok.decode(out).strip()[:400])
