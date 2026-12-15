"""Whisper large-v3 turbo through Core ML: times each part on a chosen compute unit, and transcribes.

  whisper_coreml.py MODEL_DIR AUDIO [--encoder ne|gpu|cpu|all] [--decoder ne|gpu|cpu|all] [--language fr] [--repeat N]
"""
import argparse, subprocess, sys, tempfile, time, wave
from pathlib import Path
import numpy as np
import coremltools as ct

UNITS = {"ne": ct.ComputeUnit.CPU_AND_NE, "gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu": ct.ComputeUnit.CPU_ONLY, "all": ct.ComputeUnit.ALL}
SOT, EOT, TRANSCRIBE, NO_TIMESTAMPS = 50258, 50257, 50360, 50364
LANGUAGES = {"en": 50259, "fr": 50265, "de": 50261, "es": 50262}

def load(directory, name, unit):
    t0 = time.perf_counter()
    model = ct.models.CompiledMLModel(str(Path(directory) / f"{name}.mlmodelc"), compute_units=UNITS[unit])
    return model, time.perf_counter() - t0

def audio16k(path):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "a.wav"
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", path, str(out)], check=True)
        with wave.open(str(out)) as w:
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    seconds = len(samples) / 16000
    padded = np.zeros(480000, dtype=np.float32)
    padded[: min(len(samples), 480000)] = samples[:480000]
    return padded, seconds

def main():
    p = argparse.ArgumentParser()
    p.add_argument("model"); p.add_argument("audio")
    p.add_argument("--encoder", default="ne"); p.add_argument("--decoder", default="ne")
    p.add_argument("--language", default="fr"); p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--tokenizer", default="")
    a = p.parse_args()
    samples, seconds = audio16k(a.audio)
    mel_model, t_mel_load = load(a.model, "MelSpectrogram", "cpu")
    encoder, t_enc_load = load(a.model, "AudioEncoder", a.encoder)
    decoder, t_dec_load = load(a.model, "TextDecoder", a.decoder)
    print(f"load: encoder on {a.encoder} {t_enc_load:.1f} s, decoder on {a.decoder} {t_dec_load:.1f} s", flush=True)
    for run in range(a.repeat):
        t0 = time.perf_counter()
        mel = mel_model.predict({"audio": samples.astype(np.float16)})["melspectrogram_features"]
        t1 = time.perf_counter()
        embeds = encoder.predict({"melspectrogram_features": mel.astype(np.float16)})["encoder_output_embeds"]
        t2 = time.perf_counter()
        keys = np.zeros((1, 5120, 1, 224), dtype=np.float16); values = np.zeros_like(keys)
        padding = np.full((1, 224), -10000, dtype=np.float16)
        prompt = [SOT, LANGUAGES[a.language], TRANSCRIBE, NO_TIMESTAMPS]
        tokens, token = [], prompt[0]
        for i in range(223):
            update = np.zeros((1, 224), dtype=np.float16); update[0, i] = 1
            padding[0, i] = 0
            out = decoder.predict({
                "input_ids": np.array([token], dtype=np.int32), "cache_length": np.array([i], dtype=np.int32),
                "key_cache": keys, "value_cache": values, "kv_cache_update_mask": update,
                "encoder_output_embeds": embeds.astype(np.float16), "decoder_key_padding_mask": padding})
            keys[:, :, :, i : i + 1] = out["key_cache_updates"]; values[:, :, :, i : i + 1] = out["value_cache_updates"]
            if i + 1 < len(prompt):
                token = prompt[i + 1]
                continue
            token = int(np.argmax(out["logits"][0, 0]))
            if token == EOT:
                break
            tokens.append(token)
        t3 = time.perf_counter()
        steps = len(tokens) + len(prompt)
        print(f"run {run + 1}: {seconds:.1f} s of audio | mel {1000 * (t1 - t0):.0f} ms | encoder {1000 * (t2 - t1):.0f} ms | "
              f"decoder {1000 * (t3 - t2):.0f} ms for {steps} steps ({1000 * (t3 - t2) / steps:.0f} ms each) | "
              f"total {t3 - t0:.2f} s = {seconds / (t3 - t0):.1f}x realtime", flush=True)
    if a.tokenizer:
        from tokenizers import Tokenizer
        print("text:", Tokenizer.from_file(a.tokenizer).decode(tokens).strip())
    else:
        print("tokens:", tokens[:40])

main()
