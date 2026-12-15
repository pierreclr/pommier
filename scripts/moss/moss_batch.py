"""MOSS-TTS (8B delay model, MLX) on one Mac, with the codec and the backbone loaded in turn.

The codec (7 GB) is only needed to read a reference voice and to turn generated codes into
sound, so it is never resident while the backbone generates.

  profile  REF.wav  VOICE.npy                 encode a reference voice once (a "voice profile")
  run      MODEL_DIR  JOBS.json  OUT_DIR      generate every job, then decode them all

A job: {"name", "text", "language", "instruction"?, "voice"? (path of a .npy profile),
        "temperature"?, "repetition_penalty"?, "max_tokens"?}
"""
import gc
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np


def gb(n):
    return f"{n / 1e9:.1f} GB"


def profile(ref, out):
    from mlx_audio.codec import MossAudioTokenizer

    codec = MossAudioTokenizer.from_model_dir(None, fallback_source="OpenMOSS-Team/MOSS-Audio-Tokenizer")
    codes = codec.encode_audio(ref, num_quantizers=32)
    mx.eval(codes)
    np.save(out, np.array(codes))
    print(f"{out}: {codes.shape} codes, MLX peak {gb(mx.get_peak_memory())}")


def run(model_dir, jobs_path, out_dir):
    from mlx_audio.audio_io import write as audio_write
    from mlx_audio.tts import load

    jobs = json.loads(Path(jobs_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = load(model_dir, lazy=True)
    processor = model._processor()
    print(f"load: {time.time() - t0:.1f} s", flush=True)

    generated = []
    for job in jobs:
        fields = {"text": job["text"], "language": job.get("language"), "instruction": job.get("instruction")}
        voice = job.get("voice")
        if voice:
            fields["reference"] = [mx.array(np.load(voice), dtype=mx.int32)]
        batch = processor([[processor.build_user_message(**fields)]], mode="generation")
        temperature = float(job.get("temperature", 1.0 if voice else 0.8))
        t0 = time.time()
        outputs = model.generate_delay_pattern_ids(
            batch["input_ids"],
            max_new_tokens=int(job.get("max_tokens", 600)),
            text_temperature=1.5,
            text_top_p=1.0,
            text_top_k=50,
            audio_temperature=temperature,
            audio_top_p=0.95,
            audio_top_k=25,
            audio_repetition_penalty=float(job.get("repetition_penalty", 1.1)),
        )
        outputs = [(start, np.array(ids)) for start, ids in outputs]
        dt = time.time() - t0
        steps = sum(ids.shape[0] for _, ids in outputs)
        print(
            f"{job['name']}: {steps} steps in {dt:.1f} s ({steps / dt:.1f} steps/s), "
            f"prompt {batch['input_ids'].shape[1]} rows, MLX active {gb(mx.get_active_memory())}, "
            f"peak {gb(mx.get_peak_memory())}",
            flush=True,
        )
        generated.append((job, outputs, dt))

    # The backbone leaves before the codec comes.
    model.language_model = None
    model.emb_ext = None
    model.lm_heads = None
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
    print(f"MLX peak overall {gb(mx.get_peak_memory())}")


if __name__ == "__main__":
    if sys.argv[1] == "profile":
        profile(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4])
