#!/usr/bin/env python3
"""Measures an OpenAI-compatible endpoint: time to the first token, generation speed, and
how fast a long prompt is read. Standard library only.

    python3 scripts/measure-speed.py [base-url] [--runs 3] [--tokens 200] [--model NAME]
                                     [--lengths 1000,4000,16000] [--image FILE] [--rounds 2]

The base URL defaults to Pommier's (http://127.0.0.1:11435/v1). Any server speaking the same
API can be measured the same way, which is the point: same questions, same limits, same clock.

Generation speed counts the tokens after the first one over the time after the first one, so
it does not include reading the prompt. Token counts come from the server's `usage` when it
sends one, otherwise from the number of streamed pieces (an approximation, flagged with ~).

`--lengths` reads one prompt of about each length, in tokens of Qwen's tokenizer. `--image`
sends a PNG or JPEG with a one-line question. `--rounds 2` runs everything twice in a row: the
first round is the device cold, the second one the device after the load of the first.
"""
import argparse
import base64
import json
import statistics
import time
import urllib.request

SHORT = "Write ten sentences about autumn."
# Plain text to read, then a one-word answer. One sentence is 23 tokens for Qwen's tokenizer.
SENTENCE = ("The orchard keeper walks the rows at dawn, counting the trees and noting which ones "
            "need pruning before the frost. ")
QUESTION = "\n\nAnswer with the single word: done."


def long_prompt(tokens, run):
    # A prompt read once may be remembered: vary its start so each run really reads it.
    return "Run %d at %d. " % (run, time.time_ns()) + SENTENCE * max(1, round((tokens - 30) / 23.0)) + QUESTION


def ask(base, model, prompt, max_tokens, extra, image=None):
    content = prompt
    if image:
        kind = "jpeg" if image.lower().endswith((".jpg", ".jpeg")) else "png"
        data = base64.b64encode(open(image, "rb").read()).decode()
        content = [{"type": "image_url", "image_url": {"url": "data:image/%s;base64,%s" % (kind, data)}},
                   {"type": "text", "text": prompt}]
    body = {"model": model, "messages": [{"role": "user", "content": content}], "stream": True,
            "max_tokens": max_tokens, "stream_options": {"include_usage": True}}
    body.update(extra)
    request = urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    started = time.monotonic()
    first = None
    pieces = 0
    usage = None
    with urllib.request.urlopen(request, timeout=1800) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    pieces += 1
                    first = first or time.monotonic()
    ended = time.monotonic()
    first = first or ended
    exact = bool(usage and usage.get("completion_tokens"))
    generated = usage["completion_tokens"] if exact else pieces
    return {"first": first - started, "total": ended - started, "generated": generated, "exact": exact,
            "prompt": (usage or {}).get("prompt_tokens"),
            "speed": (generated - 1) / (ended - first) if generated > 1 and ended > first else None}


def spread(values, unit):
    values = [v for v in values if v is not None]
    if not values:
        return "not measured"
    return "%.1f to %.1f %s (median %.1f)" % (min(values), max(values), unit, statistics.median(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:11435/v1")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--model", default="default")
    parser.add_argument("--temperature", type=float, default=0, help="0 keeps the runs comparable")
    parser.add_argument("--lengths", default="2000", help="prompt lengths to read, in tokens, comma separated")
    parser.add_argument("--image", help="a PNG or JPEG sent with a short question")
    parser.add_argument("--rounds", type=int, default=1, help="2: cold, then after the load of the first round")
    arguments = parser.parse_args()
    extra = {"temperature": arguments.temperature}
    lengths = [int(n) for n in arguments.lengths.split(",") if n]
    base, model, count = arguments.base, arguments.model, arguments.runs

    print("endpoint: " + base)
    ask(base, model, "Say ok.", 4, extra)  # warm-up, not counted
    began = time.monotonic()
    for round_number in range(arguments.rounds):
        if arguments.rounds > 1:
            print("round %d, %.0f s after the start:" % (round_number + 1, time.monotonic() - began))
        runs = [ask(base, model, SHORT, arguments.tokens, extra) for _ in range(count)]
        mark = "" if all(r["exact"] for r in runs) else "~"
        print("generation: " + mark + spread([r["speed"] for r in runs], "tk/s")
              + ", %s tokens per run" % "/".join(str(r["generated"]) for r in runs), flush=True)
        print("first token (short prompt): " + spread([r["first"] for r in runs], "s"))
        for length in lengths:
            reads = [ask(base, model, long_prompt(length, i), 4, extra) for i in range(count)]
            rates = [r["prompt"] / r["first"] if r["prompt"] and r["first"] > 0 else None for r in reads]
            print("prompt of %s tokens: first token after " % (reads[0]["prompt"] or "about %d" % length)
                  + spread([r["first"] for r in reads], "s") + ", read at " + spread(rates, "tk/s"), flush=True)
        if arguments.image:
            # The question changes with the run so that nothing of the previous one is reused.
            seen = [ask(base, model, "Run %d. Describe this picture in one sentence." % time.time_ns(), 40, extra,
                        arguments.image) for _ in range(count)]
            print("image: first token after " + spread([r["first"] for r in seen], "s")
                  + ", prompt of %s tokens with the image" % (seen[0]["prompt"] or "?"), flush=True)


if __name__ == "__main__":
    main()
