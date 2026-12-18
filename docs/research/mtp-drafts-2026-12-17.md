# Drafts from the model's MTP head, and shared passes (17 December 2026)

Qwen4-35B-A3B comes with a small multi-token-prediction (MTP) head: one extra layer that reads the
model's last state and guesses the tokens that come next. Pommier runs it next to the last stage. The
origin sends its guesses ("drafts") as extra rows of the next pass, and every stage computes them at the
same time as the real next token. Each draft that matches the token the model picks is a trip around
the ring saved. A draft that does not match is thrown away: the text is the model's own choice at every
token.

On 15 December this head gave no net gain and was switched off. Three things changed that:

1. **A better head.** [qengine](https://github.com/NoxalisLab/qengine), an inference engine for the
   same model on two NVIDIA DGX Spark by Damien Schaerer, ships **mtp2**, a version of this head
   retrained on the model's own answers (self-distillation, recipe in its `training/mtp2/`, Apache
   2.0, weights on [Hugging Face](https://huggingface.co/noxalis/qengine-mtp2)). Its guesses stay right
   further down the chain. [`scripts/mtp/convert-mtp2.py`](../../scripts/mtp/convert-mtp2.py) turns
   it into the 4/8-bit layout of an MLX head (about 0.5 GB).
2. **Several drafts per pass**, up to three, chained: each one is guessed from the head's own output
   for the one before.
3. **A confidence gate**, also an idea from qengine: the head stops guessing as soon as the
   probability that all its drafts so far are right falls under 0.7. On prose it often sends none, on
   code it sends three.

## Why this is harder on Apple chips

Every row in a pass reads its own experts: Qwen4 is a mixture of experts and each token picks 8 of
256 in every layer. Generation is limited by how fast a chip reads its memory, so an extra row costs
nearly an extra share of reading. Measured on the M5, 13 layers, after a 256-token prompt:

| Rows in the pass | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| Time | 7.1 ms | 9.2 ms | 11.8 ms | 13.7 ms | 17.9 ms | 22.2 ms |

About +30 % per row (qengine measures about +18 % on its GPUs). A wrong draft is a row paid for
nothing, which is why fixed drafts lose on prose and why the gate matters. The head itself takes about
2.5 ms per draft on the iPad.

## Setup

MacBook Air M5 16 GB (layers 0 to 14, the API), MacBook Air M3 24 GB (15 to 27), iPad Air M4 12 GB
(28 to 39, the output head and the MTP head). Thunderbolt between the Macs, USB-C to the iPad, 0.5 to
0.9 ms per hop. Qwen4-35B-A3B 4-bit, text only, greedy. One run per point, so read a few percent
either way as noise.

## One conversation

Short texts, 300 tokens (441 for the edit), tokens per second:

| Text | Without drafts | 1 draft | 3 drafts, fixed | Up to 3, gate 0.7 |
|---|---|---|---|---|
| Story in French | 34.5 | 34.6 | 24.0 | 34.0 |
| Story in English | 34.5 | 38.0 | 27.4 | 34.7 |
| Python module | 34.5 | 44.0 | 43.8 | 44.0 |
| Edit of a Python file | 34.5 | 46.3 | 57.4 | 56.0 |
| List of countries | 34.5 | 45.8 | 45.6 | 50.2 |

Twelve coding tasks in twelve languages (TypeScript, JavaScript, Python, Swift, C, C++, Ruby, SQL,
Bash, Rust), about 11,500 tokens of code in all, each answer complete:

| | Without drafts | 1 draft | 3 drafts, fixed | Up to 3, gate 0.7 |
|---|---|---|---|---|
| Tokens per second | 33.7 | 40.7 | 41.4 | **48.9** (+45 %) |
| Drafts that held | | 93 % | 83 % | 94 % |
| Tasks whose tests pass | 7 of 11 | 6 of 11 | 8 of 11 | 6 of 11 |

With the gate every task lands between 45 and 54 tokens per second. Drafts that held, by language:
JavaScript 98 %, Python, TypeScript and C 96 to 97 %, SQL and Swift 94 to 95 %, Rust 94 %, C++ and Bash
93 %, Ruby 91 %. The tests that pass move by one or two tasks between runs: the answers differ slightly
(see the limits), they are not worse.

## Several conversations: drafts and shared passes together

Since 16 December the origin can also put one token of several conversations in one pass
(`POMMIER_BATCH_ROWS=1`): the weights that do not depend on the token are read once for all of them.
Drafts and shared passes spend the same budget, the bytes each chip can read per second. Drafts help
when the ring has room; shared passes help when it is full. So the origin uses both, with one rule:

- up to three conversations stepping at once (one per device), each has passes of its own, with drafts;
- above three, drafts stop and the conversations share passes.

Coding agents: [opencode](https://opencode.ai) agents, each on its own copy of a small Python project
with three bugs to find and a feature to add with its tests. Every agent passed its tests in every run.
The agents do not take the same path from run to run (between 24 and 56 answers for one agent), so the
time to finish and the total compare only when the runs wrote about as much.

| Agents at once | Without drafts | With drafts | |
|---|---|---|---|
| 1 | 27.6 tk/s while writing | 42.9 tk/s while writing | +55 % |
| 3 | 252 s, 31.7 tk/s in all | 196 s, 38.0 tk/s in all | 22 % sooner, +20 % |
| 6 | 544 s, 38.7 tk/s in all | not measured cleanly yet | |

"In all" is every token the agents wrote divided by the time of the whole run, which also holds the
prompt reads (about 7,600 tokens of tool descriptions per new session) and the time the agents spend
running their tests.

## Limits

- **The iPad is tight.** With the head, 12 layers and six agents it peaks at 8.7 GB (8.6 GB without the
  head), above the 8 GB it can lend safely, and it reached thermal state 2 in the longest run.
- **The text is not bit-identical to the one produced without drafts.** The layers do not give the
  same rounding for one row and for several, so a near tie between two tokens can fall the other way,
  as when a prompt is read in pieces of another size. Both answers are the model's.
- **The head forgets a little.** A conversation copied from a shared prompt start, or that went
  through a shared pass, gives its head a fresh history: the drafts still work, a little less often.
- **One run per point.** The tables are for orders of magnitude, not for the last percent.

## Try it

On the last device: `POMMIER_MTP_DIR=<head folder>` (from `convert-mtp2.py`),
`POMMIER_DRAFT_DEPTH` (drafts at most, 3) and `POMMIER_DRAFT_CONFIDENCE` (the gate, 0.7; 0 sends every
draft). Shared passes: `POMMIER_BATCH_ROWS=1` on every device, `POMMIER_BATCH_ROWS_ABOVE` (3) and
`POMMIER_BATCH_ROWS_CONCURRENT` (conversations served at once, 8). All of it is experimental and off by
default.

## Next

- **A head of our own**, trained the way mtp2 was, but on what this orchard really runs: the 4-bit
  model (mtp2 learnt from the full-precision one, which does not always pick the same token) and the
  work of coding agents in TypeScript, Swift, Rust, JavaScript and Python (tool calls, file edits, test
  output).
- **A head on the Neural Engine**, smaller and dense, so that drafts no longer take time from the GPU.
- **Drafts copied from the context** (prompt lookup, another idea qengine uses): almost free, and
  strong when an agent rewrites a file it just read.
