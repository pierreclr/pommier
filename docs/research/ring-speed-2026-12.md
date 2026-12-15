# Where a ring loses its speed (10–11 December 2026)

**Question.** A 4-bit Qwen4-35B-A3B shared between a MacBook Air M5 (16 GB, 23 layers) and an
iPad Air M4 (12 GB, 17 layers, cabled) ran at 8 tokens/s in the app, where an early command-line
test had shown 19 to 30. Which part waits when it should not?

**Verdict.** Four separate causes, each found by measuring one device alone and then the ring.
With all four corrected the same pair runs at 23 to 28 tokens/s, answers the next turn of a chat
in 0.2 s, and wakes from a pause in 0.3 s. A second pair (two Macs over Wi-Fi) went from 11.5 to
28 tokens/s with the model's draft head.

| Cause | Symptom | Correction | Effect |
|---|---|---|---|
| A slice larger than Metal's working set was not wired at all | iPad: 66–77 ms a token for 17 layers | Wire up to 95 % of the working set | 8 → 16 tokens/s |
| The GPU slows down when it idles between two tokens | Every stage two to three times slower in a ring than alone | The stage's thread repeats a tiny product while it waits | 16 → 23–28 tokens/s |
| The system takes idle weights back on a Mac short of memory | First token 10–31 s after a minute's pause | The same product, four times a second, while a stage is loaded | 0.3 s |
| Every request read the whole chat again | First token grows with the chat | Keep the conversation when the prompt continues it | 4.1 s → 0.26 s at 1 000 tokens |

A fifth lever adds speed instead of giving it back: the model's multi-token prediction head
(below).

## An idle GPU is a slow GPU

`pommier check-chunks --layers 0..<20 --tokens 200 --chunk-size 1` runs one device's layers a
token at a time. `POMMIER_CHECK_PAUSE_MS` adds a rest before each token, as a stage rests while
the others compute; `POMMIER_CHECK_PAUSE_KIND` chooses what the thread does during the rest.
MacBook Air M5, layers 0..<20, computing time per token:

| Rest before each token | Time per token |
|---|---|
| none | 11.5 ms |
| 5 ms, sleeping | 20.4 ms |
| 20 ms, sleeping | 30.4 ms |
| 40 ms, sleeping | 33–35 ms |
| 40 ms, CPU kept busy | 19.3 ms |
| 40 ms, GPU kept busy (64×64 product in a loop) | 11.3 ms |

The size of the product does not matter (64, 256 or 1 024: the same within 2 %), so the smallest
is used. In a ring of two, each device rests about half of the time: both ran at their "40 ms of
rest" speed. `POMMIER_KEEP_WARM=0` turns the correction off for comparison.

Cost: the GPU never idles during a generation and for one second after it. Not measured: the
energy this takes on battery.

## Weights taken back during a pause

With 5 % of its memory free and 3.4 GB of swap in use, the Mac answered the first request after
a minute's pause in 10 to 31 s. A `sample` of the process during the wait showed the stage's
thread in `mlx::core::Event::wait` and Metal's command queue in
`IOGPUCommandQueueSubmitCommandBuffers` for the whole sample: the kernel was bringing the
weights back before it would run the first command buffer, although MLX's wired limit covered
them. One small submission every 250 ms keeps them: first token 0.30 s after 5 s of rest, 0.33 s
after 80 s, 0.32 s after 150 s.

## The same chat, read once

The origin remembers the tokens the stages have read (prompt, then generated tokens). A prompt
that starts with all of them keeps the conversation; only the rest is read. Three turns of one
chat, 1 023 tokens of context at the second turn: first token after 4.1 s, 0.26 s, 0.21 s.
A prompt that does not continue the last conversation exactly (another chat, an edited message,
reasoning that the template drops from the history) is read from the start as before; so is any
prompt with an image.

## The model's draft head (MTP), development only

Qwen4 ships a one-layer head that reads the model's final streams and the next token, and
proposes the token after it. `POMMIER_MTP_DIR` loads it next to the last stage. Each pass then
carries two rows, the next token and the head's draft of the following one: when the draft is
the token the model would have chosen, one trip around the ring gives two tokens. When it is
not, every stage takes the second row back (the recurrent layers keep a checkpoint after the
first row) and the next pass carries a new draft.

Two Macs (M5, layers 0..<20; M3 24 GB, layers 20..<40 and the head) over Wi-Fi, 250 tokens,
greedy, before the GPU correction above:

| Text | Drafts that held | Tokens/s without | with |
|---|---|---|---|
| Short story | 56 % | 12.4 | 19.0 |
| Explanation in French | 65 % | 12.2 | 19.7 |
| Python function | 92 % | 13.4 | 22.6 |
| List of countries | 94 % | 12.8 | 23.0 |

With the GPU kept busy as well, the Python prompt gives 19.9 tokens/s without drafts and 28.0
with. A two-row pass costs 1.25 times a one-row pass on the M5 and about 1.1 times on the M3;
the head itself takes about 5 ms a pass.

Limits:

- The text is not token-for-token the one produced without drafts. This model's layers do not
  give bit-identical states for one row and for several (`check-chunks`: mean difference 0.016
  on values up to 30, with or without a rewind), so a near tie between two tokens can fall the
  other way. `POMMIER_CHECK_REWIND` compares one row at a time with two-row passes whose second
  row is always taken back: the difference is the same as between chunk sizes, which is how the
  rewind was checked.
- Only the greedy loop of `pommier run` sends drafts. The app's sampler does not yet.
- The head and the copy of the token embeddings it needs take about 0.8 GB on the last device.
  The M5 + iPad pair has 0.2 GB to spare with the 4-bit model: it needs a third device or a
  smaller quantization.
- The pass travels in today's messages (a marker before the ids, rows and draft packed in the
  candidate list). The wire protocol should carry them as fields before this leaves development.

## Splitting a layer between two Macs does not pay

Measured with MLX's distributed primitives (ring backend), two processes: an `all_sum` of 2 048
half-floats takes 0.06 ms between two processes on one Mac and 8 ms (p95 11 ms) between two Macs
over Wi-Fi. Sharing the nine experts of a layer between two machines would save about 0.06 ms a
layer (the experts are 0.33 ms of a layer, most of it fixed cost), 2.4 ms a token over 40 layers,
and needs at least 40 exchanges a token. The exchange costs as much as it saves before any
network is involved. Not measured: a Thunderbolt link; the experts were synthetic tensors of the
model's sizes.

## What still varies

- Over an hour of repeated runs the pair drifted from 27–28 to 23–24 tokens/s; the iPad's output
  head went from 4 ms to 8 ms a token. Heat is the likely cause; it was not measured on the iPad.
- About one run in six of the pair was slower for its whole length (gap between tokens 53–55 ms
  instead of 36 ms). The Mac's thermal state stayed nominal. Not explained.
- Raising the stage thread to the user-interactive class did not help.

## Follow-up, 11 December: two things that did not help, one that explains the spread

**Wiring more of the last slice.** On the 12 GB tablet the slice (8.71 GB) is larger than the
Metal working set (8.59 GB), so 95 % of the working set leaves 0.55 GB unwired. Raising the
share to 99 % (wired limit 8.50 GB) was tried twice: both times the slice loaded, then the app
stopped answering within seconds and was restarted by the system. 95 % stays; the knob was
removed.

**The slow answer in six.** It is not tied to a prompt: the same prompt at temperature 0 gives
30 tk/s on one run and 20 tk/s on the next. The tablet's own time per token barely moves
(17.8 to 19.6 ms), so the extra 10 to 15 ms is on the origin Mac.

**What the Mac is doing meanwhile.** With 11.6 GB of 16 GB wired for the slice, everything else
on the Mac lives in what is left. During a 10 s answer the system compressed or swapped between
110 000 and 380 000 pages; the fastest runs (29.8 tk/s) sit at the low end and the slowest
(19.8 tk/s) at the high end, with mixed cases in between. Measured with the Mac in ordinary
use (terminal, three assistant sessions, 6 % of memory free). Overnight, with the Mac idle,
the same pair held 27 to 28 tk/s on five runs in six. A 16 GB origin carrying 23 of 40 layers
has no slack for anything else; the remedy is a smaller origin share (a third device, or a
smaller quantization), not a setting.
