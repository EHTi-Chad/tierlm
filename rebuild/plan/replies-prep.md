# Qwen4's replies: what to prepare on the 5080, and the night on the 5090 (Dec 29, 2026)

Chad, Dec 29: prompts are parked at his 18,262 tok/s; replies are next. Prepare everything that needs no 5090 on the 5080 PC,
switched off; he hands the 5090's card over at bedtime for the measuring. **Estimates below are from reading code
(`basalt-agents.md`, which wins over `basalt-replies.md`); nothing here is timed.**

Where we are: his chat page, 0.9.16, 480.3 and 525.9 tok/s (`5090-2026-12-29-chad-0.9.16`); 8.76 ms a check against Basalt's 6.5.
About half the gap is a fixed cost in every check, half the cost of each further word (0.64 ms ours, 0.41 theirs).

## Why the 5080 can't time it
NVFP4 doesn't fit its 16 GB: a check there is about 16 to 22 ms and most of it is experts from RAM. What the 5080 can show:
the same greedy text with a switch on and off, no crash, a kernel's own time in its standalone test, and a stage's own line in
the stage table (`TIERLM_Q4X_PROF=32`) for stages that don't touch the experts.

## To build on the 5080, each behind a switch that is off
One agent at a time edits `q4x_engine.cu` and rebuilds `build-dev`; kernel builders write new files and standalone tests only.
Basalt's code to read first: `C:\dev\referee\basalt-src\src\src\models\qwen4exp\decode` and `serve`. Never copied.

| # | Change | Estimate | Who |
|---|---|---|---|
| 1 | The drafter's taps in one copy a layer, and not copied to the host when nobody reads them | up to 0.1 ms | engine builder |
| 2 | Attention's five products in one launch | part of 0.3 to 0.6 together with 1 and 3 | engine builder |
| 3 | Experts in half-size items | as 2 | engine builder |
| 4 | The drafter's context update and next guess queued beside the head, without the host between | 0.15 to 0.3 ms | engine builder |
| 5 | `TIERLM_Q4X_COMMIT_ASYNC=1`: show on the 5080 that the old crash is gone (long sampled chats, DFlash on) | 0.1 to 0.3 ms | engine builder |
| 6 | DeltaNet's middle in one kernel, state in place: a new kernel file and its own test first | 0.4 to 0.8 ms | kernel builder |
| 7 | The expert plan written by the router's launch, the shared expert on a side stream | 0.5 to 1.2 ms, the least certain | kernel builder, a study first |

Not to copy, they bend the output: Basalt's default choice of how many guesses to check after the words are drawn; lookup
swapped in when its first word equals the drawn guess; `--relaxed-drafting`, `--route-prior`, `--route-tail-skip`.

Proof for each on the 5080: greedy text the same with the switch off and on (`rebuild/results/5080-2026-12-28-replies/sw.sh`),
hidden codes found, a log line that shows the path ran, `scripts\check-cards.bat nvidia` and `amd`.

## Also on the 5080, apart from replies
Experts sent ahead: checked, a fault fixed, on for Qwen4 NVFP4 (`rebuild/results/5080-2026-12-29-ahead-check`). With the model all in
VRAM, as on the 5090, no expert is in RAM and it does nothing, so it doesn't touch the night's timings.

## Built on the 5080 (Dec 29), every switch off
Rows 1 to 6 are in the engine, row 7 as a cheaper plan (`5080-2026-12-29-replies-engine`, `-replies-kernels`). Same greedy text off and on,
sampled chats without a fault, a reviewer found no fault that gives wrong text. No speed for the 5090 is known.
- **The five to try:** `TIERLM_Q4X_GDN_ONE=1` (the clearest gain on the 5080), `TIERLM_Q4X_PLAN_FAST=1` (needs layers whole in VRAM: must say 40 of 40
  there), `TIERLM_Q4X_COMMIT_ASYNC=1`, `TIERLM_Q4X_TAPS_ONE=1`, `TIERLM_Q4X_DFL_BESIDE=1`.
- **One short run only:** `TIERLM_Q4X_ATTN_ONE=1` (slower on the 5080), `TIERLM_Q4X_EX_HALF=1` (no gain there).

**Done in the night of Dec 29: `rebuild/results/5090-2026-12-29-replies`.** Not run: `TIERLM_DRAFT_COST_WHOLE=1`, `TIERLM_DFL_ROUND=32`.

## The night on the 5090 (a session on that PC; ask before the card's first use, never restart his preview unasked)
Arriving: `git status`, `git pull --ff-only`, build this PC's own build (`build-gate-cu12.9`: `tierlm-server`). Then, Qwen4 NVFP4, 256K, f16,
DFlash 2, one job on the card at a time, `bash rebuild/referee/replies-night.sh STEP`, reading each step before the next:
1. `check`: the log lines of all five (`PLAN_FAST` in 40 of 40 layers), the same text, and **free card memory**: `TAPS_ONE` and `DFL_BESIDE` keep more
   graphs on the card, and at 256K little is free. Under about 300 MB free, or a line about a capture that failed: stop, find which.
2. `table`: where the 8.76 ms go today (the last table is from Dec 21). Record it before anything else.
3. `one`, then `five`: ms a check, off and on in turns. `narrow`: the same at checks of 1 to 8 words. Text that differs: that switch is out.
4. `talk`: long sampled chats with all five. The async commit crashed on this card on Dec 21; the likely cause was fixed, never shown.
5. `code`: 12 sampled code replies a side, tok/s: the number against the 560 floor. `prompt`: hidden codes in long prompts, off and on.
6. If time is left: `old` (`TIERLM_Q4X_GDN=1`, `2`, `TIERLM_Q4X_GROUP=1`) and `odd`; `TIERLM_DRAFT_COST_WHOLE=1` and `TIERLM_DFL_ROUND=32` only in sampled replies.
7. Record every run in `rebuild/results/5090-2026-12-29-replies`, `/handoff`, and tell Chad what to turn on. His chat-page
   test decides; nothing goes on by default before it.
