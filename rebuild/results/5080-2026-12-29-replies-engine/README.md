# Seven switches for Qwen4's replies, built into the engine. RTX 5080 PC, Dec 29, 2026

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API, not confirmed by Chad. Qwen4-35B-A3B NVFP4, 128K, f16, DFlash 4 (up to 7), VRAM held to 14,500 MB.
**All seven are off unless asked for. Nothing ran on a 5090 or on an AMD card.** The model spills to RAM here (a check takes 21 to 39 ms, 8.76 on the 5090), so times are only a direction.

| Switch | What it does | Same greedy text | Measured on this 5080 |
|---|---|---|---|
| `TIERLM_Q4X_COMMIT_ASYNC=1` (was there) | The kept state is written on a stream of its own | yes | 0.15 to 0.5 ms a check less |
| `TIERLM_Q4X_TAPS_ONE=1` | The drafter's taps: a launch a layer, not a copy a word; not sent to the host when nobody reads them | yes | 0.2 to 0.3 ms less |
| `TIERLM_Q4X_DFL_BESIDE=1` | The drafter's context update and next guess are queued right behind the check; the host no longer sits between | yes | no clear difference as committed (C++ and essay the same; Python's gap is in the start without it) |
| `TIERLM_Q4X_ATTN_ONE=1` (`=4`: only up to 4 words) | Attention's five input products in one launch | yes | kernel alone: faster to 4 words, **slower from 8**. In a check 0.3 to 0.65 ms **more**; with `=4` no clear difference |
| `TIERLM_Q4X_EX_HALF=1` | Experts in half-size work items | yes | **no gain**: kernel alone 0 to 7% slower |
| `TIERLM_Q4X_GDN_ONE=1` | DeltaNet's middle a block a head (`gdn_mid.cuh`) | yes | 0.57 to 0.67 ms less |
| `TIERLM_Q4X_PLAN_FAST=1` | The experts' plan without a walk (`router_plan.cuh`) | yes | in 14 of 40 layers: no difference seen; router alone 0.525 to 0.364 ms at 8 words |

All seven together, 14 of 40 layers' experts whole in VRAM: 38.9 to 37.9 ms a check (Python) and 36.2 to 35.1 (essay). One start.

## The old crash of the async commit
`6ecf7b1` (Dec 21) turned it off: DFlash checks crashed on the 5090 with the fused DeltaNet middle on too. Half an hour later a memory checker found the commit reading an empty address: the zeroing of new memory
overtook the commit table's upload. `3b980be` fixed that; `20c828c` and `19f4abe` fixed missing waits nearby. It was never tried again in long chats. Now, with sampling at 0.7, prompt lookup on, a hidden code in each chat:

| Run | Chats x replies | Words | Faults |
|---|---|---|---|
| async (program before these changes; no log line yet) | 2 x 3 | 5,262 | 0 |
| async, 2 starts | 4 x 2 | 6,810 | 0 |
| async and `TIERLM_Q4X_GDN_MID=1`: **the pair that crashed** | 2 x 3 | 5,319 | 0 |
| async, replies of up to 3,000 words | 1 x 3 | 6,794 | 0 |

No crash. That the fixed fault was the cause is likely, not shown: the crash was on the 5090 and was not made to happen here.

## Log lines (each once a start)
- `engine: the kept state is written on a stream of its own (...; TIERLM_Q4X_COMMIT_ASYNC=1)`
- `engine: the drafter's 5 taps: one launch each, a check's rows stay on the card (TIERLM_Q4X_TAPS_ONE=1)`
- `engine: the drafter's context update and next guess run right behind each check, without the host between (TIERLM_Q4X_DFL_BESIDE=1)`, then after 64, 512 and every 4,096 how many were used
- `engine: attention's 5 input products in one launch, windows of up to 16 tokens (TIERLM_Q4X_ATTN_ONE)`
- `engine: the experts in half-size items (168 and 420 blocks fit the card; TIERLM_Q4X_EX_HALF=1)`
- `engine: DeltaNet's middle in a check: a block a head (TIERLM_Q4X_GDN_ONE=1)`
- `engine: the experts' plan without a walk, in the 14 of 40 layers whose experts are all in VRAM (TIERLM_Q4X_PLAN_FAST=1)`

Asked for and not used: a line with `asked for, not used` and why. **With experts spread over VRAM and RAM in every layer (the default here) `EX_HALF` and `PLAN_FAST` never run**; the test turned hot experts off, so 14 layers were whole.

## Greedy text, off against on
Experts held, the clock out of every choice (`sw.sh`). ms a check. Guesses kept of made are the same in every column of a row.

| Job | Prompt | Off | On | Guesses kept |
|---|---|---|---|---|
| g1, 500 words | Python | 24.67 (program before the changes: 24.67; off again 24.86) | async 24.52 | 387 of 805 |
| | C++ | 25.09 (before: 25.07; again 25.19) | async 24.86 | 379 of 854 |
| | essay | 27.02 (before: 26.73; again 27.01) | async 26.52 | 233 of 1,883 |
| g2, 500 | Python, C++, essay | 23.47, 23.09, 23.87 | taps 23.25, 22.89, 23.56 | 382 of 826, 389 of 791, 236 of 1,862 |
| bs, 500, first version | Python, C++, essay | 22.94, 23.24, 24.54 | beside 23.20, 23.54, 24.90 and 23.17, 23.53, 25.01; with taps 22.86, 23.35, 24.74 | 398 of 749, 381 of 847, 243 of 1,806 |
| at4, 500, as committed | Python, C++, essay | 23.32, 23.11, 25.20 | beside 22.06, 23.10, 25.22; with taps 21.91, 22.79, 24.97 | 391 of 791, 376 of 903, 229 of 1,897 |
| at, 500 | Python, C++, essay | 22.45, 23.86, 24.69 | attention 22.75, 24.51, 25.08 | 391 of 777, 378 of 868, 237 of 1,841 |
| at4, 500 | Python, C++, essay | 23.32, 23.11, 25.20 | attention up to 4 words 22.24, 23.12, 25.21 | as above |
| fg, 500 | Python, C++, essay | 21.97, 23.33, 24.33 | DeltaNet 21.34, 22.66, 23.76; with async 21.29, 22.47, 23.67 | 399 of 728, 372 of 917, 228 of 1,904 |
| whole, 400 | Python, essay | 38.94, 36.14 and 38.85, 36.19 | half-size 38.91, 36.16; plan 38.88, 36.11; all seven 37.89, 35.11 | 306 of 686, 203 of 1,379 |
| all, 900 | Python, C++, essay | 22.82, 24.77, 26.10 | all seven asked for 21.80, 23.79, 25.10 | 726 of 1,239, 687 of 1,526, 456 of 3,108 |
| | short sum, long prompt | 22.80, 34.64 | 21.87, 33.72 | 24 of 165, 128 of 491 |

In "all" the experts were spread as by default, so `EX_HALF` and `PLAN_FAST` didn't run; in "whole" they did, in 14 layers. "all", "whole" and "fg" are the committed code; g1, g2, bs, at and at4 are earlier builds of the same day.

**Every pair gave the same text.** One start a column. The same program twice differs by up to 0.3 ms, and once more: at4's Python without a switch (23.32) is about 1 ms above the three starts after it, so its gap says nothing about a switch.

A run that proved nothing: in g2 the "beside" column had refused itself (the word table was in RAM), so its equal text says nothing. The guess now reads its row from the table in RAM.

## Checks of every width, and other models (the main session, the same evening)
The greedy pairs above nearly always check 8 words, so `ATTN_ONE=4` hardly ran in them (found by a reviewer). With a guess floor of 0.5
(`/api/spec`, `draft_p_min`; `rebuild/referee/replies-night.sh narrow`), 500 words, one start each, experts held, the same text in all three:

| | Python | C++ | essay | checks with 0, 1, ... 7 guesses |
|---|---|---|---|---|
| off | 19.64 | 17.81 | 14.58 | 105 83 66 43 39 30 25 131 |
| the five (`PLAN_FAST` couldn't run) | 18.83 | 17.08 | 13.95 | 105 83 67 44 38 30 26 129 |
| `ATTN_ONE=4` | 19.67 | 17.87 | 14.54 | 105 83 66 43 39 30 25 131 |

- A first try of that step did nothing: the load call ignores `draft_p_min`, every check had 7 guesses (same text there too: 20.08, 26.55, 37.36 off; 19.03, 25.58, 36.38 the five).
- **A pair that differed**, and why: the night script's first run in an empty folder gave other text off and on (3,544 against 3,702 experts in VRAM: the
  first start had nothing learned yet). From equal starts (3,699 both) the same check gave the same text, 20.83 and 19.77 ms. The script now throws a first start away.
- **OLMoE** (all in VRAM, no guessing, 600 words, 3 starts a side in turns; the shared kernels were touched): the same text in all 6 runs; before 521.6 521.5 521.3 and
  520.1 518.0 519.7 tok/s, after 520.3 520.9 520.3 and 519.4 515.3 513.2.
- A reviewer who had not seen the builder's reasoning read the change: no fault that gives wrong text, a stale guess or a crash. `TAPS_ONE` and `DFL_BESIDE`
  keep more graphs on the card: watch its free memory at 256K.

## Sampled chats (0.7, prompt lookup on)
| Switch | Chats x replies | Faults |
|---|---|---|
| `DFL_BESIDE` | 2 x 3, up to 900 words | 0, codes right |
| `GDN_ONE` and async | 2 x 2, up to 700 | 0, codes right |
| `TAPS_ONE` | 2 x 2, up to 700 | 0, codes right |
| `ATTN_ONE` | 2 x 2, up to 700 | 0, codes right |
| `PLAN_FAST` and `EX_HALF`, 14 layers whole | 2 x 2, up to 700 | 0, codes right |
| all seven asked for, 2 starts (`EX_HALF` and `PLAN_FAST` didn't run) | 4 x 2, up to 900 | 0, codes right |

39 replies were searched for loops and broken characters: none. Parts of a few were read: normal text. Nobody read them all.

## How the queued guess stays right
- How many words were kept, the last word and how many random numbers were drawn are read on the card from the check's own report (`k_dfl_next`). The host then compares position, last word and every random number with what it would have sent; if one differs the guess is thrown away and made the usual way.
- What is guessed depends only on words already given. A word new to the draft vocabulary joins it one check later than before. The guess comes back with the chances it was drawn from, so the keep test stays right.
- The first version threw such guesses away: 53 of 64 used and about 0.3 ms a check slower. Now 511 of 512 used.

## The kernels alone (`engine/kernels/tests/replies1_gpu.bat OUTDIR`, everything in VRAM)
Every output bit the same at 1 to 16 words. Us a layer (`kernels-3stages.txt`; `kernels-4stages.txt` is a worse try at the half-size items):

| Words | Experts now | Half-size | Attention in, two launches | One |
|---|---|---|---|---|
| 1 | 27.3 | 28.4 | 37.0 | 33.3 |
| 2 | 42.0 | 42.5 | 37.4 | 36.5 |
| 4 | 64.2 | 65.1 | 42.6 | 41.7 |
| 6 | 91.2 | 94.2 | 47.1 | 47.2 |
| 8 | 119.5 | 121.2 | 49.4 | 52.0 |
| 16 | 190.1 | 203.0 | 69.6 | 75.7 |

A 5090 has twice the units, so the balance can differ there: one short run each decides. `plan_gpu.bat` after the router's change: 992 cases, 0 wrong.

## Not tested
- **The 5090 and every speed there.** RTX 20 to 40 and AMD: see "Compiled". On AMD `ATTN_ONE` and `EX_HALF` say they aren't used; the others would run and never have.
- `PLAN_FAST` and `EX_HALF` in more than 14 of 40 layers. A model wholly in VRAM. 256K context.
- Several chats at once, pictures, other KV types, other models (NemoChonk, Flash-Next), the chat page, the release build.
- Whether the sampled words keep their exact chances was reasoned, not counted.

## Compiled
`scripts\check-cards.bat nvidia`: ok (RTX 20, 30, 40, 50). `amd`: ok (all 11 targets, and the whole server for the RX 9070 family). Compiled only: run on the RTX 5080 alone.

## To run on the 5090
Greedy first (the same text?), order off, on, on, off, then the stage table. `sw.sh` has this PC's folders and port in it: change `AB_WORK`, the model's path and `VRAM`, and set `KV="ctx=262144"`.
```
EXE=<this PC's build>/tierlm-server.exe
bash sw.sh n1 2 python,human,essay 900 off gdn1=TIERLM_Q4X_GDN_ONE=1 plan=TIERLM_Q4X_PLAN_FAST=1
bash sw.sh n2 2 python,human,essay 900 off async=TIERLM_Q4X_COMMIT_ASYNC=1 taps=TIERLM_Q4X_TAPS_ONE=1 beside=TIERLM_Q4X_DFL_BESIDE=1
bash sw.sh n3 2 python,human,essay 900 off attn=TIERLM_Q4X_ATTN_ONE=1 attn4=TIERLM_Q4X_ATTN_ONE=4 half=TIERLM_Q4X_EX_HALF=1
bash sw.sh n4 2 python,human,essay 900 off five=TIERLM_Q4X_GDN_ONE=1,TIERLM_Q4X_PLAN_FAST=1,TIERLM_Q4X_COMMIT_ASYNC=1,TIERLM_Q4X_TAPS_ONE=1,TIERLM_Q4X_DFL_BESIDE=1
```
**Check the log lines first:** `PLAN_FAST` must say 40 of 40 layers there. The async commit crashed on that card once: sampled chats before it is trusted (the folder at the top of `talk.py` to be changed too):
```
CTX=262144 EXE=... python talk.py n5 3 2 3 3000 TIERLM_Q4X_COMMIT_ASYNC=1 TIERLM_Q4X_GDN_ONE=1 TIERLM_Q4X_PLAN_FAST=1 TIERLM_Q4X_TAPS_ONE=1 TIERLM_Q4X_DFL_BESIDE=1
```

Scripts: `sw.sh`, `ab8061.py` (greedy), `talk.py` (sampled chats), `jobs.sh` (which job ran what), `watch.sh`.
