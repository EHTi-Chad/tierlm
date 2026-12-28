# Inkling 2 Mini on our engine, Dec 26, 2026 (5080 PC)

`Inkling-2-Mini-UD-Q8_K_XL.gguf`, 22,867,452,896 bytes, checksum the same as on Hugging Face.

Worked out exactly by `rebuild/referee/plain_ref.cpp` with `ink_ref.inc`: perplexity 12.113 over 300 tokens, 8.812 over 1,300.

Does each part matter? The first 100 tokens with one part taken out (`BREAK=name`), perplexity: nothing out 27.750.

| Out | Perplexity | | Out | Perplexity |
|---|---|---|---|---|
| conv (short convolutions) | 519,725.812 | | loop (messages) | 70.632 |
| gate (output gate) | 565,648.212 | | situ (the experts' soft limits) | 29.100 |
| rel (relative positions) | 1,048.646 | | dyn (taps a word) | 27.779: hardly seen, judge by the distance |
| sink | 252.143 | | res (reading over the depth) | no result: the run never finished |
| clip | 110.211 | | tau (full layers past 8,192 tokens) | can't show in a text this short |

`step.sh NAME IDS EXACT [VAR=value]`: the engine word by word against it. `where.py EXACT IDS LIST`: the distance by position. The ids and exact answers (`i300`, `x300`, `i1300`, `x1300`)
are in `C:\dev\referee\ink` on the 5080 PC.

## The engine against it (evening, quick build `build-dev`, word by word, 8K context, f16)

The first try was refused: the type was missing from `kArchs` in `src/model/load.cpp`. With that one line added it was right at the first run.

| Where the experts were | Tokens | Mean distance | Worst | Same first word |
|---|---|---|---|---|
| VRAM and RAM | 300 | 0.0035 | 0.052 | 96.0% |
| VRAM and RAM | 1,300 | 0.0049 | 0.485 (token 848) | 96.7% |
| the same, `TIERLM_BF16_Q8=0` (the BF16 matrices kept) | 1,300 | 0.0049 | 0.477 (848) | 96.7% |
| VRAM, the rest from the model file, no RAM pool made ("not enough RAM free") | 300 | 0.0030 | 0.034 | 97.0% |
| VRAM and RAM, `TIERLM_HOT=live` | 1,300 | 0.0055 | 0.638 (848) | 97.2% |
| VRAM, an 11.0 GB RAM pool (691 of 1,235 experts), the rest from the SSD | 300 | 0.0032 | 0.044 | 95.7% |

(The program's own figures. `where.py` counts only the 100 likeliest words and reads a little lower.) Nothing jumps past the 1,024-token window.

**Token 848 is the 8-bit rounding of the products' inputs, which every family has, not a mistake.** The exact answer worked out with the same
rounding (`Q8IN=1`, 900 tokens) is 0.0042 from the plain one, with the same rough stretch (tokens 700 to 900: 0.0076 and 0.0126 a hundred) and the same worst token (0.258).

**The RAM pool needs 512 places as large as the largest expert:** with this file's BF16 experts 3.1 GB was too little, 11.0 GB enough (the size between isn't tried).
Without a pool the experts come from the file through Windows' memory: right, its speed not timed.

## Speed: `srv.py`, 128K, f16, no guessing, sampling on, up to 800 tokens, experts in VRAM and RAM, one start each

| | C++ | essay (403, 425, 258 tokens) | C++ again | a 1,020-token prompt | 9,221 tokens |
|---|---|---|---|---|---|
| Automatic setting (13 of 24 layers' experts in VRAM), two starts | 32.2 / 32.5 | 32.5 / 32.5 | 32.5 / 32.5 | 104 / 104 | 103 / 103 |
| VRAM experts following (`hot_experts`, `live_experts`) | 56.7 | 52.9 | 58.0 | 173 | 216 |

Prompts were read 16 tokens at a time (at once since later that evening: below). Three short questions and the code hidden in both prompts: right in all three starts. The replies were read in part.

## Prompts at once (later that evening; `engine/families/inkling/ink_prefill.inc`; `TIERLM_INK_PREFILL=0`: off)

Up to 2,048 tokens a batch. Attention, the convolutions and the mixing over the depth go in pieces of 512 (`TIERLM_INK_PIECE`), the experts take the whole batch.
Whole prompts against the exact answer (`lens.sh`; quick build, 8K context, f16). The distance is that of the last token of each length:

| Where the experts were | Lengths | Mean distance | Worst | Same first word |
|---|---|---|---|---|
| VRAM and RAM | 24 lengths, 40 to 1,270 tokens | 0.0026 | 0.0213 (token 512) | all |
| the same, batches of 512 (`TIERLM_Q4X_PREFILL_MAX=512`) | 520, 900, 1,100, 1,300 | 0.0044 | 0.0079 | all |
| VRAM, 11.0 GB RAM pool, SSD, at once (`TIERLM_POOL_PREFILL=1`) | 64, 200, 300 | 0.0015 | 0.0018 | all |
| the same pool, the loader's own choice (16 at a time; stopped by the time limit after 4 of 6) | 17, 64, 129, 200 | 0.0010 | 0.0058 | 3 of 4: at token 199 two words tie (-1.32406, -1.32409) |

An earlier run with 848 tokens: 0.116 there, the rough word above. Word by word after the kernels changed: 0.0035 over 300 tokens, as before.
With many experts on the drive the loader keeps to 16 at a time: at once 300 tokens copied 12.2 GB, its experts alone took 5.4 s.

**Speed** (`srv.py`, 128K, f16, sampling on, no guessing, VRAM and RAM, one start each; 800 tokens a reply; hidden code right in every prompt):

| | C++ | essay | prompt of 1,020 | 9,221 | 30,438 | C++ after them |
|---|---|---|---|---|---|---|
| Experts following | 53.7 | 61.5 | 2,361 | 1,966 | 1,495 | 51.8 |
| Automatic (11 of 24 layers' experts in VRAM) | 29.0 | 28.9 | 1,672 | 1,780 | 1,410 | 29.0 |
| Automatic, reader off, the same memory kept | 28.9 | 28.9 | 90 | 89 | not timed (my time limit) | |

The reader's 1.04 GB on the card costs the automatic setting two layers of experts: 29.0 tok/s against 32.2 to 32.5 before it. With the experts following no loss is seen.
A 1,300-token prompt by stage (`TIERLM_Q4X_PREFILL_PROF=2`), 595 ms: experts 257, attention over the window 90, its inputs about 85. Made faster on the way: the gates and
the distances' scores (each matrix read once for many columns), the small float matrices (spread over the whole card): 798 to 595 ms, timers on (their detail differs).

## The repeated layers' experts first into VRAM (9 PM; `src/core/placement.cpp`; `TIERLM_LOOP_FIRST=0`: off)

The automatic setting filled VRAM from layer 0 up: layers 0 to 10, five of them among the twelve a word runs three times (6 to 17), so 21 of a word's 48 visits.
Now the repeated ones come first: 33 of 48. They also go to the SSD last when nothing is known yet about which experts are used (not run). The same program, settings and memory, one start each:

| Automatic setting, 11 of 24 layers' experts in VRAM | Expert work in VRAM | C++ | essay | 1,020 | 9,221 | 30,412 | C++ after them |
|---|---|---|---|---|---|---|---|
| Repeated layers first | 69% | 36.1 | 35.9 | 1,918 | 1,903 | 1,478 | 36.1 |
| By number, as before | 44% | 28.9 | 28.8 | 1,670 | 1,776 | 1,413 | 28.9 |

Experts following: 53.7, 58.3, after the prompts 52.0; prompts 2,296 / 1,956 / 1,480: no change to speak of (they were chosen by use already).
Fixed beside it: a prompt read at once told the program only the first pass's experts, and the step before's later passes were counted again; with a RAM pool, a prompt's second window
of 16 was given the first one's experts. Both only decide which experts are kept close, not the text.
Against the exact answer: whole prompts 0.0018 (8 lengths to 1,300), 0.0032 with experts following (4 lengths), word by word 0.0035 (300 tokens). RTX 20 to 50 compile. OLMoE and Qwen3-30B: every number as in preview 9.

## The other families

`ab.py`, OLMoE Q4_K_M all on the card, greedy, 800 tokens, 9 replies each in turns: preview 9's build 482.3 (481.1 to 483.7), this code 481.8 (481.2 to 483.7).
`check-cards.bat nvidia` passes (sm_75, 86, 89, 120), run before the switch was turned on by default (that change is outside the engine library). AMD not compiled.
After the prompt reader: `check-cards.bat nvidia` passes again; OLMoE Q4_K_M and Qwen3-30B-A3B Q4_K_M (VRAM and RAM), prompts of 40 to 900 tokens at once and 24 tokens word by word, preview 9's build
against this code (`reg.sh`, `cmp.py`): every number the same. GLM-4.7-Flash can't run in the quick build (it leaves out Q5_K).
On by default since this evening; `TIERLM_INK=0`: off (the load is refused, checked).
