# RTX 5090, Dec 22 late afternoon: Qwen4 across VRAM, RAM and SSD on the new engine

Unsloth's Qwen4-35B-A3B UD-Q8_K_XL: 62 GB, of which 34 GB experts (Q8_0, 10,240 of 3.3 MB) and a 21.8 GB n-gram table. The experts that
fit neither the card nor RAM are read from the drive through the RAM pool NemoChonk uses (`src/ram_pool.h`); the n-gram table stays on
the drive, its rows for a step asked for together. The pool starts when the experts don't fit the RAM free at load. Off:
`TIERLM_Q4X_POOL=0`. f16 context memory. `build-gate-cu12.9`. Through the API, not in Chad's chat page, not on a real RTX 5080.

## Accuracy: 4,916 tokens, one at a time, no guessing (`rebuild/referee/qwen4-acc.sh`), the card limited to 15.3 GB

| Setup | Perplexity | Right first word | KL to the old engine, first 2,048 / after | Same first word |
|---|---|---|---|---|
| Old engine, VRAM and RAM | 2.832 | 75.6% | | |
| New, VRAM and RAM | 2.826 | 75.7% | 0.0135 / 0.0145 | 96.4 / 96.2% |
| New, VRAM, a 12.6 GB pool (3,750 of the 6,943 experts outside VRAM) and the drive | 2.820 | 75.5% | 0.0149 / 0.0137 | 95.4 / 96.5% |

Guessing, every expert held in place (no moves, no lent VRAM), 12.6 GB pool, temperature 0, one prompt of 120 tokens: 300 tokens the same
with DFlash (826 guesses, 185 kept) and without. With experts moving, as in the app, 3 of 3 replies of 200 tokens differed between
guessing on and off: the card and the processor round differently, and other experts are on the card. That cause is an inference.

## Speed: the 5080 PC imitated (15.3 GB card limit, 32 GB of RAM locked away, 23.9 GB free, a 2 GB/s NVMe), 64K

`rebuild/referee/qwen4-speed.sh`: T 1, top-k 20, top-p .95, min-p .05, replies of 1,024 tokens, in the order run. "Learned" runs
start from the same learned experts. The pool held about 6,200 of the 7,000 to 7,500 experts outside VRAM.

| Setup | Code, tok/s | Average | Essay | Load |
|---|---|---|---|---|
| A PC new to the model, DFlash 4 to 7, cost rule on: python, human, essay | 94 129 | 111 | 103 | 100 s (loads twice) |
| Learned, DFlash: human, nico, castle, python, essay | 131 167 115 133 | **136** | 90 | 45 s |
| Learned, no guessing, same order | 109 122 95 111 | **109** | 97 | 95 s (loads twice) |

- Learned: 0.5 or fewer experts a word from the drive, 0.1 to 1.0 ms. New to the model: 0.3 to 2.3.
- A smaller pool costs a lot: at 12.6 GB, replies of 200 tokens at temperature 0 gave 30, 48, 34 with DFlash (4 to 34 experts a word from
  the drive with the prompt's) and 47, 65, 45 without, which had learned experts by then: not a like-for-like pair.
- No old-engine speed for this file: not run.

## The same build, what it might have broken

| | tok/s |
|---|---|
| Qwen4 NVFP4, all on the card, 256K, DFlash, 2,048 tokens: human, python, essay | 572 608 269 |
| NemoChonk, the 5080 PC imitated (29 GB locked), 32K, learned, 400 tokens: python, essay, human, castle | 57 44 48 44 (48 on average; 59 43 45 49 before) |

## Fixed on the way

- A prompt longer than 16 tokens failed with the pool ("the n-gram history is out of step"): its windows didn't pass on the tokens before
  them. The word-by-word accuracy test can't see this; a chat reply can.
- The same windows dropped what DFlash needs from the prompt. NemoChonk's pool never had a drafter or an n-gram table.

`scripts\check-cards.bat`: NVIDIA sm_75, 86, 89, 120 ok; AMD's 11 targets and the whole app for gfx1201 ok. Compiled only.
