# RTX 5080 PC, Dec 24, late night: sampled MTP guesses in one job on the card

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API (`rebuild/referee/ab.py`), not confirmed by Chad.

## What changed
- **Sampled guesses are drawn on the card in one graph** (`Engine::mtp_chain_dist`, `k_smp_draw_at`): the set number first, then the adaptive rule's extra ones in
  a second graph if they are still worth it. The same random numbers as one at a time, two a guess. `TIERLM_Q4X_CHAIN_DRAWN=0`: as before.
  Only with repeat, presence and frequency penalties off; with one on, guesses go one at a time.
- **The word table may stay in RAM** (`card_reads`): with Qwen3.8-9B it does (1.1 GB, pinned), and one-graph guesses, greedy ones too, needed it on the card. That is also why
  the block's catching up was never folded into the next guess. The card now reads the rows it needs over the bus. `TIERLM_Q4X_WORDS_RAM=0`: as before. NVIDIA only.

## Speed: Qwen3.8-9B-Distill Q8_0 with its MTP block, all on the card, 128K, f16, 3 guesses (adaptive), temperature 1, top-k 20, top-p .95, min-p .05, 800 tokens, three starts each in turns
| | tok/s | ms a check | words a check |
|---|---|---|---|
| Python code, new | 184.2 179.2 183.0 (**182.1**) | 19.57 19.58 19.78 (**19.64**) | 3.60 3.51 3.62 |
| old (both switches off) | 152.9 164.4 158.7 (158.7) | 21.27 21.34 21.18 (21.26) | 3.25 3.51 3.36 |
| Essay, new | 127.8 127.3 127.0 (**127.4**) | 18.75 18.32 18.69 (**18.59**) | 2.40 2.33 2.37 |
| old | 113.7 123.6 120.9 (119.4) | 19.93 20.61 20.88 (20.47) | 2.27 2.55 2.52 |

The gain is the time a check: 8% less on code, 9% on the essay. The rest of the tok/s difference on code is words a check, which moves with the text drawn: not a gain of this change.
Catching up went from 1.8 to 1.9 ms to 0.0 of its own; guessing, catching up now inside it, stayed at 5.7 to 7.1 ms.

## Is it right?
- Each guess against the host's draw from the same list with the same numbers (`TIERLM_Q4X_DRAWN_CHECK=1`): 1,792, none different.
- Each guess's list against the one-at-a-time way (`=2`): 768 lists, the same length, chances off by 0.000000 at most.
- Greedy, new / old, 500 tokens each of code and essay: the same text. 188.9 / 173.7 and 124.6 / 120.0 tok/s, one start.
- The start and end of a code reply and an essay were read: right. (Earlier single starts with checks on: 168.3 / 173.4 on code, 123.4 / 118.7 on the essay, new / old.)
- Qwen4 UD-Q4_K_M with its MTP block (DFlash off, 3 guesses, experts in RAM, 300 tokens): 256 lists and draws, none different; the start of the reply was read: right.
- **NemoChonk UD-Q8_K_XL, 2 guesses, 300 tokens: not proven.** It made only 74 guesses and the check then printed every 256 (now every 32), so no count was seen. The reply read was right, no error.
- `check-cards.bat nvidia`: ok (sm_75, 86, 89, 120).

- **NemoChonk again, later the same night, commit `cc6db4c`'s program: exact.** 2 guesses, 128K, f16, temperature 1, three replies of 600 tokens: 928 lists, the same length, chances off by
  0.000000 at most; 672 draws, none different. All three replies read: they make sense, all of it the model's thinking (600 tokens ended before an answer). Speed with the check on and no
  learned experts for this setup, so not its real speed: Python 17.3, C++ 19.8, essay 18.9 tok/s; 1.46, 1.14 and 1.09 words a check. Load 418 s: it loaded twice, because it needed 2.2 GB
  kept free on the card and not 0.5 (remembered after the first time, says its log).

## Not tested
The 5090, the chat page, AMD (not compiled; the RAM word table is off there), a speed for Qwen4 or NemoChonk with this (NemoChonk: only with the check on), Qwen3.6 and 3.8's larger files, a KV type but f16, guesses with penalties on (unchanged code).
