# The second attention kernel on the RTX 5090, Jan 1, 2027

Claude's measurements, not confirmed by Chad. Code of `762a40a0`, `build-gate-cu12.9` (sm_120). Driver 621.47. Everything in VRAM, one conversation, greedy, 300-token replies,
nothing else using the card. `rebuild/referee/attn-pair.py`, six starts each in the order off, on, on, off, off, on ("on": `TIERLM_Q4X_ATTN_WIDE=1`). Averages of three starts; every run is in `raw/`.

**On makes the 27B 20% faster at 94,458 tokens, and Qwen4 no slower. Every reply had the same text, on and off.**

| Model, context, KV | Tokens read | Off: ms a word, tok/s | On: ms a word, tok/s | tok/s |
|---|---|---|---|---|
| Qwen3.8-27B Q3_K_S, 128K, f16, no guessing | 31 | 10.94, 91.4 | 11.09, 90.2 | -1.3%, within the spread of the starts (off 10.89 to 11.01, on 10.93 to 11.18) |
| | 31,484 | 16.95, 59.0 | 15.33, 65.2 | +11% |
| | 94,458 | 28.94, 34.5 | 24.11, 41.5 | **+20%** |
| Qwen2.5-Coder-14B Q6_K, 32K (its own limit), q8_0, no guessing | 27 | 8.95, 111.8 | 8.93, 112.0 | none |
| | 8,833 | 15.60, 64.1 | 15.54, 64.4 | +0.4% |
| | 25,514 | 28.38, 35.2 | 28.17, 35.5 | +0.7% |
| Qwen4-35B-A3B NVFP4, 256K, f16, DFlash 2, 4 guesses (adaptive), lookup automatic | 42 | 610.3 tok/s | 613.9 tok/s | none (off 590.9 to 620.5, on 606.4 to 618.8) |
| | 31,495 | 390.9 | 395.9 | +1%, within the spread |
| | 94,469 | 336.5 | 343.5 | one start of "on" had 2.3 words a check, the others 2.1; without it 339.0 |

- **The 14B in f16 is not a test of the new kernel** (`raw/14b.txt`): it has 5 query heads a group of 128, and `attn_w_for` keeps `k_attn` for that shape in f16. Its log has no "replies' attention" line, and off and on
  are the same. In q8_0 the line is there, and the gain is under 1%: for groups of 5 to 8 heads of 128 the new kernel gives almost nothing on this card.
- The 14B in q8_0 is slower than in f16 in a long chat with either kernel: 28.4 against 22.2 ms a word at 25,514 tokens.
- Qwen4's checks: 5.0 to 6.0 ms for the checking, the same on and off (`raw/qwen4-checks.txt`). These replies are 300 tokens, greedy, through the API: not the floor test.

Not run: `2`; guessing with the 27B (its MTP block); sampling; the chat page; spills to RAM or the SSD on this card; several conversations.
