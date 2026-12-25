# RTX 5080 PC, Dec 24, late night: pinned RAM by our own code

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API, not confirmed by Chad. 128K, f16, temperature 0 unless a row says otherwise.

**What changed:** the page-locked RAM the card copies from is taken and given back by our own code (`pin_alloc`, `pin_own` in `src/card_mem.cpp`): the weights in RAM, context memory in RAM that is streamed to
the card, the staging for experts moving to the card, the reply's word chances, the link's speed test. `TIERLM_OWN_PIN=0`: ggml's for this alone; `TIERLM_OWN_MEM=0`: ggml's for all memory. Where Windows
gives none: ordinary RAM, as before. AMD: off by default. **Still ggml's:** several cards, the scheduler's working memory, the older mailbox memory, ordinary RAM. The buffers are still handed to the loader as ggml buffers.

## Experts held in place, two starts each in turns: ours / ggml's
| | Pinned | Ours | ggml's |
|---|---|---|---|
| Qwen3.8-9B-Distill Q8_0, card limited to 8,000 MB, no guessing, 200 tokens: Python | 4.4 GB | 14.5 14.5 tok/s | 14.5 14.5 |
| the same: a summary of 2,664 tokens / a short sum | | 14.4 14.4 / 14.5 14.2 | 14.4 14.4 / 14.5 14.5 |
| Qwen4 UD-Q4_K_M, DFlash 4, lookup 6, card limited to 14,500 MB, 800 tokens: Python | 14.3 GB | 163.4 162.3 | 163.9 162.8 |
| the same: essay | | 95.2 97.7 | 96.7 97.2 |

The same text in all four runs of each prompt. Load: the 9B 31 (loaded twice, the first time for this file) and 5 s / 5 5; Qwen4 58 57 / 58 58 s.

## Experts moving during the reply, Qwen4 UD-Q4_K_M, no card limit, 14.1 GB pinned, 800 tokens, the same learned experts at every start
| Three starts each, order ggml ours ours ggml ggml ours | Ours | ggml's |
|---|---|---|
| C++ `human`, tok/s | 179.7 186.2 151.7 | 185.8 181.0 177.0 |
| ms a check | 20.90 19.27 18.00 | 20.22 19.73 20.27 |
| Essay, tok/s | 136.2 130.7 141.8 | 135.4 134.3 132.5 |
| ms a check | 14.01 13.92 13.69 | 14.14 14.39 14.04 |
| Python, tok/s | 197.4 207.7 193.9 | 201.5 193.3 195.0 |
| ms a check | 20.89 21.28 22.67 | 21.93 20.09 20.31 |
| Moving experts, GB/s (nine replies, average) | 16.7 | 16.7 |

The same speed within what one start differs from the next. The 151.7: another text (enums, more comments), 2.73 words a check against 3.6 to 3.8; read, it is right. The texts differ from start to start with ggml's too,
because the experts on the card do.

One start each before that, sampled (temperature 1): `human` 156.8 / 184.2 tok/s (18.41 / 20.11 ms a check, 2.89 / 3.70 words), essay 120.5 / 130.6 (14.78 / 13.83 ms), a sum 116.6 / 129.6 (15.15 / 15.13 ms).
Ours looked slower there; the three starts above didn't show it.

## NemoChonk UD-Q8_K_XL, no guessing, 800 tokens, one start each: ours / ggml's
After an 8,296-token prompt 27.45 / 26.91 tok/s (prompt 36.6 / 36.0 s), after a short one 53.88 / 54.02, load 176 / 174 s. 1.6 GB pinned. The parts read make sense.

## Pictures
Qwen3.5-9B Q8_0 (`rebuild/referee/picture.py`): all eight colours right, with ours and with ggml's.

## Not tested
What happens when Windows refuses the memory (the fallback was read, not run); streamed context memory; the chat page; the 5090; AMD (not compiled); several cards; long chats. `check-cards.bat nvidia`: ok, with nothing to
compile, as no card code changed.
