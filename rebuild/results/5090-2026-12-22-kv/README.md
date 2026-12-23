# RTX 5090, Dec 22, 9 PM: every KV cache type of the app on the new engine

`q8_0`, `q5_0`, `q4_0` and `f32` as well as `f16`, for Qwen4, Flash-Next (the same code; not run) and NemoChonk. Before, all but `f16` sent the
model to the old engine. Off: `TIERLM_Q4X_KV=0`. `build-gate-cu12.9`, word by word, no guessing. **No speed measured yet.**

## Qwen4 UD-IQ3_XXS, all on the card, 3,000 words of `nemochonk/text.txt` (`rebuild/referee/kv-types.sh`)
| KV cache | Stored bytes right (layer 3, 301 words, keys and values) | Perplexity | Same first word as f16 | KL to f16 |
|---|---|---|---|---|
| f32 | 1,232,896 of 1,232,896 | 2.670 | 97.2% | 0.0062 |
| f16 | 616,448 of 616,448 | 2.679 | | |
| q8_0 | 327,488 of 327,488 | 2.676 | 97.0% | 0.0062 |
| q5_0 | 211,904 of 211,904 | 2.682 | 97.2% | 0.0078 |
| q4_0 | 173,376 of 173,376 | 2.680 | 96.3% | 0.0100 |

The bytes: no layer before 3 reads the cache, so what it stores must be the f32 run's numbers in that type's rounding.

## Where experts spill, 2,500 words (`C:\dev\referee\qwen4-data\kv-spill\run.sh`)
| Model | KV cache | Perplexity | KL to f16 |
|---|---|---|---|
| NemoChonk UD-Q8_K_XL, VRAM and RAM | f16, q8_0, q4_0 | 2.950, 2.946, 2.941 | 0.0021, 0.0039 |
| Qwen4 UD-Q8_K_XL, 15.3 GB of VRAM, a 12 GB RAM pool, SSD | f16, q8_0 | 2.880, 2.896 | 0.0115 |

Later: `q8_0` with DFlash and two pictures on Qwen4 UD-Q8_K_XL from VRAM, RAM and SSD (`-long-chat`), and with DFlash on UD-IQ3_XXS (`-guess-rule`): right.
Not run: f32 and q5_0 where experts spill, the other types with guessing, any but f16 in the chat page, Flash-Next, and long chats.

`scripts\check-cards.bat`: NVIDIA sm_75, 86, 89, 120 ok; AMD's 11 targets and the whole app for gfx1201 ok. Compiled only.
