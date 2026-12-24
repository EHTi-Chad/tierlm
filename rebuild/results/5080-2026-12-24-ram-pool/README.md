# RTX 5080 PC, Dec 24, evening: prompts read at once with a RAM pool

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API (`rebuild/referee/prompts.py`), not confirmed by Chad. 128K, f16, temperature 0, experts in VRAM, the RAM pool and, for
NemoChonk, the SSD. Tokens a second, first read / second read of each length. Every answer below was right.

**What changed:** the fast prompt reader refused any model with a RAM pool. Now a helper thread copies each batch's experts from the pool, or the drive, into pinned memory and queues them for the card
(`RamPool::fetch`, `pf_fetch_send`). `TIERLM_POOL_PREFILL=0`: 16 tokens at a time, as before. `TIERLM_Q4X_PREFILL_HOT=MB`: the small buffers (default 16; 0: none).

## Qwen4 UD-Q4_K_M, DFlash on, the pool forced (`TIERLM_COLD_MAPPED=40`), all experts outside VRAM fit in it
| | 225 tokens | 1,138 | 3,458 | 9,939 |
|---|---|---|---|---|
| Before (16 at a time) | 141 / 416 | 599 / 665 | 693 / 716 | 749 / 761 |
| First version (no small buffers) | 299 / 376 | 1223 / 1351 | 1788 / 1914 | 2159 / 2334 |

The small buffers, two starts each from the same learned experts (with `TIERLM_Q4X_PREFILL_PROF=1`):
| Buffers | 225 | 1,138 | 9,939 |
|---|---|---|---|
| none | 137 / 610, 141 / 617 | 1729 / 1852, 1715 / 1859 | 1035 / 2280, 1002 / 2197 |
| **16 MB** | 154 / 822, 157 / 885 | 2152 / 2339, 2107 / 2337 | 1082 / 2552, 1061 / 2620 |
| 24 MB | 154 / 807, 156 / 814 | 2121 / 2329, 2136 / 2346 | 1076 / 2484, 1072 / 2537 |

- Experts reach the card at about 21 to 25 GB/s with 16 MB buffers against 14 without: copied a whole batch at a time, every byte crosses the RAM three times; small buffers stay in the processor's cache.
- The first 9,939-token read is slow (about 1,000 to 1,080): the context memory grows, lent experts leave the card, and they come from the drive once. Not fixed.
- **The committed code** (it also keeps a prompt's experts in the pool, below) had one Qwen4 start: 137 / 692, 1844 / 2012, then 289 on the first long read. By mistake a second model was loading beside it, so those aren't
  its speeds. Not repeated.

## NemoChonk UD-Q8_K_XL, no guessing, one start each
| | 326 / 336 tokens | 2,081 / 2,082 | 8,286 / 8,304 |
|---|---|---|---|
| Before (16 at a time) | 112 / 182 | 220 / 277 | 275 / 401 |
| First version: experts read from the drive never stay | 98 / 138 | 400 / 515 | 329 / 318 |
| **Committed:** they take the place of ones the prompt can't need | 72 / 219 | 279 / 316 | 316 / 394 |
| ggml (`TIERLM_ENGINE=0`, step 4,096) | 2 / 3 | 18 / not run | stopped |

- Faster than before at two lengths of three on the second read, even at the longest; slower on the very first prompt. The first version was better at 2,082. One start each: not settled.
- The reply after a long prompt reads more from the drive: 30 to 36 experts a word after 8,300 tokens, against 5 to 17 before. The replies were short; what it does to a long reply isn't measured.

## Not done
Exactness against word by word: two tries, neither tested the pool (the first was stopped; the second ran without a pool, because `tierlm-logits` needs `TIERLM_HOT=live` for one). Reply speed. AMD: not compiled.
The committed code was built for sm_75, 86, 89 and 120 (`build-release`); `check-cards.bat nvidia` was not run on it.
