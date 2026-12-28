# Dense models with layers in RAM and on the SSD: prompts read at once (Dec 25, 2026, evening)

RTX 5080, Ryzen 7 9800X3D, 31 GB RAM. f16, greedy, no guessing unless said, one start each. `rebuild/referee/speed.py`: prompts of about 115, 915, 2,015 and
6,015 tokens (the second read of each), then two 200-token replies. The card was limited to force the spill (`vram_limit_mb`), so these are not
128K numbers. `cold.py` drops a file from Windows' memory.

**What is new** (`engine/families/qwen4exp/q4x_prefill_dense.inc`): a prompt's feed-forward parts in RAM or on the SSD stream through two buffers on the card, the
next layer's copied while this one runs, 2,048 tokens at once. Before: 16 at a time, those parts on the processor. Between prompts the reader's
memory holds as many of these parts as fit, SSD ones first, so replies run them on the card; the first step after a prompt has them copied back.
Switches: `TIERLM_Q4X_PREFILL_RAM=0` (old way), `TIERLM_Q4X_PREFILL_LEND=0`, `TIERLM_Q4X_PREFILL_DENSE_RING=n`.
Also: the memory kept free for a dense model's engine is what it really took, not an estimate 0.5 to 1 GB over; with a layer on the SSD, those in RAM are no longer
asked for from the drive at every word.

| Model (Q8_0), where | Prompt tok/s, new | Prompt tok/s, old way | Replies new | Replies old way |
|---|---|---|---|---|
| Llama 3.2 3B, 8K, 3.8 GB, RAM | 3580, 11870, 15059, 13663 | 498, 467, 444, 373 | 55.1 54.8 | 46.8 46.5 |
| the same, without lending | 3580, 11861, 15074, 13678 | | 33.5 33.4 | |
| the same, 4,096 at once | 3070, 11796, 14994, 13943 | | 55.2 54.8 | |
| Llama 3.2 3B, 10 layers on the SSD, in Windows' memory | 2366, 11667, 15041, 13697 | 143 to 151 (`prompts.py`) | 54.0 53.9 | not finished |
| the same, 18 layers | 1748, 10731, 15229, 13800 | | 52.0 52.0 | |
| Qwen2.5 3B, 3.5 GB, 10 on the SSD (before the last read-ahead fix) | 2243, 10429, 14972, 14053 | 511, 496, 482, 441 | 68.3 69.2 | 45.8 46.0 |
| Qwen3 4B, 4.8 GB, RAM / 10 on the SSD | 3226, 9169, 11383, 10099 / 2168, 9155, 11437, 10180 | | 47.8 47.3 / 47.3 46.9 | |
| Qwen3.8-9B, 16K, 9 GB, RAM | 1140, 4166, 5610, 6086 | 529, 578, 574, 539 | 63.9 64.1 | 52.6 52.7 |
| **the same with MTP: replies are slower than the old way** | 1037, 3758, 5075, 5547 | 521, 570, 563, 531 | 93.7 96.8 | 104.4 112.5 |

- **Truly cold SSD:** Llama 3.2 3B, 18 layers (1.4 GB) on the drive, first prompt of 2,014 tokens: 749 tok/s; the next, the file then in Windows' memory: 15,285.
- **Qwen3 4B at its own 40K, no limit on the card:** all on the card now, 152.4 152.4 tok/s (47.9 before, some parts in RAM: `5080-2026-12-25-plain`).
- The 9B with MTP: 28 of 32 feed-forward parts on the card against 29, and the reader's memory is left over between whole parts.
- **Long prompts** (`prompts.py`): Qwen3 4B to 41,269 tokens (4,947 tok/s), Qwen2.5 3B with SSD spill to 31,865 (8,851), Llama 3.2 3B at 128K to 62,547 (5,803). Some two-code questions
  were answered wrong. Qwen2.5's are the model's own: the same wrong numbers 16 tokens at a time (to 8,853 tokens) and all on the card. Llama's too up to 18,068 tokens; at 28K and 62K, and Qwen3's one at 41K, not compared.
- **Exact answer** (`exact.txt`, 300 tokens): with RAM and with SSD as close as all on the card, all three families.
- **Shared code:** NemoChonk UD-Q8_K_XL (VRAM, RAM, SSD): thinking right, cut at 60 tokens. Qwen4 UD-Q4_K_M, 128K, experts following, second table below: right.
- RTX 20 to 50 compile (`check-cards.bat nvidia`). AMD: not compiled.

**Qwen4 on this PC: 24.7 GB in RAM is too much.** With about 28 GB of RAM free, the 11.5 GB n-gram table goes to RAM and everything slows down. Preview 8 does the same, so it is older than this work. Not fixed.

| Build | n-gram table | Prompts | Replies |
|---|---|---|---|
| Preview 8, first load | SSD | 364, 1774, 3412, 3355 | 84.2 87.1 |
| Preview 8, second load | RAM | 186, 1021, 2065, 2440 | 36.7 50.6 |
| This build | RAM | 202, 1091, 2371, 2729; again 244, 1149, 2512, 2561 | 51.0 58.1; 33.8 51.2 |
| This build, `TIERLM_TEST_PC_RAM_MB=31000,20000` | SSD | 579, 2271, 4224, 3645 | 89.4 86.7 |
