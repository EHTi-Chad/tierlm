# The 0.9.13 zip (test4) tried on the RTX 5080, prompts from the SSD, and guesses by the model itself, Dec 27, 2026, evening

Claude's measurements, not confirmed by Chad. RTX 5080 16 GB, Ryzen 7 9800X3D, 31 GB RAM, a SATA SSD (0.54 GB/s). 128K, f16 unless said, one start each: samples. All runs: `runs.jsonl`.

## The zip (`tierlm-0.9.13-windows.zip`, code of `932bde44`, sha256 808f5989..., on the private draft as test4), `rebuild/referee/pc5080/zip-try.sh`
Prompts of about 350, 1,300, 2,900 and 11,000 tokens with a hidden code, then 700 tokens of code and of essay. **Every code found but GLM's first (known, any reader); OLMoE's longest prompt was past its 4,096 limit.**

| Model | Prompts, tok/s | Code | Essay |
|---|---|---|---|
| Llama 3.2 3B Q8_0 | 10651 15540 14558 11791 | 214.0 | 191.1 |
| Gemma 3 4B Q8_0 | 10453 12800 13338 12926 | 196.1 | 162.1 |
| Qwen2.5 3B (32K) | 10153 13585 13750 12472 | 207.6 | 189.1 |
| Qwen3 4B (40K) | 8464 10460 10433 8744 | 168.4 | 152.4 |
| OLMoE (4K) | 7645 13413 13330 | 513.5 | 489.5 |
| Qwen3.8-9B Q8_0, MTP | 3345 5144 5431 5531 | 170.5 | 120.2 |
| GLM-4.7-Flash Q4_K_M * | 1033 2100 2626 2239 | 94.8 | 96.1 |
| Gemma 3 27B Q4_K_M | 824 897 909 892 | 16.6 | 14.3 |
| Inkling 2 Mini, newer layout * | 842 2147 2267 1835 | 41.3 | 32.5 |
| Qwen3.6 Q6_K * | 309 868 1173 1757 | 84.9 | 88.1 |
| Qwen4 UD-Q4_K_M, experts not following, `TLM_CPU_LEVEL=1` | 925 1801 2005 2222 | 95.3 | 79.1 |
| Qwen4 NVFP4 | 925 1752 2278 2502 | 180.4 | 130.5 |
| Qwen3-Coder-Next Q4_K_M, SSD * | 13 45 66 84 | 20.0 | 31.6 |
| NemoChonk UD-Q8_K_XL, SSD | 7 18 22 24 | cut off by the test's 15 minutes | |

\* with guesses by the model itself, which the page leaves off: slower than it need be (below). The log doesn't say which processor level was used, so the Q4_K_M row proves nothing about AVX2.
**Pictures** (`picture.py`, Qwen3.5-9B): all eight colours right.

## NemoChonk from the SSD isn't slower than before
The same real text, learned experts: preview 9 / the zip: 350 tokens 10 / 11 tok/s, 1,252 20 / 19, code 18.4 / 17.9, essay 15.9 / 15.5; load 376 / 182 s (one load, not two). The 117 to 243 of Dec 24 were numbered lines, which pick few experts. Real text reads 60 to 200 a word from the drive.

## Prompts read at once with a RAM pool (`TIERLM_POOL_PREFILL`)
| | 350 tokens | 1,320 / 1,252 | Code | Essay |
|---|---|---|---|---|
| Qwen3-Coder-Next, 16 at a time / at once | 32 / 34 | 63 / **93** | 21.0 / 21.6 | 31.8 / 32.9 |
| NemoChonk, 16 at a time / at once | 11 / 12 | 19 / **54** | 17.9 / 15.7 | 15.5 / 14.0 |

**At once is the default now where the reader's memory is lent to experts** (Qwen4's reader, experts following). The new build with no switch: 95 and 94. NemoChonk's reader keeps its memory, so its replies lose about 10%, and it loads twice (365 s): still 16 at a time.

## Guesses by the model itself (models without a drafter)
The new engine never cut the model down for them: each guess was a whole word, RAM and SSD experts included. **Fixed** (`Engine::hot_only`, `router_pick`'s HOT build; `TIERLM_Q4X_HOT_GUESS=0`: as before): a guess picks among the experts in VRAM.
Not for gpt-oss, Gemma 4, NemoChonk and DeepSeek V4 (their own router code). Code / essay / greedy 300 tokens, tok/s:

| | Fixed | As before | No guesses |
|---|---|---|---|
| Qwen3.6 Q6_K | 105.3 93.2 88.2 | 89.5 80.7 72.3 | **108.6 100.5 97.2** |
| GLM-4.7-Flash | 90.5 92.8 69.6 | 92.1 98.6 64.0 | **107.1 117.2 113.1** |
| Qwen3-Coder-Next, SSD | 20.7 30.3 18.3 | 19.9 31.4 20.2 | **21.3 34.0 23.8** |

**No guesses wins everywhere**, so the page's default (off) is right. A guess: Qwen3.6 about 6.5 ms (10 before), a plain word 10. Greedy texts differ between the three, between "as before" and none too: not looked into. Inkling 2's code has it, not run.

## The page
The n-gram table is counted as a look-up table, not experts (IQ3 file: 11.8 GB of tables, 4.3 GB of experts); the Speed box empties when another model loads; no LM Studio in the message about other programs' VRAM. Looked at in a browser.
