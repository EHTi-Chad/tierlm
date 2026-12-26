# Qwen3-Next on our engine (Dec 26, 2026, night, RTX 5080 PC)

Claude's measurements, not confirmed by Chad. RTX 5080, Ryzen 7 9800X3D, 31 GB RAM. 16-bit context memory, greedy, no guessing. **No real Qwen3-Next file has been
run in this first part; the real one is below.** The test files (deleted since, remade in minutes) were made here by `rebuild/referee/to_qwen3next.cpp`, from Qwen3.6-35B-A3B Q6_K, which has the same maths and sizes:

- **Full:** all 40 layers, 28.6 GB, DeltaNet stored as Qwen3-Next stores it. It must answer as Qwen3.6 does, and does: exact perplexity 26.576 against 26.735
  over 300 tokens (`ssm_out` had to become Q8_0, so not to the last digit).
- **512 experts:** the first 8 layers with two layers' experts each, 10 used a word, as the 80B has. Its text means nothing, only the arithmetic is tested.
- **Older layout:** the same 8 layers with q, k, v and the gate in one tensor (`ssm_in`), as the first Qwen3-Next files have them.

What is new: value heads grouped by key head, and beta and alpha per key head, in the step and the prompt reader; the older layout's rows put in order as they are
loaded. Everything else is Qwen3.6's path. `TIERLM_Q3N=0`: off (the load is refused, checked).

## Right? Against the exact answer (`plain_ref`, which now works out Qwen3-Next and Qwen3.5 / 3.6 with experts)

Distance (mean KL) and how often the likeliest next word is the same. "Prompts": 15 lengths from 17 to 300 tokens.

| | Word by word, 300 tokens | Prompts |
|---|---|---|
| Full, VRAM and RAM | 0.0044, 97.0% | 0.0029, 86.7% |
| Full, RAM pool with all experts outside VRAM | 0.0040, 97.7% | 0.0034, 86.7% |
| Full, 5.2 GB RAM pool (2,022 of 5,223 experts), the rest on the SSD, prompts 16 at a time | 0.0043, 95.7% | 0.0035, 93.3% |
| Full, 17 layers on the SSD, no pool | 0.0041, 96.0% | not run |
| Full, load limited to a 5 GB pool that the plan didn't use (all in RAM) | 0.0042, 95.3% | 0.0033, 93.3% |
| Qwen3.6 itself after the change, VRAM and RAM | 0.0026, 96.7% | 0.0059, 93.3% |
| 512 experts, all on the card | 0.0028, 87.7% | 0.0007, 86.7% |
| 512 experts, 2,000 tokens; 16 prompts of 301 to 2,000 | 0.0019, 89.2% | -0.0014 (only the top 50 words are added up), 87.5% |
| Older layout, all on the card | byte for byte the same as the row "512 experts" | the same |

A code hidden in the middle of a prompt, full file, 128K: found at 2,054, 12,054 and 38,054 tokens (1,697, 2,410 and 2,493 tok/s).

Four conversations at once (512 experts), each against itself alone: 0.015, 0.017, 0.024, 0.003. One conversation alone, read as a prompt against word by word: 0.015,
0.017, 0.015 (the first three): the model's own spread. Two chat replies at once, full file, 65,536 tokens: both right, 67.6 and 67.8 tok/s.

## Speed at 128K, full file (`speed.py`, two replies of 200 tokens, one start each)

| | Prompts, tok/s (tokens) | Replies, tok/s |
|---|---|---|
| Experts in VRAM and RAM | 1,438 (916), 2,902 (6,016) | 64.5 64.4 |
| VRAM experts following | 1,240 (916) | 81.0 80.8 |

This is Qwen3.6's size (35B). The real 80B is bigger, so slower here: its speed isn't known.

## The real file: Qwen3-Coder-Next Q4_K_M (Unsloth, 48.5 GB, checksum as on Hugging Face), 1:20 to 2:05 AM

Bigger than this PC's VRAM and RAM together (16 + 31 GB), so it runs from VRAM, RAM and SSD. The newer layout; Q4_K, Q5_K, Q6_K and MXFP4 weights. The full build
(`build-release`, every weight type), since the quick one leaves out Q5_K. Exact perplexity 38.819 over 300 tokens.

| Against the exact answer | Word by word, 300 tokens | Prompts, 15 lengths |
|---|---|---|
| RAM pool (11,993 to 12,437 of 18,014 experts outside VRAM, about 25 GB), the rest on the SSD | 0.0036, 95.7% | 0.0030, 100% |
| No pool, 11 layers on the SSD | 0.0040, 97.0% | not run |

Speed at 128K, 16-bit context memory, no guessing. The 800-token replies with sampling on (temperature 1, top-k 20, top-p .95, min-p .05), one after the other in one start:

| | First 800-token reply | Second | Prompts, tok/s (tokens) | Load |
|---|---|---|---|---|
| "Keep the busiest experts in VRAM" and "Let the VRAM experts follow" on | 32.8 | 49.4 | 291 (912), 141 (2,046), 491 (12,046) | 337 s the first time (two loads), then 153 s |
| Automatic setting | 12.4 | 23.2 | 61 (2,046), 130 (12,046) | 180 s |

The first two replies of all with following on, 200 tokens, greedy, nothing learned yet: 15.6 and 23.0. The hidden code was found in all four long prompts. One C++ reply
was looked at (start and end): sensible. Prompts are read 16 tokens at a time here, because many experts are on the drive.

One word-by-word run first hit the test's own limit of 270 s, still loading; repeated with more time, it is the row above.

## Compiled
`check-cards.bat nvidia`: RTX 20 to 50. AMD: not compiled (no ROCm on this PC).

## Slips of the test
Two "SSD" runs used none: `TIERLM_TEST_PC_RAM_MB` alone doesn't limit the RAM pool (it held every expert), and `TIERLM_RAM_POOL_MB` alone made no pool. Both together do.

## Not tested
The real file with `TIERLM_POOL_PREFILL=1`, or with several connections; Qwen3-Next-80B-A3B-Instruct and Thinking; a real file in the older layout; other weight types; guessing and MTP; tool calls; the chat page in a browser; a KV type
but f16; a cold SSD (Windows may have held parts of the file); a second start for any speed; long prompts past 38,054 tokens; AMD.
