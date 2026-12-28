# RTX 5080 PC, Dec 24: model files read, and prompts read, without ggml

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API, not confirmed by Chad. 128K, f16, temperature 0, no guessing, one start each.

## Our file reader against ggml's
17 GGUF files on this PC, every setting and tensor compared (about 4.6 million items): identical. Big files 32 to 59 ms, ggml 35 to 64 ms. Cut, damaged, junk and empty files: refused with a reason, no crash.

## Prompts (`rebuild/referee/prompts.py`): "ours" is the default now, "ggml" is `TIERLM_OWN_PROMPTS=0`
Each prompt is new and hides codes in numbered lines; the model is asked for two of them. Every answer was right in the runs below. Tokens a second, the first read of each length left out.

**Corrected the same day.** The first version of this file (`77f5591`) compared with ggml at its automatic step on this PC, 256 tokens, where it works out the RAM experts on the processor, and
said ours was 5 to 8 times faster. That was unfair to ggml: with steps of 2,048 or 4,096 (the page's prompt batch) it is much faster. ggml's better step is the one to compare with.

| Model, where its experts are | About 180 to 190 tokens | 350 | 1,130 | 2,270 | 9,330 |
|---|---|---|---|---|---|
| **Qwen4 UD-Q4_K_M**, VRAM and RAM: ours | 1191 1216 | 1880 1920 | 3174 3219 | 2811 2792 | 3384 3439 (sparse attention, below) |
| ggml, step 256 (automatic) | 186 242 | 377 364 | 397 409 | 385 383 | 392 391 |
| ggml, step 2,048 | not run | 331 345 | 1125 1046 | 1135 1205 | 1720 1732 |
| ggml, step 4,096 | not run | 380 397 | 1045 1075 | 1706 1722 | 2127 2139 |
| **Qwen3.6-35B-A3B Q6_K**, VRAM and RAM: ours | 350 437 | 781 838 | 1520 1606 | 1924 1759 | 2112 2280 |
| ggml, step 256 (automatic) | 172 182 | 282 306 | 282 292 | 278 276 | 291 288 |
| ggml, step 2,048 | 137 170 | 326 329 | 916 940 | 984 984 | 1492 1493 |
| ggml, step 4,096 | 157 157 | 322 306 | 850 920 | 1558 1530 | 1990 1961 |
| **Qwen3.8-9B-Distill Q8_0**, all on the card: ours | 2102 2105 | 3334 3284 | 5658 5674 | 5750 5775 | 6174 6173 (`TIERLM_Q4X_SHORT=256`) |
| ggml, step 256 or 2,048 (automatic; not looked up) | 1087 1084 | 4644 4833 | 7251 7093 | 4820 4886 | 7984 7986 |
| ggml, step 2,048 | 1086 1074 | 4689 4937 | 7187 7150 | 4806 4881 | 7987 7980 |
| ggml, step 4,096 | 1077 1072 | 4713 4929 | 7238 7164 | 7819 7735 | 7853 7842 |

- **Against ggml's best step:** Qwen4 1.6 to 4.9 times as fast; Qwen3.6 1.1 to 2.5 times. **The dense 9B is still slower than ggml from 350 tokens on** (about 0.7 to 0.8 of its speed). Of 2,048 tokens' 305 ms
  (`TIERLM_Q4X_PREFILL_PROF=2`), the feed-forward products take 182.
- `TIERLM_Q4X_SHORT=32` is the default since: with leftovers of 17 to 256 tokens read 16 at a time the 9B gave 1,080 at 178 tokens and 4,212 at 2,266; Qwen3.6 269 and 1,504.
- Earlier runs with a 24-token reply limit cut some answers off; they were repeated with 150.
- One load of Qwen4 failed (error 500, its reason not printed by the test then); every start since worked. Not explained.

## Qwen4 past 2,048 tokens (its sparse attention) read at once
Before, a prompt past the sparse attention's budget was read 16 tokens at a time (889 tok/s at 9,330). Now at once (`TIERLM_Q4X_PREFILL_SPARSE=0`: as before): 3,458 tokens 3301 3422; 9,338 tokens 3384 3439;
28,570 tokens 3226 3247; all answers right. The first build of it gave wrong answers (the indexer's queries were never worked out in the prompt kernels); fixed before this commit.

**Exactness**, 14 lengths from 500 to 8,000 tokens of our own notes, against reading 16 tokens at a time (mean difference of the next word's chances, KL): ours 0.0289 (worst 0.120), ggml at step 2,048 0.0305 (worst 0.192);
the same top word in 12 of 14 for both. A first "ggml" run here had been read by our own engine (the test tool hands over 256 tokens at a time, which the engine takes unless `TIERLM_Q4X_SHORT=0`), so it was thrown away.

## The card's memory through our own code (`engine/core/backend_gpu.cu`, `tlm_backend_test`)
Memory, copies, queues, and mapped memory that grows, shrinks and is lent in pieces: every check passes on the RTX 5080. Nothing in the app uses it yet. Not compiled for AMD (no ROCm on this PC).

## Other files on the same build (one start each, the first read of each length left out; all answers right, first reads too)
| Model | 350 tokens | 2,280 | 9,340 |
|---|---|---|---|
| Qwen4 NVIDIA NVFP4, VRAM and RAM, f16 | 1539 1725 | 4176 4437 | 3827 4036 |
| Qwen4 UD-Q4_K_M, VRAM and RAM, **q8_0** context memory | 847 885 | 2024 2113 | 2192 2380 |
| NemoChonk UD-Q8_K_XL, VRAM, RAM and SSD, f16 (16 tokens at a time: its reader doesn't take a RAM pool yet) | 117 (336 tokens) | 243 (2,082 tokens) | not run |

8-bit context memory costs about a quarter to a half of the speed (f16: 1,900, 2,800 and 3,400). ggml wasn't timed on these three.

## With guessing on (one start each, second read; all answers right)
- Qwen3.8-9B with its MTP block: 178 tokens 1620, 1,127 tokens 3197, 3,447 tokens 3268 (without guessing 5,666 at 1,127).
- Qwen4 UD-Q4_K_M with DFlash: 189 tokens 231, 1,138 tokens 451, 3,458 tokens 670. **Our fast reader was off:** the load chose a RAM pool, which it doesn't take, so prompts were read 16 tokens at a time. That is slower than
  ggml's best without guessing (about 1,085 at 1,138 tokens); ggml with DFlash wasn't timed. To fix next.
