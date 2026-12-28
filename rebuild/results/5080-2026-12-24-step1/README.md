# RTX 5080 PC, Dec 24: 0.9.13 step 1 built and run, and the guess rule in "Find the fastest settings"

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM, driver 616.56, CUDA 12.9. Claude's measurements through the API, nothing drawn, not confirmed by Chad. Qwen4-35B-A3B UD-Q4_K_M
(33 GB), 128K, f16, experts in VRAM and RAM following the reply, DFlash 2, 8 threads, thinking off, temperature 1, top-k 20, top-p .95, min-p .05. Built by `scripts\package-windows.bat`.

## Text
- No switch set: a sum, a summary of the README, a Python program and an essay, read by Claude: right. The log: `replies run the ggml-free qwen4exp step (40 layers on CUDA0; the DFlash drafter too)`.
- Greedy, no guessing, 13 GB VRAM limit, experts held in place, the same learned experts at each start: no switch, `HC_READ=1` and all four `=1` wrote the same text, 41 and 200 tokens (`ab.py --hold --same`).
- The first try at that differed from start to start: 3,710 experts in VRAM one time and 3,701 the next. An expert worked out on the processor rounds differently, so greedy text only
  compares with the placement fixed.

## Speed, 800-token replies, two starts each, in turns (none, preview, off, off, preview, none)
| Switches | C++ `human` | Python | Essay | ms a check, all six |
|---|---|---|---|---|
| None set (all on by default) | 165.8 155.9 | 225.4 218.9 | 115.7 119.4 | 17.5 |
| As the preview's start file (four `=1`, `DRAFT_COST=1`) | 173.6 156.1 | 199.9 204.7 | 112.5 120.5 | 17.5 |
| `HC_READ`, `EXP2`, `ROUTER2`, `DENSE2` all `=0` | 167.0 156.8 | 188.0 174.7 | 103.9 103.5 | 19.2 |

None set and the preview's run the same code: their difference is the spread between replies.

## "Find the fastest settings" (`tune.py`), 11 minutes, 2 of them loading twice
Chosen: VRAM experts following, 3 guesses, 8 threads. In real use: code 190.1, text 121.8. No guessing 110.3, 3 guesses 141.5, 4 guesses 136.3 (code and text together).

| Guess rule, turns: on, off, off, on | Code | Text | Together |
|---|---|---|---|
| On | 177.4 185.3 | 125.7 123.5 | 147.7 |
| Off | 185.0 178.6 | 124.2 125.8 | 148.1 |

No difference on this PC with this file. The first version saved "off" for that 0.3%; now off has to be over 2% faster. The saved choice was still there after a new start and a load.

**All on the card, with an MTP block (the full release build, sm_75 to 120), Qwen3.8-9B-Distill Q8_0, 128K, f16, 4 minutes:** no guessing 73.0, 1 to 4 guesses 91.6 123.1 130.6 129.0. Guess rule on 124.7
(code 150.5 150.2, text 106.5 106.6), off 124.7 (150.3 150.1, 106.5 106.6): saved "on". **They are the same because the rule does nothing here:** with an MTP block it only acts on greedy replies
(`cost && chained` in `src/speculate.cpp`); with sampling the older adaptive rule and the rests decide. With DFlash it acts on both. In real use: code 148.1, text 106.2.
Unsloth's Qwen3.5-9B Q8_0 has no draft block: 81.2, guessing off, nothing saved about the rule.

**NVIDIA's NVFP4 file (43 GB), the full release build, 128K, f16, 800 tokens, one start each, read by Claude: right.** The pipelined experts (`EXP2`) ran.
| Switches | C++ `human` | Python | Essay |
|---|---|---|---|
| None set | 184.6 | 245.2 | 129.1 |
| All four `=0` | 176.5 | 195.3 | 115.5 |
