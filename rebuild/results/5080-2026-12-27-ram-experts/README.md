# Qwen4's experts in RAM: what the card waits for, and letting it do some itself. RTX 5080, Dec 27, 2026, night

Claude's measurements through the API, not confirmed by Chad. RTX 5080 16 GB (PCIe 5.0 x16), Ryzen 7 9800X3D, 31 GB DDR5-6000, 128K, 8 threads. Every run: `runs.txt`.

## What the card waits for (`TIERLM_Q4X_GAPS=1` prints a `[ram experts]` line every 64 steps)
NVFP4, f16, VRAM held to 14.5 GB, checks 8 tokens wide: 7 to 14 experts a layer in RAM. The processor needs 266 to 500 us a layer, the card waits 192 to 458 of them: 7.6 to 18.3 ms of a 21 to 29.5 ms check.
Of the processor's time 43 to 46 us was sorting and rounding the inputs, on one core.
What limits it is reading RAM: made-up experts (`cpub.cpp`) are done at 52 GB/s from RAM; from its cache Q4_K 125 to 139 GB/s, NVFP4 only 56 to 60, so for NVFP4 the arithmetic is nearly as slow as the RAM.

## What was changed
| Switch | Default | What | Text |
|---|---|---|---|
| `TIERLM_RAMX_ROUND=0`: as before | on | the inputs rounded on every core, many numbers at a time: 43 us a layer to about 7 | the same |
| `TIERLM_MBX_READ=0`: as before | on | the card asks for 8 of the processor's answers together: 0 to 0.2 ms a check | the same |
| `TIERLM_RAMX_SHARE=auto` (or a number: most experts a layer) | **off** | the card copies some of the RAM experts over (`k_mbx_fetch`) and works them out beside the VRAM ones; of R experts it takes 0.38 R - 0.5, by count and never by time | another text, the same at every start |

Sharing works for the families on Qwen4's own step, not NemoChonk, Nemotron, gpt-oss, Gemma or Inkling, and only with everything outside VRAM in RAM (no RAM pool, no SSD). `auto` needs 35 GB/s from RAM to the card, measured at load.

## Speed, all three against none
| Setup | New | Old |
|---|---|---|
| NVFP4, f16, 14.5 GB, greedy, clock out of it, wide checks, two starts: Python, ms a check | 20.34 20.35 | 22.16 22.21 |
| the same, essay | 26.95 26.99 | 31.40 31.50 |
| **NVFP4, f16, normal settings, sampling on, 800 tokens, three starts: C++, tok/s** | 197.2 211.7 198.1 | 183.3 203.0 182.9 |
| the same, essay | 147.9 158.3 151.2 | 151.7 154.7 150.7 |
| **UD-Q4_K_M, q4_0, card held to 7.6 GB, normal settings, three starts: C++** (light timer on) | 116.1 124.2 108.1 | 119.8 109.8 110.3 |
| the same, essay | 97.4 88.7 82.5 | 84.2 90.5 83.7 |

At equal words a check: 16 GB **0.25 ms less of 14.3 (standard error 0.42: not shown)**, 8 GB **1.08 ms less of 25.1 (0.49)**. The wide-check test says 8 to 14% and is no measure of real use: checks are narrower there and VRAM holds the busiest experts.
Qwen3.6-35B-A3B Q6_K was started and stopped after a minute, still loading (its log: "18.0 GB of weights in ordinary memory (pinning failed)", not looked into); GLM-4.7-Flash didn't start (the test's folder). No other family has run with sharing.

## Is it right? NVFP4, 1,000 tokens word by word, against the old way (`score.py`)
| | Perplexity | Distance, mean | Same first word |
|---|---|---|---|
| Old | 6.541 | | |
| New, with sharing | 6.527 | 0.0176 | 94.9% |
| The card takes all but one | 6.551 | 0.0200 | 93.2% |
| Old, another VRAM split (11.5 GB) | 6.540 | 0.0170 | 93.6% |

So sharing moves the numbers as much as another split does. A share of 0.45 or 0.5 instead of 0.38: no faster. Asking for an expert's rows ahead of the arithmetic (prefetch, 4 to 32 rows): slower, taken out.

## A 4060 Ti tester's settings, test4's own program against preview 9's
UD-Q4_K_M, q4_0, DFlash 4, lookup 4, the 5080 held to 7.6 GB, one run each, the hidden code found every time. Prompts of 381 / 1,349 / 2,893 / 11,319 tokens: test4 352 / 829 / 1,011 / 1,196 tok/s, preview 9 350 / 827 / 996 / 1,206;
code 110.9 and 98.8, essay 77.7 and 79.9. So their 98.7 tok/s (preview 7) was the older build's reading 16 at a time; preview 9 is already as fast with this file. test4 was published after this (`v0.9.13-test4`, pre-release).
