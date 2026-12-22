# RTX 5090, Dec 22 afternoon: Qwen4 again, after NemoChonk went in

Why: NemoChonk changed code Qwen4 shares (the expert products, the router, the CPU worker, expert moves, lending). Built from
abaa2a98's engine code (`build-gate-cu12.9`). Qwen4-35B-A3B, f16 context memory. Nothing else ran on the PC. Not in Chad's chat page.

## Speed: NVFP4 with DFlash 2, guesses 4 adaptive to 7, cost rule on, T 1, top-k 20, top-p .95, min-p .05, batch 1024

Through the API with nothing drawn, replies of 2,048 tokens, every run in the order run.

| Setup | Code, tok/s | Average | Essay | This morning |
|---|---|---|---|---|
| All on the card, 256K (7.7 GB of the card free) | human 490, nico 578, castle 420, python 557, castle 515, human 527, nico 493, python 588, castle 412 | **509** | 286 | 504, essay 278 (two sets) |
| Card limited to 15.3 GB, 64K, experts in RAM, VRAM experts following the reply | human 310, castle 272, python 341, nico 295, castle 252, human 334, python 358 | **309** | 177 | 256, essay 148 |

The limited runs aren't a like-for-like pair with the morning's: the learned experts and the order differ. 6.9 to 7.7 ms a check all
on the card on code, 11.5 to 12.8 limited.

## Accuracy: 4,916 tokens (a document, HTML, Python, C++), one at a time, no guessing (`rebuild/referee/qwen4-acc.sh`)

"16": the card limited to 15.3 GB, the busiest experts in VRAM, the rest in RAM. KL and "same first word" are against the old engine.

| File | Setup | Perplexity | Right first word | KL, first 2,048 / after | Same first word |
|---|---|---|---|---|---|
| NVFP4 | old | 2.818 | 75.3% | | |
| | new | 2.808 | 75.5% | 0.0147 / 0.0132 | 95.6 / 96.5% |
| | new, 16 | 2.811 | 75.5% | 0.0143 / 0.0139 | 95.5 / 96.0% |
| Unsloth UD-Q4_K_XL | old | 2.819 | 75.6% | | |
| | new | 2.824 | 75.2% | 0.0134 / 0.0150 | 96.1 / 95.8% |
| | new, 16 | 2.829 | 75.3% | 0.0138 / 0.0131 | 96.0 / 96.1% |

The first saved result of a regular GGUF Qwen4 on the new engine. The CPU worker refused and cancelled no window. Speed of
UD-Q4_K_XL on the new engine: not timed.

Unsloth's UD-IQ3_XXS and ISTA-DASLab's IQ3_S are still refused ("expert weights of a type the engine doesn't read"): the old engine
runs them.

## Compiles for every card (`scripts\check-cards.bat nvidia` and `amd`), the same engine code, with NemoChonk in it

| Build | Targets | Result |
|---|---|---|
| CUDA 12.9 + VS 2022, the engine library | sm_75, 86, 89, 120 (RTX 20, 30, 40, 50) | ok |
| ROCm 10, the engine library | gfx1010, 1012, 1030, 1031, 1032, 1034, 1100, 1101, 1102, 1200, 1201 (RX 5000 to 9000) | ok |
| ROCm 10, the whole server | gfx1201 (RX 9070 family) | ok |

Compiled only: no card but the RTX 5090 has run any of it.
