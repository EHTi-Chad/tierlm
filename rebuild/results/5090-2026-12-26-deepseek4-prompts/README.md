# DeepSeek V4's prompts up to 2,048 tokens at once (Dec 26, 2026, RTX 5090 PC)

Claude's measurements, not confirmed by Chad. RTX 5090, Ryzen 9 9950X3D, 64 GB RAM, `build-gate-cu12.9` (full build). DeepSeek V4 Flash UD-IQ3_XXS, 103 GB, on `G:`; 128K, f16, no guessing, experts following.
About half the experts outside VRAM fit in the RAM pool (3,770 to 3,880 of about 7,500); 3 layers lie whole on the SSD.

**What it is:** `engine/families/deepseek4/d4_prefill.inc`. Off by default; `TIERLM_D4_PREFILL=1` alone turns it on, for V4 only (`TIERLM_POOL_PREFILL=0` still wins). Within a layer the streams, the attention and the router are the reply step's own kernels, 16 columns at a time; the experts are fetched
once for all columns (Qwen4's `pf_experts_ram`). IQ1 to IQ3 experts are read by the batch product now (`gemm_go`); only V4 uses that yet, Qwen4 and Flash-Next still refuse them. The 3 layers left whole on the SSD are
read through the RAM pool's `fetch`, and none of theirs stays there (`RamPool::add_layer`, `passing`). 1.10 GB of the card.

## Right?

| | Old way, 16 at a time | At once |
|---|---|---|
| Made-up file (6 layers, 16 experts, Q8_0, `TOP=8 CLAMP=0.5`), 16 lengths from 17 to 1,100, mean KL to the exact answer | 0.0052 | 0.0065, all on the card and with experts in RAM alike (the same to the last digit) |
| The real file, 293 tokens of English, 12 lengths from 17 to 290 | 0.0121, worst 0.095 | **0.0106**, worst 0.023; same first word 11 of 12, both |

Not compared with the exact answer past 290 tokens (real file) or 1,100 (made-up). The summaries of the three texts below read right.

## Speed, one start each way

Three real texts (parts of `HANDOFF.md` and `LESSONS.md`; the first prompts after a load):

| Prompt | Old way | At once |
|---|---|---|
| 472 tokens | 33 s (14.2 tok/s) | 20 s (23.1) |
| 1,394 | 93 s (15.0) | 20 s (69.1) |
| 2,415 | 134 s (18) | 35 s (68.3) |

The 1,394 tokens as the first prompt after a load: 29 s (47.5 tok/s, one more start); in the table a 472-token prompt came before it, both ways.

Then replies of 60 tokens: 11.1, 10.7, 12.0 tok/s the old way; 7.3, 11.3, 10.7 at once. Longer ones (`v4long.py`, greedy):

| | Old way | At once |
|---|---|---|
| 1,407-token prompt, 800 tokens | 72.6 s, 15.7 tok/s | 29.0 s, 13.3 tok/s |
| then a short prompt, 400 tokens | 12.3 | 12.0 |
| 1,234-token prompt, 800 tokens | 63.4 s, 16.0 tok/s | 21.4 s, 15.1 tok/s |
| then a short prompt, 400 tokens | 12.5 | 11.8 |

Replies 2 to 15% slower: the reader's 1.1 GB holds experts no more, and a prompt pushes the reply's out of the pool. The whole answer still comes sooner.

Where a 290-token prompt's time goes (8.9 s, with a wait after each stage): experts 95%, attention 3.7%, mixer and router 1.2%. The experts wait for the drive and the bus, so faster kernels on the card would gain little.

**A run that didn't count:** the first time, the app refused the reader (the 3 SSD layers were outside the pool) and read 16 at a time: 28, 72 and 108 s. The made-up file has no such layers. The test script checks the log for the reader's line since.

## The others

Qwen4 NVFP4 on this build, five short chats (128K, f16, no guessing): code 245, essay 244 tok/s; only the first answer was read. No other model was run with the changed `q4x_engine.cu`, `q4x_prefill_ram.inc` and `ram_pool.cpp`.
