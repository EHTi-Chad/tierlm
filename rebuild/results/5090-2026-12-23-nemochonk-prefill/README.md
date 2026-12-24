# NemoChonk's own prompt reader, RTX 5090, Dec 23 2026, evening

UD-Q8_K_XL (58 GB), experts in VRAM and RAM. Switch: `TIERLM_Q4X_PREFILL=1`, or `TIERLM_NC_PREFILL=1` for NemoChonk alone (off by default). Claude's measurements, one start each, not confirmed by Chad.
Scripts: `rebuild/referee/prefill/nc.sh` (accuracy, speed), `rebuild/referee/nemochonk/nc.py` (chat API). Data: `C:\dev\referee\nemochonk-data\prompt`.

## Accuracy: the next word after a prompt, against word-by-word reading on our engine (f16), 128K, quick build

| Reader | Prompts | Mean KL | Median | Worst | Same top word |
|---|---|---|---|---|---|
| Ours, f16 (the same again after the memory fix) | 24, 150 to 1,990 tokens | 0.0019 | 0.0006 | 0.009 | 24 |
| Ours, q8_0 (full build) | the same 24 | 0.0022 | 0.0011 | 0.011 | 24 |
| Ours, f16, in more than one go | 12, 2,060 to 4,590 tokens | 0.0007 | 0.0000 | 0.006 | 12 |
| ggml's, f16 | the same 24 | 0.0194 | 0.0044 | 0.266 | 22 |

## Speed, 128K, f16, busiest experts not learned, every run in order (tok/s, the first is cold)

| Tokens | Ours, full build | ggml's, full build | Ours, quick build, stage timer on | ggml's, quick build |
|---|---|---|---|---|
| 500 | 765 1128 1122 1126 1130 | 241 346 355 356 353 | 1061 1058 1063 1060 1062 | 239 347 353 348 342 |
| 1,000 | 1692 1689 1691 1679 1686 | 1316 1368 1400 1407 1395 | 1608 1607 1603 1603 1607 | 1316 1366 1401 1393 1398 |
| 2,000 | 2444 2442 2416 2409 2411 | 2227 2213 2234 2239 2240 | 2355 2326 2318 2319 2319 | 2205 2197 2226 2223 2225 |

The quick build's column of ours was before the memory fix (7.2 GB kept free, 18 layers with experts in RAM; 16 after). Its stages at 2,000 tokens, 856 ms:
experts 500 (copying those in RAM included), router and plan 137, GDP 106, GDP in 49, shared expert 27, the rest 37.

## Through the chat API at Chad's settings: 256K, q8_0, automatic batch, no guessing, experts following the conversation, 300-token replies

The AMD compile ran at low priority during both.

| Prompt | Ours: prompt, reply | VRAM experts' share | ggml's: prompt, reply | VRAM experts' share |
|---|---|---|---|---|
| 67 tokens (first) | 0.18 s, 93.9 tok/s | 90% | 1.21 s, 73.6 tok/s | 85% |
| 2,191 tokens | 0.93 s, 94.2 tok/s | 81% | 1.94 s, 76.9 tok/s | 65% |
| 5,623 tokens | 2.18 s, 98.5 tok/s | 88% | 3.20 s, 76.1 tok/s | 66% |
| 49 tokens | 0.13 s, 99.8 tok/s | 91% | 0.16 s, 97.0 tok/s | 87% |

- Card in use after the replies: 31.6 of 32.6 GB in both. ggml's reader empties 14.7 GB of lent experts for a long prompt and fills them again; ours keeps them.
- Kept free at load: 4,897 MB with ours, 13,332 MB with ggml's. Both are lent to experts while replying. At 128K, f16: 7,212 before the fix, 3,816 after
  (1,132 of it ggml's fallback, 1,500 allowed for ours, which used 1.40 GB). The leftover was a second ggml step of 1,024 tokens at the full context, 4,528 MB (`reserve_worst`).
- A bug found on the way: a load's memory note also matched a longer key's line ("+v2 " and "+v2 +pf") and read it as 0, or took it out when saving its own. Fixed in `load.cpp` (`note_is`): each mode then loaded once (54 and 57 s), both notes kept.
- The build with its own switch, `TIERLM_NC_PREFILL=1` only, two starts, 256K, q8_0, compiles running beside the first: prompts of 2,195 / 5,799 / 49 tokens in 1.24 / 2.29 / 0.14 s, replies 89.5 97.3 94.0 tok/s;
  2,195 / 49 in 1.23 / 0.14 s, replies 89.8 93.5. Qwen4 NVFP4 in the same server, no guessing: read by ggml as before, 2,301 tokens in 0.47 s, replies 220.2 241.7.
- Compile times: every NVIDIA card 237 s (605 s one after another, a second compile or a test beside it both times).
- AMD, all 11 card types and the RX 9070 app: 708 s in 4 groups side by side, at low priority with Chad using the PC (1,587 s one after another).
