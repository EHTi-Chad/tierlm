# Long prompts on the 5090: 4,096 or 8,192 tokens at once (Jan 1, 2027)

Claude's measurements. Qwen4-35B-A3B NVFP4, 256K, f16, DFlash 2 with 4 guesses, lookup automatic, greedy, everything in VRAM, nothing else using the card.
`rebuild/referee/prompt-pair.py`, starts in the order 4,096, 8,192, 8,192, 4,096; two new prompts of about 65,365 tokens a start, 300-token replies. Averages of two starts.

| | 4,096 (the default) | 8,192 |
|---|---|---|
| First long prompt after the load | 18,422 tok/s | 19,106 tok/s |
| Second | 19,514 | 20,208 |
| VRAM free after the load | 7,887 MB | 6,873 MB |

Replies after them: 364 to 390 tok/s, no difference.

**Where the time goes** (first / second prompt, 4,096): 3,548 / 3,350 ms; the prompt reader 2,945 / 2,941; outside every timed part **508 / 314**. Without that part the same prompts
would be about 21,500 tok/s (22,400 at 8,192). From the code, not timed: the processor copying sparse attention's keys and making its blocks' keys, and the experts' picks copied several times.
Written for it, **off, never run**: `TIERLM_Q4X_HOST_FAST=1`, and timers for each of those parts (`TIERLM_Q4X_PROMPT_TIMES=1`).

**Open: the hidden code.** Three places for it in the text: found in one, missed in two, the same wrong answers at both sizes. The question was unclear ("the hidden code", in a text full of program
code), and earlier 67,000-token prompts with a clear question were 8 of 8. Not settled: run `prompt-pair.py` again with its clear question, and with the newer prompt paths off
(`TIERLM_Q4X_PREFILL_BF16=0`, `_ATTN2=0`, `_GDN2=0`, `_I8=0`).
