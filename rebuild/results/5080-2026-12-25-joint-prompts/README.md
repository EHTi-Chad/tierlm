# Several conversations' prompts in one pass, and embeddings on the processor (Dec 25, 2026, RTX 5080 PC, 2:37 to 3:05 PM)

Claude's measurements, not tried by Chad, in no zip. The release build (RTX 20 to 50 code) compiles; not compiled for AMD.

## 1. The first word with several connections
Setting tried first: `TIERLM_Q4X_SHORT=16` (each prompt read at once, one after another). **Not the fix:** each short prompt fetches its own experts from RAM, about 0.34 s with Qwen3.6.
Then written: **all the conversations' prompts in one pass** (`Engine::prefill_shared`, `q4x_engine.cu`, `nc_prefill.inc`; called by `engine_shared`, `src/model_engine.cpp`), from 17 tokens
in all; `TIERLM_Q4X_JOINT=0`: off, `=n`: from n tokens. It runs only with `TIERLM_OWN_CONNS=1`, which stays off. Not taken: pictures, a conversation past the sparse attention's
budget, more than the reader's most tokens, a RAM pool below 90%.

First word in seconds, 32K each with 4 connections, 64K with 2, f16, temperature 0, no guessing, VRAM limit 14,500 MB, experts held, one start, round 1 / round 2:

| | ggml's graph | ours before | `SHORT=16` | one pass |
|---|---|---|---|---|
| Qwen4 UD-Q4_K_M, 4 | 0.36 to 0.44 / 0.82 | 1.08 to 1.12 / 0.92 | 0.87 to 0.90 / 0.84 | **0.78 to 0.82 / 0.43** |
| Qwen4, 2 | 0.26 / 0.19 to 0.22 | 0.47 / 0.36 | 0.62 to 0.65 / 0.53 | see below |
| Qwen3.6 Q6_K, 4 | 0.36 to 0.45 / 0.31 | 0.62 to 0.67 / 0.58 to 0.62 | 1.42 / 1.35 | see below |
| Qwen3.6, 2 | 0.25 / 0.22 to 0.26 | 0.33 / 0.29 to 0.32 | 0.72 / 0.56 | see below |

(ggml and "ours before": `5080-2026-12-25-own-conns`.) Round 1 is still about twice ggml's: not explained. Together, 4 connections, one pass: Qwen4 156.0 / 161.1 tok/s (100-token replies),
Qwen3.8-9B Q8_0 317.7, first word 0.08 to 0.09 s (one round).

### The rest of the table, 3:11 to 3:27 PM: one pass doesn't beat ggml's first word
Same program and settings, 100-token replies, one start each, ggml's graph run again beside it (`rebuild/referee/conns-joint.sh`, output `conns-joint.out`). Round 1 / round 2:

| | First word, one pass | First word, ggml | All together, one pass, tok/s | All together, ggml |
|---|---|---|---|---|
| Qwen3.6 Q6_K, 4 | 0.78 / 0.58 | 0.36 to 0.45 / 0.29 | 86.9 / 87.0 | 78.8 / 80.4 |
| Qwen3.6, 2 | 0.54 / 0.41 | 0.26 to 0.31 / 0.22 to 0.25 | 74.2 / 74.9 | 70.6 / 72.2 |
| Qwen4 UD-Q4_K_M, 2 | 0.41 to 0.43 / 0.31 to 0.33 | 0.24 to 0.30 / 0.18 to 0.22 | 139.9 / 148.5 | 120.7 / 121.2 |

Against ours before (windows of 16): Qwen3.6 with 2 got worse (0.33 / 0.29 to 0.32), with 4 no better (0.62 to 0.67 / 0.58 to 0.62); Qwen4 with 2 a little better (0.47 / 0.36).
The openings of one pass's replies read (Qwen3.6 round 2, Qwen4 both rounds): coherent, cut at 100 tokens; one wrong fact in Qwen3.6's whale essay ("microscopic pygmy sperm whale"), which ggml's graph writes too.
Qwen3.6's VRAM experts did only 12 to 33% of a reply's expert work (ggml's 11 to 34%), so its learned experts didn't suit these prompts: more RAM work than in real use, on both sides.
Likely cause, not timed: experts that few tokens picked are copied to the card whole. Next: work those out on the processor.

### Where the time goes, 3:58 to 4:14 PM: fetching experts, and prompts that miss each other
`rebuild/referee/conns.py`, the same program and settings, 2 connections, 100 tokens, three starts a model: plain, `TIERLM_Q4X_PREFILL_PROF=1` and `=2` (it waits for the card after each stage).
First word, plain, round 1 / 2: Qwen3.6 0.52 to 0.54 / 0.41 s, Qwen4 0.45 to 0.47 / 0.29. Passes with `=1` but the last two (`=2`), ms:

| Pass | Total | Expert plan and first copies | Experts (waits for later copies too) | All the rest | Copied from RAM |
|---|---|---|---|---|---|
| Qwen3.6, 52 tokens (both prompts) | 484 | 398 (82%) | 56 | 30 | 6.07 GB |
| Qwen3.6, 33 tokens (one prompt, and one word of the other) | 310 | 242 (78%) | 42 | 26 | 5.10 GB |
| Qwen4, 74 tokens (both) | 277 | 202 (73%) | 45 | 30 | 3.59 GB |
| Qwen4, 44 tokens (one, and one word of the other) | 262 | 191 (73%) | 39 | 31 | 3.18 GB |
| Qwen4, 43 tokens (one alone) | 237 | 167 (70%) | 38 | 32 | 3.11 GB |
| Qwen4, 32 tokens (one, and one word of the other) | 200 | 134 (67%) | 32 | 34 | 2.54 GB |

1. **Fetching and working out experts is 83 to 94% of a pass**; everything else is 26 to 34 ms. 49 to 155 MB copied a token, about 13 to 18 GB/s over the two expert stages. The first stage also holds
   the wait for the picks and the plan made on the processor: not timed apart from the copies.
2. **The two prompts often aren't read together.** The first to arrive starts alone (Qwen4 31 tokens in windows of 16: about 150 ms; Qwen3.6 20 tokens: about 120 ms) and the second waits, then is read in a
   pass of its own. Seen in Qwen4's round 1 (both timed starts) and round 2 (one of two), Qwen3.6's round 2 (`=1`; `=2` has the same 33-token pass). So Qwen4's round 1 is slower than its round 2 by
   chance of arrival, which explains the "not explained" above for 2 connections; 4 connections not looked at.
3. Qwen3.6's 17 to 18 GB in RAM could not be pinned in any of today's starts ("pinning failed"); Qwen4's 13 GB has no such line. No slower for it here: 13.4 and 18.0 GB/s against 13.8 to 15.3.

Next: few-token experts on the processor (1), and a short wait or a joint start for prompts that arrive together (2). Neither tried. Output: `conns-timing.out`, `conns-timing-q4.out`, logs `jt0`, `jt1`, `jt2` in
`C:\dev\referee\conns-q36` and `conns-q4`.

Exactness, 9B, 4 conversations in mixed steps against each alone (`conns-exact.sh`), KL: 120 tokens, ours 0.00063 0.00002 0.00413 0.00179, ggml 0.00061 0.00002 0.00554 0.00145;
300 tokens, ours 0.00338 0.00004 0.00127 0.00124, ggml 0.00195 0.00003 0.00118 0.00094. The 9B's replies beside each other: three the same as alone, the fourth parts after 139 of 424
characters (before, with windows, all four were the same). Qwen4's four openings read: right.

One connection (the code it uses was rearranged), a prompt of about 2,000 tokens, 128K, 100 tokens, one start: Qwen3.8-9B the same text as the 1:54 PM program, 87.1 / 87.0 tok/s, first word 0.48 / 0.50 s.
Qwen4 UD-Q4_K_M: a right summary, 79.2 tok/s, first word 2.47 s on the first read after a load; not compared with the old program.

## 2. Embeddings on the processor: our own code (`engine/cpu/embed_cpu.cpp`, `TIERLM_OWN_EMBED=0`: ggml's graph)
nomic-embed-text v1.5 Q8_0, made-up tokens, `rebuild/referee/embed-cpu.sh`, middle values in ms, ggml's graph on the same `tierlm-cpu.dll`; error against the exact answer:

| Tokens | 1 thread, ours / ggml | 8 threads, ours / ggml | Error, ours / ggml |
|---|---|---|---|
| 8 | 6.8 / 7.1 | 1.5 to 1.7 / 2.1 to 2.3 | 4.8 / 4.9% |
| 40 | 19.9 / 21.3 | 3.3 to 3.9 / 4.1 to 4.4 | 4.1 / 4.0% |
| 200 | 80 / 89 | 11.7 to 13.4 / 14 to 16 | 4.4 / 4.2% |
| 1,000 | 556 / 672 to 681 | 79 to 82 / 102 to 105 | 3.8 / 3.6% |

With every matrix as floats ours equals the exact graph to within 0.0001%. On by default. Not tried: BERT files (none here), other processors, "fast cores first" (our threads aren't kept to cores),
the server's embedding route, AMD PCs' builds.
