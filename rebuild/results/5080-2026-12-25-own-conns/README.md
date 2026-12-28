# Several connections on the new engine (Dec 25, 2026, RTX 5080 PC)

**State, 2:36 PM: faster than ggml in total speed on the three models run (below), still switched off:** the first word comes later than ggml's when experts are
in RAM. `TIERLM_OWN_CONNS=1` turns it on; without it several connections run ggml's graph, as before.

## Afternoon: faster than ggml (RTX 5080, f16, temperature 0, no guessing, one start each, Claude's measurements)
All together, tok/s, round 1 / round 2 (`conns.py`). Qwen4 and Qwen3.6: 128K shared by the connections, VRAM limit 14,500 MB, experts held, 200 tokens; the 9B: 32K each, 300 tokens.

| Model | 1, ours | 2, ours | 2, ggml | 4, ours | 4, ggml |
|---|---|---|---|---|---|
| Qwen3.8-9B Q8_0, all on the card | 88.3 to 88.6, one 86.4 | 170.6 / 171.1 | 155.3 / 157.1 | 317.7 / 318.2 | 271.3 / 272.3 |
| Qwen4 UD-Q4_K_M, VRAM and RAM | 94.0 / 98.0 | 132.9 / 145.0 | 114.0 / 117.1 | 139.4 / 155.3 | 123.0 / 126.8 |
| Qwen3.6 Q6_K, VRAM and RAM | 61.7 / 62.6 | 73.3 / 73.2 | 69.8 / 70.2 | 85.1 / 85.3 | 78.8 / 79.6 |

**First word, seconds, round 1 / round 2: slower than ggml, not fixed.** Qwen4, 2: 0.47 / 0.36 against 0.26 / 0.19 to 0.22; 4: 1.08 to 1.12 / 0.92 against 0.36 to 0.44 / 0.82.
Qwen3.6, 2: 0.33 / 0.29 to 0.32 against 0.25 / 0.22 to 0.26; 4: 0.62 to 0.67 / 0.58 to 0.62 against 0.36 to 0.45 / 0.31. Likely cause (from the code, not timed): prompts of up
to 32 tokens go 16 columns at a time, each window waiting for the processor's experts; ggml takes all the prompts in one step.

What was wrong:
1. A step's word scores (1 MB a conversation) went through three new buffers; Windows' new pages cost 0.7 to 0.9 ms a step. Kept from step to step now
   (`seq_lg_`, `seq_rows_`, `Batcher::give`): the 9B's two together 145.6 to 152.3.
2. The room kept for the engine was an estimate (2,652 MB in all where the engine took 944): with 4 connections a feed-forward part went to RAM. Measured
   plus 256 MB now, several connections only (`need_of`, `src/model/load.cpp`): 4 together 239.9 to 300.4. One connection still keeps the estimate: not changed, worth a look.
3. **The tensor-core product (`k_wq8_tc2`) is slower than the plain one for a dense model on this card, one connection too:** a word 12.90 against 11.33 ms, 77.5 against
   88.3 tok/s; 2 together 152.8 / 170.0, 4 together 300.3 / 317.1. **On by default now, whatever the connections switch:** dense models on cards of under 128 units use the
   plain one; the 5090 (170 units) keeps the tensor cores until measured. `TIERLM_Q4X_TC=1` / `0`: asked for. Accuracy over 1,200 words: perplexity 7.2608 tensor cores,
   7.2641 plain, right first word 54.63 / 54.55%. With 3 MTP guesses, 400 tokens, one start: Python 185.6 tensor cores / 186.5 plain (19.59 / 19.15 ms a check), essay 126.8 / 118.4
   (20.23 / 17.98 ms): the checks are shorter, but the essay's other text kept fewer words (2.56 / 2.13), so its speed was lower. More starts and sampling needed.

Checks passed: the 9B's replies the same as alone to the last character with 2 and 4, joining 1.5 s apart (4), and beside a prompt of about 2,000 tokens (2).
One connection, Qwen4, this folder's first commit against the program before it, two starts each: the same text in three prompts, 178.9 / 176.4, 102.2 / 100.6, 151.2 / 150.4 tok/s; the
old program's failure of 1:27 PM didn't come back in its two loads. Mixed steps of 4 conversations against each alone (`conns-exact.sh`, 9B, 120 to 360 tokens, 24 comparisons):
mean KL ours 0.0014, ggml 0.0013. `check-cards.bat nvidia`: passes, with these changes.

NemoChonk: loaded once with 2 connections (its RAM pool holds 7,022 of 11,755 experts), stopped during its second load for the handoff. No reply yet.

## To beat: ggml's graph
The program of Dec 25, 12:41 PM, Qwen3.8-9B-Distill Q8_0, all on the card, 32K a connection, f16, temperature 0, no guessing, 300 tokens,
one start, `rebuild/referee/conns.py` (Claude's measurement):

| Connections | Each, tok/s | All together (round 2 / round 1) |
|---|---|---|
| 1 (our engine) | 77.4 to 77.6 | - |
| 2 (ggml's graph) | 78.2 | 157.1 / 155.3 |
| 4 (ggml's graph) | 67.9 to 68.1 | 272.3 / 271.3 |

At temperature 0 the texts part from the same prompt alone after 80 to 1,326 characters already on ggml's graph, so "the same text" is no test here.
No baseline yet for Qwen4, Qwen3.6 or NemoChonk, nor at 128K.

## The first run, at 1:25 PM, before the fixes (`TIERLM_OWN_CONNS=1`, same model and settings, one start)
2 connections: 72.6 each, **145.7 all together** (round 1: 145.1), so about 6% behind ggml's graph. Both replies were the same text as alone, to the
last character (300 tokens, two rounds); on ggml's graph they part. 4 connections, joining late, long prompts: not run.

One connection, new program against the old: Qwen3.8-9B the same text, 77.5 tok/s both. Qwen4 UD-Q4_K_M: new program only, 200 tokens, 88.9 and
109.4, two readable replies that differ (experts move). The old program (`tierlm-server-own.exe`) closed the connection just after loading Qwen4
in that comparison, nothing in its log: not explained.

## How it works
- One connection keeps its kernels' work, graphs and cells. Some kernels it uses did get an extra "is there a table?" branch (attention, sparse
  attention, the convolution's epilogue), so its speed and text must be checked again.
- A step of several conversations: up to 16 tokens, each column with its conversation, that one's first and last column, and its first cell
  (`ShCols`, `engine/kernels/kcommon.cuh`). DeltaNet's, GDP's, the convolution's and the n-gram memories run per conversation. Graphs of its own
  (`graphs[3]`, `[4]`); `Engine::set_shared` before `step()`. No checks of guesses in it: those stay on conversation 0, alone.
- A long piece of a prompt is read at once by its conversation (`set_prefill_seq`: the layers' addresses moved for that call).
- Each conversation has its own part of the context memory (`Model::seq_region_`: cell = s x region + position, whole 64s).
  `alloc_cells`, `resize_ctx`, `remake_kv`, `qsa_upload*` follow it.
- The app's side: `Model::engine_shared` (`src/model_engine.cpp`), called for `eval_seqs`.
- Qwen3.5 to 3.8, Qwen4, NemoChonk. gpt-oss and Gemma 4 (rings) still refuse: ggml's graph.

## Left, in this order
1. **The first word with experts in RAM.** First time `TIERLM_Q4X_SHORT=16` (prompts from 17 tokens read at once) with Qwen4 and Qwen3.6, 2 and 4 connections, no code needed.
   If it doesn't beat ggml: read the conversations' prompts together in one pass.
2. NemoChonk with 2 connections against ggml's graph (each load about 3 minutes, two loads the first time; run it alone, it fills the RAM).
3. The dense kernel rule with MTP: more starts, normal sampling; and the 9B on the 5090.
4. A changed context length with chats in the cache, a chat saved and restored, a picture, one reply guessing alone and a second joining it; `--late` and `--long` with experts in RAM.
5. `check-cards.bat amd` on the 5090 PC. Then the switch on by default.

The server hands a prompt over in pieces of 256 tokens (`Batcher::eval`, `tools/server.cpp`): larger ones may read faster. Not tried.
