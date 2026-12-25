# Several connections on the new engine (Dec 25, 2026, RTX 5080 PC)

**State: written, switched off, run once with one model (below).** `TIERLM_OWN_CONNS=1` turns it on; without it several connections run ggml's graph, as before.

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

## First run of the new path (`TIERLM_OWN_CONNS=1`, same model and settings, one start)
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

## To check, in this order (only the 9B's part of 1, and 2 connections in 2, are done)
0. Make it faster than ggml's graph: a 2-token shared step against ggml's, timed.
1. One connection, switch off and on: `ab.py --hold --same`, the text and speed of the commit before.
2. `conns.py` with `--set own=TIERLM_OWN_CONNS=1`, 1, 2, 4 connections, then `--late` and `--long`; read the replies; the log must say
   "engine: N conversations at once". Then Qwen4 UD-Q4_K_M (sparse attention, experts in RAM), Qwen3.6, NemoChonk (its RAM pool).
3. `tierlm-logits --parallel` against one conversation alone: exactness.
4. A changed context length with chats in the cache, a chat saved and restored, a picture, one reply guessing alone and a second joining it.
5. `scripts\check-cards.bat nvidia` (and `amd` on the 5090 PC). Then the switch on by default.

The server hands a prompt over in pieces of 256 tokens (`Batcher::eval`, `tools/server.cpp`): larger ones may read faster. Not tried.
