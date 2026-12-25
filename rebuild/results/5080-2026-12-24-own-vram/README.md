# RTX 5080 PC, Dec 24, late night: the card's ordinary memory by our own code

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API (`rebuild/referee/ab.py`), not confirmed by Chad. 128K, f16, temperature 0.

**What changed:** weights, context memory that doesn't grow, the DFlash drafter's weights and ring, the picture model's and the embedding model's weights are taken, filled and given
back by our own code (`card_alloc_n` and `card_alloc_ctx` in `src/card_mem.cpp`, over `engine/core/backend_gpu.cu`). `TIERLM_OWN_VRAM=0`: ggml's for these alone. `TIERLM_OWN_MEM=0`: ggml's
for all card memory. AMD: off by default. **Still ggml's:** a model over several cards, ggml's own graphs' working memory and their scratch (`stream.cpp`, `model_lend.cpp`), drafts through the
model itself (`state.cpp`), pinned RAM, and the tensor table. The buffers are still handed to the loader as ggml buffers.

| Ours / ggml's | Reply 1 (Python code) | Reply 2 (essay) | Load, s |
|---|---|---|---|
| Qwen3.8-9B-Distill Q8_0, 3 MTP guesses, 500 tokens, one start | 189.6 / 189.5 tok/s | 124.9 / 125.5 | three starts each in turns: 4.5 to 4.8 for both |
| Qwen4 UD-Q4_K_M, DFlash 4, lookup 6, VRAM limited to 14.5 GB, experts held, 800 tokens, one start | 103.4 / 104.1 | 71.6 / 72.7 | 118 / 117 (both loaded twice) |

- The same text, ours and ggml's, in all four replies.
- These Qwen4 speeds are low because no learned experts were in place (VRAM experts did 31% of the work; 70% in `5080-2026-12-24-gaps`): a slip in the test, the same for both.
- Pictures, Qwen3.5-9B Q8_0 with its F32 picture file (`rebuild/referee/picture.py`): two pictures of four coloured quarters, all eight colours right, with ours and with ggml's.
- The first load of the day's build took 28 s: the file had left Windows' memory (NemoChonk ran before it).
- Qwen4 again with learned experts in place (the same folder for both), tonight's program / the evening's before both of tonight's changes, one start: code 154.5 / 154.3, essay 99.5 / 100.8, load 59 / 59 s, the same text.

## NemoChonk UD-Q8_K_XL with it (later the same night, commit `cc6db4c`'s program)
128K, f16, temperature 0, no guessing, experts in VRAM, a 22 GB RAM pool and the SSD, the same learned experts at every start, 800-token replies, two starts each in turns
(ours, ggml's, ggml's, ours), `rebuild/referee/long-reply.py`, ours against `TIERLM_OWN_VRAM=0`:

| | Ours | ggml's |
|---|---|---|
| Reply after an 8,296-token prompt, tok/s | 27.3 28.2 | 27.0 28.0 |
| Reply after a 33-token prompt, tok/s | 52.9 52.2 | 50.9 52.2 |
| The long prompt, s | 36.5 36.0 | 35.8 35.7 |
| Load, s | 174 175 | 174 174 |

The same speed: the differences are as large as those between two starts of one setting. The texts differ from start to start with either setting (the VRAM experts follow the
reply), so the text was not compared word for word. Both replies of the first start with ours were read (the long one in part): they make sense, all of it the model's thinking.

Not tested: the chat page, the 5090, AMD, several cards, an embedding model, other KV types.
