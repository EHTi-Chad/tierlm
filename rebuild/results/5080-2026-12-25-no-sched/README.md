# RTX 5080 PC, Dec 25: loading without ggml's scheduler, graphs or working memory

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API, not confirmed by Chad. 128K, f16, temperature 0, unless a line says otherwise. Every run is listed.

**What changed:** for the seven moved families the engine is made while the model loads, and if it takes the whole model (its MTP block or DFlash drafter too), ggml gets no scheduler, no graph and no
working memory (`Model::own_load_`, `engine_at_load`). A step the engine refuses later makes a scheduler then (`sched_make`; the log says `a step needs ggml's graph after all`). `TIERLM_OWN_SCHED=0`: as
before. One connection, one NVIDIA card, `TIERLM_OWN_PROMPTS` on. The VRAM kept free has its own line in the `.vram` note (`+ns`); the first load starts from the older line.
**Still ggml's:** the backends themselves, the shape of a tensor's entry, the context memory's entries, DFlash's 8-bit copies, pictures' words through an MTP block, all models not moved.

## Is it the same?
- The same text, new and old way: Qwen3.8-9B-Distill Q8_0 (code, essay: two starts each; a sum: one) and Qwen4 UD-Q4_K_M (code, essay, a sum: one start each, experts held).
- Long replies below: experts move in them, so the text differs from run to run. Read by Claude: normal English to the end of the 800 tokens. NemoChonk was still thinking there: no finished answer of its was read.
- Pictures (`picture.py`, 32K): all eight colours right, new way with Qwen3.5-9B Q8_0 and Qwen4 UD-Q4_K_M with DFlash, old way with Qwen3.5-9B.
- The context size changed under a loaded model, 32K to 64K to 16K in one chat (`context-change.py`, new): right with Qwen3.8-9B without and with 3 MTP guesses, and with Qwen4 UD-Q4_K_M with DFlash.
  The test's first wording asked for a "secret word"; Qwen4 said there was none, in the same words the old way, so the wording was the fault. It asks for a cat's name now.

## Speed: new / old
| | Code (Python) | Essay |
|---|---|---|
| Qwen3.8-9B Q8_0, 3 MTP guesses, 300 tokens, two starts each in turns | 177.2 177.1 / 177.1 177.1 tok/s | 126.1 126.1 / 126.1 126.1 |
| Qwen4 UD-Q4_K_M, DFlash 4, experts held, 300 tokens, one start | 151.3 / 153.1 | 92.2 / 93.0 |

800-token replies (`long-reply.py`), one start each, learned experts:

| | Long prompt read, s | Reply after it, tok/s | Reply after a short prompt, tok/s | Load, s |
|---|---|---|---|---|
| Qwen4 UD-Q4_K_M, DFlash 4, 9,336 tokens | 3.51 / 3.55 | 107.6 / 106.9 | 125.8 / 128.6 | 59 / 60 |
| the same, second start of the new way (its own note), 400 tokens | 3.48 | 104.0 | 140.3 | 60 |
| NemoChonk UD-Q8_K_XL, no guessing, 8,296 tokens | 34.06 / 34.35 | 29.5 / 27.9 | 51.3 / 52.1 | 176 / 176 |
| the same, second start of the new way (its own note: 2,353 fixed experts in VRAM, not 2,000) | 39.36 | 28.1 | 51.8 | 216 (with the one-time check of a full prompt step) |
| NemoChonk with 2 MTP guesses, new way only, 1,065 tokens, 150-token replies | 8.89 | 15.3 | 18.9 | 180 |

One start each: differences of a few percent here say nothing. **No speed gained; the point is that ggml's scheduler and graphs are out of the load.**

Kept free on the card, from the notes, new / old: Qwen4 2,524 / 2,573 MB, NemoChonk 1,052 / 2,177 MB.

## Found on the way
ggml's reserved room also set how many tokens a check may have. Without it a check grew to 9 with Qwen3.8-9B's MTP block: the same text at 90 tok/s instead of 126. It is set apart now (5, or the DFlash
block's size; `TIERLM_PLAN_WIDTH`).

## Not tested
The chat page; the 5090; AMD (not compiled; the switch is for CUDA only); gpt-oss, Gemma 4 and Flash-Next (no files here); Qwen3.6 and the NVFP4 file this way; a KV type but f16; a chat past 10,137
tokens; a step the engine refuses in the middle of a long chat with the card full.
