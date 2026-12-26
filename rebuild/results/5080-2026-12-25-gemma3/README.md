# Gemma 3 on our engine (Dec 25, 2026, night, RTX 5080 PC)

Claude's measurements, not confirmed by Chad. RTX 5080, Ryzen 7 9800X3D, 31 GB RAM, the quick build (RTX 50 only). 16-bit context memory, greedy, no guessing.
Files (unsloth): gemma-3-1b-it Q8_0 (its own limit: 32K), gemma-3-4b-it Q8_0, gemma-3-27b-it Q4_K_M.

New: Gemma 3 is on by default (`TIERLM_G3=0`: off); its prompts are read 2,048 at once (`TIERLM_G3_PREFILL=0`: 16 at a time); **a dense model's context memory
that doesn't fit on the card waits in page-locked RAM, whole layers of it, and the card's kernels read it there** (`TIERLM_KV_LAYERS_RAM=0`: not, `n`: at
least n layers). The prompt reader copies such a layer 4,096 cells at a time (`TIERLM_KV_SLICE`). NVIDIA only so far.

## Right? Against the exact answer (`plain_ref`; `EXACT=file` keeps it for the next check)

Distance (mean KL) and how often the likeliest next word is the same. The sliding window is 512 (1B) and 1,024 (4B, 27B), so 1,400 tokens go past it.

| | Word by word | Prompts, 16 at a time |
|---|---|---|
| 1B, 300 tokens | 0.00403, 97.7% | 0.00304, 100% (15 lengths) |
| 1B, 1,400 tokens | 0.00247, 97.9% | 0.00092, 95% (20 lengths) |
| 1B, 1,400, card limited to 1.5 GB, RAM | 0.00266, 97.4% | 100% |
| 4B, 300 tokens | 0.00081, 98.7% | 0.00127, 100% |
| 4B, 1,400 tokens | 0.00091, 98.9% | 0.00050, 95% |
| 4B, 1,400, card limited to 3 GB, RAM; and with the SSD (small PC imitated) | 0.00078, 98.8% (both) | 100% |
| 27B, 300 tokens, 4K, VRAM and RAM | 0.00083, 99.0% | 0.00057, 100% |
| 27B, 300 tokens, 4K, 12 GB of the card, 30 layers on the SSD | 0.00073, 99.0% | 0.00041, 100% |

| Prompts at once | Distance, same word |
|---|---|
| 1B, 24 lengths to 1,400 (16 at a time, the same lengths: 0.00177, 95.8%) | 0.00087, 95.8%; small ring, pieces of 256: 0.00061, 95.8%; attention by threads: 0.00294, 95.8% |
| 4B, 24 lengths (16 at a time: 0.00045, 95.8%) | 0.00105, 100%; small ring: 0.00089, 100%; by threads: -0.00009, 100%; RAM and SSD: 0.00103, 100% each |
| 27B, 9 lengths, 4K | RAM 0.00024, 100%; SSD 0.00026, 100% |
| **27B at 128K**, 5 lengths to 300, 10 layers' context memory in RAM | 0.00015, 100% |
| 4B, 3 GB, 5 layers' context memory in RAM, slices of 128 cells | 0.00107, 100%; by threads -0.00007, 100%; slices of 4,096: 0.00106, 100%; 16 at a time: 0.00005, 100% |

A code hidden in the middle of a long prompt, 128K: found by the 27B at 3,051, 11,051 and 28,051 tokens (908, 900, 882 tok/s), by the 4B at 3,051, 28,051
and 90,051 (13,512, 12,293, 10,118 tok/s).

## Speed (`speed.py`, second read of each length; replies: two of 200 tokens)

| | Prompts, tok/s (113, 913, 2,013, 6,013 tokens) | Replies, tok/s |
|---|---|---|
| 1B at 32K, on the card, two starts | 11947 32621 37716 36848 / 12189 32547 37675 36828 | 433.9 433.2 / 431.8 433.8 |
| the same, 16 at a time | 5156 5236 5039 4597 | 432.5 433.4 |
| 4B at 128K, on the card, two starts | 6496 10681 13830 13590 / 6536 10731 13844 13568 | 159.8 160.1 / 160.1 159.8 |
| the same, 16 at a time | 2009 1781 1584 1384 | 159.5 159.4 |
| **27B at 128K**, one start: 10 of 62 layers' context memory (10.7 GB) and 13 feed-forward parts (4.3 GB) in RAM | 396, -, 897, 907 | **13.7 13.7** |
| the same, only the 2 layers that must go in RAM, 53 feed-forward parts there | 207 834 790 660 | 4.5 4.5 |
| the same as the first, the context memory read from RAM instead of copied in slices | 431, -, 521, 306 | 14.2 14.3 |

**27B in a longer chat** (120 tokens after a prompt of that length): 12.9 tok/s at 1,539 tokens, 11.0 at 10,039, 8.2 at 28,039. Each word reads what the chat
has filled, over the bus. By that line the 4.5 tok/s layout would win past about 88,000 tokens (worked out, not run).

The first 27B load takes two passes (45 to 87 s): the room it needs is measured, then it is remembered.

## Why the 27B was refused before

At 128K and 16-bit, its ten full-length layers' context memory alone is 10.7 GB; with the attention weights that doesn't fit in 16 GB, and whole layers went to
RAM, which the engine can't run. Also changed: the sliding layers' ring keeps the window and 1,040 cells more, not 5,120 (it saves 1.7 GB; cutting a
chat back by more than about 1,040 tokens reads it again).

## The other models that share the changed code

| | Result |
|---|---|
| Llama 3.2 1B, Qwen3 4B, OLMoE, 10 prompt lengths against the exact answer | 0.00054, 100% / 0.00040, 100% / 0.00434, 100% |
| Qwen3 4B, all 36 layers' context memory in RAM, slices of 64 | 0.00040, 100% |
| Qwen3 4B at its 40K, all on the card, new / `TIERLM_KV_LAYERS_RAM=0` | 154.1 154.1 / 153.8 153.9 tok/s |
| Qwen3 4B, card limited to 6.5 GB, 29 layers' context memory in RAM | 148.0 148.6 tok/s, prompts 9165 9614, the same text; **refused before** |
| Qwen3.8-9B Q8_0, 128K, all on the card (three starts) | 88.9 89.1, 88.6 89.0, 89.1 89.1 tok/s |
| the same, limited to 9.5 GB, new / switch at 0 | 88.7 88.4 / 89.2 89.2, the same text |
| Llama 3.2 3B, 128K, new / switch at 0 | 193.3 193.0 / 193.8 193.3, the same text |
| Qwen4 NVFP4, 128K | 78.8 78.7 (preview 8: 78.8 78.8), prompts 3214 5230 (927, 2,027 tokens), right |
| Qwen3.6 Q6_K, 128K | 64.9 64.9, prompts 1247 2476 (916, 2,016 tokens), right |

| Full build: Gemma 3 4B, 128K | 160.9 161.3, prompt 10795 (913 tokens), right |
| Full build: Qwen4 UD-Q4_K_M, 128K, experts following | 90.0 90.5 (90 to 93 before), prompt 2658 (927 tokens), right; experts held: 59.8 61.5, prompt 333 |
| Full build: NemoChonk UD-Q8_K_XL, 128K, experts following, no learned experts, new / preview 8 | 13.7 13.8 / 13.5 15.1, prompt 247 / 245 (919 tokens); right, the two texts part at character 1,233; experts held: 6.2 5.5, prompt 94 |

Compiled: `check-cards.bat nvidia` (RTX 20 to 50) and the full build. AMD: not compiled. Not run since the change: gpt-oss, Gemma 4 and Flash-Next (no files here).
