# Replies in long chats: a second attention kernel, Dec 31, 2026

RTX 5080, quick build (sm_120), models all in VRAM unless said, 32K context, greedy, no guessing, one conversation. **Off unless asked for.**

**What was slow:** a word costs more the longer the chat, and that cost didn't depend on how many bytes the context memory has (8-bit and 4-bit alike): `k_attn` was held up by its own work, not by memory.
It kept its sums in spill memory (the number of heads a group wasn't known when compiled) and went through 16 heads where a model has 3 or 4. `TIERLM_Q4X_GROUP=2` made it slower still.
**`k_attn_w`** (`engine/kernels/attn.cuh`): the group's size fixed when compiled, several numbers a read, a warp's cells read together. The same operations in the same order.

| `TIERLM_Q4X_ATTN_WIDE` | |
|---|---|
| unset, 0 | `k_attn`, as before |
| 1 | `k_attn_w`: the same bits |
| 2 | and a span in as many parts as the card has cores (84 here), not 32: faster, rounding differs |

`k_attn` stays where it was faster: groups of 16 heads, q5_0, groups of 8 heads of 128 in f16 or f32, and several tokens at once with groups of 4 heads of 256 in f16. Families with a recipe of their own (Gemma 4, gpt-oss, NemoChonk, Nemotron, Inkling 2, DeepSeek) always use theirs, with both settings.

## Speed, about 24,000 tokens in the chat (tok/s; `raw/`)
| Model | KV | Off | 1 | 2 |
|---|---|---|---|---|
| Llama 3.2 3B Q8_0 | f16 | 79 | 96 | 106 |
| the same | q8_0 | 63 | 86 | 97 |
| Qwen3 4B Q8_0 | q8_0 | 47 | 64 | 72 |
| Qwen3.5 9B Q8_0 | f16 | 73 | 75 | 78 |
| the same | q8_0 | 67 | 75 | 78 |
| Qwen4 NVFP4, spilling, 18,313 tokens | f16 | 123 | not run | 124 |

One or two runs each. Off: 0.33 ms more a word for every 1,000 tokens with Llama in f16, 0.45 in q8_0 and q4_0; with 2: 0.18 and 0.21. At about 1,500 tokens there is little difference.
Llama q8_0 with prompt lookup 6, 11,181 tokens (while AMD's code was compiling): 100, 130, 137, the same text. Qwen4 reads about 2,000 tokens a word at most, so it gains nothing.

## Accuracy, Llama 3.2 3B, 6,000 words read one by one, against f16 as it is now (`raw/acc.txt`)
| | Identical | KL | Same first word | Perplexity |
|---|---|---|---|---|
| f16, 1 | 6,000 | 0 | 100% | 10.286 (off: 10.286) |
| f16, 2 | 32 | 0.0007 | 98.75% | 10.292 |
| f32, off | 0 | 0.0008 | 98.50% | 10.292 |
| q8_0, off | 0 | 0.0011 | 98.25% | 10.292 |
| q8_0, 2 | 0 | 0.0010 | 97.95% | 10.285 |
| q4_0, 2 | 0 | 0.064 | 86.07% | 10.841 |

So 2 is rounding, no more than f32 against f16. **q4_0 loses much more on Llama than on Qwen4** (0.0100 in `5090-2026-12-22-kv`).

**The kernel alone** (`engine/kernels/tests/attn_w_gpu.bat`, `raw/kernel.txt`): 17 shapes and types, among them three conversations at once and Qwen4's kept blocks, at four lengths and numbers of parts: every bit the same, 68 of 68.
With three Qwen4 conversations in q8_0 it was 8 to 13% slower than `k_attn`.

**Compiled:** NVIDIA sm_75, 86, 89 and 120; AMD, all 11 card types and the app for gfx1201. Run only on the 5080 (sm_120).

## The independent test (by an agent that didn't write it; `raw/independent/`)
No wrong text found.
- **Unset:** same text and speed as the commit before (Llama 3.2 3B; Qwen2.5 3B, short chats).
- **1:** 7,040 random cases with the old kernel's bits (`fuzz.cu`: every group of 1 to 8 heads, up to 16 tokens at once, 1 to 512 parts, kept blocks, NaN and infinities, reads past the end). The same text with
  Llama, Qwen3 4B, Qwen2.5 3B, OLMoE, Gemma 3, Qwen3.8 9B with MTP, and Qwen4 NVFP4 with and without DFlash, after follow-ups and live length changes.
- **Long:** Llama q8_0 at 109,189 tokens: 54.2 ms a word unset, 35.3 with 1, 28.7 with 2. f16 at 64,074: 25.8, 19.5, 16.6. One run each.
- **2:** rounding, no more than f32 against f16, on Qwen3.8 9B (KL 0.00065) and Qwen4 (0.0123; f32 0.0119).
- **4 connections, Qwen3.8 9B:** the old kernel doesn't repeat its own text there, so text proves nothing; no garbage seen.

| Fault found | Now |
|---|---|
| 1 was 3% slower with MTP in f16 (groups of 4 heads of 256, several tokens at once), 30,643 tokens | Fixed: `k_attn` for that case. 9.23 ms unset, 9.15 with 1, two runs each |
| 2 also cut the spans of families with a recipe of their own, unsaid (Gemma 3: other text, short chats 10% slower) | Fixed: they keep 32 parts. Gemma 3: same text and speed. The log names the kernel and the parts |
| 2 slows short chats (about 30 tokens: Qwen2.5 3B q8_0 22%, f16 16%, Qwen3 4B 4%, Llama 3%; level by 1,500) | **Open.** Skipping the parts a short span leaves empty gained 2%, so it was taken out again: launching 84 parts is what costs. The steps are graphs, so the number launched can't follow the chat's length without capturing them again |

After the fixes (`raw/after-fixes.txt`): Gemma 3, Qwen3.8 9B with MTP and Llama, same text with 1. The fixes only choose between kernels already compiled for every card; they weren't compiled again for the other cards.
The kernel test's f16 values held NaN and infinities (bytes reversed); corrected, 68 of 68 the same.

**For another card:** `rebuild/referee/attn-pair.py` (needs nothing outside the repo). Tried here with Llama q8 weights, f16, 64K, one start each: 29,755 tokens read, 68.3 tok/s unset, 84.5 with 1; 29 tokens: 203.9 and 201.8. Same text.

## Not tested
The 5090 or any other card; AMD (compiled only); several conversations with Qwen4; 256K; pictures; sampling; the chat page; the default for each card's number of cores.
