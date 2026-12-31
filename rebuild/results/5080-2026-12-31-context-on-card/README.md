# Context memory that can't fit the card: that setting is not available, Dec 31, 2026

Chad's rule (`CLAUDE.md`). RTX 5080, smaller cards imitated with `vram_limit_mb`; development build (sm_120). `TIERLM_CTX_CARD=0`: as before.

**The engine** (`src/model/load.cpp`, after the plan, before any weight is read): refused when the context memory can't be on the card beside what must be there, with the settings that fit, worked out by the same planner
with 256 MB to spare. Not when a 4K context wouldn't fit either (then it isn't the context). Dense models whose context does fit but which run faster with part of it in RAM (`kv_layers_ram`) are as before.
**The page:** such lengths and precisions are greyed out, with the reason and what fits. Its sum is made in the model's favour (`card_bytes`, 512 MB kept free): at the edge a setting can look available and be refused by the engine, in under a second.

| Refused | Card held to | After | Before this change |
|---|---|---|---|
| Qwen4 UD-Q4_K_M, 128K, f16 | 5,000 MB | 0.4 s | 50 s, "DeltaNet memories not on the card" |
| the same, q8_0 | 4,000 MB | 0.4 s | not run |
| Qwen3 4B Q8_0, 40K, f16 | 4,500 MB | 0.2 s | not run; planned with context in RAM |
| Gemma 3 4B Q8_0, 128K, f16 | 4,000 MB | 0.2 s | not run; planned with context in RAM |
| GLM-4.7-Flash Q4_K_M, 128K, f16 | 5,000 MB | 0.3 s | not run; planned with context in RAM |

- "Planned": from the log of the plan, just before it is refused now.
- Every setting the message named was then loaded (`raw/try4.py`): 12 of 12 with the final code. Earlier forms named settings that were refused: the prompt reader's room (GLM), and another precision's working memory (hence the 256 MB).
  Where no precision fits the whole length, how far 8-bit goes is named too. The engine counts its prompt reader: Qwen4 at 128K q8_0 loads on 5,000 MB, but reads prompts 16 tokens at a time, so the message names 48K.
- Still loads: Qwen4 128K f16 held to 8,000 MB and on the whole card; Qwen3 4B 40K f16 on the whole card. Each answered one question correctly.
- The page: Qwen4 (8, 5, 3.5 GB, no limit), GLM, Qwen3 4B, OLMoE; no page errors.

**Find the fastest settings** (`raw/tune.py`): never changes the context, so it stops with the same message. Can't fit: 0.2 s (Qwen3 4B, 4,500 MB), 0.4 s (GLM, 5,000 MB), 1.5 s (Qwen4 128K f16, 5,000 MB); no model is loaded after.
Fits: finished and left the model loaded, Qwen3 4B q4_0 in 45 s, GLM 64K f16 at 7,000 MB in 121 s, Qwen4 128K f16 at 8,000 MB with its draft layer in 111 s.

## Changing the length of a loaded model: an older fault, fixed
With part of the context memory in RAM, every reply after a length change failed: "context memory not on the card" (0.9.17 too: 2 of 3 tries with room-test1's program, 4 of 6 with this one). The memory was page-locked as it should be; `card_reads` asked CUDA
about it from a thread that had never used the card, and got no answer. Now that thread is connected to the card and asks again: 6 of 6 (`raw/live2.py`).
Then, for the rule: a longer context while part of it is in RAM goes through a load, which judges it (the page says "Needs a reload"). A shorter one is changed at once. Three models, both ways: the chat's code word was remembered each time (`raw/live3.py`).
Changing a loaded model's precision into one that can't fit (only possible through the API) is refused, and leaves no model loaded.

Compiled: NVIDIA sm_75, 86, 89, 120; AMD: the engine for all 11 targets, the app for gfx1201.
(The page: only its suggestions were made stricter than the engine's after these runs, looked at again in the page alone.)

## Not tested
A real 8 GB card; an AMD card; several connections beyond Qwen3 4B with two; the SSD tier with context that can't fit.
