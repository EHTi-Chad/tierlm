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
- Every setting the message named was then loaded (`raw/try4.py`): 11 of 11. Two earlier forms named settings that were refused: the prompt reader's room (GLM), and another precision's working memory (hence the 256 MB).
- Still loads: Qwen4 128K f16 held to 8,000 MB and on the whole card; Qwen3 4B 40K f16 on the whole card. Each answered one question correctly.
- The page: Qwen4 with limits of 8, 5 and 3.5 GB and none; no page errors.

## Not tested
A real 8 GB card; AMD (the same code, not compiled there since); several connections beyond Qwen3 4B with two; "Find the fastest settings", and changing the length or precision of a loaded model, into a setting that can't fit
(both load through the same check; as with any failed load, no model is loaded afterwards).
