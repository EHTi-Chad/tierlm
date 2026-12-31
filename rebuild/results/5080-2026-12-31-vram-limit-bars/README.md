# The page's memory bars with a VRAM limit, Dec 31, 2026

RTX 5080, development build (sm_120), Llama 3.2 3B Q8_0 and OLMoE Q4_K_M, f16 context, no guessing. MB as the system counts them (1,048,576 bytes).

**Before:** the page never said a limit was on. And changing the length of a loaded model looked only at the card's free memory, so it went past the limit:
Llama 3B limited to 6,000 MB, 8K changed to 64K live, held 10,652 MB.

**Now**
- Live length changes stay under the limit (`tools/server.cpp`, `context_plan`), with 512 MB to spare; otherwise "Needs a reload", with the limit as the reason. `TIERLM_LIMIT_LIVE=0`: as before.
- Setup page: the VRAM bar names the limit and splits what is free into "Free, under the limit" and "Kept free by the limit"; a line says a limit is on and where to change it. A context that can't fit names the limit, not the card (the engine's message too).
- Model loaded: the VRAM tile, a mark on the small bar, the copied line and the table give the limit. `/api/info`: `vram_limit`; `/api/context`: `vram_room`, `by_limit`.
- A limit above the card's size counts as none.

| Live change (`raw/final.txt`) | Limit | Result | tierlm then holds |
|---|---|---|---|
| Llama 3B, 8K to 12K | 6,000 | at once | 5,338 |
| then 16K, 64K | 6,000 | refused, reload | |
| then 4K | 6,000 | at once | 4,442 |
| 8K to 64K | none, or 60,000 | at once, as before | 11,166 |
| OLMoE split with RAM, 4K to 2K to 4K | 3,500 | at once | 2,244, 2,852 |
| 8K to 64K, switch off | 6,000 | at once, as before | 11,166: over |

A known answer was right after every load and change. The page was read in the browser with a limit, without one and with one above the card; no page errors.
Compiled: the AMD engine (11 targets) and app (gfx1201), before the last change of one message's wording. The full NVIDIA build was not made.

**Not tested:** a real 8 GB card, AMD, several cards (the limit is shown for one card only), several connections, a limit with the SSD tier, a drafter.
**Seen:** the setup page counts a GB as 1,000 MB steps, the loaded page as 1,024: "6 GB" there is "5.6 GB" here, so the loaded page says both.
