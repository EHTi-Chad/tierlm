# "DeltaNet memories not on the card": found and fixed, Dec 30, 2026

Chad's RTX 3070 laptop, 0.9.16 (`3070-2026-12-29-chad-0.9.16`). Here: RTX 5090 with a VRAM limit, 64 GB RAM, Qwen4 UD-IQ3_XXS, VRAM experts following, `small-card.py`. One start each; speeds are the 5090's, not a small card's. Before the fix: the build of `17774a44`.

| Limit, MB | Context, type | Before it in that folder | Result |
|---|---|---|---|
| 7,700 / 7,150 | 128K f16 | nothing | loads, code 176.4 / 174.4 tok/s, hidden code right |
| 7,150 | 256K q8_0 | nothing | loads, 87.7 (28 fixed experts; 2.6 GB of the limit stays free: not looked into) |
| 7,150 | 128K q8_0 | nothing | loads, 159.3 |
| 6,700, 6,400 | 128K f16 | nothing | loads (at 6,400 prompts 16 tokens at a time) |
| 6,100 | 128K f16 | nothing | **refused**: really too small |
| 6,990 | 128K f16 | the tuner at q8_0 | **refused, Chad's message**: the q8_0 load had noted 1,961 MB to keep free, f16 needs 1,024 |

**The fix** (`src/model/load.cpp`, on; `TIERLM_NOTE_KV=0`: as before): the note's name has the context memory's type in it, and an amount from a note that pushes the model's own memories off the card is
replaced by the one worked out. After it, 6,990 MB, all in one folder in this order:

| Run | Result |
|---|---|
| tuner q8_0, tuner f16 | both finish, 166.3 and 149.8 tok/s |
| f16 chat | code 166.1, hidden code right |
| the f16 note made wrong by hand (1,961) | "keeping 1024 MB free, not the 1961 MB noted", loads, 164.7, right |
| fix off, no old note | loads, 179.9 |
| fix off, the old q8_0 note put back | **refused**, as on the laptop |

**Still open:** a card with truly too little room (6,100 MB here) is refused, because Qwen4's context memory goes on the card whole or not at all (`placement.cpp`: `kv_need <= budget`); dense models and DeepSeek can keep some layers' in RAM.
Not run: a real 8 GB card, other families with the fix, AMD.
