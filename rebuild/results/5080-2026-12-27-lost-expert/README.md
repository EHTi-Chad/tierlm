# 0.9.13 wrote broken text on Chad's RTX 5080: an expert that lost its place, Dec 27, 2026, 9:40 to 10:25 PM

**Found by Chad** with the released 0.9.13 zip: RTX 5080, Ryzen 7 9800X3D, 31 GB RAM, Qwen4 NVFP4, 256K, f16, DFlash 3, sampling on, "Find the fastest
settings", then a C++ `human` class. Four replies (208.6, 256.5, 264.5 and 248.1 tok/s) with missing names, stray commas and `/`, lines starting with
`1`. No error in the log. RAM was short because Claude's own tests were running when it loaded, so a RAM pool was made (17.6 GB, 7,995 experts).

**Cause:** with a RAM pool, an expert may trade into a lent VRAM place (since `abaa2a9`, Dec 22). `adapt_hot` then wrote `cold_of = -1` for it. When the
place was given back (`lend_trim`, `lend_drop`: a prompt over 16 tokens, "Find the fastest settings"), the expert had no place in VRAM and none in RAM, and
the engine counts such an expert as zeros. Every version with that code has it: previews 6, 7 and 9, 0.9.13. Not 0.9.12.
**Fix** (`4db59d0`): it keeps its place in the file. An expert with no place now stops the reply with an error, and the engine with it.

**Not the cause:** the moves beside the guess (`TIERLM_LIVE_BESIDE=0`: still broken), a pool alone, moves alone.

Claude's tests, same PC, model, 256K, f16, sampling as Chad's, a pool made on purpose (`TIERLM_TEST_PC_RAM_MB=31700,10000 TIERLM_RAM_POOL_MB=17600`):

| | Fault put back | Fixed (the same quick build) |
|---|---|---|
| An expert found with no place, after the tuner and 4 replies of 2,000 tokens | about 358,000 times | 0 |

**Complete replies, checked by MSVC** (`full.sh`, `cc.py`): the tuner, 2 replies, a 4,906-token prompt, 3 replies. Errors, in order:

| Program | Errors | tok/s |
|---|---|---|
| Released 0.9.13 | 42, 4, 36, 1, 1 (the last: a missing `Human.h`) | 255 377 320 308 235 |
| The 0.9.14 zip's | 1 (cut off at the test's 9,000 tokens: only the missing `#endif`), 0, 0, 0, 0 | 178 273 292 299 277 |

The texts differ, so the speeds don't compare the two.

**A second fault seen, not fixed:** one reply stopped with "a check waited too long for its n-gram rows": a read of the look-up table from the SSD took over a
second, 10 s after a build began writing to the same drive. The card gives up after about a second (`k_ple_late`). 0.9.13 has it too.

**Not tested:** Chad's own chat page with 0.9.14, other models with a pool, the 5090, RTX 20 to 40, a PC really that short of RAM (imitated here).
