# RTX 5090, Dec 30: the six reply switches and the expert map on by default

Claude's measurements. This PC's build (0.9.17-dev, the commit this file came with), driver 621.47, Ryzen 9 9950X3D. Qwen4-35B-A3B NVFP4, 256K, f16, all in VRAM, DFlash 2, unless said.

**What changed:** for Qwen4 (Flash-Next too) on an RTX 50, `GDN_ONE`, `PLAN_FAST`, `COMMIT_ASYNC`, `TAPS_ONE`, `GROUP` and `PICKS` (all `TIERLM_Q4X_...`) are on; `=0` turns one off.
`ATTN_ONE` only on cards of 128 units or more (a 5090 has 170): it cost 0.3 to 0.65 ms a check on a 5080 (84). Other models, RTX 20 to 40 and AMD: off, as before. In code: `reply_switches()` in `q4x_engine.cu`.

| Check ("plain": no switch set; "off": all seven `=0`) | Result |
|---|---|
| Greedy, 900 words, Python, C++, essay, 2 starts a side in turns | the same text in all 4 runs; 7.15 against 8.45 ms a check (15% less), 521 against 441 tok/s |
| As an RTX 40 (`TIERLM_Q4X_TEST_CC=8`) | none of the six runs |
| UD-IQ3_XXS, 128K, q8_0, held to 6,990 MB | the same text; Python 30.88 against 31.58 ms, essay 38.35 against 38.09: one start, no clear difference |
| Flash-Next UD-IQ3_XXS, 128K, f16 | the same text; 40.41 against 40.81 and 59.92 against 60.09 ms (`GDN_ONE` and `COMMIT_ASYNC` run) |
| Two chats at once, 64K each, 300 words, 4 rounds | rounds 2 to 4 the same text on and off, 447 against 437 tok/s together. The first round can differ, with the switches off too |
| Two pictures of four colours | all eight right |
| Chat page, plain start, five code prompts, one start | 611.8, 662.1, 665.7, 671.8, 715.5: **665.4 tok/s on average**, 7.36 ms a check, 4.90 words; no line in the log says error |
| The expert map after them | full, 21,424,320 picks: 66,949 words x 40 x 8, right |
| Compiled | `check-cards.bat nvidia` (RTX 20 to 50) and `amd`: ok. The AMD compile ran beside the greedy starts, so their times are rough |

An earlier try at two chats with guess timing on parted from round to round, on and off alike: which words are worked out together follows the clock.
The code in the five page replies: every Python block and script parses. The page shows "1 error" for the snake game it wrote; not looked into (the model's code or the preview's limits).

Not run: an RTX 5080 or any other card, long chats with this build (the night's `talk` had the same six on: no fault), more than two chats, a release build.
