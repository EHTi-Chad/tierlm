# Long prompts read faster, and the page draws less: RTX 5080, Dec 27, 2026, evening and night

Claude's measurements, not confirmed by Chad. RTX 5080 16 GB, Ryzen 7 9800X3D, 31 GB RAM, Qwen4 NVFP4, 128K, f16, no guessing unless said, one load a row,
repeated reads. Quick build of the working tree (not a release build). 0.9.14 has none of this.

**What was slow:** past 2,048 tokens our sparse attention ran the reply kernels 16 tokens at a time: 251 of about 620 ms a piece.

| Tokens/s | 2,048 | 4,096 | 8,192 | 16,384 |
|---|---|---|---|---|
| 0.9.13 / 0.9.14's code | 5,200 | 3,980 | 3,535 | 3,280 |
| Whole-piece sparse attention (`attn_u.cuh`; `TIERLM_Q4X_PF_SPARSE=0`: off) | 5,170 | 5,150 | 5,085 | 5,020 |
| + DeltaNet's scan on the tensor cores (`gdn_tc.cuh`; `TIERLM_Q4X_GDN_TC=0`) | 5,320 | | 5,243 | 5,150 |
| + Q8_0 products load whole runs (`TIERLM_Q4X_Q8_RUNS=0`) | 5,520 | | 5,410 | 5,320 |
| + a mixer's up product and gate in one kernel (`TIERLM_Q4X_HC_UPGATE=0`) | 5,600 | | 5,533 | 5,430 |
| Pieces of 4,096 (without the mixer step) | 5,460 | | 6,950 | 6,840 |
| Pieces of 8,192 (the same) | 5,265 | | 8,270 | 8,170 |

The first and last arms of the Q8_0 and mixer rows were repeated: 5,156 and 5,421 at 16,384.

**In chats (DFlash 3, VRAM experts following; second time each), pieces of 2,048 / 4,096 / 8,192:** 4,906 tokens 0.96 / 0.90 / 0.86 s, 16,840 tokens 2.90 / 2.46 / 2.50 s; ms a
check of the short reply after it 17.4, 16.7 / 17.5, 17.5 / 21.3, 21.7; of a 900-token reply after a short prompt 16.0 to 18.2 / 15.3 to 17.6 / 15.1 to 17.8. So **4,096 is the default**
(`TIERLM_Q4X_PREFILL_PIECE=8192` or `2048`): 8,192 gives back about 1,500 lent experts for a prompt, 4,096 about 900, 2,048 about 600.

**Exactness**, KL against word by word, lengths 2,060 to 6,935 (40): old 0.0107 (median 0.0033), all the new code at 2,048 0.0111 (0.0030), pieces of 4,096 0.0134 (0.0022; one length
0.150), of 8,192 0.0125 (0.0031); nearer than the old way at 20, 20 and 19 of 40. The shared places alone (`TIERLM_Q4X_PREFILL_SHARE=1`): the same to the last bit at 7 lengths, 400 MB less.

**A long prompt handed to the DFlash drafter in one go** (`TIERLM_Q4X_DFL_PROMPT=0`, `TIERLM_Q4X_PREFILL_EMBED1=0`: old): 4,906 tokens 1.00 to 1.03 s against 1.11 to 1.15, two starts each.

**A drive that doesn't answer:** the wait for the look-up table's rows is now about 8 s, not 1. With 3 s stalls made on purpose (`TIERLM_TEST_ROWS_STALL_MS`), a 900-token reply finished.

**The page** (`web/index.html`; Chrome, this PC's 1080p screen, 144 Hz): 28 drawings a second against 51 to 55, the browser's frames 144 a second against 96 to 114. Its cost to the model: small both
ways, not separable here (ms a check of old and new, page and no page, within a load: 20.7 to 25.5 against 22.3 to 22.7, and 18.0 to 19.5 against 18.1 to 19.2). **4K not tested**: Windows cut the window to the
screen. A second start of the new page was spoiled by Claude's own build running beside it, and is left out.

**No gain, off:** the experts' three steps in one kernel (`TIERLM_Q4X_PREFILL_FUSE=1`): 189 against 181 ms a piece with experts copied from RAM; the same numbers. Not timed with all experts in VRAM.

## The last build, before the commit
Qwen4 NVFP4, 256K, a RAM pool forced, DFlash 3, VRAM experts following, long prompts between: three replies to Chad's C++ prompt at 263, 309 and 305 tok/s (6,327, 6,862 and 9,000 tokens, the
last cut by the test's limit). No lost expert. MSVC: 0 errors; 3 (two texts joined with `+`); and, its files joined, 2 (a text and a number joined with `+`, and the cut end). Read: the model's own C++ slips, not
damaged text. Right code word from a text of about 4,900 tokens and a proper start of the C++ class: Qwen3.8-9B Q8_0, Llama 3.2 3B, Gemma 3 4B, Qwen3.6 Q6_K.
**Not run: GLM-4.7-Flash Q4_K_M, Qwen4 UD-Q4_K_M and UD-IQ3_XXS.** The quick build refuses their weight types; they need a full build. `check-cards.bat nvidia`: ok (RTX 20 to 50). AMD: not compiled.
