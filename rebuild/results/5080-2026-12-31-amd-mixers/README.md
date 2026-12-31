# AMD: the stream mixers in two launches (`TIERLM_Q4X_HC_ST=1`), Dec 31, 2026, 5080 PC

Claude's work, not confirmed by Chad. **Nothing here has run on an AMD card.** The times are an RTX 5080 making AMD's choices (`TIERLM_Q4X_TEST_AMD=1`): not what a Radeon will do.

## What it is
Qwen4 mixes its four streams 80 times a check. AMD does each in three launches; NVIDIA's `HC_READ` in one, whose later blocks wait for its earlier ones with NVIDIA's own memory instructions. No AMD card has been seen
to run such a wait inside a launch, so `engine/families/qwen4exp/q4x_hc_st.cuh` uses two launches and no waits: the down half, then the up half, both on int8 tiles for up to 16 tokens at once.
RX 7000 and 9000 (matrix units). Q8_0 mixers of 2,048 wide, 4 streams, rank up to 256; others run as before. Off unless asked for; the log says when it runs.

## The kernels alone, RTX 5080 (`engine/kernels/tests/hc_st_gpu.cu`)
1, 3, 8, 11 and 16 tokens, with and without inject: **the same bits as `k_hc_read`** in all 10. 80 mixers, 8 tokens: 1.19 to 1.25 ms against 0.97. AMD's compiler (gfx1201): 129 and 134 registers, no scratch.

## In the engine (Qwen4 UD-Q4_K_M, 128K, f16, 8 threads, experts spilling to RAM and held still, greedy)
| | Three launches (AMD today) | Two (new) | One (NVIDIA only) |
|---|---|---|---|
| All mixers, ms a check of 8 tokens | 3.02 | 1.47 | 1.31 |

| Two starts each | Three launches | Two | |
|---|---|---|---|
| Code, ms a check | 30.31, 30.40 | 29.05, 28.90 | 4.5% shorter |
| Essay, ms a check | 36.38, 36.32 | 35.10, 34.98 | 3.6% shorter |
| Code, tok/s | 148.3, 147.8 | 137.7, 138.4 | other text: 4.00 words a check against 4.49 |
| Essay, tok/s | 54.4, 54.5 | 54.8, 55.0 | 1.92 words a check against 1.98 |

**Look at the time a check, not the tok/s:** the text is another one (8-bit rounding of X w instead of X w r, as `HC_READ` does), and how many guesses fit it is luck in one reply.
**Is it right?** It writes the same text as NVIDIA's `HC_READ`, on by default there since 0.9.13 (400 tokens of code, one start each).

The first try to time `HC_READ` here showed no difference because it wasn't on: the AMD test mode refused it. The engine now lets the test ask for it.

## In a zip: `0.9.17-amd-test5` (program code of `1528f65`, 285,317,649 bytes, SHA-256 `1d1cdec4...3d70`)
Start choice 1 has the mixers, 3 leaves them and the newest prompt code out. Here: it unpacks, the four choices set the right switches, the page opens, nothing private in it. The give-back of lent experts is in the program, switched off:
it compiles for AMD now (gfx1201), not run there.

## Not tested
It compiles for all 11 AMD targets. Any AMD card; q8_0 context memory; the other files and families; more than one connection; NVIDIA's older cards not compiled. With everything in VRAM the share would be larger.
