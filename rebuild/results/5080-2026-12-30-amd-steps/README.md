# The second AMD test zip: 0.9.17-amd-test1, with faster steps (Dec 30, 2026, made on the 5080 PC)

Claude's work, not confirmed by Chad. **Nothing here has run on an AMD card.** Chad passes the zip to the user with the RX 9070 XT; it is not published.
`dist\tierlm-0.9.17-amd-test1-windows-rx9070.zip`, 284,748,312 bytes, SHA-256 `09eb0ce138da09fb6509036600fdb22b042ab6ccddec93672d76a07662e25b94`, code of `2778c75`, gfx1201 alone (RX 9070 XT, 9070, 9070 GRE), ROCm 10.0.0.

## What is new for AMD against `0.9.15-amd-review`
- Everything since then that is not NVIDIA's own: page-locking by parts, experts sent through staging buffers, the RX 5000/6000 fix, the memory totals in the copied line.
- **Start choice 1 turns on, by switches:** long prompts' products on the card's matrix units (`TIERLM_Q4X_PREFILL_TC=1`, new for AMD; only when the unit check at load is right),
  and 0.9.17's reply steps that need no NVIDIA hardware: `GDN_ONE`, `TAPS_ONE`, `COMMIT_ASYNC`, `GROUP`, `PLAN_FAST`, `PICKS`. `PLAN_FAST` does nothing with experts in RAM.
- Choice 2: without them, as his last test. Choice 3: no matrix units at all.
- Still NVIDIA only: `HC_READ`, `EXP2`, `DENSE2`, `ATTN_ONE`, the streamed prompt kernels (`gemm_q8`, `gemm_u8`, `attn_r`, `attn_u`), the RTX 50 prompt paths, the late n-gram rows.
  They use NVIDIA's tile product or instructions and need an AMD version written. `ROUTER2` could be asked for on AMD and was left off: not tried here.

## AMD's choices on the RTX 5080 (`TIERLM_Q4X_TEST_AMD=1`; Qwen4 UD-Q4_K_M, 128K, f16, 8 threads, one start each; `raw/amd-emu.sh`)
Greedy, 400 tokens, experts held still: **the same text in all three runs.**
| | Code | Essay |
|---|---|---|
| As before (choice 2) | 90.7 tok/s, 49.0 ms a check | 63.5, 31.2 |
| With the reply steps | 97.8, 45.5 | 65.7, 30.1 |
| With the matrix units in prompts too (choice 1) | 98.1, 45.3 | 66.0, 30.0 |

Experts moving, DFlash 3, sampled:
| | Prompts of 381 / 1,349 / 2,893 / 11,255 tokens, tok/s | Codes found | Code | Essay |
|---|---|---|---|---|
| Choice 2 | 764 / 1,458 / 1,882 / 1,991 | 4 of 4 | 161.1 | 120.1 |
| Choice 1 | 789 / 1,595 / 2,123 / 2,255 | 4 of 4 | 171.1 | 114.8 |

One sampled reply each: the code and essay speeds there say nothing about the steps. The first 300 characters of the code and the last 200 of the essay were read: they read as text.

**What this does not show:** AMD's compiler, driver, matrix units and memory order; any speed on an AMD card. The user's short prompts at 138 and 177 tok/s are not explained:
the same choices read 381 tokens at 764 here. So choice 1 may not cure it; his log is what will tell.

## The zip, checked here (no AMD card)
Unpacked into a new folder; the program starts, the page opens and has the new memory line; the three start choices set the switches above (from a copy of the start file
that prints them; the start file itself was not double-clicked). No private name, settings, chats or models in it.
