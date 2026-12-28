# The AMD test zip of 0.9.15, made on the 5080 PC (Dec 28, 2026, 2:36 PM)
ROCm 10.0.0 in `C:\rocm-sdk` (`rebuild/referee/pc5080/rocm-9070.bat`). `scripts\package-preview-amd.bat 0.9.15-amd-test1`: 56 of 56 steps, no error, under 3 minutes.
`dist\tierlm-0.9.15-amd-test1-windows-rx9070.zip`, 284,376,953 bytes, sha256 57f31c36c53012e320f6a37d6e5101fd0274e53a270c080dd7023a528129d1e3, gfx1201 alone, code of `9914e0b`. Not published.
- **Unpacked and its server started here (no AMD card):** the page answers, no missing DLL, "No graphics card was found" as it should (`zip-start.txt`). The program was started directly, with the zip's `rocm\bin` in the PATH, not through `START-AMD-TEST.bat`. No private name or path found in its programs and texts.
- **Nothing ran on an AMD card.**

## Qwen4 on the 5080 with what AMD leaves out switched off (the 0.9.15 NVIDIA zip, one start)
UD-Q4_K_M, `small-card.py ... prompts`, VRAM experts following. Off: `TIERLM_Q4X_` HC_READ, DENSE2, ROUTER2, EXP2, NORM_WIDE, LATE_PLE, PREFILL_TC, PREFILL_Q8, PREFILL_UNPACK, PREFILL_FP4, PREFILL_RT, GDN_TC; `TIERLM_KV_LAYERS_RAM`.
Prompts of 381 / 1,349 / 2,893 / 11,291 tokens at 746 / 1,511 / 2,184 / 2,504 tok/s, all four codes found; code 166.6, essay 119.6 tok/s; the start of both replies reads right.
**What this does not show:** AMD's compiler, its matrix units, its memory order, its driver. The whole-piece sparse attention was still on (the log says so); on AMD `cc_major` stays 0, so it is off there. Speeds on an AMD card: not known.
