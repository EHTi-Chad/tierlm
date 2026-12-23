# RTX 5090, Dec 22, 11:52 PM to Dec 23: "illegal memory access" in "Find the fastest settings" with NemoChonk, found and fixed

NemoChonk UD-Q8_K_XL (58 GB), 256K, f16, automatic prompt batch, MTP drafter loaded, experts in VRAM and RAM. In Chad's preview (`71e3a34f`) the server
stopped after the second 1,793-token prompt of "busiest experts in VRAM".

**Cause.** ggml records a graph on the card and runs the recording again. After a long prompt, "VRAM lent to experts" unmaps ggml's scratch memory. A
recording made before that still pointed there. NemoChonk's MTP block runs on ggml, so new-engine replies hit it. **Fix:** the recordings go with the
memory (`ggml_backend_cuda_trim_pools`, `third_party/ggml`). `TIERLM_TRIM_KEEP_GRAPHS=1`: as before. It goes away when MTP is on the new engine.

| Run (test server, copies of the preview's learned experts) | Result |
|---|---|
| Chad's build: long prompts, several shortcuts (4 loads, batch 1,024) | no crash |
| Chad's build: "Find the fastest settings", batch 1,024, the test server's own experts | no crash |
| Old behaviour with a temporary check: long prompts, automatic batch | no crash, no bad replay |
| **Old behaviour with the check: "Find the fastest settings" from his exact state** | **crash at the same place**; just before it: "needs 520 KB of scratch, only 0 KB is mapped" |
| **The fix with the check, the same state** | **ran to the end**, no bad replay |
| The fix, final build without the check, the same state | past the crash point, stopped there (experts in RAM 56.7 53.9 56.0 54.1, busiest in VRAM 64.1 62.2) |

The state matters: the first time a PC loads it this way, tierlm finds it needs 14 GB free, and loads again.

## What "Find the fastest settings" measured with the fix (tok/s, one run, not a chat page speed)
Experts in RAM: no guessing 56.7, 2 guesses 56.2, 3 55.6. Busiest in VRAM: 63.5, 65.1, 64.9. Following the conversation: 70.6, 75.7, 71.8; with 2 guesses and
8, 12, 24 threads 74.5, 74.7, 75.1. The winner in real use, 2,000 tokens into a chat: code 96.2, text 80.0, both 87.4. In the crash run and Chad's own: 55 to 57 with experts in RAM.
Batch 1,024, stopped early: experts in RAM 57.4, 59.5, 58.4; busiest in VRAM 85.3, 87.1 (more learned experts and 6 GB kept free instead of 14: not like for like).

The thinking fix (`92278166`): saved on, Low before this run, and still on, Low after it. Compiles for every card (`check-cards.bat nvidia`, `amd`).
The three crashes of Dec 22, 3:08 to 3:14 PM (Qwen4 IQ files, DFlash, experts in RAM, on the old engine) had the same message. Probably this; not run again.
