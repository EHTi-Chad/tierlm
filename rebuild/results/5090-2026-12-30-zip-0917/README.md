# RTX 5090, Dec 30: a quick test of the 0.9.17 zip's own program

Claude's run, about 4 minutes. The zip built from `4e67a338` (SHA-256 `12847b80...`), unpacked to a new folder, no switch set. Driver 621.47, Ryzen 9 9950X3D. Qwen4-35B-A3B NVFP4. **Not the full list of `PROCESS.md`.**

| Check | Result |
|---|---|
| Chat page, 256K, f16, all in VRAM, three code prompts, one start | castle 501.1 tok/s (3.5 words, 6.98 ms a check), C++ class 603.3 (4.7, 7.79), inventory API 672.7 (5.4, 8.03): average 592.4, 7.60 ms |
| Expert map | full, 14,111,360 picks |
| Held to 8,000 MB, 128K, f16 | 500 words of code at 152.1 tok/s; two prompts of 12,061 tokens with a hidden code at 5,271 and 5,874 tok/s, both codes right |
| Two pictures of four colours | all eight right |

The castle was slow because few guesses were kept (62%), not because a check was. **A check took about 3% longer than in this PC's own build** on the same three prompts (7.38 ms, `5090-2026-12-30-default-on`; one start each, so it may be the spread between runs, or the zip's code for any processor).
Not run from the zip: the same test with the 0.9.16 zip beside it, other families, the SSD, long chats, "Find the fastest settings", older cards' code.
