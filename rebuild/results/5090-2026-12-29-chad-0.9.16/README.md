# RTX 5090 PC, Dec 29: Chad's own test of the 0.9.16 zip

His chat page, the published zip. RTX 5090 32 GB (driver 621.47), Ryzen 9 9950X3D, 61 GB RAM. Qwen4-35B-A3B NVFP4, all in VRAM,
262,144 tokens, 1 connection, KV f16, speculative 1 (adaptive up to 7), DFlash 2, prompt lookup 6, thinking off, temperature 1.
The page's own status lines, as he sent them:

| | Prompt | Reply |
|---|---|---|
| 1 | 64,850 new tokens at **18,262 tok/s** (read in 3.6 s; first word after 3.7 s) | 13,070 tokens at **480.3 tok/s**, 4.1 tokens a check, 72% of guesses kept |
| 2 | chat then at 81,788 tokens | 5,398 tokens at **525.9 tok/s**, 4.6 tokens a check |

Against the floors (prompts 20,000, replies 560 on average): neither met. Prompts before, Claude's runs of the full build of
`2045efc`: 13,600 to 14,600 at 65,300 tokens. Two replies, one prompt: not an average yet.

## NemoChonk, the same zip, the same evening

NemoChonk-Nano-95B-A7B-Preview UD-Q8_K_XL, experts in RAM, VRAM experts following the conversation (VRAM 25.4 GB, RAM 31.0 GB,
SSD not needed), 262,144 tokens, 1 connection, KV f16, 16 threads, prompt lookup 4. The page's own status line, and its panel:

| Prompt | Reply |
|---|---|
| 64,564 new tokens at **1,909 tok/s** (a 214 KB text file attached) | 38,294 tokens in 406.0 s: **94.3 tok/s**, 1.2 tokens a check; fastest 224.7 |

- The reply was a 961-line HTML page that opened and ran in the preview. Chat at 103K of 256K afterwards.
- Panel: 5,580 experts in VRAM, 78% of expert work in VRAM in the last reply, 85,318 experts moved into VRAM during it at
  18.7 GB/s; card 33.7 of 34.2 GB in use.
- Against Claude's Dec 23 runs on this card (`5090-2026-12-23-nemochonk-prefill`: 256K, q8_0, no guessing, 300-token replies
  at 94 to 100 tok/s, prompts of 2,000 tokens at 2,400 tok/s): the same reply speed, over a reply more than 100 times as long
  and after a 64,564-token prompt. Not a like-for-like pair. At 1.2 tokens a check the guessing adds little here.

Two lines of the panel that look wrong (seen in his screenshot, not yet fixed):
- "Long prompts: none read yet" after a 64,564-token prompt. Nothing in the new engine sets that counter (`stream_steps`), so
  the line can never change.
- "40 x 512 = 20,480" experts beside "5,580 of 14,336 experts" (14,336 = 28 x 512). One of the two counts is off; not looked into.
