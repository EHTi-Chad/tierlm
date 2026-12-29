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
