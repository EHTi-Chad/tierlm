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

Two more replies, later the same evening, same settings:

| | Prompt | Reply |
|---|---|---|
| 3 | 48 tokens (not timed) | 3,131 tokens at **621.3 tok/s**, 5.2 tokens a check; fastest 32 in a row 1,142.9 |
| 4 | 64,849 new tokens at **18,572 tok/s** | 8,892 tokens at **753.9 tok/s**, 7.6 tokens a check; fastest 1,230.8 |

Worked out from the lines, a check took about 8.5, 8.7, 8.4 and 10.1 ms: replies 3 and 4 were faster because more guesses were kept, not
because a check was. Reply 4 was "print numbers 1 through 2000, each on its own line" after the long prompt: nearly every guess is right,
so it shows about the most this version can do and doesn't count toward the 560 floor. The other three average about 540, on different jobs: not met yet. Prompts: still under 20,000.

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

Two lines of the panel were wrong in 0.9.16 (seen in his screenshot). Fixed after it, on `rebuild`; not in a release yet:
- "40 x 512 = 20,480" experts beside "5,580 of 14,336". 14,336 is right: 28 of the 40 layers have experts. No expert was
  missing from the split. Now "40 layers, 28 with experts x 512 = 14,336".
- "Long prompts: none read yet" after a 64,564-token prompt: nothing had set that counter since ggml was removed. The prompt
  reader's own count of bytes copied from RAM now reaches the page; the load's warm-up is left out. If none: "nothing sent yet".

Checked on the 5080 (quick build, 128K unless said, f16, no guessing, prompts of 2,350 to 2,600 tokens with a hidden code, all found):
NemoChonk UD-Q8_K_XL (VRAM, RAM, SSD: prompts read 16 at a time, so nothing sent); Qwen4 NVFP4 held to 7,600 MB (58.3 GB
sent over two prompts); Qwen3.5-9B Q8_0 held to 9,000 MB at 32K, one and two connections (each step sent exactly the 1.604 GB
it keeps in RAM). Not run: the 5090, AMD, several prompts read in one pass.
