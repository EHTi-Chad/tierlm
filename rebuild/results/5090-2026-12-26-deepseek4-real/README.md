# The real DeepSeek V4 Flash on our engine (Dec 26, 2026, RTX 5090 PC)

Claude's measurements, not confirmed by Chad. RTX 5090, Ryzen 9 9950X3D, 64 GB RAM. File: Unsloth's UD-IQ3_XXS in 4 parts, 103 GB, on `G:`. Bigger than VRAM and RAM together.
128K, f16, no guessing, experts following the reply. This PC's own build of `0401d47c` plus the fix below.

**The fix:** V4's own check (`d4_shapes`) refused IQ1 to IQ3 experts, which the shared expert kernels read for Qwen4. The file has IQ2_S and IQ3_XXS experts, IQ3_S and MXFP4 in layer 26, MXFP4 in layer 42.
It uses the shared check (`ex_type_ok`) now. The made-up files were all Q8_0, so they couldn't show it.

**Where it sits:** attention of all 43 layers and about 2,670 of 11,008 experts in VRAM; a RAM pool of 44 GB, about 3,770 experts; the rest from the SSD. Load 184 to 191 s when it loads twice (the first time), 93 s after.

## Right?

- Five short chats: 17 x 23, capitals, continents, a Fibonacci function, an essay on whales: right, read by Claude.
- **Against the exact answer** (`plain_ref`, which reads split files and IQ1 to IQ3 now; it takes only the reading of those formats from `engine/quant.h`), 293 tokens of a new English text (`text.txt`): word by word mean KL **0.0082**, worst 0.097,
  same first word 95.2%; whole prompts, 12 lengths from 17 to 290: **0.0121**, worst 0.095, 11 of 12. Rounding alone gave about 0.009 on the made-up files (`5080-2026-12-26-deepseek4`); not measured on this one.
- A code hidden in a list of random words: found at 189, 339 (twice), 539, 939 and 2,039 tokens with room for 200 tokens. In the first run the 339-token answer was cut at the script's 40 tokens: the model talks before it answers there.

## Speed (one start; sampling on: temperature 1, top-k 20, top-p .95, min-p .05)

| 800-token reply | tok/s | Expert work in VRAM | Experts a word from RAM / the SSD |
|---|---|---|---|
| C++ class, first | 12.4 | 51% | 109 / 9.4 |
| C++ class, second | 16.4 | 71% | 63 / 6.9 |
| Essay on lighthouses | 13.5 | 49% | 113 / 8.5 |

Prompts, read 16 tokens at a time: 339 tokens 28.0 tok/s and 939 tokens 72.0 after the replies above; in a second start, in this order: 339 36.2, 939 110.6, 189 84.4, 339 112.4, 539 129.6, 2,039 140.8.
These lists use few different words, so few experts: a real text is likely slower. Not timed.

Not run: guessing, the chat page, a KV type but f16, prompts past 2,039 tokens, long chats, other V4 files, the 5080 PC (31 GB of RAM).
