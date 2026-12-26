# DeepSeek V4 on our engine, first version (Dec 26, 2026, RTX 5080 PC)

Claude's measurements, not confirmed by Chad. RTX 5080, Ryzen 7 9800X3D, 31 GB RAM. **Only made-up files so far: random numbers in V4 Flash's shape. No real V4 file has been loaded.**
They say whether the arithmetic is right. They say nothing about whether text is good, and little about a real file's speed.

New: `engine/families/deepseek4/` (`d4_kernels.cuh`, `d4_recipe.inc`), `engine_d4_model` in `src/model_engine.cpp`. `TIERLM_D4=0`: off, the load is refused (checked).
Prompts are read 16 tokens at a time; the reader that takes 2,048 at once isn't written for V4.

The files: `rebuild/referee/make_deepseek4.cpp`, 6 layers (compression 0, 4, 128, 4, 128, 0; the first one's experts from the token table), 4 streams of 4,096, 64 heads on one 512-wide row, window 128, Q8_0.

| File | Experts a layer (6 used) | Entries the indexer keeps | Limit on SwiGLU's inputs | Size |
|---|---|---|---|---|
| A | 64 | 512 | 10 | 3.8 GB |
| B | 16 | 8 | 0.5 | 1.9 GB |
| C (as V4 Flash) | 256 | 512 | 10 | 6.4 GB |

## Distance from the exact answer (`plain_ref` with `v4_ref.inc`, mean KL)

Word by word 300 tokens; prompts: 15 lengths from 17 to 300. "Rounding alone": the exact answer against itself with inputs rounded to 8 bits, which every engine does.

| | A | B | C |
|---|---|---|---|
| **Rounding alone**, 300 tokens | 0.0112 | 0.0076 (B before its router bias was made larger) | 0.0088 |
| All on the card, word by word / prompts | 0.0124 / 0.0184 | 0.0069 / 0.0032 | 0.0102 / 0.0182 |
| Experts in RAM, fixed (two splits) | 0.0122 / 0.0178, 0.0119 / 0.0211 | | |
| Experts following the text, from RAM | | | 0.0098 / 0.0150 |
| Two layers on the SSD | 0.0122 / 0.0184 | | |
| Experts read from the file, following, no pool | | | 0.0097 / 0.0154 |
| 2.1 GB RAM pool (625 of the 948 experts outside VRAM), the rest from the SSD, following | | | 0.0100 / 0.0161 |
| 1,100 tokens, word by word (rounding alone, in the same 100-token stretches, drifts alike) | 0.0294 | 0.0153 | |
| 32-bit entries | | 0.0070 / 0.0075 (3 lengths) | |

- An 8-bit context memory setting gives the 16-bit result exactly: V4's entries are kept at 16 bits or more.
- **Does the test notice a mistake?** The exact answer was broken one part at a time, against the engine's 0.0064 on B: no entries of 128: 0.020; no token table: 0.027; the indexer taking the first entries: 0.17; no sink: 0.21;
  no window before in an entry: 0.32; no entries of 4: 0.34; no limit on SwiGLU: 0.85; the output not turned back: 0.87. No router bias: 0.0069, too little, so B's biases were made ten times larger: then 0.0101 against 0.0066.
- **Guesses thrown away leave nothing behind:** 5 cases (8 to 15 guessed, 0 to 7 kept, over the ends of entries), all 50,304 numbers equal to never having read them. This test found a real bug first: the hidden states of
  4 streams written where there was room for 1 (`Hparams::hidden_width`), which stopped the program.

## Speed

File C, all on the card, 128K, f16, sampling on, no guessing, 800-token replies: 424.5 and 424.8 tok/s; prompts 3,229 (949 tokens) and 3,075 (12,048). That is 6 layers with small experts; V4 Flash has 43 and doesn't fit on this card.
A step's time (2.4 ms): attention out 27%, attention in 20%, head 11%, experts 9%, router 8%, the two mixers 14%, attention itself 6%. "Attention out" reads 71 MB of weights a layer in 105 us, about three quarters of the card's memory speed (worked out).

## The other families

- V4's code in the router every model uses cost **3 to 4%**: OLMoE Q4_K_M 467.1 against 482.2 tok/s, with NVFP4 experts 529.9 against 550.4 (middle of 9 replies of 800 tokens, old and new in turns). V4 has its own build of that kernel since:
  481.7 against 482.3, 550.0 against 550.6 (quick builds). In Qwen4's runs, whose experts move, it hid in the variation.
- OLMoE Q4_K_M (300 tokens, last code) and, before the router was split, Llama 3.2 1B (300) and GLM-4.7-Flash (80): the same output as this morning, to the last digit.
- Qwen4 before V4's code, on this morning's build (128K, f16, no guessing, experts following), five short chats read right: UD-Q4_K_M code 99.0, essay 99.7 tok/s; NVFP4 104.0, 109.2.
