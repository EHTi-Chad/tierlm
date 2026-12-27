<!-- DRAFT for Chad, Dec 27, 2026. Not published. Speeds: "Chad" = confirmed by him; "measured" = Claude's runs, one start each unless said. -->
## tierlm 0.9.13: our own engine, start to finish

**For NVIDIA GeForce RTX 20, 30, 40 and 50 cards, one card.** AMD, Intel, older NVIDIA cards, several cards and PCs without a graphics card: stay on 0.9.12.

Extract into a new folder and double-click `start-tierlm.bat`. You need nothing else but your normal NVIDIA driver. The download is 274 MB (0.9.12: about 765 MB).

### What changed
- **No ggml any more.** Reading the file, placing the model, prompts, replies and pictures are all tierlm's own code.
- **Bigger than your card still runs:** VRAM first, then RAM, then the SSD, in every model family.
- **Nineteen model families** run on it, the ones 0.9.12 ran but for Flint and Mixtral (Mixtral should run, but nobody has tried it).
- **Nemotron 3.5 Super guesses ahead with its own draft block**: code 48.9 tok/s against 43.2 without it (RTX 5090, 128K, f16, measured).
- **Long prompts are read up to 2,048 tokens at once** in most families, now also IQ1 to IQ3 files on small cards.
- **The prompt reader's memory holds experts between prompts**, so an 8 GB card gets fast prompts without slower replies.
- **NVFP4 files** have their own fast path on RTX 50 cards.
- **Find the fastest settings** takes minutes, not up to 25 (72 s against 682 s in one test, the same choice).
- **About 500 MB of VRAM is left for your other programs.**
- `start-tierlm.bat` has its settings at the top, the port among them.

### Writing speed, 0.9.12 or earlier against 0.9.13
| PC, model | Before | Now | Same settings? |
|---|---|---|---|
| RTX 5080, Qwen4 UD-Q4_K_M, a C++ class | 129.6 tok/s | **177.8** | yes: 128K, q8_0, 3 guesses (Chad; a preview of 0.9.13) |
| RTX 5090, Qwen4 NVFP4 | 241.5 | **472.0** | nearly: 256K, q8_0, DFlash 3 to 7 now, lookup 6; other prompts (Chad) |
| RTX 5090, Qwen3.8-27B Q6_K | 101.4 | **169** | no: 64K and 4 guesses before, 128K and 3 now (measured) |
| RTX 5090, Gemma 4 26B UD-Q4_K_M | 177.8 | **219** | no: 64K before, 128K now (measured) |
| RTX 5090, SenseNova-Loop BF16 | 77 to 83 | **152** | no: 64K before, 128K now (measured) |
| RTX 5090, SenseNova-Loop Q8_0 | 119 to 131 | **144 to 162** | no: 64K before, 128K now (measured) |
| RTX 5090, gpt-oss-20b | 270 | 277 | about the same (measured) |

### Reading prompts
- RTX 5080 held to 8 GB, Qwen4 UD-IQ3_XXS, 128K, f16, 11,319 tokens: 177 tok/s before this change, **about 2,100** now (measured, two starts).
- RTX 5080, Qwen4 UD-Q4_K_M, 128K, f16, about 9,300 tokens: **3,400** tok/s against 2,130 with the old math at its best setting (measured).

### Slower than 0.9.12, for now
- **gpt-oss, Gemma 4 and pictures** read prompts 16 tokens at a time. gpt-oss-120b on an RTX 5090: about 220 to 260 tok/s where 0.9.1 gave 2,149 (32K tokens at 64K).
- **Qwen3.8 Flash-Next** writes more slowly: Q4_K_M 48.6 tok/s against 80.3 (Chad, both; other settings), UD-IQ3_XXS 81 against 94.8.
- **Qwen3.8-9B** reads prompts from 350 tokens on at 70 to 80% of the old speed.
- **Several replies at once:** only Qwen4, Qwen3.5 to 3.8 and NemoChonk can; the others write one reply at a time and load with one connection. 0.9.3 gave 1,015 tok/s with 16 gpt-oss-20b replies at once.
- Not in this version: Flint, AMD, Intel, several cards, processor only. 0.9.12 stays up.
