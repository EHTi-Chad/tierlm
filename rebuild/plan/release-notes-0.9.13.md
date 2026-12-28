## tierlm 0.9.13: our own engine. No ggml. Much faster.

**For everyone with an NVIDIA GeForce RTX 20, 30, 40 or 50 card.**

**tierlm now runs on its own engine, from opening the file to the last word of the reply.** Up to 0.9.12 the low-level math came from ggml, the library llama.cpp is built on. It's gone: the GPU kernels, the processor code, the file reader and the memory planner are all tierlm's own.

- **Faster:** Qwen4-35B-A3B writes code at up to **472 tok/s** on an RTX 5090. On an RTX 5080 it's **37% faster** than 0.9.12 with the same file and settings.
- **Smaller:** a **278 MB** download, down from about 765 MB. That's **64% smaller**.
- **Simple:** unzip, double-click `start-tierlm.bat`. Nothing to install but your normal NVIDIA driver.

**Download `tierlm-0.9.13-windows.zip` below.** Extract it into a new folder, not over 0.9.12.

> **AMD, Intel, GTX and older NVIDIA cards, several cards at once, or no graphics card:** please stay on [0.9.12](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.12). This version doesn't run there yet.

### Speed

**Writing, Qwen4-35B-A3B**

| PC | File | 0.9.12 | 0.9.13 | |
|---|---|---|---|---|
| RTX 5080 16 GB | UD-Q4_K_M | 129.6 tok/s | **177.8 tok/s** | **+37%**, same file, settings and prompt: 128K, 8-bit context memory, 3 guesses |
| RTX 5090 32 GB | NVIDIA's NVFP4 | 241.5 | **472.0** | **nearly 2x**; 256K, 8-bit context memory, other prompts and guess settings |
| RTX 5080 16 GB | NVIDIA's NVFP4 | 71.4 | **225.3** | **about 3x**; 128K, 8-bit context memory, MTP guesses before, DFlash 2 now |
| RTX 3070 laptop 8 GB | UD-IQ3_XXS | | **52.8** | 128K, 4-bit context memory |

One chat reply each, by Chad, with builds of 0.9.13 from Dec 23 to 27. Guessing ahead is on, and code is where it helps most: plain prose is slower (an essay on the RTX 5080: 127.3).

**Reading prompts**

- **RTX 5080, Qwen4 UD-Q4_K_M, a 9,300-token prompt: about 3,400 tok/s**, against about 2,130 with ggml's math at its best setting (128K, 16-bit context memory, experts in RAM).
- **Small cards:** the same card held to 8 GB reads a long prompt of Qwen4 UD-IQ3_XXS at **about 2,100 tok/s**. Before the last step it was 177.
- **Models on the SSD:** Qwen3-Coder-Next, 48.5 GB on a 16 GB card with 31 GB of RAM, 95 tok/s against 63 a build earlier.

**Other models, RTX 5090** (test runs, 800 tokens of code, 128K, 16-bit context memory)

| Model | tok/s |
|---|---|
| gpt-oss-20b | 277 |
| Qwen3.6-35B-A3B Q4_K_M | 279 |
| Gemma 4 26B UD-Q4_K_M | 219 |
| Qwen3.8-27B Q6_K, 3 guesses | 169 |
| Nemotron 3.5 Bolt 74B | 152 |
| SenseNova-Loop-9B Q8_0, 3 guesses | 144 to 162 |
| Inkling 2 Mini UD-Q8_K_XL | 111 |
| NemoChonk 95B UD-Q8_K_XL, half of it in RAM | 96 to 101 |

### Models bigger than your card

- **VRAM first, then RAM, then the SSD, in every model family.** If a model doesn't fit, tierlm runs it anyway.
- **The busiest experts move into VRAM while you chat**, now while the next words are being guessed, so the card waits less.
- **The memory used for reading prompts holds experts in between**, so 8 GB cards get fast prompts and keep their reply speed.
- Qwen4's look-up table stays on the SSD when RAM is short.

### Models it runs

Nineteen families, from GGUF files: Qwen4-35B-A3B, Qwen3.8 Flash-Next, NemoChonk, Qwen3.5 / 3.6 / 3.8, Qwen3-Next and Qwen3-Coder-Next, Qwen3 and Qwen3 MoE, Qwen2 / 2.5, Llama 2 / 3 and Mistral, OLMoE, Gemma 3 and 4, gpt-oss, DeepSeek V2 / V3 and GLM-4.7-Flash, DeepSeek V4 Flash, Nemotron 3.5, Inkling 2 and SenseNova-Loop. NVIDIA's NVFP4 files are for RTX 50 cards only.

### Also new

- **Find the fastest settings** takes minutes instead of up to 25 (72 seconds against 682 in one test, with the same choice).
- **About 500 MB of VRAM is left free** for your other programs.
- **Nemotron 3.5 Super** guesses ahead with its own draft block.
- `start-tierlm.bat` has its settings at the top, the port among them. `start-tierlm-console.bat` starts one model without a browser.
- CPU threads and "Fast cores first" work with the new engine. With a model bigger than VRAM and RAM together, you choose which SSD to use.
- The page counts look-up tables apart from experts, and clears the speed box when you load another model.

### Slower than before, for now

- **gpt-oss, Gemma 4 and pictures** read their prompts 16 tokens at a time. gpt-oss-120b on an RTX 5090 reads about 220 to 260 tok/s, far below the old versions.
- **Qwen3.8 Flash-Next** writes more slowly than in earlier versions: Q4_K_M 48.6 tok/s against 80.3 on an RTX 5090, with other settings.
- **Qwen3.8-9B** reads longer prompts at 70 to 80% of the old speed.
- **Several replies at once** work with Qwen4, Qwen3.5 to 3.8 and NemoChonk; the others write one at a time.
- Not in this version: Flint, AMD, Intel, several cards, processor only.

If one of these is your main use, 0.9.12 stays available.

### Tried, and not tried

- Run on an RTX 5090, an RTX 5080 and an RTX 3070 laptop. **The code for RTX 20 and 40 cards is built in, but this version hasn't been run on those cards.** If you have one, please tell us how it goes.
- **This exact zip, on an RTX 5080:** 11 models, 42 of 44 test prompts right (300 to 11,650 tokens, each with a hidden code to find), plus pictures. GLM-4.7-Flash missed the code in its shortest prompt, and OLMoE refused one longer than its 4,096-token limit. With the card held to about 8 GB, Qwen4 UD-Q4_K_M found all four codes. A model running from the SSD was not repeated with this zip; it was with an earlier test build.
- Windows Defender blocked one test build (`Trojan:Script/Wacatac.B!ml`, a guess by its machine learning). Two scans on another PC found nothing. If it blocks this one, please [tell us](https://github.com/EHTi-Chad/tierlm/issues).
- Something wrong or slow? Start it with `start-tierlm-with-log.bat` and add the newest file in `logs` to your report, with your card and processor. The log names your PC's parts, folders and the model, not what you write in chats.

SHA-256:
```
92d24a042ffb58cf52835b987e343cd1592813a12b2c1c1b01d4d8962eaa0ada  tierlm-0.9.13-windows.zip
```
