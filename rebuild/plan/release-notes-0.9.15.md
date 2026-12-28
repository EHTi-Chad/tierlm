## tierlm 0.9.15: our own engine, faster again. No ggml.

**For everyone with an NVIDIA GeForce RTX 20, 30, 40 or 50 card.** Free and open source. Unzip it, double-click `start-tierlm.bat`, pick a model and chat.

- **All our own engine.** Every step, from opening the file to the last word, is tierlm's own code. No ggml, no llama.cpp.
- **Qwen4-35B-A3B writes code at up to 563 tok/s** on one RTX 5090, and 225 on an RTX 5080 (table below).
- **Long prompts are read up to 3 times as fast.** Paste a whole project, or point a coding agent at tierlm, and the answer starts much sooner.
- **Replies are 5 to 12% faster** in many models, such as Qwen3.6, gpt-oss-20b and Qwen2.5-Coder (measured without guessing ahead).
- **8 GB cards:** Qwen4-35B-A3B UD-IQ3_XXS writes code **68% faster**.
- **Fixed:** a model that loaded but never answered, one that often failed to load, and replies cut off by a slow drive.

**Download `tierlm-0.9.15-windows.zip` below** (285 MB). Nothing else to install but your normal NVIDIA driver.

> **AMD, Intel, GTX and older NVIDIA cards, several cards at once, or no graphics card:** please stay on [0.9.12](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.12). This version doesn't run there yet.

### Qwen4-35B-A3B writing code

| Card | File | Context | Tokens a second |
|---|---|---|---|
| RTX 5090 32 GB | NVIDIA NVFP4 | 256K, 16-bit | **563.5**, 534.8, 510.5, 462.1 |
| RTX 5080 16 GB | NVIDIA NVFP4 | 128K, 8-bit | **225.3** |
| RTX 5080 16 GB | UD-Q4_K_M | 128K, 8-bit | **177.8** (0.9.12, with ggml: 129.6) |
| RTX 3070 Laptop 8 GB | UD-IQ3_XXS | 128K, 4-bit | **52.8** |

Whole C++ replies in the chat page, by Chad, Dec 23 to 27, with 0.9.13 and its previews; 0.9.15 writes them at the same speed where the whole model is on the card. Guessing ahead is on. An essay: about 220 on the RTX 5090.

### Reading prompts

Tokens a second, 16-bit context memory.

| Card | Model | Prompt | Before | 0.9.15 | |
|---|---|---|---|---|---|
| RTX 5090 | Qwen4-35B-A3B NVFP4, 256K | 65,300 tokens | 5,700 to 5,900 | **13,600 to 14,600** | **2.4x** |
| RTX 5090 | Qwen3.8-27B Q6_K | 9,900 | 999 | **3,062** | **3.1x** |
| RTX 5090 | Qwen2.5-Coder-14B Q6_K | 9,900 | 1,805 | **5,307** | **2.9x** |
| RTX 5090 | Gemma 3 12B Q4_K_M | 9,900 | 3,306 | **8,138** | **2.5x** |
| RTX 5090 | Qwen3.6-35B-A3B Q4_K_M | 9,900 | 8,963 | **11,891** | +33% |
| RTX 5080 | Gemma 3 27B Q4_K_M | about 6,000 | 899 | **2,062** | **2.3x** |
| RTX 5080 | Qwen4-35B-A3B NVFP4 | 11,300 | 2,505 | **4,200** | +68% |
| RTX 5080 | Qwen4-35B-A3B UD-Q4_K_M | 11,300 | 2,396 | **3,871** | +62% |
| RTX 5080 | Qwen3.6-35B-A3B Q6_K | about 6,000 | 1,558 | **1,950** | +25% |
| RTX 5080 | GLM-4.7-Flash Q4_K_M | 11,300 | 2,222 | **2,452** | +10% |

128K context, but for the first row. "Before" is 0.9.14 in the first row and on the RTX 5080. In the other RTX 5090 rows it is this version with its new steps switched off.

### Writing replies

| Card | Model | Before | 0.9.15 | |
|---|---|---|---|---|
| RTX 5090 | Qwen3.6-35B-A3B Q4_K_M | 279 tok/s | **310** | +11% |
| RTX 5090 | gpt-oss-20b | 277 | **303** | +9% |
| RTX 5090 | Qwen2.5-Coder-14B Q6_K | 102 | **113** | +11% |
| RTX 5090 | Qwen3.8-27B Q6_K | 60.2 | **65.1** | +8% |
| RTX 5080 | OLMoE Q4_K_M, 4K context | 498 | **531** | +7% |
| RTX 5080 | Llama 3.2 3B Q8_0 | 191 | **203** | +6% |
| 8 GB of an RTX 5090 | Qwen4-35B-A3B UD-IQ3_XXS, code, 4 guesses | 126 | **211** | **+68%** |
| 8 GB of an RTX 5090 | the same, an essay | 98 | **136** | +39% |

128K and 16-bit context memory unless said; no guessing ahead but in the last two rows. Those two are an RTX 5090 held to 8 GB, not a real 8 GB card, which will be slower.

### Fixed

- **Qwen3.8 Flash-Next UD-IQ3_XXS** loaded and then never answered, in 0.9.14. It works, and reads long prompts at 2,200 to 2,800 tok/s on an RTX 5090.
- **Nemotron 3.5 Super** (70 GB) failed to load in 7 of 18 tries on a PC with 64 GB of RAM, when Windows couldn't promise the memory. tierlm now asks Windows for room first, and puts less in RAM if it can't have it.
- **A drive that stalls no longer ends the reply.** When Qwen4's look-up table is on the SSD, tierlm waits about 8 seconds, not 1.
- **The chat page draws less often while a reply comes in**, which leaves more of the graphics card for the model.

### What's behind it

- **Weights are unpacked once for a whole piece of the prompt**, not again for every 64 tokens. The results are the same to the last bit.
- **Qwen4 reads up to 4,096 tokens at once**, twice as many as before, and its sparse attention and DeltaNet steps now work on the whole piece, on the card's tensor cores.
- **On RTX 50 cards, NVFP4 experts read prompts with 4-bit math**, using two 4-bit numbers for each input to keep the answers right.
- **The step before every layer of a reply** is spread over four times as many threads.
- **On small cards, every layer gets a share of the experts in VRAM.**

### If you come from 0.9.12: tierlm's own engine

Since 0.9.13, everything from opening the file to the last word of a reply is tierlm's own code. ggml, the library llama.cpp is built on, is gone.

- **Nineteen model families** from GGUF files: Qwen4-35B-A3B, Qwen3.8 Flash-Next, NemoChonk, Qwen3.5 / 3.6 / 3.8, Qwen3-Next and Qwen3-Coder-Next, Qwen3 and Qwen3 MoE, Qwen2 / 2.5, Llama 2 / 3 and Mistral, OLMoE, Gemma 3 and 4, gpt-oss, DeepSeek V2 / V3 and GLM-4.7-Flash, DeepSeek V4 Flash, Nemotron 3.5, Inkling 2 and SenseNova-Loop. NVIDIA's NVFP4 files are for RTX 50 cards only.
- **Models bigger than your card run anyway:** VRAM first, then RAM, then the SSD, in every family. The busiest experts move into VRAM while you chat.
- **Find the fastest settings** takes minutes instead of up to 25.
- **A 285 MB download**, down from 765.

The full story: [the 0.9.13 notes](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.13).

### Not faster, or not there yet

- Qwen4's replies on a card that holds the whole model: the same speed as 0.9.14.
- Models read from the SSD: the same speed. Inkling 2 and SenseNova-Loop: about the same.
- gpt-oss, Gemma 4 and pictures still read prompts 16 tokens at a time, slower than 0.9.12 did.
- Several replies at once work with Qwen4, Qwen3.5 to 3.8 and NemoChonk; the others write one at a time.
- Not in this version: Flint, AMD, Intel, several cards, processor only.

### Updating

Extract the zip into a new folder. To keep your models, settings and chats, copy `models`, `chats`, `tierlm-usage` and `tierlm-settings.json` from the old one. **If you still have 0.9.13, please update:** it could write broken text when RAM was short (fixed in 0.9.14).

### How it was tested

- **This version's programs, on an RTX 5080:** 13 model files from VRAM, RAM and the SSD, prompts of about 300 to 11,600 tokens with a hidden code to find. All codes were found but two of GLM-4.7-Flash's four, and OLMoE refused one prompt longer than its 4,096-token limit. Pictures were right, and "Find the fastest settings" took about two minutes. With the card held to 8 GB, Qwen4 UD-Q4_K_M found all four codes and wrote code at 122 tok/s.
- **GLM-4.7-Flash can miss a detail hidden in a text.** 0.9.14 did too, with one of these prompts.
- Speeds are our own test runs, with nothing drawn on screen; a chat page reads a little lower. Your card, RAM and drive will change them.
- **The code for RTX 20, 30 and 40 cards is built in, but this version hasn't been run on those cards yet.** 0.9.14 ran on an RTX 3070 laptop. If you have one, please [tell us how it goes](https://github.com/EHTi-Chad/tierlm/issues).
- Windows Defender blocked one of our earlier test builds (`Trojan:Script/Wacatac.B!ml`, a guess by its machine learning); two scans on another PC found nothing. If it blocks this one, please tell us.
- Something wrong or slow? Start it with `start-tierlm-with-log.bat` and add the newest file in `logs` to your report, with your card and processor. The log names your PC's parts, folders and the model, not what you write in chats.

SHA-256:
```
43d8b22fc2920830b39b30b26cbc25bef830e914807f792572e5a3636f20c1c8  tierlm-0.9.15-windows.zip
```
