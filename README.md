# tierlm

## Qwen4-35B-A3B writing code at up to 689 tokens a second, on one RTX 5090

**A brand-new engine, all our own code. No ggml. No llama.cpp.** Every step, from opening the model file to the last word of the reply, is
tierlm's own: the file reader, the memory planner, the CUDA kernels, the processor code, the tokenizers, the vision encoder, the server and the web page.

| Qwen4-35B-A3B writing C++ | File | Context | Tokens a second | Fastest moment |
|---|---|---|---|---|
| **RTX 5090** 32 GB, 0.9.17 | NVIDIA NVFP4 | 256K, 16-bit | **689.5** | **1,495.3** |
| the same PC, 0.9.16 | NVIDIA NVFP4 | 256K, 16-bit | **621.3** | 1,142.9 |
| the same PC, 0.9.13, four replies | NVIDIA NVFP4 | 256K, 16-bit | **563.5**, **534.8**, **510.5**, **462.1** | 1,025.6 |
| the same PC | UD-Q4_K_XL | 8-bit context memory | **429.9** | 829.0 |
| the same PC, a 62 GB file, half of it in RAM | UD-Q8_K_XL | 8-bit context memory | **278.5** | 541.5 |
| **RTX 5080** 16 GB, 32 GB RAM | NVIDIA NVFP4 | 128K, 8-bit | **225.3** | 537.8 |
| the same PC | UD-Q4_K_M | 128K, 8-bit | **177.8** (129.6 with ggml, in 0.9.12) | 428.4 |
| **RTX 3070 Laptop** 8 GB, 32 GB RAM | UD-IQ3_XXS | 128K, 4-bit | **52.8** | 87.6 |

Whole replies of 3,100 to 12,700 tokens in tierlm's own chat page, measured by Chad on his own PCs, Dec 23 to 30, 2026, with 0.9.13 and its previews unless the row says otherwise (0.9.17: the same code, in a build made for that PC). tierlm guesses
several words ahead (the DFlash 2 drafter) and the model checks them all at once; code is where that helps most. An essay runs at about 220 on the RTX 5090.

**Long prompts:** the RTX 5090 reads 65,000 tokens at **18,262 to 18,572 tokens a second** (Qwen4 NVFP4, 256K, 16-bit, 0.9.16).

**Bigger than your graphics card? It still runs.** tierlm fills VRAM first, then RAM, then the SSD, and moves the busiest parts onto the card while you chat.
**NemoChonk 95B**, a 58 GB model, writes code at **110.6 tok/s** on the RTX 5090 (128K, 8-bit).

**[Download the newest version](https://github.com/EHTi-Chad/tierlm/releases/latest)** for Windows and NVIDIA GeForce RTX 20 to 50: unzip, double-click, pick a model. Free and open source (MIT).

**Not a fork of llama.cpp or Strata.** tierlm is written from scratch in C++ and CUDA by **Claude** (Anthropic's AI), with **Chad Jameson (EHTi)** directing
the project, making the design calls, and testing and debugging it on real hardware.

**Nineteen model families, from GGUF files:** Qwen4-35B-A3B, Qwen3.8 Flash-Next, NemoChonk, Qwen3.5 / 3.6 / 3.8, Qwen3-Next, Qwen3 (with and without experts), Qwen2 / 2.5, Llama 2 / 3, Mistral, OLMoE,
Gemma 3 and 4, gpt-oss, DeepSeek V2 / V3 / V4 Flash, GLM-4.7-Flash, Nemotron 3.5, Inkling 2 and SenseNova-Loop. A web page lets you pick a model and chat; an OpenAI-compatible API
serves your other apps, also with no page or browser at all. AMD, Intel and PCs with no graphics card, and the Flint model: version 0.9.12 still runs them.

### New in 0.9.17: Qwen4 writes faster on RTX 50, and the expert map is back

- **Qwen4-35B-A3B NVFP4 replies on an RTX 5090, everything in VRAM: 12 to 18% faster than 0.9.16, with the same text** (256K, 16-bit: Python 676 tok/s against 601, C++ 583 against 494,
  an essay 291 against 246). In the chat page ten finished code replies averaged 684 tok/s, 579 with the new steps off. A model that spills to RAM gains little.
- **Long prompts about 15% faster when Qwen4 NVFP4 spills to RAM** (RTX 5080 held to 8 GB, 128K, 16-bit): the next layer's experts are sent ahead of time.
- **Fixed:** on a small card, 16-bit context memory could be refused after a load with 8-bit ("DeltaNet memories not on the card").
- **Fixed:** the expert map was empty when all of Qwen4 was on the card (RTX 50).

### New in 0.9.16: Qwen4 reads long prompts faster again, most of all when it spills to RAM

- **Qwen4-35B-A3B NVFP4 on an RTX 5080** (128K, 16-bit, 4,096-token pieces; against the same version with the new steps off): **9,953 tok/s against 7,996** with the whole 16 GB card,
  8,942 against 7,337 with the card held to 12 GB, and **6,732 against 3,122** with it held to 8 GB (not real 8 and 12 GB cards).
- **Experts kept in RAM reach the card faster on small cards:** when Windows refuses to lock all of that RAM in place at once, tierlm now locks it a layer at a time.
- **Qwen4's replies:** each check takes about 0.6 ms less on an RTX 5080, and sampled replies with an MTP block no longer lean slightly toward some words.
  The new prompt steps change neither the answers nor the reply speed. Not yet measured on an RTX 5090.

### New in 0.9.15: long prompts up to 3 times as fast, faster replies, much faster on 8 GB cards

- **Long prompts, tokens a second (16-bit context memory).** RTX 5090: Qwen4-35B-A3B NVFP4, 65,300 tokens at 256K: **13,600 to 14,600 against
  5,700 to 5,900**; at 128K with 9,900 tokens, Qwen3.8-27B Q6_K 3,062 against 999, Qwen2.5-Coder-14B Q6_K 5,307 against 1,805, Gemma 3 12B 8,138 against 3,306,
  Qwen3.6-35B-A3B 11,891 against 8,963. RTX 5080, 128K: Qwen4 UD-Q4_K_M 3,871 against 2,396 (11,300 tokens), Gemma 3 27B 2,062 against 899.
- **Replies 5 to 12% faster** in many models without guessing ahead: Qwen3.6-35B-A3B 310 tok/s against 279, gpt-oss-20b 303 against 277 (RTX 5090, 128K, 16-bit).
- **8 GB cards:** Qwen4-35B-A3B UD-IQ3_XXS writes code at 211 tok/s against 126 (128K, 16-bit, 4 guesses; an RTX 5090 held to 8 GB, not a real 8 GB card).
- **Fixed:** Qwen3.8 Flash-Next UD-IQ3_XXS loaded and never answered; Nemotron 3.5 Super often failed to load when Windows couldn't promise the memory;
  a drive that stalled for a second ended the reply.
- Not faster: Qwen4's replies on a card that holds the whole model, and models read from the SSD.

### Fixed in 0.9.14: wrong text when RAM was short

- With 0.9.13, a mixture-of-experts model too big for VRAM could write broken text (missing words and symbols in code) on a PC short of free RAM,
  with "Let the VRAM experts follow the conversation" on. Fixed. If you have 0.9.13 or preview 6, 7 or 9, please update.

### New in 0.9.13: tierlm's own engine, start to finish

- **Everything is tierlm's own code now.** ggml, the library versions up to 0.9.12 used for their math, is gone. Our own CUDA kernels
  read prompts and write replies, and a model bigger than the card still runs from VRAM, then RAM, then the SSD.
- **Much faster.** Qwen4-35B-A3B writing C++, one chat reply each: RTX 5080, UD-Q4_K_M, 128K, 8-bit context memory, 3 guesses: **177.8 tok/s against
  129.6** with 0.9.12. RTX 5090, NVIDIA's NVFP4 file, 256K, 8-bit: **472.0 against 241.5** (other prompts and guess settings).
- **A much smaller download:** about 275 MB, where 0.9.12 took 765.
- **Nineteen model families on it:** Qwen4-35B-A3B, Qwen3.8 Flash-Next, NemoChonk, Qwen3.5 / 3.6 / 3.8 (dense and mixture-of-experts),
  Qwen3-Next and Qwen3-Coder-Next, Qwen3 and Qwen3 MoE, Qwen2 / 2.5, Llama 2 / 3 and Mistral, OLMoE, Gemma 3 and 4, gpt-oss, DeepSeek V2 / V3
  (GLM-4.7-Flash, Kimi K2 and Moonlight share its layout), DeepSeek V4 Flash, Nemotron 3.5, Inkling 2 and SenseNova-Loop.
- **Find the fastest settings is much quicker:** usually 3 to 5 minutes, loading included. Its speeds are approximate, for choosing settings.
- **Long prompts are read up to 2,048 tokens at once** in most families, also with experts in RAM: Qwen4-35B-A3B UD-Q4_K_M at about
  3,200 tok/s on an RTX 5080 (16 GB, 128K context, 16-bit).
- **NVFP4 files** have their own fast path on RTX 50 cards.
- **Settings:** the CPU thread count and "Fast cores first" work with the new engine. Settings the engine now decides by itself (flash attention, one GPU pass, how
  to split) are off the page.
- **NVIDIA GeForce RTX 20 to 50 only, one card.** Not in this version: AMD and Intel cards, PCs with no graphics card, several cards for one model,
  Flint. Version 0.9.12 stays up for those.

### New in 0.9.12: the first ROCm build for AMD cards, a model tree, a phone layout, an accuracy check

- **tierlm's first ROCm build** (beta): a third download, `tierlm-0.9.12-windows-rocm.zip`, with AMD's ROCm engine
  beside Vulkan. It has AMD's code for the RX 6000 (RDNA2), RX 7000 (RDNA3), Ryzen AI Max "Strix Halo" (RDNA3.5)
  and RX 9000 (RDNA4) cards, and picks the right one for the card it finds; nothing else to install but the normal
  AMD driver. On ROCm an AMD card takes the same paths as an NVIDIA one on CUDA (pinned weights, streaming RAM
  experts for long prompts, the fused kernels, CUDA graphs as HIP graphs). AMD Radeon RX 9070 XT 16 GB, Ryzen 7
  7800X3D, 31 GB RAM, Windows (sent in by a user), Qwen4-35B-A3B, the benchmark with MTP guessing, experts split
  between the card, RAM and SSD:

  | | Writing | Reading a prompt |
  |---|---|---|
  | Vulkan, 0.9.11.1: Swift IQ3_XXS, 16-bit context memory, 256K | 32.9 tok/s | 255 tok/s |
  | **ROCm, 0.9.12: Swift IQ3_XXS, 16-bit context memory, 128K, VRAM experts following the conversation** | **55.9 tok/s** | **1,347 tok/s** |
  | ROCm, 0.9.12: Unsloth UD-IQ4_XS, the same settings | 54.9 tok/s | 1,075 tok/s |
  | ROCm, 0.9.12: Swift IQ3_XXS, 8-bit context memory, 128K | 49.8 tok/s | 596 tok/s |

  On ROCm, keep the context memory at 16 bits for now: an 8-bit one is slower there (AMD's flash attention on a
  compressed context memory; on NVIDIA it costs nothing), which 0.9.13 looks into. The ROCm download has the Vulkan
  engine too, and the Vulkan-only download still runs AMD cards (and Intel Arc).
- **NVIDIA's own 4-bit files of Qwen4 load**: `nvidia-Qwen4-35B.NVFP4.gguf` (46.0 GB), the GGUF of NVIDIA's
  Qwen4-35B-A3B-NVFP4. Its experts are in NVFP4 with a scale for each expert, and its n-gram table is in 8-bit
  floats (FP8 E4M3) with one scale for the whole table, a type tierlm's ggml didn't read before (ggml's own commit
  for it, [docs/GGML_CHANGES.md](https://github.com/EHTi-Chad/tierlm/blob/v0.9.12/docs/GGML_CHANGES.md)). Everything else in the file is 16-bit, so less of it fits
  on a card than of a Q4 file: it is the file for staying closest to the original model. RTX 5080 16 GB (CUDA 12.9),
  Ryzen 7 9800X3D, 31 GB RAM, Windows; 128K, 8-bit context memory, experts in RAM with the VRAM experts following
  the conversation (VRAM 10.9 GB, RAM 13.6 GB, the 20.5 GB n-gram table read from the SSD), MTP guessing 3
  (adaptive up to 7) and prompt lookup 4: **71.4 tok/s** over a 19,249-token reply. The same PC writes 123.7 tok/s
  with Unsloth's UD-Q4_K_M.
  On a 32 GB card every expert fits: RTX 5090 32 GB (CUDA 12.9), Ryzen 9 9950X3D, 61 GB RAM, Windows; 256K,
  8-bit context memory, all 10,240 experts in VRAM (VRAM 23.3 GB, the 20.5 GB n-gram table in RAM, nothing on the
  SSD), a DFlash 2 drafter guessing 4 (adaptive up to 7) and prompt lookup 6: **241.5 tok/s** over a 6,469-token
  reply.
- **The page takes far less of the CPU**: the expert map and speed graph were drawn again on every frame of the
  screen, model writing or not, with a colour looked up for each of a model's experts (10,240 for Qwen4). Measured in
  headless Chrome with a Qwen4-sized map: 40 to 52 drawings a second at about 19 ms each, the page's thread busy 80
  to 100% of the time. Now they're drawn when there is something new: once a second idle, about 19 times a second
  while the model writes (14% of the thread), and not at all off screen. It matters on a PC whose cores all compute
  the model's experts.
- **"Change length…" always answers**: clicked while the model was writing, the button under Context did nothing
  until the reply ended, and any problem was shown where the page hid it again. It now says what's in the way.
- **GGUF models as a tree**: a List / Tree switch on the setup screen. Tree groups the models by who made them,
  then the model, then its quants (largest first), each level folding open; picking a quant shows its size, kind,
  layers, context and whether it has vision, an MTP draft layer or a DFlash 2 drafter beside it. Which view, and
  which branches are open, are remembered.
- **A phone layout**: on a phone, the chat is the page. One slim row on top (the model, the live speed and context);
  the menu (Speed, Context, Model info, Settings, API, Chats) folds away and opens above the chat from its strip.
  For tierlm on a server or PC reached from a phone with **Allow other devices**. Desktop is unchanged.
- **Get started**: a walkthrough for first-time users on the setup screen (and by itself on a first setup): what
  tierlm does, the hardware it found, a first model for this PC's VRAM and RAM, starting settings, loading, the
  first message. Nothing is downloaded or loaded without your click. A **tierlm-setup skill** in
  [skills/](skills/) lets an AI assistant (Claude, Codex, Copilot) walk someone through installing and tuning it.
- **Check accuracy** (Model info): with an 8-, 5- or 4-bit context memory, tierlm reads a fixed text of about
  1,300 tokens with a 16-bit one and with yours, and says how often the next word is the same and how far the
  probabilities moved. It reads the 16-bit text twice to measure how much varies from one read to the next on
  your setup, and judges the setting by what it adds beyond that. RTX 5090, Qwen4-35B-A3B UD-Q4_K_XL all on the
  card: 8-bit matches on 94.3% of words, 5-bit 94.2%, 4-bit 93.2% (two 16-bit reads match exactly): small
  differences. RTX 5080 with experts split between the card and RAM: two 16-bit reads match on 95.0%, 8-bit on
  95.4%: the 8-bit context memory adds nothing measurable there.
- **Faster on Vulkan**: prompts in 512-token batches (RTX 5090 on Vulkan capped like a 16 GB card, Qwen4 IQ3_XXS at
  256K: prompts 980 -> 1,786 tok/s), pinned RAM weights on a dedicated card (up to 2,980 tok/s), fewer GPU steps a
  token for Qwen4 (1,922 -> 1,581 on a Qwen4-shaped test model, the same results), a VRAM note of its own (a load on
  Vulkan used CUDA's and left 7 expert layers in RAM), and DFlash 2's rests carried across replies.
- **Pause when the model repeats itself** (Settings, on): six nearly identical tool calls in a row, with nearly
  identical results, stop an agent run with a card: tell the model it's repeating, or let it carry on.
- **Downloads go into the models folder you chose** on the setup screen, not tierlm's own.
- **The summary line** (Copy specs) names only the GPUs the model is on, shows the words a check in a benchmark, and
  names a model by its file when its own name is a stand-in.
- **Testing, off by default**: an SSD keep set that locks the busiest experts read from the drive in RAM
  (`TIERLM_SSD_KEEP=1`, [docs/TOOLS.md](docs/TOOLS.md)).

Release check, RTX 5090 32 GB, Ryzen 9 9950X3D, 64 GB DDR5-6000, Windows 11, CUDA; Qwen4-35B-A3B UD-Q4_K_XL all on
the card, 32K context, 16-bit context memory, no guessing, the benchmark (512-token prompt, 160-token answers), three
runs in each of two sessions per version:

| | 0.9.11.1 | 0.9.12 |
|---|---|---|
| Writing | 213.2 to 218.6 tok/s (mean 216.1) | 212.8 to 217.6 tok/s (mean 215.6) |
| Prompts | 5,929 to 8,595 tok/s | 6,345 to 8,637 tok/s |

RTX 3070 Laptop 8 GB, Ryzen 9 5900HX, 32 GB RAM, Windows, CUDA; Qwen4-35B-A3B UD-IQ3_XXS with experts in RAM, 32K
context, 8-bit context memory, no guessing, the same benchmark: 0.9.11.1 30.9 to 32.2 tok/s (mean 31.6), 0.9.12 31.6
to 32.5 tok/s (mean 31.9); prompts 262 to 264 tok/s for both.

RTX 5080 16 GB, Ryzen 7 9800X3D, 31 GB RAM: Qwen4-35B-A3B UD-Q4_K_M, settings from Find the fastest settings (12.1 GB
in VRAM, experts in RAM following the conversation, 128K, 8-bit context memory), MTP guessing: **123.7 tok/s** over a
15,720-token reply (0.9.11 on the same PC: 111.1 tok/s over a 21,013-token reply at 256K).

Engine (ggml) changes: a HIP fix so the AMD engine builds with ROCm, and fewer Vulkan dispatches
([docs/GGML_CHANGES.md](https://github.com/EHTi-Chad/tierlm/blob/v0.9.12/docs/GGML_CHANGES.md)).

Thank you to **d0gZpAw** and **eck0** for their tireless testing on their own hardware: this release, and its
ROCm build above all, was checked on their PCs.

### New in 0.9.11.1: the context meter stays put

- The Context meter no longer drops to 0 while the model thinks or writes a tool call. Only the meter was wrong there.
- **Keep going** keeps the reply it continues. With the context full, a long prompt and a long reply cut off at the
  limit used to be archived together, so the model was asked to continue a reply it couldn't see (and the meter fell
  to almost nothing). Long earlier messages are now shortened first, keeping their start and end; the reply keeps
  mostly its end; and the oldest messages are archived only if it still doesn't fit.

The engine is 0.9.11's, so its speeds are 0.9.11's.

### New in 0.9.11: DFlash 2 drafters, a page that can't slow the model, safer memory on 32 GB PCs

- **DFlash 2 speculative decoding** for Qwen4-35B-A3B: a small separate drafter (RadixArk's, 790 MB, Apache 2.0)
  that guesses up to 7 words in one go, which the model checks in one pass. It keeps more guesses than the MTP draft
  block, so code writes much faster; on prose, where guesses miss more often, it rests (writes plainly) whenever its
  guesses lose. RTX 5090 32 GB, Ryzen 9 9950X3D, 64 GB DDR5-6000, Windows 11; Qwen4-35B-A3B UD-Q4_K_XL all on the
  card, 32K context, 16-bit context memory, thinking off, 800-token replies at temperature 0, two runs each:

  | | 0.9.10.1 | 0.9.11 |
  |---|---|---|
  | No guessing, code and prose (four sessions, alternating versions) | 214 to 216 tok/s | 215 to 217 |
  | MTP, 2 guesses, code | 244 to 249 | 249 to 263 |
  | MTP, 2 guesses, prose | 197 to 203 | 195 to 201 |
  | **DFlash 2, 4 guesses, code** | | **345 to 355** |
  | **DFlash 2, 4 guesses, prose** | | **202 to 204** |

  - **One click to get it:** for a Qwen4-35B-A3B without a drafter, the setup screen offers **Download the DFlash 2
    drafter**: it comes from Hugging Face, is checked, and goes in a `DFlash2` folder beside the model.
  - **Guesses from**, on the setup screen: the DFlash 2 drafter or the MTP draft block, for each model.
    `TIERLM_DFLASH=0` turns drafters off everywhere ([docs/TOOLS.md](docs/TOOLS.md)).
- **The page can't slow the model down.** Replies go to the page, and to apps through the OpenAI- and
  Anthropic-compatible APIs, from a thread of their own, and the page draws long replies and the expert map less
  often. A page busy drawing (a long reply, a 3D preview) used to hold every word up.
- **Safer memory on PCs with 40 GB of RAM or less.** tierlm keeps a quarter of RAM free and stays inside what Windows
  can still promise, so a model that only just fits no longer freezes the PC when a prompt starts; the n-gram table
  moves to the drive first. A DFlash drafter is set up while the model loads, not at the first prompt.
- **Max Prefill and Max Decode** in the Speed panel and the summary line: the chat's fastest prompt reading and
  fastest writing (over 32 tokens), next to each reply's averages. The summary line also names the GPU's CUDA or
  Vulkan version and driver.
- **Commands show their progress**: a running command's card shows its time against its limit and the last lines of
  its output, and Python prints as it goes.
- **Fast cores first** (Settings, under CPU threads; off unless chosen): on Intel processors with P- and E-cores, and
  AMD X3D chips with V-Cache on one CCD, the CPU threads stay on the fast cores. It changed little in our tests
  (Qwen4 UD-Q8_K_XL with experts in RAM on the 9950X3D: 90.0 against 89.1 tok/s; Core Ultra 7 258V: Windows already
  put the work on the P-cores), so it stays a choice.
- **Fixes**: turning on **Allow other devices** no longer interrupts a model loading or a reply.

Engine (ggml) changes: none.

### New in 0.9.10.1: no more stopping after 25 tool rounds

- **Tool rounds per reply** (Settings, under Workspace): 25 as before, 50, 100 or **No limit**. With Apply all and
  Run all, long agent jobs (fix a list of issues, build and test a project) used to stop after 25 rounds of tool use
  and wait for "continue"; now they run to the end. **Stop** still stops them at once. Only the page changed: the
  engine's code is 0.9.10's, so its speeds are too.

### New in 0.9.10: see what the agent is doing, a thinking budget, one MTP file for every Qwen4 quant, faster Qwen4

- **A live status line while the model works**: what it's doing (reading your message, thinking, writing), a timer
  from when you sent it, and the tokens so far with their speed, so a long think never looks like a hang.
- **An alert when it's waiting for you.** A change or command card that needs your click glows and flashes its
  buttons, and the status reads **waiting for you**, so a model stopped at an approval doesn't look busy.
- **Auto-approve for commands: Run all in this chat**, next to 0.9.9's Apply all for changes. Commands run without
  stopping for each one; ones that install or download still ask.
- **A thinking budget (Max thinking, in Settings)**: 4K to 32K tokens, or no limit (the default). At the limit the
  model ends its thought at the end of the line and answers, so a simple task can't spend 60K tokens planning.
  Apps set it with `"thinking_budget"` in `/api/chat`.
- **One MTP draft file for all of a model's quants.** tierlm now finds an `mtp-` file in an `MTP` folder beside the
  model or in the two folders above it, and uses it over the model's built-in draft block, even when the two are
  stored at different precisions. Unsloth's updated Qwen4 draft file (Dec 7) serves every Qwen4-35B-A3B quant:
  on 800 tokens of code it keeps 2.5 words a check against the built-in block's 2.3, and 2.9 with 3 guesses.
- **Models laid out by publisher**: downloads go to `models\<publisher>\<model>\`, with vision files in `mmproj\`
  and draft files in `MTP\` ([docs/GETTING_STARTED.md](docs/GETTING_STARTED.md), Step 2).
- **Qwen4 is faster**: its stream-mixer gates run as one CUDA kernel for each token (1,637 → 1,402 kernels a token),
  results come back from the card through pinned memory, and a guess that can't pay for its check isn't made. RTX
  5090 32 GB, Ryzen 9 9950X3D, 64 GB DDR5-6000, Windows 11; Qwen4-35B-A3B UD-Q4_K_XL all on the card, 32K context,
  16-bit context memory, thinking off, 800-token replies, the same session, two runs each:

  | | 0.9.9 | 0.9.10 |
  |---|---|---|
  | No guessing, code | 208 to 209 tok/s | **218 to 219** |
  | No guessing, prose | 212 | **219** |
  | MTP, 2 guesses, code (the model's own draft block) | 231 to 233 | **242 to 243** |
  | MTP, 2 guesses, prose (the model's own draft block) | 196 to 197 | **207 to 208** |
  | MTP, 2 guesses, code, Unsloth's Dec 7 draft file | | **243 to 249** |

  With the same draft block, both versions write the same replies and keep the same guesses. Every change has its
  own off switch ([docs/TOOLS.md](docs/TOOLS.md)); the ggml one is change 14 in
  [docs/GGML_CHANGES.md](https://github.com/EHTi-Chad/tierlm/blob/v0.9.12/docs/GGML_CHANGES.md).
- **Fixes**: speculative decoding with an image in the chat no longer stops with an error, and a reply from another
  app finishing no longer sets the page's context meter to 0.

### New in 0.9.9: agentic coding, local and sandboxed, and faster mixture-of-experts models

The workspace is now a full agent loop, the kind cloud coding agents run, on your own PC with your own models.

- **Agent mode.** In a workspace chat the model works in a loop: it plans, edits files, runs commands, checks the
  result and goes again until the task is done.
- **Command execution.** The model can run commands in the project folder (tests, builds, scripts); the output and
  exit code go back to it. Time limit 5 minutes unless it asks for longer (at most 30); **Stop** ends them.
- **Sandboxed execution** (on by default). On Windows, commands run at low integrity, as browser tabs do, so Windows
  itself blocks writes outside the project folder; package installs (`pip install`, `npm install -g`), caches and
  temp files stay inside it. **Keep commands in the workspace** turns it off.
- **Human-in-the-loop approval.** Each command shows its exact text with **Run**, **Always allow** (that command, in
  that chat) or **Skip**; each file change shows as a diff with **Apply** or **Skip**. Commands that download or
  install software carry a warning, since antivirus may scan or block them.
- **Auto-approve.** **Apply all in this chat**: file changes apply as the model makes them, still shown as diffs,
  until you turn it off with the chip above the message box.
- **Visual self-verification.** A model that reads images (Qwen3.5 / 3.6, Qwen4) renders the page it built in a
  headless browser (Edge, which comes with Windows, or Chrome), reads the screenshot and the console log, and fixes
  what it finds. Qwen4-35B-A3B UD-Q8_K_XL on the RTX 5090 below, experts in RAM, 131K context, thinking on, wrote a
  WebGL black hole simulation, then took 6 screenshots and made 13 fixes, including a shader bug and an integration
  error it found in the pictures, in 11 minutes, with no clicks.
- **Multimodal file access.** Images in the project folder (references, mock-ups, screenshots) are read as images by
  vision models, with no attaching.
- **Live preview with error feedback.** The preview catches a running page's errors (a crash, a script that wouldn't
  load), and **Ask the model to fix** sends them to the model.
- **Mid-task steering.** While the model works, **Send** becomes **Add**: messages are queued and read at its next
  step, without stopping the run.
- **Tool-call repair.** Malformed tool calls (a comma too many, a missing brace, JSON in a code fence, a misnamed
  tool) are repaired; one that can't be is sent back to the model to retry.
- **Shared vision projector.** One `mmproj` file serves several models: keep it in the folder above the quants, or
  in a shared `vision` folder (FAQ: "Can several models share one vision file?").
- **Fused MoE kernels.** The expert router, Qwen4's stream mixers and Gemma 4's MLP run as single GPU kernels, and the
  server no longer records each word's experts when they're all on the card. RTX 5090 32 GB, Ryzen 9 9950X3D, 64 GB
  DDR5-6000, Windows 11; Qwen4-35B-A3B UD-Q4_K_XL all on the card, 32K context, 16-bit context memory, thinking off,
  800 tokens of code: **200 to 209 tok/s** (0.9.8.2: 172 to 179), with its MTP guesser **230 to 236 tok/s** (214 to
  221). Other mixture-of-experts families gained 2 to 15% in the same side-by-side test at 8K context (Qwen3.6-35B-A3B,
  Gemma 4 26B-A4B, Nemotron 3.5 Bolt, Moonlight, gpt-oss-20b, Inkling 2, SenseNova-Loop); dense models are unchanged.
  The ggml changes are 11 to 13 in [docs/GGML_CHANGES.md](https://github.com/EHTi-Chad/tierlm/blob/v0.9.12/docs/GGML_CHANGES.md).
- **A resizable message box.** It grows with what you type, and its grip makes it taller.

Every new feature has its own switch to turn it off ([docs/TOOLS.md](docs/TOOLS.md)).

### New in 0.9.8.2: faster guessing ahead, faster long contexts on small cards, previews that run

- **Speculative decoding (MTP) costs a third of what it did.** Each guess the draft block makes now has its best word
  picked on the GPU, and 8 bytes come back instead of the scores for every word (1 MB for Qwen4's 248K-word
  vocabulary), which the CPU then scanned. A guess took 1.8 ms; now 0.58 ms. Qwen4-35B-A3B UD-Q4_K_XL on an RTX 5090
  32 GB (Ryzen 9 9950X3D, 64 GB DDR5-6000), all on the card, 32K context, 16-bit context memory, 2 guesses, thinking off:
  a 10,706-token Three.js scene written at **193.9 tok/s**, run to its end. With experts in RAM it gains less, as the
  guesses are a smaller part of each step there. `TIERLM_MTP_GPU_PICK=0` turns it off.
- **Long conversations with an 8-bit context memory are faster** (the default on small cards). Qwen4's sparse
  attention reads about 2,000 positions a step, but the GPU first converted the whole cache to 16-bit; now only the
  rows it reads. RTX 5080 16 GB, experts in RAM, 256K context: 43.6 → 48.7 tok/s after a 144,751-token prompt; the
  longer the conversation, the more it saves. Details: [docs/GGML_CHANGES.md](https://github.com/EHTi-Chad/tierlm/blob/v0.9.12/docs/GGML_CHANGES.md), change 10.
- **The preview runs pages' scripts.** A Three.js scene, a game or an animated site showed black or still: pages were
  only drawn. Now their scripts run, walled off from tierlm (no access to the page, its storage or its API) and able to
  load only public code libraries (jsDelivr, unpkg, cdnjs and the like). **Run page scripts** in the preview's header
  turns it off.
- **The docs no longer say a model must fit in GPU memory and RAM**: the SSD counts too.

### New in 0.9.8.1: chat-format markers in a message are read as text

- **Pasting code or documents that spell out a chat format's markers no longer breaks the conversation.** Text such as
  `<|im_start|>` or `<|im_end|>` inside a message (in source code that builds prompts, or a document about chat
  formats) was read as the marker itself: the model saw a turn end in the middle of the message, and when it quoted
  the text back it wrote the real marker, which ended its reply. Qwen4-35B-A3B on an RTX 5080, given 142,000 tokens of
  tierlm's own source and asked to explain it: the reply stopped after 582 tokens; now it runs to its end (4,241
  tokens at 57.6 tok/s at 147K context). In user, system and tool messages every special token's spelling is now
  plain text, as Qwen's own tokenizer reads it; for every model, not only Qwen4.
- **The page's note "the model tried to use a tool, but this chat has none"** no longer shows when a reply only talks
  about tool calls; it needs an actual call on its own line that ends the reply.

### New in 0.9.8: Qwen4-35B-A3B, every layer stays on the card when the context memory doesn't fit, a new way to find the fastest settings, pause and resume downloads

- **Qwen4-35B-A3B.** Unsloth's GGUF files load as they are, with the model's MTP draft file (speculative decoding)
  and its vision file. The files keep each stream mixer's two weight tables in one tensor, which 0.9.7 didn't read
  ("missing tensor blk.0.hc_attn_down.weight"). Its chat format is its own and is written as the template in the
  files writes it (checked character for character, `tests/qwen_chat_test.py`): a reasoning effort named at the top
  of every conversation, **off, low, high or extra high** (the Thinking setting; `reasoning_effort` for apps), its
  tool calls, and tool results matched to their calls. On an RTX 5090 32 GB (Ryzen 9 9950X3D, 64 GB DDR5-6000,
  Windows 11) with UD-Q8_K_XL (62.3 GB), a 131,072-token context with 16-bit context memory, experts in RAM with the
  VRAM experts following the conversation, 4 CPU threads, 2 guesses ahead and prompt lookup (what Find the fastest
  settings chose): a C++ program with thinking on High, 7,456 tokens to its end, at **114.6 tok/s**; Find the fastest
  settings measured 96.2 tok/s for code and 94.1 for plain text 2,000 tokens into a chat; a 9,157-token prompt was
  read at 4,432 tok/s; a 1920 x 1440 image (2,028 image words) in 0.66 s.
- **An app can leave the model's thinking out and the model still gets it (a choice, off by default).** Most apps
  send a thinking model's earlier replies back without their reasoning, where Qwen3.8 and Qwen4 were trained with it
  in place. With the API panel's new setting tierlm remembers what the model wrote and puts it back; the cost is the
  room that reasoning takes in the context. Details in [docs/API.md](docs/API.md).
- **Split context memory: a dense model that only just misses the card keeps every layer on it.** Up to 0.9.7, when
  a model and its context memory didn't both fit in VRAM, whole layers moved to the CPU, and a dense model then ran
  at the CPU's pace. Now every layer stays on the card with as much context memory beside it as fits; only the rest
  waits in pinned RAM and is copied to the card for each step. Measured against the 0.9.7 layout on the same model,
  settings and replies (512-token replies to a code review, speculative decoding, 8-bit context memory):

  | PC and model | Chat length | 0.9.7 layout | Split |
  |---|---|---|---|
  | RTX 5080 16 GB, Ryzen 7 9800X3D, 32 GB. Qwen3.8-27B Q3_K_S (12.6 GB), 64K context, 0.29 GB streamed | 2,600 tokens | 36.6 to 39.3 tok/s | **74.1 to 76.0** |
  | | 17,600 | 29.8 | **58.2** |
  | | 44,400 | 27.8 | **55.5** |
  | The same, 128K context, 3.4 GB streamed | 2,600 | 23.6 to 25.0 | **76.5 to 78.0** |
  | | 17,600 | 18.7 | **55.7** |
  | | 44,400 | 15.8 | **41.7** |
  | | 86,800 | 10.6 | **28.5** |
  | RTX 5090 32 GB, Ryzen 9 9950X3D, 64 GB DDR5-6000. Qwen3.8-27B UD-Q8_K_L (29 GB), 128K context, 1.1 GB streamed | 2,600 | 51.4 to 56.2 | **86.4 to 102.1** |
  | | 17,600 | 45.4 | **80.5** |
  | | 44,400 | 44.0 | **66.5** |
  | | 86,800 | 24.5 | **43.4** |

  In a chat on the RTX 5080: Qwen3.8-27B UD-Q3_K_XL at 128K with a 16-bit context memory wrote an 8,346-token reply
  at **106.8 tok/s**, against 9.5 with the 0.9.7 layout. On the RTX 5090: Qwen3.8-27B UD-Q8_K_L at 256K (6.9 GB of
  context memory streamed) wrote a 6,923-token reply at **102.6 tok/s**; whole layers measured 10.0.
  tierlm uses the split on its own only where it wins: on NVIDIA cards (CUDA), always when little spills (at most
  1.5 GB and 30% of the context memory), and for more than that only when the link from RAM to the card measures 20
  GB/s or more at load. Elsewhere the 0.9.7 layout stays: on an RTX 3070 laptop with 75% of the context memory
  streamed, the split was 2.3× faster in short chats and 17 to 26% slower past 30,000 tokens, so it isn't chosen
  there. **Settings → Split context memory** turns it off for every model (Off: as in 0.9.7), and Model info says
  what was chosen for the loaded model and why, with the amounts and the link's speed.
- **A fixed staging area for the context memory in RAM.** The copy space on the card used to grow with context ×
  connections (7.5 GB at 4 × 256K), so many connections fell back to whole layers. Attention now works through the
  context in RAM in pieces that pass through one small area, and the pieces combine exactly, so answers don't
  change. Qwen3.8-27B UD-Q8_K_L on the RTX 5090 with 4 connections × 256K: every layer on the card, 36.5 GB of
  context memory in RAM streamed through a 143 MB staging area. One reply **75.0 tok/s**; four at once 23.4 to 26.0
  each (about 101 in all); an 87,000-token prompt read at 2,239 tok/s. Before: 9.4 tok/s alone, 3.0 to 3.5 each at
  once. The staging area is its own part of the VRAM bar.
- **Find the fastest settings measures a new way.** One number was never right for every reply: with speculative
  decoding code is written faster than plain text, and every model writes slower the longer the chat is. Settings
  are now measured where replies are really written, about 2,000 tokens into a chat: a reply of code and one of
  plain text, about 4 seconds each, timed the way the chat times a reply. The winner is measured once more over
  longer replies, two of each kind, and is also timed at the start of a chat and, where prompts are read fast
  enough, 8,000 tokens in. The result gives the speed for code and for
  text, and how it changes over a chat, all measured; the note about a slow reply compares it with what was measured
  for its place in the chat. It also stops measuring a setting that runs under half the best so far (a run on an
  RTX 5080 had spent 20 minutes on 5 tok/s settings), measures the split context memory and whole layers as two
  choices and saves the winner, skips CPU-thread tests when the CPU has no layers, and says why when it recommends
  fewer connections than asked for.
- **VRAM kept free no longer grows because of other programs.** tierlm remembers how much VRAM each model needs
  free for the GPU's working memory. A card that other programs filled after the load (a browser's video, a second
  tierlm) read as the model needing more, and the higher value stayed for every later load: on a 27B model that
  left 3 layers in RAM and replies about 30% slower from then on. On Windows tierlm now reads its own share of the
  card from the system, and what Windows leaves for it, so other programs' VRAM is told apart from the model's
  own: when they fill the card, tierlm says so and nothing is remembered. A remembered value that keeps more
  free than a full prompt step uses comes back down by itself, including values 0.9.7 saved.
- **Faster attention on the CPU** for layers whose context memory is in RAM (ggml change 8, in
  [docs/GGML_CHANGES.md](https://github.com/EHTi-Chad/tierlm/blob/v0.9.12/docs/GGML_CHANGES.md)): a check over a 44,000-token chat went from 104 to 65 ms.
- **Intel graphics through Vulkan keep a 16-bit context memory.** An 8-bit one gave garbage replies on an Intel Arc
  140V.
- **Several people at once on a 16 GB card.** RTX 5080 (Ryzen 7 9800X3D, 32 GB RAM), Qwen3.6-35B-A3B Q6_K (28.5
  GB), 4 connections × 128K, 8-bit context memory, experts in RAM with the VRAM experts following the conversation.
  Two PCs asking at the same moment got **37.7 and 39.8 tok/s** (replies of 3,210 and 3,906 tokens), about 77.5
  together; one alone 68.2.
- **A 122 GB model on one card.** RTX 5090 (Ryzen 9 9950X3D, 64 GB RAM), Qwen3.8 Flash-Next Q4_K_M (122.2 GB),
  128K context, 8-bit context memory, 12 threads, experts in RAM with the VRAM experts following the conversation,
  35.2 GB read from the SSD: a 5,020-token reply at **51.2 tok/s**.
- **Downloads pause and resume.** A paused download keeps its partial files; Cancel deletes them.
- **The benchmark page** skips its long tests on a setup that writes under 10 tok/s (they took 40 minutes), and
  names the split context memory in its results. **Copy one line** shows the context for each connection and how
  many replies were being written at once.

### New in 0.9.7: dense models half in RAM read prompts up to 33× faster, Inkling 2 writes faster at long context, see what moves between RAM and the card

- **Dense models that don't fit in VRAM read long prompts on the card.** Split by whole layers, the layers in RAM used
  to read a prompt on the CPU. For big prompt batches their work now goes to the GPU, which copies their weights over
  (from pinned memory where there's RAM to spare, from ordinary memory otherwise). Qwen3.8-27B Q8_0 on a 16 GB RTX
  5080 (37 of 64 layers in RAM), a 2,212-token prompt: **19 to 663 tok/s**, the first word after 3.8 s instead of
  about 2 minutes; replies unchanged (8.0 to 9.1 tok/s, every word reads 16 GB from RAM). Qwen3.8-27B Q6_K on an RTX
  5090 held to 12 GB (34 of 64 layers in RAM), 1,739 tokens: **75 to 1,421 tok/s**.
- **Inkling 2 writes with flash attention**, its bias by distance given to it as a mask per head (a small change to
  ggml's CUDA kernel, [docs/GGML_CHANGES.md](https://github.com/EHTi-Chad/tierlm/blob/v0.9.12/docs/GGML_CHANGES.md) change 7). Inkling 2 Mini UD-Q8_K_XL all in VRAM
  on an RTX 5090, after a 2,800-token prompt: **48.7-50.5 to 76.2-77.2 tok/s**. After a 108,613-token prompt
  (128K context) it writes at 51.0 tok/s and still answers questions about the start, middle and end of it
  correctly. Reading a prompt that long takes 5.6 minutes (321 tok/s): flash attention for Inkling's prompts is next.
- **Inkling 2 on 16 GB cards**: a long prompt streams its RAM experts to the card a pass of the loop at a time.
  Inkling 2 Mini Q4_K_M on an RTX 5080 (experts in RAM, VRAM experts following the conversation), a 2,799-token
  prompt: reading **351 to 588 tok/s**, writing **35.6 to 46.7 tok/s**.
- **Inkling 2, thinking off, stays off**: the model's turn starts with an empty thinking block, as its makers' format
  does. Before, it sometimes reasoned inside its answer.
- **A tip when the context memory is costing you layers.** With a 16-bit context memory and layers left in RAM,
  Model info says how many layers an 8-bit one would bring back to VRAM, with a button that loads it that way.
  Qwen3.8-27B Q3_K_S on the RTX 5080 at 64K context: 12 of 64 layers in RAM and **26.3 tok/s**; after the switch, 3
  feed-forward layers in RAM and **50.6 tok/s**.
- **Data movement**: Model info shows what crosses between RAM and the graphics card and how fast (weights left in
  RAM, long prompts' copies, experts moved into VRAM as you chat), and **Test the link** measures what this PC's
  connection can do, to set beside it. Experts moved into VRAM now go in batches through pinned memory, copied by
  several threads.
- **Find the fastest settings reports real use**: after comparing settings on short questions, it measures the winner
  after a 2,000-token prompt with a long reply, and saves that. The results say which number is which. In our tests
  it landed within 1 to 18% of real chats, because how well guesses land changes over a reply; a new way to measure,
  from the cost of a step and how often guesses land over a whole reply, is next.
- **Copy one line** sits beside the newest reply's speeds, so it can be copied from other devices too. It names prompt
  lookup when that's the only guessing on ("prompt lookup 6", not "no speculation").
- **Labels fixed**: the word table (looked up one row per word) no longer counts as the model's weights in RAM; "N of
  M layers in RAM"; a dense model's attention-in-VRAM split says feed-forward layers, not experts; a first message
  too long for the context says by how much.
- **tierlm never runs a model's chat template code.** It reads a template only to tell which chat format the model
  uses, then builds the prompt itself, so a malicious or overgrown template can't run code or add hidden
  instructions.

Measured on an RTX 5090 32 GB, Ryzen 9 9950X3D, 64 GB DDR5-6000, Windows 11, and an RTX 5080 16 GB, Ryzen 7 9800X3D,
32 GB DDR5-6000, Windows 11; 64K context unless said, finished replies to a code review prompt, thinking off.

### New in 0.9.6: long prompts stay on the card, long conversations cost less, see what other apps are getting

- **Fixed: long prompts could run the card out of memory, and everything after them crawled.** tierlm keeps VRAM
  free for the GPU's working memory and measures how much at load. The GPU engine takes more than that measure
  showed once big prompt steps run, and on Windows a card that runs out doesn't fail: the driver lends it system
  RAM, at a fraction of the speed. Qwen3.8 Flash-Next UD-IQ3_XXS at a 256K context on an RTX 5090, from a fresh
  start: a 10,330-token prompt read at **131 to 250 tok/s**, and a coding agent's session of 231 turns took **21.6
  minutes**. 0.9.6, the same PC and settings: **2,145 to 2,270 tok/s**, and **13.3 minutes**. The first load of a
  model at a context size now runs one made-up prompt step and reads the card's free memory after it; short, it
  loads again with more kept free and remembers it, so that first load takes two or three times as long, once. The
  card is checked after real long prompts too (other programs take VRAM later), and the remembered amount can no
  longer shrink back under what was needed. ([How](docs/ARCHITECTURE.md), under "VRAM kept free".)
- **Fixed: the image reader could take the room kept for long prompts.** Right after a load most of that room still
  shows as free, and the image reader went on the card when it found enough. A long prompt then ran short, or
  tierlm stopped with "shared object initialization failed". It goes on the card only with room beyond what the
  chat model keeps; otherwise its weights stay in RAM and the GPU still does the work (an image: about 0.5 s).
- **Long conversations cost less outside the model.** A prompt is encoded from where it changed, not from its
  start, at every turn. SentencePiece vocabularies (Gemma, Llama 2, Mistral) merge in n log n: a 290 KB
  conversation with Gemma 4's vocabulary, 108 s to 0.17 s, the same tokens. A reply's text is added to a token at
  a time: a 9,572-token reply spent 5.1 s putting its text together, now 1.4 ms.
- **A little faster per word with a draft block.** Undoing guesses and moving experts into VRAM wait for the card
  once a check, not once a tensor; masks and vocabulary scans are cheaper; the draft block reads a long prompt a
  batch at a time. The same 231-turn session with enough VRAM kept for both: 0.9.5 13.6 minutes (79.1 tok/s
  writing), 0.9.6 13.3 (82.0), no failed turn in either.
- **Activity: see what tierlm is writing for other apps.** While opencode, pi, Claude Code or tierlm open in another
  browser is getting a reply, the Speed card follows it, with a note saying who it's for. The ⤢ beside Speed opens
  the last 60 replies for every app and page (prompt, cache, reading and writing speed, how each ended) and totals
  since tierlm started (`GET /api/activity`, this computer only).
- **Copy specs names prefill and decode**, as people compare them: "prefill 2,090 tok/s (10,327 new tokens), decode
  95.2 tok/s (9,572-token reply, 6.4 tokens a check)". It also says when guesses go further than the number set
  ("speculative 2 (adaptive up to 8)").
- **Setup page**: only models that can be the chat model get a card (embedding models and files tierlm can't run
  are counted in a line under the list, with Show them), cards and settings sit 4 a row on a wide window, and the
  short settings share rows.

Measured on an RTX 5090 32 GB, Ryzen 9 9950X3D, 64 GB DDR5-6000, Windows 11: Qwen3.8 Flash-Next UD-IQ3_XXS, 256K
context, 8-bit context memory, VRAM experts following the conversation, 3 guesses a check (up to 8), 8 threads,
thinking off, temperature 0.7; the session is a recorded airbench run by the pi agent (231 turns, up to 133K tokens
of context, with images), replayed turn for turn with each reply as long as the original.

### New in 0.9.5: looped models (SenseNova-Loop, Inkling 2 faster), longer guesses for Qwen3.8 Flash-Next

- **SenseNova-Loop-9B** (`sensenova_loop`), new: SenseTime's looped Qwen3.5 with manifold-constrained
  hyper-connections, from its official GGUF files (Q4_K_M to BF16) with their built-in MTP guesser; numbers above.
  Checked against a NumPy version of SenseNova's own Hugging Face code (`tests/tiny_sensenova.py`). To mix its two
  streams on the GPU, ggml's stream mixer now takes 2 streams as well as DeepSeek V4's 4
  ([docs/GGML_CHANGES.md](https://github.com/EHTi-Chad/tierlm/blob/v0.9.12/docs/GGML_CHANGES.md), change 6).
- **Inkling 2 Mini faster**: 22% on an RTX 5090 (66.0 to 80.4 tok/s, all in VRAM) and 13% on an 8 GB RTX 3070
  Laptop (14.5 to 16.4 tok/s), the same files and settings, from fewer, larger GPU steps (about 6,700 down to 4,600
  a word), its loop layers' experts counted on every pass when learning which are busiest (the busiest in VRAM did
  43-47% of the expert work on the laptop, now 59-65%), and its context memory at 8 bits, which left room for about
  200 more experts in VRAM.
- **Longer guesses for models with a draft block**: up to 8 guesses a check where the draft block is sure of them and
  they pay for themselves (they used to stay at the number set). Qwen3.8 Flash-Next UD-IQ3_XXS at 256K context on an
  RTX 5090: **105.6 to 116.2 tok/s** over 12 code replies, 120 to 130 once it has settled; Qwen3.8-27B (RTX 5090) and
  Qwen3.6-35B-A3B and Qwen3.6-27B (8 GB laptop) unchanged, as the extra guesses don't pay there and aren't made.
- **Looped models in general**: the loop is now a setting of any model rather than Inkling's alone, so the next
  looped layouts need only their own layers. A looped model with no draft block can guess ahead with one pass of its
  loop; Find the fastest settings measures it and keeps it only where it is faster (on Inkling 2 Mini it wasn't).
- **Newer Qwen3.5 conversions load**: files that keep the linear attention's projections in one tensor
  (`attn_qkv_gate`, `ssm_beta_alpha`).

### New in 0.9.4: Qwen3.8 Flash-Next as a coding agent's model, Inkling 2 Mini, GLM's chat format

Measured with the pi coding agent (1.6.0) working through a 15-task session against tierlm's OpenAI API (9 short
questions it mostly checks with Python, 3 pictures to read, 3 small programs to trace, fix and run; thinking off; 37
to 47 turns, the model's own choice each time): RTX 5090 (32 GB), Ryzen 9 9950X3D, 64 GB DDR5-6000, NVMe, Windows 11;
Qwen3.8 Flash-Next UD-IQ3_XXS (77.9 GiB) with its MTP draft file and its vision file, **256K context**, KV cache
q8_0, 8 threads, VRAM experts following the conversation, 3 guesses.

| The same 15 tasks | the day's first build (it has the first two items below, and long contexts' VRAM experts) | **now** (two sessions) |
|---|---|---|
| Replies, all of them together | 49.7 tok/s (6,753 tokens) | **78.3 and 79.8 tok/s** (6,283 and 6,297 tokens) |
| Replies after the first picture | 43.8 tok/s | **77.7 tok/s** |
| New prompt tokens (tool results, pictures) read | 9,754 in 27.6 s | 9,002 in **21.2 s**, 8,415 in **19.3 s** |
| The agent's own time for the session | 129 s for 14 tasks, and two reminders for the last | **86 to 109 s** (four sessions), all 15 answered, no reminder |

What the model answers is its own: in those four sessions 13 or 14 of the 15 were right (a picture misread, or a sum
submitted without checking it first).

- **Flash-Next reads images.** Its vision file (`mmproj-...`, the encoder Qwen3.5 / 3.6 use) now loads with it. The
  per-layer n-grams read an image's places as its image token and the image's 3-part positions reach the sparse
  attention's indexer; both checked against Hugging Face's Qwen4Exp code (`tests/tiny_flashnext_vision.py`: one image
  and two, fed whole, a token at a time and cut in the middle, also past the indexer's budget). An 800 x 600
  screenshot (475 image words) is read in 0.11 to 0.22 s on the RTX 5090.
- **Qwen3.5 / 3.6 / 3.8 conversations exactly as their chat templates write them.** A new module builds these
  models' prompts and is checked character for character against the templates in the GGUF files (240 prompts:
  system messages, tools, tool calls with every kind of argument, several calls at once, thinking on and off and at
  each reasoning effort). An agent's system message used to keep its last newline, earlier replies were written
  without the empty thinking block, and Qwen3.8's reasoning-effort line wasn't written at all. Besides being what the
  model was trained on, a conversation now continues word for word from what the model itself wrote, so a turn reads
  only its new tokens (these models can't rewind: a difference meant reading from the last checkpoint again).
- **Guessing ahead carries on after a picture.** A conversation with an image in it lost speculative decoding for
  the rest of its life: the draft block read text only. It now reads what the model's layers read (an image's words
  where its tokens are, at their 3-part positions; the text after it at the conversation's own positions), checked
  against a reference put together from Hugging Face's layers.
- **Long contexts keep their VRAM experts.** Attention's working memory goes with a step's tokens times the cache
  it attends over, and it was kept free on the GPU for a full batch at the context's very end, whatever the
  conversation's length: at 256K that left about 5,700 experts in VRAM against 8,930 at 64K. Past 65,536 positions a prompt
  step now takes fewer tokens, so the memory is the same at any context length: **about 7,600 experts in VRAM at 256K**.
- **Checking guesses needs no working memory of its own.** The check's graph stays placed on the model's own working
  memory (at 64K: about 9,300 experts in VRAM instead of 8,930; at 256K, where no second memory fit, the check is no
  longer laid out again every time), and the draft block's catching-up goes two tokens at a time beside a quantized
  cache, where a wider step made the GPU copy the whole cache as f16 first.
- **Deep in a long conversation, replies no longer slow down as much.** Past its attention budget (2,048 tokens) each
  query of Flash-Next attends to the 512 four-token blocks its indexer picked and to its own unfinished block. Three
  things there: every step made every block's key again (18,000 blocks a layer at 72K tokens, 12 layers), where a
  block's key is final once its last token is in, so a step now makes only the keys of the blocks it touches; the GPU
  was given the whole cache with the rest masked out, where ggml's attention can be told how much a query sees and
  gather just that (now for steps of up to 4 tokens and from 24, the sizes where tierlm's new check measures it
  faster: a 2,048-token step over 72K positions takes 16.2 ms a layer instead of 33.0); and the stream mixers below.
  After a 72,074-token prompt (read at 2,019 tok/s; 1,896 before), 200 tokens of code are written at **66.8 tok/s**
  (59.6 with every block's key made at each step and the gather at every size). `TIERLM_QSA_SPARSE=0`: the mask, as
  before.
- **Streamed prompt batches from 256 tokens** instead of 512: with the RAM experts streamed through VRAM their pass
  costs about a second whatever the batch, and the CPU passes that at about 256 new tokens (a 290-token tool result:
  1.16 s on the CPU, a 560-token one: 1.04 s streamed).
- **Flash-Next's stream mixers in one GPU op each.** Reading the four copies of its residual stream for a block and
  writing a block's output back were ten plain ops; ggml has an op for each. About a thousand fewer GPU kernels a
  step, the same numbers bit for bit, and little to show for it: replies the same within what runs vary by, a
  24,258-token prompt read in 10.75 s instead of 10.83.
- **How many guesses a check should hold: measured, and left at the set number.** The draft block says how sure it
  is of each guess, and that does tell whether the model keeps it (guesses it gave 90% or more: kept 93 to 96% of the
  time; at 50 to 60%: about 45%). Taking 6 or 8 guesses when it is sure of them all was built and measured against
  always 3 over the same six 400-token replies: Flash-Next 77.6 tok/s with 3, 77.1 with 3 or 6, 76.0 with 3 or 8;
  Qwen3.8-27B Q6_K, all in VRAM, 80.3, 80.7 and 80.8. A token more in a check costs about what a token costs anyway.
  It stays in as an experiment (`TIERLM_DRAFT_ADAPT=N`), off. Always 4 or 5 guesses are slower than 3 as well (the
  same replies after a tool session: 71.1, 69.6 and 65.2 tok/s).
- **Fixed: the image reader's GPU helper kept its working memory after an image**, which pushed a long prompt's
  working memory out of VRAM (a 35K-token prompt read at 256 to 805 tok/s after an image, 1,430 to 2,135 before).
  It is now given back after each image.
- **Inkling 2 Mini (early): Unsloth's files.** Thinking Machines' Inkling 2 was in (checked against Hugging Face's own
  code) for files laid out as llama.cpp's converter writes them; Unsloth's `Inkling-2-Mini-UD-*` files use the earlier
  looped layout (the loop's settings written out pass by pass, its message queries in two tensors) and keep the experts
  in NVFP4 with a scale for each expert, and are now read too (checked against Hugging Face's code the same way, also
  in BF16 and NVFP4 and split 20 ways between a stand-in GPU and RAM). On the first real load, at 32K context, tierlm
  kept 20 GB of VRAM free for working memory and put 14 GB of the model in RAM (23.8 tok/s): this model's attention
  is worked out in the open, a tensor of heads x new tokens x cache for each layer, so its prompt steps now get
  smaller as the cache grows, and the working memory is under 2 GB. RTX 5090, Ryzen 9 9950X3D, 64 GB DDR5-6000,
  Windows 11; Inkling-2-Mini-UD-Q8_K_XL (21.8 GiB, BF16 with NVFP4 experts), all in VRAM, 64K context, KV cache f16,
  thinking off, the quick agent test: **66.7 tok/s** over 500 tokens of code, a 3,455-token prompt read at 1,319
  tok/s, tool calls in its own format. With thinking off it no longer opens a thinking block anyway (its template
  says "effort 0", and Mini thought all the same). A token is about 7,000 small GPU steps (the same values from 15%
  fewer than at first: 76 → 79 tok/s for plain steps, one after the other on the same PC). Images aren't read yet.
- **Prompt lookup gives up sooner where a check costs several plain steps.** Inkling 2's check of 4 guesses takes
  about 5 times a plain step, and lookup lost 24 checks over a 500-token program before pausing (61.7 tok/s, against
  66.4 now). A round losing by 3 times or more is now called after 2 checks, and the pause is longer by as much as it
  lost. Models whose check costs about a plain step are unchanged.
- **GLM's chat format and tool calls.** GLM-4.7-Flash (and the 4.5 / 4.6 layout) used the plain `<|user|>` format:
  now its prompts are written as Z.ai's templates write them (checked character for character, thinking on and off,
  tools, calls and results), with the thinking switch, and its tool calls (`<tool_call>NAME<arg_key>...`) are read.
  Tried on the RTX 3070 Laptop (8 GB), Ryzen 9 5900HX, 32 GB RAM: GLM-4.7-Flash Q3_K_M, 32K context, VRAM experts
  following the conversation, 6 threads: Find the fastest settings 39.1 tok/s; a 516-token answer with thinking on
  at 32.7 tok/s, and an F# class with thinking off at 32.3.
- **Sampling as the model's makers recommend it.** A file can say which sampling its model is made for
  (`general.sampling.*`: GLM-4.7-Flash's say temperature 1.0, top-p 0.95). tierlm didn't read it, and with its own
  defaults (temperature 0.7, repeat penalty 1.1) or a presence penalty, GLM's thinking went wrong and looped for good.
  Now a model's chat starts from its recommendation (no repeat or presence penalty unless it names one) each time it
  loads, unless its sliders were set otherwise and saved; Settings says what it recommends, with a link back to it.
  Apps that don't send their own values get it too.
- **A reply that loops word for word is ended.** The same block of words over and over for 1,024 tokens or more,
  with Max reply on No limit, ran until stopped by hand; it now ends, saying why (not on the benchmark page).
- **Inkling 2 Mini on an 8 GB card.** RTX 3070 Laptop (8 GB), Ryzen 9 5900HX, 32 GB RAM, Windows 11;
  Inkling-2-Mini-UD-Q4_K_M (16.6 GB), 32K context, KV cache f16, thinking off, the settings Find the fastest settings
  chose (VRAM experts following the conversation, 6 threads): 5.4 GB in VRAM (20 of 24 layers' attention and the 384
  busiest experts), 13.5 GB in RAM; **12.2 tok/s** over a 350-token answer and 12.3 over 558 tokens. Three things
  stopped it there first, all fixed: loading failed (the GPU kept every loop layer's RAM experts for a long prompt at
  once, 7.9 GB of working memory; those layers' RAM experts are now computed by the CPU in prompts, 1.6 GB);
  "Keep the busiest experts in VRAM" did nothing (Unsloth's files count each pass over a loop layer as a layer, 48
  for 24, and the learned expert usage never matched); and a reply could run for minutes with nothing shown (text
  written straight after a block's start, without its tag; it's shown now) and no way to stop it (Stop now works
  while a reply shows nothing).
- **Setup: vision (mmproj) and draft (MTP) files are no longer listed as models.** They can't be chosen (each loads
  with its own model); a line under the list counts them.
- **Fixed: a model split by whole layers between VRAM and RAM stopped tierlm with Inkling 2** (a RAM layer's steps
  were pinned to the CPU, including views of what the GPU held). Other models never took such views; they place as
  before (`TIERLM_PIN_VIEWS=1` for the old way, to compare).
- **Known items:** Inkling 2 doesn't read images yet, and for its loop layers only the last pass counts toward the
  experts it learns are busiest; a dense model that doesn't quite fit (Qwen3.8-27B Q6_K at 256K on an RTX 5090: 3 of 64 layers in RAM) reads prompts
  at about 1,100 tok/s, where putting part of the context in RAM instead of weights would keep it near the 3,300 it
  reads at 128K, all in VRAM (next).
- For developers: `tierlm-attn-check` (ggml's attention told how much a query sees, and behind the mask, against the
  exact result on this build's GPU, with a query in every other head that a wrong gather would get wrong by its own
  size; and what each takes), `TIERLM_SPEC_TRACE=file` (a line per check: guesses, kept, how sure the draft block was,
  and where the check's time went), `TIERLM_PLAN_DIFF=1` (is a check's graph, laid out again, the graph the GPU
  recorded), `TIERLM_ROUTE_DUMP=file` (every step's expert picks), `TIERLM_MEM_PROBE=1` (what steps of each size need
  on the GPU), `tierlm-logits` takes `@file` for a long prompt.

### New in 0.9.3: much less context memory for Gemma and gpt-oss, guessing ahead with several connections, a log for problem reports

- **Sliding-window layers keep only their window.** Gemma 3 and 4, gpt-oss and Flint have layers that only ever read
  their last few hundred or thousand tokens, but kept the whole context for them. Each such layer now keeps a ring of
  the window plus 5,120 tokens per conversation. **Gemma 4 26B-A4B at 64K context: 2.60 GB of context memory**, where
  0.9.2 needed 14.8 GB, so it fits all in VRAM with plenty to spare: **177.8 tok/s** over a 2,902-token C++ program on an
  RTX 5090. **gpt-oss-20b, 16 replies at once at 32K each, now all in VRAM: 1,015.3 tok/s in all** (64.9 tok/s each);
  in 0.9.2, 12 at once didn't fit in VRAM and the model was split with RAM (296.9 tok/s in all). Checked against the
  whole-context cache with rings cut down to 48 tokens, including conversations cut back.
- **Guessing ahead with Connections above 1.** Speculative decoding was off whenever Connections was more than 1,
  so one person chatting alone lost it. Now a reply that starts with nobody else writing guesses ahead as with one
  connection, and hands over to shared steps when another reply starts. Qwen3.8-27B Q6_K on an RTX 5090, Connections 4,
  4 guesses: **97.4 tok/s** over a 5,860-token reply (about 60 in 0.9.2, with guessing ahead off).
- **Fixed: Gemma 4 with "Keep the busiest experts in VRAM"** stopped tierlm while loading (the 0.9.1 and 0.9.2 known
  issue): its per-expert scale was split like an expert's weights. Gemma 4 26B-A4B at 64K with a 12 GB VRAM limit:
  **84.8 tok/s** with the busiest experts in VRAM (1,584 of 3,840, 11.2 GB of VRAM), against 68.8 with 12 of 30 whole
  expert layers in VRAM.
- **A log for problem reports**: **start-tierlm-with-log.bat** starts tierlm with more detail in the window (the
  engines' own lines, each request, this PC's parts and drivers) and saves everything it shows to a file in the
  **logs** folder, written as it comes, so it keeps the last lines if tierlm stops suddenly. When tierlm stops on an
  error, its last line says why and where the log is. Both launchers have `DETAILED` and `SAVE_LOG` settings; on the
  command line `--detailed-log` and `--log-file auto`.
- **Clearer messages**: when tierlm stops during a load, Find the fastest settings or a benchmark, the page says so
  and what to do, instead of "network error".
- **Several at once** on the benchmark page runs inside tierlm, so 8 and more replies at once are measured (a browser
  opens at most 6 streams to one address).
- **The new look**: the app's default look matches [tierlm.com](https://tierlm.com), and sizes are in GB and MB
  everywhere, as on the site.
- **Fixed**: a reply's "VRAM experts did N% of the expert work" kept the previous load's number after a load
  without the busiest experts in VRAM; Nemotron 3.5 all in VRAM showed as split; models whose file names its packing
  tool's stand-in ("Hf Packed 6226") show their file name instead.

### New in 0.9.2: Get models fixed for unsloth's repos, a concurrency test, a code and security review

- **Fixed: Get models did nothing for many unsloth repos.** Repos with an importance-matrix file
  (`imatrix_unsloth.gguf`, unsloth/Qwen3.8-27B-GGUF among them) were read as "unknown architecture" and every Download
  button was disabled, without looking disabled. imatrix files are now left out of the list, and a file with no architecture
  no longer marks a repo as unsupported.
- **Several at once** on the benchmark page: 1, 2, 4… replies started together, up to the **Connections** setting, with
  the total writing speed, each reply's speed and the slowest, and the time to the first word; kept with the other runs.
- **A code and security review**, with everything found fixed:
  - A damaged or made-up model file is refused with an error instead of stopping tierlm: every setting is read with
    its type checked, the main sizes are range-checked, and the settings are checked against the weights' shapes.
    Measured by fuzzing under AddressSanitizer and UndefinedBehaviorSanitizer: of 396 deliberately broken files,
    0.9.1 crashed, hung or tripped a sanitizer on 190, 0.9.2 on none; checked against the headers of 14 real models, which all load as before.
  - Two data races in the server's status answers (found with ThreadSanitizer), a model-file leak on a failed load,
    and three overflows with absurd context sizes.
  - Get models checks file names more strictly (no `..`, no Windows device names such as `CON` or `NUL`).
  - ggml's GGUF reader now checks a file's type numbers before using them (change 5 in
    [docs/GGML_CHANGES.md](https://github.com/EHTi-Chad/tierlm/blob/v0.9.12/docs/GGML_CHANGES.md)).
  - A model whose layers are all sliding-window (or none are) no longer stops while it runs.
  - The security checks (82: path escapes, cross-site requests, DNS rebinding, remote settings, the API key) all
    pass; the test suite passes under the sanitizers.
- **Known issue** (also in 0.9.1, fixed in 0.9.3): Find the fastest settings can stop tierlm with Gemma 4 26B-A4B at a
  long context when it tries the busiest experts in VRAM. Gemma 3 and 4 also keep the whole context for their
  sliding-window layers (14.8 GB at 64K for the 26B-A4B; 2.60 GB in 0.9.3).

### New in 0.9.1: long prompts up to 9× faster with experts in RAM, Gemma 3 and Gemma 4, a benchmark page

- **Long prompts with experts in RAM** (NVIDIA): the RAM weights now go in pinned memory and stay in a layout the GPU
  can read, so the GPU reads long prompts instead of the CPU; on a card of 24 GB or more the RAM experts stream into
  VRAM on a second GPU queue while the layer before computes; Flash-Next's sparse-attention masks are worked out on the
  GPU; the prompt batch size picks itself (**Auto**). On an RTX 5090 (Ryzen 9 9950X3D, 64 GB DDR5-6000), 64K context,
  32K-token prompt: **Qwen3.8 Flash-Next UD-IQ3_XXS** (30 GB of experts in RAM) 460 → 2,201 tok/s, 16K 507 → 2,260;
  **gpt-oss-120b MXFP4** (38 GB of experts in RAM) 235 → 2,149 tok/s. Writing speed is about the same (Flash-Next 47-67
  tok/s, gpt-oss 39-40 against 41). Details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#long-prompts-with-experts-in-ram-091).
- **Gemma 3 and Gemma 4** (text): checked against Hugging Face's own code on tiny test models (all four Gemma 4 layouts),
  with Gemma 4's chat format, its thinking switch and its own tool-call format (prompts identical to Gemma 4's chat
  template, character for character). On the RTX 5090, all in VRAM, 4K context: gemma-3-12b-it Q4_K_M about 125 tok/s,
  gemma-4-E4B-it Q4_K_M 215-247, gemma-4-26B-A4B-it UD-Q4_K_M 183-193. Images and audio aren't read yet.
- **Benchmark page** (`/bench`, the Benchmark button): prompt reading at 512 to 32K tokens (from scratch and cached),
  first word, writing speed by reply length, guessing ahead on and off, and 30 fixed questions (GSM8K, MMLU,
  ARC-Challenge, HumanEval, IFEval), with charts; runs are kept on the PC.
- **DeepSeek V4**: its hyper-connections run on the GPU with fused ggml ops, instead of a CPU step twice a layer.
- **Chats: Select…** deletes several at once. **Fixed**: tool calls an app sent with their arguments as a JSON object
  (not a string) lost those arguments in the conversation; Copy specs' one-line result gives the prompt and reply
  lengths.

### New in 0.9.0: guessing ahead for MoE models with no draft layer, DeepSeek V4 Flash, settings that stay found

- **Speculative decoding without a draft layer** (mixture-of-experts models with part of their experts in RAM): the
  model guesses the next few words using only its experts that are in VRAM, which keeps each guess on the GPU, then
  checks them all in one pass with all its experts, so the answers are exactly the ones it would give anyway.
  **Speculative decoding** on the setup screen now works for these models (4 guesses by default; 4 to 6 usually do
  best), and **Find the fastest settings** tries it. On an RTX 5090 (Ryzen 9 9950X3D, 64 GB DDR5-6000):
  gpt-oss-120b MXFP4, busiest experts in VRAM, 32K context, 12 threads: 84.7 → 100.4 tok/s with 6 guesses;
  Qwen3.6-35B-A3B Q4_K_M held to 8 GB of VRAM (`--vram-limit 8000`, an 8 GB card's share), the same, with VRAM experts
  learned on that kind of reply (they did 77% of the expert work): 72.4 → 100.1. The gain depends on how much of the
  work the VRAM experts do: with experts learned from other chats (36% of this reply's work) the same reply ran at 63
  tok/s with 4 guesses. On DeepSeek V4 Flash, whose experts are mostly in RAM, every guess setting was slower.
  Not for Qwen3.8 Flash-Next (it has its own draft file) or Nemotron.
- **DeepSeek V4 Flash** (`deepseek4`), early: its hyper-connections, its attention (a sliding window plus two kinds of
  compressed memory, with an indexer that picks the parts each word reads) and its hash-routed first layers, checked
  against Hugging Face's own code on a tiny test model, on the CPU and on CUDA. Unsloth's UD-IQ3_XXS (about 96 GB) on
  an RTX 5090 with 64 GB RAM and the SSD tier: 13.1 tok/s in Find the fastest settings (VRAM experts following the
  conversation, 16 threads, no guessing), 9.6 to 10.8 in chats; right answers and working code. Tool calls in its own
  format aren't read yet.
- **Find the fastest settings, once per model**: the setup screen now says, next to **Load and start chatting**, that
  it uses the settings found for that model (when, and how fast), and warns when they were found on other hardware or
  with another tierlm. It loads the model one time fewer (the busiest and the following VRAM experts are measured from
  one load: about 4 minutes saved on a model the size of Flash-Next), and says its tok/s comes from three short test
  questions: a chat runs faster or slower depending on what's written.
- **Copy specs**: **Model info** and the benchmark result copy this PC (OS, CPU, RAM, graphics cards, NVIDIA driver
  and CUDA), the model and its quant, what ran in VRAM, RAM and on the SSD, the settings and the latest speeds, as one
  line, a table (Markdown, for Reddit and GitHub) or JSON. Also `GET /api/specs`.
- **Moonlight and other Kimi-tokenizer files** converted before the tokenizer had its own name now split text the way
  the model expects. **A tool call in a chat with no folder on** now says so, with the folder a click away.
  `--no-web`: the address shows a status page instead of nothing.

### New in 0.8.9: put the model away when idle, an easier console file, fixes

- **Put the model away when idle**: after the minutes you choose with nothing to do, tierlm ejects the model so its
  VRAM and RAM are free for games and other programs, and the next message (the page or an app) loads it again with
  the same settings. Off by default: **Settings**, **Put the model away**, or `--idle-eject MIN`. Measured on an RTX
  5090 with Qwen3.6-35B-A3B Q4_K_M: VRAM used went from 22.8 GB to 1.9 GB, and the next request loaded it in 11.5 s
  and answered word for word as before.
- **`start-tierlm-console.bat`, easier**: every setting in one block, each explained, with example setups (just this
  PC; a server for other PCs' browsers or apps; both), and the chat page left on by default (it costs nothing until
  someone opens it). Running
  `tierlm-server` with your own flags, on Windows or Linux (with a systemd unit), is in
  [docs/CONSOLE.md](docs/CONSOLE.md).
- **Find the fastest settings** measures the VRAM experts that follow the conversation after a warm-up answer, as a
  chat's later replies run: Qwen3.8 Flash-Next Q4_K_M on an RTX 5090, 64K context: 64.1 → 70.7 tok/s for the setting
  it picks, closer to the 80 a chat's second reply gets.
- **Fixes**: 0.8.8 kept up to one expert tensor of RAM (about 0.8 GB for Flash-Next Q4_K_M) after loading a model
  with experts split between VRAM and RAM; it's freed again. A big model's first load after a restart could fail with
  "cannot map … for the SSD tier" (Windows error 1450, while Windows grows its page file); tierlm now tries again for
  a few seconds, and the message says Windows' reason.

### New in 0.8.8: run it from the console, gpt-oss-120b twice as fast, Nemotron 3.5

| Measured on one RTX 5090 (32 GB) with 64 GB of RAM | before | **0.8.8** |
|---|---|---|
| gpt-oss-120b MXFP4 (59 GiB), 32K context: a 1,200-token C program | 45 tok/s (experts in RAM) | **83-86 tok/s** (its busiest experts in VRAM) |
| Qwen3.8 Flash-Next UD-IQ3_XXS (77.9 GiB), started from `start-tierlm-console.bat`: a 3,000-token C# program | 94.8 tok/s (0.8.7, a 9,199-token reply in the app's chat) | **113-121 tok/s** |
| NVIDIA Nemotron 3.5 Bolt 74B-A9B (22 GB file), all in VRAM | not supported | **137-147 tok/s**; 74-84 with 12 GB of VRAM used and its experts in RAM |
| Open WebUI, a new chat: tokens sent before your first word | 16,525 (its built-in tools) | **14** with them left out; tierlm now says so in the app |

**No browser needed**: put your model and its settings at the top of `start-tierlm-console.bat` and double-click
it, or give them as flags (`tierlm-server.exe model.gguf --ctx 65536 --experts follow --guesses 4 --no-web`).
tierlm loads the model and serves the API for Open WebUI, SillyTavern or a coding agent; `--saved` starts from what
Find the fastest settings found on the page. The guide, with this step by step: **[docs/CONSOLE.md](docs/CONSOLE.md)**.

### New in 0.8.7: the same PC, the same models, much faster

| Measured in the app's chat | before | **0.8.7** |
|---|---|---|
| Qwen3.8 Flash-Next Q4_K_M, the 120 GB model, on one RTX 5090 (32 GB): a 6,155-token C++ program | 40.2 tok/s (0.8.3) | **80.3 tok/s** (88.8 in Find the fastest settings) |
| Qwen3.8 Flash-Next UD-IQ3_XXS (4 files, 77.9 GiB) on the same card: a 9,199-token C# program | 54-76 tok/s (0.8.5) | **94.8 tok/s** |
| gpt-oss-120b MXFP4 (59 GiB) on the same card: a 5,218-token C program | 38.5 tok/s (0.7.0, 64K context) | **44.1 tok/s** (32K context; 47.5 in Find the fastest settings) |
| Qwen3.6-35B-A3B (17 GB) on an 8 GB laptop RTX 3070: code, contract law, science and a story | 35.6 tok/s (0.8.3) | **44.0 tok/s** |
| The wait for the first word of a short message, experts in RAM (RTX 5090) | 1.4 s (0.8.6) | **0.3 s** |
| A coding agent's 2,474-token instructions at the start of every session (RTX 5090) | 7.5 s (0.8.6) | **0.2 s**, loaded from the SSD, also after a restart |

0.8.7 keeps its guessing work ready, lets the experts in VRAM follow the conversation, stops copying experts to
the GPU to read a short prompt, and saves a conversation's opening on the SSD. RTX 5090 (32 GB), Ryzen 9 9950X3D,
64 GB DDR5-6000, NVMe; the laptop is an RTX 3070 Laptop (8 GB), Ryzen 9 5900HX, 32 GB. Every setting is in the
[spotlight below](#spotlight-qwen38-flash-next-on-one-rtx-5090) and on [tierlm.com/performance](https://tierlm.com/performance/#v087).

### At a glance

| | |
|---|---|
| **Guesses ahead** | Qwen3.8 Flash-Next UD-IQ3_XXS (77.9 GiB) at **113-121 tok/s** on one RTX 5090 with its own draft file, started from the console ([step by step](docs/CONSOLE.md#step-by-step-qwen38-flash-next-on-one-rtx-5090)) |
| **Bigger than your RAM** | Qwen3.8 Flash-Next (120 GB) at **80.3 tok/s** on one RTX 5090 (32 GB) with 64 GB of RAM: the SSD tier reads the rarely used parts from an NVMe drive as each word needs them |
| **Bigger than your GPU** | gpt-oss-120b (59 GB) at **83-86 tok/s** on one RTX 5090 (32 GB); Qwen3-Coder-Next 80B at **63.8 tok/s** on the same card; Qwen3.6-35B-A3B (17 GB) at **44 tok/s** on an 8 GB laptop RTX 3070 |
| **Reads images** | screenshots, photos, scanned and handwritten pages, with Qwen3.5 / 3.6: a 4K screenshot read in **0.65 s** on an RTX 5090, a full-screen one in **2.7 s** on the laptop |
| **Works on your projects** | the model lists, reads and searches a folder and proposes changes you see side by side and approve, one by one; each chat keeps its own folder |
| **Never hits a wall** | chats are saved as readable files; when a conversation fills the context, the oldest messages are archived and looked back at when they matter |
| **Serves your apps** | from the page or the console, no browser needed; OpenAI-compatible API with tool calling and images, an embedding model alongside, a queue, and several replies at once: **4 at once, 364 tok/s in all** on one RTX 5090 |
| **Tunes itself** | Find the fastest settings measures your PC (split, threads, guessing, connections) and keeps the fastest; once per model, remembered for every later load |

### Spotlight: Qwen3.8 Flash-Next on one RTX 5090

Qwen3.8 Flash-Next is a 512-expert model (120 GB at 4 bits; this is unsloth's smaller 3-bit build). tierlm runs it on one 32 GB card:
attention, the context, the draft block and the 11,115 busiest experts in VRAM, the other experts in RAM, and its
29 GB n-gram table on an NVMe drive. Unsloth's draft file guesses ahead; the model checks the guesses in one pass and
keeps those it agrees with, so every reply is its own.

| tierlm 0.8.5 / 0.8.6, Qwen3.8-Flash-Next UD-IQ3_XXS | tok/s |
|---|---|
| No guessing, four 500-token answers at temperature 0 | 59-66 |
| **4 guesses per check**, the same answers (3.1-3.7 words per check) | **73-91**, most 81-89 |
| A 500-token story at temperature 0.7, no guessing | about 55 |
| The same story, 4 guesses with speculative sampling | **63** |
| Two of the answers at temperature 0.7, 4 guesses | **87 and 90** |
| **Find the fastest settings**, as the app runs it in 0.8.6 (6 minutes; it picks the VRAM experts following the conversation and 4 guesses) | **78.8** (best without guessing in the same run: 40.7) |

| tierlm 0.8.7, in the app's chat (temperature 0.7, repeat penalty 1.1) | tok/s |
|---|---|
| UD-IQ3_XXS (4 files, 77.9 GiB), 4 guesses: a 9,199-token C# program (4.1 words per check, 77% of guesses kept, VRAM experts doing 92% of the expert work) | **94.8** |
| The 4-bit build, Q4_K_M (120 GB; its n-gram table and 4.59 GiB of experts read from the SSD): **Find the fastest settings** (VRAM experts following the conversation, 2 guesses; 48.1 without guessing) | **88.8** |
| Q4_K_M, 2 guesses: a 6,155-token C++ program (92% of guesses kept, VRAM experts doing 87% of the expert work) | **80.3** |

0.8.7 keeps the guessing work plans ready, puts the draft block's experts in VRAM first and lets the VRAM experts
follow the conversation; the same PC and files as below, 64K context, 12 CPU threads, measured on a 0.8.7
development build (the same code).

![Find the fastest settings on the 120 GB Qwen3.8 Flash-Next Q4_K_M: 88.8 tok/s](docs/images/flash-next-0.8.7-q4-fastest.png)

![The 120 GB model writing a 6,155-token C++ program at 80.3 tok/s](docs/images/flash-next-0.8.7-q4-speed.png)

![The details under that reply: guesses kept, VRAM experts' share, first word](docs/images/flash-next-0.8.7-q4-lines.png)

![The UD-IQ3_XXS build writing a 9,199-token C# program at 94.8 tok/s](docs/images/flash-next-0.8.7-iq3-lines.png)

**Every setting** (the 0.8.5 / 0.8.6 table). RTX 5090 (32 GB), Ryzen 9 9950X3D, 64 GB DDR5-6000, Windows 11, an NVMe drive for the SSD tier;
tierlm 0.8.5 with its CUDA 12.9 engine. Qwen3.8-Flash-Next UD-IQ3_XXS from unsloth (4 files) with
`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` in the same folder. Experts in RAM with the busiest in VRAM, 12 CPU threads,
64K context with 16-bit context memory, flash attention, prompt batch 256, thinking off; for the answers at
temperature 0 the draft block's experts were also in VRAM (`TIERLM_MTP_VRAM=1`). Sampling at 0.7: top-k 40, top-p
0.9, min-p 0.05. Find the fastest settings measured with the chat's settings (temperature 0.7, repeat penalty 1.1).
The questions: C++ templates, black holes, Ontario contract law, sourdough bread; the story: a lighthouse keeper.

**To get the same:** put the model and its `mtp-` file in one folder, pick it in tierlm, turn on Speculative
decoding and press Find the fastest settings.

**[Inside the engine (PDF)](docs/tierlm-0.6.0-inside-the-engine.pdf)** walks through what tierlm's C++ does, step by
step, with diagrams, code and an honest comparison with llama.cpp. New user? Start with
**[Getting started](docs/GETTING_STARTED.md)**.

> **Status: early.** VRAM, RAM and SSD tiering works, down to individual experts. Not every model
> family is supported yet. See [Supported models](#supported-models) and the [roadmap](#roadmap).

## Why

Local AI apps are usually built around the graphics card: a model that fits in VRAM runs well, and anything bigger
is cut wherever VRAM runs out. But not every part of a model is equal. Attention, the router and the context are
used for every word; in a mixture-of-experts model, most experts sit idle most of the time. VRAM is fast but small,
RAM is big but several times slower, and an SSD is bigger again. **Speed comes from putting the busiest parts in the
fastest memory**, and that is what tierlm is built around (the tiering idea was inspired by
[Strata](https://github.com/Niko1221/Strata); tierlm shares no code with it):

| Memory | What tierlm puts there | Why |
|---|---|---|
| **VRAM** (GPU) | Attention, the router and the context (KV cache) of every layer, then as many experts or layers as fit | Used for every word, and the GPU reads its memory fastest |
| **System RAM** (CPU) | The rest: experts of an MoE model, or part of a dense one's feed-forward layers | Needed less often; the CPU works on them with the best instructions it has (AVX2, AVX-512) |
| **SSD** (NVMe) | Rarely used experts and lookup tables, read as each word needs them | For models bigger than VRAM and RAM together: Qwen3.8 Flash-Next (120 GB) runs at 37 tok/s on a 32 GB GPU with 64 GB of RAM |

It makes a large difference: the 17 GB Qwen3.6-35B-A3B on an 8 GB laptop GPU runs at 13 tok/s split by whole layers,
33 tok/s with attention and context in VRAM and only the experts in RAM, and 35 tok/s with speculative decoding.

How tierlm keeps it fast, at any size:

- **Size is about memory.** Any model that fits in VRAM plus RAM runs without touching the drive (about 10 GB is needed for
  Windows, the context and working memory). With the **SSD tier** on, bigger models run too: the parts used least
  stay on an NVMe drive and are read as each word needs them.
- **Each part goes where it's fastest.** For mixture-of-experts models, attention and the context stay on the GPU and
  only the experts go to RAM, so the CPU reads just the few experts each token picks; dense models are split by whole
  layers. tierlm picks the split itself.
- **More than one token per read.** When part of a model is in RAM, speed is set by how fast RAM can be read.
  Speculative decoding gets several tokens out of each read, and the CPU work uses the best instruction set the
  processor has (AVX2, AVX-512).

| Graphics card | System RAM | SSD tier | Model size | For example | Measured |
|---|---|---|---|---|---|
| 8 GB | 32 GB | off | 30 GB | Qwen3.6-35B-A3B at 3 or 4 bits | **31-49 tok/s** (laptop RTX 3070, Q3_K_XL, by subject) |
| 8 GB | 64 GB | off | 60 GB | Qwen3.6-35B-A3B at 8 bits | estimate |
| 16 GB | 64 GB | off | 70 GB | Qwen3-Coder-Next 80B-A3B at 4 to 5 bits | estimate |
| 24 GB | 64 GB | off | 75 GB | Llama 3.3 70B at 6 bits | estimate |
| 32 GB | 64 GB | off | 85 GB | gpt-oss-120b (MXFP4, 59 GiB) | **44-47 tok/s** (RTX 5090, 32K context) |
| 32 GB | 64 GB | on (NVMe) | 120 GB | Qwen3.8 Flash-Next at 4 bits | **80-89 tok/s** (RTX 5090; Q4_K_M with its draft file, its n-gram table and 4.59 GiB of experts on the SSD) |
| 32 GB | 128 GB | on (NVMe) | 220 GB | Qwen3.5-397B-A17B at 4 bits (about 70 GB of it on the SSD) | not yet |
| 32 GB | 128 GB | on (2 TB NVMe) | 400 GB | DeepSeek V3 / R1 at 4 bits (early support) | not yet |
| 32 GB | 256 GB | on (2 TB NVMe) | 600 GB | Kimi K2 at 4 bits (early support) | not yet |

Without the SSD tier, a model fits when it's smaller than VRAM plus RAM, less about 10 GB; the rows marked estimate
follow that rule but haven't been run. The biggest rows need the SSD tier and haven't been run yet, so how fast they
are is still to be measured. With the SSD tier, the limit is the drive, and the speed depends on how often the parts on it are needed: it
works best for parts that are big but rarely read (Flash-Next keeps its 29 GB n-gram table there and reads a few rows
per word; a mixture-of-experts model keeps its least-used experts there). The more of a model sits on the SSD, the
more each word waits on the drive, so the biggest rows trade speed for size.

Mixture-of-experts models (A3B, A10B...) stay fast with most of the model in RAM: Qwen3.6-35B-A3B (17 GB) runs at
33 tok/s on an 8 GB laptop RTX 3070. Dense models are slower once they spill into RAM, which is where speculative
decoding helps most.

## Features

### Speed: every part in the right memory

- **Tier loader**: a model that doesn't fit in VRAM is split automatically. Mixture-of-experts models keep attention,
  the router and the context in VRAM and put the experts in RAM, so the CPU reads only the few experts each word
  picks; dense models keep attention in VRAM and put part of their feed-forward layers in RAM.
- **Hot experts**: tierlm learns which experts each model actually uses as you chat and can keep exactly those in
  VRAM; optionally they **follow the conversation**, a few swapped in per word.
- **Speculative decoding**: the model's own draft layer (MTP, in Qwen3.5 / 3.6 / 3.8, Qwen3-Next and Qwen3.8 Flash-Next) guesses ahead
  and the model checks several guesses in one pass; **prompt lookup** guesses text the reply repeats (code, edits)
  for every model. Same answers, more tokens per read of the weights.
- **CUDA graphs** on NVIDIA (each token's GPU work replayed with one launch: about 50% faster on a laptop RTX 3070),
  **flash attention**, an **8-bit or 4-bit KV cache**, and a CPU engine for every x86 generation up to AVX-512 and
  AMX, chosen at start-up.
- **Several GPUs** as extra VRAM tiers; **Find the fastest settings** also measures the best card alone, since a much
  slower second card can cost more than its memory brings.
- **Find the fastest settings**: one click measures, the way a real chat runs, each split, the CPU threads, how far
  ahead to guess and how many replies at once your PC can keep fast, lists every setting of each test, and keeps
  the fastest for that model.

### The workspace: the model works on your project

Choose a folder for a chat (**+** → **Work in a folder…**, or Settings) and the model gets tools for it:

- **List, read and search** the folder's files (subfolders too; large files a part at a time; build folders such as
  `.git` and `node_modules` skipped).
- **Propose changes**, a whole new file or an edit of part of one. Each opens in the **preview pane** beside the chat:
  the whole file before and after, side by side, with unchanged stretches folded, and **Apply change** / **Skip**.
  Nothing is written until you apply it, and not at all if the file changed since the model read it.
- Each step shows as a small card in the chat; click a file name to open it in the preview. The model keeps going,
  tool after tool, until it has answered.
- **Each chat keeps its own folder**: switching chats switches folders, a new chat starts without one, and the **+**
  menu lists your recent folders. Nothing runs, and nothing outside the folder is touched.
- Works with every model that can call tools, including ones that write their settings loosely (`"recursive": "true"`).

### Reading images

- Qwen3.5 / 3.6 with their `mmproj` vision file (LM Studio and Hugging Face put it next to the model) read
  **screenshots, photos, scanned and handwritten documents**: attach, drag or paste an image into the chat, or send it
  through the API the way OpenAI's apps do, so document tools built for LM Studio work as they are.
- The vision encoder is tierlm's own, checked against Hugging Face's Qwen code to the sixth decimal. When the model
  fills the GPU, the image reader stays in RAM and the GPU still does the heavy work: **2.7 s** instead of 67 s on the
  CPU for a full-screen screenshot on a laptop RTX 3070.
- **Image detail** trades detail for speed (High for small text, Low for a quick look); the same image sent again
  with each turn is read once.

### Chats that keep everything

- **Chats are files**: every chat is a folder with `chat.md`, the whole conversation as a readable file (open it in
  Notepad, VS Code or Obsidian), its images, and copies of the files you attached; links to them work.
- **No dead end when the context fills**: **Keep going** archives the oldest messages. They stay in the chat and its
  file, and for each new message tierlm looks back at the archive and gives the model the passages that relate to it
  (by meaning with an embedding model, else by keywords). An optional summary of the archive stays in the model's
  mind. A warning bar shows when the context is nearly full.
- **Conversations stay cached**: up to 8 recent conversations are kept in RAM, so switching between chats, or a coding
  agent's side requests, don't make the model read everything again (45 s down to 4.5 s in an opencode-like test).

### Serving other apps

- **From the command line, no page or browser**: `tierlm-server model.gguf --ctx 32768 --experts follow --guesses 2
  --no-web` on Windows or Linux, every load setting a flag, `--saved` for what the page found, or the
  `start-tierlm-console.bat` file with ready-made setups ([docs/CONSOLE.md](docs/CONSOLE.md)).
- **OpenAI-compatible API** (`/v1/models`, `/v1/chat/completions` streamed or not, with **tool calling** and
  **images**, `/v1/embeddings`): Open WebUI, Continue, LibreChat, opencode, Cline and anything built on the
  OpenAI SDK can use tierlm. **Allow other devices** and an optional API key control who can connect; ready-made
  settings for common apps are one click away.
- **Two models at once**: an **embedding model** stays loaded beside the chat model for search and document
  comparison; **nomic-embed-text downloads in one click**, checked against Hugging Face's checksum, into
  tierlm's own models folder (since 0.8.8 tierlm doesn't use LM Studio's copy).
- **Several people or apps at once**: requests wait in line, first come first served, and the chat shows your place.
  With **Connections** above one, that many replies are written at once in the same model steps (the weights read
  once for all of them); Find the fastest settings recommends the most your PC keeps above a speed floor. On an RTX
  5090 with Qwen3.6-35B-A3B Q4_K_M: one reply 177 tok/s; **4 at once 364 tok/s in all**, about 90 tok/s each.

### The page

- Streaming chat with Markdown, maths, code with copy and **Open**, and the **preview pane** (files, changes, code,
  images, HTML pages, in tabs).
- A side menu with speed and context at the top (still on the icon strip when the menu is collapsed), settings and
  system-prompt presets, the API panel, a console showing what the engine is doing, **Model info** with memory and an
  explained map of which experts are working, saved chats, and a one-click benchmark. Light, dark or automatic theme.
- A **setup screen** that finds every GPU and the CPU, lists your GGUF models (LM Studio's folder too, split
  multi-part files as one), shows where each part of a model will go before you load it, and remembers settings per
  model.

### Built and checked from scratch

- Own **GGUF reader and model map**, **placement planner**, **tokenizers** (byte-level BPE with GPT-2, Llama 3 and
  Qwen splitting, SentencePiece, WordPiece) matching Hugging Face's exactly, and a **model graph per family**.
- Every family, the vision encoder and every split are checked against independent references (NumPy versions of
  each architecture, Hugging Face's own Qwen code for images), including split between GPUs and RAM. See
  [Verification](docs/ARCHITECTURE.md#verification).

## Benchmarks

The best results so far, each measured in a normal chat unless noted (details below):

| PC | Model | Where it lives | Speed |
|---|---|---|---|
| RTX 5090 (32 GB), 64 GB RAM | gpt-oss-20b (MXFP4) | all in VRAM | **270 tok/s** |
| RTX 5090 (32 GB), 64 GB RAM | Qwen3.6-35B-A3B Q4_K_M (21 GB), reading images | all in VRAM | **170 tok/s**; a 4K screenshot (3837 x 2150) read in **0.65 s**, prompt read at 4,447 tok/s |
| RTX 5090 (32 GB), 64 GB RAM | gpt-oss-20b (MXFP4), 16 replies at once (Connections 16) | all in VRAM, 32K context each | **1,015.3 tok/s in all**, 64.9 tok/s each (benchmark page, 512-token replies, 0.9.3) |
| RTX 5090 (32 GB), 64 GB RAM | gpt-oss-20b (MXFP4), 4 replies at once (Connections 4) | all in VRAM, 32K context each | **613.4 tok/s in all**, 154.3 tok/s each (benchmark page, 512-token replies, 0.9.2) |
| RTX 5090 (32 GB), 64 GB RAM | Qwen3.6-35B-A3B Q4_K_M, 4 replies at once | all in VRAM, 32K context each | **356.7 tok/s in all**, 89.2 tok/s each (as above; 364 in Find the fastest settings) |
| RTX 5090 (32 GB), 64 GB RAM | Nemotron 3.5 Bolt 74B-A9B (NVIDIA's 24 GB GGUF, IQ2_XXS), 4 replies at once | all in VRAM, 32K context each | **275.4 tok/s in all**, 68.9 tok/s each (as above) |
| RTX 5090 (32 GB), 64 GB RAM | Qwen3.8-27B Q6_K (dense), 4 replies at once | all in VRAM, 32K context each, KV cache q8_0 | **166.6 tok/s in all**, 41.6 tok/s each, 2.8× one reply (as above) |
| RTX 5090 (32 GB), 64 GB RAM | Qwen3.6-35B-A3B Q8_0 (37 GB) | GPU + RAM, experts in RAM | **93.7 tok/s** |
| RTX 5090 (32 GB), 64 GB RAM | Qwen3-Coder-Next 80B-A3B Q4_K_M (45 GB) | GPU + RAM, busiest experts in VRAM | **63.8 tok/s** (Find the fastest settings) |
| RTX 5090 (32 GB), 64 GB RAM | Qwen3.8 Flash-Next UD-IQ3_XXS (77.9 GiB) with its MTP draft file | GPU + RAM + SSD, VRAM experts following the conversation, 4 guesses | **94.8 tok/s** (0.8.7) |
| RTX 5090 (32 GB), 64 GB RAM | Qwen3.8 Flash-Next Q4_K_M (120 GB) with its MTP draft file | GPU + RAM + SSD, VRAM experts following the conversation, 2 guesses | **80.3 tok/s**; 88.8 in Find the fastest settings (0.8.7) |
| RTX 5090 (32 GB), 64 GB RAM | gpt-oss-120b (59 GB) | GPU + RAM, the busiest experts in VRAM | **83-86 tok/s** at 32K context (0.8.8; 45 with its experts in RAM) |
| RTX 5090 (32 GB), 64 GB RAM | NVIDIA Nemotron 3.5 Bolt 74B-A9B (22 GB) | GPU | **137-147 tok/s** (0.8.8) |
| RTX 5090 (32 GB), 64 GB RAM | Gemma 4 26B-A4B UD-Q4_K_M | all in VRAM at 64K context (2.60 GB of context memory) | **177.8 tok/s** over a 2,902-token C++ program (0.9.3) |
| RTX 5090 (32 GB), 64 GB RAM | Gemma 4 26B-A4B UD-Q4_K_M, VRAM limit 12 GB | GPU + RAM, busiest experts in VRAM, 64K context | **84.8 tok/s** over a 2,772-token C++ program; 68.8 with whole expert layers in VRAM (0.9.3) |
| RTX 5090 (32 GB), 64 GB RAM | Qwen3.8-27B Q6_K (dense), Connections 4, one reply writing | all in VRAM at 32K context each, KV cache q8_0, 4 guesses | **97.4 tok/s** over a 5,860-token C++ program (0.9.3; about 60 in 0.9.2, guessing ahead off) |
| RTX 5090 (32 GB), 64 GB RAM | Qwen3.8-27B Q6_K (20.9 GiB, dense, bartowski) | all in VRAM at 64K context (KV cache f16), 4 guesses | **101.4 tok/s** over a 9,163-token C++ program (0.9.2) |
| RTX 5090 (32 GB), 64 GB RAM | Qwen3.8-27B Q8_0 (27.0 GiB, dense) | all in VRAM at 32K context, 3 guesses | **101.6 tok/s** over a 9,049-token C++ program; **68.6** at 64K context with 62 of 64 layers in VRAM (0.9.2) |
| RTX 5080 (16 GB), 32 GB RAM | Qwen3.8-27B UD-Q3_K_XL (12.2 GiB, dense) with its MTP draft file | GPU, 3 guesses | **63.5 tok/s** over a 7,786-token C++ program, 48K context (0.9.1) |
| RTX 5080 (16 GB), 32 GB RAM | Qwen3.6-35B-A3B Q6_K (27 GB) | GPU + RAM, experts in RAM | **65.2 tok/s** (Find the fastest settings) |
| RTX 3070 Laptop (8 GB), 32 GB RAM | Qwen3.5-9B | GPU (a sliver in RAM) | **59 tok/s**; a full-screen screenshot read in **2.7 s** |
| RTX 3070 Laptop (8 GB), 32 GB RAM | Qwen3.6-35B-A3B UD-Q3_K_XL (17 GB) | GPU + RAM, VRAM experts following the conversation, speculative decoding | **44.0 tok/s** across code, contract law, science and a story (0.8.7) |
| RTX 4060 Ti (8 GB), Ryzen 7 5800XT, 32 GB RAM (sent in by a tierlm user) | Qwen3.6-35B-A3B UD-Q4_K_M | experts in RAM (VRAM 5.8 GB / RAM 16.5 GB), 64K context, 6 threads | **42.6 tok/s**, prompt read at 129.3 tok/s (the built-in benchmark, 0.9.1) |
| RTX 4060 Ti (8 GB), Ryzen 7 5800XT, 32 GB RAM (sent in) | Qwen3-Coder-Next UD-IQ3_XXS (80B-A3B) | experts in RAM (VRAM 6.3 GB / RAM 22.3 GB), 16K context, 9 threads | **33.6 tok/s** (the built-in benchmark, 0.9.1); Find the fastest settings 35.8 with the VRAM experts following the conversation, against 23.3 with all experts in RAM |
| RTX 4060 Ti (8 GB), Ryzen 7 5800XT, 32 GB RAM (sent in) | Nemotron 3.5 Lightning 30B-A3B UD-Q4_K_M | experts in RAM (VRAM 4.8 GB / RAM 20.4 GB), 16K context, 6 threads | **28.0 tok/s**, prompt read at 145.6 tok/s (the built-in benchmark, 0.9.1) |
| RTX 4060 Ti (8 GB), Ryzen 7 5800XT, 32 GB RAM (sent in) | GLM-4.7-Flash Q4_K_M | experts in RAM (VRAM 6.0 GB / RAM 12.8 GB), 16K context, 4 threads | **38.3 tok/s**, prompt read at 284 tok/s (the built-in benchmark, 0.9.1); Find the fastest settings 40.8 |
| RTX 4060 Ti (8 GB), Ryzen 7 5800XT, 32 GB RAM (sent in) | Qwen3.8-27B Q4_K_M (dense) | whole layers in RAM (VRAM 6.0 GB / RAM 11.5 GB), 16K context, 9 threads, 3 guesses | **7.0 tok/s** (the built-in benchmark, 0.9.1); 2.9 without guessing ahead |

**gpt-oss-120b on one RTX 5090: a 59 GB model on a 32 GB card.** RTX 5090 (32 GB) + Ryzen 9 9950X3D, 64 GB
DDR5-6000, Windows 11, tierlm 0.7.0. gpt-oss-120b MXFP4 (2 files, 59.0 GiB), 64K context, CUDA:
attention, routers and the context in VRAM (25.0 GiB of the model), the experts that don't fit in RAM (34.0 GiB),
computed by the CPU. No second GPU. On 0.8.7 at 32K context the same file wrote a 5,218-token C program at
**44.1 tok/s** (47.5 in Find the fastest settings); on 0.8.8, with its busiest experts in VRAM, **83-86 tok/s**. The table and pictures below are 0.7.0.

| | Speed |
|---|---|
| **A normal chat** (a 2,338-token reply in 60.8 s, temperature 0.7, prompt lookup on) | **38.5 tok/s** |
| Find the fastest settings: experts in RAM, 16 CPU threads (the winner) | 40.3 tok/s |
| Find the fastest settings: whole layers in VRAM, the rest in RAM | 32.1 tok/s |

![gpt-oss-120b chatting at 38.5 tok/s on one RTX 5090](docs/images/gpt-oss-120b-rtx5090-chat.png)

![The setup screen: where the 59 GB model goes, and Find the fastest settings](docs/images/gpt-oss-120b-rtx5090-setup.png)

**Qwen3-Coder-Next 80B-A3B (Q4_K_M, 45 GB) on the same PC (0.7.0)**, 256K context, measured by **Find the fastest
settings**, with an RTX 2070 Super (8 GB) added as a second card:

| Split mode | Generation |
|---|---|
| Whole layers, both cards | 32.4 tok/s |
| Experts in RAM, both cards | 44.4 tok/s |
| Experts in RAM, RTX 5090 alone | 60.5 tok/s |
| **Experts in RAM, busiest experts in VRAM, RTX 5090 alone** | **63.8 tok/s** |
| Experts in RAM, VRAM experts following the conversation, RTX 5090 alone | 57.0 tok/s |

The much slower second card cost more than its 8 GB brought, and keeping the busiest experts in VRAM (which works with
one card for now) is what wins here, so tierlm picks the 5090 alone. With 128K context (3 GB less KV cache, more VRAM
for experts) it measured 66.7 tok/s.

**RTX 5090 (32 GB) + Ryzen 9 9950X3D, 64 GB DDR5, Windows 11 (0.5.1):** Qwen3.6-35B-A3B Q8_0 (lmstudio-community,
37 GB file, 34.4 GiB), 32K context, CUDA, attention in VRAM and experts split between VRAM and RAM:

| | Speed |
|---|---|
| A normal chat (an 813-token reply, temperature 0.7) | **93.7 tok/s** |
| Benchmark (answers two questions the way a chat does) | 95.9 tok/s |
| Reading the prompt | 648.8 tok/s |

**RTX 5080 (16 GB) + Ryzen 7 9800X3D, 32 GB DDR5-6000, Windows 11 (0.5.0):** Qwen3.6-35B-A3B Q6_K (27 GB file),
32K context, measured by **Find the fastest settings**:

| Split mode | Generation |
|---|---|
| Whole layers | 37.0 tok/s |
| **Experts in RAM** | **65.2 tok/s** |
| Experts in RAM, busiest experts in VRAM | 61.9 tok/s |

In a normal chat (a 900-token reply at temperature 0.7) it ran at 55.6 tok/s. This file has no draft layer, so
speculative decoding wasn't used.

**RTX 3070 Laptop (8 GB) + Ryzen 9 5900HX, Windows 11:**

| Model | Where it runs | Generation |
|---|---|---|
| Llama 3.2 1B Q4_K_M | VRAM, Vulkan | 230.7 tok/s |
| Llama 3.2 1B Q4_K_M | VRAM, CUDA | 198.1 tok/s |
| Qwen3-30B-A3B Q3_K_M (14.7 GB) | CPU only | 19.3 tok/s |
| Qwen3-30B-A3B Q3_K_M (14.7 GB) | 22 of 48 layers in VRAM, rest in RAM (CUDA) | **27.1 tok/s** |

**Speculative decoding**, same laptop. Qwen3.6-27B MTP Q4_K_M (Unsloth, dense, 17 GB), 16K context, 8-bit context
memory, 23 of 64 layers in VRAM and the rest in RAM (CUDA):

| Guesses per check | Generation |
|---|---|
| Off | 3.0 tok/s |
| 2 | 3.9 tok/s |
| **3 (the default)** | **5.3 tok/s** (2.6 tokens per check, 53% of guesses kept) |
| 4 | 4.1 tok/s |

A dense model with most of its weights in RAM is limited by how fast RAM can be read; checking several guessed
tokens per read makes it about 1.75× faster here, with the same answers. More guesses isn't always better: each extra
guess is less likely to be kept but still has to be checked.

**Mixture-of-experts on the same laptop.** Qwen3.6-35B-A3B MTP UD-Q3_K_XL (Unsloth, 17 GB), 16K context (CUDA),
measured by **Find the fastest settings** in 0.5.0 (short replies at temperature 0; since 0.5.1 it measures real chat
replies, which on this laptop come out about 27 tok/s with speculative decoding at temperature 0.7):

| Setting | Without CUDA graphs | 0.5.0 |
|---|---|---|
| Whole layers | 13.2 tok/s | 13.0 tok/s |
| Experts in RAM | 21.7 tok/s | **33.3 tok/s** |
| Experts in RAM, busiest experts in VRAM (hot experts) | 21.0 tok/s | 29.7 tok/s |
| Experts in RAM + speculative decoding, 1 guess per check | 27.5 tok/s | **35.3 tok/s** |
| Experts in RAM + speculative decoding, 2 guesses | 28.3 tok/s | 35.1 tok/s |

Keeping attention on the GPU and only the experts in RAM means the CPU reads just the 8 experts each token picks.
CUDA graphs cut the GPU's share of each token from about 22 ms, mostly spent launching small jobs, to a fraction of
that. Short guesses suit MoE models: every guess the model checks brings in its own experts from RAM. Back-to-back
runs on a laptop vary by 1–2 tok/s with temperature.

**Intel Arc 140V (integrated), Intel Core Ultra 7 258V:**

OLMoE-1B-7B-0924-Instruct, Q4_K_M (3.9 GiB), generation speed as context grows (`tierlm-bench`):

| Context | Intel Arc 140V, before | Intel Arc 140V, now | Gain |
|---|---|---|---|
| 64 tokens | 45.3 tok/s | **67.8 tok/s** | 1.5× |
| 512 | 35.4 | **43.0** | 1.2× |
| 1,024 | 11.8 | **33.7** | 2.9× |
| 2,048 | 12.9 | **22.4** | 1.7× |

"Before" is the first version (f32 KV cache, plain attention); "now" adds the f16 KV cache, flash attention
and reserved compute memory. Laptop: Intel Core Ultra 7 258V, 32 GB shared memory, Windows 11, Vulkan driver
101.8826. On the same laptop's CPU alone, tierlm generates about 40–46 tok/s at short context.

Long contexts get slower because every new token has to read the whole KV cache. OLMoE keeps separate keys and
values for all 16 attention heads (about 128 KB per token of context at f16), so a quantized KV cache is the
next lever for it.

## Try it (Windows)

On Linux? See [Build from source (Linux)](#build-from-source-linux) below: a few commands, and the same web page.

**tierlm's point is running models bigger than your GPU.** It fills GPU memory first, then puts the rest of the
model in system RAM, automatically. On a laptop RTX 3070 with 8 GB, the 14.7 GB Qwen3-30B-A3B runs at about
27 tokens/second.

**What you need**

- **Windows 10 or 11, 64-bit**, on any 64-bit Intel or AMD processor. tierlm picks the fastest code your CPU
  supports when it starts, from plain x86-64 up to AVX2, AVX-512 (Ryzen 7000/9000, Intel workstation chips) and AMX.
- **System RAM: at least 32 GB** to run models bigger than your GPU; **64 GB or more is recommended**. Models up
  to the size of GPU memory and RAM together, less about 8 GB for Windows and your other apps, run entirely from
  memory, which is fastest (the table below). Bigger ones run too, with the parts used least read from an SSD as
  needed, more slowly (the SSD tier: a 120 GB model on 32 GB of VRAM and 64 GB of RAM).
- **A graphics card:** an NVIDIA GeForce RTX 20, 30, 40 or 50 card with its current driver. Versions from 0.9.13 on need one;
  other cards, and PCs with none, run version 0.9.12.

| GPU memory | RAM | Biggest model all in memory, roughly |
|---|---|---|
| 8 GB | 32 GB | about 30 GB |
| 8 GB | 64 GB | about 60 GB |
| 16 GB | 64 GB | about 70 GB |
| 32 GB | 64 GB | about 85 GB |

Mixture-of-experts models (names with **A3B**, **A10B** and so on, such as Qwen3-30B-A3B or Qwen3.6-35B-A3B)
only use a small part of the model for each word, so they stay fast even when most of the model is in RAM.
These are the best fit for tierlm. Ordinary (dense) models also work, but slow down a lot once most of the
model is in RAM.

**Steps**

1. From [Releases](https://github.com/EHTi-Chad/tierlm/releases), download the zip for your graphics card and extract it:
   - **NVIDIA GeForce RTX 20, 30, 40 or 50:** `tierlm-<version>-windows.zip` of the newest release.
   - **AMD Radeon RX 6000, 7000 or 9000, or Ryzen AI Max:** `tierlm-0.9.12-windows-rocm.zip` (about 1 GB, beta) from
     [release 0.9.12](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.12), with AMD's ROCm engine.
   - **Intel Arc, an older AMD card, an older NVIDIA card (GTX, Tesla V100), or no graphics card:**
     `tierlm-0.9.12-windows-lite.zip` (about 20 MB) from the same 0.9.12 page, with the Vulkan engine.

   Versions from 0.9.13 on are for NVIDIA RTX cards only: AMD follows once the engine has run right on a real AMD card.
   Nothing else to install: your normal graphics driver is enough.
2. Get a model. tierlm uses **GGUF** files, the same ones LM Studio uses; if you already have LM Studio models,
   tierlm can use that folder directly. To download one, pick a size for your computer:
   - Bigger than your GPU, the real test: [`Qwen3-30B-A3B` Q3_K_M](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF/tree/main)
     (14.7 GB; needs 32 GB RAM with an 8 GB GPU)
   - The newest: [`Qwen3.6-35B-A3B`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) Q4_K_M (about 21 GB) or
     Q8_0 (for 64 GB RAM). The Q8_0 runs at about 94 tokens/second on an RTX 5090 with 64 GB RAM.
   - Just to check it works: [`Llama-3.2-1B-Instruct` Q4_K_M](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/tree/main) (0.8 GB)

   Put the file in tierlm's `models` folder, or leave it where it is and choose that folder in step 3.
3. Double-click `start-tierlm.bat`. Your browser opens at http://127.0.0.1:8040, where tierlm shows the
   hardware it found and the models in your folder (the **⋯** menu changes the folder). Pick a model and chat.

Step-by-step guide: **[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md)** or the [PDF guide](docs/tierlm-0.5.0-guide.pdf) · Problems: [docs/FAQ.md](docs/FAQ.md);
to send one in, start tierlm with `start-tierlm-with-log.bat` and attach the newest file from the `logs` folder

### Supported models

**In this version:** **Qwen4-35B-A3B, Qwen3.8 Flash-Next, NemoChonk, Qwen3.5 / 3.6 / 3.8, Qwen3-Next, Qwen3 (with and without experts), Qwen2 / 2.5, Llama 2 / 3, Mistral, OLMoE,
Gemma 3 and 4, gpt-oss, DeepSeek V2 / V3 / V4 Flash, GLM-4.7-Flash, Nemotron 3.5, Inkling 2 and SenseNova-Loop**, and embedding models
(BERT-style and Nomic). The table below is what 0.9.12 and earlier were tested with; Flint runs there only.

| Family | Tested on real weights |
|---|---|
| OLMoE | OLMoE-1B-7B-0924-Instruct |
| Qwen3, Qwen3 MoE | Qwen3-0.6B, Qwen3-30B-A3B |
| Llama 3.x | Llama-3.2-1B-Instruct |
| Llama 2 / Mistral 7B / TinyLlama (SentencePiece) | TinyLlama-1.1B-Chat |
| Mixtral, Qwen2/2.5 | model math verified, real weights not yet tested |
| Qwen3.5 / 3.6 / 3.8 dense (`qwen35`, hybrid Gated DeltaNet) | Qwen3.6-27B (Unsloth MTP Q4_K_M) on an RTX 3070 laptop, with speculative decoding; Qwen3.5-9B reading images (with its `mmproj` file) on the same laptop |
| Qwen3.5 / 3.6 MoE (`qwen35moe`, e.g. Qwen3.6-35B-A3B) | Qwen3.6-35B-A3B Q8_0 on an RTX 5090 |
| Qwen3-Next / Qwen3-Coder-Next (`qwen3next`, 80B-A3B) | model math verified, real weights not yet tested |
| Flint (`flint`: Flint 40B-A2.5B) | model math verified (sigmoid router, dense first layers, sinks, rotation only on sliding layers); tokenizer splitting and chat format pending the real files |
| gpt-oss (`gpt-oss`: gpt-oss-20b, gpt-oss-120b, HyperNova-60B, ...) | gpt-oss-120b MXFP4 on one RTX 5090 with 34 GB of it in RAM (38.5 tok/s in a chat), gpt-oss-20b on an RTX 5090 (about 270 tok/s); model math verified, including OpenAI's chat format and tools |
| DeepSeek V3 / R1 / V3.1, Kimi K2.x, Moonlight, DeepSeek V2 (`deepseek2`) | **early**: model math checked against Hugging Face's own code (multi-head latent attention, grouped routing with its choosing bias, YaRN), tokenizers checked against Hugging Face's; tested on the real Moonlight-16B-A3B (about 300 tok/s on an RTX 5090), the 600 GB-class ones not yet. They need the SSD tier |
| DeepSeek V4 Flash (`deepseek4`) | **early**: model math checked against Hugging Face's own code (hyper-connections, sliding-window and compressed attention with its indexer, hash-routed first layers) on the CPU and CUDA; tested on the real DeepSeek-V4-Flash UD-IQ3_XXS (about 96 GB) on an RTX 5090 with 64 GB RAM and the SSD tier: 9.6 to 10.8 tok/s in chats (since 0.9.0). Tool calls not yet |
| Gemma 3 (`gemma3`: gemma-3-1b ... 27b-it), text | **new in 0.9.1**: model math checked against Hugging Face's own code; gemma-3-12b-it Q4_K_M on an RTX 5090 |
| Gemma 4 (`gemma4`: E2B, E4B, 26B-A4B, 31B), text | **new in 0.9.1**: model math checked against Hugging Face's own code (all four layouts: shared caches, per-layer inputs, the 26B's experts), chat format with thinking on or off and its own tool calls; E4B Q4_K_M (210-250 tok/s) and 26B-A4B UD-Q4_K_M (180-190 tok/s) on an RTX 5090 (Ryzen 9 9950X3D, 64 GB DDR5), all in VRAM; the 31B not yet |
| Inkling 2 (`inkling2_loop`, and Unsloth's `inkling2` files), text | **early, since 0.9.4**: model math checked against Hugging Face's own code (the loop, attention over the depth, relative-position attention, both GGUF layouts, BF16 and NVFP4 experts with their scales); Unsloth's Inkling-2-Mini-UD-Q8_K_XL all in VRAM on an RTX 5090 (80.4 tok/s at 64K context, 0.9.5); its chat format with thinking on and off and its own tool calls; images not yet |
| SenseNova-Loop (`sensenova_loop`), text | **new in 0.9.5**: model math checked against SenseNova's own Hugging Face code (the loop, mHC's two streams, the MTP block); the official SenseNova-Loop-9B GGUF files: Q8_0 and BF16 on an RTX 5090, Q4_K_M on an RTX 3070 laptop, all in VRAM; images not yet |
| Qwen4-35B-A3B (`qwen4exp`) | **new in 0.9.8**: Unsloth's files (the stream mixers' joined weights, checked on a tiny test model against Hugging Face's code), its chat format with four reasoning efforts and tool calls checked against the template in the files, its MTP draft file and its vision file; UD-Q8_K_XL (62.3 GB) on an RTX 5090 with 64 GB RAM at 114.6 tok/s over a 7,456-token reply |
| Qwen3.8 Flash-Next (`qwen4exp`) | model math checked against Hugging Face's own code (hyper-connections, the n-gram embedding, sparse attention past 2,048 tokens, the MTP draft block), text only for now; the real 120 GB Q4_K_M with Unsloth's MTP file at 80.3 tok/s in a chat (88.8 in Find the fastest settings) on an RTX 5090 with 64 GB RAM, with its n-gram table on the SSD tier; UD-IQ3_XXS (77.9 GiB) at 94.8 tok/s on the same PC (Ryzen 9 9950X3D, 64 GB DDR5-6000, VRAM experts following the conversation, 4 guesses, temperature 0.7; 0.8.7) |

Embedding models (loaded next to a chat model): BERT-style (`bert`: bge, all-MiniLM, e5) and Nomic
(`nomic-bert`: nomic-embed-text v1, v1.5), model math and tokenizer verified; nomic-embed-text v1.5 runs on real weights.

Images: Qwen3.5 / 3.6 with their `mmproj` vision file (`qwen3vl_merger`), checked against Hugging Face's code and
tested with Qwen3.5-9B (RTX 3070 laptop) and Qwen3.6-35B-A3B (RTX 5090); Qwen3.8 Flash-Next and Qwen4-35B-A3B with
theirs (RTX 5090).

GLM-4.7-Flash files are DeepSeek V2's layout (`deepseek2`, above), with GLM's own chat format and tool calls (0.9.4).
Not yet: Phi, GLM-4.5 / 4.6 (`glm4moe`), MiniMax and others; Gemma's images and audio. Nemotron 3.5 (Mamba-2 and LatentMoE) is in since 0.8.8, checked on a tiny test model and on the real Bolt 74B-A9B file (RTX 5090, 137-147 tok/s). The setup screen says which
of your files are supported. Full list: [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md#supported-models).

## Build from source (Windows)

Full instructions, including Linux/WSL and common pitfalls, are in [docs/BUILD.md](docs/BUILD.md).

```bat
git clone https://github.com/EHTi-Chad/tierlm.git C:\dev\tierlm
cd /d C:\dev\tierlm
cmake -S . -B build -G Ninja -DTIERLM_CUDA=ON
cmake --build build
build\tierlm-devices.exe
build\tierlm-server.exe --models C:\models --port 8040
```

Then open http://127.0.0.1:8040. Run these from a Visual Studio Developer Command Prompt with the CUDA Toolkit
12.9 installed.

## Build from source (Linux)

tierlm builds and runs on Linux too (its tests run there). A ready-made Linux download is coming; until then, on
Ubuntu or Debian:

```bash
sudo apt install -y build-essential cmake git ninja-build
git clone https://github.com/EHTi-Chad/tierlm.git ~/tierlm
cd ~/tierlm
cmake -S . -B build -G Ninja -DTIERLM_CUDA=ON           # with the CUDA toolkit installed
cmake --build build
./build/tierlm-server --models ~/models --port 8040
```

Then open http://127.0.0.1:8040. Or start a model straight from the command line, for your own front end, a script
or a systemd service:
`./build/tierlm-server ~/models/model.gguf --ctx 32768 --experts follow --no-web` (every option:
[docs/CONSOLE.md](docs/CONSOLE.md#straight-from-the-command-line-windows-or-linux)). Details, CUDA versions and WSL notes: [docs/BUILD.md](docs/BUILD.md#linux-and-wsl).

## Tools

| Tool | What it does |
|---|---|
| `tierlm-server` | Web chat and live dashboard, plus a local HTTP API |
| `tierlm-run` | Generate text from a prompt on the command line |
| `tierlm-bench` | Measure generation speed at several context lengths |
| `tierlm-devices` | List the compute devices this build can use, and why a GPU is missing |
| `tierlm-inspect` | Summarise a GGUF model: size by role, experts, per-layer size |
| `tierlm-plan` | Dry-run the VRAM/RAM/SSD placement plan for a memory budget |
| `tierlm-kv` | Dump a GGUF file's metadata |
| `tierlm-embed`, `tierlm-vision` | An embedding from an embedding model; image words from a vision (`mmproj`) file |
| `tierlm-tok-test`, `tierlm-logits` | Test harnesses used by `tests/` |

Details and options: [docs/TOOLS.md](docs/TOOLS.md).

## Documentation

- **[docs/tierlm-0.6.0-inside-the-engine.pdf](docs/tierlm-0.6.0-inside-the-engine.pdf)**: what the engine does, part by part, with diagrams, code and a comparison with llama.cpp
- [docs/tierlm-0.5.0-guide.pdf](docs/tierlm-0.5.0-guide.pdf): the setup guide with every setting and test results
- [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md): download, run, and use tierlm (no programming needed)
- [skills/tierlm-setup](skills/tierlm-setup/SKILL.md): a skill for AI assistants (Claude, Codex, Copilot...), so
  yours can walk you through installing and setting up tierlm
- [docs/CONSOLE.md](docs/CONSOLE.md): running tierlm from the console, with no browser, for your own front end
- [docs/FAQ.md](docs/FAQ.md): questions and troubleshooting
- [docs/BUILD.md](docs/BUILD.md): building on Windows and Linux, GPU backends, making a release
- [docs/TOOLS.md](docs/TOOLS.md): every tool and option, environment variables, tests
- [docs/API.md](docs/API.md): the server's HTTP API and event stream
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how tierlm works, and design decisions
- [docs/NEW_ENGINE.md](docs/NEW_ENGINE.md): tierlm's own engine, and what it runs

## Roadmap

- [x] GGUF model map and placement planner (dry run)
- [x] Byte-level BPE tokenizer, exact match with Hugging Face
- [x] OLMoE forward pass, KV cache, flash attention, f16 cache
- [x] Device-independent backend (CPU, Vulkan, CUDA builds)
- [x] Web chat + live dashboard
- [x] Setup screen: automatic hardware placement, models folder, per-model settings
- [x] Architecture layer: Llama 2/3, Mistral, Mixtral, Qwen2, Qwen3, Qwen3 MoE, OLMoE; Llama 3 / Qwen / SentencePiece tokenizers
- [x] Qwen3.5 / 3.6 / 3.8 dense: hybrid Gated DeltaNet + gated attention, verified against a NumPy reference
- [x] Qwen3.5 / 3.6 MoE: the same hybrid with routed experts and a gated shared expert
- [ ] Real-model testing of the new families; more families (Phi, GLM, MiniMax, Mistral 3)
- [x] Gemma 3 and Gemma 4 (text), checked against Hugging Face's own code
- [x] Qwen3-Next / Qwen3-Coder-Next (both GGUF layouts), verified against a NumPy reference
- [x] gpt-oss: attention sinks, sliding-window layers, exact YaRN, MXFP4 experts with biases, OpenAI's harmony chat format and tool calls
- [x] Tier loader, first version: models bigger than VRAM split between VRAM and RAM (whole layers or experts), VRAM limit setting
- [x] SSD tier (rarely used weights read from the drive as needed; 0.8.2)
- [ ] Search and download GGUF models from Hugging Face inside tierlm
- [x] OpenAI-compatible API, with an Allow other devices switch and optional API key
- [x] Tool (function) calling in the API, for coding agents (opencode, Cline, Continue agent, Cursor agent mode)
- [x] Anthropic's Messages API and OpenAI's Responses API, for Claude Code and Codex-style agents (0.8.7; checked with both SDKs, not yet with the agents)
- [x] NVIDIA (CUDA) testing on an RTX 5090
- [x] AMD GPU testing via Vulkan/ROCm (0.9.12: the ROCm build, tested on an RX 9070 XT)
- [x] Several GPUs as VRAM tiers; auto-tuning of the speed settings; new chat layout with console, chats and benchmark
- [x] Hot experts: per-model expert usage learned from use, the busiest experts kept in VRAM
- [x] CUDA graphs: each token's GPU work replayed with one launch (about 50% faster generation than 0.4.0 on a laptop RTX 3070)
- [x] Find the fastest settings measured like a real chat (your sampling settings, longer replies)
- [ ] CPU and GPU working on the same layer at once (the VRAM and RAM experts of a layer in parallel)
- [x] Speculative decoding with the built-in MTP draft layer; 8-bit and 4-bit KV cache
- [x] Prompt-lookup guessing (free guesses for code and edits, every model)
- [ ] Activation sparsity for dense models
- [x] Embedding models beside the chat model (nomic-embed-text, bge, all-MiniLM, e5) with `/v1/embeddings`
- [x] Saved conversations for coding agents; a fair queue for several users; experts that follow the conversation
- [x] Several replies written at once, sized to the hardware (a Connections setting with a recommendation)
- [x] Chats as files with an archive tierlm looks back at; a preview pane beside the chat
- [x] Reading images (Qwen3.5 / 3.6 vision), so screenshots and scanned documents can be read
- [ ] Speech to text
- [ ] The busiest experts in VRAM across two different GPUs (a fast card and a slower one each doing what suits it)
- [x] Console start: the model and all its load settings as flags (`tierlm-server model.gguf --ctx 32768 --experts follow --guesses 2 --no-web`), `--saved` for the settings found on the page, for use with your own front end
- [ ] Flint 40B-A2.5B: tokenizer and chat format (the model itself is in and checked)
- [ ] Nemotron 3.5 (Mamba-2, LatentMoE): runs on the real Bolt file on an RTX 5090; next smaller cards (experts in RAM, and in VRAM by use) and images
- [x] gpt-oss: the busiest experts in VRAM, and VRAM experts following the conversation (the experts' biases kept whole beside the split weights)
- [x] Speculative decoding for MoE models without a draft layer, guessing from the VRAM experts (0.9.0)
- [x] DeepSeek V4 Flash, early (0.9.0)
- [x] DeepSeek V4: its stream mixing on the GPU (ggml's fused hyper-connection ops)
- [ ] DeepSeek V4: tool calls in its own format
- [x] Find the fastest settings measured where replies are written: code and plain text, 2,000 tokens into a chat (0.9.8)
- [x] Qwen4-35B-A3B, with its draft file, its vision file and its four reasoning efforts (0.9.8)
- [x] Split context memory: every layer on the card when only the context memory doesn't fit (0.9.8)
- [ ] Block drafters (DFlash, DSpark and the like) found and fetched with their model and used only where they're faster
- [ ] Inkling 2: flash attention for prompts

## Credits and licence

- Code: written by Claude (Anthropic), directed and tested by Chad Jameson (EHTi).
- Testing: a big thank-you to **d0gZpAw** and **eck0** for their tireless testing on their own hardware. Their runs,
  reports and patience shaped tierlm, and made its first ROCm build for AMD cards possible.
- tierlm is released under the [MIT License](LICENSE). Copyright (c) 2026 Chad Jameson (EHTi).
- Third-party components (cpp-httplib, nlohmann/json, KaTeX, stb_image) keep their own licences; see
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Model weights are not included and have their own licences.
