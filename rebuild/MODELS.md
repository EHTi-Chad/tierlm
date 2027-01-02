# Every model, and where it stands on our engine

Every row runs on our own engine: there is no other. A box is ticked only when a result exists, and the note for that family
names its folder under `rebuild/results/`. "Compiles" means the real compiler (CUDA 12.9 or ROCm 10), the whole engine, every
card in scope. "Tested" means a real model file on a real card. The spill columns are NVIDIA results. What hasn't been run:
`rebuild/UNTESTED.md`.

The list comes from the loading code: `kArchs` in `src/model/load.cpp`, `is_encoder_arch` in `src/encoder.cpp`,
`is_vision_file` in `src/vision.cpp`, `mtp_companion` and `dflash_companion`. A new family's name goes in `kArchs` and in
`new_engine_families`.

## Chat models

| Family (name in the file) | Written | In the app | Compiles, NVIDIA | Tested, NVIDIA | Compiles, AMD | Tested, AMD | spills to RAM, tested | spills to SSD, tested | Not working yet |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (`qwen4exp`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | c |
| Qwen3.8 Flash-Next (`qwen4exp`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [ ] | the same |
| NemoChonk (`nemochonk`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | c |
| Qwen3.5 / 3.6 / 3.8 dense (`qwen35`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | the whole model on a card too small for its attention and context memory; c |
| Qwen3.5 / 3.6 MoE (`qwen35moe`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | c |
| Qwen3-Next, Qwen3-Coder-Next (`qwen3next`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | guessing not run |
| gpt-oss 20b, 120b, HyperNova (`gpt-oss`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | c |
| Gemma 4 E2B, E4B, 26B, 31B (`gemma4`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | c |
| Gemma 3 (`gemma3`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | several connections; pictures |
| Llama 2 / 3, Mistral, Mixtral, TinyLlama (`llama`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | Mixtral (experts: takes the new path of t, never run); several connections; YaRN |
| Qwen2, Qwen2.5 (`qwen2`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | the same, and widths not a multiple of 256 (the 0.5B) |
| Qwen3 (`qwen3`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | as Llama |
| Qwen3 MoE (`qwen3moe`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | several connections; context memory that doesn't fit on the card |
| OLMoE (`olmoe`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [ ] | the same |
| DeepSeek V2 / V3 / R1, Kimi K2, Moonlight, GLM-4.7-Flash (`deepseek2`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | several connections; experts chosen by groups (the first V2, 236B); guessing not run |
| DeepSeek V4 Flash (`deepseek4`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | several connections; guessing, its MTP block; its reader of whole prompts is off by default (`TIERLM_D4_PREFILL=1`) |
| Nemotron 3.5 Bolt, Super (`nemotron_h_moe`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | several connections; pictures |
| Nemotron 3 Ultra 550B (`nemotron_h_moe`) | [x] | [x] | [x] | short questions | [x] | [ ] | short questions | short questions | 27.7 GB besides its experts must fit the card, so not on 24 GB and less. Parked by Chad, its file deleted (`5090-2027-01-01-nemotron-ultra`) |
| Inkling 2 (`inkling2`, `inkling2_loop`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | several connections; guessing not run |
| SenseNova-Loop (`sensenova_loop`) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | pictures |
| Muse Glimmer 1.5 30B (`muse-glimmer`) | [x] | [ ] | [x] | [x] | [x] | [ ] | [x] | [x] | off unless `TIERLM_MUSE=1`; guessing (its drafter is a GGUF file of a new kind); pictures; several connections |
| Flint (`flint`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything: not supported |

## Embedding models, images and guessing

| Part | Written | In the app | Compiles, NVIDIA | Tested, NVIDIA | Compiles, AMD | Tested, AMD | spills to RAM, tested | spills to SSD, tested | Not working yet |
|---|---|---|---|---|---|---|---|---|---|
| Embedding: BERT style, bge, MiniLM, e5 (`bert`) | [x] | [x] | [x] | [ ] | [ ] | [ ] | [ ] | [ ] | AMD; the card and the processor are ours since Dec 25, never run with a BERT file |
| Embedding: nomic-embed-text (`nomic-bert`) | [x] | [x] | [x] | [x] | [ ] | [ ] | [ ] | [ ] | AMD; the card (`5080-2026-12-25-own-buf`) and the processor (`5080-2026-12-25-joint-prompts`) are ours since Dec 25 |
| Images: `qwen3vl_merger` files, for Qwen3.5 / 3.6 / 3.8, Flash-Next and Qwen4 | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | **ours on one NVIDIA card since Dec 25** (`5080-2026-12-25-own-pics`: Qwen3.5-9B and Qwen4 run); Not working: AMD, no card, a card with no room. Qwen4's new engine reads the words it makes (`5090-2026-12-22-long-chat`), with all experts on the card or the RAM pool |
| Guessing: DFlash 2 drafter (Qwen4) | [x] | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | |
| Guessing: MTP block, Qwen4 | [x] | [x] | [x] | [ ] | [x] | [ ] | [ ] | [ ] | |
| Guessing: MTP block, NemoChonk | [x] | [x] | [x] | [x] | [x] | [ ] | [ ] | [ ] | the block itself when its experts don't fit on the card |
| Guessing: MTP block, the Qwen3.5 types | [x] | [x] | [x] | [x] | [x] | [ ] | [ ] | [ ] | the block itself when it isn't all on the card |
| Guessing: MTP block, SenseNova-Loop | [x] | [x] | [x] | [x] | [x] | [ ] | [ ] | [ ] | the block itself when it isn't all on the card |

Never in scope (the old engine refused them too): other image files (Gemma's, Nemotron's, Qwen2.5-VL's), Bonsai 2, Phi,
GLM-4.5 / 4.6, MiniMax.

## Notes

**Every family at once.** 0.9.15's code: 23 files on the 5090 (`5090-2026-12-28-all-models`) and 14 on the real 5080, from VRAM,
RAM and SSD (`5080-2026-12-28-release-0915`). Before it, every file on the 5090 PC's `G:`: `5090-2026-12-27-every-model`.

**AMD.** The engine compiles for all 11 AMD targets and the whole app for the RX 9070 family (latest: `5080-2026-12-31-context-on-card`). Every family on the 5090 PC's `G:` wrote right text on its built-in Radeon
(gfx1036, 128K f16, VRAM, RAM and SSD: `5090-2027-01-02-amd-igpu`), one short and one 3,000-token prompt each: not a family's test, and no card of its own, so no "Tested, AMD" box is ticked. On an RX 9070 XT only Qwen4, three short
benchmarks by a user (`amd-2026-12-30-rx9070xt-user`, `amd-2027-01-01-rx9070xt-test5`), its text not confirmed. ROCm 10 as installed has no library package for the RX 5000; our code compiles for them.

**c: refused with a message** rather than run: attention or context memory that can't fit on the card, before the load, with what does fit
(`5080-2026-12-31-context-on-card`; dense families may still keep part of a context that fits in RAM for speed, NVIDIA only), two cards, no card, and whatever `engine_make`
in `src/model_engine.cpp` refuses. Families marked "several connections" load as one.

| Family | Files run, and where the results are |
|---|---|
| Qwen4 | NVFP4, UD-Q4_K_XL, UD-Q4_K_M, UD-IQ3_XXS, IQ3_S, UD-Q8_K_XL. `5090-2026-12-27-full-build`; RAM `5090-2026-12-22-qwen4b`; SSD `5090-2026-12-22-qwen4-ssd`; on a real 8 GB card `3070-2026-12-29-chad-0.9.16`; context memory can't go to RAM (a card too small for it is refused); all five KV types `5090-2026-12-22-kv` |
| Muse Glimmer 1.5 | GSQ-RCO-IQ3_XXS (12.6 GB). `5080-2027-01-02-muse-glimmer`: against a plain reference of our own (96 and 320 tokens), chats from VRAM, RAM and SSD on an RTX 5080, one tool call. Plan: `rebuild/plan/muse-glimmer.md` |
| Flash-Next | Q4_K_M, UD-IQ3_XXS. `5090-2026-12-22-flash-next`. Fragile on some texts on any engine. SSD box open: its one SSD accuracy run scored poorly |
| NemoChonk | UD-Q8_K_XL. `5090-2026-12-22-nemochonk`; from the SSD on the real 5080 in the release run above |
| Qwen3.5 / 3.6 / 3.8 | Qwen3.6-35B-A3B Q4_K_M and Q6_K, Qwen3.8-27B Q6_K, Q3_K_S and UD-Q8_K_L, Qwen3.8-9B Q8_0. `5090-2026-12-23-qwen35` |
| Qwen3-Next | Qwen3-Coder-Next Q4_K_M (48.5 GB) on the 5080 from VRAM, RAM and SSD. `5080-2026-12-26-qwen3next` |
| gpt-oss | 20b and 120b. `5090-2026-12-23-gpt-oss` |
| Gemma 4 | 26B-A4B UD-Q4_K_M, E4B Q4_K_M. `5090-2026-12-23-gemma4` |
| Gemma 3 | 1B and 4B Q8_0, 12B, 27B Q4_K_M. `5080-2026-12-25-gemma3` |
| Llama, Qwen2, Qwen3 | Llama 3.2 1B and 3B, Qwen2.5 3B, Qwen2.5-Coder-14B, Qwen3 4B. `5080-2026-12-25-plain`, `5080-2026-12-25-dense-spill` |
| Qwen3 MoE, OLMoE | Qwen3-30B-A3B and OLMoE-0125, Q4_K_M. `5080-2026-12-25-moe` |
| DeepSeek V2 / V3 | GLM-4.7-Flash Q4_K_M, real, and Moonlight (the engine is right; the model misses a sum). `5080-2026-12-26-deepseek` |
| DeepSeek V4 Flash | UD-IQ3_XXS (103 GB) on the 5090. `5090-2026-12-26-deepseek4-real`, `5090-2026-12-26-deepseek4-prompts` |
| Nemotron 3.5 | Bolt 74B, Super 120B Q4_K_M with its draft block. `5090-2026-12-26-nemotron`, `5090-2026-12-26-nemotron-guesses` |
| Inkling 2 | Mini UD-Q8_K_XL, both file layouts. `5080-2026-12-26-inkling2` |
| SenseNova-Loop | 9B Q8_0 and BF16, its MTP block. `5090-2026-12-26-sensenova`, `5090-2026-12-27-dense-kernel` |
| Embedding | nomic-embed-text only. `5080-2026-12-25-own-buf` |
| Images | Qwen3.5-9B and Qwen4 with their picture files, one NVIDIA card. `5080-2026-12-25-own-pics`. **The row's boxes were never ticked although these ran: set them from the results** |
| Guessing | DFlash 2 with experts in RAM and on the SSD: `5090-2026-12-22-qwen4b`, `-qwen4-ssd`. NemoChonk's MTP: `5090-2026-12-23-nemochonk-mtp`. A draft block whose own experts don't fit on the card doesn't work yet |
