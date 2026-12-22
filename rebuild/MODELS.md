# Every model the old engine loads, and where it stands on the new one

From the loading code: `kArchs` in `src/model/load.cpp:34` (20 chat model types), `is_encoder_arch` in `src/encoder.cpp:14` (2
embedding types), `is_vision_file` in `src/vision.cpp:129` (1 kind of image file), `mtp_companion` and `dflash_companion`
(drafters). Scope: the top of `CLAUDE.md`. Updated Dec 22, 2026.

**A box is ticked only when a result exists**, and the notes name it. "Compiles" means the real compiler (CUDA 12.9 or ROCm 10), the
whole engine file, for every card in scope. "Tested" means a real model file on a real card, on the **new** engine.
Old-engine results don't count here.

**A family is finished only when its RAM and SSD spill works on the new engine too.** The spill columns are ticked for NVIDIA
results; on AMD no spill has run for any family.

## Chat models

| Family (name in the file) | Written | In the app | Compiles, NVIDIA | Tested, NVIDIA | Compiles, AMD | Tested, AMD | spills to RAM, tested | spills to SSD, tested | Still ggml |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (`qwen4exp`) | [x] | [x] | [ ] a | [x] NVFP4 only b | [ ] a | [ ] | [x] i | [ ] i | loading, memory, prompts, images, and the cases in c |
| Qwen3.8 Flash-Next (`qwen4exp`) | [x] d | [x] d | [ ] a | [ ] | [ ] a | [ ] | [ ] | [ ] | the same |
| NemoChonk (`nemochonk`) | [x] | [x] | [ ] a | [x] e | [ ] | [ ] | [x] j | [x] j | loading, memory, prompts (but not the RAM pool's), its MTP block, and c |
| Qwen3.5 / 3.6 / 3.8 dense (`qwen35`) | [x] f | [ ] | [ ] g | [ ] | [ ] g | [ ] | [ ] | [ ] | everything |
| Qwen3.5 / 3.6 MoE (`qwen35moe`) | [x] f | [ ] | [ ] g | [ ] | [ ] g | [ ] | [ ] | [ ] | everything |
| Qwen3-Next, Qwen3-Coder-Next (`qwen3next`) | [x] f | [ ] | [ ] g | [ ] | [ ] g | [ ] | [ ] | [ ] | everything |
| gpt-oss 20b, 120b, HyperNova (`gpt-oss`) | [x] f | [ ] | [ ] g | [ ] | [ ] g | [ ] | [ ] | [ ] | everything |
| Gemma 4 E2B, E4B, 26B, 31B (`gemma4`) | [x] f | [ ] | [ ] g | [ ] | [ ] g | [ ] | [ ] | [ ] | everything |
| Gemma 3 (`gemma3`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| Llama 2 / 3, Mistral, Mixtral, TinyLlama (`llama`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| Qwen2, Qwen2.5 (`qwen2`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| Qwen3 (`qwen3`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| Qwen3 MoE (`qwen3moe`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| OLMoE (`olmoe`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| DeepSeek V2 / V3 / R1, Kimi K2, Moonlight, GLM-4.7-Flash (`deepseek2`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| DeepSeek V4 Flash (`deepseek4`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| Nemotron 3.5 (`nemotron_h_moe`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| Inkling 2 (`inkling2`, `inkling2_loop`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| SenseNova-Loop (`sensenova_loop`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |
| Flint (`flint`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |

## Embedding models, images and guessing

| Part | Written | In the app | Compiles, NVIDIA | Tested, NVIDIA | Compiles, AMD | Tested, AMD | spills to RAM, tested | spills to SSD, tested | Still ggml |
|---|---|---|---|---|---|---|---|---|---|
| Embedding: BERT style, bge, MiniLM, e5 (`bert`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything (`src/encoder.cpp`) |
| Embedding: nomic-embed-text (`nomic-bert`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything (`src/encoder.cpp`) |
| Images: `qwen3vl_merger` files, for Qwen3.5 / 3.6 / 3.8, Flash-Next and Qwen4 | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything (`src/vision.cpp`), and prompts with an image in them |
| Guessing: DFlash 2 drafter (Qwen4) | [x] | [x] | [ ] a | [x] b | [ ] a | [ ] | [ ] | [ ] | loading; its prompt part |
| Guessing: MTP block, Qwen4 | [x] | [x] | [ ] a | [ ] h | [ ] a | [ ] | [ ] | [ ] | loading |
| Guessing: MTP block, the Qwen3.5 types, SenseNova-Loop, NemoChonk | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |

The old engine refuses other image files (Gemma's, Nemotron's, Qwen2.5-VL's), Bonsai 2, Phi, GLM-4.5 / 4.6 and MiniMax, so they
aren't in the scope.

## Shared by all of them, still ggml

Reading the file (`gguf_*`), the tokenizer's file reading, placing weights in VRAM and RAM, the context memory's buffers, finding
the cards, the CPU's share of a model whose whole layers sit in RAM. A reader and a tensor table of our own exist in
`engine/core`, not connected to the app. `rebuild/contracts/GGML_DEPENDENCIES.md` lists every call.

## Notes

- **a** The whole engine file compiled for the RTX 20 to 50 and nine of the eleven AMD targets on the morning of Dec 22 (results
  `5090-2026-12-22`), before NemoChonk changed it. Since then only the RTX 50 build was made. To be redone.
- **b** NVIDIA's NVFP4 file on the RTX 5090: `rebuild/results/5090-2026-12-22`. Not rerun since NemoChonk changed shared code.
  **No saved result shows the regular GGUF files (Unsloth's Q4, Q8, IQ3) on the new engine**, and those are the ones AMD and the
  RTX 20 to 40 need. IQ1 to IQ3 experts are refused for Qwen4 (`Q4_TYPES` in `q4x_engine.cu`).
- **c** Also sent to ggml: a context memory other than 16-bit, attention or context memory off the card, several conversations at
  once, two cards, and anything `engine_make` in `src/model_engine.cpp` refuses.
- **d** The same code as Qwen4; no saved result of it with a Flash-Next file.
- **e** UD-Q8_K_XL on the RTX 5090: `rebuild/results/5090-2026-12-22-nemochonk`. Not on the real RTX 5080. Other files: not run.
- **f** The step that writes a reply. Matches a reference on small made-up models in an emulator (each folder's README.md under
  `engine/families/`). No long prompts, no experts in RAM, no 8-bit context memory, 16-bit only.
- **g** Its kernels passed other compilers on Dec 20 (clang with CUDA 12.8's assembler, and a stand-in for AMD's headers). Never
  through CUDA 12.9 or ROCm 10 as a whole.
- **h** Runs in the app; the saved Dec 21 and 22 results are DFlash's.
- **i** RAM: NVFP4 with the RTX 5090 limited to 15.3 GB, `rebuild/results/5090-2026-12-22`. SSD: the RAM pool is for NemoChonk only
  so far, and no saved result has Qwen4's experts on the SSD.
- **j** The 5080 PC imitated on the 5090 (15.3 GB card limit, 23 GB of RAM free, the rest from the SSD), and the full 5090 with RAM:
  `rebuild/results/5090-2026-12-22-nemochonk`. Not on the real RTX 5080.

RX 5000 cards: ROCm 10 as installed here has no library package for them (`scripts\install-rocm.bat` starts at the RX 6000).
Our own code compiles for them; ggml's AMD part may not run there. It stops mattering when ggml is gone.
