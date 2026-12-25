# Every model the old engine loads, and where it stands on the new one

From the loading code: `kArchs` in `src/model/load.cpp:34` (20 chat model types), `is_encoder_arch` in `src/encoder.cpp:14` (2
embedding types), `is_vision_file` in `src/vision.cpp:129` (1 kind of image file), `mtp_companion` and `dflash_companion`
(drafters). Scope: the top of `CLAUDE.md`. What hasn't been run yet, in detail:
`STATUS.md`, "Not tested". Updated Dec 24, 2026.

**A box is ticked only when a result exists**, and the notes name it. "Compiles" means the real compiler (CUDA 12.9 or ROCm 10), the
whole engine file, for every card in scope. "Tested" means a real model file on a real card, on the **new** engine.
Old-engine results don't count here.

The spill columns are ticked for NVIDIA results.

## Chat models

| Family (name in the file) | Written | In the app | Compiles, NVIDIA | Tested, NVIDIA | Compiles, AMD | Tested, AMD | spills to RAM, tested | spills to SSD, tested | Still ggml |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (`qwen4exp`) | [x] | [x] | [x] a | [x] b | [x] a | [ ] | [x] i | [x] i | loading and memory behind ggml's interface, and the cases in c (r) |
| Qwen3.8 Flash-Next (`qwen4exp`) | [x] d | [x] d | [x] a | [x] l | [x] a | [ ] | [x] l | [ ] l | the same |
| NemoChonk (`nemochonk`) | [x] | [x] | [x] a | [x] e | [x] a | [ ] | [x] j | [x] j | loading, memory, and c (r) |
| Qwen3.5 / 3.6 / 3.8 dense (`qwen35`) | [x] | [x] | [x] o | [x] o | [x] o | [ ] | [x] o | [x] o | the whole model on a card too small for its attention and context memory; loading and memory behind ggml's interface, and c (r) |
| Qwen3.5 / 3.6 MoE (`qwen35moe`) | [x] | [x] | [x] o | [x] o | [x] o | [ ] | [x] o | [x] o | loading and memory behind ggml's interface, and c (r) |
| Qwen3-Next, Qwen3-Coder-Next (`qwen3next`) | [x] f | [ ] | [ ] g | [ ] | [ ] g | [ ] | [ ] | [ ] | everything |
| gpt-oss 20b, 120b, HyperNova (`gpt-oss`) | [x] | [x] | [x] p | [x] p | [x] p | [ ] | [x] p | [x] p | loading, memory, and c (r) |
| Gemma 4 E2B, E4B, 26B, 31B (`gemma4`) | [x] | [x] | [x] q | [x] q | [x] q | [ ] | [x] q | [x] q | loading, memory, and c (r) |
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
| Embedding: BERT style, bge, MiniLM, e5 (`bert`) | [x] | [x] | [x] | [ ] | [ ] | [ ] | [ ] | [ ] | AMD; the card and the processor are ours since Dec 25, never run with a BERT file |
| Embedding: nomic-embed-text (`nomic-bert`) | [x] | [x] | [x] | [x] | [ ] | [ ] | [ ] | [ ] | AMD; the card (`5080-2026-12-25-own-buf`) and the processor (`5080-2026-12-25-joint-prompts`) are ours since Dec 25 |
| Images: `qwen3vl_merger` files, for Qwen3.5 / 3.6 / 3.8, Flash-Next and Qwen4 | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | **ours on one NVIDIA card since Dec 25** (`5080-2026-12-25-own-pics`: Qwen3.5-9B and Qwen4 run); ggml: AMD, no card, a card with no room. Qwen4's new engine reads the words it makes (`5090-2026-12-22-long-chat`), with all experts on the card or the RAM pool |
| Guessing: DFlash 2 drafter (Qwen4) | [x] | [x] | [x] a | [x] b | [x] a | [ ] | [x] k | [x] k | loading; its prompt part |
| Guessing: MTP block, Qwen4 | [x] | [x] | [x] a | [ ] h | [x] a | [ ] | [ ] | [ ] | loading |
| Guessing: MTP block, NemoChonk | [x] | [x] | [x] a | [x] n | [x] a | [ ] | [ ] n | [ ] n | loading; the block itself when its experts don't fit on the card |
| Guessing: MTP block, the Qwen3.5 types | [x] | [x] | [x] o | [x] o | [x] o | [ ] | [ ] | [ ] | loading; the block itself when it isn't all on the card |
| Guessing: MTP block, SenseNova-Loop | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything |

The old engine refuses other image files (Gemma's, Nemotron's, Qwen2.5-VL's), Bonsai 2, Phi, GLM-4.5 / 4.6 and MiniMax, so they
aren't in the scope.

## Shared by all of them, still ggml

Handing out the graphs of what hasn't moved. **Memory types, sizes, placing tensors, the list of devices and unpacking rows are ours since Dec 25** (`src/tmem.cpp`, `5080-2026-12-25-own-buf`;
ggml's shapes stay for the unmoved models). **Finding and starting the card is ours since Dec 25** (`src/card_dev.cpp`, `5080-2026-12-25-own-dev`: one NVIDIA card, Windows, zip builds; ggml's card file only loads for a graph of its own). Reading the file is ours since Dec 24. **The processor's work is ours since Dec 25** (`tierlm-cpu.dll`, `5080-2026-12-25-own-cpu`): every model's share in RAM, pictures and embeddings on the processor.
Our own memory code (`engine/core/backend_gpu.cu`) gives the card's memory on one NVIDIA card since Dec 24, and pinned RAM there too; several cards and AMD are still ggml's. The list of a model's tensors is ours too since Dec 24, before midnight (`src/tensor_tab.h`, `5080-2026-12-24-own-table`; its entries keep ggml's shape for the unmoved models); the context memory's entries, the DFlash drafter's 8-bit matrices and the question how much card memory is free since Dec 25 (`5080-2026-12-25-own-kv`); the engine's own table (`engine/core/tensor_table.h`) isn't connected.
Since Dec 25 a model our engine takes whole loads without ggml's scheduler, graphs and working memory (`Model::own_load_`, `5080-2026-12-25-no-sched`; `TIERLM_OWN_SCHED=0`: as before). A scheduler is made later only when a
step needs it: a picture's words through an MTP block, or anything the engine refuses. NemoChonk's MTP block with its experts split still gets one at load. `rebuild/contracts/GGML_DEPENDENCIES.md` lists every call.

## Notes

- **a** The whole engine file, NemoChonk included, for the RTX 20 to 50 and all 11 AMD targets, Dec 22 afternoon
  (`scripts\check-cards.bat`, `rebuild/results/5090-2026-12-22-qwen4-iq`, again after the SSD change, `-qwen4-ssd`, with Flash-Next, `-flash-next`, and at the end of the day, `-guess-rule`, `-chat-thinking`). The whole AMD app: for the RX 9070 family only.
- **b** On the RTX 5090, same results folder: NVFP4 (speed, accuracy) and Unsloth's regular UD-Q4_K_XL (accuracy). Unsloth's
  UD-IQ3_XXS and ISTA-DASLab's IQ3_S (speed, accuracy, guessing): `rebuild/results/5090-2026-12-22-qwen4-iq`. IQ1 to IQ3 weights are
  read in the experts only; in another tensor they still send the file to the old engine. NVFP4 in Chad's chat page, thinking on: `-chat-thinking`.
  UD-Q4_K_M and NVFP4 on Chad's real RTX 5080, from VRAM and RAM, 178 and 225 tok/s (his test): `rebuild/results/5080-2026-12-23-preview4`. Our own reader for long
  prompts (NVFP4 on the card, to 2,048 tokens): off by default, `5090-2026-12-23-prefill` and `-prefill-2`; with experts in RAM too, `-prefill-ram`.
- **c** Also sent to ggml: attention or context memory off the card, several conversations at
  once, two cards, and anything `engine_make` in `src/model_engine.cpp` refuses.
- **d** The same code as Qwen4, with Q2_0 experts for its UD-IQ3_XXS.
- **e** UD-Q8_K_XL on the RTX 5090: `rebuild/results/5090-2026-12-22-nemochonk`; long prompts with its MTP block no longer crash, `5090-2026-12-23-lend-crash`.
  Its own prompt reader, experts in VRAM and RAM (accuracy, speed, chat API; f16 and q8_0): off by default, `5090-2026-12-23-nemochonk-prefill` (on by default since Dec 24, see r).
- **f** The step that writes a reply. Matches a reference on small made-up models in an emulator (each folder's README.md under
  `engine/families/`). No long prompts, no experts in RAM, no 8-bit context memory, 16-bit only.
- **g** Its kernels passed other compilers on Dec 20 (clang with CUDA 12.8's assembler, and a stand-in for AMD's headers). Never
  through CUDA 12.9 or ROCm 10 as a whole.
- **h** Runs in the app; the saved results are DFlash's.
- **i** RAM: NVFP4 (speed, accuracy) and UD-Q4_K_XL (accuracy) with the RTX 5090 limited to 15.3 GB, results `5090-2026-12-22-qwen4b`;
  UD-IQ3_XXS and IQ3_S (speed, accuracy) the same way, `5090-2026-12-22-qwen4-iq`. SSD: UD-Q8_K_XL (speed, accuracy),
  the 5080 PC imitated, `5090-2026-12-22-qwen4-ssd`. The real 5080, VRAM and RAM: UD-Q4_K_M and NVFP4, `5080-2026-12-24-step1`.
- **j** The 5080 PC imitated on the 5090 (15.3 GB card limit, 23 GB of RAM free, the rest from the SSD), and the full 5090 with RAM:
  `rebuild/results/5090-2026-12-22-nemochonk`.
- **k** With the model's experts in RAM (`5090-2026-12-22-qwen4b`, `-qwen4-iq`) and on the SSD (`-qwen4-ssd`); the drafter itself stays on the card.
- **l** Accuracy only, no speed and no chat reply yet. UD-IQ3_XXS from VRAM and RAM: steady on 12 texts of 1,024 tokens, with two VRAM limits; on one other
  text it can go wrong for a while, as the old engine did. SSD not ticked: Q4_K_M ran from VRAM, RAM and SSD once and scored worse than the old engine there. `rebuild/results/5090-2026-12-22-flash-next`.
- **m** KV cache types on the new engine: `f16`, `q8_0`, `q5_0`, `q4_0`, `f32` for Qwen4 and NemoChonk (`5090-2026-12-22-kv`); NemoChonk's
  `q5_0` and `f32` not run. Flash-Next has them all, none run.
- **n** With the Q8_0 draft file: right against an exact calculation, 26% faster on code at 64K, `5090-2026-12-23-nemochonk-mtp`. The model's experts in RAM: yes; the
  block's own in RAM or on the SSD: falls back to ggml.
- **o** Qwen3.6-35B-A3B Q4_K_M (all on the card; RAM; SSD, its speed not timed) and Qwen3.8-27B Q6_K with its MTP file (the same three):
  `rebuild/results/5090-2026-12-23-qwen35`. Qwen3.8-9B-Distill Q8_0 with its MTP block, all on the real 5080: speed only, `5080-2026-12-24-step1`. Run inside Qwen4's engine; the separate one in `engine/families/qwen35` isn't used.
- **p** 20b (accuracy against an exact calculation, speed; card, RAM, SSD) and 120b (speed; card, RAM, SSD): `rebuild/results/5090-2026-12-23-gpt-oss`. HyperNova: not run.
- **q** 26B-A4B UD-Q4_K_M and E4B Q4_K_M (accuracy against an exact calculation; card, RAM, too little RAM; speed on the card, 26B's from RAM too): `rebuild/results/5090-2026-12-23-gemma4`.
  E2B and 31B: the same code, never run. The separate engine in `engine/families/gemma4` isn't used.
- Since Dec 24, night: lent experts and growing context memory use our own card memory on NVIDIA (run on the 5080 with Qwen4 UD-Q4_K_M, NemoChonk UD-Q8_K_XL, Qwen3.8-9B: `rebuild/results/5080-2026-12-24-own-memory`); the ordinary card memory
  too since later that night (Qwen4 UD-Q4_K_M, Qwen3.8-9B, pictures with Qwen3.5-9B: `5080-2026-12-24-own-vram`; NemoChonk UD-Q8_K_XL: the same speed as with ggml's), and pinned RAM (`5080-2026-12-24-own-pin`: the same files and Qwen3.8-9B with layers in RAM). Sampled MTP guesses run as one job (`5080-2026-12-24-mtp-drawn`): exact with Qwen3.8-9B, and with Qwen4 UD-Q4_K_M's MTP block, experts in RAM (one 300-token reply), and with NemoChonk UD-Q8_K_XL (three 600-token replies). Qwen4's checks start before their n-gram rows are read (`5080-2026-12-24-gaps`; Flash-Next shares the code, not run). NemoChonk with MTP, 60,808-token prompt and 42,860-token reply on Chad's 5090 (preview 7): 93.5 tok/s, in `STATUS.md`.
- **r** Since Dec 24 every prompt goes to our engine (`TIERLM_OWN_PROMPTS=0`: as before). At once: Qwen4, Qwen3.6, Qwen3.8, NemoChonk. With a RAM pool too when it holds 90% of the experts outside VRAM (Qwen4 UD-Q4_K_M; NemoChonk UD-Q8_K_XL on the 5080 PC: 16 at a time, its replies are faster so); both ways tested, answers right, exactness not checked,
  `rebuild/results/5080-2026-12-24-ram-pool`. 16 tokens at a time: gpt-oss, Gemma 4, pictures. Run that way on the real 5080: Qwen4 UD-Q4_K_M and NVFP4, Qwen3.6-35B-A3B Q6_K, Qwen3.8-9B-Distill Q8_0, NemoChonk UD-Q8_K_XL, answers right: `rebuild/results/5080-2026-12-24-no-ggml`. The engine with this compiles for the RTX 20 to 50 (Dec 24, evening); not compiled for AMD since. The other files and families: not run since.

RX 5000 cards: ROCm 10 as installed here has no library package for them (`scripts\install-rocm.bat` starts at the RX 6000).
Our own code compiles for them; ggml's AMD part may not run there. It stops mattering when ggml is gone.

- **Several connections (Dec 25):** Qwen3.5 to 3.8, Qwen4 and NemoChonk have code for them on the new engine, switched off (`TIERLM_OWN_CONNS=1`: on). Run with 2 and 4: Qwen3.8-9B Q8_0 (card), Qwen4 UD-Q4_K_M and Qwen3.6 Q6_K (card and RAM), all faster than ggml together, the first word slower with experts in RAM (since 3 PM all prompts in one pass: Qwen4 with 4 faster than ggml in round 2, slower in round 1; Qwen4 with 2 and Qwen3.6 with 2 and 4 slower in both, `5080-2026-12-25-joint-prompts`). NemoChonk: loaded, no reply yet. SSD spill with several: not run. Off, several connections still use ggml's graph for every model; gpt-oss, Gemma 4 and the rest have no code for it yet. Dense models on cards below the 5090 use the plain matrix kernel since then (Qwen3.8-9B run). `rebuild/results/5080-2026-12-25-own-conns`.
