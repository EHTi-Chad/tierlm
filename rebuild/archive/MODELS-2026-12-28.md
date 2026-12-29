# Every model, and where it stands on our engine

**ggml was removed on Dec 25, 2026 (evening).** A row ticked "In the app" runs on our engine; every other row is **not supported in this
version** until its support is written. What a note calls "still ggml" is now a gap: the load is refused with a message. Ticks are from builds before
the removal. Run since, a few short right replies each on the RTX 5080 (`5080-2026-12-25-no-ggml-at-all`): Qwen4 (UD-Q4_K_M; NVFP4 with DFlash), NemoChonk
UD-Q8_K_XL (RAM and SSD), Qwen3.5-9B with a picture, Qwen3.8-9B. For AMD the whole engine compiled again on Dec 26 (note y).

From the loading code: `kArchs` in `src/model/load.cpp:34` (20 chat model types), `is_encoder_arch` in `src/encoder.cpp:14` (2
embedding types), `is_vision_file` in `src/vision.cpp:129` (1 kind of image file), `mtp_companion` and `dflash_companion`
(drafters). Scope: the top of `CLAUDE.md`. What hasn't been run yet, in detail:
`STATUS.md`, "Not tested". Updated Dec 27, 2026: every file on the 5090 PC's `G:` run once in the server (`5090-2026-12-27-every-model`). Run again with the 0.9.13 zip's program, right (`5090-2026-12-27-release-zip`): Inkling 2 (earlier layout), SenseNova-Loop Q8_0, Qwen4 NVFP4, Qwen3.8-27B UD-Q8_K_L on the card; Qwen4 UD-Q8_K_XL and NemoChonk UD-Q8_K_XL with experts in RAM; none from the SSD. **0.9.13 wrote broken text with Qwen4 NVFP4 from a RAM pool with the VRAM experts following; fixed in 0.9.14** (`5080-2026-12-27-lost-expert`: the code is shared by every expert model, the test was Qwen4's). Qwen4 reads long prompts 4,096 at a time since Dec 27, night (`5080-2026-12-27-long-prompts`). Flint: Chad doesn't care about it (Dec 26).
Every setting of the panel: run with Qwen4 UD-Q4_K_M and Qwen3.8-9B only (`5080-2026-12-26-settings`; "Find the fastest settings" with both: `5080-2026-12-26-release-checks`).

**A box is ticked only when a result exists**, and the notes name it. "Compiles" means the real compiler (CUDA 12.9 or ROCm 10), the
whole engine file, for every card in scope. "Tested" means a real model file on a real card, on the **new** engine.
Old-engine results don't count here.

The spill columns are ticked for NVIDIA results.

## Chat models

| Family (name in the file) | Written | In the app | Compiles, NVIDIA | Tested, NVIDIA | Compiles, AMD | Tested, AMD | spills to RAM, tested | spills to SSD, tested | Not working yet |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (`qwen4exp`) | [x] | [x] | [x] a | [x] b | [x] a | [ ] | [x] i | [x] i | the cases in c (r) |
| Qwen3.8 Flash-Next (`qwen4exp`) | [x] d | [x] d | [x] a | [x] l | [x] a | [ ] | [x] l | [ ] l | the same |
| NemoChonk (`nemochonk`) | [x] | [x] | [x] a | [x] e | [x] a | [ ] | [x] j | [x] j | c (r) |
| Qwen3.5 / 3.6 / 3.8 dense (`qwen35`) | [x] | [x] | [x] o | [x] o | [x] o | [ ] | [x] o | [x] o | the whole model on a card too small for its attention and context memory; c (r) |
| Qwen3.5 / 3.6 MoE (`qwen35moe`) | [x] | [x] | [x] o | [x] o | [x] o | [ ] | [x] o | [x] o | c (r) |
| Qwen3-Next, Qwen3-Coder-Next (`qwen3next`) | [x] | [x] | [x] v | [x] v | [x] y | [ ] | [x] v | [x] v | guessing not run (v) |
| gpt-oss 20b, 120b, HyperNova (`gpt-oss`) | [x] | [x] | [x] p | [x] p | [x] p | [ ] | [x] p | [x] p | c (r) |
| Gemma 4 E2B, E4B, 26B, 31B (`gemma4`) | [x] | [x] | [x] q | [x] q | [x] q | [ ] | [x] q | [x] q | c (r) |
| Gemma 3 (`gemma3`) | [x] | [x] | [x] u | [x] u | [x] y | [ ] | [x] u | [x] u | several connections; pictures |
| Llama 2 / 3, Mistral, Mixtral, TinyLlama (`llama`) | [x] | [x] | [x] s | [x] s | [x] y | [ ] | [x] s | [x] s | Mixtral (experts: takes the new path of t, never run); several connections; YaRN |
| Qwen2, Qwen2.5 (`qwen2`) | [x] | [x] | [x] s | [x] s | [x] y | [ ] | [x] s | [x] s | the same, and widths not a multiple of 256 (the 0.5B) |
| Qwen3 (`qwen3`) | [x] | [x] | [x] s | [x] s | [x] y | [ ] | [x] s | [x] s | as Llama |
| Qwen3 MoE (`qwen3moe`) | [x] | [x] | [x] t | [x] t | [x] y | [ ] | [x] t | [x] t | several connections; context memory that doesn't fit on the card |
| OLMoE (`olmoe`) | [x] | [x] | [x] t | [x] t | [x] y | [ ] | [x] t | [ ] | the same |
| DeepSeek V2 / V3 / R1, Kimi K2, Moonlight, GLM-4.7-Flash (`deepseek2`) | [x] | [x] | [x] w | [x] w | [x] y | [ ] | [x] w | [x] w | several connections; experts chosen by groups (the first V2, 236B); guessing not run (w) |
| DeepSeek V4 Flash (`deepseek4`) | [x] | [x] | [x] x | [x] x | [x] y | [ ] | [x] x | [x] x | several connections; guessing, its MTP block; its reader of whole prompts is off by default (`TIERLM_D4_PREFILL=1`) |
| Nemotron 3.5 Bolt, Super (`nemotron_h_moe`) | [x] | [x] | [x] z | [x] z | [x] z | [ ] | [x] z | [x] z | several connections; pictures |
| Inkling 2 (`inkling2`, `inkling2_loop`) | [x] | [x] | [x] aa | [x] aa | [x] bb | [ ] | [x] aa | [x] aa | several connections; guessing not run (aa) |
| SenseNova-Loop (`sensenova_loop`) | [x] | [x] | [x] bb | [x] bb | [x] bb | [ ] | [x] bb | [x] bb | pictures (bb) |
| Flint (`flint`) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | everything: not supported |

## Embedding models, images and guessing

| Part | Written | In the app | Compiles, NVIDIA | Tested, NVIDIA | Compiles, AMD | Tested, AMD | spills to RAM, tested | spills to SSD, tested | Not working yet |
|---|---|---|---|---|---|---|---|---|---|
| Embedding: BERT style, bge, MiniLM, e5 (`bert`) | [x] | [x] | [x] | [ ] | [ ] | [ ] | [ ] | [ ] | AMD; the card and the processor are ours since Dec 25, never run with a BERT file |
| Embedding: nomic-embed-text (`nomic-bert`) | [x] | [x] | [x] | [x] | [ ] | [ ] | [ ] | [ ] | AMD; the card (`5080-2026-12-25-own-buf`) and the processor (`5080-2026-12-25-joint-prompts`) are ours since Dec 25 |
| Images: `qwen3vl_merger` files, for Qwen3.5 / 3.6 / 3.8, Flash-Next and Qwen4 | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | **ours on one NVIDIA card since Dec 25** (`5080-2026-12-25-own-pics`: Qwen3.5-9B and Qwen4 run); Not working: AMD, no card, a card with no room. Qwen4's new engine reads the words it makes (`5090-2026-12-22-long-chat`), with all experts on the card or the RAM pool |
| Guessing: DFlash 2 drafter (Qwen4) | [x] | [x] | [x] a | [x] b | [x] a | [ ] | [x] k | [x] k | |
| Guessing: MTP block, Qwen4 | [x] | [x] | [x] a | [ ] h | [x] a | [ ] | [ ] | [ ] | |
| Guessing: MTP block, NemoChonk | [x] | [x] | [x] a | [x] n | [x] a | [ ] | [ ] n | [ ] n | the block itself when its experts don't fit on the card |
| Guessing: MTP block, the Qwen3.5 types | [x] | [x] | [x] o | [x] o | [x] o | [ ] | [ ] | [ ] | the block itself when it isn't all on the card |
| Guessing: MTP block, SenseNova-Loop | [x] | [x] | [x] bb | [x] bb | [x] bb | [ ] | [ ] | [ ] | the block itself when it isn't all on the card |

The old engine refuses other image files (Gemma's, Nemotron's, Qwen2.5-VL's), Bonsai 2, Phi, GLM-4.5 / 4.6 and MiniMax, so they
aren't in the scope.

## Notes

- **a** The whole engine file, NemoChonk included, for the RTX 20 to 50 and all 11 AMD targets, Dec 22 afternoon
  (`scripts\check-cards.bat`, `rebuild/results/5090-2026-12-22-qwen4-iq`, again after the SSD change, `-qwen4-ssd`, with Flash-Next, `-flash-next`, and at the end of the day, `-guess-rule`, `-chat-thinking`). The whole AMD app: for the RX 9070 family only.
- **b** Full build of `2045efc` on the 5090, UD-Q4_K_XL, UD-IQ3_XXS and NVFP4: right, long prompts timed, `rebuild/results/5090-2026-12-27-full-build` (slower with experts spilling on 8 GB: there). On the RTX 5090, same results folder: NVFP4 (speed, accuracy) and Unsloth's regular UD-Q4_K_XL (accuracy). Unsloth's
  UD-IQ3_XXS and ISTA-DASLab's IQ3_S (speed, accuracy, guessing): `rebuild/results/5090-2026-12-22-qwen4-iq`. UD-IQ3_XXS prompts at once from VRAM and RAM, as an 8 GB card, right and timed: `rebuild/results/5080-2026-12-27-iq3-prompts`. IQ1 to IQ3 weights are
  read in the experts only; in another tensor they still send the file to the old engine. NVFP4 in Chad's chat page, thinking on: `-chat-thinking`.
  UD-Q4_K_M and NVFP4 on Chad's real RTX 5080, from VRAM and RAM, 178 and 225 tok/s (his test): `rebuild/results/5080-2026-12-23-preview4`. Our own reader for long
  prompts (NVFP4 on the card, to 2,048 tokens): off by default, `5090-2026-12-23-prefill` and `-prefill-2`; with experts in RAM too, `-prefill-ram`.
- **c** Refused with a message: attention or context memory off the card, two cards, several conversations at once with gpt-oss and Gemma 4 (one at a time), and anything `engine_make` in `src/model_engine.cpp` refuses.
- **d** The same code as Qwen4, with Q2_0 experts for its UD-IQ3_XXS. Its prompts at once: UD-IQ3_XXS loaded and never replied from Dec 27 on, 0.9.13's code not checked, 0.9.14 seen; fixed Dec 28, right and timed (`5090-2026-12-28-all-models`).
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
- **k** With the model's experts in RAM (`5090-2026-12-22-qwen4b`, `-qwen4-iq`) and on the SSD (`-qwen4-ssd`); the drafter itself stays on the card. Experts can move while the next guess is made since Dec 27, on by default that night, the same text (`TIERLM_LIVE_BESIDE=0`: off; `5080-2026-12-27-check-time`). The card can work out some of the RAM experts itself, off (`TIERLM_RAMX_SHARE=auto`; `5080-2026-12-27-ram-experts`).
- **l** Both files wrote right short answers and two long replies in the server on Dec 27, with the n-gram table and (Q4_K_M) experts on the SSD (`5090-2026-12-27-every-model`). Before that accuracy only. UD-IQ3_XXS from VRAM and RAM: steady on 12 texts of 1,024 tokens, with two VRAM limits; on one other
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
- **s** `rebuild/results/5080-2026-12-25-plain`: Llama 3.2 1B and 3B, Qwen2.5 3B, Qwen3 4B, all Q8_0, against the exact answer and in short chats; spill to RAM with the last three. Flash-Next Q4_K_M in Chad's chat page on the 5090 (preview 8, 256K, q8_0, MTP): 48.6 tok/s, in `STATUS.md`. **RAM and SSD spill, long prompts, Dec 25, 8:30 PM: `5080-2026-12-25-dense-spill`** (the same files but the 1B; Qwen3.8-9B with layers in RAM too).
- **t** `rebuild/results/5080-2026-12-25-moe`: Qwen3-30B-A3B and OLMoE-0125, both Q4_K_M, against the exact answer; OLMoE also with its experts as NVFP4 (a test file made here).
- **u** `rebuild/results/5080-2026-12-25-gemma3`: 1B and 4B Q8_0, 27B Q4_K_M, against the exact answer; card, RAM and SSD; the 27B at 128K. There too: a dense model's context memory that doesn't fit on the card, in RAM (Gemma 3, Qwen3 4B, Qwen3.8-9B run; Llama and Qwen2 take the same path; NVIDIA only).
- **v** `rebuild/results/5080-2026-12-26-qwen3next`: Qwen3.6-35B-A3B rewritten in Qwen3-Next's layout (all of it, and 8 layers with 512 experts, 10 used), right against the exact answer from VRAM, RAM and SSD, both ways its files store DeltaNet. **The real Qwen3-Coder-Next Q4_K_M (48.5 GB) too**, from VRAM, RAM and SSD on the 5080 PC.
- **w** `rebuild/results/5080-2026-12-26-deepseek`: the real GLM-4.7-Flash Q4_K_M (18.3 GB) on the 5080 PC, right against the exact answer from VRAM, RAM and SSD. The other files of this row only as made-up ones in the shapes of V2-Lite and V3.
- **x** `rebuild/results/5080-2026-12-26-deepseek4`: only made-up files in V4 Flash's shape, right against the exact answer from VRAM, RAM (experts following too), a RAM pool and the SSD. **The real V4 Flash UD-IQ3_XXS (103 GB)** on the 5090 PC, from VRAM, RAM and SSD: right against the exact answer, `5090-2026-12-26-deepseek4-real`. Its prompts up to 2,048 tokens at once, with 3 layers whole on the SSD: `5090-2026-12-26-deepseek4-prompts`.

- **y** Compiled at `88749641` on Dec 26 (`scripts\check-cards.bat amd`, 5090 PC): the engine file these families run in for all 11 AMD targets, and the whole app for the RX 9070 family. Nothing run on an AMD card.
- **z** `rebuild/results/5090-2026-12-26-nemotron`: Bolt 74B (22 GB) on the card and from RAM, Super 120B Q4_K_M (70 GB) from VRAM, RAM and SSD, right against the exact answer; both timed at 128K. Compiled for RTX 20 to 50, the engine for all 11 AMD targets and the app for the RX 9070 family. Bolt from the SSD: not run. Super's draft block: `rebuild/results/5090-2026-12-26-nemotron-guesses`, right, 13% faster from VRAM and RAM, no gain from the SSD.
- **aa** `rebuild/results/5080-2026-12-26-inkling2`: Inkling 2 Mini UD-Q8_K_XL (22.9 GB) from VRAM, RAM and SSD, right against the exact answer; timed at 128K from VRAM and RAM. Prompts up to 2,048 tokens at once (`TIERLM_INK_PREFILL=0`: off), 16 at a time with many experts on the SSD. The layers a word runs three times have their experts first in VRAM (`TIERLM_LOOP_FIRST=0`: off). Compiled for RTX 20 to 50; for AMD since Dec 27 (bb). On by default; `TIERLM_INK=0`: off. **The earlier file layout (`inkling2` with `num_loops`) since Dec 27**, right on the 5090 from VRAM and RAM: `5090-2026-12-27-every-model`.
- **bb** `rebuild/results/5090-2026-12-26-sensenova`: SenseNova-Loop-9B Q8_0 and BF16 on the 5090, right against the exact answer; Q8_0 from VRAM, RAM and SSD too (a smaller card and a shorter PC made believe), its MTP block right; timed at 128K, all on the card. The code of `85545390` compiled for RTX 20 to 50, the engine for all 11 AMD targets and the app for the RX 9070 family (Dec 27). Run again on Dec 27 with the plain matrix kernel, now its default: 0.0020 from VRAM, RAM and SSD, faster (`5090-2026-12-27-dense-kernel`; Qwen3.8-27B UD-Q8_K_L and Q6_K right there too, on the card). `TIERLM_SN=0`: off.

RX 5000 cards: ROCm 10 as installed here has no library package for them (`scripts\install-rocm.bat` starts at the RX 6000).
Our own code compiles for them; ggml's AMD part may not run there. It stops mattering when ggml is gone.

- **Several connections (Dec 25):** Qwen3.5 to 3.8, Qwen4 and NemoChonk have code for them on the new engine, switched off (`TIERLM_OWN_CONNS=1`: on). Run with 2 and 4: Qwen3.8-9B Q8_0 (card), Qwen4 UD-Q4_K_M and Qwen3.6 Q6_K (card and RAM), all faster than ggml together, the first word slower with experts in RAM (since 3 PM all prompts in one pass: Qwen4 with 4 faster than ggml in round 2, slower in round 1; Qwen4 with 2 and Qwen3.6 with 2 and 4 slower in both, `5080-2026-12-25-joint-prompts`). NemoChonk: loaded, no reply yet. SSD spill with several: not run. Off, several connections still use ggml's graph for every model; gpt-oss, Gemma 4 and the rest have no code for it yet. Dense models use the plain matrix kernel since then on cards below the 5090 (Qwen3.8-9B run), since Dec 27 on every NVIDIA card (`5090-2026-12-27-dense-kernel`). `rebuild/results/5080-2026-12-25-own-conns`.
- **Dec 27, 9 PM (`rebuild/results/5080-2026-12-27-release`):** the released 0.9.13 zip on the 5080, right: Llama 3.2 3B, Gemma 3 4B and 27B, Qwen2.5 3B, Qwen3 4B, OLMoE, Qwen3.8-9B, Inkling 2, Qwen3.6, Qwen4 NVFP4 and UD-Q4_K_M (held to 8 GB), a picture with Qwen3.5-9B; GLM-4.7-Flash but for its shortest prompt.
- **Dec 27, evening (`rebuild/results/5080-2026-12-27-zip-and-guesses`):** the test4 zip on the 5080, right: Llama 3.2 3B, Gemma 3 4B and 27B, Qwen2.5 3B, Qwen3 4B, OLMoE, Qwen3.8-9B, GLM-4.7-Flash (one known wrong answer), Inkling 2 (newer layout, the first run since `85545390`), Qwen3.6 Q6_K, Qwen4 UD-Q4_K_M and NVFP4, Qwen3-Coder-Next from the SSD, pictures with Qwen3.5-9B; NemoChonk from the SSD: prompts right, replies cut off. Guessing with themselves, run with Qwen3-Next, GLM and Qwen3.6: works, slower than no guessing. Prompts from the SSD at once by default since then (Qwen3-Next run), not NemoChonk.
- **Dec 28 (`rebuild/results/5090-2026-12-28-all-models`):** four speed changes, 23 files on the 5090 with a full build, 128K, f16, off against on. 4 of 4 answers and both hidden codes in Qwen3.6, Qwen4 (NVFP4, UD-IQ3_XXS, IQ3_S, UD-Q4_K_XL, UD-Q8_K_XL), Qwen3.8-27B (Q6_K, Q3_K_S, UD-Q8_K_L), Qwen2.5-Coder-14B, Gemma 3 12B, Gemma 4 (26B, E4B), gpt-oss (20b, 120b), Bolt, Super, Inkling 2, SenseNova Q8_0, NemoChonk, Flash-Next Q4_K_M, DeepSeek V4; Moonlight as before (one sum wrong). Super's failed loads and Flash-Next UD-IQ3_XXS's missing replies fixed after that test. That code compiles for all NVIDIA and AMD targets; the last build ran Super, Flash-Next UD-IQ3_XXS and, held to 8 GB, three Qwen4 files: right, and none slower than 0.9.14.
- **Dec 28, afternoon (`rebuild/results/5080-2026-12-28-release-0915`):** 0.9.15's code, full build, on the real 5080 against 0.9.14, right: GLM-4.7-Flash (but its known wrong answer at 343 tokens), Qwen4 UD-Q4_K_M and NVFP4, Inkling 2 (newer layout), Qwen3.6 Q6_K and Gemma 3 27B from VRAM and RAM; NemoChonk UD-Q8_K_XL and Qwen3-Coder-Next from the SSD too; Qwen3.8-9B, Llama 3.2 3B, Qwen2.5 3B, Qwen3 4B, Gemma 3 4B, OLMoE on the card; pictures with Qwen3.5-9B.
- **Dec 28, 2:45 PM:** the files of Qwen3-Coder-Next, Gemma 3 27B and Inkling 2 (newer layout) are no longer on the 5080 PC (Chad had them deleted); results above stand. Qwen4 is the first model for AMD: built, never run on an AMD card (`rebuild/results/5080-2026-12-28-amd-zip`).
- **Dec 28, night (`rebuild/results/5080-2026-12-28-replies`, `-prefill`):** hidden codes in prompts to 11,291 tokens, 4 of 4 each, on the 5080: Qwen4 UD-Q4_K_M and NVFP4, Qwen3.6 Q6_K, Qwen3.8-9B Q8_0 (before the prompt kernel below was written). The whole-number prompt kernel, off by default: Qwen4 NVFP4 only.
