# tierlm engine rebuild: shared brief for every agent

The full plan is a doc Chad reads; this file is the part every agent needs. If this file and your own brief disagree, your brief wins; if either disagrees with the code, report it rather than guess.

## Rules (fixed; changing one is Chad's decision)

1. Runs GGUF files from Hugging Face as they come, plus NVFP4 models. No converted or engine-specific file formats.
2. NVIDIA RTX 20, 30, 40, 50 (sm_75, sm_80/86, sm_89, sm_120) built with CUDA 12.8. AMD RX 7700/7800/7900 (gfx1100-1102) and RX 9060/9070 (gfx1200/1201) built with the latest ROCm. No Vulkan.
3. **No ggml in the new engine**: its own GGUF loading, VRAM/RAM/SSD placement and kernels. The seed is the standalone `engine/` folder (engine/quant.h, engine/wdot.cuh, engine/gpu.h, added Dec 19). The current ggml-based releases keep shipping until the new engine covers every model family; then ggml is removed.
4. Every model family tierlm supports today stays supported on NVIDIA and AMD (see README "Supported models": llama, qwen2, qwen3, qwen3moe, olmoe, qwen35, qwen35moe, qwen3next, qwen4exp, flint, gpt-oss, deepseek2, deepseek4, gemma3, gemma4, inkling2, inkling2_loop, sensenova_loop, nemotron_h_moe, nemochonk, plus bert / nomic-bert embeddings and mmproj vision).
5. Speed: over 500 tok/s on Y1's reply (Basalt does 580); at least 75% of Basalt elsewhere on the same model, card and settings. Below 50% at a phase gate = stop and rethink.
6. Never slower or less accurate than the current release on any yardstick. New paths get a setting with the old path as fallback.
7. Accuracy first: a kernel must match its reference before its speed counts.
8. Basalt's source (read-only, /home/claude/ref/basalt/basalt-main) is for ideas only. Never copy its code, identifiers-for-identifiers structure, or comments. Describe ideas in your own words.

## Architecture (target)

1. Core (model-agnostic): GGUF reading, tensor placement in VRAM/RAM/SSD, context-memory pool that grows with the chat, expert tiers and live expert moves, RAM-expert CPU worker (the "MoE mailbox"), captured-graph registry, sampler. Never names a model or a GPU vendor.
2. Load-time repack: each tensor into the fastest in-memory layout for the card it landed on (e.g. BF16 to Q8_0 as `bf16_q8` already does; FP16 instead of BF16 on Turing; interleaved rows; a draft vocabulary from the tokenizer). The file on disk never changes.
3. Kernel library: one source tree compiled for CUDA and HIP, three tiers:
   - P (portable): CUDA/HIP common subset (dp4a/sdot4, FP16); runs on every target card; the parity baseline.
   - T (tensor-core tuned): mma.sync on NVIDIA, WMMA on AMD.
   - B (Blackwell sm_120): native NVFP4/FP8 tensor cores, TMA, programmatic dependent launch.
4. Model families: each family is a recipe of shared blocks recorded as one CUDA/HIP graph per window width; the most-used families (qwen4exp, qwen35/qwen35moe, gpt-oss, gemma4) also get a hand-tuned fused step.

Fences (checked by scripts): shared code never names a model; only src/platform/ uses OS calls; only the kernel library's backend headers name CUDA or HIP.

## Yardsticks

| # | Run | PC | Basalt | tierlm now |
|---|---|---|---|---|
| Y1 | Prompt "Create a C++ class called human. It must have 20 properties and all of the required methods to make it a class. Please comment throughout it.", Qwen4-35B-A3B NVFP4, 256K context, f16 KV, 1 connection, guessing as each engine sets it | RTX 5090 (9950X3D, 64 GB DDR5-6000, Windows) | ~12,000 tok/s prompt, 580 tok/s reply | ~4,400 prompt (37K-token prompt), 185 reply at best |
| Y2 | Y1 with guessing off | 5090 | published ~313 (to re-measure) | 176 (5.7 ms/word, 5.45 ms GPU) |
| Y3 | Y1 on Unsloth UD-Q4_K_XL GGUF | 5090 | - | to measure |
| Y4 | Y3 with tierlm VRAM limit 16 GB | 5090 | - | to measure |
| Y5 | Y3 on RTX 5080, 128K | 5080 | - | to measure |
| Y6 | Qwen4 Q4_K_M, 32K, experts in RAM | RTX 3070 laptop | - | to measure |
| Y7 | Y6 settings | RTX 2070 Super desktop (Linux Mint) | - | to measure |
| Y8 | Qwen4 Q4, 128K, 8-bit KV | AMD tester 16 GB card | - | goal 60 tok/s |

See docs/ENGINE_PLAN.md for today's measurements (nsys breakdown of the 5.45 ms).

## Working rules for agents

- Repo: /home/claude/src/tierlm, local branch `rebuild` (from origin/engine 5bc8ae0). Never push, never pull/reset, never touch other branches. Write only inside your own folder under rebuild/. Do not edit src/, engine/, tools/, web/ or third_party/.
- Commit your work in your folder with author `ehti-chad <chad@ehti.ca>`. No session links or URLs to claude.ai in commit messages.
- There is no GPU and no CUDA/ROCm toolkit here. You can read code, write documents and scripts, and run Python/bash/gcc on the CPU. Say plainly what you could not verify.
- Chad's PCs: 5090 PC builds in C:\dev\tierlm (Visual Studio 2022 x64 Native Tools; models in G:\Models laid out as <publisher>\<model>\ with mtp/mmproj subfolders; SSD tier on G:\Load-Space). C:\tierlm is the copy he runs; never write there.
- Plain, specific English in deliverables. Numbers with units. Short.

## Decisions from Chad (Dec 19, evening)

- CPU work kept, with tierlm's own CPU kernels (no ggml-cpu): experts in RAM, whole layers in RAM, context memory (attention) in RAM. CPU-only mode (no GPU) is dropped.
- One model across two GPUs: kept, in a later phase (single card first).
- Basalt's Y1 run (580 tok/s) used Basalt's own NVFP4 pack; tierlm's Y1 uses NVIDIA's NVFP4 Qwen4 GGUF.
- NVFP4 = NVFP4 inside GGUF files (safetensors reader later, if ever). Builds use CUDA 12.8.
- Compartment 4 ports the existing Qwen4 token step (tlm-engine.cu in the ggml fork) into the ggml-free engine rather than starting over.
- This chat is the only tierlm project chat. Chad's 5090 PC is off limits until he frees it.
- Reply target on Y1: about 500 tok/s. 580 (Basalt) is a stretch goal, not a rule.
- DFlash 2 drafter: the new engine keeps a small safetensors reader for drafter files only (tierlm has read RadixArk's DFlash 2 drafter since 0.9.11, approved by Chad). "No converted formats" is about model files.
- Vulkan and pre-RTX-20 NVIDIA are out of scope (Chad: CUDA and ROCm only). RX 5000 and 6000 (RDNA1/2) are in since Dec 22 (Chad). No ggml compatibility release is planned.
- OS-specific code lives in one place: src/platform/ (engine/ code calls it; no engine/platform/).
- Ownership for wave 2 is in rebuild/review/REVIEW_WAVE1.md section 10. Only line a edits CMakeLists.txt, src/model.cpp and src/model.h. Other lines build their pieces with their own small CMake file inside their folder; the integrator wires them into the main build.
- Speed bar raised (Dec 19, 23:43): at least 85% of Basalt on the same model, card and settings (was 75%). Y1 reply: about 500 tok/s (85% of 580 = 493); Y2 plain: about 266 tok/s (85% of 313). Today: 60% on a plain GGUF (189 vs 313).
- Builds use CUDA 12.9 for now (12.8 isn't installed on the 5090 PC; both cover sm_75-sm_120).

### 2026-12-20 15:00: new speed goal (replaces the 85% bar and the ~500 tok/s target)
- Goal is as fast as actually possible and as accurate as possible. No "good enough" percentage.
- Use Basalt's working methods to get there: study its hot path (decode step, window checks, DFlash drafter, kernels, launch shapes, fusion, memory layout) and write our own C++/CUDA/HIP that does the same things. Still no copied code.
- Nothing in the new engine counts as done until it beats today's engine on Chad's 5090, measured on the card.
- Accuracy rule (follows from the above): tier T (tensor cores) is the default where it exists and no longer has to match tier P bit for bit; it is checked against a double/CPU reference. Kept rule, as in Basalt: within one kernel family a token's numbers must not depend on the window width, so guessing never changes output.
