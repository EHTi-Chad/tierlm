# PLAN_NOTES: where the code says the plan is wrong or harder than it looks

Agent B, compartment 1. Each item: what PLAN.md says, what the code shows, what I suggest. Items 3 and 4 need a
decision from Chad.

1. **The Qwen4 decode engine already exists, in the ggml fork.** PLAN says the seed of the new engine is `engine/`
   (formats and dot products). The code also has `third_party/ggml/src/ggml-cuda/tlm-engine.cu` (1,700 lines, fork
   16cc67d8): a whole qwen4exp reply step (DeltaNet, gated attention with QSA, experts with per-expert scales, shared
   expert on a side stream, hc mixers, PLE), CUDA and HIP from one source, one CUDA graph per token, programmatic
   dependent launch. It is on by default (`LoadOptions::engine`) and bound by `src/model_engine.cpp`. Its only ggml
   ties are `vecdotq.cuh` (per-type dot products with ggml's q8_1 activations) and `common.cuh`. Suggest: compartment 4
   starts by porting it onto `engine/wdot.cuh` (SPLIT_PLAN N1) rather than writing a step from nothing. Note the
   activation blocks differ (ggml q8_1: 32 int8 + half2; wdot A8g: 48 bytes with two half sums).

2. **docs/GGML_CHANGES.md and docs/ggml-tierlm.patch are out of date.** They describe 17 changes in 28 files (~1,100
   lines). The pinned fork differs from its base in 46 files, +4,083/-135: the mailbox ops, a VMM region, a q8_1 cache,
   tq8, CPU kernel exports, the token engine. Anyone using the doc as the removal inventory misses a third of it.
   GGML_DEPENDENCIES.md uses the fork itself.

3. **(Decided Dec 19: (a)-(c) kept with tierlm's own CPU kernels, (d) dropped; contracts v2 cpu.h/relay.h.) Decision: what runs on the CPU without ggml.** Today ggml-cpu runs (a) RAM experts (the worker borrows ggml-cpu's
   per-type dot products), (b) whole layers placed in RAM (split mode "layers": dense models bigger than VRAM, e.g.
   README's "24 GB card, Llama 3.3 70B at 6 bits"), (c) attention over context memory in RAM (`TIERLM_KV_RAM`), (d)
   `device=cpu` (no GPU at all). Rule 3 removes ggml; rules 4 and 6 keep every family and never let a yardstick get
   slower. (a) is in the plan (compartment 7). (b)-(d) mean a CPU version of every block of every family (FAMILY_BLOCKS
   lists 39), roughly the size of the GPU kernel work again. Options: write them; or stream RAM layers' weights to the
   card for every step (likely slower than the CPU for dense decode: PCIe ~25-50 GB/s against DDR5 ~70-90 GB/s); or
   keep ggml's CPU backend for (b)-(d) only; or drop (b)-(d) with a note in the release.

4. **(Decided Dec 19: Vulkan, pre-RTX 20 and RDNA2 out of scope; no compatibility release; multi-GPU in a later phase.) Decision: cards and setups the new engine won't cover.** Rule 2 lists sm_75-sm_120 and gfx1100-1102/1200-1201
   with no Vulkan. Today tierlm also runs on Vulkan (Intel Arc and iGPUs, NVIDIA cards older than Turing, any AMD card),
   on ROCm for RDNA2 (RX 6000: BUILD.md says the ROCm build carries RDNA2 code), and on several GPUs at once as extra
   VRAM tiers (ARCHITECTURE "Several GPUs"). When ggml is removed (rule 3) those users lose tierlm. Either keep the
   ggml build as a separate "compatibility" release, or accept the drop explicitly.

5. **Weight formats missing from engine/quant.h.** It reads F32/F16/BF16, Q4_0/1, Q5_0/1, Q8_0, Q2_K-Q6_K, IQ4_NL,
   IQ4_XS, MXFP4, NVFP4, F8_E4M3. Missing: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, TQ1_0, TQ2_0. README's
   tested files include UD-IQ3_XXS (DeepSeek V4 Flash, Flash-Next, "Swift"), and Unsloth's low-bit UD files mix IQ2/IQ3
   types into otherwise K-quant files, so rule 1 ("GGUF files as they come") needs them. Also the KV types q5_0 and
   q4_0 (`LoadOptions::kv_type`).

6. **Growing context memory and lending VRAM need virtual memory, which today works on one NVIDIA card only.**
   `kv_grow_` and `lend_` use the fork's CUDA VMM region ("one CUDA card"). PLAN's Y1 win ("the model doesn't fit")
   depends on them. HIP has VMM APIs on Linux; on Windows ROCm their support is doubtful (to check on the AMD tester).
   Without VMM the contracts fall back to reserving everything at load (today's behaviour on AMD), so AMD 16 GB cards
   (Y8) may need a different answer: paged context memory (a page table the attention kernels read) is the portable
   one, at a cost in every attention kernel.

7. **"One graph per window width" is harder for some families.** DeepSeek V4's graph is rebuilt every step (its
   compressor's entries complete at positions that depend on the step; model.cpp 8239), QSA builds its sparse masks on
   the CPU or from graph inputs each step, Inkling 2 is ~8,000 small kernels a token. All three need their per-step
   shapes turned into device-side index lists the kernels read (`StepArgs` + family inputs written in `before_step`)
   before capture works. `Family::capturable()` lets them run eagerly until then.

8. **Y1's file.** PLAN's Y1 is the NVFP4 GGUF; Chad's message to the coordinator says Basalt ran "the Qwen 4 35B A3B Q4
   model" at 256K, f16 KV, 12,000 prompt / 580 reply tok/s. If Basalt's run was a Q4 GGUF (UD-Q4_K_XL or similar), the
   like-for-like yardstick is Y3, not Y1. Worth one question to Chad before the referee fixes the baseline.

9. **"Same tokens out" can't be the check for new kernels.** A changed summation order changes logits in the last
   bits; tokens then differ at the first near-tie. The referee needs, for Track N: per-layer error against the ggml
   path, then same tokens up to the first near-tie and a KL bound (SPLIT_PLAN check L). For Track S (refactors of the
   ggml path) "same tokens" holds and should be required.

10. **Sampling on the card must match the server's sampler, including its random draws.** tools/server.cpp samples with
    penalties, top-k/top-p/min-p and its own `std::mt19937`; speculative sampling needs the kept candidates. A clean way
    to keep seeded runs identical: filter and sort on the GPU, return the kept candidates (`Candidates`, at most 64),
    draw on the host with the server's RNG. Only greedy needs nothing back but the token.

11. **Prompt speed depends on kernels engine/ doesn't have yet.** 12K tok/s needs tensor-core GEMM for every weight
    type (ggml's mmq: mma.sync on NVIDIA, WMMA on RDNA, FP4 MMA on sm_120), flash attention for prefill, and chunked
    DeltaNet. `wdot.cuh` is the GEMV (decode) half only. This is the largest single kernel job (compartments 3 and 5).

12. **Turing repack "FP16 instead of BF16"**: BF16's range is larger than FP16's (max 65,504); a straight conversion can
    overflow rare large weights (norm and scale tensors, some embeddings). The repack must check each tensor's
    maximum and fall back to Q8_0 (today's `bf16_q8`) or F32 where it would overflow.

13. **DFlash drafters are safetensors**, not GGUF (dflash.cpp reads `config.json` and a safetensors header). Rule 1
    names GGUF and NVFP4; the drafter needs its own small reader in the new engine too. NVFP4 itself is a GGUF here
    (`nvidia-Qwen4-35B.NVFP4.gguf`, type 40); if "NVFP4 models" in rule 1 also means NVIDIA's ModelOpt safetensors
    checkpoints, that is a new loader tierlm doesn't have today.

14. **Compartment 0 isn't defined in PLAN.md** (only 1-9 are named in my brief). I assumed 0 = referee and measurement.

15. **The fences need a script before Track S starts**, not after: today OS calls sit in seven source files (backends.cpp,
    mapped_file.*, gpumem.cpp, ssd_keep.cpp, moe_worker.h, model.cpp) and two tools (server.cpp, devices.cpp) and vendor names in four (model.cpp, model_engine.cpp,
    backends.cpp, CMakeLists). SPLIT_PLAN S9 moves them; a fence script run by the referee on every step stops new ones.
