# Review of engine/ (quant.h, wdot.cuh, gpu.h) at 5bc8ae0

Agent C, 2026-12-19. Read only; nothing compiled here (no CUDA or ROCm toolkit). "Check" items need a compiler or a card.

## What it covers

- **quant.h** (228 lines): GGUF type numbers (match ggml's: F32 0 ... NVFP4 40, F8_E4M3 43, checked against the fork's
  ggml.h), block sizes and bytes for 18 types, host/device decode of one number (`deq`) for each, the small-float
  helpers (half, bf16, E8M0, UE4M3, E4M3), the IQ4 and E2M1 code tables, an 8-bit activation block type for the host.
- **wdot.cuh** (273 lines): for 14 block types, the dot of 16 weights with 16 8-bit activations (a "half unit", which
  never crosses a scale group), dp4a on NVIDIA and `v_dot4` (sudot4) on RDNA3/4; `row_half` to walk a row; `a8_store` to
  quantize 32 floats into a 48-byte activation block with per-half sums (for the offset formats).
- **gpu.h** (93 lines): CUDA runtime names mapped to HIP by macros, a host-emulation mode so the device bit-work runs as
  plain C++ in tests, the dp4a wrapper, warp size 32.

Checked by reading: the bit layouts match the GGUF formats for every type I traced (Q8_0, Q4_0/1, Q5_0/1, Q4_K, Q5_K,
Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4, Q2_K, Q3_K); the Q6_K "q - 32 four bytes at once" trick is correct (no carries:
q + 96 <= 159); the E8M0 halving is right down to the subnormal case; alignment of the 32-bit loads is safe for every
block size (Q8_0/Q4_0/Q5_0/Q6_K/Q3_K use 2-byte loads, MXFP4 byte loads, the rest 4-byte loads on 4-byte-aligned
offsets).

## Does the design suit the three tiers?

**It is a good P-tier and reference layer, and only that.** The interface "one thread, 16 weights, one activation
block" fits a one-token product. It does not extend to T or B:

1. **No weight reuse across columns.** A check of k tokens needs each weight decoded once and used k times. `half()`
   takes one activation block, so a caller loops k times and re-decodes (nibble masks, table lookups, the K-quant 6-bit
   scale unpack) per column. At k = 4-8 that is the ALU bottleneck tierlm hit with dp4a-style kernels. T needs a
   different primitive: decode a tile of weights into int8 (or f16) MMA fragments once, with the per-group scales kept
   for after the integer dot.
2. **The layout is fixed to the file's blocks.** 34-byte Q8_0 blocks force 2-byte loads (8 load instructions per 16
   weights); 210-byte Q6_K the same. The PLAN's load-time repack (codes in 16-byte-aligned planes, scales apart,
   interleaved rows) is where T and B get their bandwidth; wdot has no notion of a repacked layout. Add a "layout" next to
   the type (GGUF blocks | planes | tiles) and make the GGUF-block path the reference that the repacked paths are checked
   against.
3. **No scale-after-group form.** For MMA the integer dot of a scale group comes out of the tensor core and the scale is
   applied after; `half()` applies the scale inside. The format descriptions should expose (codes as int8, scale per 16
   or 32, offset term) separately so P and T share one definition of each format.
4. **NVFP4 on B**: for decode, keep 8- or 16-bit activations (Basalt measured FP4 activations at KLD 0.107 vs 0.072,
   R). The useful B features are TMA/bulk copies, PDL and the hardware E2M1 -> f16x2 convert, which needs `sm_120a`.

## Concrete issues

1. **Table lookups from `__constant__` with per-lane indices** (`tab4` for IQ4_NL, IQ4_XS, MXFP4, NVFP4). Constant
   memory broadcasts only when all lanes read the same address; divergent indices serialise (and passing the array as a
   plain pointer may send the reads down the generic path instead). NVFP4 experts are the second-largest read of Qwen4.
   Do the 16-entry lookup in registers (byte permute of four 32-bit words holding the table, as ggml's vecdotq does) or
   from shared memory. **Check** with a microbenchmark on a card.
2. **Missing types that rule 4 implies.** IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, TQ1_0, TQ2_0, Q1_0,
   Q2_0 (ggml numbers 16-19, 21, 22, 29, 34, 35, 41, 42) have no decode or dot. README's 3070-laptop runs use
   UD-IQ3_XXS; Unsloth's UD-IQ files and low "UD-Q2/Q3" files carry IQ2/IQ3 tensors; Basalt's MTP experts are Q2_0.
   Until they exist, files with them must keep the ggml path (rule 6 fallback).
3. **HIP shuffles.** `a8_store` calls `__shfl_xor_sync(0xffffffff, v, o, 32)`. HIP's `*_sync` shuffles take a 64-bit
   mask and need a recent ROCm (and on some versions `HIP_ENABLE_WARP_SYNC_BUILTINS`); the ggml fork already tripped on
   this (16cc67d8 "HIP's macro takes four arguments"). Put shuffles, ballots and reductions behind gpu.h wrappers.
4. **Wave size.** `TLM_WS 32` is assumed. RDNA compiles wave32 by default, but check that the build passes
   `-mno-wavefrontsize64` or asserts it (newer ROCm no longer treats `warpSize` as a compile-time constant). A kernel
   accidentally built wave64 would compute wrong reductions without failing.
5. **`k4_scale_min` per half.** Both halves of a unit unpack the same 6-bit scale and min; a caller doing both halves
   in one thread pays twice. Minor at one token, matters in windows.
6. **Q3_K uses two dp4a a word** (one for the "minus 4" bits). Bytes as (lo - 4*(1-m)) via a per-byte subtract give one
   dp4a. Minor.
7. **A8g is 48 bytes per 32 activations** (q8_1 is 36). Fine for one token; a 16-column window staged in shared memory
   costs a third more space.
8. **The second NVFP4 scale.** NVIDIA's NVFP4 files have a per-tensor FP32 scale (tierlm hands it over per expert:
   `sc_gu`, `sc_down` in ggml-tlm.h). quant.h's NVFP4 is the block part only; write down where the tensor scale is applied
   so the reference and the kernels agree.
9. **gpu.h is missing what the kernels in KERNEL_LIST need**: PDL (griddepcontrol and `cudaLaunchKernelEx` with the
   programmatic-serialization attribute; plain launches on HIP), cp.async / bulk copies, MMA and WMMA wrappers, mapped
   pinned memory (`cudaHostAlloc` mapped / `hipHostMalloc` coherent) for the doorbell and the MoE mailbox, virtual memory
   (cuMemMap / hipMemMap) for context memory that grows and VRAM lending, graph kernel-node updates, event query (for
   host polling without a blocking sync), `cudaFuncSetAttribute` for over 48 KB of shared memory, device properties.
10. **Tests ran only in host emulation** ("relative error < 2e-6" against decoded weights, R: commit 5bc8ae0). The real
    `__dp4a` / `sudot4` paths and the HIP build have not run. First GPU job: the same test on a 5090 and an RDNA card.
11. **`sudot4` on gfx12**: the code enables it for gfx1200/1201 as for gfx11. **Check** that hipcc accepts
    `__builtin_amdgcn_sudot4` for gfx1200/1201 (it is a dot-insts feature; RDNA4 should have it).

## Recommendation

Keep quant.h as the single reference for formats (host decode, tests, embedding rows). Keep wdot.cuh as the P tier's
one-token dot. Before writing T kernels, add: a layout field and a repack step per format; a "decode a tile to int8/f16
fragments + scales" primitive per format; register-based 16-entry lookups; gpu.h wrappers for shuffles, PDL, async
copies and MMA. Bring the missing IQ types over from the reference formats (described in your own code) before any file
with them can leave the ggml path.
