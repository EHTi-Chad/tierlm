# Integration notes (integrator's to-do when merging wave 2)

## Line f (w2-f, c908699): sampler moved to src/sampler.*
- Add src/sampler.cpp to tierlm_core (see rebuild/sampler-tests/CMAKE_CHANGES.md) or tierlm-server won't link.
- Follow-ups: src/speculate.cpp still has its own accept code (switch to accept_by_match / accept_by_ratio); tools/logits.cpp keeps a test-only sampler.
- Contract mismatches for line a to fix in contracts: top_k 0 means 1024 today (not "off"); 64 candidates too few; the RNG runs on across tokens, so a per-call seed can't reproduce it; add the accept step.
- The random draw is library-defined: the same seed gives different tokens on MSVC vs libstdc++ (pre-existing).

## Line c (w2-c, 0971977): 11 new weight types, gpu.h wrappers, window GEMV
- Replace the referee's fixture generator with engine/kernels/tests/gen_fixtures.py (adds Q1_0/Q2_0, fixes non-finite IQ1_M scales).
- First GPU job on the 5090: engine/kernels/tests/kernels_gpu.cu (`make gpu-test`) to check MMA lane layouts at run time.
- Open: K-quant scale unpack per half, 48-byte activation block, GPU virtual memory and graph-node updates in gpu.h; small register spills (4-16 B) in a few GEMV kernels.
- gpu.h refuses wave64 HIP builds; RDNA3/4 must build wave32 (the HIP default on gfx11/gfx12).
- Compile checks were done with clang-18 + CUDA 12.8 ptxas and with nvcc 13.0; a real nvcc 12.8 build still has to happen on Chad's PC.

## Line d (w2-d, 8c2c0da..899d370): CPU kernels in engine/cpu/
- Parity passes at all five dispatch levels (246 checks). Speed numbers from this box are not trustworthy (overloaded, ~1 core): re-benchmark on Chad's PCs (9950X3D, 9800X3D, 5900HX laptop, i9-9900K).
- Open: grouped multi-token layout or CPU repack for 4-token passes; slow scalar Q6_K/IQ4_XS/NVFP4; no SSE4/AVX1 level; multi-token attention slow; the 11 new formats from line c to add; q4_0/q5_0 context memory; MLA attention.
- Thread pinning to move into src/platform/.
- Contracts (line a): ExpertPart::scale is device-side; the CPU worker needs a host copy.

## Line e (w2-e, b886c59): ggml-free GGUF reader in engine/core/, tools/gguf_diff.cpp
- 76 files / 86 comparisons vs gguf-py: 0 differences; 85/85 identical vs ggml's reader; corruption sweep clean under ASan+UBSan.
- Move engine/core/os_map.* into src/platform/; its Windows half has never been compiled.
- Apply line a's rename of GgufModel when merging.
- Stricter than ggml: refuses tensors running past end of file and inconsistent split sets (could reject a broken file ggml accepted; surface a clear message in the app).
- Caps: 16M items per array, 1M keys, 4M tensors; u64 above INT64_MAX refused.
- tiny_dflash.py writes no GGUF; tiny_deepseek4_hf.py fails in transformers (check).

## Line b (w2-b, 82c9474..c4e9b1f): referee fixes, tools/logits.cpp switches
- Fixed a wave-1 bug: the gate called tierlm-logits without the model argument (would have failed on the first PC run).
- logits.cpp only syntax-checked; build it in the merged tree (CPU build with the fork copy) before any PC run.
- Check L needs producers to write whole vectors (TIERLM_TRACE_DIR / TIERLM_TRACE_POS) and a final trace; check G needs graph-hash lines: give both to line a / compartment 4 (see rebuild/referee/TRACE_FORMAT.md).
- On the first PC run, set check L tolerances to at least 3x the baseline's worst.
- Q2_0 type id 42 is the fork's number (gguf-py lacks it): confirm against a published file before the engine accepts it.
- gate.bat does not catch a SUBST drive or junction pointing at C:\tierlm (acceptable; documented).

## Found on Chad's PC (first MSVC build, Dec 19)
- MSVC has a global ::type_info, so `using namespace tlm;` + `type_info(t)` is ambiguous (C2872). Parity files now call tlm::type_info. After waves 3l/3m merge: rename tlm::type_info to tlm::qtype_info everywhere (engine/quant.h, engine/cpu, engine/kernels, engine/include/tlm/tensor.h) so engine code builds on MSVC.
- The main CUDA 12.9 build of the split tree (src/model/*) succeeded on Windows.

## Line l (w3-l, ..65ec15a): CPU worker + 11 new types in engine/cpu
- Parity 326/326 at all five levels; fake-GPU worker test passes (ASan+UBSan).
- Rule 6 unproven for the new IQ types vs ggml-cpu: measure on Chad's PCs.
- 4-token passes only ~1.4x one token: grouped/repack layout needs a numerics decision (32-number input scale blocks integer accumulation across units).
- Contract gaps for compartment 1: HostCache lacks ring size/kind (AttnJob carries them); who clears `failed` (begin() does for now); CpuLayers::run needs a family-owned Barrier; rings must be >= window + max_tok - 1 rows.

## Line m (w3-m, b9cf340..85952fb): Qwen4 window kernels in engine/kernels
- 129/129 host-emulated parity; widths 1-16 bit-identical; compile-checked sm_75/86/89/120 and gfx1100-1102/1200/1201.
- Spills 4-20 B in ~30 kernels; worst experts gate/up Q6_K/Q3_K on sm_120 (44 B): measure on the 5090 before deciding on __launch_bounds__.
- Not done: PLE, head partials, drafter kernels, T-tier attention, one-launch commit for all layers, router folded into the mixer.
- Call order for line h: engine/kernels/README.md, "Qwen4 step".

## Line k (w3-k, 76ff468..89983dd): GPU sampler + on-device accept; speculate.cpp uses sampler.*
- 241,963 host-emulated checks match src/sampler.* bit for bit (tokens, distributions, generator state); vocab 248,320 covered.
- R10 done: speculate.cpp accept via accept_by_match/accept_by_ratio; 1,369 tiny-test calls + 108 server chats identical.
- Windows: MSVC's expf and std::uniform_real differ from glibc/libstdc++: the GPU sampler matches Linux hosts; on Windows either refuse the GPU sampler or use the engine's own expf/draw on the host too (decide before the GPU sampler is on by default).
- tlm::Sampler class adapter not written (needs the backend stream type). NaN-logit rows may order differently on the GPU. HIP builds must keep float32 denormals.

## Held back from the PC bundle (merge after the NVFP4 baseline run)
- w3-j (loader split S2/S3/S9, byte-identical on Linux): its Windows src/platform halves have never been compiled.
- w3-h (Qwen4 port to engine/families/qwen4exp): width 1 verified; windows of 2+ tokens regressed after switching to line m's kernels (suspects: T vs P tier arithmetic, commits inside window graphs, k_exp_down(_t) y store for columns > 0). Needs line m's follow-ups: a shared-expert slot of a different weight type, the PLE block, a one-launch GDN commit, and an answer on whether T and P tiers are bit-identical.
