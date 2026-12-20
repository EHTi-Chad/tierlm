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
