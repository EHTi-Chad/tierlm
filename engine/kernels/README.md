# engine/kernels: kernel library, tier P start (wave 2, line c)

| File | What |
|---|---|
| ../quant.h | GGUF formats: 29 types (adds IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, TQ1_0, TQ2_0, Q1_0, Q2_0); host/device `deq` |
| ../wdot.cuh | every block format as one shared form `Dq` (16 int8 codes + d + m, scales after the integer dot) for tiers P and T; dp4a half-unit dots; register 16-entry tables; IQ code books in shared memory |
| ../gpu.h | CUDA/HIP from one source: runtime names, wave size guard, shuffles/reductions, byte select, PDL, cp.async, bulk copies (sm_90+), one int8 tile MMA (mma.sync sm_75/sm_80+, WMMA gfx11/gfx12) |
| iq_grids.h | IQ code books, 16 bits a row (generated: tools/gen_iq_grids.py) |
| wgemv.cuh | P-tier window product: 1-16 token columns x one weight matrix, any format, 8-bit activations; host-emulated build |
| tests/ | fixtures, CPU parity of all formats, host-emulated window parity, compile check, HIP shim |

Run: `make test` (needs Python with gguf + numpy), `make check-cuda CUDA128=...`, `make check-nvcc`, `make check-hip`,
`make referee`. Or the CMake project here (`ctest`).

## Notes for the integrator

- The referee's fixture generator (rebuild/referee/parity/gen_fixtures.py) leaves out Q1_0 (gguf-py 0.19 can't decode
  it), doesn't know Q2_0, and writes IQ1_M blocks whose spread-out f16 scale is sometimes inf/NaN (768 numbers skipped).
  tests/gen_fixtures.py fixes all three (own reference decoders for Q1_0/Q2_0 from the format definitions); copy that
  into the referee. The referee's parity_cpu.cpp builds unchanged against these headers: 27/27 pass on its fixtures,
  29/29 on ours.
- `row_half<T>(row, hu, a)` keeps its 3-argument form (global code books, slow); kernels pass a `Tabs` in shared memory.
- `TLM_NO_LAUNCH` leaves out the host launch helpers (device-only builds, clang CUDA checks).
- NVFP4's per-tensor FP32 scale: `WgemvArgs::scale`, applied once per output.
