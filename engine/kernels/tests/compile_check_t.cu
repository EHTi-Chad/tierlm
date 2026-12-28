// Compile check for the tier T (int8 tile) window kernels of wave 3: the product with epilogues and the grouped experts,
// every block format. Must build for sm_75, sm_86, sm_89, sm_120 and gfx1100..1102, gfx1200/1201 (Makefile check-cuda,
// check-hip; with `wmma` counts > 0 on AMD and mma.sync in the CUDA SASS).
#include "../wgemv_epi.cuh"
#include "../experts.cuh"
#include "../wtc.cuh"
#include "../wexp_tc.cuh"

namespace tlm {

#define X(TT) template __global__ void k_wgemv_epi_t<TT>(const WgemvEpiArgs); \
              template __global__ void k_exp_gate_up_t<TT>(const ExpGuArgs); template __global__ void k_exp_down_t<TT>(const ExpDownArgs);
TLM_BLOCK_TYPES(X)
#undef X
template __global__ void k_wq8_tc<T_Q8_0>(const WgemvEpiArgs);    // (wave 8) the streamed tensor-core dense product
template __global__ void k_wq8_tc2<T_Q8_0, true>(const WgemvEpiArgs);
template __global__ void k_wq8_tc2<T_Q8_0>(const WgemvEpiArgs);   // (its v2: fragments from the ring, NVIDIA)
#define X(TT) template __global__ void k_exp_gu_tc<TT>(const ExpGuArgs); template __global__ void k_exp_down_tc<TT>(const ExpDownArgs);
X(T_NVFP4) X(T_Q4_0) X(T_Q4_1) X(T_IQ4_NL) X(T_Q4_K)                // (wave 8) the streamed tensor-core experts
#undef X
template __global__ void k_exp_gu_tc_mx<T_NVFP4, T_Q8_0>(const ExpGuArgs);     // (routed NVFP4, shared Q8_0)
template __global__ void k_exp_down_tc_mx<T_NVFP4, T_Q8_0>(const ExpDownArgs);

} // namespace tlm
