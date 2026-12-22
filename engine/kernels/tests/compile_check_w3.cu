// Compile check for the window kernels of wave 3 (line m): K4 with epilogues, router, hyper-connection mixer, grouped
// experts, attention prep / QSA / decode attention / combine, gated DeltaNet. Nothing here runs; it must build for
// sm_75, sm_86, sm_89, sm_120 (CUDA) and gfx1100..1102, gfx1200/1201 (HIP). Makefile targets check-cuda / check-hip /
// regs (ptxas register and spill report).
//
// Instantiated: every format for the product with epilogues and the experts (they read every expert format files
// carry); the formats routers and mixers come in for those two (F32 / F16 / BF16 as files keep them, Q8_0 after
// bf16_q8); both head widths (128, 256) and both context-memory types for attention.
#include "../wgemv_epi.cuh"
#include "../router.cuh"
#include "../hc.cuh"
#include "../experts.cuh"
#include "../attn.cuh"
#include "../gdn.cuh"

namespace tlm {

#define X(TT) template __global__ void k_wgemv_epi<TT>(const WgemvEpiArgs);
TLM_BLOCK_TYPES(X) X(T_F32) X(T_F16) X(T_BF16) X(T_F8_E4M3)
#undef X
#define X(TT) template __global__ void k_exp_gate_up<TT>(const ExpGuArgs); template __global__ void k_exp_down<TT>(const ExpDownArgs);
TLM_BLOCK_TYPES(X)
#undef X
#define X(TT) template __global__ void k_router<TT>(const RouterArgs); template __global__ void k_hc_mix<TT>(const HcMixArgs);
X(T_F32) X(T_F16) X(T_BF16) X(T_Q8_0)
#undef X
template __global__ void k_attn<128, KV_F16>(const AttArgs);
template __global__ void k_attn<128, KV_Q8_0>(const AttArgs);
template __global__ void k_attn<256, KV_F16>(const AttArgs);
template __global__ void k_attn<256, KV_Q8_0>(const AttArgs);
template __global__ void k_gdn<true, false>(const GdnArgs);
template __global__ void k_gdn<true, true>(const GdnArgs);
template __global__ void k_gdn<false, true>(const GdnArgs);

} // namespace tlm

#if !defined(TLM_HIP_SHIM) && !defined(TLM_NO_LAUNCH)
bool tlm_compile_check_w3_host(const tlm::WgemvEpiArgs & p, cudaStream_t s) {
    bool ok = true;
    for (int t = 0; t < 64; ++t) ok = tlm::wgemv_epi_launch(t, p, s, 12, 170, true) && ok;
    return ok;
}
#endif

template __global__ void tlm::k_router_x<tlm::T_BF16>(const tlm::RouterArgs);
template __global__ void tlm::k_router_x<tlm::T_F32>(const tlm::RouterArgs);
