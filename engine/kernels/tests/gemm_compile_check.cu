// Compile check of the prompt (prefill) kernels, compartment 5: the tiled product for every format (tier T at 64 and 128
// columns, tier P at 64, the float formats), the grouped-expert helpers, prompt attention (f16 / q8_0, head width 128 /
// 256) and the chunked DeltaNet. Must build for sm_75, sm_86, sm_89, sm_120 and gfx1100..1102, gfx1200 / 1201
// (tests/gemm.mk check-cuda, check-hip).
#include "../gemm.cuh"
#include "../prefill_moe.cuh"
#include "../prefill_attn.cuh"
#include "../prefill_gdn.cuh"

namespace tlm {

#define X(TT) template __global__ void k_gemm<TT, 64, true>(const GemmArgs); template __global__ void k_gemm<TT, 128, true>(const GemmArgs); \
              template __global__ void k_gemm<TT, 64, false>(const GemmArgs);
TLM_BLOCK_TYPES(X)
#undef X
template __global__ void k_gemm<T_NVFP4, 32, true>(const GemmArgs);
template __global__ void k_gemm_f<T_F32, 64>(const GemmArgs);
template __global__ void k_gemm_f<T_F16, 64>(const GemmArgs);
template __global__ void k_gemm_f<T_BF16, 64>(const GemmArgs);
template __global__ void k_gemm_f<T_F8_E4M3, 64>(const GemmArgs);
template __global__ void k_moe_fill<32>(const int *, int, int, int, MoePlan);
template __global__ void k_moe_fill<64>(const int *, int, int, int, MoePlan);
template __global__ void k_pf_attn<256, KV_F16>(const PfAttArgs);
template __global__ void k_pf_attn<256, KV_Q8_0>(const PfAttArgs);
template __global__ void k_pf_attn<128, KV_F16>(const PfAttArgs);
template __global__ void k_pf_attn<128, KV_Q8_0>(const PfAttArgs);

} // namespace tlm
