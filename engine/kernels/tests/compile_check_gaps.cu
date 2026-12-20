// Compile check for the wave 7 kernels (kernel gaps): step inputs, embedding rows, dense gated FFN (P and T), the
// experts with a shared expert of its own type (P and T), the one-launch DeltaNet commit, the n-gram block (PLE),
// M-RoPE in the attention prep, attention on the f16 tiles. Nothing
// here runs; it must build for sm_75, sm_86, sm_89, sm_120 (CUDA) and gfx1100..1102, gfx1200/1201 (HIP).
//
// Mixed expert pairs instantiated: the ones files are known to carry (NVIDIA's NVFP4 Qwen GGUFs: shared Q8_0; Unsloth UD
// files: routed Q2_K..Q6_K / IQ-quants with a Q8_0 / Q6_K / BF16 shared expert). A family instantiates the pairs it needs.
#include "../step.cuh"
#include "../ffn.cuh"
#include "../experts.cuh"
#include "../gdn.cuh"
#include "../ple.cuh"
#include "../attn.cuh"
#include "../attn_t.cuh"

namespace tlm {

#define X(TT) template __global__ void k_ffn_gate_up<TT>(const FfnGuArgs); template __global__ void k_ffn_gate_up_t<TT>(const FfnGuArgs);
TLM_BLOCK_TYPES(X)
#undef X
#define X(TT) template __global__ void k_ffn_gate_up<TT>(const FfnGuArgs);
X(T_F32) X(T_F16) X(T_BF16)
#undef X
#define MX(TR, TS) template __global__ void k_exp_gate_up_mx<TR, TS>(const ExpGuArgs); template __global__ void k_exp_down_mx<TR, TS>(const ExpDownArgs);
#define MXT(TR, TS) MX(TR, TS) template __global__ void k_exp_gate_up_t_mx<TR, TS>(const ExpGuArgs); template __global__ void k_exp_down_t_mx<TR, TS>(const ExpDownArgs);
MXT(T_NVFP4, T_Q8_0) MXT(T_MXFP4, T_Q8_0) MXT(T_Q4_K, T_Q8_0) MXT(T_Q3_K, T_Q8_0) MXT(T_Q2_K, T_Q8_0) MXT(T_Q5_K, T_Q8_0)
MXT(T_Q4_K, T_Q6_K) MXT(T_IQ2_XS, T_Q6_K) MXT(T_IQ3_XXS, T_Q8_0) MXT(T_IQ4_XS, T_Q8_0)
MX(T_Q4_K, T_BF16) MX(T_NVFP4, T_BF16)
#undef MXT
#undef MX
template __global__ void k_attn_t<128, KV_F16>(const PfAttArgs);
template __global__ void k_attn_t<128, KV_Q8_0>(const PfAttArgs);
template __global__ void k_attn_t<256, KV_F16>(const PfAttArgs);
template __global__ void k_attn_t<256, KV_Q8_0>(const PfAttArgs);

} // namespace tlm
