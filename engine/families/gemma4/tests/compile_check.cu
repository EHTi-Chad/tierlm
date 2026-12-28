// Compile check of the gemma4 family's own kernels (g4_kernels.cuh) and of the library kernels it instantiates in ways
// engine/kernels' own checks may not (the experts' down kernel with float weights for F16 / BF16 / F32 dense MLPs), for the
// CUDA targets (clang CUDA mode + CUDA 12.8 ptxas) and the HIP ones (clang -x hip with engine/kernels' shim). Device code
// only. See ../Makefile.
#if defined(TLM_HIP_SHIM)   // (engine/kernels' compile-check shim has no tanhf; ROCm's headers do. A stand-in, checks only)
extern "C" __device__ inline float tanhf(float a) { const float e = __builtin_expf(2.0f * a); return (e - 1.0f) / (e + 1.0f); }
#endif
#include "../g4_kernels.cuh"
namespace tlm {
namespace g4 {
template __global__ void k_g4_exp_gate_up<T_Q8_0>(const ExpGuArgs);
template __global__ void k_g4_exp_gate_up<T_Q4_K>(const ExpGuArgs);
template __global__ void k_g4_exp_gate_up<T_Q6_K>(const ExpGuArgs);
template __global__ void k_g4_exp_gate_up<T_MXFP4>(const ExpGuArgs);
template __global__ void k_g4_exp_gate_up<T_IQ4_XS>(const ExpGuArgs);
template __global__ void k_g4_exp_gate_up<T_F32>(const ExpGuArgs);
template __global__ void k_g4_exp_gate_up<T_F16>(const ExpGuArgs);
template __global__ void k_g4_exp_gate_up<T_BF16>(const ExpGuArgs);
template __global__ void k_g4_attn<512>(const AttArgs);
} // namespace g4
template __global__ void k_exp_down<T_F32>(const ExpDownArgs);
template __global__ void k_exp_down<T_F16>(const ExpDownArgs);
template __global__ void k_exp_down<T_BF16>(const ExpDownArgs);
template __global__ void k_attn<128, KV_F16>(const AttArgs);
template __global__ void k_attn<256, KV_F16>(const AttArgs);
} // namespace tlm
