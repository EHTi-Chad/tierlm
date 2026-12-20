// Compile check of the gpt-oss family's own kernels (gpo_kernels.cuh) and of the library kernel it instantiates in a way
// engine/kernels' own checks don't (k_attn with 64-wide heads, as gpt-oss has), for the CUDA targets (clang CUDA mode +
// CUDA 12.8 ptxas) and the HIP ones (clang -x hip with engine/kernels' shim). Device code only. See ../Makefile.
#include "../gpo_kernels.cuh"
#include "../../../kernels/attn.cuh"
namespace tlm {
template __global__ void k_attn<64, KV_F16>(const AttArgs);
template __global__ void k_attn<64, KV_Q8_0>(const AttArgs);
namespace gpo {
#define GPO_CC(T) template __global__ void k_gpo_gate_up<T>(const GuArgs); template __global__ void k_gpo_down<T>(const DownArgs);
GPO_CC(T_MXFP4) GPO_CC(T_Q8_0) GPO_CC(T_Q4_K) GPO_CC(T_Q5_K) GPO_CC(T_Q6_K) GPO_CC(T_IQ4_XS) GPO_CC(T_NVFP4)
GPO_CC(T_F16) GPO_CC(T_BF16) GPO_CC(T_F32)
#undef GPO_CC
} // namespace gpo
} // namespace tlm
