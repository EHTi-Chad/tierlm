// Compile check of the qwen4exp family's kernels: every template made for every weight type the engine reads, for
// the CUDA targets (clang CUDA mode + CUDA 12.8 ptxas) and the HIP ones (clang -x hip with the HIP shim). Device code
// only; see ../Makefile (check-cuda, check-hip).
#include "../q4x_kernels.cuh"

namespace tlm {
namespace q4x {
#define Q4_TYPES(X) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_0) X(T_Q2_K) X(T_Q3_K) X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) \
    X(T_IQ4_NL) X(T_IQ4_XS) X(T_MXFP4) X(T_NVFP4)
#define X(T) template __global__ void k_wprod<T, 4>(const Segs); template __global__ void k_wprod<T, 8>(const Segs); \
             template __global__ void k_hcmix<T>(const MixP); template __global__ void k_expgu<T>(const ExpP); \
             template __global__ void k_expdown<T>(const DownP);
Q4_TYPES(X)
#undef X
template __global__ void k_fprod<T_F32>(const Segs);
template __global__ void k_fprod<T_F16>(const Segs);
template __global__ void k_fprod<T_BF16>(const Segs);
template __global__ void k_attn<128>(const AttP);
template __global__ void k_attn<256>(const AttP);
template __global__ void k_topk<8>(const TopkP);
template __global__ void k_topk<32>(const TopkP);
template __global__ void k_to_f32<T_F16>(const uint8_t *, float *, int64_t);
template __global__ void k_to_f32<T_BF16>(const uint8_t *, float *, int64_t);
} // namespace q4x
} // namespace tlm
