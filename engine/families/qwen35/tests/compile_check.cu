// Compile check of the qwen35 family's own kernels (q35_kernels.cuh) and of the library kernels it instantiates in ways
// engine/kernels' own checks don't (the experts kernels with float weights: dense SwiGLU FFNs of F16 / BF16 / F32 files
// run as the shared slot alone), for the CUDA targets (clang CUDA mode + CUDA 12.8 ptxas) and the HIP ones (clang -x hip
// with engine/kernels' shim). Device code only. See ../Makefile.
#include "../q35_kernels.cuh"
#include "../../../kernels/experts.cuh"
namespace tlm {
template __global__ void k_exp_gate_up<T_F32>(const ExpGuArgs);
template __global__ void k_exp_gate_up<T_F16>(const ExpGuArgs);
template __global__ void k_exp_gate_up<T_BF16>(const ExpGuArgs);
template __global__ void k_exp_down<T_F32>(const ExpDownArgs);
template __global__ void k_exp_down<T_F16>(const ExpDownArgs);
template __global__ void k_exp_down<T_BF16>(const ExpDownArgs);
} // namespace tlm
