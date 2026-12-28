// Compile check of the qwen4exp family's own kernels (q4x_kernels.cuh, q4x_dflash.cuh) for the CUDA targets (clang CUDA mode + CUDA 12.8
// ptxas) and the HIP ones (clang -x hip with engine/kernels' shim). Device code only; line m's kernels, which the engine
// also runs, have their own check (engine/kernels: check-cuda, check-hip). See ../Makefile.
#include "../q4x_kernels.cuh"
#include "../q4x_dflash.cuh"
#include "../q4x_hcfused.cuh"
#include "../q4x_hcread.cuh"
#include "../../../kernels/wexp_pipe.cuh"       // (the experts of TIERLM_Q4X_EXP2=1; plain kernels, so including them checks them)
namespace tlm {
namespace q4x {
template __global__ void k_to_f32<T_F16>(const uint8_t *, float *, int64_t);
template __global__ void k_to_f32<T_BF16>(const uint8_t *, float *, int64_t);
template __global__ void k_hc_fused<T_Q8_0, T_Q8_0>(const HcFusedArgs);
template __global__ void k_gdn_mid<T_Q8_0, T_Q8_0>(const GdnMidArgs);
template __global__ void k_hc_down<T_Q8_0>(const HcNormArgs, const WgemvEpiArgs);
#if !defined(TLM_HIP)
template __global__ void k_hc_read<2048, 256, 1>(const HcReadArgs);
template __global__ void k_hc_read<2048, 256, 8>(const HcReadArgs);
template __global__ void k_hc_read<2048, 256, 16>(const HcReadArgs);
#endif
template __global__ void k_hc_mix4<T_Q8_0>(const HcMixArgs, float *, int *);
} // namespace q4x
} // namespace tlm
