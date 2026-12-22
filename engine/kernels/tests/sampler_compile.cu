// Compile check for the device sampler (sampler.cuh): its three kernels and the seeding kernel, for sm_75, sm_86,
// sm_89, sm_120 (clang CUDA -> PTX -> CUDA 12.8 ptxas) and gfx1100..1102, gfx1200/1201 (clang HIP with
// tests/hip_shim.h). Nothing runs. See tests/sampler_check.sh.
#include "../sampler.cuh"

namespace tlm {
// (external copies of the kernels, so device-only builds keep them)
__global__ void __launch_bounds__(kSmpThreads) cc_smp_select(const SmpJob j) { __shared__ SmpSelectSh sh; smp_select_body(j, (int) blockIdx.x, (int) blockIdx.y, sh); }
__global__ void __launch_bounds__(kSmpThreads) cc_smp_finish(const SmpJob j) { __shared__ SmpFinishSh sh; smp_finish_body(j, (int) blockIdx.x, sh); }
__global__ void __launch_bounds__(kSmpThreads) cc_smp_resolve(const SmpJob j) { __shared__ SmpResolveSh sh; smp_resolve_body(j, sh); }
__global__ void __launch_bounds__(kSmpThreads) cc_smp_select_at(const SmpJob * jp) { __shared__ SmpSelectSh sh; tlm_pdl_wait(); const SmpJob j = *jp; smp_select_body(j, (int) blockIdx.x, (int) blockIdx.y, sh); }
__global__ void __launch_bounds__(kSmpThreads) cc_smp_finish_at(const SmpJob * jp) { __shared__ SmpFinishSh sh; tlm_pdl_wait(); const SmpJob j = *jp; smp_finish_body(j, (int) blockIdx.x, sh); }
__global__ void __launch_bounds__(kSmpThreads) cc_smp_resolve_at(const SmpJob * jp) { __shared__ SmpResolveSh sh; tlm_pdl_wait(); const SmpJob j = *jp; smp_resolve_body(j, sh); }
__global__ void cc_smp_seed(SmpMt * m, uint32_t seed) { if (threadIdx.x == 0) smp_mt_seed(*m, seed); }
} // namespace tlm

#if !defined(TLM_HIP_SHIM) && !defined(TLM_NO_LAUNCH)
bool tlm_sampler_compile_check_host(tlm::SmpJob & j, cudaStream_t s) {
    return tlm::smp_prepare(j) && tlm::smp_launch(j, s) && tlm::smp_seed(j.rng, 42, s);
}
#endif
