// Compile check of the RAM-expert mailbox kernels (mailbox.cuh): sm_75, sm_86, sm_89, sm_120 and gfx1100..1102,
// gfx1200/1201 (tests/mailbox_test.mk check-cuda / check-hip). Nothing here runs.
#include "../mailbox.cuh"

namespace tlm {
template __global__ void k_mbx_post<256>(const MbxPostArgs);
template __global__ void k_mbx_combine<128>(const MbxCombArgs);
} // namespace tlm

#if !defined(TLM_HIP_SHIM) && !defined(TLM_NO_LAUNCH)
bool tlm_mailbox_compile_host(const tlm::MbxPostArgs & p, const tlm::MbxCombArgs & c, cudaStream_t s) {
    return tlm::mbx_post_launch(p, s, 12, true) == cudaSuccess && tlm::mbx_combine_launch(c, s, 12, true) == cudaSuccess;
}
#endif
