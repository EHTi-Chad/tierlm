// Host pass of a CUDA build of the prompt kernels with the launch helper (tests/gemm.mk check-host): clang --cuda-host-only
// syntax check against the CUDA 12.8 headers, every format through gemm_launch.
#include "../gemm.cuh"
#include "../prefill_moe.cuh"
#include "../prefill_attn.cuh"
#include "../prefill_gdn.cuh"

cudaError_t gemm_host_check(const tlm::GemmArgs & p, cudaStream_t s, int type, int bn, bool mma) {
    return tlm::gemm_launch(type, p, bn, mma, 64, s, true, 12);
}
