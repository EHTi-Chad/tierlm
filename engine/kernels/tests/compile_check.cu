// Compile check for the kernel library's device code: every format's window product, the activation quantizer, and
// one kernel touching each gpu.h primitive (lanes, byte tables, async copies, bulk copies, dependent launch, the int8
// tile product). Nothing here runs; it must build for sm_75, sm_86, sm_89, sm_120 (CUDA) and gfx1100..1102,
// gfx1200/1201 (HIP). See engine/kernels/Makefile, targets check-cuda / check-nvcc / check-hip.
#include "../wgemv.cuh"

namespace tlm {

#define X(TT) template __global__ void k_wgemv<TT>(const WgemvArgs);
TLM_BLOCK_TYPES(X) X(T_F32) X(T_F16) X(T_BF16) X(T_F8_E4M3)
#undef X

// One warp: a 16 x 32 by 16 x 32 int8 tile product through shared memory, plus the other primitives.
__global__ void __launch_bounds__(TLM_WS) k_primitives(const int8_t * a, const int8_t * b, int32_t * c, float * f,
                                                     const uint32_t * idx, int * out) {
    __shared__ __align__(16) int8_t sa[16 * 32], sb[16 * 32];
    __shared__ __align__(16) int32_t sc[16 * 16];
    tlm_pdl_wait();
    const int lane = tlm_lane();
    for (int i = lane; i < 32; i += TLM_WS) {                       // 512 bytes each = 32 x 16 bytes
        tlm_cp_async16(sa + 16 * i, a + 16 * i);
        tlm_cp_async16(sb + 16 * i, b + 16 * i);
    }
    tlm_cp_async_commit();
    tlm_cp_async_wait<0>();
    __syncthreads();
#if defined(TLM_HAS_MMA_I8)
    tlm_mma_a fa;
    tlm_mma_b fb;
    tlm_mma_c acc;
    tlm_mma_zero(acc);
    tlm_mma_load_a(fa, sa, 32);
    tlm_mma_load_b(fb, sb, 32);
    tlm_mma(acc, fa, fb);
    tlm_mma_store(acc, sc, 16);
    __syncthreads();
    for (int i = lane; i < 256; i += TLM_WS) c[i] = sc[i];
#endif
#if defined(TLM_HAS_BULK)
    __shared__ __align__(8) uint64_t bar;
    __shared__ __align__(16) int8_t bulk[512];
    if (lane == 0) { tlm_mbar_init(&bar, 1); tlm_mbar_expect_tx(&bar, 512); tlm_bulk_g2s(bulk, a, 512, &bar); }
    __syncthreads();
    while (!tlm_mbar_try_wait(&bar, 0)) {}
    out[64 + lane] = bulk[lane];
#endif
    const float v = f[lane];
    f[TLM_WS + lane] = tlm_warp_sum(v) + tlm_warp_max<16>(v) + tlm_shfl(v, 3);
    const uint64_t bal = tlm_ballot(v > 0.0f);
    out[lane] = lut_iq4nl(idx[lane]) + lut_fp4(idx[lane]) + tlm_warp_sum((int) (bal & 0xff)) + tlm_dp4a(idx[lane], 0x01010101, 0);
    tlm_pdl_trigger();
}

} // namespace tlm

#if !defined(TLM_HIP_SHIM) && !defined(TLM_NO_LAUNCH)
// host side: the launch helpers instantiate for every format
bool tlm_compile_check_host(const tlm::WgemvArgs & p, cudaStream_t s) {
    bool ok = tlm_check_wave(0);
    for (int t = 0; t < 64; ++t) ok = tlm::wgemv_launch(t, p, s, 12, 170, true) && ok;
    return ok;
}
#endif
