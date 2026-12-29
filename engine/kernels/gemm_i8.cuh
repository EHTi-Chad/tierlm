// tierlm engine, kernel library: the prompt's dense products in whole numbers over runs of 128 (NVIDIA sm_80+), for every block weight type but the code book ones.
//
// gemm_q8.cuh and gemm_u8.cuh turn the sums into floats and scale them after every 32 (or 16) numbers of K, because that is how the file's weights and A8g's inputs
// are scaled: most of their time. Here both sides are first rewritten with one scale for 128 numbers, so four tile products add up as integers before one float step.
//
//   a run     128 int8 codes, then their float scale and 12 spare bytes: 144 bytes (eight rows' loads touch 32 different banks)
//   a tile    128 rows' (or columns') runs in one piece, 18 KB: a block's stage is two whole tiles, fetched by one copy each (cp.async.bulk, sm_90+; elsewhere 16 bytes
//             a thread at a time). Row by row the copies held the kernel back: RTX 5080, 8,192 x 2,048 by 4,096 columns: 0.65 ms, tiles 0.55, by bulk copies 0.49; gemm_q8.cuh 0.97
//   k_gi8_w   a slice of the matrix as runs, k_gi8_x: the inputs (A8g) as runs; codes -127..127, the run's largest number at 127
//   k_gemm_i8 gemm_q8.cuh's shape: 128 rows x 128 columns a block, a run a stage, the next one on its way while one is multiplied
// The numbers are rounded a second time, so not the same bits as the other kernels'. Whole rows added up as integers: learned from Basalt's prompt products (MIT,
// src/prefill/i8_gemm.cu: one scale a row); runs of 128 are ours, finer for about the same work.
#pragma once
#include "gemm_u8.cuh"

namespace tlm {

constexpr int kGi8Run = 128, kGi8Bytes = 144;
struct __align__(16) Gi8Stage { uint8_t w[kGq8B * kGi8Bytes], x[kGq8B * kGi8Bytes]; };
static constexpr size_t gemm_i8_smem() { return 2 * sizeof(Gi8Stage) + 16; }
constexpr int64_t kGi8Tile = (int64_t) kGq8B * kGi8Bytes;
// bytes n rows (or columns) of K numbers take
static constexpr int64_t gi8_bytes(int64_t n, int K) { return (n + kGq8B - 1) / kGq8B * (K / kGi8Run) * kGi8Tile; }
// where run g of row r lies, runs a row
static __device__ __forceinline__ int64_t gi8_at(int64_t r, int g, int runs) { return (r / kGq8B * runs + g) * kGi8Tile + r % kGq8B * kGi8Bytes; }
template <int T> constexpr bool gi8_type() { return T != T_Q2_K && !IsFloat<T>::v && W<T>::GRID < 0; }
static inline bool gemm_i8_ok(const GemmArgs & p, int parts) { return !p.t_exp && !p.in_idx && !p.exp_scale && p.K % (kGi8Run * parts) == 0; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// a warp's 128 numbers, 4 a lane, as a run at out
static __device__ __forceinline__ void gi8_put(uint8_t * out, const float (&v)[4]) {
    const int lane = tlm_lane();
    float mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) mx = fmaxf(mx, fabsf(v[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float r = mx > 0.0f ? 127.0f / mx : 0.0f;
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) w |= ((uint32_t) __float2int_rn(v[i] * r) & 255u) << (8 * i);
    ((uint32_t *) out)[lane] = w;
    if (lane == 0) *(float *) (out + kGi8Run) = mx * (1.0f / 127.0f);
}
static __device__ __forceinline__ void gi8_ldm4(uint32_t & a, uint32_t & b, uint32_t & c, uint32_t & d, const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"((unsigned) __cvta_generic_to_shared(p)));
}
#endif

// Grid (ceil(K / 128 / 8), M); 256 threads, a warp a run
template <int T>
__global__ void __launch_bounds__(256) k_gi8_w(const uint8_t * w, int64_t row_bytes, int K, uint8_t * out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (gi8_type<T>()) {
        const int g = (int) blockIdx.x * 8 + (int) threadIdx.x / 32, lane = tlm_lane(), u = 4 * g + lane / 8, h = lane / 4 % 2;
        const bool on = g < K / kGi8Run;
        Dq d{};
        const Tabs tb{};
        if (on) d = W<T>::dq(w + (int64_t) blockIdx.y * row_bytes + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, h, tb);     // (weights don't change: before the wait)
        tlm_pdl_wait();                             // (the slice before this one is still being read)
        if (on) {
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = (float) (int8_t) ((uint32_t) d.q[lane % 4] >> (8 * i)) * d.d + (W<T>::OFF ? d.m : 0.0f);
            gi8_put(out + gi8_at(blockIdx.y, g, K / kGi8Run), v);
        }
        tlm_pdl_trigger();
    }
#endif
}
// Grid (ceil(K / 128 / 8), N); 256 threads, a warp a run
__global__ void __launch_bounds__(256) k_gi8_x(const A8g * x, int xs, int K, uint8_t * out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    tlm_pdl_wait();
    const int g = (int) blockIdx.x * 8 + (int) threadIdx.x / 32, lane = tlm_lane();
    if (g < K / kGi8Run) {
        const A8g & a = x[(size_t) blockIdx.y * xs + 4 * g + lane / 8];
        const uint32_t q = ((const uint32_t *) a.q)[lane % 8];
        const float dd = a.d;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (float) (int8_t) (q >> (8 * i)) * dd;
        gi8_put(out + gi8_at(blockIdx.y, g, K / kGi8Run), v);
    }
    tlm_pdl_trigger();
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
static __device__ __forceinline__ void gi8_bulk(void * d, const void * s, uint64_t * bar) {
    const unsigned b = (unsigned) __cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"((unsigned) kGi8Tile) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"((unsigned) __cvta_generic_to_shared(d)), "l"(s), "r"((unsigned) kGi8Tile), "r"(b) : "memory");
}
static __device__ __forceinline__ void gi8_wait(uint64_t * bar, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n" :: "r"((unsigned) __cvta_generic_to_shared(bar)), "r"(phase) : "memory");
}
#endif
// Grid (ceil(N / 128), ceil(M / 128), parts); 512 threads. p.w: the rows' tiles, x: the inputs' (p.x, p.row_bytes aren't used). BULK: sm_90+ only
template <bool BULK>
__global__ void TLM_LB1(512) k_gemm_i8(const GemmArgs p, const uint8_t * x, int64_t part_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    TLM_DYN_SMEM(uint8_t, raw);
    Gi8Stage * sm = (Gi8Stage *) raw;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, wr = warp / 4, wc = warp % 4, g = lane >> 2, t = lane & 3;
    const int r0 = (int) blockIdx.y * kGq8B, c0 = (int) blockIdx.x * kGq8B, nst = p.K / kGi8Run / (int) gridDim.z, k0 = (int) blockIdx.z * nst;
    const int runs = p.K / kGi8Run;
    uint64_t * bar = (uint64_t *) (raw + 2 * sizeof(Gi8Stage));     // (BULK) a stage's two tiles have landed
    auto issue = [&](int buf, int s) {
        Gi8Stage & b = sm[buf];
        const uint8_t * fw = p.w + gi8_at(r0, k0 + s, runs), * fx = x + gi8_at(c0, k0 + s, runs);
#if __CUDA_ARCH__ >= 900
        if (BULK) { if (tid == 0) { gi8_bulk(b.w, fw, bar + buf); gi8_bulk(b.x, fx, bar + buf); } return; }
#endif
        for (int i = tid; i < kGq8B * 9; i += kGq8Threads) { tlm_cp_async16(b.w + 16 * i, fw + 16 * i); tlm_cp_async16(b.x + 16 * i, fx + 16 * i); }
    };
#if __CUDA_ARCH__ >= 900
    if (BULK) {
        if (tid < 2) asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"((unsigned) __cvta_generic_to_shared(bar + tid)) : "memory");
        __syncthreads();
    }
#endif
    tlm_pdl_wait();
    issue(0, 0);
    tlm_cp_async_commit();
    if (nst > 1) issue(1, 1);
    tlm_cp_async_commit();
    float acc[2][4][4];                             // [16-row half][8-column tile][fragment], as gq8_mul's
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    const int l8 = lane % 8, m = lane / 8;          // (a tile load: lane 8 m + l8 gives matrix m's row l8)
    for (int s = 0; s < nst; ++s) {
#if __CUDA_ARCH__ >= 900
        if (BULK) gi8_wait(bar + (s & 1), s >> 1 & 1);
        else
#endif
        { tlm_cp_async_wait<1>(); __syncthreads(); }
        const Gi8Stage & b = sm[s & 1];
        int d[2][4][4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t a[2][4], bx[4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i)             // matrices: rows 0-7 and 8-15 of numbers 0-15, then of 16-31
                gi8_ldm4(a[i][0], a[i][1], a[i][2], a[i][3], b.w + (32 * wr + 16 * i + 8 * (m & 1) + l8) * kGi8Bytes + 32 * u + 16 * (m >> 1));
#pragma unroll
            for (int j = 0; j < 4; j += 2)          // column tiles j and j + 1, their numbers 0-15 and 16-31
                gi8_ldm4(bx[j][0], bx[j][1], bx[j + 1][0], bx[j + 1][1], b.x + (32 * wc + 8 * (j + (m >> 1)) + l8) * kGi8Bytes + 32 * u + 16 * (m & 1));
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) if (u == 0) tc2_mma0(d[i][j], a[i], bx[j]); else tc2_mma(d[i][j], a[i], bx[j]);
        }
        float dw[2][2], dx[4][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int k = 0; k < 2; ++k) dw[i][k] = *(const float *) (b.w + (32 * wr + 16 * i + 8 * k + g) * kGi8Bytes + kGi8Run);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 2; ++k) dx[j][k] = *(const float *) (b.x + (32 * wc + 8 * j + 2 * t + k) * kGi8Bytes + kGi8Run);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[i][j][f] = tlm_fma(dw[i][f >> 1] * dx[j][f & 1], i2f_exact(d[i][j][f]), acc[i][j][f]);
        __syncthreads();                            // (everyone is done with this stage: the one after next goes into it)
        if (s + 2 < nst) issue(s & 1, s + 2);
        tlm_cp_async_commit();
    }
    float * y = p.y + (int64_t) blockIdx.z * part_stride;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int row = r0 + 32 * wr + 16 * i + g + 8 * (f >> 1), col = c0 + 32 * wc + 8 * j + 2 * t + (f & 1);
                if (row < p.M && col < p.N) y[(size_t) col * p.y_stride + row] = acc[i][j][f] * p.scale;
            }
    tlm_cp_async_wait<0>();
    tlm_pdl_trigger();
#endif
}

} // namespace tlm
