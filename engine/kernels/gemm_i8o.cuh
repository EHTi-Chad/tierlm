// tierlm engine, kernel library: gemm_i8.cuh's tiles and copies with every number's own scale kept (NVIDIA sm_80+): the old kernels' sums, to the last bit.
//
// gemm_i8.cuh rounds both sides again to one scale for 128 numbers. Measured on Llama 3.2 3B's rows (rebuild/results/5080-2026-12-28-teams/i8-accuracy) that is 1.8
// to 2 times the old kernels' error, and most of it comes from the inputs: a run's largest block of 32 sets the step for the other three. So here nothing is
// rounded again, and each block of 32 becomes a float by its own scales, as in gemm_q8.cuh and gemm_u8.cuh:
//
//   a run       128 int8 codes as they are (the file's, A8g's), then its blocks' scales. Formats with one scale a block of 32 and no offset (Q8_0, Q4_0, Q5_0):
//               four floats, 144 bytes (gemm_i8.cuh's run). The others (WIDE): the weights' two floats a block (gemm_u8.cuh's: the halves' scales, or scale and
//               offset), the inputs' three (A8g's d, s0, s1), 176 bytes. Either way eight rows' loads touch 32 different banks
//   a tile      128 rows' (or columns') runs in one piece, fetched by one bulk copy (sm_90+; elsewhere 16 bytes a thread at a time)
//   k_gi8o_w    a slice of the matrix as such tiles, k_gi8o_x: the inputs (A8g)
//   k_gemm_i8o  gemm_i8.cuh's kernel shape. The sums, in K order:
//               Q8SUM   acc = fma(d_w d_x, dot, acc): k_gemm_q8's bits
//               else    acc = fma(d_x, d_w dot, acc), halves and offsets as gemm_epi: k_gemm's and k_gemm_u8's bits (Q8_0 too: faster than Q8SUM, as exact)
// The tensor cores start from 1.5 x 2^23 as an integer, so their result read as a float is that plus the dot (learned from Basalt's prompt products, MIT,
// src/prefill/q8_gemm.cu). Ours: fma(that, d_w, -1.5 x 2^23 d_w) is then d_w dot rounded once, with no subtraction of its own: exact while 3 d_w fits a float's
// 24 bits, and a GGUF scale has 11 (a K format's: 17).
#pragma once
#include "gemm_i8.cuh"

namespace tlm {

template <int T> constexpr bool gi8o_type() { return gi8_type<T>(); }
template <int T> constexpr bool gi8o_wide() { return Split16<T>::v || W<T>::OFF; }
static constexpr int gi8o_pitch(bool wide) { return wide ? 176 : kGi8Bytes; }
static constexpr size_t gemm_i8o_smem(bool wide) { return 4 * (size_t) kGq8B * gi8o_pitch(wide) + 16; }
// bytes n rows (or columns) of K numbers take
static constexpr int64_t gi8o_bytes(int64_t n, int K, bool wide) { return (n + kGq8B - 1) / kGq8B * (K / kGi8Run) * kGq8B * gi8o_pitch(wide); }
static __device__ __forceinline__ int64_t gi8o_at(int64_t r, int g, int runs, int pitch) { return ((r / kGq8B * runs + g) * kGq8B + r % kGq8B) * pitch; }

// Grid (ceil(K / 128 / 8), M); 256 threads, a warp a run
template <int T>
__global__ void __launch_bounds__(256) k_gi8o_w(const uint8_t * w, int64_t row_bytes, int K, uint8_t * out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (gi8o_type<T>()) {
        const int g = (int) blockIdx.x * 8 + (int) threadIdx.x / 32, lane = tlm_lane(), u = 4 * g + lane / 8, h = lane / 4 % 2;
        const bool on = g < K / kGi8Run;
        Dq d{};
        const Tabs tb{};
        if (on) d = W<T>::dq(w + (int64_t) blockIdx.y * row_bytes + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, h, tb);     // (weights don't change: before the wait)
        tlm_pdl_wait();                             // (the slice before this one is still being read)
        if (on) {
            uint8_t * o = out + gi8o_at(blockIdx.y, g, K / kGi8Run, gi8o_pitch(gi8o_wide<T>()));
            ((uint32_t *) o)[lane] = (uint32_t) d.q[lane % 4];
            float * s = (float *) (o + kGi8Run);
            if (!gi8o_wide<T>()) { if (lane % 8 == 0) s[lane / 8] = d.d; }
            else if (Split16<T>::v) { if (lane % 4 == 0) s[lane / 4] = d.d; }
            else if (lane % 8 == 0) { s[lane / 4] = d.d; s[lane / 4 + 1] = W<T>::OFF ? d.m : 0.0f; }
        }
        tlm_pdl_trigger();
    }
#endif
}
// Grid (ceil(K / 128 / 8), N); 256 threads, a warp a run
template <bool WIDE>
__global__ void __launch_bounds__(256) k_gi8o_x(const A8g * x, int xs, int K, uint8_t * out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    tlm_pdl_wait();
    const int g = (int) blockIdx.x * 8 + (int) threadIdx.x / 32, lane = tlm_lane();
    if (g < K / kGi8Run) {
        const A8g & a = x[(size_t) blockIdx.y * xs + 4 * g + lane / 8];
        uint8_t * o = out + gi8o_at(blockIdx.y, g, K / kGi8Run, gi8o_pitch(WIDE));
        ((uint32_t *) o)[lane] = ((const uint32_t *) a.q)[lane % 8];
        float * s = (float *) (o + kGi8Run);
        if (lane % 8 == 0) {
            if (WIDE) { s[3 * (lane / 8)] = a.d; s[3 * (lane / 8) + 1] = a.s0; s[3 * (lane / 8) + 2] = a.s1; }
            else s[lane / 8] = a.d;
        }
    }
    tlm_pdl_trigger();
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// 1.5 x 2^23 + A x B, as floats (exact: a block's dot is below 2^22)
static __device__ __forceinline__ void gi8o_mma(float (&f)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    int d[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0x4B400000));
#pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = __int_as_float(d[i]);
}
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
static __device__ __forceinline__ void gi8o_bulk(void * d, const void * s, uint64_t * bar, unsigned bytes) {
    const unsigned b = (unsigned) __cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"((unsigned) __cvta_generic_to_shared(d)), "l"(s), "r"(bytes), "r"(b) : "memory");
}
#endif

// Grid (ceil(N / 128), ceil(M / 128), parts); 512 threads; gemm_i8o_smem(SPLIT || OFF) of shared memory. p.w: the rows' tiles (k_gi8o_w), x: the inputs' (k_gi8o_x;
// p.x, p.row_bytes aren't used). BULK: sm_90+ only. SPLIT, OFF: the weight format's (Split16<T>::v, W<T>::OFF; never both). Q8SUM: see the top; without SPLIT and OFF only
template <bool BULK, bool Q8SUM, bool SPLIT, bool OFF>
__global__ void TLM_LB1(512) k_gemm_i8o(const GemmArgs p, const uint8_t * x, int64_t part_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(!(SPLIT && OFF) && !(Q8SUM && (SPLIT || OFF)), "k_gemm_i8o");
    constexpr bool WIDE = SPLIT || OFF;
    constexpr int PITCH = gi8o_pitch(WIDE), TILE = kGq8B * PITCH, C = kGi8Run;     // (C: where a run's scales start)
    constexpr float kBase = 12582912.0f;            // 1.5 x 2^23
    TLM_DYN_SMEM(uint8_t, raw);
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, wr = warp / 4, wc = warp % 4, g = lane >> 2, t = lane & 3;
    const int r0 = (int) blockIdx.y * kGq8B, c0 = (int) blockIdx.x * kGq8B, nst = p.K / kGi8Run / (int) gridDim.z, k0 = (int) blockIdx.z * nst;
    const int runs = p.K / kGi8Run;
    uint64_t * bar = (uint64_t *) (raw + 4 * TILE);     // (BULK) a stage's two tiles have landed
    auto issue = [&](int buf, int s) {
        uint8_t * bw = raw + 2 * buf * TILE, * bx = bw + TILE;
        const uint8_t * fw = p.w + gi8o_at(r0, k0 + s, runs, PITCH), * fx = x + gi8o_at(c0, k0 + s, runs, PITCH);
#if __CUDA_ARCH__ >= 900
        if (BULK) { if (tid == 0) { gi8o_bulk(bw, fw, bar + buf, TILE); gi8o_bulk(bx, fx, bar + buf, TILE); } return; }
#endif
        for (int i = tid; i < TILE / 16; i += kGq8Threads) { tlm_cp_async16(bw + 16 * i, fw + 16 * i); tlm_cp_async16(bx + 16 * i, fx + 16 * i); }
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
        const uint8_t * bw = raw + 2 * (s & 1) * TILE, * bx_ = bw + TILE;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t a[2][4], bx[4][2];
            float dw[2][2], ew[2][2], nw[2][2], dx[4][2], sx[4][2];     // ew: the second half's scale, or the offset; nw: -1.5 x 2^23 dw; sx: s0 + s1
#pragma unroll
            for (int i = 0; i < 2; ++i) {           // matrices: rows 0-7 and 8-15 of numbers 0-15, then of 16-31
                gi8_ldm4(a[i][0], a[i][1], a[i][2], a[i][3], bw + (32 * wr + 16 * i + 8 * (m & 1) + l8) * PITCH + 32 * u + 16 * (m >> 1));
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float * sc = (const float *) (bw + (32 * wr + 16 * i + 8 * k + g) * PITCH + C);
                    dw[i][k] = sc[WIDE ? 2 * u : u];
                    ew[i][k] = WIDE ? sc[2 * u + 1] : 0.0f;
                    nw[i][k] = dw[i][k] * -kBase;
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j += 2)          // column tiles j and j + 1, their numbers 0-15 and 16-31
                gi8_ldm4(bx[j][0], bx[j][1], bx[j + 1][0], bx[j + 1][1], bx_ + (32 * wc + 8 * (j + (m >> 1)) + l8) * PITCH + 32 * u + 16 * (m & 1));
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float * sc = (const float *) (bx_ + (32 * wc + 8 * j + 2 * t + k) * PITCH + C);
                    dx[j][k] = sc[WIDE ? 3 * u : u];
                    sx[j][k] = OFF ? sc[3 * u + 1] + sc[3 * u + 2] : 0.0f;
                }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float d[4], e[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (SPLIT) {
                        const uint32_t lo[4] = {a[i][0], a[i][1], 0u, 0u}, hi[4] = {0u, 0u, a[i][2], a[i][3]};
                        gi8o_mma(d, lo, bx[j]);
                        gi8o_mma(e, hi, bx[j]);
                    } else gi8o_mma(d, a[i], bx[j]);
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        const int r = f >> 1, c = f & 1;
                        float v = acc[i][j][f];
                        if (Q8SUM) v = tlm_fma(dw[i][r] * dx[j][c], d[f] - kBase, v);
                        else if (SPLIT) v = tlm_fma(dx[j][c], tlm_fma(ew[i][r], e[f] - kBase, tlm_fma(d[f], dw[i][r], nw[i][r])), v);
                        else v = tlm_fma(dx[j][c], tlm_fma(d[f], dw[i][r], nw[i][r]), v);
                        if (OFF) v = tlm_fma(ew[i][r], sx[j][c], v);
                        acc[i][j][f] = v;
                    }
                }
        }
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
