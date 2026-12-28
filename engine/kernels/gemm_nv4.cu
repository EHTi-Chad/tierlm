// tierlm engine: the prompt's NVFP4 experts on the RTX 50's own 4-bit tensor cores. See gemm_nv4.h; compiled for sm_120a alone.
//
//     y[j][row] = scale_e s_j sum_k W_e[row][k] x[j][k]      W and x both E2M1 x UE4M3 (a scale every 16 numbers), s_j the row's f32 scale
//
// mma.sync.m16n8k64 kind::mxf4nvf4, scale_vec::4X, takes 64 numbers of K, with their 4 scales, a step: one step where the f16 kernel
// (gemm_fp4.cuh) decodes 64 weights and makes four. Order of K: a lane's word is 8 numbers of one group of 16. The product is the same in any order
// inside a group if both sides share it, so the weights go in as the file has them (byte j of a group: numbers j and j + 8) and the activations are
// packed that way too. Nothing is decoded or moved.
//   a block        128 rows x BN columns, a warp 32 x 16; NS stages of 128 numbers of K, all but one of them loading while one is multiplied
//   scales of A    lanes 0 and 1 of a quad hold those of rows g and g + 8 (thread-id-a 0); of B, lane 0 column g's (thread-id-b 0)
#include "gemm_nv4.h"
#include "../gpu.h"            // (not kcommon.cuh: its kernels are in the engine's own object already)

namespace tlm {
namespace {

constexpr int kM = 128, kK = 128, kPitch = 80;                  // 72 bytes a row a stage
template <int BN, int T> struct __align__(16) Stage { uint8_t w[kM * kPitch], x[T * BN * kPitch]; };        // x: T terms, one after the other
template <int BN> constexpr int stages() { return BN == 64 ? 3 : 2; }

__device__ __forceinline__ void cp8(void * d, const void * s) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((unsigned) __cvta_generic_to_shared(d)), "l"(s) : "memory");
}
__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

template <int BN, int T>
__global__ void __launch_bounds__(BN * 8, 1) k_nv4(const Nv4Args p) {
    extern __shared__ int4 tlm_dsm[];
    constexpr int NS = stages<BN>(), NT = BN * 8;
    Stage<BN, T> * sm = (Stage<BN, T> *) tlm_dsm;
    const int t = (int) blockIdx.x;
    if (t >= *p.ntiles) return;
    const int e = p.t_exp[t], p0 = p.t_p0[t], nt = p.t_n[t];
    if (nt <= 0) return;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid / 32, wr = warp / (BN / 16), wc = warp % (BN / 16), g = lane >> 2, c = lane & 3;
    const int r0 = (int) blockIdx.y * kM, nst = p.K / kK;
    const bool two = blockIdx.z == 1, work = 16 * wc < nt;
    const uint8_t * wm = (two ? p.w2 : p.w) + (int64_t) e * p.exp_bytes;
    auto xrow = [&](int j) { return p.x + (int64_t) (p.in_idx ? p.in_idx[p0 + j] : p0 + j) * p.x_stride; };
    auto issue = [&](int s) {
        Stage<BN, T> & b = sm[s % NS];
        for (int i = tid; i < kM * 9; i += NT) {
            const int r = i / 9, pc = i % 9, row = r0 + r < p.M ? r0 + r : p.M - 1;
            cp8(b.w + r * kPitch + 8 * pc, wm + (int64_t) row * p.row_bytes + (int64_t) s * 72 + 8 * pc);
        }
        for (int i = tid; i < T * BN * 9; i += NT) {
            const int j = i / 9, pc = i % 9, col = j % BN;
            if (col >= nt) continue;                            // (empty columns: never written out)
            cp8(b.x + j * kPitch + 8 * pc, xrow(col) + (int64_t) (j / BN) * (p.K / 64 * 36) + (int64_t) s * 72 + 8 * pc);
        }
    };
    tlm_pdl_wait();
#pragma unroll
    for (int s = 0; s < NS; ++s) { if (s < nst) issue(s); tlm_cp_async_commit(); }
    float acc[2][2][4] = {};
    for (int s = 0; s < nst; ++s) {
        const Stage<BN, T> & b = sm[s % NS];
        tlm_cp_async_wait<NS - 1>();
        __syncthreads();
        if (work)
#pragma unroll
            for (int u = 0; u < kK / 64; ++u) {
                uint32_t x[T][2][2], sx[T][2];
#pragma unroll
                for (int q = 0; q < T; ++q)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t * r = (const uint32_t *) (b.x + (q * BN + 16 * wc + 8 * j + g) * kPitch + 36 * u);
                        x[q][j][0] = r[1 + c]; x[q][j][1] = r[5 + c]; sx[q][j] = r[0];
                    }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t * lo = (const uint32_t *) (b.w + (32 * wr + 16 * i + g) * kPitch + 36 * u), * hi = lo + 8 * kPitch / 4;
                    const uint32_t a0 = lo[1 + c], a1 = hi[1 + c], a2 = lo[5 + c], a3 = hi[5 + c], sw = (c & 1) ? hi[0] : lo[0];
#pragma unroll
                    for (int q = 0; q < T; ++q)
#pragma unroll
                        for (int j = 0; j < 2; ++j) mma(acc[i][j], a0, a1, a2, a3, x[q][j][0], x[q][j][1], sw, sx[q][j]);
                }
            }
        __syncthreads();
        if (s + NS < nst) issue(s + NS);
        tlm_cp_async_commit();
    }
    const float * sc = two ? p.sc2 : p.sc;
    const float scale = sc ? p.scale * sc[e] : p.scale;
    float * y = two ? p.y2 : p.y;
    if (work)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = 16 * wc + 8 * j + 2 * c + h;
                if (col >= nt) continue;
                const float f = scale * *(const float *) (xrow(col) + T * (p.K / 64 * 36));
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int v = 0; v < 2; ++v) {
                        const int row = r0 + 32 * wr + 16 * i + g + 8 * v;
                        if (row < p.M) y[(size_t) (p0 + col) * p.y_stride + row] = acc[i][j][2 * v + h] * f;
                    }
            }
    tlm_cp_async_wait<0>();
    tlm_pdl_trigger();
}

// ---- floats to NVFP4 ----
__device__ __forceinline__ float ue4m3(int c) { return c < 8 ? c * 0x1p-9f : __int_as_float((c << 20) + ((127 - 7) << 23)); }
__device__ __forceinline__ int to_ue4m3(float s) {              // the nearest, 0 to 126 (448)
    if (s < 0x1p-6f) return (int) rintf(s * 512.0f);
    const int c = ((__float_as_int(s) + (1 << 19)) >> 20) - ((127 - 7) << 3);
    return c < 126 ? c : 126;
}
__device__ __forceinline__ int to_e2m1(float a) {               // a >= 0: 0 .5 1 1.5 2 3 4 6, the nearest
    if (a < 2.0f) return (int) rintf(2.0f * a);
    if (a < 4.0f) return 4 + (int) rintf(a - 2.0f);
    const int c = 6 + (int) rintf((a - 4.0f) * 0.5f);
    return c < 7 ? c : 7;
}
__device__ __forceinline__ float e2m1(int c) { return c < 4 ? 0.5f * c : c < 6 ? c - 2.0f : 2.0f * c - 8.0f; }

// One row a block of 128 threads, a thread one group of 16 at a time
template <bool GU>
__global__ void __launch_bounds__(128) k_nv4_quant(const float * x, int64_t stride, int K, uint8_t * out, int tries, int terms) {
    __shared__ float top[4];
    tlm_pdl_wait();
    const int tid = (int) threadIdx.x;
    const float * r = x + (size_t) blockIdx.x * stride;
    uint8_t * o = out + (size_t) blockIdx.x * nv4_row_bytes(K, terms);
    auto at = [&](int i) { return GU ? r[i] / (1.0f + __expf(-r[i])) * r[K + i] : r[i]; };
    float mx = 0.0f;
    for (int q = tid; q < K / 16; q += 128)
#pragma unroll
        for (int i = 0; i < 16; ++i) { const float a = fabsf(at(16 * q + i)); mx = a <= 3.4e38f ? fmaxf(mx, a) : __int_as_float(0x7f800000); }     // (a NaN stays one: scale inf times 0)
#pragma unroll
    for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    if ((tid & 31) == 0) top[tid / 32] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(top[0], top[1]), fmaxf(top[2], top[3]));
    const float rs = mx > 0.0f ? mx * (1.0f / (6.0f * 448.0f)) : 1.0f, inv = 1.0f / rs;     // the largest number: 6 x 448
    if (tid == 0) *(float *) (o + terms * (K / 64 * 36)) = rs;
    for (int q = tid; q < K / 16; q += 128) {
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = at(16 * q + i) * inv;
        for (int tm = 0; tm < terms; ++tm) {                        // (each term rounds what the ones before left)
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[i]));
        int best = to_ue4m3(m * (1.0f / 6.0f));
        if (tries > 1 && best > 0) {                            // (a smaller scale cuts the largest number and is finer for the rest)
            const int c0 = best;
            float be = 3.4e38f;
            for (int t = 0; t < tries; ++t) {
                const int cc = c0 + 1 - t;
                if (cc < 1 || cc > 126) continue;
                const float s = ue4m3(cc), si = 1.0f / s;
                float er = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) { const float a = fabsf(v[i]), d = a - s * e2m1(to_e2m1(a * si)); er += d * d; }
                if (er < be) { be = er; best = cc; }
            }
        }
        const float sv = best ? ue4m3(best) : 0.0f, si = best ? 1.0f / sv : 0.0f;
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int code = to_e2m1(fabsf(v[i]) * si);
            const uint32_t n = (uint32_t) code | (v[i] < 0.0f ? 8u : 0u);
            v[i] -= copysignf(sv * e2m1(code), v[i]);
            const int j = i & 7;
            w[j >> 2] |= n << (8 * (j & 3) + (i >= 8 ? 4 : 0));
        }
        uint8_t * b = o + tm * (K / 64 * 36) + q / 4 * 36;
        b[q & 3] = (uint8_t) best;
        ((uint32_t *) (b + 4))[2 * (q & 3)] = w[0]; ((uint32_t *) (b + 4))[2 * (q & 3) + 1] = w[1];
        }
    }
    tlm_pdl_trigger();
}

template <int BN, int T> cudaError_t gemm_go_t(cudaStream_t s, bool pdl, int cc, int tiles, const Nv4Args & a) {
    static const cudaError_t room = cudaFuncSetAttribute((const void *) k_nv4<BN, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) (stages<BN>() * sizeof(Stage<BN, T>)));
    if (room != cudaSuccess) return room;
    return tlm_launch(k_nv4<BN, T>, dim3((unsigned) tiles, (unsigned) ((a.M + kM - 1) / kM), a.w2 ? 2u : 1u), dim3(BN * 8), stages<BN>() * sizeof(Stage<BN, T>), s, pdl, cc, a);
}
template <int BN> cudaError_t gemm_go(cudaStream_t s, bool pdl, int cc, int tiles, const Nv4Args & a) {
    return a.terms == 3 ? gemm_go_t<BN, 3>(s, pdl, cc, tiles, a) : a.terms == 2 ? gemm_go_t<BN, 2>(s, pdl, cc, tiles, a) : gemm_go_t<BN, 1>(s, pdl, cc, tiles, a);
}

} // namespace

bool nv4_can(int major, int minor) { return major == 12 && minor == 0; }
cudaError_t nv4_gemm(cudaStream_t s, bool pdl, int cc, int bn, int tiles, const Nv4Args & a) {
    return bn == 64 ? gemm_go<64>(s, pdl, cc, tiles, a) : bn == 32 ? gemm_go<32>(s, pdl, cc, tiles, a) : gemm_go<16>(s, pdl, cc, tiles, a);
}
cudaError_t nv4_quant(cudaStream_t s, bool pdl, int cc, const float * x, int64_t stride, int K, int n, uint8_t * out, int tries, int terms) {
    return tlm_launch(k_nv4_quant<false>, dim3((unsigned) n), dim3(128), 0, s, pdl, cc, x, stride, K, out, tries, terms);
}
cudaError_t nv4_quant_swiglu(cudaStream_t s, bool pdl, int cc, const float * gu, int64_t stride, int F, int n, uint8_t * out, int tries, int terms) {
    return tlm_launch(k_nv4_quant<true>, dim3((unsigned) n), dim3(128), 0, s, pdl, cc, gu, stride, F, out, tries, terms);
}

} // namespace tlm
