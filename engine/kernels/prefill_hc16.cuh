// tierlm engine, kernel library: a prompt's streams kept as BF16 (the upper 16 bits of a float, rounded to nearest even), not floats: half the
// memory traffic of the mixers' norm, which is all it waits for. For a whole prompt piece, as prefill_hc.cuh.
//
//   k_pf_hc16_norm    X += add inj (the block output before it), stored back as BF16; xq = the normed copy as 8-bit blocks; rn its factors; and,
//                     while the normed numbers are in registers, their products with the HC inject rows (a part a stream copy: injd[c][k][j])
//   (product)         d [c][rank] = down . xq: without the inject rows, so its 256 rows are two full tiles of 128, not three
//   k_pf_hc16_z       z = silu(s d) as 8-bit blocks; injf[c][j] = 2 sigmoid(s sum_k injd[c][k][j])
//   k_pf_hc_upgate<RUNS, true> (prefill_hc.cuh)  up product and gate, the streams read as BF16
//   k_pf_hc16_wi      the inject rows as BF16, eight numbers of each row side by side, made once a model
//   k_pf_hc16_inject, k_pf_hc16_spread, k_pf_hc16_from, k_pf_hc16_to   a block output added without a norm; the embedding; float rows <-> BF16 rows
//
// Our own code. That the streams can be BF16, and that the inject rows' products belong in the kernel that already holds the normed numbers, is what
// reading Basalt's prompt path (MIT; hc_read_kernel) showed; there one block of 1,024 threads takes a token, here a block a stream copy, so several
// share an SM and one's wait for memory is another's work, and each thread's eight numbers are one 16-byte load.
#pragma once
#include "prefill_hc.cuh"

namespace tlm {
#if !defined(TLM_HOST_EMU) && !defined(TLM_HIP)
#define TLM_HAS_PF16 1

static __device__ __forceinline__ uint32_t bf16_of(float f) { const uint32_t u = __float_as_uint(f); return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16; }
static __device__ __forceinline__ float bf16_f(uint32_t h) { return __uint_as_float(h << 16); }

struct PfHc16Args {
    uint16_t * X; const float * w;          // [c][HC][E] BF16; [HC * E]
    float * rn; A8g * xq;                   // [c][HC], [c][HC * E / 32]
    const float * add, * add_inj;           // [c][E], [c][HC]: a block output still to be added to X (null: none)
    const uint16_t * wi; float * injd;      // [HC E / 8][HC][8] the inject rows as BF16 (k_pf_hc16_wi; null: none); [c][HC][HC] their products' parts
    const float * d; int d_stride;          // [c][rank], d_parts of them part_stride apart, added up in order
    int d_parts; int64_t part_stride;
    A8g * zq; float * injf;                 // [c][rank / 32]; [c][HC] (or null)
    int E, HC, rank;
    float s, eps;
};
// Grid (HC, N); 256 threads; E = 2048 P, X, add and w 16-byte aligned. A thread has 8 P numbers next to each other, four threads an 8-bit block.
// The numbers that go on are the rounded ones just stored, so every later reader of X sees what the norm saw.
template <int P>
__global__ void __launch_bounds__(256) k_pf_hc16_norm(const PfHc16Args p) {
    TLM_SHARED float scratch[8], ds[8][4];
    TLM_SHARED float rs;
    tlm_pdl_wait();
    const int k = (int) blockIdx.x, c = (int) blockIdx.y, tid = (int) threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const size_t row = (size_t) c * p.HC + k;
    uint16_t * X = p.X + row * p.E + tid * 8;
    uint4 u[P];
#pragma unroll
    for (int j = 0; j < P; ++j) u[j] = *(const uint4 *) (X + j * 2048);
    float v[P][8], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const uint32_t q[4] = {u[j].x, u[j].y, u[j].z, u[j].w};
#pragma unroll
        for (int e = 0; e < 8; ++e) v[j][e] = bf16_f((q[e >> 1] >> (16 * (e & 1))) & 0xffffu);
    }
    if (p.add) {
        const float inj = p.add_inj[row];
        const float * ad = p.add + (size_t) c * p.E + tid * 8;
#pragma unroll
        for (int j = 0; j < P; ++j) {
            const float4 a0 = *(const float4 *) (ad + j * 2048), a1 = *(const float4 *) (ad + j * 2048 + 4);
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            uint32_t o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t h = bf16_of(fmaf(a[e], inj, v[j][e]));
                v[j][e] = bf16_f(h);
                o[e >> 1] |= h << (16 * (e & 1));
            }
            *(uint4 *) (X + j * 2048) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) ss = fmaf(v[j][e], v[j][e], ss);
    ss = tlm_warp_sum(ss);
    if (lane == 0) scratch[wp] = ss;
    __syncthreads();
    if (tid < 32) {
        const float t = tlm_warp_sum(lane < 8 ? scratch[lane] : 0.0f);
        if (lane == 0) { rs = k_rsqrt(t / (float) p.E + p.eps); p.rn[row] = rs; }
    }
    __syncthreads();
    const float r = rs;
    const float * w = p.w + (size_t) k * p.E + tid * 8;
    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const float4 w0 = *(const float4 *) (w + j * 2048), w1 = *(const float4 *) (w + j * 2048 + 4);
        const float ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float m = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { v[j][e] = v[j][e] * r * ww[e]; m = fmaxf(m, fabsf(v[j][e])); }
        if (p.wi) {
            const uint16_t * wi = p.wi + ((size_t) k * p.E + tid * 8 + j * 2048) * p.HC;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (i < p.HC) {
                    const uint4 b = *(const uint4 *) (wi + 8 * i);
                    const uint32_t q[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                    for (int e = 0; e < 8; ++e) dot[i] = fmaf(v[j][e], bf16_f((q[e >> 1] >> (16 * (e & 1))) & 0xffffu), dot[i]);
                }
        }
        // the 8-bit block of four threads, as a8_put makes it (scale = largest / 127, the halves' sums) but for the rounding: one product a number and the
        // card's own round to nearest, not a division and roundf (a code can differ where a number lies on a half, never by more than half a step)
        const float amax = tlm_warp_max<4>(m), d = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        uint32_t o[2] = {0u, 0u};
        int s = 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int q = __float2int_rn(v[j][e] * inv);
            s += q;
            o[e >> 2] |= (uint32_t) (q & 0xff) << (8 * (e & 3));
        }
        A8g * a = p.xq + (row * p.E + tid * 8 + j * 2048) / 32;
        *(uint2 *) (a->q + (lane & 3) * 8) = make_uint2(o[0], o[1]);
        s += tlm_shfl_xor(s, 1, 4);
        if ((lane & 3) == 0) { a->d = d; a->s0 = d * (float) s; a->pad = 0.0f; }
        if ((lane & 3) == 2) a->s1 = d * (float) s;
    }
    if (p.wi) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float t = tlm_warp_sum(dot[i]); if (lane == 0) ds[wp][i] = t; }
        __syncthreads();
        if (tid < 32)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float t = tlm_warp_sum(lane < 8 ? ds[lane][i] : 0.0f);
                if (lane == 0 && i < p.HC) p.injd[row * p.HC + i] = t;
            }
    }
    tlm_pdl_trigger();
}
// Grid N; 256 threads (rank up to 256 a pass)
__global__ void __launch_bounds__(256) k_pf_hc16_z(const PfHc16Args p) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.x;
    const float * d = p.d + (size_t) c * p.d_stride;
    for (int i = (int) threadIdx.x; i < p.rank; i += (int) blockDim.x) {
        float v = d[i];
        for (int q = 1; q < p.d_parts; ++q) v += d[q * p.part_stride + i];
        a8_put(p.zq + ((size_t) c * p.rank + i) / 32, k_silu(v * p.s));
    }
    if (p.injf && (int) threadIdx.x < p.HC) {
        float v = 0.0f;
        for (int k = 0; k < p.HC; ++k) v += p.injd[((size_t) c * p.HC + k) * p.HC + threadIdx.x];
        p.injf[(size_t) c * p.HC + threadIdx.x] = 2.0f * k_sigm(v * p.s);
    }
    tlm_pdl_trigger();
}
// The HC inject rows of a matrix of any weight type (rows: the first of them, row_bytes apart; blk numbers in bbytes bytes) as BF16,
// out[i / 8][j][i % 8] = row j's number i. Grid ceil(KH / 256); 256 threads
__global__ void __launch_bounds__(256) k_pf_hc16_wi(const uint8_t * rows, int64_t row_bytes, int type, int blk, int bbytes, int KH, int HC, uint16_t * out) {
    const int i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i < KH)
        for (int j = 0; j < HC; ++j)
            out[((size_t) (i / 8) * HC + j) * 8 + i % 8] = (uint16_t) bf16_of(deq(type, rows + (int64_t) j * row_bytes + (size_t) (i / blk) * bbytes, i % blk));
}
// X[c][k] += y[c] inj[c][k], rounded (k_pf_inject for BF16 streams). Grid (E / 256, N); 256 threads
__global__ void __launch_bounds__(256) k_pf_hc16_inject(uint16_t * X, const float * y, const float * inj, int E, int HC) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y, i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i >= E) return;
    const float v = y[(size_t) c * E + i];
    for (int k = 0; k < HC; ++k) { uint16_t * x = X + ((size_t) c * HC + k) * E + i; *x = (uint16_t) bf16_of(fmaf(v, inj[(size_t) c * HC + k], bf16_f(*x))); }
}
// Rows of `width` numbers: BF16 from floats, floats from BF16 (dst + c ds <- src + c ss). Grid (ceil(width / 256), N); 256 threads
__global__ void __launch_bounds__(256) k_pf_hc16_from(uint16_t * dst, int64_t ds, const float * src, int64_t ss, int width) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y, i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i < width) dst[(int64_t) c * ds + i] = (uint16_t) bf16_of(src[(int64_t) c * ss + i]);
}
// A row of E floats to each of a token's HC stream copies: X[c][k] = src[c] (the embedding). Grid (ceil(E / 256), N); 256 threads
__global__ void __launch_bounds__(256) k_pf_hc16_spread(uint16_t * X, const float * src, int E, int HC) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y, i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i >= E) return;
    const uint16_t h = (uint16_t) bf16_of(src[(size_t) c * E + i]);
    for (int k = 0; k < HC; ++k) X[((size_t) c * HC + k) * E + i] = h;
}
__global__ void __launch_bounds__(256) k_pf_hc16_to(float * dst, int64_t ds, const uint16_t * src, int64_t ss, int width) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y, i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i < width) dst[(int64_t) c * ds + i] = bf16_f(src[(int64_t) c * ss + i]);
}

#endif
} // namespace tlm
