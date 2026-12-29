// tierlm engine, kernel library: the stream mixers and the experts' router for a whole prompt piece (N columns at once; hc.cuh and router.cuh
// take 16). The products between them are gemm.cuh's:
//
//   k_pf_hc_norm    xn = X / sqrt(mean(X^2) + eps) * w a copy, as 8-bit blocks (k_hc_norm's maths)
//   (product)       d [c][rank + HC] = down / inject . xn
//   k_pf_hc_z       z = silu(s d) as 8-bit blocks; injf[c][k] = 2 sigmoid(s d[rank + k])
//   (product)       g [c][HC E] = up . z
//   k_pf_hc_gate    h[c][e] = s sum_k sigmoid(g[c][k E + e]) xn[c][k E + e], as floats and 8-bit blocks
//   k_pf_hc_upgate  the last two in one, for Q8_0 rows on cards with int8 tiles of 32 (NVIDIA sm_80+)
//   k_pf_pick       a token's experts from its router products (router.cuh's pick), 8 tokens a block
//
// Our own code; that a prompt's mixers have to run over all its columns is what reading Basalt's (MIT) showed (rebuild/plan/BASALT_METHODS.md, 8).
#pragma once
#include "gemm.cuh"
#include "gemm_q8.cuh"
#include "hc.cuh"
#include "router.cuh"

namespace tlm {

struct PfHcArgs {
    float * X; const float * w;             // [c][HC][E]; [HC * E]
    float * rn; A8g * xq;                   // [c][HC] the norms' factors, [c][HC * E / 32]
    const float * add, * add_inj;           // [c][E], [c][HC]: a block output still to be added to X (null: none)
    const float * d; int d_stride;          // [c][rank + HC], d_parts of them part_stride apart (0 or 1: one), added up in order
    int d_parts; int64_t part_stride;
    A8g * zq;                               // [c][rank / 32]
    const float * g;                        // [c][HC * E]
    float * h; A8g * hq; float * injf;      // [c][E], [c][E / 32], [c][HC] (or null)
    int E, HC, rank;
    float s, eps;
    int inj_whole;                          // the inject rows weren't cut: their sums are in the first part alone
};
// Grid N; 1024 threads: a token's HC copies in one block, every number read once and held in registers (up to 16 a thread). With add: the block
// output before it, X[c][k] += add[c] add_inj[c][k] (k_pf_inject's sum), is taken in on the way, so the streams are read once, not twice.
// The norm's factor a copy goes to rn; k_pf_hc_gate makes the same normed numbers from X again instead of reading a second copy of them.
constexpr int kPfHcPer = 16;
__global__ void __launch_bounds__(1024) k_pf_hc_norm(const PfHcArgs p) {
    TLM_SHARED float scratch[32][kHcMax];
    TLM_SHARED float r[kHcMax], inj[kHcMax];
    tlm_pdl_wait();
    const int c = (int) blockIdx.x, T = (int) blockDim.x, tid = (int) threadIdx.x, lane = tlm_lane(), KH = p.HC * p.E;
    float * X = p.X + (size_t) c * KH;
    float x[kPfHcPer], ss[kHcMax];
#pragma unroll
    for (int k = 0; k < kHcMax; ++k) ss[k] = 0.0f;
    if (p.add) {
        if (tid < p.HC) inj[tid] = p.add_inj[(size_t) c * p.HC + tid];
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < kPfHcPer; ++j) { const int i = j * T + tid; x[j] = i < KH ? X[i] : 0.0f; }
    if (p.add)
#pragma unroll
        for (int j = 0; j < kPfHcPer; ++j) {
            const int i = j * T + tid;
            if (i < KH) { x[j] += p.add[(size_t) c * p.E + i % p.E] * inj[i / p.E]; X[i] = x[j]; }
        }
#pragma unroll
    for (int j = 0; j < kPfHcPer; ++j) {                            // (E a multiple of 32: a warp's 32 numbers are one copy's)
        const int i = j * T + tid, k = i < KH ? i / p.E : 0;
        const float q = x[j] * x[j];
#pragma unroll
        for (int m = 0; m < kHcMax; ++m) if (m == k) ss[m] += q;
    }
#pragma unroll
    for (int m = 0; m < kHcMax; ++m) { const float v = tlm_warp_sum(ss[m]); if (lane == 0) scratch[tid / TLM_WS][m] = v; }
    __syncthreads();
    if (tid < TLM_WS) {
#pragma unroll
        for (int m = 0; m < kHcMax; ++m) {
            const float v = tlm_warp_sum(lane < T / TLM_WS ? scratch[lane][m] : 0.0f);
            if (lane == 0 && m < p.HC) { r[m] = k_rsqrt(v / (float) p.E + p.eps); p.rn[(size_t) c * p.HC + m] = r[m]; }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kPfHcPer; ++j) {
        const int i = j * T + tid;
        if (i < KH) a8_put(p.xq + ((size_t) c * KH + i) / 32, x[j] * r[i / p.E] * p.w[i]);
    }
    tlm_pdl_trigger();
}
// The same, a block a stream copy: grid (HC, N), 256 threads, E = 256 PER numbers. The kernel above needs a whole SM a token and waits there for its
// own loads; these are small enough for several to share an SM, so one's wait is another's work. The same operations but for the sum's order.
template <int PER>
__global__ void __launch_bounds__(256) k_pf_hc_norm1(const PfHcArgs p) {
    TLM_SHARED float scratch[8];
    TLM_SHARED float rs;
    tlm_pdl_wait();
    const int k = (int) blockIdx.x, c = (int) blockIdx.y, tid = (int) threadIdx.x, lane = tlm_lane();
    float * X = p.X + ((size_t) c * p.HC + k) * p.E + tid;
    float x[PER], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) x[j] = X[j * 256];
    if (p.add) {
        const float inj = p.add_inj[(size_t) c * p.HC + k];
        const float * ad = p.add + (size_t) c * p.E + tid;
#pragma unroll
        for (int j = 0; j < PER; ++j) x[j] += ad[j * 256] * inj;
#pragma unroll
        for (int j = 0; j < PER; ++j) X[j * 256] = x[j];
    }
#pragma unroll
    for (int j = 0; j < PER; ++j) ss += x[j] * x[j];
    ss = tlm_warp_sum(ss);
    if (lane == 0) scratch[tid / TLM_WS] = ss;
    __syncthreads();
    if (tid < TLM_WS) {
        const float v = tlm_warp_sum(lane < 8 ? scratch[lane] : 0.0f);
        if (lane == 0) { rs = k_rsqrt(v / (float) p.E + p.eps); p.rn[(size_t) c * p.HC + k] = rs; }
    }
    __syncthreads();
    const float r = rs;
    const float * w = p.w + (size_t) k * p.E + tid;
    A8g * q = p.xq + (((size_t) c * p.HC + k) * p.E + tid) / 32;
#pragma unroll
    for (int j = 0; j < PER; ++j) a8_put(q + j * 8, x[j] * r * w[j * 256]);
    tlm_pdl_trigger();
}
// One stream (Qwen3.5's layers), after k_pf_hc_norm: the normed numbers as floats too, h[c][e] = X[c][e] rn[c] w[e]. Grid (ceil(E / 256), N); 256 threads
__global__ void __launch_bounds__(256) k_pf_norm_f(const PfHcArgs p) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.y, e = (int) (blockIdx.x * 256 + threadIdx.x);
    if (e < p.E) p.h[(size_t) c * p.E + e] = p.X[(size_t) c * p.E + e] * p.rn[c] * p.w[e];
    tlm_pdl_trigger();
}
// Grid N; 256 threads (rank up to 256 a pass)
__global__ void __launch_bounds__(256) k_pf_hc_z(const PfHcArgs p) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.x;
    const float * d = p.d + (size_t) c * p.d_stride;
    auto sum = [&](int i, int parts) { float v = d[i]; for (int q = 1; q < parts; ++q) v += d[q * p.part_stride + i]; return v; };
    for (int i = (int) threadIdx.x; i < p.rank; i += (int) blockDim.x) a8_put(p.zq + ((size_t) c * p.rank + i) / 32, k_silu(sum(i, p.d_parts) * p.s));
    if (p.injf && (int) threadIdx.x < p.HC) p.injf[(size_t) c * p.HC + threadIdx.x] = 2.0f * k_sigm(sum(p.rank + (int) threadIdx.x, p.inj_whole ? 1 : p.d_parts) * p.s);
    tlm_pdl_trigger();
}
// Grid (ceil(E / 256), N); 256 threads
__global__ void __launch_bounds__(256) k_pf_hc_gate(const PfHcArgs p) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.y, e = (int) (blockIdx.x * 256 + threadIdx.x);
    if (e < p.E) {
        float v = 0.0f;
        for (int k = 0; k < p.HC; ++k) {
            const size_t i = ((size_t) c * p.HC + k) * p.E + e;
            v = tlm_fma(k_sigm(p.g[i]), p.X[i] * p.rn[(size_t) c * p.HC + k] * p.w[(size_t) k * p.E + e], v);
        }
        v *= p.s;
        p.h[(size_t) c * p.E + e] = v;
        a8_put(p.hq + ((size_t) c * p.E + e) / 32, v);
    }
    tlm_pdl_trigger();
}
// The product g = up . z and k_pf_hc_gate in one kernel: the gates go from the tensor cores' registers straight into the sum, never to memory and back.
// gemm_q8.cuh's stages and tiles; a block has 32 numbers e of the output for 128 tokens, and its 128 weight rows are those of all HC = 4 streams:
//     row 32 wr + 16 i + 8 half + g of the block  =  row (2 i + half) E + e of up,  e = 32 blockIdx.y + 8 wr + g
// so the two tile rows a lane holds in each of its two tiles are the four streams' gates of one e. The same operations in the same order as the two
// kernels: the same bits. Grid (ceil(N / 128), E / 32); 512 threads; HC 4, E a multiple of 32, u as gemm_q8_ok wants it (its y isn't used)
struct PfUpGate { float rn[kGq8B][4], w[4][32]; };          // the tokens' norm factors, the norm's weights
constexpr int kPfUgPitch = 36;                              // floats a token of the output tile: a warp's 32 writes touch 32 different banks
static_assert(kGq8B * kPfUgPitch * sizeof(float) <= sizeof(Gq8Stage<false>) && sizeof(Gq8Stage<false>) <= sizeof(Gq8Stage<true>), "the output tile goes where the first stage was");
// BF: the streams are BF16 (prefill_hc16.cuh: p.X points at 16-bit numbers, the upper halves of floats), not floats. A thread has 32 numbers of them to
// fetch from 32 places, and a thread waits for each load: so they come by async copies, 64 bytes a token and stream, into the stage that is free once
// the last stage but one is multiplied, while the last one is, and the thread takes them from there. (Read one by one they cost 0.08 of the kernel's
// 0.36 ms a mixer; RTX 50, hc16_gpu.cu.) The output tile then goes into the other stage.
constexpr int kPfUgXPitch = 4 * 64 + 16;                    // bytes a token: two tokens on are 8 banks on, so a warp's reads touch 32 different banks
static_assert(kGq8B * kPfUgXPitch <= sizeof(Gq8Stage<false>), "the streams' numbers fit in a stage");
static inline size_t pf_upgate_smem(bool runs) { return gemm_q8_smem(runs) + sizeof(PfUpGate); }
template <bool RUNS, bool BF = false>
__global__ void TLM_LB1(512) k_pf_hc_upgate(const PfHcArgs p, const GemmArgs u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    TLM_DYN_SMEM(uint8_t, raw);
    Gq8Stage<RUNS> * sm = (Gq8Stage<RUNS> *) raw;
    PfUpGate & ug = *(PfUpGate *) (raw + 2 * sizeof(Gq8Stage<RUNS>));
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, wr = warp / 4, wc = warp % 4, g = lane >> 2, t = lane & 3;
    const int e0 = (int) blockIdx.y * 32, c0 = (int) blockIdx.x * kGq8B, el = 8 * wr + g, nst = u.K / (32 * kGq8Units);
    auto issue_w = [&](int buf, int s) {
        for (int i = tid; i < kGq8B * 17; i += kGq8Threads) {
            const int r = i / 17, pc = i % 17, row = r % 32 / 8 * p.E + e0 + r / 32 * 8 + r % 8;
            gq8_copy8(sm[buf].w + r * kGq8Pitch + 8 * pc, u.w + (int64_t) row * u.row_bytes + (int64_t) s * kGq8Row + 8 * pc);
        }
    };
    issue_w(0, 0);                                          // (weights don't change: before the kernel in front has ended)
    if (tid < 4 * 32) ug.w[tid / 32][lane] = p.w[(size_t) (tid / 32) * p.E + e0 + lane];
    tlm_pdl_wait();
    gq8_issue_x<RUNS>(sm[0], u, c0, 0);
    uint8_t * const xs = (uint8_t *) &sm[nst & 1];           // BF: [token][stream][32 BF16], kPfUgXPitch bytes a token
    auto issue_s = [&]() {
        for (int i = tid; i < kGq8B * 16; i += kGq8Threads) {
            const int c = i / 16, pc = i % 16, col = c0 + c < u.N ? c0 + c : u.N - 1;
            tlm_cp_async16(xs + c * kPfUgXPitch + 16 * pc, (const uint8_t *) ((const uint16_t *) p.X + ((size_t) col * 4 + pc / 4) * p.E + e0) + 16 * (pc % 4));
        }
    };
    tlm_cp_async_commit();
    if (nst > 1) { issue_w(1, 1); gq8_issue_x<RUNS>(sm[1], u, c0, 1); }
    else if constexpr (BF) issue_s();
    tlm_cp_async_commit();
    { const int c = tid / 4; ug.rn[c][tid % 4] = c0 + c < u.N ? p.rn[(size_t) (c0 + c) * 4 + tid % 4] : 0.0f; }
    float x[4][2][4], acc[2][4][4];                         // [8-column tile][column][stream]: the streams' numbers, on their way during the product
    if constexpr (!BF) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            const int c = c0 + 32 * wc + 8 * j + 2 * t + o;
#pragma unroll
            for (int k = 0; k < 4; ++k) x[j][o][k] = c < u.N ? p.X[((size_t) c * 4 + k) * p.E + e0 + el] : 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    for (int s = 0; s < nst; ++s) {
        tlm_cp_async_wait<1>();
        __syncthreads();
        gq8_mul<RUNS>(sm[s & 1], wr, wc, g, t, acc);
        __syncthreads();                                    // (everyone is done with this stage)
        if (s + 2 < nst) { issue_w(s & 1, s + 2); gq8_issue_x<RUNS>(sm[s & 1], u, c0, s + 2); }
        else if constexpr (BF) { if (s + 2 == nst) issue_s(); }
        tlm_cp_async_commit();
    }
    if constexpr (BF) {
        tlm_cp_async_wait<0>();
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                const int c = 32 * wc + 8 * j + 2 * t + o;
#pragma unroll
                for (int k = 0; k < 4; ++k) x[j][o][k] = c0 + c < u.N ? __uint_as_float((uint32_t) *(const uint16_t *) (xs + c * kPfUgXPitch + 64 * k + 2 * el) << 16) : 0.0f;
            }
    }
    float * out = (float *) (BF ? (uint8_t *) &sm[(nst & 1) ^ 1] : raw);    // [token][kPfUgPitch]: nothing is loading any more and every stage is used up
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            const int c = 32 * wc + 8 * j + 2 * t + o;
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) v = tlm_fma(k_sigm(acc[k >> 1][j][2 * (k & 1) + o] * u.scale), x[j][o][k] * ug.rn[c][k] * ug.w[k][el], v);
            out[c * kPfUgPitch + el] = v * p.s;
        }
    __syncthreads();
    for (int q = warp; q < kGq8B && c0 + q < u.N; q += kGq8Threads / 32) {      // a warp a token: its 32 numbers are one 8-bit block
        const float v = out[q * kPfUgPitch + lane];
        const size_t at = (size_t) (c0 + q) * p.E + e0;
        p.h[at + lane] = v;
        a8_put(p.hq + at / 32, v);
    }
    tlm_cp_async_wait<0>();
    tlm_pdl_trigger();
#endif
}
// The router's products for all columns, float weights against the float input as decode has them, in kPfRtK numbers of K a block: out [piece][c][ne].
// Grid (ceil(N / 32), ceil(ne / 64), K / kPfRtK); 256 threads, 8 outputs each
constexpr int kPfRtK = 64;
template <int T>
__global__ void __launch_bounds__(256) k_pf_router(const uint8_t * w, int64_t row_bytes, const float * h, int K, int ne, int N, float * out) {
    TLM_SHARED float ws[64][kPfRtK + 1], xs[32][kPfRtK + 1];
    tlm_pdl_wait();
    const int tid = (int) threadIdx.x, c0 = (int) blockIdx.x * 32, r0 = (int) blockIdx.y * 64, k0 = (int) blockIdx.z * kPfRtK;
    for (int i = tid; i < 64 * kPfRtK; i += 256) { const int r = i / kPfRtK, k = i % kPfRtK; ws[r][k] = r0 + r < ne ? wf<T>(w + (int64_t) (r0 + r) * row_bytes, k0 + k) : 0.0f; }
    for (int i = tid; i < 32 * kPfRtK; i += 256) { const int c = i / kPfRtK, k = i % kPfRtK; xs[c][k] = c0 + c < N ? h[(size_t) (c0 + c) * K + k0 + k] : 0.0f; }
    __syncthreads();
    const int rr = tid % 32, cc = tid / 32;                         // rows rr, rr + 32; columns cc + 8 j
    float acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
    for (int k = 0; k < kPfRtK; ++k) {
        const float a = ws[rr][k], b = ws[rr + 32][k];
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float x = xs[cc + 8 * j][k]; acc[0][j] = tlm_fma(a, x, acc[0][j]); acc[1][j] = tlm_fma(b, x, acc[1][j]); }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + rr + 32 * i, c = c0 + cc + 8 * j;
            if (r < ne && c < N) out[((size_t) blockIdx.z * N + c) * ne + r] = acc[i][j];
        }
    tlm_pdl_trigger();
}
// logits [c * stride + e] = the pieces' sums. Grid (ceil(ne / 256), N); 256 threads
__global__ void __launch_bounds__(256) k_pf_router_sum(const float * out, int pieces, int ne, int N, float * logits, int stride) {
    tlm_pdl_wait();
    const int e = (int) (blockIdx.x * 256 + threadIdx.x), c = (int) blockIdx.y;
    if (e < ne) {
        float s = 0.0f;
        for (int q = 0; q < pieces; ++q) s += out[((size_t) q * N + c) * ne + e];
        logits[(size_t) c * stride + e] = s;
    }
    tlm_pdl_trigger();
}
// Grid ceil(N / 8); 256 threads, a warp a token. p.logits [N][ne + 1]
// the same for up to kTopkWide picks
__global__ void __launch_bounds__(256) k_pf_pick_wide(const RouterArgs p, int N) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.x * 8 + (int) threadIdx.x / TLM_WS;
    if (c < N) router_pick<false, kTopkWide>(p, c);
    tlm_pdl_trigger();
}
__global__ void __launch_bounds__(256) k_pf_pick(const RouterArgs p, int N) {
    tlm_pdl_wait();
    const int c = (int) (blockIdx.x * 8 + threadIdx.x / TLM_WS);
    if (c < N) router_pick(p, c);
    tlm_pdl_trigger();
}

} // namespace tlm
