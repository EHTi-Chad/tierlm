// tierlm engine, kernel library: a prompt's attention with everything a row owns in registers (NVIDIA sm_80+, f16 tensor cores).
//
//   k_attn_r<HD, KV>  causal attention for N tokens over the dense span (cells 0..pos[c]); same inputs and outputs as prefill_attn.cuh's
//                     k_pf_attn (PfAttArgs; output x sigmoid(gate) as floats and 8-bit blocks).
//
// 64 rows a block (QT = 64 / G tokens x the G query heads of one KV head, head fastest), 16 a warp. Per 32 cells of K and V:
//   S = Q K^T         Q's fragments are read once from the card and stay in registers
//   online softmax    on S's own fragments: a lane has cells 2c, 2c + 1 of rows g and g + 8, which is also how P goes into the next product, so
//                     the weights never pass through shared memory (attn_t.cuh's do, twice, and its O is rescaled there too)
//   O = O a + P V     O in registers, f32
// K's and Q's numbers are paired 8 to a lane in the order they lie in memory (any order of K's 256 terms is the same product, as long as both
// sides use it), so an f16 cache is copied straight into shared memory, two stages of 32 cells: one loading while one is used.
// Rounded to f16: Q, P (and a q8_0 cache's numbers). The sum of a row's weights is of the rounded ones. A row's result doesn't depend on the
// other rows of its block. The last tokens (the longest spans) are the first blocks, so no long block starts last.
#pragma once
#include "prefill_attn.cuh"

namespace tlm {

#if !defined(TLM_HOST_EMU) && !defined(TLM_HIP) && defined(__CUDACC__)
#define TLM_HAS_ATTN_R 1
constexpr int kAttRT = 32, kAttRThreads = 128;                  // cells a stage; 4 warps
static inline size_t attn_r_smem(int hd) { return (size_t) 2 * 2 * kAttRT * (2 * hd + 16); }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void ar_mma(float (&d)[4], const uint32_t * a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// four 8 x 8 tiles of f16, transposed on the way in: lane i gives the address of row i % 8 of tile i / 8
static __device__ __forceinline__ void ar_ldm4t(uint32_t (&r)[4], const uint8_t * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned) __cvta_generic_to_shared(p)));
}
static __device__ __forceinline__ uint32_t ar_pack(float lo, float hi) { const __half2 h = __floats2half2_rn(lo, hi); return *(const uint32_t *) &h; }
static __device__ __forceinline__ float ar_lo(uint32_t u) { return h2f_d((uint16_t) u); }
static __device__ __forceinline__ float ar_hi(uint32_t u) { return h2f_d((uint16_t) (u >> 16)); }
#endif

// Grid (ceil(N / (64 / G)), n_kv); 128 threads; dynamic shared memory attn_r_smem(HD). G = n_head / n_kv (one that doesn't divide 64: the last 64 % G rows stay empty).
template <int HD, int KV>
__global__ void TLM_LB1(128) k_attn_r(const PfAttArgs p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KT = kAttRT, PITCH = 2 * HD + 16, NB = KT / 8, NJ = HD / 8, NU = HD / 32;
    static_assert(HD % 128 == 0 && HD <= 256, "HD: 128 or 256");
    TLM_DYN_SMEM(uint8_t, sm);                                  // [stage][K, V][cell][PITCH]
    const int G = p.n_head / p.n_kv, QT = kPfAttRows / G;
    const int kvh = (int) blockIdx.y, c0 = (int) (gridDim.x - 1 - blockIdx.x) * QT;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, g = lane >> 2, c = lane & 3;
    const int clast = (c0 + QT < p.N ? c0 + QT : p.N) - 1;
    const int nkeys = pf_att_end(p, clast), first = pf_att_first(p, c0), nst = nkeys > first ? (nkeys - first + KT - 1) / KT : 0;
    const unsigned span = pf_att_span(p);
    const int64_t hb = kv_row_bytes(KV, HD);
    auto issue = [&](int s) {
        uint8_t * b = sm + (size_t) (s & 1) * 2 * KT * PITCH;
        if constexpr (KV == KV_F16) {
            for (int i = tid; i < KT * (HD / 8); i += kAttRThreads) {
                const int k = i / (HD / 8), pc = i % (HD / 8), cell = first + s * KT + k < nkeys ? first + s * KT + k : nkeys - 1;
                tlm_cp_async16(b + k * PITCH + 16 * pc, p.k_cache + (int64_t) cell * p.k_cell + kvh * hb + 16 * pc);
                tlm_cp_async16(b + (KT + k) * PITCH + 16 * pc, p.v_cache + (int64_t) cell * p.v_cell + kvh * hb + 16 * pc);
            }
        } else {
            for (int i = tid; i < KT * HD; i += kAttRThreads) {
                const int k = i / HD, d = i % HD, cell = first + s * KT + k < nkeys ? first + s * KT + k : nkeys - 1;
                *(uint16_t *) (b + k * PITCH + 2 * d) = (uint16_t) f2h_bits(kv_get(KV, p.k_cache + (int64_t) cell * p.k_cell + kvh * hb, d));
                *(uint16_t *) (b + (KT + k) * PITCH + 2 * d) = (uint16_t) f2h_bits(kv_get(KV, p.v_cache + (int64_t) cell * p.v_cell + kvh * hb, d));
            }
        }
    };
    tlm_pdl_wait();
    if (nst > 0) issue(0);
    tlm_cp_async_commit();
    if (nst > 1) issue(1);
    tlm_cp_async_commit();
    // rows g and g + 8 of the warp's 16
    int tc[2], hh[2], pos[2];
    bool ok[2];
    uint32_t q[NU][2][4];                                       // the lane's 8 numbers of every 32, both rows; [half of the 8][A words]
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = 16 * warp + g + 8 * r;
        tc[r] = c0 + row / G; hh[r] = kvh * G + row % G; ok[r] = tc[r] < p.N && row < QT * G;
        pos[r] = p.pos[ok[r] ? tc[r] : clast];
        const float * qr = p.q + (size_t) (ok[r] ? tc[r] : clast) * p.q_stride + (size_t) hh[r] * HD + 8 * c;
#pragma unroll
        for (int u = 0; u < NU; ++u)
#pragma unroll
            for (int w = 0; w < 4; ++w) q[u][w >> 1][2 * (w & 1) + r] = ar_pack(qr[32 * u + 2 * w], qr[32 * u + 2 * w + 1]);
    }
    float o[NJ][4], m[2] = {-1e30f, -1e30f}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < NJ; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    if (p.carry && p.lo > 0)
#pragma unroll
        for (int r = 0; r < 2; ++r) if (ok[r]) {
            const float * y = pf_att_carry(p, tc[r], hh[r], HD);
#pragma unroll
            for (int j = 0; j < NJ; ++j) { o[j][2 * r] = y[8 * j + 2 * c]; o[j][2 * r + 1] = y[8 * j + 2 * c + 1]; }
            m[r] = y[HD]; l[r] = y[HD + 1];
        }
    for (int st = 0; st < nst; ++st) {
        tlm_cp_async_wait<1>();
        __syncthreads();
        const uint8_t * kb = sm + (size_t) (st & 1) * 2 * KT * PITCH, * vb = kb + KT * PITCH;
        float s[NB][4];
#pragma unroll
        for (int n = 0; n < NB; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
        for (int u = 0; u < NU; ++u)
#pragma unroll
            for (int n = 0; n < NB; ++n) {
                const int4 k = *(const int4 *) (kb + (8 * n + g) * PITCH + 64 * u + 16 * c);
                ar_mma(s[n], q[u][0], (uint32_t) k.x, (uint32_t) k.y);
                ar_mma(s[n], q[u][1], (uint32_t) k.z, (uint32_t) k.w);
            }
        uint32_t pw[NB / 2][4];                                 // P as the next product's A words
        float a[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float mx = m[r];
#pragma unroll
            for (int n = 0; n < NB; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float & x = s[n][2 * r + e];
                    x = (unsigned) (pos[r] - first - st * KT - 8 * n - 2 * c - e) < span ? x * p.scale : -INFINITY;
                    mx = k_fmax(mx, x);
                }
            mx = k_fmax(mx, tlm_shfl_xor(mx, 1, 4));
            mx = k_fmax(mx, tlm_shfl_xor(mx, 2, 4));            // (finite: m is)
            float sum = 0.0f;
#pragma unroll
            for (int n = 0; n < NB; ++n) {
                const uint32_t w = ar_pack(k_exp(s[n][2 * r] - mx), k_exp(s[n][2 * r + 1] - mx));
                pw[n >> 1][2 * (n & 1) + r] = w;
                sum += ar_lo(w) + ar_hi(w);
            }
            sum += tlm_shfl_xor(sum, 1, 4);
            sum += tlm_shfl_xor(sum, 2, 4);
            a[r] = k_exp(m[r] - mx);
            l[r] = l[r] * a[r] + sum;
            m[r] = mx;
        }
#pragma unroll
        for (int j = 0; j < NJ; j += 2) {
#pragma unroll
            for (int e = 0; e < 2; ++e) { o[j + e][0] *= a[0]; o[j + e][1] *= a[0]; o[j + e][2] *= a[1]; o[j + e][3] *= a[1]; }
#pragma unroll
            for (int h = 0; h < NB / 2; ++h) {
                uint32_t v[4];                                  // tiles: cells 0-7 and 8-15 of numbers 8j.., then of 8j + 8..
                ar_ldm4t(v, vb + (16 * h + (lane & 15)) * PITCH + 16 * (j + (lane >> 4)));
                ar_mma(o[j], pw[h], v[0], v[1]);
                ar_mma(o[j + 1], pw[h], v[2], v[3]);
            }
        }
        __syncthreads();
        if (st + 2 < nst) issue(st + 2);
        tlm_cp_async_commit();
    }
    tlm_cp_async_wait<0>();
    if (p.more) {
#pragma unroll
        for (int r = 0; r < 2; ++r) if (ok[r]) {
            float * y = pf_att_carry(p, tc[r], hh[r], HD);
#pragma unroll
            for (int j = 0; j < NJ; ++j) { y[8 * j + 2 * c] = o[j][2 * r]; y[8 * j + 2 * c + 1] = o[j][2 * r + 1]; }
            if (c == 0) { y[HD] = m[r]; y[HD + 1] = l[r]; }
        }
        tlm_pdl_trigger();
        return;
    }
    // out: / the sum, x sigmoid(gate); a block of 32 numbers is 8 of each of the quad's lanes
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float inv = l[r] > 0.0f ? 1.0f / l[r] : 0.0f;
        const size_t d0 = (size_t) hh[r] * HD;
        const float * gt = p.qg ? p.qg + (size_t) (ok[r] ? tc[r] : clast) * p.qg_stride + 2 * d0 + HD : nullptr;
        for (int b = 0; b < HD / 32; ++b) {
            float v[4][2], amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int d = 32 * b + 8 * j + 2 * c + e;
                    float x = 0.0f;
#pragma unroll
                    for (int jj = 0; jj < HD / 32; ++jj) if (jj == b) x = o[4 * jj + j][2 * r + e];     // (registers have no index)
                    x *= inv;
                    if (gt) x *= k_sigm(gt[d]);
                    v[j][e] = x;
                    amax = k_fmax(amax, fabsf(x));
                    if (p.o && ok[r]) p.o[(size_t) tc[r] * p.o_stride + d0 + d] = x;
                }
            amax = k_fmax(amax, tlm_shfl_xor(amax, 1, 4));
            amax = k_fmax(amax, tlm_shfl_xor(amax, 2, 4));
            const float dl = amax / 127.0f;                     // wdot.cuh a8_quant's rounding
            A8g * out = p.oq + (size_t) (ok[r] ? tc[r] : clast) * p.oq_stride + d0 / 32 + b;
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int qq = amax == 0.0f ? 0 : (int) roundf(v[j][e] / dl);
                    if (ok[r]) out->q[8 * j + 2 * c + e] = (int8_t) qq;
                    if (j < 2) s0 += qq; else s1 += qq;
                }
            s0 += tlm_shfl_xor(s0, 1, 4); s0 += tlm_shfl_xor(s0, 2, 4);
            s1 += tlm_shfl_xor(s1, 1, 4); s1 += tlm_shfl_xor(s1, 2, 4);
            if (c == 0 && ok[r]) { out->d = dl; out->s0 = dl * (float) s0; out->s1 = dl * (float) s1; out->pad = 0.0f; }
        }
    }
    tlm_pdl_trigger();
#endif
}
#endif // NVIDIA

} // namespace tlm
