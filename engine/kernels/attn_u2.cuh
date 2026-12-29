// tierlm engine, kernel library: QSA's sparse attention for a whole piece of a prompt, second version (NVIDIA sm_80+, f16 tensor cores, f16 context
// memory, 8 query heads a KV head of 256 numbers: Qwen4-35B-A3B). Same joined lists (k_pf_qsa_union), same inputs and outputs as attn_u.cuh's k_attn_u.
//
//   k_attn_p<HD>   What differs from k_attn_u is who holds what. There a warp holds 2 tokens x 8 heads as the 16 ROWS of its products and needs 251
//                  registers a thread, so 8 warps fit on a multiprocessor. Here a token's 8 heads are the 8 COLUMNS of the products
//                  (S = K Q^T, O = V^T P), a block of 512 threads has two warps a token, and each of the two takes half of a stage's cells (16 of 32)
//                  through both products with its own running maximum and sum; the two halves are joined once, at the end (exactly: sums of
//                  exponentials over two sets of cells). A thread then needs about half the registers and 16 warps fit on a multiprocessor.
//                  A warp skips a half-stage none of whose 4 blocks its token chose (k_attn_u: a warp works when either of its 2 tokens did).
//                  The outputs' running rescale is left out in the stages where no head's maximum rose (most of them).
//
// Rounded to f16: Q, P, as k_attn_u. Not bit for bit k_attn_u's output: the cells are summed in another order.
#pragma once
#include "attn_u.cuh"

namespace tlm {

#if defined(TLM_HAS_ATTN_R)
constexpr int kAttPT = 32, kAttPThreads = 512;                  // cells a stage (8 blocks of 4); 16 warps
template <int HD> constexpr int kAttPPitch = 2 * HD + 16;
// two stages of keys and values; at the end the same memory passes the second halves' sums (8 tokens x 32 lanes x (HD / 4 + 4) floats)
static inline size_t attn_p_smem(int hd) { const size_t a = (size_t) 2 * 2 * kAttPT * (2 * hd + 16), b = (size_t) 8 * 32 * (hd / 4 + 4) * 4; return a > b ? a : b; }
static inline bool attn_p_takes(int n_head, int n_kv, int hd, int kv_type) { return n_kv > 0 && n_head == 8 * n_kv && hd == 256 && kv_type == KV_F16; }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// four 8 x 8 tiles of f16 as they lie: lane i gives the address of row i % 8 of tile i / 8
static __device__ __forceinline__ void ap_ldm4(uint32_t (&r)[4], const uint8_t * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned) __cvta_generic_to_shared(p)) : "memory");
}
static __device__ __forceinline__ void ap_ldm4t(uint32_t (&r)[4], const uint8_t * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned) __cvta_generic_to_shared(p)) : "memory");
}
// 2^x by the card's own instruction (X & 64, tests: e^x by expf, the scores then unscaled)
template <int X> static __device__ __forceinline__ float ap_exp(float x) {
    if (X & 64) return k_exp(x);
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
#endif

// Grid (ceil(N / 8), n_kv); 512 threads; dynamic shared memory attn_p_smem(HD). n_head = 8 n_kv. X: 0 (tests only, bits: 1 no rescale skip, 2 no S products, 4 no O products, 8 no exponentials, 16 no loads, 32 no reads of shared memory, 64 expf for the exponentials)
template <int HD, int X = 0>
__global__ void __launch_bounds__(512, 1) k_attn_p(const UniAttArgs up) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KT = kAttPT, PITCH = kAttPPitch<HD>, NK = HD / 16, G = 8, QT = 8;
    static_assert(HD == 256, "HD: 256");
    TLM_DYN_SMEM(uint8_t, sm);                                  // [stage][K, V][cell][PITCH]
    const PfAttArgs & p = up.a;
    tlm_pdl_wait();
    const int kvh = (int) blockIdx.y, tile = (int) blockIdx.x, c0 = tile * QT;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, tk = warp >> 1, half = warp & 1, g = lane >> 2, c = lane & 3;
    const int * uni = up.uni + (size_t) tile * up.uni_stride;
    const int ne = uni[0], nst = (ne + 7) / 8;
    const int * ent = uni + 4;
    const int64_t hb = (int64_t) HD * 2;
    // a stage's 32 cells: 64 pieces of 16 bytes each for K and V; a thread copies 4 of them
    auto issue = [&](int s) {
        uint8_t * b = sm + (size_t) (s & 1) * 2 * KT * PITCH;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = tid + 512 * j, k = i >> 5, pc = i & 31, ei = 8 * s + (k >> 2);
            if (ei < ne && !(X & 16)) {
                const int at = (ent[ei] >> 8) * 4 + (k & 3), cell = at < up.cells ? at : up.cells - 1;
                tlm_cp_async16(b + k * PITCH + 16 * pc, p.k_cache + (int64_t) cell * p.k_cell + kvh * hb + 16 * pc);
                tlm_cp_async16(b + (KT + k) * PITCH + 16 * pc, p.v_cache + (int64_t) cell * p.v_cell + kvh * hb + 16 * pc);
            }
        }
    };
    if (nst > 0) issue(0);
    tlm_cp_async_commit();
    if (nst > 1) issue(1);
    tlm_cp_async_commit();
    const int tc = c0 + tk;
    const bool ok = tc < p.N;
    const int pos = ok ? p.pos[tc] : -1;                        // (an empty token sees nothing)
    // Q as the products' second factor: head g, numbers 16 k + 2 c, + 1 and 16 k + 8 + 2 c, + 1
    uint32_t q[NK][2];
    {
        const float * qr = p.q + (size_t) (ok ? tc : p.N - 1) * p.q_stride + (size_t) (kvh * G + g) * HD + 2 * c;
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            const float2 a = *(const float2 *) (qr + 16 * k), b = *(const float2 *) (qr + 16 * k + 8);
            q[k][0] = ar_pack(a.x, a.y); q[k][1] = ar_pack(b.x, b.y);
        }
    }
    // O: [16 numbers][.. 4]: numbers 16 j + g and 16 j + g + 8 of heads 2 c and 2 c + 1
    float o[NK][4], m[2] = {-1e30f, -1e30f}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < NK; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    const unsigned bit = 1u << tk;
    const float sc2 = X & 64 ? p.scale : p.scale * 1.4426950408889634f;     // scores in powers of 2: an exponential is then one instruction
    const int4 ez = {0, 0, 0, 0};
    int4 ea = ez, eb = ez;                                      // this half's 4 blocks of the stage at hand and of the next
    if (4 * half < ne) ea = *(const int4 *) (ent + 4 * half);
    if (8 + 4 * half < ne) eb = *(const int4 *) (ent + 8 + 4 * half);
    for (int st = 0; st < nst; ++st) {
        tlm_cp_async_wait<1>();
        __syncthreads();
        const int4 e4 = ea;                                     // (read a stage ahead: a read from the card's memory right here would hold every stage up)
        ea = eb; eb = ez;
        if (8 * (st + 2) + 4 * half < ne) eb = *(const int4 *) (ent + 8 * (st + 2) + 4 * half);
        if ((unsigned) (e4.x | e4.y | e4.z | e4.w) & bit) {
            const uint8_t * kb = sm + (size_t) (st & 1) * 2 * KT * PITCH + (size_t) 16 * half * PITCH, * vb = kb + KT * PITCH;
            // S = K Q^T: this lane: cells g and g + 8 of the half's 16, heads 2 c and 2 c + 1 (two sums, so that a product doesn't wait for the one before)
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint8_t * ka = kb + ((lane & 7) + 8 * ((lane >> 3) & 1)) * PITCH + 16 * (lane >> 4);
#pragma unroll
            for (int k = 0; k < NK; k += 2) {
                uint32_t a[4], b[4];
                if (!(X & 32)) { ap_ldm4(a, ka + 32 * k); ap_ldm4(b, ka + 32 * k + 32); } else { a[0] = a[2] = b[1] = b[3] = q[k][0]; a[1] = a[3] = b[0] = b[2] = q[k][1]; }
                if (!(X & 2)) { ar_mma(s, a, q[k][0], q[k][1]); ar_mma(s2, b, q[k + 1][0], q[k + 1][1]); } else { s[0] += (float) (a[0] ^ b[1]); }
            }
            // the cell of row g is block g / 4's cell g % 4; of row g + 8, block 2 + g / 4's
            const int en[2] = {g < 4 ? e4.x : e4.y, g < 4 ? e4.z : e4.w};
            uint32_t w[2];                                      // head 2 c + e: the weights of cells g (low) and g + 8 (high)
            float a[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float x[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) x[r] = (en[r] & bit) && (en[r] >> 8) * 4 + (g & 3) <= pos ? (s[2 * r + e] + s2[2 * r + e]) * sc2 : -INFINITY;
                float mx = k_fmax(m[e], k_fmax(x[0], x[1]));
                mx = k_fmax(mx, tlm_shfl_xor(mx, 4, 32));
                mx = k_fmax(mx, tlm_shfl_xor(mx, 8, 32));
                mx = k_fmax(mx, tlm_shfl_xor(mx, 16, 32));     // (finite: m is)
                w[e] = X & 8 ? ar_pack(x[0] - mx, x[1] - mx) : ar_pack(ap_exp<X>(x[0] - mx), ap_exp<X>(x[1] - mx));
                float sum = ar_lo(w[e]) + ar_hi(w[e]);
                sum += tlm_shfl_xor(sum, 4, 32);
                sum += tlm_shfl_xor(sum, 8, 32);
                sum += tlm_shfl_xor(sum, 16, 32);
                a[e] = X & 8 ? 1.0f : ap_exp<X>(m[e] - mx);
                l[e] = l[e] * a[e] + sum;
                m[e] = mx;
            }
            // P as the next product's second factor: head g, cells 2 c, 2 c + 1 and 8 + 2 c, 8 + 2 c + 1; they lie with lanes (cell, head / 2)
            uint32_t pb[2];
            {
                const int la = 8 * c + (g >> 1), lb = la + 4;
                const uint32_t a0 = __shfl_sync(0xffffffffu, w[0], la), a1 = __shfl_sync(0xffffffffu, w[1], la);
                const uint32_t b0 = __shfl_sync(0xffffffffu, w[0], lb), b1 = __shfl_sync(0xffffffffu, w[1], lb);
                const uint32_t wa = g & 1 ? a1 : a0, wb = g & 1 ? b1 : b0;
                pb[0] = (wa & 0xffffu) | (wb << 16);
                pb[1] = (wa >> 16) | (wb & 0xffff0000u);
            }
            if ((X & 1) || __any_sync(0xffffffffu, a[0] != 1.0f || a[1] != 1.0f))
#pragma unroll
                for (int j = 0; j < NK; ++j) { o[j][0] *= a[0]; o[j][1] *= a[1]; o[j][2] *= a[0]; o[j][3] *= a[1]; }
            // O += V^T P: numbers 16 j .. 16 j + 15 by the half's 16 cells
            const uint8_t * va = vb + ((lane & 7) + 8 * (lane >> 4)) * PITCH + 16 * ((lane >> 3) & 1);
#pragma unroll
            for (int j = 0; j < NK; ++j) {
                uint32_t v[4];
                if (!(X & 32)) ap_ldm4t(v, va + 32 * j); else { v[0] = v[2] = q[j][0]; v[1] = v[3] = q[j][1]; }
                if (!(X & 4)) ar_mma(o[j], v, pb[0], pb[1]); else o[j][0] += (float) (v[0] ^ v[3] ^ pb[0]);
            }
        }
        __syncthreads();
        if (st + 2 < nst) issue(st + 2);
        tlm_cp_async_commit();
    }
    tlm_cp_async_wait<0>();
    __syncthreads();
    // the second half's sums to the first, which joins them: two sets of cells, each with its own largest score
    float * xb = (float *) sm + ((size_t) tk * 32 + lane) * (4 * NK + 4);
    if (half) {
#pragma unroll
        for (int j = 0; j < NK; ++j) { xb[4 * j] = o[j][0]; xb[4 * j + 1] = o[j][1]; xb[4 * j + 2] = o[j][2]; xb[4 * j + 3] = o[j][3]; }
        xb[4 * NK] = m[0]; xb[4 * NK + 1] = m[1]; xb[4 * NK + 2] = l[0]; xb[4 * NK + 3] = l[1];
    }
    __syncthreads();
    if (!half && ok) {
        float f0[2], f1[2], inv[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float m1 = xb[4 * NK + e], l1 = xb[4 * NK + 2 + e], mx = k_fmax(m[e], m1);
            f0[e] = ap_exp<X>(m[e] - mx); f1[e] = ap_exp<X>(m1 - mx);
            const float ll = l[e] * f0[e] + l1 * f1[e];
            inv[e] = ll > 0.0f ? 1.0f / ll : 0.0f;
        }
        // out: / the sum, x sigmoid(gate); a head's block of 32 numbers is 4 of each of the 8 lanes with this lane's c
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const size_t d0 = (size_t) (kvh * G + 2 * c + e) * HD;
            const float * gt = p.qg ? p.qg + (size_t) tc * p.qg_stride + 2 * d0 + HD : nullptr;
            for (int b = 0; b < HD / 32; ++b) {
                float v[4], amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {                   // numbers 32 b + 16 (i / 2) + 8 (i % 2) + g
                    const int d = 32 * b + 16 * (i >> 1) + 8 * (i & 1) + g, j = 2 * b + (i >> 1), f = 2 * (i & 1) + e;
                    float x = 0.0f, y = 0.0f;
#pragma unroll
                    for (int jj = 0; jj < NK; ++jj) if (jj == j) { x = o[jj][f]; y = xb[4 * jj + f]; }     // (registers have no index)
                    x = (x * f0[e] + y * f1[e]) * inv[e];
                    if (gt) x *= k_sigm(gt[d]);
                    v[i] = x;
                    amax = k_fmax(amax, fabsf(x));
                    if (p.o) p.o[(size_t) tc * p.o_stride + d0 + d] = x;
                }
                amax = k_fmax(amax, tlm_shfl_xor(amax, 4, 32));
                amax = k_fmax(amax, tlm_shfl_xor(amax, 8, 32));
                amax = k_fmax(amax, tlm_shfl_xor(amax, 16, 32));
                const float dl = amax / 127.0f;                 // wdot.cuh a8_quant's rounding
                A8g * out = p.oq + (size_t) tc * p.oq_stride + d0 / 32 + b;
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int qq = amax == 0.0f ? 0 : (int) roundf(v[i] / dl);
                    out->q[16 * (i >> 1) + 8 * (i & 1) + g] = (int8_t) qq;
                    if (i < 2) s0 += qq; else s1 += qq;
                }
                s0 += tlm_shfl_xor(s0, 4, 32); s0 += tlm_shfl_xor(s0, 8, 32); s0 += tlm_shfl_xor(s0, 16, 32);
                s1 += tlm_shfl_xor(s1, 4, 32); s1 += tlm_shfl_xor(s1, 8, 32); s1 += tlm_shfl_xor(s1, 16, 32);
                if (g == 0) { out->d = dl; out->s0 = dl * (float) s0; out->s1 = dl * (float) s1; out->pad = 0.0f; }
            }
        }
    }
    tlm_pdl_trigger();
#endif
}
#endif // NVIDIA

} // namespace tlm
