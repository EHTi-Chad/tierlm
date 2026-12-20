// tierlm engine, kernel library tier T: attention on the f16 tensor cores (gpu.h's f16 tile; wave 7, kernel gaps 7).
//
//   k_attn_t<HD, KV>  causal attention for N query tokens over the context memory, dense span (cells 0..pos[c]); the
//                     same inputs and outputs as prefill_attn.cuh's k_pf_attn (queries from k_attn_prep /
//                     k_pf_attn_prep, f16 or q8_0 cache, output / sigmoid(gate) as floats and 8-bit blocks). For prompts,
//                     and for decode windows (N = the window, 1..16) while the span is dense (QSA not selecting yet).
//
// Rows: (token, query head) pairs of one KV head, head fastest, 16 a warp (NW warps a block: 64 rows for HD 128, 32 for
// HD 256), so each K / V tile is read once for the group. Per tile of 16 cells:
//   S = Q K^T             HD / 16 f16 tile products (Q as f16 in shared memory, K as f16: exact from an f16 cache)
//   online softmax        in f32, through shared memory (portable across the tile layouts): running max and sum per row
//   O = O alpha + P V     HD / 16 tile products, P as f16, V^T (cells as K) as f16; O in f32 accumulators
// Differences from tier P: Q and P rounded to f16 (and a q8_0 cache's numbers rounded to f16 on the way into the tile),
// tile sums in the hardware's order. A row's results never depend on the other rows of its block (masked cells add exact
// zeros), so outputs are the same whatever N and whichever tokens share a block.
#pragma once
#include "attn.cuh"
#include "prefill_attn.cuh"

namespace tlm {

constexpr int kAttTKT = 16;                                     // cells a tile
template <int HD> struct AttT { static constexpr int NW = HD == 128 ? 4 : 2, ROWS = 16 * NW, P = HD + 8; };

// Grid (ceil(N * G / ROWS), n_kv); 32 * NW threads. Arguments as k_pf_attn (PfAttArgs). G = n_head / n_kv <= 16.
template <int HD, int KV>
__global__ void __launch_bounds__(32 * AttT<HD>::NW) k_attn_t(const PfAttArgs p) {
#if defined(TLM_HAS_MMA_F16)
    constexpr int NW = AttT<HD>::NW, ROWS = AttT<HD>::ROWS, P = AttT<HD>::P, KT = kAttTKT, TP = KT + 8;
    static_assert(HD % 128 == 0 && HD <= 256, "HD: 128 or 256");
    __align__(16) TLM_SHARED uint16_t qs[ROWS * P];             // the block's queries (f16); later each warp's output stage
    __align__(16) TLM_SHARED uint16_t ks[KT * P];               // K tile [cell][d]
    __align__(16) TLM_SHARED uint16_t vt[HD * TP];              // V tile transposed [d][cell]
    __align__(16) TLM_SHARED uint16_t ps[NW][16 * TP];          // each warp's P [row][cell] (f16)
    TLM_SHARED float ss[NW][16][KT + 1];                        // each warp's S
    TLM_SHARED float mrun[NW][16], lrun[NW][16], alph[NW][16];
    TLM_SHARED int rpos[NW][16];
    tlm_pdl_wait();
    const int G = p.n_head / p.n_kv;
    const int g = (int) blockIdx.y, r0 = (int) blockIdx.x * ROWS;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), w = tid / TLM_WS;
    const int64_t hb = kv_row_bytes(KV, HD);
    // queries -> f16, rows (token r / G, head g G + r % G); rows past N are zeros
    for (int i = tid; i < ROWS * HD; i += 32 * NW) {
        const int r = i / HD, d = i % HD, row = r0 + r, tc = row / G;
        const float v = tc < p.N ? p.q[(size_t) tc * p.q_stride + (size_t) (g * G + row % G) * HD + d] : 0.0f;
        qs[r * P + d] = f2h_bits(v);
    }
    int lastc = (r0 + ROWS - 1) / G;
    if (lastc > p.N - 1) lastc = p.N - 1;
    const int nkeys = p.pos[lastc] + 1;                         // (positions ascending)
    if (lane < 16) {
        const int tc = (r0 + 16 * w + lane) / G;
        rpos[w][lane] = tc < p.N ? p.pos[tc] : -1;
        mrun[w][lane] = -INFINITY; lrun[w][lane] = 0.0f;
    }
    tlm_mmh_c o[HD / 16];
#pragma unroll
    for (int j = 0; j < HD / 16; ++j) tlm_mmh_zero(o[j]);
    for (int t0 = 0; t0 < nkeys; t0 += KT) {
        const int nt = KT < nkeys - t0 ? KT : nkeys - t0;
        __syncthreads();
        for (int i = tid; i < KT * HD; i += 32 * NW) {
            const int k = i / HD, d = i % HD;
            float kv = 0.0f, vv = 0.0f;
            if (k < nt) {
                kv = kv_get(KV, p.k_cache + (int64_t) (t0 + k) * p.k_cell + g * hb, d);
                vv = kv_get(KV, p.v_cache + (int64_t) (t0 + k) * p.v_cell + g * hb, d);
            }
            ks[k * P + d] = f2h_bits(kv);
            vt[d * TP + k] = f2h_bits(vv);
        }
        __syncthreads();
        // S = Q K^T for this warp's 16 rows
        tlm_mmh_c s;
        tlm_mmh_zero(s);
#pragma unroll
        for (int d0 = 0; d0 < HD; d0 += 16) {
            tlm_mmh_a a; tlm_mmh_b b;
            tlm_mmh_load_a(a, qs + (16 * w) * P + d0, P);
            tlm_mmh_load_b(b, ks + d0, P);
            tlm_mmh(s, a, b);
        }
        for (int i = 0; i < TLM_MMH_C_N; ++i) { int r, c; tlm_mmh_c_at(i, r, c); ss[w][r][c] = tlm_mmh_c_get(s, i); }
        tlm_warp_barrier();
        // online softmax: 2 lanes a row, 8 cells each
        {
            const int r = lane >> 1, hf = lane & 1, pr = rpos[w][r];
            float x[8], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k = 8 * hf + j;
                x[j] = (k < nt && t0 + k <= pr) ? ss[w][r][k] * p.scale : -INFINITY;
                mx = k_fmax(mx, x[j]);
            }
            mx = k_fmax(mx, tlm_shfl_xor(mx, 1));
            const float mo = mrun[w][r], mn = k_fmax(mo, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float e = mn == -INFINITY ? 0.0f : k_exp(x[j] - mn);
                const uint16_t eh = f2h_bits(e);
                ps[w][r * TP + 8 * hf + j] = eh;
                sum += h2f_d(eh);                               // (the sum of the probabilities the tiles use)
            }
            sum += tlm_shfl_xor(sum, 1);
            tlm_warp_barrier();
            if (hf == 0) {
                const float a = mn == -INFINITY ? 1.0f : k_exp(mo - mn);
                alph[w][r] = a; mrun[w][r] = mn; lrun[w][r] = lrun[w][r] * a + sum;
            }
        }
        tlm_warp_barrier();
        // O = O alpha + P V
        tlm_mmh_a pa;
        tlm_mmh_load_a(pa, &ps[w][0], TP);
#pragma unroll
        for (int j = 0; j < HD / 16; ++j) {
            for (int i = 0; i < TLM_MMH_C_N; ++i) { int r, c; tlm_mmh_c_at(i, r, c); tlm_mmh_c_set(o[j], i, tlm_mmh_c_get(o[j], i) * alph[w][r]); }
            tlm_mmh_b vb;
            tlm_mmh_load_b(vb, vt + (16 * j) * TP, TP);
            tlm_mmh(o[j], pa, vb);
        }
        tlm_warp_barrier();
    }
    __syncthreads();
    // epilogue: per half of HD, the warp's 16 rows x HD / 2 as floats in its part of qs, then / l, x sigmoid(gate), 8-bit
    float * stage = (float *) (qs + (16 * w) * P);              // 16 x (HD / 2) floats fit in 16 x P halves
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
        for (int j = 0; j < HD / 16; ++j) {
            if (j / (HD / 32) != hh) continue;
            for (int i = 0; i < TLM_MMH_C_N; ++i) { int r, c; tlm_mmh_c_at(i, r, c); stage[r * (HD / 2) + (16 * j - hh * HD / 2) + c] = tlm_mmh_c_get(o[j], i); }
        }
        tlm_warp_barrier();
        for (int r = 0; r < 16; ++r) {
            const int row = r0 + 16 * w + r, tc = row / G, h = g * G + row % G;
            if (tc >= p.N) break;
            const float l = lrun[w][r], inv = l > 0.0f ? 1.0f / l : 0.0f;
            for (int b = 0; b < HD / 64; ++b) {                 // 32-number blocks of this half: a warp each, lane a number
                const int d = hh * HD / 2 + 32 * b + lane;
                float v = stage[r * (HD / 2) + 32 * b + lane] * inv;
                if (p.qg) v *= k_sigm(p.qg[(size_t) tc * p.qg_stride + (size_t) h * 2 * HD + HD + d]);
                if (p.o) p.o[(size_t) tc * p.o_stride + (size_t) h * HD + d] = v;
                a8_put(p.oq + (size_t) tc * p.oq_stride + ((size_t) h * HD + d) / 32, v);
            }
        }
        tlm_warp_barrier();
    }
    tlm_pdl_trigger();
#endif
}

} // namespace tlm
