// DeepSeek V4 (deepseek4): the kernels its step needs beside the library's. What each token does in a layer:
//
//   the streams      X[c] is HC = 4 copies of the width. Before a block, 24 numbers m = fn . rms(X[c]) give: how much of each copy goes in (pre), how
//                    much of the block's output each copy gets (post), and how the copies are mixed among themselves (comb, 4 x 4, made doubly
//                    stochastic). k_d4_hc_in works out fn . X in pieces and the norm beside it (the norm only scales the 24 sums, so it needs no pass of
//                    its own); k_d4_hc_mix does all the rest, and mixes X in place there and then. The block's last product then adds post x its
//                    output to the copies as Qwen4's do (WE_INJECT): two launches a mixer, none after the block.
//   attention        one row of 512 a token is key AND value for all 64 heads. A token sees the last `win` rows (a ring), and entries: every `ratio`
//                    finished tokens packed into one row (k_d4_entries). Ratio 128: all of them; ratio 4: the `top` an indexer scores highest
//                    (k_d4_score, then the library's k_qsa_select). k_d4_attn reads a row once for its scores and its sum; k_d4_comb joins the parts
//                    with the head's sink and turns the result back by the token's position.
// Everything a conversation keeps is addressed by position (rings with 64 rows to spare, an entry's place from its last token), and what a token may see is
// worked out from its position alone: guesses that are thrown away need no undo.
//
// CUDA, HIP and the host emulator from one source (kcommon.cuh). A token's numbers don't depend on the window's width.
#pragma once
#include "../../kernels/kcommon.cuh"
#include "../../kernels/experts.cuh"

namespace tlm {
namespace d4 {

constexpr int kHC = 4, kRows = (2 + kHC) * kHC;            // copies; the mixer's numbers a token
constexpr int kSlice = 512;                                // numbers of X a k_d4_hc_in block takes
constexpr int kHD = 512, kRot = 64;                        // a head, its rotated last numbers (numbers next to each other in pairs)
constexpr int kIHeads = 64, kID = 128;                     // the indexer
constexpr int kG = 4;                                      // heads a k_d4_attn block

struct Tab { const uint8_t * p; int64_t rb; int type, blk, bytes; };       // a matrix read number by number, any type
static __device__ __forceinline__ float tab_at(const Tab & t, int r, int i) {
    const uint8_t * row = t.p + (int64_t) r * t.rb;
    return t.type == T_F32 ? ((const float *) row)[i] : deq(t.type, row + (int64_t) (i / t.blk) * t.bytes, i % t.blk);
}
struct Rope { float inv[kRot / 2]; };                      // radians a position, a pair
// number t (0 .. 63) of the rotated part: v itself, o its pair's other one
static __device__ __forceinline__ float turn(const Rope & r, int t, float pos, float v, float o) {
    const float th = pos * r.inv[t >> 1], cs = k_cos(th), sn = k_sin(th);
    return t & 1 ? o * sn + v * cs : v * cs - o * sn;
}

// a prompt's experts: prefill_moe.cuh's k_moe_swiglu with the two inputs held to a limit. Grid (ceil(F / 256), rows); 256 threads, a warp a block of 32
__global__ void __launch_bounds__(256) k_d4_pf_swiglu(const float * gu, int64_t gu_stride, int F, A8g * act, int64_t act_stride, float lim) {
    tlm_pdl_wait();
    const int j = (int) blockIdx.y, b = (int) blockIdx.x * 8 + (int) threadIdx.x / TLM_WS;
    if (b < F / 32) {
        const float * r = gu + (size_t) j * gu_stride;
        const int f = 32 * b + tlm_lane();
        a8_put(act + (size_t) j * act_stride + b, k_swiglu(r[f], r[F + f], lim));
    }
    tlm_pdl_trigger();
}

struct HcArgs {
    float * X; int64_t X_stride; int E;                    // [c][4][E]
    Tab fn; int rows;                                      // 24, or 4 (the last mixer)
    const float * base, * scale, * norm;
    float heps, eps; int iters;
    float * part;                                          // [c][4 E / kSlice][kRows + 1]
    float * h; A8g * hq; float * injf;                     // injf [c][4]: post
    const int * n_dev;
};
// Grid 4 E / kSlice; 256 threads
__global__ void __launch_bounds__(256) k_d4_hc_in(const HcArgs p) {
    constexpr int PER = kSlice / 256;
    TLM_SHARED float red[kWinMax][kRows + 1][8];
    const int s = (int) blockIdx.x, S = (int) gridDim.x, tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / TLM_WS;
    float w[kRows][PER];                                   // (weights: before the wait)
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
        for (int j = 0; j < PER; ++j) w[r][j] = r < p.rows ? tab_at(p.fn, r, s * kSlice + 256 * j + tid) : 0.0f;
    tlm_pdl_wait();
    const int n = win_n(p.n_dev);
    for (int c = 0; c < n; ++c) {
        const float * x = p.X + (size_t) c * p.X_stride + s * kSlice + tid;
        float v[PER], ss = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j) { v[j] = x[256 * j]; ss = tlm_fma(v[j], v[j], ss); }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            if (r >= p.rows) continue;
            float a = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) a = tlm_fma(w[r][j], v[j], a);
            a = tlm_warp_sum(a);
            if (lane == 0) red[c][r][warp] = a;
        }
        ss = tlm_warp_sum(ss);
        if (lane == 0) red[c][kRows][warp] = ss;
    }
    __syncthreads();
    for (int i = tid; i < n * (kRows + 1); i += 256) {
        const int c = i / (kRows + 1), r = i % (kRows + 1);
        if (r >= p.rows && r < kRows) continue;
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) a += red[c][r][k];
        p.part[((size_t) c * S + s) * (kRows + 1) + r] = a;
    }
    tlm_pdl_trigger();
}
// Grid tokens; 256 threads. S: k_d4_hc_in's grid. Every warp works out the token's few numbers for itself, its lanes holding one each
__global__ void __launch_bounds__(256) k_d4_hc_mix(const HcArgs p, int S) {
    constexpr int PER = 16;                                // (widths to 4,096)
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int c = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tlm_lane(), per = p.E / 256;
    if (c >= win_n(p.n_dev)) return;
    const bool last = p.rows < kRows;
    float m = 0.0f;
    if (lane <= kRows) for (int s = 0; s < S; ++s) m += p.part[((size_t) c * S + s) * (kRows + 1) + lane];
    m *= k_rsqrt(tlm_shfl(m, kRows) / (float) (kHC * p.E) + p.eps);
    const float b = lane < p.rows ? p.base[lane] : 0.0f;
    const float pr = k_sigm(m * p.scale[0] + b) + p.heps;
    float pre[kHC], C[kHC][kHC];
#pragma unroll
    for (int k = 0; k < kHC; ++k) pre[k] = tlm_shfl(pr, k);
    if (!last) {
        if (tid >= kHC && tid < 2 * kHC) p.injf[(size_t) c * kHC + tid - kHC] = 2.0f * k_sigm(m * p.scale[1] + b);
        // lane 4 k + j holds comb[k][j]: a row's sum is two swaps among neighbours, a column's two swaps 4 and 8 lanes away
        float v = tlm_shfl(m * p.scale[2] + b, 2 * kHC + (lane & 15));
        float mx = k_fmax(v, tlm_shfl_xor(v, 1));
        mx = k_fmax(mx, tlm_shfl_xor(mx, 2));
        v = k_exp(v - mx);
        float t = v + tlm_shfl_xor(v, 1);
        t += tlm_shfl_xor(t, 2);
        v = v / t + p.heps;
        for (int it = 0; it < 2 * p.iters - 1; ++it) {
            const int a = it & 1 ? 1 : 4;
            t = v + tlm_shfl_xor(v, a);
            t += tlm_shfl_xor(t, 2 * a);
            v /= t + p.heps;
        }
#pragma unroll
        for (int k = 0; k < kHC; ++k)
#pragma unroll
            for (int j = 0; j < kHC; ++j) C[k][j] = tlm_shfl(v, 4 * k + j);
    }
    float * X = p.X + (size_t) c * p.X_stride + tid;
    float o[PER], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        o[i] = 0.0f;
        if (i >= per) continue;
        float x[kHC];
#pragma unroll
        for (int k = 0; k < kHC; ++k) { x[k] = X[(size_t) k * p.E + 256 * i]; o[i] = tlm_fma(pre[k], x[k], o[i]); }
        ss = tlm_fma(o[i], o[i], ss);
        if (last) continue;
#pragma unroll
        for (int j = 0; j < kHC; ++j) X[(size_t) j * p.E + 256 * i] = C[0][j] * x[0] + C[1][j] * x[1] + C[2][j] * x[2] + C[3][j] * x[3];
    }
    const float f = k_rsqrt(block_sum(ss, scratch) / (float) p.E + p.eps);
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        if (i >= per) continue;
        const int at = 256 * i + tid;
        const float v = o[i] * f * p.norm[at];
        p.h[(size_t) c * p.E + at] = v;
        a8_put(p.hq + (size_t) c * (p.E / 32) + at / 32, v);
    }
    tlm_pdl_trigger();
}

struct PrepArgs {
    const float * qa; const float * qa_norm; A8g * qaq; int ql;            // [c][ql] normed, to 8-bit blocks
    const float * kv; const float * kv_norm; float * win; int ring;        // [c][512] normed and rotated, to the token's row of the ring
    const float * raw[4]; float * keep[4]; int wid[4]; int rr;             // the compressors' inputs, to their rings
    Rope rope; float eps; const int * pos; const int * n_dev;
};
// Grid (3, tokens); 256 threads
__global__ void __launch_bounds__(256) k_d4_prep(const PrepArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int c = (int) blockIdx.y, b = (int) blockIdx.x, tid = (int) threadIdx.x;
    if (c >= win_n(p.n_dev)) return;
    if (b == 2) {
        for (int k = 0; k < 4; ++k) {
            if (!p.raw[k]) continue;
            float * o = p.keep[k] + (size_t) (p.pos[c] % p.rr) * p.wid[k];
            for (int i = tid; i < p.wid[k]; i += 256) o[i] = p.raw[k][(size_t) c * p.wid[k] + i];
        }
        tlm_pdl_trigger();
        return;
    }
    const int D = b ? kHD : p.ql;
    const float * x = b ? p.kv + (size_t) c * kHD : p.qa + (size_t) c * p.ql, * w = b ? p.kv_norm : p.qa_norm;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) ss = tlm_fma(x[i], x[i], ss);
    const float f = k_rsqrt(block_sum(ss, scratch) / (float) D + p.eps);
    if (!b) for (int i = tid; i < D; i += 256) a8_put(p.qaq + ((size_t) c * D + i) / 32, x[i] * f * w[i]);
    else {
        float * o = p.win + (size_t) (p.pos[c] % p.ring) * kHD;
        for (int i = tid; i < D; i += 256) {
            float v = x[i] * f * w[i];
            if (i >= kHD - kRot) v = turn(p.rope, i - (kHD - kRot), (float) p.pos[c], v, x[i ^ 1] * f * w[i ^ 1]);
            o[i] = v;
        }
    }
    tlm_pdl_trigger();
}

struct HeadArgs {
    const float * q; float * qo; int H;                                    // [c][H][512] normed a head (no weight) and rotated
    const float * iq; float * iqo; int IH;                                 // [c][IH][128] rotated (null: no indexer)
    Rope rope; float eps; const int * pos; const int * n_dev;
};
// Grid (H + IH / 16, tokens); 256 threads
__global__ void __launch_bounds__(256) k_d4_heads(const HeadArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int c = (int) blockIdx.y, h = (int) blockIdx.x, tid = (int) threadIdx.x;
    if (c >= win_n(p.n_dev)) return;
    const float pos = (float) p.pos[c];
    if (h >= p.H) {
        const size_t at = (size_t) c * p.IH * kID + (size_t) (h - p.H) * 16 * kID;
        const float * x = p.iq + at;
        for (int i = tid; i < 16 * kID; i += 256) {
            const int t = i % kID - (kID - kRot);
            p.iqo[at + i] = t < 0 ? x[i] : turn(p.rope, t, pos, x[i], x[i ^ 1]);
        }
    } else {
        const float * x = p.q + ((size_t) c * p.H + h) * kHD;
        const float a = x[tid], b = x[tid + 256];
        const float f = k_rsqrt(block_sum(tlm_fma(a, a, b * b), scratch) / (float) kHD + p.eps);
        float * o = p.qo + ((size_t) c * p.H + h) * kHD + tid;
        o[0] = a * f;
        const int t = tid + 256 - (kHD - kRot);
        o[256] = t < 0 ? b * f : turn(p.rope, t, pos, b * f, x[(tid + 256) ^ 1] * f);
    }
    tlm_pdl_trigger();
}

struct EntryArgs {                                          // the compressor's, and the indexer's own
    int D[2]; const float * kv[2], * gate[2]; Tab ape[2]; const float * norm[2]; uint8_t * out[2];
    int ratio, rr, f32;                                     // rr: the rings' rows; f32: entries as floats (else f16)
    Rope rope; float eps; const int * pos; const int * n_dev;
};
// The entries the window's tokens finish: entry e with token (e + 1) ratio - 1. Channel by channel a softmax over its slots: ratio 4, the window
// before's 4 tokens (the rows' first D numbers) and its own (the last D); ratio 128, its own. Grid (16 / ratio + 2, 1 or 2); 256 threads
__global__ void __launch_bounds__(256) k_d4_entries(const EntryArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int n = win_n(p.n_dev), k = (int) blockIdx.y, R = p.ratio, e = p.pos[0] / R + (int) blockIdx.x, D = p.D[k], tid = (int) threadIdx.x;
    if ((e + 1) * R > p.pos[0] + n) return;
    const int two = R == 4 ? 2 : 1;
    float y[2] = {0.0f, 0.0f}, ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int d = tid + 256 * q;
        if (d >= D) continue;
        float m = -INFINITY, l = 0.0f, a = 0.0f;
        for (int s = 0; s < two * R; ++s) {
            const int half = two == 2 ? s / R : 1, j = s % R, t = (e - 1 + half) * R + j, at = two == 2 ? half * D + d : d;
            if (t < 0) continue;
            const size_t row = (size_t) (t % p.rr) * two * D + at;
            const float g = p.gate[k][row] + tab_at(p.ape[k], j, at);
            if (g > m) { const float z = k_exp(m - g); l *= z; a *= z; m = g; }
            const float w = k_exp(g - m);
            l += w; a = tlm_fma(w, p.kv[k][row], a);
        }
        y[q] = a / l;
        ss = tlm_fma(y[q], y[q], ss);
    }
    const float f = k_rsqrt(block_sum(ss, scratch) / (float) D + p.eps);
    uint8_t * row = p.out[k] + (size_t) e * D * (p.f32 ? 4 : 2);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int d = tid + 256 * q;
        if (d >= D) continue;                               // (whole warps)
        const float v = y[q] * f * p.norm[k][d], o = tlm_shfl_xor(v, 1);
        kv_put32(p.f32 ? KV_F32 : KV_F16, row, d & ~31, d >= D - kRot ? turn(p.rope, d - (D - kRot), (float) (e * R), v, o) : v);
    }
    tlm_pdl_trigger();
}

struct ScoreArgs {
    const uint8_t * ie; int f32;                            // [entry][128]
    const float * iq, * iw; int IH;                         // [c][IH][128], [c][IH]
    float * score; int stride;                              // [c][entry]
    int R, top;
    const int * pos; const int * n_dev;
};
// Past `top` finished entries: each one's score, the sum over the indexer's heads of iw_h x relu(entry . iq_h) (its constant factors left out: only the
// order counts). A lane has two heads and all 128 numbers, so a head's product is one lane's sum. Grid (any, tokens); 256 threads
__global__ void __launch_bounds__(256) k_d4_score(const ScoreArgs p) {
    TLM_SHARED float qs[kID][kIHeads];
    TLM_SHARED float ks[8][kID];
    tlm_pdl_wait();
    const int c = (int) blockIdx.y, tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / TLM_WS;
    if (c >= win_n(p.n_dev)) return;
    const int nb = (p.pos[c] + 1) / p.R;
    if (nb <= p.top) return;
    const float * q = p.iq + (size_t) c * p.IH * kID, * iw = p.iw + (size_t) c * p.IH;
    for (int i = tid; i < kIHeads * kID; i += 256) qs[i % kID][i / kID] = i / kID < p.IH ? q[i] : 0.0f;
    __syncthreads();
    const float w0 = 2 * lane < p.IH ? iw[2 * lane] : 0.0f, w1 = 2 * lane + 1 < p.IH ? iw[2 * lane + 1] : 0.0f;
    for (int e = (int) blockIdx.x * 8 + warp; e < nb; e += (int) gridDim.x * 8) {
        const uint8_t * row = p.ie + (size_t) e * kID * (p.f32 ? 4 : 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int i = 4 * lane + j; ks[warp][i] = p.f32 ? ((const float *) row)[i] : h2f_d(((const uint16_t *) row)[i]); }
        tlm_warp_barrier();
        float a = 0.0f, b = 0.0f;
#pragma unroll 8
        for (int j = 0; j < kID; ++j) { const float k = ks[warp][j]; a = tlm_fma(k, qs[j][2 * lane], a); b = tlm_fma(k, qs[j][2 * lane + 1], b); }
        const float s = tlm_warp_sum(k_fmax(a, 0.0f) * w0 + k_fmax(b, 0.0f) * w1);
        if (lane == 0) p.score[(size_t) c * p.stride + e] = s;
        tlm_warp_barrier();
    }
    tlm_pdl_trigger();
}

struct AttArgs {
    const float * q; int H;                                 // [c][H][512]
    const float * win; int W, ring;
    const uint8_t * ent; int f32, ratio;                    // ratio 0: no entries
    const int * sel; int top;                               // k_qsa_select's lists, for a token with more than `top` entries (null: all of them)
    float * part_o, * part_m, * part_l; int split;          // [c][H][split][512], [c][H][split] x 2
    const float * sinks;
    A8g * oq; int oq_stride;
    Rope rope; const int * pos; const int * n_dev;
};
static __device__ __forceinline__ int num_at(int lane, int j) { return 64 * (j >> 1) + 2 * lane + (j & 1); }     // (f16 two to a load)
// Grid (H / 4, split, tokens); 256 threads. A warp has every 8th row, its own running softmax and sums in registers (as mla.cuh's k_mla_attn)
__global__ void __launch_bounds__(256) k_d4_attn(const AttArgs p) {
    constexpr int J = kHD / 32;
    TLM_SHARED float qs[kG][kHD], os[kG][kHD];
    TLM_SHARED float mw[8][kG], lw[8][kG];
    tlm_pdl_wait();
    const int c = (int) blockIdx.z, split = (int) blockIdx.y, h0 = (int) blockIdx.x * kG, S = p.split;
    if (c >= win_n(p.n_dev)) return;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / TLM_WS, pos = p.pos[c];
    const int L = pos + 1 < p.W ? pos + 1 : p.W, nb = p.ratio ? (pos + 1) / p.ratio : 0;
    const int * sel = p.sel && nb > p.top ? p.sel + (size_t) c * p.top : nullptr;
    const int all = L + (sel ? p.top : nb), least = (all + S - 1) / S, chunk = least < 64 ? 64 : least;
    const int a0 = split * chunk, a1 = all < a0 + chunk ? all : a0 + chunk;
    const float * q = p.q + ((size_t) c * p.H + h0) * kHD;
    for (int i = tid; i < kG * kHD; i += 256) qs[i / kHD][i % kHD] = q[i];
    __syncthreads();
    const float scale = k_rsqrt((float) kHD);
    float acc[kG][J], m[kG], l[kG];
#pragma unroll
    for (int h = 0; h < kG; ++h) {
        m[h] = -1e30f; l[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < J; ++j) acc[h][j] = 0.0f;
    }
    for (int r = a0 + warp; r < a1; r += 8) {
        float k[J];
        if (r < L || p.f32) {
            const float * row = r < L ? p.win + (size_t) ((pos - L + 1 + r) % p.ring) * kHD : (const float *) p.ent + (size_t) (sel ? sel[r - L] : r - L) * kHD;
#pragma unroll
            for (int j = 0; j < J; ++j) k[j] = row[num_at(lane, j)];
        } else {
            const uint16_t * row = (const uint16_t *) p.ent + (size_t) (sel ? sel[r - L] : r - L) * kHD;
#pragma unroll
            for (int j = 0; j < J; j += 2) {
                const uint32_t u = *(const uint32_t *) (row + num_at(lane, j));
                k[j] = h2f_d((uint16_t) u); k[j + 1] = h2f_d((uint16_t) (u >> 16));
            }
        }
#pragma unroll
        for (int h = 0; h < kG; ++h) {
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < J; ++j) d = tlm_fma(k[j], qs[h][num_at(lane, j)], d);
            d = tlm_warp_sum(d) * scale;
            if (d > m[h]) {                                 // (the same for the whole warp)
                const float a = k_exp(m[h] - d);
                m[h] = d; l[h] *= a;
#pragma unroll
                for (int j = 0; j < J; ++j) acc[h][j] *= a;
            }
            const float e = k_exp(d - m[h]);
            l[h] += e;
#pragma unroll
            for (int j = 0; j < J; ++j) acc[h][j] = tlm_fma(e, k[j], acc[h][j]);
        }
    }
#pragma unroll
    for (int h = 0; h < kG; ++h) if (lane == 0) { mw[warp][h] = m[h]; lw[warp][h] = l[h]; }
    __syncthreads();
    float M[kG], f[kG], sum[kG];
#pragma unroll
    for (int h = 0; h < kG; ++h) {
        M[h] = -1e30f; sum[h] = 0.0f;
        for (int w = 0; w < 8; ++w) M[h] = k_fmax(M[h], mw[w][h]);
        for (int w = 0; w < 8; ++w) sum[h] += lw[w][h] * k_exp(mw[w][h] - M[h]);
        f[h] = k_exp(m[h] - M[h]);
    }
    for (int w = 0; w < 8; ++w) {
        if (w == warp)
#pragma unroll
            for (int h = 0; h < kG; ++h)
#pragma unroll
                for (int j = 0; j < J; ++j) { float & o = os[h][num_at(lane, j)]; o = (w ? o : 0.0f) + acc[h][j] * f[h]; }
        __syncthreads();
    }
    for (int i = tid; i < kG * kHD; i += 256) p.part_o[(((size_t) c * p.H + h0 + i / kHD) * S + split) * kHD + i % kHD] = os[i / kHD][i % kHD];
#pragma unroll
    for (int h = 0; h < kG; ++h) if (tid == h) { const size_t at = ((size_t) c * p.H + h0 + h) * S + split; p.part_m[at] = M[h]; p.part_l[at] = sum[h]; }
    tlm_pdl_trigger();
}
// Grid (H, tokens); 256 threads. The parts joined; the sink is one more score that carries no value
__global__ void __launch_bounds__(256) k_d4_comb(const AttArgs p) {
    tlm_pdl_wait();
    const int h = (int) blockIdx.x, c = (int) blockIdx.y, S = p.split;
    if (c >= win_n(p.n_dev)) return;
    const size_t at = ((size_t) c * p.H + h) * S;
    float M = p.sinks[h];
    for (int s = 0; s < S; ++s) if (p.part_l[at + s] > 0.0f) M = k_fmax(M, p.part_m[at + s]);
    for (int d = (int) threadIdx.x; d < kHD; d += 256) {
        float num = 0.0f, den = k_exp(p.sinks[h] - M);
        for (int s = 0; s < S; ++s) {
            const float l = p.part_l[at + s];
            if (l <= 0.0f) continue;                        // (a part past the span)
            const float w = k_exp(p.part_m[at + s] - M);
            num = tlm_fma(w, p.part_o[(at + s) * kHD + d], num);
            den = tlm_fma(w, l, den);
        }
        float v = num / den;
        const float o = tlm_shfl_xor(v, 1);
        if (d >= kHD - kRot) v = turn(p.rope, d - (kHD - kRot), -(float) p.pos[c], v, o);
        a8_put(p.oq + (size_t) c * p.oq_stride + ((size_t) h * kHD + d) / 32, v);
    }
    tlm_pdl_trigger();
}

struct GroupArgs {
    const uint8_t * w; int64_t rb; int rows, og, per;       // row r reads its group's `per` inputs
    const A8g * x; int xs; float * out; const int * n_dev;  // out [c][rows]
};
// The heads in groups, each group through its own rows of one matrix. Grid any; 128 threads, a warp a row
template <int T>
__global__ void __launch_bounds__(128) k_d4_group(const GroupArgs p) {
    TLM_DYN_SMEM(uint32_t, smem);
    const Tabs t = tabs_setup<T>(smem);
    __syncthreads();
    tlm_pdl_wait();
    const int n = win_n(p.n_dev), lane = tlm_lane(), ol = p.rows / p.og;
    for (int r = (int) blockIdx.x * 4 + (int) threadIdx.x / TLM_WS; r < p.rows; r += (int) gridDim.x * 4) {
        float acc[kWinMax];
        int coff[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) { acc[c] = 0.0f; coff[c] = c < n ? c * p.xs + r / ol * (p.per / 32) : 0; }
        WLane<T, TLM_WS>::run(p.w + (int64_t) r * p.rb, 0, p.per / 32, lane, n, p.x, coff, t, acc);
        wreduce<TLM_WS>(acc, n);
        const float v = lane_pick(acc, lane);
        if (lane < n) p.out[(size_t) lane * p.rows + r] = v;
    }
    tlm_pdl_trigger();
}

} // namespace d4
} // namespace tlm
