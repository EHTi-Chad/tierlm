// Inkling 2 (inkling2, inkling2_loop): the kernels its step needs beside the library's (ink_recipe.inc). Its parts in order: rebuild/referee/ink_ref.inc.
//
//   k_ink_turn   the end of one part and the start of the next in one launch a token: the part's output through its short convolution, added to the
//                stream, then attention over the depth (every earlier block's output and the stream, each RMS-normed, mixed by a learned query), then
//                the next part's norm. Up to 4 queries at once (a full-attention layer's q, k and v; a later pass's four messages)
//   k_ink_down, k_ink_gate   a later pass's gates: cur - tanh(forget) cur + tanh(gain) msg, both from 64 numbers of [rms(cur); rms(msg)]
//   k_ink_norm   the norm after them (and the embedding's)
//   k_ink_prep   queries scaled and clipped, and each head's score for every distance (its relative state . the distance's row), worked out once a token;
//                keys and values through their short convolutions (a full-attention layer adds taps of the token's own), clipped / normed, into the context memory
//   k_ink_attn   k_attn with the distances' scores, the length's factor and the sliding window's ring
//   k_ink_comb   its parts put together, with the head's sink and output gate
//   k_ink_gate_up   the experts' gate and up with the soft-capped activation
//
// The convolutions' inputs are kept by position, in rings of kInkRing rows: a guess thrown away is simply written over, so a check has nothing to undo.
#pragma once
#include "../../kernels/kcommon.cuh"
#include "../../kernels/experts.cuh"

namespace tlm {

constexpr int kInkVec = 8, kInkQ = 4, kInkPer = 4;         // vectors a mix takes, queries a launch, numbers a thread
constexpr int kInkRing = 20;                               // a window (16) and the taps before it (3 or 4)

// Sums over the block of n values a thread; every thread reads them from out[] afterwards. Threads a multiple of 32, at least 64
template <int M>
static __device__ __forceinline__ void block_sums(const float * v, int n, float (*part)[M], float * out) {
    const int w = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS, lane = tlm_lane();
    for (int i = 0; i < n; ++i) { const float s = tlm_warp_sum(v[i]); if (lane == 0) part[w][i] = s; }
    __syncthreads();
    if ((int) threadIdx.x < n) { float s = 0.0f; for (int k = 0; k < nw; ++k) s += part[k][threadIdx.x]; out[threadIdx.x] = s; }
    __syncthreads();
}

struct InkTurnArgs {
    const float * y;                            // the part's raw output [c][E], or null: only the mix, of x as it is
    const float * conv; float * ring; int ring_stride, K;   // its convolution [E][K], oldest tap first; its last inputs [kInkRing][ring_stride]
    const float * x; float * out;               // the stream it is added to (null: a block of layers starts its own), and where the sum goes (null: nowhere)
    int nb, nq;                                 // earlier blocks; queries (0: no mix)
    const float * b[kInkVec];
    const float * q[kInkQ], * w[kInkQ];         // [E] each; w null: the mix itself into h, and 1 / its RMS into inv
    float * h[kInkQ]; A8g * hq[kInkQ]; float * inv[kInkQ];
    int E; float eps;
    const int * pos, * n_dev;
};
// Grid W; 1024 or 768 threads (E a multiple, at most kInkPer times)
__global__ void __launch_bounds__(1024) k_ink_turn(const InkTurnArgs p) {
    constexpr int M = kInkVec * (kInkQ + 1);
    TLM_SHARED float part[32][M], sum[M], f[kInkQ][kInkVec];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.x, tid = (int) threadIdx.x, nt = (int) blockDim.x, per = p.E / nt;
    if (c >= win_n(p.n_dev)) return;
    const size_t row = (size_t) c * p.E;
    float cur[kInkPer];
    const float cs = p.y ? k_rsqrt((float) (p.K + 1)) : 1.0f;
    const int pos = p.pos[c];
#pragma unroll
    for (int i = 0; i < kInkPer; ++i) {
        cur[i] = 0.0f;
        if (i >= per) continue;
        const int j = nt * i + tid;
        if (!p.y) { cur[i] = p.x[row + j]; continue; }
        const float y = p.y[row + j];
        float s = y;
        for (int l = 0; l < p.K && l <= pos; ++l) {
            const float v = l <= c ? p.y[row - (size_t) l * p.E + j] : p.ring[(size_t) ((pos - l) % kInkRing) * p.ring_stride + j];
            s = tlm_fma(v, p.conv[(size_t) j * p.K + p.K - 1 - l], s);
        }
        p.ring[(size_t) (pos % kInkRing) * p.ring_stride + j] = y;
        cur[i] = s * cs + (p.x ? p.x[row + j] : 0.0f);
        if (p.out) p.out[row + j] = cur[i];
    }
    if (p.nq < 1) return;
    const int nv = p.nb + 1;
    float v[M];
#pragma unroll
    for (int i = 0; i < M; ++i) v[i] = 0.0f;
    for (int b = 0; b < nv; ++b)
#pragma unroll
        for (int i = 0; i < kInkPer; ++i) {
            if (i >= per) continue;
            const int j = nt * i + tid;
            const float x = b < p.nb ? p.b[b][row + j] : cur[i];
            v[b] = tlm_fma(x, x, v[b]);
            for (int q = 0; q < p.nq; ++q) v[nv * (q + 1) + b] = tlm_fma(x, p.q[q][j], v[nv * (q + 1) + b]);
        }
    block_sums<M>(v, nv * (p.nq + 1), part, sum);
    if (tid < p.nq) {                                       // each query's shares of the vectors, times their norms' factors
        const int q = tid;
        const float rs = k_rsqrt((float) p.E);
        float mx = -INFINITY, t = 0.0f, s[kInkVec];
        for (int b = 0; b < nv; ++b) { f[q][b] = k_rsqrt(sum[b] / (float) p.E + p.eps); s[b] = sum[nv * (q + 1) + b] * f[q][b] * rs; mx = k_fmax(mx, s[b]); }
        for (int b = 0; b < nv; ++b) { s[b] = k_exp(s[b] - mx); t += s[b]; }
        for (int b = 0; b < nv; ++b) f[q][b] *= s[b] / t;
    }
    __syncthreads();
    float o[kInkQ][kInkPer], ss[kInkQ];
#pragma unroll
    for (int q = 0; q < kInkQ; ++q) {
        ss[q] = 0.0f;
#pragma unroll
        for (int i = 0; i < kInkPer; ++i) o[q][i] = 0.0f;
    }
    for (int b = 0; b < nv; ++b)
#pragma unroll
        for (int i = 0; i < kInkPer; ++i) {
            if (i >= per) continue;
            const float x = b < p.nb ? p.b[b][row + nt * i + tid] : cur[i];
#pragma unroll
            for (int q = 0; q < kInkQ; ++q) if (q < p.nq) o[q][i] = tlm_fma(f[q][b], x, o[q][i]);
        }
#pragma unroll
    for (int q = 0; q < kInkQ; ++q)
#pragma unroll
        for (int i = 0; i < kInkPer; ++i) ss[q] = tlm_fma(o[q][i], o[q][i], ss[q]);
    block_sums<M>(ss, p.nq, part, sum);
#pragma unroll
    for (int q = 0; q < kInkQ; ++q) {
        if (q >= p.nq) continue;
        const float r = k_rsqrt(sum[q] / (float) p.E + p.eps);
        if (!p.w[q] && tid == 0) p.inv[q][c] = r;
#pragma unroll
        for (int i = 0; i < kInkPer; ++i) {
            if (i >= per) continue;
            const int j = nt * i + tid;
            const float y = p.w[q] ? o[q][i] * r * p.w[q][j] : o[q][i];
            p.h[q][row + j] = y;
            if (p.w[q]) a8_put(p.hq[q] + (row + j) / 32, y);
        }
    }
}

// h = rms(x) w, as floats and in 8 bits (hq null: floats only). Grid (sites, W); threads as k_ink_turn's
struct InkNormArgs { const float * x[3], * w[3]; float * h[3]; A8g * hq[3]; int E; float eps; const int * n_dev; };
__global__ void __launch_bounds__(1024) k_ink_norm(const InkNormArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int s = (int) blockIdx.x, c = (int) blockIdx.y, tid = (int) threadIdx.x, nt = (int) blockDim.x, per = p.E / nt;
    if (c >= win_n(p.n_dev)) return;
    const size_t row = (size_t) c * p.E;
    float x[kInkPer], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < kInkPer; ++i) { x[i] = i < per ? p.x[s][row + nt * i + tid] : 0.0f; ss = tlm_fma(x[i], x[i], ss); }
    const float r = k_rsqrt(block_sum(ss, scratch) / (float) p.E + p.eps);
#pragma unroll
    for (int i = 0; i < kInkPer; ++i) {
        if (i >= per) continue;
        const int j = nt * i + tid;
        const float y = x[i] * r * p.w[s][j];
        p.h[s][row + j] = y;
        if (p.hq[s]) a8_put(p.hq[s] + (row + j) / 32, y);
    }
}

constexpr int kInkRank = 64;
struct InkGateArgs {
    const uint8_t * down[3], * gain[3], * forget[3];        // [rank][2 E], [E][rank], [E][rank], floats of one type
    const float * cur[3], * msg[3], * ic[3], * im[3];       // [c][E], and 1 / their RMS [c]
    float * d;                                              // [c][3][rank]
    float * out[3];
    int E;
    const int * n_dev;
};
// 64 numbers of [rms(cur); rms(msg)] a site and token. Grid (sites, rank / 2); 256 threads: two rows a block
template <int T>
__global__ void __launch_bounds__(256) k_ink_down(const InkGateArgs p) {
    TLM_SHARED float part[32][2], sum[2];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int s = (int) blockIdx.x, r = (int) blockIdx.y * 2, tid = (int) threadIdx.x, n = win_n(p.n_dev);
    const int64_t rb = (int64_t) 2 * p.E * (T == T_F32 ? 4 : 2);
    const uint8_t * w0 = p.down[s] + r * rb, * w1 = w0 + rb;
    for (int c = 0; c < n; ++c) {
        float a[2] = {0.0f, 0.0f}, b[2] = {0.0f, 0.0f};
        const float * x = p.cur[s] + (size_t) c * p.E, * m = p.msg[s] + (size_t) c * p.E;
        for (int i = tid; i < p.E; i += 256) {
            const float xv = x[i], mv = m[i];
            a[0] = tlm_fma(wf<T>(w0, i), xv, a[0]); a[1] = tlm_fma(wf<T>(w1, i), xv, a[1]);
            b[0] = tlm_fma(wf<T>(w0, p.E + i), mv, b[0]); b[1] = tlm_fma(wf<T>(w1, p.E + i), mv, b[1]);
        }
        const float ic = p.ic[s][c], im = p.im[s][c];
        const float v[2] = {a[0] * ic + b[0] * im, a[1] * ic + b[1] * im};
        block_sums<2>(v, 2, part, sum);
        if (tid < 2) p.d[((size_t) c * 3 + s) * kInkRank + r + tid] = sum[tid];
    }
}
// Grid (sites, E / 256, W); 256 threads: a channel a thread
template <int T>
__global__ void __launch_bounds__(256) k_ink_gate(const InkGateArgs p) {
    TLM_SHARED float d[kInkRank];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int s = (int) blockIdx.x, c = (int) blockIdx.z, tid = (int) threadIdx.x, i = (int) blockIdx.y * 256 + tid;
    if (c >= win_n(p.n_dev)) return;
    if (tid < kInkRank) d[tid] = p.d[((size_t) c * 3 + s) * kInkRank + tid];
    __syncthreads();
    const int64_t rb = (int64_t) kInkRank * (T == T_F32 ? 4 : 2);
    const uint8_t * gw = p.gain[s] + i * rb, * fw = p.forget[s] + i * rb;
    float g = 0.0f, f = 0.0f;
    for (int k = 0; k < kInkRank; ++k) { g = tlm_fma(wf<T>(gw, k), d[k], g); f = tlm_fma(wf<T>(fw, k), d[k], f); }
    const size_t at = (size_t) c * p.E + i;
    const float x = p.cur[s][at];
    p.out[s][at] = x - k_tanh(f) * x + k_tanh(g) * p.msg[s][at];
}

struct InkPrepArgs {
    const float * q, * rel, * k, * v, * dk, * dv; int stride;      // raw products, all [c][stride]; dk, dv: the token's own taps [n_kv][K], or null
    const float * qclip, * relclip, * table;                       // [n_head][hd], [n_head][rd], [ext][rd]
    const float * kconv, * vconv;                                  // [n_kv hd][K], oldest tap first
    float * ring; int ring_stride, K;                              // the last inputs: k's channels, then v's
    uint8_t * k_cache, * v_cache; int64_t k_cell, v_cell; int kv_type, kv_ring;
    float * qbuf, * bias;                                          // [c][n_head][hd], [c][n_head][ext]
    int n_head, n_kv, hd, rd, ext;
    float qk_clip, rel_clip, eps;
    const int * pos, * n_dev;
};
// Grid (n_head + 2 n_kv, W); hd threads
__global__ void __launch_bounds__(256) k_ink_prep(const InkPrepArgs p) {
    TLM_SHARED float scratch[32], rs[32];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int b = (int) blockIdx.x, c = (int) blockIdx.y, t = (int) threadIdx.x, hd = p.hd;
    if (c >= win_n(p.n_dev)) return;
    const int pos = p.pos[c];
    const size_t row = (size_t) c * p.stride;
    if (b < p.n_head) {
        const float x = p.q[row + (size_t) b * hd + t] * p.qclip[b * hd + t];
        const float l = k_sqrt(block_sum(x * x, scratch)) + 1e-6f;
        p.qbuf[((size_t) c * p.n_head + b) * hd + t] = l > p.qk_clip ? x * (p.qk_clip / l) : x;
        __syncthreads();
        const float r = t < p.rd ? p.rel[row + (size_t) b * p.rd + t] * p.relclip[b * p.rd + t] : 0.0f;
        const float m = k_sqrt(block_sum(r * r, scratch)) + 1e-6f;
        if (t < p.rd) rs[t] = m > p.rel_clip ? r * (p.rel_clip / m) : r;
        __syncthreads();
        float * o = p.bias + ((size_t) c * p.n_head + b) * p.ext;
        for (int d = t; d < p.ext && d <= pos; d += hd) {
            const float * w = p.table + (size_t) d * p.rd;
            float s = 0.0f;
            for (int i = 0; i < p.rd; ++i) s = tlm_fma(rs[i], w[i], s);
            o[d] = s;
        }
        return;
    }
    const bool is_v = b >= p.n_head + p.n_kv;
    const int g = b - p.n_head - (is_v ? p.n_kv : 0), ch = g * hd + t;
    const float * src = is_v ? p.v : p.k, * w = (is_v ? p.vconv : p.kconv) + (size_t) ch * p.K, * dyn = is_v ? p.dv : p.dk;
    const int rc = (is_v ? p.n_kv * hd : 0) + ch;
    const float x = src[row + ch];
    float s = x;
    for (int l = 0; l < p.K && l <= pos; ++l) {
        const float y = l <= c ? src[row - (size_t) l * p.stride + ch] : p.ring[(size_t) ((pos - l) % kInkRing) * p.ring_stride + rc];
        s = tlm_fma(y, w[p.K - 1 - l] + (dyn ? dyn[row + (size_t) g * p.K + l] : 0.0f), s);
    }
    p.ring[(size_t) (pos % kInkRing) * p.ring_stride + rc] = x;
    s *= k_rsqrt((float) ((dyn ? 2 : 1) * p.K + 1));
    const float ss = block_sum(s * s, scratch);
    const int64_t hb = kv_row_bytes(p.kv_type, hd);
    const int64_t cell = p.kv_ring > 0 ? pos % p.kv_ring : pos;
    if (is_v) kv_put32(p.kv_type, p.v_cache + cell * p.v_cell + g * hb, t & ~31, s * k_rsqrt(ss / (float) hd + p.eps));
    else {
        const float l = k_sqrt(ss) + 1e-6f;
        kv_put32(p.kv_type, p.k_cache + cell * p.k_cell + g * hb, t & ~31, l > p.qk_clip ? s * (p.qk_clip / l) : s);
    }
}

constexpr int kInkGMax = 8;                                 // query heads a key/value head
struct InkAttArgs {
    const float * q, * bias; int ext;                       // k_ink_prep's
    const uint8_t * k_cache, * v_cache; int64_t k_cell, v_cell;
    float * part_o, * part_m, * part_l;
    int n_head, n_kv, split, min_chunk, window, kv_ring;    // window 0: every token before
    float scale, floor_, alpha;                             // alpha > 0: scores times 1 + alpha log((pos + 1) / floor_), past the floor
    const int * pos, * n_dev;
};
// Grid (n_kv, split, W); 256 threads
template <int HD, int KV>
__global__ void __launch_bounds__(256) k_ink_attn(const InkAttArgs p) {
    constexpr int NW = 8, TILE = 32, PER = HD / 32;
    TLM_SHARED float qs[kInkGMax * HD], sc[TILE][kInkGMax], mrun[kInkGMax], lrun[kInkGMax], alpha[kInkGMax];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int g = (int) blockIdx.x, split = (int) blockIdx.y, c = (int) blockIdx.z, tid = (int) threadIdx.x, S = p.split;
    if (c >= win_n(p.n_dev)) return;
    const int G = p.n_head / p.n_kv, pos = p.pos[c];
    const int lo = p.window > 0 && pos >= p.window ? pos - p.window + 1 : 0, L = pos - lo + 1;
    int chunk = (L + S - 1) / S;
    if (p.min_chunk > chunk) chunk = p.min_chunk;
    const int c0 = split * chunk, c1 = L < c0 + chunk ? L : c0 + chunk;
    const int64_t hb = kv_row_bytes(KV, HD);
    const size_t h0 = (size_t) c * p.n_head + g * G;
    if (c0 < c1) for (int i = tid; i < G * HD; i += 256) qs[i] = p.q[h0 * HD + i];
    if (tid < G) { mrun[tid] = -INFINITY; lrun[tid] = 0.0f; }
    float acc[kInkGMax];
#pragma unroll
    for (int h = 0; h < kInkGMax; ++h) acc[h] = 0.0f;
    __syncthreads();
    float tau = 1.0f;
    if (p.alpha > 0.0f && (float) (pos + 1) > p.floor_) tau += p.alpha * k_log((float) (pos + 1) / p.floor_);
    const int lane = tlm_lane(), wk = tid / TLM_WS;
    auto cell = [&](int i) -> int64_t { const int j = lo + i; return p.kv_ring > 0 ? j % p.kv_ring : j; };
    for (int t0 = c0; t0 < c1; t0 += TILE) {
        const int nt = TILE < c1 - t0 ? TILE : c1 - t0;
        for (int tt = wk; tt < nt; tt += NW) {
            const uint8_t * kr = p.k_cache + cell(t0 + tt) * p.k_cell + g * hb;
            float kv[PER];
#pragma unroll
            for (int j = 0; j < PER; ++j) kv[j] = kv_get(KV, kr, lane * PER + j);
            const int dist = pos - (lo + t0 + tt);
            for (int h = 0; h < G; ++h) {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < PER; ++j) d = tlm_fma(kv[j], qs[h * HD + lane * PER + j], d);
                d = tlm_warp_sum(d);
                if (lane == 0) sc[tt][h] = tau * (d * p.scale + (dist < p.ext ? p.bias[(h0 + h) * p.ext + dist] : 0.0f));
            }
        }
        __syncthreads();
        if (tid < G) {                                      // running max and sum, each score's weight
            float mx = mrun[tid];
            for (int tt = 0; tt < nt; ++tt) mx = k_fmax(mx, sc[tt][tid]);
            const float a = k_exp(mrun[tid] - mx);
            float l = lrun[tid] * a;
            for (int tt = 0; tt < nt; ++tt) { const float e = k_exp(sc[tt][tid] - mx); sc[tt][tid] = e; l += e; }
            mrun[tid] = mx; lrun[tid] = l; alpha[tid] = a;
        }
        __syncthreads();
        if (tid < HD) {
#pragma unroll
            for (int h = 0; h < kInkGMax; ++h) if (h < G) acc[h] *= alpha[h];
            for (int tt = 0; tt < nt; ++tt) {
                const float v = kv_get(KV, p.v_cache + cell(t0 + tt) * p.v_cell + g * hb, tid);
#pragma unroll
                for (int h = 0; h < kInkGMax; ++h) if (h < G) acc[h] = tlm_fma(sc[tt][h], v, acc[h]);
            }
        }
        __syncthreads();
    }
    if (tid < HD) {
#pragma unroll
        for (int h = 0; h < kInkGMax; ++h) if (h < G) p.part_o[((h0 + h) * S + split) * HD + tid] = acc[h];
    }
    if (tid < G) { p.part_m[(h0 + tid) * S + split] = mrun[tid]; p.part_l[(h0 + tid) * S + split] = lrun[tid]; }
}

struct InkCombArgs {
    const float * part_o, * part_m, * part_l, * sink, * gate; int stride;       // sink [c][stride]: a score a head; gate [c][stride]: [n_head][hd]
    A8g * oq; int oq_stride, n_head, hd, split;
    const int * n_dev;
};
// Grid (n_head, W); hd threads
__global__ void __launch_bounds__(256) k_ink_comb(const InkCombArgs p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int h = (int) blockIdx.x, c = (int) blockIdx.y, d = (int) threadIdx.x;
    if (c >= win_n(p.n_dev)) return;
    const size_t po = ((size_t) c * p.n_head + h) * p.split;
    const float sk = p.sink[(size_t) c * p.stride + h];
    float M = sk;
    for (int s = 0; s < p.split; ++s) M = k_fmax(M, p.part_m[po + s]);
    float num = 0.0f, den = k_exp(sk - M);
    for (int s = 0; s < p.split; ++s) {
        const float m = p.part_m[po + s];
        if (m == -INFINITY) continue;
        const float w = k_exp(m - M);
        num = tlm_fma(w, p.part_o[(po + s) * p.hd + d], num);
        den = tlm_fma(w, p.part_l[po + s], den);
    }
    a8_put(p.oq + (size_t) c * p.oq_stride + ((size_t) h * p.hd + d) / 32, num / den * k_sigm(p.gate[(size_t) c * p.stride + (size_t) h * p.hd + d]));
}

// k_exp_gate_up with Inkling's activation: clamp and clamp_s are its two soft limits. No shared expert
template <int T>
__global__ void __launch_bounds__(256) k_ink_gate_up(const ExpGuArgs p) {
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED float as[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    if (m == 0 || e < 0) return;
    exp_gu_body<T, true>(p, e, m, tl, jl, t, as);
    tlm_pdl_trigger();
}

// logits = cap tanh(logits / cap). Grid (n / 256 + 1, W); 256 threads
__global__ void __launch_bounds__(256) k_ink_cap(float * lg, int stride, int n, float cap, const int * n_dev) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y, i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (c >= win_n(n_dev) || i >= n) return;
    float * p = lg + (size_t) c * stride + i;
    *p = cap * k_tanh(*p / cap);
}

} // namespace tlm
