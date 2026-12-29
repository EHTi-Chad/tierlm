// qwen4exp family: the decode step's own kernels (compartment 4, N1). Everything else the step runs is line m's kernel
// library (engine/kernels: wgemv_epi, hc, router, experts, gdn, attn). What stays here because the library has no such
// kernel yet: the step inputs (embedding rows, 8-bit n-gram rows), the n-gram embedding block (KERNEL_LIST K2) and its
// commit, and the copy of the core's StepArgs into the kernels' Step. On engine/kernels/kcommon.cuh (CUDA, HIP and the
// host emulator kemu.h from one source). Every kernel takes n token columns (1..16) from device memory.
#pragma once
#include "../../kernels/kcommon.cuh"

namespace tlm {
namespace q4x {

constexpr int WS = TLM_WS;
constexpr int WMAX = 16;                                   // widest window (columns)
constexpr int PLE_SL_MAX = 32;                             // n-gram convolution history rows

// The step's numbers in device memory (written before each replay). The library's kernels read &n (window width),
// pos (each token's cell) and &n_keep (the accepted count for the commits).
struct Step {
    int n;          // tokens in the window (1..16)
    int pos0;       // position of the first
    int undo;       // 1: an undoable check: leave the conversation state alone
    int n_keep;     // commits: tokens kept (in the step: undo ? 0 : n)
    int pos[WMAX];  // pos0 + c
    int r3[3][WMAX], b3[3][WMAX];   // rotary positions, 3 parts: each token's, and its QSA block's first cell's (Engine::set_rope)
    int hot;        // 1: a guess by the model itself, with the experts in VRAM only (Engine::hot_only)
};

static __device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
static __device__ __forceinline__ float sigm_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ int step_n(const Step * s) { const int n = s->n; return n < 1 ? 1 : n > WMAX ? WMAX : n; }

// Sum over a block of up to 1024 threads (scratch: 32 floats of shared memory). Every thread gets the sum.
static __device__ __forceinline__ float bsum(float v, float * scratch) {
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = (blockDim.x + WS - 1) / WS;
    v = tlm_warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[w] = v;
    __syncthreads();
    const float t = lane < nw ? scratch[lane] : 0.0f;
    return tlm_warp_sum(t);
}

#if !defined(TLM_HOST_EMU)
// Impl::tiles_check: the int8 tile product of a and b [16][32], twice (it adds up), into out [16][16]; the sum of a b by 8-bit dot products into out[256].
// Without tiles on the card out [16][16] stays as it was. One block of 32 threads.
__global__ void __launch_bounds__(32) k_tile_check(const int8_t * a, const int8_t * b, int32_t * out) {
    TLM_SHARED __align__(16) int8_t sa[512], sb[512];
    TLM_SHARED int part[32];
    for (int i = (int) threadIdx.x * 16; i < 512; i += 512) for (int k = 0; k < 16; ++k) { sa[i + k] = a[i + k]; sb[i + k] = b[i + k]; }
    __syncthreads();
    int s = 0;
    for (int k = 0; k < 4; ++k) s = tlm_dp4a(((const int *) sa)[threadIdx.x * 4 + k], ((const int *) sb)[threadIdx.x * 4 + k], s);
    part[threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.x == 0) { int t = 0; for (int i = 0; i < 32; ++i) t += part[i]; out[256] = t; }
#if defined(TLM_HAS_MMA_I8)
    tlm_mma_a fa; tlm_mma_b fb; tlm_mma_c fc;
    tlm_mma_zero(fc);
    tlm_mma_load_a(fa, sa, 32);
    tlm_mma_load_b(fb, sb, 32);
    tlm_mma(fc, fa, fb);
    tlm_mma(fc, fa, fb);
    tlm_mma_store(fc, out, 16);
#endif
}
#endif

// n columns of k floats into 8-bit blocks (column c at x + c xs; out + c os). One warp a block of 32; grid-stride.
#if !defined(TLM_HOST_EMU) && !defined(TLM_HIP)
// The n-gram rows a check was launched without: each block waits until the host says they are in (*ready, host memory), then copies its
// column's K floats from there. Bounded as the mixers' waits: past the bound *gave_up is set and the step fails with a message.
__global__ void __launch_bounds__(256) k_ple_late(const float * src, float * dst, int K, const int * ready, int * gave_up) {
    tlm_pdl_wait();
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        while (*(const volatile int *) ready == 0)
            if (clock64() - t0 > 20000000000LL) { *(volatile int *) gave_up = 1; break; }     // (about 8 seconds, as the RAM experts' wait: a busy drive held a read for over one)
        __threadfence_system();
    }
    __syncthreads();
    const float * s = src + (size_t) blockIdx.x * K;
    float * d = dst + (size_t) blockIdx.x * K;
    for (int i = threadIdx.x; i < K; i += 256) d[i] = s[i];
}
#endif

__global__ void __launch_bounds__(128) k_quant(const float * x, int xs, int k, A8g * out, int os, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = step_n(st), per = k / 32;
    const int lane = threadIdx.x % WS, warp = (blockIdx.x * blockDim.x + threadIdx.x) / WS, warps = gridDim.x * blockDim.x / WS;
    for (int i = warp; i < n * per; i += warps) {
        const int c = i / per, b = i % per;
        a8_put(out + (int64_t) c * os + b, x[(int64_t) c * xs + 32 * b + lane]);
    }
}

// Family mode: the core's StepArgs (and the accept step's KeepReport) into the kernels' Step (one thread)
__global__ void k_args(Step * st, const int32_t * n_tok, const int64_t * pos0, const int32_t * undo, const int32_t * n_keep, const int32_t * unused) {
    (void) unused;
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = *n_tok < 1 ? 1 : *n_tok > WMAX ? WMAX : *n_tok;
    st->n = n;
    st->pos0 = (int) *pos0;
    st->undo = undo ? *undo : 0;
    st->n_keep = n_keep ? *n_keep : (st->undo ? 0 : n);
    for (int c = 0; c < WMAX; ++c) st->pos[c] = st->pos0 + c;
    for (int j = 0; j < 3; ++j) for (int c = 0; c < WMAX; ++c) { st->r3[j][c] = st->pos0 + c; st->b3[j][c] = st->pos0 + c - 3; }
}

// ---- the residual stream's copies X [c][HC E]: start as HC copies of the token's embedding row ----
struct EmbedP {
    float * X;
    const float * rows;         // [c][E] floats (made on the host) ...
    const int32_t * tok;        // ... or token ids, the row read from the embedding tensor here
    const uint8_t * table; int type; int64_t row_bytes; int blk, bbytes;
    float scale;
    int E, HC;
    const Step * st;
    const float * pic;          // [c][E], pinned host memory: read for a token id below 0
};
__global__ void __launch_bounds__(256) k_embed(const EmbedP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = blockIdx.y;
    if (c >= step_n(p.st)) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.E) return;
    float v;
    if (p.rows) v = p.rows[(int64_t) c * p.E + i];
    else if (p.pic && p.tok[c] < 0) v = p.pic[(int64_t) c * p.E + i];   // (a picture's word: its row, from host memory)
    else {
        const uint8_t * row = p.table + (int64_t) p.tok[c] * p.row_bytes;
        v = deq(p.type, row + (int64_t) (i / p.blk) * p.bbytes, i % p.blk) * p.scale;
    }
    float * x = p.X + (int64_t) c * p.HC * p.E + i;
    for (int k = 0; k < p.HC; ++k) x[(int64_t) k * p.E] = v;
}

// k_embed for a whole piece of a prompt in one launch: a block a (256 numbers, token), n tokens however many 16s they make. The same
// arithmetic, number by number; Step isn't read (TIERLM_Q4X_PREFILL_EMBED1=0: k_embed, 16 tokens a launch).
__global__ void __launch_bounds__(256) k_pf_embed(const EmbedP p, int n) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = blockIdx.y;
    if (c >= n) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.E) return;
    float v;
    if (p.rows) v = p.rows[(int64_t) c * p.E + i];
    else {
        const uint8_t * row = p.table + (int64_t) p.tok[c] * p.row_bytes;
        v = deq(p.type, row + (int64_t) (i / p.blk) * p.bbytes, i % p.blk) * p.scale;
    }
    float * x = p.X + (int64_t) c * p.HC * p.E + i;
    for (int k = 0; k < p.HC; ++k) x[(int64_t) k * p.E] = v;
}

// ---- PLE: the n-gram rows' value, gated per copy by key . query, normed, through the dilated causal convolution ----
// One block a copy k, the window's tokens in order: first each token's gate and norm (block sums), then each channel
// with its history in registers: taps DIL apart over [kept inputs (SL rows) | the window's inputs].
struct PleP {
    float * X;
    const float * key;          // [c][HC E]
    const float * val;          // [c][E]
    const float * nk, * nq, * nc, * conv;
    float * state;              // [SL][C], oldest first
    float * g;                  // journal: the window's normed inputs [c][C]
    int E, HC, K, DIL;
    float eps;
    const Step * st;
    const ShCols * sh; int64_t sh_stride;       // several conversations in the window (SH): their columns, the numbers between their states
};
template <bool SH = false>
__global__ void __launch_bounds__(1024) k_ple(const PleP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_SHARED float scratch[32];
    TLM_SHARED float gts[WMAX], rgs[WMAX];
    const int k = blockIdx.x, n = step_n(p.st);
    const int64_t C = (int64_t) p.HC * p.E, off = (int64_t) k * p.E;
    const int SL = (p.K - 1) * p.DIL;
    for (int c = 0; c < n; ++c) {
        const float * key = p.key + c * C, * x = p.X + c * C;
        float sk = 0.0f, sq = 0.0f;
        for (int e = threadIdx.x; e < p.E; e += blockDim.x) { const float a = key[off + e], b = x[off + e]; sk += a * a; sq += b * b; }
        sk = bsum(sk, scratch);
        sq = bsum(sq, scratch);
        const float rk = k_rsqrt(sk / p.E + p.eps), rq = k_rsqrt(sq / p.E + p.eps);
        float dot = 0.0f;
        for (int e = threadIdx.x; e < p.E; e += blockDim.x) dot += key[off + e] * rk * p.nk[off + e] * x[off + e] * rq * p.nq[off + e];
        dot = bsum(dot, scratch) / sqrtf((float) p.E);
        const float gt = sigm_f(dot < 0.0f ? -sqrtf(fmaxf(fabsf(dot), 1e-6f)) : sqrtf(fmaxf(fabsf(dot), 1e-6f)));
        float sg = 0.0f;
        for (int e = threadIdx.x; e < p.E; e += blockDim.x) { const float gv = p.val[(int64_t) c * p.E + e] * gt; sg += gv * gv; }
        sg = bsum(sg, scratch);
        if (threadIdx.x == 0) { gts[c] = gt; rgs[c] = k_rsqrt(sg / p.E + p.eps); }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < p.E; e += blockDim.x) {
        const int64_t ch = off + e;
        float seq[PLE_SL_MAX + WMAX];
        for (int g0 = 0, g1 = n; g0 < n; g0 = g1) {     // (a conversation at a time; without SH there is one)
        float * state = p.state;
        if (SH) { g1 = p.sh->end[g0] > g0 ? p.sh->end[g0] : g0 + 1; state += p.sh->seq[g0] * p.sh_stride; }
        for (int r = 0; r < SL; ++r) seq[r] = state[(int64_t) r * C + ch];
        for (int c = g0; c < g1; ++c) {
            const float gv = p.val[(int64_t) c * p.E + e] * gts[c];
            const float gvn = gv * rgs[c] * p.nc[ch];
            seq[SL + c - g0] = gvn;
            p.g[c * C + ch] = gvn;
            float acc = 0.0f;
            for (int t = 0; t < p.K; ++t) acc += seq[c - g0 + t * p.DIL] * p.conv[ch * p.K + t];
            p.X[c * C + ch] += gv + silu_f(acc);
        }
        if (!p.st->undo) for (int r = 0; r < SL; ++r) state[(int64_t) r * C + ch] = seq[g1 - g0 + r];
        }
    }
}

// The same over a prompt's N columns (k_ple takes 16): the gates (their sums are linear in key, query and value, so one pass makes them all), the
// convolution, the history.
struct PfPleP {
    float * X; const float * key, * val;        // [c][HC E], [c][HC E], [c][E]
    const float * nk, * nq, * nc, * conv; float * state;
    float * g, * gt;                            // the normed inputs [c][HC E]; the gates [c][HC]
    int E, HC, K, DIL, N; float eps;
};
// Grid N; 1024 threads (HC E up to 16,384, E a multiple of 32, HC up to 4)
__global__ void __launch_bounds__(1024) k_pf_ple_gate(const PfPleP p) {
    TLM_SHARED float part[32][16];
    TLM_SHARED float gs[4], rg[4];
    tlm_pdl_wait();
    const int c = blockIdx.x, tid = threadIdx.x, T = blockDim.x, KH = p.HC * p.E, lane = tlm_lane();
    const float * key = p.key + (int64_t) c * KH, * x = p.X + (int64_t) c * KH, * val = p.val + (int64_t) c * p.E;
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = 0.0f;
    for (int i = tid; i < KH; i += T) {
        const int k = i / p.E;
        const float a = key[i], b = x[i], v = val[i % p.E], ab = a * p.nk[i] * b * p.nq[i];
#pragma unroll
        for (int m = 0; m < 4; ++m) if (m == k) { s[4 * m] += a * a; s[4 * m + 1] += b * b; s[4 * m + 2] += ab; s[4 * m + 3] += v * v; }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) { const float v = tlm_warp_sum(s[i]); if (lane == 0) part[tid / TLM_WS][i] = v; }
    __syncthreads();
    if (tid < TLM_WS) {
        float t[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) t[i] = tlm_warp_sum(lane < T / TLM_WS ? part[lane][i] : 0.0f);
        if (lane < p.HC) {
            float q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int m = 0; m < 4; ++m) if (m == lane) { q[0] = t[4 * m]; q[1] = t[4 * m + 1]; q[2] = t[4 * m + 2]; q[3] = t[4 * m + 3]; }
            const float dot = q[2] * k_rsqrt(q[0] / p.E + p.eps) * k_rsqrt(q[1] / p.E + p.eps) / sqrtf((float) p.E);
            const float r = sqrtf(fmaxf(fabsf(dot), 1e-6f)), gt = sigm_f(dot < 0.0f ? -r : r);
            gs[lane] = gt; rg[lane] = k_rsqrt(gt * gt * q[3] / p.E + p.eps);
            p.gt[(int64_t) c * p.HC + lane] = gt;
        }
    }
    __syncthreads();
    for (int i = tid; i < KH; i += T) p.g[(int64_t) c * KH + i] = val[i % p.E] * gs[i / p.E] * rg[i / p.E] * p.nc[i];
    tlm_pdl_trigger();
}
// Grid (ceil(HC E / 256), ceil(N / 32)); 256 threads
__global__ void __launch_bounds__(256) k_pf_ple_conv(const PfPleP p) {
    tlm_pdl_wait();
    const int KH = p.HC * p.E, ch = blockIdx.x * 256 + threadIdx.x, SL = (p.K - 1) * p.DIL, c1 = blockIdx.y * 32 + 32 < p.N ? blockIdx.y * 32 + 32 : p.N;
    if (ch < KH) {
        const int e = ch % p.E, k = ch / p.E;
        for (int c = blockIdx.y * 32; c < c1; ++c) {
            float acc = 0.0f;
            for (int t = 0; t < p.K; ++t) {
                const int src = c + t * p.DIL - SL;
                acc += (src < 0 ? p.state[(int64_t) (src + SL) * KH + ch] : p.g[(int64_t) src * KH + ch]) * p.conv[(int64_t) ch * p.K + t];
            }
            p.X[(int64_t) c * KH + ch] += p.val[(int64_t) c * p.E + e] * p.gt[(int64_t) c * p.HC + k] + silu_f(acc);
        }
    }
    tlm_pdl_trigger();
}
// Grid ceil(HC E / 256); 256 threads
__global__ void __launch_bounds__(256) k_pf_ple_state(const PfPleP p) {
    tlm_pdl_wait();
    const int KH = p.HC * p.E, ch = blockIdx.x * 256 + threadIdx.x, SL = (p.K - 1) * p.DIL;
    if (ch < KH)
        for (int r = 0; r < SL; ++r) p.state[(int64_t) r * KH + ch] = p.N + r < SL ? p.state[(int64_t) (p.N + r) * KH + ch] : p.g[(int64_t) (p.N + r - SL) * KH + ch];
    tlm_pdl_trigger();
}
// Rows of floats as 8-bit blocks. Grid ceil(N K / 32 / 8); 256 threads
__global__ void __launch_bounds__(256) k_pf_quant(const float * x, int K, int N, A8g * out) {
    tlm_pdl_wait();
    const int64_t b = (int64_t) blockIdx.x * 8 + threadIdx.x / TLM_WS;
    if (b < (int64_t) N * (K / 32)) a8_put(out + b, x[b * 32 + tlm_lane()]);
    tlm_pdl_trigger();
}

// After a check: the n-gram convolution's history advanced by the n_keep tokens kept (grid: channels / 256)
__global__ void __launch_bounds__(256) k_plecommit(float * state, const float * g, int C, int SL, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int nk = st->n_keep;
    const int r = blockIdx.x * 256 + threadIdx.x;
    if (nk <= 0 || r >= C) return;
    float seq[PLE_SL_MAX + WMAX];
    for (int k = 0; k < SL; ++k) seq[k] = state[(int64_t) k * C + r];
    for (int t = 0; t < nk; ++t) seq[SL + t] = g[(int64_t) t * C + r];
    for (int k = 0; k < SL; ++k) state[(int64_t) k * C + r] = seq[nk + k];
}

// A shared expert whose weights aren't the routed experts' type (the library's 9th expert slot reads one type):
// silu(gate) x up x sigmoid(its gate) as 8-bit blocks, for its down product's WE_INJECT. (The gate's sigmoid is folded
// in before the rounding: an 8-bit block is scale-free, so this equals scaling the product afterwards.)
__global__ void __launch_bounds__(128) k_swiglu_quant(const float * g, const float * u, int F, const float * sg, A8g * out, float clamp, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = step_n(st), per = F / 32;
    const int lane = threadIdx.x % WS, warp = (blockIdx.x * blockDim.x + threadIdx.x) / WS, warps = gridDim.x * blockDim.x / WS;
    for (int i = warp; i < n * per; i += warps) {
        const int c = i / per, b = i % per;
        const int64_t at = (int64_t) c * F + 32 * b + lane;
        a8_put(out + (int64_t) c * per + b, k_swiglu(g[at], u[at], clamp) * (sg ? sigm_f(sg[c]) : 1.0f));
    }
}
// (traced steps) a block output y [c][E] added to every copy: X[c][k] += y inj[c][k]
// (y2: the shared expert's output when it ran apart, added into y first so the trace point is the whole block's)
__global__ void __launch_bounds__(256) k_add_inject(float * X, float * y, const float * y2, const float * inj, int E, int HC, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (c >= step_n(st) || i >= E) return;
    const float v = y[(int64_t) c * E + i] + (y2 ? y2[(int64_t) c * E + i] : 0.0f);
    y[(int64_t) c * E + i] = v;
    for (int k = 0; k < HC; ++k) X[((int64_t) c * HC + k) * E + i] += v * inj[c * HC + k];
}

// After the accept step on the card: the commits advance the state by the anchor and the kept guesses
__global__ void k_keep_commit(Step * st, const int32_t * n_keep) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    st->n_keep = *n_keep + 1;
    st->undo = 0;
}

// The draft vocabulary: rows ids[first..first+n) of the head copied to the shortlist's rows first.. (a warp a row)
__global__ void __launch_bounds__(128) k_gather_rows(const uint8_t * src, int64_t rowb, const int32_t * ids, int first, int n, uint8_t * dst) {
    tlm_pdl_wait();
    const int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= n) return;
    const uint8_t * s = src + (int64_t) ids[first + r] * rowb;
    uint8_t * d = dst + (int64_t) (first + r) * rowb;
    for (int64_t i = lane; i < rowb; i += 32) d[i] = s[i];
}
// The best of the shortlist's logits (rows < *n_short), as the token's id (equal logits: the lower id), and its
// probability over the shortlist. One block of 1024 threads.
__global__ void __launch_bounds__(1024) k_pick_short(const float * l, const int32_t * ids, const int * n_short, int32_t * tok, float * prob) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_SHARED float bv[32];
    TLM_SHARED int bi[32];
    TLM_SHARED double sd[1024];
    const int n = *n_short;
    float best = -INFINITY; int at = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const int id = ids[i]; if (l[i] > best || (l[i] == best && id < at)) { best = l[i]; at = id; } }
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = blockDim.x / WS;
    for (int o = WS / 2; o > 0; o >>= 1) {
        const float ob = tlm_shfl_xor(best, o); const int oi = tlm_shfl_xor(at, o);
        if (ob > best || (ob == best && oi < at)) { best = ob; at = oi; }
    }
    if (lane == 0) { bv[w] = best; bi[w] = at; }
    __syncthreads();
    if (threadIdx.x == 0)
        for (int j = 1; j < nw; ++j) if (bv[j] > bv[0] || (bv[j] == bv[0] && bi[j] < bi[0])) { bv[0] = bv[j]; bi[0] = bi[j]; }
    __syncthreads();
    const float mx = bv[0];
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (l[i] > mx - 20.0f) s += (double) expf(l[i] - mx);
    sd[threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int j = 0; j < (int) blockDim.x; ++j) t += sd[j];
        *tok = bi[0];
        *prob = (float) (1.0 / t);
    }
}

// Between chained guesses: the next guess is one place further on
__global__ void k_step_next(Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    st->pos0 += 1;
    st->pos[0] += 1;
    for (int j = 0; j < 3; ++j) st->r3[j][0] += 1;
}

// ---- the MTP draft block's input: en = rms(embedding) enorm, hn_k = rms(copy k of the model's stream) hnorm, as 8-bit
// blocks (eh_proj then reads [en ; hn_k] per copy, as two products). Grid (1 + HC, columns), 256 threads. ----
struct MtpInP {
    const float * e;            // [c][E] the tokens' embeddings
    const float * h;            // [c][HC E] the stream copies (the model's, or the block's own for later guesses)
    const float * enorm, * hnorm;
    A8g * enq;                  // [c][E / 32]
    A8g * hnq;                  // [c][HC E / 32]
    int E, HC;
    float eps;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_mtp_in(const MtpInP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_SHARED float scratch[32];
    const int c = blockIdx.y, k = (int) blockIdx.x - 1;
    if (c >= step_n(p.st)) return;
    const float * x = k < 0 ? p.e + (int64_t) c * p.E : p.h + ((int64_t) c * p.HC + k) * p.E;
    const float * w = k < 0 ? p.enorm : p.hnorm + (int64_t) k * p.E;
    A8g * out = k < 0 ? p.enq + (int64_t) c * (p.E / 32) : p.hnq + ((int64_t) c * p.HC + k) * (p.E / 32);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < p.E; i += blockDim.x) ss += x[i] * x[i];
    ss = bsum(ss, scratch);
    const float r = k_rsqrt(ss / p.E + p.eps);
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS, nw = blockDim.x / WS;
    for (int b = wid; b < p.E / 32; b += nw) a8_put(out + b, x[b * 32 + lane] * r * w[b * 32 + lane]);
}
// X[c][k] += a[c] for every copy k (the embedding half of eh_proj, added to each copy's half)
__global__ void __launch_bounds__(256) k_add_copies(float * X, const float * a, int E, int HC, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (c >= step_n(st) || i >= E) return;
    for (int k = 0; k < HC; ++k) X[((int64_t) c * HC + k) * E + i] += a[(int64_t) c * E + i];
}
// The best token of the last column and its softmax probability (as the MTP block's pick on the card: tokens more than
// 20 below the best add nothing that matters). One block of 1024 threads; equal logits: the lower id.
__global__ void __launch_bounds__(1024) k_pick_last(const float * logits, int stride, int V, int32_t * tok, float * prob, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_SHARED float bv[32];
    TLM_SHARED int bi[32];
    TLM_SHARED double sd[1024];
    const float * l = logits + (int64_t) (step_n(st) - 1) * stride;
    float best = -INFINITY; int at = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) if (l[i] > best) { best = l[i]; at = i; }
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = blockDim.x / WS;
    for (int o = WS / 2; o > 0; o >>= 1) {
        const float ob = tlm_shfl_xor(best, o); const int oi = tlm_shfl_xor(at, o);
        if (ob > best || (ob == best && oi < at)) { best = ob; at = oi; }
    }
    if (lane == 0) { bv[w] = best; bi[w] = at; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < nw; ++j) if (bv[j] > bv[0] || (bv[j] == bv[0] && bi[j] < bi[0])) { bv[0] = bv[j]; bi[0] = bi[j]; }
    }
    __syncthreads();
    const float mx = bv[0];
    double s = 0.0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) if (l[i] > mx - 20.0f) s += (double) expf(l[i] - mx);
    sd[threadIdx.x] = s;                                   // (doubles summed in thread order by one thread: once a guess)
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int j = 0; j < (int) blockDim.x; ++j) t += sd[j];
        *tok = bi[0];
        *prob = (float) (1.0 / t);
    }
}

// ---- prompt reading (TIERLM_Q4X_PREFILL): N columns at once ----
// A block output y [c][E] added to every copy, as WE_INJECT does: X[c][k] += y[c] inj[c][k]. Grid (E / 256, N).
__global__ void __launch_bounds__(256) k_pf_inject(float * X, const float * y, const float * inj, int E, int HC) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) return;
    const float v = y[(int64_t) c * E + i];
    for (int k = 0; k < HC; ++k) X[((int64_t) c * HC + k) * E + i] += v * inj[c * HC + k];
}
// Rows of floats copied: dst + c * ds <- src + c * ss, `width` numbers. Grid (ceil(width / 256), N).
__global__ void __launch_bounds__(256) k_pf_rows(float * dst, int64_t ds, const float * src, int64_t ss, int width) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i < width) dst[(int64_t) c * ds + i] = src[(int64_t) c * ss + i];
}

// n-gram convolution taps kept in 16 bits: F32 copies at bind time
template <int T>
__global__ void k_to_f32(const uint8_t * src, float * dst, int64_t n) {
    tlm_pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (T == T_F16 ? h2f_d(ld16(src + 2 * i)) : bf2f(ld16(src + 2 * i)));
}

} // namespace q4x
} // namespace tlm
