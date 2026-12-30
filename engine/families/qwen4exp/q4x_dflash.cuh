// qwen4exp family: the DFlash 2 drafter's own kernels (compartment 4). The drafter's products are line m's k_wgemv_epi
// (8-bit activations, as everywhere in the step); what is particular to the drafter is here: its norms, its
// per-token convolution along the block, its heads' norm and rotation (the context's keys into the ring), its
// attention over the ring and the block, the top candidates of each mask place, and the candidate selector's walk.
// Semantics: src/dflash.cpp (dflash_ctx_nodes, dflash_block_nodes, DflashSelector::walk). Columns n from device memory.
#pragma once
#include "q4x_kernels.cuh"

namespace tlm {
namespace q4x {

constexpr int DFL_KMAX = 32;                               // candidates a mask place (selector_top_k)

// A guess's inputs, copied to the card once a guess: the block's step (n = block), the head's (n = block - 1: the mask
// places), the context update's (n = rows written this graph, pos = their positions), the block's token ids, and the
// walk's uniforms (sample 0: greedy)
struct DflIn {
    Step sb, ss, sc;
    int32_t ids[WMAX];
    int sample;
    float u[WMAX];
    float sharp;                        // sampled guesses are drawn at temperature 1 / sharp
};

// A guess's inputs made on the card, right behind a check (TIERLM_Q4X_DFL_BESIDE=1): what the host knows before the check in DflNextIn, what the check
// decides (how many guesses it kept, the words it gave, the numbers it drew) from its report. u: the uniforms by how many of the generator's numbers come
// before them. The same DflIn dfl_take_taps and dfl_fill write on the host.
constexpr int DFL_NEXT_U = 48;
struct DflNextIn { int pos0, block, mask_id, vocab, sample; float sharp; float u[DFL_NEXT_U]; };
__global__ void __launch_bounds__(32) k_dfl_next(DflIn * d, const DflNextIn * in, const int32_t * n_keep, const int32_t * n_out, const int32_t * toks, const int32_t * drawn) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = threadIdx.x;
    if (c >= WMAX) return;
    int keep = *n_keep + 1, last = *n_out - 1, dr = *drawn;
    keep = keep < 1 ? 1 : keep > WMAX ? WMAX : keep;
    last = last < 0 ? 0 : last >= WMAX ? WMAX - 1 : last;
    dr = dr < 0 ? 0 : dr > DFL_NEXT_U - WMAX ? DFL_NEXT_U - WMAX : dr;
    const int p0 = in->pos0, B = in->block, at = p0 + keep;
    if (c == 0) {
        d->sc.n = keep; d->sc.pos0 = p0; d->sc.undo = 0; d->sc.n_keep = keep;
        d->sb.n = B; d->sb.pos0 = at; d->sb.undo = 0; d->sb.n_keep = B;
        d->ss.n = B - 1; d->ss.pos0 = at; d->ss.undo = 0; d->ss.n_keep = B - 1;
        d->sample = in->sample; d->sharp = in->sharp;
    }
    int id = in->mask_id;
    if (c == 0) { id = toks[last]; if (id < 0 || id >= in->vocab) id = 0; }
    d->sc.pos[c] = p0 + (c < keep ? c : keep - 1);
    d->sb.pos[c] = at + c; d->ss.pos[c] = at + c;
    d->ids[c] = id;
    d->u[c] = in->sample && c < B - 1 ? in->u[dr + c] : 0.0f;
}

// A tap layer's rows, h [c][E], to their place in the taps [c][layers E] (out: this layer's in column 0): 16 bytes a thread at a time. grid (E / 1024, n)
struct TapRowsP { const float * h; float * out; int stride, E; const Step * st; };
__global__ void __launch_bounds__(256) k_tap_rows(const TapRowsP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= step_n(p.st) || i >= p.E / 4) return;
    ((int4 *) (p.out + (int64_t) c * p.stride))[i] = ((const int4 *) (p.h + (int64_t) c * p.E))[i];
}

#if defined(TLM_HOST_EMU)
static inline float dfl_mul(float a, float b) { return a * b; }      // (the emulator is built without contraction)
static inline float dfl_add(float a, float b) { return a + b; }
#elif defined(TLM_HIP)                                              // (no fused multiply-add: k_dfl_walk turns contraction off)
static __device__ __forceinline__ float dfl_mul(float a, float b) { return a * b; }
static __device__ __forceinline__ float dfl_add(float a, float b) { return a + b; }
#else
static __device__ __forceinline__ float dfl_mul(float a, float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ float dfl_add(float a, float b) { return __fadd_rn(a, b); }
#endif

// res (+= a, if a) then x = rms(res) w: to xo (floats, if set) and xq (8-bit blocks, if set). One block of 256 a column.
struct DflNormP {
    const float * a;
    float * res;
    const float * w;
    float * xo;
    A8g * xq;
    int E;
    float eps;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_dfl_norm(const DflNormP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_SHARED float scratch[32];
    const int c = blockIdx.x;
    if (c >= step_n(p.st)) return;
    float * r = p.res + (int64_t) c * p.E;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < p.E; i += blockDim.x) {
        float v = r[i];
        if (p.a) { v = p.a[(int64_t) c * p.E + i] + v; r[i] = v; }
        ss += v * v;
    }
    ss = bsum(ss, scratch);
    const float rs = k_rsqrt(ss / p.E + p.eps);
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS, nw = blockDim.x / WS;
    for (int b = wid; b < p.E / 32; b += nw) {
        const int i = b * 32 + lane;
        const float v = r[i] * rs * p.w[i];
        if (p.xo) p.xo[(int64_t) c * p.E + i] = v;
        if (p.xq) a8_put(p.xq + (int64_t) c * (p.E / 32) + b, v);
    }
}

// The block's convolution (DFlash 2): out[t][i] = sum over taps j <= t of (base[side][j][i] + coef[t][side][j][i / gs])
// x[t - j][i], terms added in tap order. A warp a (column, 32 channels): grid (E / 128, n), 128 threads.
struct DflConvP {
    const float * x;
    const float * coef; int cs;     // [t][2 taps G]: (side, tap, group)
    const float * base;             // [2][taps][E]
    int side, taps, gs, G, E;
    float * out;
    A8g * outq;                     // (or null)
    const Step * st;
};
__global__ void __launch_bounds__(128) k_dfl_conv(const DflConvP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int t = blockIdx.y;
    if (t >= step_n(p.st)) return;
    const int b = blockIdx.x * 4 + threadIdx.x / WS, lane = threadIdx.x % WS;
    if (b >= p.E / 32) return;
    const int i = b * 32 + lane, g = i / p.gs;
    float acc = 0.0f;
    for (int j = 0; j < p.taps && j <= t; ++j) {
        const float cf = p.base[((int64_t) p.side * p.taps + j) * p.E + i] + p.coef[(int64_t) t * p.cs + ((int64_t) p.side * p.taps + j) * p.G + g];
        const float term = cf * p.x[(int64_t) (t - j) * p.E + i];
        acc = j == 0 ? term : acc + term;
    }
    p.out[(int64_t) t * p.E + i] = acc;
    if (p.outq) a8_put(p.outq + (int64_t) t * (p.E / 32) + b, acc);
}

// The block's convolution's second half (side 1) and then the norm that adds it into the residual, in one kernel: a
// block of 256 a column. Each channel's convolution and the norm's sums are those of k_dfl_conv and k_dfl_norm (the
// same threads over the same channels in the same order), so the results are bit-identical; one launch fewer, and the
// convolution's output is read from a register instead of memory. (outq of the convolution: none here.)
struct DflConvNormP { DflConvP c; DflNormP n; };
__global__ void __launch_bounds__(256) k_dfl_conv_norm(const DflConvNormP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_SHARED float scratch[32];
    const int t = blockIdx.x;
    if (t >= step_n(p.n.st)) return;
    const DflConvP & cp = p.c;
    const int E = p.n.E;
    float * r = p.n.res + (int64_t) t * E;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const int g = i / cp.gs;
        float acc = 0.0f;
        for (int j = 0; j < cp.taps && j <= t; ++j) {
            const float cf = cp.base[((int64_t) cp.side * cp.taps + j) * cp.E + i] + cp.coef[(int64_t) t * cp.cs + ((int64_t) cp.side * cp.taps + j) * cp.G + g];
            const float term = cf * cp.x[(int64_t) (t - j) * cp.E + i];
            acc = j == 0 ? term : acc + term;
        }
        cp.out[(int64_t) t * cp.E + i] = acc;
        float v = r[i];
        v = acc + v; r[i] = v;
        ss += v * v;
    }
    ss = bsum(ss, scratch);
    const float rs = k_rsqrt(ss / E + p.n.eps);
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS, nw = blockDim.x / WS;
    for (int b = wid; b < E / 32; b += nw) {
        const int i = b * 32 + lane;
        const float v = r[i] * rs * p.n.w[i];
        if (p.n.xo) p.n.xo[(int64_t) t * E + i] = v;
        if (p.n.xq) a8_put(p.n.xq + (int64_t) t * (E / 32) + b, v);
    }
}

// Heads' RMS norm then NeoX rotation at each column's position (angles: pos theta_scale^i, by repeated products).
// Heads 0..nq-1 of q (in place), then nk of k: in place, or (ring set: the context's update) as f16 into the ring row
// pos % R with v's head beside it and the row's position noted. A warp a (head, column): grid (nq + nk, n), 32 threads.
struct DflRopeP {
    float * q; int nq;
    float * k; int nk;
    const float * qn, * kn;
    int D;
    float eps, theta;
    const Step * st;
    uint16_t * rk, * rv;            // ring: [R][nk D] f16 each, or null
    const float * v;
    int * ring_pos;
    int R;
};
__global__ void __launch_bounds__(32) k_dfl_rope(const DflRopeP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = blockIdx.y, hh = blockIdx.x, lane = threadIdx.x;
    if (c >= step_n(p.st)) return;
    const bool isq = hh < p.nq;
    const int head = isq ? hh : hh - p.nq;
    float * x = isq ? p.q + ((int64_t) c * p.nq + head) * p.D : p.k + ((int64_t) c * p.nk + head) * p.D;
    const float * w = isq ? p.qn : p.kn;
    float ss = 0.0f;
    for (int i = lane; i < p.D; i += 32) ss += x[i] * x[i];
    ss = tlm_warp_sum(ss);
    const float rs = k_rsqrt(ss / p.D + p.eps);
    const int half = p.D / 2, pos = p.st->pos[c];
    const float ts = k_pow(p.theta, -2.0f / (float) p.D);
    const bool ring = !isq && p.rk;
    const int64_t row = ring ? (int64_t) (pos % p.R) * p.nk * p.D + (int64_t) head * p.D : 0;
    for (int i = lane; i < half; i += 32) {
        float th = (float) pos;
        for (int j = 0; j < i; ++j) th *= ts;
        const float cs = k_cos(th), sn = k_sin(th);
        const float x1 = x[i] * rs * w[i], x2 = x[i + half] * rs * w[i + half];
        const float o1 = x1 * cs - x2 * sn, o2 = x2 * cs + x1 * sn;
        if (ring) { p.rk[row + i] = f2h_bits(o1); p.rk[row + i + half] = f2h_bits(o2); }
        else { x[i] = o1; x[i + half] = o2; }
    }
    if (ring) {
        const float * vv = p.v + ((int64_t) c * p.nk + head) * p.D;
        for (int i = lane; i < p.D; i += 32) p.rv[row + i] = f2h_bits(vv[i]);
        if (head == 0 && lane == 0) p.ring_pos[pos % p.R] = pos;
    }
}

// Attention of block column t, query head h: over the ring rows the block may see (a position before the block's
// first, within the window of the query's own) and the block's columns 0..t. grid (NH, n), 128 threads, (R + 16)
// floats of dynamic memory. The ring is read in pieces of DFL_ATT_STAGE f16 numbers: a piece's rows of this head's
// keys (then values) copied to shared memory by all threads at once (many reads in flight), then used from there.
// Each score and each output number is summed exactly as before the pieces (a warp a key row: each lane's terms in
// order, then the warp's butterfly; a thread an output number: the rows in order), so the results are bit-identical;
// only the reads moved. (Before: every key row's and value row's read waited on its own L2 round trip, 2 x 2048 of
// them a block, about 0.4 ms a layer on an RTX 5090 at window 2048: the drafter's largest fixed cost.)
constexpr int DFL_ATT_STAGE = 8192;                        // f16 numbers a piece (16 KB of shared memory)
struct DflAttnP {
    const float * q;                // [t][NH D] (normed, rotated)
    const float * kb, * vb;         // [t][KV D] the block's own
    const uint16_t * rk, * rv;      // [R][KV D] f16
    const int * ring_pos;
    int R, window, NH, KV, D;
    float scale;
    float * o;                      // [t][NH D]
    const Step * st;
    A8g * oq;                       // (or null) o in 8-bit blocks too [t][NH D / 32], as k_quant would make them (D % 32 == 0)
};
__global__ void __launch_bounds__(128) k_dfl_attn(const DflAttnP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_DYN_SMEM(float, sc);
    TLM_SHARED float scratch[32];
    TLM_SHARED float qs[256];
    TLM_SHARED uint32_t piece32[DFL_ATT_STAGE / 2];
    uint16_t * piece = (uint16_t *) piece32;
    const int h = blockIdx.x, t = blockIdx.y;
    if (t >= step_n(p.st)) return;
    const int kv = h / (p.NH / p.KV), D = p.D, KD = p.KV * p.D, HW = D / 2;
    const int p0 = p.st->pos0, pq = p0 + t, rows = p.R + t + 1;
    const int CH = DFL_ATT_STAGE / D;                      // ring rows a piece
    for (int i = threadIdx.x; i < D; i += blockDim.x) qs[i] = p.q[((int64_t) t * p.NH + h) * D + i];
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS, nw = blockDim.x / WS;
    // the scores: the ring a piece at a time (rows not seen: -inf, not read), then the block's own columns
    for (int c0 = 0; c0 < p.R; c0 += CH) {
        const int nr = p.R - c0 < CH ? p.R - c0 : CH;
        for (int s = threadIdx.x; s < nr; s += blockDim.x) {
            const int rp = p.ring_pos[c0 + s];
            sc[c0 + s] = rp >= 0 && rp < p0 && pq - rp < p.window ? 0.0f : -INFINITY;
        }
        __syncthreads();
        for (int w = threadIdx.x; w < nr * HW; w += blockDim.x) {
            const int r = w / HW, j = w - r * HW;
            if (sc[c0 + r] == 0.0f)
                piece32[r * HW + j] = ((const uint32_t *) (p.rk + (int64_t) (c0 + r) * KD + (int64_t) kv * D))[j];
        }
        __syncthreads();
        for (int r = wid; r < nr; r += nw) {
            const bool seen = sc[c0 + r] == 0.0f;
            float d = 0.0f;
            if (seen) {
                const uint16_t * kr = piece + r * D;
                for (int i = lane; i < D; i += 32) d += qs[i] * h2f_d(kr[i]);
                d = tlm_warp_sum(d);
            }
            if (seen && lane == 0) sc[c0 + r] = d * p.scale;      // (not seen: -inf already)
        }
        __syncthreads();
    }
    for (int s = p.R + wid; s < rows; s += nw) {
        const float * kr = p.kb + (int64_t) (s - p.R) * KD + (int64_t) kv * D;
        float d = 0.0f;
        for (int i = lane; i < D; i += 32) d += qs[i] * kr[i];
        d = tlm_warp_sum(d);
        if (lane == 0) sc[s] = d * p.scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int s = threadIdx.x; s < rows; s += blockDim.x) mx = k_fmax(mx, sc[s]);
    mx = tlm_warp_max<32>(mx);
    if (lane == 0) scratch[wid] = mx;
    __syncthreads();
    mx = scratch[0];
    for (int j = 1; j < nw; ++j) mx = k_fmax(mx, scratch[j]);
    __syncthreads();
    float sum = 0.0f;
    for (int s = threadIdx.x; s < rows; s += blockDim.x) { const float e = sc[s] == -INFINITY ? 0.0f : k_exp(sc[s] - mx); sc[s] = e; sum += e; }
    sum = bsum(sum, scratch);
    const float inv = 1.0f / sum;
    // the output: each thread its numbers i0 and i1 (D <= 256), the rows in order, the ring a piece at a time
    const int i0 = threadIdx.x, i1 = threadIdx.x + blockDim.x;
    const bool h0 = i0 < D, h1 = i1 < D;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c0 = 0; c0 < p.R; c0 += CH) {
        const int nr = p.R - c0 < CH ? p.R - c0 : CH;
        __syncthreads();                                   // (the last piece read by every thread)
        for (int w = threadIdx.x; w < nr * HW; w += blockDim.x) {
            const int r = w / HW, j = w - r * HW;
            if (sc[c0 + r] != 0.0f)
                piece32[r * HW + j] = ((const uint32_t *) (p.rv + (int64_t) (c0 + r) * KD + (int64_t) kv * D))[j];
        }
        __syncthreads();
        for (int s = 0; s < nr; ++s) {
            const float e = sc[c0 + s];
            if (e == 0.0f) continue;
            if (h0) { const float v = h2f_d(piece[s * D + i0]); acc0 += e * v; }
            if (h1) { const float v = h2f_d(piece[s * D + i1]); acc1 += e * v; }
        }
    }
    for (int s = p.R; s < rows; ++s) {
        const float e = sc[s];
        if (e == 0.0f) continue;
        const float * vr = p.vb + (int64_t) (s - p.R) * KD + (int64_t) kv * D;
        if (h0) { const float v = vr[i0]; acc0 += e * v; }
        if (h1) { const float v = vr[i1]; acc1 += e * v; }
    }
    const float o0 = acc0 * inv, o1 = acc1 * inv;
    if (h0) p.o[((int64_t) t * p.NH + h) * D + i0] = o0;
    if (h1) p.o[((int64_t) t * p.NH + h) * D + i1] = o1;
    if (p.oq) {                                            // (a warp's 32 numbers are one 8-bit block: D % 32 == 0)
        A8g * q = p.oq + (int64_t) t * (p.NH * D / 32) + (int64_t) h * D / 32;
        if (h0) a8_put(q + i0 / 32, o0);
        if (h1) a8_put(q + i1 / 32, o1);
    }
}

// The block's attention split over the ring (TIERLM_Q4X_DFL_ATTN=1: k_dfl_attn above). k_dfl_attn_part: a block a
// (KV head, piece of DFL_AP_ROWS ring rows, group of gb query heads): the piece's keys and values are read once into
// shared memory and serve all gb x n queries (the query heads sharing that KV head, every block column); per query
// the piece's softmax max, sum and weighted values go to part (piece npc - 1: the block's own columns, causal).
// k_dfl_attn_merge: a block a (query head, column) adds the pieces up in order (max first, then each piece scaled).
// The sums are not k_dfl_attn's order (checked against tests/dflash_ref.py's double reference instead); they don't
// depend on how many context rows a guess folds in. (k_dfl_attn re-read its KV head's whole ring for each query head
// and column, a warp a row: on an RTX 5090 at window 2048 its 5 layers were most of the drafter's forward time.)
constexpr int DFL_AP_HALVES = 8192;                        // f16 numbers of the staged piece (rows x (D + 2))
constexpr int DFL_AP_QF = 4096;                            // query floats (gb x n x D)
constexpr int DFL_AP_SC = 2048;                            // scores (gb x n x rows)
struct DflAttnPart {
    const float * q;                // [t][NH D] (normed, rotated)
    const float * kb, * vb;         // [t][KV D] the block's own
    const uint16_t * rk, * rv;      // [R][KV D] f16
    const int * ring_pos;
    int R, window, NH, KV, D, gb, rows, npc;   // rows: ring rows a piece; npc: pieces (ring pieces + 1 for the block)
    float scale;
    float * pm, * pl, * pacc;       // [query (t NH + h)][npc], [..][npc], [..][npc][D]
    const Step * st;
    const float * qn, * kn;         // (set) q and the block's k are raw: their heads' norm and rotation done here, as
    float eps, theta;               //  k_dfl_rope does them (the same lanes, sums and products: the same numbers)
};
// k_dfl_rope's norm and rotation of one head row x [D] at position pos into out [D], by one warp (all 32 lanes)
static __device__ __forceinline__ void dfl_rope_row(const float * x, const float * w, int D, float eps, float theta, int pos, float * out) {
    const int lane = threadIdx.x % 32;
    float ss = 0.0f;
    for (int i = lane; i < D; i += 32) ss += x[i] * x[i];
    ss = tlm_warp_sum(ss);
    const float rs = k_rsqrt(ss / D + eps);
    const int half = D / 2;
    const float ts = k_pow(theta, -2.0f / (float) D);
    for (int i = lane; i < half; i += 32) {
        float th = (float) pos;
        for (int j = 0; j < i; ++j) th *= ts;
        const float cs = k_cos(th), sn = k_sin(th);
        const float x1 = x[i] * rs * w[i], x2 = x[i + half] * rs * w[i + half];
        const float o1 = x1 * cs - x2 * sn, o2 = x2 * cs + x1 * sn;
        out[i] = o1; out[i + half] = o2;
    }
}
__global__ void __launch_bounds__(256) k_dfl_attn_part(const DflAttnPart p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_SHARED uint32_t tile32[DFL_AP_HALVES / 2];
    TLM_SHARED float qs[DFL_AP_QF];
    TLM_SHARED float sc[DFL_AP_SC];
    TLM_SHARED int seen[256];
    const uint16_t * tile = (const uint16_t *) tile32;
    const int kv = blockIdx.x, pc = blockIdx.y, n = step_n(p.st), D = p.D, KD = p.KV * D, G = p.NH / p.KV;
    const int h0 = kv * G + (int) blockIdx.z * p.gb, nq = p.gb * n;
    const int RS = D + 2, RS32 = RS / 2;                   // (a row's f16 numbers padded by one word: no bank conflicts)
    const bool own = pc == p.npc - 1;                      // the block's own columns
    const int r0 = own ? 0 : pc * p.rows;
    const int nr = own ? n : (p.R - r0 < p.rows ? p.R - r0 : p.rows);
    const int p0 = p.st->pos0;
    if (p.qn) {                                            // (a warp a query: k_dfl_rope's norm and rotation)
        for (int q = (int) threadIdx.x / WS; q < nq; q += (int) blockDim.x / WS) {
            const int gh = q / n, t = q - gh * n;
            dfl_rope_row(p.q + ((int64_t) t * p.NH + h0 + gh) * D, p.qn, D, p.eps, p.theta, p.st->pos[t], qs + q * D);
        }
    } else
        for (int i = threadIdx.x; i < nq * D; i += blockDim.x) {
            const int q = i / D, d = i - q * D, gh = q / n, t = q - gh * n;
            qs[i] = p.q[((int64_t) t * p.NH + h0 + gh) * D + d];
        }
    float * kown = (float *) tile32;                       // (the block's own piece: its rotated keys, [n][D] floats)
    if (own && p.kn)
        for (int r = (int) threadIdx.x / WS; r < nr; r += (int) blockDim.x / WS)
            dfl_rope_row(p.kb + (int64_t) r * KD + (int64_t) kv * D, p.kn, D, p.eps, p.theta, p.st->pos[r], kown + r * D);
    for (int r = threadIdx.x; r < nr; r += blockDim.x) {
        int rp = -1;
        if (!own) { rp = p.ring_pos[r0 + r]; if (!(rp >= 0 && rp < p0)) rp = -1; }
        seen[r] = own ? 1 : rp >= 0 ? rp + 1 : 0;           // (ring: the row's position + 1, 0 not seen)
    }
    __syncthreads();
    // the keys: the ring's f16 rows into the tile (rows not seen: not read); the block's own are read where they are
    if (!own)
        for (int w = threadIdx.x; w < nr * (D / 2); w += blockDim.x) {
            const int r = w / (D / 2), j = w - r * (D / 2);
            if (seen[r]) tile32[r * RS32 + j] = ((const uint32_t *) (p.rk + (int64_t) (r0 + r) * KD + (int64_t) kv * D))[j];
        }
    __syncthreads();
    for (int i = threadIdx.x; i < nq * nr; i += blockDim.x) {
        const int q = i / nr, r = i - q * nr, t = q % n;
        bool ok = seen[r] != 0;
        if (ok && !own) ok = p0 + t - (seen[r] - 1) < p.window;
        if (ok && own) ok = r <= t;
        float d = -INFINITY;
        if (ok) {
            float a = 0.0f;
            const float * qv = qs + q * D;
            if (own) { const float * kr = p.kn ? kown + r * D : p.kb + (int64_t) r * KD + (int64_t) kv * D; for (int k = 0; k < D; ++k) a += qv[k] * kr[k]; }
            else { const uint16_t * kr = tile + r * RS; for (int k = 0; k < D; ++k) a += qv[k] * h2f_d(kr[k]); }
            d = a * p.scale;
        }
        sc[i] = d;
    }
    __syncthreads();
    // per query: the piece's max and sum, a warp a query; the scores become weights
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS, nw = blockDim.x / WS;
    for (int q = wid; q < nq; q += nw) {
        float mx = -INFINITY;
        for (int r = lane; r < nr; r += 32) mx = k_fmax(mx, sc[q * nr + r]);
        mx = tlm_warp_max<32>(mx);
        float sum = 0.0f;
        for (int r = lane; r < nr; r += 32) { const float v = sc[q * nr + r]; const float e = v == -INFINITY ? 0.0f : k_exp(v - mx); sc[q * nr + r] = e; sum += e; }
        sum = tlm_warp_sum(sum);
        if (lane == 0) {
            const int gh = q / n, t = q - gh * n;
            const int64_t qi = (int64_t) t * p.NH + h0 + gh;
            p.pm[qi * p.npc + pc] = mx; p.pl[qi * p.npc + pc] = sum;
        }
    }
    __syncthreads();                                       // (the keys read: the tile takes the values)
    if (!own)
        for (int w = threadIdx.x; w < nr * (D / 2); w += blockDim.x) {
            const int r = w / (D / 2), j = w - r * (D / 2);
            if (seen[r]) tile32[r * RS32 + j] = ((const uint32_t *) (p.rv + (int64_t) (r0 + r) * KD + (int64_t) kv * D))[j];
        }
    __syncthreads();
    for (int i = threadIdx.x; i < nq * D; i += blockDim.x) {
        const int q = i / D, d = i - q * D, gh = q / n, t = q - gh * n;
        float a = 0.0f;
        for (int r = 0; r < nr; ++r) {
            const float e = sc[q * nr + r];
            if (e == 0.0f) continue;
            a += e * (own ? p.vb[(int64_t) r * KD + (int64_t) kv * D + d] : h2f_d(tile[r * RS + d]));
        }
        p.pacc[(((int64_t) t * p.NH + h0 + gh) * p.npc + pc) * D + d] = a;
    }
}
struct DflAttnMerge {
    const float * pm, * pl, * pacc;
    int NH, D, npc;
    float * o;                      // [t][NH D]
    A8g * oq;                       // (or null) o in 8-bit blocks [t][NH D / 32] (D % 32 == 0)
    const Step * st;
};
__global__ void __launch_bounds__(128) k_dfl_attn_merge(const DflAttnMerge p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int h = blockIdx.x, t = blockIdx.y;
    if (t >= step_n(p.st)) return;
    const int64_t qi = (int64_t) t * p.NH + h;
    const float * pm = p.pm + qi * p.npc, * pl = p.pl + qi * p.npc;
    float M = -INFINITY;
    for (int c = 0; c < p.npc; ++c) M = k_fmax(M, pm[c]);
    float l = 0.0f;
    for (int c = 0; c < p.npc; ++c) if (pm[c] != -INFINITY) l += pl[c] * k_exp(pm[c] - M);
    const float inv = 1.0f / l;
    for (int d = threadIdx.x; d < p.D; d += blockDim.x) {
        float a = 0.0f;
        for (int c = 0; c < p.npc; ++c) if (pm[c] != -INFINITY) a += p.pacc[(qi * p.npc + c) * p.D + d] * k_exp(pm[c] - M);
        const float o = a * inv;
        p.o[qi * p.D + d] = o;
        if (p.oq) a8_put(p.oq + qi * (p.D / 32) + d / 32, o);
    }
}

// The best K of a mask place's logits (column blockIdx.x): rows < n (*n_dev if set, else n_fix), ids through map (the
// shortlist) or the row numbers. Highest first; equal logits: the lower id first. In two kernels: k_dfl_top_part, a
// block a column and piece of DFL_TOP_PIECE rows, keeps its piece's best K (value, id) in part; k_dfl_top_merge, a
// block a column, the best K of the pieces' lists. (value, id) is a strict order and every logit but NaN is a
// candidate, so the K picked and their order are those of one block over all the rows, as before the split, bit for
// bit. (Before: 7 or 15 blocks over the whole 248K-word head, one block a column, about 0.15 ms on an RTX 5090.)
// Each block: every thread keeps its own best K, then K rounds pick the best head of all. 256 threads.
constexpr int DFL_TOP_PIECE = 2048;
struct DflTopP {
    const float * l; int ls;
    int n_fix; const int * n_dev;
    const int32_t * map;
    int K;
    int32_t * ids; float * val;     // [column][K]
    float * pv; int32_t * pi;       // the pieces' lists [column][piece][K] (raw ids: 0x7fffffff for none)
    int pieces;
};
static __device__ __forceinline__ bool dfl_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
// the block's best K of n candidates get(r) -> (value, id); out_raw: ids as found (else 0 for none)
template <class Get>
static __device__ __forceinline__ void dfl_top_block(const Get & get, int n, int K, int32_t * oid, float * oval, bool out_raw,
                                                     float * wv, int * wi, int * wt, int & win) {
    float bv[DFL_KMAX];
    int bi[DFL_KMAX];
    for (int j = 0; j < K; ++j) { bv[j] = -INFINITY; bi[j] = 0x7fffffff; }
    for (int r = threadIdx.x; r < n; r += blockDim.x) {
        float v; int id;
        get(r, v, id);
        if (!(v == v) || !dfl_better(v, id, bv[K - 1], bi[K - 1])) continue;
        int j = K - 1;
        while (j > 0 && dfl_better(v, id, bv[j - 1], bi[j - 1])) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; --j; }
        bv[j] = v; bi[j] = id;
    }
    int head = 0;
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS, nw = blockDim.x / WS;
    for (int k = 0; k < K; ++k) {
        float v = head < K ? bv[head] : -INFINITY;
        int id = head < K ? bi[head] : 0x7fffffff, who = threadIdx.x;
        for (int o = WS / 2; o > 0; o >>= 1) {
            const float ov = tlm_shfl_xor(v, o); const int oi = tlm_shfl_xor(id, o), ow = tlm_shfl_xor(who, o);
            if (dfl_better(ov, oi, v, id) || (ov == v && oi == id && ow < who)) { v = ov; id = oi; who = ow; }
        }
        if (lane == 0) { wv[wid] = v; wi[wid] = id; wt[wid] = who; }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 0;
            for (int j = 1; j < nw; ++j) if (dfl_better(wv[j], wi[j], wv[b], wi[b])) b = j;
            oid[k] = out_raw || wi[b] != 0x7fffffff ? wi[b] : 0;
            oval[k] = wv[b];
            win = wt[b];
        }
        __syncthreads();
        if (threadIdx.x == win) ++head;
        __syncthreads();
    }
}
__global__ void __launch_bounds__(256) k_dfl_top_part(const DflTopP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_SHARED float wv[8];
    TLM_SHARED int wi[8], wt[8];
    TLM_SHARED int win;
    const float * l = p.l + (int64_t) blockIdx.x * p.ls;
    const int n = p.n_dev ? *p.n_dev : p.n_fix;
    const int r0 = (int) blockIdx.y * DFL_TOP_PIECE, nr = n - r0 < DFL_TOP_PIECE ? n - r0 : DFL_TOP_PIECE;
    const int32_t * map = p.map;
    const int64_t o = ((int64_t) blockIdx.x * p.pieces + blockIdx.y) * p.K;
    dfl_top_block([&](int r, float & v, int & id) { v = l[r0 + r]; id = map ? map[r0 + r] : r0 + r; }, nr, p.K, p.pi + o, p.pv + o, true, wv, wi, wt, win);
}
__global__ void __launch_bounds__(256) k_dfl_top_merge(const DflTopP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_SHARED float wv[8];
    TLM_SHARED int wi[8], wt[8];
    TLM_SHARED int win;
    const int64_t o = (int64_t) blockIdx.x * p.pieces * p.K;
    const float * pv = p.pv + o;
    const int32_t * pi = p.pi + o;
    dfl_top_block([&](int r, float & v, int & id) { v = pv[r]; id = pi[r]; }, p.pieces * p.K, p.K,
                  p.ids + (int64_t) blockIdx.x * p.K, p.val + (int64_t) blockIdx.x * p.K, false, wv, wi, wt, win);
}

// The candidate selector's walk (DflashSelector::walk, its sums in its order): slot e's candidate c scores
// unary[e][c] + < pred[prev] * proj[e], succ[cand] >; greedy: the first best; sampled (in->sample): drawn at
// temperature 1 / in->sharp with in->u[e]. One block of 256 threads; dynamic memory: rank floats, then the slot's K successor rows
// (copied in by all threads at once, then each candidate's dot product read from there in the same order as before:
// bit-identical; before, each of its rank terms waited on its own read from VRAM). dfl_walk_smem.
struct DflWalkP {
    const uint16_t * pred, * succ;
    const float * proj; int rank;
    const int32_t * ids; const float * unary;
    int K, S;
    const DflIn * in;
    int32_t * toks; float * sure; float * q;
};
static inline size_t dfl_walk_smem(int rank, int K) { return (size_t) rank * 4 + (size_t) K * (rank + 2) * 2; }
__global__ void __launch_bounds__(256) k_dfl_walk(const DflWalkP p) {
#if defined(TLM_HIP) && !defined(TLM_HOST_EMU)
#pragma clang fp contract(off)
#endif
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_DYN_SMEM(float, a);
    uint16_t * rows = (uint16_t *) (a + p.rank);           // the slot's candidates' successor rows, rank + 2 apart
    const int RS = p.rank + 2;
    TLM_SHARED float s[DFL_KMAX];
    TLM_SHARED int prev;
    if (threadIdx.x == 0) prev = p.in->ids[0];
    __syncthreads();
    for (int e = 0; e < p.S; ++e) {
        const uint16_t * pr = p.pred + (int64_t) prev * p.rank;
        for (int r = threadIdx.x; r < p.rank; r += blockDim.x) a[r] = dfl_mul(bf2f(pr[r]), p.proj[(int64_t) e * p.rank + r]);
        for (int w = threadIdx.x; w < p.K * p.rank; w += blockDim.x) {
            const int c = w / p.rank, r = w - c * p.rank;
            rows[c * RS + r] = p.succ[(int64_t) p.ids[(int64_t) e * p.K + c] * p.rank + r];
        }
        __syncthreads();
        if ((int) threadIdx.x < p.K) {
            const uint16_t * sr = rows + threadIdx.x * RS;
            float dot = 0.0f;
            for (int r = 0; r < p.rank; ++r) dot = dfl_add(dot, dfl_mul(a[r], bf2f(sr[r])));
            s[threadIdx.x] = dfl_add(p.unary[(int64_t) e * p.K + threadIdx.x], dot);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float top = s[0];
            int pick = 0;
            for (int c = 1; c < p.K; ++c) if (s[c] > top) { top = s[c]; pick = c; }
            double pc[DFL_KMAX], sum = 0.0;
            for (int c = 0; c < p.K; ++c) { pc[c] = (double) k_exp(s[c] - top); sum += pc[c]; }   // (float exp: no double one on HIP)
            // drawn sharper: the best candidates more often, kept more often. The chances handed back are the ones drawn with, so the
            // keep test stays exact. sure: the slot's best chance at temperature 1, whichever is drawn (how many to check is decided from it)
            const bool sharper = p.in->sample && p.in->sharp != 1.0f;
            const float best = (float) (1.0 / sum);
            if (sharper) {
                sum = 0.0;
                for (int c = 0; c < p.K; ++c) { pc[c] = (double) k_exp((s[c] - top) * p.in->sharp); sum += pc[c]; }
            }
            if (p.in->sample) {
                const double u = p.in->u[e] * sum;
                double acc = 0.0;
                pick = p.K - 1;
                for (int c = 0; c < p.K; ++c) { acc += pc[c]; if (u < acc) { pick = c; break; } }
            }
            for (int c = 0; c < p.K; ++c) p.q[(int64_t) e * p.K + c] = (float) (pc[c] / sum);
            p.sure[e] = sharper ? best : (float) (pc[pick] / sum);
            prev = p.ids[(int64_t) e * p.K + pick];
            p.toks[e] = prev;
        }
        __syncthreads();
    }
}

// The ring rows at positions >= from: no longer seen
__global__ void k_dfl_forget(int * ring_pos, int R, int from) {
    tlm_pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R && ring_pos[i] >= from) ring_pos[i] = -1;
}

} // namespace q4x
} // namespace tlm
