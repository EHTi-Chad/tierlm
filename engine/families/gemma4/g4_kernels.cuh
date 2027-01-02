// gemma4 family: the kernels the step needs that engine/kernels has no shared version of yet (KERNELS_NEEDED.md lists
// them for the kernel library). Everything else is the library's (wgemv_epi, hc, router, experts, attn). On
// engine/kernels/kcommon.cuh: CUDA, HIP and the host emulator (kemu.h) from one source. Every kernel reads the window
// width (1..16) from device memory, and a token's numbers never depend on it.
//
//   k_g4_args         StepArgs -> the kernels' Step (n, positions), and the sliding layers' cell lists (each token's last
//                     n_swa positions in ascending order, as ring cells), which the library's k_attn reads as a pick list
//   k_g4_embed        embedding row by token id (any format) times sqrt(E); also as 8-bit blocks (the per-layer inputs'
//                     projection reads it)
//   k_g4_ple_in       per-layer inputs: per layer, rms(proj part) * w + table row * sqrt(P), times 1/sqrt(2)
//   k_g4_norm3        up to three RMS norms of the stream in one pass (MoE layers: the MLP's, the router's (times its
//                     scale and 1/sqrt(E)) and the experts' input)
//   k_g4_post         Gemma's sandwich: a block's output(s) normed, (summed and normed again), added to the stream, the
//                     stream times the layer's output scale; the block output (trace point) and the new stream's 8-bit
//                     copy on request
//   k_g4_gelu_mul_q   gelu(g) * pl as 8-bit blocks (the per-layer input's gate)
//   k_g4_exp_gate_up  experts.cuh's grouped gate/up kernel with GeGLU (tanh) in place of SwiGLU; also the dense MLP (the
//                     shared slot alone, topk 0)
//   k_g4_attn_prep    q / k per-head RMS norm with weights, v RMS norm without, NeoX rotation with per-pair factors,
//                     k / v into the f16 cache at the ring cell
//   k_g4_attn<512>    attention for 512-wide heads (Gemma 4's full layers; the library's k_attn takes up to 256), written
//                     as two 256-wide halves so the library's k_attn_comb combines them
//   k_g4_softcap      logits = cap * tanh(logits / cap)
#pragma once
#include "../../kernels/kcommon.cuh"
#include "../../kernels/experts.cuh"
#include "../../kernels/attn.cuh"

namespace tlm {
namespace g4 {

constexpr int WMAX = 16;                                   // widest window (columns)

#if defined(TLM_HOST_EMU)
static inline float k_tanh(float x) { return std::tanh(x); }
#else
static __device__ __forceinline__ float k_tanh(float x) { return tanhf(x); }
#endif
// tanh GELU, worked out exactly
static __device__ __forceinline__ float k_gelu(float x) {
    return 0.5f * x * (1.0f + k_tanh(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

// The step's numbers in device memory: &n (window width) and pos (each token's position) are what the library reads.
struct Step {
    int n;          // tokens in the window (1..16)
    int pos0;       // position of the first
    int pos[WMAX];  // pos0 + c
};

static __device__ __forceinline__ int step_n(const Step * s) { const int n = s->n; return n < 1 ? 1 : n > WMAX ? WMAX : n; }

// One block of 256 threads. The sliding layers' lists: token c at position p sees L = min(p + 1, nswa) positions
// p - L + 1 .. p, listed ascending as cells (q % ring) in sel[c][..]; info[c] = {1, L} (k_attn's pick-list form with R = 1).
__global__ void __launch_bounds__(256) k_g4_args(Step * st, const int32_t * n_tok, const int64_t * pos0, int * sel, int * info,
                                                 int nswa, int ring) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = *n_tok < 1 ? 1 : *n_tok > WMAX ? WMAX : *n_tok;
    const int p0 = (int) *pos0;
    if (threadIdx.x == 0) {
        st->n = n;
        st->pos0 = p0;
        for (int c = 0; c < WMAX; ++c) st->pos[c] = p0 + c;
    }
    if (!sel) return;
    for (int c = 0; c < n; ++c) {
        const int p = p0 + c, L = p + 1 < nswa ? p + 1 : nswa;
        for (int i = (int) threadIdx.x; i < L; i += (int) blockDim.x) sel[(size_t) c * nswa + i] = (p - L + 1 + i) % ring;
        if (threadIdx.x == 0) { info[2 * c] = 1; info[2 * c + 1] = L; }
    }
}

// (inside Qwen4's engine, g4_recipe.inc) the engine's own step numbers into this family's, and the sliding layers' cell lists as k_g4_args
// makes them. n, pos: the window's width and each token's position. Grid WMAX, 128 threads.
__global__ void __launch_bounds__(128) k_g4_begin(Step * st, const int * n, const int * pos, int * sel, int * info, int nswa, int ring) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.x, p = pos[c];
    if (threadIdx.x == 0) {
        if (c == 0) { st->n = *n < 1 ? 1 : *n > WMAX ? WMAX : *n; st->pos0 = pos[0]; }
        st->pos[c] = p;
    }
    if (nswa > 0) {
        const int L = p + 1 < nswa ? p + 1 : nswa;
        for (int i = (int) threadIdx.x; i < L; i += (int) blockDim.x) sel[(size_t) c * nswa + i] = (p - L + 1 + i) % ring;
        if (threadIdx.x == 0) { info[2 * c] = 1; info[2 * c + 1] = L; }
    }
    tlm_pdl_trigger();
}

// x [c][E] = the token's embedding row * scale, read from the table by token id or copied from host floats (already
// scaled); xq: the same as 8-bit blocks (or null). Grid (E / 256, kWinMax), 256 threads.
struct EmbedArgs {
    float * X; A8g * xq;
    const float * rows;         // [c][E] floats, or null
    const int32_t * tok;
    const uint8_t * table; int type; int64_t row_bytes; int blk, bbytes;
    float scale;
    int E;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_g4_embed(const EmbedArgs p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y;
    if (c >= step_n(p.st)) return;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= p.E) return;                                       // (E a multiple of 32: whole warps)
    float v;
    if (p.rows) v = p.rows[(int64_t) c * p.E + i];
    else {
        const uint8_t * row = p.table + (int64_t) p.tok[c] * p.row_bytes;
        v = deq(p.type, row + (int64_t) (i / p.blk) * p.bbytes, i % p.blk) * p.scale;
    }
    p.X[(int64_t) c * p.E + i] = v;
    if (p.xq) a8_put(p.xq + (int64_t) c * (p.E / 32) + i / 32, v);
}

// pl [c][layer][P] = (rms(pr[c][layer]) * w + row[layer] * sqrt(P)) * (1 / sqrt(2)); pr already times 1/sqrt(E) (the
// product's scale); row: the token's per-layer table row (by token id) or host floats. Grid (n_layer, kWinMax), 256 threads.
struct PleInArgs {
    const float * pr; const float * w;
    const float * rows;
    const int32_t * tok;
    const uint8_t * table; int type; int64_t row_bytes; int blk, bbytes;
    float * pl;
    int P, NL; float eps, sqrt_p, inv_sqrt2;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_g4_ple_in(const PleInArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int l = (int) blockIdx.x, c = (int) blockIdx.y;
    if (c >= step_n(p.st)) return;
    const int64_t base = (int64_t) c * p.NL * p.P + (int64_t) l * p.P;
    float ss = 0.0f;
    for (int i = (int) threadIdx.x; i < p.P; i += (int) blockDim.x) ss = tlm_fma(p.pr[base + i], p.pr[base + i], ss);
    ss = block_sum(ss, scratch);
    const float r = k_rsqrt(ss / (float) p.P + p.eps);
    for (int i = (int) threadIdx.x; i < p.P; i += (int) blockDim.x) {
        const int j = l * p.P + i;
        float e;
        if (p.rows) e = p.rows[(int64_t) c * p.NL * p.P + j];
        else {
            const uint8_t * row = p.table + (int64_t) p.tok[c] * p.row_bytes;
            e = deq(p.type, row + (int64_t) (j / p.blk) * p.bbytes, j % p.blk);
        }
        p.pl[base + i] = (p.pr[base + i] * r * p.w[i] + e * p.sqrt_p) * p.inv_sqrt2;
    }
}

// Up to three RMS norms of the stream x (one sum of squares): out k = x * r * w_k (* s_k), as floats (xn_k, or null) and
// 8-bit blocks (xq_k, or null); w_k null: that output is skipped. Grid kWinMax, 256 threads; E a multiple of 32.
struct Norm3Args {
    const float * X; int64_t X_stride;
    const float * w[3]; float s[3];
    float * xn[3]; A8g * xq[3];
    int E; float eps;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_g4_norm3(const Norm3Args p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int c = (int) blockIdx.x;
    if (c >= step_n(p.st)) return;
    const float * x = p.X + (size_t) c * p.X_stride;
    float ss = 0.0f;
    for (int i = (int) threadIdx.x; i < p.E; i += (int) blockDim.x) ss = tlm_fma(x[i], x[i], ss);
    ss = block_sum(ss, scratch);
    const float r = k_rsqrt(ss / (float) p.E + p.eps);
    for (int i = (int) threadIdx.x; i < p.E; i += (int) blockDim.x) {
        const float v = x[i] * r;
        for (int k = 0; k < 3; ++k) {
            if (!p.w[k]) continue;
            float o = v * p.w[k][i];
            if (p.s[k] != 1.0f) o = o * p.s[k];
            if (p.xn[k]) p.xn[k][(size_t) c * p.E + i] = o;
            if (p.xq[k]) a8_put(p.xq[k] + (size_t) c * (p.E / 32) + i / 32, o);
        }
    }
    tlm_pdl_trigger();
}

// y = rms(a) * wa (+ rms(b) * wb); with w2: y = rms(y) * w2. Then X += y; X *= *oscale (if set). y written to `y` (the
// trace point) if set; the new X as 8-bit blocks to xq if set. Grid kWinMax, 256 threads; E a multiple of 32.
struct PostArgs {
    const float * a; const float * wa; int a_stride;
    const float * b; const float * wb; int b_stride;
    const float * w2;
    float * y; int y_stride;
    float * X; int X_stride;
    const float * oscale;
    A8g * xq;
    int E; float eps;
    const Step * st;
    // the norms the next part starts with, of the new X in the same launch (nn of them, k_g4_norm3's outputs; 0: none)
    int nn;
    const float * nw[3]; float ns[3];
    float * nxn[3]; A8g * nxq[3];
    int n;                      // tokens, for a prompt read at once (0: the step's)
    float eps_a;                // the epsilon of a's and b's norms (0: eps). Muse Glimmer: 1e-8 after a part, 1e-5 before one
};
// A prompt's feed-forward parts: gelu(gate) * up as 8-bit blocks (k_moe_swiglu's layout: [n][gate F, up F]). Grid (ceil(F / 256), n), 256 threads
__global__ void __launch_bounds__(256) k_pf_geglu(const float * gu, int64_t gu_stride, int F, A8g * act, int64_t act_stride) {
    tlm_pdl_wait();
    const int j = (int) blockIdx.y, b = (int) blockIdx.x * 8 + (int) threadIdx.x / TLM_WS;
    if (b < F / 32) {
        const float * r = gu + (size_t) j * gu_stride;
        const int f = 32 * b + tlm_lane();
        a8_put(act + (size_t) j * act_stride + b, k_gelu(r[f]) * r[F + f]);
    }
    tlm_pdl_trigger();
}

// (a token's numbers held in registers, each read once: one block of 1024 threads a token; E at most kPostMax * 1024)
constexpr int kPostMax = 7;               // (Muse Glimmer: 6,656 wide)
__global__ void __launch_bounds__(1024) k_g4_post(const PostArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int c = (int) blockIdx.x, tid = (int) threadIdx.x, T = (int) blockDim.x;
    if (c >= (p.n > 0 ? p.n : step_n(p.st))) return;
    float y[kPostMax], b[kPostMax], x[kPostMax];
#pragma unroll
    for (int k = 0; k < kPostMax; ++k) {
        const int i = k * T + tid;
        const bool in = i < p.E;
        y[k] = in ? p.a[(size_t) c * p.a_stride + i] : 0.0f;
        b[k] = in && p.b ? p.b[(size_t) c * p.b_stride + i] : 0.0f;
        x[k] = in ? p.X[(size_t) c * p.X_stride + i] : 0.0f;
    }
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int k = 0; k < kPostMax; ++k) { sa = tlm_fma(y[k], y[k], sa); sb = tlm_fma(b[k], b[k], sb); }
    const float ea = p.eps_a > 0.0f ? p.eps_a : p.eps;
    const float ra = k_rsqrt(block_sum(sa, scratch) / (float) p.E + ea);
    const float rb = p.b ? k_rsqrt(block_sum(sb, scratch) / (float) p.E + ea) : 0.0f;
    float s2 = 0.0f;
#pragma unroll
    for (int k = 0; k < kPostMax; ++k) {
        const int i = k * T + tid;
        if (i >= p.E) continue;
        y[k] = y[k] * ra * p.wa[i];
        if (p.b) y[k] = y[k] + b[k] * rb * p.wb[i];
        s2 = tlm_fma(y[k], y[k], s2);
    }
    const float r2 = p.w2 ? k_rsqrt(block_sum(s2, scratch) / (float) p.E + p.eps) : 1.0f;
    const float os = p.oscale ? *p.oscale : 1.0f;
    float sn = 0.0f;
#pragma unroll
    for (int k = 0; k < kPostMax; ++k) {
        const int i = k * T + tid;
        if (i >= p.E) continue;
        if (p.w2) y[k] = y[k] * r2 * p.w2[i];
        if (p.y) p.y[(size_t) c * p.y_stride + i] = y[k];
        x[k] = (x[k] + y[k]) * os;
        p.X[(size_t) c * p.X_stride + i] = x[k];
        sn = tlm_fma(x[k], x[k], sn);
        if (p.xq) a8_put(p.xq + (size_t) c * (p.E / 32) + i / 32, x[k]);
    }
    if (p.nn > 0) {
        const float r = k_rsqrt(block_sum(sn, scratch) / (float) p.E + p.eps);
#pragma unroll
        for (int k = 0; k < kPostMax; ++k) {
            const int i = k * T + tid;
            if (i >= p.E) continue;
            for (int q = 0; q < p.nn; ++q) {
                const float o = x[k] * r * p.nw[q][i] * p.ns[q];
                if (p.nxn[q]) p.nxn[q][(size_t) c * p.E + i] = o;
                if (p.nxq[q]) a8_put(p.nxq[q] + (size_t) c * (p.E / 32) + i / 32, o);
            }
        }
    }
    tlm_pdl_trigger();
}

// E2B / E4B's per-layer gate, spread over the card: the gate's rows cut in kGateParts pieces of the input each (32-bit weights [P][E]).
//   k_g4_ple_gate  part[c][piece][row] = w[row][piece] . X[c][piece]. Grid (P / 32, kGateParts, kWinMax), 256 threads
//   k_g4_ple_act   out = gelu(the pieces' sum) * pl as 8-bit blocks, as k_g4_gelu_mul_q
constexpr int kGateParts = 16;
__global__ void __launch_bounds__(256) k_g4_ple_gate(const float * w, const float * X, int X_stride, int E, int P, float * part, const Step * st) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.z, q = (int) blockIdx.y, lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    if (c >= step_n(st)) return;
    const int n = E / kGateParts, e0 = q * n;
    const float * x = X + (size_t) c * X_stride + e0;
    for (int i = wid; i < 32; i += nw) {
        const int r = (int) blockIdx.x * 32 + i;
        const float * wr = w + (size_t) r * E + e0;
        float s = 0.0f;
        for (int j = lane; j < n; j += TLM_WS) s = tlm_fma(wr[j], x[j], s);
        s = tlm_warp_sum(s);
        if (lane == 0) part[((size_t) c * kGateParts + q) * P + r] = s;
    }
    tlm_pdl_trigger();
}
__global__ void __launch_bounds__(128) k_g4_ple_act(const float * part, const float * pl, int pl_stride, int P, A8g * out, const Step * st) {
    tlm_pdl_wait();
    const int n = step_n(st), per = P / 32;
    const int lane = tlm_lane(), warp = (int) ((blockIdx.x * blockDim.x + threadIdx.x) / TLM_WS), warps = (int) (gridDim.x * blockDim.x / TLM_WS);
    for (int i = warp; i < n * per; i += warps) {
        const int c = i / per, b = i % per;
        float g = 0.0f;
#pragma unroll
        for (int q = 0; q < kGateParts; ++q) g += part[((size_t) c * kGateParts + q) * P + 32 * b + lane];
        a8_put(out + (int64_t) c * per + b, k_gelu(g) * pl[(int64_t) c * pl_stride + 32 * b + lane]);
    }
    tlm_pdl_trigger();
}

// out = gelu(g[c][i]) * pl[c][i] as 8-bit blocks [c][P / 32]. One warp a block of 32; grid-stride.
__global__ void __launch_bounds__(128) k_g4_gelu_mul_q(const float * g, const float * pl, int pl_stride, int P, A8g * out, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = step_n(st), per = P / 32;
    const int lane = tlm_lane(), warp = (int) ((blockIdx.x * blockDim.x + threadIdx.x) / TLM_WS), warps = (int) (gridDim.x * blockDim.x / TLM_WS);
    for (int i = warp; i < n * per; i += warps) {
        const int c = i / per, b = i % per;
        a8_put(out + (int64_t) c * per + b, k_gelu(g[(int64_t) c * P + 32 * b + lane]) * pl[(int64_t) c * pl_stride + 32 * b + lane]);
    }
}

// experts.cuh's k_exp_gate_up (the same grouping, products and layout) with a = gelu(gate) * up. Grid (F / 32,
// nmax * topk + 1), 256 threads, dynamic shared memory wgemv_smem(T).
template <int T>
__global__ void __launch_bounds__(256) k_g4_exp_gate_up(const ExpGuArgs p) {
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED float as[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    if (m == 0 || (e < 0 && !p.shg)) return;
    const uint8_t * gw = e < 0 ? p.shg : p.g + (int64_t) e * p.g_exp_bytes;
    const uint8_t * uw = e < 0 ? p.shu : p.u + (int64_t) e * p.u_exp_bytes;
    const int64_t grb = e < 0 ? p.sh_row_bytes : p.g_row_bytes, urb = e < 0 ? p.sh_row_bytes : p.u_row_bytes;
    const float sg = e < 0 ? p.sh_sc_g : p.sc_g ? p.sc_g[e] : 1.0f;
    const float su = e < 0 ? p.sh_sc_u : p.sc_u ? p.sc_u[e] : 1.0f;
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c < m ? tl[c] * p.x_stride : 0;
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int f0 = (int) blockIdx.x * 32;
    for (int i = 0; i < 32 / nw; ++i) {
        const int fl = wid * (32 / nw) + i, f = f0 + fl;
        float acc[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
        WLane<T, TLM_WS>::run(gw + (int64_t) f * grb, 0, p.K / 32, lane, m, p.x, coff, t, acc);
        wreduce<TLM_WS>(acc, m);
        const float gv = lane_pick(acc, lane);
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
        WLane<T, TLM_WS>::run(uw + (int64_t) f * urb, 0, p.K / 32, lane, m, p.x, coff, t, acc);
        wreduce<TLM_WS>(acc, m);
        const float uv = lane_pick(acc, lane);
        if (lane < m) as[lane][fl] = k_gelu(gv * sg) * (uv * su);
    }
    __syncthreads();
    for (int c = wid; c < m; c += nw)
        a8_put(p.act + ((size_t) tl[c] * (p.topk + 1) + jl[c]) * (p.F / 32) + blockIdx.x, as[c][lane]);
    tlm_pdl_trigger();
}

// Attention prep. Grid (n_head + (k ? n_kv : 0), kWinMax); hd threads (<= 512, a multiple of 32).
//   block h < n_head: qbuf[c][h] = rope(rms(q[c][h]) * q_norm)
//   block n_head + g: k cell = rope(rms(k[c][g]) * k_norm), v cell = rms(v[c][g]) (v may be the raw k: keys as values)
// rope: NeoX pairs (i, i + n_rot / 2) of the first n_rot numbers, theta = fscale * pos * base^(-2i / n_rot) / ff[i].
struct PrepArgs {
    const float * q; int q_stride;
    const float * k; int k_stride;      // null: queries only (the layer reads an earlier layer's cache)
    const float * v; int v_stride;
    const float * q_norm, * k_norm;
    const float * ff;                   // [n_rot / 2] or null
    uint8_t * k_cache, * v_cache; int64_t k_cell, v_cell; int ring;
    int kv_type;                        // the context memory's (kcommon.cuh CtxType; 0: 16-bit)
    float * qbuf; int qbuf_stride;
    int n_head, n_kv, hd, n_rot;
    float base, fscale, eps;
    const int * pos;
    const int * n_dev;
    int v_raw;                          // Gemma 3: values into the cache as they are, not normed
    int pairs;                          // 1: neighbours (2i, 2i + 1) are rotated together, not (i, i + n_rot / 2). Muse Glimmer; n_rot 0 there: no positions
};
static __device__ __forceinline__ float rope_ff(const float * sh, int t, int n_rot, float pos, float base, float fscale, const float * ff, int pairs = 0) {
    if (t >= n_rot) return sh[t];
    const int half = n_rot / 2, i = pairs ? t / 2 : t % half;
    float theta = fscale * pos * k_pow(base, -2.0f * (float) i / (float) n_rot);
    if (ff) theta = theta / ff[i];
    const float cs = k_cos(theta), sn = k_sin(theta);
    if (pairs) return t % 2 == 0 ? sh[t] * cs - sh[t + 1] * sn : sh[t - 1] * sn + sh[t] * cs;
    return t < half ? sh[t] * cs - sh[t + half] * sn : sh[t - half] * sn + sh[t] * cs;
}
__global__ void __launch_bounds__(512) k_g4_attn_prep(const PrepArgs p) {
    TLM_SHARED float sh[512];
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int n = win_n(p.n_dev);
    const int b = (int) blockIdx.x, c = (int) blockIdx.y, t = (int) threadIdx.x, hd = p.hd;
    if (c >= n) return;
    const float pos = (float) p.pos[c];
    if (b < p.n_head) {
        const float x = p.q[(size_t) c * p.q_stride + (size_t) b * hd + t];
        sh[t] = head_norm(x, t, hd, p.q_norm, p.eps, scratch);
        __syncthreads();
        p.qbuf[(size_t) c * p.qbuf_stride + (size_t) b * hd + t] = rope_ff(sh, t, p.n_rot, pos, p.base, p.fscale, p.ff, p.pairs);
        tlm_pdl_trigger();
        return;
    }
    const int g = b - p.n_head;
    const float x = p.k[(size_t) c * p.k_stride + (size_t) g * hd + t];
    const float vx = p.v[(size_t) c * p.v_stride + (size_t) g * hd + t];
    sh[t] = head_norm(x, t, hd, p.k_norm, p.eps, scratch);
    __syncthreads();
    const float kr = rope_ff(sh, t, p.n_rot, pos, p.base, p.fscale, p.ff, p.pairs);
    const float vn = p.v_raw ? vx : head_norm(vx, t, hd, nullptr, p.eps, scratch);
    const int64_t hb = kv_row_bytes(p.kv_type, hd), cell = (int64_t) (p.pos[c] % p.ring);
    kv_put32(p.kv_type, p.k_cache + cell * p.k_cell + g * hb, t & ~31, kr);
    kv_put32(p.kv_type, p.v_cache + cell * p.v_cell + g * hb, t & ~31, vn);
    tlm_pdl_trigger();
}

// Attention for heads of HD numbers (HD = 512), the library's k_attn scheme (AttArgs, the same span cut in kAttSplit parts,
// the same pick lists, the same running max and sum) with each thread holding HD / 256 numbers of the output. The parts
// are written as two 256-wide halves of each head ([2 n_head][kAttSplit][256], m and l repeated), the layout the
// library's k_attn_comb reads for 2 n_head heads of 256: combining is per number, so the result is the head's.
// Grid (n_kv, kAttSplit, kWinMax); 256 threads.
template <int HD, int KV = KV_F16>
__global__ void __launch_bounds__(256) k_g4_attn(const AttArgs p) {
    constexpr int NW = 8, TILE = 32, PER = HD / 32, DT = HD / 256;
    static_assert(HD % 256 == 0 && HD <= 512, "512-wide heads (256: the library's k_attn)");
    TLM_SHARED float qs[kAttGMax * HD];
    TLM_SHARED float sc[TILE][kAttGMax];
    TLM_SHARED float mrun[kAttGMax], lrun[kAttGMax], alpha[kAttGMax];
    TLM_SHARED int pidx[TILE];
    tlm_pdl_wait();
    const int n = win_n(p.n_dev);
    const int g = (int) blockIdx.x, split = (int) blockIdx.y, c = (int) blockIdx.z;
    if (c >= n) return;
    const int G = p.n_head / p.n_kv;
    const int pos = p.pos[c];
    const bool sparse = p.info && p.info[2 * c];
    const int L = sparse ? p.info[2 * c + 1] : pos + 1;
    const int S = p.split > 0 ? p.split : kAttSplit;
    int chunk = (L + S - 1) / S;
    if (p.min_chunk > chunk) chunk = p.min_chunk;
    const int c0 = split * chunk, c1 = L < c0 + chunk ? L : c0 + chunk;
    const int64_t hb = kv_row_bytes(KV, HD);
    for (int i = (int) threadIdx.x; i < G * HD; i += (int) blockDim.x) qs[i] = p.q[(size_t) c * p.q_stride + (size_t) g * G * HD + i];
    if ((int) threadIdx.x < kAttGMax) { mrun[threadIdx.x] = -INFINITY; lrun[threadIdx.x] = 0.0f; }
    float acc[DT][kAttGMax];
#pragma unroll
    for (int j = 0; j < DT; ++j)
#pragma unroll
        for (int h = 0; h < kAttGMax; ++h) acc[j][h] = 0.0f;
    __syncthreads();
    const int lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS;
    const int nb = (pos + 1) / p.R, top_span = sparse ? L - (pos - nb * p.R + 1) : 0;
    const int * sel = p.sel ? p.sel + (size_t) c * p.sel_stride : nullptr;
    for (int t0 = c0; t0 < c1; t0 += TILE) {
        const int nt = TILE < c1 - t0 ? TILE : c1 - t0;
        if ((int) threadIdx.x < nt) {
            const int i = t0 + (int) threadIdx.x;
            pidx[threadIdx.x] = !sparse ? i : i < top_span ? sel[i / p.R] * p.R + i % p.R : nb * p.R + (i - top_span);
        }
        __syncthreads();
        for (int tt = wk; tt < nt; tt += NW) {
            const uint8_t * kr = p.k_cache + (int64_t) pidx[tt] * p.k_cell + g * hb;
            float kv[PER];
#pragma unroll
            for (int j = 0; j < PER; ++j) kv[j] = kv_get(KV, kr, lane * PER + j);
            for (int h = 0; h < G; ++h) {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < PER; ++j) d = tlm_fma(kv[j], qs[h * HD + lane * PER + j], d);
                d = tlm_warp_sum(d);
                if (lane == 0) sc[tt][h] = d * p.scale;
            }
        }
        __syncthreads();
        if ((int) threadIdx.x < G) {
            const int h = (int) threadIdx.x;
            float mx = mrun[h];
            for (int tt = 0; tt < nt; ++tt) mx = k_fmax(mx, sc[tt][h]);
            const float a = k_exp(mrun[h] - mx);
            float l = lrun[h] * a;
            for (int tt = 0; tt < nt; ++tt) { const float e = k_exp(sc[tt][h] - mx); sc[tt][h] = e; l += e; }
            mrun[h] = mx; lrun[h] = l; alpha[h] = a;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < DT; ++j) {
            const int d = (int) threadIdx.x + 256 * j;
#pragma unroll
            for (int h = 0; h < kAttGMax; ++h) if (h < G) acc[j][h] *= alpha[h];
            for (int tt = 0; tt < nt; ++tt) {
                const float v = kv_get(KV, p.v_cache + (int64_t) pidx[tt] * p.v_cell + g * hb, d);
#pragma unroll
                for (int h = 0; h < kAttGMax; ++h) if (h < G) acc[j][h] = tlm_fma(sc[tt][h], v, acc[j][h]);
            }
        }
        __syncthreads();
    }
    const size_t po = (size_t) c * p.n_head * DT * S;
#pragma unroll
    for (int j = 0; j < DT; ++j)
#pragma unroll
        for (int h = 0; h < kAttGMax; ++h)
            if (h < G) p.part_o[(po + (size_t) ((g * G + h) * DT + j) * S + split) * 256 + threadIdx.x] = acc[j][h];
    if ((int) threadIdx.x < G * DT) {
        const int h = (int) threadIdx.x / DT;
        p.part_m[po + (size_t) ((g * G + h) * DT + (int) threadIdx.x % DT) * S + split] = mrun[h];
        p.part_l[po + (size_t) ((g * G + h) * DT + (int) threadIdx.x % DT) * S + split] = lrun[h];
    }
    tlm_pdl_trigger();
}

// out = silu(g[c][i]) * u[c][i] as 8-bit blocks [c][P / 32] (Muse Glimmer's feed-forward part). As k_g4_gelu_mul_q.
__global__ void __launch_bounds__(128) k_g4_silu_mul_q(const float * g, const float * pl, int pl_stride, int P, A8g * out, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = step_n(st), per = P / 32;
    const int lane = tlm_lane(), warp = (int) ((blockIdx.x * blockDim.x + threadIdx.x) / TLM_WS), warps = (int) (gridDim.x * blockDim.x / TLM_WS);
    for (int i = warp; i < n * per; i += warps) {
        const int c = i / per, b = i % per;
        a8_put(out + (int64_t) c * per + b, k_silu(g[(int64_t) c * P + 32 * b + lane]) * pl[(int64_t) c * pl_stride + 32 * b + lane]);
    }
}

// Muse Glimmer's prompts read at once: queries and gates, each [c][n_head * hd] side by side in src ([c][2 aw]: q, then the gates), into the layout
// the attention kernels read, head h's query at h * 2 hd and its gate at h * 2 hd + hd. Grid (n_head, n), hd threads.
__global__ void __launch_bounds__(256) k_muse_qg(const float * src, float * qg, int n_head, int hd) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int h = (int) blockIdx.x, d = (int) threadIdx.x;
    const size_t row = (size_t) blockIdx.y * 2 * n_head * hd;
    qg[row + (size_t) h * 2 * hd + d] = src[row + (size_t) h * hd + d];
    qg[row + (size_t) h * 2 * hd + hd + d] = src[row + (size_t) n_head * hd + (size_t) h * hd + d];
}

// logits[c][v] = cap * tanh(scale * logits[c][v] * (1 / cap)) (Muse Glimmer: the logits scaled, then capped). Grid (V / 256 + 1, kWinMax), 256 threads.
// n > 0: that many rows (a prompt read at once), else the step's.
__global__ void __launch_bounds__(256) k_g4_softcap_s(float * lg, int stride, int V, float cap, float scale, const Step * st, int n) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y, i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= (n > 0 ? n : step_n(st)) || i >= V) return;
    float * x = lg + (size_t) c * stride + i;
    const float v = *x * scale;
    *x = cap > 0.0f ? k_tanh(v * (1.0f / cap)) * cap : v;
}

// logits[c][v] = cap * tanh(logits[c][v] * (1 / cap)). Grid (V / 256 + 1, kWinMax), 256 threads.
__global__ void __launch_bounds__(256) k_g4_softcap(float * lg, int stride, int V, float cap, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y, i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= step_n(st) || i >= V) return;
    float * x = lg + (size_t) c * stride + i;
    *x = k_tanh(*x * (1.0f / cap)) * cap;
}

} // namespace g4
} // namespace tlm
