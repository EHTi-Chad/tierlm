// Nemotron 3.5 (GGUF "nemotron_h_moe"): the Mamba-2 mixer's own kernels. The step is the qwen4exp family's; nm_recipe.inc is the order a block runs in. Its latent
// experts, norms and squared relu are NemoChonk's (nc_kernels.cuh), its attention (no rotation) the library's. One source for CUDA, HIP and the emulator.
#pragma once
#include "../nemochonk/nc_kernels.cuh"

namespace tlm {
namespace q4x {

// Per head h (HW channels wide) with the memory M [HW][S], per token:
//   x, B, C = silu(conv(raw) + b);  dt = softplus(raw_dt + bias);  M = M exp(dt A) + dt x B';  o = M C + D x
// B and C belong to the head's group. Then rms_norm(o silu(z)) w over a group's channels, as 8-bit blocks.
// OUT: the window's outputs from the kept memory, and the convolved rows put by (cv). WRITE: the memory kept. The commit (no OUT, the count from n_dev) reads those rows
// and repeats the same operations in the same order, so it leaves the same memory.
constexpr int kNmS = 128, kNmHW = 64, kNmNorm = 8;     // (a group of up to 32 kNmNorm numbers a warp)
struct NmArgs {
    float * state;                                  // [H][HW][S]
    const float * raw; int raw_stride;              // [x H HW | B G S | C G S] before the convolution
    const float * z; int z_stride;                  // [H HW]
    const float * dt; int dt_stride;                // [H]
    const float * conv_w, * conv_b, * conv_state;   // [ch][kc], [ch], [ch][kc - 1] oldest first
    float * conv_next;                              // conv_state, written (WRITE with OUT: a plain step)
    float * cv; int cv_stride;                      // raw's rows after the convolution
    const float * dt_b, * A, * D;                   // [H]
    const float * w;                                // [H HW], the group norms' weights
    float * o; int o_stride;
    A8g * oq; int oq_stride;
    int * cnt;                                      // [G], 0 before and after
    int H, G, kc;
    float eps;
    const int * n_dev;
};
// channel ch of token c after the convolution and SiLU
static __device__ __forceinline__ float nm_conv(const NmArgs & p, int c, int ch) {
    float t = p.conv_b ? p.conv_b[ch] : 0.0f;
    const int k1 = p.kc - 1;
    for (int j = 0; j < p.kc; ++j) {
        const int s = c - k1 + j;
        const float x = s < 0 ? p.conv_state[(size_t) ch * k1 + k1 + s] : p.raw[(size_t) s * p.raw_stride + ch];
        t = tlm_fma(p.conv_w[(size_t) ch * p.kc + j], x, t);
    }
    return k_silu(t);
}
struct NmStage { float x[kWinMax][32], b[kWinMax][kNmS], c[kWinMax][kNmS], dt[kWinMax], eg[kWinMax]; };

template <bool OUT, bool WRITE, int NN = kNmNorm>             // (NN: a warp's 32s of a group in the norm; a group of up to 128 NN numbers)
static __device__ __forceinline__ void nm_run(const NmArgs & p, int h, int by) {
    constexpr int S = kNmS, RW = 8;
    TLM_SHARED NmStage st;
    TLM_SHARED int last;
    const int lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int j0 = by * 32 + wk * RW, per = p.H / p.G, g = h / per, DI = p.H * kNmHW;
    float * M = p.state + (size_t) h * kNmHW * S;
    float m[RW][4];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) m[r][i] = M[(size_t) (j0 + r) * S + 4 * lane + i];
    tlm_pdl_wait();
    int n;
    if (OUT) n = win_n(p.n_dev);
    else n = *p.n_dev < 0 ? 0 : *p.n_dev > kWinMax ? kWinMax : *p.n_dev;
    // every token's inputs first, a warp a token
    for (int c = wk; c < n; c += nw) {
        const int cx = h * kNmHW + by * 32 + lane;
        float * cv = p.cv + (size_t) c * p.cv_stride;
        float x;
        if (OUT) { x = nm_conv(p, c, cx); cv[cx] = x; } else x = cv[cx];
        st.x[c][lane] = x;
        const bool keep = OUT && by == 0 && h % per == 0;       // (the group's first block puts B and C by)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int s = 4 * lane + i, cb = DI + g * S + s, cc = cb + p.G * S;
            const float b = OUT ? nm_conv(p, c, cb) : cv[cb];
            st.b[c][s] = b;
            if (OUT) st.c[c][s] = nm_conv(p, c, cc);
            if (keep) { cv[cb] = b; cv[cc] = st.c[c][s]; }
        }
        if (lane == 0) { const float dt = k_softplus(p.dt[(size_t) c * p.dt_stride + h] + p.dt_b[h]); st.dt[c] = dt; st.eg[c] = k_exp(dt * p.A[h]); }
    }
    __syncthreads();
    for (int c = 0; c < n; ++c) {
        const float eg = st.eg[c], dt = st.dt[c];
        float b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) b[i] = st.b[c][4 * lane + i];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const float dx = dt * st.x[c][wk * RW + r];
#pragma unroll
            for (int i = 0; i < 4; ++i) m[r][i] = tlm_fma(dx, b[i], m[r][i] * eg);
        }
        if (OUT) {
            float q[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) q[i] = st.c[c][4 * lane + i];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                float y = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) y = tlm_fma(m[r][i], q[i], y);
                y = tlm_warp_sum(y);
                if (lane == 0) p.o[(size_t) c * p.o_stride + (size_t) h * kNmHW + j0 + r] = tlm_fma(p.D[h], st.x[c][wk * RW + r], y);
            }
        }
    }
    if (WRITE)
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) M[(size_t) (j0 + r) * S + 4 * lane + i] = m[r][i];
    if (OUT && WRITE)                               // the convolution's inputs of the block's own channels: no other block reads them
        if (wk == 0) gdn_conv_commit_row(p.conv_next, p.raw, p.raw_stride, p.kc, n, h * kNmHW + by * 32 + lane);
    if (OUT) {                                      // the group's last block norms it
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            last = atomicAdd(p.cnt + g, 1) == per * (kNmHW / 32) - 1;
            if (last) p.cnt[g] = 0;
        }
        __syncthreads();
        if (last) {
            __threadfence();
            const int len = per * kNmHW, st4 = 32 * nw;
            TLM_SHARED float part[8];
            for (int c = 0; c < n; ++c) {           // every warp a share of the group, in 32s
                const float * o = p.o + (size_t) c * p.o_stride + (size_t) g * len + lane, * z = p.z + (size_t) c * p.z_stride + (size_t) g * len + lane;
                float y[NN], ss = 0.0f;
#pragma unroll
                for (int k = 0; k < NN; ++k) { const int i = 32 * wk + k * st4; y[k] = i < len ? ((const volatile float *) o)[i] : 0.0f; }
#pragma unroll
                for (int k = 0; k < NN; ++k) { const int i = 32 * wk + k * st4; if (i < len) { y[k] *= k_silu(z[i]); ss = tlm_fma(y[k], y[k], ss); } }
                ss = tlm_warp_sum(ss);
                __syncthreads();
                if (lane == 0) part[wk] = ss;
                __syncthreads();
                ss = 0.0f;
                for (int k = 0; k < nw; ++k) ss += part[k];
                const float sc = k_rsqrt(ss / (float) len + p.eps);
#pragma unroll
                for (int k = 0; k < NN; ++k) {
                    const int i = 32 * wk + k * st4;
                    if (i < len) a8_put(p.oq + (size_t) c * p.oq_stride + ((size_t) g * len + i) / 32, y[k] * sc * (p.w ? p.w[(size_t) g * len + i + lane] : 1.0f));
                }
            }
            if (WRITE)                              // B and C's convolution inputs: every block of the group has read them
                for (int r = (int) threadIdx.x; r < 2 * S; r += (int) blockDim.x)
                    gdn_conv_commit_row(p.conv_next, p.raw, p.raw_stride, p.kc, n, DI + (r < S ? 0 : p.G * S) + g * S + r % S);
        }
    }
}
template <bool WRITE, int NN = kNmNorm>
__global__ void TLM_LB1(128) k_nm_mamba(const NmArgs p) {                      // grid (H, HW / 32), 128 threads
    nm_run<true, WRITE, NN>(p, (int) blockIdx.x, (int) blockIdx.y);
    tlm_pdl_trigger();
}
// a block's output added to the stream, and the next block's norm of it, in one launch: one block of 1,024 threads a token, 4 numbers a thread. Grid (W).
struct NmTurnArgs { float * X; const float * ya, * yb, * w; float * sum, * h; A8g * hq; int E; float eps; const int * n_dev; };
__global__ void __launch_bounds__(1024) k_nm_turn(const NmTurnArgs p) {
    TLM_SHARED float scratch[32];
    const int c = (int) blockIdx.x, tid = (int) threadIdx.x, per = p.E / 1024;
    float x[4], w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { const int j = 1024 * i + tid; x[i] = i < per ? p.X[(size_t) c * p.E + j] : 0.0f; w[i] = i < per ? p.w[j] : 0.0f; }   // (only this launch writes X)
    tlm_pdl_wait();
    tlm_pdl_trigger();
    if (c >= nc_cols(p.n_dev)) return;
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (i < per) {
            const size_t at = (size_t) c * p.E + 1024 * i + tid;
            const float y = p.ya[at] + (p.yb ? p.yb[at] : 0.0f);
            x[i] += y;
            p.X[at] = x[i];
            if (p.sum) p.sum[at] = y;
            ss = tlm_fma(x[i], x[i], ss);
        }
    const float sc = k_rsqrt(block_sum(ss, scratch) / (float) p.E + p.eps);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (i < per) {
            const size_t at = (size_t) c * p.E + 1024 * i + tid;
            const float y = x[i] * sc * w[i];
            p.h[at] = y;
            a8_put(p.hq + at / 32, y);
        }
}
// Every Mamba block's memory and convolution inputs advanced by the kept tokens, in one launch. Grid (H, HW / 32 + 1, blocks).
struct NmCommit { NmArgs g; float * conv_state; int cd; };
__global__ void TLM_LB1(128) k_nm_commit(const NmCommit * table) {
    const NmCommit & L = table[blockIdx.z];
    const NmArgs g = L.g;
    if ((int) blockIdx.y < kNmHW / 32) nm_run<false, true>(g, (int) blockIdx.x, (int) blockIdx.y);
    else {
        tlm_pdl_wait();
        const int a = *g.n_dev < 0 ? 0 : *g.n_dev > kWinMax ? kWinMax : *g.n_dev;
        if (a > 0)
            for (int r = (int) (blockIdx.x * blockDim.x + threadIdx.x); r < L.cd; r += (int) (gridDim.x * blockDim.x))
                gdn_conv_commit_row(L.conv_state, g.raw, g.raw_stride, g.kc, a, r);
    }
    tlm_pdl_trigger();
}

// ---- a whole prompt of N tokens (nm_prefill.inc) ----
// the convolution with its bias, and SiLU: raw -> cv. Grid (ceil(cd / 256), ceil(N / 64)), 256 threads.
__global__ void __launch_bounds__(256) k_nm_pf_conv(const NmArgs p, int N, int cd) {
    tlm_pdl_wait();
    const int ch = (int) (blockIdx.x * blockDim.x + threadIdx.x), c0 = (int) blockIdx.y * 64, c1 = c0 + 64 < N ? c0 + 64 : N;
    if (ch < cd)
        for (int c = c0; c < c1; ++c) p.cv[(size_t) c * p.cv_stride + ch] = nm_conv(p, c, ch);
    tlm_pdl_trigger();
}
// The recurrence over all N tokens in order, 16 at a time through shared memory; the block's 32 channels of the memory stay in registers from the first token to the
// last. A channel's numbers are independent of every other channel's, so the blocks need nothing from each other. Grid (H, HW / 32), 128 threads.
__global__ void TLM_LB1(128) k_nm_pf_scan(const NmArgs p, int N) {
    constexpr int S = kNmS, RW = 8, CH = kWinMax;
    TLM_SHARED NmStage st;
    const int h = (int) blockIdx.x, by = (int) blockIdx.y, lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int j0 = by * 32 + wk * RW, g = h / (p.H / p.G), DI = p.H * kNmHW;
    float * M = p.state + (size_t) h * kNmHW * S;
    float m[RW][4];
    tlm_pdl_wait();
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) m[r][i] = M[(size_t) (j0 + r) * S + 4 * lane + i];
    const float D = p.D[h], A = p.A[h], db = p.dt_b[h];
    for (int c0 = 0; c0 < N; c0 += CH) {
        const int n = N - c0 < CH ? N - c0 : CH;
        __syncthreads();                            // (every warp is done with the 16 before)
        for (int c = wk; c < n; c += nw) {
            const float * cv = p.cv + (size_t) (c0 + c) * p.cv_stride, * b = cv + DI + (size_t) g * S + 4 * lane;
            st.x[c][lane] = cv[h * kNmHW + by * 32 + lane];
            float t[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) { t[i] = b[i]; t[4 + i] = b[(size_t) p.G * S + i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i) { st.b[c][4 * lane + i] = t[i]; st.c[c][4 * lane + i] = t[4 + i]; }
            if (lane == 0) { const float dt = k_softplus(p.dt[(size_t) (c0 + c) * p.dt_stride + h] + db); st.dt[c] = dt; st.eg[c] = k_exp(dt * A); }
        }
        __syncthreads();
        for (int c = 0; c < n; ++c) {
            const float eg = st.eg[c], dt = st.dt[c];
            float b[4], q[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { b[i] = st.b[c][4 * lane + i]; q[i] = st.c[c][4 * lane + i]; }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const float x = st.x[c][wk * RW + r], dx = dt * x;
                float y = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) { m[r][i] = tlm_fma(dx, b[i], m[r][i] * eg); y = tlm_fma(m[r][i], q[i], y); }
                y = tlm_warp_sum(y);
                if (lane == 0) p.o[(size_t) (c0 + c) * p.o_stride + (size_t) h * kNmHW + j0 + r] = tlm_fma(D, x, y);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) M[(size_t) (j0 + r) * S + 4 * lane + i] = m[r][i];
    tlm_pdl_trigger();
}
// rms_norm(o silu(z)) w over each group, as 8-bit blocks: a warp a (token, group). Grid ceil(N G / 4), 128 threads.
__global__ void __launch_bounds__(128) k_nm_pf_norm(const NmArgs p, int N) {
    tlm_pdl_wait();
    const int at = (int) blockIdx.x * 4 + (int) threadIdx.x / TLM_WS, c = at / p.G, g = at % p.G, lane = tlm_lane(), len = p.H / p.G * kNmHW;
    if (at < N * p.G) {
        const float * o = p.o + (size_t) c * p.o_stride + (size_t) g * len + lane, * z = p.z + (size_t) c * p.z_stride + (size_t) g * len + lane;
        float ss = 0.0f;
        for (int i = 0; i < len; i += 32) { const float y = o[i] * k_silu(z[i]); ss = tlm_fma(y, y, ss); }
        const float sc = k_rsqrt(tlm_warp_sum(ss) / (float) len + p.eps);
        for (int i = 0; i < len; i += 32)
            a8_put(p.oq + (size_t) c * p.oq_stride + ((size_t) g * len + i) / 32, o[i] * k_silu(z[i]) * sc * (p.w ? p.w[(size_t) g * len + i + lane] : 1.0f));
    }
    tlm_pdl_trigger();
}

} // namespace q4x
} // namespace tlm
