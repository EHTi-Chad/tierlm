// DeltaNet's middle for a window of 1 to 16 tokens (gdn_mid.cuh) on a card, beside the kernels it stands in for (gdn.cuh). gdnmid_gpu.bat OUTDIR
//   1. right? Qwen4-35B-A3B's shape (16 key heads, 32 value heads of 128), shared memory poisoned before each kernel, every width:
//      a. a check's outputs (the 8-bit blocks), then the commit at several kept counts: the memory and the convolution's state. Old and new, bit for bit;
//      b. the kept tokens alone, one plain step each (the old kernels): the same memory, bit for bit. That is what undo has to give;
//      c. the same with the engine's other layout (beta and alpha apart, silu gate, value head i on key head i % 16);
//      d. a chain of checks of random widths and kept counts, old and new each on their own memory;
//      e. both against the plain recurrence in double; f. three things broken on purpose: the test must notice.
//   2. times: graphs of 30 layers as a check runs them (what writes the inputs, the middle, what reads the outputs), the commit after them; old and new in
//      turns; each layer its own memory, the card's cache emptied before each graph. The same graph without the middle is taken off.
// Made-up numbers. Arguments: [rounds = 60] [seed = 11]
#include "../wgemv_epi.cuh"
#include "../gdn_mid.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
using namespace tlm;

__global__ void k_poison() { TLM_DYN_SMEM(uint32_t, sm); for (int i = (int) threadIdx.x; i < 48 * 1024 / 4; i += (int) blockDim.x) sm[i] = 0xffffffffu; __syncthreads(); }
// stands in for the input product: writes the layer's inputs, lets the next launch in early
__global__ void k_feed(float * d, const float * s, int n) {
    tlm_pdl_wait(); tlm_pdl_trigger();
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n; i += (int) (gridDim.x * blockDim.x)) d[i] = s[i];
}
// stands in for the output product: reads every 8-bit block
__global__ void k_sink(const A8g * q, int n, float * out) {
    tlm_pdl_wait(); tlm_pdl_trigger();
    float s = 0;
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n; i += (int) (gridDim.x * blockDim.x)) s += q[i].d + (float) q[i].q[5];
    if (s == 12345.678f) *out = s;
}
__global__ void k_flush(float * b, size_t n) { for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) b[i] += 1.0f; }

static int bad_calls = 0;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); ++bad_calls; } } while (0)

static const int Hk = 16, Hv = 32, S = kGdnS, CD = 2 * Hk * S + Hv * S, ps = CD + Hv * S, kc = 4, WM = kWinMax, OQ = S * Hv / 32;
static const float EPS = 1e-6f;
static int sms = 0, cc = 0;
static cudaStream_t st = nullptr;
static bool poison_on = false;
template <class... KA, class... A> static void go(void (*k)(KA...), dim3 g, dim3 b, A... a) {
    if (poison_on) k_poison<<<sms * 4, 256, 48 * 1024, st>>>();
    CK(tlm_launch(k, g, b, 0, st, true, cc, static_cast<KA>(a)...));
}
template <class T> static T * dev(size_t n) { T * p = nullptr; CK(cudaMalloc((void **) &p, n * sizeof(T))); CK(cudaMemset(p, 0xff, n * sizeof(T))); return p; }
static float * up(const std::vector<float> & h) { float * p = dev<float>(h.size()); CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T * p, size_t n) { std::vector<T> h(n); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

struct Host { std::vector<float> raw, cv, ba, dt, A, nw, st, cs; };
static Host make(int seed) {
    Host h; std::mt19937 rng((unsigned) seed); std::normal_distribution<float> nd;
    auto fill = [&](std::vector<float> & v, size_t n, float s) { v.resize(n); for (float & x : v) x = nd(rng) * s; };
    fill(h.raw, (size_t) WM * ps, 1.0f); fill(h.cv, (size_t) WM * CD, 1.0f); fill(h.ba, (size_t) WM * 2 * Hv, 1.5f); fill(h.dt, Hv, 1.0f); fill(h.A, Hv, 0.5f);
    fill(h.nw, S, 0.1f); fill(h.st, (size_t) Hv * S * S, 0.3f); fill(h.cs, (size_t) CD * (kc - 1), 1.0f);
    for (size_t i = 0; i < h.raw.size(); i += 211) h.raw[i] *= 6.0f;
    for (float & x : h.cv) x = x / (1.0f + std::exp(-x));                                   // (what the input product leaves: after silu)
    for (int i = 0; i < Hv; ++i) h.A[i] = i % 8 == 7 ? -4.0f : -0.02f - std::fabs(h.A[i]);  // (one head in 8 forgets fast)
    for (float & x : h.nw) x += 1.0f;
    return h;
}
// one way's own copy of a layer: what it writes
struct Side { float * state, * cs, * cv, * o; A8g * oq; int * cnt; };
static float * dt_, * A_, * nw_, * raw_, * ba_;
static int * n_dev, * keep_dev, * one_dev;
static Side side() { Side s; s.state = dev<float>((size_t) Hv * S * S); s.cs = dev<float>((size_t) CD * (kc - 1)); s.cv = dev<float>((size_t) WM * CD); s.o = dev<float>((size_t) WM * S * Hv); s.oq = dev<A8g>((size_t) WM * OQ); s.cnt = dev<int>(Hv); CK(cudaMemset(s.cnt, 0, Hv * 4)); return s; }
static void put(int * d, int v) { CK(cudaDeviceSynchronize()); CK(cudaMemcpy(d, &v, 4, cudaMemcpyHostToDevice)); }
static bool grouped = true;
static GdnArgs args(const Side & s, const int * n, int c0 = 0) {
    GdnArgs a; std::memset(&a, 0, sizeof a);
    a.state = s.state; a.cv = s.cv + (size_t) c0 * CD; a.cv_stride = CD; a.ba = ba_ + (size_t) c0 * 2 * Hv; a.ba_stride = 2 * Hv; a.dt = dt_; a.A = A_; a.o = s.o; a.o_stride = S * Hv;
    a.z = raw_ + (size_t) c0 * ps + CD; a.z_stride = ps; a.norm_w = nw_; a.oq = s.oq; a.oq_stride = OQ; a.cnt = s.cnt; a.sig_gate = grouped ? 1 : 0; a.Hk = Hk; a.Hv = Hv;
    a.grouped = a.ba_khead = grouped ? 1 : 0; a.eps = EPS; a.n_dev = n;
    return a;
}
static GdnCommitLayer commit_row(const Side & s, const int * keep) {
    GdnCommitLayer L; std::memset(&L, 0, sizeof L);
    L.g = args(s, keep); L.conv_state = s.cs; L.raw = raw_; L.raw_stride = ps; L.cd = CD; L.kc = kc; L.acc_dev = keep;
    return L;
}
static GdnCommitLayer * tab;
static void old_window(const Side & s) { go(k_gdn<true, false>, dim3(Hv, 4), dim3(128), args(s, n_dev)); }
static void new_window(const Side & s) { go(k_gdn_one, dim3(Hv), dim3(512), args(s, n_dev)); }
static void commit(const Side & s) { const GdnCommitLayer L = commit_row(s, keep_dev); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(tab, &L, sizeof L, cudaMemcpyHostToDevice)); go(k_gdn_commit_all, dim3(Hv, 5, 1), dim3(128), tab); }
static void old_plain(const Side & s, int c0) {
    go(k_gdn<true, true>, dim3(Hv, 4), dim3(128), args(s, one_dev, c0));
    go(k_gdn_conv_commit, dim3((CD + 255) / 256), dim3(256), s.cs, raw_ + (size_t) c0 * ps, ps, CD, kc, one_dev);
}
static void set(const Side & s, const Host & h, bool mem) {
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(s.cv, h.cv.data(), h.cv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(s.oq, 0xff, (size_t) WM * OQ * sizeof(A8g)));
    if (mem) { CK(cudaMemcpy(s.state, h.st.data(), h.st.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(s.cs, h.cs.data(), h.cs.size() * 4, cudaMemcpyHostToDevice)); }
    CK(cudaDeviceSynchronize());
}
static size_t diff(const void * a, const void * b, size_t bytes) { const uint32_t * x = (const uint32_t *) a, * y = (const uint32_t *) b; size_t d = 0; for (size_t i = 0; i < bytes / 4; ++i) d += x[i] != y[i]; return d; }
static size_t same_mem(const Side & a, const Side & b) {
    const auto x = down(a.state, (size_t) Hv * S * S), y = down(b.state, (size_t) Hv * S * S); const auto u = down(a.cs, (size_t) CD * (kc - 1)), v = down(b.cs, (size_t) CD * (kc - 1));
    return diff(x.data(), y.data(), x.size() * 4) + diff(u.data(), v.data(), u.size() * 4);
}
static size_t same_out(const Side & a, const Side & b, int n) { const auto x = down(a.oq, (size_t) n * OQ), y = down(b.oq, (size_t) n * OQ); return diff(x.data(), y.data(), x.size() * sizeof(A8g)); }

// the plain recurrence in double (grouped layout): the gated norm's values before rounding, the memory after `keep` tokens
static void exact(const Host & h, int n, int keep, std::vector<double> & out, std::vector<double> & mem) {
    out.assign((size_t) n * S * Hv, 0); mem.assign((size_t) Hv * S * S, 0);
    const int R = Hv / Hk;
    for (int iv = 0; iv < Hv; ++iv) {
        const int kh = iv / R; std::vector<double> M(h.st.begin() + (size_t) iv * S * S, h.st.begin() + (size_t) (iv + 1) * S * S), q(S), k(S), o(S);
        if (keep == 0) std::copy(M.begin(), M.end(), mem.begin() + (size_t) iv * S * S);
        for (int c = 0; c < n; ++c) {
            const float * cv = &h.cv[(size_t) c * CD], * ba = &h.ba[(size_t) c * 2 * Hv]; double sq = 0, sk = 0, ss = 0;
            for (int i = 0; i < S; ++i) { q[i] = cv[kh * S + i]; k[i] = cv[(Hk + kh) * S + i]; sq += q[i] * q[i]; sk += k[i] * k[i]; }
            for (int i = 0; i < S; ++i) { q[i] /= std::sqrt(sq + EPS); k[i] /= std::sqrt(sk + EPS); }
            const double be = 1 / (1 + std::exp(-(double) ba[kh * 2 * R + iv % R])), x = (double) ba[kh * 2 * R + R + iv % R] + h.dt[iv], g = std::exp(std::log1p(std::exp(x)) * h.A[iv]);
            for (int j = 0; j < S; ++j) {
                double d = 0, y = 0; double * m = &M[(size_t) j * S];
                for (int i = 0; i < S; ++i) { m[i] *= g; d += m[i] * k[i]; }
                d = (cv[2 * Hk * S + iv * S + j] - d) * be;
                for (int i = 0; i < S; ++i) { m[i] += d * k[i]; y += m[i] * q[i]; }
                o[j] = y / std::sqrt((double) S); ss += o[j] * o[j];
            }
            for (int j = 0; j < S; ++j) out[((size_t) c * Hv + iv) * S + j] = o[j] / std::sqrt(ss / S + EPS) * h.nw[j] / (1 + std::exp(-(double) h.raw[(size_t) c * ps + CD + iv * S + j]));
            if (c + 1 == keep) std::copy(M.begin(), M.end(), mem.begin() + (size_t) iv * S * S);
        }
    }
}
static double rel_err(const std::vector<double> & t, const std::function<double(size_t)> & f) { double e = 0, s = 0; for (size_t i = 0; i < t.size(); ++i) { const double d = f(i) - t[i]; e += d * d; s += t[i] * t[i]; } return std::sqrt(e / s); }

static int correct(int seed) {
    poison_on = true;
    int fails = 0; size_t runs = 0;
    for (int layout = 0; layout < 2; ++layout) {
        grouped = layout == 0;
        const Host h = make(seed + layout);
        dt_ = up(h.dt); A_ = up(h.A); nw_ = up(h.nw); raw_ = up(h.raw); ba_ = up(h.ba);
        const Side a = side(), b = side(), p = side();
        for (int n = 1; n <= WM; ++n) {
            int ks[5] = {0, 1, n / 2, n - 1, n};
            for (int ki = 0; ki < 5; ++ki) {
                const int keep = ks[ki]; bool dup = false; for (int j = 0; j < ki; ++j) dup = dup || ks[j] == keep; if (dup) continue;
                put(n_dev, n); put(keep_dev, keep); set(a, h, true); set(b, h, true); set(p, h, true);
                old_window(a); new_window(b);
                const size_t dout = same_out(a, b, n), dread = same_mem(a, b);      // (a window writes no memory)
                commit(a); commit(b);
                const size_t dmem = same_mem(a, b);
                for (int c = 0; c < keep; ++c) old_plain(p, c);
                const size_t dundo = same_mem(p, b);
                ++runs;
                if (dout || dread || dmem || dundo) { ++fails; std::printf("  layout %d, %d tokens, %d kept: numbers that differ: outputs %zu, memory before the commit %zu, after %zu, against plain steps %zu\n", layout, n, keep, dout, dread, dmem, dundo); }
            }
        }
        std::printf("bit for bit, layout %s: %zu cases so far, %d wrong\n", grouped ? "Qwen4 (grouped, sigmoid)" : "the other (i mod 16, silu)", runs, fails);
        // the chain
        std::mt19937 rng((unsigned) seed + 5); set(a, h, true); set(b, h, true); size_t dc = 0; int kept = 0;
        for (int r = 0; r < 60; ++r) {
            const Host hr = [&] { Host x = h; std::shuffle(x.cv.begin(), x.cv.end(), rng); std::shuffle(x.ba.begin(), x.ba.end(), rng); return x; }();
            const int n = 1 + (int) (rng() % WM), keep = (int) (rng() % (n + 1));
            CK(cudaDeviceSynchronize()); CK(cudaMemcpy(ba_, hr.ba.data(), hr.ba.size() * 4, cudaMemcpyHostToDevice));
            put(n_dev, n); put(keep_dev, keep); set(a, hr, false); set(b, hr, false);
            old_window(a); new_window(b); dc += same_out(a, b, n); commit(a); commit(b); dc += same_mem(a, b); kept += keep;
        }
        std::printf("  a chain of 60 checks, %d tokens kept: %zu numbers differ\n", kept, dc); fails += dc != 0;
        CK(cudaMemcpy(ba_, h.ba.data(), h.ba.size() * 4, cudaMemcpyHostToDevice));
        if (grouped) {
            std::vector<double> eo, em; exact(h, 8, 5, eo, em); put(n_dev, 8); put(keep_dev, 5);
            for (int way = 0; way < 2; ++way) {
                const Side & s = way ? b : a; set(s, h, true); if (way) { new_window(s); } else old_window(s);
                const auto oq = down(s.oq, (size_t) 8 * OQ); commit(s); const auto m = down(s.state, (size_t) Hv * S * S);
                std::printf("  against double, 8 tokens, 5 kept, %s: outputs %.3e (8-bit rounding included), memory %.3e\n", way ? "new" : "old", rel_err(eo, [&](size_t i) { return (double) oq[i / 32].q[i % 32] * oq[i / 32].d; }), rel_err(em, [&](size_t i) { return (double) m[i]; }));
            }
            // broken on purpose
            int seen = 0; put(n_dev, 8);
            auto pair = [&] { put(keep_dev, 5); set(a, h, true); set(b, h, true); old_window(a); new_window(b); };
            auto nudge = [&](float * at) { CK(cudaDeviceSynchronize()); float x; CK(cudaMemcpy(&x, at, 4, cudaMemcpyDeviceToHost)); x = std::nextafter(x, 1e9f); CK(cudaMemcpy(at, &x, 4, cudaMemcpyHostToDevice)); };
            pair(); commit(a); put(keep_dev, 4); commit(b); seen += same_mem(a, b) != 0;
            pair(); nudge(b.state + 5 * S * S + 77); commit(a); commit(b); seen += same_mem(a, b) != 0;
            pair(); commit(a); commit(b); { nudge(b.cv + 2 * CD + 2 * Hk * S + 5 * S + 77); set(a, h, true); const auto keep_oq = down(b.oq, (size_t) 8 * OQ); CK(cudaMemcpy(b.state, h.st.data(), h.st.size() * 4, cudaMemcpyHostToDevice)); nudge(b.state + 5 * S * S + 77); nudge(b.state + 5 * S * S + 77); float big = 3.0f; CK(cudaMemcpy(b.cv + 2 * CD + 2 * Hk * S + 5 * S + 77, &big, 4, cudaMemcpyHostToDevice)); new_window(b); const auto now = down(b.oq, (size_t) 8 * OQ); size_t early = diff(keep_oq.data(), now.data(), (size_t) 2 * OQ * sizeof(A8g)), late = diff(keep_oq.data() + 2 * OQ, now.data() + 2 * OQ, (size_t) 6 * OQ * sizeof(A8g)); seen += early == 0 && late != 0; }
            std::printf("  broken on purpose (a token too few kept; one number of the memory off by its last bit; one number of token 2 wrong: tokens 0 and 1 the same, later ones not): noticed %d of 3\n", seen); fails += seen != 3;
        }
    }
    poison_on = false;
    return fails;
}

struct Stat { double med, lo, hi; };
static Stat stat(std::vector<double> v) { std::sort(v.begin(), v.end()); return {v[v.size() / 2], v[v.size() / 10], v[v.size() * 9 / 10]}; }
static void times(int rounds, int seed) {
    grouped = true;
    const int NL = 30; const Host h = make(seed);
    dt_ = up(h.dt); A_ = up(h.A); nw_ = up(h.nw); ba_ = up(h.ba);
    float * raw_src = up(h.raw), * cv_src = up(h.cv); raw_ = dev<float>(h.raw.size());
    std::vector<Side> L((size_t) NL); std::vector<float *> raws((size_t) NL);
    std::vector<GdnCommitLayer> to((size_t) NL);
    for (int i = 0; i < NL; ++i) {
        L[i] = side(); set(L[i], h, true); raws[i] = up(h.raw); raw_ = raws[i];
        to[i] = commit_row(L[i], keep_dev);
    }
    GdnCommitLayer * dto = dev<GdnCommitLayer>(NL); float * junk = dev<float>(4);
    CK(cudaMemcpy(dto, to.data(), sizeof(to[0]) * NL, cudaMemcpyHostToDevice));
    const size_t fl = (size_t) 160 << 18; float * big = dev<float>(fl); CK(cudaMemset(big, 0, fl * 4));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    // kind: 0 without the middle, 1 old (the default), 2 new, 3 old with TIERLM_Q4X_GDN=1, 4 old with TIERLM_Q4X_GDN=2 and TIERLM_Q4X_GROUP=4; 6 the commit alone
    auto graph = [&](int kind, int n) {
        cudaGraph_t g; cudaGraphExec_t gx; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        for (int i = 0; i < NL && kind != 6; ++i) {
            raw_ = raws[i];
            go(k_feed, dim3(64), dim3(256), raws[i], raw_src, n * ps);
            go(k_feed, dim3(64), dim3(256), L[i].cv, cv_src, n * CD);
            if (kind == 1 || kind == 3 || kind == 4) {
                GdnArgs a = args(L[i], n_dev); a.gdn_v = kind == 1 ? 0 : kind - 2; a.early = kind == 4;
                go(k_gdn<true, false>, dim3(Hv, 4), dim3(128), a);
            }
            if (kind == 2) new_window(L[i]);
            go(k_sink, dim3(16), dim3(128), L[i].oq, n * OQ, junk);
        }
        if (kind == 6) go(k_gdn_commit_all, dim3(Hv, 5, NL), dim3(128), dto);
        CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiateWithFlags(&gx, g, 0)); CK(cudaGraphDestroy(g)); return gx;
    };
    auto run = [&](cudaGraphExec_t gx) {
        k_flush<<<sms * 8, 256, 0, st>>>(big, fl); CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(gx, st)); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1)); return (double) ms;
    };
    std::printf("times, ms for 30 layers: median [10%%, 90%%] of %d, the ways in turns; the graph without the middle taken off (column 'without')\n", rounds);
    std::printf(" tokens | old, as it is          new                    less    | old, GDN=1             old, GDN=2 GROUP=4     | without  commit\n");
    for (int n : {2, 3, 4, 5, 6, 7, 8, 12, 16}) {
        put(n_dev, n); put(keep_dev, (n * 5 + 7) / 8);
        std::vector<int> kinds = {0, 1, 2, 3, 4, 6};
        std::vector<cudaGraphExec_t> g(7); for (int k : kinds) g[k] = graph(k, n);
        std::vector<double> v[7];
        for (int r = -5; r < rounds; ++r) {
            double t[7] = {};
            for (size_t i = 0; i < kinds.size(); ++i) { const int k = kinds[(i + (size_t) (r + 5)) % kinds.size()]; t[k] = run(g[k]); }
            if (r >= 0) for (int k : kinds) v[k].push_back(k == 0 || k == 6 ? t[k] : t[k] - t[0]);
        }
        auto P = [&](int k) { const Stat x = stat(v[k]); char b[64]; std::snprintf(b, sizeof b, "%.3f [%.3f, %.3f]", x.med, x.lo, x.hi); return std::string(b); };
        const Stat a = stat(v[1]), b = stat(v[2]);
        std::printf("   %2d   | %s   %s   %6.3f  | %s   %s   | %.3f    %.3f\n", n, P(1).c_str(), P(2).c_str(), a.med - b.med, P(3).c_str(), P(4).c_str(), stat(v[0]).med, stat(v[6]).med);
        for (int k : kinds) CK(cudaGraphExecDestroy(g[k]));
    }
}
int main(int argc, char ** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 60, seed = argc > 2 ? std::atoi(argv[2]) : 11;
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); sms = pr.multiProcessorCount; cc = pr.major;
    std::printf("%s, %d SMs, seed %d\n", pr.name, sms, seed);
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    n_dev = dev<int>(1); keep_dev = dev<int>(1); one_dev = dev<int>(1); put(one_dev, 1); tab = dev<GdnCommitLayer>(1);
    const int f = correct(seed);
    std::printf(f || bad_calls ? "WRONG: %d cases, %d failed calls\n" : "right: every case the same to the last bit\n", f, bad_calls);
    if (rounds > 0) times(rounds, seed);
    if (bad_calls) std::printf("%d failed calls\n", bad_calls);
    return f || bad_calls ? 1 : 0;
}
