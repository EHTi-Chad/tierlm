// DeltaNet for a prompt, second version (prefill_gdn2.cuh), on a card beside the first (prefill_gdn.cuh, gdn_tc.cuh). gdn2_gpu.bat OUTDIR
//   1. right? both paths against the plain recurrence worked out on the processor in double (token by token, from the same float inputs),
//      at several prompt lengths, in two segments (the convolution's state handed on), in slices, shared memory poisoned before each kernel.
//      Also: the new norm against the old one, bit for bit.
//   2. times: old and new in turns, Qwen4-35B-A3B's shape (16 key heads, 32 value heads of 128), a layer's 4,096 tokens.
// Made-up numbers. Arguments: [tokens for the timing = 4096] [repeats = 20] [seed = 11]
#include "mma_rows.cuh"
#include "../prefill_gdn2.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>
using namespace tlm;

__global__ void k_poison() { TLM_DYN_SMEM(uint32_t, sm); for (int i = (int) threadIdx.x; i < 96 * 1024 / 4; i += (int) blockDim.x) sm[i] = 0xffffffffu; __syncthreads(); }
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

static const int Hk = 16, Hv = 32, S = kGdnS, CD = 2 * Hk * S + Hv * S, ps = CD + Hv * S, kc = 4, G = Hv / Hk;
static const float EPS = 1e-6f;

struct Host {                                                   // a layer's inputs on the processor
    int N;
    std::vector<float> raw, ba, cw, cs, dt, A, nw, st;
};
static Host make(int N, int seed, bool state0) {
    Host h; h.N = N;
    std::mt19937 rng((unsigned) seed); std::normal_distribution<float> nd;
    std::vector<float> pool(1 << 20); for (float & v : pool) v = nd(rng);
    h.raw.resize((size_t) N * ps); h.ba.resize((size_t) N * 2 * Hv); h.cw.resize((size_t) CD * kc); h.cs.resize((size_t) CD * (kc - 1)); h.dt.resize(Hv); h.A.resize(Hv); h.nw.resize(S); h.st.resize((size_t) Hv * S * S);
    for (size_t i = 0; i < h.raw.size(); ++i) h.raw[i] = pool[(i * 7 + i / 977) & 0xfffff] * (i % ps % 211 == 9 ? 6.0f : 1.0f);      // (some large numbers on purpose)
    for (size_t i = 0; i < h.ba.size(); ++i) h.ba[i] = pool[(i * 13 + 5) & 0xfffff] * 1.5f;
    for (size_t i = 0; i < h.cw.size(); ++i) h.cw[i] = pool[(i * 3 + 17) & 0xfffff] * 0.5f;
    for (size_t i = 0; i < h.cs.size(); ++i) h.cs[i] = pool[(i * 5 + 29) & 0xfffff];
    for (int i = 0; i < Hv; ++i) { h.dt[i] = pool[i + 77]; h.A[i] = i % 8 == 7 ? -4.0f : -0.02f - 0.5f * std::fabs(pool[i + 177]); }   // (one head in 8 forgets fast)
    for (int i = 0; i < S; ++i) h.nw[i] = 1.0f + 0.1f * pool[i + 277];
    for (size_t i = 0; i < h.st.size(); ++i) h.st[i] = state0 ? 0.0f : 0.3f * pool[(i * 11 + 3) & 0xfffff];
    return h;
}
static int kh_of(int iv) { return iv / G; }                     // grouped, as Qwen4 is
// the plain recurrence in double for value head iv: o [N][S], the gated norm's values [N][S], the memory afterwards [S][S] (transposed)
static void exact(const Host & h, int iv, std::vector<double> & o, std::vector<double> & nv, std::vector<double> & M) {
    const int N = h.N, kh = kh_of(iv);
    o.assign((size_t) N * S, 0); nv.assign((size_t) N * S, 0); M.resize((size_t) S * S);
    for (size_t i = 0; i < M.size(); ++i) M[i] = h.st[(size_t) iv * S * S + i];
    auto conv = [&](int t, int cn) {
        double s = 0;
        for (int j = 0; j < kc; ++j) { const int src = t - (kc - 1) + j; s += (double) (src >= 0 ? h.raw[(size_t) src * ps + cn] : h.cs[(size_t) cn * (kc - 1) + (kc - 1 + src)]) * h.cw[(size_t) cn * kc + j]; }
        return s / (1.0 + std::exp(-s));
    };
    std::vector<double> q(S), k(S), v(S);
    for (int t = 0; t < N; ++t) {
        double sq = 0, sk = 0;
        for (int i = 0; i < S; ++i) { q[i] = conv(t, kh * S + i); k[i] = conv(t, (Hk + kh) * S + i); v[i] = conv(t, 2 * Hk * S + iv * S + i); sq += q[i] * q[i]; sk += k[i] * k[i]; }
        const double rq = 1.0 / std::sqrt(sq + EPS), rk = 1.0 / std::sqrt(sk + EPS);
        for (int i = 0; i < S; ++i) { q[i] *= rq; k[i] *= rk; }
        const float * ba = &h.ba[(size_t) t * 2 * Hv];
        const double beta = 1.0 / (1.0 + std::exp(-(double) ba[kh * 2 * G + iv % G]));
        const double x = (double) ba[kh * 2 * G + G + iv % G] + h.dt[iv], g = std::exp((x > 20 ? x : std::log1p(std::exp(x))) * h.A[iv]);
        double ss = 0;
        for (int j = 0; j < S; ++j) {
            double * m = &M[(size_t) j * S], d = 0, y = 0;
            for (int i = 0; i < S; ++i) { m[i] *= g; d += m[i] * k[i]; }
            d = (v[j] - d) * beta;
            for (int i = 0; i < S; ++i) { m[i] += d * k[i]; y += m[i] * q[i]; }
            o[(size_t) t * S + j] = y / std::sqrt((double) S); ss += o[(size_t) t * S + j] * o[(size_t) t * S + j];
        }
        const double rs = 1.0 / std::sqrt(ss / S + EPS);
        for (int j = 0; j < S; ++j) { const double zz = h.raw[(size_t) t * ps + CD + iv * S + j]; nv[(size_t) t * S + j] = o[(size_t) t * S + j] * rs * h.nw[j] / (1.0 + std::exp(-zz)); }
    }
}

struct Dev {                                                    // the same on the card, and both paths' scratch
    int N = 0, sms = 0, l2 = 0, hv_grid = 0;                   // hv_grid: time the scans with this many value heads only (blocks an SM as on a larger card)
    cudaStream_t st = nullptr;
    float * raw = nullptr, * ba, * cw, * cs, * dt, * A, * nw, * state, * cv, * o, * ctl; uint8_t * qk2, * ctl2; A8g * oq;
    std::vector<void *> all;
    template <class T> void up(T *& d, const std::vector<float> & h) { cudaMalloc((void **) &d, h.size() * 4); cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice); all.push_back(d); }
    template <class T> void get(T *& d, size_t bytes) { cudaMalloc((void **) &d, bytes); cudaMemset(d, 0xff, bytes); all.push_back(d); }
    bool load(const Host & h) {
        N = h.N; up(raw, h.raw); up(ba, h.ba); up(cw, h.cw); up(cs, h.cs); up(dt, h.dt); up(A, h.A); up(nw, h.nw); up(state, h.st);
        get(cv, (size_t) N * CD * 4); get(o, (size_t) N * S * Hv * 4); get(ctl, (size_t) Hv * pf_gdn_chunks(N) * kPfGdnCtl * 4);
        get(qk2, gdn2_qk_bytes(Hk, N)); get(ctl2, gdn2_ctl_bytes(Hv, N)); get(oq, (size_t) N * (S * Hv / 32) * sizeof(A8g));
        cudaDeviceSynchronize();
        return cudaGetLastError() == cudaSuccess;
    }
    void reset(const Host & h) { cudaMemcpy(state, h.st.data(), h.st.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(cs, h.cs.data(), h.cs.size() * 4, cudaMemcpyHostToDevice); cudaMemset(o, 0xff, (size_t) N * S * Hv * 4); cudaMemset(oq, 0xff, (size_t) N * (S * Hv / 32) * sizeof(A8g)); }
    void free_() { for (void * p : all) cudaFree(p); all.clear(); }
    void poison() const { k_poison<<<sms * 4, 256, 96 * 1024, st>>>(); }
    // ---- the first version, as record_prefill launches it; a segment [c0, c0 + n). scan: 0 threads, 1 tensor cores in two parts (today's default), 2 f16 alone
    void old_conv(int c0, int n, bool p, bool z = false) const {
        if (p) poison();
        k_pf_gdn_conv<<<dim3((CD + 255) / 256, (n + 63) / 64), 256, 0, st>>>(raw + (size_t) c0 * ps, z ? 0 : ps, n, CD, kc, cw, cs, cv + (size_t) c0 * CD, z ? 0 : CD);
    }
    void old_cst(int c0, int n) const { k_pf_gdn_conv_state<<<dim3((CD + 255) / 256), 256, 0, st>>>(cs, raw + (size_t) c0 * ps, ps, n, CD, kc); }
    void old_unit(int c0, int n, bool p, bool z = false) const { if (p) poison(); k_pf_gdn_unit<<<dim3((n * 2 * Hk + 7) / 8), 256, 0, st>>>(cv + (size_t) c0 * CD, z ? 0 : CD, Hk, n, EPS); }
    PfGdnArgs old_args(int c0, int n, int write, bool z) const {
        PfGdnArgs a; std::memset(&a, 0, sizeof a);
        a.state = state; a.cv = cv + (size_t) c0 * CD; a.cv_stride = z ? 0 : CD; a.ba = ba + (size_t) c0 * 2 * Hv; a.ba_stride = z ? 0 : 2 * Hv; a.dt = dt; a.A = A; a.o = o + (size_t) c0 * S * Hv; a.o_stride = z ? 0 : S * Hv;
        a.ctl = ctl; a.Hk = Hk; a.Hv = Hv; a.grouped = a.ba_khead = 1; a.N = n; a.write_state = write; a.eps = EPS; a.unit = 1;
        return a;
    }
    void old_prep(int c0, int n, bool p, bool z = false) const { if (p) poison(); k_pf_gdn_prep<<<dim3(Hv, pf_gdn_chunks(n)), 128, 0, st>>>(old_args(c0, n, 0, z)); }
    void old_scan(int c0, int n, int scan, int write, bool p, bool z = false, int rb = 0) const {
        if (p) poison();
        if (!rb) rb = gdn_tc_rows(Hv, sms);
        const PfGdnArgs a = old_args(c0, n, write, z);
        if (scan == 0) k_pf_gdn_scan<<<dim3(Hv, S / 32), 128, 0, st>>>(a);
        else if (scan == 1) k_pf_gdn_scan_tc<true><<<dim3(hv_grid ? hv_grid : Hv, S / rb), 4 * rb, gdn_tc_smem(rb), st>>>(a);
        else k_pf_gdn_scan_tc<false><<<dim3(hv_grid ? hv_grid : Hv, S / rb), 4 * rb, gdn_tc_smem(rb), st>>>(a);
    }
    void old_norm(int c0, int n, bool p, bool z = false) const {
        if (p) poison();
        k_pf_gdn_norm<<<dim3(Hv, n), 128, 0, st>>>(o + (size_t) c0 * S * Hv, z ? 0 : S * Hv, raw + (size_t) c0 * ps + CD, z ? 0 : ps, nw, oq + (size_t) c0 * (S * Hv / 32), z ? 0 : S * Hv / 32, 1, EPS);
    }
    void old_seg(int c0, int n, int scan, bool p) const { old_conv(c0, n, p); old_cst(c0, n); old_unit(c0, n, p); old_prep(c0, n, p); old_scan(c0, n, scan, 1, p); old_norm(c0, n, p); }
    // ---- the second version; a segment [c0, c0 + n) in slices of `slice` tokens (0: at once)
    PfGdn2Args new_args(int c0, int t0, int n, int write, bool z) const {
        PfGdn2Args a; std::memset(&a, 0, sizeof a);
        a.state = state; a.raw = raw + (size_t) c0 * ps; a.raw_stride = z ? 0 : ps; a.conv_w = cw; a.conv_state = cs; a.ba = ba + (size_t) c0 * 2 * Hv; a.ba_stride = z ? 0 : 2 * Hv; a.dt = dt; a.A = A;
        a.qk = qk2; a.ctl = ctl2; a.o = o + (size_t) c0 * S * Hv; a.o_stride = z ? 0 : S * Hv; a.Hk = Hk; a.Hv = Hv; a.grouped = a.ba_khead = 1; a.write_state = write; a.t0 = t0; a.n = n; a.eps = EPS;
        return a;
    }
    void new_prep(const PfGdn2Args & a, bool p) const { if (p) poison(); k_pf_gdn2_prep<<<dim3(Hk, gdn2_chunks(a.n)), 256, 0, st>>>(a); }
    void new_scan(const PfGdn2Args & a, bool p, int stages, int rb = 0, bool bulk = true) const {
        if (p) poison();
        if (!rb) rb = gdn2_rows(Hv, sms);
        const dim3 g(hv_grid ? hv_grid : Hv, S / rb);
#define G2_GO(ST_, RB_, BK_) k_pf_gdn2_scan<ST_, RB_, BK_><<<g, 4 * RB_, gdn2_smem(RB_, ST_), st>>>(a)
        if (rb == 32) { if (!bulk) G2_GO(3, 32, false); else if (stages == 2) G2_GO(2, 32, true); else if (stages == 3) G2_GO(3, 32, true); else G2_GO(4, 32, true); }
        else { if (!bulk) G2_GO(3, 64, false); else if (stages == 2) G2_GO(2, 64, true); else if (stages == 3) G2_GO(3, 64, true); else G2_GO(4, 64, true); }
    }
    void new_norm(int c0, int t0, int n, bool p, bool z = false) const {
        if (p) poison();
        k_pf_gdn2_norm<<<(unsigned) (((size_t) n * Hv + 7) / 8), 256, 0, st>>>(o + (size_t) (c0 + t0) * S * Hv, z ? 0 : S * Hv, raw + (size_t) (c0 + t0) * ps + CD, z ? 0 : ps, nw, oq + (size_t) (c0 + t0) * (S * Hv / 32), z ? 0 : S * Hv / 32, 1, EPS, Hv, n);
    }
    void new_seg(int c0, int n, int slice, int stages, bool p, int write = 1, int rb = 0, bool bulk = true) const {
        if (slice <= 0) slice = n;
        for (int t0 = 0; t0 < n; t0 += slice) {
            const PfGdn2Args a = new_args(c0, t0, n - t0 < slice ? n - t0 : slice, write, false);
            new_prep(a, p); new_scan(a, p, stages, rb, bulk); new_norm(c0, t0, a.n, p);
        }
        if (write) old_cst(c0, n);
    }
};

struct Err { double o = 0, o_end = 0, nq = 0, M = 0; bool nan = false; };
// how far a path's o, 8-bit norm and memory are from exact, over the checked heads: sqrt(sum of squared differences / sum of squares)
static Err judge(const Host & h, const Dev & d, const std::vector<int> & heads, const std::vector<std::vector<double>> & eo, const std::vector<std::vector<double>> & en, const std::vector<std::vector<double>> & eM) {
    const int N = h.N;
    std::vector<float> o((size_t) N * S * Hv), M((size_t) Hv * S * S); std::vector<A8g> oq((size_t) N * (S * Hv / 32));
    cudaMemcpy(o.data(), d.o, o.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(M.data(), d.state, M.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(oq.data(), d.oq, oq.size() * sizeof(A8g), cudaMemcpyDeviceToHost);
    double a = 0, b = 0, ae = 0, be = 0, an = 0, bn = 0, am = 0, bm = 0; Err e;
    for (size_t x = 0; x < heads.size(); ++x) {
        const int iv = heads[x];
        for (int t = 0; t < N; ++t)
            for (int j = 0; j < S; ++j) {
                const double r = eo[x][(size_t) t * S + j], y = o[(size_t) t * S * Hv + iv * S + j], df = y - r;
                if (!(y == y)) e.nan = true;
                a += df * df; b += r * r;
                if (t >= N - (N + 9) / 10) { ae += df * df; be += r * r; }
                const A8g & blk = oq[(size_t) t * (S * Hv / 32) + (iv * S + j) / 32];
                const double rn = en[x][(size_t) t * S + j], dn = (double) blk.q[j % 32] * blk.d - rn;
                if (!(blk.d == blk.d)) e.nan = true;
                an += dn * dn; bn += rn * rn;
            }
        for (int i = 0; i < S * S; ++i) { const double r = eM[x][i], df = M[(size_t) iv * S * S + i] - r; if (!(df == df)) e.nan = true; am += df * df; bm += r * r; }
    }
    e.o = std::sqrt(a / b); e.o_end = std::sqrt(ae / be); e.nq = std::sqrt(an / bn); e.M = std::sqrt(am / bm);
    return e;
}

int main(int argc, char ** argv) {
    const int NT = argc > 1 ? atoi(argv[1]) : 4096, reps = argc > 2 ? atoi(argv[2]) : 20, seed = argc > 3 ? atoi(argv[3]) : 11;
    Dev d; CK(cudaStreamCreate(&d.st));
    cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, 0); cudaDeviceGetAttribute(&d.l2, cudaDevAttrL2CacheSize, 0);
    std::printf("card: %d SMs, L2 %d MB. Shape: %d key heads, %d value heads of %d, a token's row %d floats. A new slice by the L2 rule: %d tokens\n", d.sms, d.l2 >> 20, Hk, Hv, S, ps, gdn2_slice(d.l2, Hk, Hv));
    CK(cudaFuncSetAttribute((const void *) k_poison, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    CK(cudaFuncSetAttribute((const void *) k_pf_gdn_scan_tc<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gdn_tc_smem(kGtRowsMax)));
    CK(cudaFuncSetAttribute((const void *) k_pf_gdn_scan_tc<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gdn_tc_smem(kGtRowsMax)));
#define G2_ATTR(ST_, RB_, BK_) CK(cudaFuncSetAttribute((const void *) k_pf_gdn2_scan<ST_, RB_, BK_>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gdn2_smem(RB_, ST_)))
    G2_ATTR(2, 32, true); G2_ATTR(3, 32, true); G2_ATTR(4, 32, true); G2_ATTR(2, 64, true); G2_ATTR(3, 64, true); G2_ATTR(4, 64, true); G2_ATTR(3, 32, false); G2_ATTR(3, 64, false);

    // ---- 1. right? ----
    std::printf("\n1. Against the plain recurrence in double. Distances: sqrt(sum of squared differences / sum of squares). Shared memory poisoned before each kernel.\n");
    std::printf("   columns: o (before the norm), o over the last tenth of the tokens, the 8-bit norm that goes on to the out product, the memory afterwards\n");
    bool bad = false;
    const bool quick = argc > 4;                                // a 4th argument: times only
    struct Case { int n1, n2, slice, st0; };                    // tokens of the first and second segment (the second starts from the first's memory and state), the new path's slice, memory 0 at the start
    const Case cases[] = {{1, 0, 0, 0}, {5, 0, 0, 1}, {16, 0, 0, 0}, {17, 0, 0, 0}, {37, 91, 0, 0}, {250, 0, 0, 0}, {250, 0, 128, 0}, {600, 424, 256, 1}, {NT > 4096 ? 4096 : NT, 0, 0, 1}, {NT > 4096 ? 4096 : NT, 0, 1024, 1}};
    for (const Case & c : cases) {
        if (quick) break;
        const int N = c.n1 + c.n2;
        const Host h = make(N, seed + N, c.st0 != 0);
        if (!d.load(h)) { std::printf("no memory\n"); return 1; }
        std::vector<int> heads; for (int iv = 0; iv < Hv; ++iv) if (N <= 300 || iv == 0 || iv == 7 || iv == 13 || iv == 30) heads.push_back(iv);
        std::vector<std::vector<double>> eo(heads.size()), en(heads.size()), eM(heads.size());
        for (size_t x = 0; x < heads.size(); ++x) exact(h, heads[x], eo[x], en[x], eM[x]);
        std::printf("  %d%s tokens%s, %d heads checked, memory %s at the start\n", c.n1, c.n2 ? (" + " + std::to_string(c.n2)).c_str() : "", c.slice ? (", new path in slices of " + std::to_string(c.slice)).c_str() : "", (int) heads.size(), c.st0 ? "0" : "made up");
        std::vector<A8g> q_old((size_t) N * (S * Hv / 32)), q_new(q_old.size());
        for (int path = 0; path < 6; ++path) {                  // old: threads, two parts, f16 alone; new: 2, 3, 4 stages
            d.reset(h);
            if (path < 3) { d.old_seg(0, c.n1, path, true); if (c.n2) d.old_seg(c.n1, c.n2, path, true); }
            else { const int stg = path == 3 ? 2 : 3; const bool bk = path != 5; d.new_seg(0, c.n1, c.slice, stg, true, 1, path == 4 ? 32 : 0, bk); if (c.n2) d.new_seg(c.n1, c.n2, c.slice, stg, true, 1, path == 4 ? 32 : 0, bk); }
            CK(cudaStreamSynchronize(d.st));
            const Err e = judge(h, d, heads, eo, en, eM);
            static const char * nm[] = {"old, threads", "old, tensor cores, two parts (today)", "old, tensor cores, f16 alone", "NEW, one copy a packet, 2 stages", "NEW, the same, 3 stages, 32 rows", "NEW, 16-byte copies, 3 stages"};
            std::printf("    %-38s o %.2e   end %.2e   8-bit norm %.5f   memory %.2e%s\n", nm[path], e.o, e.o_end, e.nq, e.M, e.nan ? "   NaN!" : "");
            if (e.nan || !(e.o < 5e-3) || !(e.M < 5e-3) || !(e.nq < 0.05)) { bad = true; std::printf("    ^^^ WRONG\n"); }
            if (path == 3) {                                    // the new norm against the old one from the same o: every byte
                cudaMemcpy(q_new.data(), d.oq, q_new.size() * sizeof(A8g), cudaMemcpyDeviceToHost);
                cudaMemset(d.oq, 0xff, q_old.size() * sizeof(A8g)); d.old_norm(0, N, true); CK(cudaStreamSynchronize(d.st));
                cudaMemcpy(q_old.data(), d.oq, q_old.size() * sizeof(A8g), cudaMemcpyDeviceToHost);
                size_t diff = 0; for (size_t i = 0; i < q_old.size(); ++i) if (std::memcmp(&q_old[i], &q_new[i], 44)) ++diff;     // (the 4 bytes of padding aside)
                std::printf("    the new norm against the old one, same o: %zu of %zu blocks differ\n", diff, q_old.size());
#if defined(TLM_G2_EXACT)
                if (diff) bad = true;
#endif
            }
        }
        d.free_();
    }
    std::printf(bad ? "  RESULT: WRONG somewhere above\n" : "  RESULT: all right\n");

    // ---- 2. times ----
    const Host h = make(NT, seed, false);
    if (!d.load(h)) { std::printf("no memory\n"); return 1; }
    auto time = [&](std::function<void()> f) {
        f(); cudaStreamSynchronize(d.st);
        double best = 1e9;
        for (int r = 0; r < 3; ++r) {
            const auto a = std::chrono::steady_clock::now(); for (int i = 0; i < reps; ++i) f(); cudaStreamSynchronize(d.st);
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / reps);
        }
        return best;
    };
    const int rb0 = gdn2_rows(Hv, d.sms), sl = gdn2_slice(d.l2, Hk, Hv);
    d.old_conv(0, NT, false); d.old_unit(0, NT, false); d.old_prep(0, NT, false); d.old_scan(0, NT, 1, 0, false); CK(cudaStreamSynchronize(d.st));     // (real inputs for the later kernels)
    const PfGdn2Args w = d.new_args(0, 0, NT, 0, false), wz = d.new_args(0, 0, NT, 0, true);
    d.new_prep(w, false); CK(cudaStreamSynchronize(d.st));
    std::printf("\n2. Times, %d tokens, one layer, ms (best of 3 rounds of %d); in brackets x30, Qwen4-35B's DeltaNet layers. The memory isn't written back (so every run starts the same).\n", NT, reps);
    struct Row { const char * name; std::function<void()> f, f0; };
    std::vector<Row> rows = {
        {"old conv", [&] { d.old_conv(0, NT, false); }, [&] { d.old_conv(0, NT, false, true); }},
        {"old unit", [&] { d.old_unit(0, NT, false); }, [&] { d.old_unit(0, NT, false, true); }},
        {"old prep", [&] { d.old_prep(0, NT, false); }, [&] { d.old_prep(0, NT, false, true); }},
        {"old scan, two parts (today)", [&] { d.old_scan(0, NT, 1, 0, false); }, [&] { d.old_scan(0, NT, 1, 0, false, true); }},
        {"old scan, f16 alone (GDN_TC=2)", [&] { d.old_scan(0, NT, 2, 0, false); }, [&] { d.old_scan(0, NT, 2, 0, false, true); }},
        {"old norm", [&] { d.old_norm(0, NT, false); }, [&] { d.old_norm(0, NT, false, true); }},
        {"NEW prep (with q, k's conv and norm)", [&] { d.new_prep(w, false); }, [&] { d.new_prep(wz, false); }},
        {"NEW scan (with v's conv), 2 stages", [&] { d.new_scan(w, false, 2); }, [&] { d.new_scan(wz, false, 2); }},
        {"NEW scan, 3 stages", [&] { d.new_scan(w, false, 3); }, [&] { d.new_scan(wz, false, 3); }},
        {"NEW scan, 4 stages", [&] { d.new_scan(w, false, 4); }, [&] { d.new_scan(wz, false, 4); }},
        {"NEW scan, 3 stages, 32 rows a block", [&] { d.new_scan(w, false, 3, 32); }, [&] { d.new_scan(wz, false, 3, 32); }},
        {"NEW scan, 3 stages, 64 rows a block", [&] { d.new_scan(w, false, 3, 64); }, [&] { d.new_scan(wz, false, 3, 64); }},
        {"NEW scan, 16-byte copies, 3 stages", [&] { d.new_scan(w, false, 3, 0, false); }, [&] { d.new_scan(wz, false, 3, 0, false); }},
        {"NEW scan, 16-byte copies, 32 rows", [&] { d.new_scan(w, false, 3, 32, false); }, [&] { d.new_scan(wz, false, 3, 32, false); }},
        {"NEW norm", [&] { d.new_norm(0, 0, NT, false); }, [&] { d.new_norm(0, 0, NT, false, true); }},
    };
    for (int round = 0; round < (quick ? 1 : 2); ++round) {
        std::printf("  round %d (default: %d value rows a block)\n", round + 1, rb0);
        for (Row & r : rows) { const double a = time(r.f), b = time(r.f0); std::printf("    %-40s %.3f [%5.1f]   every token the same row (no memory traffic): %.3f [%5.1f]\n", r.name, a, a * 30, b, b * 30); }
    }
    for (int hg : {16, 8}) {                                    // one 32-row block (4 warps) an SM, as a card with more SMs than blocks has (the 5090: 170 SMs, 128 blocks)
        d.hv_grid = hg;
        std::printf("  the scans alone with %d of the %d value heads (%d blocks of 32 rows on %d SMs), ms; x%d for all heads if every SM ran as few\n", hg, Hv, hg * 4, d.sms, Hv / hg);
        for (int round = 0; round < 2; ++round)
            std::printf("    old, two parts %.3f   old, f16 alone %.3f   new, 2 stages %.3f   3 stages %.3f   4 stages %.3f   16-byte copies %.3f\n", time([&] { d.old_scan(0, NT, 1, 0, false, false, 32); }), time([&] { d.old_scan(0, NT, 2, 0, false, false, 32); }),
                        time([&] { d.new_scan(w, false, 2, 32); }), time([&] { d.new_scan(w, false, 3, 32); }), time([&] { d.new_scan(w, false, 4, 32); }), time([&] { d.new_scan(w, false, 3, 32, false); }));
    }
    d.hv_grid = 0;
    if (quick) return 0;
    std::printf("  the whole layer, old and new in turns (conv .. norm; old: today's default)\n");
    for (int round = 0; round < 3; ++round) {
        const double a = time([&] { d.old_conv(0, NT, false); d.old_unit(0, NT, false); d.old_prep(0, NT, false); d.old_scan(0, NT, 1, 0, false); d.old_norm(0, NT, false); });
        const double a2 = time([&] { d.old_conv(0, NT, false); d.old_unit(0, NT, false); d.old_prep(0, NT, false); d.old_scan(0, NT, 2, 0, false); d.old_norm(0, NT, false); });
        std::printf("    old %.3f [%5.1f]   old with f16 alone %.3f [%5.1f]   new:", a, a * 30, a2, a2 * 30);
        for (int rbk : {32, 64}) for (int stg : {2, 3}) { const double b = time([&] { d.new_seg(0, NT, 0, stg, false, 0, rbk); }); std::printf("  %d rows, %d stages %.3f [%5.1f]", rbk, stg, b, b * 30); }
        for (int slice : {sl, 2048}) { const double b = time([&] { d.new_seg(0, NT, slice, 3, false, 0); }); std::printf("  slices of %d %.3f [%5.1f]", slice, b, b * 30); }
        { const double b = time([&] { d.new_seg(0, NT, 0, 3, false, 0, 0, false); }); std::printf("  16-byte copies %.3f [%5.1f]", b, b * 30); }
        std::printf("\n");
    }
    std::printf("%s\n", cudaGetErrorString(cudaGetLastError()));
    return bad ? 2 : 0;
}
