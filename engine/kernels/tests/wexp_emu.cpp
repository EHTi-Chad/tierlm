// The grouped experts on the int8 tensor cores (wexp_tc.cuh) in host emulation:
//   1. a token's outputs (its activations a pick, the combined output added into the copies or stored) are bit-identical
//      at every window width 1..16, with heavy expert sharing, a pick routed to the shared expert (-1) and one run
//      elsewhere (-2);
//   2. accuracy against a double reference of the same 8-bit inputs: the down product's sums (fed the same activations)
//      relative to the sum of |products|, and the gate/up outputs before their 8-bit rounding, next to tier P's.
//
//     wexp_emu FIXTURE_DIR
#define TLM_HOST_EMU 1
#define TLM_XC_POISON 1          // the warps' tiles start as garbage, as on a card (the emulator's static shared arrays start at 0)
#include "../glue.h"
#include "../wexp_tc.cuh"
#include "fixtures.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace tlm;

static std::vector<float> randv(size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 r(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float & x : v) x = nd(r);
    return v;
}
struct Mat { int type = 0, rows = 0, k = 0; int64_t rb = 0; std::vector<uint8_t> raw; };
static Mat cut(const fx::Fixture & f, int rows, int k, unsigned seed) {
    const TypeInfo ti = qtype_info(f.type);
    Mat m;
    m.type = f.type; m.rows = rows; m.k = k; m.rb = (int64_t) k / ti.blk * ti.bytes;
    m.raw.resize((size_t) rows * m.rb);
    const int fb = f.cols / ti.blk, need = k / ti.blk;
    std::mt19937 r(seed);
    for (int row = 0; row < rows; ++row)
        for (int b = 0; b < need; ++b) {
            int src = (int) (r() % (unsigned) (f.rows * fb));
            for (int t = 0; t < f.rows * fb && !f.row_finite(src / fb); ++t) src = (src + 1) % (f.rows * fb);
            std::memcpy(&m.raw[(size_t) row * m.rb + (size_t) ti.bytes * b], &f.raw[(size_t) (src / fb) * f.row_bytes() + (size_t) ti.bytes * (src % fb)], ti.bytes);
        }
    return m;
}
// row . x in double (x: 8-bit blocks), and the sum of |products|
static double ref_dot(const Mat & m, int row, const A8g * x, double & mag) {
    double s = 0;
    mag = 0;
    const uint8_t * r = &m.raw[(size_t) row * m.rb];
    const int blk = qtype_info(m.type).blk, bytes = qtype_info(m.type).bytes;
    for (int i = 0; i < m.k; ++i) {
        const double w = deq(m.type, r + (size_t) (i / blk) * bytes, i % blk);
        const double p = w * ((double) x[i / 32].q[i % 32] * x[i / 32].d);
        s += p; mag += std::fabs(p);
    }
    return s;
}

static bool run_type(const fx::Fixture & f) {
    const int K = 512, F = 256, E = 128, NEXP = 12, TOPK = 4, HC = 2;
    const Mat g = cut(f, NEXP * F, K, 11), u = cut(f, NEXP * F, K, 12), d = cut(f, NEXP * E, F, 13);
    const Mat sg_ = cut(f, F, K, 14), su_ = cut(f, F, K, 15), sd_ = cut(f, E, F, 16);
    std::mt19937 rng(77);
    std::vector<int> sel((size_t) kWinMax * TOPK);
    std::vector<float> wsel(sel.size());
    for (int c = 0; c < kWinMax; ++c) {
        std::vector<int> pool(NEXP);
        for (int e = 0; e < NEXP; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < TOPK; ++j) { sel[(size_t) c * TOPK + j] = pool[j]; wsel[(size_t) c * TOPK + j] = 0.1f + 0.2f * j; }
    }
    sel[5] = -1;
    sel[22] = -2;
    const auto scg = randv(NEXP, 61, 0.2f), scu = randv(NEXP, 62, 0.2f), scd = randv(NEXP, 63, 0.2f), sgv = randv(kWinMax, 64);
    const auto inj = randv((size_t) kWinMax * HC, 66), X0 = randv((size_t) kWinMax * HC * E, 65);
    std::vector<A8g> xa;
    for (int c = 0; c < kWinMax; ++c) {
        const auto v = randv(K, 400 + c);
        for (int b = 0; b < K / 32; ++b) { A8g a; a8_quant(&v[32 * b], &a); xa.push_back(a); }
    }
    const int FB = F / 32;
    struct Out { std::vector<A8g> act; std::vector<float> X, y, yd; std::vector<int> cnt; };
    auto run = [&](int n, bool tc, int mode, const std::vector<A8g> * act_in) {
        Out o;
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        o.act.assign((size_t) kWinMax * (TOPK + 1) * FB, z);
        o.X = X0; o.y.assign((size_t) kWinMax * E, -3); o.yd.assign((size_t) kWinMax * (TOPK + 1) * E, 0); o.cnt.assign(E / 32, 0);
        ExpGuArgs a{};
        a.g = g.raw.data(); a.g_row_bytes = g.rb; a.g_exp_bytes = g.rb * F;
        a.u = u.raw.data(); a.u_row_bytes = u.rb; a.u_exp_bytes = u.rb * F;
        a.shg = sg_.raw.data(); a.shu = su_.raw.data(); a.sh_row_bytes = sg_.rb; a.sh_sc_g = 0.5f; a.sh_sc_u = 0.7f;
        a.F = F; a.K = K; a.sc_g = scg.data(); a.sc_u = scu.data(); a.topk = TOPK; a.nmax = kWinMax; a.sel = sel.data();
        a.x = xa.data(); a.x_stride = K / 32; a.act = o.act.data(); a.n_dev = &n;
        ExpDownArgs b{};
        b.d = d.raw.data(); b.row_bytes = d.rb; b.exp_bytes = d.rb * E; b.E = E; b.F = F;
        b.shd = sd_.raw.data(); b.sh_row_bytes = sd_.rb; b.sh_sc = 0.9f;
        b.sc = scd.data(); b.topk = TOPK; b.nmax = kWinMax; b.sel = sel.data(); b.wsel = wsel.data(); b.sg = mode ? nullptr : sgv.data();
        b.act = act_in ? act_in->data() : o.act.data(); b.yd = o.yd.data(); b.cnt = o.cnt.data(); b.n_dev = &n;
        if (mode == 0) { b.X = o.X.data(); b.X_stride = HC * E; b.inj = inj.data(); b.inj_stride = HC; b.HC = HC; }
        else { b.y = o.y.data(); b.y_stride = E; }
        if (tc) {
            if (!wexp_emu(f.type, a, b)) { std::printf("FAIL: wexp_ok refused %s\n", f.name.c_str()); std::exit(1); }
            if (act_in) { o.act = *act_in; }
        } else {
            exp_gate_up_emu(f.type, a);
            exp_down_emu(f.type, b);
        }
        return o;
    };
    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        const Out t16 = run(kWinMax, true, mode, nullptr);
        long same = 0, total = 0;
        for (int n = 1; n < kWinMax; ++n) {
            const Out t = run(n, true, mode, nullptr);
            for (int c = 0; c < n; ++c) {
                total += (TOPK + 1) * FB;
                same += std::memcmp(&t.act[(size_t) c * (TOPK + 1) * FB], &t16.act[(size_t) c * (TOPK + 1) * FB], sizeof(A8g) * (TOPK + 1) * FB) == 0 ? (TOPK + 1) * FB : 0;
                const std::vector<float> & v = mode ? t.y : t.X, & w = mode ? t16.y : t16.X;
                const int per = mode ? E : HC * E;
                for (int i = 0; i < per; ++i) { ++total; same += std::memcmp(&v[(size_t) c * per + i], &w[(size_t) c * per + i], 4) == 0; }
            }
            for (int c = n; c < kWinMax; ++c) {          // later columns untouched
                const int per = mode ? E : HC * E;
                for (int i = 0; i < per; ++i) {
                    const float want = mode ? -3.0f : X0[(size_t) c * per + i];
                    ++total; same += std::memcmp(&(mode ? t.y : t.X)[(size_t) c * per + i], &want, 4) == 0;
                }
            }
            for (int x : t.cnt) { ++total; same += x == 0; }
        }
        std::printf("%-6s %s widths 1..15 vs 16: %ld / %ld outputs bit-identical\n", f.name.c_str(), mode ? "store " : "inject", same, total);
        ok = ok && same == total;
    }
    // accuracy: down fed tier P's activations (both kernels), against double; gate/up before rounding against double
    const Out p16 = run(kWinMax, false, 1, nullptr);
    const Out tdown = run(kWinMax, true, 1, &p16.act);
    double et = 0, ep = 0;
    for (int c = 0; c < kWinMax; ++c)
        for (int j = 0; j <= TOPK; ++j) {
            const int e = j < TOPK ? sel[(size_t) c * TOPK + j] : -1;
            if (e < -1 || (j < TOPK && e == -1 && false)) continue;
            const bool shared = e < 0;
            const A8g * act = &p16.act[((size_t) c * (TOPK + 1) + j) * FB];
            for (int r = 0; r < E; ++r) {
                Mat one;                                   // (the row of the right matrix)
                const Mat & dm = shared ? sd_ : d;
                const int row = shared ? r : e * E + r;
                double mag;
                const double ref = ref_dot(dm, row, act, mag) * (shared ? 0.9 : scd[e]);
                const double sc = std::fabs(shared ? 0.9 : scd[e]) * mag + 1e-30;
                const size_t at = ((size_t) c * (TOPK + 1) + j) * E + r;
                et = std::max(et, std::fabs(tdown.yd[at] - ref) / sc);
                ep = std::max(ep, std::fabs(p16.yd[at] - ref) / sc);
            }
        }
    std::printf("%-6s down vs double (same activations), worst / sum|products|: tensor cores %.2e, tier P %.2e\n", f.name.c_str(), et, ep);
    ok = ok && et < 4e-6;
    // gate/up: the activations after 8-bit rounding, in units of each block's step, against the double reference
    const Out t16 = run(kWinMax, true, 1, nullptr);
    double gt = 0, gp = 0;
    long flips = 0, cnt = 0;
    for (int c = 0; c < kWinMax; ++c)
        for (int j = 0; j <= TOPK; ++j) {
            const int e = j < TOPK ? sel[(size_t) c * TOPK + j] : -1;
            if (e < -1) continue;
            const bool shared = e < 0;
            std::vector<float> ref(F);
            for (int r = 0; r < F; ++r) {
                double mg, mu;
                const double gv = ref_dot(shared ? sg_ : g, shared ? r : e * F + r, &xa[(size_t) c * K / 32], mg) * (shared ? 0.5 : scg[e]);
                const double uv = ref_dot(shared ? su_ : u, shared ? r : e * F + r, &xa[(size_t) c * K / 32], mu) * (shared ? 0.7 : scu[e]);
                ref[r] = (float) (gv / (1.0 + std::exp(-gv)) * uv);
            }
            for (int b = 0; b < FB; ++b) {
                const A8g & at = t16.act[((size_t) c * (TOPK + 1) + j) * FB + b], & ap = p16.act[((size_t) c * (TOPK + 1) + j) * FB + b];
                for (int i = 0; i < 32; ++i) {
                    const double step = std::max((double) at.d, 1e-30);
                    gt = std::max(gt, std::fabs(at.q[i] * at.d - ref[32 * b + i]) / step);
                    gp = std::max(gp, std::fabs(ap.q[i] * ap.d - ref[32 * b + i]) / std::max((double) ap.d, 1e-30));
                    ++cnt; flips += at.q[i] != ap.q[i];
                }
            }
        }
    std::printf("%-6s gate/up activations vs double, worst in 8-bit steps: tensor cores %.3f, tier P %.3f; codes differing from P %ld / %ld\n",
                f.name.c_str(), gt, gp, flips, cnt);
    ok = ok && gt < 0.5 + 1e-3;
    return ok;
}

// routed NVFP4 on the tensor cores + the shared expert in Q8_0 by tier P, one launch pair (k_exp_*_tc_mx)
static bool run_mx(const fx::Fixture & fr, const fx::Fixture & fs, int K = 512, int F = 256, int E = 128, int NEXP = 12, int TOPK = 4, int NMAXW = kWinMax) {
    const int HC = 2, FB = F / 32;
    const Mat g = cut(fr, NEXP * F, K, 11), u = cut(fr, NEXP * F, K, 12), d = cut(fr, NEXP * E, F, 13);
    const Mat sg_ = cut(fs, F, K, 14), su_ = cut(fs, F, K, 15), sd_ = cut(fs, E, F, 16);
    std::mt19937 rng(78);
    std::vector<int> sel((size_t) kWinMax * TOPK);
    std::vector<float> wsel(sel.size());
    for (int c = 0; c < kWinMax; ++c) {
        std::vector<int> pool(NEXP);
        for (int e = 0; e < NEXP; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < TOPK; ++j) { sel[(size_t) c * TOPK + j] = pool[j]; wsel[(size_t) c * TOPK + j] = 0.1f + 0.2f * j; }
    }
    const auto scg = randv(NEXP, 61, 0.2f), scu = randv(NEXP, 62, 0.2f), scd = randv(NEXP, 63, 0.2f), sgv = randv(kWinMax, 64);
    const auto inj = randv((size_t) kWinMax * HC, 66), X0 = randv((size_t) kWinMax * HC * E, 65);
    std::vector<A8g> xa;
    for (int c = 0; c < kWinMax; ++c) { const auto v = randv(K, 400 + c); for (int b = 0; b < K / 32; ++b) { A8g a; a8_quant(&v[32 * b], &a); xa.push_back(a); } }
    struct Out { std::vector<A8g> act; std::vector<float> X; };
    auto run = [&](int n, bool tc) {
        Out o;
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        o.act.assign((size_t) kWinMax * (TOPK + 1) * FB, z);
        o.X = X0;
        std::vector<float> yd((size_t) kWinMax * (TOPK + 1) * E, 0);
        std::vector<int> cnt(E / 32, 0);
        ExpGuArgs a{};
        a.g = g.raw.data(); a.g_row_bytes = g.rb; a.g_exp_bytes = g.rb * F; a.u = u.raw.data(); a.u_row_bytes = u.rb; a.u_exp_bytes = u.rb * F;
        a.shg = sg_.raw.data(); a.shu = su_.raw.data(); a.sh_row_bytes = sg_.rb; a.sh_sc_g = 0.5f; a.sh_sc_u = 0.7f;
        a.F = F; a.K = K; a.sc_g = scg.data(); a.sc_u = scu.data(); a.topk = TOPK; a.nmax = kWinMax; a.sel = sel.data();
        a.x = xa.data(); a.x_stride = K / 32; a.act = o.act.data(); a.n_dev = &n;
        ExpDownArgs b{};
        b.d = d.raw.data(); b.row_bytes = d.rb; b.exp_bytes = d.rb * E; b.E = E; b.F = F; b.shd = sd_.raw.data(); b.sh_row_bytes = sd_.rb; b.sh_sc = 0.9f;
        b.sc = scd.data(); b.topk = TOPK; b.nmax = kWinMax; b.sel = sel.data(); b.wsel = wsel.data(); b.sg = sgv.data();
        b.act = o.act.data(); b.yd = yd.data(); b.cnt = cnt.data(); b.n_dev = &n;
        b.X = o.X.data(); b.X_stride = HC * E; b.inj = inj.data(); b.inj_stride = HC; b.HC = HC;
        std::vector<int> plan(router_plan_ints(TOPK), -9);      // the router's plan, as qwen4exp runs it
        if (tc) {
            tlm_emu::launch(tlm_emu::dim(1), tlm_emu::dim(128), 0, [&] { k_expert_plan(sel.data(), TOPK, &n, plan.data()); });
            a.plan = plan.data(); b.plan = plan.data();
        }
        if (tc) { if (!wexp_mx_emu<T_NVFP4, T_Q8_0>(a, b)) { std::printf("FAIL: wexp_ok_mx refused\n"); std::exit(1); } }
        else exp_mx_emu<T_NVFP4, T_Q8_0>(a, b, false);
        return o;
    };
    const Out t16 = run(NMAXW, true), p16 = run(NMAXW, false);
    long same = 0, total = 0;
    for (int n = 1; n < NMAXW; ++n) {
        const Out t = run(n, true);
        for (int c = 0; c < n; ++c) {
            total += 1; same += std::memcmp(&t.act[(size_t) c * (TOPK + 1) * FB], &t16.act[(size_t) c * (TOPK + 1) * FB], sizeof(A8g) * (TOPK + 1) * FB) == 0;
            total += 1; same += std::memcmp(&t.X[(size_t) c * HC * E], &t16.X[(size_t) c * HC * E], 4 * HC * E) == 0;
        }
    }
    long sh_same = 0, sh_total = 0, codes = 0, diff = 0;
    double xe = 0, xm = 0;
    for (int c = 0; c < NMAXW; ++c) {
        sh_total++;
        sh_same += std::memcmp(&t16.act[((size_t) c * (TOPK + 1) + TOPK) * FB], &p16.act[((size_t) c * (TOPK + 1) + TOPK) * FB], sizeof(A8g) * FB) == 0;
        for (int j = 0; j < TOPK; ++j)
            for (int b = 0; b < FB; ++b)
                for (int i = 0; i < 32; ++i) { ++codes; diff += t16.act[((size_t) c * (TOPK + 1) + j) * FB + b].q[i] != p16.act[((size_t) c * (TOPK + 1) + j) * FB + b].q[i]; }
        for (int i = 0; i < HC * E; ++i) { xe = std::max(xe, (double) std::fabs(t16.X[(size_t) c * HC * E + i] - p16.X[(size_t) c * HC * E + i])); xm = std::max(xm, (double) std::fabs(p16.X[(size_t) c * HC * E + i] - X0[(size_t) c * HC * E + i])); }
    }
    std::printf("mx K=%d F=%d E=%d: widths", K, F, E); std::printf(" 1..15 vs 16: %ld / %ld token rows bit-identical; shared slot = tier P's bits %ld / %ld; routed codes differing from P %ld / %ld; "
                "output vs P worst %.2e of the output's scale\n", same, total, sh_same, sh_total, diff, codes, xe / (xm + 1e-30));
    return same == total && sh_same == sh_total && xe / (xm + 1e-30) < 1e-2;
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    bool ok = true;
    for (const char * nm : {"NVFP4", "Q4_0", "Q4_K"}) {
        fx::Fixture f;
        if (!fx::load(dir, nm, f)) { std::printf("no %s fixture\n", nm); return 2; }
        ok = run_type(f) && ok;
    }
    {
        fx::Fixture fr, fs;
        if (fx::load(dir, "NVFP4", fr) && fx::load(dir, "Q8_0", fs)) {
            ok = run_mx(fr, fs) && ok;
            ok = run_mx(fr, fs, 2048, 512, 2048, 16, 8, 4) && ok;      // Qwen4-35B-A3B's shapes (16 of its 256 experts), W 1..4
        }
    }
    std::printf(ok ? "wexp_emu: ok\n" : "wexp_emu: FAIL\n");
    return ok ? 0 : 1;
}
