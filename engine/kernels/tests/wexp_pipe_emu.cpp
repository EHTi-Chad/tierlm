// The pipelined experts (wexp_pipe.cuh) in host emulation, at Qwen4-35B-A3B's shapes (K 2048, F 512, E 2048, top 8):
//   0. the decoders: every NVFP4 code x every scale byte, and every int8 code, against quant.h's deq, exactly;
//   1. gate/up against a double reference (weights as deq reads them, the activations' f16 rounding included in the
//      reference), in units of f32 rounding of the sum of |products|, before and after the SwiGLU's f16 rounding;
//   2. down against a double reference of the same f16 activations; the combined output against the sums in double;
//   3. a token's activations, products and combined output bit-identical at every width 1..16 and for other grid sizes,
//      with all experts shared, none shared, and random picks; the counters back at 0; nothing written past the window;
//   4. the hand-over: shared memory starts as garbage, copies land late and in random order between threads (XpEmu), and
//      a stage read before its barrier or refilled before its release changes the numbers. Built with
//      TLM_XP_BREAK=1 or 2 one side ignores its barriers, and the test must fail (make xp-mutants).
//
//   5. blocks with nothing to do: more blocks than items, and a window with no groups at all (every wait must end).
//
//     wexp_pipe_emu FIXTURE_DIR [--quick | --case SHARED MODE]     (SHARED: 0 none, 1 NVFP4, 2 Q8_0; MODE: 0 random picks, 1 the
//                                                                  same for every token, 2 distinct)
#define TLM_HOST_EMU 1
#include "../glue.h"
#include "../wexp_pipe.cuh"
#include "fixtures.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

using namespace tlm;

static bool all_ok = true;
static void check(bool ok, const char * what) { if (!ok) { all_ok = false; std::printf("FAIL: %s\n", what); } }

struct Mat { int type = 0, rows = 0, k = 0; int64_t rb = 0; std::vector<int4> mem; uint8_t * raw() { return (uint8_t *) mem.data(); } const uint8_t * raw() const { return (const uint8_t *) mem.data(); } };
static Mat cut(const fx::Fixture & f, int rows, int k, unsigned seed) {
    const TypeInfo ti = qtype_info(f.type);
    Mat m;
    m.type = f.type; m.rows = rows; m.k = k; m.rb = (int64_t) k / ti.blk * ti.bytes;
    m.mem.resize((size_t) rows * m.rb / 16);
    const int fb = f.cols / ti.blk, need = k / ti.blk;
    std::mt19937 r(seed);
    for (int row = 0; row < rows; ++row)
        for (int b = 0; b < need; ++b) {
            int src = (int) (r() % (unsigned) (f.rows * fb));
            for (int t = 0; t < f.rows * fb && !f.row_finite(src / fb); ++t) src = (src + 1) % (f.rows * fb);
            std::memcpy(m.raw() + (size_t) row * m.rb + (size_t) ti.bytes * b, &f.raw[(size_t) (src / fb) * f.row_bytes() + (size_t) ti.bytes * (src % fb)], ti.bytes);
        }
    return m;
}
static double ref_dot(const Mat & m, int64_t row, const std::vector<double> & x, double & mag) {
    double s = 0;
    mag = 0;
    const uint8_t * r = m.raw() + (size_t) row * m.rb;
    const TypeInfo ti = qtype_info(m.type);
    for (int i = 0; i < m.k; ++i) { const double p = (double) deq(m.type, r + (size_t) (i / ti.blk) * ti.bytes, i % ti.blk) * x[(size_t) i]; s += p; mag += std::fabs(p); }
    return s;
}
static std::vector<float> randv(size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 r(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float & x : v) x = nd(r);
    return v;
}

static void decoders() {
    long bad = 0, n = 0;
    for (int s = 0; s < 256; ++s)
        for (int code = 0; code < 16; ++code)
            for (int j = 0; j < 16; ++j) {
                alignas(16) uint8_t b[36];
                std::memset(b, 0, sizeof b);
                const int c = (s + j) & 3;
                b[c] = (uint8_t) s;
                b[4 + 8 * c + (j & 7)] = (uint8_t) (j < 8 ? code : code << 4);
                uint32_t p[8];
                xp_fp4_words(b, c, p);
                const float got = tlm_mmh_h2f((uint16_t) (p[j & 7] >> (j < 8 ? 0 : 16))), want = deq(T_NVFP4, b, 16 * c + j);
                ++n; bad += got != want;
                if ((s & 0x7f) != 0x7f && (s & 0x80) == 0) {    // the native conversion's value, as PTX defines E2M1
                    static const float v[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
                    const float sc = std::ldexp((s >> 3) ? 1.0f + (s & 7) / 8.0f : (s & 7) / 8.0f, (s >> 3) ? (s >> 3) - 7 : -6);
                    bad += got != (code & 8 ? -1.0f : 1.0f) * v[code & 7] * sc;
                }
            }
    for (int q = -128; q < 128; ++q) {
        uint32_t p[4], u = (uint32_t) (uint8_t) q;
        xp_q8_4(u | ((u ^ 0x55u) << 8) | (u << 16) | (u << 24), u << 8, p);
        ++n; bad += tlm_mmh_h2f((uint16_t) p[0]) != (float) q || tlm_mmh_h2f((uint16_t) (p[1] >> 16)) != (float) q || tlm_mmh_h2f((uint16_t) (p[0] >> 16)) != 0.0f ||
                    tlm_mmh_h2f((uint16_t) p[3]) != (float) q || tlm_mmh_h2f((uint16_t) p[1]) != (float) (int8_t) (uint8_t) (u ^ 0x55u);
    }
    std::set<int> seen;
    for (int i = 0; i < 512; ++i) seen.insert(xp_pos(i));
    check(seen.size() == 512 && *seen.rbegin() == 511, "xp_pos is a permutation");
    std::printf("decoders: %ld of %ld values wrong\n", bad, n);
    check(bad == 0, "decoders");
}

struct Net {
    int K = 2048, F = 512, E = 2048, NE = 24, TOPK = 8, HC = 4;
    Mat g, u, d, sg, su, sd;
    int sh = XP_SH_Q8;
    float ssg = 0.012f, ssu = 0.017f;
    std::vector<float> scg, scu, scd, sgv, x, inj, X0;
};
struct Out { std::vector<uint16_t> h; std::vector<float> yd, X, y; std::vector<int> plan; long bytes_g = 0, bytes_d = 0; int blocks_g = 0, blocks_d = 0; };

static Out run(const Net & t, const std::vector<int> & sel, const std::vector<float> & wsel, int n, int nmax, bool store, int fit_g, int fit_d, unsigned seed) {
    Out o;
    const int slots = t.TOPK + 1;
    o.h.assign((size_t) kWinMax * slots * t.F + 8, 0x7e01);
    uint16_t * h = o.h.data();
    while ((uintptr_t) h % 16) ++h;
    o.yd.assign((size_t) kWinMax * slots * t.E, NAN);
    o.X = t.X0; o.y.assign((size_t) kWinMax * t.E, -3.0f);
    std::vector<int> cnt((size_t) t.E / 16, 0);
    o.plan.assign(router_plan_ints(t.TOPK), -9);
    tlm_emu::launch(tlm_emu::dim(1), tlm_emu::dim(128), 0, [&] { k_expert_plan(sel.data(), t.TOPK, &n, o.plan.data()); });
    XpGuArgs a{};
    a.e.g = t.g.raw(); a.e.g_row_bytes = t.g.rb; a.e.g_exp_bytes = t.g.rb * t.F;
    a.e.u = t.u.raw(); a.e.u_row_bytes = t.u.rb; a.e.u_exp_bytes = t.u.rb * t.F;
    a.e.sc_g = t.scg.data(); a.e.sc_u = t.scu.data();
    a.e.F = t.F; a.e.K = t.K; a.e.topk = t.TOPK; a.e.nmax = nmax; a.e.n_dev = &n; a.e.plan = o.plan.data();
    a.xf = t.x.data(); a.xf_stride = t.K; a.h = h; a.h_stride = t.F; a.sh = t.sh;
    XpDownArgs b{};
    b.e.d = t.d.raw(); b.e.row_bytes = t.d.rb; b.e.exp_bytes = t.d.rb * t.E; b.e.sc = t.scd.data();
    b.e.E = t.E; b.e.F = t.F; b.e.topk = t.TOPK; b.e.nmax = nmax; b.e.wsel = wsel.data(); b.e.sg = t.sgv.data(); b.e.yd = o.yd.data(); b.e.cnt = cnt.data();
    b.e.n_dev = &n; b.e.plan = o.plan.data(); b.h = h; b.h_stride = t.F; b.sh = t.sh;
    if (t.sh != XP_ROUTED) {
        a.e.shg = t.sg.raw(); a.e.shu = t.su.raw(); a.e.sh_row_bytes = t.sg.rb; a.e.sh_sc_g = t.ssg; a.e.sh_sc_u = t.ssu;
        b.e.shd = t.sd.raw(); b.e.sh_row_bytes = t.sd.rb; b.e.sh_sc = 0.9f;
    }
    if (store) { b.e.y = o.y.data(); b.e.y_stride = t.E; }
    else { b.e.X = o.X.data(); b.e.X_stride = (int64_t) t.HC * t.E; b.e.inj = t.inj.data(); b.e.inj_stride = t.HC; b.e.HC = t.HC; }
    if (!xp_ok(T_NVFP4, T_NVFP4, a, b)) { std::printf("FAIL: xp_ok refused\n"); std::exit(1); }
    xp_emu().rng = seed * 2654435761u + 1;
    o.blocks_g = xp_gu_grid(a, fit_g); o.blocks_d = xp_down_grid(b, fit_d);
    xp_emu().bytes = 0;
    tlm_emu::launch(tlm_emu::dim((unsigned) o.blocks_g), tlm_emu::dim(kXpThreads), xp_gu_smem(), [&] { k_xp_gate_up(a); });
    o.bytes_g = xp_emu().bytes; xp_emu().bytes = 0;
    tlm_emu::launch(tlm_emu::dim((unsigned) o.blocks_d), tlm_emu::dim(kXpThreads), xp_down_smem(), [&] { k_xp_down(b); });
    o.bytes_d = xp_emu().bytes;
    check(xp_emu().queued == 0, "every copy landed");
    for (int v : cnt) if (v) { check(false, "counters back at 0"); break; }
    o.h.erase(o.h.begin(), o.h.begin() + (h - o.h.data()));
    return o;
}
static std::vector<int> picks(const Net & t, int mode, unsigned seed) {     // 0 random, 1 every token the same experts, 2 as distinct as can be
    std::vector<int> sel((size_t) kWinMax * t.TOPK);
    std::mt19937 rng(seed);
    for (int c = 0; c < kWinMax; ++c) {
        std::vector<int> pool((size_t) t.NE);
        for (int e = 0; e < t.NE; ++e) pool[(size_t) e] = e;
        if (mode == 0) std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < t.TOPK; ++j) sel[(size_t) c * t.TOPK + j] = mode == 2 ? pool[(size_t) ((c * t.TOPK + j) % t.NE)] : pool[(size_t) (mode == 1 ? (j + c) % t.TOPK : j)];
    }
    return sel;
}

static void accuracy(const Net & t, const std::vector<int> & sel, const std::vector<float> & wsel, const Out & o, int n, bool store, int every) {
    const double eps = std::ldexp(1.0, -24);
    double eg = 0, ed = 0, ec = 0, eh = 0;
    std::vector<double> xr((size_t) t.K), hr((size_t) t.F);
    for (int c = 0; c < n; ++c) {
        for (int i = 0; i < t.K; ++i) xr[(size_t) i] = tlm_mmh_h2f(f2h_bits(t.x[(size_t) c * t.K + i]));
        std::vector<double> sum((size_t) t.E, 0.0), smag((size_t) t.E, 0.0);
        for (int j = 0; j <= t.TOPK; ++j) {
            const bool sh = j == t.TOPK;
            if (sh && t.sh == XP_ROUTED) continue;
            const int e = sh ? 0 : sel[(size_t) c * t.TOPK + j];
            const size_t pr = (size_t) c * (t.TOPK + 1) + j;
            const Mat & mg = sh ? t.sg : t.g, & mu = sh ? t.su : t.u, & md = sh ? t.sd : t.d;
            for (int i = 0; i < t.F; ++i) hr[(size_t) i] = tlm_mmh_h2f(o.h[pr * t.F + xp_pos(i)]);
            for (int i = c % every; i < t.F; i += every) {
                double ag, au;
                const double sgx = sh ? t.ssg : t.scg[(size_t) e], sux = sh ? t.ssu : t.scu[(size_t) e];
                const double gv = ref_dot(mg, (int64_t) e * t.F + i, xr, ag) * sgx, uv = ref_dot(mu, (int64_t) e * t.F + i, xr, au) * sux;
                const double sl = 1.0 / (1.0 + std::exp(-gv)), want = gv * sl * uv;
                // error allowed in f32 roundings of what makes the value, plus the f16 it is stored in
                const double sen = std::fabs(uv) * (sl + std::fabs(gv) * sl * (1 - sl)) * ag * std::fabs(sgx) + std::fabs(gv) * sl * au * std::fabs(sux);
                const double h16 = std::max(std::fabs(want) * std::ldexp(1.0, -11), std::ldexp(1.0, -25));
                const double err = std::fabs(hr[(size_t) i] - want);
                eg = std::max(eg, std::max(0.0, err - h16) / (sen * eps + 1e-300));
                eh = std::max(eh, err / h16);
            }
            for (int r = 0; r < t.E; ++r) {
                if (r % every != c % every) continue;
                double mag;
                const double sc = sh ? 0.9f : t.scd[(size_t) e], ref = ref_dot(md, (int64_t) e * t.E + r, hr, mag) * sc;
                const double got = o.yd[pr * t.E + r];
                ed = std::max(ed, !(std::fabs(got - ref) >= 0) ? 1e30 : std::fabs(got - ref) / (mag * std::fabs(sc) * eps + 1e-300));
                const double wj = sh ? 1.0 / (1.0 + std::exp(-(double) t.sgv[(size_t) c])) : wsel[(size_t) c * t.TOPK + j];
                sum[(size_t) r] += wj * ref; smag[(size_t) r] += std::fabs(wj) * mag * std::fabs(sc);
            }
        }
        for (int r = c % every; r < t.E; r += every) {
            if (store) ec = std::max(ec, std::fabs(o.y[(size_t) c * t.E + r] - sum[(size_t) r]) / (smag[(size_t) r] * eps + 1e-300));
            else for (int k = 0; k < t.HC; ++k) {
                const size_t at = (size_t) c * t.HC * t.E + (size_t) k * t.E + r;
                const double in = t.inj[(size_t) c * t.HC + k], want = t.X0[at] + in * sum[(size_t) r];
                ec = std::max(ec, std::fabs(o.X[at] - want) / ((smag[(size_t) r] * std::fabs(in) + std::fabs(t.X0[at])) * eps + 1e-300));
            }
        }
    }
    std::printf("  against double (units: f32 rounding of the sum of |products|): gate/up %.1f (whole error %.2f f16 roundings), down %.1f, combined %.1f\n", eg, eh, ed, ec);
    check(eg < 40, "gate/up accuracy");
    check(ed < 40, "down accuracy");
    check(ec < 40, "combined accuracy");
}

static bool same_token(const Net & t, const Out & a, const Out & b, int c, bool store) {
    const size_t sl = (size_t) t.TOPK + 1, used = (size_t) t.TOPK + (t.sh != XP_ROUTED);
    return std::memcmp(&a.h[c * sl * t.F], &b.h[c * sl * t.F], used * t.F * 2) == 0 && std::memcmp(&a.yd[c * sl * t.E], &b.yd[c * sl * t.E], used * t.E * 4) == 0 &&
           (store ? std::memcmp(&a.y[(size_t) c * t.E], &b.y[(size_t) c * t.E], (size_t) t.E * 4) == 0
                  : std::memcmp(&a.X[(size_t) c * t.HC * t.E], &b.X[(size_t) c * t.HC * t.E], (size_t) t.HC * t.E * 4) == 0);
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    const bool quick = argc > 2 && std::string(argv[2]) == "--quick";
    const int only_sh = argc > 4 ? std::atoi(argv[3]) : -1, only_mode = argc > 4 ? std::atoi(argv[4]) : -1;
    decoders();
    fx::Fixture fr, fs;
    if (!fx::load(dir, "NVFP4", fr) || !fx::load(dir, "Q8_0", fs)) { std::printf("no fixtures in %s\n", dir.c_str()); return 2; }
    for (int sh : {(int) XP_SH_Q8, (int) XP_SH_FP4, (int) XP_ROUTED}) {
        if (quick && sh != XP_SH_Q8) break;
        if (only_sh >= 0 && sh != only_sh) continue;
        Net t;
        t.sh = sh;
        t.g = cut(fr, t.NE * t.F, t.K, 11); t.u = cut(fr, t.NE * t.F, t.K, 12); t.d = cut(fr, t.NE * t.E, t.F, 13);
        const fx::Fixture & fsh = sh == XP_SH_FP4 ? fr : fs;
        t.sg = cut(fsh, t.F, t.K, 14); t.su = cut(fsh, t.F, t.K, 15); t.sd = cut(fsh, t.E, t.F, 16);
        t.scg = randv((size_t) t.NE, 61, 1e-4f); t.scu = randv((size_t) t.NE, 62, 1e-4f); t.scd = randv((size_t) t.NE, 63, 0.2f);     // (the fixture's scale bytes are random: weights of std 300)
        if (sh == XP_SH_FP4) { t.ssg = 1.1e-4f; t.ssu = 0.7e-4f; }
        t.sgv = randv(kWinMax, 64); t.x = randv((size_t) kWinMax * t.K, 65); t.inj = randv((size_t) kWinMax * t.HC, 66);
        t.X0 = randv((size_t) kWinMax * t.HC * t.E, 67);
        const std::vector<float> wsel = randv((size_t) kWinMax * t.TOPK, 68, 0.3f);
        const char * shn = sh == XP_SH_Q8 ? "Q8_0" : sh == XP_SH_FP4 ? "NVFP4" : "none";
        for (int mode = 0; mode < 3; ++mode) {
            if (only_mode >= 0 ? mode != only_mode : sh != XP_SH_Q8 && mode != 0) continue;
            const bool store = mode == 1;
            const std::vector<int> sel = picks(t, mode, 77);
            std::printf("shared expert %s, %s picks, %s\n", shn, mode == 0 ? "random" : mode == 1 ? "the same" : "distinct", store ? "stored" : "added into the copies");
            const Out w8 = run(t, sel, wsel, 8, 8, store, 170, 340, 5);
            accuracy(t, sel, wsel, w8, 8, store, sh == XP_SH_Q8 && mode == 0 && !quick ? 7 : 31);
            long same = 0, total = 0;
            for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
                if (sh != XP_SH_Q8 && n != 1 && n != 3 && n != 8 && n != 16) continue;
                if (quick && n != 1 && n != 5 && n != 9) continue;
                // odd grids too: a persistent block's walk mustn't matter; nmax above n: a check launched wider than its window
                const Out o = run(t, sel, wsel, n, n > 8 ? 16 : n == 5 ? 8 : n, store, n == 3 ? 7 : n == 4 ? 1 : 170, n == 3 ? 11 : 340, 100 + (unsigned) n);
                for (int c = 0; c < n && c < 8; ++c) { ++total; same += same_token(t, o, w8, c, store); }
                for (int c = n; c < kWinMax; ++c) {
                    ++total;
                    bool un = true;
                    for (int i = 0; i < t.E * (store ? 1 : t.HC); ++i) un = un && (store ? o.y[(size_t) c * t.E + i] == -3.0f : o.X[(size_t) c * t.HC * t.E + i] == t.X0[(size_t) c * t.HC * t.E + i]);
                    for (int i = 0; i < (t.TOPK + 1) * t.F; ++i) un = un && o.h[(size_t) c * (t.TOPK + 1) * t.F + i] == 0x7e01;
                    same += un;
                }
                if (n == 16) accuracy(t, sel, wsel, o, 16, store, 61);
                if (sh == XP_SH_Q8 && n <= 8 && (n == 1 || n == 2 || n == 4 || n == 8))
                    std::printf("  W %d: %d groups; gate/up %d blocks, %d items, %.2f MB copied; down %d blocks, %d items, %.2f MB\n", n, o.plan[0], o.blocks_g,
                                o.plan[0] * 16 + 32, o.bytes_g / 1e6, o.blocks_d, o.plan[0] * 32 + 64, o.bytes_d / 1e6);
            }
            std::printf("  widths 1..16 against 8, bit for bit: %ld / %ld tokens (and untouched columns)\n", same, total);
            check(same == total, "widths");
            if (mode == 0) {
                // 1 token in a launch made for 8, more blocks than it has items: the spare blocks only pass the end mark
                const Out o = run(t, sel, wsel, 1, 8, store, 400, 700, 9);
                std::printf("  1 token, %d and %d blocks for %d and %d items: %s\n", o.blocks_g, o.blocks_d, o.plan[0] * 16 + (sh == XP_SH_Q8 ? 32 : sh ? 16 : 0),
                            o.plan[0] * 32 + (sh == XP_SH_Q8 ? 64 : sh ? 32 : 0), same_token(t, o, w8, 0, store) ? "same bits" : "DIFFERENT");
                check(same_token(t, o, w8, 0, store), "spare blocks");
                // no groups (every pick run elsewhere): with a shared expert only its items, without one nothing at all
                const std::vector<int> none(sel.size(), -2);
                const Out z = run(t, none, wsel, 3, 8, store, 170, 340, 10);
                const bool still = sh != XP_ROUTED || std::memcmp(z.X.data(), t.X0.data(), t.X0.size() * 4) == 0;
                std::printf("  no groups: %d groups, every block ended%s\n", z.plan[0], sh == XP_ROUTED ? (still ? ", nothing written" : ", WROTE SOMETHING") : "");
                check(z.plan[0] == 0 && still, "no groups");
            }
        }
    }
    std::printf("barrier waits %ld, of them not ready at the first look %ld\n", xp_emu().waits, xp_emu().late);
    std::printf(all_ok ? "wexp_pipe_emu: ok\n" : "wexp_pipe_emu: FAIL\n");
    return all_ok ? 0 : 1;
}
