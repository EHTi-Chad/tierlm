// The tensor-core dense window product (wtc.cuh, k_wq8_tc) in host emulation:
//   1. every token's outputs are bit-identical at every window width 1..16 (all epilogues, split-K parts, segments of
//      several matrices, short last tiles, the convolution, inject);
//   2. accuracy against a double reference of the same 8-bit inputs (Q8_0 weights x 8-bit activations, exact): the
//      worst error relative to the sum of |products|, next to tier P's (k_wgemv_epi) on the same inputs.
//
//     wtc_emu FIXTURE_DIR
#define TLM_HOST_EMU 1
#include "../glue.h"
#include "../wtc.cuh"
#include "fixtures.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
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
struct Mat { int rows = 0, k = 0; int64_t rb = 0; std::vector<uint8_t> raw; };
// rows x k of Q8_0 cut from the fixture (rows 16-byte aligned: k a multiple of 256)
static Mat cut(const fx::Fixture & f, int rows, int k, unsigned seed) {
    Mat m;
    m.rows = rows; m.k = k; m.rb = (int64_t) k / 32 * 34;
    m.raw.resize((size_t) rows * m.rb);
    const int fb = f.cols / 32, need = k / 32;
    std::mt19937 r(seed);
    for (int row = 0; row < rows; ++row)
        for (int b = 0; b < need; ++b) {
            int src = (int) (r() % (unsigned) (f.rows * fb));
            for (int t = 0; t < f.rows * fb && !f.row_finite(src / fb); ++t) src = (src + 1) % (f.rows * fb);
            std::memcpy(&m.raw[(size_t) row * m.rb + 34 * b], &f.raw[(size_t) (src / fb) * f.row_bytes() + 34 * (src % fb)], 34);
        }
    return m;
}
static double ref_dot(const Mat & m, int row, const A8g * x, double & mag) {
    double s = 0;
    mag = 0;
    for (int b = 0; b < m.k / 32; ++b) {
        const uint8_t * blk = &m.raw[(size_t) row * m.rb + 34 * b];
        const double d = h2f(ld16(blk));
        for (int i = 0; i < 32; ++i) {
            const double p = d * (int8_t) blk[2 + i] * ((double) x[b].q[i] * x[b].d);
            s += p; mag += std::fabs(p);
        }
    }
    return s;
}

// The model's own launches (Qwen4-35B-A3B, Q8_0) through the D2 build, blocks as on a 170-SM card: every token's outputs
// bit-identical at widths 1..8, and the worst error against double (every 7th row, tokens 0 and 7).
static bool model_shapes(const fx::Fixture & f) {
    struct L { const char * name; int k; std::vector<int> rows; int epi; };
    const L ls[] = {{"DeltaNet in", 2048, {12288, 64}, WE_CONV}, {"DeltaNet / attention out", 4096, {2048}, WE_INJECT},
                    {"attention in", 2048, {8192, 512, 512, 512}, WE_STORE}, {"attention in, 5th", 2048, {128}, WE_STORE},
                    {"shared expert gate + up", 2048, {512, 512}, WE_STORE}, {"shared expert down", 512, {2048}, WE_STORE},
                    {"head (4,096 of its rows)", 2048, {4096}, WE_STORE}};
    bool ok = true;
    for (const L & l : ls) {
        constexpr int N = 8, HC = 4, CD = 8192, KC = 4;
        std::vector<Mat> m;
        for (size_t i = 0; i < l.rows.size(); ++i) m.push_back(cut(f, l.rows[i], l.k, 100 + (unsigned) i));
        std::vector<A8g> x((size_t) N * l.k / 32);
        for (int c = 0; c < N; ++c) {
            const auto v = randv(l.k, 200 + c);
            for (int b = 0; b < l.k / 32; ++b) a8_quant(&v[32 * b], &x[(size_t) c * l.k / 32 + b]);
        }
        const auto inj = randv((size_t) N * HC, 60), cw = randv((size_t) CD * KC, 70), cs = randv((size_t) CD * (KC - 1), 71);
        int R = 0, tiles = 0;
        for (int r : l.rows) { R += r; tiles += (r + 15) / 16; }
        auto run = [&](int n, std::vector<float> & o, std::vector<float> & co) {
            const bool ij = l.epi == WE_INJECT;
            o.assign((size_t) N * (ij ? HC * R : R), ij ? 0.0f : -1.0f); co.assign((size_t) N * CD, -1.0f);
            WgemvEpiArgs p{};
            int at = 0;
            for (size_t i = 0; i < m.size(); ++i) {
                p.s[i] = {m[i].raw.data(), m[i].rb, m[i].rows, i == 0 ? l.epi : (int) WE_STORE, ij ? nullptr : o.data() + at, R, 1.0f};
                at += m[i].rows;
            }
            p.nseg = (int) m.size(); p.k = l.k; p.parts = 1; p.x = x.data(); p.x_stride = l.k / 32; p.n_dev = &n;
            p.X = o.data(); p.X_stride = HC * R; p.E = R; p.HC = HC; p.inj = inj.data(); p.inj_stride = HC;
            p.conv_w = cw.data(); p.conv_state = cs.data(); p.cout = co.data(); p.cout_stride = CD; p.cd = CD; p.kc = KC;
            if (!wtc2_d2_emu(p, wtc2_d2_blocks(p, 170))) { std::printf("FAIL: refused\n"); std::exit(1); }
        };
        std::vector<float> o8, c8, o, co;
        run(N, o8, c8);
        long bad = 0;
        const size_t per = o8.size() / N;
        for (int n = 1; n < N; ++n) {
            run(n, o, co);
            bad += std::memcmp(o.data(), o8.data(), (size_t) n * per * 4) != 0;
            for (size_t i = (size_t) n * per; i < o.size(); ++i) bad += o[i] != (l.epi == WE_INJECT ? 0.0f : -1.0f);
            if (l.epi == WE_CONV) bad += std::memcmp(co.data(), c8.data(), (size_t) n * CD * 4) != 0;
        }
        double worst = 0;
        for (const int c : {0, 7}) {
            int at = 0;
            for (const Mat & q : m) {
                for (int row = 0; row < q.rows; row += 7) {
                    double mag;
                    const double r = ref_dot(q, row, &x[(size_t) c * l.k / 32], mag);
                    const double got = l.epi == WE_INJECT ? o8[(size_t) c * per + row] / (double) inj[(size_t) c * HC] : o8[(size_t) c * per + at + row];
                    worst = std::max(worst, std::fabs(got - r) / (mag + 1e-30));
                }
                at += q.rows;
            }
        }
        std::printf("%-26s %5d x %-4d tiles %4d, blocks %3d: widths 1..8 %s, worst error / sum|products| %.2e\n", l.name, R, l.k, tiles,
                    tiles < 170 ? tiles : 170, bad ? "DIFFER" : "bit-identical", worst);
        ok = ok && !bad && worst < 2e-6;
    }
    return ok;
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    fx::Fixture f;
    if (!fx::load(dir, "Q8_0", f)) { std::printf("no Q8_0 fixture in %s\n", dir.c_str()); return 2; }
    bool ok = model_shapes(f);
    std::vector<float> tcws((size_t) 1 << 20, 0.0f);
    std::vector<int> tctk(4096, 0);
    for (const int which : {1, 2, 3, 4, 5})                 // (5: v2's D2 build, TIERLM_Q4X_DENSE2=1)
    for (const int K : {256, 512, 2048, 4096}) {
        if (which >= 2 && K % kTc2Ch != 0) continue;
        if (which == 4 && K < 2048) continue;
        const int R0 = 37, R1 = 64, R2 = 29, E = 67, HC = 2, CD = 21, KC = 4;
        const Mat a = cut(f, R0, K, 1), b = cut(f, R1, K, 2), c = cut(f, R2, K, 3), d = cut(f, E, K, 4);
        std::vector<A8g> x((size_t) kWinMax * K / 32);
        for (int col = 0; col < kWinMax; ++col) {
            const auto v = randv(K, 50 + col);
            for (int bb = 0; bb < K / 32; ++bb) a8_quant(&v[32 * bb], &x[(size_t) col * K / 32 + bb]);
        }
        const auto inj = randv((size_t) kWinMax * HC, 60), X0 = randv((size_t) kWinMax * HC * E, 61);
        const auto cw = randv((size_t) CD * KC, 70), cs = randv((size_t) CD * (KC - 1), 71);
        struct Out { std::vector<float> o1, o2, o3, X, oc, co, op; };
        auto run = [&](int n, int tc) {
            Out o;
            o.o1.assign((size_t) kWinMax * R0, -1); o.o2.assign((size_t) kWinMax * R1, -1); o.o3.assign((size_t) kWinMax * R2, -1);
            o.X = X0; o.oc.assign((size_t) kWinMax * R0, -1); o.co.assign((size_t) kWinMax * CD, -1);
            const int parts = K >= 1024 ? 2 : 1;
            o.op.assign((size_t) kWinMax * parts * R1, -1);
            WgemvEpiArgs p{};
            p.s[0] = {a.raw.data(), a.rb, R0, WE_STORE, o.o1.data(), R0, 0.75f};
            p.s[1] = {b.raw.data(), b.rb, R1, WE_SILU, o.o2.data(), R1, 1.0f};
            p.s[2] = {c.raw.data(), c.rb, R2, WE_SIG2, o.o3.data(), R2, 1.25f};
            p.s[3] = {d.raw.data(), d.rb, E, WE_INJECT, nullptr, 0, 0.5f};
            p.nseg = 4; p.k = K; p.parts = 1; p.x = x.data(); p.x_stride = K / 32; p.n_dev = &n;
            p.X = o.X.data(); p.X_stride = HC * E; p.E = E; p.HC = HC; p.inj = inj.data(); p.inj_stride = HC;
            WgemvEpiArgs q{};
            q.s[0] = {a.raw.data(), a.rb, R0, WE_CONV, o.oc.data(), R0, 1.0f};
            q.nseg = 1; q.k = K; q.parts = 1; q.x = x.data(); q.x_stride = K / 32; q.n_dev = &n;
            q.conv_w = cw.data(); q.conv_state = cs.data(); q.cout = o.co.data(); q.cout_stride = CD; q.cd = CD; q.kc = KC;
            WgemvEpiArgs r{};
            r.s[0] = {b.raw.data(), b.rb, R1, WE_PART, o.op.data(), R1, 1.0f};
            r.nseg = 1; r.k = K; r.parts = parts; r.x = x.data(); r.x_stride = K / 32; r.n_dev = &n;
            for (const WgemvEpiArgs * e : {&p, &q, &r}) {
                if (tc == 1) { if (!wtc_emu(*e, 3)) { std::printf("FAIL: wtc_ok refused a Q8_0 launch\n"); std::exit(1); } }
                else if (tc == 5) { if (!wtc2_d2_emu(*e, 3)) { std::printf("FAIL: wtc2_ok refused a Q8_0 launch\n"); std::exit(1); } }
                else if (tc >= 2) {
                    WgemvEpiArgs f = *e;
                    if (tc >= 3) {                  // split-K: 2 or 4 slices (whatever divides the part's chunks)
                        f.tc_ws = tcws.data(); f.tc_tk = tctk.data();
                        const int nchp = f.k / f.parts / kTc2Ch;
                        f.tc_ks = nchp % (tc == 3 ? 2 : 4) == 0 ? (tc == 3 ? 2 : 4) : 1;
                    }
                    if (!wtc2_emu(f, 3)) { std::printf("FAIL: wtc2_ok refused a Q8_0 launch\n"); std::exit(1); }
                    for (int x : tctk) if (x) { std::printf("FAIL: tickets not back to zero\n"); std::exit(1); }
                }
                else wgemv_epi_emu(T_Q8_0, *e, 3);
            }
            return o;
        };
        const Out t16 = run(kWinMax, which), p16 = run(kWinMax, 0);
        // 1. widths
        int same = 0, total = 0;
        for (int n = 1; n < kWinMax; ++n) {
            const Out t = run(n, which);
            auto cmp = [&](const std::vector<float> & v, const std::vector<float> & w, int per_col, int cols_used) {
                for (int col = 0; col < kWinMax; ++col)
                    for (int i = 0; i < per_col; ++i) {
                        const float a1 = v[(size_t) col * per_col + i];
                        const float a2 = col < cols_used ? w[(size_t) col * per_col + i] : -1.0f;
                        ++total;
                        if (std::memcmp(&a1, &a2, 4) == 0) ++same;
                    }
            };
            cmp(t.o1, t16.o1, R0, n); cmp(t.o2, t16.o2, R1, n); cmp(t.o3, t16.o3, R2, n); cmp(t.oc, t16.oc, R0, n);
            cmp(t.co, t16.co, CD, n); cmp(t.op, t16.op, (int) (t.op.size() / kWinMax), n);
            for (int col = 0; col < kWinMax; ++col)          // X: columns < n as at 16, the rest untouched
                for (int i = 0; i < HC * E; ++i) {
                    const float a1 = t.X[(size_t) col * HC * E + i], a2 = col < n ? t16.X[(size_t) col * HC * E + i] : X0[(size_t) col * HC * E + i];
                    ++total;
                    if (std::memcmp(&a1, &a2, 4) == 0) ++same;
                }
        }
        if (which == 5) {                               // the D2 build's bits are v2's
            const Out v2 = run(kWinMax, 2);
            for (auto m : {&Out::o1, &Out::o2, &Out::o3, &Out::X, &Out::oc, &Out::co, &Out::op}) {
                ++total;
                same += (t16.*m).size() == (v2.*m).size() && std::memcmp((t16.*m).data(), (v2.*m).data(), (v2.*m).size() * 4) == 0;
            }
        }
        std::printf("v%d K=%-4d widths 1..15 vs 16: %d / %d outputs bit-identical\n", which, K, same, total);
        ok = ok && same == total;
        // 2. accuracy (the stored segment and the split-K parts summed, against double)
        double et = 0, ep = 0, ept = 0;
        for (int col = 0; col < kWinMax; ++col) {
            const A8g * xc = &x[(size_t) col * K / 32];
            for (int row = 0; row < R0; ++row) {
                double mag;
                const double r = ref_dot(a, row, xc, mag) * 0.75;
                et = std::max(et, std::fabs(t16.o1[(size_t) col * R0 + row] - r) / (0.75 * mag + 1e-30));
                ep = std::max(ep, std::fabs(p16.o1[(size_t) col * R0 + row] - r) / (0.75 * mag + 1e-30));
            }
            const int parts = (int) (t16.op.size() / kWinMax / R1);
            for (int row = 0; row < R1; ++row) {
                double mag;
                const double r = ref_dot(b, row, xc, mag);
                double s = 0;
                for (int q = 0; q < parts; ++q) s += t16.op[((size_t) col * parts + q) * R1 + row];
                ept = std::max(ept, std::fabs(s - r) / (mag + 1e-30));
            }
        }
        std::printf("v%d K=%-4d worst error / sum|products| vs double: tensor cores %.2e (parts %.2e), tier P %.2e\n", which, K, et, ept, ep);
        ok = ok && et < 2e-6 && ept < 2e-6;
    }
    std::printf(ok ? "wtc_emu: ok\n" : "wtc_emu: FAIL\n");
    return ok ? 0 : 1;
}
