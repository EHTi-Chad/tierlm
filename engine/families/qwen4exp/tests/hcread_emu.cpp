// The one-launch mixer read (q4x_hcread.cuh, k_hc_read) on the host emulator, at the model's shape (2,048 wide, 4
// copies, rank 256) and a small one (1,024, rank 32), with random Q8_0 matrices:
//   1. every token's outputs are bit-identical at every window width 1..16, in every build that takes it (1, 8, 16
//      columns), however many blocks run at once (1, 2, 5, 24 on real threads) and whatever shared memory holds at the
//      start; nothing past the window is written; the counters end at zero and no wait gives up;
//   2. against double precision: the down and inject dots, the sums of squares, injf and h, on the same 8-bit
//      activations (float rounding only), and h against the mixer without any 8-bit activations, beside the three
//      launches' (k_hc_norm, the product, k_hc_mix) error on the same inputs.
#define TLM_HOST_EMU 1
#define TLM_EMU_MT 1
#include "../../../kernels/glue.h"
#include "../q4x_hcread.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace tlm;
using namespace tlm::q4x;

static bool g_ok = true;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); g_ok = false; } } while (0)

struct Q8 {
    int rows, k; int64_t rb; uint8_t * p; std::vector<uint8_t> raw;
    Q8(int r, int kk, unsigned seed, float sc) : rows(r), k(kk), rb((int64_t) kk / 32 * 34) {
        raw.assign((size_t) (rows * rb) + 64, 0);
        p = (uint8_t *) (((uintptr_t) raw.data() + 63) & ~(uintptr_t) 63);
        std::mt19937 g(seed);
        std::normal_distribution<float> nd(0.0f, sc);
        for (int64_t b = 0; b < (int64_t) rows * k / 32; ++b) {
            float v[32], a = 0;
            for (float & x : v) { x = nd(g); a = std::max(a, std::fabs(x)); }
            const uint16_t d = f2h_bits(a / 127.0f);
            std::memcpy(p + 34 * b, &d, 2);
            const float df = h2f(d);
            for (int i = 0; i < 32; ++i) p[34 * b + 2 + i] = (uint8_t) (int8_t) std::max(-127.0f, std::min(127.0f, std::rint(v[i] / df)));
        }
    }
    double at(int64_t r, int j) const { const uint8_t * b = p + r * rb + 34 * (j / 32); return (double) h2f(ld16(b)) * (int8_t) b[2 + j % 32]; }
};

struct Out { std::vector<float> h, injf, part, ssq; std::vector<A8g> hq; };

template <int E, int R>
struct Rig {
    static constexpr int HC = 4;
    Q8 down{R, HC * E, 1, 0.02f}, inj{HC, HC * E, 2, 0.02f}, up{HC * E, R, 3, 0.15f};
    std::vector<float> Xs, ws;
    float * X, * w;
    const float s = 0.25f, eps = 1e-6f, upsc = 1.0f;
    Rig() : Xs((size_t) kWinMax * HC * E + 16), ws((size_t) HC * E + 16) {
        X = (float *) (((uintptr_t) Xs.data() + 63) & ~(uintptr_t) 63); w = (float *) (((uintptr_t) ws.data() + 63) & ~(uintptr_t) 63);
        std::mt19937 g(9);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int c = 0; c < kWinMax; ++c)
            for (int i = 0; i < HC * E; ++i) X[(size_t) c * HC * E + i] = nd(g) * (float) (1 + c) * (i / E == 2 ? 30.0f : 1.0f) * (i % 97 == 5 ? 12.0f : 1.0f);
        for (int i = 0; i < 32; ++i) X[(size_t) 3 * HC * E + 64 + i] = 0.0f;       // (a block of zeros)
        for (int i = 0; i < HC * E; ++i) w[i] = 1.0f + 0.3f * nd(g);
    }
    template <int NC>
    Out run(int n, bool inject, int resident, int blocks) {
        Out o;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        o.h.assign((size_t) kWinMax * E, -7.0f); o.injf.assign((size_t) kWinMax * HC, -7.0f);
        o.hq.resize((size_t) kWinMax * E / 32); std::memset((void *) o.hq.data(), 0x5a, o.hq.size() * sizeof(A8g));
        std::vector<float> pb((size_t) 16 * 8 * (R + 8) + 16, nan);
        float * part = (float *) (((uintptr_t) pb.data() + 63) & ~(uintptr_t) 63);
        o.ssq.assign(16 * 8, nan);
        std::vector<unsigned> ctr(4 * kHcrApart, 0u);
        int gave = 0;
        HcReadArgs a;
        std::memset((void *) &a, 0, sizeof a);
        a.X = X; a.X_stride = HC * E; a.w = w; a.down = down.p; a.inject = inject ? inj.p : nullptr; a.up = up.p; a.part = part; a.ssq = o.ssq.data();
        a.h = o.h.data(); a.h_stride = E; a.hq = o.hq.data(); a.hq_stride = E / 32; a.injf = inject ? o.injf.data() : nullptr; a.injf_stride = HC;
        a.s = s; a.up_scale = upsc; a.eps = eps; a.n_dev = &n; a.ctr = ctr.data(); a.gave_up = &gave;
        const size_t sm = Hcr<E, R, NC>::SMEM;
        auto body = [&] { k_hc_read<E, R, NC>(a); };
        if (resident <= 1) ::tlm_emu::launch(::tlm_emu::dim((unsigned) blocks), ::tlm_emu::dim(256), sm, body);
        else ::tlm_emu::launch_mt(::tlm_emu::dim((unsigned) blocks), ::tlm_emu::dim(256), sm, resident, body);
        CHECK(!gave, "a wait gave up");
        for (unsigned v : ctr) CHECK(v == 0, "a counter isn't back to 0");
        o.part.assign(part, part + 16 * 8 * (R + 8));
        return o;
    }
    Out go(int nc, int n, bool inject, int resident, int blocks) {
        return nc == 1 ? run<1>(n, inject, resident, blocks) : nc == 8 ? run<8>(n, inject, resident, blocks) : run<16>(n, inject, resident, blocks);
    }
    int same(const Out & a, const Out & ref, int n, bool inject) const {      // columns < n as ref's, the others untouched
        int bad = 0;
        for (int c = 0; c < kWinMax; ++c) {
            for (int e = 0; e < E; ++e) { const float w1 = c < n ? ref.h[(size_t) c * E + e] : -7.0f; bad += std::memcmp(&w1, &a.h[(size_t) c * E + e], 4) != 0; }
            for (int k = 0; k < HC; ++k) { const float w1 = c < n && inject ? ref.injf[(size_t) c * HC + k] : -7.0f; bad += std::memcmp(&w1, &a.injf[(size_t) c * HC + k], 4) != 0; }
            for (int b = 0; b < E / 32; ++b) {
                A8g x; std::memset((void *) &x, 0x5a, sizeof x);
                if (c < n) x = ref.hq[(size_t) c * E / 32 + b];
                bad += std::memcmp((const void *) &x, (const void *) &a.hq[(size_t) c * E / 32 + b], sizeof x) != 0;
            }
        }
        return bad;
    }
    void widths() {
        for (const bool inject : {true, false}) {
            const Out ref = go(16, 16, inject, 1, 3);
            int runs = 0, bad = 0;
            const int items = Hcr<E, R, 16>::items(inject);
            for (int n = 1; n <= 16; ++n)
                for (const int nc : {1, 8, 16}) {
                    if (n > nc) continue;
                    ::tlm_emu::poison() = n % 3 == 0 ? 0xff : n % 3 == 1 ? 0x7f : 0xcd;       // (floats: NaN, large, finite)
                    bad += same(go(nc, n, inject, 1, 1), ref, n, inject); ++runs;
                }
            for (const int res : {2, 5, 24})
                for (const int n : {1, 5, 8, 13}) {
                    ::tlm_emu::poison() = 0xff;
                    const int nc = hcr_nc(n);
                    for (const int blocks : {items, items > 170 ? 170 : items, 24, 200}) { bad += same(go(nc, n, inject, res, blocks), ref, n, inject); ++runs; }
                }
            ::tlm_emu::poison() = 0xcd;
            std::printf("%d x %d %s: %d runs (widths 1-16, builds of 1 / 8 / 16 columns, 1-24 blocks at once), %d outputs differ\n", E, R,
                        inject ? "with inject" : "no inject  ", runs, bad);
            CHECK(bad == 0, "widths");
        }
    }
    void accuracy() {
        const Out o = go(16, 16, true, 1, 1);
        // the three launches on the same inputs
        const int n = 16, HS = 8, CW = E / 2;
        std::vector<float> xn((size_t) 16 * HC * E), sd((size_t) 16 * HC * R), in((size_t) 16 * HC * HC), h3((size_t) 16 * E), injf3((size_t) 16 * HC);
        std::vector<A8g> xq((size_t) 16 * HC * E / 32), hq3((size_t) 16 * E / 32);
        {
            HcNormArgs a; std::memset((void *) &a, 0, sizeof a);
            a.X = X; a.X_stride = HC * E; a.w = w; a.xn = xn.data(); a.xn_stride = HC * E; a.xq = xq.data(); a.xq_stride = HC * E / 32; a.E = E; a.HC = HC; a.eps = eps; a.n_dev = &n;
            ::tlm_emu::launch(::tlm_emu::dim(HC, 16), ::tlm_emu::dim(256), 0, [&] { k_hc_norm(a); });
            WgemvEpiArgs p; std::memset((void *) &p, 0, sizeof p);
            p.s[0] = {down.p, down.rb, R, WE_PART, sd.data(), R, s}; p.s[1] = {inj.p, inj.rb, HC, WE_PART, in.data(), HC, s};
            p.nseg = 2; p.k = HC * E; p.parts = HC; p.x = xq.data(); p.x_stride = HC * E / 32; p.n_dev = &n;
            wgemv_epi_emu(T_Q8_0, p, 4);
            HcMixArgs m; std::memset((void *) &m, 0, sizeof m);
            m.up = up.p; m.up_row_bytes = up.rb; m.up_scale = upsc; m.sd = sd.data(); m.sd_stride = R; m.inj = in.data(); m.inj_stride = HC; m.parts = HC;
            m.xn = xn.data(); m.xn_stride = HC * E; m.h = h3.data(); m.h_stride = E; m.hq = hq3.data(); m.hq_stride = E / 32; m.injf = injf3.data(); m.injf_stride = HC;
            m.E = E; m.HC = HC; m.rank = R; m.s = s; m.n_dev = &n;
            ::tlm_emu::launch(::tlm_emu::dim(E / 32), ::tlm_emu::dim(256), hc_mix_smem(T_Q8_0, R), [&] { k_hc_mix<T_Q8_0>(m); });
        }
        double e_part = 0, e_ss = 0, e_inj = 0, e_h = 0, e_h_tie = 0, e_new = 0, e_old = 0, nrm = 0, i_new = 0, i_old = 0;
        int ties = 0;
        for (int c = 0; c < 16; ++c) {
            const float * x = X + (size_t) c * HC * E;
            std::vector<double> xa((size_t) HC * E), r(HC), z(R), zx(R), za(R);
            // the kernel's 8-bit input of X w (float operations: the same codes), as the double values they stand for
            for (int b = 0; b < HC * E / 32; ++b) {
                float v[32], a = 0;
                for (int i = 0; i < 32; ++i) { v[i] = x[32 * b + i] * w[32 * b + i]; a = std::fmax(a, std::fabs(v[i])); }
                const float d = a * (1.0f / 127.0f), inv = a > 1e-30f ? 127.0f * (1.0f / a) : 0.0f;
                for (int i = 0; i < 32; ++i) xa[(size_t) 32 * b + i] = (double) d * (int) std::rint(v[i] * inv);
            }
            for (int k = 0; k < HC; ++k) {
                double t = 0;
                for (int hs = 2 * k; hs < 2 * k + 2; ++hs) {
                    double q = 0;
                    for (int i = 0; i < CW; ++i) q += (double) x[hs * CW + i] * x[hs * CW + i];
                    e_ss = std::max(e_ss, std::fabs(o.ssq[c * 8 + hs] - q) / q);
                    t += q;
                }
                r[k] = 1.0 / std::sqrt(t / E + (double) eps);
            }
            auto rowdot = [&](const Q8 & m, int row, bool chk, int at, double & exact) {
                double y = 0; exact = 0;
                for (int hs = 0; hs < HS; ++hs) {
                    double t = 0, mag = 0, te = 0;
                    for (int i = 0; i < CW; ++i) { const double wv = m.at(row, hs * CW + i), p = wv * xa[hs * CW + i]; t += p; mag += std::fabs(p); te += wv * ((double) x[hs * CW + i] * w[hs * CW + i]); }
                    if (chk) e_part = std::max(e_part, std::fabs(o.part[((size_t) c * 8 + hs) * (R + 8) + at] - t) / mag);
                    y += t * r[hs / 2]; exact += te * r[hs / 2];
                }
                exact *= s;
                return y * s;
            };
            auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
            for (int row = 0; row < R; ++row) { double ex; z[row] = silu(rowdot(down, row, true, row, ex)); zx[row] = silu(ex); }
            for (int k = 0; k < HC; ++k) {
                double ex;
                const double v = 2.0 / (1.0 + std::exp(-rowdot(inj, k, true, R + k, ex))), vx = 2.0 / (1.0 + std::exp(-ex));
                e_inj = std::max(e_inj, std::fabs(o.injf[c * HC + k] - v));
                i_new = std::max(i_new, std::fabs(o.injf[c * HC + k] - vx)); i_old = std::max(i_old, std::fabs(injf3[c * HC + k] - vx));
            }
            bool tie = false;                                   // a code so near a half that float and double may round it apart
            for (int b = 0; b < R / 32; ++b) {
                double a = 0;
                for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(z[32 * b + i]));
                for (int i = 0; i < 32; ++i) {
                    const double v = z[32 * b + i] * 127.0 / a, q = std::rint(v);
                    if (std::fabs(std::fabs(v - std::floor(v)) - 0.5) < 2e-4) { tie = true; }
                    za[32 * b + i] = a / 127.0 * q;
                }
            }
            ties += tie;
            for (int e = 0; e < E; ++e) {
                double y = 0, yx = 0, mag = 0;
                for (int k = 0; k < HC; ++k) {
                    double t = 0, tx = 0;
                    for (int j = 0; j < R; ++j) { const double u = up.at((int64_t) k * E + e, j); t += u * za[j]; tx += u * zx[j]; }
                    const double xv = (double) x[k * E + e] * w[k * E + e] * r[k];
                    y += xv / (1.0 + std::exp(-t * upsc)); yx += xv / (1.0 + std::exp(-tx * upsc)); mag += std::fabs(xv);
                }
                const double err = std::fabs(o.h[(size_t) c * E + e] - y * s) / (mag * s);
                (tie ? e_h_tie : e_h) = std::max(tie ? e_h_tie : e_h, err);
                e_new += std::pow(o.h[(size_t) c * E + e] - yx * s, 2); e_old += std::pow(h3[(size_t) c * E + e] - yx * s, 2); nrm += std::pow(yx * s, 2);
            }
        }
        std::printf("%d x %d against double, same 8-bit activations: dots %.1e (of sum |products|), sums of squares %.1e, inject share %.1e, "
                    "h %.1e (of sum |terms|); %d of 16 tokens have a z code within 2e-4 of a rounding tie, theirs %.1e\n", E, R, e_part, e_ss, e_inj, e_h, ties, e_h_tie);
        std::printf("%d x %d against exact activations: h's relative RMS error %.3e (three launches: %.3e), inject share's worst %.2e (%.2e)\n", E, R,
                    std::sqrt(e_new / nrm), std::sqrt(e_old / nrm), i_new, i_old);
        CHECK(e_part < 5e-7 && e_ss < 2e-6 && e_inj < 2e-6 && e_h < 3e-6 && ties < 16, "accuracy against double");
        CHECK(e_new < 1.5 * e_old, "worse than the three launches");
    }
};

int main() {
    { Rig<1024, 32> r; r.accuracy(); r.widths(); }
    { Rig<2048, 256> r; r.accuracy(); r.widths(); }
    std::printf(g_ok ? "hcread_emu: ok\n" : "hcread_emu: FAIL\n");
    return g_ok ? 0 : 1;
}
