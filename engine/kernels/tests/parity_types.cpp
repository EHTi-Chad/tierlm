// Parity of every weight format, on the CPU: engine/quant.h's decoding and engine/wdot.cuh's GPU code (built as plain
// C++ with TLM_HOST_EMU) against the reference values in the fixtures (gen_fixtures.py: gguf-py's decoders, and our
// own from the format definitions for Q1_0 / Q2_0).
//
//     parity_types FIXTURE_DIR
//
// Per format:
//   deq    every number of every block through tlm::deq equals the reference (tolerance 1e-6 of the row's largest)
//   dq     every half unit's shared form (16 codes, d, m: weight = d * code + m) equals the reference the same way:
//          this is the definition tiers P and T share, checked without any activation in the way
//   dot    every row's dot product with an 8-bit activation, half a unit at a time as the GPU runs it, equals the
//          double-precision dot of the reference values with that activation within 1e-5 of the sum of |products|;
//          once with the code books in "shared memory" (Tabs) and once from the global tables: identical bit for bit
//   (and)  the block sizes agree between quant.h and wdot.cuh
// Plus: the register 16-entry tables (tlm_lut16) against the formats' tables for every index; a8_quant against the
// referee's activation quantizer.
#define TLM_HOST_EMU 1
#include "../../wdot.cuh"
#include "fixtures.h"

#include <algorithm>
#include <cstdio>
#include <vector>

using namespace tlm;

template <int T>
static bool check_block(const fx::Fixture & f, double & dq_err, double & dot_err, double & f32_err, bool & same) {
    if (W<T>::UPB * 32 != qtype_info(T).blk || W<T>::BYTES != qtype_info(T).bytes) {
        std::printf("  wdot.cuh: %d numbers / %d bytes a block, quant.h: %d / %d\n", W<T>::UPB * 32, W<T>::BYTES,
                    qtype_info(T).blk, qtype_info(T).bytes);
        return false;
    }
    static uint32_t smem[2 * 2048];
    Tabs ts{nullptr}, tg{nullptr};
    if (W<T>::GRID >= 0) { for (int tid = 0; tid < 64; ++tid) tabs_fill(W<T>::GRID, smem, tid, 64); ts.g = smem; }
    const auto x = fx::activation(f.cols);
    std::vector<float> xq;
    const auto a = fx::quantize(x, xq);
    dq_err = dot_err = f32_err = 0; same = true;
    for (int r = 0; r < f.rows; ++r) {
        const uint8_t * row = f.raw.data() + (size_t) r * f.row_bytes();
        double rmax = 0;
        for (int k = 0; k < f.cols; ++k) { const float v = f.ref[(size_t) r * f.cols + k]; if (std::isfinite(v)) rmax = std::max(rmax, (double) std::fabs(v)); }
        // dq: the shared form, number by number
        for (int hu = 0; hu < f.cols / 16; ++hu) {
            const int u = hu / 2;
            const Dq w = W<T>::dq(row + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, hu & 1, ts);
            const int8_t * c = (const int8_t *) w.q;
            for (int i = 0; i < 16; ++i) {
                const float want = f.ref[(size_t) r * f.cols + 16 * hu + i];
                if (!std::isfinite(want)) continue;
                const double got = (double) w.d * c[i] + w.m;
                dq_err = std::max(dq_err, std::fabs(got - want) / (rmax > 0 ? rmax : 1.0));
            }
        }
        if (!f.row_finite(r)) continue;
        float s_sh = 0, s_gl = 0;
        for (int hu = 0; hu < f.cols / 16; ++hu) {
            s_sh += row_half<T>(row, hu, a[hu / 2], ts);
            s_gl += row_half<T>(row, hu, a[hu / 2], tg);
        }
        if (std::memcmp(&s_sh, &s_gl, 4) != 0) same = false;
        double d, mag, d32, mag32;
        f.ref_dot(r, xq, d, mag);
        f.ref_dot(r, x, d32, mag32);
        dot_err = std::max(dot_err, std::fabs(s_sh - d) / (mag > 0 ? mag : 1.0));
        f32_err = std::max(f32_err, std::fabs(s_sh - d32) / (mag32 > 0 ? mag32 : 1.0));
    }
    return dq_err <= fx::kDeqTol && dot_err <= fx::kDotTol && same;
}

static bool block_dispatch(const fx::Fixture & f, double & a, double & b, double & c, bool & same) {
    switch (f.type) {
#define X(TT) case TT: return check_block<TT>(f, a, b, c, same);
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
}

static int check_tables() {
    int bad = 0;
    for (int i = 0; i < 65536; ++i) {                 // 4 indices a word: all combinations of two, both byte orders
        const uint32_t idx = (uint32_t) (i & 15) | ((uint32_t) (i >> 4 & 15) << 8) | ((uint32_t) (i >> 8 & 15) << 16) | ((uint32_t) (i >> 12) << 24);
        const int g1 = lut_iq4nl(idx), g2 = lut_fp4(idx);
        for (int k = 0; k < 4; ++k) {
            const int n = (idx >> (8 * k)) & 15;
            if ((int8_t) (g1 >> (8 * k)) != iq4nl(n) || (int8_t) (g2 >> (8 * k)) != fp4(n)) ++bad;
        }
    }
    // a8_quant (the definition the GPU's a8_store matches) against the referee's quantizer
    const auto x = fx::activation(4096, 11);
    std::vector<float> xq;
    const auto a = fx::quantize(x, xq);
    for (size_t b = 0; b < a.size(); ++b) {
        A8g m;
        a8_quant(&x[32 * b], &m);
        if (std::memcmp(m.q, a[b].q, 32) || m.d != a[b].d || m.s0 != a[b].s0 || m.s1 != a[b].s1) ++bad;
    }
    std::printf("register tables (IQ4_NL, E2M1) for every index, a8_quant: %s\n\n", bad ? "FAIL" : "pass");
    return bad;
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    const auto names = fx::manifest(dir);
    if (names.empty()) { std::printf("no fixtures in %s (run gen_fixtures.py first)\n", dir.c_str()); return 2; }
    int fails = check_tables() ? 1 : 0, passed = 0, missing = 0;
    std::printf("%-8s %5s %12s %10s %10s %10s %10s %6s  %s\n", "format", "type", "deq exact", "deq err", "dq err", "dot err", "vs f32 x", "tabs=", "result");
    for (const auto & name : names) {
        fx::Fixture f;
        if (!fx::load(dir, name, f)) { std::printf("%-8s cannot read the fixture: FAIL\n", name.c_str()); ++fails; continue; }
        const TypeInfo ti = qtype_info(f.type);
        if (!ti.supported) { std::printf("%-8s %5d MISSING\n", name.c_str(), f.type); ++missing; continue; }
        if ((int64_t) f.row_bytes() != row_bytes(f.type, f.cols)) { std::printf("%-8s row bytes differ: FAIL\n", name.c_str()); ++fails; continue; }
        size_t exact = 0, total = 0;
        double deq_err = 0;
        for (int r = 0; r < f.rows; ++r) {
            const uint8_t * row = f.raw.data() + (size_t) r * f.row_bytes();
            double rmax = 0;
            for (int k = 0; k < f.cols; ++k) { const float v = f.ref[(size_t) r * f.cols + k]; if (std::isfinite(v)) rmax = std::max(rmax, (double) std::fabs(v)); }
            for (int k = 0; k < f.cols; ++k) {
                const float want = f.ref[(size_t) r * f.cols + k];
                if (!std::isfinite(want)) continue;
                const bool blocks = ti.blk >= 32;
                const float got = deq(f.type, blocks ? row + (size_t) (k / ti.blk) * ti.bytes : row, blocks ? k % ti.blk : k);
                ++total;
                if (got == want || std::memcmp(&got, &want, 4) == 0) ++exact;
                deq_err = std::max(deq_err, std::fabs((double) got - want) / (rmax > 0 ? rmax : 1.0));
            }
        }
        bool ok = total > 0 && deq_err <= fx::kDeqTol;
        char ex[32], c1[16] = "-", c2[16] = "-", c3[16] = "-", c4[8] = "-";
        if (is_block_type(f.type)) {
            double a, b, c;
            bool same;
            ok = block_dispatch(f, a, b, c, same) && ok;
            std::snprintf(c1, sizeof c1, "%.2e", a); std::snprintf(c2, sizeof c2, "%.2e", b); std::snprintf(c3, sizeof c3, "%.2e", c);
            std::snprintf(c4, sizeof c4, "%s", same ? "yes" : "NO");
        }
        std::snprintf(ex, sizeof ex, "%zu/%zu", exact, total);
        std::printf("%-8s %5d %12s %10.2e %10s %10s %10s %6s  %s\n", name.c_str(), f.type, ex, deq_err, c1, c2, c3, c4, ok ? "pass" : "FAIL");
        if (ok) ++passed; else ++fails;
    }
    std::printf("\n%d formats pass, %d fail, %d missing\n%s\n", passed, fails, missing, fails || missing ? "PARITY FAIL" : "PARITY PASS");
    return fails || missing ? 1 : 0;
}
