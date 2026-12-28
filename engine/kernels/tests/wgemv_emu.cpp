// The P-tier window product (engine/kernels/wgemv.cuh) in host emulation: the GPU kernel's per-lane body and its warp
// reduction run on the CPU, for every format in the fixtures, windows of 1..16 token columns.
//
//     wgemv_emu FIXTURE_DIR
//
// Per format (16 rows x 2048 numbers; 16 activation columns, N(0, 1), seeded per column):
//   ref    every output against the double-precision dot of the reference weights with the 8-bit activation the
//          kernel sees: within 1e-5 of the sum of |products| (fixtures.h kDotTol)
//   f32    against the full-precision activation: within 1e-2 of the sum of |products| (the 8-bit rounding itself)
//   width  every column's outputs bit-identical for window widths 1..16 (a token's result never depends on how many
//          tokens share the window)
//   scale  the tensor scale (NVFP4's second scale) multiplies the outputs exactly (checked with 0.5)
#define TLM_HOST_EMU 1
#include "../wgemv.cuh"
#include "fixtures.h"

#include <algorithm>
#include <cstdio>
#include <vector>

using namespace tlm;

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    const auto names = fx::manifest(dir);
    if (names.empty()) { std::printf("no fixtures in %s\n", dir.c_str()); return 2; }
    int fails = 0, passed = 0;
    std::printf("%-8s %10s %10s %7s %7s  %s\n", "format", "ref err", "vs f32 x", "width", "scale", "result");
    for (const auto & name : names) {
        fx::Fixture f;
        if (!fx::load(dir, name, f)) { std::printf("%-8s cannot read: FAIL\n", name.c_str()); ++fails; continue; }
        const int K = f.cols, R = f.rows;
        std::vector<std::vector<float>> x(kWinMax), xq(kWinMax);
        std::vector<A8g> xa((size_t) kWinMax * (K / 32));
        for (int c = 0; c < kWinMax; ++c) {
            x[c] = fx::activation(K, 100 + c);
            const auto a = fx::quantize(x[c], xq[c]);
            for (int b = 0; b < K / 32; ++b) a8_quant(&x[c][32 * b], &xa[(size_t) c * (K / 32) + b]);   // the kernel's own
            (void) a;
        }
        int n = kWinMax;
        std::vector<float> y16((size_t) kWinMax * R), y((size_t) kWinMax * R);
        WgemvArgs p{f.raw.data(), (int64_t) f.row_bytes(), R, K, xa.data(), K / 32, y16.data(), R, &n, 1.0f};
        if (!wgemv_emu(f.type, p)) { std::printf("%-8s not taken by the window product: FAIL\n", name.c_str()); ++fails; continue; }
        // ref and f32
        double ref_err = 0, f32_err = 0;
        for (int c = 0; c < kWinMax; ++c)
            for (int r = 0; r < R; ++r) {
                if (!f.row_finite(r)) continue;
                double d, mag, d32, mag32;
                f.ref_dot(r, xq[c], d, mag);
                f.ref_dot(r, x[c], d32, mag32);
                const double got = y16[(size_t) c * R + r];
                ref_err = std::max(ref_err, std::fabs(got - d) / (mag > 0 ? mag : 1.0));
                f32_err = std::max(f32_err, std::fabs(got - d32) / (mag32 > 0 ? mag32 : 1.0));
            }
        // width
        bool width_ok = true;
        for (n = 1; n <= kWinMax; ++n) {
            std::fill(y.begin(), y.end(), -12345.0f);
            p.y = y.data();
            wgemv_emu(f.type, p);
            for (int c = 0; c < kWinMax; ++c)
                for (int r = 0; r < R; ++r) {
                    const float got = y[(size_t) c * R + r], want = c < n ? y16[(size_t) c * R + r] : -12345.0f;
                    if (std::memcmp(&got, &want, 4) != 0) width_ok = false;    // and nothing written past n
                }
        }
        // scale
        bool scale_ok = true;
        n = kWinMax; p.scale = 0.5f;
        wgemv_emu(f.type, p);
        for (size_t i = 0; i < y.size(); ++i) if (y[i] != 0.5f * y16[i] && !(std::isnan(y[i]) && std::isnan(y16[i]))) scale_ok = false;
        const bool ok = ref_err <= fx::kDotTol && f32_err <= fx::kF32ActTol && width_ok && scale_ok;
        std::printf("%-8s %10.2e %10.2e %7s %7s  %s\n", name.c_str(), ref_err, f32_err, width_ok ? "same" : "DIFF", scale_ok ? "ok" : "BAD", ok ? "pass" : "FAIL");
        if (ok) ++passed; else ++fails;
    }
    std::printf("\n%d formats pass, %d fail\n%s\n", passed, fails, fails ? "PARITY FAIL" : "PARITY PASS");
    return fails ? 1 : 0;
}
