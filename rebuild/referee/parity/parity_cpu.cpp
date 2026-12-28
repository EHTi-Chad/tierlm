// Kernel parity on the CPU: engine/quant.h's decoding and engine/wdot.cuh's dot products (the GPU code itself,
// built as plain C++ with TLM_HOST_EMU) against gguf-py's decoding of the same blocks (engine/kernels/tests/gen_fixtures.py).
//
//     parity_cpu FIXTURE_DIR
//
// For each format: (1) every number of every block decoded by tlm::deq equals the reference within kDeqTol of the
// row's largest value; (2) for block formats, every row's dot product with an 8-bit activation, half a unit at a time
// through W<T>::half exactly as the GPU runs it, equals the double-precision dot of the reference values with that
// activation within kDotTol of the sum of |products|; (3) the formats' block sizes agree between quant.h and wdot.cuh.
// The dot with the full-precision activation is printed too (the 8-bit activation's own error: information only).
// Formats the fixtures have and the engine doesn't are listed as MISSING (a coverage gap, not a failure).
#define TLM_HOST_EMU 1
#include "wdot.cuh"
#include "parity_common.h"

#include <algorithm>
#include <cstdlib>

using namespace tlm;

template <int T>
static float row_dot(const uint8_t* row, int cols, const A8g* a) {
    float s = 0.0f;
    for (int hu = 0; hu < cols / 16; ++hu) s += row_half<T>(row, hu, a[hu / 2]);
    return s;
}

static bool dot_for(int t, const uint8_t* row, int cols, const A8g* a, float& out, int& upb, int& bytes) {
    switch (t) {
#define X(TT) case TT: out = row_dot<TT>(row, cols, a); upb = W<TT>::UPB; bytes = W<TT>::BYTES; return true;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    const auto names = parity::manifest(dir);
    if (names.empty()) { std::printf("no fixtures in %s (run engine/kernels/tests/gen_fixtures.py first)\n", dir.c_str()); return 2; }
    int fails = 0, missing = 0, passed = 0;
    std::vector<std::string> missing_names;
    std::printf("%-8s %5s %12s %12s %12s %12s  %s\n", "format", "type", "deq exact", "deq max err", "dot max err", "vs f32 act", "result");
    for (const auto& name : names) {
        parity::Fixture f;
        if (!parity::load(dir, name, f)) { std::printf("%-8s cannot read the fixture\n", name.c_str()); ++fails; continue; }
        const TypeInfo ti = tlm::qtype_info(f.type);
        if (!ti.supported) { ++missing; missing_names.push_back(name); std::printf("%-8s %5d %12s\n", name.c_str(), f.type, "MISSING"); continue; }
        if ((int64_t) f.row_bytes() != row_bytes(f.type, f.cols)) {
            std::printf("%-8s row is %zu bytes, quant.h says %lld: FAIL\n", name.c_str(), f.row_bytes(), (long long) row_bytes(f.type, f.cols));
            ++fails; continue;
        }
        // (1) decoding
        size_t exact = 0, total = 0;
        double deq_err = 0;
        for (int r = 0; r < f.rows; ++r) {
            const uint8_t* row = f.raw.data() + (size_t) r * f.row_bytes();
            double rmax = 0;
            for (int k = 0; k < f.cols; ++k) { const float v = f.ref[(size_t) r * f.cols + k]; if (std::isfinite(v)) rmax = std::max(rmax, (double) std::fabs(v)); }
            for (int k = 0; k < f.cols; ++k) {
                const float want = f.ref[(size_t) r * f.cols + k];
                if (!std::isfinite(want)) continue;
                const bool blocks = ti.blk >= 32;                  // (float formats: deq takes the row and the index)
                const float got = deq(f.type, blocks ? row + (size_t) (k / ti.blk) * ti.bytes : row, blocks ? k % ti.blk : k);
                ++total;
                if (std::memcmp(&got, &want, 4) == 0 || got == want) ++exact;
                deq_err = std::max(deq_err, std::fabs((double) got - want) / (rmax > 0 ? rmax : 1.0));
            }
        }
        bool ok = deq_err <= parity::kDeqTol && total > 0;
        // (2) dot products (block formats)
        double dot_err = -1, f32_err = -1;
        if (is_block_type(f.type)) {
            const auto x = parity::activation(f.cols);
            std::vector<float> xq;
            const auto a = parity::quantize_a8(x, xq);
            dot_err = 0; f32_err = 0;
            for (int r = 0; r < f.rows; ++r) {
                if (!f.row_finite(r)) continue;
                float got = 0; int upb = 0, bytes = 0;
                if (!dot_for(f.type, f.raw.data() + (size_t) r * f.row_bytes(), f.cols, a.data(), got, upb, bytes)) { dot_err = 1e9; break; }
                if (upb * 32 != ti.blk || bytes != ti.bytes) { std::printf("%-8s wdot.cuh says %d numbers / %d bytes a block, quant.h %d / %d\n", name.c_str(), upb * 32, bytes, ti.blk, ti.bytes); dot_err = 1e9; break; }
                double d, mag, d32, mag32;
                parity::ref_dot(f, r, xq, d, mag);
                parity::ref_dot(f, r, x, d32, mag32);
                dot_err = std::max(dot_err, std::fabs(got - d) / (mag > 0 ? mag : 1.0));
                f32_err = std::max(f32_err, std::fabs(got - d32) / (mag32 > 0 ? mag32 : 1.0));
            }
            ok = ok && dot_err <= parity::kDotTol;
        }
        char ex[32], de[32] = "-", fe[32] = "-";
        std::snprintf(ex, sizeof ex, "%zu/%zu", exact, total);
        if (dot_err >= 0) std::snprintf(de, sizeof de, "%.2e", dot_err);
        if (f32_err >= 0) std::snprintf(fe, sizeof fe, "%.2e", f32_err);
        std::printf("%-8s %5d %12s %12.2e %12s %12s  %s\n", name.c_str(), f.type, ex, deq_err, de, fe, ok ? "pass" : "FAIL");
        if (ok) ++passed; else ++fails;
    }
    std::printf("\n%d formats pass, %d fail, %d in the fixtures but not in engine/quant.h", passed, fails, missing);
    for (size_t i = 0; i < missing_names.size(); ++i) std::printf("%s%s", i ? ", " : ": ", missing_names[i].c_str());
    std::printf("\n%s\n", fails ? "PARITY FAIL" : "PARITY PASS");
    return fails ? 1 : 0;
}
