// Kernel parity tests: what the CPU and GPU tests share (fixtures, activations, the reference dot product).
// Include after engine/wdot.cuh (which brings quant.h and gpu.h).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace parity {

struct Fixture {
    std::string name;
    int type = -1, rows = 0, cols = 0;
    std::vector<uint8_t> raw;       // rows x row_bytes, the GGUF layout
    std::vector<float> ref;         // rows x cols, gguf-py's decoding (or the format's definition)
    size_t row_bytes() const { return raw.size() / (size_t) rows; }
    bool row_finite(int r) const {
        for (int k = 0; k < cols; ++k) if (!std::isfinite(ref[(size_t) r * cols + k])) return false;
        return true;
    }
};

inline bool load(const std::string& dir, const std::string& name, Fixture& f) {
    std::ifstream b(dir + "/" + name + ".bin", std::ios::binary), g(dir + "/" + name + ".f32", std::ios::binary);
    if (!b || !g) return false;
    char magic[4];
    int32_t h[3];
    b.read(magic, 4);
    b.read((char*) h, 12);
    if (!b || std::memcmp(magic, "TLMF", 4) != 0) return false;
    f.name = name; f.type = h[0]; f.rows = h[1]; f.cols = h[2];
    f.raw.assign(std::istreambuf_iterator<char>(b), std::istreambuf_iterator<char>());
    f.ref.resize((size_t) f.rows * f.cols);
    g.read((char*) f.ref.data(), (std::streamsize) (f.ref.size() * sizeof(float)));
    return (bool) g && !f.raw.empty() && f.raw.size() % (size_t) f.rows == 0;
}

inline std::vector<std::string> manifest(const std::string& dir) {
    std::vector<std::string> v;
    std::ifstream m(dir + "/manifest.txt");
    for (std::string s; std::getline(m, s);) if (!s.empty()) v.push_back(s);
    return v;
}

// The activation: cols floats, N(0, 1), the same for every run (seeded)
inline std::vector<float> activation(int cols, unsigned seed = 7) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) cols);
    for (float& v : x) v = nd(rng);
    return x;
}

// 8-bit activation blocks, as the GPU's a8_store makes them (wdot.cuh): d = max|x| / 127, q = round(x / d),
// s0/s1 = d * sum of each half's q. Also returns the activation as those blocks stand for it (q * d).
inline std::vector<tlm::A8g> quantize_a8(const std::vector<float>& x, std::vector<float>& xq) {
    const size_t nb = x.size() / 32;
    std::vector<tlm::A8g> a(nb);
    xq.assign(x.size(), 0.0f);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.0f;
        int s0 = 0, s1 = 0;
        for (int i = 0; i < 32; ++i) {
            const int q = amax == 0.0f ? 0 : (int) std::round(x[b * 32 + i] / d);
            a[b].q[i] = (int8_t) q;
            (i < 16 ? s0 : s1) += q;
            xq[b * 32 + i] = (float) q * d;
        }
        a[b].d = d; a[b].s0 = d * (float) s0; a[b].s1 = d * (float) s1; a[b].pad = 0.0f;
    }
    return a;
}

// The reference dot of row r with v, in double, and the sum of |products| (the scale its error is measured against)
inline void ref_dot(const Fixture& f, int r, const std::vector<float>& v, double& dot, double& mag) {
    dot = 0; mag = 0;
    for (int k = 0; k < f.cols; ++k) {
        const double p = (double) f.ref[(size_t) r * f.cols + k] * v[k];
        dot += p; mag += std::fabs(p);
    }
}

// Tolerances (README "Kernel parity"): decoding must equal the definition to within 1e-6 of the row's largest value
// (it is exact on every format so far); a dot product with 8-bit activations within 1e-5 of the sum of |products|.
constexpr double kDeqTol = 1e-6, kDotTol = 1e-5, kGpuVsCpuTol = 1e-6;

} // namespace parity
