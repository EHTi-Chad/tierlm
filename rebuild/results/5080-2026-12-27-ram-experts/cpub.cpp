// cpub.cpp: the RAM experts' processor work on made-up experts, Qwen4's sizes (E 2048, ff 512), as a check asks for it: R experts, 2 picks each. cpub THREADS
#include "cpu.h"
#include "../quant.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
using namespace tlm; using namespace tlm::cpu;
int main(int c, char** v) {
    const int E = 2048, F = 512, NE = c > 3 ? atoi(v[3]) : 900, nu = 8, n = 8, th = c > 1 ? atoi(v[1]) : 7; const int type = c > 2 ? atoi(v[2]) : T_NVFP4;
    auto rb = [&](int k) { return type == T_NVFP4 ? (size_t) k / 64 * 36 : (size_t) k / 256 * 144; };
    const size_t gu = rb(E) * 2 * F, dn = rb(F) * E;
    uint8_t* w = (uint8_t*) _aligned_malloc((gu + dn) * NE, 4096); std::mt19937 g(1);
    for (size_t i = 0; i < (gu + dn) * NE; i += 4) { unsigned x = g() & 0x3f3f3f3f; memcpy(w + i, &x, 4); }
    ExpertLayerCpu L; L.xw = E; L.ff = F; L.d = E;
    L.gate_up.base = w; L.gate_up.type = type; L.gate_up.es = gu; L.gate_up.rs = rb(E);
    L.down.base = w + gu * NE; L.down.type = type; L.down.es = dn; L.down.rs = rb(F);
    std::vector<float> x(E * n), out((size_t) n * nu * E); for (auto& f : x) f = (int) (g() % 2001 - 1000) / 500.0f;
    Pool pool(th); ExpertScratch s; double ms[4] = {}; int at = 0; std::vector<int32_t> ids(n * nu); double crc = 0;
    for (int R : {5, 13}) {
        memset(ms, 0, sizeof ms); s.ms = nullptr; const int N = 1500;
        for (int i = 0; i < N + 100; ++i) {
            if (i == 100) s.ms = ms;
            for (auto& e : ids) e = -1;
            for (int k = 0; k < 2 * R; ++k) ids[(k * 5) % (n * nu)] = (at + k / 2) % NE;
            at += R; expert_picks(pool, L, n, nu, x.data(), ids.data(), out.data(), s);
            for (int k = 0; k < n * nu; ++k) if (ids[k] >= 0) crc += out[(size_t) k * E + 7];
        }
        const double all = (ms[0] + ms[1] + ms[2] + ms[3]) * 1000 / N;
        printf("%d experts: %.1f us (rounding %.1f, gate/up %.1f, act %.1f, down %.1f), %.1f GB/s\n", R, all, ms[0] * 1000 / N, ms[1] * 1000 / N, ms[2] * 1000 / N, ms[3] * 1000 / N, (gu + dn) * R / all / 1000);
    }
    printf("sum %.6f\n", crc);
}
