// smp_expf (sampler.cuh, host-emulated) against this machine's expf for every float in [-104, 0] (the sampler's weights
// only take arguments <= 0; below -103.97 both give 0), plus -inf, NaN and -0. glibc's x86-64 FMA build is the target;
// its plain build differs from it at one input (-0x1.f8cbb2p+5), which is printed if found.
//
//     sampler_expf          (about 15 s; tests/sampler_check.sh expf)
#define TLM_HOST_EMU 1
#include "../sampler.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>

int main() {
    long n = 0, bad = 0;
    for (uint32_t u = 0x80000000u; u <= 0xC2D00000u; ++u) {        // -0 .. -104
        float x;
        std::memcpy(&x, &u, 4);
        volatile float vx = x;
        const float a = expf(vx), b = tlm::smp_expf(x);
        if (std::memcmp(&a, &b, 4) && ++bad <= 5) std::printf("x = %a: expf %a, smp_expf %a\n", x, a, b);
        ++n;
    }
    const float extra[] = {-INFINITY, NAN, 0.0f, -200.0f, -103.97f};
    for (float x : extra) {
        volatile float vx = x;
        const float a = expf(vx), b = tlm::smp_expf(x);
        if (std::memcmp(&a, &b, 4) && !(std::isnan(a) && std::isnan(b)) && ++bad <= 10) std::printf("x = %a: expf %a, smp_expf %a\n", x, a, b);
        ++n;
    }
    std::printf("%ld inputs, %ld differ\n", n, bad);
    return bad ? 1 : 0;
}
