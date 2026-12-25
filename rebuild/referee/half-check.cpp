// half-check.cpp: src/bf16_q8.h's conversions against the processor's own (F16C), every value there is: 4,294,967,296 floats, 65,536 halves. NaNs only as NaNs.
// cl /O2 /EHsc /std:c++17 /arch:AVX2 rebuild\referee\half-check.cpp   (a few seconds, no graphics card)
#include "../../src/bf16_q8.h"
#include <immintrin.h>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>
int main() {
    std::atomic<long long> bad{0}, n{0};
    std::vector<std::thread> th;
    for (uint32_t w = 0; w < 8; ++w) th.emplace_back([&, w] {
        long long b = 0, c = 0;
        for (uint64_t x = (uint64_t)w << 29; x < (uint64_t)(w + 1) << 29; x += 8) {
            const __m256i v = _mm256_add_epi32(_mm256_set1_epi32((int)(uint32_t)x), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            uint16_t want[8]; float f[8];
            _mm256_storeu_ps(f, _mm256_castsi256_ps(v));
            _mm_storeu_si128((__m128i*)want, _mm256_cvtps_ph(_mm256_castsi256_ps(v), 0));
            for (int i = 0; i < 8; ++i, ++c) { const uint16_t o = tierlm::half_of(f[i]); if (o != want[i] && !((o & 0x7fff) > 0x7c00 && (want[i] & 0x7fff) > 0x7c00)) ++b; }
        }
        bad += b; n += c;
    });
    for (auto& t : th) t.join();
    long long back = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float a = tierlm::float_of_half((uint16_t)h), b = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
        if (std::memcmp(&a, &b, 4) && !(a != a && b != b)) ++back;
    }
    std::printf("to half: %lld values, %lld different; from half: 65536, %lld different\n", (long long)n, (long long)bad, back);
    return bad || back;
}
