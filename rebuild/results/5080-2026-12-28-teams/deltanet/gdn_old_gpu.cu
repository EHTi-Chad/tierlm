// Where the time of today's DeltaNet prompt kernels goes (prefill_gdn.cuh, gdn_tc.cuh), the kernels alone, Qwen4-35B-A3B's shape:
// each kernel as the engine launches it; then with every token reading and writing the same row (strides 0: the arithmetic
// without the memory traffic); and plain copies of the same bytes (the traffic without the arithmetic).
// Made-up numbers. Build: build.bat gdn_old_gpu.cu OUT.exe -I<repo>\engine\kernels\tests
#include "mma_rows.cuh"
#include "gdn_tc.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>
using namespace tlm;

__global__ void k_copy16(const int4 * s, int4 * d, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) d[i] = s[i];
}
__global__ void k_read16(const int4 * s, int * out, size_t n) {
    int a = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) a ^= s[i].x;
    if (a == 0x12345678) out[0] = a;
}

int main(int argc, char ** argv) {
    const int N = argc > 1 ? atoi(argv[1]) : 4096, Hk = 16, Hv = 32, S = kGdnS, CD = 2 * Hk * S + Hv * S, ps = CD + Hv * S, kc = 4, reps = argc > 2 ? atoi(argv[2]) : 20;
    cudaStream_t st; cudaStreamCreate(&st);
    int sms = 0, l2 = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0); cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0);
    std::printf("card: %d SMs, L2 %d MB; N %d tokens, Hk %d, Hv %d, S %d, CD %d, a token's row %d floats\n", sms, l2 >> 20, N, Hk, Hv, S, CD, ps);
    std::mt19937 rng(11); std::normal_distribution<float> nd;
    std::vector<float> pool(1 << 20); for (float & v : pool) v = nd(rng);
    std::vector<float> raw((size_t) N * ps), ba((size_t) N * 2 * Hv), cw((size_t) CD * kc), cs((size_t) CD * (kc - 1)), dt(Hv), A(Hv), nw(S), stt((size_t) Hv * S * S);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = pool[(i * 7 + i / 977) & 0xfffff];
    for (size_t i = 0; i < ba.size(); ++i) ba[i] = pool[(i * 13 + 5) & 0xfffff] * 1.5f;
    for (size_t i = 0; i < cw.size(); ++i) cw[i] = pool[(i * 3 + 17) & 0xfffff] * 0.5f;
    for (size_t i = 0; i < cs.size(); ++i) cs[i] = pool[(i * 5 + 29) & 0xfffff];
    for (int i = 0; i < Hv; ++i) { dt[i] = pool[i + 77]; A[i] = -0.02f - 0.5f * std::fabs(pool[i + 177]); }
    for (int i = 0; i < S; ++i) nw[i] = 1.0f + 0.1f * pool[i + 277];
    for (size_t i = 0; i < stt.size(); ++i) stt[i] = 0.1f * pool[(i * 11 + 3) & 0xfffff];
    const int nch = pf_gdn_chunks(N);
    float * d_raw, * d_ba, * d_cw, * d_cs, * d_dt, * d_A, * d_nw, * d_st, * d_cv, * d_o, * d_ctl, * d_cv0; A8g * d_oq; int * d_dummy;
    auto up = [&](float *& d, const std::vector<float> & h) { cudaMalloc((void **) &d, h.size() * 4); cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice); };
    up(d_raw, raw); up(d_ba, ba); up(d_cw, cw); up(d_cs, cs); up(d_dt, dt); up(d_A, A); up(d_nw, nw); up(d_st, stt);
    cudaMalloc((void **) &d_cv, (size_t) N * CD * 4); cudaMalloc((void **) &d_cv0, (size_t) N * CD * 4); cudaMalloc((void **) &d_o, (size_t) N * S * Hv * 4);
    cudaMalloc((void **) &d_ctl, (size_t) Hv * nch * kPfGdnCtl * 4); cudaMalloc((void **) &d_oq, (size_t) N * (S * Hv / 32) * sizeof(A8g)); cudaMalloc((void **) &d_dummy, 64);
    if (cudaGetLastError() != cudaSuccess) { std::printf("no memory\n"); return 1; }
    for (int f = 0; f < 2; ++f) {
        const cudaError_t e = cudaFuncSetAttribute(f ? (const void *) k_pf_gdn_scan_tc<true> : (const void *) k_pf_gdn_scan_tc<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gdn_tc_smem(kGtRowsMax));
        if (e != cudaSuccess) std::printf("cudaFuncSetAttribute: %s\n", cudaGetErrorString(e));
    }
    auto time = [&](std::function<void()> f) {
        f(); cudaStreamSynchronize(st);
        double best = 1e9, sum = 0;
        for (int r = 0; r < 3; ++r) {
            const auto a = std::chrono::steady_clock::now(); for (int i = 0; i < reps; ++i) f(); cudaStreamSynchronize(st);
            const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / reps; best = std::min(best, t); sum += t;
        }
        return std::make_pair(best, sum / 3);
    };
    // the kernels as the engine launches them; z: 1 = every token the same row
    auto conv = [&](int z) { k_pf_gdn_conv<<<dim3((CD + 255) / 256, (N + 63) / 64), 256, 0, st>>>(d_raw, z ? 0 : ps, N, CD, kc, d_cw, d_cs, d_cv0, z ? 0 : CD); };
    auto cst = [&] { k_pf_gdn_conv_state<<<dim3((CD + 255) / 256), 256, 0, st>>>(d_cs, d_raw, ps, N, CD, kc); };
    auto unit = [&](int z) { k_pf_gdn_unit<<<dim3((N * 2 * Hk + 7) / 8), 256, 0, st>>>(z ? d_cv0 : d_cv, z ? 0 : CD, Hk, N, 1e-6f); };
    PfGdnArgs ga; std::memset(&ga, 0, sizeof ga);
    ga.state = d_st; ga.cv = d_cv; ga.cv_stride = CD; ga.ba = d_ba; ga.ba_stride = 2 * Hv; ga.dt = d_dt; ga.A = d_A; ga.o = d_o; ga.o_stride = S * Hv; ga.ctl = d_ctl;
    ga.Hk = Hk; ga.Hv = Hv; ga.grouped = ga.ba_khead = 1; ga.N = N; ga.write_state = 0; ga.eps = 1e-6f; ga.unit = 1;
    auto args = [&](int z) { PfGdnArgs s = ga; if (z) { s.cv_stride = 0; s.ba_stride = 0; s.o_stride = 0; } return s; };
    auto prep = [&](int z) { k_pf_gdn_prep<<<dim3(Hv, nch), 128, 0, st>>>(args(z)); };
    auto scan = [&](int z) { k_pf_gdn_scan<<<dim3(Hv, S / 32), 128, 0, st>>>(args(z)); };
    auto tc = [&](int z, int full, int rb) { if (full) k_pf_gdn_scan_tc<true><<<dim3(Hv, S / rb), 4 * rb, gdn_tc_smem(rb), st>>>(args(z)); else k_pf_gdn_scan_tc<false><<<dim3(Hv, S / rb), 4 * rb, gdn_tc_smem(rb), st>>>(args(z)); };
    auto norm = [&](int z) { k_pf_gdn_norm<<<dim3(Hv, N), 128, 0, st>>>(d_o, z ? 0 : S * Hv, d_raw + CD, z ? 0 : ps, d_nw, d_oq, z ? 0 : S * Hv / 32, 1, 1e-6f); };
    // the real inputs of the later kernels, once
    conv(0); cudaStreamSynchronize(st); cudaMemcpy(d_cv, d_cv0, (size_t) N * CD * 4, cudaMemcpyDeviceToDevice); unit(0); prep(0); tc(0, 1, gdn_tc_rows(Hv, sms)); cudaStreamSynchronize(st);
    const int rb = gdn_tc_rows(Hv, sms);
    struct Row { const char * name; std::function<void()> f, f0; };
    std::vector<Row> rows = {
        {"conv", [&] { conv(0); }, [&] { conv(1); }},
        {"conv state", [&] { cst(); }, nullptr},
        {"unit (in prep's time)", [&] { unit(0); }, [&] { unit(1); }},
        {"prep", [&] { prep(0); }, [&] { prep(1); }},
        {"scan, threads", [&] { scan(0); }, [&] { scan(1); }},
        {"scan, tensor cores, two parts (the default)", [&] { tc(0, 1, rb); }, [&] { tc(1, 1, rb); }},
        {"scan, tensor cores, f16 alone (GDN_TC=2)", [&] { tc(0, 0, rb); }, [&] { tc(1, 0, rb); }},
        {"scan, two parts, 32 rows a block", [&] { tc(0, 1, 32); }, [&] { tc(1, 1, 32); }},
        {"scan, f16 alone, 32 rows a block", [&] { tc(0, 0, 32); }, [&] { tc(1, 0, 32); }},
        {"norm", [&] { norm(0); }, [&] { norm(1); }},
    };
    std::printf("ms for %d tokens, one layer (best of 3 rounds of %d, and the average); x30 layers in brackets\n", N, reps);
    for (int round = 0; round < 2; ++round)
        for (Row & r : rows) {
            const auto a = time(r.f);
            std::printf("  %-46s %.3f (avg %.3f) [%.1f]", r.name, a.first, a.second, a.first * 30);
            if (r.f0) { const auto b = time(r.f0); std::printf("   every token the same row: %.3f [%.1f]", b.first, b.first * 30); }
            std::printf("\n");
        }
    // the traffic alone: bytes read and written per kernel as it is today
    struct Cp { const char * name; double rd_mb, wr_mb; };
    const double MB = 1 << 20, tok = N;
    const Cp cps[] = {
        {"conv: reads q k v raw, writes them", tok * CD * 4 / MB, tok * CD * 4 / MB},
        {"unit: reads and writes q k", tok * 2 * Hk * S * 4 / MB, tok * 2 * Hk * S * 4 / MB},
        {"norm: reads o and z, writes 8-bit blocks", tok * 2 * Hv * S * 4 / MB, tok * (Hv * S / 32) * sizeof(A8g) / MB},
    };
    for (const Cp & c : cps) {
        const size_t nr = (size_t) (c.rd_mb * MB / 16), nw_ = (size_t) (c.wr_mb * MB / 16);
        const auto a = time([&] { k_copy16<<<sms * 8, 256, 0, st>>>((const int4 *) d_raw, (int4 *) d_cv0, nw_); if (nr > nw_) k_read16<<<sms * 8, 256, 0, st>>>((const int4 *) d_raw + nw_, d_dummy, nr - nw_); });
        std::printf("  plain copy, %-42s read %.0f MB, write %.0f MB: %.3f ms [%.1f], %.0f GB/s\n", c.name, c.rd_mb, c.wr_mb, a.first, a.first * 30, (c.rd_mb + c.wr_mb) / 1024 / a.first * 1000);
    }
    std::printf("%s\n", cudaGetErrorString(cudaGetLastError()));
    return 0;
}
