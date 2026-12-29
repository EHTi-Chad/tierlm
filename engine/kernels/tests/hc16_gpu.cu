// The mixers of a prompt piece on a card, Qwen4-35B-A3B's shape (4 streams of 2,048, rank 256; 4,096 tokens, 1,024 at a time as the engine runs them):
//   1. where the float kernels' time goes: the norm without its arithmetic and without its loads;
//   2. the BF16 streams (prefill_hc16.cuh) against the float ones (prefill_hc.cuh): each kernel's time, a whole mixer's time;
//   3. the BF16 path against an exact computation on the processor, with the card's shared memory poisoned first.
// hc16_gpu.bat OUTDIR
#include "../prefill_hc16.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>
using namespace tlm;

// --- measuring kernels: k_pf_hc_norm1<8> with parts taken out ---
// loads and stores only: X and add read, X written, 8-bit blocks written (no sums, no root, no rounding)
__global__ void __launch_bounds__(256) k_t_norm_noarith(const PfHcArgs p) {
    const int k = (int) blockIdx.x, c = (int) blockIdx.y, tid = (int) threadIdx.x, lane = tid & 31;
    float * X = p.X + ((size_t) c * p.HC + k) * p.E + tid;
    float x[8];
    for (int j = 0; j < 8; ++j) x[j] = X[j * 256];
    const float * ad = p.add + (size_t) c * p.E + tid;
    for (int j = 0; j < 8; ++j) x[j] += ad[j * 256];
    for (int j = 0; j < 8; ++j) X[j * 256] = x[j];
    A8g * q = p.xq + (((size_t) c * p.HC + k) * p.E + tid) / 32;
    for (int j = 0; j < 8; ++j) { A8g * a = q + j * 8; a->q[lane] = (int8_t) __float_as_int(x[j]); if (lane == 0) { a->d = x[j]; a->s0 = x[j]; a->pad = 0.0f; } if (lane == 16) a->s1 = x[j]; }
}
// arithmetic and the 8-bit stores only: nothing read from the streams or the block output, the streams not written
__global__ void __launch_bounds__(256) k_t_norm_noload(const PfHcArgs p) {
    TLM_SHARED float scratch[8];
    TLM_SHARED float rs;
    const int k = (int) blockIdx.x, c = (int) blockIdx.y, tid = (int) threadIdx.x, lane = tid & 31;
    float x[8], ss = 0.0f;
    for (int j = 0; j < 8; ++j) x[j] = (float) ((tid * 37 + j * 11 + c * 5 + k) % 201 - 100) * 0.01f;
    const float inj = p.eps * 1e5f;
    for (int j = 0; j < 8; ++j) x[j] += x[(j + 1) & 7] * inj;
    for (int j = 0; j < 8; ++j) ss += x[j] * x[j];
    ss = tlm_warp_sum(ss);
    if (lane == 0) scratch[tid / 32] = ss;
    __syncthreads();
    if (tid < 32) { const float v = tlm_warp_sum(lane < 8 ? scratch[lane] : 0.0f); if (lane == 0) { rs = k_rsqrt(v / (float) p.E + p.eps); p.rn[(size_t) c * p.HC + k] = rs; } }
    __syncthreads();
    const float r = rs;
    const float * w = p.w + (size_t) k * p.E + tid;
    A8g * q = p.xq + (((size_t) c * p.HC + k) * p.E + tid) / 32;
    for (int j = 0; j < 8; ++j) a8_put(q + j * 8, x[j] * r * w[j * 256]);
}
// the float norm's loads alone (one number written a block)
__global__ void __launch_bounds__(256) k_t_norm_loads(const PfHcArgs p) {
    const int k = (int) blockIdx.x, c = (int) blockIdx.y, tid = (int) threadIdx.x;
    const float * X = p.X + ((size_t) c * p.HC + k) * p.E + tid;
    float s = 0.0f;
    for (int j = 0; j < 8; ++j) s += X[j * 256];
    const float * ad = p.add + (size_t) c * p.E + tid;
    for (int j = 0; j < 8; ++j) s += ad[j * 256];
    s = tlm_warp_sum(s);
    if (tid == 0) p.rn[(size_t) c * p.HC + k] = s;
}
// k_pf_hc_upgate<true, true> with parts taken out. MODE bits: 1 the streams not read, 2 no gates (the sums go out as they are), 4 h and its 8-bit blocks not written
// (one number a warp), 8 no tile products, 16 nothing loaded for the product either (16 includes 8)
template <int MODE>
__global__ void TLM_LB1(512) k_t_upgate(const PfHcArgs p, const GemmArgs u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    TLM_DYN_SMEM(uint8_t, raw);
    Gq8Stage<true> * sm = (Gq8Stage<true> *) raw;
    PfUpGate & ug = *(PfUpGate *) (raw + 2 * sizeof(Gq8Stage<true>));
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, wr = warp / 4, wc = warp % 4, g = lane >> 2, t = lane & 3;
    const int e0 = (int) blockIdx.y * 32, c0 = (int) blockIdx.x * kGq8B, el = 8 * wr + g, nst = u.K / (32 * kGq8Units);
    auto issue_w = [&](int buf, int s) {
        for (int i = tid; i < kGq8B * 17; i += kGq8Threads) {
            const int r = i / 17, pc = i % 17, row = r % 32 / 8 * p.E + e0 + r / 32 * 8 + r % 8;
            gq8_copy8(sm[buf].w + r * kGq8Pitch + 8 * pc, u.w + (int64_t) row * u.row_bytes + (int64_t) s * kGq8Row + 8 * pc);
        }
    };
    if (!(MODE & 16)) issue_w(0, 0);
    if (tid < 4 * 32) ug.w[tid / 32][lane] = p.w[(size_t) (tid / 32) * p.E + e0 + lane];
    if (!(MODE & 16)) gq8_issue_x<true>(sm[0], u, c0, 0);
    tlm_cp_async_commit();
    if (nst > 1 && !(MODE & 16)) { issue_w(1, 1); gq8_issue_x<true>(sm[1], u, c0, 1); }
    tlm_cp_async_commit();
    { const int c = tid / 4; ug.rn[c][tid % 4] = c0 + c < u.N ? p.rn[(size_t) (c0 + c) * 4 + tid % 4] : 0.0f; }
    float x[4][2][4], acc[2][4][4];
    for (int j = 0; j < 4; ++j)
        for (int o = 0; o < 2; ++o) {
            const int c = c0 + 32 * wc + 8 * j + 2 * t + o;
            for (int k = 0; k < 4; ++k) {
                const size_t at = ((size_t) c * 4 + k) * p.E + e0 + el;
                if (MODE & 1) x[j][o][k] = (float) ((unsigned) at & 255u) * 0.01f - 1.0f;
                else x[j][o][k] = c < u.N ? __uint_as_float((uint32_t) ((const uint16_t *) p.X)[at] << 16) : 0.0f;
            }
        }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = (MODE & 24) ? x[j][i][0] : 0.0f;
    for (int s = 0; s < nst; ++s) {
        tlm_cp_async_wait<1>();
        __syncthreads();
        if (!(MODE & 24)) gq8_mul<true>(sm[s & 1], wr, wc, g, t, acc);
        __syncthreads();
        if (s + 2 < nst && !(MODE & 16)) { issue_w(s & 1, s + 2); gq8_issue_x<true>(sm[s & 1], u, c0, s + 2); }
        tlm_cp_async_commit();
    }
    float * out = (float *) raw;
    for (int j = 0; j < 4; ++j)
        for (int o = 0; o < 2; ++o) {
            const int c = 32 * wc + 8 * j + 2 * t + o;
            float v = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const float a = acc[k >> 1][j][2 * (k & 1) + o] * u.scale;
                v = tlm_fma((MODE & 2) ? a : k_sigm(a), x[j][o][k] * ug.rn[c][k] * ug.w[k][el], v);
            }
            out[c * kPfUgPitch + el] = v * p.s;
        }
    __syncthreads();
    if (MODE & 4) { float v = 0.0f; for (int q = warp; q < kGq8B; q += kGq8Threads / 32) v += out[q * kPfUgPitch + lane]; if (lane == 0) p.h[(size_t) (c0 + warp) * p.E + e0] = v; }
    else
    for (int q = warp; q < kGq8B && c0 + q < u.N; q += kGq8Threads / 32) {
        const float v = out[q * kPfUgPitch + lane];
        const size_t at = (size_t) (c0 + q) * p.E + e0;
        p.h[at + lane] = v;
        a8_put(p.hq + at / 32, v);
    }
    tlm_cp_async_wait<0>();
#endif
}
// shared memory filled with numbers that aren't numbers, on every SM
__global__ void k_poison() { TLM_DYN_SMEM(uint32_t, sm); for (int i = (int) threadIdx.x; i < 96 * 1024 / 4; i += (int) blockDim.x) sm[i] = 0x7fc00000u + (uint32_t) i; __syncthreads(); }

static uint16_t f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
static float h2f_(uint16_t h) { return __half2float(__ushort_as_half(h)); }
static uint16_t bf_of(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static float bf_f(uint16_t h) { const uint32_t u = (uint32_t) h << 16; float f; memcpy(&f, &u, 4); return f; }
static std::vector<float> pool;
static void make_q8(int rows, int K, float sigma, uint64_t salt, std::vector<uint8_t> & w, std::vector<float> & wf_) {
    w.assign((size_t) rows * K / 32 * 34, 0); wf_.assign((size_t) rows * K, 0);
    for (size_t b = 0; b < w.size() / 34; ++b) {
        float v[32], mx = 0;
        for (int i = 0; i < 32; ++i) { v[i] = pool[(b * 32 * 3 + i + b / 1013 + salt) & 0xfffff] * sigma; mx = std::max(mx, std::fabs(v[i])); }
        const uint16_t h = f2h(mx / 127); const float d = h2f_(h); memcpy(&w[b * 34], &h, 2);
        for (int i = 0; i < 32; ++i) { const int q = (int) std::lround(v[i] / d); w[b * 34 + 2 + i] = (uint8_t) (int8_t) std::max(-127, std::min(127, q)); wf_[b * 32 + i] = (float) (int8_t) w[b * 34 + 2 + i] * d; }
    }
}
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while (0)
template <class T> static T * dev(size_t n) { T * p = nullptr; if (cudaMalloc((void **) &p, n * sizeof(T)) != cudaSuccess) { std::printf("no memory on the card\n"); std::exit(1); } return p; }

int main(int argc, char ** argv) {
    // hc16_gpu [columns a slice, 1024] [pieces of K in the down product, 8]: the engine's are 512 / 16, 1024 / 8, 2048 / 4
    const int N = 4096, SUB = argc > 1 ? std::atoi(argv[1]) : 1024, HC = 4, E = 2048, R = 256, KH = HC * E, PARTS = argc > 2 ? std::atoi(argv[2]) : 8;
    if (SUB < 128 || SUB % 128 || N % SUB || PARTS < 1 || 64 % PARTS) { std::printf("slices of 128 n columns that divide %d; 1, 2, 4 .. 64 pieces\n", N); return 1; }
    std::printf("slices of %d columns, the down product in %d pieces of K\n", SUB, PARTS);
    const float EPS = 1e-6f, S = 1.0f / HC;
    cudaStream_t st; CK(cudaStreamCreate(&st));
    int l2 = 0, sms = 0; cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    std::printf("card: %d SMs, L2 %.1f MB\n", sms, l2 / 1048576.0);
    CK(cudaFuncSetAttribute((const void *) k_gemm_q8<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_q8_smem(true)));
    CK(cudaFuncSetAttribute((const void *) k_pf_hc_upgate<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf_upgate_smem(true)));
    CK(cudaFuncSetAttribute((const void *) k_pf_hc_upgate<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf_upgate_smem(true)));
    CK(cudaFuncSetAttribute((const void *) k_poison, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    std::mt19937 rng(11); std::normal_distribution<float> nd;
    pool.resize(1 << 20); for (float & v : pool) v = nd(rng);
    // host data: streams of different sizes with a few large numbers, a block output, the shares, the norm's weights, the matrices
    std::vector<float> hX((size_t) N * KH), hadd((size_t) N * E), hinj((size_t) N * HC), hw(KH);
    for (size_t i = 0; i < hX.size(); ++i) hX[i] = pool[(i * 7 + i / 977) & 0xfffff] * (1.0f + (float) (i / E % HC)) * (i % E % 97 == 5 ? 12.0f : 1.0f);
    for (size_t i = 0; i < hadd.size(); ++i) hadd[i] = pool[(i * 13 + i / 401 + 99) & 0xfffff] * 0.3f;
    for (size_t i = 0; i < hinj.size(); ++i) hinj[i] = 1.0f + 0.9f * std::tanh(pool[(i * 5 + 7) & 0xfffff]);
    for (int i = 0; i < KH; ++i) hw[i] = 1.0f + 0.3f * pool[(i * 3 + 12345) & 0xfffff];
    std::vector<uint8_t> wdown, wup; std::vector<float> fdown, fup;
    make_q8(R + HC, KH, 0.02f, 0, wdown, fdown); make_q8(KH, R, 0.05f, 777, wup, fup);
    std::vector<uint16_t> hX16(hX.size()); for (size_t i = 0; i < hX.size(); ++i) hX16[i] = bf_of(hX[i]);
    const int64_t rb_down = KH / 32 * 34, rb_up = R / 32 * 34;
    // card
    float * X = dev<float>((size_t) N * KH), * add = dev<float>((size_t) N * E), * w = dev<float>(KH); uint16_t * wi = dev<uint16_t>((size_t) KH * HC);
    uint16_t * X16 = dev<uint16_t>((size_t) N * KH);
    uint8_t * dwd = dev<uint8_t>(wdown.size()), * dwu = dev<uint8_t>(wup.size());
    float * injf[2], * rn[2], * dn[2], * h[2], * injd = dev<float>((size_t) SUB * HC * HC); A8g * xq[2], * zq[2], * hq[2];
    for (int v = 0; v < 2; ++v) { injf[v] = dev<float>((size_t) N * HC); rn[v] = dev<float>((size_t) SUB * HC); dn[v] = dev<float>((size_t) PARTS * SUB * (R + HC)); h[v] = dev<float>((size_t) N * E);
        xq[v] = dev<A8g>((size_t) SUB * KH / 32); zq[v] = dev<A8g>((size_t) SUB * R / 32); hq[v] = dev<A8g>((size_t) N * E / 32); }
    auto fresh = [&]() { cudaMemcpy(X, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(X16, hX16.data(), hX16.size() * 2, cudaMemcpyHostToDevice);
        for (int v = 0; v < 2; ++v) cudaMemcpy(injf[v], hinj.data(), hinj.size() * 4, cudaMemcpyHostToDevice); };
    fresh();
    CK(cudaMemcpy(add, hadd.data(), hadd.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, hw.data(), KH * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dwd, wdown.data(), wdown.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dwu, wup.data(), wup.size(), cudaMemcpyHostToDevice));
    k_pf_hc16_wi<<<(KH + 255) / 256, 256, 0, st>>>(dwd + (int64_t) R * rb_down, rb_down, (int) T_Q8_0, 32, 34, KH, HC, wi);
    CK(cudaStreamSynchronize(st));

    // --- the two pipelines, a slice of SUB columns from c0 ---
    auto oldA = [&](int c0, bool with_add) { PfHcArgs a; std::memset(&a, 0, sizeof a);
        a.X = X + (size_t) c0 * KH; a.w = w; a.rn = rn[0]; a.xq = xq[0]; if (with_add) { a.add = add + (size_t) c0 * E; a.add_inj = injf[0] + (size_t) c0 * HC; }
        a.d = dn[0]; a.d_stride = R + HC; a.zq = zq[0]; a.h = h[0] + (size_t) c0 * E; a.hq = hq[0] + (size_t) c0 * E / 32; a.injf = injf[0] + (size_t) c0 * HC;
        a.E = E; a.HC = HC; a.rank = R; a.s = S; a.eps = EPS; a.d_parts = PARTS; a.part_stride = (int64_t) SUB * (R + HC); return a; };
    auto newA = [&](int c0, bool with_add) { PfHc16Args a; std::memset(&a, 0, sizeof a);
        a.X = X16 + (size_t) c0 * KH; a.w = w; a.rn = rn[1]; a.xq = xq[1]; if (with_add) { a.add = add + (size_t) c0 * E; a.add_inj = injf[1] + (size_t) c0 * HC; }
        a.wi = wi; a.injd = injd; a.d = dn[1]; a.d_stride = R; a.d_parts = PARTS; a.part_stride = (int64_t) SUB * R; a.zq = zq[1]; a.injf = injf[1] + (size_t) c0 * HC;
        a.E = E; a.HC = HC; a.rank = R; a.s = S; a.eps = EPS; return a; };
    auto downA = [&](int v, int M, int parts) { GemmArgs p; std::memset(&p, 0, sizeof p); p.w = dwd; p.row_bytes = rb_down; p.M = M; p.K = KH; p.x = xq[v]; p.x_stride = KH / 32; p.y = dn[v]; p.y_stride = M; p.scale = 1; p.N = SUB; (void) parts; return p; };
    auto upA = [&](int v) { GemmArgs u; std::memset(&u, 0, sizeof u); u.w = dwu; u.row_bytes = rb_up; u.M = KH; u.K = R; u.x = zq[v]; u.x_stride = R / 32; u.scale = 1; u.N = SUB; return u; };
    auto o_norm = [&](int c0, bool wa) { k_pf_hc_norm1<8><<<dim3(HC, SUB), 256, 0, st>>>(oldA(c0, wa)); };
    auto o_down = [&](int M, int parts) { k_gemm_q8<true><<<dim3(SUB / 128, (M + 127) / 128, parts), 512, gemm_q8_smem(true), st>>>(downA(0, M, parts), (int64_t) SUB * M); };
    auto o_z = [&](int c0) { k_pf_hc_z<<<SUB, 256, 0, st>>>(oldA(c0, true)); };
    auto o_ug = [&](int c0) { k_pf_hc_upgate<true, false><<<dim3(SUB / 128, E / 32), 512, pf_upgate_smem(true), st>>>(oldA(c0, true), upA(0)); };
    auto n_norm = [&](int c0, bool wa, bool inj) { PfHc16Args a = newA(c0, wa); if (!inj) a.wi = nullptr; k_pf_hc16_norm<1><<<dim3(HC, SUB), 256, 0, st>>>(a); };
    auto n_down = [&]() { k_gemm_q8<true><<<dim3(SUB / 128, R / 128, PARTS), 512, gemm_q8_smem(true), st>>>(downA(1, R, PARTS), (int64_t) SUB * R); };
    auto n_z = [&](int c0) { k_pf_hc16_z<<<SUB, 256, 0, st>>>(newA(c0, true)); };
    auto n_ug = [&](int c0) { PfHcArgs a = oldA(c0, true); a.X = (float *) (X16 + (size_t) c0 * KH); a.rn = rn[1]; a.h = h[1] + (size_t) c0 * E; a.hq = hq[1] + (size_t) c0 * E / 32;
        k_pf_hc_upgate<true, true><<<dim3(SUB / 128, E / 32), 512, pf_upgate_smem(true), st>>>(a, upA(1)); };
    // ms for one mixer over all N columns (f is given each slice's first column), the best of 3 runs of 10
    auto time = [&](std::function<void(int)> f) { double best = 1e9;
        for (int t = 0; t < 4; ++t) { cudaStreamSynchronize(st); const auto a = std::chrono::steady_clock::now(); for (int i = 0; i < 10; ++i) for (int c0 = 0; c0 < N; c0 += SUB) f(c0); cudaStreamSynchronize(st);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / 10; if (t) best = std::min(best, ms); }
        return best; };
    const double GB = 1e-9, x_gb = (double) N * KH * 4 * GB, a_gb = (double) N * E * 4 * GB, q_gb = (double) N * KH / 32 * 48 * GB;
    std::printf("\n1. the float norm (k_pf_hc_norm1<8>), ms a mixer of %d columns (x 80 mixers a piece in Qwen4-35B-A3B)\n", N);
    const double t_full = time([&](int c) { o_norm(c, true); }), t_noadd = time([&](int c) { o_norm(c, false); });
    const double t_noar = time([&](int c) { k_t_norm_noarith<<<dim3(HC, SUB), 256, 0, st>>>(oldA(c, true)); });
    const double t_nold = time([&](int c) { k_t_norm_noload<<<dim3(HC, SUB), 256, 0, st>>>(oldA(c, true)); });
    const double t_lds = time([&](int c) { k_t_norm_loads<<<dim3(HC, SUB), 256, 0, st>>>(oldA(c, true)); });
    std::printf("   as it is, with a block output to add   %.3f ms  (moves %.2f GB: %.0f GB/s)\n", t_full, 2 * x_gb + a_gb + q_gb, (2 * x_gb + a_gb + q_gb) / t_full * 1e3);
    std::printf("   as it is, nothing to add (X not written) %.3f ms  (moves %.2f GB: %.0f GB/s)\n", t_noadd, x_gb + q_gb, (x_gb + q_gb) / t_noadd * 1e3);
    std::printf("   loads and stores only, no arithmetic    %.3f ms\n", t_noar);
    std::printf("   its loads alone                         %.3f ms  (%.2f GB: %.0f GB/s)\n", t_lds, x_gb + a_gb, (x_gb + a_gb) / t_lds * 1e3);
    std::printf("   arithmetic and 8-bit stores, no loads   %.3f ms\n", t_nold);
    fresh();
    std::printf("\n2. BF16 streams against floats, ms a mixer of %d columns, each kernel alone\n", N);
    const double tn0 = time([&](int c) { n_norm(c, true, false); }), tn1 = time([&](int c) { n_norm(c, true, true); }), tn2 = time([&](int c) { n_norm(c, false, true); });
    std::printf("   norm:    float %.3f | BF16 %.3f, with the inject rows' products %.3f (nothing to add: float %.3f, BF16 %.3f)\n", t_full, tn0, tn1, t_noadd, tn2);
    const double td260 = time([&](int) { o_down(R + HC, PARTS); }), td256 = time([&](int) { n_down(); }), td4 = time([&](int) { o_down(R, 4); }), td16 = time([&](int) { o_down(R, 16); });
    std::printf("   down:    %d rows in %d pieces %.3f | %d rows %.3f (in 4 pieces %.3f, in 16 %.3f)\n", R + HC, PARTS, td260, R, td256, td4, td16);
    const double tz0 = time([&](int c) { o_z(c); }), tz1 = time([&](int c) { n_z(c); });
    std::printf("   z:       float %.3f | BF16 %.3f\n", tz0, tz1);
    const double tu0 = time([&](int c) { o_ug(c); }), tu1 = time([&](int c) { n_ug(c); });
    std::printf("   up+gate: float %.3f | BF16 %.3f\n", tu0, tu1);
    {
        const int modes[] = {1, 2, 4, 8, 16, 1 | 2 | 4, 1 | 2 | 4 | 16};
        const char * what[] = {"streams not read", "no gates (no exp)", "h and its blocks not written", "no tile products", "no products and nothing loaded for them", "product alone: its loads and tiles, no streams, gates or output", "an empty block: no loads, products, streams, gates or output"};
        int i = 0;
#define UG(M) { CK(cudaFuncSetAttribute((const void *) k_t_upgate<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf_upgate_smem(true))); \
        const double t = time([&](int c0) { PfHcArgs a = oldA(c0, true); a.X = (float *) (X16 + (size_t) c0 * KH); a.rn = rn[1]; a.h = h[1] + (size_t) c0 * E; a.hq = hq[1] + (size_t) c0 * E / 32; \
            k_t_upgate<M><<<dim3(SUB / 128, E / 32), 512, pf_upgate_smem(true), st>>>(a, upA(1)); }); std::printf("   up+gate, BF16, %-70s %.3f ms\n", what[i++], t); (void) modes; }
        UG(1) UG(2) UG(4) UG(8) UG(16) UG(7) UG(23)
#undef UG
    }
    fresh();
    double to[3], tn[3];
    for (int r = 0; r < 3; ++r) {
        to[r] = time([&](int c) { o_norm(c, true); o_down(R + HC, PARTS); o_z(c); o_ug(c); });
        tn[r] = time([&](int c) { n_norm(c, true, true); n_down(); n_z(c); n_ug(c); });
    }
    std::printf("   a whole mixer, in turns: float %.3f %.3f %.3f | BF16 %.3f %.3f %.3f ms  (x 80: %.1f against %.1f ms a piece)\n", to[0], to[1], to[2], tn[0], tn[1], tn[2], 80 * std::min(to[0], std::min(to[1], to[2])), 80 * std::min(tn[0], std::min(tn[1], tn[2])));

    // --- 3. right? one mixer from fresh streams, shared memory poisoned before each kernel, against the processor ---
    fresh();
    auto poison = [&]() { k_poison<<<sms * 4, 256, 96 * 1024, st>>>(); };
    std::vector<int> toks = {0, 1, 517, SUB - 1, SUB, 2050, 4095};
    std::vector<uint16_t> gX16((size_t) N * KH); std::vector<float> gh[2], ginjf((size_t) N * HC);
    std::vector<float> grn(SUB * HC), ginjd(SUB * HC * HC), gdn((size_t) PARTS * SUB * R); std::vector<A8g> gxq((size_t) SUB * KH / 32), gzq((size_t) SUB * R / 32), ghq((size_t) N * E / 32);
    double worst[8] = {0, 0, 0, 0, 0, 0, 0, 0}; long bad_bits = 0, bad_sums = 0;
    for (int c0 = 0; c0 < N; c0 += SUB) {
        poison(); o_norm(c0, true); poison(); o_down(R + HC, PARTS); poison(); o_z(c0); poison(); o_ug(c0);
        poison(); n_norm(c0, true, true); poison(); n_down(); poison(); n_z(c0); poison(); n_ug(c0);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(grn.data(), rn[1], grn.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ginjd.data(), injd, ginjd.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gdn.data(), dn[1], gdn.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(gxq.data(), xq[1], gxq.size() * sizeof(A8g), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gzq.data(), zq[1], gzq.size() * sizeof(A8g), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gX16.data(), X16, gX16.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ginjf.data(), injf[1], ginjf.size() * 4, cudaMemcpyDeviceToHost));
        for (int v = 0; v < 2; ++v) { gh[v].resize((size_t) N * E); CK(cudaMemcpy(gh[v].data(), h[v], gh[v].size() * 4, cudaMemcpyDeviceToHost)); }
        CK(cudaMemcpy(ghq.data(), hq[1], ghq.size() * sizeof(A8g), cudaMemcpyDeviceToHost));
        for (int c : toks) {
            if (c < c0 || c >= c0 + SUB) continue;
            const int cl = c - c0;
            std::vector<double> xn(KH), zx(R), g(KH);
            double dsum[4] = {0, 0, 0, 0};
            for (int k = 0; k < HC; ++k) {
                double ss = 0; std::vector<float> xs(E);
                for (int e = 0; e < E; ++e) {                                   // the write: exactly these bits
                    const size_t i = ((size_t) c * HC + k) * E + e;
                    const uint16_t want = bf_of(std::fmaf(hadd[(size_t) c * E + e], hinj[(size_t) c * HC + k], bf_f(hX16[i])));
                    if (want != gX16[i]) ++bad_bits;
                    xs[e] = bf_f(want); ss += (double) xs[e] * xs[e];
                }
                const double r = 1.0 / std::sqrt(ss / E + EPS);
                worst[0] = std::max(worst[0], std::fabs(grn[cl * HC + k] / r - 1));
                for (int b = 0; b < E / 32; ++b) {
                    const A8g & a = gxq[((size_t) cl * KH + k * E) / 32 + b];
                    double amax = 0; int s0 = 0, s1 = 0;
                    for (int i = 0; i < 32; ++i) { xn[k * E + b * 32 + i] = xs[b * 32 + i] * r * hw[k * E + b * 32 + i]; amax = std::max(amax, std::fabs(xn[k * E + b * 32 + i])); (i < 16 ? s0 : s1) += a.q[i]; }
                    worst[1] = std::max(worst[1], std::fabs(a.d * 127 / amax - 1));
                    for (int i = 0; i < 32; ++i) worst[2] = std::max(worst[2], std::fabs(a.q[i] * (double) a.d - xn[k * E + b * 32 + i]) / (amax / 127));     // in steps: at most 0.5
                    if (a.s0 != a.d * (float) s0 || a.s1 != a.d * (float) s1 || a.pad != 0.0f) ++bad_sums;
                }
                for (int j = 0; j < HC; ++j) { double d = 0, n2 = 0; for (int e = 0; e < E; ++e) { const double t = xn[k * E + e] * bf_f(bf_of(fdown[(size_t) (R + j) * KH + k * E + e])); d += t; n2 += t * t; }
                    worst[3] = std::max(worst[3], std::fabs(ginjd[(cl * HC + k) * HC + j] - d) / std::sqrt(n2)); dsum[j] += d; }
            }
            for (int j = 0; j < HC; ++j) worst[4] = std::max(worst[4], std::fabs(ginjf[(size_t) c * HC + j] / (2.0 / (1.0 + std::exp(-dsum[j] * S))) - 1));
            // the down product from the card's own 8-bit blocks, then z
            double zmax = 0, derr = 0, dn2 = 0;
            for (int i = 0; i < R; ++i) { double d = 0; for (int e = 0; e < KH; ++e) { const A8g & a = gxq[((size_t) cl * KH + e) / 32]; d += (double) a.q[e % 32] * a.d * fdown[(size_t) i * KH + e]; }
                double got = 0; for (int q = 0; q < PARTS; ++q) got += gdn[(size_t) q * SUB * R + (size_t) cl * R + i];
                derr += (got - d) * (got - d); dn2 += d * d; const double x = d * S; zx[i] = x / (1.0 + std::exp(-x)); zmax = std::max(zmax, std::fabs(zx[i])); }
            worst[5] = std::max(worst[5], std::sqrt(derr / dn2));
            for (int i = 0; i < R; ++i) { const A8g & a = gzq[((size_t) cl * R + i) / 32]; double am = 0; for (int q = i / 32 * 32; q < i / 32 * 32 + 32; ++q) am = std::max(am, std::fabs(zx[q])); worst[6] = std::max(worst[6], std::fabs(a.q[i % 32] * (double) a.d - zx[i]) / (am / 127)); }
            // up and gate from the card's own z blocks
            double herr = 0, hn2 = 0;
            for (int e = 0; e < E; ++e) { double v = 0;
                for (int k = 0; k < HC; ++k) { double gsum = 0; for (int i = 0; i < R; ++i) { const A8g & a = gzq[((size_t) cl * R + i) / 32]; gsum += (double) a.q[i % 32] * a.d * fup[(size_t) (k * E + e) * R + i]; }
                    v += 1.0 / (1.0 + std::exp(-gsum)) * xn[k * E + e]; }
                v *= S; const double got = gh[1][(size_t) c * E + e]; herr += (got - v) * (got - v); hn2 += v * v; }
            worst[7] = std::max(worst[7], std::sqrt(herr / hn2));
        }
    }
    double dif = 0, n2 = 0; for (size_t i = 0; i < gh[0].size(); ++i) { dif += ((double) gh[0][i] - gh[1][i]) * ((double) gh[0][i] - gh[1][i]); n2 += (double) gh[0][i] * gh[0][i]; }
    std::printf("\n3. the BF16 mixer against the processor, %d tokens, shared memory poisoned (%s)\n", (int) toks.size(), cudaGetErrorString(cudaGetLastError()));
    std::printf("   streams after the write: %ld numbers with other bits than fma + round (want 0)\n   8-bit blocks: %ld with wrong sums (want 0); scale off by %.1e; codes off by at most %.3f steps (want <= 0.5)\n", bad_bits, bad_sums, worst[1], worst[2]);
    std::printf("   norm factor off by %.1e; inject parts off by %.1e of their terms' size; shares off by %.1e\n", worst[0], worst[3], worst[4]);
    std::printf("   down product (256 rows) off by %.1e; z codes off by at most %.3f steps; output h off by %.1e of its size\n", worst[5], worst[6], worst[7]);
    std::printf("   float mixer and BF16 mixer differ by %.4f of the output's size (rounding the streams to BF16, and the inject rows' other inputs)\n", std::sqrt(dif / n2));
    const bool ok = !bad_bits && !bad_sums && worst[0] < 1e-5 && worst[1] < 1e-5 && worst[2] < 0.501 && worst[3] < 1e-4 && worst[4] < 1e-4 && worst[5] < 1e-4 && worst[6] < 0.501 && worst[7] < 1e-4;
    std::printf("%s\n", ok ? "RIGHT" : "WRONG");
    return ok ? 0 : 1;
}
