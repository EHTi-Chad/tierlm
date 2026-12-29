// The prompt's sparse attention alone on a card (Qwen4-35B-A3B's shape: 16 query heads and 2 key heads of 256, indexer 4 x 128, blocks of 4 cells,
// 512 blocks kept), made-up numbers: every kernel of a layer's attention timed by itself for a piece of N tokens that starts at POS0, the new
// kernels (attn_u2.cuh) beside the old in turns, and both judged against the exact sums worked out on the processor. attn2_gpu.bat OUTDIR [flags]
//   -DPROBE_NOLOAD the old kernels without their loads (cp.async left out: shared memory stays whatever it was)
//   -DPROBE_NOMATH the old kernels without their tensor-core products (loads only)
//   RHO (env): how alike neighbouring tokens' indexer queries are (0: unrelated, so 8 tokens' lists hardly overlap; 0.999: nearly the same lists)
#include "../attn_r.cuh"
#if defined(PROBE_NOLOAD)
#define PROBE 1
#define tlm_cp_async16(a, b) ((void) 0)
#elif defined(PROBE_NOMATH)
#define PROBE 2
namespace tlm { static __device__ __forceinline__ void ar_mma_off(float (&)[4], const uint32_t *, uint32_t, uint32_t) {} }
#define ar_mma ar_mma_off
#endif
#include "../attn_u.cuh"
#if defined(PROBE)
#undef tlm_cp_async16
#undef ar_mma
#endif
#if !defined(PROBE) && !defined(NO_U2)
#include "../attn_u2.cuh"
#define HAVE_U2 1
#endif
#if !defined(PROBE)
#include "../prefill_hc.cuh"
#include "../prefill_row1.cuh"
#endif
#if defined(IDX)
#include "../gemm_fp4.cuh"
// (test only) floats to f16, a thread a number
__global__ void k_t_f16(const float * x, uint16_t * y, size_t n) { const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = __half_as_ushort(__float2half(x[i])); }
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>
using namespace tlm;

template <class T> static T * dalloc(size_t n) { T * p = nullptr; if (cudaMalloc((void **) &p, n * sizeof(T)) != cudaSuccess) { std::printf("no memory for %zu bytes\n", n * sizeof(T)); std::exit(1); } return p; }
static float hh2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

int main(int argc, char ** argv) {
    const int N = 4096, NH = 16, NKV = 2, HD = 256, G = NH / NKV, QT = 64 / G, D = 128, QH = 4, R = 4, TOP = 512, AW = NH * HD, CTX = 131072, SS = CTX + 16, WMAX_ = 16;
    const double rho = std::getenv("RHO") ? std::atof(std::getenv("RHO")) : 0.9;
    const int reps = std::getenv("REPS") ? std::atoi(std::getenv("REPS")) : 10;
    std::vector<int> starts = {0, 4096, 12288};
    if (argc > 1) { starts.clear(); for (int i = 1; i < argc; ++i) starts.push_back(std::atoi(argv[i])); }
    const int maxcells = *std::max_element(starts.begin(), starts.end()) + N;
    cudaStream_t st; cudaStreamCreate(&st);
    int sms = 8; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    std::mt19937 rng(11); std::normal_distribution<float> nd;
    std::vector<float> pool(1 << 22); for (float & v : pool) v = nd(rng);
    auto fill = [&](std::vector<float> & v, size_t salt) { for (size_t i = 0; i < v.size(); ++i) v[i] = pool[(i * 5 + salt * 7919 + i / 3001) & 0x3fffff]; };

    // a layer's memories
    const int64_t kcell = (int64_t) NKV * HD * 2;
    uint8_t * kc_ = dalloc<uint8_t>((size_t) maxcells * kcell), * vc_ = dalloc<uint8_t>((size_t) maxcells * kcell);
    uint16_t * kc = dalloc<uint16_t>((size_t) maxcells * D);
    float * qg = dalloc<float>((size_t) N * 2 * AW), * kk = dalloc<float>((size_t) N * NKV * HD), * vv = dalloc<float>((size_t) N * NKV * HD), * qbuf = dalloc<float>((size_t) N * AW);
    float * iq = dalloc<float>((size_t) N * QH * D), * ik = dalloc<float>((size_t) N * D), * iqbuf = dalloc<float>((size_t) N * QH * D), * ones = dalloc<float>(HD);
    // the engine's score memory holds 16 rows of the whole context (2 MB at 128K); SCORE_MB: a larger one, so fewer, fuller launches
    const int64_t score_big = std::getenv("SCORE_MB") ? ((int64_t) std::atoi(std::getenv("SCORE_MB")) << 20) / 4 : 0;
    int64_t score_room = (int64_t) WMAX_ * SS;
    float * score = dalloc<float>((size_t) std::max(score_room, score_big));
    int * pos = dalloc<int>(N), * sel = dalloc<int>((size_t) N * TOP), * info = dalloc<int>(2 * (size_t) N), * sel2 = dalloc<int>((size_t) N * TOP), * info2 = dalloc<int>(2 * (size_t) N);
    const int64_t us = pf_uni_stride(G, TOP);
    const int tiles = (N + QT - 1) / QT;
    int * uni = dalloc<int>((size_t) tiles * us);
    A8g * oq = dalloc<A8g>((size_t) N * AW / 32), * oq2 = dalloc<A8g>((size_t) N * AW / 32);
    { std::vector<float> o(HD, 1.0f); cudaMemcpy(ones, o.data(), HD * 4, cudaMemcpyHostToDevice); }
    cudaFuncSetAttribute((const void *) k_pf_qsa_score, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf_qsa_score_smem());
    cudaFuncSetAttribute((const void *) k_pf_qsa_union, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) pf_uni_smem(G, TOP));
    cudaFuncSetAttribute((const void *) k_attn_u<256, KV_F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) attn_u_smem(256));
#if defined(HAVE_U2)
    { const cudaError_t e = cudaFuncSetAttribute((const void *) k_attn_p<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) attn_p_smem(256)); if (e != cudaSuccess) { std::printf("k_attn_p's shared memory: %s\n", cudaGetErrorString(e)); return 1; }
      cudaFuncSetAttribute((const void *) k_attn_p<256, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) attn_p_smem(256)); }
#endif

    std::vector<float> h_qg((size_t) N * 2 * AW), h_kk((size_t) N * NKV * HD), h_vv(h_kk.size()), h_iq((size_t) N * QH * D), h_ik((size_t) N * D);
    std::vector<int> h_pos(N);
    std::vector<float> walk((size_t) QH * D, 0.0f);
    for (float & v : walk) v = nd(rng);
    auto inputs = [&](int pos0, int salt) {
        fill(h_qg, salt); fill(h_kk, salt + 1); fill(h_vv, salt + 2); fill(h_ik, salt + 3);
        const float a = (float) rho, b = (float) std::sqrt(1.0 - rho * rho);
        for (int c = 0; c < N; ++c) for (int i = 0; i < QH * D; ++i) { walk[i] = a * walk[i] + b * pool[((size_t) c * QH * D + i + (size_t) salt * 104729) & 0x3fffff]; h_iq[(size_t) c * QH * D + i] = walk[i]; }
        for (int c = 0; c < N; ++c) h_pos[c] = pos0 + c;
        cudaMemcpy(qg, h_qg.data(), h_qg.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(kk, h_kk.data(), h_kk.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(vv, h_vv.data(), h_vv.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(iq, h_iq.data(), h_iq.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ik, h_ik.data(), h_ik.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(pos, h_pos.data(), N * 4, cudaMemcpyHostToDevice);
    };
    AttnPrepArgs ap; std::memset(&ap, 0, sizeof ap);
    ap.qg = qg; ap.qg_stride = 2 * AW; ap.gated = 1; ap.kk = kk; ap.kk_stride = NKV * HD; ap.vv = vv; ap.vv_stride = NKV * HD; ap.q_norm = ones; ap.k_norm = ones;
    ap.k_cache = kc_; ap.v_cache = vc_; ap.k_cell = kcell; ap.v_cell = kcell; ap.kv_type = KV_F16; ap.qbuf = qbuf; ap.qbuf_stride = AW; ap.n_head = NH; ap.n_kv = NKV; ap.hd = HD; ap.n_rot = 64;
    ap.base = 10000000.0f; ap.fscale = 1.0f; ap.mscale = 1.0f; ap.eps = 1e-6f; ap.pos = pos; ap.iq = iq; ap.iq_stride = QH * D; ap.ik = ik; ap.ik_stride = D; ap.iq_norm = ones; ap.ik_norm = ones;
    ap.kc = kc; ap.iqbuf = iqbuf; ap.iqbuf_stride = QH * D; ap.qsa_heads = QH; ap.qsa_dim = D; ap.ratio = R;
    auto prep = [&] { k_pf_attn_prep<<<dim3(NH + NKV + 1, N), HD, 0, st>>>(ap); };
    auto bkeys = [&] { k_pf_qsa_bkeys<<<dim3(N), HD, 0, st>>>(ap); };
    auto qsaq = [&] { k_pf_qsa_q<<<dim3(QH, N), HD, 0, st>>>(ap); };
    auto ms = [&](const std::function<void()> & f, int n) { f(); cudaStreamSynchronize(st); const auto a = std::chrono::steady_clock::now(); for (int i = 0; i < n; ++i) f(); cudaStreamSynchronize(st);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / n; };

#if !defined(PROBE)
    {   // one float row against every token (the shared expert's gate row): the 64-row kernel and its adding launch, against k_pf_row1, both against the exact sums
        const int K = 2048, rk = K / kPfRtK;
        std::vector<float> hx((size_t) N * K), hw(K); fill(hx, 77); for (int i = 0; i < K; ++i) hw[i] = 0.05f * pool[(i * 31 + 5) & 0x3fffff];
        std::vector<uint16_t> wb(K); for (int i = 0; i < K; ++i) { uint32_t u; std::memcpy(&u, &hw[i], 4); wb[i] = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); u = (uint32_t) wb[i] << 16; std::memcpy(&hw[i], &u, 4); }
        float * dx = dalloc<float>(hx.size()), * gp = dalloc<float>((size_t) rk * N), * y0 = dalloc<float>(N), * y1 = dalloc<float>(N); uint16_t * dw = dalloc<uint16_t>(K);
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dw, wb.data(), K * 2, cudaMemcpyHostToDevice);
        auto old_ = [&] { k_pf_router<T_BF16><<<dim3((N + 31) / 32, 1, rk), 256, 0, st>>>((const uint8_t *) dw, (int64_t) K * 2, dx, K, 1, N, gp); k_pf_router_sum<<<dim3(1, N), 256, 0, st>>>(gp, rk, 1, N, y0, 1); };
        auto new_ = [&] { k_pf_row1<T_BF16><<<dim3((N + 7) / 8), 256, pf_row1_smem(K), st>>>((const uint8_t *) dw, dx, (int64_t) K, K, N, y1, 1); };
        double t[2][3]; for (int i = 0; i < 3; ++i) { t[0][i] = ms(old_, 30); t[1][i] = ms(new_, 30); }
        cudaMemset(y1, 0xff, N * 4); new_(); old_(); cudaStreamSynchronize(st);
        std::vector<float> h0(N), h1(N); cudaMemcpy(h0.data(), y0, N * 4, cudaMemcpyDeviceToHost); cudaMemcpy(h1.data(), y1, N * 4, cudaMemcpyDeviceToHost);
        double e0 = 0, e1 = 0, n2 = 0; for (int c = 0; c < N; ++c) { double d = 0; for (int k = 0; k < K; ++k) d += (double) hw[k] * hx[(size_t) c * K + k]; e0 += (h0[c] - d) * (h0[c] - d); e1 += (h1[c] - d) * (h1[c] - d); n2 += d * d; }
        std::printf("gate row, 1 x %d against %d tokens: old (k_pf_router + sum) %.3f %.3f %.3f ms, new (k_pf_row1) %.3f %.3f %.3f ms | from the exact sums: old %.2e, new %.2e | %s\n", K, N, t[0][0], t[0][1], t[0][2], t[1][0], t[1][1], t[1][2],
                    std::sqrt(e0 / n2), std::sqrt(e1 / n2), cudaGetErrorString(cudaGetLastError()));
        cudaFree(dx); cudaFree(gp); cudaFree(y0); cudaFree(y1); cudaFree(dw);
    }
#endif
#if defined(IDX)
    {   // the indexer's products ("attention in": 512 query rows and 128 key rows of 2,048 floats against every token): the float kernel the engine uses
        // (k_pf_router + sum, twice) against the router's f16 tensor-core product (k_gemm_h16 + sum, once for all 640 rows, the input rounded to f16 first)
        const int K = 2048, M = QH * D + D, rk = K / kPfRtK;
        std::vector<float> hx((size_t) N * K), hw((size_t) M * K); fill(hx, 78); fill(hw, 79); for (float & v : hw) v *= 0.03f;
        std::vector<uint16_t> wb(hw.size()), wh(hw.size());
        for (size_t i = 0; i < hw.size(); ++i) { uint32_t u; std::memcpy(&u, &hw[i], 4); wb[i] = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); u = (uint32_t) wb[i] << 16; std::memcpy(&hw[i], &u, 4); wh[i] = __half_as_ushort(__float2half(hw[i])); }
        float * dx = dalloc<float>(hx.size()), * gp = dalloc<float>((size_t) rk * N * (QH * D)), * y0 = dalloc<float>((size_t) N * M), * y1 = dalloc<float>((size_t) N * M);
        uint16_t * dw = dalloc<uint16_t>(wb.size()), * dh = dalloc<uint16_t>(wh.size()), * x16 = dalloc<uint16_t>(hx.size());
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dw, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dh, wh.data(), wh.size() * 2, cudaMemcpyHostToDevice);
        auto rows = [&](const uint16_t * w, int m, float * out) {
            k_pf_router<T_BF16><<<dim3((N + 31) / 32, (m + 63) / 64, rk), 256, 0, st>>>((const uint8_t *) w, (int64_t) K * 2, dx, K, m, N, gp);
            k_pf_router_sum<<<dim3((m + 255) / 256, N), 256, 0, st>>>(gp, rk, m, N, out, M);
        };
        auto old_ = [&] { rows(dw, QH * D, y0); rows(dw + (size_t) QH * D * K, D, y0 + QH * D); };
        auto new_ = [&] {
            k_t_f16<<<(unsigned) ((hx.size() + 255) / 256), 256, 0, st>>>(dx, x16, hx.size());
            k_gemm_h16<<<dim3((N + 63) / 64, (M + 63) / 64, 4), 256, 0, st>>>(dh, x16, K, M, N, gp);
            k_pf_router_sum<<<dim3((M + 255) / 256, N), 256, 0, st>>>(gp, 4, M, N, y1, M);
        };
        double t[2][3]; for (int i = 0; i < 3; ++i) { t[0][i] = ms(old_, 10); t[1][i] = ms(new_, 10); }
        old_(); new_(); cudaStreamSynchronize(st);
        std::vector<float> h0((size_t) N * M), h1(h0.size()); cudaMemcpy(h0.data(), y0, h0.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost);
        double e0 = 0, e1 = 0, n2 = 0;
        for (int c = 0; c < N; c += 97) for (int r = 0; r < M; r += 7) { double d = 0; for (int k = 0; k < K; ++k) d += (double) hw[(size_t) r * K + k] * hx[(size_t) c * K + k]; const double a_ = h0[(size_t) c * M + r] - d, b_ = h1[(size_t) c * M + r] - d; e0 += a_ * a_; e1 += b_ * b_; n2 += d * d; }
        std::printf("indexer products, %d x %d against %d tokens: old (k_pf_router + sum, twice) %.3f %.3f %.3f ms, new (to f16 + k_gemm_h16 + sum) %.3f %.3f %.3f ms | from the exact sums: old %.2e, new %.2e | %s\n", M, K, N,
                    t[0][0], t[0][1], t[0][2], t[1][0], t[1][1], t[1][2], std::sqrt(e0 / n2), std::sqrt(e1 / n2), cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
#endif
    int done = 0;                                   // cells whose keys are in the memories
    for (int pos0 : starts) {
        for (; done < pos0; done += N) { inputs(done, done / N); prep(); bkeys(); cudaStreamSynchronize(st); }
        inputs(pos0, pos0 / N);
        done = pos0 + N;
        // (bkeys replaces raw keys by block keys in place, so prep runs before it every time)
        const double t_prep = ms(prep, reps), t_q = ms(qsaq, reps);
        const double t_bk = ms([&] { prep(); bkeys(); }, reps) - t_prep;
        PfQsaArgs a; std::memset(&a, 0, sizeof a);
        a.kc = kc; a.iq = iqbuf; a.iq_stride = QH * D; a.score = score; a.sel = sel; a.sel_stride = TOP; a.info = info; a.pos = pos; a.heads = QH; a.D = D; a.R = R; a.top = TOP; a.G = G; a.uni = uni; a.uni_stride = us;
        int launches = 0;
        int sel_threads = 1024;
        auto choice = [&](int what) {               // the engine's windows (pf_sparse_u); what: 1 scores, 2 choice, 3 both
            launches = 0;
            for (int c0 = 0; c0 < N;) {
                int w = N - c0;
                for (;;) { const int64_t row = ((int64_t) (pos0 + c0 + w) / R + 63) / 64 * 64, fit = score_room / row / 16 * 16; if (w <= fit || w <= 16) { a.score_stride = row; break; } w = (int) std::max<int64_t>(16, fit); }
                PfQsaArgs b = a; b.iq += (size_t) c0 * a.iq_stride; b.sel += (size_t) c0 * TOP; b.info += 2 * (size_t) c0; b.pos += c0; b.N = w;
                const int groups = (w + 15) / 16, stages = (int) ((a.score_stride + kQsScB - 1) / kQsScB), cut = std::max(1, std::min((3 * sms + groups - 1) / groups, stages));
                if (what & 1) { k_pf_qsa_score<<<dim3(cut, groups), 128, pf_qsa_score_smem(), st>>>(b); ++launches; }
                if (what & 2) { k_pf_qsa_select<<<dim3(w), sel_threads, 0, st>>>(b); ++launches; }
                c0 += w;
            }
        };
        const double t_both = ms([&] { choice(3); }, reps), t_sc = ms([&] { choice(1); }, reps);
        const int n_launch = launches;
        if (score_big > score_room) {
            const int64_t keep = score_room; score_room = score_big;
            const double tb = ms([&] { choice(3); }, reps), ts = ms([&] { choice(1); }, reps);
            std::printf("  with %lld MB of score memory: scores %.3f + choice %.3f ms (%d launches)\n", (long long) (score_big * 4 >> 20), ts, tb - ts, launches);
            score_room = keep; choice(3); cudaStreamSynchronize(st);
        }
        {   // the same choice with fewer threads a token (more blocks at a time on the card): the lists must be the same to the last number
            std::vector<int> s0((size_t) N * TOP), s1(s0.size()), i0(2 * (size_t) N), i1(i0.size());
            cudaMemcpy(s0.data(), sel, s0.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(i0.data(), info, i0.size() * 4, cudaMemcpyDeviceToHost);
            std::printf("  choice alone (after the scores)");
            for (int th : {1024, 512, 256, 1024, 512, 256}) {
                sel_threads = th;
                cudaMemset(sel, 0xff, s0.size() * 4); cudaMemset(info, 0xff, i0.size() * 4);
                choice(3); cudaStreamSynchronize(st);
                cudaMemcpy(s1.data(), sel, s1.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(i1.data(), info, i1.size() * 4, cudaMemcpyDeviceToHost);
                long long bad = 0; for (int c = 0; c < N; ++c) { bad += i0[2 * c] != i1[2 * c] || i0[2 * c + 1] != i1[2 * c + 1]; if (i0[2 * c]) bad += std::memcmp(&s0[(size_t) c * TOP], &s1[(size_t) c * TOP], TOP * 4) != 0; }
                std::printf(", %d threads %.3f ms (%lld tokens differ)", th, ms([&] { choice(2); }, reps), bad);
            }
            std::printf("\n");
            sel_threads = 1024; choice(3); cudaStreamSynchronize(st);
        }
        a.N = N;
        auto uni_ = [&] { k_pf_qsa_union<<<dim3(tiles), 256, pf_uni_smem(G, TOP), st>>>(a); };
        const double t_uni = ms(uni_, reps);
        {   // the probes take the joined lists of a plain run (their own scores are worth nothing); a plain run leaves them
            char nm[64]; std::snprintf(nm, sizeof nm, "uni_%d.bin", pos0);
            std::vector<int> hu((size_t) tiles * us);
#if defined(PROBE)
            FILE * f = std::fopen(nm, "rb"); if (!f || std::fread(hu.data(), 4, hu.size(), f) != hu.size()) { std::printf("run the plain test first (%s)\n", nm); return 1; } std::fclose(f);
            cudaMemcpy(uni, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice);
#else
            cudaMemcpy(hu.data(), uni, hu.size() * 4, cudaMemcpyDeviceToHost);
            FILE * f = std::fopen(nm, "wb"); if (f) { std::fwrite(hu.data(), 4, hu.size(), f); std::fclose(f); }
#endif
        }
        UniAttArgs u; std::memset(&u, 0, sizeof u);
        u.a.q = qbuf; u.a.q_stride = AW; u.a.k_cache = kc_; u.a.v_cache = vc_; u.a.k_cell = kcell; u.a.v_cell = kcell; u.a.qg = qg; u.a.qg_stride = 2 * AW; u.a.oq = oq; u.a.oq_stride = AW / 32;
        u.a.n_head = NH; u.a.n_kv = NKV; u.a.N = N; u.a.scale = 1.0f / 16.0f; u.a.pos = pos; u.uni = uni; u.uni_stride = us; u.cells = pos0 + N;
        auto att = [&] { k_attn_u<256, KV_F16><<<dim3(tiles, NKV), 128, attn_u_smem(256), st>>>(u); };
        double t_att[3]; for (double & t : t_att) t = ms(att, reps);
        // the joined lists: how long
        std::vector<int> h_uni((size_t) tiles * us); cudaMemcpy(h_uni.data(), uni, h_uni.size() * 4, cudaMemcpyDeviceToHost);
        long long sum = 0; int most = 0; for (int t = 0; t < tiles; ++t) { sum += h_uni[(size_t) t * us]; most = std::max(most, h_uni[(size_t) t * us]); }
        std::printf("POS0 %d, %d tokens, rho %.3f%s: prep %.3f, indexer q %.3f, block keys %.3f | scores %.3f + choice %.3f (%d launches) | union %.3f (%.0f blocks a tile, most %d) | attention %.3f %.3f %.3f ms | %s\n",
                    pos0, N, rho,
#if defined(PROBE)
                    PROBE == 1 ? " NO LOADS" : " NO PRODUCTS",
#else
                    "",
#endif
                    t_prep, t_q, t_bk, t_sc, t_both - t_sc, n_launch, t_uni, (double) sum / tiles, most, t_att[0], t_att[1], t_att[2], cudaGetErrorString(cudaGetLastError()));
#if defined(HAVE_U2)
        {
            UniAttArgs u2 = u; u2.a.oq = oq2;
            auto attp = [&] { k_attn_p<256><<<dim3(tiles, NKV), kAttPThreads, attn_p_smem(256), st>>>(u2); };
            auto attx = [&] { k_attn_p<256, 1><<<dim3(tiles, NKV), kAttPThreads, attn_p_smem(256), st>>>(u2); };
            double tn[3], to[3], tx[3]; for (int i = 0; i < 3; ++i) { to[i] = ms(att, reps); tn[i] = ms(attp, reps); tx[i] = ms(attx, reps); }
#if defined(CUTS)
            for (int x : {62, 64, 65}) {
                std::function<void()> f;
                #define CUT(V) if (x == V) { cudaFuncSetAttribute((const void *) k_attn_p<256, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) attn_p_smem(256)); f = [&] { k_attn_p<256, V><<<dim3(tiles, NKV), kAttPThreads, attn_p_smem(256), st>>>(u2); }; }
                CUT(62) CUT(64) CUT(65)
                std::printf("  k_attn_p with parts left out (2 no S products, 4 no O products, 8 no exponentials, 16 no loads, 32 no shared-memory reads, 64 expf): %d: %.3f ms\n", x, ms(f, reps));
            }
#endif
            {   // k_attn_u's cheaper ways (X: 1 2^x, 2 rescale only when a score rose, 3 both), old and new in turns, each against the exact sums below through oq3
                for (int x : {1, 2, 3}) {
                    std::function<void()> f;
                    #define VAR(V) if (x == V) { cudaFuncSetAttribute((const void *) k_attn_u<256, KV_F16, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) attn_u_smem(256)); f = [&] { k_attn_u<256, KV_F16, V><<<dim3(tiles, NKV), 128, attn_u_smem(256), st>>>(u2); }; }
                    VAR(1) VAR(2) VAR(3)
                    double a0 = ms(att, reps), b0 = ms(f, reps), a1 = ms(att, reps), b1 = ms(f, reps);
                    f(); cudaStreamSynchronize(st);
                    std::vector<A8g> h3((size_t) N * AW / 32), h0(h3.size()); cudaMemcpy(h3.data(), oq2, h3.size() * sizeof(A8g), cudaMemcpyDeviceToHost); cudaMemcpy(h0.data(), oq, h0.size() * sizeof(A8g), cudaMemcpyDeviceToHost);
                    double d = 0, n = 0; for (size_t i = 0; i < h3.size(); ++i) for (int k = 0; k < 32; ++k) { const double p_ = (double) h0[i].d * h0[i].q[k], q_ = (double) h3[i].d * h3[i].q[k]; d += (p_ - q_) * (p_ - q_); n += p_ * p_; }
                    std::printf("  k_attn_u, X = %d: old %.3f, new %.3f, old %.3f, new %.3f ms; against the old output, all tokens: %.5f\n", x, a0, b0, a1, b1, std::sqrt(d / n));
                }
            }
            attp(); att(); cudaStreamSynchronize(st);
            // both against the exact sums (doubles, the same lists): sampled tokens, every head
            const size_t cells = (size_t) pos0 + N;
            std::vector<uint16_t> hk(cells * NKV * HD), hv(hk.size()); std::vector<float> hq((size_t) N * AW), hg((size_t) N * 2 * AW); std::vector<int> hs((size_t) N * TOP), hi(2 * (size_t) N);
            std::vector<A8g> ho((size_t) N * AW / 32), hn(ho.size());
            cudaMemcpy(hk.data(), kc_, hk.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hv.data(), vc_, hv.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(hq.data(), qbuf, hq.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hg.data(), qg, hg.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hs.data(), sel, hs.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hi.data(), info, hi.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ho.data(), oq, ho.size() * sizeof(A8g), cudaMemcpyDeviceToHost); cudaMemcpy(hn.data(), oq2, hn.size() * sizeof(A8g), cudaMemcpyDeviceToHost);
            double eo = 0, en = 0, n2 = 0, d2 = 0, wo = 0, wn = 0; int checked = 0;
            std::vector<int> toks = {0, 1, 7, 8, 2046, 2047, 2048, 2049, 2050, 2051, 2052, N - 9, N - 8, N - 1};
            for (int c = 37; c < N; c += 211) toks.push_back(c);
            for (int c : toks) {
                const int ps = pos0 + c, nb = (ps + 1) / R;
                std::vector<int> cl;
                if (hi[2 * (size_t) c]) { for (int j = 0; j < TOP; ++j) for (int i = 0; i < R; ++i) cl.push_back(hs[(size_t) c * TOP + j] * R + i); } else for (int i = 0; i < nb * R; ++i) cl.push_back(i);
                for (int i = nb * R; i <= ps; ++i) cl.push_back(i);
                double eo1 = 0, en1 = 0, n1 = 0;
                for (int h = 0; h < NH; ++h) {
                    const int kvh = h / G; const float * q = &hq[(size_t) c * AW + (size_t) h * HD];
                    std::vector<double> sc(cl.size()); double mx = -1e300;
                    for (size_t j = 0; j < cl.size(); ++j) { const uint16_t * k = &hk[((size_t) cl[j] * NKV + kvh) * HD]; double d = 0; for (int i = 0; i < HD; ++i) d += (double) q[i] * hh2f(k[i]); sc[j] = d / 16.0; mx = std::max(mx, sc[j]); }
                    double l = 0; std::vector<double> o(HD, 0.0);
                    for (size_t j = 0; j < cl.size(); ++j) { const double w = std::exp(sc[j] - mx); l += w; const uint16_t * v = &hv[((size_t) cl[j] * NKV + kvh) * HD]; for (int i = 0; i < HD; ++i) o[i] += w * hh2f(v[i]); }
                    for (int i = 0; i < HD; ++i) {
                        const double x = o[i] / l / (1.0 + std::exp(-(double) hg[(size_t) c * 2 * AW + (size_t) h * 2 * HD + HD + i]));
                        const A8g & a = ho[(size_t) c * AW / 32 + (h * HD + i) / 32], & b = hn[(size_t) c * AW / 32 + (h * HD + i) / 32];
                        const double xo = (double) a.d * a.q[i % 32], xn = (double) b.d * b.q[i % 32];
                        eo1 += (xo - x) * (xo - x); en1 += (xn - x) * (xn - x); n1 += x * x; d2 += (xo - xn) * (xo - xn);
                    }
                }
                eo += eo1; en += en1; n2 += n1; wo = std::max(wo, std::sqrt(eo1 / n1)); wn = std::max(wn, std::sqrt(en1 / n1)); ++checked;
            }
            // every token: the 8-bit blocks' own sums are those of their numbers, and old against new
            double all = 0, alln = 0; long long bad = 0;
            for (size_t i = 0; i < ho.size(); ++i) { const A8g & a = ho[i], & b = hn[i]; int s0 = 0, s1 = 0; for (int k = 0; k < 32; ++k) { const double x = (double) a.d * a.q[k], y = (double) b.d * b.q[k]; all += (x - y) * (x - y); alln += x * x; (k < 16 ? s0 : s1) += b.q[k]; }
                bad += b.s0 != b.d * (float) s0 || b.s1 != b.d * (float) s1 || b.pad != 0.0f || !(b.d == b.d); }
            std::printf("  attention old %.3f %.3f %.3f | new (k_attn_p) %.3f %.3f %.3f | new, always rescaling %.3f %.3f %.3f ms\n  from the exact sums, %d tokens x 16 heads: old %.5f (worst token %.5f), new %.5f (worst %.5f); old against new, all %d tokens: %.5f; new blocks with wrong sums: %lld | %s\n",
                        to[0], to[1], to[2], tn[0], tn[1], tn[2], tx[0], tx[1], tx[2], checked, std::sqrt(eo / n2), wo, std::sqrt(en / n2), wn, N, std::sqrt(all / alln), bad, cudaGetErrorString(cudaGetLastError()));
        }
#endif
    }
    return 0;
}
