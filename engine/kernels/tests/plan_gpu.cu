// The experts' plan (router_plan.cuh) on a card beside router.cuh's. plan_gpu.bat OUTDIR
//   1. right? the whole plan memory, int for int, at every width, 1 to 24 picks a token, blocks of 128 and 256 threads, picks run elsewhere (-1, -2), few and many
//      different experts, shared memory poisoned; then inside the router (k_router_x, 256 experts, BF16): picks, weights and plan. A pick changed on purpose must show.
//   2. times: 40 routers of 256 experts x 2,048 in one graph, as they are, with the new plan, and with no plan at all; in turns.
// Made-up numbers. Arguments: [rounds = 60] [seed = 11]
#include "../router_plan.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
namespace tlm {
#include "router_xf.inc"
}
using namespace tlm;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)
__global__ void k_poison() { TLM_DYN_SMEM(uint32_t, sm); for (int i = (int) threadIdx.x; i < 48 * 1024 / 4; i += (int) blockDim.x) sm[i] = 0xffffffffu; __syncthreads(); }
template <int TK, bool FAST> __global__ void k_plan(const int * sel, int topk, const int * nd, int * plan) {
    tlm_pdl_wait();
    if (FAST) router_plan_fast<TK>(sel, topk, win_n(nd), plan); else router_plan<TK>(sel, topk, win_n(nd), plan);
}
int main(int argc, char ** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 60, seed = argc > 2 ? std::atoi(argv[2]) : 11;
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); const int cc = pr.major, sms = pr.multiProcessorCount;
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::printf("%s, seed %d\n", pr.name, seed);
    std::mt19937 rng((unsigned) seed);
    auto dev = [&](size_t b) { char * p; CK(cudaMalloc((void **) &p, b)); CK(cudaMemset(p, 0, b)); CK(cudaDeviceSynchronize()); return p; };
    auto poison = [&] { k_poison<<<sms * 4, 256, 48 * 1024, st>>>(); };
    const size_t PI = router_plan_ints(kTopkWide); int * sel = (int *) dev(4 * 16 * 24), * nd = (int *) dev(4), * pa = (int *) dev(4 * PI), * pb = (int *) dev(4 * PI);
    auto same = [&](size_t ints, const void * a, const void * b) { std::vector<int> x(ints), y(ints); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(x.data(), a, ints * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), b, ints * 4, cudaMemcpyDeviceToHost)); size_t d = 0; for (size_t i = 0; i < ints; ++i) d += x[i] != y[i]; return d; };
    int cases = 0, wrong = 0, seen = 0, tried = 0;
    for (int topk : {1, 3, 8, 10, 16, 22, 24}) for (int n = 1; n <= 16; ++n) for (int bd : {128, 256}) for (int kind = 0; kind < 4; ++kind) {
        std::vector<int> h(16 * 24, 7);
        const int pool = kind == 0 ? 256 : kind == 1 ? topk + 2 : 40;       // (kind 2: a third of the picks -1, kind 3: some -1, some -2; a token names an expert once)
        for (int c = 0; c < n; ++c) for (int j = 0; j < topk; ++j) {
            int e; bool dup; do { e = (int) (rng() % (unsigned) pool); dup = false; for (int i = 0; i < j; ++i) dup = dup || h[c * topk + i] == e; } while (dup);
            if (kind >= 2 && rng() % 3 == 0) e = kind == 3 && rng() % 2 ? -2 : -1;
            h[c * topk + j] = e;
        }
        CK(cudaMemcpy(sel, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(nd, &n, 4, cudaMemcpyHostToDevice)); CK(cudaMemset(pa, 0xff, PI * 4)); CK(cudaMemset(pb, 0xff, PI * 4)); CK(cudaDeviceSynchronize());
        poison(); if (topk > 16) k_plan<24, false><<<1, bd, 0, st>>>(sel, topk, nd, pa); else k_plan<16, false><<<1, bd, 0, st>>>(sel, topk, nd, pa);
        poison(); if (topk > 16) k_plan<24, true><<<1, bd, 0, st>>>(sel, topk, nd, pb); else k_plan<16, true><<<1, bd, 0, st>>>(sel, topk, nd, pb);
        ++cases; const size_t d = same(PI, pa, pb); if (d) { if (++wrong < 9) std::printf("  topk %d, %d words, %d threads, kind %d: %zu ints differ\n", topk, n, bd, kind, d); }
        if (kind == 0 && bd == 256) { CK(cudaStreamSynchronize(st)); const int x = 300; CK(cudaMemcpy(sel + n * topk - 1, &x, 4, cudaMemcpyHostToDevice)); CK(cudaMemset(pb, 0xff, PI * 4)); CK(cudaDeviceSynchronize());
            if (topk > 16) k_plan<24, true><<<1, bd, 0, st>>>(sel, topk, nd, pb); else k_plan<16, true><<<1, bd, 0, st>>>(sel, topk, nd, pb); ++tried; seen += same(PI, pa, pb) != 0; }
        CK(cudaGetLastError());
    }
    std::printf("the plan alone: %d cases, %d wrong; a pick changed on purpose: noticed %d of %d\n", cases, wrong, seen, tried);
    // inside the router
    const int NL = 40, NE = 256, E = 2048, K = 8;
    std::normal_distribution<float> nd01; std::vector<uint16_t> w((size_t) NL * (NE + 1) * E); std::vector<float> h((size_t) 16 * E);
    for (auto & x : w) { const float f = nd01(rng) * 0.05f; uint32_t b; std::memcpy(&b, &f, 4); x = (uint16_t) (b >> 16); } for (auto & x : h) x = nd01(rng);
    uint8_t * dw = (uint8_t *) dev(w.size() * 2); float * dh = (float *) dev(h.size() * 4); CK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    struct Out { int * sel; float * wsel; int * plan; } o[2]; for (auto & x : o) { x.sel = (int *) dev(4 * 16 * K); x.wsel = (float *) dev(4 * 16 * K); x.plan = (int *) dev(4 * PI); }
    float * lg = (float *) dev(4 * 16 * (NE + 1)), * sg = (float *) dev(64); int * cnt = (int *) dev(4);
    auto args = [&](int l, const Out & x, bool plan) { RouterArgs a; std::memset(&a, 0, sizeof a); a.w = dw + (size_t) l * (NE + 1) * E * 2; a.row_bytes = E * 2; a.wg = a.w + (size_t) NE * E * 2; a.wg_row_bytes = E * 2; a.h = dh; a.h_stride = E; a.ne = NE; a.k = E; a.topk = K; a.mode = RT_SOFTMAX; a.renorm = 1; a.wscale = 1.0f; a.logits = lg; a.cnt = cnt; a.sel = x.sel; a.wsel = x.wsel; a.sg = sg; a.n_dev = nd; a.plan = plan ? x.plan : nullptr; return a; };
    auto go = [&](int way, int l) { const RouterArgs a = args(l, o[way == 1], way != 2); const dim3 g((unsigned) router_x_blocks(a)); CK(way == 1 ? tlm_launch(k_router_xf<T_BF16>, g, dim3(kRxThreads), 0, st, true, cc, a) : tlm_launch(k_router_x<T_BF16>, g, dim3(kRxThreads), 0, st, true, cc, a)); };
    int rc = 0, rw = 0;
    for (int n = 1; n <= 16; ++n) for (int l = 0; l < NL; l += 7) { CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(nd, &n, 4, cudaMemcpyHostToDevice)); for (auto & x : o) CK(cudaMemset(x.plan, 0xff, PI * 4)); CK(cudaDeviceSynchronize()); poison(); go(0, l); poison(); go(1, l); ++rc; rw += (same(16 * K, o[0].sel, o[1].sel) + same(16 * K, o[0].wsel, o[1].wsel) + same(PI, o[0].plan, o[1].plan)) != 0; }
    std::printf("inside the router: %d cases, %d wrong\n", rc, rw);
    std::printf(wrong || rw || seen != tried ? "WRONG\n" : "right: every plan the same\n");
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::printf("times, ms for %d routers: median [10%%, 90%%] of %d\n", NL, rounds);
    for (int n : {1, 2, 3, 4, 6, 8, 16}) {
        CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(nd, &n, 4, cudaMemcpyHostToDevice)); cudaGraphExec_t gx[3]; std::vector<double> v[3];
        for (int k = 0; k < 3; ++k) { cudaGraph_t g; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)); for (int l = 0; l < NL; ++l) go(k, l); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiateWithFlags(&gx[k], g, 0)); CK(cudaGraphDestroy(g)); }
        for (int r = -5; r < rounds; ++r) for (int i = 0; i < 3; ++i) { const int k = (i + r + 5) % 3; float ms; CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(gx[k], st)); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1)); if (r >= 0) v[k].push_back(ms); }
        std::printf("  %2d words:", n); const char * nm[3] = {"as it is", "new plan", "no plan"};
        for (int k = 0; k < 3; ++k) { std::sort(v[k].begin(), v[k].end()); std::printf("  %s %.3f [%.3f, %.3f]", nm[k], v[k][v[k].size() / 2], v[k][v[k].size() / 10], v[k][v[k].size() * 9 / 10]); CK(cudaGraphExecDestroy(gx[k])); } std::printf("\n");
    }
    return wrong || rw || seen != tried;
}
