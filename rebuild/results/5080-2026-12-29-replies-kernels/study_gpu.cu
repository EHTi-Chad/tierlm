// What is left to win from the expert plan and from the shared expert on a side stream (a study; no kernel of the engine's is changed by it). study.bat OUTDIR
//   1. the plan (router.cuh's router_plan, as the router's last block runs it): a graph of 40 layers with k_expert_plan in it, less the same graph with an empty kernel
//   2. a side stream inside a captured graph, 40 layers of [router | experts, the shared expert's bytes among them] in one chain of dependent launches, against
//      [router | experts] with the shared expert forked before the router and joined after the experts (two edges a layer). The kernels only read as many bytes as the real ones.
// Made-up stand-ins: bytes and launches as in the NVFP4 file, not the engine's arithmetic. Arguments: [rounds = 60]
#include "../../../engine/kernels/router.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
using namespace tlm;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)
// reads `bytes` from p (16 bytes a thread at a time, 8 in flight), lets the next launch in early
__global__ void k_read(const char * p, size_t bytes, float * out) {
    tlm_pdl_wait(); tlm_pdl_trigger();
    int s = 0; const size_t n = bytes / 16, step = (size_t) gridDim.x * blockDim.x;
    const int4 * q = (const int4 *) p;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 8 * step) {
        int v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = 0; if (i + j * step < n) { const int4 t = q[i + j * step]; v[j] = t.x ^ t.y ^ t.z ^ t.w; } }
#pragma unroll
        for (int j = 0; j < 8; ++j) s ^= v[j];
    }
    if (s == 0x12345678) *out = 1.0f;
}
__global__ void k_empty(const int * a, float * out) { tlm_pdl_wait(); tlm_pdl_trigger(); if (*a == -12345) *out = 1.0f; }

int main(int argc, char ** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 60, NL = 40, K = 8;
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); const int cc = pr.major, sms = pr.multiProcessorCount;
    std::printf("%s\n", pr.name);
    cudaStream_t st, sd; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&sd, cudaStreamNonBlocking));
    cudaEvent_t e0, e1, ef, ej; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&ef)); CK(cudaEventCreate(&ej));
    float * out; CK(cudaMalloc((void **) &out, 64)); int * sel, * plan, * nd;
    CK(cudaMalloc((void **) &sel, 4 * 16 * K)); CK(cudaMalloc((void **) &plan, 4 * router_plan_ints(K))); CK(cudaMalloc((void **) &nd, 4));
    const size_t cap = (size_t) 2 << 30; char * big; CK(cudaMalloc((void **) &big, cap)); CK(cudaMemset(big, 0, cap)); CK(cudaDeviceSynchronize());
    auto go = [&](auto k, int g, int b, cudaStream_t s, auto... a) { CK(tlm_launch(k, dim3(g), dim3(b), 0, s, true, cc, a...)); };
    auto cap_graph = [&](auto body) { cudaGraph_t g; cudaGraphExec_t x; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)); body(); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiateWithFlags(&x, g, 0)); CK(cudaGraphDestroy(g)); return x; };
    auto run = [&](cudaGraphExec_t x) { CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(x, st)); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1)); return (double) ms; };
    auto turns = [&](std::vector<cudaGraphExec_t> g) {
        std::vector<std::vector<double>> v(g.size());
        for (int r = -5; r < rounds; ++r) for (size_t i = 0; i < g.size(); ++i) { const size_t k = (i + (size_t) (r + 5)) % g.size(); const double t = run(g[k]); if (r >= 0) v[k].push_back(t); }
        std::vector<std::string> s;
        for (auto & w : v) { std::sort(w.begin(), w.end()); char b[64]; std::snprintf(b, sizeof b, "%.3f [%.3f, %.3f]", w[w.size() / 2], w[w.size() / 10], w[w.size() * 9 / 10]); s.push_back(b); }
        for (auto x : g) CK(cudaGraphExecDestroy(x));
        return s;
    };
    std::printf("1. the plan: ms for %d layers, median [10%%, 90%%] of %d\n", NL, rounds);
    std::mt19937 rng(5);
    for (int n : {1, 3, 6, 8, 16}) {
        std::vector<int> h((size_t) 16 * K); for (int c = 0; c < 16; ++c) for (int j = 0; j < K; ++j) for (bool dup = true; dup;) { h[(size_t) c * K + j] = (int) (rng() % (rng() % 3 ? 40 : 256)); dup = false; for (int i = 0; i < j; ++i) dup = dup || h[(size_t) c * K + i] == h[(size_t) c * K + j]; }
        CK(cudaMemcpy(sel, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(nd, &n, 4, cudaMemcpyHostToDevice));
        auto g = [&](bool with) { return cap_graph([&] { for (int l = 0; l < NL; ++l) { go(k_empty, 1, 32, st, (const int *) nd, out); if (with) go(k_expert_plan, 1, 128, st, (const int *) sel, K, (const int *) nd, plan); else go(k_empty, 1, 128, st, (const int *) nd, out); } }); };
        const auto s = turns({g(false), g(true)});
        std::printf("   %2d words: empty %s, plan %s\n", n, s[0].c_str(), s[1].c_str());
    }
    std::printf("2. the shared expert: ms for %d layers\n", NL);
    const size_t R = 1 << 20, C = 3342336;                      // the router's bytes (BF16), the shared expert's (3 matrices of 512 x 2,048, Q8_0)
    for (int nx : {8, 23, 43}) {                                // experts a layer (1, 4 and 8 words wide)
        const size_t X = (size_t) nx * 1769472; size_t at = 0; auto next = [&](size_t b) { if (at + b > cap) at = 0; const char * p = big + at; at += (b + 255) / 256 * 256; return p; };
        auto chain = [&](bool sh) { return cap_graph([&] { for (int l = 0; l < NL; ++l) { go(k_read, 128, 256, st, next(R), R, out); go(k_read, 2 * sms, 256, st, next(X + (sh ? C : 0)), X + (sh ? C : 0), out); } }); };
        auto side = [&] { return cap_graph([&] { for (int l = 0; l < NL; ++l) {
            CK(cudaEventRecord(ef, st)); CK(cudaStreamWaitEvent(sd, ef, 0)); go(k_read, 2 * sms, 256, sd, next(C), C, out); CK(cudaEventRecord(ej, sd));
            go(k_read, 128, 256, st, next(R), R, out); go(k_read, 2 * sms, 256, st, next(X), X, out); CK(cudaStreamWaitEvent(st, ej, 0)); } }); };
        auto edges = [&] { return cap_graph([&] { for (int l = 0; l < NL; ++l) {                                  // the same with an empty kernel on the side: what the edges cost
            CK(cudaEventRecord(ef, st)); CK(cudaStreamWaitEvent(sd, ef, 0)); go(k_empty, 1, 32, sd, (const int *) nd, out); CK(cudaEventRecord(ej, sd));
            go(k_read, 128, 256, st, next(R), R, out); go(k_read, 2 * sms, 256, st, next(X), X, out); CK(cudaStreamWaitEvent(st, ej, 0)); } }); };
        const auto s = turns({chain(true), chain(false), side(), edges()});
        std::printf("   %2d experts a layer: one chain, shared among the experts %s | no shared expert at all %s | shared on a side stream %s | an empty kernel on the side %s\n", nx, s[0].c_str(), s[1].c_str(), s[2].c_str(), s[3].c_str());
    }
    return 0;
}
