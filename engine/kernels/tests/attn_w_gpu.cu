// Replies' attention alone on a card: k_attn and k_attn_w timed on made-up numbers, every output bit compared (a difference: exit 1). One token at
// position L - 1; then three tokens of three conversations at once ("3 chats"), and Qwen4's kept blocks ("sparse"). attn_w_gpu.bat OUTDIR [EXENAME [flags [L [PARTS]]]]
#include "../attn.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <algorithm>
#include <random>
using namespace tlm;
template <class T> static T * dal(size_t n) { T * p = nullptr; if (cudaMalloc((void **) &p, n * sizeof(T))) { std::puts("no memory"); std::exit(1); } return p; }
static int bad = 0;
template <int HD, int KV, int GM> static void run(const char * nm, int NH, int NKV, int L, int split, int n = 1, bool sparse = false) {
    const int G = NH / NKV; const int64_t hb = kv_row_bytes(KV, HD), cell = hb * NKV; std::mt19937 r(5); std::normal_distribution<float> nd;
    const int cells = L + 40; std::vector<uint8_t> c((size_t) cell * cells); std::vector<uint16_t> hf(4096); for (auto & x : hf) x = __half_as_ushort(__float2half(nd(r)));
    if (KV == KV_F16) { auto * w = (uint16_t *) c.data(); for (size_t i = 0; i < c.size() / 2; ++i) w[i] = hf[(i * 7 + i / 4099) & 4095]; }
    else if (KV == KV_F32) { auto * w = (float *) c.data(); for (size_t i = 0; i < c.size() / 4; ++i) w[i] = 0.001f * ((int) (i * 7919 % 4001) - 2000); }
    else { const int B = KV == KV_Q8_0 ? 34 : KV == KV_Q5_0 ? 22 : 18; for (size_t i = 0; i < c.size(); ++i) c[i] = (uint8_t) (i * 131 + i / 257); for (size_t b = 0; b + B <= c.size(); b += B) *(uint16_t *) &c[b] = __half_as_ushort(__float2half(0.01f + 0.0001f * (b % 97))); }
    uint8_t * k = dal<uint8_t>(c.size()), * v = dal<uint8_t>(c.size()); cudaMemcpy(k, c.data(), c.size(), cudaMemcpyHostToDevice); if (KV == KV_F16) std::reverse((uint16_t *) c.data(), (uint16_t *) c.data() + c.size() / 2); cudaMemcpy(v, c.data(), c.size(), cudaMemcpyHostToDevice);
    std::vector<float> q(n * NH * HD); for (auto & x : q) x = nd(r); float * dq = dal<float>(q.size()); cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    const int R = 4, top = 512; std::vector<int> pos, base, sel, info;
    for (int t = 0; t < n; ++t) {
        const int p = L - 1 - 7 * t > 0 ? L - 1 - 7 * t : 0, nb = (p + 1) / R; pos.push_back(p); base.push_back(13 * t);
        for (int b = 0; b < top; ++b) sel.push_back((int) ((long long) b * nb / top));
        info.push_back(sparse && nb > top); info.push_back(sparse && nb > top ? top * R + (p - nb * R + 1) : p + 1);
    }
    auto up = [&](const std::vector<int> & x) { int * d = dal<int>(x.size()); cudaMemcpy(d, x.data(), x.size() * 4, cudaMemcpyHostToDevice); return d; };
    int * dp = up(pos), * dn = up({n}), * db = up(base), * ds = up(sel), * di = up(info);
    const size_t no = (size_t) n * NH * split * HD, nm_ = (size_t) n * NH * split; float * o[2]; for (auto & x : o) x = dal<float>(no + 2 * nm_);
    cudaStream_t s; cudaStreamCreate(&s);
    auto go = [&](int w) { AttArgs a; std::memset(&a, 0, sizeof a); a.q = dq; a.q_stride = NH * HD; a.k_cache = k; a.v_cache = v; a.k_cell = a.v_cell = cell; a.part_o = o[w]; a.part_m = o[w] + no; a.part_l = o[w] + no + nm_; a.n_head = NH; a.n_kv = NKV; a.scale = 0.05f; a.R = sparse ? R : 1; a.base_c = db; if (sparse) { a.sel = ds; a.sel_stride = top; a.info = di; } a.pos = dp; a.n_dev = dn; a.split = split;
        const dim3 g(NKV, split, n), t(256); if (w == 0) k_attn<HD, KV><<<g, t, 0, s>>>(a); else k_attn_w<HD, KV, GM><<<g, t, 0, s>>>(a); };
    double ms[2]; for (int w = 0; w < 2; ++w) { cudaMemset(o[w], 0, (no + 2 * nm_) * 4); std::vector<double> T; for (int i = 0; i < 40; ++i) { cudaStreamSynchronize(s); auto t0 = std::chrono::steady_clock::now(); for (int j = 0; j < 4; ++j) go(w); cudaStreamSynchronize(s); T.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 4); } std::sort(T.begin(), T.end()); ms[w] = T[20]; }
    if (cudaGetLastError()) std::puts("CUDA ERROR");
    std::vector<float> h[2]; for (int w = 0; w < 2; ++w) { h[w].resize(no + 2 * nm_); cudaMemcpy(h[w].data(), o[w], h[w].size() * 4, cudaMemcpyDeviceToHost); }
    auto same = [&](int w) { return !std::memcmp(h[0].data(), h[w].data(), h[0].size() * 4); };
    const double gb = 2.0 * cell * (sparse ? std::min(L, 2048) : L) * n / 1e9;
    std::printf("%-22s L %6d  old %.3f ms %4.0f GB/s | new %.3f ms %4.0f GB/s %s\n", nm, L, ms[0], gb / ms[0] * 1e3, ms[1], gb / ms[1] * 1e3, same(1) ? "same bits" : "DIFFER"); if (!same(1)) bad = 1;
    cudaFree(k); cudaFree(v); cudaFree(dq); for (auto x : o) cudaFree(x);
}
int main(int argc, char ** argv) { const int L = argc > 1 ? std::atoi(argv[1]) : 24000, S = argc > 2 ? std::atoi(argv[2]) : 32; std::printf("split %d\n", S);
    run<128, KV_F16, 4>("Llama 3B f16", 24, 8, L, S); run<128, KV_Q8_0, 4>("Llama 3B q8_0", 24, 8, L, S); run<128, KV_Q4_0, 4>("Llama 3B q4_0", 24, 8, L, S);
    run<256, KV_F16, 8>("Qwen4 f16", 16, 2, 2048, S); run<256, KV_Q8_0, 8>("Qwen4 q8_0", 16, 2, 2048, S); run<256, KV_Q8_0, 4>("Qwen3.5-9B q8_0", 16, 4, L, S); 
    run<128, KV_F16, 8>("8 heads a group f16", 32, 4, L, S); run<128, KV_Q8_0, 8>("8 heads a group q8_0", 32, 4, L, S); run<128, KV_Q4_0, 8>("8 heads a group q4_0", 32, 4, L, S);
    run<128, KV_Q5_0, 8>("8 heads a group q5_0", 32, 4, L, S); run<256, KV_F16, 16>("16 heads a group f16", 16, 1, L, S); run<128, KV_F32, 4>("Llama 3B f32", 24, 8, L, S);
    run<128, KV_F16, 4>("3 chats f16", 24, 8, L, S, 3); run<128, KV_Q8_0, 4>("3 chats q8_0", 24, 8, L, S, 3); run<256, KV_Q8_0, 8>("3 chats, Qwen4 q8_0", 16, 2, L, S, 3);
    run<256, KV_F16, 8>("sparse f16", 16, 2, L, S, 1, true); run<256, KV_Q8_0, 8>("sparse, 3 chats q8_0", 16, 2, L, S, 3, true);
    return bad; }
