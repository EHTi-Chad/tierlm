// Developers: the DFlash 2 drafter's graph (src/dflash.cpp) on the CPU with small random weights, its inputs,
// weights and results written to a file that tests/dflash_ref.py recomputes independently (numpy) and compares.
// Usage: tierlm-dflash-check out.bin
#include "dflash.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "backends.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace tierlm;

static std::mt19937 rng(1234);
static void fill(ggml_tensor* t, float scale) {
    std::normal_distribution<float> d(0.0f, scale);
    if (t->type == GGML_TYPE_F32) { float* p = (float*)t->data; for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = d(rng); }
    else if (t->type == GGML_TYPE_F16) { auto* p = (ggml_fp16_t*)t->data; for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = ggml_fp32_to_fp16(d(rng)); }
}
static FILE* out;
static void dump(const char* name, ggml_tensor* t) {
    std::vector<float> v(ggml_nelements(t));
    for (int64_t i = 0; i < ggml_nelements(t); ++i)
        v[i] = t->type == GGML_TYPE_F32 ? ((float*)t->data)[i] : t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((ggml_fp16_t*)t->data)[i]) : (float)((int32_t*)t->data)[i];
    const int32_t nl = (int32_t)std::strlen(name), nd = 4;
    std::fwrite(&nl, 4, 1, out); std::fwrite(name, 1, nl, out); std::fwrite(&nd, 4, 1, out);
    for (int i = 0; i < 4; ++i) { const int64_t n = t->ne[i]; std::fwrite(&n, 8, 1, out); }
    std::fwrite(v.data(), 4, v.size(), out);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: tierlm-dflash-check out.bin\n"); return 1; }
    DflashConfig cf;
    cf.hidden = 256; cf.n_layer = 2; cf.n_head = 4; cf.n_kv = 2; cf.head_dim = 64; cf.ffn = 512;
    cf.block = 8; cf.window = 32; cf.conv_taps = 2; cf.conv_group = 16; cf.taps = {3, 5, 7};
    cf.rope_theta = 10000.0f;
    const int H = cf.hidden, NT = (int)cf.taps.size(), N = 20, T = cf.block, R = cf.window, D = cf.head_dim, KV = cf.n_kv;
    ggml_backend_t cpu = cpu_backend_init();             // the CPU engine is a loadable part on Windows: compute through it
    ggml_init_params ip{ (size_t)512 << 20, nullptr, false };
    ggml_context* c = ggml_init(ip);
    DflashWeights w;
    auto mk = [&](const char* name, int64_t a, int64_t b = 1, int64_t cc = 1, ggml_type ty = GGML_TYPE_F32) {
        ggml_tensor* t = cc > 1 ? ggml_new_tensor_3d(c, ty, a, b, cc) : b > 1 ? ggml_new_tensor_2d(c, ty, a, b) : ggml_new_tensor_1d(c, ty, a);
        ggml_set_name(t, name);
        return t;
    };
    w.fc = mk("fc", (int64_t)NT * H, H); fill(w.fc, 0.03f);
    w.hidden_norm = mk("hidden_norm", H); fill(w.hidden_norm, 0.3f);
    w.norm = mk("norm", H); fill(w.norm, 0.3f);
    for (int l = 0; l < cf.n_layer; ++l) {
        DflashLayer L;
        std::string p = "l" + std::to_string(l) + ".";
        auto nm = [&](const char* s) { static std::vector<std::string> keep; keep.push_back(p + s); return keep.back().c_str(); };
        L.in_norm = mk(nm("in_norm"), H); fill(L.in_norm, 0.3f);
        L.post_norm = mk(nm("post_norm"), H); fill(L.post_norm, 0.3f);
        L.wq = mk(nm("wq"), H, D * cf.n_head); fill(L.wq, 0.06f);
        L.wk = mk(nm("wk"), H, D * KV); fill(L.wk, 0.06f);
        L.wv = mk(nm("wv"), H, D * KV); fill(L.wv, 0.06f);
        L.wo = mk(nm("wo"), D * cf.n_head, H); fill(L.wo, 0.06f);
        L.q_norm = mk(nm("q_norm"), D); fill(L.q_norm, 0.3f);
        L.k_norm = mk(nm("k_norm"), D); fill(L.k_norm, 0.3f);
        L.gate = mk(nm("gate"), H, cf.ffn); fill(L.gate, 0.06f);
        L.up = mk(nm("up"), H, cf.ffn); fill(L.up, 0.06f);
        L.down = mk(nm("down"), cf.ffn, H); fill(L.down, 0.04f);
        L.aconv_base = mk(nm("aconv_base"), H, cf.conv_taps, 2); fill(L.aconv_base, 0.5f);
        L.aconv_proj = mk(nm("aconv_proj"), H, 2 * cf.conv_taps * (H / cf.conv_group)); fill(L.aconv_proj, 0.05f);
        L.mconv_base = mk(nm("mconv_base"), H, cf.conv_taps, 2); fill(L.mconv_base, 0.5f);
        L.mconv_proj = mk(nm("mconv_proj"), H, 2 * cf.conv_taps * (H / cf.conv_group)); fill(L.mconv_proj, 0.05f);
        L.k_ring = mk(nm("k_ring"), D * KV, R, 1, GGML_TYPE_F16); std::memset(L.k_ring->data, 0, ggml_nbytes(L.k_ring));
        L.v_ring = mk(nm("v_ring"), D * KV, R, 1, GGML_TYPE_F16); std::memset(L.v_ring->data, 0, ggml_nbytes(L.v_ring));
        w.layers.push_back(L);
    }
    // the context: N tokens (positions 0..N-1, ring row pos % R)
    ggml_tensor* taps = mk("taps", (int64_t)NT * H, N); fill(taps, 1.0f);
    ggml_tensor* pos = mk("ctx_pos", N, 1, 1, GGML_TYPE_I32);
    ggml_tensor* cells = mk("ctx_cells", N, 1, 1, GGML_TYPE_I64);
    for (int i = 0; i < N; ++i) { ((int32_t*)pos->data)[i] = i; ((int64_t*)cells->data)[i] = i % R; }
    ggml_cgraph* gf = ggml_new_graph_custom(c, 8192, false);
    dflash_ctx_nodes(c, gf, w, cf, taps, pos, cells);
    ggml_backend_graph_compute(cpu, gf);
    // the block at positions N..N+T-1
    ggml_tensor* emb = mk("emb", H, T); fill(emb, 1.0f);
    ggml_tensor* bpos = mk("block_pos", T, 1, 1, GGML_TYPE_I32);
    for (int i = 0; i < T; ++i) ((int32_t*)bpos->data)[i] = N + i;
    ggml_tensor* mask = mk("mask", R + T, T, 1, GGML_TYPE_F16);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < R + T; ++s) {
            bool seen = s < R ? (s < N) : (s - R <= t);          // ring rows 0..N-1 hold positions 0..N-1 (N <= R here)
            ((ggml_fp16_t*)mask->data)[(size_t)t * (R + T) + s] = ggml_fp32_to_fp16(seen ? 0.0f : -INFINITY);
        }
    ggml_tensor* h = dflash_block_nodes(c, w, cf, emb, bpos, mask);
    ggml_cgraph* gb = ggml_new_graph_custom(c, 8192, false);
    ggml_build_forward_expand(gb, h);
    ggml_backend_graph_compute(cpu, gb);
    out = std::fopen(argv[1], "wb");
    for (ggml_tensor* t = ggml_get_first_tensor(c); t; t = ggml_get_next_tensor(c, t))
        if (t->name[0] && std::strncmp(t->name, "node", 4) && std::strncmp(t->name, "leaf", 4)) dump(t->name, t);
    dump("out_hidden", h);
    std::fclose(out);
    std::printf("wrote %s\n", argv[1]);
    ggml_free(c);
    return 0;
}
