// Tests producers/ggml_check_lines.h on the CPU (no GPU, no tierlm): builds small ggml graphs and checks the G hash is
// structural (two contexts with different addresses and data give the same hash; another shape, op parameter, source
// order or custom-op choice gives another), that the custom ops' pointers are not fed, that the hash matches an
// independent byte-by-byte FNV-1a written here, and that the L line and the whole-vector file are in CHECK_LINES's format.
//
//   cmake -S third_party/ggml -B build-ggml -DGGML_CPU=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF
//   cmake --build build-ggml --target ggml-base
//   g++ -std=c++17 -I third_party/ggml/include rebuild/referee/producers/test_ggml_check_lines.cpp
//       build-ggml/src/libggml-base.a -fopenmp -lpthread -lm -o test_check_lines
//   TIERLM_TRACE_DIR=/tmp/trace-test TIERLM_TRACE_POS=3,7 ./test_check_lines /tmp/trace-test
// Last line: CHECK LINES PASS / CHECK LINES FAIL.
#include "ggml_check_lines.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static int fails = 0;
static void expect(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    fails += !ok;
}

static void dummy_a(ggml_tensor*, const ggml_tensor*, int, int, void*) {}
static void dummy_b(ggml_tensor*, const ggml_tensor*, int, int, void*) {}

struct Built { ggml_context* ctx; ggml_cgraph* gf; };

// variant: 0 base, 1 another width, 2 another scale parameter, 3 sources swapped, 4 custom op B, 5 padding junk
static Built build(int variant, size_t junk_before) {
    ggml_init_params ip{ 64 * 1024 * 1024, nullptr, false };
    ggml_context* c = ggml_init(ip);
    std::vector<ggml_tensor*> pad;
    for (size_t i = 0; i < junk_before; ++i) pad.push_back(ggml_new_tensor_1d(c, GGML_TYPE_F32, 17));   // (moves addresses)
    const int64_t W = variant == 1 ? 96 : 64;
    ggml_tensor* w = ggml_new_tensor_2d(c, GGML_TYPE_F32, W, 32);
    ggml_tensor* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, W, 4);
    for (int64_t i = 0; i < ggml_nelements(w); ++i) ((float*)w->data)[i] = (float)(i % 7) * (junk_before ? 0.5f : 1.0f);
    ggml_tensor* y = variant == 3 ? ggml_mul_mat(c, x, w) : ggml_mul_mat(c, w, x);
    y = ggml_scale(c, y, variant == 2 ? 0.25f : 0.5f);
    ggml_set_name(y, junk_before ? "tr:other-name" : "tr:ffn_out-0");     // (names never fed)
    y = ggml_map_custom1(c, y, variant == 4 ? dummy_b : dummy_a, 1, junk_before ? (void*)&pad : nullptr);
    y = ggml_rms_norm(c, y, 1e-6f);
    ggml_cgraph* gf = ggml_new_graph(c);
    ggml_build_forward_expand(gf, y);
    return {c, gf};
}

// The hash written out by hand from CHECK_LINES "G" (an independent check of the header's loop).
static uint64_t by_hand(ggml_cgraph* gf) {
    uint64_t h = 0xcbf29ce484222325ull;
    auto byte = [&](uint8_t b) { h = (h ^ b) * 0x100000001b3ull; };
    auto u64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) byte((uint8_t)(v >> (8 * i))); };
    const int n = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n; ++i) {
        ggml_tensor* t = ggml_graph_node(gf, i);
        u64(t->op); u64(t->type);
        for (int k = 0; k < 4; ++k) u64((uint64_t)t->ne[k]);
        for (int k = 0; k < 4; ++k) u64((uint64_t)t->nb[k]);
        uint8_t op[GGML_MAX_OP_PARAMS];
        std::memcpy(op, t->op_params, sizeof op);
        if (t->op == GGML_OP_MAP_CUSTOM1) { int32_t nt; std::memcpy(&nt, op + 8, 4); std::memset(op, 0, sizeof op); std::memcpy(op + 8, &nt, 4); }
        for (uint8_t b : op) byte(b);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor* src = t->src[s];
            if (!src) continue;
            int at = -1;
            for (int j = 0; j < i; ++j) if (ggml_graph_node(gf, j) == src) at = j;
            if (at >= 0) { u64((uint64_t)at); continue; }
            u64(~0ull); u64(src->type);
            for (int k = 0; k < 4; ++k) u64((uint64_t)src->ne[k]);
        }
    }
    return h;
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "trace-test";
    int n0 = 0, n1 = 0;
    Built a = build(0, 0), b = build(0, 5);
    const uint64_t ha = tlm_check::graph_hash(a.gf, &n0), hb = tlm_check::graph_hash(b.gf, &n1);
    expect(ha == hb && n0 == n1 && n0 > 0, "same structure, other addresses, data, names, custom-op userdata: same hash");
    expect(ha == by_hand(a.gf), "header's hash equals the byte-by-byte FNV-1a of CHECK_LINES G");
    const char* what[] = {"", "another width", "another scale parameter", "sources swapped", "another custom function"};
    for (int v = 1; v <= 3; ++v) {
        Built o = build(v, 0);
        expect(tlm_check::graph_hash(o.gf, nullptr) != ha, what[v]);
        ggml_free(o.ctx);
    }
    {   // a custom op's function is a pointer, so it is not fed: the custom function alone changes nothing
        Built o = build(4, 0);
        expect(tlm_check::graph_hash(o.gf, nullptr) == ha, "another custom function, same shapes: same hash (pointers not fed)");
        ggml_free(o.ctx);
    }
    const std::string line = tlm_check::graph_line("decode", 1, n0, ha);
    expect(line.size() == std::string("graph: decode tokens 1 nodes ").size() + std::to_string(n0).size() + 6 + 16 &&
           line.compare(0, 30, "graph: decode tokens 1 nodes " + std::to_string(n0)) == 0, ("G line: " + line).c_str());
    expect(tlm_check::trace_name("final", -1) == "final" && tlm_check::trace_name("ffn_out", 3) == "ffn_out-3", "L names: final, ffn_out-3");
    // whole vector: last column of a [4, 3] tensor, under TIERLM_TRACE_DIR / TIERLM_TRACE_POS (set by the caller: pos 7 wanted)
    ggml_init_params ip{ 1024 * 1024, nullptr, false };
    ggml_context* c = ggml_init(ip);
    ggml_tensor* t = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, 3);
    std::vector<float> v(12);
    for (int i = 0; i < 12; ++i) v[i] = (float)i;
    tlm_check::trace_line("final", t, v.data(), 7);
    const bool wrote = tlm_check::trace_dump("final", t, v.data(), 7), skipped = !tlm_check::trace_dump("final", t, v.data(), 8);
    std::ifstream f(dir + "/p7/final.f32", std::ios::binary);
    float back[5] = {0, 0, 0, 0, -1};
    f.read((char*)back, sizeof back);
    expect(wrote && skipped && f.gcount() == 16 && back[0] == 8 && back[3] == 11, "whole vector: p7/final.f32 holds the last column (4 floats); pos 8 not written");
    ggml_free(c);
    ggml_free(a.ctx);
    ggml_free(b.ctx);
    std::printf("%s\n", fails ? "CHECK LINES FAIL" : "CHECK LINES PASS");
    return fails ? 1 : 0;
}
