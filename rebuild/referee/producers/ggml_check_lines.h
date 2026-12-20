// Producers of checks G and L for the ggml path, as engine/include/tlm/CHECK_LINES.md defines them. Header only; for the
// integrator to call from src/model/step.cpp (rebuild/referee/NEEDS_FROM_SRC.md says where). Owned by the referee
// (compartment 0); tested by producers/test_ggml_check_lines.cpp against a CPU-only ggml.
//
//   G   tlm_check::graph_once(kind, tokens, gf)        prints "graph: KIND tokens N nodes M hash H" once per (kind, N)
//                                                      when TIERLM_GRAPH_HASH is set
//   L   tlm_check::trace_line(name, t, v, pos)          prints the trace line (with " pos P" when pos >= 0)
//       tlm_check::trace_dump(name, t, v, pos)          writes <TIERLM_TRACE_DIR>/p<P>/<NAME>.f32 when P is in
//                                                      TIERLM_TRACE_POS: the last token's column, n0 float32
//
// The G hash, ggml path (CHECK_LINES "G"): 64-bit FNV-1a over the graph's nodes in order; per node, each integer as 8
// little-endian bytes: op, type, ne[0..3], nb[0..3], the op_params bytes (all GGML_MAX_OP_PARAMS of them), then each
// non-null source: its node index in the graph, or for a source that is not a node (a leaf: weights, inputs) 2^64-1
// followed by its type and ne[0..3]. Never names, addresses, times or data. Pointers that ggml keeps inside op_params
// are not fed (they differ from run to run): the custom ops (GGML_OP_MAP_CUSTOM1..3, GGML_OP_CUSTOM) keep only their
// n_tasks; the fork's GGML_OP_MOE_POST / GGML_OP_MOE_WAIT drop words 0-1 (the mailbox address). NEEDS_FROM_SRC.md
// asks compartment 1 to write that into CHECK_LINES.md.
#pragma once
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#define TLM_CHECK_MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define TLM_CHECK_MKDIR(p) mkdir(p, 0777)
#endif

namespace tlm_check {

struct Fnv1a {
    uint64_t h = 0xcbf29ce484222325ull;
    void byte(uint8_t b) { h ^= b; h *= 0x100000001b3ull; }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) byte((uint8_t)(v >> (8 * i))); }
    void bytes(const void* p, size_t n) { for (size_t i = 0; i < n; ++i) byte(((const uint8_t*)p)[i]); }
};

// The op_params bytes fed for one node: pointers ggml stores there zeroed (see the top of this file).
inline void op_params_fed(const ggml_tensor* t, uint8_t out[GGML_MAX_OP_PARAMS]) {
    std::memcpy(out, t->op_params, GGML_MAX_OP_PARAMS);
    switch (t->op) {
        case GGML_OP_MAP_CUSTOM1: case GGML_OP_MAP_CUSTOM2: case GGML_OP_MAP_CUSTOM3: case GGML_OP_CUSTOM: {
            int32_t n_tasks;                            // { fun, n_tasks, userdata }: only n_tasks (offset 8) is kept
            std::memcpy(&n_tasks, out + sizeof(void*), sizeof n_tasks);
            std::memset(out, 0, GGML_MAX_OP_PARAMS);
            std::memcpy(out + 8, &n_tasks, sizeof n_tasks);
            break;
        }
#ifndef TLM_CHECK_NO_MOE_OPS      // (the pinned fork's ops; define it for an upstream ggml)
        case GGML_OP_MOE_POST: case GGML_OP_MOE_WAIT:
            std::memset(out, 0, 8);                     // words 0-1: the mailbox's address
            break;
#endif
        default: break;
    }
}

// -> the hash; *nodes = the graph's node count
inline uint64_t graph_hash(ggml_cgraph* gf, int* nodes) {
    const int n = ggml_graph_n_nodes(gf);
    std::unordered_map<const ggml_tensor*, int> index;
    index.reserve((size_t)n * 2);
    for (int i = 0; i < n; ++i) index.emplace(ggml_graph_node(gf, i), i);
    Fnv1a f;
    uint8_t op[GGML_MAX_OP_PARAMS];
    for (int i = 0; i < n; ++i) {
        const ggml_tensor* t = ggml_graph_node(gf, i);
        f.u64((uint64_t)t->op);
        f.u64((uint64_t)t->type);
        for (int k = 0; k < 4; ++k) f.u64((uint64_t)t->ne[k]);
        for (int k = 0; k < 4; ++k) f.u64((uint64_t)t->nb[k]);
        op_params_fed(t, op);
        f.bytes(op, GGML_MAX_OP_PARAMS);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor* src = t->src[s];
            if (!src) continue;
            auto it = index.find(src);
            if (it != index.end() && it->second < i) { f.u64((uint64_t)it->second); continue; }
            f.u64(~0ull);
            f.u64((uint64_t)src->type);
            for (int k = 0; k < 4; ++k) f.u64((uint64_t)src->ne[k]);
        }
    }
    if (nodes) *nodes = n;
    return f.h;
}

inline std::string graph_line(const char* kind, int tokens, int nodes, uint64_t hash) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "graph: %s tokens %d nodes %d hash %016llx", kind, tokens, nodes, (unsigned long long)hash);
    return buf;
}

// Prints the G line for this graph the first time (kind, tokens) is seen in the run, when TIERLM_GRAPH_HASH is set.
// Costs one getenv per call when off. Returns true when it printed.
inline bool graph_once(const char* kind, int tokens, ggml_cgraph* gf) {
    static const bool on = std::getenv("TIERLM_GRAPH_HASH") != nullptr;
    if (!on) return false;
    static std::mutex mu;
    static std::set<std::pair<std::string, int>> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (!seen.insert({kind, tokens}).second) return false;
    int nodes = 0;
    const uint64_t h = graph_hash(gf, &nodes);
    std::fprintf(stderr, "%s\n", graph_line(kind, tokens, nodes, h).c_str());
    return true;
}

// ---- L ----
// CHECK_LINES names: "<result>-<layer>", or a name with no layer; the final norm is "final" (not "final--1").
inline std::string trace_name(const char* what, int layer) {
    return layer < 0 ? std::string(what) : std::string(what) + "-" + std::to_string(layer);
}

// v: the tensor's numbers (ggml_nelements(t) of them), read back already. pos < 0: no " pos" field.
inline void trace_line(const char* name, const ggml_tensor* t, const float* v, int pos) {
    const int64_t ne = ggml_nelements(t);
    double s = 0, ss = 0;
    for (int64_t i = 0; i < ne; ++i) { s += v[i]; ss += (double)v[i] * v[i]; }
    const int64_t last = ne - t->ne[0];
    auto at = [&](int64_t k) { return k < t->ne[0] ? v[last + k] : 0.0f; };
    char p[32] = "";
    if (pos >= 0) std::snprintf(p, sizeof p, " pos %d", pos);
    std::fprintf(stderr, "trace %-16s [%lld,%lld,%lld] sum %.6g rms %.6g%s | last: %.5g %.5g %.5g %.5g\n", name,
                 (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], s, std::sqrt(ss / (double)(ne > 0 ? ne : 1)), p,
                 at(0), at(1), at(2), at(3));
}

// True when whole vectors are asked for at this position (TIERLM_TRACE_DIR set, pos in TIERLM_TRACE_POS).
inline bool trace_dump_wanted(int pos) {
    static const char* dir = std::getenv("TIERLM_TRACE_DIR");
    static const std::set<int> want = [] {
        std::set<int> w;
        if (const char* s = std::getenv("TIERLM_TRACE_POS"))
            for (const char* c = s; *c;) {
                char* end = nullptr;
                const long v = std::strtol(c, &end, 10);
                if (end == c) { ++c; continue; }
                w.insert((int)v);
                c = end;
            }
        return w;
    }();
    return dir && *dir && pos >= 0 && want.count(pos);
}

// Writes the last token's column (t->ne[0] numbers) to <TIERLM_TRACE_DIR>/p<pos>/<name>.f32, raw little-endian float32,
// overwriting. Call after the result is complete (ggml's eval callback is: the scheduler has synchronised).
inline bool trace_dump(const char* name, const ggml_tensor* t, const float* v, int pos) {
    if (!trace_dump_wanted(pos)) return false;
    const std::string d = std::string(std::getenv("TIERLM_TRACE_DIR")) + "/p" + std::to_string(pos);
    TLM_CHECK_MKDIR(d.c_str());
    const std::string path = d + "/" + name + ".f32";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const int64_t n0 = t->ne[0], last = ggml_nelements(t) - n0;
    const size_t w = std::fwrite(v + last, sizeof(float), (size_t)n0, f);   // (every target is little-endian)
    std::fclose(f);
    return w == (size_t)n0;
}

} // namespace tlm_check
