#include "model_map.h"
#include "gguf_read.h"
#include <string>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>

using namespace tierlm;
static double gib(uint64_t b) { return b / (1024.0 * 1024.0 * 1024.0); }

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s model.gguf [--tensors | --all]\n", argv[0]); return 1; }
    // --all: every setting in the file and every tensor with its shape (to check a new kind of model's layout)
    if (argc > 2 && std::strcmp(argv[2], "--all") == 0) {
        tierlm::gg::File* g = tierlm::gg::open(argv[1]);
        if (!g) { std::fprintf(stderr, "error: can't read %s\n", argv[1]); return 1; }
        for (int64_t k = 0; k < tierlm::gg::n_kv(g); ++k) {
            const char* key = tierlm::gg::key(g, k);
            const tierlm::gg::KvType t = tierlm::gg::kv_type(g, k);
            std::printf("%-56s ", key);
            switch (t) {
                case tierlm::gg::U32: std::printf("%u\n", tierlm::gg::val_u32(g, k)); break;
                case tierlm::gg::I32:  std::printf("%d\n", tierlm::gg::val_i32(g, k)); break;
                case tierlm::gg::F32: std::printf("%g\n", tierlm::gg::val_f32(g, k)); break;
                case tierlm::gg::Bool: std::printf("%s\n", tierlm::gg::val_bool(g, k) ? "true" : "false"); break;
                case tierlm::gg::U64: std::printf("%llu\n", (unsigned long long)tierlm::gg::val_u64(g, k)); break;
                case tierlm::gg::Str: {
                    std::string v = tierlm::gg::val_str(g, k);
                    if (v.size() > 200) v = v.substr(0, 200) + "... (" + std::to_string(v.size()) + " chars)";
                    for (char& ch : v) if (ch == '\n') ch = ' ';
                    std::printf("%s\n", v.c_str());
                    break;
                }
                case tierlm::gg::Arr: {
                    const tierlm::gg::KvType at = tierlm::gg::arr_type(g, k); const size_t n = tierlm::gg::arr_len(g, k);
                    std::printf("[%zu x %s]", n, tierlm::gg::type_name(at));
                    if ((at == tierlm::gg::I32 || at == tierlm::gg::U32) && n <= 64) { for (size_t i = 0; i < n; ++i) std::printf(" %d", ((const int32_t*)tierlm::gg::arr_data(g, k))[i]); }
                    else if (at == tierlm::gg::Bool && n <= 128) { for (size_t i = 0; i < n; ++i) std::printf("%d", ((const int8_t*)tierlm::gg::arr_data(g, k))[i] ? 1 : 0); }
                    else if (at == tierlm::gg::Str && n > 0) std::printf(" first: %s", tierlm::gg::arr_text(g, k, 0));
                    std::printf("\n"); break;
                }
                default: std::printf("(%s)\n", tierlm::gg::type_name(t));
            }
        }
        std::printf("\n");
        for (int64_t k = 0; k < tierlm::gg::n_tensors(g); ++k) {
            const char* name = tierlm::gg::tensor_name(g, k);
            const int64_t* ne = tierlm::gg::tensor_ne(g, k);
            std::printf("%-48s %-8s [%lld, %lld, %lld, %lld]\n", name, tierlm::gg::tensor_type_name(g, k), (long long)ne[0], (long long)ne[1], (long long)ne[2], (long long)ne[3]);
        }
        tierlm::gg::close(g);
        return 0;
    }
    ModelMap m;
    try { m = load_model_map(argv[1]); }
    catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }

    if (m.parts > 1) std::printf("split model: %d files\n", m.parts);
    std::printf("arch: %s | layers: %d | experts: %d (active %d) | tensors: %zu | total: %.2f GiB\n\n",
                m.arch.c_str(), m.n_layers, m.n_experts, m.n_experts_used, m.tensors.size(), gib(m.total_bytes));

    std::map<Role, std::pair<uint64_t, int>> by_role;
    std::map<int, uint64_t> by_layer;
    for (const auto& t : m.tensors) {
        auto& r = by_role[t.role]; r.first += t.bytes; r.second++;
        if (t.layer >= 0) by_layer[t.layer] += t.bytes;
    }

    std::printf("%-14s %8s %10s %7s\n", "role", "tensors", "GiB", "share");
    for (const auto& [role, v] : by_role)
        std::printf("%-14s %8d %10.2f %6.1f%%\n", role_name(role), v.second, gib(v.first),
                    100.0 * v.first / m.total_bytes);

    if (!by_layer.empty()) {
        uint64_t lo = UINT64_MAX, hi = 0;
        for (const auto& [l, b] : by_layer) { if (b < lo) lo = b; if (b > hi) hi = b; }
        std::printf("\nper layer: %.3f to %.3f GiB\n", gib(lo), gib(hi));
    }

    if (argc > 2 && std::strcmp(argv[2], "--tensors") == 0) {
        std::printf("\n");
        for (const auto& t : m.tensors)
            std::printf("%-44s %-14s %-8s %10.2f MiB\n", t.name.c_str(), role_name(t.role),
                        t.type.c_str(), t.bytes / (1024.0 * 1024.0));
    }
    return 0;
}
