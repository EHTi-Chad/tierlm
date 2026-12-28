#include "gguf_read.h"
#include <cstdio>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s model.gguf\n", argv[0]); return 1; }
    tierlm::gg::File* g = tierlm::gg::open(argv[1]);
    if (!g) { std::fprintf(stderr, "failed to read %s\n", argv[1]); return 1; }

    for (int64_t i = 0; i < tierlm::gg::n_kv(g); ++i) {
        const char* key = tierlm::gg::key(g, i);
        tierlm::gg::KvType t = tierlm::gg::kv_type(g, i);
        std::printf("%-48s ", key);
        switch (t) {
            case tierlm::gg::Str:  std::printf("str  %.60s\n", tierlm::gg::val_str(g, i)); break;
            case tierlm::gg::U32:  std::printf("u32  %u\n", tierlm::gg::val_u32(g, i)); break;
            case tierlm::gg::I32:   std::printf("i32  %d\n", tierlm::gg::val_i32(g, i)); break;
            case tierlm::gg::F32: std::printf("f32  %g\n", tierlm::gg::val_f32(g, i)); break;
            case tierlm::gg::Bool:    std::printf("bool %s\n", tierlm::gg::val_bool(g, i) ? "true" : "false"); break;
            case tierlm::gg::Arr:   std::printf("arr  %s[%zu]\n", tierlm::gg::type_name(tierlm::gg::arr_type(g, i)), tierlm::gg::arr_len(g, i)); break;
            default:                std::printf("%s\n", tierlm::gg::type_name(t)); break;
        }
    }
    tierlm::gg::close(g);
    return 0;
}
