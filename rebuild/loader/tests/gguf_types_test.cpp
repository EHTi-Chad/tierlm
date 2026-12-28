// R7 (review X8): engine/core's type table and engine/quant.h's tlm::qtype_info are one table. Checks that every type
// quant.h decodes is in gguf_types with the same name, block size and bytes, and that in_quant_h says exactly that.
//   g++ -std=c++17 -I engine rebuild/loader/tests/gguf_types_test.cpp engine/core/gguf_types.cpp && ./a.out
#include "core/gguf_types.h"
#include "quant.h"

#include <cstdio>
#include <cstring>

int main() {
    int n = 0, bad = 0, in_q = 0;
    const tlm::GgufTypeRow* rows = tlm::gguf_types(n);
    for (int i = 0; i < n; ++i) {
        const tlm::TypeInfo q = tlm::qtype_info(rows[i].id);
        if (rows[i].in_quant_h != q.supported) { std::printf("id %d: in_quant_h %d, quant.h %d\n", rows[i].id, rows[i].in_quant_h, q.supported); ++bad; }
        if (q.supported && (q.blk != rows[i].blk || q.bytes != rows[i].bytes || std::strcmp(q.name, rows[i].name))) {
            std::printf("id %d: %s %d/%d here, %s %d/%d in quant.h\n", rows[i].id, rows[i].name, rows[i].blk, rows[i].bytes, q.name, q.blk, q.bytes);
            ++bad;
        }
        in_q += rows[i].in_quant_h;
    }
    for (int id = 0; id < 256; ++id)
        if (tlm::qtype_info(id).supported && !tlm::gguf_type(id)) { std::printf("id %d: in quant.h, not in gguf_types\n", id); ++bad; }
    std::printf("gguf_types: %d rows, %d decoded by quant.h, %d problems\n", n, in_q, bad);
    return bad ? 1 : 0;
}
