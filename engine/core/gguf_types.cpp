#include "gguf_types.h"

#include <cstddef>
#include <iterator>
#include <vector>

#include "quant.h"   // engine/quant.h: tlm::qtype_info, what the kernels decode (the in_quant_h column comes from it)

namespace tlm {

// Block sizes and bytes a block follow the published GGUF format definitions; the comments say what a block holds,
// so a reviewer can check each number without another source open. The last column (in_quant_h) is not written here:
// it is filled from tlm::qtype_info (engine/quant.h), so the two tables can't disagree (review X8/R7).
static const GgufTypeRow kBase[] = {
    // id  name        blk  bytes quant
    {  0, "F32",         1,   4, false, false },
    {  1, "F16",         1,   2, false, false },
    {  2, "Q4_0",       32,  18, true, false },   // f16 scale + 32 x 4 bits
    {  3, "Q4_1",       32,  20, true, false },   // f16 scale, f16 min + 32 x 4 bits
    {  6, "Q5_0",       32,  22, true, false },   // f16 scale + 32 high bits + 32 x 4 bits
    {  7, "Q5_1",       32,  24, true, false },   // f16 scale, f16 min + 32 high bits + 32 x 4 bits
    {  8, "Q8_0",       32,  34, true, false },   // f16 scale + 32 bytes
    {  9, "Q8_1",       32,  36, true, false },   // f16 scale, f16 scaled sum + 32 bytes (activations; not in files)
    { 10, "Q2_K",      256,  84, true, false },
    { 11, "Q3_K",      256, 110, true, false },
    { 12, "Q4_K",      256, 144, true, false },
    { 13, "Q5_K",      256, 176, true, false },
    { 14, "Q6_K",      256, 210, true, false },
    { 15, "Q8_K",      256, 292, true, false },   // f32 scale + 256 bytes + 16 x i16 sums (activations)
    { 16, "IQ2_XXS",   256,  66, true, false },   // f16 + 32 x u16
    { 17, "IQ2_XS",    256,  74, true, false },   // f16 + 32 x u16 + 8 scale bytes
    { 18, "IQ3_XXS",   256,  98, true, false },   // f16 + 96 bytes (grid indices, signs/scales)
    { 19, "IQ1_S",     256,  50, true, false },   // f16 + 32 bytes + 8 x u16
    { 20, "IQ4_NL",     32,  18, true, false },
    { 21, "IQ3_S",     256, 110, true, false },   // f16 + 64 + 8 + 32 + 4 bytes
    { 22, "IQ2_S",     256,  82, true, false },   // f16 + 64 + 8 + 8 bytes
    { 23, "IQ4_XS",    256, 136, true, false },
    { 24, "I8",          1,   1, false, false },
    { 25, "I16",         1,   2, false, false },
    { 26, "I32",         1,   4, false, false },
    { 27, "I64",         1,   8, false, false },
    { 28, "F64",         1,   8, false, false },
    { 29, "IQ1_M",     256,  56, true, false },   // 32 + 16 + 8 bytes (scale packed in the last 8)
    { 30, "BF16",        1,   2, false, false },
    { 34, "TQ1_0",     256,  54, true, false },   // 48 + 4 bytes of trits + f16
    { 35, "TQ2_0",     256,  66, true, false },   // 64 bytes of 2-bit values + f16
    { 39, "MXFP4",      32,  17, true, false },   // e8m0 scale + 32 x 4 bits
    { 40, "NVFP4",      64,  36, true, false },   // 4 x e4m3 scales + 64 x 4 bits
    { 41, "Q1_0",      128,  18, true, false },   // f16 scale + 128 sign bits
    { 42, "Q2_0",       64,  18, true, false },   // f16 scale + 64 x 2 bits
    { 43, "F8_E4M3",     1,   1, false, false },
};

// kBase with in_quant_h from engine/quant.h (made once, on first use)
static const std::vector<GgufTypeRow>& table() {
    static const std::vector<GgufTypeRow> rows = [] {
        std::vector<GgufTypeRow> v(std::begin(kBase), std::end(kBase));
        for (GgufTypeRow& r : v) r.in_quant_h = tlm::qtype_info(r.id).supported;
        return v;
    }();
    return rows;
}

const GgufTypeRow* gguf_type(int id) {
    for (const GgufTypeRow& r : table())
        if (r.id == id) return &r;
    return nullptr;
}

const GgufTypeRow* gguf_types(int& count) {
    count = (int)table().size();
    return table().data();
}

bool gguf_row_bytes(int id, uint64_t n, uint64_t& out) {
    const GgufTypeRow* r = gguf_type(id);
    if (!r || n % (uint64_t)r->blk) return false;
    const uint64_t blocks = n / (uint64_t)r->blk;
    if (blocks > UINT64_MAX / (uint64_t)r->bytes) return false;
    out = blocks * (uint64_t)r->bytes;
    return true;
}

} // namespace tlm
