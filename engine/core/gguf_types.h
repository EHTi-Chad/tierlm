// tierlm engine core: every GGUF tensor type number the reader accepts, with its block size and bytes a block.
//
// One table for the whole engine (line e, S10). The numbers are the GGUF file format's own. engine/quant.h holds the
// subset the kernels decode today (in_quant_h is read from it, not kept here); this table is wider: the reader must open every file tierlm runs (rule 1), and a
// tensor whose type has no kernel yet is the loader's business (fall back), not the reader's.
//
// Plain C++17, no ggml, no GPU headers.
#pragma once
#include <cstdint>

namespace tlm {

struct GgufTypeRow {
    int id;              // GGUF tensor type number
    const char* name;    // as gguf-py and llama.cpp print it
    int blk;             // numbers a block (1 for plain number types)
    int bytes;           // bytes a block
    bool quant;          // a block format (not a plain number type)
    bool in_quant_h;     // engine/quant.h decodes it today (filled from tlm::qtype_info: one source)
};

// Null for a number the reader refuses: never assigned, or retired from GGUF files (4, 5: Q4_2/Q4_3; 31-33, 36-38:
// the old in-file repacks of Q4_0 and IQ4_NL).
const GgufTypeRow* gguf_type(int id);

// The whole table in id order (for tests and gguf_diff --types).
const GgufTypeRow* gguf_types(int& count);

// Bytes of `n` numbers of type `id` along a row; false if the type is unknown, n is not a whole number of blocks,
// or the result would overflow.
bool gguf_row_bytes(int id, uint64_t n, uint64_t& out);

} // namespace tlm
