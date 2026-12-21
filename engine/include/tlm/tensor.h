// tierlm engine contracts: what the core knows about one weight, and the light view the kernels take.
//
// Owner: compartment 1 (this file), filled in by 2 (loader/placement) and 2b (repack). Read by everyone.
// The type numbers are the GGUF file's own (engine/quant.h, tlm::Type): one table for the file, the repack and the kernels.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "quant.h"   // engine/quant.h: tlm::Type, qtype_info, row_bytes (host-only use here)

namespace tlm {

// Where a tensor's bytes live after placement.
enum class Home : uint8_t {
    Vram,    // device memory of one card (TensorDesc::device)
    Ram,     // host memory; pinned (TensorDesc::pinned) when the card copies from it
    Ssd,     // mapped from a file on a drive, read as touched (the SSD tier)
    Split,   // an expert tensor whose experts live in different homes: see ExpertTable (core.h)
};

// The in-memory layout chosen at load (compartment 2b). The file on disk never changes (rule 1).
enum class Layout : uint8_t {
    File,           // the GGUF bytes as they are
    Q8FromBf16,     // BF16 rows turned into Q8_0 rows (today's bf16_q8)
    F16FromBf16,    // BF16 into FP16 (Turing has no BF16 math)
    RowInterleave,  // `interleave` rows' blocks side by side, for wide tensor-core tiles
    Fp4Swizzled,    // NVFP4 blocks and scales in the order sm_120's FP4 MMA reads them (tier B only)
    CpuRepack,      // host layout of the RAM-expert CPU kernels (x86 SIMD tiles)
};

// What a tensor is for: used by placement priority (always-used first) and by MAP/FAMILY_BLOCKS. Never a model name.
enum class Role : uint8_t {
    Embedding, Output, Norm, Attention, Recurrent, Router, Expert, SharedExpert, DenseFfn,
    StreamMixer,    // hyper-connections / mHC / NemoChonk streams
    SideTable,      // n-gram (PLE) tables, per-layer inputs: read by row, like the embedding
    Draft,          // MTP block / drafter weights
    Other,
};

// One weight after placement. Plain data: the loader writes it once at load, then only Home::Split tensors change
// (through ExpertTable, never through this struct). Shapes follow GGUF: ne[0] = numbers a row (the input width).
struct TensorDesc {
    std::string name;               // the GGUF name ("blk.3.attn_q.weight"), or a repack's own name
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
    Type file_type = T_F32;         // as stored in the file
    Type type = T_F32;              // as stored in memory (after repack)
    Layout layout = Layout::File;
    int interleave = 1;             // rows per tile (Layout::RowInterleave)
    size_t nb[4] = {0, 0, 0, 0};    // byte strides in memory: nb[1] row, nb[2] expert / matrix, nb[3]
    size_t bytes = 0;               // in memory
    Role role = Role::Other;
    int layer = -1;                 // -1: not a layer's (embedding, head, final norm)
    Home home = Home::Ram;
    int device = -1;                // card index for Home::Vram (index into the core's device list)
    bool pinned = false;            // Home::Ram: page-locked (the card can copy from it at link speed)
    void* dev = nullptr;            // device address (Home::Vram), or the device alias of pinned host memory
    const void* host = nullptr;     // host address (Home::Ram, Home::Ssd), else null
    int file = 0;                   // which part of a split GGUF
    uint64_t file_offset = 0;       // of the tensor's bytes in that part
    uint64_t file_bytes = 0;        // in the file (differs from `bytes` after a repack)
    bool is_expert_stack() const { return role == Role::Expert && ne[2] > 1; }
};

// The view a kernel takes of a 2-D (or per-expert 3-D) weight. Built from TensorDesc by the family at bind time;
// kernels never see names, homes or files.
struct MatView {
    const void* data = nullptr;     // device address
    Type type = T_F32;
    Layout layout = Layout::File;
    int64_t ne0 = 0, ne1 = 0, ne2 = 1;   // input width, rows, experts (1: not experts)
    size_t nb1 = 0, nb2 = 0;        // bytes a row, bytes an expert
    bool valid() const { return data != nullptr && ne0 > 0 && ne1 > 0; }
};

inline MatView mat_view(const TensorDesc& t) {
    MatView w;
    w.data = t.dev;
    w.type = t.type;
    w.layout = t.layout;
    w.ne0 = t.ne[0]; w.ne1 = t.ne[1]; w.ne2 = t.ne[2];
    w.nb1 = t.nb[1]; w.nb2 = t.nb[2];
    return w;
}

// Check P (placement): one line per tensor saying where it lives, in a fixed format, no addresses and no times, so two
// runs (or the ggml path and the new engine) give byte-identical text for the same placement. The exact format and
// when it is printed: engine/include/tlm/CHECK_LINES.md, "P". These helpers write it; producers must not hand-roll it.
inline const char* home_name(Home h) {
    switch (h) { case Home::Vram: return "vram"; case Home::Ram: return "ram"; case Home::Ssd: return "ssd"; case Home::Split: return "split"; }
    return "?";
}
inline const char* layout_name(Layout l) {
    switch (l) {
        case Layout::File: return "file"; case Layout::Q8FromBf16: return "q8_from_bf16"; case Layout::F16FromBf16: return "f16_from_bf16";
        case Layout::RowInterleave: return "interleave"; case Layout::Fp4Swizzled: return "fp4_swizzled"; case Layout::CpuRepack: return "cpu_repack";
    }
    return "?";
}
// "home tensor blk.3.ffn_up_exps.weight split device 0 pinned 0 layout file file_type 12 type 12 bytes 150994944"
inline std::string placement_line(const TensorDesc& t) {
    return "home tensor " + t.name + " " + home_name(t.home) + " device " + std::to_string(t.device) + " pinned " +
           (t.pinned ? "1" : "0") + " layout " + layout_name(t.layout) + " file_type " + std::to_string((int)t.file_type) +
           " type " + std::to_string((int)t.type) + " bytes " + std::to_string(t.bytes);
}
// For a Home::Split tensor, after its placement_line: one line per run of consecutive experts with the same home,
// experts in id order, FIRST-LAST inclusive. "home experts blk.3.ffn_up_exps.weight 0-95 vram"
inline std::string placement_experts_line(const TensorDesc& t, int first, int last, Home h) {
    return "home experts " + t.name + " " + std::to_string(first) + "-" + std::to_string(last) + " " + home_name(h);
}

// The core's table of every tensor, by name. Lookups happen at bind time only (not per step).
class TensorTable {
public:
    virtual ~TensorTable() = default;
    virtual const TensorDesc* find(const std::string& name) const = 0;   // null: not in the file
    virtual size_t count() const = 0;
    virtual const TensorDesc& at(size_t i) const = 0;
    // "blk.<layer>.<suffix>" or null: the usual way a family asks
    const TensorDesc* layer(int il, const char* suffix) const {
        return find("blk." + std::to_string(il) + "." + suffix);
    }
};

} // namespace tlm
