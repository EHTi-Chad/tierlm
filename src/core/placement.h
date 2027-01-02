// src/core/placement.h: the tier loader's decisions as one pure function (S3, rebuild/contracts/SPLIT_PLAN.md).
//
// In: the hardware (cards' free memory, RAM, what the OS can still promise), the settings (LoadOptions and the
// TIERLM_* test switches, read by the caller) and the weights (name and sizes of every tensor, in the weight context's
// order). Out: where every weight goes (each card, RAM, the drive), which experts of which layers go to VRAM, where each
// layer's context memory lives. No OS calls, no environment, no allocation of model memory: the loader
// (src/model/load.cpp, sec_placement / sec_ssd) gathers the input and carries the plan out. The decisions are the ones
// load_once made inline up to d1ed5db, in the same order, with the same messages.
//
// Recorded inputs: TIERLM_PLACEMENT_RECORD=<file> makes the loader write the input and the plan as text (write_input,
// write_plan); rebuild/loader/tests/placement_replay reads such a file, plans again and compares.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tierlm::place {

// RAM that must stay free, beside what the plan needs, for the weights in RAM to be pinned (page-locked): pinned memory
// can't be paged out, and Windows needs what's left. Unpinned, experts go to the card more slowly.
constexpr uint64_t kPinRoom = (uint64_t)8 << 30;

struct Gpu {
    uint64_t free = 0, total = 0;   // the card's memory as its engine reports it, before the load
    bool igpu = false;              // integrated graphics (memory borrowed from RAM)
};

// One weight descriptor of the weight context (file tensors and those the loader added before placement), in order.
struct Tensor {
    std::string name;
    uint64_t gpu_bytes = 0;         // its size in the first card's memory, padded to that memory's alignment (no card: 0)
    uint64_t cpu_bytes = 0;         // its size in ordinary RAM (the CPU buffer type's)
    uint64_t nbytes = 0;            // its bytes as laid out
    int64_t ne2 = 1;                // matrices in it (experts)
    uint64_t nb2 = 0;               // bytes a matrix
    bool skip = false;              // in the file but not loaded (rearranged or packed at load instead)
    bool in_file = false;           // read from a file part (not made at load)
    bool aligned32 = false;         // its offset in that file is a multiple of 32
    bool bf16_conv = false;         // BF16 turned into Q8_0 as it is read
};

struct Input {
    // ---- hardware ----
    std::vector<Gpu> gpus;          // cards in use, in the core's order (the main one first)
    uint64_t ram_free = 0, ram_total = 0;   // system RAM (0: unknown)
    bool commit_known = false;      // the OS limits what it can promise (RAM and page file together): Windows
    uint64_t commit_avail = 0, commit_total = 0;   // ... what it can still promise, and the limit
    uint64_t lend_gran = 0;         // granularity of VRAM lent to experts (0: not available)
    // ---- settings (LoadOptions and test switches) ----
    int vram_budget_mb = 0, vram_reserve_mb = 0;
    std::vector<uint64_t> vram_forced;   // TIERLM_VRAM_BYTES: bytes per card
    std::string split_mode = "auto";
    bool live_wanted = false;       // live_hot or TIERLM_LIVE_EXPERTS
    bool hot_even = false;          // (with it) every layer its smallest set of experts in VRAM first; TIERLM_HOT_EVEN=0: not
    bool embd_vram = false;         // TIERLM_EMBD_VRAM
    bool table_pin = true;          // a table looked up by row goes to the drive when the experts in RAM can only then be pinned (TIERLM_TABLE_PIN=0: not)
    bool mtp_vram_first = true;     // not TIERLM_MTP_VRAM=0
    bool kv_ram_env = false;        // TIERLM_KV_RAM=1
    int kv_layers_ram = 0;          // -2: only what must, -1: as many as let more feed-forward parts into VRAM, n: that many at least, 0: none; with dense_ffn: whole layers' keys and values may go to RAM when the card can't hold them all (TIERLM_KV_LAYERS_RAM=0: not)
    bool dense_ffn = false;         // a dense model on the new engine (split "auto"): when it doesn't fit, only feed-forward parts leave the card
    int kv_split_env = -1;          // TIERLM_KV_SPLIT: -1 unset, 0, 1
    int kv_split_opt = -1;          // LoadOptions::kv_split
    bool kv_split_card = false;     // the first card's engine splits context memory by default
    bool link_set = false;          // TIERLM_LINK_GBS
    double link_gbs = 0;            // ... its value
    int ram_budget_mb = 0, ram_keep_mb = 0, ssd = -1;
    int ssd_layers_forced = -1;     // TIERLM_SSD_LAYERS
    bool ssd_off = false;           // TIERLM_SSD=0
    int cold_forced = -1;           // TIERLM_COLD_MAPPED
    bool cold_all = false;          // RAM too small for the split layers' RAM parts: every one of them read from the file (the busiest kept in RAM, ssd_keep.h)
    bool cold_when_short = false;   // ... already when they don't fit the RAM that is free now, not only when the PC's RAM could never hold them
    bool pool_whole = false;        // ... and the layers with no expert in VRAM too: a model whose experts don't fit RAM keeps the ones used last of every layer (the RAM pool)
    bool test_ram_free_set = false; // TIERLM_TEST_RAM_FREE_MB
    int64_t test_ram_free_mb = 0;
    // ---- model ----
    int n_layer = 0, n_expert = 0, n_expert_used = 0, nl_all = 0, d4_hash = 0;
    bool moe = false, mamba = false, dsv4 = false;
    std::vector<int> n_expert_l;     // Nemotron 3.5 Bolt: each block's own number of experts (0 or empty: n_expert, the largest)
    int experts_at(int l) const { return l >= 0 && l < (int)n_expert_l.size() && n_expert_l[l] > 0 ? n_expert_l[l] : n_expert; }
    bool kv_row = false;            // latent attention on the engine: whole layers' context memory may go to RAM when the card can't hold it beside everything but the experts
    bool kv_plain = false;          // one card, plain attention layers: context memory may live in RAM
    std::vector<uint64_t> layer_mem;   // per layer (nl_all): its context memory
    std::vector<uint64_t> kv_bytes;    // per layer: the keys and values in it, if they were in RAM
    std::vector<float> usage;       // expert usage counts, n_layer x n_expert, or empty
    int loop_lo = 0, loop_hi = 0, loop_passes = 1;   // a looped model: layers [loop_lo, loop_hi) run loop_passes times a word (1: no loop, or TIERLM_LOOP_FIRST=0)
    int visits(int l) const { return l >= loop_lo && l < loop_hi ? loop_passes : 1; }
    std::vector<Tensor> tensors;
};

// What the hot-expert split makes, after the tensors in Plan::items.
enum ItemKind : int { kTensor = 0, kHot, kCold, kBiasCopy, kMapHot, kMapCold, kMask, kMapHotG, kHotBiasG, kHotMaskG };
struct Item {
    int kind = kTensor;
    int of = -1;                    // the tensor it is made from (kHot, kCold, kBiasCopy), else -1
    int layer = -1;
    int experts = 0;                // kHot, kCold: matrices in it
    std::string name;
    uint64_t cpu_bytes = 0;
};
struct HotPart { int orig = -1, hot = -1, cold = -1; };
struct HotLayer {
    int layer = -1;
    std::vector<int> ids;
    std::vector<HotPart> parts;
    std::vector<std::pair<int, int>> bias;   // (file tensor, its VRAM copy)
    int map_hot = -1, map_cold = -1, mask = -1, map_hot_g = -1, hot_bias_g = -1, hot_mask_g = -1;
    bool cold_mapped = false;
};

struct Plan {
    std::vector<Item> items;        // [0, tensors) the tensors; then what the split makes, in the order it is made
    std::vector<std::vector<int>> on_dev;   // per card, in allocation order (hot parts may go to the lent region)
    std::vector<int> on_cpu;        // RAM, in allocation order (after the drive's share is taken out)
    std::vector<int> on_ssd;        // to the drive, in order
    std::vector<int> cold_inplace;  // split layers' RAM parts read from the model's file instead
    std::vector<HotLayer> hot;      // split layers, in the order made
    std::vector<int> cold_order;    // layers whose RAM part is read from the file, in that order
    std::vector<std::vector<int>> hot_ids;   // per layer: the experts in VRAM
    std::vector<bool> kv_gpu;       // per layer (nl_all): context memory on a card
    std::vector<int> ldev;          // per layer: the card holding it, or -1
    std::vector<bool> kv_ram;       // per layer: keys and values in RAM
    bool by_layer = false, use_hot = false, live = false, kv_ram_all = false, kv_split = false;
    bool kv_stream = false;
    uint64_t kv_streamed = 0;
    int kv_gpu_layers = 0;
    bool kv_on_gpu = false;
    bool why_set = false;
    int kv_layers_out = 0;         // whole layers' keys and values in page-locked RAM, read there by the card
    bool ctx_short = false;        // the context memory doesn't fit on the card beside what must be there (some of it is in RAM for that, not for speed)
    std::string kv_split_why;
    int vram_reserve_mb = -1;       // -1: no card
    bool ssd_planned = false;       // the drive was considered (ssd_layers is set)
    int ssd_layers = 0, cold_mapped_layers = 0;
    bool pool_whole = false;        // the layers in on_ssd are read through the RAM pool (Input::pool_whole)
    bool ssd_ngram = false;
    bool ram_set = false;           // ram_need and ram_free are set
    uint64_t ram_need = 0, ram_free = 0;
};

struct Io {
    std::function<double()> measure_link;            // the link's speed to the first card (GB/s), measured when asked
    std::function<void(const std::string&)> say;     // a line for the log (stderr), in order
};

// Experts that follow the conversation (live) are wanted and possible: needed before planning (VRAM lending setup).
bool live_experts(const Input& in);

Plan plan_placement(const Input& in, const Io& io);

// Recorded inputs and plans as text, one field a line (no addresses, no times).
std::string write_input(const Input& in);
bool read_input(const std::string& text, Input& in, std::string& why);
std::string write_plan(const Plan& p);

} // namespace tierlm::place
