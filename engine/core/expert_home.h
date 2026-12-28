// tierlm engine core (compartment 7): where each expert of each MoE layer lives (a VRAM slot or RAM only), as the
// contracts' ExpertBank describes it (core.h), with live moves between replies.
//
// Per MoE layer the card holds `slots_own` expert slots (ExpertPart::vram, slot s at vram.data + s * vram.nb2); RAM holds
// a host copy of every expert (ExpertPart::ram). slot_of (device [n_expert]: slot or -1) tells the kernels which is
// which; a recorded graph reads it from device memory, so moves change data, never a graph. A layer whose experts don't
// all fit gets a mailbox (mapped pinned memory, sized for per-pick answers: engine/kernels/mailbox.cuh mbx_size) and a
// job on the CPU worker (engine/cpu/worker.h, per_pick).
//
// Also here, because they change with the slots:
//   - per-slot output scales (NVFP4 files): experts.cuh indexes its scale arrays by what `sel` holds, which for a split
//     layer is the slot (k_mbx_post's sel_v), so the scales must be in slot order too. The banks this table gives out
//     carry them in ExpertPart::scale (slot order; core.h says "by expert id": the same thing on an all-VRAM layer,
//     where expert e must sit in slot e) and leave scale_host null (the worker gets the by-id host copy from attach);
//     slot_scale(il, part) is the same pointer;
//   - the mailbox kernels' device state (k_mbx_post / k_mbx_combine `st`, one per layer) and their per-window scratch
//     (sel_v, where; shared by all layers: the step runs layer after layer on one stream).
//
// Live moves: plan(il, wanted VRAM experts) -> the fewest slot rewrites; apply(moves) copies each incoming expert's bytes
// from its RAM copy into the slot, then writes slot_of and the slot scales, on one stream, then waits. Call it only
// between replies (no step in flight, the worker idle), which is when the core changes expert homes. A slot's bytes and
// slot_of change together from the next step on. Moves need the RAM copy in the VRAM slot's type and layout (no CPU
// repack for that part); otherwise plan() refuses (NotSupported) and the layer keeps its homes.
//
// Hot experts: count_picks() adds a step's router picks (StepIo::picks, copied to the host) to per-expert counts that
// decay by half every `half_life` steps; hottest(il, k) lists the k most used experts, the natural `want` for plan().
//
// No vendor names: device memory and copies go through tlm::Backend (backend.h).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tlm/backend.h"
#include "tlm/core.h"
#include "tlm/status.h"

namespace tlm {
namespace cpu { class Worker; struct ExpertLayerCpu; }

constexpr int kMbxStateInts = 4;          // engine/kernels/mailbox.cuh MBX_ST_INTS

// One MoE layer as placement made it.
struct ExpertHomeLayer {
    int layer = -1;
    int n_expert = 0, n_used = 0;
    int x_dim = 0, ff = 0, out_dim = 0;
    ExpertPart gate_up, gate, up, down;     // vram: the slot array (ne2 = slots_cap); ram: every expert (null: none)
    int slots_own = 0, slots_cap = 0;
    std::vector<int> vram_experts;          // which expert each slot 0.. holds at load (size <= slots_own; the rest of
                                            // the experts are RAM only)
    CpuExpertRecipe recipe;                 // how the worker computes a RAM expert (set_cpu_recipe may change it)
};

class ExpertHome : public ExpertTable {
public:
    enum Part { P_GATE_UP = 0, P_GATE = 1, P_UP = 2, P_DOWN = 3, P_COUNT = 4 };
    struct Move { int layer = -1, slot = -1, expert_in = -1, expert_out = -1; };   // expert_out -1: the slot was empty

    ExpertHome() = default;
    ~ExpertHome() override;
    ExpertHome(const ExpertHome&) = delete;
    ExpertHome& operator=(const ExpertHome&) = delete;

    // Load time. n_layers: the model's layer count (layer(il) is null for layers not listed). Allocates slot_of, the
    // slot scales, each split layer's mailbox and state, the shared scratch; writes slot_of and the scales; waits.
    Status init(Backend& gpu, StreamH s, int n_layers, const std::vector<ExpertHomeLayer>& layers,
                int max_tok_mailbox = kWidestWindow);
    void clear();

    // ExpertTable (what the family reads at bind time)
    int n_layers() const override { return (int) index_.size(); }
    const ExpertBank* layer(int il) const override;
    void set_cpu_recipe(int il, const CpuExpertRecipe& r) override;

    // The worker: one per-pick expert job per split layer (bind time, worker idle). Call again after set_cpu_recipe.
    Status attach(cpu::Worker& w);
    cpu::ExpertLayerCpu cpu_layer(int il) const;      // what attach gives the worker for layer il

    // Host mirror of the homes
    int slot(int il, int e) const;                     // -1: RAM only
    int expert_in_slot(int il, int s) const;           // -1: empty
    bool split(int il) const;                          // has a mailbox (some expert RAM only)

    // Device state for the mailbox kernels (engine/kernels/mailbox.cuh)
    int* mbx_state(int il) const;                      // [MBX_ST_INTS], zero at init
    int* sel_v() const { return sel_v_; }              // [max_tok_mailbox][max n_used]
    int* where() const { return where_; }              // same size
    const float* slot_scale(int il, int part) const;   // device [slots_cap] or null (that part has no scales)
    long long posted(int il) const;                    // host read of the mailbox counters (tests, logs)
    long long done(int il) const;

    // Cancellation: sets every mailbox's `failed`, so a waiting combine kernel stops at once (the step then reports
    // failure). The worker's next begin() clears it.
    void cancel();

    // Live moves (between replies)
    Status plan(int il, const std::vector<int>& want_vram, std::vector<Move>& out) const;
    Status apply(const std::vector<Move>& moves);

    // Hot experts
    void count_picks(const int16_t* picks, int n_tok, int n_moe_layers, int n_used);   // [n_tok][n_moe_layers][n_used]
    std::vector<int> hottest(int il, int k) const;
    int half_life = 64;                                 // steps

    // Check P's expert lines for layer il: runs of consecutive experts with the same home, "FIRST-LAST vram|ram".
    std::vector<std::string> runs(int il) const;

private:
    struct L {
        ExpertHomeLayer d;
        ExpertBank bank;
        std::vector<int32_t> slot_of_h;                // [n_expert]
        std::vector<int32_t> in_slot_h;                // [slots_cap]
        std::vector<float> scale_h[P_COUNT];           // by expert id (host), empty if none
        float* slot_scale_d[P_COUNT] = {};
        std::vector<float> slot_scale_tmp[P_COUNT];   // host side of the last upload
        int* st = nullptr;
        void* mb_host = nullptr;
        std::vector<double> hits;
        int moe_index = -1;                            // order among the MoE layers (StepIo::picks)
    };
    Status upload(L& l);
    L* get(int il) const { return il >= 0 && il < (int) index_.size() && index_[il] >= 0 ? layers_[index_[il]].get() : nullptr; }

    Backend* gpu_ = nullptr;
    StreamH s_;
    std::vector<int> index_;
    std::vector<std::unique_ptr<L>> layers_;
    int* sel_v_ = nullptr;
    int* where_ = nullptr;
    int max_tok_ = 0;
    int64_t steps_ = 0;
};

} // namespace tlm
