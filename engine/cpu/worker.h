// tierlm engine, CPU side (compartment 7): the worker that answers the card's hand-offs, for all three kinds of CPU
// work (engine/include/tlm/cpu.h):
//   - experts in RAM: an expert Mailbox (mailbox.h) per split MoE layer;
//   - attention over context memory in RAM: a RelayBox of kind RELAY_ATTN per such layer (and pass);
//   - whole layers in RAM: a RelayBox of kind RELAY_LAYERS per run of RAM layers, run by the family's CpuLayers.
//
// Protocol (the contracts'): the card writes a box's arrays and step fields, fences, bumps `posted`; the worker sees
// posted != done, does the box's job, writes `out`, fences (release), sets done to the `posted` it read before the job.
// The card's wait spins until done == posted, or past its bound sets `failed` (it never reads wrong numbers in silence).
// The worker never sets done for a job it did not finish: a bad header (n_tok out of range, a position past the mapped
// rows), a family error or a cancel leaves done behind, so the card's wait fails instead of reading stale numbers.
//
// Threads: one lead thread watches the boxes; the jobs run on a Pool shared by all three kinds (the lead is the Pool's
// thread 0). Tasks are taken from a shared counter, so a slow or busy core takes fewer: no thread is pinned, and the
// optional ThreadInit (src/platform) may pin or prioritise as it likes without this code assuming fast cores.
//
// Use, per load: make the Worker, add the jobs (bind time, worker idle). Per step: begin() before the card's work is
// queued, end() after the stream is synchronised (end(true) when the step failed or was abandoned: the worker stops
// waiting for posts that may never come and drops any job in progress without publishing it).
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "cpu.h"

namespace tlm {
struct Mailbox;
struct RelayBox;
class CpuLayers;
namespace cpu {

// Host rows of one RAM cache for one conversation (from ContextPool::view(...).host, CacheSpec).
struct KvRows {
    uint8_t* rows = nullptr;        // row 0 (position 0, or slot 0 of a ring)
    size_t row_bytes = 0;           // a row: every kv head of one position
    int64_t rows_mapped = 0;        // rows backed now (positions >= this are refused)
};

// One RELAY_ATTN box's job (from CpuAttnRecipe and the two caches' CacheSpec / views).
struct AttnJob {
    AttnParams p;                   // heads, sizes, scale, softcap, window, sinks (causal: always)
    int type = 1;                   // cache type: T_F16, T_Q8_0, T_Q5_0, T_Q4_0, T_F32 (kv_type_ok)
    int ring = 0;                   // > 0: CacheSpec::Ring of this many rows (position p in row p % ring)
    std::vector<KvRows> k, v;       // per conversation (RelayBox::seq indexes them)
};

struct WorkerStats {
    double busy_ms = 0, wait_ms = 0;    // computing; spinning for posts while armed
    int64_t jobs = 0;                   // answered
    int64_t errors = 0;                 // refused (bad header, family error): done left behind
    int64_t cancelled = 0;              // dropped by end(true)
};

// (developers) where the RAM experts' time goes: ours by part (cpu.h ExpertScratch::ms), and the card's own (k_mbx_combine's `tm`)
struct ExpertTimes {
    double ms[4] = {}, card_wait_ms = 0, card_read_ms = 0;
    int64_t windows = 0, picks = 0, experts = 0;
};

class Worker {
public:
    struct Options {
        int threads = 1;                // shared by every job (CpuWork::threads())
        ThreadInit init = nullptr;      // run first on each thread (pool threads and the lead)
        void* init_user = nullptr;
        int spin = 4000;                // pause loops before a waiting thread starts yielding its core
    };
    explicit Worker(const Options& o);
    ~Worker();                          // clean shutdown: an armed step is cancelled, every thread joined
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    // ---- bind time (between steps). Each returns the job's index, or -1 when the description is inconsistent.
    // Experts: ram_index maps a model expert id (< n_expert) to an index into L's tensors, or -1 (not in RAM); null:
    // identity. mb's fixed fields (n_used, x_dim, out_dim, max_tok) must match L.
    // per_pick: answer each pick unweighted in out[n_tok][n_used][out_dim] (cpu.h expert_picks), for the card's
    // fixed-order combine (engine/kernels/mailbox.cuh; the mailbox must be sized with its mbx_size).
    int add_experts(Mailbox* mb, const ExpertLayerCpu& L, const int32_t* ram_index, int n_expert, bool per_pick = false);
    // RAM attention: in row = q | k | v (cpu.h's CpuAttnRecipe), out row = n_head * hd_v.
    int add_attn(RelayBox* box, const AttnJob& job);
    // RAM layers [box->layer_lo, box->layer_hi) of the family's CpuLayers (width() numbers a row, in and out).
    int add_layers(RelayBox* box, CpuLayers* layers);
    void clear();
    void set_threads(int n);            // from the next step on (between steps only): the panel's thread count, or one being measured
    int threads() const { return pool_->threads(); }
    Pool& pool() { return *pool_; }

    // ---- per step
    void begin();                       // arm; clears every box's `failed`
    bool end(bool abort = false);       // disarm and wait until the lead is idle; false: some job was refused,
                                        // cancelled or a box has `failed` set (the step's numbers can't be trusted)
    WorkerStats take_stats();
    void time_experts(bool on) { timed_ = on; }                       // (between steps, as these two)
    ExpertTimes take_times() { const ExpertTimes t = parts_; parts_ = ExpertTimes(); return t; }

    struct Job;
private:
    void lead();
    bool serve(Job& j, uint32_t posted);
    Options o_;
    std::unique_ptr<Pool> pool_;
    std::vector<std::unique_ptr<Job>> jobs_;
    std::thread th_;
    alignas(64) std::atomic<uint32_t> cmd_{0};      // odd: armed (begin), even: disarmed (end)
    alignas(64) std::atomic<uint32_t> ack_{0};      // the even cmd_ the lead has gone idle for
    std::atomic<bool> stop_{false}, abort_{false};
    std::atomic<int64_t> busy_us_{0}, wait_us_{0}, jobs_n_{0}, err_n_{0}, cancel_n_{0};
    int64_t step_err_ = 0;
    bool timed_ = false;
    ExpertTimes parts_;
};

} // namespace cpu
} // namespace tlm
