#pragma once
// The SSD tier's keep set (0.9.12): which experts read from the drive stay in RAM is tierlm's choice, not only the
// operating system's. Without it, Windows (or Linux) keeps recently read parts of the mapped file in spare RAM and
// drops them as it likes: one long prompt full of rare experts, or another program reading a big file, pushes the
// steady busy set out, and every word then waits on the drive again.
//
// tierlm counts how often each expert on the drive is picked (seeded from what it learned about the model in earlier
// use, then updated as the model runs, older picks counting for less), and locks the busiest ones into RAM up to a
// budget sized at load (RAM free beyond a margin for Windows and other programs). Locked pages can't be pushed out;
// when the busy set changes, the ones that fell out of it are unlocked (the OS may then keep or drop them as before).
// Locking happens on a helper thread, so a word never waits for it. The budget shrinks if RAM gets short.
// TIERLM_SSD_KEEP=0: off (the OS alone decides, as before 0.9.12). TIERLM_SSD_KEEP_MB=N: a fixed budget (tests).
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace tierlm {

class SsdKeep {
public:
    struct Part { const char* base = nullptr; size_t stride = 0; };   // an expert tensor: expert e at base + e*stride
    struct Stats { long long picks = 0, hits = 0; size_t kept_bytes = 0, budget = 0; int kept = 0, experts = 0; };

    SsdKeep() = default;
    ~SsdKeep();
    SsdKeep(const SsdKeep&) = delete;
    SsdKeep& operator=(const SsdKeep&) = delete;

    static bool enabled();
    // A layer whose experts are on the drive (before start).
    void add_layer(int layer, int n_expert, const std::vector<Part>& parts);
    // Starts the helper thread with this many bytes to keep. usage: n_layer x n_expert pick counts from earlier use
    // (may be empty), the first scores.
    void start(size_t budget, const std::vector<float>& usage, int n_layer);
    // The router's picks for a layer (from the SSD tier's read-ahead): counted; true for an expert already kept.
    void picked(int layer, const int32_t* ids, int n, std::vector<char>* kept_out);
    bool is_kept(int layer, int e) const;
    Stats stats() const;
    bool active() const { return started_; }

private:
    struct Layer { int index = -1, n_expert = 0; size_t bytes = 0; std::vector<Part> parts; std::vector<float> score;
                   std::vector<std::atomic<char>> kept; };
    void run();
    void rebalance();
    bool lock_expert(const Layer& L, int e);
    void unlock_expert(const Layer& L, int e);
    std::vector<Layer> layers_;
    std::vector<int> of_layer_;          // model layer -> index in layers_ (-1: not on the drive)
    mutable std::mutex mu_;              // scores
    std::condition_variable cv_;
    std::thread th_;
    bool started_ = false, stop_ = false;
    size_t budget_ = 0, kept_bytes_ = 0, reserved_ = 0;
    int kept_n_ = 0, experts_ = 0;
    std::atomic<long long> picks_{0}, hits_{0}, since_{0};
};

}  // namespace tierlm
