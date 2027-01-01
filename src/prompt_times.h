// Where a prompt's time goes (TIERLM_Q4X_PROMPT_TIMES=1): the milliseconds each part took, one line a prompt from the server.
// Only the host's clock, nothing is waited for that isn't without it. A thread's own numbers: with several connections the
// steps run on another thread, and their time then counts as "everything else".
#pragma once
#include <chrono>
#include <cstdlib>

namespace tierlm {
namespace prompt_times {

enum Part { DRAFTER, CHECKPOINTS, NGRAM, READER, SHORT_STEPS, PREPARE, KEYS, BLOCKS, PICKS, ROOM, PARTS };
struct Sums { double ms[PARTS] = {}; int n[PARTS] = {}; };
inline thread_local Sums sums;
inline bool on() {
    static const bool v = [] { const char* e = std::getenv("TIERLM_Q4X_PROMPT_TIMES"); return e && e[0] == '1'; }();
    return v;
}
// From here to stop() or the end of the block. Parts don't lie inside one another.
struct Scope {
    using clk = std::chrono::steady_clock;
    Part part;
    bool live = on();
    clk::time_point t0;
    explicit Scope(Part p) : part(p) { if (live) t0 = clk::now(); }
    void stop() {
        if (!live) return;
        live = false;
        sums.ms[part] += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        ++sums.n[part];
    }
    ~Scope() { stop(); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

}
}
