// Where the host's time between two card launches goes (TIERLM_Q4X_GAPS=1, developers): gap_tick("name") at the end of each stretch of
// work; every 64 rounds (a round starts at gap_round()) the stretches' averages are printed, in the order first met.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace tierlm {
struct GapClock {
    using clk = std::chrono::steady_clock;
    struct Part { const char* name; double ms; };
    const bool on = std::getenv("TIERLM_Q4X_GAPS") && std::getenv("TIERLM_Q4X_GAPS")[0] == '1';
    std::vector<Part> parts;
    clk::time_point last;
    int rounds = 0;
    void tick(const char* name) {
        const auto now = clk::now();
        const double ms = std::chrono::duration<double, std::milli>(now - last).count();
        last = now;
        for (Part& p : parts) if (!std::strcmp(p.name, name)) { p.ms += ms; return; }
        parts.push_back({name, ms});
    }
    void round() {
        tick("between checks");
        if (++rounds < 64) return;
        std::fprintf(stderr, "[host gaps] ms a check:");
        for (Part& p : parts) { std::fprintf(stderr, " %s %.3f;", p.name, p.ms / 64); p.ms = 0; }
        std::fprintf(stderr, "\n");
        rounds = 0;
    }
};
inline GapClock& gap_clock() { static GapClock g; return g; }
inline void gap_tick(const char* name) { if (gap_clock().on) gap_clock().tick(name); }
inline void gap_round() { if (gap_clock().on) gap_clock().round(); }
}  // namespace tierlm
