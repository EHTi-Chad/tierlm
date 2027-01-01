// Short host work by several threads: f(i) for i in [0, n), this thread too. f must not throw (reserve memory before).
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <system_error>
#include <thread>
#include <vector>

namespace tierlm {

// TIERLM_Q4X_HOST_FAST=1: a prompt's host work beside the card (sparse attention's keys and blocks, the experts' picks) by several threads, with fewer copies. Off until it is timed
inline bool host_fast() {
    static const bool v = [] { const char* e = std::getenv("TIERLM_Q4X_HOST_FAST"); return e && e[0] == '1'; }();
    return v;
}

template <class F>
void par_for(int n, F&& f) {
    const int nth = std::min(n, std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 8));
    std::atomic<int> next{0};
    auto run = [&] { for (int i; (i = next.fetch_add(1)) < n; ) f(i); };
    std::vector<std::thread> more;
    more.reserve((size_t)std::max(0, nth - 1));
    try { for (int t = 1; t < nth; ++t) more.emplace_back(run); } catch (const std::system_error&) {}   // (no more threads: the ones there do it)
    run();
    for (auto& t : more) t.join();
}

}
