// round.cu: finder A's questions, on whatever Radeon is there. Kernels that spin on the card's own 100 MHz clock and write when they began and ended.
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <algorithm>
#include <vector>
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("FAILED %s: %s\n", #x, hipGetErrorString(e_)); std::fflush(stdout); std::exit(1); } } while (0)
__global__ void k_spin(unsigned long long * ts, int i, long long ticks, volatile unsigned * word, unsigned seq) {
    if (threadIdx.x) return;
    const unsigned long long a = __builtin_readsteadycounter(); while ((long long)(__builtin_readsteadycounter() - a) < ticks) {}
    if (ts) { ts[2 * i] = a; ts[2 * i + 1] = __builtin_readsteadycounter(); }
    if (word) { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, ""); *word = seq; }
}
static hipStream_t st, side; static unsigned long long * dts; static std::vector<unsigned long long> h(4096);
static void spin(int i, double us, int flags = 0, volatile unsigned * w = nullptr, unsigned seq = 0) {
    long long t = (long long)(us * 100); volatile unsigned * ww = w; unsigned sq = seq; unsigned long long * d = dts; void * args[] = {&d, &i, &t, &ww, &sq};
    CK(hipExtLaunchKernel((const void *)k_spin, dim3(1), dim3(32), args, 0, st, nullptr, nullptr, flags));
}
static void get(int n) { CK(hipStreamSynchronize(st)); CK(hipMemcpy(h.data(), dts, n * 16, hipMemcpyDeviceToHost)); }
static double med(std::vector<double> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
template <class F> static hipGraphExec_t rec(F f) { hipGraph_t g; hipGraphExec_t x; CK(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed)); f(); CK(hipStreamEndCapture(st, &g)); CK(hipGraphInstantiate(&x, g, nullptr, nullptr, 0)); return x; }
int main() {
    CK(hipSetDevice(0)); CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking)); CK(hipStreamCreateWithFlags(&side, hipStreamNonBlocking)); CK(hipMalloc(&dts, 65536)); CK(hipMemset(dts, 0, 65536));
    unsigned * w; CK(hipHostMalloc((void **)&w, 4096, hipHostMallocMapped | hipHostMallocCoherent)); *w = 0;
    spin(0, 1000); get(1); std::printf("clock: a 1000 us spin took %llu ticks (100 MHz would be 100000)\n", h[1] - h[0]);
    // A4: where is a list of 400 kernels of 20 us cut, and how long is the rest there?
    { auto g = rec([] { for (int i = 0; i < 400; ++i) spin(i, 20); }); std::vector<std::vector<double>> gap(400);
      for (int r = 0; r < 12; ++r) { CK(hipGraphLaunch(g, st)); get(400); if (r >= 2) for (int i = 1; i < 400; ++i) gap[i].push_back((double)(h[2 * i] - h[2 * i - 1]) / 100); }
      std::vector<double> all; for (int i = 1; i < 400; ++i) all.push_back(med(gap[i])); const double m = med(all); std::printf("A4 a recorded list of 400: the usual gap between two kernels %.2f us; gaps over 3 times that:", m);
      for (int i = 1; i < 400; ++i) if (med(gap[i]) > 3 * m) std::printf(" before #%d %.1f us;", i, med(gap[i])); std::printf("\n"); }
    // A5: does "any order" let two kernels overlap, launched plainly and from a recorded list?
    for (int recd = 0; recd < 2; ++recd) for (int fl = 0; fl < 2; ++fl) {
        auto body = [&] { spin(0, 1000); spin(1, 1000, fl ? hipExtAnyOrderLaunch : 0); spin(2, 1000); }; hipGraphExec_t g = recd ? rec(body) : nullptr; std::vector<double> o, c;
        for (int r = 0; r < 10; ++r) { if (recd) CK(hipGraphLaunch(g, st)); else body(); get(3); o.push_back(((double)h[2] - (double)h[1]) / 100); c.push_back(((double)h[4] - (double)std::max(h[1], h[3])) / 100); }
        std::printf("A5 %s, second kernel %s: it began %.1f us after the first ended (below 0: side by side); the third, unmarked, %.1f us after both\n", recd ? "recorded" : "plain   ", fl ? "ANY ORDER" : "as usual ", med(o), med(c)); }
    // A3: how long after the card's last word does the host's wait return? short and long kernels
    for (double us : {20.0, 150.0, 1000.0, 10000.0}) { std::vector<double> d; std::atomic<unsigned> want{0}; std::atomic<double> seen{0}; std::atomic<bool> stop{false};
        std::thread t([&] { unsigned last = *(volatile unsigned *)w; while (!stop) { unsigned v = *(volatile unsigned *)w; if (v != last) { last = v; seen = now(); } } });
        for (int r = 0; r < 60; ++r) { static unsigned seq = 100; ++seq; spin(0, us, 0, w, seq); CK(hipStreamSynchronize(st)); const double e = now(); while (*(volatile unsigned *)w != seq) {} std::this_thread::sleep_for(std::chrono::microseconds(50)); d.push_back(e - seen.load()); }
        stop = true; t.join(); std::sort(d.begin(), d.end()); std::printf("A3 a %.0f us kernel: the wait returns %.0f us after the card's word (middle), %.0f at the 90th of 100\n", us, d[30], d[54]); }
    // A2: a second list behind a first; with and without a side stream that waits for the first's event
    { auto g1 = rec([] { for (int i = 0; i < 50; ++i) spin(i, 100); }); auto g2 = rec([] { for (int i = 50; i < 70; ++i) spin(i, 100); }); hipEvent_t ev, kick; CK(hipEventCreateWithFlags(&ev, hipEventDisableTiming)); CK(hipEventCreateWithFlags(&kick, hipEventDisableTiming));
      for (int s = 0; s < 2; ++s) { std::vector<double> d; for (int r = 0; r < 20; ++r) { CK(hipGraphLaunch(g1, st)); CK(hipEventRecord(ev, st)); if (s) { CK(hipStreamWaitEvent(side, ev, 0)); CK(hipMemsetAsync(dts + 4000, 0, 64, side)); } CK(hipGraphLaunch(g2, st)); CK(hipEventRecord(kick, st)); get(70); CK(hipStreamSynchronize(side)); d.push_back((double)(h[100] - h[99]) / 100); }
        std::printf("A2 a second list queued behind a 5 ms one, %s: it begins %.1f us after the first ends\n", s ? "a side stream waiting for the first's event" : "nothing between", med(d)); } }
}
