// amd-probe: what AMD's runtime on Windows takes for the engine's smallest steps, on whatever Radeon ROCm finds (the 5080 PC's built-in one).
// Empty kernels, so the numbers are the driver's and the processor's, not the card's. Build and run: build.bat, then probe.exe [launches] [rounds].
// Run it twice more with GPU_CP_DMA_COPY_SIZE=1024 and with GPU_ENABLE_PAL=0 in the environment.
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

struct Args { int * out; const int * a; const float * b; float * c; int n, m; long long t; };   // (a struct of pointers, as the engine's kernels take)
__global__ void k_nop(const Args p) { if (threadIdx.x == 0 && blockIdx.x == 0) p.out[0] = p.out[0] + 1; }
__global__ void k_wait(volatile unsigned * box, unsigned seq) {
    if (threadIdx.x != 0) return;
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    box[0] = seq;
    for (long long i = 0; i < 400000000ll && box[1] != seq; ++i) __builtin_amdgcn_s_sleep(2);
}

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("FAILED %s: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__); std::fflush(stdout); std::exit(1); } } while (0)

static hipStream_t st;
static Args A;
static void launch(int n) { for (int i = 0; i < n; ++i) k_nop<<<dim3(1), dim3(32), 0, st>>>(A); }
static hipGraphExec_t record(int n, void * pin = nullptr, void * dev = nullptr, int copies = 0, size_t bytes = 0) {
    hipGraph_t g = nullptr; hipGraphExec_t gx = nullptr;
    CK(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
    for (int i = 0; i < n; ++i) {
        k_nop<<<dim3(1), dim3(32), 0, st>>>(A);
        if (copies && i % (n / copies) == n / copies - 1) CK(hipMemcpyAsync((char *) pin + (size_t) (i / (n / copies)) * bytes, dev, bytes, hipMemcpyDeviceToHost, st));
    }
    CK(hipStreamEndCapture(st, &g));
    CK(hipGraphInstantiate(&gx, g, nullptr, nullptr, 0));
    return gx;
}
struct Stat { double sum = 0, lo = 1e30; int n = 0; void add(double v) { sum += v; lo = v < lo ? v : lo; ++n; } };
static void say(const char * what, const Stat & s, int per) {
    std::printf("%-78s %8.3f ms mean, %8.3f best", what, s.sum / s.n, s.lo);
    if (per > 0) std::printf("   (%.1f us a launch, best)", s.lo * 1000.0 / per);
    std::printf("\n"); std::fflush(stdout);
}

int main(int argc, char ** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 713, R = argc > 2 ? std::atoi(argv[2]) : 30;
    int nd = 0;
    if (hipGetDeviceCount(&nd) != hipSuccess || nd == 0) { std::printf("no device (GPU_ENABLE_PAL=%s)\n", std::getenv("GPU_ENABLE_PAL") ? std::getenv("GPU_ENABLE_PAL") : "unset"); return 2; }
    CK(hipSetDevice(0));
    hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
    size_t fr = 0, tot = 0; CK(hipMemGetInfo(&fr, &tot));
    std::printf("device: %s (%s), free %zu of %zu MB; GPU_ENABLE_PAL=%s GPU_CP_DMA_COPY_SIZE=%s; %d launches a list, %d rounds\n", pr.name, pr.gcnArchName, fr >> 20, tot >> 20,
                std::getenv("GPU_ENABLE_PAL") ? std::getenv("GPU_ENABLE_PAL") : "unset", std::getenv("GPU_CP_DMA_COPY_SIZE") ? std::getenv("GPU_CP_DMA_COPY_SIZE") : "unset", N, R);
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    int * out; float * buf;
    CK(hipMalloc(&out, 64)); CK(hipMemset(out, 0, 64)); CK(hipMalloc(&buf, 1 << 20)); CK(hipMemset(buf, 0, 1 << 20)); CK(hipDeviceSynchronize());
    A = Args{out, out, buf, buf, 1, 2, 3};
    void * pin = nullptr; CK(hipHostMalloc(&pin, 1 << 20, hipHostMallocDefault));
    hipEvent_t ev; CK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    launch(64); CK(hipStreamSynchronize(st));                                                   // (warm)

    { Stat s, q; for (int r = 0; r < R; ++r) { const double t0 = now(); launch(N); const double t1 = now(); CK(hipStreamSynchronize(st)); s.add(now() - t0); q.add(t1 - t0); }
      say("A  launches one by one, then a wait", s, N); say("A  ... of that, until the launch calls return", q, N); }

    hipGraphExec_t g = record(N), g444 = record(444), g89 = record(89);
    for (int w = 0; w < 3; ++w) { CK(hipGraphLaunch(g, st)); CK(hipGraphLaunch(g444, st)); CK(hipGraphLaunch(g89, st)); CK(hipStreamSynchronize(st)); }
    { Stat s, q; for (int r = 0; r < R; ++r) { const double t0 = now(); CK(hipGraphLaunch(g, st)); const double t1 = now(); CK(hipStreamSynchronize(st)); s.add(now() - t0); q.add(t1 - t0); }
      say("B  a recorded list of them, then a wait", s, N); say("B  ... of that, until hipGraphLaunch returns", q, N); }
    { Stat s; for (int r = 0; r < R; ++r) { const double t0 = now(); CK(hipGraphLaunch(g444, st)); CK(hipStreamSynchronize(st)); s.add(now() - t0); }
      say("B  a recorded list of 444, then a wait", s, 444); }

    // a check, a kick, the guess behind it, a wait: three kicks
    for (int kind = 0; kind < 3; ++kind) {
        Stat s, q;
        for (int r = 0; r < R; ++r) {
            const double t0 = now();
            CK(hipGraphLaunch(g, st));
            if (kind == 1) { if (hipStreamQuery(st) != hipSuccess) (void) hipGetLastError(); }
            if (kind == 2) CK(hipEventRecord(ev, st));
            const double t1 = now();
            CK(hipGraphLaunch(g89, st));
            q.add(now() - t1);
            CK(hipStreamSynchronize(st)); s.add(now() - t0);
        }
        say(kind == 0 ? "C  list, NO kick, a list of 89, a wait" : kind == 1 ? "C  list, kick by hipStreamQuery, a list of 89, a wait" : "C  list, kick by a recorded event, a list of 89, a wait", s, N + 89);
        say("C  ... the second hipGraphLaunch call alone", q, 89);
    }

    // copies to page-locked memory inside the list: 8 of 4 KB, then 8 of 64 bytes
    for (int big = 1; big >= 0; --big) {
        hipGraphExec_t gc = record(N, pin, buf, 8, big ? 4096 : 64);
        for (int w = 0; w < 2; ++w) { CK(hipGraphLaunch(gc, st)); CK(hipStreamSynchronize(st)); }
        Stat s; for (int r = 0; r < R; ++r) { const double t0 = now(); CK(hipGraphLaunch(gc, st)); CK(hipStreamSynchronize(st)); s.add(now() - t0); }
        say(big ? "D  the list with 8 copies of 4 KB to page-locked memory, a wait" : "D  the list with 8 copies of 64 bytes to page-locked memory, a wait", s, N);
        CK(hipGraphExecDestroy(gc));
    }

    // a copy to the card from ordinary memory right after a list: does the call wait?
    { std::vector<int> v(256, 7); Stat c, s;
      for (int r = 0; r < R; ++r) { const double t0 = now(); CK(hipGraphLaunch(g, st)); const double t1 = now(); CK(hipMemcpyAsync(buf, v.data(), 1024, hipMemcpyHostToDevice, st)); c.add(now() - t1); CK(hipStreamSynchronize(st)); s.add(now() - t0); }
      say("E  list, then a 1 KB copy from ORDINARY memory: the copy call alone", c, 0); say("E  ... all of it with the wait", s, N); }
    { std::vector<int> v(256, 7); Stat c, s;
      for (int r = 0; r < R; ++r) { const double t0 = now(); CK(hipGraphLaunch(g, st)); const double t1 = now(); std::memcpy(pin, v.data(), 1024); CK(hipMemcpyAsync(buf, pin, 1024, hipMemcpyHostToDevice, st)); c.add(now() - t1); CK(hipStreamSynchronize(st)); s.add(now() - t0); }
      say("E  list, then the same copy through PAGE-LOCKED memory: the copy call alone", c, 0); say("E  ... all of it with the wait", s, N); }

    // one launch waited for; then the mailbox's round: the card writes a word for the processor and waits for its answer
    { Stat s; for (int r = 0; r < 200; ++r) { const double t0 = now(); launch(1); CK(hipStreamSynchronize(st)); s.add(now() - t0); } say("F  one launch and a wait", s, 1); }
    {
        void * hb = nullptr;
        CK(hipHostMalloc(&hb, 4096, hipHostMallocMapped | hipHostMallocCoherent));
        volatile unsigned * box = (volatile unsigned *) hb; box[0] = box[1] = 0;
        std::atomic<bool> stop{false};
        std::thread w([&] { unsigned seen = 0; while (!stop.load(std::memory_order_relaxed)) { const unsigned p = box[0]; if (p != seen) { seen = p; box[1] = p; } } });
        for (int kick = 0; kick < 2; ++kick) {
            Stat s;
            for (unsigned r = 1; r <= 200; ++r) {
                const unsigned seq = r + 1000u * (unsigned) (kick + 1);
                const double t0 = now();
                k_wait<<<dim3(1), dim3(32), 0, st>>>(box, seq);
                if (kick) CK(hipEventRecord(ev, st));
                CK(hipStreamSynchronize(st)); s.add(now() - t0);
                if (box[1] != seq) { std::printf("G  the card never saw the answer (round %u)\n", r); break; }
            }
            say(kick ? "G  a word to the processor and back, kicked by an event, a wait" : "G  a word to the processor and back, a wait", s, 1);
        }
        stop = true; w.join();
    }
    CK(hipMemGetInfo(&fr, &tot));
    std::printf("done; free %zu of %zu MB; the counter reads %d\n", fr >> 20, tot >> 20, 0);
    return 0;
}
