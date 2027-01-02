// vmm.cu: what giving card memory back (and taking it) in 2 MB pieces costs through ROCm on Windows, idle and behind queued work; and a 4-byte write from ordinary memory against page-locked.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using C = std::chrono::steady_clock;
static double ms(C::time_point a) { return std::chrono::duration<double, std::milli>(C::now() - a).count(); }
#define OK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)
__global__ void spin(float * p, int n) { float v = p[threadIdx.x]; for (int i = 0; i < n; ++i) v = v * 1.0001f + 0.5f; p[threadIdx.x] = v; }
int main() {
    OK(hipSetDevice(0)); hipStream_t s; OK(hipStreamCreate(&s));
    float * buf; OK(hipMalloc((void **)&buf, 1 << 20));
    hipMemAllocationProp p = {}; p.type = hipMemAllocationTypePinned; p.location.type = hipMemLocationTypeDevice; p.location.id = 0;
    size_t g = 0; OK(hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityMinimum)); std::printf("smallest piece %zu KB\n", g >> 10);
    for (size_t piece : {(size_t)2 << 20, (size_t)16 << 20, (size_t)128 << 20}) {
        const size_t total = (size_t)512 << 20; const int n = (int)(total / piece); void * va; OK(hipMemAddressReserve(&va, total, 0, 0, 0));
        for (int busy = 0; busy < 2; ++busy) {
            std::vector<hipMemGenericAllocationHandle_t> h(n); auto t = C::now();
            for (auto & x : h) OK(hipMemCreate(&x, piece, &p, 0)); const double tc = ms(t); t = C::now();
            for (int i = 0; i < n; ++i) { OK(hipMemMap((char *)va + i * piece, piece, 0, h[i], 0)); hipMemAccessDesc d = {}; d.location = p.location; d.flags = hipMemAccessFlagsProtReadWrite; OK(hipMemSetAccess((char *)va + i * piece, piece, &d, 1)); }
            const double tm = ms(t); OK(hipDeviceSynchronize());
            if (busy) spin<<<16, 256, 0, s>>>(buf, 200000);
            t = C::now(); for (int i = 0; i < n; ++i) OK(hipMemUnmap((char *)va + i * piece, piece)); const double tu = ms(t); t = C::now();
            for (auto & x : h) OK(hipMemRelease(x)); const double tr = ms(t); OK(hipDeviceSynchronize());
            std::printf("%4zu MB pieces, %3d of them, %s: a piece: create %.3f ms, map %.3f, unmap %.3f, release %.3f; 1 GB given back: %.1f ms\n", piece >> 20, n, busy ? "a kernel queued" : "card idle     ", tc / n, tm / n, tu / n, tr / n, 2 * (tu + tr));
        }
        OK(hipMemAddressFree(va, total));
    }
    int * pin; OK(hipHostMalloc((void **)&pin, 4096)); int ord = 7; double a = 0, b = 0; const int R = 200;
    for (int i = 0; i < R; ++i) { spin<<<1, 32, 0, s>>>(buf, 10); auto t = C::now(); OK(hipMemcpyHtoDAsync((hipDeviceptr_t)buf, &ord, 4, s)); a += ms(t); OK(hipStreamSynchronize(s)); }
    for (int i = 0; i < R; ++i) { spin<<<1, 32, 0, s>>>(buf, 10); auto t = C::now(); OK(hipMemcpyHtoDAsync((hipDeviceptr_t)buf, pin, 4, s)); b += ms(t); OK(hipStreamSynchronize(s)); }
    std::printf("a 4-byte write after a small kernel, the call alone: ordinary memory %.3f ms, page-locked %.3f ms\n", a / R, b / R);
}
