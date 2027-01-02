// amd-probe, memory: does Windows count ROCm's memory in the program's own figure (what TIERLM_FREE_WINDOWS goes by), and what does the driver call free?
// mem.exe [MB to take, default 1024] [hold seconds, default 0]. Run a second copy while the first holds, to see whether one sees the other's memory.
#include <hip/hip_runtime.h>
#include <windows.h>
#include <dxgi1_4.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void dxgi(const char * when) {
    IDXGIFactory1 * fac = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void **) &fac))) return;
    IDXGIAdapter1 * ad = nullptr;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 d{}; ad->GetDesc1(&d);
        char name[128] = {0}; WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, 127, nullptr, nullptr);
        IDXGIAdapter3 * a3 = nullptr;
        if (std::strstr(name, "Radeon") && SUCCEEDED(ad->QueryInterface(__uuidof(IDXGIAdapter3), (void **) &a3))) {
            DXGI_QUERY_VIDEO_MEMORY_INFO lo{}, nl{};
            a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &lo); a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nl);
            std::printf("  Windows, %s: %s: this program holds %llu MB (budget %llu MB) on the card's own memory; %llu MB (budget %llu MB) of shared memory\n", when, name,
                        lo.CurrentUsage >> 20, lo.Budget >> 20, nl.CurrentUsage >> 20, nl.Budget >> 20);
            a3->Release();
        }
        ad->Release();
    }
    fac->Release();
}
static void drv(const char * when) { size_t fr = 0, tot = 0; hipMemGetInfo(&fr, &tot); std::printf("  the driver, %s: %zu MB free of %zu MB\n", when, fr >> 20, tot >> 20); }

int main(int argc, char ** argv) {
    const size_t mb = argc > 1 ? (size_t) std::atoi(argv[1]) : 1024; const int hold = argc > 2 ? std::atoi(argv[2]) : 0;
    if (hipSetDevice(0) != hipSuccess) { std::printf("no device\n"); return 2; }
    drv("at the start"); dxgi("at the start");
    void * p = nullptr;
    if (hipMalloc(&p, mb << 20) != hipSuccess) { std::printf("hipMalloc of %zu MB failed\n", mb); return 1; }
    hipMemset(p, 1, mb << 20); hipDeviceSynchronize();
    std::printf("took %zu MB\n", mb);
    drv("after taking it"); dxgi("after taking it");
    std::fflush(stdout);
    if (hold > 0) Sleep((DWORD) hold * 1000);
    hipFree(p); hipDeviceSynchronize();
    drv("after giving it back"); dxgi("after giving it back");
    return 0;
}
