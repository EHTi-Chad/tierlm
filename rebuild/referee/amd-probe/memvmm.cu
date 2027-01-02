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


#define OK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)
// 2,048 MB taken and given back: by hipMalloc, then as mapped 2 MB pieces (as tierlm's prompt memory); does Windows see it come back?
int main() {
    OK(hipSetDevice(0)); std::printf("GPU_MAX_RESOURCE_CACHE_SIZE=%s\n", std::getenv("GPU_MAX_RESOURCE_CACHE_SIZE") ? std::getenv("GPU_MAX_RESOURCE_CACHE_SIZE") : "unset"); dxgi("start");
    void * p; OK(hipMalloc(&p, (size_t)2048 << 20)); hipMemset(p, 1, (size_t)2048 << 20); hipDeviceSynchronize(); dxgi("hipMalloc 2048"); OK(hipFree(p)); hipDeviceSynchronize(); Sleep(500); dxgi("hipFree'd");
    hipMemAllocationProp a = {}; a.type = hipMemAllocationTypePinned; a.location.type = hipMemLocationTypeDevice; const size_t P = (size_t)2 << 20; const int n = 1024; void * va; static hipMemGenericAllocationHandle_t h[1024];
    OK(hipMemAddressReserve(&va, n * P, 0, 0, 0));
    for (int i = 0; i < n; ++i) { OK(hipMemCreate(&h[i], P, &a, 0)); OK(hipMemMap((char *)va + i * P, P, 0, h[i], 0)); hipMemAccessDesc d = {}; d.location = a.location; d.flags = hipMemAccessFlagsProtReadWrite; OK(hipMemSetAccess((char *)va + i * P, P, &d, 1)); }
    hipMemset(va, 1, n * P); hipDeviceSynchronize(); dxgi("mapped 2048");
    for (int i = 0; i < n; ++i) { OK(hipMemUnmap((char *)va + i * P, P)); OK(hipMemRelease(h[i])); } hipDeviceSynchronize(); Sleep(500); dxgi("unmapped and released");
}
