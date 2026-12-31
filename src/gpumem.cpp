// How much of a graphics card's memory this program itself holds (0.9.8), so the VRAM other programs take can be
// told from the model's own (Model::check_room). The cards' drivers only report the free memory, which every
// program on the PC moves. On Windows the system keeps the count per program and per card (what Task Manager shows
// as a program's dedicated GPU memory), read here through DXGI; it covers all of it.
// Elsewhere it isn't known (-1), and check_room goes by the card's free memory alone, as before.
#include "backends.h"
#include <map>
#include <mutex>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <psapi.h>
#pragma comment(lib, "dxgi.lib")
#else
#include <cstdio>
#include <unistd.h>
#endif

namespace tierlm {

long long process_vram_bytes(const std::string& gpu_description, long long* budget) {
    if (budget) *budget = -1;
#ifdef _WIN32
    if (gpu_description.empty()) return -1;
    // The card's adapter is looked up once a name and kept (finding it takes tens of milliseconds, asking it none).
    static std::mutex mu;
    static std::map<std::string, IDXGIAdapter3*> found;              // (nullptr: looked for, not found or not unique)
    std::lock_guard<std::mutex> lk(mu);
    auto it = found.find(gpu_description);
    if (it == found.end()) {
        IDXGIAdapter3* got = nullptr;
        int matches = 0;
        IDXGIFactory1* fac = nullptr;
        if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&fac)) && fac) {
            IDXGIAdapter1* ad = nullptr;
            for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
                DXGI_ADAPTER_DESC1 d{};
                if (SUCCEEDED(ad->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                    char name[256] = {0};
                    WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, (int)sizeof(name) - 1, nullptr, nullptr);
                    const std::string n = name;
                    if (!n.empty() && (gpu_description.find(n) != std::string::npos || n.find(gpu_description) != std::string::npos)) {
                        ++matches;
                        IDXGIAdapter3* a3 = nullptr;
                        if (SUCCEEDED(ad->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3)) && a3) {
                            if (got) got->Release();
                            got = a3;
                        }
                    }
                }
                ad->Release();
                ad = nullptr;
            }
            fac->Release();
        }
        if (matches != 1 && got) { got->Release(); got = nullptr; }  // (two cards of one name can't be told apart here)
        it = found.emplace(gpu_description, got).first;
    }
    if (!it->second) return -1;
    DXGI_QUERY_VIDEO_MEMORY_INFO vi{};
    if (FAILED(it->second->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vi))) return -1;
    if (budget) *budget = (long long)vi.Budget;                     // (what Windows would have this program stay under)
    return (long long)vi.CurrentUsage;
#else
    (void)gpu_description;
    return -1;
#endif
}

long long process_ram_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pm{};
    pm.cb = sizeof pm;
    return K32GetProcessMemoryInfo(GetCurrentProcess(), &pm, sizeof pm) ? (long long)pm.WorkingSetSize : -1;
#else
    long long all = 0, held = -1;
    if (FILE* f = std::fopen("/proc/self/statm", "r")) {
        if (std::fscanf(f, "%lld %lld", &all, &held) != 2) held = -1;
        std::fclose(f);
    }
    return held > 0 ? held * (long long)sysconf(_SC_PAGESIZE) : -1;
#endif
}

}  // namespace tierlm
