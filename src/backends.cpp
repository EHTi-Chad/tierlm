#include "tmem.h"
#include <atomic>
#include "backends.h"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <map>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#endif
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
namespace tierlm {

namespace { std::atomic<bool> g_detailed{false}; }
void set_detailed_log(bool on) { g_detailed = on; }
bool detailed_log() { return g_detailed; }

// ---- NVIDIA cards the CUDA engine can't run ----
// A CUDA engine holds compiled code for the generations it was built for ("compute capabilities": 7.0 = Tesla V100,
// 7.5 = RTX 20, 8.6 = RTX 30, 8.9 = RTX 40, 12.0 = RTX 50). On a card it has no code for, the first GPU step fails
// and the program stops. So before the CUDA engine starts, tierlm asks NVIDIA's management library (NVML, installed
// with the driver; asking it doesn't start CUDA) which generation each card is, and lists only the covered ones in
// CUDA_VISIBLE_DEVICES. The others are left out, and tierlm says so.
// Not done when CUDA_VISIBLE_DEVICES is already set (the user chose), or with TIERLM_CUDA_CHECK=0.
namespace {
std::vector<SkippedGpu> g_skipped;

struct Arch { int cc = 0; bool real = false, virt = false, exact = false; };
std::vector<Arch> built_archs() {
    std::vector<Arch> out;
#ifdef TIERLM_CUDA_ARCHS
    const std::string all = TIERLM_CUDA_ARCHS;                  // CMake's list, e.g. "70,75,86,89,120"
    for (size_t p = 0; p <= all.size(); ) {
        size_t q = all.find(',', p); if (q == std::string::npos) q = all.size();
        std::string e = all.substr(p, q - p); p = q + 1;
        if (e.empty()) continue;
        Arch a;
        size_t i = 0; while (i < e.size() && e[i] >= '0' && e[i] <= '9') ++i;
        if (i == 0) continue;
        a.cc = std::atoi(e.substr(0, i).c_str());
        std::string rest = e.substr(i);
        // our builds compile 12X as 12Xa (code for exactly that generation: its 4-bit tensor-core instructions)
        if (a.cc >= 120 && a.cc < 130 && (rest.empty() || rest[0] == '-')) rest = "a" + rest;
        if (!rest.empty() && (rest[0] == 'a' || rest[0] == 'f')) { a.exact = rest[0] == 'a'; rest = rest.substr(1); }
        if (rest.empty()) a.real = a.virt = true;               // no suffix: compiled code and portable code
        else if (rest == "-real") a.real = true;
        else if (rest == "-virtual") a.virt = true;
        out.push_back(a);
    }
#endif
    return out;
}
// Compiled code runs on its own generation and later minor versions of it (8.6 code on an 8.9 card); with the
// "a" ending only on exactly that one. Portable code (PTX) is compiled by the driver for any later card.
bool covered(int major, int minor, const std::vector<Arch>& archs) {
    const int cc = major * 10 + minor;
    for (const Arch& a : archs) {
        if (a.exact) { if (cc == a.cc) return true; continue; }
        if (a.real && a.cc / 10 == major && a.cc <= cc) return true;
        if (a.virt && a.cc <= cc) return true;
    }
    return false;
}

using nvml_fn0 = int (*)();
using nvml_count = int (*)(unsigned*);
using nvml_handle = int (*)(unsigned, void**);
using nvml_cc = int (*)(void*, int*, int*);
using nvml_str = int (*)(void*, char*, unsigned);
void* open_nvml(const char*& why) {
#ifdef _WIN32
    HMODULE h = LoadLibraryA("nvml.dll");                        // System32 with current drivers
    if (!h) {
        char pf[MAX_PATH] = {0};
        if (GetEnvironmentVariableA("ProgramFiles", pf, MAX_PATH))
            h = LoadLibraryA((std::string(pf) + "\\NVIDIA Corporation\\NVSMI\\nvml.dll").c_str());
    }
    why = "nvml.dll not found";
    return (void*)h;
#else
    void* h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    why = "libnvidia-ml.so.1 not found";
    return h;
#endif
}
void* sym(void* lib, const char* name) {
#ifdef _WIN32
    return (void*)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}
void set_env(const char* k, const std::string& v) {
#ifdef _WIN32
    _putenv_s(k, v.c_str());
    SetEnvironmentVariableA(k, v.c_str());
#else
    setenv(k, v.c_str(), 1);
#endif
}
void hide_unsupported_cuda() {
    const std::vector<Arch> archs = built_archs();
    if (archs.empty()) return;                                   // not a CUDA build, or the list isn't known
    if (std::getenv("CUDA_VISIBLE_DEVICES")) return;             // the user chose the cards
    if (const char* v = std::getenv("TIERLM_CUDA_CHECK")) if (std::strcmp(v, "0") == 0) return;
    const char* why = nullptr;
    void* lib = open_nvml(why);
    if (!lib) return;                                            // no NVIDIA driver: CUDA won't start anyway
    auto init = (nvml_fn0)sym(lib, "nvmlInit_v2");
    auto shut = (nvml_fn0)sym(lib, "nvmlShutdown");
    auto count = (nvml_count)sym(lib, "nvmlDeviceGetCount_v2");
    auto handle = (nvml_handle)sym(lib, "nvmlDeviceGetHandleByIndex_v2");
    auto ccf = (nvml_cc)sym(lib, "nvmlDeviceGetCudaComputeCapability");
    auto uuid = (nvml_str)sym(lib, "nvmlDeviceGetUUID");
    auto namef = (nvml_str)sym(lib, "nvmlDeviceGetName");
    if (!init || !shut || !count || !handle || !ccf || !uuid || !namef || init() != 0) return;
    unsigned n = 0;
    std::vector<std::string> keep;
    std::vector<SkippedGpu> skip;
    bool ok = count(&n) == 0;
    for (unsigned i = 0; ok && i < n; ++i) {
        void* h = nullptr;
        int ma = 0, mi = 0;
        char id[96] = {0}, name[96] = {0};
        if (handle(i, &h) != 0 || ccf(h, &ma, &mi) != 0 || uuid(h, id, sizeof(id)) != 0) { ok = false; break; }
        namef(h, name, sizeof(name));
        if (covered(ma, mi, archs)) keep.push_back(id);
        else skip.push_back({name, ma, mi});
    }
    shut();
    if (!ok || skip.empty()) return;                             // unsure, or every card is covered: change nothing
    std::string list;
    for (const std::string& k : keep) { if (!list.empty()) list += ','; list += k; }
    set_env("CUDA_VISIBLE_DEVICES", list.empty() ? std::string("-1") : list);   // -1: no cards for CUDA
    g_skipped = skip;
    for (const SkippedGpu& g : skip)
        std::fprintf(stderr, "tierlm: %s (compute capability %d.%d) isn't covered by this build's CUDA engine (%s): it can't be used\n",
                     g.name.c_str(), g.major, g.minor, cuda_built_for().c_str());
}
} // namespace
void set_process_env(const char* k, const std::string& v) { set_env(k, v); }


const std::vector<SkippedGpu>& skipped_cuda_gpus() { load_backends(); return g_skipped; }

std::string cuda_built_for() {
    std::string out;
    for (const Arch& a : built_archs()) {
        const std::string s = std::to_string(a.cc / 10) + "." + std::to_string(a.cc % 10);
        if (out.find(s) != std::string::npos) continue;
        if (!out.empty()) out += ", ";
        out += s;
    }
    return out;
}

void load_backends() {
    static std::once_flag once;
    std::call_once(once, hide_unsupported_cuda);                 // before CUDA starts
}

std::vector<int> fast_cpus(std::string* what) {
    static std::once_flag once;
    static std::vector<int> fast;
    static std::string desc;
    std::call_once(once, [] {
        if (const char* e = std::getenv("TIERLM_TEST_FAST_CPUS")) {   // tests: "0,2,4", on a processor whose cores are all alike
            for (const char* q = e; *q;) { fast.push_back(std::atoi(q)); q = std::strchr(q, ','); if (!q) break; ++q; }
            desc = std::to_string(fast.size()) + " test cores";
            return;
        }
#ifdef _WIN32
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
        if (!len) return;
        std::vector<uint8_t> buf(len);
        auto* base = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)buf.data();
        if (!GetLogicalProcessorInformationEx(RelationAll, base, &len)) return;
        struct Core { KAFFINITY mask; int eff; };
        struct L3 { KAFFINITY mask; DWORD size; };
        std::vector<Core> cores;
        std::vector<L3> l3s;
        bool other_group = false;
        for (DWORD off = 0; off < len;) {
            auto* e = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(buf.data() + off);
            if (e->Relationship == RelationProcessorCore) {
                if (e->Processor.GroupCount != 1 || e->Processor.GroupMask[0].Group != 0) other_group = true;
                else cores.push_back({e->Processor.GroupMask[0].Mask, (int)e->Processor.EfficiencyClass});
            } else if (e->Relationship == RelationCache && e->Cache.Level == 3) {
                if (e->Cache.GroupMask.Group == 0) l3s.push_back({e->Cache.GroupMask.Mask, e->Cache.CacheSize});
            }
            off += e->Size;
        }
        if (other_group || cores.empty()) return;                     // (more than 64 logical processors: left alone)
        int emax = 0, emin = 1 << 30;
        for (const Core& c : cores) { emax = std::max(emax, c.eff); emin = std::min(emin, c.eff); }
        std::vector<KAFFINITY> pick;
        if (emin < emax) {                                            // Intel hybrid: the P-cores
            for (const Core& c : cores) if (c.eff == emax) pick.push_back(c.mask);
            desc = std::to_string(pick.size()) + " P-cores";
        } else if (l3s.size() >= 2) {                                 // AMD with V-Cache on some CCDs: those
            DWORD smax = 0, smin = ~0u;
            for (const L3& l : l3s) { smax = std::max(smax, l.size); smin = std::min(smin, l.size); }
            if (smax >= smin + smin / 2) {
                KAFFINITY big = 0;
                for (const L3& l : l3s) if (l.size == smax) big |= l.mask;
                for (const Core& c : cores) if ((c.mask & big) == c.mask) pick.push_back(c.mask);
                desc = std::to_string(pick.size()) + " V-Cache cores";
            }
        }
        for (KAFFINITY m : pick) {                                    // one logical processor per core: its first
            for (int b = 0; b < 64; ++b) if (m & ((KAFFINITY)1 << b)) { fast.push_back(b); break; }
        }
        if (fast.size() >= cores.size()) { fast.clear(); desc.clear(); }   // (all of them: nothing to choose)
#endif
    });
    if (what) *what = desc;
    return fast;
}

namespace {
std::atomic<bool>& fast_flag() {
    static std::atomic<bool> f{ [] { const char* e = std::getenv("TIERLM_CPU_CORES"); return e && std::strcmp(e, "fast") == 0; }() };
    return f;
}
}
void set_fast_cores(bool on) { fast_flag() = on; }
bool fast_cores_on() { return fast_flag(); }
void keep_on_fast_core(int i, int n) {
    if (!fast_cores_on()) return;
    const std::vector<int> f = fast_cpus();
    if (i < 0 || i >= n || n > (int)f.size()) return;
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << f[(size_t)i]);
#endif
}

std::string cpu_features() {                                 // what the processor has that our code for it uses
    std::string out;
#if defined(_M_X64) || defined(__x86_64__)
    int r[4] = {0, 0, 0, 0};
    auto ask = [&](int leaf, int sub) {
#ifdef _MSC_VER
        __cpuidex(r, leaf, sub);
#else
        unsigned a = 0, b = 0, c = 0, d = 0;
        __cpuid_count((unsigned)leaf, (unsigned)sub, a, b, c, d);
        r[0] = (int)a; r[1] = (int)b; r[2] = (int)c; r[3] = (int)d;
#endif
    };
    auto add = [&](bool have, const char* name) { if (have) { if (!out.empty()) out += ' '; out += name; } };
    auto bit = [&](int reg, int n) { return (((unsigned)r[reg] >> n) & 1u) != 0; };
    ask(0, 0);
    const int leaves = r[0];
    ask(1, 0);
    unsigned long long saved = 0;                                // the registers the system keeps for a program
    if (bit(2, 27)) {
#ifdef _MSC_VER
        saved = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        saved = ((unsigned long long)hi << 32) | lo;
#endif
    }
    const bool y = (saved & 0x6) == 0x6, z = y && (saved & 0xE0) == 0xE0;
    add(bit(2, 20), "SSE4.2"); add(y && bit(2, 28), "AVX"); add(y && bit(2, 12), "FMA"); add(y && bit(2, 29), "F16C");
    if (leaves >= 7) {
        ask(7, 0);
        const int more = r[0];
        add(y && bit(1, 5), "AVX2"); add(z && bit(1, 16), "AVX512"); add(z && bit(2, 11), "AVX512_VNNI");
        if (more >= 1) { ask(7, 1); add(y && bit(0, 4), "AVX_VNNI"); add(z && bit(0, 5), "AVX512_BF16"); }
    }
#endif
    return out;
}

namespace {
// The CPU's own name, from CPUID's brand string (x86), else /proc/cpuinfo.
std::string cpu_name() {
    std::string s;
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    unsigned r[12] = {0};
#ifdef _MSC_VER
    int a[4];
    __cpuid(a, (int)0x80000000);
    if ((unsigned)a[0] >= 0x80000004u)
        for (int i = 0; i < 3; ++i) { __cpuid(a, (int)(0x80000002u + i)); std::memcpy(r + 4 * i, a, 16); }
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(0x80000000u), "c"(0));
    if (a >= 0x80000004u)
        for (unsigned i = 0; i < 3; ++i) {
            __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(0x80000002u + i), "c"(0));
            r[4 * i] = a; r[4 * i + 1] = b; r[4 * i + 2] = c; r[4 * i + 3] = d;
        }
#endif
    s.assign((const char*)r, strnlen((const char*)r, sizeof(r)));
#endif
#ifndef _WIN32
    if (s.empty()) {
        if (FILE* f = std::fopen("/proc/cpuinfo", "r")) {
            char line[512];
            while (std::fgets(line, sizeof(line), f))
                if (std::strncmp(line, "model name", 10) == 0 || std::strncmp(line, "Model", 5) == 0) {
                    const char* c = std::strchr(line, ':');
                    if (c) { s = c + 1; break; }
                }
            std::fclose(f);
        }
    }
#endif
    // (brand strings are padded with spaces, and some have runs of them inside)
    std::string out;
    for (char ch : s) { if (ch == '\n' || ch == '\r') continue; if (ch == ' ' && (out.empty() || out.back() == ' ')) continue; out += ch; }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::string os_name() {
#ifdef _WIN32
    // GetVersionEx reports what the program's manifest asks for; RtlGetVersion reports the real version.
    struct OsInfo { unsigned long size, major, minor, build, platform; wchar_t csd[128]; } v{};
    v.size = sizeof(v);
    using rtl_fn = long (WINAPI*)(OsInfo*);
    if (HMODULE nt = GetModuleHandleA("ntdll.dll"))
        if (auto fn = (rtl_fn)GetProcAddress(nt, "RtlGetVersion"); fn && fn(&v) == 0 && v.major > 0)
            return std::string(v.major == 10 && v.build >= 22000 ? "Windows 11" : v.major == 10 ? "Windows 10" : "Windows " + std::to_string(v.major)) +
                   " (build " + std::to_string(v.build) + ")";
    return "Windows";
#elif defined(__APPLE__)
    return "macOS";
#else
    if (FILE* f = std::fopen("/etc/os-release", "r")) {
        char line[512];
        std::string name;
        while (std::fgets(line, sizeof(line), f))
            if (std::strncmp(line, "PRETTY_NAME=", 12) == 0) {
                name = line + 12;
                name.erase(std::remove_if(name.begin(), name.end(), [](char c) { return c == '"' || c == '\n'; }), name.end());
                break;
            }
        std::fclose(f);
        if (!name.empty()) return name;
    }
    return "Linux";
#endif
}

// CUDA versions are numbers like 12090: "12.9".
std::string cuda_ver(int v) { return v > 0 ? std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10) : std::string(); }

// The CUDA runtime the CUDA engine has loaded (it ships next to tierlm), asked without loading anything new.
int cuda_runtime_version() {
    using ver_fn = int (*)(int*);
    int v = 0;
#ifdef _WIN32
    for (const char* n : {"cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll"})
        if (HMODULE h = GetModuleHandleA(n))
            if (auto fn = (ver_fn)GetProcAddress(h, "cudaRuntimeGetVersion"); fn && fn(&v) == 0 && v > 0) return v;
#else
    for (const char* n : {"libcudart.so.13", "libcudart.so.12", "libcudart.so"})
        if (void* h = dlopen(n, RTLD_NOW | RTLD_NOLOAD)) {
            auto fn = (ver_fn)dlsym(h, "cudaRuntimeGetVersion");
            const bool ok = fn && fn(&v) == 0 && v > 0;
            dlclose(h);
            if (ok) return v;
        }
#endif
    return 0;
}
} // namespace

SystemSpecs system_specs() {
    SystemSpecs s;
    s.os = os_name();
    s.cpu = cpu_name();
    s.cuda_runtime = cuda_ver(cuda_runtime_version());
    const char* why = nullptr;
    if (void* lib = open_nvml(why)) {                           // NVIDIA driver present
        auto init = (nvml_fn0)sym(lib, "nvmlInit_v2");
        auto shut = (nvml_fn0)sym(lib, "nvmlShutdown");
        auto drv = (int (*)(char*, unsigned))sym(lib, "nvmlSystemGetDriverVersion");
        auto cv = (int (*)(int*))sym(lib, "nvmlSystemGetCudaDriverVersion_v2");
        if (!cv) cv = (int (*)(int*))sym(lib, "nvmlSystemGetCudaDriverVersion");
        if (init && shut && init() == 0) {
            char d[96] = {0};
            if (drv && drv(d, sizeof(d)) == 0) s.nvidia_driver = d;
            int v = 0;
            if (cv && cv(&v) == 0) s.cuda_driver = cuda_ver(v);
            shut();
        }
    }
    return s;
}

std::recursive_mutex& device_mutex() { static std::recursive_mutex m; return m; }

}
