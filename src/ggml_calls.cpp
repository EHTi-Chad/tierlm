#include "ggml_calls.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if defined(_WIN32) && defined(_M_X64)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace tierlm {
#if defined(_WIN32) && defined(_M_X64)
namespace {
// What stands in front of an imported function: "lock inc [n]; jmp [to]", which touches no register.
struct Gate { uint8_t code[16]; volatile long long n; void* to; };
static_assert(sizeof(Gate) == 32, "Gate");
struct Import { std::string name; Gate* g; long long seen = 0; };
std::vector<Import>& imports() { static std::vector<Import> v; return v; }
}

void ggml_calls_start() {
    if (!std::getenv("TIERLM_GGML_CALLS") || !imports().empty()) return;
    char* base = (char*)GetModuleHandleW(nullptr);
    auto* nt = (IMAGE_NT_HEADERS*)(base + ((IMAGE_DOS_HEADER*)base)->e_lfanew);
    const auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) return;
    const size_t room = 4096;
    Gate* gates = (Gate*)VirtualAlloc(nullptr, room * sizeof(Gate), MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    if (!gates) return;
    for (auto* d = (IMAGE_IMPORT_DESCRIPTOR*)(base + dir.VirtualAddress); d->Name; ++d) {
        if (_strnicmp(base + d->Name, "ggml", 4) || !d->OriginalFirstThunk) continue;
        auto* names = (IMAGE_THUNK_DATA*)(base + d->OriginalFirstThunk);
        auto* at = (IMAGE_THUNK_DATA*)(base + d->FirstThunk);
        for (; names->u1.AddressOfData && imports().size() < room; ++names, ++at) {
            if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
            MEMORY_BASIC_INFORMATION mi;
            void* to = (void*)at->u1.Function;
            if (!VirtualQuery(to, &mi, sizeof mi) || !(mi.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE))) continue;   // (a variable)
            Gate* g = gates + imports().size();
            const uint8_t code[16] = { 0xF0, 0x48, 0xFF, 0x05, 8, 0, 0, 0,  0xFF, 0x25, 10, 0, 0, 0,  0xCC, 0xCC };   // (from their ends: n at 16, to at 24)
            std::memcpy(g->code, code, sizeof code);
            g->n = 0; g->to = to;
            DWORD old = 0;
            if (!VirtualProtect(&at->u1.Function, sizeof(void*), PAGE_READWRITE, &old)) continue;
            at->u1.Function = (ULONGLONG)g;
            VirtualProtect(&at->u1.Function, sizeof(void*), old, &old);
            imports().push_back({ ((IMAGE_IMPORT_BY_NAME*)(base + names->u1.AddressOfData))->Name, g });
        }
    }
    FlushInstructionCache(GetCurrentProcess(), nullptr, 0);
    std::fprintf(stderr, "ggml calls: counting %zu functions\n", imports().size());
}

void ggml_calls_report(const char* what) {
    if (imports().empty()) return;
    std::vector<std::pair<long long, std::string>> v;
    long long all = 0;
    for (Import& i : imports()) {
        const long long n = i.g->n, k = n - i.seen;
        i.seen = n; all += k;
        if (k) v.push_back({ k, i.name });
    }
    std::sort(v.rbegin(), v.rend());
    std::string s = "ggml calls, " + std::string(what) + ": " + std::to_string(all) + " to " + std::to_string(v.size()) + " functions\n";
    for (auto& [k, n] : v) s += "    " + std::to_string(k) + " " + n + "\n";
    std::fputs(s.c_str(), stderr);
}
#else
void ggml_calls_start() {}
void ggml_calls_report(const char*) {}
#endif
}
