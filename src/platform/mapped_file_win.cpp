// src/platform/mapped_file_win.cpp: the Windows half of platform/mapped_file.h (S9: was src/mapped_file.cpp's _WIN32
// branches; commit_now is load.cpp's GlobalMemoryStatusEx call). Compiled with mingw-w64 against its windows.h and run
// under Wine in the sandbox (rebuild/loader/MERGE_NOTES.md); the first MSVC build on the PC is its first since the split.
#ifdef _WIN32
#include "platform/mapped_file.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <stdexcept>
#include <system_error>

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00             // Windows 10: PrefetchVirtualMemory
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>

static_assert(sizeof(void*) == 8, "tierlm maps whole model files: 64-bit Windows only");

// UTF-8 path to Windows' UTF-16. Not valid UTF-8: empty (the open then fails with the path named), never U+FFFD.
static std::wstring widen(const std::string& s) {
    if (s.empty() || s.size() > INT_MAX) return std::wstring();
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), (int)s.size(), nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), (int)s.size(), &w[0], n);
    return w;
}

void MappedFile::open(const std::string& path) {
    path_ = path;
    HANDLE f = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        throw std::runtime_error("cannot open " + path + " for the SSD tier (Windows error " + std::to_string((unsigned long)GetLastError()) + ")");
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(f, &sz)) {
        const DWORD e = GetLastError();
        CloseHandle(f);
        throw std::runtime_error("cannot read the size of " + path + " for the SSD tier (Windows error " + std::to_string((unsigned long)e) + ")");
    }
    // Windows counts the bookkeeping for a mapped file against its memory limit (RAM + page file), which the model's
    // RAM part has nearly used up for a model this big. Right after a restart that limit is lower, and Windows grows
    // the page file it manages when it runs short, so a load could fail and a later one work (RTX 5090, 64 GB,
    // Flash-Next Q4_K_M: Windows error 1450 twice, then fine at 101 of 103 GB). So: a few more tries, a moment apart.
    HANDLE mp = nullptr;
    void* v = nullptr;
    DWORD e = 0;
    for (int attempt = 0; attempt < 6; ++attempt) {
        if (attempt > 0) Sleep(1500);
        mp = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mp) {
            v = MapViewOfFile(mp, FILE_MAP_READ, 0, 0, 0);
            if (v) break;
            e = GetLastError();
            CloseHandle(mp); mp = nullptr;
        } else e = GetLastError();
        if (e != ERROR_NO_SYSTEM_RESOURCES && e != ERROR_COMMITMENT_LIMIT && e != ERROR_NOT_ENOUGH_MEMORY && e != ERROR_OUTOFMEMORY) break;
        std::fprintf(stderr, "SSD tier: Windows is short of memory to map %s (error %lu); trying again\n", path.c_str(), (unsigned long)e);
    }
    if (!v) {
        CloseHandle(f);
        std::string why = "Windows error " + std::to_string((unsigned long)e);
        if (e == ERROR_NO_SYSTEM_RESOURCES || e == ERROR_COMMITMENT_LIMIT || e == ERROR_NOT_ENOUGH_MEMORY || e == ERROR_OUTOFMEMORY)
            why += ": Windows ran out of memory to map it. Close other programs or use a shorter context, and try again";
        throw std::runtime_error("cannot map " + path + " for the SSD tier (" + why + ")");
    }
    file_ = f; mapping_ = mp; data_ = (const char*)v; size_ = (size_t)sz.QuadPart;
}

MappedFile::~MappedFile() {
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle((HANDLE)mapping_);
    if (file_) CloseHandle((HANDLE)file_);
}

void MappedFile::prefetch(const void* p, size_t n) {
    if (!p || !n) return;
    WIN32_MEMORY_RANGE_ENTRY r{ (PVOID)p, n };
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
}

void MappedFile::prefetch_many(const std::vector<std::pair<const void*, size_t>>& ranges) {
    if (ranges.empty()) return;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> r;
    r.reserve(ranges.size());
    for (const auto& [p, n] : ranges) if (p && n) r.push_back({ (PVOID)p, n });
    if (!r.empty()) PrefetchVirtualMemory(GetCurrentProcess(), r.size(), r.data(), 0);
}

DirectFile::~DirectFile() { if (h_) CloseHandle((HANDLE)h_); }
void DirectFile::open(const std::string& path) {
    path_ = path;
    HANDLE f = INVALID_HANDLE_VALUE;
    for (DWORD fl : {(DWORD)(FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING), (DWORD)FILE_FLAG_OVERLAPPED}) {   // (a drive that can't be read around the cache: through it)
        f = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, fl, nullptr);
        if (f != INVALID_HANDLE_VALUE) break;
    }
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path + " (Windows error " + std::to_string((unsigned long)GetLastError()) + ")");
    h_ = f;
}
void DirectFile::read_many(const std::vector<Read>& r) {
    constexpr size_t Q = 32;
    struct Op { OVERLAPPED ov{}; HANDLE ev = nullptr; };
    static thread_local struct Ops { Op o[Q]; Ops() { for (Op& x : o) x.ev = CreateEventW(nullptr, TRUE, FALSE, nullptr); } ~Ops() { for (Op& x : o) CloseHandle(x.ev); } } ops;
    DWORD bad = 0;
    auto finish = [&](size_t i) {
        DWORD got = 0;
        if (!GetOverlappedResult((HANDLE)r[i].f->h_, &ops.o[i % Q].ov, &got, TRUE)) { const DWORD e = GetLastError(); if (e != ERROR_HANDLE_EOF) bad = e; }
    };
    size_t done = 0, sent = 0;
    for (; sent < r.size() && !bad; ++sent) {
        if (sent - done == Q) finish(done++);
        Op& x = ops.o[sent % Q];
        x.ov = OVERLAPPED{};
        x.ov.Offset = (DWORD)r[sent].off; x.ov.OffsetHigh = (DWORD)(r[sent].off >> 32); x.ov.hEvent = x.ev;
        if (!ReadFile((HANDLE)r[sent].f->h_, r[sent].to, (DWORD)r[sent].n, nullptr, &x.ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) { bad = e == ERROR_HANDLE_EOF ? 0 : e; if (bad) break; }
        }
    }
    while (done < sent) finish(done++);
    if (bad) throw std::runtime_error("reading the model's file failed (Windows error " + std::to_string((unsigned long)bad) + ")");
}

std::vector<DriveInfo> list_drives() {
    std::vector<DriveInfo> out;
    wchar_t buf[512];
    DWORD n = GetLogicalDriveStringsW(511, buf);
    if (n > 511) n = 0;                                           // (too small: buf wasn't filled; 26 drives need 105)
    for (const wchar_t* p = buf; n && *p; p += wcslen(p) + 1) {
        if (GetDriveTypeW(p) != DRIVE_FIXED) continue;            // not CD drives, network shares or USB sticks
        ULARGE_INTEGER fr{}, tot{};
        if (!GetDiskFreeSpaceExW(p, &fr, &tot, nullptr)) continue;
        wchar_t name[MAX_PATH + 1] = L"";
        GetVolumeInformationW(p, name, MAX_PATH, nullptr, nullptr, nullptr, nullptr, 0);
        auto narrow = [](const wchar_t* w) {
            int k = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
            std::string s(k > 0 ? k - 1 : 0, '\0');
            if (k > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), k, nullptr, nullptr);
            return s;
        };
        out.push_back({narrow(p), narrow(name), fr.QuadPart, tot.QuadPart});
    }
    return out;
}

bool drive_space(const std::string& path, unsigned long long& free_bytes, unsigned long long& total_bytes) {
    std::error_code ec;
    auto s = std::filesystem::space(std::filesystem::u8path(path), ec);
    if (ec) return false;
    free_bytes = s.available; total_bytes = s.capacity;
    return true;
}

bool flush_to_disk(const std::string& path) {
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool ok = FlushFileBuffers(h) != 0;
    CloseHandle(h);
    return ok;
}

static size_t g_kept = 0;
static bool g_have_base = false;
static SIZE_T g_base_min = 0, g_base_max = 0;
static void set_kept(size_t kept) {
    HANDLE proc = GetCurrentProcess();
    if (kept == 0) { SetProcessWorkingSetSizeEx(proc, g_base_min, g_base_max, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE); return; }
    const SIZE_T mn = g_base_min + kept + ((SIZE_T)256 << 20);
    const SIZE_T mx = (std::max)(g_base_max, mn + ((SIZE_T)1 << 30));
    SetProcessWorkingSetSizeEx(proc, mn, mx, QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
}

size_t keep_in_ram(const std::vector<std::pair<const void*, size_t>>& ranges) {
    if (const char* e = std::getenv("TIERLM_KEEP_RAM"); e && !std::strcmp(e, "0")) return 0;
    size_t total = 0;
    for (const auto& r : ranges) total += r.second;
    if (!total) return 0;
    size_t kept = 0;
    HANDLE proc = GetCurrentProcess();
    if (!g_have_base) {
        DWORD flags = 0;
        if (!GetProcessWorkingSetSizeEx(proc, &g_base_min, &g_base_max, &flags)) return 0;
        g_have_base = true;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    // only with room to spare: what's kept, plus 4 GB or an eighth of RAM for everything else
    if (GlobalMemoryStatusEx(&ms) && g_kept + total + (std::max)((unsigned long long)4 << 30, ms.ullTotalPhys / 8) < ms.ullTotalPhys) {
        const SIZE_T mn = g_base_min + g_kept + total + ((SIZE_T)256 << 20);
        const SIZE_T mx = (std::max)(g_base_max, mn + ((SIZE_T)1 << 30));
        if (SetProcessWorkingSetSizeEx(proc, mn, mx, QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
            g_kept += total;
            kept = total;
        } else {
            std::fprintf(stderr, "note: couldn't reserve RAM for the weights (error %lu); they may be slow the first time they're used\n", GetLastError());
        }
    }
    // read every page once (anything already pushed out comes back now, not when a word needs it)
    volatile unsigned char sink = 0;
    for (const auto& [p, n] : ranges) {
        const unsigned char* b = (const unsigned char*)p;
        for (size_t i = 0; i < n; i += 4096) sink ^= b[i];
    }
    (void)sink;
    return kept;
}

void release_kept_ram(size_t bytes) {
    if (!bytes || !g_have_base) return;
    g_kept -= (std::min)(g_kept, bytes);
    set_kept(g_kept);
}

size_t reserve_ram(size_t bytes) {
    if (!bytes) return 0;
    HANDLE proc = GetCurrentProcess();
    if (!g_have_base) {
        DWORD flags = 0;
        if (!GetProcessWorkingSetSizeEx(proc, &g_base_min, &g_base_max, &flags)) return 0;
        g_have_base = true;
    }
    const SIZE_T mn = g_base_min + g_kept + bytes + ((SIZE_T)256 << 20);
    const SIZE_T mx = (std::max)(g_base_max, mn + ((SIZE_T)1 << 30));
    if (!SetProcessWorkingSetSizeEx(proc, mn, mx, QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) return 0;
    g_kept += bytes;
    return bytes;
}

bool ram_room(unsigned long long& total, unsigned long long& room, size_t locked, bool rebase) {
    (void)locked;                                               // (locked pages are in the working set's growth)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return false;
    total = ms.ullTotalPhys;
    PROCESS_MEMORY_COUNTERS_EX pm{};
    pm.cb = sizeof pm;
    const bool have_pm = K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pm, sizeof pm) != 0;
    static unsigned long long ws0 = 0, priv0 = 0;
    static bool based = false;
    if (have_pm && (rebase || !based)) { ws0 = pm.WorkingSetSize; priv0 = pm.PrivateUsage; based = true; }
    unsigned long long cache = 0;
    if (have_pm && based) {
        const unsigned long long ws_up = pm.WorkingSetSize > ws0 ? pm.WorkingSetSize - ws0 : 0;
        const unsigned long long priv_up = pm.PrivateUsage > priv0 ? pm.PrivateUsage - priv0 : 0;
        cache = ws_up > priv_up ? ws_up - priv_up : 0;
    }
    room = ms.ullAvailPhys + cache;
    const unsigned long long commit = ms.ullTotalPageFile > ms.ullAvailPageFile ? ms.ullTotalPageFile - ms.ullAvailPageFile : 0;
    static const bool log = std::getenv("TIERLM_SSD_LOG") != nullptr;
    static ULONGLONG last = 0;
    if (log && GetTickCount64() - last > 20000) {
        last = GetTickCount64();
        std::fprintf(stderr, "RAM now: %.1f GB in all, %.1f GB available, %.1f GB of the drive's pages in tierlm's working set "
                     "(%.1f GB locked by the keep set): room %.1f GB; working set %.1f GB (%.1f at load), private %.1f GB (%.1f at load), committed %.1f GB\n",
                     total / 1e9, ms.ullAvailPhys / 1e9, cache / 1e9, locked / 1e9, room / 1e9,
                     pm.WorkingSetSize / 1e9, ws0 / 1e9, pm.PrivateUsage / 1e9, priv0 / 1e9, commit / 1e9);
    }
    return true;
}

bool ram_now(unsigned long long& total, unsigned long long& avail) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return false;
    total = ms.ullTotalPhys; avail = ms.ullAvailPhys;
    return true;
}

bool commit_now(unsigned long long& total, unsigned long long& avail) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return false;
    total = ms.ullTotalPageFile; avail = ms.ullAvailPageFile;
    return true;
}

unsigned long long commit_ahead(unsigned long long want) {
    unsigned long long total = 0, avail = 0;
    if (!commit_now(total, avail)) return 0;
    // (a page file of a fixed size, or a full drive: the whole of it may be refused, so less is asked for then)
    for (int i = 0; i < 4 && avail < want; ++i) {
        const unsigned long long ask = i == 0 ? want : avail + (want - avail) / (1ull << i);
        void* p = VirtualAlloc(nullptr, (SIZE_T)ask, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) continue;
        VirtualFree(p, 0, MEM_RELEASE);
        commit_now(total, avail);
        break;
    }
    return avail;
}

#endif // _WIN32
