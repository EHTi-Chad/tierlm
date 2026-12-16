#include "mapped_file.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#  ifndef _WIN32_WINNT
#    define _WIN32_WINNT 0x0A00             // Windows 10: PrefetchVirtualMemory
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <psapi.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#ifdef _WIN32
static std::wstring widen(const std::string& s) {          // UTF-8 path to Windows' UTF-16
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), w.data(), n);
    return w;
}
#endif

void MappedFile::open(const std::string& path) {
    path_ = path;
#ifdef _WIN32
    HANDLE f = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path + " for the SSD tier");
    LARGE_INTEGER sz{};
    GetFileSizeEx(f, &sz);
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
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path + " for the SSD tier");
    struct stat st{};
    fstat(fd, &st);
    void* v = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (v == MAP_FAILED) { ::close(fd); throw std::runtime_error("cannot map " + path + " for the SSD tier"); }
    // Experts are picked in no particular order: read just what is touched, not the next megabytes as well.
    madvise(v, (size_t)st.st_size, MADV_RANDOM);
    fd_ = fd; data_ = (const char*)v; size_ = (size_t)st.st_size;
#endif
}

MappedFile::~MappedFile() {
#ifdef _WIN32
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle((HANDLE)mapping_);
    if (file_) CloseHandle((HANDLE)file_);
#else
    if (data_) munmap((void*)data_, size_);
    if (fd_ >= 0) ::close(fd_);
#endif
}

void MappedFile::prefetch(const void* p, size_t n) {
    if (!p || !n) return;
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY r{ (PVOID)p, n };
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
#else
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    const uintptr_t a = (uintptr_t)p & ~(uintptr_t)(pg - 1);
    madvise((void*)a, n + ((uintptr_t)p - a), MADV_WILLNEED);
#endif
}

void MappedFile::prefetch_many(const std::vector<std::pair<const void*, size_t>>& ranges) {
    if (ranges.empty()) return;
#ifdef _WIN32
    std::vector<WIN32_MEMORY_RANGE_ENTRY> r;
    r.reserve(ranges.size());
    for (const auto& [p, n] : ranges) if (p && n) r.push_back({ (PVOID)p, n });
    if (!r.empty()) PrefetchVirtualMemory(GetCurrentProcess(), r.size(), r.data(), 0);
#else
    for (const auto& [p, n] : ranges) prefetch(p, n);
#endif
}

std::vector<DriveInfo> list_drives() {
    std::vector<DriveInfo> out;
#ifdef _WIN32
    wchar_t buf[512];
    DWORD n = GetLogicalDriveStringsW(511, buf);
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
#else
    FILE* f = std::fopen("/proc/mounts", "r");
    if (f) {
        char dev[512], mnt[512], type[64];
        while (std::fscanf(f, "%511s %511s %63s %*[^\n]", dev, mnt, type) == 3) {
            const std::string d = dev, t = type;
            if (d.compare(0, 5, "/dev/") != 0 || t == "squashfs" || t == "iso9660") continue;   // real disks only
            if (std::string(mnt).compare(0, 5, "/boot") == 0 || std::string(mnt).compare(0, 5, "/snap") == 0) continue;
            unsigned long long fr = 0, tot = 0;
            if (!drive_space(mnt, fr, tot)) continue;
            bool dup = false;
            for (const auto& x : out) if (x.label == d) dup = true;   // the same disk mounted twice
            if (!dup) out.push_back({mnt, d, fr, tot});
        }
        std::fclose(f);
    }
#endif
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
#ifdef _WIN32
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool ok = FlushFileBuffers(h) != 0;
    CloseHandle(h);
    return ok;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
#endif
}

#ifdef _WIN32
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
#endif

size_t keep_in_ram(const std::vector<std::pair<const void*, size_t>>& ranges) {
    if (const char* e = std::getenv("TIERLM_KEEP_RAM"); e && !std::strcmp(e, "0")) return 0;
    size_t total = 0;
    for (const auto& r : ranges) total += r.second;
    if (!total) return 0;
    size_t kept = 0;
#ifdef _WIN32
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
#endif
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
#ifdef _WIN32
    if (!bytes || !g_have_base) return;
    g_kept -= (std::min)(g_kept, bytes);
    set_kept(g_kept);
#else
    (void)bytes;
#endif
}

size_t reserve_ram(size_t bytes) {
    if (!bytes) return 0;
#ifdef _WIN32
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
#else
    return 0;                                                   // (Linux: mlock is limited by RLIMIT_MEMLOCK instead)
#endif
}

bool ram_room(unsigned long long& total, unsigned long long& room, size_t locked, bool rebase) {
#ifdef _WIN32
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
#else
    unsigned long long avail = 0;
    if (!ram_now(total, avail)) return false;
    room = avail + locked;                                      // (MemAvailable counts the page cache, not locked pages)
    return true;
#endif
}

bool ram_now(unsigned long long& total, unsigned long long& avail) {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return false;
    total = ms.ullTotalPhys; avail = ms.ullAvailPhys;
    return true;
#else
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return false;
    char key[64]; unsigned long long v = 0; total = avail = 0;
    while (std::fscanf(f, "%63s %llu %*s", key, &v) == 2) {
        if (!std::strcmp(key, "MemTotal:")) total = v << 10;
        else if (!std::strcmp(key, "MemAvailable:")) avail = v << 10;
    }
    std::fclose(f);
    return total > 0;
#endif
}
