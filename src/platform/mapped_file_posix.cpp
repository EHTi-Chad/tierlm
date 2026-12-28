// src/platform/mapped_file_posix.cpp: the Linux (POSIX) half of platform/mapped_file.h (S9: was src/mapped_file.cpp's
// non-Windows branches, unchanged). The Windows half is mapped_file_win.cpp.
#ifndef _WIN32
#include "platform/mapped_file.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <stdexcept>
#include <system_error>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

void MappedFile::open(const std::string& path) {
    path_ = path;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path + " for the SSD tier");
    struct stat st{};
    fstat(fd, &st);
    void* v = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (v == MAP_FAILED) { ::close(fd); throw std::runtime_error("cannot map " + path + " for the SSD tier"); }
    // Experts are picked in no particular order: read just what is touched, not the next megabytes as well.
    madvise(v, (size_t)st.st_size, MADV_RANDOM);
    fd_ = fd; data_ = (const char*)v; size_ = (size_t)st.st_size;
}

MappedFile::~MappedFile() {
    if (data_) munmap((void*)data_, size_);
    if (fd_ >= 0) ::close(fd_);
}

void MappedFile::prefetch(const void* p, size_t n) {
    if (!p || !n) return;
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    const uintptr_t a = (uintptr_t)p & ~(uintptr_t)(pg - 1);
    madvise((void*)a, n + ((uintptr_t)p - a), MADV_WILLNEED);
}

void MappedFile::prefetch_many(const std::vector<std::pair<const void*, size_t>>& ranges) {
    if (ranges.empty()) return;
    for (const auto& [p, n] : ranges) prefetch(p, n);
}

DirectFile::~DirectFile() { if (fd_ >= 0) ::close(fd_); }
void DirectFile::open(const std::string& path) {
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
}
void DirectFile::read_many(const std::vector<Read>& r) {
    for (const Read& x : r) ::posix_fadvise(x.f->fd_, (off_t)x.off, (off_t)x.n, POSIX_FADV_WILLNEED);   // (all asked for first)
    for (const Read& x : r) {
        for (size_t at = 0; at < x.n; ) {
            const ssize_t got = ::pread(x.f->fd_, (char*)x.to + at, x.n - at, (off_t)(x.off + at));
            if (got < 0) throw std::runtime_error("reading the model's file failed");
            if (got == 0) break;                          // (the file's end)
            at += (size_t)got;
        }
        ::posix_fadvise(x.f->fd_, (off_t)x.off, (off_t)x.n, POSIX_FADV_DONTNEED);
    }
}

std::vector<DriveInfo> list_drives() {
    std::vector<DriveInfo> out;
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
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
}

size_t keep_in_ram(const std::vector<std::pair<const void*, size_t>>& ranges) {
    if (const char* e = std::getenv("TIERLM_KEEP_RAM"); e && !std::strcmp(e, "0")) return 0;
    size_t total = 0;
    for (const auto& r : ranges) total += r.second;
    if (!total) return 0;
    size_t kept = 0;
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
    (void)bytes;
}

size_t reserve_ram(size_t bytes) {
    if (!bytes) return 0;
    return 0;                                                   // (Linux: mlock is limited by RLIMIT_MEMLOCK instead)
}

bool ram_room(unsigned long long& total, unsigned long long& room, size_t locked, bool rebase) {
    unsigned long long avail = 0;
    if (!ram_now(total, avail)) return false;
    room = avail + locked;                                      // (MemAvailable counts the page cache, not locked pages)
    return true;
}

bool ram_now(unsigned long long& total, unsigned long long& avail) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return false;
    char key[64]; unsigned long long v = 0; total = avail = 0;
    while (std::fscanf(f, "%63s %llu %*s", key, &v) == 2) {
        if (!std::strcmp(key, "MemTotal:")) total = v << 10;
        else if (!std::strcmp(key, "MemAvailable:")) avail = v << 10;
    }
    std::fclose(f);
    return total > 0;
}

bool commit_now(unsigned long long& total, unsigned long long& avail) {
    (void)total; (void)avail;
    return false;                                               // (Linux: no commit limit the loader keeps under)
}

unsigned long long commit_ahead(unsigned long long) { return 0; }

#endif // !_WIN32
