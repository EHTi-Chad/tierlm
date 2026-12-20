// INTEGRATOR NOTE: moves to src/platform/ (see os_map.h). The Windows body is written but not compiled here (no
// Windows toolchain in the agent sandbox); build it on the 5090 PC before relying on it.
#include "os_map.h"

#include <cstring>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tlm::os {

FileMap& FileMap::operator=(FileMap&& o) noexcept {
    if (this != &o) {
        close();
        data_ = o.data_; size_ = o.size_; file_ = o.file_; mapping_ = o.mapping_; fd_ = o.fd_;
        o.data_ = nullptr; o.size_ = 0; o.file_ = nullptr; o.mapping_ = nullptr; o.fd_ = -1;
    }
    return *this;
}

#ifdef _WIN32

static std::string last_error_text() {
    const DWORD e = GetLastError();
    char buf[256] = {0};
    FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, e, 0, buf, sizeof(buf), nullptr);
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s + " (error " + std::to_string((unsigned long)e) + ")";
}

bool FileMap::open(const std::string& path, std::string& why) {
    close();
    const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 0) { why = "the path is not valid UTF-8"; return false; }
    std::wstring wpath((size_t)wn, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wn);
    HANDLE f = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) { why = "can't open: " + last_error_text(); return false; }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz)) { why = "can't read the size: " + last_error_text(); CloseHandle(f); return false; }
    file_ = f;
    size_ = (uint64_t)sz.QuadPart;
    if (size_ == 0) return true;
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { why = "can't map: " + last_error_text(); close(); return false; }
    mapping_ = m;
    const void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) { why = "can't map: " + last_error_text(); close(); return false; }
    data_ = (const uint8_t*)p;
    return true;
}

void FileMap::close() {
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle((HANDLE)mapping_);
    if (file_) CloseHandle((HANDLE)file_);
    data_ = nullptr; mapping_ = nullptr; file_ = nullptr; size_ = 0;
}

#else

bool FileMap::open(const std::string& path, std::string& why) {
    close();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) { why = std::string("can't open: ") + std::strerror(errno); return false; }
    struct stat st;
    if (fstat(fd, &st) != 0) { why = std::string("can't read the size: ") + std::strerror(errno); ::close(fd); return false; }
    if (!S_ISREG(st.st_mode)) { why = "not a regular file"; ::close(fd); return false; }
    fd_ = fd;
    size_ = (uint64_t)st.st_size;
    if (size_ == 0) return true;
    void* p = mmap(nullptr, (size_t)size_, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { why = std::string("can't map: ") + std::strerror(errno); close(); return false; }
    data_ = (const uint8_t*)p;
    return true;
}

void FileMap::close() {
    if (data_) munmap((void*)data_, (size_t)size_);
    if (fd_ >= 0) ::close(fd_);
    data_ = nullptr; fd_ = -1; size_ = 0;
}

#endif

} // namespace tlm::os
