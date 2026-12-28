// src/platform/file_map_posix.cpp: the Linux (POSIX) half of platform/file_map.h (S9: was engine/core/os_map.cpp's
// non-Windows branch, unchanged). The Windows half is file_map_win.cpp.
#ifndef _WIN32
#include "platform/file_map.h"

#include <cstring>
#include <utility>

#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tlm::os {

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

} // namespace tlm::os

#endif
