// src/platform/file_map.h: the one OS service the ggml-free GGUF reader (engine/core/gguf*) needs, a whole file mapped
// read-only. OS code lives only in src/platform/ (PLAN.md fence); engine/ calls it from here (S9: was
// engine/core/os_map.h). Halves: file_map_posix.cpp (Linux), file_map_win.cpp (Windows, not compiled in the sandbox).
#pragma once
#include <cstdint>
#include <string>

namespace tlm::os {

class FileMap {
public:
    FileMap() = default;
    ~FileMap() { close(); }
    FileMap(const FileMap&) = delete;
    FileMap& operator=(const FileMap&) = delete;
    FileMap(FileMap&& o) noexcept { *this = static_cast<FileMap&&>(o); }
    FileMap& operator=(FileMap&& o) noexcept {
        if (this != &o) {
            close();
            data_ = o.data_; size_ = o.size_; file_ = o.file_; mapping_ = o.mapping_; fd_ = o.fd_;
            o.data_ = nullptr; o.size_ = 0; o.file_ = nullptr; o.mapping_ = nullptr; o.fd_ = -1;
        }
        return *this;
    }

    // Maps the whole file read-only. Nothing is read from the drive until a page is touched. An empty file maps to
    // data() == nullptr, size() == 0. On failure returns false and sets `why` (plain words with the OS's reason).
    bool open(const std::string& path_utf8, std::string& why);
    void close();

    const uint8_t* data() const { return data_; }
    uint64_t size() const { return size_; }

private:
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
    void* file_ = nullptr;      // Windows: HANDLE of the file
    void* mapping_ = nullptr;   // Windows: HANDLE of the mapping
    int fd_ = -1;               // POSIX
};

} // namespace tlm::os
