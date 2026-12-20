// tierlm engine core: the one OS service the GGUF reader needs, a whole file mapped read-only.
//
// INTEGRATOR NOTE: OS code belongs in src/platform/ (PLAN.md fence). This file and os_map.cpp sit in engine/core/ only
// because wave 2 line e may not touch src/; move both into src/platform/ (or fold them into its mapped-file service,
// S9) when the fences go in. Nothing else in engine/core/gguf* calls the OS.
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
    FileMap& operator=(FileMap&& o) noexcept;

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
