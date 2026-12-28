#pragma once
// src/platform/mapped_file.h (S9: was src/mapped_file.h; src/mapped_file.h now just includes this). The OS services of
// today's loader: mapped files, drives, RAM. Halves: mapped_file_posix.cpp (Linux), mapped_file_win.cpp (Windows, not
// compiled in the sandbox).
// A file mapped into memory, read-only: the SSD tier. Weights placed here are not read at load; the operating system
// reads the parts the model touches from the drive when it touches them (an expert when a token picks it) and keeps
// recently read parts in spare RAM, so busy experts are read once. Nothing is copied into tierlm's own memory.
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    // Maps the whole file; throws std::runtime_error with the reason on failure.
    void open(const std::string& path);
    const char* data() const { return data_; }
    size_t size() const { return size_; }
    const std::string& path() const { return path_; }
    // Asks the OS to start reading [p, p+n) now, without waiting (a hint; does nothing where unsupported).
    static void prefetch(const void* p, size_t n);
    // Many ranges at once: the reads go to the drive together (deep queue), not one page fault after another.
    static void prefetch_many(const std::vector<std::pair<const void*, size_t>>& ranges);
private:
    const char* data_ = nullptr;
    size_t size_ = 0;
    std::string path_;
#ifdef _WIN32
    void* file_ = nullptr;
    void* mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// A file read in pieces around the OS's cache, many at once (a RAM pool of its own holds what it reads: ram_pool.h).
class DirectFile {
public:
    struct Read { DirectFile* f; unsigned long long off; void* to; size_t n; };   // off, to, n: multiples of 4096 (the file's end may cut the last short)
    DirectFile() = default;
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;
    void open(const std::string& path);           // throws std::runtime_error with the reason
    const std::string& path() const { return path_; }
    static void read_many(const std::vector<Read>& r);   // all of them, up to 32 under way at a time; throws on a failed read
private:
    std::string path_;
#ifdef _WIN32
    void* h_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// The drives the SSD tier can use: fixed drives on Windows (C:\, D:\, ...), mounted disk file systems elsewhere.
struct DriveInfo { std::string path; std::string label; unsigned long long free_bytes = 0, total_bytes = 0; };
std::vector<DriveInfo> list_drives();

// Waits until a file just written is really on the drive (Windows otherwise writes it out in the background for
// minutes afterwards, slowing everything else that reads the drive or needs RAM). False if it couldn't.
bool flush_to_disk(const std::string& path);

// Free space and total size of the drive holding `path` (a folder or file), in bytes; false if unknown.
bool drive_space(const std::string& path, unsigned long long& free_bytes, unsigned long long& total_bytes);

// Keeps tierlm's own copies of weights in RAM (the parts of a model that live in system RAM): after a load reads a
// big model file, Windows can push some of that memory out to its page file to make room for the file's cache, and
// each piece then comes back only when a word first needs it, which made the first replies after loading about 15%
// slower on a 64 GB PC (more with the busiest experts in VRAM, where the RAM experts are each needed rarely). This
// raises the process's guaranteed minimum of RAM by their size (Windows; only when the PC has room to spare) and
// reads every page once, so all of it is in RAM now. Returns the bytes now kept (0: only read through). TIERLM_KEEP_RAM=0: off.
size_t keep_in_ram(const std::vector<std::pair<const void*, size_t>>& ranges);
// Gives back what keep_in_ram kept (a model being freed).
void release_kept_ram(size_t bytes);
// Raises the guaranteed minimum of RAM by `bytes` without reading anything (Windows: locked pages count against it;
// the SSD tier's keep set, see ssd_keep.h). Returns the bytes reserved (0: not now, or not needed on this system);
// give them back with release_kept_ram.
size_t reserve_ram(size_t bytes);
// Physical RAM: total and available now, in bytes (false if unknown).
bool ram_now(unsigned long long& total, unsigned long long& avail);
// What the OS can promise programs in all (RAM and page file together: Windows' commit limit) and what it can still
// promise, in bytes. False where the OS keeps no such limit the loader should stay under (Linux).
bool commit_now(unsigned long long& total, unsigned long long& avail);
// Windows: has the page file grown ahead of time until `want` bytes can still be promised. A request for page-locked
// memory is refused at once when the promise doesn't cover it, while an ordinary one waits for the page file to grow: so an
// ordinary one is made and given back, never written to. Returns what can be promised now (0: unknown, or no such limit).
unsigned long long commit_ahead(unsigned long long want);
// RAM that other programs aren't using, counting what's held only as cached file pages (they can be dropped) and the
// `locked` bytes this process has locked itself (the SSD tier's keep set) as room. Windows' "available" leaves out
// file pages still in a working set: the SSD tier's own reads would look like other programs filling RAM. There the
// room is available memory plus what tierlm's working set has grown by since `rebase` (the model loaded: its RAM
// weights in), less what its private memory grew by: that growth is the drive's pages it read (the keep set's locked
// ones among them), which Windows drops when anything needs the room. (The commit charge is no use: Windows charges
// a graphics card's memory to it, so with a big card it's near the total.)
bool ram_room(unsigned long long& total, unsigned long long& room, size_t locked, bool rebase = false);
