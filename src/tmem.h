// Where a tensor lives and how big it is, by tierlm's own code: number types and sizes, memory in RAM and on a card, reading and writing a
// tensor, the devices of this PC and their queues. The card itself is reached through tlm/backend.h (one interface for NVIDIA and AMD).
#pragma once
#include "tlm/backend.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace tierlm {

// The GGUF file format's numbers for a tensor's number type; a file's other types are used by their number (tmem::type_name says which).
enum NumType : int {
    NT_F32 = 0, NT_F16 = 1, NT_Q4_0 = 2, NT_Q5_0 = 6, NT_Q8_0 = 8, NT_I8 = 24, NT_I16 = 25, NT_I32 = 26, NT_I64 = 27, NT_F64 = 28,
    NT_BF16 = 30, NT_NVFP4 = 40, NT_COUNT = 64,
};
constexpr size_t kMaxTensorName = 128;           // the longest name a tensor may have, its ending zero included

struct Mem;
// A tensor: its numbers' type, its size in up to four directions (ne: how many, nb: bytes from one to the next), and where it lies.
struct Tensor {
    NumType type = NT_F32;
    int64_t ne[4] = {1, 1, 1, 1};
    size_t nb[4] = {0, 0, 0, 0};
    void* data = nullptr;
    Mem* buffer = nullptr;                       // the memory it lies in
    Tensor* view_src = nullptr;                  // a view: a part of that tensor, view_offs bytes in
    size_t view_offs = 0;
    char name[kMaxTensorName] = {};
};

// A device: the processor, or a graphics card.
enum class DevType { Cpu, Gpu, Igpu };           // (Igpu: shares the PC's RAM)
struct Device;
// A kind of memory: plain RAM, RAM that is somebody else's (a mapped file), a card's own, or RAM pinned for a card.
enum class MemOf { Ram, Over, Card, Pinned };
struct MemKind { MemOf of = MemOf::Ram; const char* name = ""; size_t align = 32; Device* dev = nullptr; };
struct Device {
    DevType type = DevType::Cpu;
    std::string name, about, maker;              // "CUDA0", "NVIDIA GeForce RTX 5080", "CUDA"
    tlm::Backend* card = nullptr;                // (a card's)
    int index = 0;
    tlm::StreamH copies;                         // the queue its memory's reads and writes go through
    MemKind mem, pinned;
};
// A piece of memory. grows: address space whose memory is mapped piece by piece (see card_mem.h)
struct Mem { const MemKind* kind = nullptr; void* base = nullptr; size_t size = 0; bool grows = false; tlm::Region region; };
// A queue of copies on a device (the processor's does nothing).
struct Queue { Device* dev = nullptr; tlm::StreamH q; std::atomic<bool> busy{false}; };

// Tensors that belong together, kept until this goes; no memory of their own.
class TensorBag {
public:
    Tensor* make(NumType t, std::initializer_list<int64_t> ne);
    Tensor* view(Tensor* of, std::initializer_list<int64_t> ne, size_t nb1, size_t off);   // nb1: bytes from row to row (0: packed)
private:
    std::deque<Tensor> all_;
};

namespace tmem {

typedef const MemKind* Kind;
typedef Mem* Place;

// number types and sizes
int64_t type_block(NumType t);                                           // numbers a block
size_t type_bytes(NumType t);                                            // bytes a block
bool type_packed(NumType t);                                             // a block format
const char* type_name(NumType t);
size_t row_bytes(NumType t, int64_t n);
size_t bytes(const Tensor* t);
int64_t count(const Tensor* t);
int dims(const Tensor* t);                                               // up to the last direction longer than 1
bool packed_rows(const Tensor* t);                                       // no gaps between its rows
const char* name(const Tensor* t);
inline size_t pad(size_t n, size_t to) { return (n + to - 1) / to * to; }
void shape(Tensor& t, NumType type, int n_dims, const int64_t* ne);      // sets type, ne and nb
bool unpack(NumType t, const void* from, float* to, int64_t n);          // n numbers of a row (whole blocks) as floats; false: a type that can't be read

// kinds
Kind ram();
const char* kind_name(Kind k);
size_t kind_align(Kind k);
size_t kind_bytes(Kind k, const Tensor* t);                              // what t takes there, padding included
bool kind_is_host(Kind k);                                               // the processor reads it directly
Device* kind_device(Kind k);
Place kind_alloc(Kind k, size_t n);                                      // nullptr: no room (pinned: plain RAM when there is no more to pin)
Place kind_alloc_locked(Kind k, size_t n);                               // pinned only; nullptr when the PC won't lock that much (TIERLM_TEST_PIN_FAIL_AT=k: the k-th such request is refused)
bool host_locked(const void* p, size_t n);                               // do these bytes lie in page-locked RAM that kind_alloc or kind_alloc_locked gave?

// places
Place place_over(void* p, size_t n);                                     // RAM that is already there
void place_free(Place p);
void* place_base(Place p);
size_t place_size(Place p);
Kind place_kind(Place p);
bool place_is_host(const Mem* p);
const char* place_name(Place p);
size_t place_bytes(Place p, const Tensor* t);
void place_clear(Place p, uint8_t v);                                    // (a card's: to zero only)
void fill_place(Place p, Tensor** ts, int n);                            // the tensors one after another in p
Place place_all(Kind k, Tensor** ts, int n);                             // one piece for them all; nullptr: no room, or nothing to place

// a tensor's numbers
bool put(Place p, Tensor* t, void* at);
bool put_view(Tensor* t);
void write(Tensor* t, const void* from, size_t off, size_t n);
void read(const Tensor* t, void* to, size_t off, size_t n);
void fill(Tensor* t, uint8_t v, size_t off, size_t n);
void write_async(Queue* b, Tensor* t, const void* from, size_t off, size_t n);
void read_async(Queue* b, const Tensor* t, void* to, size_t off, size_t n);
void copy_all(const std::vector<std::pair<const Tensor*, Tensor*>>& cp);   // all done when this returns

// the devices of this PC: the graphics cards, then the processor
size_t dev_count();
Device* dev_get(size_t i);
Device* dev_by_name(const char* name);
Device* dev_by_type(DevType t);
const char* dev_name(const Device* d);
const char* dev_about(const Device* d);
const char* dev_maker(const Device* d);                                  // "CUDA", "ROCm" or "CPU"
void dev_memory(Device* d, size_t* free, size_t* total);
DevType dev_type(const Device* d);
Kind dev_kind(Device* d);
Kind dev_host_kind(Device* d);                                           // pinned RAM; nullptr: the processor has none

// queues
Queue* dev_start(Device* d);
const char* queue_name(const Queue* b);
Device* queue_device(const Queue* b);
Kind queue_kind(const Queue* b);
void queue_wait(Queue* b);
void queue_free(Queue* b);

} // namespace tmem
} // namespace tierlm
