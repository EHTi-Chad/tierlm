// tierlm engine contracts: the GPU runtime as the core and the families see it, one interface for CUDA and HIP.
//
// Owner: compartment 3 (kernel library) with 8 (AMD). Two halves:
//  - device code: engine/gpu.h maps the CUDA runtime names to HIP, so one .cu source builds with nvcc (sm_75, 80, 86,
//    89, 120) and with hipcc (gfx1100-1102, gfx1200-1201). Kernels include gpu.h, quant.h, wdot.cuh and nothing else.
//  - host code (this file): opaque handles and one abstract Backend. engine/core/backend_gpu.cu implements it once, compiled twice
//    (CUDA and HIP builds of the same file through gpu.h). The core, the families and the tools include this file only:
//    no <cuda_runtime.h>, no <hip/...>, no vendor names outside the backend (the fence in PLAN.md).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "status.h"

namespace tlm {

enum class Vendor : uint8_t { Nvidia, Amd, Host };   // Host: the CPU stand-in used by the contract tests only. The new
                                                     // engine always runs on a card (CPU-only mode is dropped, Chad Dec 19);
                                                     // CPU work is the workers of cpu.h beside a card, never a Backend.

// The kernel tiers of PLAN.md's kernel library. A device supports P always; T and B when its hardware has them.
enum class Tier : uint8_t { P = 0, T = 1, B = 2 };

struct DeviceInfo {
    int index = 0;
    Vendor vendor = Vendor::Host;
    std::string name;               // "NVIDIA GeForce RTX 5090", "AMD Radeon RX 9070 XT"
    int arch = 0;                   // NVIDIA: 75, 80, 86, 89, 120. AMD: 1100, 1101, 1102, 1200, 1201
    int warp = 32;                  // lanes a warp: 32 on every target (RDNA built wave32)
    int sms = 0;                    // SMs / CUs
    size_t vram_total = 0, vram_free = 0;
    size_t l2_bytes = 0;
    Tier best_tier = Tier::P;       // T: mma.sync on every NVIDIA target or WMMA (RDNA3/4). Turing (sm_75) has FP16
                                    // m16n8k8 and int8 m8n8k16 (and int4 m8n8k32); sm_80+ adds BF16, m16n8k16 FP16
                                    // and int8 m16n8k32. B: sm_120 only
    bool integrated = false;        // shares the PC's RAM
    bool vmm = false;               // virtual memory reserve/map (growing context memory, lent experts)
    bool host_mapped_poll = false;  // a kernel may spin on pinned host memory (the RAM-expert mailbox)
    bool pdl = false;               // programmatic dependent launch (sm_90+)
    bool bf16 = false;              // BF16 arithmetic (not Turing)
    bool fp4_mma = false;           // native NVFP4 tensor cores (sm_120)
};

// Opaque handles: only backend_gpu.cu knows what they hold.
struct StreamH { void* p = nullptr; };
struct EventH  { void* p = nullptr; };
struct GraphH  { void* p = nullptr; };   // an instantiated captured graph (cudaGraphExec_t / hipGraphExec_t)

enum class MemKind : uint8_t {
    Device,         // VRAM
    Pinned,         // page-locked host memory, copied from at link speed
    Mapped,         // pinned and also addressable by kernels (the mailbox; small things only)
};

// A reserved address range whose memory is mapped piece by piece (cuMemAddressReserve / hipMemAddressReserve).
// Its base never moves, so a captured graph that reads it stays valid while it grows and shrinks.
struct Region {
    void* base = nullptr;
    size_t reserved = 0;            // address space
    size_t mapped = 0;              // bytes from base backed by memory now
    size_t granule = 0;             // mapping unit
    void* impl = nullptr;           // the backend's list of mapped pieces
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual const DeviceInfo& info() const = 0;
    virtual Status refresh() { return Status::good(); }                              // info()'s vram_free as it is now

    // memory
    virtual Status alloc(MemKind k, size_t bytes, void** out) = 0;
    virtual void free(MemKind k, void* p) = 0;
    virtual void* device_alias(void* mapped_host) = 0;          // MemKind::Mapped: the address kernels use
    // virtual memory (DeviceInfo::vmm). Without it, reserve() maps everything at once and map/unmap are no-ops:
    // context memory then can't grow and nothing is lent (the fallback rule 6 asks for).
    virtual Status reserve(size_t bytes, Region& out) = 0;
    virtual Status map(Region& r, size_t upto) = 0;              // back [0, upto) with memory
    virtual Status unmap(Region& r, size_t from) = 0;            // give back [from, mapped)
    // The same for any part of it (experts lent the room a long prompt needs). commit: offset and bytes in whole granules, nothing there
    // mapped yet; false when the card has no room (nothing is changed then). decommit: gives back every piece that lies inside; the bytes freed.
    virtual bool commit(Region& r, size_t off, size_t bytes) { return off + bytes <= r.mapped; }
    virtual size_t decommit(Region&, size_t, size_t) { return 0; }
    virtual void release(Region& r) = 0;

    // queues and copies
    virtual Status stream(StreamH& out, bool high_priority = false) = 0;   // the compute queue, a copy queue...
    virtual void destroy(StreamH s) = 0;
    virtual Status copy(StreamH s, void* dst, const void* src, size_t bytes) = 0;   // async, any direction
    virtual Status zero(StreamH s, void* dst, size_t bytes) = 0;
    virtual Status event(EventH& out) = 0;
    virtual void destroy(EventH) {}
    virtual Status record(EventH e, StreamH s) = 0;
    virtual Status wait(StreamH s, EventH e) = 0;               // s waits for e (no host wait)
    virtual Status sync(StreamH s) = 0;                          // host waits
    virtual Status sync(EventH) { return Status::good(); }                          // host waits for e
    virtual bool done(EventH e) = 0;                             // host polls

    // captured graphs: run `launches` (which only enqueues kernels and copies on s) once under capture
    virtual Status capture(StreamH s, const std::function<Status()>& launches, GraphH& out) = 0;
    virtual Status replay(GraphH g, StreamH s) = 0;
    virtual void destroy(GraphH g) = 0;
};

// One Backend per card in use. Vendor builds register themselves; the core never asks which one it got.
int device_count();
Status open_backend(int index, Backend** out);

} // namespace tlm
