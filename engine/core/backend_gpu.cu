// The graphics card as the engine and the app see it (tlm/backend.h), for NVIDIA (CUDA) and AMD (HIP) from this one file. Host code only: no
// kernels. No other library.
//
// Memory mapped piece by piece needs the driver's own calls on NVIDIA (cuMem*). They are looked up when first used and not linked, so the
// program still starts on a PC without an NVIDIA driver.
#include "gpu.h"
#include "tlm/backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#if defined(TLM_HIP)
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceProp hipDeviceProp_t
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaEventSynchronize hipEventSynchronize
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#else
#include <cuda.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

#if defined(TLM_HIP) && defined(_WIN32)
extern "C" __declspec(dllimport) int __stdcall SetEnvironmentVariableA(const char *, const char *);
extern "C" __declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableA(const char *, char *, unsigned long);
#endif

namespace tlm {
namespace {

#if defined(TLM_HIP) && defined(_WIN32)
// AMD's runtime on Windows reads its own switches from the program's environment at its first call, so they are set here, before main. Read in its
// source (rocclr/device/pal/palresource.cpp, partialMemCopyTo; run on no Radeon yet): a copy between the card and page-locked memory of 1 KB and up
// goes to a second engine of the card, and for that the runtime's worker hands over everything queued and WAITS for the card, then makes the next
// kernels wait for the copy: two stops for every such copy inside a check. Below GPU_CP_DMA_COPY_SIZE (KB) a copy rides in the kernels' own list
// with no stop, as those under 1 KB always did. Ours in a reply are a few KB to some hundreds; the model's load keeps the second engine.
// TIERLM_AMD_COPY_KB=n: another size; 0: the driver's own. A GPU_CP_DMA_COPY_SIZE already in the environment is left alone.
static int amd_copy_kb = -1;                                        // (what was set, for the line open() prints)
static const bool amd_env_set = [] {
    const char * e = std::getenv("TIERLM_AMD_COPY_KB");
    const int kb = e ? std::atoi(e) : 1024;
    char had[32];
    if (kb <= 0 || GetEnvironmentVariableA("GPU_CP_DMA_COPY_SIZE", had, sizeof had) != 0) return false;
    char v[32];
    std::snprintf(v, sizeof v, "%d", kb > 65536 ? 65536 : kb);
    if (!SetEnvironmentVariableA("GPU_CP_DMA_COPY_SIZE", v)) return false;
    amd_copy_kb = kb > 65536 ? 65536 : kb;
    return true;
}();
// Memory we give back stays with AMD's driver, up to an eighth of the card, and Windows goes on counting it as ours: what a long prompt borrowed
// never came back to the experts. Measured on a built-in Radeon (Jan 2, 2027): 2,210 MB still held after giving back 2,048, 162 MB with a 64 MB limit.
// TIERLM_AMD_CACHE_MB=n: another limit; 0: the driver's own. A GPU_RESOURCE_CACHE_SIZE already in the environment is left alone.
static int amd_cache_mb = -1;                                       // (what was set, for the line open() prints)
static const bool amd_cache_set = [] {
    const char * e = std::getenv("TIERLM_AMD_CACHE_MB");
    const int mb = std::min(e ? std::atoi(e) : 64, 65536);
    char had[32];
    if (mb <= 0 || GetEnvironmentVariableA("GPU_RESOURCE_CACHE_SIZE", had, sizeof had) != 0) return false;
    char v[32];
    std::snprintf(v, sizeof v, "%d", mb);
    if (!SetEnvironmentVariableA("GPU_RESOURCE_CACHE_SIZE", v)) return false;
    amd_cache_mb = mb;
    return true;
}();
#endif

Status bad(cudaError_t e, const char * what) {
    if (e == cudaSuccess) return Status::good();
    (void) cudaGetLastError();
    return Status::no(Code::DeviceError, std::string(what) + ": " + cudaGetErrorString(e));
}

// ---- the driver's calls for mapped memory, spelled once ----
#if defined(TLM_HIP)
typedef void * vptr;
typedef hipMemGenericAllocationHandle_t vmem;
struct Vmm {
    bool ok = true;
    size_t granule(int dev) const {
        hipMemAllocationProp p = prop(dev);
        size_t g = 0;
        return hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityRecommended) == hipSuccess ? g : 0;
    }
    static hipMemAllocationProp prop(int dev) {
        hipMemAllocationProp p;
        std::memset(&p, 0, sizeof p);
        p.type = hipMemAllocationTypePinned; p.location.type = hipMemLocationTypeDevice; p.location.id = dev;
        return p;
    }
    bool has(int dev) const { int v = 0; return hipDeviceGetAttribute(&v, hipDeviceAttributeVirtualMemoryManagementSupported, dev) == hipSuccess && v; }
    bool reserve(vptr * p, size_t n) const { return hipMemAddressReserve(p, n, 0, nullptr, 0) == hipSuccess; }
    void unreserve(vptr p, size_t n) const { (void) hipMemAddressFree(p, n); }
    bool create(vmem * h, size_t n, int dev) const { hipMemAllocationProp p = prop(dev); return hipMemCreate(h, n, &p, 0) == hipSuccess; }
    void drop(vmem h) const { (void) hipMemRelease(h); }
    bool map(vptr p, size_t n, vmem h) const { return hipMemMap(p, n, 0, h, 0) == hipSuccess; }
    bool unmap(vptr p, size_t n) const { return hipMemUnmap(p, n) == hipSuccess; }
    bool access(vptr p, size_t n, int dev) const {
        hipMemAccessDesc a;
        a.location.type = hipMemLocationTypeDevice; a.location.id = dev; a.flags = hipMemAccessFlagsProtReadWrite;
        return hipMemSetAccess(p, n, &a, 1) == hipSuccess;
    }
};
#else
typedef CUdeviceptr vptr;
typedef CUmemGenericAllocationHandle vmem;
// (cuda.h may rename a call to its newest form with a macro: the name asked for is the one the header means)
#define TLM_STR2(x) #x
#define TLM_STR(x) TLM_STR2(x)
struct Vmm {
    bool ok = false;
    decltype(&cuDeviceGet) f_dev = nullptr;
    decltype(&cuDeviceGetAttribute) f_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) f_gran = nullptr;
    decltype(&cuMemAddressReserve) f_res = nullptr;
    decltype(&cuMemAddressFree) f_unres = nullptr;
    decltype(&cuMemCreate) f_create = nullptr;
    decltype(&cuMemRelease) f_rel = nullptr;
    decltype(&cuMemMap) f_map = nullptr;
    decltype(&cuMemUnmap) f_unmap = nullptr;
    decltype(&cuMemSetAccess) f_acc = nullptr;
    Vmm() {
#if defined(_WIN32)
        HMODULE h = LoadLibraryExA("nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        auto sym = [&](const char * n) { return h ? (void *) GetProcAddress(h, n) : nullptr; };
#else
        void * h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        auto sym = [&](const char * n) { return h ? dlsym(h, n) : nullptr; };
#endif
#define TLM_GET(f, name) f = (decltype(f)) sym(TLM_STR(name))
        TLM_GET(f_dev, cuDeviceGet); TLM_GET(f_attr, cuDeviceGetAttribute); TLM_GET(f_gran, cuMemGetAllocationGranularity);
        TLM_GET(f_res, cuMemAddressReserve); TLM_GET(f_unres, cuMemAddressFree); TLM_GET(f_create, cuMemCreate); TLM_GET(f_rel, cuMemRelease);
        TLM_GET(f_map, cuMemMap); TLM_GET(f_unmap, cuMemUnmap); TLM_GET(f_acc, cuMemSetAccess);
#undef TLM_GET
        ok = f_dev && f_attr && f_gran && f_res && f_unres && f_create && f_rel && f_map && f_unmap && f_acc;
    }
    static CUmemAllocationProp prop(int dev) {
        CUmemAllocationProp p;
        std::memset(&p, 0, sizeof p);
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = CU_MEM_LOCATION_TYPE_DEVICE; p.location.id = dev;
        return p;
    }
    bool has(int dev) const {
        CUdevice d;
        int v = 0;
        return ok && f_dev(&d, dev) == CUDA_SUCCESS && f_attr(&v, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, d) == CUDA_SUCCESS && v;
    }
    size_t granule(int dev) const {
        CUmemAllocationProp p = prop(dev);
        size_t g = 0;
        return f_gran(&g, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS ? g : 0;
    }
    bool reserve(vptr * p, size_t n) const { return f_res(p, n, 0, 0, 0) == CUDA_SUCCESS; }
    void unreserve(vptr p, size_t n) const { (void) f_unres(p, n); }
    bool create(vmem * h, size_t n, int dev) const { CUmemAllocationProp p = prop(dev); return f_create(h, n, &p, 0) == CUDA_SUCCESS; }
    void drop(vmem h) const { (void) f_rel(h); }
    bool map(vptr p, size_t n, vmem h) const { return f_map(p, n, 0, h, 0) == CUDA_SUCCESS; }
    bool unmap(vptr p, size_t n) const { return f_unmap(p, n) == CUDA_SUCCESS; }
    bool access(vptr p, size_t n, int dev) const {
        CUmemAccessDesc a;
        std::memset(&a, 0, sizeof a);
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE; a.location.id = dev; a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        return f_acc(p, n, &a, 1) == CUDA_SUCCESS;
    }
};
#endif
const Vmm & vmm() { static const Vmm v; return v; }
vptr at(void * base, size_t off) { return (vptr) ((char *) base + off); }

struct Pieces { std::map<size_t, size_t> m; std::mutex mu; };        // offset -> bytes, each one mapping of its own

class GpuBackend final : public Backend {
public:
    Status open(int dev) {
        cudaDeviceProp p;
        Status s = bad(cudaSetDevice(dev), "opening the card");
        if (s.ok()) s = bad(cudaGetDeviceProperties(&p, dev), "asking the card what it is");
        if (!s.ok()) return s;
        i.index = dev; i.name = p.name; i.sms = p.multiProcessorCount; i.l2_bytes = (size_t) std::max(0, p.l2CacheSize);
        i.warp = TLM_WS; i.integrated = p.integrated != 0;
#if defined(TLM_HIP)
        i.vendor = Vendor::Amd;
        for (const char * c = std::strstr(p.gcnArchName, "gfx"); c && *(c += (i.arch ? 1 : 3)) >= '0' && *c <= '9';) i.arch = i.arch * 10 + (*c - '0');
        i.best_tier = i.arch >= 1100 ? Tier::T : Tier::P;
        i.bf16 = true; i.host_mapped_poll = true;
#if defined(_WIN32)
        if (static bool told = false; !told && amd_env_set) { told = true; std::fprintf(stderr, "card: copies under %d KB ride with the kernels (TIERLM_AMD_COPY_KB=0: the driver's own way)\n", amd_copy_kb); }
        if (static bool told = false; !told && amd_cache_set) { told = true; std::fprintf(stderr, "card: AMD's driver keeps at most %d MB of the memory given back (TIERLM_AMD_CACHE_MB=0: the driver's own way)\n", amd_cache_mb); }
#endif
#else
        i.vendor = Vendor::Nvidia;
        i.arch = p.major * 10 + p.minor;
        i.best_tier = i.arch >= 120 ? Tier::B : Tier::T;
        i.pdl = i.arch >= 90; i.bf16 = i.arch >= 80; i.fp4_mma = i.arch >= 120; i.host_mapped_poll = true;
#endif
        i.vmm = vmm().ok && vmm().has(dev) && (granule = vmm().granule(dev)) > 0;
#if defined(TLM_HIP)
        // TIERLM_OWN_MAP=0: never mapped memory. It must also do here what the app needs of it: it had run on no AMD card when this was written
        const char * e = std::getenv("TIERLM_OWN_MAP");
        if (i.vmm && ((e && e[0] == '0') || !map_check())) {
            i.vmm = false;
            std::fprintf(stderr, "card memory: %s: taken whole, it doesn't grow\n", e && e[0] == '0' ? "mapped piece by piece is off" : "the driver's mapped memory failed its check");
        }
#endif
        return refresh();
    }
#if defined(TLM_HIP)
    // two pieces mapped, written over their border and read back; the first given back and mapped again beside the second, which must be as it was
    bool map_check() {
        Region r;
        if (!reserve(2 * granule, r).ok()) return false;
        const size_t n = 4096;
        std::vector<unsigned char> in(n), out(n);
        for (size_t k = 0; k < n; ++k) in[k] = (unsigned char) (k * 37 + 11);
        char * at2 = (char *) r.base + granule;
        bool ok = commit(r, 0, granule) && commit(r, granule, granule);
        ok = ok && cudaMemcpy(at2 - n / 2, in.data(), n, cudaMemcpyHostToDevice) == cudaSuccess;
        ok = ok && cudaMemcpy(out.data(), at2 - n / 2, n, cudaMemcpyDeviceToHost) == cudaSuccess && in == out;
        ok = ok && cudaDeviceSynchronize() == cudaSuccess && decommit(r, 0, granule) == granule && commit(r, 0, granule);
        ok = ok && cudaMemcpy(r.base, in.data(), n, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(out.data(), at2, n / 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
             std::memcmp(out.data(), in.data() + n / 2, n / 2) == 0;
        ok = ok && cudaMemcpy(out.data(), r.base, n, cudaMemcpyDeviceToHost) == cudaSuccess && in == out;
        release(r);
        (void) cudaGetLastError();
        return ok;
    }
#endif
    const DeviceInfo & info() const override { return i; }
    Status refresh() override {
        here();
        return bad(cudaMemGetInfo(&i.vram_free, &i.vram_total), "asking the card for its free memory");
    }

    Status alloc(MemKind k, size_t bytes, void ** out) override {
        here();
        *out = nullptr;
        bytes = std::max<size_t>(bytes, 16);
        const cudaError_t e = k == MemKind::Device ? cudaMalloc(out, bytes)
#if defined(TLM_HIP)
                            : k == MemKind::Mapped ? hipHostMalloc(out, bytes, hipHostMallocMapped | hipHostMallocCoherent)
#else
                            : k == MemKind::Mapped ? cudaHostAlloc(out, bytes, cudaHostAllocMapped)
#endif
                                                   : cudaMallocHost(out, bytes);
        if (e == cudaSuccess) return Status::good();
        (void) cudaGetLastError();
        *out = nullptr;
        return Status::no(Code::OutOfMemory, std::string(k == MemKind::Device ? "the card has no room for " : "Windows gave no page-locked memory for ") +
                                                 std::to_string(bytes >> 20) + " MB");
    }
    void free(MemKind k, void * p) override {
        if (!p) return;
        here();
        if (k == MemKind::Device) (void) cudaFree(p); else (void) cudaFreeHost(p);
    }
    void * device_alias(void * h) override {
        here();
        void * d = nullptr;
        if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
        return d;
    }

    Status reserve(size_t bytes, Region & r) override {
        here();
        r = Region{};
        if (!i.vmm) {                                               // all of it at once: it can't grow or be lent
            Status s = alloc(MemKind::Device, bytes, &r.base);
            if (s.ok()) r.reserved = r.mapped = bytes;
            return s;
        }
        const size_t n = (bytes + granule - 1) / granule * granule;
        vptr p{};
        if (!n || !vmm().reserve(&p, n)) return Status::no(Code::OutOfMemory, "the card's driver gave no address space for " + std::to_string(n >> 20) + " MB");
        r.base = (void *) p; r.reserved = n; r.granule = granule; r.impl = new Pieces;
        return Status::good();
    }
    bool commit(Region & r, size_t off, size_t bytes) override {
        here();
        if (!r.impl) return off + bytes <= r.reserved;
        if (!bytes) return true;
        if (off % granule || bytes % granule || off + bytes > r.reserved) return false;
        Pieces & ps = *(Pieces *) r.impl;
        std::lock_guard<std::mutex> l(ps.mu);
        auto it = ps.m.lower_bound(off);
        if (it != ps.m.end() && it->first < off + bytes) return false;                          // (part of it is mapped already)
        if (it != ps.m.begin()) { --it; if (it->first + it->second > off) return false; }
        vmem h;
        if (!vmm().create(&h, bytes, i.index)) return false;
        const bool mapped = vmm().map(at(r.base, off), bytes, h);
        vmm().drop(h);                                              // (the mapping keeps the memory; without one this frees it)
        if (!mapped) return false;
        if (!vmm().access(at(r.base, off), bytes, i.index)) { (void) vmm().unmap(at(r.base, off), bytes); return false; }
        ps.m[off] = bytes;
        r.mapped += bytes;
        return true;
    }
    size_t decommit(Region & r, size_t off, size_t bytes) override {
        if (!r.impl) return 0;
        here();
        Pieces & ps = *(Pieces *) r.impl;
        std::lock_guard<std::mutex> l(ps.mu);
        size_t freed = 0;
        for (auto it = ps.m.lower_bound(off); it != ps.m.end() && it->first + it->second <= off + bytes;) {
            if (!vmm().unmap(at(r.base, it->first), it->second)) { ++it; continue; }
            freed += it->second;
            it = ps.m.erase(it);
        }
        r.mapped -= freed;
        return freed;
    }
    Status map(Region & r, size_t upto) override {
        if (!r.impl || upto <= r.mapped) return Status::good();
        upto = std::min((upto + granule - 1) / granule * granule, r.reserved);
        return commit(r, r.mapped, upto - r.mapped) ? Status::good() : Status::no(Code::OutOfMemory, "the card has no room for " + std::to_string((upto - r.mapped) >> 20) + " MB more");
    }
    Status unmap(Region & r, size_t from) override { decommit(r, (from + (granule ? granule - 1 : 0)) / (granule ? granule : 1) * (granule ? granule : 1), r.reserved); return Status::good(); }
    void release(Region & r) override {
        if (r.impl) {
            decommit(r, 0, r.reserved);
            vmm().unreserve(at(r.base, 0), r.reserved);
            delete (Pieces *) r.impl;
        } else free(MemKind::Device, r.base);
        r = Region{};
    }

    Status stream(StreamH & out, bool high) override {
        here();
        return bad(high ? cudaStreamCreateWithPriority((cudaStream_t *) &out.p, cudaStreamNonBlocking, -1) : cudaStreamCreateWithFlags((cudaStream_t *) &out.p, cudaStreamNonBlocking), "a queue on the card");
    }
    void destroy(StreamH s) override { if (s.p) { here(); (void) cudaStreamDestroy((cudaStream_t) s.p); } }
    Status copy(StreamH s, void * dst, const void * src, size_t n) override {
        if (!n) return Status::good();
        here();
        return bad(cudaMemcpyAsync(dst, src, n, copy_any, (cudaStream_t) s.p), "a copy to or from the card");
    }
    Status zero(StreamH s, void * dst, size_t n) override {
        if (!n) return Status::good();
        here();
        return bad(cudaMemsetAsync(dst, 0, n, (cudaStream_t) s.p), "clearing the card's memory");
    }
    Status event(EventH & out) override { here(); return bad(cudaEventCreateWithFlags((cudaEvent_t *) &out.p, cudaEventDisableTiming), "an event on the card"); }
    void destroy(EventH e) override { if (e.p) { here(); (void) cudaEventDestroy((cudaEvent_t) e.p); } }
    Status record(EventH e, StreamH s) override { here(); return bad(cudaEventRecord((cudaEvent_t) e.p, (cudaStream_t) s.p), "marking a queue's place"); }
    Status wait(StreamH s, EventH e) override { here(); return bad(cudaStreamWaitEvent((cudaStream_t) s.p, (cudaEvent_t) e.p, 0), "one queue waiting for another"); }
    Status sync(StreamH s) override { here(); return bad(cudaStreamSynchronize((cudaStream_t) s.p), "waiting for the card"); }
    Status sync(EventH e) override { here(); return bad(cudaEventSynchronize((cudaEvent_t) e.p), "waiting for the card"); }
    bool done(EventH e) override { here(); const cudaError_t r = cudaEventQuery((cudaEvent_t) e.p); if (r == cudaErrorNotReady) (void) cudaGetLastError(); return r == cudaSuccess; }

    Status capture(StreamH s, const std::function<Status()> & launches, GraphH & out) override {
        here();
        out.p = nullptr;
        cudaGraph_t g = nullptr;
        Status r = bad(cudaStreamBeginCapture((cudaStream_t) s.p, cudaStreamCaptureModeRelaxed), "starting a recording");
        if (!r.ok()) return r;
        const Status mine = launches();
        r = bad(cudaStreamEndCapture((cudaStream_t) s.p, &g), "ending a recording");
        if (mine.ok() && r.ok()) r = bad(cudaGraphInstantiateWithFlags((cudaGraphExec_t *) &out.p, g, 0), "making a recording ready");
        if (g) (void) cudaGraphDestroy(g);
        return mine.ok() ? r : mine;
    }
    Status replay(GraphH g, StreamH s) override { here(); return bad(cudaGraphLaunch((cudaGraphExec_t) g.p, (cudaStream_t) s.p), "playing a recording"); }
    void destroy(GraphH g) override { if (g.p) { here(); (void) cudaGraphExecDestroy((cudaGraphExec_t) g.p); } }

private:
#if defined(TLM_HIP)
    static constexpr hipMemcpyKind copy_any = hipMemcpyDefault;
#else
    static constexpr cudaMemcpyKind copy_any = cudaMemcpyDefault;
#endif
    void here() const { (void) cudaSetDevice(i.index); }            // (each thread has a card of its own choosing)
    DeviceInfo i;
    size_t granule = 0;
};

} // namespace

int device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    return n;
}

Status open_backend(int index, Backend ** out) {
    static std::mutex mu;
    static std::vector<std::unique_ptr<GpuBackend>> all;            // one a card, kept while the program runs
    std::lock_guard<std::mutex> l(mu);
    *out = nullptr;
    const int n = device_count();
    if (index < 0 || index >= n) return Status::no(Code::NotSupported, "there is no card " + std::to_string(index) + " (" + std::to_string(n) + " found)");
    if ((int) all.size() < n) all.resize((size_t) n);
    if (!all[(size_t) index]) {
        auto b = std::make_unique<GpuBackend>();
        Status s = b->open(index);
        if (!s.ok()) return s;
        all[(size_t) index] = std::move(b);
    }
    *out = all[(size_t) index].get();
    return Status::good();
}

} // namespace tlm
