// See tmem.h.
#include "tmem.h"
#include "backends.h"
#include "core/gguf_types.h"
#include "cpu/cpu.h"
#include "quant.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <malloc.h>
#else
#include <unistd.h>
#endif

namespace tierlm::tmem {
namespace {

// (a mistake of the program's own, or a card that is lost: nothing after it can be trusted)
[[noreturn]] void stop(const char* what, const char* of = "") {
    std::fprintf(stderr, "error: memory: %s%s%s\n", what, *of ? ": " : "", of);
    std::fflush(stderr);
    std::abort();
}
#define NEED(x) do { if (!(x)) stop("this should be true", #x); } while (0)
void must(const tlm::Status& s) { if (!s.ok()) stop("the card", s.why.c_str()); }

struct Type { int64_t blk = 0; size_t bytes = 0; bool packed = false; char name[16] = {}; };
const Type& type(NumType t) {
    static const Type* const all = [] {
        static Type v[NT_COUNT];
        for (int i = 0; i < NT_COUNT; ++i) {
            if (const tlm::GgufTypeRow* r = tlm::gguf_type(i)) {
                v[i].blk = r->blk; v[i].bytes = (size_t)r->bytes; v[i].packed = r->quant;
                std::snprintf(v[i].name, sizeof v[i].name, "%s", r->name);
                for (char* c = v[i].name; *c; ++c) if (*c != 'K') *c = (char)std::tolower((unsigned char)*c);   // (q4_K, iq3_xxs, f16)
            } else std::snprintf(v[i].name, sizeof v[i].name, "none");   // (retired: in no file)
        }
        return v;
    }();
    NEED((int)t >= 0 && t < NT_COUNT);
    return all[t];
}

Place place_of(const Tensor* t) { return t->view_src ? t->view_src->buffer : t->buffer; }
bool on_card(Place p) { return p->kind->of == MemOf::Card; }

void* ram_new(size_t n) {
#if defined(_WIN32)
    return _aligned_malloc(n, 64);
#else
    void* p = nullptr;
    return posix_memalign(&p, 64, n) == 0 ? p : nullptr;
#endif
}
void ram_free(void* p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
// the page-locked pieces handed out (host_locked)
std::mutex g_locked_mu;
std::vector<std::pair<const char*, size_t>> g_locked;
void locked_note(void* p, size_t n, bool add) {
    std::lock_guard<std::mutex> g(g_locked_mu);
    if (add) { g_locked.push_back({(const char*)p, n}); return; }
    for (size_t i = 0; i < g_locked.size(); ++i) if (g_locked[i].first == (const char*)p) { g_locked.erase(g_locked.begin() + (ptrdiff_t)i); return; }
}
const MemKind g_ram{MemOf::Ram, "CPU", 32, nullptr}, g_over{MemOf::Over, "CPU_Mapped", 32, nullptr};

// a copy to, from or on the card, done when this returns
void card_copy(Device* d, void* to, const void* from, size_t n) { must(d->card->copy(d->copies, to, from, n)); must(d->card->sync(d->copies)); }
void card_zero(Device* d, void* at, size_t n) { must(d->card->zero(d->copies, at, n)); must(d->card->sync(d->copies)); }

// ---- a row as floats ----
// (plain loops over groups that share a scale, so the compiler can do many numbers at once; the arithmetic in the file format's own order)
void u_q4k(const uint8_t* b, float* o) {
    const float d = tlm::h2f(tlm::rd16(b)), m = tlm::h2f(tlm::rd16(b + 2));
    for (int u = 0; u < 8; ++u, o += 32) {
        int sc, mn;
        tlm::k4_scale_min(u, b + 4, sc, mn);
        const float ds = d * (float)sc, ms = m * (float)mn;
        const uint8_t* q = b + 16 + 32 * (u / 2);
        const int sh = 4 * (u & 1);
        for (int i = 0; i < 32; ++i) o[i] = ds * (float)(q[i] >> sh & 15) - ms;
    }
}
void u_q5k(const uint8_t* b, float* o) {
    const float d = tlm::h2f(tlm::rd16(b)), m = tlm::h2f(tlm::rd16(b + 2));
    for (int u = 0; u < 8; ++u, o += 32) {
        int sc, mn;
        tlm::k4_scale_min(u, b + 4, sc, mn);
        const float ds = d * (float)sc, ms = m * (float)mn;
        const uint8_t *q = b + 48 + 32 * (u / 2), *h = b + 16;
        const int sh = 4 * (u & 1);
        for (int i = 0; i < 32; ++i) o[i] = ds * (float)((q[i] >> sh & 15) | (h[i] >> u & 1) << 4) - ms;
    }
}
void u_q6k(const uint8_t* b, float* o) {
    const float d = tlm::h2f(tlm::rd16(b + 208));
    for (int g = 0; g < 16; ++g, o += 16) {                              // 16 numbers a scale
        const int n = g / 8, k = g % 8 / 2, at = 16 * (g % 2);
        const uint8_t *l = b + 64 * n + (k & 1) * 32 + at, *h = b + 128 + 32 * n + at;
        const float ds = d * (float)((const int8_t*)b)[192 + g];
        const int sl = 4 * (k >> 1), sh = 2 * k;
        for (int i = 0; i < 16; ++i) o[i] = ds * (float)(((l[i] >> sl & 15) | (h[i] >> sh & 3) << 4) - 32);
    }
}
bool unpack_own(int t, const uint8_t* p, float* o, int64_t n) {
    const tlm::TypeInfo y = tlm::qtype_info(t);
    if (!y.supported || n % y.blk) return false;
    if (tlm::cpu::kernels(tlm::cpu::cpu_level()).f->to_f32(t, p, (int)n, o)) return true;   // the plain types and Q8_0, Q5_0, Q4_0: the processor engine's
    for (int64_t k = 0; k < n; k += y.blk, p += y.bytes, o += y.blk) {
        if (t == tlm::T_Q4_K) u_q4k(p, o);
        else if (t == tlm::T_Q5_K) u_q5k(p, o);
        else if (t == tlm::T_Q6_K) u_q6k(p, o);
        else for (int i = 0; i < y.blk; ++i) o[i] = tlm::deq(t, p, i);
    }
    return true;
}

// ---- the devices of this PC ----
std::vector<Device*> find_devices() {
    std::vector<Device*> v;
    for (int i = 0; i < tlm::device_count(); ++i) {
        tlm::Backend* b = nullptr;
        const tlm::Status s = tlm::open_backend(i, &b);
        if (!s.ok()) { std::fprintf(stderr, "graphics card %d can't be used: %s\n", i, s.why.c_str()); continue; }
        auto* d = new Device;                                            // (kept while the program runs)
        const tlm::DeviceInfo& in = b->info();
        d->type = in.integrated ? DevType::Igpu : DevType::Gpu;
        d->maker = in.vendor == tlm::Vendor::Amd ? "ROCm" : "CUDA";
        d->name = d->maker + std::to_string(i);
        d->about = in.name; d->card = b; d->index = i;
        if (const tlm::Status q = b->stream(d->copies); !q.ok()) { std::fprintf(stderr, "graphics card %d can't be used: %s\n", i, q.why.c_str()); delete d; continue; }
        d->mem = {MemOf::Card, d->name.c_str(), 128, d};
        d->pinned = {MemOf::Pinned, in.vendor == tlm::Vendor::Amd ? "ROCm_Host" : "CUDA_Host", 32, d};
        std::fprintf(stderr, "graphics card: %s (%s)\n", d->about.c_str(), d->name.c_str());
        v.push_back(d);
    }
    auto* c = new Device;
    c->type = DevType::Cpu; c->name = c->maker = "CPU"; c->about = "Processor"; c->mem = g_ram; c->mem.dev = c;
    v.push_back(c);
    return v;
}
const std::vector<Device*>& devs() { static const std::vector<Device*> v = find_devices(); return v; }
bool same_name(const char* a, const char* b) {
    for (; *a && *b; ++a, ++b) if (std::tolower((unsigned char)*a) != std::tolower((unsigned char)*b)) return false;
    return *a == *b;
}

} // namespace

// ---- number types and sizes ----
int64_t type_block(NumType t) { return type(t).blk; }
size_t type_bytes(NumType t) { return type(t).bytes; }
bool type_packed(NumType t) { return type(t).packed; }
const char* type_name(NumType t) { return (int)t >= 0 && t < NT_COUNT ? type(t).name : "none"; }
size_t row_bytes(NumType t, int64_t n) { const Type& y = type(t); NEED(y.blk > 0); return y.bytes * (size_t)n / (size_t)y.blk; }
size_t bytes(const Tensor* t) {                                          // (from the first number to past the last, whatever the steps between rows)
    const Type& y = type(t->type);
    if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] <= 0) return 0;
    size_t b = y.blk == 1 ? y.bytes + (size_t)(t->ne[0] - 1) * t->nb[0] : (size_t)t->ne[0] * t->nb[0] / (size_t)y.blk;
    for (int d = 1; d < 4; ++d) b += (size_t)(t->ne[d] - 1) * t->nb[d];
    return b;
}
int64_t count(const Tensor* t) { return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]; }
int dims(const Tensor* t) { for (int d = 3; d > 0; --d) if (t->ne[d] > 1) return d + 1; return 1; }
bool packed_rows(const Tensor* t) {
    Tensor p;
    shape(p, t->type, 4, t->ne);
    for (int d = 0; d < 4; ++d) if (t->ne[d] > 1 && t->nb[d] != p.nb[d]) return false;
    return true;
}
const char* name(const Tensor* t) { return t->name; }
void shape(Tensor& t, NumType ty, int n_dims, const int64_t* ne) {
    t.type = ty;
    for (int d = 0; d < 4; ++d) t.ne[d] = d < n_dims ? ne[d] : 1;
    t.nb[0] = type(ty).bytes;
    t.nb[1] = row_bytes(ty, t.ne[0]);
    for (int d = 2; d < 4; ++d) t.nb[d] = t.nb[d - 1] * (size_t)t.ne[d - 1];
}
bool unpack(NumType t, const void* from, float* to, int64_t n) { return unpack_own((int)t, (const uint8_t*)from, to, n); }

// ---- kinds ----
Kind ram() { return &g_ram; }
const char* kind_name(Kind k) { return k->name; }
size_t kind_align(Kind k) { return k->align; }
size_t kind_bytes(Kind k, const Tensor* t) {
    size_t n = bytes(t);                                                 // (on a card, rows of packed numbers: whole blocks of 512, as the kernels read them)
    if (k->of == MemOf::Card && type_packed(t->type) && t->ne[0] % 512) n += row_bytes(t->type, 512 - t->ne[0] % 512);
    return n;
}
bool kind_is_host(Kind k) { return k->of != MemOf::Card; }
Device* kind_device(Kind k) { return k->dev; }
Place kind_alloc(Kind k, size_t n) {
    void* p = nullptr;
    if (n) {
        if (k->of == MemOf::Card) { if (!k->dev->card->alloc(tlm::MemKind::Device, n, &p).ok()) return nullptr; }
        else if (k->of == MemOf::Pinned) {
            if (const auto st = k->dev->card->alloc(tlm::MemKind::Pinned, n, &p); !st.ok()) {
                std::fprintf(stderr, "RAM: %.0f MB of page-locked RAM refused (%s): ordinary RAM instead\n", (double)n / 1048576.0, st.why.c_str());
                return kind_alloc(&g_ram, n);
            }
        } else {
            NEED(k->of == MemOf::Ram);
            if (!(p = ram_new(n))) { std::fprintf(stderr, "no RAM for %.0f MB\n", (double)n / 1048576.0); return nullptr; }
        }
    }
    auto* m = new Mem;
    m->kind = k; m->base = p; m->size = n;
    if (k->of == MemOf::Pinned && p) locked_note(p, n, true);
    return m;
}
// Page-locked RAM asked for a part at a time (the RAM experts layer by layer, a RAM pool piece by piece): no plain RAM instead when the PC
// refuses, so the caller can stop asking. TIERLM_TEST_PIN_FAIL_AT=k (tests): the k-th request of the program is refused without being made.
Place kind_alloc_locked(Kind k, size_t n) {
    if (!k || k->of != MemOf::Pinned || !n) return nullptr;
    static std::atomic<int> asked{0};
    static const int fail_at = [] { const char* e = std::getenv("TIERLM_TEST_PIN_FAIL_AT"); return e ? std::atoi(e) : 0; }();
    if (++asked == fail_at) { std::fprintf(stderr, "RAM: page-lock request %d refused (TIERLM_TEST_PIN_FAIL_AT)\n", fail_at); return nullptr; }
    void* p = nullptr;
    if (!k->dev->card->alloc(tlm::MemKind::Pinned, n, &p).ok() || !p) return nullptr;
    auto* m = new Mem;
    m->kind = k; m->base = p; m->size = n;
    locked_note(p, n, true);
    return m;
}
bool host_locked(const void* p, size_t n) {
    std::lock_guard<std::mutex> g(g_locked_mu);
    for (const auto& r : g_locked) if ((const char*)p >= r.first && (const char*)p + n <= r.first + r.second) return true;
    return false;
}

// ---- places ----
Place place_over(void* p, size_t n) {
    NEED((uintptr_t)p % 32 == 0);
    auto* m = new Mem;
    m->kind = &g_over; m->base = p; m->size = n;
    return m;
}
void place_free(Place p) {
    if (!p) return;
    if (p->grows) p->kind->dev->card->release(p->region);
    else if (p->base) switch (p->kind->of) {
        case MemOf::Ram: ram_free(p->base); break;
        case MemOf::Over: break;
        case MemOf::Card: p->kind->dev->card->free(tlm::MemKind::Device, p->base); break;
        case MemOf::Pinned: locked_note(p->base, p->size, false); p->kind->dev->card->free(tlm::MemKind::Pinned, p->base); break;
    }
    delete p;
}
void* place_base(Place p) { return p->base; }
size_t place_size(Place p) { return p->size; }
Kind place_kind(Place p) { return p->kind; }
bool place_is_host(const Mem* p) { return kind_is_host(p->kind); }
const char* place_name(Place p) { return p->kind->name; }
size_t place_bytes(Place p, const Tensor* t) { return kind_bytes(p->kind, t); }
void place_clear(Place p, uint8_t v) {
    if (!p->size) return;
    if (!on_card(p)) { std::memset(p->base, v, p->size); return; }
    NEED(v == 0 && !p->grows);                                           // (only what is mapped can be written, and only its owner knows which parts)
    card_zero(p->kind->dev, p->base, p->size);
}
void fill_place(Place p, Tensor** ts, int n) {
    const size_t al = kind_align(p->kind);
    char* const base = (char*)p->base;
    size_t at = (al - (uintptr_t)base % al) % al;
    for (int i = 0; i < n; ++i) {
        Tensor* t = ts[i];
        if (!t->data && !t->view_src) {
            const size_t need = pad(place_bytes(p, t), al);
            if (at + need > p->size) stop("this didn't fit where it was counted", t->name);
            put(p, t, base + at);
            at += need;
        } else if (t->view_src && !t->buffer) put_view(t);
    }
}
Place place_all(Kind k, Tensor** ts, int n) {
    size_t need = 0;
    for (int i = 0; i < n; ++i) if (!ts[i]->data && !ts[i]->view_src) need += pad(kind_bytes(k, ts[i]), kind_align(k));
    Place p = need ? kind_alloc(k, need) : nullptr;
    if (p) fill_place(p, ts, n);
    return p;
}

// ---- a tensor's numbers ----
bool put(Place p, Tensor* t, void* at) {
    const size_t full = place_bytes(p, t);
    NEED(!t->buffer && !t->data && !t->view_src && (char*)at >= (char*)p->base && (char*)at + full <= (char*)p->base + p->size);
    t->buffer = p; t->data = at;
    // (a packed matrix's last row is padded to a multiple of 512 numbers: the padding zeroed, or it could hold NaNs)
    if (on_card(p) && !p->grows) if (const size_t n = bytes(t); full > n) card_zero(p->kind->dev, (char*)at + n, full - n);
    return true;
}
bool put_view(Tensor* t) {
    NEED(!t->buffer && t->view_src && t->view_src->buffer && t->view_src->data);
    t->buffer = t->view_src->buffer; t->data = (char*)t->view_src->data + t->view_offs;
    return true;
}
void write(Tensor* t, const void* from, size_t off, size_t n) {
    Place p = place_of(t);
    if (!n) return;
    if (!p || !t->data || off + n > bytes(t)) stop("written where it has no memory", t->name);
    if (on_card(p)) card_copy(p->kind->dev, (char*)t->data + off, from, n); else std::memcpy((char*)t->data + off, from, n);
}
void read(const Tensor* t, void* to, size_t off, size_t n) {
    Place p = place_of(t);
    if (!n) return;
    if (!p || !t->data || off + n > bytes(t)) stop("read where it has no memory", t->name);
    if (on_card(p)) card_copy(p->kind->dev, to, (const char*)t->data + off, n); else std::memcpy(to, (const char*)t->data + off, n);
}
void fill(Tensor* t, uint8_t v, size_t off, size_t n) {
    Place p = place_of(t);
    if (!n) return;
    if (!p || !t->data || off + n > bytes(t)) stop("filled where it has no memory", t->name);
    char* const at = (char*)t->data + off;
    if (!on_card(p)) std::memset(at, v, n);
    else if (v == 0) card_zero(p->kind->dev, at, n);
    else { const std::vector<uint8_t> a(n, v); card_copy(p->kind->dev, at, a.data(), n); }
}
void write_async(Queue* b, Tensor* t, const void* from, size_t off, size_t n) {
    if (!b->dev->card) { write(t, from, off, n); return; }
    if (!t->data || off + n > bytes(t)) stop("written where it has no memory", t->name);
    b->busy = true;
    must(b->dev->card->copy(b->q, (char*)t->data + off, from, n));
}
void read_async(Queue* b, const Tensor* t, void* to, size_t off, size_t n) {
    if (!b->dev->card) { read(t, to, off, n); return; }
    if (!t->data || off + n > bytes(t)) stop("read where it has no memory", t->name);
    b->busy = true;
    must(b->dev->card->copy(b->q, to, (const char*)t->data + off, n));
}
void copy_all(const std::vector<std::pair<const Tensor*, Tensor*>>& cp) {
    std::vector<Device*> used;
    for (const auto& [src, dst] : cp) {
        Place a = place_of(src), b = place_of(dst);
        NEED(a && b && bytes(src) == bytes(dst));
        Device* d = on_card(a) ? a->kind->dev : on_card(b) ? b->kind->dev : nullptr;
        if (!d) { std::memcpy(dst->data, src->data, bytes(src)); continue; }
        if (on_card(a) && on_card(b) && a->kind->dev != b->kind->dev) {   // (two cards: through RAM)
            std::vector<uint8_t> v(bytes(src));
            read(src, v.data(), 0, v.size()); write(dst, v.data(), 0, v.size());
            continue;
        }
        must(d->card->copy(d->copies, dst->data, src->data, bytes(src)));
        bool have = false;
        for (Device* o : used) have |= o == d;
        if (!have) used.push_back(d);
    }
    for (Device* d : used) must(d->card->sync(d->copies));
}

// ---- devices, and their queues ----
size_t dev_count() { return devs().size(); }
Device* dev_get(size_t i) { return devs().at(i); }
Device* dev_by_name(const char* name) { for (Device* d : devs()) if (same_name(d->name.c_str(), name)) return d; return nullptr; }
Device* dev_by_type(DevType t) { for (Device* d : devs()) if (d->type == t) return d; return nullptr; }
const char* dev_name(const Device* d) { return d->name.c_str(); }
const char* dev_about(const Device* d) { return d->about.c_str(); }
const char* dev_maker(const Device* d) { return d->maker.c_str(); }
void dev_memory(Device* d, size_t* free, size_t* total) {
    *free = *total = 0;
    if (!d) return;
    if (d->card) {
        static std::mutex mu;                                            // (the server asks too, while a reply is written)
        std::lock_guard<std::mutex> l(mu);
        if (d->card->refresh().ok()) { *free = d->card->info().vram_free; *total = d->card->info().vram_total; }
#if defined(_WIN32)
        // Never more free than Windows' budget for this program less what it holds. Past that budget Windows moves a program's memory off the card
        // without a word, and everything read from there is several times slower. On AMD by default: its driver's free figure is the card less what
        // THIS program holds (ROCm's source, rocclr/device/pal/paldevice.cpp: it asks Windows for the program's usage, never for the budget), so other
        // programs' memory and Windows' own share didn't show, and a load filled the card past its edge (RX 9070 XT, test 5: 15.4 of 15.9 GB held,
        // where Keyhole's notes put the budget at 15.4 to 15.5). NVIDIA's figure counts every program: off there. TIERLM_FREE_WINDOWS=1 or 0: on or off.
        static const char* const fw = std::getenv("TIERLM_FREE_WINDOWS");
        const bool by_windows = fw && (fw[0] == '0' || fw[0] == '1') ? fw[0] == '1' : d->maker == "ROCm" && d->type == DevType::Gpu;
        if (by_windows && *total) {
            long long budget = -1;
            const long long own = process_vram_bytes(d->about, &budget);
            if (own >= 0 && budget > 0 && budget - own < (long long)*free) *free = (size_t)std::max<long long>(0, budget - own);
        }
#endif
        return;
    }
#if defined(_WIN32)
    MEMORYSTATUSEX m; m.dwLength = sizeof m;
    if (GlobalMemoryStatusEx(&m)) { *free = (size_t)m.ullAvailPhys; *total = (size_t)m.ullTotalPhys; }
#else
    const long page = sysconf(_SC_PAGESIZE);
    *total = (size_t)sysconf(_SC_PHYS_PAGES) * (size_t)page;
    *free = (size_t)sysconf(_SC_AVPHYS_PAGES) * (size_t)page;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {                    // (what programs can have: files kept in memory give way)
        char line[128]; unsigned long long kb = 0;
        while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, "MemAvailable: %llu", &kb) == 1) { *free = (size_t)kb << 10; break; }
        std::fclose(f);
    }
#endif
}
DevType dev_type(const Device* d) { return d->type; }
Kind dev_kind(Device* d) { return d->card ? &d->mem : &g_ram; }
Kind dev_host_kind(Device* d) { return d->card ? &d->pinned : nullptr; }

Queue* dev_start(Device* d) {
    auto* b = new Queue;
    b->dev = d;
    if (d->card && !d->card->stream(b->q).ok()) { delete b; return nullptr; }
    return b;
}
const char* queue_name(const Queue* b) { return b ? b->dev->name.c_str() : "none"; }
Device* queue_device(const Queue* b) { return b ? b->dev : nullptr; }
Kind queue_kind(const Queue* b) { return dev_kind(b->dev); }
void queue_wait(Queue* b) { if (b->dev->card && b->busy.exchange(false)) must(b->dev->card->sync(b->q)); }
void queue_free(Queue* b) {
    if (!b) return;
    if (b->dev->card) { must(b->dev->card->sync(b->q)); b->dev->card->destroy(b->q); }
    delete b;
}

} // namespace tierlm::tmem

namespace tierlm {
Tensor* TensorBag::make(NumType t, std::initializer_list<int64_t> ne) {
    all_.emplace_back();
    tmem::shape(all_.back(), t, (int)ne.size(), ne.begin());
    return &all_.back();
}
Tensor* TensorBag::view(Tensor* of, std::initializer_list<int64_t> ne, size_t nb1, size_t off) {
    Tensor* v = make(of->type, ne);
    if (nb1) { v->nb[1] = nb1; for (int d = 2; d < 4; ++d) v->nb[d] = v->nb[d - 1] * (size_t)v->ne[d - 1]; }
    v->view_src = of->view_src ? of->view_src : of;                      // (a view of a view: a part of what that one is a part of)
    v->view_offs = off + of->view_offs;
    std::snprintf(v->name, sizeof v->name, "%.100s (part)", of->name);
    return v;
}
} // namespace tierlm
