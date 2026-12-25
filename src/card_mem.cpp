// See card_mem.h. While ggml's graphs still read some of these tensors, a range is handed out as a ggml buffer of the card's own type; the
// memory under it, its copies and its release are ours.
#include "card_mem.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#if defined(TIERLM_Q4X_ENGINE)
#include "tlm/backend.h"
#endif

namespace tierlm {

#if defined(TIERLM_Q4X_ENGINE)
namespace {

struct Range { tlm::Backend* b = nullptr; tlm::StreamH q; tlm::Region r; };
Range& of(ggml_backend_buffer_t buf) { return *(Range*)buf->context; }

// (a copy that fails means the card is lost: stop with its message, as ggml does)
void must(const tlm::Status& s) { if (!s.ok()) GGML_ABORT("the card's memory: %s", s.why.c_str()); }

// One queue a card for these copies, kept while the program runs. Never the default queue: work there doesn't wait for ours.
bool open_card(int dev, tlm::Backend** b, tlm::StreamH* q) {
    static std::mutex mu;
    static std::vector<tlm::StreamH> qs;
    std::lock_guard<std::mutex> l(mu);
    if (dev < 0 || !tlm::open_backend(dev, b).ok()) return false;
    if ((int)qs.size() <= dev) qs.resize((size_t)dev + 1);
    if (!qs[(size_t)dev].p && !(*b)->stream(qs[(size_t)dev]).ok()) { qs[(size_t)dev].p = nullptr; return false; }
    *q = qs[(size_t)dev];
    return true;
}

void r_free(ggml_backend_buffer_t buf) { Range* r = &of(buf); r->b->release(r->r); delete r; }
void* r_base(ggml_backend_buffer_t buf) { return of(buf).r.base; }
void copy(Range& r, void* dst, const void* src, size_t n) { must(r.b->copy(r.q, dst, src, n)); must(r.b->sync(r.q)); }
void r_memset(ggml_backend_buffer_t buf, ggml_tensor* t, uint8_t v, size_t off, size_t n) {
    Range& r = of(buf);
    if (v == 0) { must(r.b->zero(r.q, (char*)t->data + off, n)); must(r.b->sync(r.q)); return; }
    const std::vector<uint8_t> a(n, v);
    copy(r, (char*)t->data + off, a.data(), n);
}
void r_set(ggml_backend_buffer_t buf, ggml_tensor* t, const void* d, size_t off, size_t n) { copy(of(buf), (char*)t->data + off, d, n); }
void r_get(ggml_backend_buffer_t buf, const ggml_tensor* t, void* d, size_t off, size_t n) { copy(of(buf), d, (const char*)t->data + off, n); }
bool r_cpy(ggml_backend_buffer_t buf, const ggml_tensor* src, ggml_tensor* dst) {
    ggml_backend_buffer_t from = src->view_src ? src->view_src->buffer : src->buffer;
    if (!from || from->buft != buf->buft) return false;                  // (another card or RAM: the caller goes through RAM)
    copy(of(buf), dst->data, src->data, ggml_nbytes(src));
    return true;
}
// (only what is mapped can be written, and only the owner knows which parts: it clears them with memset)
void r_clear(ggml_backend_buffer_t, uint8_t) { GGML_ABORT("a mapped range is cleared piece by piece"); }

const ggml_backend_buffer_i kIface = { r_free, r_base, nullptr, r_memset, r_set, r_get, nullptr, nullptr, r_cpy, r_clear, nullptr };

ggml_backend_buffer_t own_alloc_on(int dev, size_t bytes, ggml_backend_buffer_type_t buft) {
    Range* r = new Range;
    if (!bytes || !open_card(dev, &r->b, &r->q) || !r->b->info().vmm || !r->b->reserve(bytes, r->r).ok()) { delete r; return nullptr; }
    return ggml_backend_buffer_init(buft, kIface, r, r->r.reserved);
}
std::vector<ggml_backend_buffer_type_t> g_buft;                          // (by card: set by card_mem before anyone can ask for a range)
std::mutex g_mu;
ggml_backend_buffer_t own_alloc(int dev, size_t bytes) {
    ggml_backend_buffer_type_t t = nullptr;
    { std::lock_guard<std::mutex> l(g_mu); if (dev >= 0 && dev < (int)g_buft.size()) t = g_buft[(size_t)dev]; }
    return t ? own_alloc_on(dev, bytes, t) : nullptr;
}
bool own_commit(ggml_backend_buffer_t buf, size_t off, size_t n) { return buf && n && of(buf).b->commit(of(buf).r, off, n); }
size_t own_decommit(ggml_backend_buffer_t buf, size_t off, size_t n) { return buf ? of(buf).b->decommit(of(buf).r, off, n) : 0; }

bool want_own(tlm::Vendor v) {
    static const char* const e = std::getenv("TIERLM_OWN_MEM");          // (once a run: a range made by one code can't be mapped by the other)
    if (e) return std::strcmp(e, "0") != 0;
    return v == tlm::Vendor::Nvidia;
}

// ---- ordinary memory: all of it there from the start ----
void p_free(ggml_backend_buffer_t buf) { Range* r = &of(buf); r->b->free(tlm::MemKind::Device, r->r.base); delete r; }
// (a quantized matrix's last row is padded to a multiple of 512 numbers: the padding zeroed, or it could hold NaNs)
ggml_status p_init(ggml_backend_buffer_t buf, ggml_tensor* t) {
    if (t->view_src || !ggml_is_quantized(t->type) || buf->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE) return GGML_STATUS_SUCCESS;
    const size_t n = ggml_nbytes(t), full = ggml_backend_buft_get_alloc_size(buf->buft, t);
    if (full > n) { Range& r = of(buf); must(r.b->zero(r.q, (char*)t->data + n, full - n)); must(r.b->sync(r.q)); }
    return GGML_STATUS_SUCCESS;
}
void p_clear(ggml_backend_buffer_t buf, uint8_t v) {
    Range& r = of(buf);
    if (v != 0) GGML_ABORT("the card's memory is only ever cleared to zero");
    must(r.b->zero(r.q, r.r.base, r.r.reserved)); must(r.b->sync(r.q));
}
const ggml_backend_buffer_i kPlain = { p_free, r_base, p_init, r_memset, r_set, r_get, nullptr, nullptr, r_cpy, p_clear, nullptr };

// The number of the card whose own memory buft is (pinned: whose page-locked RAM), or -1 (ordinary RAM, Vulkan, made-up cards)
int card_of(ggml_backend_buffer_type_t buft, bool pinned = false) {
    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_buft_is_host(buft) != pinned) return -1;
    if ((pinned ? ggml_backend_dev_host_buffer_type(dev) : ggml_backend_dev_buffer_type(dev)) != buft) return -1;
    if (std::getenv("GGML_CUDA_DEVICES") || std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY")) return -1;
    const char* dn = ggml_backend_dev_name(dev);
    for (const char* p : {"CUDA", "ROCm"}) if (!std::strncmp(dn, p, 4) && dn[4] >= '0' && dn[4] <= '9') return std::atoi(dn + 4);
    return -1;
}
ggml_backend_buffer_t plain_alloc(ggml_backend_buffer_type_t buft, size_t bytes) {
    static const bool off = std::getenv("TIERLM_OWN_VRAM") && !std::strcmp(std::getenv("TIERLM_OWN_VRAM"), "0");
    const int dev = off || !bytes ? -1 : card_of(buft);
    Range* r = new Range;
    if (dev < 0 || !open_card(dev, &r->b, &r->q) || !want_own(r->b->info().vendor) || !r->b->alloc(tlm::MemKind::Device, bytes, &r->r.base).ok()) { delete r; return nullptr; }
    r->r.reserved = r->r.mapped = bytes;
    static bool told = false;
    if (!told) { told = true; std::fprintf(stderr, "card memory for weights and context: our own code\n"); }
    return ggml_backend_buffer_init(buft, kPlain, r, bytes);
}

// ---- pinned (page-locked) RAM: the processor reads and writes it as any RAM, the card copies from it at the link's speed ----
void h_free(ggml_backend_buffer_t buf) { Range* r = &of(buf); r->b->free(tlm::MemKind::Pinned, r->r.base); delete r; }
void h_memset(ggml_backend_buffer_t, ggml_tensor* t, uint8_t v, size_t off, size_t n) { std::memset((char*)t->data + off, v, n); }
void h_set(ggml_backend_buffer_t, ggml_tensor* t, const void* d, size_t off, size_t n) { std::memcpy((char*)t->data + off, d, n); }
void h_get(ggml_backend_buffer_t, const ggml_tensor* t, void* d, size_t off, size_t n) { std::memcpy(d, (const char*)t->data + off, n); }
bool h_cpy(ggml_backend_buffer_t, const ggml_tensor* src, ggml_tensor* dst) {
    if (!ggml_backend_buffer_is_host(src->buffer)) return false;         // (from a card: its own buffer copies it out)
    std::memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;
}
void h_clear(ggml_backend_buffer_t buf, uint8_t v) { std::memset(of(buf).r.base, v, of(buf).r.reserved); }
const ggml_backend_buffer_i kPinned = { h_free, r_base, nullptr, h_memset, h_set, h_get, nullptr, nullptr, h_cpy, h_clear, nullptr };

ggml_backend_buffer_t pin_own(ggml_backend_buffer_type_t buft, size_t bytes) {
    static const bool off = (std::getenv("TIERLM_OWN_PIN") && !std::strcmp(std::getenv("TIERLM_OWN_PIN"), "0")) || std::getenv("GGML_CUDA_NO_PINNED");
    const int dev = off || !bytes ? -1 : card_of(buft, true);
    if (dev < 0) return nullptr;
    Range* r = new Range;
    if (!open_card(dev, &r->b, &r->q) || !want_own(r->b->info().vendor) || !r->b->alloc(tlm::MemKind::Pinned, bytes, &r->r.base).ok()) { delete r; return nullptr; }
    r->r.reserved = r->r.mapped = bytes;
    static bool told = false;
    if (!told) { told = true; std::fprintf(stderr, "pinned RAM: our own code\n"); }
    return ggml_backend_buffer_init(buft, kPinned, r, bytes);
}

} // namespace
#endif

ggml_backend_buffer_t card_alloc_n(ggml_backend_buffer_type_t buft, ggml_tensor** ts, int n, bool one_card) {
#if defined(TIERLM_Q4X_ENGINE)
    const size_t al = ggml_backend_buft_get_alignment(buft);
    size_t need = 0;
    for (int i = 0; i < n; ++i) if (!ts[i]->data && !ts[i]->view_src) need += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, ts[i]), al);
    ggml_backend_buffer_t b = one_card ? plain_alloc(buft, need) : nullptr;
    if (!b && one_card) b = pin_own(buft, need);                         // (buft is one or the other)
    if (b) {
        ggml_tallocr ta = ggml_tallocr_new(b);
        bool ok = true;
        for (int i = 0; i < n && ok; ++i) {
            ggml_tensor* t = ts[i];
            if (!t->data && !t->view_src) ok = ggml_tallocr_alloc(&ta, t) == GGML_STATUS_SUCCESS;
            else if (t->view_src && !t->buffer) ok = ggml_backend_view_init(t) == GGML_STATUS_SUCCESS;
        }
        if (ok) return b;
        GGML_ABORT("our memory: a tensor didn't fit where it was counted");
    }
#else
    (void)one_card;
#endif
    return ggml_backend_buft_alloc_buffer_n(buft, ts, n);
}
ggml_backend_buffer_t pin_alloc(ggml_backend_buffer_type_t host, size_t bytes) {
#if defined(TIERLM_Q4X_ENGINE)
    if (ggml_backend_buffer_t b = pin_own(host, bytes)) return b;
#endif
    return ggml_backend_buft_alloc_buffer(host, bytes);                  // (ordinary RAM when Windows gives no pinned memory)
}
ggml_backend_buffer_t card_alloc_raw(ggml_backend_buffer_type_t buft, size_t bytes) {
#if defined(TIERLM_Q4X_ENGINE)
    ggml_backend_buffer_t b = plain_alloc(buft, bytes);
    return b ? b : pin_own(buft, bytes);
#else
    (void)buft; (void)bytes;
    return nullptr;
#endif
}
ggml_backend_buffer_t card_alloc_ctx(ggml_context* ctx, ggml_backend_buffer_type_t buft, bool one_card) {
    std::vector<ggml_tensor*> ts;
    for (ggml_tensor* t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) ts.push_back(t);
    return card_alloc_n(buft, ts.data(), (int)ts.size(), one_card);
}

bool card_copy_many(const std::vector<std::pair<const ggml_tensor*, ggml_tensor*>>& cp) {
#if defined(TIERLM_Q4X_ENGINE)
    Range* first = nullptr;
    for (const auto& [src, dst] : cp)
        for (const ggml_tensor* t : {src, (const ggml_tensor*)dst}) {
            ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
            if (!b || (b->iface.free_buffer != p_free && b->iface.free_buffer != r_free)) return false;
            if (!first) first = &of(b);
            else if (of(b).b != first->b) return false;
        }
    if (!first) return cp.empty();
    for (const auto& [src, dst] : cp) must(first->b->copy(first->q, dst->data, src->data, ggml_nbytes(src)));
    must(first->b->sync(first->q));
    return true;
#else
    (void)cp;
    return false;
#endif
}

void card_room(ggml_backend_dev_t dev, size_t* free, size_t* total) {
    *free = *total = 0;
    if (!dev) return;
#if defined(TIERLM_Q4X_ENGINE) && defined(_WIN32)                          // (Linux: cards that share the PC's RAM are counted by ggml's code)
    static const bool off = std::getenv("TIERLM_OWN_ROOM") && !std::strcmp(std::getenv("TIERLM_OWN_ROOM"), "0");
    const int n = off || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ? -1 : card_of(ggml_backend_dev_buffer_type(dev));
    tlm::Backend* b = nullptr;
    tlm::StreamH q;
    if (n >= 0 && open_card(n, &b, &q) && want_own(b->info().vendor)) {
        static std::mutex mu;                                            // (the server asks too, while a reply is written)
        std::lock_guard<std::mutex> l(mu);
        if (b->refresh().ok()) { *free = b->info().vram_free; *total = b->info().vram_total; return; }
    }
#endif
    ggml_backend_dev_memory(dev, free, total);
}

bool one_gpu() {
    int n = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) n += ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
    return n == 1;
}

CardMem card_mem(ggml_backend_t gpu) {
    CardMem m;
    ggml_backend_dev_t dev = gpu ? ggml_backend_get_device(gpu) : nullptr;
    if (!dev) return m;
    const char* dn = ggml_backend_dev_name(dev);                         // ("CUDA0": the card's number is at the end)
    const char* digits = dn + std::strlen(dn);
    while (digits > dn && digits[-1] >= '0' && digits[-1] <= '9') --digits;
    m.dev = *digits ? std::atoi(digits) : 0;
#if defined(TIERLM_Q4X_ENGINE)
    // (GGML_CUDA_DEVICES makes up cards whose numbers aren't the real ones: ggml's code then)
    tlm::Backend* b = nullptr;
    tlm::StreamH q;
    if (!std::getenv("GGML_CUDA_DEVICES") && open_card(m.dev, &b, &q) && want_own(b->info().vendor) && b->info().vmm) {
        tlm::Region probe;                                               // (the mapping unit, from the smallest range there is)
        if (b->reserve(1, probe).ok()) {
            m.granule = probe.granule;
            b->release(probe);
        }
        if (m.granule) {
            { std::lock_guard<std::mutex> l(g_mu); if ((int)g_buft.size() <= m.dev) g_buft.resize((size_t)m.dev + 1); g_buft[(size_t)m.dev] = ggml_backend_get_default_buffer_type(gpu); }
            m.own = true; m.alloc = own_alloc; m.commit = own_commit; m.decommit = own_decommit;
            return m;
        }
    }
#endif
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return m;
    auto gran = (size_t (*)(int))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_granularity");
    m.alloc = (ggml_backend_buffer_t (*)(int, size_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_alloc");
    m.commit = (bool (*)(ggml_backend_buffer_t, size_t, size_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_commit");
    m.decommit = (size_t (*)(ggml_backend_buffer_t, size_t, size_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_decommit");
    if (gran && m.alloc && m.commit && m.decommit) m.granule = gran(m.dev);
    return m;
}

} // namespace tierlm
