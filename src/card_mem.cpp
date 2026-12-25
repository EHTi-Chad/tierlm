// See card_mem.h. While ggml's graphs still read some of these tensors, a range is handed out as a ggml buffer of the card's own type; the
// memory under it, its copies and its release are ours.
#include "card_mem.h"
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

} // namespace
#endif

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
