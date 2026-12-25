// See card_dev.h. ggml's names and tables are filled in here so that its scheduler can still use the card for the models that aren't moved.
#include "card_dev.h"
#include "card_mem.h"
#include "ggml-backend-impl.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#if defined(TIERLM_Q4X_ENGINE) && defined(GGML_BACKEND_DL) && defined(_WIN32)
#define TIERLM_CARD_DEV 1
#include "tlm/backend.h"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace tierlm {

#if defined(TIERLM_CARD_DEV)
namespace {

tlm::Backend* g_b = nullptr;                                             // the one card (set once, before it is registered)
std::string g_desc;
ggml_backend_device g_dev = {};
ggml_backend_reg g_reg = {};
ggml_backend_buffer_type g_vram = {}, g_pinned = {};
constexpr const char* kName = "CUDA0";

// (a queue or a copy that fails means the card is lost: stop with its message, as ggml does)
void must(const tlm::Status& s) { if (!s.ok()) GGML_ABORT("the card: %s", s.why.c_str()); }

// ---- ggml's own card code, only for its graphs ----
std::atomic<ggml_backend_dev_t> g_theirs{nullptr};
ggml_backend_dev_t theirs(const char* why) {
    if (ggml_backend_dev_t d = g_theirs.load(std::memory_order_acquire)) return d;
    static std::mutex mu;
    static bool failed = false;
    std::lock_guard<std::mutex> l(mu);
    if (ggml_backend_dev_t d = g_theirs.load(std::memory_order_acquire)) return d;
    if (failed) return nullptr;
    failed = true;
    wchar_t buf[32768];
    std::wstring p(buf, GetModuleFileNameW(nullptr, buf, 32768));
    p = p.substr(0, p.find_last_of(L"\\/") + 1) + L"ggml-cuda.dll";
    HMODULE h = LoadLibraryW(p.c_str());
    auto init = h ? (ggml_backend_reg_t (*)())(void*)GetProcAddress(h, "ggml_backend_init") : nullptr;
    ggml_backend_reg_t r = init ? init() : nullptr;
    if (!r || r->api_version != GGML_BACKEND_API_VERSION || r->iface.get_device_count(r) != 1) {
        std::fprintf(stderr, "error: this step needs ggml's card code (%s), and ggml-cuda.dll can't be used\n", why);
        return nullptr;
    }
    std::fprintf(stderr, "ggml's card code loaded, needed for: %s\n", why);
    failed = false;
    g_theirs.store(r->iface.get_device(r, 0), std::memory_order_release);
    return g_theirs.load();
}

// ---- a queue on the card ("backend") ----
struct Queue {
    tlm::StreamH q;
    std::atomic<bool> busy{false};                                       // something was queued since the last wait
    ggml_backend_t real = nullptr;                                       // ggml's, once one of its graphs ran here: everything goes through its queue then
};
Queue& of(ggml_backend_t b) { return *(Queue*)b->context; }
ggml_backend_t real_of(ggml_backend_t b, const char* why) {
    Queue& k = of(b);
    if (!k.real)
        if (ggml_backend_dev_t d = theirs(why)) {
            if (k.busy.exchange(false)) must(g_b->sync(k.q));            // (what was queued here comes first)
            k.real = d->iface.init_backend(d, nullptr);
        }
    return k.real;
}
void b_free(ggml_backend_t b) {
    Queue* k = &of(b);
    if (k->real) k->real->iface.free(k->real);
    must(g_b->sync(k->q));
    g_b->destroy(k->q);
    delete k; delete b;
}
// (ggml's queue takes only tensors in its own memory type: a stand-in that says so, with the same address)
struct AsTheirs {
    ggml_backend_buffer buf = {};
    ggml_tensor t;
    AsTheirs(ggml_backend_t real, const ggml_tensor* x) : t(*x) {
        buf.buft = real->device->iface.get_buffer_type(real->device);
        t.view_src = nullptr; t.buffer = &buf;
    }
};
void b_set(ggml_backend_t b, ggml_tensor* t, const void* d, size_t off, size_t n) {
    Queue& k = of(b);
    if (k.real) { AsTheirs a(k.real, t); k.real->iface.set_tensor_async(k.real, &a.t, d, off, n); return; }
    k.busy = true;
    must(g_b->copy(k.q, (char*)t->data + off, d, n));
}
void b_get(ggml_backend_t b, const ggml_tensor* t, void* d, size_t off, size_t n) {
    Queue& k = of(b);
    if (k.real) { AsTheirs a(k.real, t); k.real->iface.get_tensor_async(k.real, &a.t, d, off, n); return; }
    k.busy = true;
    must(g_b->copy(k.q, d, (const char*)t->data + off, n));
}
void b_sync(ggml_backend_t b) {
    Queue& k = of(b);
    if (k.real) { k.real->iface.synchronize(k.real); return; }
    if (k.busy.exchange(false)) must(g_b->sync(k.q));
}
ggml_status b_compute(ggml_backend_t b, ggml_cgraph* g) {
    ggml_backend_t r = real_of(b, "a graph");
    return r ? r->iface.graph_compute(r, g) : GGML_STATUS_FAILED;
}
void b_optimize(ggml_backend_t b, ggml_cgraph* g, ggml_backend_graph_optimize_params* p) {
    ggml_backend_t r = real_of(b, "planning a graph");
    if (r && r->iface.graph_optimize) r->iface.graph_optimize(r, g, p);
}
// (an event is the same thing in both: the card's own handle)
void b_record(ggml_backend_t b, ggml_backend_event_t e) {
    Queue& k = of(b);
    if (k.real) k.real->iface.event_record(k.real, e); else must(g_b->record(tlm::EventH{e->context}, k.q));
}
void b_wait(ggml_backend_t b, ggml_backend_event_t e) {
    Queue& k = of(b);
    if (k.real) { k.real->iface.event_wait(k.real, e); return; }
    k.busy = true;
    must(g_b->wait(k.q, tlm::EventH{e->context}));
}
ggml_guid_t guid() { static ggml_guid g = {0x74, 0x69, 0x65, 0x72, 0x6c, 0x6d, 0x2d, 0x63, 0x61, 0x72, 0x64, 0x31, 0x5e, 0x0b, 0xa2, 0x91}; return &g; }
ggml_backend_t d_init(ggml_backend_dev_t dev, const char*) {
    static const ggml_backend_i face = [] {
        ggml_backend_i f = {};
        f.get_name = [](ggml_backend_t) { return kName; };
        f.free = b_free;
        f.set_tensor_async = b_set; f.get_tensor_async = b_get;
        f.synchronize = b_sync;                                          // (no cpy_tensor_async: ggml then waits and copies through the memory's own code)
        f.graph_compute = b_compute; f.graph_optimize = b_optimize;
        f.event_record = b_record; f.event_wait = b_wait;
        return f;
    }();
    auto* k = new Queue;
    if (!g_b->stream(k->q).ok()) { delete k; return nullptr; }
    return new ggml_backend{guid(), face, dev, k};
}

// ---- its memory types; the memory itself is card_mem.cpp's ----
size_t vram_size(ggml_backend_buffer_type_t, const ggml_tensor* t) {
    if (t->op == GGML_OP_FLASH_ATTN_EXT)                                 // (its scratch room is part of its output: ggml's kernels know how much)
        if (ggml_backend_dev_t d = theirs("the size of an attention step")) return ggml_backend_buft_get_alloc_size(d->iface.get_buffer_type(d), t);
    size_t n = ggml_nbytes(t);                                           // (rows of 4-bit and other packed numbers: whole blocks of 512, as the kernels read them)
    if (ggml_is_quantized(t->type) && t->ne[0] % 512) n += ggml_row_size(t->type, 512 - t->ne[0] % 512);
    return n;
}

void d_props(ggml_backend_dev_t d, ggml_backend_dev_props* p) {
    *p = {};
    p->name = kName; p->description = g_desc.c_str(); p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
    card_room(d, &p->memory_free, &p->memory_total);
    p->caps.async = p->caps.host_buffer = p->caps.events = p->caps.mmap_support = true;
}
void* mail_alloc(size_t n) {
    void* p = nullptr;
    if (!g_b->alloc(tlm::MemKind::Mapped, n, &p).ok()) return nullptr;
    std::memset(p, 0, n);
    return p;
}
void mail_free(void* p) { g_b->free(tlm::MemKind::Mapped, p); }
void trim(ggml_backend_t b) {                                            // (scratch room that ggml's graphs left behind)
    if (!b || b->device != &g_dev || !of(b).real) return;
    ggml_backend_reg_t r = of(b).real->device->reg;
    if (auto f = (void (*)(ggml_backend_t))r->iface.get_proc_address(r, "ggml_backend_cuda_trim_pools")) f(of(b).real);
}
void* proc(ggml_backend_reg_t, const char* n) {
    if (!std::strcmp(n, "ggml_backend_moe_mailbox_alloc")) return (void*)mail_alloc;
    if (!std::strcmp(n, "ggml_backend_moe_mailbox_free")) return (void*)mail_free;
    if (!std::strcmp(n, "ggml_backend_cuda_trim_pools")) return (void*)trim;
    return nullptr;
}

bool is0(const char* k) { const char* e = std::getenv(k); return e && !std::strcmp(e, "0"); }

bool set_up() {
    // (ggml's memory code hands out ggml's own type: with any of it switched back on, the card is ggml's too)
    for (const char* k : {"TIERLM_OWN_DEV", "TIERLM_OWN_MEM", "TIERLM_OWN_VRAM", "TIERLM_OWN_PIN", "TIERLM_OWN_ROOM"}) if (is0(k)) return false;
    for (const char* k : {"GGML_CUDA_DEVICES", "GGML_CUDA_ENABLE_UNIFIED_MEMORY", "GGML_CUDA_NO_PINNED"}) if (std::getenv(k)) return false;
    if (tlm::device_count() != 1 || !tlm::open_backend(0, &g_b).ok()) return false;
    const tlm::DeviceInfo& i = g_b->info();
    if (i.vendor != tlm::Vendor::Nvidia || i.integrated || !i.vmm) return false;
    g_desc = i.name;

    ggml_backend_device_i& d = g_dev.iface;
    d.get_name = [](ggml_backend_dev_t) { return kName; };
    d.get_description = [](ggml_backend_dev_t) { return g_desc.c_str(); };
    d.get_memory = [](ggml_backend_dev_t v, size_t* f, size_t* t) {     // (card_room comes back here when the card doesn't answer: 0, 0 then)
        static thread_local bool asked = false;
        *f = *t = 0;
        if (asked) return;
        asked = true; card_room(v, f, t); asked = false;
    };
    d.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    d.get_props = d_props;
    d.init_backend = d_init;
    d.get_buffer_type = [](ggml_backend_dev_t) { return &g_vram; };
    d.get_host_buffer_type = [](ggml_backend_dev_t) { return &g_pinned; };
    d.supports_op = [](ggml_backend_dev_t, const ggml_tensor* t) { ggml_backend_dev_t r = theirs("which steps the card can do"); return r && r->iface.supports_op(r, t); };
    d.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == &g_vram; };
    d.offload_op = [](ggml_backend_dev_t, const ggml_tensor* t) { ggml_backend_dev_t r = theirs("which steps the card can do"); return r && r->iface.offload_op(r, t); };
    d.event_new = [](ggml_backend_dev_t v) -> ggml_backend_event_t {
        tlm::EventH e;
        return g_b->event(e).ok() ? new ggml_backend_event{v, e.p} : nullptr;
    };
    d.event_free = [](ggml_backend_dev_t, ggml_backend_event_t e) { g_b->destroy(tlm::EventH{e->context}); delete e; };
    d.event_synchronize = [](ggml_backend_dev_t, ggml_backend_event_t e) { must(g_b->sync(tlm::EventH{e->context})); };
    g_dev.reg = &g_reg;

    g_vram.iface.get_name = [](ggml_backend_buffer_type_t) { return kName; };
    g_vram.iface.alloc_buffer = card_alloc_raw;
    g_vram.iface.get_alignment = [](ggml_backend_buffer_type_t) { return (size_t)128; };
    g_vram.iface.get_alloc_size = vram_size;
    g_vram.device = &g_dev;
    g_pinned.iface.get_name = [](ggml_backend_buffer_type_t) { return "CUDA_Host"; };
    g_pinned.iface.alloc_buffer = [](ggml_backend_buffer_type_t b, size_t n) {
        ggml_backend_buffer_t r = card_alloc_raw(b, n);
        return r ? r : ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), n);   // (ordinary RAM when Windows gives no pinned memory)
    };
    g_pinned.iface.get_alignment = ggml_backend_cpu_buffer_type()->iface.get_alignment;
    g_pinned.iface.is_host = [](ggml_backend_buffer_type_t) { return true; };
    g_pinned.device = &g_dev;

    g_reg.api_version = GGML_BACKEND_API_VERSION;
    g_reg.iface.get_name = [](ggml_backend_reg_t) { return "CUDA"; };
    g_reg.iface.get_device_count = [](ggml_backend_reg_t) { return (size_t)1; };
    g_reg.iface.get_device = [](ggml_backend_reg_t, size_t) { return &g_dev; };
    g_reg.iface.get_proc_address = proc;
    std::fprintf(stderr, "graphics card: %s, found and started by our own code\n", g_desc.c_str());
    return true;
}
} // namespace

ggml_backend_reg* card_reg() { static const bool ok = set_up(); return ok ? &g_reg : nullptr; }
bool ggml_card_loaded() { return g_theirs.load() != nullptr; }
#else
ggml_backend_reg* card_reg() { return nullptr; }
bool ggml_card_loaded() { return false; }
#endif

} // namespace tierlm
