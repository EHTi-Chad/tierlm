// See tmem.h.
#include "tmem.h"
#include "ggml-backend-impl.h"
#include "core/gguf_types.h"
#include "cpu/cpu.h"
#include "quant.h"
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace tierlm::tmem {
namespace {

int mode() { static const int m = [] { const char* e = std::getenv("TIERLM_OWN_BUF"); return e ? std::atoi(e) : 1; }(); return m; }
#define THEIRS (mode() == 0)
#define NEED(x) GGML_ASSERT(x)

struct Type { int64_t blk = 0; size_t bytes = 0; bool packed = false; char name[16] = {}; };
const Type& type(ggml_type t) {
    static const Type* const all = [] {
        static Type v[GGML_TYPE_COUNT];
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            if (const tlm::GgufTypeRow* r = tlm::gguf_type(i)) {
                v[i].blk = r->blk; v[i].bytes = (size_t)r->bytes; v[i].packed = r->quant;
                std::snprintf(v[i].name, sizeof v[i].name, "%s", r->name);
                for (char* c = v[i].name; *c; ++c) if (*c != 'K') *c = (char)std::tolower((unsigned char)*c);   // (q4_K, iq3_xxs, f16)
            } else std::snprintf(v[i].name, sizeof v[i].name, "none");   // (retired: in no file)
        }
        if (mode() == 2) {
            int bad = 0;
            for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
                const ggml_type t = (ggml_type)i;
                if (!ggml_blck_size(t)) continue;                        // (retired: in no file)
                const char* n = ggml_type_name(t);
                if (v[i].blk == ggml_blck_size(t) && v[i].bytes == ggml_type_size(t) && v[i].packed == ggml_is_quantized(t) && (!n || !std::strcmp(n, v[i].name))) continue;
                ++bad;
                std::fprintf(stderr, "memory check: type %d: ours %s %lld %zu %d, ggml's %s %lld %zu %d\n", i, v[i].name, (long long)v[i].blk, v[i].bytes, (int)v[i].packed,
                             n ? n : "-", (long long)ggml_blck_size(t), ggml_type_size(t), (int)ggml_is_quantized(t));
            }
            std::fprintf(stderr, "memory check: %d number types, %d not as ggml's\n", (int)GGML_TYPE_COUNT, bad);
        }
        return v;
    }();
    NEED((int)t >= 0 && t < GGML_TYPE_COUNT);
    return all[t];
}
// mode 2: the same as ggml's? Says so at the first difference, and how many were right now and then.
void same(bool ok, const char* what, const char* of) {
    static long long right = 0, wrong = 0;
    ++(ok ? right : wrong);
    if (!ok || right == 100 || right == 10000 || right % 100000 == 0)
        std::fprintf(stderr, "memory check: %lld sizes as ggml's, %lld not%s%s%s%s\n", right, wrong, ok ? "" : ": ", ok ? "" : what, ok ? "" : " of ", ok ? "" : of);
}

Place place_of(const ggml_tensor* t) { return t->view_src ? t->view_src->buffer : t->buffer; }

// ---- RAM ----
void* ram_new(size_t n) {
#if defined(_WIN32)
    return _aligned_malloc(n, 64);
#else
    void* p = nullptr;
    return posix_memalign(&p, 64, n) == 0 ? p : nullptr;
#endif
}
void r_free(Place p) {
#if defined(_WIN32)
    _aligned_free(p->context);
#else
    std::free(p->context);
#endif
}
void* r_base(Place p) { return p->context; }
void r_memset(Place, ggml_tensor* t, uint8_t v, size_t off, size_t n) { std::memset((char*)t->data + off, v, n); }
void r_set(Place, ggml_tensor* t, const void* d, size_t off, size_t n) { std::memcpy((char*)t->data + off, d, n); }
void r_get(Place, const ggml_tensor* t, void* d, size_t off, size_t n) { std::memcpy(d, (const char*)t->data + off, n); }
bool r_cpy(Place, const ggml_tensor* src, ggml_tensor* dst) {
    if (!place_is_host(src->buffer)) return false;                       // (from a card: its own memory copies it out)
    std::memcpy(dst->data, src->data, bytes(src));
    return true;
}
void r_clear(Place p, uint8_t v) { std::memset(p->context, v, p->size); }
const ggml_backend_buffer_i kRam = { r_free, r_base, nullptr, r_memset, r_set, r_get, nullptr, nullptr, r_cpy, r_clear, nullptr };
const ggml_backend_buffer_i kOver = { nullptr, r_base, nullptr, r_memset, r_set, r_get, nullptr, nullptr, r_cpy, r_clear, nullptr };

const char* k_ram(Kind) { return "CPU"; }
const char* k_over(Kind) { return "CPU_Mapped"; }
size_t k_align(Kind) { return 32; }
bool k_host(Kind) { return true; }
Place k_alloc(Kind k, size_t n) {
    void* p = ram_new(n);
    if (!p) { std::fprintf(stderr, "no RAM for %.0f MB\n", (double)n / 1048576.0); return nullptr; }
    return place_make(k, kRam, p, n);
}
ggml_backend_buffer_type g_ram = { { k_ram, k_alloc, nullptr, k_align, nullptr, nullptr, nullptr, k_host }, nullptr, nullptr };
ggml_backend_buffer_type g_over = { { k_over, k_alloc, nullptr, k_align, nullptr, nullptr, nullptr, k_host }, nullptr, nullptr };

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
// mode 2, once: 64 blocks of made-up bits of every type, ours and ggml's
void check_unpack() {
    uint32_t r = 12345;
    int types = 0, bad = 0;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const tlm::TypeInfo y = tlm::qtype_info(t);
        const auto* g = ggml_get_type_traits((ggml_type)t);
        if (!y.supported || !g || !g->to_float) continue;
        const int n = 64 * (y.blk < 32 ? 256 : y.blk);
        std::vector<uint8_t> raw((size_t)(n / y.blk * y.bytes) + 64);
        for (uint8_t& b : raw) { r = r * 1664525u + 1013904223u; b = (uint8_t)(r >> 24); }
        std::vector<float> a((size_t)n), b((size_t)n);
        unpack_own(t, raw.data(), a.data(), n);
        g->to_float(raw.data(), b.data(), n);
        long diff = 0; double worst = 0; int first = -1;
        for (int i = 0; i < n; ++i) if (std::memcmp(&a[(size_t)i], &b[(size_t)i], 4) && !(a[(size_t)i] != a[(size_t)i] && b[(size_t)i] != b[(size_t)i])) {
            if (first < 0) first = i;
            ++diff;
            const double e = std::fabs((double)a[(size_t)i] - b[(size_t)i]) / (std::fabs((double)b[(size_t)i]) + 1e-30);
            if (!(e <= worst)) worst = e;
        }
        ++types; bad += diff != 0;
        if (diff) std::fprintf(stderr, "memory check: %s unpacked: %ld of %d numbers not ggml's, at most %.2g apart, the first %g against %g\n", y.name, diff, n, worst, a[(size_t)first], b[(size_t)first]);
    }
    std::fprintf(stderr, "memory check: %d types unpacked, %d not to the last bit as ggml's\n", types, bad);
}

std::vector<ggml_backend_dev_t>& devs() { static std::vector<ggml_backend_dev_t> v; return v; }
bool same_name(const char* a, const char* b) {
    for (; *a && *b; ++a, ++b) if (std::tolower((unsigned char)*a) != std::tolower((unsigned char)*b)) return false;
    return *a == *b;
}

} // namespace

// ---- number types and sizes ----
int64_t type_block(ggml_type t) { return THEIRS ? ggml_blck_size(t) : type(t).blk; }
size_t type_bytes(ggml_type t) { return THEIRS ? ggml_type_size(t) : type(t).bytes; }
bool type_packed(ggml_type t) { return THEIRS ? ggml_is_quantized(t) : type(t).packed; }
const char* type_name(ggml_type t) { return THEIRS ? ggml_type_name(t) : (int)t >= 0 && t < GGML_TYPE_COUNT ? type(t).name : "NONE"; }
size_t row_bytes(ggml_type t, int64_t n) {
    if (THEIRS) return ggml_row_size(t, n);
    const Type& y = type(t);
    const size_t b = y.bytes * (size_t)n / (size_t)y.blk;
    if (mode() == 2) same(b == ggml_row_size(t, n), "a row", y.name);
    return b;
}
size_t bytes(const ggml_tensor* t) {
    if (THEIRS) return ggml_nbytes(t);
    const Type& y = type(t->type);
    size_t b = 0;
    if (t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0) {  // (from the first number to past the last, whatever the steps between rows)
        b = y.blk == 1 ? y.bytes + (size_t)(t->ne[0] - 1) * t->nb[0] : (size_t)t->ne[0] * t->nb[0] / (size_t)y.blk;
        for (int d = 1; d < 4; ++d) b += (size_t)(t->ne[d] - 1) * t->nb[d];
    }
    if (mode() == 2) same(b == ggml_nbytes(t), "the bytes", t->name);
    return b;
}
int64_t count(const ggml_tensor* t) { return THEIRS ? ggml_nelements(t) : t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]; }
const char* name(const ggml_tensor* t) { return t->name; }

bool unpack(ggml_type t, const void* from, float* to, int64_t n) {
    if (THEIRS) {
        const auto* g = ggml_get_type_traits(t);
        if (t == GGML_TYPE_F32) { std::memcpy(to, from, (size_t)n * 4); return true; }
        if (!g || !g->to_float) return false;
        g->to_float(from, to, n);
        return true;
    }
    if (mode() == 2) { static std::once_flag once; std::call_once(once, check_unpack); }
    return unpack_own((int)t, (const uint8_t*)from, to, n);
}

// ---- kinds ----
Kind ram() { return THEIRS ? ggml_backend_cpu_buffer_type() : &g_ram; }
const char* kind_name(Kind k) { return THEIRS ? ggml_backend_buft_name(k) : k->iface.get_name(k); }
size_t kind_align(Kind k) { return THEIRS ? ggml_backend_buft_get_alignment(k) : k->iface.get_alignment(k); }
size_t kind_bytes(Kind k, const ggml_tensor* t) {
    if (THEIRS) return ggml_backend_buft_get_alloc_size(k, t);
    const size_t b = k->iface.get_alloc_size ? k->iface.get_alloc_size(k, t) : bytes(t);
    if (mode() == 2) same(b == ggml_backend_buft_get_alloc_size(k, t), "the room", t->name);
    return b;
}
bool kind_is_host(Kind k) { return THEIRS ? ggml_backend_buft_is_host(k) : k->iface.is_host && k->iface.is_host(k); }
ggml_backend_dev_t kind_device(Kind k) { return THEIRS ? ggml_backend_buft_get_device(k) : k->device; }
Place kind_alloc(Kind k, size_t n) {
    if (THEIRS) return ggml_backend_buft_alloc_buffer(k, n);
    return n ? k->iface.alloc_buffer(k, n) : place_make(k, {}, nullptr, 0);
}

// ---- places ----
Place place_make(Kind k, const ggml_backend_buffer_i& how, void* context, size_t n) {
    if (THEIRS) return ggml_backend_buffer_init(k, how, context, n);
    return new ggml_backend_buffer{ how, k, context, n, GGML_BACKEND_BUFFER_USAGE_ANY };
}
Place place_over(void* p, size_t n) {
    if (THEIRS) return ggml_backend_cpu_buffer_from_ptr(p, n);
    NEED((uintptr_t)p % 32 == 0);
    return place_make(&g_over, kOver, p, n);
}
void place_free(Place p) {
    if (THEIRS) { ggml_backend_buffer_free(p); return; }
    if (!p) return;
    if (p->iface.free_buffer) p->iface.free_buffer(p);
    delete p;
}
void* place_base(Place p) { return THEIRS ? ggml_backend_buffer_get_base(p) : p->size && p->iface.get_base ? p->iface.get_base(p) : nullptr; }
size_t place_size(Place p) { return p->size; }
Kind place_kind(Place p) { return p->buft; }
bool place_is_host(Place p) { return kind_is_host(p->buft); }
const char* place_name(Place p) { return kind_name(p->buft); }
size_t place_bytes(Place p, const ggml_tensor* t) { return kind_bytes(p->buft, t); }
void place_usage(Place p, ggml_backend_buffer_usage u) {
    // (several buffers behind one, where a kind has a largest size: only ggml's own kinds make those)
    if (THEIRS || p->buft->iface.get_max_size || p->buft->iface.alloc_buffer_n) ggml_backend_buffer_set_usage(p, u);
    else p->usage = u;
}
void place_clear(Place p, uint8_t v) {
    if (THEIRS) ggml_backend_buffer_clear(p, v);
    else if (p->size) p->iface.clear(p, v);
}
void fill_place(Place p, ggml_tensor** ts, int n) {
    const size_t al = kind_align(p->buft), size = p->size;
    char* const base = (char*)place_base(p);
    size_t at = (al - (uintptr_t)base % al) % al;
    for (int i = 0; i < n; ++i) {
        ggml_tensor* t = ts[i];
        ggml_status s = GGML_STATUS_SUCCESS;
        if (!t->data && !t->view_src) {
            const size_t need = GGML_PAD(place_bytes(p, t), al);
            if (at + need > size) GGML_ABORT("our memory: %s didn't fit where it was counted", t->name);
            s = put(p, t, base + at);
            at += need;
        } else if (t->view_src && !t->buffer) s = put_view(t);
        if (s != GGML_STATUS_SUCCESS) GGML_ABORT("our memory: %s couldn't be placed", t->name);
    }
}
Place place_all(Kind k, ggml_tensor** ts, int n) {
    if (THEIRS || k->iface.get_max_size || k->iface.alloc_buffer_n) return ggml_backend_buft_alloc_buffer_n(k, ts, n);
    const size_t al = kind_align(k);
    size_t need = 0;
    for (int i = 0; i < n; ++i) if (!ts[i]->data && !ts[i]->view_src) need += GGML_PAD(kind_bytes(k, ts[i]), al);
    Place p = need ? kind_alloc(k, need) : nullptr;
    if (p) fill_place(p, ts, n);
    return p;
}

// ---- a tensor's numbers ----
ggml_status put(Place p, ggml_tensor* t, void* at) {
    if (THEIRS) return ggml_backend_tensor_alloc(p, t, at);
    char* const base = (char*)place_base(p);
    NEED(!t->buffer && !t->data && !t->view_src && (char*)at >= base && (char*)at + place_bytes(p, t) <= base + p->size);
    t->buffer = p; t->data = at;
    return p->iface.init_tensor ? p->iface.init_tensor(p, t) : GGML_STATUS_SUCCESS;
}
ggml_status put_view(ggml_tensor* t) {
    if (THEIRS) return ggml_backend_view_init(t);
    NEED(!t->buffer && t->view_src && t->view_src->buffer && t->view_src->data);
    t->buffer = t->view_src->buffer; t->data = (char*)t->view_src->data + t->view_offs;
    return t->buffer->iface.init_tensor ? t->buffer->iface.init_tensor(t->buffer, t) : GGML_STATUS_SUCCESS;
}
void write(ggml_tensor* t, const void* from, size_t off, size_t n) {
    if (THEIRS) { ggml_backend_tensor_set(t, from, off, n); return; }
    Place p = place_of(t);
    NEED(p && "tensor has no memory");
    if (!n) return;
    NEED(t->data && off + n <= bytes(t) && "written past its end");
    p->iface.set_tensor(p, t, from, off, n);
}
void read(const ggml_tensor* t, void* to, size_t off, size_t n) {
    if (THEIRS) { ggml_backend_tensor_get(t, to, off, n); return; }
    Place p = place_of(t);
    NEED(p && "tensor has no memory");
    if (!n) return;
    NEED(t->data && off + n <= bytes(t) && "read past its end");
    p->iface.get_tensor(p, t, to, off, n);
}
void fill(ggml_tensor* t, uint8_t v, size_t off, size_t n) {
    if (THEIRS) { ggml_backend_tensor_memset(t, v, off, n); return; }
    if (!n) return;
    Place p = place_of(t);
    NEED(p && t->data && p->iface.memset_tensor && off + n <= bytes(t) && "filled past its end");
    p->iface.memset_tensor(p, t, v, off, n);
}
void write_async(ggml_backend_t b, ggml_tensor* t, const void* from, size_t off, size_t n) {
    if (THEIRS) { ggml_backend_tensor_set_async(b, t, from, off, n); return; }
    NEED(t->data && off + n <= bytes(t) && "written past its end");
    if (b->iface.set_tensor_async) b->iface.set_tensor_async(b, t, from, off, n);
    else { queue_wait(b); write(t, from, off, n); }
}
void read_async(ggml_backend_t b, const ggml_tensor* t, void* to, size_t off, size_t n) {
    if (THEIRS) { ggml_backend_tensor_get_async(b, t, to, off, n); return; }
    NEED(t->data && off + n <= bytes(t) && "read past its end");
    if (b->iface.get_tensor_async) b->iface.get_tensor_async(b, t, to, off, n);
    else { queue_wait(b); read(t, to, off, n); }
}

// ---- the list of devices ----
// (filled by load_backends before anyone asks, and by add_rpc_server; never shrinks)
void dev_add(ggml_backend_reg_t maker) {
    if (THEIRS) { ggml_backend_register(maker); return; }
    for (size_t i = 0; i < maker->iface.get_device_count(maker); ++i) devs().push_back(maker->iface.get_device(maker, i));
}
void dev_add_theirs() {
    if (THEIRS) return;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        bool have = false;
        for (ggml_backend_dev_t o : devs()) have |= o == d;
        if (!have) devs().push_back(d);
    }
}
size_t dev_count() { return THEIRS ? ggml_backend_dev_count() : devs().size(); }
ggml_backend_dev_t dev_get(size_t i) { return THEIRS ? ggml_backend_dev_get(i) : devs().at(i); }
ggml_backend_dev_t dev_by_name(const char* name) {
    if (THEIRS) return ggml_backend_dev_by_name(name);
    for (ggml_backend_dev_t d : devs()) if (same_name(dev_name(d), name)) return d;
    return nullptr;
}
ggml_backend_dev_t dev_by_type(enum ggml_backend_dev_type t) {
    if (THEIRS) return ggml_backend_dev_by_type(t);
    for (ggml_backend_dev_t d : devs()) if (dev_type(d) == t) return d;
    return nullptr;
}

// ---- devices, and their queues ----
const char* dev_name(ggml_backend_dev_t d) { return THEIRS ? ggml_backend_dev_name(d) : d->iface.get_name(d); }
const char* dev_about(ggml_backend_dev_t d) { return THEIRS ? ggml_backend_dev_description(d) : d->iface.get_description(d); }
void dev_memory(ggml_backend_dev_t d, size_t* free, size_t* total) { if (THEIRS) ggml_backend_dev_memory(d, free, total); else d->iface.get_memory(d, free, total); }
enum ggml_backend_dev_type dev_type(ggml_backend_dev_t d) { return THEIRS ? ggml_backend_dev_type(d) : d->iface.get_type(d); }
Kind dev_kind(ggml_backend_dev_t d) {
    if (THEIRS) return ggml_backend_dev_buffer_type(d);
    Kind k = d->iface.get_buffer_type(d);
    return k && kind_is_host(k) && !std::strcmp(kind_name(k), "CPU") ? &g_ram : k;   // (plain RAM is ours, whoever is asked)
}
Kind dev_host_kind(ggml_backend_dev_t d) { return THEIRS ? ggml_backend_dev_host_buffer_type(d) : d->iface.get_host_buffer_type ? d->iface.get_host_buffer_type(d) : nullptr; }
ggml_backend_t dev_start(ggml_backend_dev_t d, const char* params) { return THEIRS ? ggml_backend_dev_init(d, params) : d->iface.init_backend(d, params); }
ggml_backend_reg_t dev_maker(ggml_backend_dev_t d) { return d->reg; }
const char* maker_name(ggml_backend_reg_t r) { return THEIRS ? ggml_backend_reg_name(r) : r->iface.get_name(r); }
void* maker_function(ggml_backend_reg_t r, const char* name) { return THEIRS ? ggml_backend_reg_get_proc_address(r, name) : r->iface.get_proc_address ? r->iface.get_proc_address(r, name) : nullptr; }
const char* queue_name(ggml_backend_t b) { return b ? b->iface.get_name(b) : "NULL"; }
ggml_backend_dev_t queue_device(ggml_backend_t b) { return b ? b->device : nullptr; }
Kind queue_kind(ggml_backend_t b) { return dev_kind(b->device); }
void queue_wait(ggml_backend_t b) { if (b->iface.synchronize) b->iface.synchronize(b); }
void queue_free(ggml_backend_t b) { if (b) b->iface.free(b); }

} // namespace tierlm::tmem
