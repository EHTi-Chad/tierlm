// tierlm's processor engine: every step of a model's graph that runs on the processor, by our own code. One library
// (tierlm-cpu.dll) for every x86-64 processor: engine/cpu picks the kernels (plain, AVX2, AVX2 + VNNI, AVX-512, AVX-512 +
// VNNI) when it starts. It answers as the "CPU" device to the graph code that the models not yet on the new engine use.
//
// How a step runs: the graph's nodes in order, each split into pieces that the threads take from a shared counter, so a
// slow core just takes fewer. Small nodes run on the calling thread alone: waking the others costs more than they save.
#include "cpu_engine.h"
#include "cpu/cpu.h"
#include "quant.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#else
#include <unistd.h>
#include <pthread.h>
#include <sched.h>
#endif

namespace {
using namespace tlm::cpu;
using T = ggml_tensor;
constexpr float kInf = INFINITY;
constexpr int kPieces = 10;                             // a matrix product is cut into about this many pieces a thread

struct Bytes {                                          // a thread's working memory: grows only, 64-byte aligned
    std::unique_ptr<uint8_t[]> p; size_t n = 0;
    uint8_t* get(size_t want) {
        if (want > n) { n = want + want / 4; p.reset(new uint8_t[n + 64]); }
        return (uint8_t*) (((uintptr_t) p.get() + 63) & ~(uintptr_t) 63);
    }
    float* f(size_t want) { return (float*) get(want * sizeof(float)); }
};
void pack_act(const FloatKernels& F, const float* x, int n, uint8_t* p, ActRow& a) {
    view_act(n, p, a);
    a.x = x;
    float* d = (float*) a.d, * ds16 = (float*) a.ds16, * d8 = (float*) a.d8;
    int16_t* s16 = (int16_t*) a.s16;
    F.quant_act(x, n, (int8_t*) a.q, (uint8_t*) a.qu, d, (float*) a.ds, s16);
    for (int b = 0; b < n / 32; ++b) {
        ds16[2 * b] = d[b] * s16[2 * b]; ds16[2 * b + 1] = d[b] * s16[2 * b + 1];
        for (int i = 0; i < 8; ++i) d8[8 * b + i] = d[b];
    }
}
struct Group { const uint8_t* w; int first, n; };       // one matrix and the inputs (act / out) that meet it
struct Local { Bytes a, b, c, d; std::vector<float*> outs; };

struct Engine {
    int n_threads = 1;
    std::vector<int> cpus;                              // each thread kept to one of these cores (empty: anywhere)
    std::unique_ptr<Pool> pool;
    std::vector<Local> loc;
    const Kernels* K = nullptr;
    const FloatKernels* F = nullptr;
    ggml_abort_callback abort = nullptr;
    void* abort_data = nullptr;
    // the inputs of a matrix product, quantized (or as floats), and where each one's results go
    Bytes in, acc;
    std::vector<ActRow> act;
    std::vector<float*> out;
    std::vector<std::vector<const float*>> xs;          // a thread's list of its product's inputs
    std::vector<Group> groups;
    std::vector<std::pair<int, int>> picks;
    int panel_min = 13;                                  // inputs from which unpacking a panel of rows pays

    void ready() {
        if (pool) return;
        pool.reset(new Pool(n_threads, [](int th, void* u) {
            const auto* e = (const Engine*) u;
            if ((size_t) th >= e->cpus.size()) return;
#ifdef _WIN32
            SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << e->cpus[th]);
#else
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(e->cpus[th], &s);
            pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
#endif
        }, this));
        loc.resize(n_threads); xs.resize(n_threads);
        K = &kernels(cpu_level());
        F = K->f;
    }
    // fn(first, last, thread) over n pieces of about `cost` numbers of work each
    template <class Fn> void par(int64_t n, double cost, Fn&& fn) {
        if (n <= 0) return;
        const double work = (double) n * cost;
        if (n_threads == 1 || n == 1 || work < 24000) { fn((int64_t) 0, n, 0); return; }
        const int64_t want = std::min<int64_t>({n, (int64_t) n_threads * 4, (int64_t) (work / 6000) + 1});
        pool->run((int) want, [&](int t, int th) {
            const int64_t a = n * t / want, b = n * (t + 1) / want;
            if (a < b) fn(a, b, th);
        });
    }
};

inline char* at(const T* t, int64_t i1, int64_t i2 = 0, int64_t i3 = 0) {
    return (char*) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
}
inline int64_t rows_of(const T* t) { return t->ne[1] * t->ne[2] * t->ne[3]; }
struct Ix { int64_t i1, i2, i3; };
struct Walk {                                           // the rows of a tensor in order, from row r: no division for each
    const T* t; Ix i;
    Walk(const T* t_, int64_t r) : t(t_) { const int64_t a = r / t->ne[1]; i = {r % t->ne[1], a % t->ne[2], a / t->ne[2]}; }
    void next() { if (++i.i1 == t->ne[1]) { i.i1 = 0; if (++i.i2 == t->ne[2]) { i.i2 = 0; ++i.i3; } } }
};
inline Ix ix(const T* t, int64_t r) { const int64_t a = r / t->ne[1]; return {r % t->ne[1], a % t->ne[2], a / t->ne[2]}; }
inline bool flat_row(const T* t) { return t->nb[0] == ggml_type_size(t->type); }
inline bool is_flt(int t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; }
inline float pf(const T* t, int i) { float v; std::memcpy(&v, (const char*) t->op_params + 4 * i, 4); return v; }
inline int32_t pi(const T* t, int i) { return t->op_params[i]; }

void to_floats(const Engine& e, int type, const char* p, int64_t n, float* o) {
    if (e.F->to_f32(type, (const uint8_t*) p, (int) n, o)) return;
    ggml_get_type_traits((ggml_type) type)->to_float(p, o, n);
}
void from_floats(const Engine& e, int type, const float* x, int64_t n, char* o) {
    switch (type) {
        case GGML_TYPE_F32: std::memmove(o, x, (size_t) n * 4); return;
        case GGML_TYPE_F16: e.F->to_f16((int) n, x, (uint16_t*) o); return;
        case GGML_TYPE_BF16: ggml_fp32_to_bf16_row(x, (ggml_bf16_t*) o, n); return;
        case GGML_TYPE_Q8_0: e.F->to_q8((int) n, x, (uint8_t*) o); return;
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q5_0: kv_store(type, x, (int) n, (uint8_t*) o); return;
        default: ggml_quantize_chunk((ggml_type) type, x, o, 0, 1, n, nullptr); return;
    }
}
// a row as floats: itself when it already is one, else unpacked into buf
const float* frow(const Engine& e, const T* t, const char* p, Bytes& buf) {
    if (t->type == GGML_TYPE_F32 && t->nb[0] == 4) return (const float*) p;
    float* o = buf.f((size_t) t->ne[0]);
    if (flat_row(t)) { to_floats(e, t->type, p, t->ne[0], o); return o; }
    for (int64_t i = 0; i < t->ne[0]; ++i) to_floats(e, t->type, p + i * t->nb[0], 1, o + i);
    return o;
}
// writes a row of floats to a tensor's row (any type, any spacing)
void put_row(const Engine& e, const T* t, const float* x, char* p) {
    if (flat_row(t)) { if ((const char*) x != p) from_floats(e, t->type, x, t->ne[0], p); return; }
    for (int64_t i = 0; i < t->ne[0]; ++i) from_floats(e, t->type, x + i, 1, p + i * t->nb[0]);
}
// where a row's results are worked out: in place when the tensor holds plain floats
float* frow_out(const T* t, char* p, Bytes& buf) { return t->type == GGML_TYPE_F32 && t->nb[0] == 4 ? (float*) p : buf.f((size_t) t->ne[0]); }

void copy_el(char* o, size_t os, const char* s, size_t ss, int64_t n, size_t es) {
    if (os == es && ss == es) {
        size_t b = (size_t) n * es;
        if (b <= 512) for (; b >= 32; b -= 32, o += 32, s += 32) { char t[32]; std::memcpy(t, s, 32); std::memcpy(o, t, 32); }   // (short rows: no call)
        std::memcpy(o, s, b);
        return;
    }
    if (es == 4) { for (int64_t i = 0; i < n; ++i) std::memcpy(o + i * os, s + i * ss, 4); return; }
    if (es == 2) { for (int64_t i = 0; i < n; ++i) std::memcpy(o + i * os, s + i * ss, 2); return; }
    for (int64_t i = 0; i < n; ++i) std::memcpy(o + i * os, s + i * ss, es);
}

// fn(row in floats, result row, thread) for each row of dst, from the same row of src0
template <class Fn> void each_row(Engine& e, T* d, double cost, Fn&& fn) {
    const T* s = d->src[0];
    e.par(rows_of(d), (double) d->ne[0] * cost, [&](int64_t a, int64_t b, int th) {
        Walk wk(d, a);
        for (int64_t r = a; r < b; ++r, wk.next()) {
            const Ix i = wk.i;
            const float* x = frow(e, s, at(s, i.i1, i.i2, i.i3), e.loc[th].a);
            char* p = at(d, i.i1, i.i2, i.i3);
            float* o = frow_out(d, p, e.loc[th].b);
            fn(x, o, i, th);
            put_row(e, d, o, p);
        }
    });
}

// ---- number by number ----------------------------------------------------------------------------------------------
void op_bin(Engine& e, T* d, int op) {
    const T* y = d->src[1];
    each_row(e, d, 1, [&](const float* x, float* o, Ix i, int th) {
        const float* b = frow(e, y, at(y, i.i1 % y->ne[1], i.i2 % y->ne[2], i.i3 % y->ne[3]), e.loc[th].c);
        const int64_t n = d->ne[0], m = y->ne[0];
        if (m == n || m == 1) { e.F->bin(op, (int) n, o, x, b, m == 1 && n != 1); return; }
        for (int64_t k = 0; k < n; k += m) e.F->bin(op, (int) m, o + k, x + k, b, false);
    });
}
void op_add_id(Engine& e, T* d) {
    const T* y = d->src[1], * id = d->src[2];
    each_row(e, d, 1, [&](const float* x, float* o, Ix i, int th) {
        const int32_t k = *(const int32_t*) ((const char*) id->data + i.i1 * id->nb[0] + i.i2 * id->nb[1]);
        GGML_ASSERT(k >= 0 && k < y->ne[1]);
        e.F->bin(B_ADD, (int) d->ne[0], o, x, frow(e, y, at(y, k), e.loc[th].c), false);
    });
}
int unary_of(int op) {
    switch (op) {
        case GGML_UNARY_OP_ABS: return U_ABS;
        case GGML_UNARY_OP_SGN: return U_SGN;
        case GGML_UNARY_OP_NEG: return U_NEG;
        case GGML_UNARY_OP_STEP: return U_STEP;
        case GGML_UNARY_OP_TANH: return U_TANH;
        case GGML_UNARY_OP_RELU: return U_RELU;
        case GGML_UNARY_OP_SIGMOID: return U_SIGMOID;
        case GGML_UNARY_OP_GELU: return U_GELU;
        case GGML_UNARY_OP_GELU_ERF: return U_GELU_ERF;
        case GGML_UNARY_OP_GELU_QUICK: return U_GELU_QUICK;
        case GGML_UNARY_OP_SILU: return U_SILU;
        case GGML_UNARY_OP_EXP: return U_EXP;
        case GGML_UNARY_OP_SOFTPLUS: return U_SOFTPLUS;
        default: return -1;
    }
}
int glu_of(int op) {
    switch (op) {
        case GGML_GLU_OP_REGLU: return G_REGLU;
        case GGML_GLU_OP_GEGLU: return G_GEGLU;
        case GGML_GLU_OP_GEGLU_ERF: return G_GEGLU_ERF;
        case GGML_GLU_OP_GEGLU_QUICK: return G_GEGLU_QUICK;
        case GGML_GLU_OP_SWIGLU: return G_SWIGLU;
        case GGML_GLU_OP_SWIGLU_OAI: return G_SWIGLU_OAI;
        default: return -1;
    }
}
void op_unary(Engine& e, T* d, int u, float p0 = 0, float p1 = 0) {
    each_row(e, d, u >= U_TANH ? 4 : 1, [&](const float* x, float* o, Ix, int) { e.F->unary(u, (int) d->ne[0], o, x, p0, p1); });
}
void op_glu(Engine& e, T* d) {
    const T* y = d->src[1];
    const int g = glu_of(pi(d, 0));
    const bool sw = pi(d, 1) != 0;
    each_row(e, d, 4, [&](const float* x, float* o, Ix i, int th) {
        const int64_t n = d->ne[0];
        const float* a = x, * b;
        if (y) b = frow(e, y, at(y, i.i1, i.i2, i.i3), e.loc[th].c);
        else { a = x + (sw ? n : 0); b = x + (sw ? 0 : n); }
        e.F->glu(g, (int) n, o, a, b, pf(d, 2), pf(d, 3));
    });
}

// ---- copies ----------------------------------------------------------------------------------------------------------
void op_copy(Engine& e, T* d) {
    const T* s = d->src[0];
    const size_t es = ggml_type_size(s->type);
    const int64_t bs = ggml_blck_size(s->type);
    const bool same = s->type == d->type;
    if (same && ggml_is_contiguous(s) && ggml_is_contiguous(d)) {
        const size_t n = ggml_nbytes(d);
        if (s->data == d->data) return;
        e.par((int64_t) (n + 65535) / 65536, 16384, [&](int64_t a, int64_t b, int) {
            const size_t p = (size_t) a * 65536, q = std::min(n, (size_t) b * 65536);
            std::memcpy((char*) d->data + p, (const char*) s->data + p, q - p);
        });
        return;
    }
    if (ggml_are_same_shape(s, d)) {
        e.par(rows_of(d), (double) d->ne[0], [&](int64_t a, int64_t b, int th) {
            Walk wk(d, a);
            for (int64_t r = a; r < b; ++r, wk.next()) {
                const Ix i = wk.i;
                const char* x = at(s, i.i1, i.i2, i.i3);
                char* p = at(d, i.i1, i.i2, i.i3);
                if (same) copy_el(p, d->nb[0], x, s->nb[0], d->ne[0] / bs, es);
                else put_row(e, d, frow(e, s, x, e.loc[th].a), p);
            }
        });
        return;
    }
    // the shapes differ: the numbers in order, gathered into one piece and dealt out again
    const int64_t n = ggml_nelements(d), sn = s->ne[0], dn = d->ne[0];
    const bool raw = same && bs == 1;
    GGML_ASSERT(raw || (is_flt(s->type) || bs > 1));
    const size_t w = raw ? es : 4;
    const bool direct = raw && ggml_is_contiguous(d);
    char* tmp = direct ? (char*) d->data : (char*) e.acc.get((size_t) n * w);
    e.par(rows_of(s), (double) sn, [&](int64_t a, int64_t b, int) {
        Walk wk(s, a);
        for (int64_t r = a; r < b; ++r, wk.next()) {
            const Ix i = wk.i;
            const char* x = at(s, i.i1, i.i2, i.i3);
            char* o = tmp + (size_t) (r * sn) * w;
            if (raw) copy_el(o, es, x, s->nb[0], sn, es);
            else if (flat_row(s)) to_floats(e, s->type, x, sn, (float*) o);
            else for (int64_t k = 0; k < sn; ++k) to_floats(e, s->type, x + k * s->nb[0], 1, (float*) o + k);
        }
    });
    if (direct) return;
    e.par(rows_of(d), (double) dn, [&](int64_t a, int64_t b, int) {
        Walk wk(d, a);
        for (int64_t r = a; r < b; ++r, wk.next()) {
            const Ix i = wk.i;
            char* p = at(d, i.i1, i.i2, i.i3);
            const char* x = tmp + (size_t) (r * dn) * w;
            if (raw) copy_el(p, d->nb[0], x, es, dn, es);
            else put_row(e, d, (const float*) x, p);
        }
    });
}
void op_repeat(Engine& e, T* d) {
    const T* s = d->src[0];
    const size_t es = ggml_type_size(s->type);
    e.par(rows_of(d), (double) d->ne[0], [&](int64_t a, int64_t b, int) {
        Walk wk(d, a);
        for (int64_t r = a; r < b; ++r, wk.next()) {
            const Ix i = wk.i;
            const char* x = at(s, i.i1 % s->ne[1], i.i2 % s->ne[2], i.i3 % s->ne[3]);
            char* p = at(d, i.i1, i.i2, i.i3);
            for (int64_t k = 0; k < d->ne[0]; k += s->ne[0]) copy_el(p + k * d->nb[0], d->nb[0], x, s->nb[0], s->ne[0], es);
        }
    });
}
void op_concat(Engine& e, T* d) {
    const T* s0 = d->src[0], * s1 = d->src[1];
    const int dim = pi(d, 0);
    const size_t es = ggml_type_size(d->type);
    e.par(rows_of(d), (double) d->ne[0], [&](int64_t a, int64_t b, int) {
        Walk wk(d, a);
        for (int64_t r = a; r < b; ++r, wk.next()) {
            const Ix i = wk.i;
            char* p = at(d, i.i1, i.i2, i.i3);
            if (dim == 0) {
                copy_el(p, d->nb[0], at(s0, i.i1, i.i2, i.i3), s0->nb[0], s0->ne[0], es);
                copy_el(p + s0->ne[0] * d->nb[0], d->nb[0], at(s1, i.i1, i.i2, i.i3), s1->nb[0], s1->ne[0], es);
                continue;
            }
            int64_t k[4] = {0, i.i1, i.i2, i.i3};
            const T* s = s0;
            if (k[dim] >= s0->ne[dim]) { k[dim] -= s0->ne[dim]; s = s1; }
            copy_el(p, d->nb[0], at(s, k[1], k[2], k[3]), s->nb[0], d->ne[0], es);
        }
    });
}
void op_get_rows(Engine& e, T* d) {
    const T* s = d->src[0], * id = d->src[1];
    e.par(rows_of(d), (double) d->ne[0], [&](int64_t a, int64_t b, int) {
        Walk wk(d, a);
        for (int64_t r = a; r < b; ++r, wk.next()) {
            const Ix i = wk.i;
            const int64_t k = *(const int32_t*) ((const char*) id->data + i.i1 * id->nb[0] + i.i2 * id->nb[1] + i.i3 * id->nb[2]);
            GGML_ASSERT(k >= 0 && k < s->ne[1]);
            const char* x = at(s, k, i.i2, i.i3);
            char* p = at(d, i.i1, i.i2, i.i3);
            if (d->type == s->type) copy_el(p, d->nb[0], x, s->nb[0], d->ne[0], ggml_type_size(s->type));
            else to_floats(e, s->type, x, d->ne[0], (float*) p);
        }
    });
}
void op_set_rows(Engine& e, T* d) {
    const T* s = d->src[0], * id = d->src[1];
    e.par(rows_of(s), (double) s->ne[0], [&](int64_t a, int64_t b, int th) {
        Walk wk(s, a);
        for (int64_t r = a; r < b; ++r, wk.next()) {
            const Ix i = wk.i;
            const char* q = (const char*) id->data + i.i1 * id->nb[0] + (i.i2 % id->ne[1]) * id->nb[1] + (i.i3 % id->ne[2]) * id->nb[2];
            const int64_t k = id->type == GGML_TYPE_I64 ? *(const int64_t*) q : *(const int32_t*) q;
            GGML_ASSERT(k >= 0 && k < d->ne[1]);
            const char* x = at(s, i.i1, i.i2, i.i3);
            if (s->type == d->type) std::memcpy(at(d, k, i.i2, i.i3), x, ggml_row_size(s->type, s->ne[0]));
            else put_row(e, d, frow(e, s, x, e.loc[th].a), at(d, k, i.i2, i.i3));
        }
    });
}
void op_pad(Engine& e, T* d) {
    const T* s = d->src[0];
    const int64_t l0 = pi(d, 0), l1 = pi(d, 2), l2 = pi(d, 4), l3 = pi(d, 6);
    e.par(rows_of(d), (double) d->ne[0], [&](int64_t a, int64_t b, int) {
        Walk wk(d, a);
        for (int64_t r = a; r < b; ++r, wk.next()) {
            const Ix i = wk.i;
            float* o = (float*) at(d, i.i1, i.i2, i.i3);
            const int64_t j1 = i.i1 - l1, j2 = i.i2 - l2, j3 = i.i3 - l3;
            const bool in = j1 >= 0 && j1 < s->ne[1] && j2 >= 0 && j2 < s->ne[2] && j3 >= 0 && j3 < s->ne[3];
            const int64_t k0 = in ? std::clamp<int64_t>(l0, 0, d->ne[0]) : d->ne[0], k1 = in ? std::clamp<int64_t>(l0 + s->ne[0], k0, d->ne[0]) : d->ne[0];
            for (int64_t k = 0; k < k0; ++k) o[k] = 0;
            if (k1 > k0) copy_el((char*) (o + k0), 4, at(s, j1, j2, j3) + (k0 - l0) * s->nb[0], s->nb[0], k1 - k0, 4);
            for (int64_t k = k1; k < d->ne[0]; ++k) o[k] = 0;
        }
    });
}

// ---- rows as a whole -------------------------------------------------------------------------------------------------
void op_softmax(Engine& e, T* d) {
    const T* m = d->src[1], * sk = d->src[2];
    const float scale = pf(d, 0);
    const int n = (int) d->ne[0];
    each_row(e, d, 5, [&](const float* x, float* o, Ix i, int th) {
        if (scale != 1.0f || m) { e.F->affine(n, o, x, scale, 0.0f); x = o; }
        if (m) e.F->bin(B_ADD, n, o, o, frow(e, m, at(m, i.i1, i.i2 % m->ne[2], i.i3 % m->ne[3]), e.loc[th].c), false);
        e.F->softmax(n, o, x, sk ? ((const float*) sk->data)[i.i2] : -kInf);
    });
}
void op_reduce(Engine& e, T* d) {                       // SUM_ROWS, MEAN
    const T* s = d->src[0];
    const double k = d->op == GGML_OP_MEAN ? 1.0 / (double) s->ne[0] : 1.0;
    e.par(rows_of(d), (double) s->ne[0], [&](int64_t a, int64_t b, int th) {
        Walk wk(d, a);
        for (int64_t r = a; r < b; ++r, wk.next()) {
            const Ix i = wk.i;
            *(float*) at(d, i.i1, i.i2, i.i3) = (float) (e.F->sum((int) s->ne[0], frow(e, s, at(s, i.i1, i.i2, i.i3), e.loc[th].a)) * k);
        }
    });
}
void op_argmax(Engine& e, T* d) {
    const T* s = d->src[0];
    e.par(s->ne[1], (double) s->ne[0], [&](int64_t a, int64_t b, int th) {
        for (int64_t r = a; r < b; ++r) {
            const float* x = frow(e, s, at(s, r), e.loc[th].a);
            const float m = e.F->max((int) s->ne[0], x);
            int32_t k = 0;
            while (k + 1 < s->ne[0] && x[k] != m) ++k;
            ((int32_t*) d->data)[r] = k;
        }
    });
}
void op_sort(Engine& e, T* d) {                         // ARGSORT, TOP_K (equal numbers: the first one first)
    const T* s = d->src[0];
    // each number and its place in one 64-bit key, so sorting is plain integers
    const bool asc = d->op == GGML_OP_ARGSORT && pi(d, 0) == GGML_SORT_ORDER_ASC;
    const int64_t n = s->ne[0], k = d->ne[0];
    e.par(rows_of(s), (double) n * 8, [&](int64_t a, int64_t b, int th) {
        Walk wk(s, a);
        for (int64_t r = a; r < b; ++r, wk.next()) {
            const Ix i = wk.i;
            const float* x = frow(e, s, at(s, i.i1, i.i2, i.i3), e.loc[th].a);
            if (!asc && k <= 32 && k < n) {             // a few of many: the best so far kept in order
                float best[33];
                int32_t* o = (int32_t*) at(d, i.i1, i.i2, i.i3);
                int64_t m = 0;
                for (int64_t j = 0; j < n; ++j) {
                    const float y = x[j];
                    if (m == k && !(y > best[k - 1])) continue;
                    int64_t q = m < k ? m++ : k - 1;
                    for (; q > 0 && best[q - 1] < y; --q) { best[q] = best[q - 1]; o[q] = o[q - 1]; }
                    best[q] = y; o[q] = (int32_t) j;
                }
                continue;
            }
            uint64_t* v = (uint64_t*) e.loc[th].b.get((size_t) n * 8);
            for (int64_t j = 0; j < n; ++j) {
                const float y = x[j] + 0.0f;            // (-0 is 0)
                uint32_t u; std::memcpy(&u, &y, 4);
                u = u & 0x80000000u ? ~u : u | 0x80000000u;
                v[j] = (uint64_t) (asc ? u : ~u) << 32 | (uint32_t) j;
            }
            if (k * 4 < n) std::partial_sort(v, v + k, v + n);
            else std::sort(v, v + n);
            int32_t* o = (int32_t*) at(d, i.i1, i.i2, i.i3);
            for (int64_t j = 0; j < k; ++j) o[j] = (int32_t) (uint32_t) v[j];
        }
    });
}
void op_diag_mask(Engine& e, T* d) {
    const int64_t past = pi(d, 0);
    each_row(e, d, 1, [&](const float* x, float* o, Ix i, int) {
        if (o != x) std::memcpy(o, x, (size_t) d->ne[0] * 4);
        for (int64_t k = past + i.i1 + 1; k < d->ne[0]; ++k) o[k] = -kInf;
    });
}

// ---- rotary positions ------------------------------------------------------------------------------------------------
void op_rope(Engine& e, T* d) {
    const T* s = d->src[0];
    const int nd = pi(d, 1), mode = pi(d, 2), n_orig = pi(d, 4), off = pi(d, 15);
    const float base = pf(d, 5), fscale = pf(d, 6), ext = pf(d, 7), attn = pf(d, 8), bfast = pf(d, 9), bslow = pf(d, 10);
    const int* sec = d->op_params + 11;
    const bool multi = mode & GGML_ROPE_TYPE_MROPE, vis = mode == GGML_ROPE_TYPE_VISION, inter = mode == GGML_ROPE_TYPE_IMROPE;
    const bool normal = mode == GGML_ROPE_TYPE_NORMAL;
    const float* ff = d->src[2] ? (const float*) d->src[2]->data : nullptr;
    const int32_t* pos = (const int32_t*) d->src[1]->data;
    const int64_t n0 = d->ne[0], n1 = d->ne[1], n2 = d->ne[2], n3 = d->ne[3];
    const int np = vis ? (int) n0 / 2 : nd / 2;         // pairs turned
    const int gap = vis ? nd : normal ? 1 : nd / 2;     // a pair's two numbers are this far apart
    // each pair's angle per position, and which of the four positions (time, height, width, extra) turns it
    std::vector<double> w(np);
    std::vector<int> who(np, 0);
    float mag = attn, lo = 0, hi = 0;
    if (ext != 0.0f) {
        const double lb = 2 * std::log((double) base), pi2 = 6.283185307179586;
        lo = std::max(0.0f, (float) std::floor(nd * std::log(n_orig / (bfast * pi2)) / lb));
        hi = std::min((float) (nd - 1), (float) std::ceil(nd * std::log(n_orig / (bslow * pi2)) / lb));
        mag *= 1.0f + 0.1f * std::log(1.0f / fscale);
    }
    const int s0 = sec[0], sw = sec[0] + sec[1], se = sw + sec[2], st = se + sec[3];
    for (int k = 0; k < np; ++k) {
        int j = k;                                      // the exponent's index
        if (multi) {
            const int q = k % st;
            if (inter) who[k] = q % 3 == 1 && q < 3 * sec[1] ? 1 : q % 3 == 2 && q < 3 * sec[2] ? 2 : q % 3 == 0 && q < 3 * sec[0] ? 0 : 3;
            else who[k] = q < s0 ? 0 : q < sw ? 1 : q < se ? 2 : 3;
            if (vis) j = q - (who[k] == 0 ? 0 : who[k] == 1 ? s0 : who[k] == 2 ? sw : se);
        }
        const double f = std::pow((double) base, -2.0 * j / nd) / (ff ? ff[k] : 1.0f);
        double a = f * fscale;
        if (ext != 0.0f) {
            const float y = ((float) k - lo) / std::max(0.001f, hi - lo);
            const double mix = (1.0f - std::min(1.0f, std::max(0.0f, y))) * ext;
            a = a * (1 - mix) + f * mix;
        }
        w[k] = a;
    }
    e.par(n2, (double) n0 * (double) (n1 * n3) + 20.0 * np, [&](int64_t a, int64_t b, int th) {
        float* cs = e.loc[th].c.f((size_t) np * 2);
        float* sn = cs + np;
        for (int64_t i2 = a; i2 < b; ++i2) {
            for (int k = 0; k < np; ++k) {
                const double t = w[k] * (double) (multi ? pos[i2 + n2 * who[k]] : pos[i2]);
                cs[k] = (float) std::cos(t) * mag;
                sn[k] = (float) std::sin(t) * mag;
            }
            for (int64_t i3 = 0; i3 < n3; ++i3)
                for (int64_t i1 = 0; i1 < n1; ++i1) {
                    const float* x = frow(e, s, at(s, i1, i2, i3), e.loc[th].a);
                    char* p = at(d, i1, i2, i3);
                    float* o = frow_out(d, p, e.loc[th].b);
                    if (o != x) std::memcpy(o, x, (size_t) n0 * 4);
                    float* u = o + off;
                    if (normal) for (int k = 0; k < np; ++k) { const float g = u[2 * k], h = u[2 * k + 1]; u[2 * k] = g * cs[k] - h * sn[k]; u[2 * k + 1] = g * sn[k] + h * cs[k]; }
                    else e.F->rot(np, u, u + gap, cs, sn);
                    put_row(e, d, o, p);
                }
        }
    });
}

// ---- matrix products ---------------------------------------------------------------------------------------------------
// rows r0 .. r0 + nr of one matrix times its inputs
void product(Engine& e, int type, size_t rs, int n, const Group& g, int r0, int nr, int th) {
    Local& L = e.loc[th];
    const uint8_t* w = g.w + (size_t) r0 * rs;
    const ActRow* a = e.act.data() + g.first;
    if ((int) L.outs.size() < g.n) L.outs.resize(g.n);
    float** o = L.outs.data();
    for (int t = 0; t < g.n; ++t) o[t] = e.out[g.first + t] + r0;
    const bool flt = ggml_blck_size((ggml_type) type) == 1;
    if (flt) {
        std::vector<const float*>& xs = e.xs[th];
        xs.resize(g.n);
        for (int t = 0; t < g.n; ++t) xs[t] = a[t].x;
        if (g.n <= 4 && type != GGML_TYPE_F8_E4M3) {
            float v[4];
            for (int r = 0; r < nr; ++r) { e.F->row_dots(type, w + (size_t) r * rs, n, xs.data(), g.n, v); for (int t = 0; t < g.n; ++t) o[t][r] = v[t]; }
            return;
        }
        if (type == GGML_TYPE_F32) { e.F->fmat((const float*) w, rs / 4, nr, n, xs.data(), g.n, o); return; }
        const size_t as = ((size_t) n + 15) / 16 * 16;
        float* f = L.a.f(as * 4);                       // four rows at a time, unpacked once for all inputs
        for (int r = 0; r < nr; r += 4) {
            const int m = std::min(4, nr - r);
            for (int k = 0; k < m; ++k) to_floats(e, type, (const char*) w + (size_t) (r + k) * rs, n, f + (size_t) k * as);
            e.F->fmat(f, as, m, n, xs.data(), g.n, o);
            for (int t = 0; t < g.n; ++t) o[t] += m;
        }
        return;
    }
    int done = 0;
    if (!flt && e.F->panel && g.n >= e.panel_min && nr >= e.F->panel) {
        done = nr / e.F->panel * e.F->panel;
        e.F->panel_rows(type, w, rs, done, n, a, g.n, o, L.a.get(e.F->panel_bytes(n)));
    }
    if (done == nr) return;
    for (int t = 0; t < g.n; ++t) o[t] += done;
    for (int t = 0; t < g.n; t += kMaxTok) e.K->rows(type, w + (size_t) done * rs, rs, nr - done, n, a + t, std::min(kMaxTok, g.n - t), o + t);
}

// makes the inputs ready: x(t) gives input t's row
template <class X> void ready_inputs(Engine& e, const T* xt, int type, int n, int nt, X&& row) {
    if ((int) e.act.size() < nt) { e.act.resize(nt); e.out.resize(nt); }
    const bool blk = ggml_blck_size((ggml_type) type) > 1, plain = xt->type == GGML_TYPE_F32 && xt->nb[0] == 4;
    // per input: floats (if not plain), codes, codes + 128, then the block numbers
    const size_t fl = plain ? 0 : ((size_t) n * 4 + 63) / 64 * 64;
    const size_t each = fl + (blk ? (act_bytes(n) + 63) / 64 * 64 : 0);
    uint8_t* mem = e.in.get(each * nt + 64);
    e.par(nt, n * 1.5, [&](int64_t a, int64_t b, int) {
        for (int64_t t = a; t < b; ++t) {
            uint8_t* p = mem + (size_t) t * each;
            const char* x = row((int) t);
            ActRow& r = e.act[t];
            r = ActRow();
            if (plain) r.x = (const float*) x;
            else {
                float* f = (float*) p;
                if (flat_row(xt)) to_floats(e, xt->type, x, n, f);
                else for (int i = 0; i < n; ++i) to_floats(e, xt->type, x + i * xt->nb[0], 1, f + i);
                r.x = f;
                p += fl;
            }
            if (!blk) continue;
            pack_act(*e.F, r.x, n, p, r);
        }
    });
}

void run_groups(Engine& e, int type, size_t rs, int rows, int n, const std::vector<Group>& gs, int64_t inputs) {
    const double work = (double) rows * n * (double) inputs;
    const int ng = (int) gs.size();
    if (ng == 0) return;
    // pieces of whole panels
    const int pieces = work < 200000 || e.n_threads == 1 ? 1 : std::max(1, (e.n_threads * kPieces + ng - 1) / ng);
    const int chunk = std::max(16, (rows / pieces + 15) / 16 * 16), per = (rows + chunk - 1) / chunk;
    auto one = [&](int t, int th) { const int r0 = t % per * chunk; product(e, type, rs, n, gs[t / per], r0, std::min(chunk, rows - r0), th); };
    if (work < 60000) { for (int t = 0; t < ng * per; ++t) one(t, 0); return; }
    e.pool->run(ng * per, one);
}

void op_mul_mat(Engine& e, T* d) {
    const T* w = d->src[0], * x = d->src[1];
    const int n = (int) w->ne[0], rows = (int) w->ne[1];
    const int64_t nt = rows_of(x), t1 = x->ne[1];
    ready_inputs(e, x, w->type, n, (int) nt, [&](int t) { const Ix i = ix(x, t); return (const char*) at(x, i.i1, i.i2, i.i3); });
    for (int64_t t = 0; t < nt; ++t) { const Ix i = ix(x, t); e.out[t] = (float*) at(d, i.i1, i.i2, i.i3); }
    std::vector<Group>& gs = e.groups;
    gs.clear();
    if (w->ne[2] * w->ne[3] == 1) gs.push_back({(const uint8_t*) w->data, 0, (int) nt});
    else {
        const int64_t r2 = x->ne[2] / w->ne[2], r3 = x->ne[3] / w->ne[3];
        for (int64_t i3 = 0; i3 < x->ne[3]; ++i3)
            for (int64_t i2 = 0; i2 < x->ne[2]; ++i2)
                gs.push_back({(const uint8_t*) at(w, 0, i2 / r2, i3 / r3), (int) ((i3 * x->ne[2] + i2) * t1), (int) t1});
    }
    run_groups(e, w->type, w->nb[1], rows, n, gs, nt);
}

void op_mul_mat_id(Engine& e, T* d) {
    const T* w = d->src[0], * x = d->src[1], * id = d->src[2];
    const int n = (int) w->ne[0], rows = (int) w->ne[1], nu = (int) id->ne[0], nt = (int) id->ne[1], nx = (int) x->ne[1];
    ready_inputs(e, x, w->type, n, nx * nt, [&](int t) { return (const char*) at(x, t % nx, t / nx); });
    // the picks, by expert
    std::vector<std::pair<int, int>>& v = e.picks;
    v.clear();
    for (int t = 0; t < nt; ++t)
        for (int k = 0; k < nu; ++k) {
            const int32_t ex = *(const int32_t*) ((const char*) id->data + k * id->nb[0] + t * id->nb[1]);
            if (ex < 0) { std::memset(at(d, k, t), 0, sizeof(float) * (size_t) rows); continue; }   // none here (the card works it out): zeros
            GGML_ASSERT(ex < w->ne[2]);
            v.push_back({ex, t * nu + k});
        }
    std::sort(v.begin(), v.end());
    const std::vector<ActRow> in(e.act.begin(), e.act.begin() + nx * nt);
    if (e.act.size() < v.size()) { e.act.resize(v.size()); e.out.resize(v.size()); }
    std::vector<Group>& gs = e.groups;
    gs.clear();
    for (size_t i = 0; i < v.size(); ++i) {
        if (i == 0 || v[i].first != v[i - 1].first) gs.push_back({(const uint8_t*) at(w, 0, v[i].first), (int) i, 0});
        ++gs.back().n;
        const int t = v[i].second / nu, k = v[i].second % nu;
        e.act[i] = in[(size_t) t * nx + k % nx];
        e.out[i] = (float*) at(d, k, t);
    }
    run_groups(e, w->type, w->nb[1], rows, n, gs, (int64_t) v.size());
}

// ---- attention -----------------------------------------------------------------------------------------------------------
// Keys and values are unpacked 32 positions at a time, once for a whole group of queries, and each query keeps a running
// softmax (its largest score so far, the sum, the weighted values). A few queries over a long context: the positions
// are split between the threads too, and the parts put together at the end.
void op_attn(Engine& e, T* d) {
    const T* q = d->src[0], * k = d->src[1], * v = d->src[2], * mask = d->src[3], * sinks = d->src[4];
    const float cap = pf(d, 2), scale = cap != 0 ? pf(d, 0) / cap : pf(d, 0);
    const int hk = (int) k->ne[0], hv = (int) v->ne[0], nq = (int) q->ne[1], nh = (int) q->ne[2], ns = (int) q->ne[3];
    const int nkh = (int) k->ne[2], g = nh / nkh, vg = nh / (int) v->ne[2], M = (int) k->ne[1];
    const int hkp = (hk + 15) / 16 * 16, hvp = (hv + 15) / 16 * 16;
    constexpr int TB = 32, QC = 128;
    const int per = g * nq;                             // queries that share a key head
    const int qn = (per + QC - 1) / QC, base = ns * nkh * qn;
    const double work = (double) per * nkh * ns * M * (hk + hv);
    int parts = 1;
    if (base < e.n_threads * 2 && work > 400000) parts = std::clamp((e.n_threads * 3 + base - 1) / base, 1, std::max(1, M / 128));
    const size_t rec = (size_t) hvp + 16;               // [largest, sum, .., values]
    const int64_t total = (int64_t) per * nkh * ns;
    float* acc = parts > 1 ? e.acc.f(rec * (size_t) total * parts) : nullptr;

    auto finish = [&](int h, int t, int s, float m, float l, const float* a) {
        if (sinks) {
            const float x = ((const float*) sinks->data)[h], nm = std::max(m, x);
            const float f = m == -kInf ? 0.0f : std::exp(m - nm);
            l = l * f + std::exp(x - nm);
            e.F->affine(hv, (float*) at(d, h, t, s), a, f / l, 0.0f);
            return;
        }
        e.F->affine(hv, (float*) at(d, h, t, s), a, l > 0 ? 1.0f / l : 0.0f, 0.0f);
    };
    auto tile = [&](int task, int th) {
        const int part = task % parts, b = task / parts, qc = b % qn, kh = b / qn % nkh, s = b / qn / nkh;
        const int q0 = qc * QC, n = std::min(QC, per - q0);
        const int p0 = (int) ((int64_t) M * part / parts) / TB * TB, p1 = part + 1 == parts ? M : (int) ((int64_t) M * (part + 1) / parts) / TB * TB;
        Local& L = e.loc[th];
        float* qs = L.a.f((size_t) n * hkp);
        float* own = acc ? acc + rec * ((size_t) ((int64_t) (s * nkh + kh) * per + q0) + (size_t) total * part) : L.b.f(rec * n);
        float* kt = L.c.f((size_t) TB * (2 * hkp + hvp) + (size_t) n * TB * 2);
        float* vt = kt + (size_t) TB * hkp, * sc = vt + (size_t) TB * hvp, * mk = sc + (size_t) n * TB, * tn = mk + (size_t) n * TB;
        const bool side = n >= 4;                       // enough queries to pay for turning the keys
        std::memset(kt, 0, sizeof(float) * TB * (hkp + hvp));
        for (int i = 0; i < n; ++i) {
            const int h = kh * g + (q0 + i) / nq, t = (q0 + i) % nq;
            float* o = qs + (size_t) i * hkp;
            to_floats(e, q->type, at(q, t, h, s), hk, o);
            e.F->affine(hk, o, o, scale, 0.0f);
            for (int j = hk; j < hkp; ++j) o[j] = 0;
            float* a = own + rec * i;
            std::memset(a, 0, sizeof(float) * rec);
            a[0] = -kInf;
        }
        const bool kd = k->type == GGML_TYPE_F32 && hk == hkp, vd = v->type == GGML_TYPE_F32 && hv == hvp;   // rows usable where they are
        const int same_v = vg == g;
        bool live[QC];
        for (int c = p0; c < p1; c += TB) {
            const int nb = std::min(TB, p1 - c);
            bool any = !mask;
            for (int i = 0; i < n; ++i) {
                live[i] = true;
                if (!mask) continue;
                const int h = kh * g + (q0 + i) / nq, t = (q0 + i) % nq;
                e.F->to_f32(GGML_TYPE_F16, (const uint8_t*) at(mask, t, h % mask->ne[2], s % mask->ne[3]) + 2 * (size_t) c, nb, mk + (size_t) i * TB);
                live[i] = e.F->max(nb, mk + (size_t) i * TB) != -kInf;
                any |= live[i];
            }
            if (!any) continue;
            const float* kp = kt; size_t ks = hkp;
            if (kd) { kp = (const float*) at(k, c, kh, s); ks = k->nb[1] / 4; }
            else for (int j = 0; j < nb; ++j) to_floats(e, k->type, at(k, c + j, kh, s), hk, kt + (size_t) j * hkp);
            if (side) { e.F->turn32(kp, ks, nb, hk, tn); e.F->scores32(qs, hkp, n, tn, hk, sc); }
            for (int i = 0; i < n; ++i) {
                if (!live[i]) continue;
                float* si = sc + (size_t) i * TB, * a = own + rec * i;
                if (!side) e.F->dots(qs + (size_t) i * hkp, kp, ks, nb, hkp, si);
                if (cap != 0) { e.F->unary(U_TANH, nb, si, si, 0, 0); e.F->affine(nb, si, si, cap, 0.0f); }
                if (mask) e.F->bin(B_ADD, nb, si, si, mk + (size_t) i * TB, false);
                const float bm = e.F->max(nb, si);
                if (bm == -kInf) { live[i] = false; continue; }
                if (bm > a[0]) {
                    if (a[0] != -kInf) { const float f = std::exp(a[0] - bm); a[1] *= f; e.F->affine(hv, a + 16, a + 16, f, 0.0f); }
                    a[0] = bm;
                }
                a[1] += e.F->expsum(nb, si, a[0]);
            }
            int have = -1;
            for (int i = 0; i < n; ++i) {
                if (!live[i]) continue;
                const int vh = same_v ? kh : (kh * g + (q0 + i) / nq) / vg;
                const float* vp = vt; size_t vs = hvp;
                if (vd) { vp = (const float*) at(v, c, vh, s); vs = v->nb[1] / 4; }
                else if (have != vh) { for (int j = 0; j < nb; ++j) to_floats(e, v->type, at(v, c + j, vh, s), hv, vt + (size_t) j * hvp); have = vh; }
                e.F->accum(own + rec * i + 16, sc + (size_t) i * TB, vp, vs, nb, hvp);
            }
        }
        if (parts == 1) for (int i = 0; i < n; ++i) finish(kh * g + (q0 + i) / nq, (q0 + i) % nq, s, own[rec * i], own[rec * i + 1], own + rec * i + 16);
    };
    if (work < 60000) for (int t = 0; t < base * parts; ++t) tile(t, 0);
    else e.pool->run(base * parts, tile);
    if (parts == 1) return;
    e.par(total, (double) hv * parts, [&](int64_t a, int64_t b, int) {
        for (int64_t i = a; i < b; ++i) {
            float* o = acc + rec * i;
            const float m0 = o[0];
            float m = m0;
            for (int p = 1; p < parts; ++p) m = std::max(m, acc[rec * (i + total * p)]);
            const int64_t in = i % ((int64_t) per * nkh);
            const int s = (int) (i / ((int64_t) per * nkh)), kh = (int) (in / per), qi = (int) (in % per);
            float* sum = o + 16;
            const float f0 = m0 == -kInf ? 0.0f : std::exp(m0 - m);
            float l = o[1] * f0;
            e.F->affine(hv, sum, sum, f0, 0.0f);
            for (int p = 1; p < parts; ++p) {
                const float* x = acc + rec * (i + total * p);
                if (x[0] == -kInf) continue;
                const float f = std::exp(x[0] - m);
                l += x[1] * f;
                e.F->mad(hv, sum, x + 16, f);
            }
            finish(kh * g + qi / nq, qi % nq, s, m, l, sum);
        }
    });
}

// ---- layers with a memory --------------------------------------------------------------------------------------------------
void op_ssm_conv(Engine& e, T* d) {
    const T* s = d->src[0], * c = d->src[1];
    const int nc = (int) c->ne[0];
    const int64_t nr = d->ne[0], nt = d->ne[1];
    e.par(d->ne[2] * nt, (double) nr * nc, [&](int64_t a, int64_t b, int) {
        for (int64_t j = a; j < b; ++j) {
            float* o = (float*) at(d, j % nt, j / nt);
            const char* x = at(s, 0, j / nt) + (j % nt) * 4;
            for (int64_t i = 0; i < nr; ++i) {
                const float* p = (const float*) (x + i * s->nb[1]), * w = (const float*) at(c, i);
                if (nc == 4) { o[i] = (p[0] * w[0] + p[1] * w[1]) + (p[2] * w[2] + p[3] * w[3]); continue; }
                float v = 0;
                for (int k = 0; k < nc; ++k) v += p[k] * w[k];
                o[i] = v;
            }
        }
    });
}
void op_ssm_scan(Engine& e, T* d) {
    const T* s = d->src[0], * x = d->src[1], * dt = d->src[2], * A = d->src[3], * B = d->src[4], * C = d->src[5];
    const int32_t* ids = (const int32_t*) d->src[6]->data;
    const int64_t nc = s->ne[0], nr = s->ne[1], nh = x->ne[1], ng = B->ne[1], nt = x->ne[2], nq = x->ne[3], K = pi(d, 0);
    const size_t head = (size_t) (nc * nr), seq = head * nh;
    float* y0 = (float*) d->data, * st = y0 + nr * nh * nt * nq;
    // each head and sequence on its own, through all its positions: its state stays in the core's cache
    e.par(nh * nq, (double) (nt * nr * nc * 3), [&](int64_t a, int64_t b, int th) {
        for (int64_t j = a; j < b; ++j) {
            const int64_t h = j % nh, q = j / nh, gr = h / (nh / ng);
            const float* from = (const float*) at(s, 0, h, ids[q]);
            float* o = st + (size_t) q * seq + (size_t) h * head;
            for (int64_t t = 0; t < nt; ++t) {
                const float z = *(const float*) ((const char*) dt->data + h * 4 + t * dt->nb[1] + q * dt->nb[2]);
                const float sp = z > 20.0f ? z : std::log1p(std::exp(z));
                const float* xp = (const float*) at(x, h, t, q), * bp = (const float*) at(B, gr, t, q), * cp = (const float*) at(C, gr, t, q);
                float* y = y0 + ((q * nt + t) * nh + h) * nr;
                const float* ap = (const float*) at(A, h);
                if (A->ne[0] == 1) {
                    const float da = std::exp(sp * ap[0]);
                    for (int64_t i = 0; i < nr; ++i) y[i] = e.F->ssm((int) nc, o + i * nc, from + i * nc, bp, cp, nullptr, da, xp[i] * sp);
                } else {
                    float* dv = e.loc[th].a.f((size_t) nc);
                    e.F->affine((int) nc, dv, ap, sp, 0.0f);
                    e.F->unary(U_EXP, (int) nc, dv, dv, 0, 0);
                    for (int64_t i = 0; i < nr; ++i) y[i] = e.F->ssm((int) nc, o + i * nc, from + i * nc, bp, cp, dv, 0.0f, xp[i] * sp);
                }
                const int64_t slot = nt - 1 - t;
                if (slot > 0 && slot < K) std::memcpy(o + (size_t) slot * nq * seq, o, head * 4);
                from = o;
            }
        }
    });
}
void op_delta_net(Engine& e, T* d) {
    const T* q = d->src[0], * k = d->src[1], * v = d->src[2], * g = d->src[3], * be = d->src[4], * s = d->src[5];
    const int64_t S = v->ne[0], H = v->ne[1], nt = v->ne[2], nq = v->ne[3], K = pi(d, 0);
    const bool vec = g->ne[0] == S;
    float* y0 = (float*) d->data, * st = y0 + S * H * nt * nq;
    const size_t snap = (size_t) (S * S * H * nq);
    const float scale = 1.0f / std::sqrt((float) S);
    const int64_t rq = nq / q->ne[3], rk = nq / k->ne[3];
    // A state's rows never meet: row j of the memory needs only its own past. So a row runs through all the positions
    // before the next one starts, and never leaves the core's first cache.
    constexpr int64_t RB = 16;
    const int64_t nb = (S + RB - 1) / RB;
    float* gx = e.acc.f((size_t) (nt * H * nq * (vec ? S : 1)));
    e.par(nt * H * nq, (double) (vec ? 4 * S : 8), [&](int64_t a, int64_t b, int) {
        for (int64_t i = a; i < b; ++i) {
            const float* p = (const float*) at(g, i % H, i / H % nt, i / H / nt);
            if (vec) e.F->unary(U_EXP, (int) S, gx + i * S, p, 0, 0); else gx[i] = std::exp(*p);
        }
    });
    e.par(H * nq * nb, (double) (RB * S * nt * 2), [&](int64_t a, int64_t b, int) {
        for (int64_t i = a; i < b; ++i) {
            const int64_t j0 = i % nb * RB, h = i / nb % H, sq = i / nb / H;
            for (int64_t j = j0; j < std::min(S, j0 + RB); ++j) {
                float* m = st + (size_t) ((sq * H + h) * S * S + j * S);
                std::memcpy(m, (const char*) s->data + sq * s->nb[3] + (h * S * S + j * S) * 4, (size_t) S * 4);
                for (int64_t t = 0; t < nt; ++t) {
                    const float* kp = (const float*) at(k, h % k->ne[1], t, sq / rk), * qp = (const float*) at(q, h % q->ne[1], t, sq / rq);
                    const float vv = ((const float*) at(v, h, t, sq))[j], bb = *(const float*) at(be, h, t, sq);
                    const int64_t gi = (sq * nt + t) * H + h;
                    y0[((sq * nt + t) * H + h) * S + j] = scale * e.F->delta((int) S, m, vec ? gx + gi * S : nullptr, vec ? 1.0f : gx[gi], kp, qp, vv, bb);
                    const int64_t slot = nt - 1 - t;
                    if (slot > 0 && slot < K) std::memcpy(m + (size_t) slot * snap, m, (size_t) S * 4);
                }
            }
        }
    });
}

// ---- DeepSeek V4's hyper-connections ---------------------------------------------------------------------------------------
void op_hc_comb(Engine& e, T* d) {
    const T* x = d->src[0], * sc = d->src[1], * ba = d->src[2];
    const int hc = (int) d->ne[0], it = pi(d, 1);
    const float eps = pf(d, 0), k = *(const float*) ((const char*) sc->data + 2 * sc->nb[0]);
    e.par(d->ne[2], (double) hc * (hc + 4) * it * 8, [&](int64_t a, int64_t b, int) {
        for (int64_t t = a; t < b; ++t) {
            float m[16];
            for (int r = 0; r < hc; ++r) {
                float mx = -kInf;
                for (int c = 0; c < hc; ++c) {
                    const int i = 2 * hc + r * hc + c;
                    m[r * hc + c] = *(const float*) (at(x, t) + i * x->nb[0]) * k + *(const float*) ((const char*) ba->data + i * ba->nb[0]);
                    mx = std::max(mx, m[r * hc + c]);
                }
                for (int c = 0; c < hc; ++c) m[r * hc + c] -= mx;
            }
            for (int i = hc * hc; i < 16; ++i) m[i] = 0;
            e.F->unary(U_EXP, 16, m, m, 0, 0);
            for (int r = 0; r < hc; ++r) {
                float sum = 0;
                for (int c = 0; c < hc; ++c) sum += m[r * hc + c];
                const float f = 1.0f / sum;
                for (int c = 0; c < hc; ++c) m[r * hc + c] = m[r * hc + c] * f + eps;
            }
            // columns, then rows and columns by turns, until each adds up to one
            auto even = [&](int step, int next) {
                for (int i = 0; i < hc; ++i) {
                    float sum = eps;
                    for (int j = 0; j < hc; ++j) sum += m[i * next + j * step];
                    const float f = 1.0f / sum;
                    for (int j = 0; j < hc; ++j) m[i * next + j * step] *= f;
                }
            };
            even(hc, 1);
            for (int i = 1; i < it; ++i) { even(1, hc); even(hc, 1); }
            for (int r = 0; r < hc; ++r) for (int c = 0; c < hc; ++c) *(float*) (at(d, r, t) + c * d->nb[0]) = m[r * hc + c];
        }
    });
}
void op_hc_pre(Engine& e, T* d) {
    const T* x = d->src[0], * w = d->src[1];
    const int n = (int) d->ne[0], hc = (int) x->ne[1];
    const float scale = pf(d, 0);
    const bool gated = pi(d, 1) != 0;
    e.par(d->ne[1], (double) n * hc * (gated ? 5 : 1), [&](int64_t a, int64_t b, int th) {
        for (int64_t t = a; t < b; ++t) {
            float* o = e.loc[th].b.f((size_t) n);       // (its own row: x may lie where the result goes)
            std::memset(o, 0, (size_t) n * 4);
            for (int h = 0; h < hc; ++h) {
                const float* xp = frow(e, x, at(x, h, t), e.loc[th].a);
                if (gated) {
                    float* s = e.loc[th].c.f((size_t) n);
                    e.F->unary(U_SIGMOID, n, s, frow(e, w, at(w, h, t), e.loc[th].d), 0, 0);
                    e.F->bin(B_MUL, n, s, s, xp, false);
                    e.F->mad(n, o, s, scale);
                } else e.F->mad(n, o, xp, scale * *(const float*) (at(w, t) + h * w->nb[0]));
            }
            put_row(e, d, o, at(d, t));
        }
    });
}
void op_hc_post(Engine& e, T* d) {
    const T* x = d->src[0], * res = d->src[1], * po = d->src[2], * co = d->src[3];
    const int n = (int) d->ne[0], hc = (int) d->ne[1];
    e.par(d->ne[2], (double) n * hc * (hc + 1), [&](int64_t a, int64_t b, int th) {
        for (int64_t t = a; t < b; ++t) {
            float* o = e.loc[th].b.f((size_t) n * hc);  // (all streams first: the residual may lie where the result goes)
            const float* xp = frow(e, x, at(x, t), e.loc[th].a);
            for (int h = 0; h < hc; ++h) {
                float* y = o + (size_t) h * n;
                e.F->affine(n, y, xp, *(const float*) (at(po, t) + h * po->nb[0]), 0.0f);
                if (!co) { e.F->mad(n, y, frow(e, res, at(res, h, t), e.loc[th].c), 1.0f); continue; }
                for (int r = 0; r < hc; ++r) e.F->mad(n, y, frow(e, res, at(res, r, t), e.loc[th].c), *(const float*) (at(co, r, t) + h * co->nb[0]));
            }
            for (int h = 0; h < hc; ++h) put_row(e, d, o + (size_t) h * n, at(d, h, t));
        }
    });
}

// ---- the experts' mailbox (the worker that runs experts in RAM reads it) -------------------------------------------------------
ggml_moe_mailbox* mailbox(const T* t) { return (ggml_moe_mailbox*) (uintptr_t) ((uint64_t) (uint32_t) pi(t, 0) | (uint64_t) (uint32_t) pi(t, 1) << 32); }
void op_moe_post(T* d) {
    ggml_moe_mailbox* mb = mailbox(d);
    const T* x = d->src[0], * id = d->src[1], * w = d->src[2], * map = d->src[3];
    const int nt = (int) id->ne[1], nu = (int) id->ne[0], xd = (int) x->ne[0], hot = pi(d, 2);
    GGML_ASSERT(nt <= mb->max_tok && nu == mb->n_used && xd == mb->x_dim);
    char* b = (char*) mb;
    std::memcpy(b + ggml_moe_mailbox_ids_off(nu, mb->max_tok), id->data, (size_t) 4 * nu * nt);
    std::memcpy(b + ggml_moe_mailbox_w_off(nu, mb->max_tok), w->data, (size_t) 4 * nu * nt);
    std::memcpy(b + ggml_moe_mailbox_x_off(nu, mb->max_tok), x->data, (size_t) 4 * xd * nt);
    const int32_t* in = (const int32_t*) id->data;
    int32_t* out = (int32_t*) d->data;
    if (!map) std::memcpy(out, in, (size_t) 4 * nu * nt);
    else for (int t = 0; t < nt; ++t) {
        // each pick's place in the VRAM part; a place outside it or taken twice becomes the first one no pick has
        int32_t* o = out + (size_t) t * nu;
        for (int k = 0; k < nu; ++k) o[k] = ((const int32_t*) map->data)[in[(size_t) t * nu + k]];
        for (int k = 0; k < nu; ++k) {
            if (o[k] >= 0 && o[k] < hot && std::find(o, o + k, o[k]) == o + k) continue;
            for (int32_t c = 0; c < hot; ++c) if (std::find(o, o + nu, c) == o + nu) { o[k] = c; break; }
        }
    }
    mb->n_tok = nt;
    std::atomic_thread_fence(std::memory_order_release);
    mb->posted = mb->posted + 1;
}
void op_moe_wait(T* d) {
    ggml_moe_mailbox* mb = mailbox(d);
    const uint32_t want = mb->posted;
    const size_t n = (size_t) (d->ne[0] * d->ne[1]) * 4;
    const int64_t t0 = ggml_time_us();
    while (mb->done != want)
        if (ggml_time_us() - t0 > 10000000) { mb->failed = 1; std::memset(d->data, 0, n); return; }   // (no answer in 10 s)
    std::atomic_thread_fence(std::memory_order_acquire);
    std::memcpy(d->data, (const char*) mb + ggml_moe_mailbox_out_off(mb->n_used, mb->max_tok, mb->x_dim), n);
}

// ---- one node --------------------------------------------------------------------------------------------------------------------
template <class Fn> void on_each(Engine& e, int want, Fn&& fn) {
    const int n = want == GGML_N_TASKS_MAX ? e.n_threads : std::min(want, e.n_threads);
    if (n <= 1) { fn(0, 1); return; }
    e.pool->run_each([&](int th) { if (th < n) fn(th, n); });
}
bool run_node(Engine& e, T* d) {
    switch (d->op) {
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: return true;
        case GGML_OP_ADD: op_bin(e, d, B_ADD); return true;
        case GGML_OP_SUB: op_bin(e, d, B_SUB); return true;
        case GGML_OP_MUL: op_bin(e, d, B_MUL); return true;
        case GGML_OP_DIV: op_bin(e, d, B_DIV); return true;
        case GGML_OP_ADD_ID: op_add_id(e, d); return true;
        case GGML_OP_SCALE: { const float s = pf(d, 0), b = pf(d, 1); each_row(e, d, 1, [&](const float* x, float* o, Ix, int) { e.F->affine((int) d->ne[0], o, x, s, b); }); return true; }
        case GGML_OP_UNARY: op_unary(e, d, unary_of(ggml_get_unary_op(d))); return true;
        case GGML_OP_SQR: op_unary(e, d, U_SQR); return true;
        case GGML_OP_SQRT: op_unary(e, d, U_SQRT); return true;
        case GGML_OP_LOG: op_unary(e, d, U_LOG); return true;
        case GGML_OP_CLAMP: op_unary(e, d, U_CLAMP, pf(d, 0), pf(d, 1)); return true;
        case GGML_OP_GLU: op_glu(e, d); return true;
        case GGML_OP_DUP: case GGML_OP_CPY: case GGML_OP_CONT: op_copy(e, d); return true;
        case GGML_OP_REPEAT: op_repeat(e, d); return true;
        case GGML_OP_CONCAT: op_concat(e, d); return true;
        case GGML_OP_GET_ROWS: op_get_rows(e, d); return true;
        case GGML_OP_SET_ROWS: op_set_rows(e, d); return true;
        case GGML_OP_PAD: op_pad(e, d); return true;
        case GGML_OP_NORM: case GGML_OP_RMS_NORM: case GGML_OP_L2_NORM: {
            const int kind = d->op == GGML_OP_NORM ? N_LAYER : d->op == GGML_OP_RMS_NORM ? N_RMS : N_L2;
            each_row(e, d, 2, [&](const float* x, float* o, Ix, int) { e.F->norm(kind, (int) d->ne[0], o, x, pf(d, 0)); });
            return true;
        }
        case GGML_OP_SOFT_MAX: op_softmax(e, d); return true;
        case GGML_OP_SUM_ROWS: case GGML_OP_MEAN: op_reduce(e, d); return true;
        case GGML_OP_ARGMAX: op_argmax(e, d); return true;
        case GGML_OP_ARGSORT: case GGML_OP_TOP_K: op_sort(e, d); return true;
        case GGML_OP_DIAG_MASK_INF: op_diag_mask(e, d); return true;
        case GGML_OP_ARANGE: { float* o = (float*) d->data; for (int64_t i = 0; i < d->ne[0]; ++i) o[i] = pf(d, 0) + pf(d, 2) * (float) i; return true; }
        case GGML_OP_FILL:
            e.par(rows_of(d), (double) d->ne[0], [&](int64_t a, int64_t b, int th) {
                float* o = e.loc[th].a.f((size_t) d->ne[0]);
                std::fill(o, o + d->ne[0], pf(d, 0));
                for (int64_t r = a; r < b; ++r) { const Ix i = ix(d, r); put_row(e, d, o, at(d, i.i1, i.i2, i.i3)); }
            });
            return true;
        case GGML_OP_ROPE: op_rope(e, d); return true;
        case GGML_OP_MUL_MAT: op_mul_mat(e, d); return true;
        case GGML_OP_MUL_MAT_ID: op_mul_mat_id(e, d); return true;
        case GGML_OP_FLASH_ATTN_EXT: op_attn(e, d); return true;
        case GGML_OP_SSM_CONV: op_ssm_conv(e, d); return true;
        case GGML_OP_SSM_SCAN: op_ssm_scan(e, d); return true;
        case GGML_OP_GATED_DELTA_NET: op_delta_net(e, d); return true;
        case GGML_OP_DSV4_HC_COMB: op_hc_comb(e, d); return true;
        case GGML_OP_DSV4_HC_PRE: op_hc_pre(e, d); return true;
        case GGML_OP_DSV4_HC_POST: op_hc_post(e, d); return true;
        case GGML_OP_MOE_POST: op_moe_post(d); return true;
        case GGML_OP_MOE_WAIT: op_moe_wait(d); return true;
        case GGML_OP_MAP_CUSTOM1: { ggml_map_custom1_op_params p; std::memcpy(&p, d->op_params, sizeof(p)); on_each(e, p.n_tasks, [&](int i, int n) { p.fun(d, d->src[0], i, n, p.userdata); }); return true; }
        case GGML_OP_MAP_CUSTOM2: { ggml_map_custom2_op_params p; std::memcpy(&p, d->op_params, sizeof(p)); on_each(e, p.n_tasks, [&](int i, int n) { p.fun(d, d->src[0], d->src[1], i, n, p.userdata); }); return true; }
        case GGML_OP_MAP_CUSTOM3: { ggml_map_custom3_op_params p; std::memcpy(&p, d->op_params, sizeof(p)); on_each(e, p.n_tasks, [&](int i, int n) { p.fun(d, d->src[0], d->src[1], d->src[2], i, n, p.userdata); }); return true; }
        case GGML_OP_CUSTOM: { ggml_custom_op_params p; std::memcpy(&p, d->op_params, sizeof(p)); on_each(e, p.n_tasks, [&](int i, int n) { p.fun(d, i, n, p.userdata); }); return true; }
        default: return false;
    }
}

// What the engine takes. Anything else is refused by name when the graph is made, never worked out wrongly.
bool takes(const T* d) {
    const T* a = d->src[0], * b = d->src[1];
    auto fl = [](const T* t) { return !t || is_flt(t->type); };
    switch (d->op) {
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
        case GGML_OP_MOE_POST: case GGML_OP_MOE_WAIT: case GGML_OP_ARGSORT: case GGML_OP_TOP_K: case GGML_OP_ARGMAX:
        case GGML_OP_MAP_CUSTOM1: case GGML_OP_MAP_CUSTOM2: case GGML_OP_MAP_CUSTOM3: case GGML_OP_CUSTOM: return true;
        case GGML_OP_ADD: case GGML_OP_SUB: case GGML_OP_MUL: case GGML_OP_DIV: case GGML_OP_ADD_ID: return fl(a) && fl(b) && fl(d);
        case GGML_OP_SCALE: case GGML_OP_SQR: case GGML_OP_SQRT: case GGML_OP_LOG: case GGML_OP_CLAMP: case GGML_OP_NORM:
        case GGML_OP_RMS_NORM: case GGML_OP_L2_NORM: case GGML_OP_DIAG_MASK_INF: case GGML_OP_FILL: return fl(a) && fl(d);
        case GGML_OP_ARANGE: return d->type == GGML_TYPE_F32;
        case GGML_OP_SUM_ROWS: case GGML_OP_MEAN: return fl(a) && d->type == GGML_TYPE_F32;
        case GGML_OP_UNARY: return fl(a) && fl(d) && unary_of(ggml_get_unary_op(d)) >= 0;
        case GGML_OP_GLU: return fl(a) && fl(b) && fl(d) && glu_of(pi(d, 0)) >= 0;
        case GGML_OP_DUP: case GGML_OP_CPY: case GGML_OP_CONT:
            if (a->type == d->type) return ggml_blck_size(a->type) == 1 || ggml_are_same_shape(a, d) || (ggml_is_contiguous(a) && ggml_is_contiguous(d));
            return (is_flt(a->type) || ggml_is_quantized(a->type)) && (is_flt(d->type) || (ggml_is_quantized(d->type) && !ggml_quantize_requires_imatrix(d->type)));
        case GGML_OP_REPEAT: case GGML_OP_CONCAT: return ggml_blck_size(d->type) == 1;
        case GGML_OP_GET_ROWS: return d->type == a->type || (d->type == GGML_TYPE_F32 && (is_flt(a->type) || ggml_is_quantized(a->type)));
        case GGML_OP_SET_ROWS: return a->type == d->type || (fl(a) && (is_flt(d->type) || (ggml_is_quantized(d->type) && !ggml_quantize_requires_imatrix(d->type))));
        case GGML_OP_PAD: return a->type == GGML_TYPE_F32 && pi(d, 8) == 0;
        case GGML_OP_SOFT_MAX: return fl(a) && fl(b) && fl(d) && pf(d, 1) == 0.0f;
        case GGML_OP_ROPE: return fl(a) && fl(d);
        case GGML_OP_MUL_MAT: case GGML_OP_MUL_MAT_ID:
            return type_ok(a->type) && fl(b) && d->type == GGML_TYPE_F32 && d->nb[0] == 4 && a->nb[0] == ggml_type_size(a->type) && pi(d, 1) == 0;
        case GGML_OP_FLASH_ATTN_EXT:
            return fl(a) && flat_row(a) && flat_row(b) && flat_row(d->src[2]) && pf(d, 1) == 0.0f && a->ne[2] % b->ne[2] == 0 && a->ne[2] % d->src[2]->ne[2] == 0;
        case GGML_OP_SSM_CONV: case GGML_OP_GATED_DELTA_NET: case GGML_OP_DSV4_HC_COMB: case GGML_OP_DSV4_HC_PRE: case GGML_OP_DSV4_HC_POST:
            return a->type == GGML_TYPE_F32 && d->type == GGML_TYPE_F32;
        case GGML_OP_SSM_SCAN: return a->type == GGML_TYPE_F32 && (pi(d, 0) == 1 || d->src[3]->ne[0] == 1);
        default: return false;
    }
}

// ---- the device, as the graph code sees it -----------------------------------------------------------------------------------------
Engine* eng(ggml_backend_t b) { return (Engine*) b->context; }
ggml_status compute(ggml_backend_t b, ggml_cgraph* g) {
    Engine& e = *eng(b);
    e.ready();
    for (int i = 0; i < g->n_nodes; ++i) {
        T* d = g->nodes[i];
        if (!(d->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(d)) continue;
        if (!run_node(e, d)) { GGML_LOG_ERROR("tierlm-cpu: the step \"%s\" (%s) isn't one the processor engine has\n", ggml_op_desc(d), d->name); return GGML_STATUS_FAILED; }
        if (e.abort && e.abort(e.abort_data)) return GGML_STATUS_ABORTED;
    }
    return GGML_STATUS_SUCCESS;
}
void set_threads(ggml_backend_t b, int n, const int* cpus, int n_cpus) {
    Engine& e = *eng(b);
    n = std::max(1, n);
    std::vector<int> c(cpus, cpus + (cpus ? n_cpus : 0));
    if (e.pool && e.n_threads == n && e.cpus == c) return;
    e.pool.reset();
    e.n_threads = n;
    e.cpus = std::move(c);
}
void set_n_threads(ggml_backend_t b, int n) { set_threads(b, n, nullptr, 0); }
void set_abort(ggml_backend_t b, ggml_abort_callback f, void* u) { eng(b)->abort = f; eng(b)->abort_data = u; }

ggml_guid_t guid() { static ggml_guid g = {0x74, 0x69, 0x65, 0x72, 0x6c, 0x6d, 0x2d, 0x63, 0x70, 0x75, 0x2d, 0x31, 0x9a, 0x51, 0xc3, 0x07}; return &g; }
ggml_backend_t dev_init(ggml_backend_dev_t dev, const char*) {
    static const ggml_backend_i face = [] {
        ggml_backend_i f = {};
        f.get_name = [](ggml_backend_t) { return "CPU"; };
        f.free = [](ggml_backend_t b) { delete eng(b); delete b; };
        f.graph_compute = compute;
        return f;
    }();
    auto* e = new Engine;
    e->n_threads = GGML_DEFAULT_N_THREADS;
    return new ggml_backend{guid(), face, dev, e};
}
const char* cpu_brand() {
    static const std::string s = [] {
        char r[49] = {0};
#ifdef _WIN32
        int a[4];
        __cpuid(a, (int) 0x80000000);
        if ((unsigned) a[0] >= 0x80000004u) for (int i = 0; i < 3; ++i) { __cpuid(a, (int) (0x80000002u + i)); std::memcpy(r + 16 * i, a, 16); }
#endif
        std::string t(r);
        t.erase(0, std::min(t.find_first_not_of(' '), t.size()));
        while (!t.empty() && t.back() == ' ') t.pop_back();
        return t.empty() ? std::string("CPU") : t;
    }();
    return s.c_str();
}
void dev_memory(ggml_backend_dev_t, size_t* free, size_t* total) {
#ifdef _WIN32
    MEMORYSTATUSEX m; m.dwLength = sizeof(m);
    GlobalMemoryStatusEx(&m);
    *total = m.ullTotalPhys; *free = m.ullAvailPhys;
#else
    const size_t pg = (size_t) sysconf(_SC_PAGE_SIZE);
    *total = (size_t) sysconf(_SC_PHYS_PAGES) * pg; *free = (size_t) sysconf(_SC_AVPHYS_PAGES) * pg;
#endif
}

// the RAM experts' worker (moe_worker.h) takes a row product a row at a time: an input packed as our kernels read it
// (codes, scales, sums: 116 bytes for each 32 numbers) travels as the "I32" type, 128 bytes for each 32
template <int TY> void row_dot(int n, float* s, size_t, const void* x, size_t, const void* y, size_t, int) {
    ActRow a;
    if (ggml_blck_size((ggml_type) TY) > 1) view_act(n, (const uint8_t*) y, a); else a.x = (const float*) y;
    float* o[1] = {s};
    rows(TY, (const uint8_t*) x, 0, 1, n, &a, 1, o);
}
void pack_row(const float* x, void* y, int64_t n) { ActRow a; pack_act(*kernels(cpu_level()).f, x, (int) n, (uint8_t*) y, a); }
template <int... I> void fill_traits(ggml_type_traits_cpu* t, std::integer_sequence<int, I...>) {
    ((type_ok(I) ? (void) (t[I] = {nullptr, row_dot<I>, ggml_blck_size((ggml_type) I) > 1 ? GGML_TYPE_I32 : GGML_TYPE_F32, 1}) : (void) 0), ...);
}
const ggml_type_traits_cpu* traits(ggml_type t) {
    static const std::vector<ggml_type_traits_cpu> v = [] {
        std::vector<ggml_type_traits_cpu> r(GGML_TYPE_COUNT, ggml_type_traits_cpu{});
        fill_traits(r.data(), std::make_integer_sequence<int, GGML_TYPE_COUNT>());
        r[GGML_TYPE_I32].from_float = pack_row;
        return r;
    }();
    return &v[t];
}
void swiglu(int n, float* o, const float* g, const float* u) { kernels(cpu_level()).f->glu(G_SWIGLU, n, o, g, u, 0, 0); }

ggml_backend_feature* features(ggml_backend_reg_t) {
    static std::vector<ggml_backend_feature> v = [] {
        std::vector<ggml_backend_feature> r;
        const int l = cpu_level();
        if (l >= L_AVX2) for (const char* n : {"AVX2", "FMA", "F16C"}) r.push_back({n, "1"});
        if (l == L_AVX2_VNNI) r.push_back({"AVX_VNNI", "1"});
        if (l >= L_AVX512) r.push_back({"AVX512", "1"});
        if (l >= L_AVX512_VNNI) r.push_back({"AVX512_VNNI", "1"});
        r.push_back({nullptr, nullptr});
        return r;
    }();
    return v.data();
}
void* proc(ggml_backend_reg_t, const char* n) {
    auto is = [&](const char* s) { return std::strcmp(n, s) == 0; };
    if (is("tierlm_cpu_set_threads")) return (void*) set_threads;
    if (is("ggml_backend_set_n_threads")) return (void*) set_n_threads;
    if (is("ggml_backend_get_features")) return (void*) features;
    if (is("ggml_backend_set_abort_callback")) return (void*) set_abort;
    if (is("ggml_backend_cpu_type_traits")) return (void*) traits;
    if (is("ggml_backend_cpu_vec_swiglu_f32")) return (void*) swiglu;
    return nullptr;
}
} // namespace

extern "C" ggml_backend_reg* tierlm_cpu_reg() {
    static ggml_backend_device dev = [] {
        ggml_backend_device d = {};
        d.iface.get_name = [](ggml_backend_dev_t) { return "CPU"; };
        d.iface.get_description = [](ggml_backend_dev_t) { return cpu_brand(); };
        d.iface.get_memory = dev_memory;
        d.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_CPU; };
        d.iface.get_props = [](ggml_backend_dev_t v, ggml_backend_dev_props* p) {
            *p = {};
            p->name = "CPU"; p->description = cpu_brand(); p->type = GGML_BACKEND_DEVICE_TYPE_CPU;
            dev_memory(v, &p->memory_free, &p->memory_total);
            p->caps.buffer_from_host_ptr = true;
            p->caps.mmap_support = true;
        };
        d.iface.init_backend = dev_init;
        d.iface.get_buffer_type = [](ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); };
        d.iface.buffer_from_host_ptr = [](ggml_backend_dev_t, void* p, size_t n, size_t) { return ggml_backend_cpu_buffer_from_ptr(p, n); };
        d.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor* t) { return takes(t); };
        d.iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return ggml_backend_buft_is_host(b); };
        return d;
    }();
    static ggml_backend_reg reg = [] {
        ggml_backend_reg r = {};
        r.api_version = GGML_BACKEND_API_VERSION;
        r.iface.get_name = [](ggml_backend_reg_t) { return "CPU"; };
        r.iface.get_device_count = [](ggml_backend_reg_t) { return (size_t) 1; };
        r.iface.get_device = [](ggml_backend_reg_t, size_t) { return &dev; };
        r.iface.get_proc_address = proc;
        return r;
    }();
    dev.reg = &reg;
    return &reg;
}
