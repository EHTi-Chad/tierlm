// gemma4 family: the host side of the decode step (g4.h). Records one window of 1-16 tokens as launches of the kernel
// library's shared blocks and the family's few own kernels (g4_kernels.cuh):
//
//   k_g4_args (positions, sliding lists) -> k_g4_embed -> [E2B/E4B: per_layer_model_proj product, k_g4_ple_in] -> per layer:
//     k_hc_norm (attn_norm) -> q | k | v products (k_wgemv_epi WE_STORE, grouped by type) -> k_g4_attn_prep ->
//       k_attn (library, heads <= 256; sliding layers through its pick list) or k_g4_attn<512> -> k_attn_comb (library) ->
//       out product (WE_STORE) -> k_g4_post (post_attention_norm, add)
//     dense: k_hc_norm (ffn_norm) -> k_g4_exp_gate_up (topk 0: the MLP as the shared slot alone) -> k_exp_down (library,
//       stored) -> k_g4_post (post_ffw_norm, add, output scale)
//     MoE: k_g4_norm3 (MLP / router / experts inputs) -> MLP as above (stored) -> k_router (library: softmax, top k,
//       renormalised) -> k_g4_exp_gate_up -> k_exp_down (library; each expert's scale as its output scale) ->
//       k_g4_post (both paths normed, summed, normed, added, output scale)
//     E2B/E4B: inp_gate product -> k_g4_gelu_mul_q -> proj product -> k_g4_post (post_norm, add, output scale)
//   -> k_hc_norm (output_norm) -> head product into the logits -> k_g4_softcap.
//
// No running state: the caches are rows by position (rings on sliding layers), so a check needs no undo and its unkept
// rows are written over by the next window. One recording per width serves plain windows and checks alike.
#include "g4.h"
#include "g4_kernels.cuh"
#include "../../kernels/wgemv_epi.cuh"
#include "../../kernels/hc.cuh"
#include "../../kernels/router.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(TLM_HIP) && !defined(TLM_HOST_EMU)
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#endif
#if defined(TLM_HOST_EMU)
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
#endif

namespace tlm {
namespace g4 {

// ---- the few runtime calls, two ways ----
enum CopyKind { H2D, D2H, D2D };
#if defined(TLM_HOST_EMU)
typedef void * rstream_t;
static bool r_alloc(void ** p, size_t n) { *p = std::calloc(1, n < 16 ? 16 : n); return *p != nullptr; }
static void r_free(void * p) { std::free(p); }
static bool r_alloc_host(void ** p, size_t n) { return r_alloc(p, n); }
static void r_free_host(void * p) { std::free(p); }
static void r_copy(void * d, const void * s, size_t n, CopyKind, rstream_t) { std::memcpy(d, s, n); }
static void r_zero(void * d, size_t n, rstream_t) { std::memset(d, 0, n); }
static bool r_sync(rstream_t, std::string &) { return true; }
#else
typedef cudaStream_t rstream_t;
// (the zeroing runs on the legacy default stream, which a non-blocking stream doesn't wait for: wait for it here, or a copy
// queued on the engine's stream right after could land first and be zeroed; see qwen4exp's r_alloc, Dec 21)
static bool r_alloc(void ** p, size_t n) {
    if (cudaMalloc(p, n < 16 ? 16 : n) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return cudaMemset(*p, 0, n < 16 ? 16 : n) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}
static void r_free(void * p) { cudaFree(p); }
static bool r_alloc_host(void ** p, size_t n) { if (cudaMallocHost(p, n < 16 ? 16 : n) != cudaSuccess) { (void) cudaGetLastError(); return false; } std::memset(*p, 0, n); return true; }
static void r_free_host(void * p) { cudaFreeHost(p); }
static void r_copy(void * d, const void * s, size_t n, CopyKind k, rstream_t st) {
    cudaMemcpyAsync(d, s, n, k == H2D ? cudaMemcpyHostToDevice : k == D2H ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, st);
}
static void r_zero(void * d, size_t n, rstream_t st) { cudaMemsetAsync(d, 0, n, st); }
static bool r_sync(rstream_t st, std::string & err) {
    const cudaError_t e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) { err = std::string("the step failed: ") + cudaGetErrorString(e); return false; }
    return true;
}
#endif

// The weight types the kernels are made for: what Gemma 4 files use (Q4_K_M / UD-Q4_K_XL / Q8_0 / QAT Q4_0 / BF16).
// Any other type refuses at create and the old path runs the model.
#define G4_TYPES(X) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_0) X(T_Q2_K) X(T_Q3_K) X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) \
    X(T_IQ4_NL) X(T_IQ4_XS) X(T_MXFP4)
#define G4_FTYPES(X) X(T_F32) X(T_F16) X(T_BF16)
static bool qtype_ok(int t) {
#define X(T) if (t == T) return true;
    G4_TYPES(X)
#undef X
    return false;
}
static bool ftype_ok(int t) { return t == T_F32 || t == T_F16 || t == T_BF16; }
static bool wtype_ok(int t) { return qtype_ok(t) || ftype_ok(t); }
static size_t mat_bytes(const Mat & w) { return w.ne2 > 1 ? w.nb2 * (size_t) w.ne2 : w.nb1 * (size_t) w.ne1; }

std::string graph_line_text(const Engine::GraphLine & g) {
    char b[160];
    std::snprintf(b, sizeof b, "graph: %s tokens %d nodes %d hash %016llx", g.kind.c_str(), g.width, g.nodes, (unsigned long long) g.hash);
    return b;
}

struct StepIn { int32_t n; int32_t pad; int64_t pos0; };   // standalone: the host's StepArgs fields

class Impl final : public Engine {
public:
    Model m;
    Options o;
    std::string err;
    bool family = false;
    rstream_t stream{};
    bool own_stream = false;
#if !defined(TLM_HOST_EMU)
    cudaGraphExec_t graphs[WMAX + 1] = {};
    int cc_major = 0;
#endif
    bool pdl = false;
    int sms = 8;

    // ---- working memory (one arena) ----
    void * arena = nullptr;
    bool own_arena = false;
    Step * d_step = nullptr;
    StepIn * d_in = nullptr;
    float * X = nullptr, * xn = nullptr, * rn = nullptr;
    A8g * xq = nullptr, * rq = nullptr, * eq = nullptr, * oq = nullptr, * actq = nullptr, * pq = nullptr;
    float * qf = nullptr, * kf = nullptr, * vf = nullptr, * qbuf = nullptr;
    float * part_o = nullptr, * part_m = nullptr, * part_l = nullptr;
    int * swsel = nullptr, * swinfo = nullptr;
    float * y1 = nullptr, * y2 = nullptr, * yd = nullptr, * rlog = nullptr, * wsel = nullptr;
    int * sel = nullptr, * rcnt = nullptr, * ecnt = nullptr;
    float * pr = nullptr, * pl = nullptr, * pg = nullptr;
    float * embd = nullptr, * plerows = nullptr, * logits = nullptr;
    int32_t * tok = nullptr;
    // pinned host memory (standalone)
    StepIn * h_in = nullptr;
    float * h_embd = nullptr, * h_ple = nullptr, * h_logits = nullptr, * h_hid = nullptr;
    int32_t * h_tok = nullptr;

    // sizes
    int E = 0, NL = 0, nh = 0, hdmax = 0, kvmax = 0, Fmax = 0, NU = 0, P = 0, vstride = 0, nswa_list = 0, ring_swa = 0;
    bool moe = false, any_swa = false;

    // ---- check G: launches hashed as recorded ----
    struct Range { uintptr_t lo, hi; int id; };
    std::vector<Range> ranges;
    bool hashing = false;
    uint64_t hsh = 0;
    int nodes = 0;
    std::vector<GraphLine> glines;

    bool fail(const std::string & why) { if (err.empty()) err = why; return false; }
    const std::string & error() const override { return err; }

    void add_range(const void * p, size_t bytes) { if (p && bytes) ranges.push_back({(uintptr_t) p, (uintptr_t) p + bytes, (int) ranges.size()}); }
    void feed(uint64_t v) { for (int i = 0; i < 8; ++i) { hsh ^= (v >> (8 * i)) & 0xff; hsh *= 0x100000001b3ull; } }
    void feed_text(const char * s) { for (; *s; ++s) { hsh ^= (uint8_t) *s; hsh *= 0x100000001b3ull; } hsh ^= 0; hsh *= 0x100000001b3ull; }
    void feed_word(uint64_t w) {
        for (const Range & r : ranges) if (w >= r.lo && w < r.hi) { feed((uint64_t) r.id); feed(w - r.lo); return; }
        feed(w);
    }
    void feed_arg(const void * a, size_t n) {
        for (size_t i = 0; i < n; i += 8) { uint64_t w = 0; std::memcpy(&w, (const char *) a + i, n - i < 8 ? n - i : 8); feed_word(w); }
    }
    void begin_hash() { hashing = true; hsh = 0xcbf29ce484222325ull; nodes = 0; }
    void end_hash(const char * kind, int width) {
        hashing = false;
        for (const GraphLine & g : glines) if (g.kind == kind && g.width == width) return;
        glines.push_back({kind, width, nodes, hsh});
        if (o.graph_hash) std::fprintf(stderr, "%s\n", graph_line_text(glines.back()).c_str());
    }
    bool have_line(const char * kind, int width) const { for (const GraphLine & g : glines) if (g.kind == kind && g.width == width) return true; return false; }
    void copy(void * d, const void * s, size_t n, CopyKind k) {
        if (hashing) {
            ++nodes; feed_text("copy"); feed(n);
            if (k == H2D) feed(~0ull); else feed_word((uint64_t) (uintptr_t) s);
            if (k == D2H) feed(~0ull); else feed_word((uint64_t) (uintptr_t) d);
        }
        r_copy(d, s, n, k, stream);
    }

    template <typename... KA, typename... A>
    void go(const char * name, void (*k)(KA...), dim3 g, dim3 b, size_t smem, A... args) {
        if (hashing) {
            ++nodes;
            feed_text(name);
            feed(g.x); feed(g.y); feed(g.z); feed(b.x); feed(b.y); feed(b.z); feed(smem);
            size_t total = 0;
            ((total += (sizeof(KA) + 7) / 8 * 8), ...);
            feed(total);
            ([&] { const KA t = static_cast<KA>(args); feed_arg(&t, sizeof(KA)); }(), ...);
        }
        if (!err.empty()) return;
#if defined(TLM_HOST_EMU)
        ::tlm_emu::launch(::tlm_emu::dim(g.x, g.y, g.z), ::tlm_emu::dim(b.x, b.y, b.z), smem, [&]() { k(static_cast<KA>(args)...); });
#else
        if (tlm_launch(k, g, b, smem, stream, pdl, cc_major, static_cast<KA>(args)...) != cudaSuccess)
            fail(std::string(name) + ": " + cudaGetErrorString(cudaGetLastError()));
#endif
    }

    // ---- products: the library's window product, grouped by type, up to 4 matrices a launch ----
    static WSeg wseg(const Mat & w, float * out, int ostride, float scale = 1.0f, int rows = -1) {
        WSeg s;
        std::memset(&s, 0, sizeof s);
        s.w = (const uint8_t *) w.data;
        s.row_bytes = (int64_t) w.nb1;
        s.rows = rows >= 0 ? rows : (int) w.ne1;
        s.epi = WE_STORE; s.out = out; s.out_stride = ostride; s.scale = scale;
        return s;
    }
    struct Prod { Mat w; WSeg s; };
    bool products(const std::vector<Prod> & all, const A8g * x, int xs, int k, const char * what) {
        std::vector<Prod> list = all;
        while (!list.empty()) {
            const int t = list[0].w.type;
            WgemvEpiArgs p;
            std::memset(&p, 0, sizeof p);
            p.k = k; p.parts = 1; p.x = x; p.x_stride = xs; p.n_dev = &d_step->n;
            std::vector<Prod> rest;
            for (auto & e : list) { if (e.w.type == t && p.nseg < 4) p.s[p.nseg++] = e.s; else rest.push_back(e); }
            int blocks = (wepi_items(p) + 3) / 4;
            if (blocks > 4 * sms) blocks = 4 * sms;
            if (blocks < 1) blocks = 1;
            switch (t) {
#define X(T) case T: go("k_wgemv_epi<" #T ">", k_wgemv_epi<T>, dim3(blocks), dim3(128), wgemv_smem(T), p); break;
                G4_TYPES(X)
#undef X
#define X(T) case T: go("k_wgemv_epi<" #T ">", k_wgemv_epi<T>, dim3(blocks), dim3(128), 0, p); break;
                G4_FTYPES(X)
#undef X
                default: return fail(std::string(what) + ": weight type " + qtype_info(t).name + " isn't read by the engine");
            }
            list.swap(rest);
        }
        return err.empty();
    }

    // N1: RMS norm of the stream times w, as floats (xn) and 8-bit blocks (xq)
    void norm(const float * w, int W) {
        HcNormArgs na;
        std::memset(&na, 0, sizeof na);
        na.X = X; na.X_stride = E; na.w = w; na.xn = xn; na.xn_stride = E; na.xq = xq; na.xq_stride = E / 32;
        na.E = E; na.HC = 1; na.eps = m.rms_eps; na.n_dev = &d_step->n;
        go("k_hc_norm", k_hc_norm, dim3(1, W), dim3(256), 0, na);
    }
    // the sandwich: y = rms(a) * wa (+ rms(b) * wb) (then rms(y) * w2); X += y; X *= *oscale; y to `trace`; new X to `xq_out`
    void post(const float * a, const float * wa, const float * b, const float * wb, const float * w2, float * trace,
              const float * oscale, A8g * xq_out, int W) {
        PostArgs pa;
        std::memset(&pa, 0, sizeof pa);
        pa.a = a; pa.wa = wa; pa.a_stride = E; pa.b = b; pa.wb = wb; pa.b_stride = E; pa.w2 = w2;
        pa.y = trace; pa.y_stride = E; pa.X = X; pa.X_stride = E; pa.oscale = oscale; pa.xq = xq_out;
        pa.E = E; pa.eps = m.rms_eps; pa.st = d_step;
        go("k_g4_post", k_g4_post, dim3(W), dim3(256), 0, pa);
    }

    float * trace_ptr(const TraceDst * t, int idx) const { return t ? (float *) ((char *) t->base + t->offsets[idx]) : nullptr; }

    // ---- attention ----
    bool attention(const Layer & L, int W) {
        const int hd = L.hd, nkv = L.n_kv, qs = nh * hdmax, ks = kvmax * hdmax;
        const bool own = L.kv_src < 0;
        std::vector<Prod> l = {{L.wq, wseg(L.wq, qf, qs)}};
        if (own) {
            l.push_back({L.wk, wseg(L.wk, kf, ks)});
            if (L.wv.data) l.push_back({L.wv, wseg(L.wv, vf, ks)});
        }
        if (!products(l, xq, E / 32, E, "attention in")) return false;
        const Layer & C = own ? L : m.layers[(size_t) L.kv_src];      // whose cache
        PrepArgs ap;
        std::memset(&ap, 0, sizeof ap);
        ap.q = qf; ap.q_stride = qs;
        if (own) { ap.k = kf; ap.k_stride = ks; ap.v = L.wv.data ? vf : kf; ap.v_stride = ks; }
        ap.q_norm = L.q_norm; ap.k_norm = L.k_norm; ap.ff = L.swa ? nullptr : m.rope_freqs;
        ap.k_cache = (uint8_t *) C.k_cache; ap.v_cache = (uint8_t *) C.v_cache; ap.k_cell = (int64_t) C.k_row; ap.v_cell = (int64_t) C.v_row;
        ap.ring = C.ring;
        ap.qbuf = qbuf; ap.qbuf_stride = qs; ap.n_head = nh; ap.n_kv = nkv; ap.hd = hd; ap.n_rot = L.n_rot;
        ap.base = L.swa ? m.rope_base_swa : m.rope_base; ap.fscale = L.swa ? 1.0f : m.rope_scale; ap.eps = m.rms_eps;
        ap.pos = d_step->pos; ap.n_dev = &d_step->n;
        go("k_g4_attn_prep", k_g4_attn_prep, dim3(nh + (own ? nkv : 0), W), dim3(hd), 0, ap);
        AttArgs at;
        std::memset(&at, 0, sizeof at);
        at.q = qbuf; at.q_stride = qs; at.k_cache = ap.k_cache; at.v_cache = ap.v_cache; at.k_cell = ap.k_cell; at.v_cell = ap.v_cell;
        at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_kv = nkv;
        at.scale = 1.0f; at.R = 1; at.pos = d_step->pos; at.n_dev = &d_step->n;
        if (L.swa) { at.sel = swsel; at.sel_stride = nswa_list; at.info = swinfo; }   // (ascending ring cells of the window)
        if (hd == 512)      go("k_g4_attn<512>", k_g4_attn<512>, dim3(nkv, kAttSplit, W), dim3(256), 0, at);
        else if (hd == 256) go("k_attn<256,f16>", k_attn<256, KV_F16>, dim3(nkv, kAttSplit, W), dim3(256), 0, at);
        else                go("k_attn<128,f16>", k_attn<128, KV_F16>, dim3(nkv, kAttSplit, W), dim3(256), 0, at);
        AttCombArgs cp;
        std::memset(&cp, 0, sizeof cp);
        const int ch = hd > 256 ? 256 : hd, nch = nh * (hd / ch);     // (512-wide heads: two 256-wide halves each)
        cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.qg = nullptr;
        cp.oq = oq; cp.oq_stride = nh * hd / 32; cp.n_head = nch; cp.hd = ch; cp.n_dev = &d_step->n;
        go("k_attn_comb", k_attn_comb, dim3(nch, W), dim3(ch), 0, cp);
        return products({{L.wo, wseg(L.wo, y1, E)}}, oq, nh * hd / 32, nh * hd, "attention out");
    }

    // ---- the dense GeGLU MLP: the experts kernels with the shared slot alone (topk 0), output stored in y ----
    bool mlp(const Layer & L, const A8g * in, float * y, int W) {
        const int F = (int) L.gate.ne1;
        ExpGuArgs ep;
        std::memset(&ep, 0, sizeof ep);
        ep.shg = (const uint8_t *) L.gate.data; ep.shu = (const uint8_t *) L.up.data; ep.sh_row_bytes = (int64_t) L.gate.nb1;
        ep.sh_sc_g = ep.sh_sc_u = 1.0f;
        ep.F = F; ep.K = E; ep.topk = 0; ep.nmax = W; ep.sel = sel; ep.x = in; ep.x_stride = E / 32; ep.act = actq; ep.n_dev = &d_step->n;
        if (!gate_up(L.gate.type, ep, F, 1)) return false;
        ExpDownArgs dp;
        std::memset(&dp, 0, sizeof dp);
        dp.shd = (const uint8_t *) L.down.data; dp.sh_row_bytes = (int64_t) L.down.nb1; dp.sh_sc = 1.0f;
        dp.E = E; dp.F = F; dp.topk = 0; dp.nmax = W; dp.sel = sel; dp.wsel = wsel; dp.act = actq; dp.yd = yd; dp.cnt = ecnt;
        dp.y = y; dp.y_stride = E; dp.n_dev = &d_step->n;
        return down(L.down.type, dp, 1);
    }
    bool gate_up(int t, const ExpGuArgs & ep, int F, unsigned slots) {
        switch (t) {
#define X(T) case T: go("k_g4_exp_gate_up<" #T ">", k_g4_exp_gate_up<T>, dim3(F / 32, slots), dim3(256), wgemv_smem(T), ep); break;
            G4_TYPES(X)
#undef X
#define X(T) case T: go("k_g4_exp_gate_up<" #T ">", k_g4_exp_gate_up<T>, dim3(F / 32, slots), dim3(256), 0, ep); break;
            G4_FTYPES(X)
#undef X
            default: return fail(std::string("feed-forward weights of type ") + qtype_info(t).name);
        }
        return err.empty();
    }
    bool down(int t, const ExpDownArgs & dp, unsigned slots) {
        switch (t) {
#define X(T) case T: go("k_exp_down<" #T ">", k_exp_down<T>, dim3(E / 32, slots), dim3(128), wgemv_smem(T), dp); break;
            G4_TYPES(X)
#undef X
#define X(T) case T: go("k_exp_down<" #T ">", k_exp_down<T>, dim3(E / 32, slots), dim3(128), 0, dp); break;
            G4_FTYPES(X)
#undef X
            default: return fail(std::string("feed-forward weights of type ") + qtype_info(t).name);
        }
        return err.empty();
    }

    // ---- the 26B's experts beside the MLP: router on rn / rq, experts on eq, output stored in y ----
    bool experts(const Layer & L, float * y, int W) {
        const int F = m.n_ff_exp;
        RouterArgs ra;
        std::memset(&ra, 0, sizeof ra);
        ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1;
        ra.h = rn; ra.h_stride = E; ra.hq = rq; ra.hq_stride = E / 32; ra.ne = m.n_expert; ra.k = E; ra.topk = NU;
        ra.mode = RT_SOFTMAX; ra.renorm = 1; ra.wscale = 1.0f;
        ra.logits = rlog; ra.cnt = rcnt; ra.sel = sel; ra.wsel = wsel; ra.n_dev = &d_step->n;
        switch (L.router.type) {
#define X(T) case T: go("k_router<" #T ">", k_router<T>, dim3(sms), dim3(128), wgemv_smem(T), ra); break;
            G4_TYPES(X) G4_FTYPES(X)
#undef X
            default: return fail(std::string("router weights of type ") + qtype_info(L.router.type).name);
        }
        const Mat & gm = L.gate_up_x.data ? L.gate_up_x : L.gate_x;
        ExpGuArgs ep;
        std::memset(&ep, 0, sizeof ep);
        ep.g = (const uint8_t *) gm.data; ep.g_row_bytes = (int64_t) gm.nb1; ep.g_exp_bytes = (int64_t) gm.nb2;
        if (L.gate_up_x.data) { ep.u = ep.g + (size_t) F * gm.nb1; ep.u_row_bytes = ep.g_row_bytes; ep.u_exp_bytes = ep.g_exp_bytes; }
        else { ep.u = (const uint8_t *) L.up_x.data; ep.u_row_bytes = (int64_t) L.up_x.nb1; ep.u_exp_bytes = (int64_t) L.up_x.nb2; }
        ep.F = F; ep.K = E; ep.topk = NU; ep.nmax = W; ep.sel = sel; ep.x = eq; ep.x_stride = E / 32; ep.act = actq; ep.n_dev = &d_step->n;
        const unsigned slots = (unsigned) (W * NU + 1);
        if (!gate_up(gm.type, ep, F, slots)) return false;
        ExpDownArgs dp;
        std::memset(&dp, 0, sizeof dp);
        dp.d = (const uint8_t *) L.down_x.data; dp.row_bytes = (int64_t) L.down_x.nb1; dp.exp_bytes = (int64_t) L.down_x.nb2;
        dp.sc = L.exp_scale;                       // (each pick's output times its expert's scale, then times its weight)
        dp.E = E; dp.F = F; dp.topk = NU; dp.nmax = W; dp.sel = sel; dp.wsel = wsel; dp.act = actq; dp.yd = yd; dp.cnt = ecnt;
        dp.y = y; dp.y_stride = E; dp.n_dev = &d_step->n;
        return down(L.down_x.type, dp, slots);
    }

    // ---- one window of W columns ----
    bool record_step(int W, const TraceDst * tr) {
        if (!family) {
            copy(d_in, h_in, sizeof(StepIn), H2D);
            if (m.tok_embd.data || m.ple_tok.data) copy(tok, h_tok, (size_t) W * 4, H2D);
            if (!m.tok_embd.data) copy(embd, h_embd, (size_t) W * E * 4, H2D);
            if (P && !m.ple_tok.data) copy(plerows, h_ple, (size_t) W * NL * P * 4, H2D);
            go("k_g4_args", k_g4_args, dim3(1), dim3(256), 0, d_step, (const int32_t *) &d_in->n, (const int64_t *) &d_in->pos0,
               any_swa ? swsel : (int *) nullptr, swinfo, nswa_list, ring_swa);
        } else
            go("k_g4_args", k_g4_args, dim3(1), dim3(256), 0, d_step, o.dev_n_tok, o.dev_pos0, any_swa ? swsel : (int *) nullptr, swinfo,
               nswa_list, ring_swa);
        const int32_t * tokens = family ? o.dev_tokens : tok;
        {
            EmbedArgs ep;
            std::memset(&ep, 0, sizeof ep);
            ep.X = X; ep.xq = P ? xq : nullptr; ep.E = E; ep.st = d_step; ep.scale = m.embd_scale;
            if (m.tok_embd.data) {
                ep.tok = tokens; ep.table = (const uint8_t *) m.tok_embd.data; ep.type = m.tok_embd.type;
                ep.row_bytes = (int64_t) m.tok_embd.nb1; ep.blk = qtype_info(m.tok_embd.type).blk; ep.bbytes = qtype_info(m.tok_embd.type).bytes;
            } else ep.rows = embd;
            go("k_g4_embed", k_g4_embed, dim3((E + 255) / 256, W), dim3(256), 0, ep);
        }
        if (P) {                                     // per-layer inputs [c][NL][P]
            if (!products({{m.ple_model_proj, wseg(m.ple_model_proj, pr, NL * P, 1.0f / std::sqrt((float) E))}}, xq, E / 32, E, "per-layer projection"))
                return false;
            PleInArgs pa;
            std::memset(&pa, 0, sizeof pa);
            pa.pr = pr; pa.w = m.ple_norm; pa.pl = pl; pa.P = P; pa.NL = NL; pa.eps = m.rms_eps;
            pa.sqrt_p = std::sqrt((float) P); pa.inv_sqrt2 = 1.0f / std::sqrt(2.0f); pa.st = d_step;
            if (m.ple_tok.data) {
                pa.tok = tokens; pa.table = (const uint8_t *) m.ple_tok.data; pa.type = m.ple_tok.type; pa.row_bytes = (int64_t) m.ple_tok.nb1;
                pa.blk = qtype_info(m.ple_tok.type).blk; pa.bbytes = qtype_info(m.ple_tok.type).bytes;
            } else pa.rows = plerows;
            go("k_g4_ple_in", k_g4_ple_in, dim3(NL, W), dim3(256), 0, pa);
        }
        int tp = 0;
        for (int li = 0; li < NL; ++li) {
            const Layer & L = m.layers[(size_t) li];
            norm(L.attn_norm, W);
            if (!attention(L, W)) return false;
            post(y1, L.attn_post_norm, nullptr, nullptr, nullptr, trace_ptr(tr, tp++), nullptr, nullptr, W);
            const bool ple = P > 0 && L.ple_gate.data;
            const float * osc = ple ? nullptr : L.out_scale;
            A8g * xq_out = ple ? xq : nullptr;      // (the per-layer input's gate reads the stream itself, as 8-bit blocks)
            if (L.router.data) {
                Norm3Args na;
                std::memset(&na, 0, sizeof na);
                na.X = X; na.X_stride = E; na.E = E; na.eps = m.rms_eps; na.st = d_step;
                na.w[0] = L.ffn_norm; na.s[0] = 1.0f; na.xq[0] = xq;
                na.w[1] = L.router_scale; na.s[1] = 1.0f / std::sqrt((float) E); na.xn[1] = rn; na.xq[1] = rq;
                na.w[2] = L.pre_norm2; na.s[2] = 1.0f; na.xq[2] = eq;
                go("k_g4_norm3", k_g4_norm3, dim3(W), dim3(256), 0, na);
                if (!mlp(L, xq, y1, W) || !experts(L, y2, W)) return false;
                post(y1, L.post_norm1, y2, L.post_norm2, L.ffn_post_norm, trace_ptr(tr, tp++), osc, xq_out, W);
            } else {
                norm(L.ffn_norm, W);
                if (!mlp(L, xq, y1, W)) return false;
                post(y1, L.ffn_post_norm, nullptr, nullptr, nullptr, trace_ptr(tr, tp++), osc, xq_out, W);
            }
            if (ple) {
                if (!products({{L.ple_gate, wseg(L.ple_gate, pg, P)}}, xq, E / 32, E, "per-layer input gate")) return false;
                go("k_g4_gelu_mul_q", k_g4_gelu_mul_q, dim3(8), dim3(128), 0, (const float *) pg, (const float *) (pl + (size_t) li * P), NL * P, P,
                   pq, (const Step *) d_step);
                if (!products({{L.ple_proj, wseg(L.ple_proj, y1, E)}}, pq, P / 32, P, "per-layer input projection")) return false;
                post(y1, L.ple_post, nullptr, nullptr, nullptr, nullptr, L.out_scale, nullptr, W);
            }
        }
        norm(m.out_norm, W);
        if (tr) copy(trace_ptr(tr, tp), xn, (size_t) W * E * 4, D2D);
        if (o.want_hidden) {
            if (family) { if (o.dev_hidden) copy(o.dev_hidden, xn, (size_t) W * E * 4, D2D); }
            else copy(h_hid, xn, (size_t) W * E * 4, D2H);
        }
        float * lg = family ? o.dev_logits : logits;
        const int ls = family ? o.vocab_stride : vstride;
        if (!products({{m.head, wseg(m.head, lg, ls, 1.0f, m.n_vocab)}}, xq, E / 32, E, "output head")) return false;
        if (m.final_softcap > 0.0f)
            go("k_g4_softcap", k_g4_softcap, dim3(m.n_vocab / 256 + 1, W), dim3(256), 0, lg, ls, m.n_vocab, m.final_softcap, (const Step *) d_step);
        if (!family) copy(h_logits, logits, (size_t) W * vstride * 4, D2H);
        return err.empty();
    }

    // ---- create ----
    bool check_shapes() {
        if (NL < 1 || (int) m.layers.size() != NL) return fail("no layers");
        if (E <= 0 || E % 256) return fail("the width isn't a multiple of 256");
        if (m.ctx < 1) return fail("no context memory");
        if (!m.out_norm || !m.head.valid()) return fail("no final norm or head");
        if (m.head.ne0 != E || !wtype_ok(m.head.type)) return fail("the head's shape or type");
        if (m.tok_embd.data && (m.tok_embd.ne0 != E || qtype_info(m.tok_embd.type).blk <= 0)) return fail("the embedding's shape or type");
        if (nh < 1) return fail("no attention heads");
        if (P) {
            if (P % 32) return fail("per-layer inputs " + std::to_string(P) + " wide (a multiple of 32 taken)");
            if (!m.ple_model_proj.valid() || m.ple_model_proj.ne0 != E || m.ple_model_proj.ne1 != (int64_t) NL * P || !m.ple_norm)
                return fail("the per-layer projection's shape");
            if (m.ple_tok.data && (m.ple_tok.ne0 != (int64_t) NL * P || qtype_info(m.ple_tok.type).blk <= 0)) return fail("the per-layer table's shape");
        }
        for (int li = 0; li < NL; ++li) {
            const Layer & L = m.layers[(size_t) li];
            if (!L.attn_norm || !L.attn_post_norm || !L.ffn_norm || !L.ffn_post_norm) return fail("a layer without its norms");
            if (L.hd != 128 && L.hd != 256 && L.hd != 512) return fail("attention heads " + std::to_string(L.hd) + " wide (128, 256 or 512 taken)");
            if (L.n_kv < 1 || nh % L.n_kv || nh / L.n_kv > kAttGMax) return fail("attention head counts");
            if (L.n_rot < 2 || L.n_rot > L.hd || L.n_rot % 2) return fail("the rotated size");
            if (!L.wq.data || L.wq.ne1 != (int64_t) nh * L.hd || !L.wo.data || L.wo.ne0 != (int64_t) nh * L.hd || !L.q_norm) return fail("attention pieces missing");
            if (L.kv_src < 0) {
                if (!L.wk.data || L.wk.ne1 != (int64_t) L.n_kv * L.hd || !L.k_norm) return fail("the key projection");
                if (L.wv.data && L.wv.ne1 != L.wk.ne1) return fail("the value projection");
                if (!L.k_cache || !L.v_cache || L.ring < 1) return fail("context memory missing");
                if (L.k_row < (size_t) L.n_kv * L.hd * 2 || L.v_row < (size_t) L.n_kv * L.hd * 2) return fail("an f16 context memory expected");
                if (L.swa && L.ring < m.n_swa + WMAX - 1 && L.ring < m.ctx) return fail("a sliding layer's ring shorter than the window and a step");
            } else {
                if (L.kv_src >= li) return fail("a layer sharing a later layer's cache");
                const Layer & S = m.layers[(size_t) L.kv_src];
                if (S.kv_src >= 0 || S.hd != L.hd || S.n_kv != L.n_kv || S.swa != L.swa) return fail("a shared cache of another shape");
            }
            if (!L.gate.data || !L.up.data || !L.down.data || L.gate.type != L.up.type || L.gate.ne1 != L.up.ne1 || L.gate.nb1 != L.up.nb1 ||
                L.gate.ne1 % 32 || L.down.ne0 != L.gate.ne1) return fail("an MLP of this shape");
            if (moe) {
                if (!L.router.data || !L.down_x.data || !(L.gate_up_x.data || (L.gate_x.data && L.up_x.data))) return fail("experts missing");
                if (L.router.ne1 != m.n_expert || !L.router_scale || !L.pre_norm2 || !L.post_norm1 || !L.post_norm2) return fail("the router or the experts' norms");
            }
            if (P && (!L.ple_gate.valid() || !L.ple_proj.valid() || !L.ple_post || L.ple_gate.ne1 != P || L.ple_proj.ne0 != P)) return fail("a per-layer input missing");
        }
        if (moe) {
            if (m.n_expert < 1 || m.n_expert > kExpertsMax || NU < 1 || NU > kTopkMax) return fail("expert counts the router doesn't take");
            if (m.n_ff_exp % 32) return fail("expert widths not multiples of 32");
        }
        if (any_swa && m.n_swa < 1) return fail("sliding layers without a window");
        return true;
    }

    size_t layout(char * base) {
        size_t off = 0;
        auto take = [&](size_t bytes) -> void * { off = (off + 255) & ~(size_t) 255; void * p = base ? base + off : nullptr; off += bytes < 16 ? 16 : bytes; return p; };
#define TAKE(ptr, T, n) ptr = (T *) take((size_t) (n) * sizeof(T))
        const size_t Wn = WMAX;
        TAKE(d_step, Step, 1); TAKE(d_in, StepIn, 1);
        TAKE(X, float, Wn * E); TAKE(xn, float, Wn * E); TAKE(xq, A8g, Wn * E / 32);
        TAKE(rn, float, Wn * E); TAKE(rq, A8g, Wn * E / 32); TAKE(eq, A8g, Wn * E / 32);
        const size_t qs = (size_t) nh * hdmax, ks = (size_t) kvmax * hdmax;
        TAKE(qf, float, Wn * qs); TAKE(kf, float, Wn * ks); TAKE(vf, float, Wn * ks); TAKE(qbuf, float, Wn * qs);
        TAKE(oq, A8g, Wn * qs / 32);
        TAKE(part_o, float, Wn * qs * kAttSplit); TAKE(part_m, float, Wn * (qs / 128) * kAttSplit); TAKE(part_l, float, Wn * (qs / 128) * kAttSplit);
        TAKE(swsel, int, Wn * (nswa_list > 0 ? nswa_list : 1)); TAKE(swinfo, int, Wn * 2);
        TAKE(y1, float, Wn * E); TAKE(y2, float, Wn * E);
        TAKE(yd, float, Wn * (NU + 1) * E);
        TAKE(rlog, float, Wn * (m.n_expert + 1)); TAKE(sel, int, Wn * (NU > 0 ? NU : 1)); TAKE(wsel, float, Wn * (NU > 0 ? NU : 1));
        TAKE(actq, A8g, Wn * (NU + 1) * (size_t) Fmax / 32 + 1);
        TAKE(rcnt, int, 1); TAKE(ecnt, int, E / 32);
        const size_t pp = (size_t) NL * (P > 0 ? P : 1);
        TAKE(pr, float, Wn * pp); TAKE(pl, float, Wn * pp); TAKE(pg, float, Wn * (P > 0 ? P : 1)); TAKE(pq, A8g, Wn * (P > 0 ? P / 32 : 1));
        TAKE(embd, float, Wn * E); TAKE(plerows, float, Wn * pp); TAKE(tok, int32_t, Wn);
        if (!family) TAKE(logits, float, Wn * vstride);
#undef TAKE
        return off;
    }

    void register_ranges(size_t arena_bytes) {        // check G's allocation numbers: the arena, then the model's buffers in order
        ranges.clear();
        add_range(arena, arena_bytes);
        auto mat = [&](const Mat & w) { add_range(w.data, mat_bytes(w)); };
        auto vec = [&](const void * p, size_t n) { add_range(p, n * 4); };
        for (const Layer & L : m.layers) {
            for (const float * v : {L.attn_norm, L.attn_post_norm, L.ffn_norm, L.ffn_post_norm, L.router_scale, L.pre_norm2, L.post_norm1, L.post_norm2})
                vec(v, (size_t) E);
            for (const Mat * w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down, &L.router, &L.gate_up_x, &L.gate_x, &L.up_x, &L.down_x,
                                  &L.ple_gate, &L.ple_proj})
                mat(*w);
            vec(L.q_norm, (size_t) L.hd); vec(L.k_norm, (size_t) L.hd); vec(L.exp_scale, (size_t) m.n_expert); vec(L.ple_post, (size_t) E);
            vec(L.out_scale, 1);
            if (L.kv_src < 0) { add_range(L.k_cache, L.k_row * (size_t) L.ring); add_range(L.v_cache, L.v_row * (size_t) L.ring); }
        }
        vec(m.out_norm, (size_t) E); mat(m.head); mat(m.tok_embd); mat(m.ple_tok); mat(m.ple_model_proj); vec(m.ple_norm, (size_t) P);
        vec(m.rope_freqs, (size_t) hdmax / 2);
    }

    bool sizes(const Model & mm) {
        m = mm;
        E = m.n_embd; NL = m.n_layer; nh = m.n_head; P = m.n_ple;
        moe = m.n_expert > 0;
        NU = moe ? m.n_expert_used : 0;
        vstride = m.n_vocab;
        hdmax = 128; kvmax = 1; Fmax = moe ? m.n_ff_exp : 32; any_swa = false; ring_swa = 1;
        for (const Layer & L : m.layers) {
            hdmax = std::max(hdmax, L.hd); kvmax = std::max(kvmax, L.n_kv); Fmax = std::max(Fmax, (int) L.gate.ne1);
            if (L.swa) { any_swa = true; if (L.kv_src < 0) ring_swa = L.ring; }
        }
        nswa_list = any_swa ? std::max(1, m.n_swa) : 0;
        return true;
    }

    bool build(const Model & mm, const Options & oo) {
        o = oo;
        family = o.scratch != nullptr;
        sizes(mm);
        if (!check_shapes()) return false;
        for (const Layer & L : m.layers)            // (one cell list serves every sliding layer: their rings must agree)
            if (L.swa && L.kv_src < 0 && L.ring != ring_swa) return fail("sliding layers with rings of different sizes");
#if !defined(TLM_HOST_EMU)
        if (family) stream = (rstream_t) o.stream;
        else {
            if (cudaSetDevice(o.device) != cudaSuccess || cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return fail("couldn't make a GPU stream");
            own_stream = true;
        }
#if !defined(TLM_HIP)
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, o.device);
        pdl = o.pdl && cc_major >= 9;
#endif
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, o.device) != cudaSuccess || sms < 1) { (void) cudaGetLastError(); sms = 8; }
        if (!tlm_check_wave(o.device)) return fail("the card's wave size isn't the build's (32)");
#endif
        const size_t need = layout(nullptr);
        if (family) { arena = o.scratch; r_zero(arena, need, stream); }
        else { if (!r_alloc(&arena, need)) return fail("not enough VRAM for the engine's working memory"); own_arena = true; }
        layout((char *) arena);
        if (!family) {
            if (!r_alloc_host((void **) &h_in, sizeof(StepIn)) || !r_alloc_host((void **) &h_embd, (size_t) WMAX * E * 4) ||
                !r_alloc_host((void **) &h_ple, (size_t) WMAX * NL * (P > 0 ? P : 1) * 4) ||
                !r_alloc_host((void **) &h_tok, WMAX * 4) || !r_alloc_host((void **) &h_logits, (size_t) WMAX * vstride * 4) ||
                !r_alloc_host((void **) &h_hid, (size_t) WMAX * E * 4))
                return fail("couldn't pin host memory for the engine");
        }
        register_ranges(need);
        std::string e2;
        if (!r_sync(stream, e2)) return fail(e2);
        return err.empty();
    }

    ~Impl() override {
#if !defined(TLM_HOST_EMU)
        for (auto & g : graphs) if (g) cudaGraphExecDestroy(g);
        if (own_stream && stream) cudaStreamDestroy(stream);
#endif
        if (own_arena) r_free(arena);
        r_free_host(h_in); r_free_host(h_embd); r_free_host(h_ple); r_free_host(h_tok); r_free_host(h_logits); r_free_host(h_hid);
    }

    // ---- standalone ----
    int step(int n, int pos0, const int32_t * tokens, const float * e, const float * ple_rows, bool undo, float * out_logits,
             float * out_hidden) override {
        (void) undo;
        if (family) { err = "step() is the standalone call"; return 1; }
        if (n < 1 || n > WMAX) { err = "window of " + std::to_string(n) + " tokens"; return 1; }
        if (pos0 < 0 || pos0 + n > m.ctx) { err = "position " + std::to_string(pos0 + n - 1) + " is past the context"; return 1; }
        h_in->n = n; h_in->pos0 = pos0;
        if (m.tok_embd.data || m.ple_tok.data) { if (!tokens) { err = "token ids needed"; return 1; } std::memcpy(h_tok, tokens, (size_t) n * 4); }
        if (!m.tok_embd.data) { if (!e) { err = "embedding rows needed"; return 1; } std::memcpy(h_embd, e, (size_t) n * E * 4); }
        if (P && !m.ple_tok.data) { if (!ple_rows) { err = "per-layer rows needed"; return 1; } std::memcpy(h_ple, ple_rows, (size_t) n * NL * P * 4); }
        const int W = n;
#if !defined(TLM_HOST_EMU)
        if (o.graphs) {
            cudaGraphExec_t & gx = graphs[W];
            if (!gx) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) { err = "graph capture failed to start"; return 1; }
                begin_hash();
                const bool ok = record_step(W, nullptr);
                end_hash("decode", W);
                if (cudaStreamEndCapture(stream, &g) != cudaSuccess || !ok) { if (g) cudaGraphDestroy(g); (void) cudaGetLastError(); if (err.empty()) err = "graph capture failed"; return 1; }
                if (cudaGraphInstantiateWithFlags(&gx, g, 0) != cudaSuccess) { cudaGraphDestroy(g); (void) cudaGetLastError(); err = "graph instantiate failed"; return 1; }
                cudaGraphDestroy(g);
            }
            if (cudaGraphLaunch(gx, stream) != cudaSuccess) { (void) cudaGetLastError(); err = "graph launch failed"; return 1; }
        } else
#endif
        {
            const bool rec = !have_line("decode", W);
            if (rec) begin_hash();
            const bool ok = record_step(W, nullptr);
            if (rec) end_hash("decode", W);
            if (!ok) return 1;
        }
        std::string e2;
        if (!r_sync(stream, e2)) { err = e2; return 1; }
        if (out_logits) std::memcpy(out_logits, h_logits, (size_t) n * vstride * 4);
        if (out_hidden && o.want_hidden) std::memcpy(out_hidden, h_hid, (size_t) n * E * 4);
        return 0;
    }
    int accept(int n_keep) override { (void) n_keep; return 0; }

    // ---- family ----
    int record(int width, const TraceDst * tr) override {
        if (!family) { err = "record() is the family call"; return 1; }
        const bool rec = !tr;
        if (rec) begin_hash();
        const bool ok = record_step(width, tr);
        if (rec) end_hash("decode", width);
        return ok ? 0 : 1;
    }

    void trace_names(std::vector<std::string> & names, std::vector<int> & layers, std::vector<int> & widths) const override {
        names.clear(); layers.clear(); widths.clear();
        for (int i = 0; i < NL; ++i) {
            names.push_back("attn_out-" + std::to_string(i)); layers.push_back(i); widths.push_back(E);
            names.push_back("ffn_out-" + std::to_string(i)); layers.push_back(i); widths.push_back(E);
        }
        names.push_back("final"); layers.push_back(-1); widths.push_back(E);
    }
    std::vector<GraphLine> graph_lines() const override { return glines; }
};

Engine * Engine::create(const Model & m, const Options & o, std::string & err) {
    auto * e = new Impl();
    if (!e->build(m, o)) { err = e->err; delete e; return nullptr; }
    return e;
}

size_t Engine::scratch_bytes(const Model & m) {
    Impl e;
    e.family = true;
    e.sizes(m);
    return e.layout(nullptr);
}

} // namespace g4
} // namespace tlm
