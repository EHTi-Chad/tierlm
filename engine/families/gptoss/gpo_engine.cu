// gpt-oss family: the host side of the decode step (gpo.h). Records one window of 1-16 tokens as launches of the kernel
// library's shared blocks and this folder's gpt-oss pieces (gpo_kernels.cuh):
//
//   step numbers + sliding-window cell lists (k_gpo_args) -> embedding row (k_gpo_embed) -> per layer:
//     N1 RMS norm (k_hc_norm, one copy) -> q, k, v products (k_wgemv_epi WE_STORE, one launch a type)
//     -> biases, YaRN NeoX rotation, keys and values into the cache (k_gpo_prep)
//     -> attention in 32 parts (library k_attn; sliding layers: over their cell list, full layers: positions 0..pos)
//     -> parts + sink combined to 8-bit (k_gpo_comb) -> out product stored (WE_STORE) -> + bias, added to X (k_gpo_add)
//     N1 again (post_attention_norm) -> router product (library k_router, product only) -> bias, top k, softmax over
//       the k (k_gpo_pick) -> grouped experts with biases and clamped SwiGLU (k_gpo_gate_up), down with biases and the
//       weighted sum added to X (k_gpo_down, library finish)
//   -> final norm -> head product into the logits.
//
// That is 12 launches a layer (q, k, v of one type), plus 4 (args, embedding, final norm, head) a window, all in one
// captured graph per width.
// No recurrent state, so undo needs nothing: a check's rejected rows are overwritten by the next tokens.
#include "gpo.h"
#include "gpo_kernels.cuh"
#include "../../kernels/wgemv_epi.cuh"
#include "../../kernels/hc.cuh"
#include "../../kernels/router.cuh"
#include "../../kernels/attn.cuh"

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
namespace gpo {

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

// The weight types the kernels are made for (one instance a type and a card): what gpt-oss files use (MXFP4 experts with
// BF16 / Q8_0 / F16 / F32 rest, Unsloth's K-quant mixes). Any other type refuses at create and the old path runs.
#define GPO_TYPES(X) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_0) X(T_Q2_K) X(T_Q3_K) X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) \
    X(T_IQ4_NL) X(T_IQ4_XS) X(T_MXFP4) X(T_NVFP4)
#define GPO_FTYPES(X) X(T_F32) X(T_F16) X(T_BF16)
static bool qtype_ok(int t) {
#define X(T) if (t == T) return true;
    GPO_TYPES(X)
#undef X
    return false;
}
static bool ftype_ok(int t) { return t == T_F32 || t == T_F16 || t == T_BF16; }
static bool type_ok(int t) { return qtype_ok(t) || ftype_ok(t); }
static size_t mat_bytes(const Mat & w) { return w.ne2 > 1 ? w.nb2 * (size_t) w.ne2 : w.nb1 * (size_t) w.ne1; }

std::string graph_line_text(const Engine::GraphLine & g) {
    char b[160];
    std::snprintf(b, sizeof b, "graph: %s tokens %d nodes %d hash %016llx", g.kind.c_str(), g.width, g.nodes, (unsigned long long) g.hash);
    return b;
}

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
    bool pending_undo = false;
    int pending_n = 0;

    // ---- working memory (one arena) ----
    void * arena = nullptr;
    bool own_arena = false;
    Step * d_step = nullptr;
    float * X = nullptr, * xn = nullptr, * ya = nullptr;
    A8g * xq = nullptr, * oq = nullptr, * actq = nullptr;
    float * qq = nullptr, * kk = nullptr, * vv = nullptr, * qbuf = nullptr;
    float * part_o = nullptr, * part_m = nullptr, * part_l = nullptr;
    int * swa_sel = nullptr, * swa_info = nullptr;
    float * rlog = nullptr, * wsel = nullptr, * yd = nullptr;
    int * sel = nullptr, * rcnt = nullptr, * ecnt = nullptr;
    float * embd = nullptr, * logits = nullptr;
    int32_t * tok = nullptr;
    // pinned host memory (standalone)
    Step * h_step = nullptr;
    float * h_embd = nullptr, * h_logits = nullptr, * h_hid = nullptr;
    int32_t * h_tok = nullptr;

    // sizes
    int E = 0, nh = 0, nkv = 0, hd = 0, NU = 0, F = 0, vstride = 0, swa_ring = 0;
    bool any_swa = false;
    float inv[kRotMax / 2] = {};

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

    // ---- products: the library's window product with epilogues, grouped by type, up to 4 matrices a launch ----
    static WSeg wseg(const Mat & w, int epi, float * out, int ostride, int64_t row0 = 0, int rows = -1) {
        WSeg s;
        std::memset(&s, 0, sizeof s);
        s.w = (const uint8_t *) w.data + row0 * (int64_t) w.nb1;
        s.row_bytes = (int64_t) w.nb1;
        s.rows = rows >= 0 ? rows : (int) w.ne1;
        s.epi = epi; s.out = out; s.out_stride = ostride; s.scale = 1.0f;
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
            p.X = X; p.X_stride = E; p.E = E; p.HC = 1; p.inj = d_step->one; p.inj_stride = 1;
            std::vector<Prod> rest;
            for (auto & e : list) { if (e.w.type == t && p.nseg < 4) p.s[p.nseg++] = e.s; else rest.push_back(e); }
            int blocks = (wepi_items(p) + 3) / 4;
            if (blocks > 4 * sms) blocks = 4 * sms;
            if (blocks < 1) blocks = 1;
            switch (t) {
#define X(T) case T: go("k_wgemv_epi<" #T ">", k_wgemv_epi<T>, dim3(blocks), dim3(128), wgemv_smem(T), p); break;
                GPO_TYPES(X)
#undef X
#define X(T) case T: go("k_wgemv_epi<" #T ">", k_wgemv_epi<T>, dim3(blocks), dim3(128), 0, p); break;
                GPO_FTYPES(X)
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

    float * trace_ptr(const TraceDst * t, int idx) const { return t ? (float *) ((char *) t->base + t->offsets[idx]) : nullptr; }
    int oq_cols() const { return nh * hd / 32; }

    // ---- attention ----
    bool attention(const Layer & L, int W, const TraceDst * tr, int tp) {
        const int qs = nh * hd, ks = nkv * hd;
        std::vector<Prod> l = {{L.wq, wseg(L.wq, WE_STORE, qq, qs)}, {L.wk, wseg(L.wk, WE_STORE, kk, ks)}, {L.wv, wseg(L.wv, WE_STORE, vv, ks)}};
        if (!products(l, xq, E / 32, E, "attention in")) return false;
        PrepArgs pa;
        std::memset(&pa, 0, sizeof pa);
        pa.q = qq; pa.q_stride = qs; pa.k = kk; pa.v = vv; pa.kv_stride = ks; pa.bq = L.bq; pa.bk = L.bk; pa.bv = L.bv;
        pa.k_cache = (uint8_t *) L.k_cache; pa.v_cache = (uint8_t *) L.v_cache; pa.k_cell = (int64_t) L.k_row; pa.v_cell = (int64_t) L.v_row;
        pa.kv_type = m.kv_type; pa.ring = L.swa ? L.ring : 0; pa.qbuf = qbuf; pa.qbuf_stride = qs;
        pa.n_head = nh; pa.n_kv = nkv; pa.hd = hd; pa.n_rot = m.n_rot; pa.mscale = m.rope_attn_factor;
        std::memcpy(pa.inv, inv, sizeof inv);
        pa.st = d_step;
        go("k_gpo_prep", k_gpo_prep, dim3(nh + nkv, W), dim3(hd), 0, pa);
        AttArgs at;
        std::memset(&at, 0, sizeof at);
        at.q = qbuf; at.q_stride = qs; at.k_cache = pa.k_cache; at.v_cache = pa.v_cache; at.k_cell = pa.k_cell; at.v_cell = pa.v_cell;
        at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_kv = nkv;
        at.scale = m.kq_scale > 0 ? m.kq_scale : 1.0f / std::sqrt((float) hd); at.R = 1; at.pos = d_step->pos; at.n_dev = &d_step->n;
        if (L.swa) { at.sel = swa_sel; at.sel_stride = m.n_swa; at.info = swa_info; }      // (the window's cells as one-cell blocks)
        const bool q8 = m.kv_type == KV_Q8_0;
        const dim3 ag(nkv, kAttSplit, W), ab(256);
        if (hd == 64) {
            if (q8) go("k_attn<64,q8_0>", k_attn<64, tlm::KV_Q8_0>, ag, ab, 0, at);
            else go("k_attn<64,f16>", k_attn<64, tlm::KV_F16>, ag, ab, 0, at);
        } else if (hd == 128) {
            if (q8) go("k_attn<128,q8_0>", k_attn<128, tlm::KV_Q8_0>, ag, ab, 0, at);
            else go("k_attn<128,f16>", k_attn<128, tlm::KV_F16>, ag, ab, 0, at);
        } else {
            if (q8) go("k_attn<256,q8_0>", k_attn<256, tlm::KV_Q8_0>, ag, ab, 0, at);
            else go("k_attn<256,f16>", k_attn<256, tlm::KV_F16>, ag, ab, 0, at);
        }
        CombArgs cp;
        std::memset(&cp, 0, sizeof cp);
        cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.sinks = L.sinks;
        cp.oq = oq; cp.oq_stride = oq_cols(); cp.n_head = nh; cp.hd = hd; cp.split = kAttSplit; cp.st = d_step;
        go("k_gpo_comb", k_gpo_comb, dim3(nh, W), dim3(hd), 0, cp);
        // the out product stored, then + bias and added to the stream (the same numbers traced or not)
        float * y = tr ? trace_ptr(tr, tp) : ya;
        if (!products({{L.wo, wseg(L.wo, WE_STORE, y, E)}}, oq, oq_cols(), qs, "attention out")) return false;
        go("k_gpo_add", k_gpo_add, dim3((E + 255) / 256, W), dim3(256), 0, X, y, L.bo, E, (const Step *) d_step);
        return err.empty();
    }

    // ---- experts ----
    bool ffn(const Layer & L, int W, const TraceDst * tr, int tp) {
        RouterArgs ra;
        std::memset(&ra, 0, sizeof ra);
        ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1;
        ra.h = xn; ra.h_stride = E; ra.hq = xq; ra.hq_stride = E / 32; ra.ne = m.n_expert; ra.k = E; ra.topk = 0;   // (product only)
        ra.mode = RT_SOFTMAX; ra.wscale = 1.0f; ra.logits = rlog; ra.cnt = rcnt; ra.sel = sel; ra.wsel = wsel; ra.n_dev = &d_step->n;
        switch (L.router.type) {
#define X(T) case T: go("k_router<" #T ">", k_router<T>, dim3(sms), dim3(128), wgemv_smem(T), ra); break;
            GPO_TYPES(X) GPO_FTYPES(X)
#undef X
            default: return fail(std::string("router weights of type ") + qtype_info(L.router.type).name);
        }
        PickArgs pk;
        std::memset(&pk, 0, sizeof pk);
        pk.logits = rlog; pk.stride = m.n_expert + 1; pk.bias = L.router_b; pk.ne = m.n_expert; pk.topk = NU; pk.sel = sel; pk.wsel = wsel; pk.st = d_step;
        go("k_gpo_pick", k_gpo_pick, dim3(1), dim3(128), 0, pk);

        GuArgs gq;
        std::memset(&gq, 0, sizeof gq);
        ExpGuArgs & ep = gq.a;
        const Mat & gm = L.gate_up_x.data ? L.gate_up_x : L.gate_x;
        ep.g = (const uint8_t *) gm.data; ep.g_row_bytes = (int64_t) gm.nb1; ep.g_exp_bytes = (int64_t) gm.nb2;
        if (L.gate_up_x.data) {
            ep.u = ep.g + (size_t) F * gm.nb1; ep.u_row_bytes = ep.g_row_bytes; ep.u_exp_bytes = ep.g_exp_bytes;
        } else {
            ep.u = (const uint8_t *) L.up_x.data; ep.u_row_bytes = (int64_t) L.up_x.nb1; ep.u_exp_bytes = (int64_t) L.up_x.nb2;
        }
        gq.bg = L.gate_b; gq.bu = L.up_b; gq.b_stride = F;
        ep.F = F; ep.K = E; ep.topk = NU; ep.nmax = W; ep.sel = sel; ep.x = xq; ep.x_stride = E / 32; ep.act = actq; ep.n_dev = &d_step->n;
        gq.alpha = m.swiglu_alpha; gq.limit = m.swiglu_limit;
        const unsigned slots = (unsigned) (W * NU);
        switch (gm.type) {
#define X(T) case T: go("k_gpo_gate_up<" #T ">", k_gpo_gate_up<T>, dim3(F / 32, slots), dim3(256), wgemv_smem(T), gq); break;
            GPO_TYPES(X)
#undef X
#define X(T) case T: go("k_gpo_gate_up<" #T ">", k_gpo_gate_up<T>, dim3(F / 32, slots), dim3(256), 0, gq); break;
            GPO_FTYPES(X)
#undef X
            default: return fail(std::string("expert weights of type ") + qtype_info(gm.type).name);
        }
        DownArgs dq;
        std::memset(&dq, 0, sizeof dq);
        ExpDownArgs & dp = dq.a;
        dp.d = (const uint8_t *) L.down_x.data; dp.row_bytes = (int64_t) L.down_x.nb1; dp.exp_bytes = (int64_t) L.down_x.nb2;
        dp.E = E; dp.F = F; dp.topk = NU; dp.nmax = W; dp.sel = sel; dp.wsel = wsel; dp.act = actq; dp.yd = yd; dp.cnt = ecnt; dp.n_dev = &d_step->n;
        dq.bd = L.down_b; dq.b_stride = E;
        float * ty = tr ? trace_ptr(tr, tp) : nullptr;
        if (ty) { dp.y = ty; dp.y_stride = E; }      // (stored, then added by k_gpo_add: the same numbers either way)
        else { dp.X = X; dp.X_stride = E; dp.inj = d_step->one; dp.inj_stride = 1; dp.HC = 1; }
        switch (L.down_x.type) {
#define X(T) case T: go("k_gpo_down<" #T ">", k_gpo_down<T>, dim3(E / 32, slots), dim3(128), wgemv_smem(T), dq); break;
            GPO_TYPES(X)
#undef X
#define X(T) case T: go("k_gpo_down<" #T ">", k_gpo_down<T>, dim3(E / 32, slots), dim3(128), 0, dq); break;
            GPO_FTYPES(X)
#undef X
            default: return fail(std::string("expert weights of type ") + qtype_info(L.down_x.type).name);
        }
        if (ty) go("k_gpo_add", k_gpo_add, dim3((E + 255) / 256, W), dim3(256), 0, X, ty, (const float *) nullptr, E, (const Step *) d_step);
        return err.empty();
    }

    // ---- one window: W columns ----
    bool record_step(int W, const TraceDst * tr) {
        if (!family) {
            copy(d_step, h_step, sizeof(Step), H2D);
            if (m.tok_embd.data) copy(tok, h_tok, (size_t) W * 4, H2D);
            else copy(embd, h_embd, (size_t) W * E * 4, H2D);
            go("k_gpo_args", k_gpo_args, dim3(WMAX), dim3(128), 0, d_step, (const int32_t *) nullptr, (const int64_t *) nullptr,
               swa_sel, swa_info, any_swa ? m.n_swa : 0, swa_ring);
        } else
            go("k_gpo_args", k_gpo_args, dim3(WMAX), dim3(128), 0, d_step, o.dev_n_tok, o.dev_pos0, swa_sel, swa_info, any_swa ? m.n_swa : 0, swa_ring);
        {
            EmbedArgs ep;
            std::memset(&ep, 0, sizeof ep);
            ep.X = X; ep.E = E; ep.st = d_step;
            if (m.tok_embd.data) {
                ep.tok = family ? o.dev_tokens : tok; ep.table = (const uint8_t *) m.tok_embd.data; ep.type = m.tok_embd.type;
                ep.row_bytes = (int64_t) m.tok_embd.nb1; ep.blk = qtype_info(m.tok_embd.type).blk; ep.bbytes = qtype_info(m.tok_embd.type).bytes;
            } else ep.rows = embd;
            go("k_gpo_embed", k_gpo_embed, dim3((E + 255) / 256, W), dim3(256), 0, ep);
        }
        int tp = 0;
        for (int li = 0; li < m.n_layer; ++li) {
            const Layer & L = m.layers[li];
            norm(L.attn_norm, W);
            if (!attention(L, W, tr, tp)) return false;
            ++tp;
            norm(L.ffn_norm, W);
            if (!ffn(L, W, tr, tp)) return false;
            ++tp;
        }
        norm(m.out_norm, W);
        if (tr) copy(trace_ptr(tr, tp), xn, (size_t) W * E * 4, D2D);
        if (o.want_hidden) {
            if (family) { if (o.dev_hidden) copy(o.dev_hidden, xn, (size_t) W * E * 4, D2D); }
            else copy(h_hid, xn, (size_t) W * E * 4, D2H);
        }
        float * lg = family ? o.dev_logits : logits;
        const int ls = family ? o.vocab_stride : vstride;
        if (!products({{m.head, wseg(m.head, WE_STORE, lg, ls, 0, m.n_vocab)}}, xq, E / 32, E, "output head")) return false;
        if (!family) copy(h_logits, logits, (size_t) W * vstride * 4, D2H);
        return err.empty();
    }

    // ---- create ----
    bool check_shapes() {
        if (m.n_layer < 1 || (int) m.layers.size() != m.n_layer) return fail("no layers");
        if (E <= 0 || E % 32) return fail("the width isn't a multiple of 32");
        if (m.ctx < 1) return fail("no context memory");
        if (!m.out_norm || !m.head.valid()) return fail("no final norm or head");
        if (m.head.ne0 != E || !type_ok(m.head.type)) return fail("the head's shape or type");
        if (m.tok_embd.data && (m.tok_embd.ne0 != E || qtype_info(m.tok_embd.type).blk <= 0)) return fail("the embedding's shape or type");
        if (hd != 64 && hd != 128 && hd != 256) return fail("attention heads " + std::to_string(hd) + " wide (64, 128 or 256 taken)");
        if (nkv < 1 || nh % nkv || nh / nkv > kAttGMax) return fail("attention head counts");
        if (m.n_rot < 2 || m.n_rot > hd || m.n_rot % 2 || m.n_rot > kRotMax) return fail("the rotated size");
        if (!m.rope_ff.empty() && (int) m.rope_ff.size() < m.n_rot / 2) return fail("rotation factors for fewer pairs than rotated");
        if (m.kv_type != KV_F16 && m.kv_type != KV_Q8_0) return fail("context memory type");
        if (m.kv_type == KV_Q8_0 && hd % 32) return fail("a q8_0 context memory needs heads of whole blocks");
        if (m.n_expert < 1 || m.n_expert > kExpertsMax || NU < 1 || NU > kTopkMax || NU > m.n_expert) return fail("expert counts the router doesn't take");
        if (F <= 0 || F % 32) return fail("the expert width isn't a multiple of 32");
        const size_t kvb = (size_t) kv_row_bytes(m.kv_type, hd) * nkv;
        int ring = -1;
        for (const Layer & L : m.layers) {
            if (!L.attn_norm || !L.ffn_norm) return fail("a layer without its norms");
            if (!L.wq.data || !L.wk.data || !L.wv.data || !L.wo.data || !L.k_cache || !L.v_cache) return fail("attention pieces missing");
            if (L.wq.ne1 != nh * hd || L.wk.ne1 != nkv * hd || L.wv.ne1 != nkv * hd || L.wo.ne1 != E || L.wo.ne0 != nh * hd) return fail("the attention's rows");
            for (const Mat * w : {&L.wq, &L.wk, &L.wv}) if (w->ne0 != E || !type_ok(w->type)) return fail("an attention product's shape or type");
            if (!type_ok(L.wo.type)) return fail("the attention output's type");
            if (L.k_row < kvb || L.v_row < kvb) return fail("context memory rows narrower than the heads");
            if (L.swa) {
                if (m.n_swa < 1) return fail("a sliding layer without a window");
                if (L.ring && L.ring < m.n_swa + WMAX - 1) return fail("a ring of " + std::to_string(L.ring) + " rows (the window + 15 needed)");
                if (ring >= 0 && ring != L.ring) return fail("sliding layers with different rings");
                ring = L.ring;
            } else if (L.ring) return fail("a ring on a full-attention layer");
            if (!L.router.data || !L.down_x.data || !(L.gate_up_x.data || (L.gate_x.data && L.up_x.data))) return fail("experts missing");
            if (L.router.ne1 != m.n_expert || L.router.ne0 != E || !type_ok(L.router.type)) return fail("the router's shape or type");
            const Mat & gm = L.gate_up_x.data ? L.gate_up_x : L.gate_x;
            if (gm.ne0 != E || gm.ne1 != (L.gate_up_x.data ? 2 : 1) * F || gm.ne2 != m.n_expert) return fail("the experts' gate/up shape");
            if (L.up_x.data && (L.up_x.ne1 != F || L.up_x.type != gm.type || L.up_x.ne2 != m.n_expert)) return fail("the experts' up shape or type");
            if (L.down_x.ne0 != F || L.down_x.ne1 != E || L.down_x.ne2 != m.n_expert) return fail("the experts' down shape");
        }
        swa_ring = ring > 0 ? ring : 0;
        return true;
    }

    size_t layout(char * base) {
        size_t off = 0;
        auto take = [&](size_t bytes) -> void * { off = (off + 255) & ~(size_t) 255; void * p = base ? base + off : nullptr; off += bytes < 16 ? 16 : bytes; return p; };
#define TAKE(ptr, T, n) ptr = (T *) take((size_t) (n) * sizeof(T))
        const size_t Wn = WMAX;
        TAKE(d_step, Step, 1);
        TAKE(X, float, Wn * E); TAKE(xn, float, Wn * E); TAKE(xq, A8g, Wn * E / 32); TAKE(ya, float, Wn * E);
        TAKE(qq, float, Wn * nh * hd + 1); TAKE(kk, float, Wn * nkv * hd + 1); TAKE(vv, float, Wn * nkv * hd + 1); TAKE(qbuf, float, Wn * nh * hd + 1);
        TAKE(part_o, float, Wn * nh * kAttSplit * hd + 1); TAKE(part_m, float, Wn * nh * kAttSplit + 1); TAKE(part_l, float, Wn * nh * kAttSplit + 1);
        TAKE(oq, A8g, Wn * (oq_cols() > 0 ? oq_cols() : 1));
        TAKE(swa_sel, int, Wn * (m.n_swa > 0 ? m.n_swa : 1)); TAKE(swa_info, int, Wn * 2);
        TAKE(rlog, float, Wn * (m.n_expert + 1)); TAKE(sel, int, Wn * (NU > 0 ? NU : 1)); TAKE(wsel, float, Wn * (NU > 0 ? NU : 1));
        TAKE(actq, A8g, Wn * (NU + 1) * F / 32 + 1);          // [c][topk + 1][F / 32]: the library's layout (last slot unused)
        TAKE(yd, float, Wn * (NU + 1) * E);
        TAKE(rcnt, int, 1); TAKE(ecnt, int, E / 32 > 0 ? E / 32 : 1);
        TAKE(embd, float, Wn * E); TAKE(tok, int32_t, Wn);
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
            vec(L.attn_norm, (size_t) E); vec(L.ffn_norm, (size_t) E);
            for (const Mat * w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.router, &L.gate_up_x, &L.gate_x, &L.up_x, &L.down_x}) mat(*w);
            vec(L.bq, (size_t) nh * hd); vec(L.bk, (size_t) nkv * hd); vec(L.bv, (size_t) nkv * hd); vec(L.bo, (size_t) E);
            vec(L.sinks, (size_t) nh); vec(L.router_b, (size_t) m.n_expert);
            vec(L.gate_b, (size_t) m.n_expert * F); vec(L.up_b, (size_t) m.n_expert * F);
            vec(L.down_b, (size_t) m.n_expert * E);
            const size_t rows = (size_t) (L.swa && L.ring ? L.ring : m.ctx);
            add_range(L.k_cache, L.k_row * rows); add_range(L.v_cache, L.v_row * rows);
        }
        vec(m.out_norm, (size_t) E); mat(m.head); mat(m.tok_embd);
    }

    void sizes(const Model & mm) {
        m = mm;
        E = m.n_embd; nh = m.n_head; nkv = m.n_head_kv; hd = m.head_dim;
        NU = m.n_expert_used; F = m.n_ff_exp; vstride = m.n_vocab;
        any_swa = false;
        for (const Layer & L : m.layers) any_swa |= L.swa;
        // the rotation frequencies: base^(-2i / n_rot), divided by the YaRN factor of the pair (src/model/load.cpp)
        for (int i = 0; i < kRotMax / 2; ++i) {
            double f = (m.n_rot > 0 && i < m.n_rot / 2) ? std::pow((double) m.rope_base, -2.0 * i / (double) m.n_rot) : 0.0;
            if (i < (int) m.rope_ff.size() && m.rope_ff[(size_t) i] > 0) f /= (double) m.rope_ff[(size_t) i];
            inv[i] = (float) f;
        }
    }

    bool build(const Model & mm, const Options & oo) {
        o = oo;
        family = o.scratch != nullptr;
        sizes(mm);
        if (!check_shapes()) return false;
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
            if (!r_alloc_host((void **) &h_step, sizeof(Step)) || !r_alloc_host((void **) &h_embd, (size_t) WMAX * E * 4) ||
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
        r_free_host(h_step); r_free_host(h_embd); r_free_host(h_tok); r_free_host(h_logits); r_free_host(h_hid);
    }

    // ---- standalone ----
    int step(int n, int pos0, const int32_t * tokens, const float * e, bool undo, float * out_logits, float * out_hidden) override {
        if (family) { err = "step() is the standalone call"; return 1; }
        if (n < 1 || n > WMAX) { err = "window of " + std::to_string(n) + " tokens"; return 1; }
        if (pos0 < 0 || pos0 + n > m.ctx) { err = "position " + std::to_string(pos0 + n - 1) + " is past the context"; return 1; }
        if (pending_undo) { err = "a check wasn't accepted before the next step"; return 1; }
        h_step->n = n; h_step->pos0 = pos0;
        for (int c = 0; c < WMAX; ++c) { h_step->pos[c] = pos0 + c; h_step->one[c] = 1.0f; }
        if (m.tok_embd.data) { if (!tokens) { err = "token ids needed"; return 1; } std::memcpy(h_tok, tokens, (size_t) n * 4); }
        else { if (!e) { err = "embedding rows needed"; return 1; } std::memcpy(h_embd, e, (size_t) n * E * 4); }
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
        pending_undo = undo;
        pending_n = n;
        return 0;
    }
    int accept(int n_keep) override {
        if (!pending_undo) return 0;
        pending_undo = false;
        if (n_keep < 0 || n_keep > pending_n) { err = "accept of more tokens than the check had"; return 1; }
        return 0;                                    // (nothing to put back: keys and values only, see gpo.h)
    }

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
        for (int i = 0; i < m.n_layer; ++i) {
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

} // namespace gpo
} // namespace tlm
