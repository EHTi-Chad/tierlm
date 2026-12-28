// qwen35 family: the host side of the decode step (q35.h). Records one window of 1-16 tokens as launches of the kernel
// library's shared blocks:
//
//   embedding row (k_q35_embed) -> per layer:
//     N1 RMS norm (k_hc_norm, one copy) -> DeltaNet: in products with the causal convolution in their epilogue
//       (k_wgemv_epi WE_CONV / WE_STORE), the memory + gated norm (k_gdn, silu gate), out product added back (WE_INJECT)
//     or attention: q|gate, k, v products, q/k norms + partial NeoX rope + f16 cache (k_attn_prep), k_attn in 32 parts,
//       combine x sigmoid(gate) (k_attn_comb), out product added back
//     N1 again (post_attention_norm) -> dense SwiGLU (the experts kernels with the shared slot only) or router + top-k
//       (k_router, the shared expert's gate row in the same launch) and grouped experts (k_exp_gate_up / k_exp_down)
//   -> final norm -> head product into the logits.
//
// Undo: an undoable window leaves the DeltaNet memories and convolution inputs alone (its inputs stay in the window's
// own buffers); the commit (k_gdn<false, true> + k_gdn_conv_commit) replays the kept tokens, the same operations in the
// same order, so the state equals one-token-at-a-time steps bit for bit. Family mode records every window undo-style
// with the commit by Step::n_keep in the same graph (n for a plain window, 0 for a check, whose accept commits later),
// so one graph per width serves both; a 1-token window writes the state directly.
#include "q35.h"
#include "q35_kernels.cuh"
#include "../../kernels/wgemv_epi.cuh"
#include "../../kernels/hc.cuh"
#include "../../kernels/router.cuh"
#include "../../kernels/experts.cuh"
#include "../../kernels/gdn.cuh"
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
namespace q35 {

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

// The weight types the kernels are made for (one instance a type and a card): what Qwen3.5 / 3.6 / Next files use. Any
// other type refuses at create and the old path runs the model.
#define Q35_TYPES(X) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_0) X(T_Q2_K) X(T_Q3_K) X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) \
    X(T_IQ4_NL) X(T_IQ4_XS) X(T_MXFP4) X(T_NVFP4)
#define Q35_FTYPES(X) X(T_F32) X(T_F16) X(T_BF16)
static bool qtype_ok(int t) {
#define X(T) if (t == T) return true;
    Q35_TYPES(X)
#undef X
    return false;
}
static bool ftype_ok(int t) { return t == T_F32 || t == T_F16 || t == T_BF16; }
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
    cudaGraphExec_t graphs[2][WMAX + 1] = {};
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
    float * X = nullptr, * xn = nullptr;
    A8g * xq = nullptr, * oq = nullptr, * actq = nullptr, * shq = nullptr;
    std::vector<float *> proj, dcv, bab;           // per DeltaNet layer: its window's inputs, kept for the commit
    float * dno = nullptr;
    int * dncnt = nullptr;
    float * qg = nullptr, * kk = nullptr, * vv = nullptr, * qbuf = nullptr;
    float * part_o = nullptr, * part_m = nullptr, * part_l = nullptr;
    float * rlog = nullptr, * sgraw = nullptr, * wsel = nullptr, * shg = nullptr, * shu = nullptr, * ysh = nullptr, * yff = nullptr, * yd = nullptr;
    int * sel = nullptr, * rcnt = nullptr, * ecnt = nullptr;
    float * embd = nullptr, * logits = nullptr;
    int32_t * tok = nullptr;
    // pinned host memory (standalone)
    Step * h_step = nullptr;
    float * h_embd = nullptr, * h_logits = nullptr, * h_hid = nullptr;
    int32_t * h_tok = nullptr;

    // sizes
    int E = 0, S = 0, Hk = 0, Hv = 0, CD = 0, nh = 0, nkv = 0, hd = 0, n_gdn = 0, vstride = 0, F_act = 0, NU = 0;
    bool moe = false;
    std::vector<int> gdn_index;         // layer -> DeltaNet index or -1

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
    struct ConvCfg { const float * cw; const float * cst; float * cout; };
    bool products(const std::vector<Prod> & all, const A8g * x, int xs, int k, int W, const char * what, const ConvCfg * cv = nullptr) {
        std::vector<Prod> list = all;
        while (!list.empty()) {
            const int t = list[0].w.type;
            WgemvEpiArgs p;
            std::memset(&p, 0, sizeof p);
            p.k = k; p.parts = 1; p.x = x; p.x_stride = xs; p.n_dev = &d_step->n;
            p.X = X; p.X_stride = E; p.E = E; p.HC = 1; p.inj = d_step->one; p.inj_stride = 1;
            if (cv) { p.conv_w = cv->cw; p.conv_state = cv->cst; p.cout = cv->cout; p.cout_stride = CD; p.cd = CD; p.kc = m.ssm_conv; }
            std::vector<Prod> rest;
            for (auto & e : list) { if (e.w.type == t && p.nseg < 4) p.s[p.nseg++] = e.s; else rest.push_back(e); }
            const bool tt = W >= o.tier_t_min && qtype_ok(t);
            int blocks = ((tt ? wepi_tiles(p) : wepi_items(p)) + 3) / 4;
            if (blocks > 4 * sms) blocks = 4 * sms;
            if (blocks < 1) blocks = 1;
            switch (t) {
#define X(T) case T: { if (tt) go("k_wgemv_epi_t<" #T ">", k_wgemv_epi_t<T>, dim3(blocks), dim3(128), wgemv_smem(T), p); \
                     else go("k_wgemv_epi<" #T ">", k_wgemv_epi<T>, dim3(blocks), dim3(128), wgemv_smem(T), p); } break;
                Q35_TYPES(X)
#undef X
#define X(T) case T: go("k_wgemv_epi<" #T ">", k_wgemv_epi<T>, dim3(blocks), dim3(128), 0, p); break;
                Q35_FTYPES(X)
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
    int oq_cols() const { return (S * Hv > nh * hd ? S * Hv : nh * hd) / 32; }

    GdnArgs gdn_args(int li) {
        const int g = gdn_index[li];
        const Layer & L = m.layers[li];
        GdnArgs a;
        std::memset(&a, 0, sizeof a);
        a.state = L.ssm_state; a.cv = dcv[g]; a.cv_stride = CD; a.ba = bab[g]; a.ba_stride = 2 * Hv; a.dt = L.dt; a.A = L.a;
        a.o = dno; a.o_stride = S * Hv; a.z = proj[g] + CD; a.z_stride = CD + S * Hv; a.norm_w = L.ssm_norm; a.oq = oq; a.oq_stride = oq_cols();
        a.cnt = dncnt; a.sig_gate = m.dn_sigmoid_gate ? 1 : 0; a.Hk = Hk; a.Hv = Hv; a.grouped = m.v_grouped ? 1 : 0; a.eps = m.rms_eps;
        a.n_dev = &d_step->n;
        return a;
    }
    // the conversation state advanced by Step::n_keep tokens: DeltaNet memories and convolution inputs
    void commits() {
        for (int li = 0; li < m.n_layer; ++li) {
            if (gdn_index[li] < 0) continue;
            GdnArgs a = gdn_args(li);
            a.n_dev = &d_step->n_keep;
            go("k_gdn<0,1>", k_gdn<false, true>, dim3(Hv, 4), dim3(128), 0, a);
            go("k_gdn_conv_commit", k_gdn_conv_commit, dim3((CD + 255) / 256), dim3(256), 0, m.layers[li].conv_state,
               (const float *) proj[gdn_index[li]], CD + S * Hv, CD, m.ssm_conv, (const int *) &d_step->n_keep);
        }
    }

    // ---- one layer of a window ----
    bool deltanet(int li, const Layer & L, int W, const TraceDst * tr, int tp, bool undo_mode) {
        const int g = gdn_index[li], ps = CD + S * Hv;
        std::vector<Prod> l;
        if (L.qkvz.data) l.push_back({L.qkvz, wseg(L.qkvz, WE_CONV, proj[g], ps)});
        else { l.push_back({L.qkv, wseg(L.qkv, WE_CONV, proj[g], ps)}); l.push_back({L.z, wseg(L.z, WE_STORE, proj[g] + CD, ps)}); }
        if (L.ba.data) l.push_back({L.ba, wseg(L.ba, WE_STORE, bab[g], 2 * Hv)});
        else if (L.ba_grouped.data) {          // qwen3next: per key head [R betas | R alphas]: a segment each
            const int R = Hv / Hk;
            for (int k = 0; k < Hk; ++k) {
                l.push_back({L.ba_grouped, wseg(L.ba_grouped, WE_STORE, bab[g] + k * R, 2 * Hv, (int64_t) k * 2 * R, R)});
                l.push_back({L.ba_grouped, wseg(L.ba_grouped, WE_STORE, bab[g] + Hv + k * R, 2 * Hv, (int64_t) k * 2 * R + R, R)});
            }
        } else { l.push_back({L.beta, wseg(L.beta, WE_STORE, bab[g], 2 * Hv)}); l.push_back({L.alpha, wseg(L.alpha, WE_STORE, bab[g] + Hv, 2 * Hv)}); }
        // (the convolution segment first, so it is in the first launch with the conv settings: every launch has them)
        const ConvCfg cc{L.conv_w, L.conv_state, dcv[g]};
        if (!products(l, xq, E / 32, E, W, "DeltaNet in", &cc)) return false;
        const GdnArgs ga = gdn_args(li);
        if (undo_mode) go("k_gdn<1,0>", k_gdn<true, false>, dim3(Hv, 4), dim3(128), 0, ga);
        else {
            go("k_gdn<1,1>", k_gdn<true, true>, dim3(Hv, 4), dim3(128), 0, ga);
            go("k_gdn_conv_commit", k_gdn_conv_commit, dim3((CD + 255) / 256), dim3(256), 0, L.conv_state, (const float *) proj[g], ps, CD,
               m.ssm_conv, (const int *) &d_step->n);
        }
        if (tr && !products({{L.ssm_out, wseg(L.ssm_out, WE_STORE, trace_ptr(tr, tp), E)}}, oq, oq_cols(), S * Hv, W, "trace")) return false;
        return products({{L.ssm_out, wseg(L.ssm_out, WE_INJECT, nullptr, 0)}}, oq, oq_cols(), S * Hv, W, "DeltaNet out");
    }

    bool attention(const Layer & L, int W, const TraceDst * tr, int tp) {
        std::vector<Prod> l = {{L.wq, wseg(L.wq, WE_STORE, qg, 2 * nh * hd)}, {L.wk, wseg(L.wk, WE_STORE, kk, nkv * hd)},
                               {L.wv, wseg(L.wv, WE_STORE, vv, nkv * hd)}};
        if (!products(l, xq, E / 32, E, W, "attention in")) return false;
        AttnPrepArgs ap;
        std::memset(&ap, 0, sizeof ap);
        ap.qg = qg; ap.qg_stride = 2 * nh * hd; ap.gated = 1; ap.kk = kk; ap.kk_stride = nkv * hd; ap.vv = vv; ap.vv_stride = nkv * hd;
        ap.q_norm = L.q_norm; ap.k_norm = L.k_norm; ap.k_cache = (uint8_t *) L.k_cache; ap.v_cache = (uint8_t *) L.v_cache;
        ap.k_cell = (int64_t) L.k_row; ap.v_cell = (int64_t) L.v_row; ap.kv_type = KV_F16; ap.qbuf = qbuf; ap.qbuf_stride = nh * hd;
        ap.n_head = nh; ap.n_kv = nkv; ap.hd = hd; ap.n_rot = m.n_rot;
        ap.base = m.rope_base; ap.fscale = m.rope_scale; ap.mscale = m.rope_attn_factor; ap.eps = m.rms_eps; ap.pos = d_step->pos;
        ap.n_dev = &d_step->n;
        go("k_attn_prep", k_attn_prep, dim3(nh + nkv, W), dim3(hd), 0, ap);
        AttArgs at;
        std::memset(&at, 0, sizeof at);
        at.q = qbuf; at.q_stride = nh * hd; at.k_cache = ap.k_cache; at.v_cache = ap.v_cache; at.k_cell = ap.k_cell; at.v_cell = ap.v_cell;
        at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_kv = nkv;
        at.scale = m.kq_scale > 0 ? m.kq_scale : 1.0f / std::sqrt((float) hd); at.R = 1; at.pos = d_step->pos; at.n_dev = &d_step->n;
        if (hd == 256) go("k_attn<256,f16>", k_attn<256, KV_F16>, dim3(nkv, kAttSplit, W), dim3(256), 0, at);
        else           go("k_attn<128,f16>", k_attn<128, KV_F16>, dim3(nkv, kAttSplit, W), dim3(256), 0, at);
        AttCombArgs cp;
        std::memset(&cp, 0, sizeof cp);
        cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.qg = qg; cp.qg_stride = 2 * nh * hd;
        cp.oq = oq; cp.oq_stride = oq_cols(); cp.n_head = nh; cp.hd = hd; cp.n_dev = &d_step->n;
        go("k_attn_comb", k_attn_comb, dim3(nh, W), dim3(hd), 0, cp);
        if (tr && !products({{L.wo, wseg(L.wo, WE_STORE, trace_ptr(tr, tp), E)}}, oq, oq_cols(), nh * hd, W, "trace")) return false;
        return products({{L.wo, wseg(L.wo, WE_INJECT, nullptr, 0)}}, oq, oq_cols(), nh * hd, W, "attention out");
    }

    // the shared slot can ride in the routed experts' launches: same types, same width
    bool sh_slot(const Layer & L) const {
        if (!moe) return true;                       // (dense: the FFN is the shared slot)
        const Mat & gm = L.gate_up_x.data ? L.gate_up_x : L.gate_x;
        return L.down_s.data && L.gate_s.type == gm.type && L.up_s.type == gm.type && L.down_s.type == L.down_x.type &&
               m.n_ff_shexp == m.n_ff_exp;
    }
    bool ffn(const Layer & L, int W, const TraceDst * tr, int tp) {
        const bool tt = W >= o.tier_t_min;
        ExpGuArgs ep;
        std::memset(&ep, 0, sizeof ep);
        ExpDownArgs dp;
        std::memset(&dp, 0, sizeof dp);
        int gu_type = 0, dn_type = 0, F = 0, topk = 0;
        const bool slot = sh_slot(L);
        const float * sg = nullptr;
        if (!moe) {                                  // dense SwiGLU: the experts kernels' shared slot alone (topk 0)
            F = m.n_ff; topk = 0;
            ep.shg = (const uint8_t *) L.gate.data; ep.shu = (const uint8_t *) L.up.data; ep.sh_row_bytes = (int64_t) L.gate.nb1;
            ep.sh_sc_g = ep.sh_sc_u = 1.0f;
            dp.shd = (const uint8_t *) L.down.data; dp.sh_row_bytes = (int64_t) L.down.nb1; dp.sh_sc = 1.0f;
            gu_type = L.gate.type; dn_type = L.down.type;
        } else {
            F = m.n_ff_exp; topk = NU;
            const bool gate_in_router = L.gate_inp_s.data && L.gate_inp_s.type == L.router.type;
            RouterArgs ra;
            std::memset(&ra, 0, sizeof ra);
            ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1;
            if (gate_in_router) { ra.wg = (const uint8_t *) L.gate_inp_s.data; ra.wg_row_bytes = (int64_t) L.gate_inp_s.nb1; ra.sg = sgraw; }
            ra.h = xn; ra.h_stride = E; ra.hq = xq; ra.hq_stride = E / 32; ra.ne = m.n_expert; ra.k = E; ra.topk = NU;
            ra.mode = RT_SOFTMAX; ra.renorm = m.expert_renorm ? 1 : 0; ra.wscale = m.expert_scale != 0.0f ? m.expert_scale : 1.0f;
            ra.logits = rlog; ra.cnt = rcnt; ra.sel = sel; ra.wsel = wsel; ra.n_dev = &d_step->n;
            switch (L.router.type) {
#define X(T) case T: go("k_router<" #T ">", k_router<T>, dim3(sms), dim3(128), wgemv_smem(T), ra); break;
                Q35_TYPES(X) Q35_FTYPES(X)
#undef X
                default: return fail(std::string("router weights of type ") + qtype_info(L.router.type).name);
            }
            if (L.gate_inp_s.data && !gate_in_router &&      // (the shared gate row in another type: a product of its own)
                !products({{L.gate_inp_s, wseg(L.gate_inp_s, WE_STORE, sgraw, 1, 0, 1)}}, xq, E / 32, E, W, "shared expert gate")) return false;
            if (L.gate_inp_s.data) sg = sgraw;
            const Mat & gm = L.gate_up_x.data ? L.gate_up_x : L.gate_x;
            ep.g = (const uint8_t *) gm.data; ep.g_row_bytes = (int64_t) gm.nb1; ep.g_exp_bytes = (int64_t) gm.nb2;
            if (L.gate_up_x.data) { ep.u = ep.g + (size_t) F * gm.nb1; ep.u_row_bytes = ep.g_row_bytes; ep.u_exp_bytes = ep.g_exp_bytes; }
            else { ep.u = (const uint8_t *) L.up_x.data; ep.u_row_bytes = (int64_t) L.up_x.nb1; ep.u_exp_bytes = (int64_t) L.up_x.nb2; }
            if (slot && L.down_s.data) {
                ep.shg = (const uint8_t *) L.gate_s.data; ep.shu = (const uint8_t *) L.up_s.data; ep.sh_row_bytes = (int64_t) L.gate_s.nb1;
                ep.sh_sc_g = ep.sh_sc_u = 1.0f;
                dp.shd = (const uint8_t *) L.down_s.data; dp.sh_row_bytes = (int64_t) L.down_s.nb1; dp.sh_sc = 1.0f; dp.sg = sg;
            }
            dp.d = (const uint8_t *) L.down_x.data; dp.row_bytes = (int64_t) L.down_x.nb1; dp.exp_bytes = (int64_t) L.down_x.nb2;
            gu_type = gm.type; dn_type = L.down_x.type;
        }
        ep.F = F; ep.K = E; ep.topk = topk; ep.nmax = W; ep.sel = sel; ep.x = xq; ep.x_stride = E / 32; ep.act = actq; ep.n_dev = &d_step->n;
        const unsigned slots = (unsigned) (W * topk + 1);
        switch (gu_type) {
#define X(T) case T: { if (tt) go("k_exp_gate_up_t<" #T ">", k_exp_gate_up_t<T>, dim3(F / 32, slots), dim3(128), wgemv_smem(T), ep); \
                     else go("k_exp_gate_up<" #T ">", k_exp_gate_up<T>, dim3(F / 32, slots), dim3(256), wgemv_smem(T), ep); } break;
            Q35_TYPES(X)
#undef X
#define X(T) case T: go("k_exp_gate_up<" #T ">", k_exp_gate_up<T>, dim3(F / 32, slots), dim3(256), 0, ep); break;
            Q35_FTYPES(X)
#undef X
            default: return fail(std::string("feed-forward weights of type ") + qtype_info(gu_type).name);
        }
        const bool apart = moe && L.down_s.data && !slot;
        if (apart) {                                 // the shared expert in another type: products, SwiGLU, down
            const int F2 = m.n_ff_shexp;
            if (!products({{L.gate_s, wseg(L.gate_s, WE_STORE, shg, F2)}, {L.up_s, wseg(L.up_s, WE_STORE, shu, F2)}}, xq, E / 32, E, W, "shared expert")) return false;
            go("k_q35_swiglu_q", k_q35_swiglu_q, dim3(8), dim3(128), 0, (const float *) shg, (const float *) shu, F2, shq, (const Step *) d_step);
            if (!products({{L.down_s, wseg(L.down_s, WE_STORE, ysh, E)}}, shq, F2 / 32, F2, W, "shared expert down")) return false;
        }
        dp.E = E; dp.F = F; dp.topk = topk; dp.nmax = W; dp.sel = sel; dp.wsel = wsel; dp.act = actq; dp.yd = yd; dp.cnt = ecnt; dp.n_dev = &d_step->n;
        float * ty = tr ? trace_ptr(tr, tp) : apart ? yff : nullptr;
        if (ty) { dp.y = ty; dp.y_stride = E; }      // (stored, then added by k_q35_ffn_add: the same numbers either way)
        else { dp.X = X; dp.X_stride = E; dp.inj = d_step->one; dp.inj_stride = 1; dp.HC = 1; }
        switch (dn_type) {
#define X(T) case T: { if (tt) go("k_exp_down_t<" #T ">", k_exp_down_t<T>, dim3(E / 32, slots), dim3(64), wgemv_smem(T), dp); \
                     else go("k_exp_down<" #T ">", k_exp_down<T>, dim3(E / 32, slots), dim3(128), wgemv_smem(T), dp); } break;
            Q35_TYPES(X)
#undef X
#define X(T) case T: go("k_exp_down<" #T ">", k_exp_down<T>, dim3(E / 32, slots), dim3(128), 0, dp); break;
            Q35_FTYPES(X)
#undef X
            default: return fail(std::string("feed-forward weights of type ") + qtype_info(dn_type).name);
        }
        if (ty) go("k_q35_ffn_add", k_q35_ffn_add, dim3((E + 255) / 256, W), dim3(256), 0, X, ty, (const float *) (apart ? ysh : nullptr),
                   sg, E, (const Step *) d_step);
        return err.empty();
    }

    // ---- one window: W columns; undo_mode: the DeltaNet state is left alone (a commit follows) ----
    bool record_step(int W, const TraceDst * tr, bool undo_mode) {
        if (!family) {
            copy(d_step, h_step, sizeof(Step), H2D);
            if (m.tok_embd.data) copy(tok, h_tok, (size_t) W * 4, H2D);
            else copy(embd, h_embd, (size_t) W * E * 4, H2D);
        } else
            go("k_q35_args", k_q35_args, dim3(1), dim3(1), 0, d_step, o.dev_n_tok, o.dev_pos0, o.dev_undo, (const int32_t *) nullptr);
        {
            EmbedArgs ep;
            std::memset(&ep, 0, sizeof ep);
            ep.X = X; ep.E = E; ep.st = d_step; ep.scale = m.embd_scale;
            if (m.tok_embd.data) {
                ep.tok = family ? o.dev_tokens : tok; ep.table = (const uint8_t *) m.tok_embd.data; ep.type = m.tok_embd.type;
                ep.row_bytes = (int64_t) m.tok_embd.nb1; ep.blk = qtype_info(m.tok_embd.type).blk; ep.bbytes = qtype_info(m.tok_embd.type).bytes;
            } else ep.rows = embd;
            go("k_q35_embed", k_q35_embed, dim3((E + 255) / 256, W), dim3(256), 0, ep);
        }
        int tp = 0;
        for (int li = 0; li < m.n_layer; ++li) {
            const Layer & L = m.layers[li];
            norm(L.attn_norm, W);
            if (!(L.kind == DELTANET ? deltanet(li, L, W, tr, tp, undo_mode) : attention(L, W, tr, tp))) return false;
            ++tp;
            norm(L.ffn_norm, W);
            if (!ffn(L, W, tr, tp)) return false;
            ++tp;
        }
        if (undo_mode && family) commits();          // (by Step::n_keep: n for a plain window, 0 for a check)
        norm(m.out_norm, W);
        if (tr) copy(trace_ptr(tr, tp), xn, (size_t) W * E * 4, D2D);
        if (o.want_hidden) {                         // (what the MTP block reads: the hidden state after the final norm)
            if (family) { if (o.dev_hidden) copy(o.dev_hidden, xn, (size_t) W * E * 4, D2D); }
            else copy(h_hid, xn, (size_t) W * E * 4, D2H);
        }
        float * lg = family ? o.dev_logits : logits;
        const int ls = family ? o.vocab_stride : vstride;
        if (!products({{m.head, wseg(m.head, WE_STORE, lg, ls, 0, m.n_vocab)}}, xq, E / 32, E, W, "output head")) return false;
        if (!family) copy(h_logits, logits, (size_t) W * vstride * 4, D2H);
        return err.empty();
    }

    // ---- create ----
    bool check_shapes() {
        if (m.n_layer < 1 || (int) m.layers.size() != m.n_layer) return fail("no layers");
        if (E <= 0 || E % 32) return fail("the width isn't a multiple of 32");
        if (m.ctx < 1) return fail("no context memory");
        if (!m.out_norm || !m.head.valid()) return fail("no final norm or head");
        if (m.head.ne0 != E || (!qtype_ok(m.head.type) && !ftype_ok(m.head.type))) return fail("the head's shape or type");
        if (m.tok_embd.data && (m.tok_embd.ne0 != E || qtype_info(m.tok_embd.type).blk <= 0)) return fail("the embedding's shape or type");
        bool any_dn = false, any_at = false;
        for (const Layer & L : m.layers) {
            if (!L.attn_norm || !L.ffn_norm) return fail("a layer without its norms");
            if (L.kind == DELTANET) {
                any_dn = true;
                if (!(L.qkvz.data || (L.qkv.data && L.z.data))) return fail("DeltaNet without its projections");
                if (!(L.ba.data || L.ba_grouped.data || (L.beta.data && L.alpha.data))) return fail("DeltaNet without beta and alpha");
                if (!L.conv_w || !L.dt || !L.a || !L.ssm_norm || !L.ssm_out.data || !L.conv_state || !L.ssm_state) return fail("DeltaNet pieces missing");
                if (L.qkvz.data && L.qkvz.ne1 != CD + S * Hv) return fail("attn_qkv_gate's rows");
                if (L.qkv.data && (L.qkv.ne1 != CD || L.z.ne1 != S * Hv)) return fail("attn_qkv's rows");
                if (L.ba_grouped.data && L.ba_grouped.ne1 != 2 * Hv) return fail("ssm_ba's rows");
                if (L.beta.data && L.beta.ne1 != Hv) return fail("DeltaNet with several updates a token");
            } else {
                any_at = true;
                if (!L.wq.data || !L.wk.data || !L.wv.data || !L.wo.data || !L.q_norm || !L.k_norm || !L.k_cache || !L.v_cache) return fail("attention pieces missing");
                if (L.wq.ne1 != 2 * nh * hd || L.wk.ne1 != nkv * hd || L.wv.ne1 != nkv * hd) return fail("the attention's rows (gated queries expected)");
                if (L.k_row < (size_t) nkv * hd * 2 || L.v_row < (size_t) nkv * hd * 2) return fail("an f16 context memory expected");
            }
            if (moe) {
                if (!L.router.data || !L.down_x.data || !(L.gate_up_x.data || (L.gate_x.data && L.up_x.data))) return fail("experts missing");
                if (L.router.ne1 != m.n_expert) return fail("the router's rows");
                if (L.down_s.data && (!L.gate_s.data || !L.up_s.data)) return fail("a shared expert without its gate or up");
            } else if (!L.gate.data || !L.up.data || !L.down.data || L.gate.type != L.up.type) return fail("a dense FFN of this shape");
        }
        if (any_dn) {
            if (S != kGdnS) return fail("DeltaNet heads " + std::to_string(S) + " wide (the kernel takes 128)");
            if (Hk < 1 || Hv % Hk) return fail("DeltaNet head counts");
            if (m.ssm_conv < 2 || m.ssm_conv > 8) return fail("convolution taps");
        }
        if (any_at) {
            if (hd != 128 && hd != 256) return fail("attention heads " + std::to_string(hd) + " wide (128 or 256 taken)");
            if (nkv < 1 || nh % nkv || nh / nkv > kAttGMax) return fail("attention head counts");
            if (m.n_rot < 2 || m.n_rot > hd || m.n_rot % 2) return fail("the rotated size");
        }
        if (moe) {
            if (m.n_expert < 1 || m.n_expert > kExpertsMax || NU < 1 || NU > kTopkMax) return fail("expert counts the router doesn't take");
            if (m.n_ff_exp % 32 || m.n_ff_shexp % 32) return fail("expert widths not multiples of 32");
        } else if (m.n_ff <= 0 || m.n_ff % 32) return fail("the FFN width isn't a multiple of 32");
        return true;
    }

    size_t layout(char * base) {
        size_t off = 0;
        auto take = [&](size_t bytes) -> void * { off = (off + 255) & ~(size_t) 255; void * p = base ? base + off : nullptr; off += bytes < 16 ? 16 : bytes; return p; };
#define TAKE(ptr, T, n) ptr = (T *) take((size_t) (n) * sizeof(T))
        const size_t Wn = WMAX;
        TAKE(d_step, Step, 1);
        TAKE(X, float, Wn * E); TAKE(xn, float, Wn * E); TAKE(xq, A8g, Wn * E / 32);
        proj.assign((size_t) n_gdn, nullptr); dcv.assign((size_t) n_gdn, nullptr); bab.assign((size_t) n_gdn, nullptr);
        for (int g = 0; g < n_gdn; ++g) { TAKE(proj[g], float, Wn * (CD + S * Hv)); TAKE(dcv[g], float, Wn * CD); TAKE(bab[g], float, Wn * 2 * Hv); }
        TAKE(dno, float, Wn * (S * Hv > 0 ? S * Hv : 1)); TAKE(dncnt, int, Hv > 0 ? Hv : 1);
        TAKE(oq, A8g, Wn * (oq_cols() > 0 ? oq_cols() : 1));
        TAKE(qg, float, Wn * 2 * nh * hd + 1); TAKE(kk, float, Wn * nkv * hd + 1); TAKE(vv, float, Wn * nkv * hd + 1); TAKE(qbuf, float, Wn * nh * hd + 1);
        TAKE(part_o, float, Wn * nh * kAttSplit * hd + 1); TAKE(part_m, float, Wn * nh * kAttSplit + 1); TAKE(part_l, float, Wn * nh * kAttSplit + 1);
        TAKE(rlog, float, Wn * (m.n_expert + 1)); TAKE(sgraw, float, Wn); TAKE(sel, int, Wn * (NU > 0 ? NU : 1)); TAKE(wsel, float, Wn * (NU > 0 ? NU : 1));
        TAKE(actq, A8g, Wn * (NU + 1) * F_act / 32 + 1);      // [c][topk + 1][F / 32]: the library's layout (shared slot last)
        const int F2 = m.n_ff_shexp > 0 ? m.n_ff_shexp : 32;
        TAKE(shg, float, Wn * F2); TAKE(shu, float, Wn * F2); TAKE(shq, A8g, Wn * F2 / 32); TAKE(ysh, float, Wn * E); TAKE(yff, float, Wn * E);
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
            for (const Mat * w : {&L.qkvz, &L.qkv, &L.z, &L.ba, &L.beta, &L.alpha, &L.ba_grouped, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo,
                                  &L.gate, &L.up, &L.down, &L.router, &L.gate_up_x, &L.gate_x, &L.up_x, &L.down_x, &L.gate_s, &L.up_s, &L.down_s, &L.gate_inp_s})
                mat(*w);
            vec(L.conv_w, (size_t) CD * m.ssm_conv); vec(L.dt, (size_t) Hv); vec(L.a, (size_t) Hv); vec(L.ssm_norm, (size_t) S);
            vec(L.conv_state, (size_t) CD * (m.ssm_conv - 1)); vec(L.ssm_state, (size_t) Hv * S * S);
            vec(L.q_norm, (size_t) hd); vec(L.k_norm, (size_t) hd);
            add_range(L.k_cache, L.k_row * (size_t) m.ctx); add_range(L.v_cache, L.v_row * (size_t) m.ctx);
        }
        vec(m.out_norm, (size_t) E); mat(m.head); mat(m.tok_embd);
    }

    bool sizes(const Model & mm) {
        m = mm;
        E = m.n_embd; S = m.ssm_state; Hk = m.ssm_k_heads; Hv = m.ssm_v_heads; CD = 2 * S * Hk + S * Hv;
        nh = m.n_head; nkv = m.n_head_kv; hd = m.head_dim;
        moe = m.n_expert > 0;
        NU = moe ? m.n_expert_used : 0;
        F_act = moe ? m.n_ff_exp : m.n_ff;
        vstride = m.n_vocab;
        gdn_index.assign((size_t) m.n_layer, -1);
        n_gdn = 0;
        for (int i = 0; i < m.n_layer && i < (int) m.layers.size(); ++i) if (m.layers[i].kind == DELTANET) gdn_index[i] = n_gdn++;
        return true;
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
        for (auto & row : graphs) for (auto & g : row) if (g) cudaGraphExecDestroy(g);
        if (own_stream && stream) cudaStreamDestroy(stream);
#endif
        if (own_arena) r_free(arena);
        r_free_host(h_step); r_free_host(h_embd); r_free_host(h_tok); r_free_host(h_logits); r_free_host(h_hid);
    }

    // ---- standalone ----
    void set_step(int n, int pos0, bool undo, int n_keep) {
        h_step->n = n; h_step->pos0 = pos0; h_step->undo = undo ? 1 : 0; h_step->n_keep = n_keep;
        for (int c = 0; c < WMAX; ++c) { h_step->pos[c] = pos0 + c; h_step->one[c] = 1.0f; }
    }
    int step(int n, int pos0, const int32_t * tokens, const float * e, bool undo, float * out_logits, float * out_hidden) override {
        if (family) { err = "step() is the standalone call"; return 1; }
        if (n < 1 || n > WMAX) { err = "window of " + std::to_string(n) + " tokens"; return 1; }
        if (pos0 < 0 || pos0 + n > m.ctx) { err = "position " + std::to_string(pos0 + n - 1) + " is past the context"; return 1; }
        if (pending_undo) { err = "a check wasn't accepted before the next step"; return 1; }
        set_step(n, pos0, undo, undo ? 0 : n);
        if (m.tok_embd.data) { if (!tokens) { err = "token ids needed"; return 1; } std::memcpy(h_tok, tokens, (size_t) n * 4); }
        else { if (!e) { err = "embedding rows needed"; return 1; } std::memcpy(h_embd, e, (size_t) n * E * 4); }
        const int W = n;
        const char * kind = undo ? "check" : "decode";
#if !defined(TLM_HOST_EMU)
        if (o.graphs) {
            cudaGraphExec_t & gx = graphs[undo ? 1 : 0][W];
            if (!gx) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) { err = "graph capture failed to start"; return 1; }
                begin_hash();
                const bool ok = record_step(W, nullptr, undo);
                end_hash(kind, W);
                if (cudaStreamEndCapture(stream, &g) != cudaSuccess || !ok) { if (g) cudaGraphDestroy(g); (void) cudaGetLastError(); if (err.empty()) err = "graph capture failed"; return 1; }
                if (cudaGraphInstantiateWithFlags(&gx, g, 0) != cudaSuccess) { cudaGraphDestroy(g); (void) cudaGetLastError(); err = "graph instantiate failed"; return 1; }
                cudaGraphDestroy(g);
            }
            if (cudaGraphLaunch(gx, stream) != cudaSuccess) { (void) cudaGetLastError(); err = "graph launch failed"; return 1; }
        } else
#endif
        {
            const bool rec = !have_line(kind, W);
            if (rec) begin_hash();
            const bool ok = record_step(W, nullptr, undo);
            if (rec) end_hash(kind, W);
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
        set_step(pending_n, h_step->pos0, false, n_keep);
        const bool rec = !have_line("accept", pending_n);
        if (rec) begin_hash();
        copy(d_step, h_step, sizeof(Step), H2D);
        commits();
        if (rec) end_hash("accept", pending_n);
        std::string e2;
        if (!err.empty() || !r_sync(stream, e2)) { if (err.empty()) err = e2; return 1; }
        return 0;
    }

    // ---- family ----
    int record(int width, const TraceDst * tr) override {
        if (!family) { err = "record() is the family call"; return 1; }
        const bool rec = !tr;
        if (rec) begin_hash();
        const bool ok = record_step(width, tr, width > 1);   // (windows undo-style + commit by n_keep; one token writes the state)
        if (rec) end_hash("decode", width);
        return ok ? 0 : 1;
    }
    int record_commit() override {
        if (!family) { err = "record_commit() is the family call"; return 1; }
        go("k_q35_args", k_q35_args, dim3(1), dim3(1), 0, d_step, o.dev_n_tok, o.dev_pos0, o.dev_undo, o.dev_n_keep);
        commits();
        return err.empty() ? 0 : 1;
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

} // namespace q35
} // namespace tlm
