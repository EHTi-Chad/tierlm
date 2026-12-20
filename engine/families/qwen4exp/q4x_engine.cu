// qwen4exp family: the decode step's host side (see q4x.h). One source for CUDA (nvcc / clang), HIP (hipcc) and the
// host emulator of the tests (TLM_HOST_EMU: compiled as C++, kernels run on tests/simt_emu.h).
//
// Structure as the ggml fork's token engine (record() enqueues a whole step; ~15 kernels a DeltaNet layer, ~20 an
// attention layer), with window widths 1-16: every buffer has 16 columns, every kernel reads n from the Step in device
// memory, and the grids are sized by the recorded width.
#include "q4x.h"
#include "q4x_kernels.cuh"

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

namespace tlm {
namespace q4x {

// ---- the few runtime calls, three ways ----
#if defined(TLM_HOST_EMU)
typedef void * rstream_t;
enum CopyKind { H2D, D2H, D2D };
static bool r_alloc(void ** p, size_t n) { *p = std::calloc(1, n < 16 ? 16 : n); return *p != nullptr; }
static void r_free(void * p) { std::free(p); }
static bool r_alloc_host(void ** p, size_t n) { return r_alloc(p, n); }
static void r_free_host(void * p) { std::free(p); }
static void r_copy(void * d, const void * s, size_t n, CopyKind, rstream_t) { std::memcpy(d, s, n); }
static void r_zero(void * d, size_t n, rstream_t) { std::memset(d, 0, n); }
static bool r_sync(rstream_t, std::string &) { return true; }
#else
typedef cudaStream_t rstream_t;
enum CopyKind { H2D, D2H, D2D };
static bool r_alloc(void ** p, size_t n) { if (cudaMalloc(p, n < 16 ? 16 : n) != cudaSuccess) { (void) cudaGetLastError(); return false; } return cudaMemset(*p, 0, n < 16 ? 16 : n) == cudaSuccess; }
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

// The weight types the kernels are built for (each kernel template is made once a type and a card: keep the list to
// what the supported files use; another type refuses at create and the old path runs the model)
#define Q4_TYPES(X) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_0) X(T_Q2_K) X(T_Q3_K) X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) \
    X(T_IQ4_NL) X(T_IQ4_XS) X(T_MXFP4) X(T_NVFP4)
static bool qtype_ok(int t) {
#define X(T) if (t == T) return true;
    Q4_TYPES(X)
#undef X
    return false;
}
static bool ftype_ok(int t) { return t == T_F32 || t == T_F16 || t == T_BF16; }
static int blk_of(int t) { return type_info(t).blk; }

static size_t mat_bytes(const Mat & m) { return m.ne2 > 1 ? m.nb2 * (size_t) m.ne2 : m.nb1 * (size_t) m.ne1; }

std::string graph_line_text(const Engine::GraphLine & g) {
    char b[160];
    std::snprintf(b, sizeof b, "graph: %s tokens %d nodes %d hash %016llx", g.kind.c_str(), g.width, g.nodes, (unsigned long long) g.hash);
    return b;
}

struct Prod { Mat w; Seg s; };

class Impl final : public Engine {
public:
    Model m;
    Options o;
    std::string err;
    bool family = false;
    rstream_t stream{}, side{};
#if !defined(TLM_HOST_EMU)
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    cudaGraphExec_t graphs[WMAX + 1] = {};
    int cc_major = 0;
#endif
    bool pdl = false;
    bool pending_undo = false;
    int pending_n = 0;

    // ---- working memory (one arena) ----
    void * arena = nullptr;
    bool own_arena = false;
    std::vector<void *> extra;          // own allocations besides the arena (F32 copies of 16-bit taps)
    float * X = nullptr, * xn = nullptr, * sd = nullptr, * inj = nullptr, * injf = nullptr, * h = nullptr;
    A8g * xq = nullptr, * hq = nullptr, * oq = nullptr, * actq = nullptr, * pleq = nullptr;
    std::vector<float *> proj, dcv, xin, bab;           // per DeltaNet layer
    float * dno = nullptr;
    int * dncnt = nullptr;
    float * qg = nullptr, * kk = nullptr, * vv = nullptr, * qbuf = nullptr, * iq = nullptr, * ik = nullptr, * iqbuf = nullptr, * score = nullptr;
    int * qsel = nullptr, * qinfo = nullptr;
    float * part_o = nullptr, * part_m = nullptr, * part_l = nullptr;
    float * rlog = nullptr, * sgraw = nullptr, * wsel = nullptr, * shg = nullptr, * shu = nullptr, * ysh = nullptr;
    int * sel = nullptr;
    float * ple_in = nullptr, * pkey = nullptr, * pval = nullptr, * pg = nullptr;
    float * embd = nullptr, * logits = nullptr, * idxk = nullptr, * tbuf = nullptr;
    int32_t * tok = nullptr;
    Step * d_step = nullptr;
    DnLayer * dn_tab = nullptr;
    // pinned host memory (standalone)
    Step * h_step = nullptr;
    float * h_embd = nullptr, * h_ple = nullptr, * h_logits = nullptr, * h_idx = nullptr;
    int32_t * h_tok = nullptr;

    // sizes
    int E = 0, HC = 0, S = 0, Hk = 0, Hv = 0, CD = 0, nh = 0, nkv = 0, hd = 0, K_ple = 0, n_gdn = 0, ss = 0, top = 0, vstride = 0;
    std::vector<int> gdn_index;         // layer -> DeltaNet index or -1
    int ple_layer = -1;

    // ---- check G: launches hashed as recorded ----
    struct Range { uintptr_t lo, hi; int id; };
    std::vector<Range> ranges;
    bool hashing = false;
    uint64_t hsh = 0;
    int nodes = 0;
    std::vector<GraphLine> glines;

    bool fail(const std::string & why) { if (err.empty()) err = why; return false; }
    const std::string & error() const override { return err; }

    void add_range(const void * p, size_t bytes) {
        if (!p || !bytes) return;
        ranges.push_back({(uintptr_t) p, (uintptr_t) p + bytes, (int) ranges.size()});
    }
    void feed(uint64_t v) { for (int i = 0; i < 8; ++i) { hsh ^= (v >> (8 * i)) & 0xff; hsh *= 0x100000001b3ull; } }
    void feed_word(uint64_t w) {
        for (const Range & r : ranges)
            if (w >= r.lo && w < r.hi) { feed((uint64_t) r.id); feed(w - r.lo); return; }
        feed(w);
    }
    void feed_arg(const void * a, size_t n) {                 // 8-byte words; device addresses as (allocation, offset)
        for (size_t i = 0; i < n; i += 8) {
            uint64_t w = 0;
            std::memcpy(&w, (const char *) a + i, n - i < 8 ? n - i : 8);
            feed_word(w);
        }
    }
    void begin_hash() { hashing = true; hsh = 0xcbf29ce484222325ull; nodes = 0; }
    void end_hash(const char * kind, int width) {
        hashing = false;
        for (const GraphLine & g : glines) if (g.kind == kind && g.width == width) return;
        glines.push_back({kind, width, nodes, hsh});
        if (o.graph_hash) std::fprintf(stderr, "%s\n", graph_line_text(glines.back()).c_str());
    }
    void hash_copy(void * d, const void * s, size_t n, bool host_src, bool host_dst) {
        if (!hashing) return;
        ++nodes;
        for (const char * c = "copy"; *c; ++c) { hsh ^= (uint8_t) *c; hsh *= 0x100000001b3ull; }
        hsh ^= 0; hsh *= 0x100000001b3ull;
        feed(n);
        if (host_src) feed(~0ull); else feed_word((uint64_t) (uintptr_t) s);
        if (host_dst) feed(~0ull); else feed_word((uint64_t) (uintptr_t) d);
    }
    void copy(void * d, const void * s, size_t n, CopyKind k) {
        hash_copy(d, s, n, k == H2D, k == D2H);
        r_copy(d, s, n, k, stream);
    }

    template <typename... KA, typename... A>
    void go(const std::string & name, void (*k)(KA...), dim3 g, dim3 b, size_t smem, A... args) {
        if (hashing) {
            ++nodes;
            for (char ch : name) { hsh ^= (uint8_t) ch; hsh *= 0x100000001b3ull; }
            hsh ^= 0; hsh *= 0x100000001b3ull;
            feed(g.x); feed(g.y); feed(g.z); feed(b.x); feed(b.y); feed(b.z); feed(smem);
            size_t total = 0;
            ((total += (sizeof(KA) + 7) / 8 * 8), ...);
            feed(total);
            ([&] { const KA t = static_cast<KA>(args); feed_arg(&t, sizeof(KA)); }(), ...);
        }
        if (!err.empty()) return;
#if defined(TLM_HOST_EMU)
        emu::launch(g, b, smem, [&]() { k(static_cast<KA>(args)...); });
#else
        if (tlm_launch(k, g, b, smem, stream, pdl, cc_major, static_cast<KA>(args)...) != cudaSuccess) fail(name + ": " + cudaGetErrorString(cudaGetLastError()));
#endif
    }

    // ---- products ----
    static Seg seg(const Mat & w, int epi, float * out, int ostride, float scale = 1.0f, int64_t row0 = 0, int rows = -1) {
        Seg s;
        std::memset(&s, 0, sizeof s);
        s.w = (const uint8_t *) w.data + row0 * (int64_t) w.nb1;
        s.rowb = (int64_t) w.nb1;
        s.rows = rows >= 0 ? rows : (int) w.ne1;
        s.epi = epi; s.out = out; s.ostride = ostride; s.scale = scale;
        return s;
    }
    Segs segs_base() const {
        Segs p;
        std::memset(&p, 0, sizeof p);
        p.X = X; p.inj = injf; p.E = E; p.HC = HC; p.st = d_step;
        return p;
    }
    struct DnCfg { const float * cw; float * cst; float * cout; float * xin; };
    // Matrices reading one input: grouped by weight type, a launch a type. Block types read y (or yf made 8-bit in each
    // block when y is null); float types read yf.
    bool products(const std::vector<Prod> & all, const A8g * y, int ystride, const float * yf, int yfstride, int k, int W, const char * what,
                  int ks = 1, const DnCfg * dn = nullptr, const float * yg = nullptr) {
        std::vector<Prod> list = all;
        while (!list.empty()) {
            const int t = list[0].w.type;
            Segs p = segs_base();
            const bool fl = ftype_ok(t);
            if (fl && !yf) return fail(std::string(what) + ": float weights need a float input here");
            p.y = fl ? nullptr : y; p.ystride = ystride;
            p.yf = fl ? yf : (y ? nullptr : yf); p.yfstride = yfstride; p.yg = yg;
            p.k = k; p.ks = fl ? 1 : ks;
            if (dn) { p.cw = dn->cw; p.cst = dn->cst; p.cout = dn->cout; p.xin = dn->xin; p.cd = CD; p.kc = m.ssm_conv; p.cstride = CD; }
            std::vector<Prod> rest;
            for (auto & e : list) {
                if (e.w.type == t && p.n < 4) p.s[p.n++] = e.s;
                else rest.push_back(e);
            }
            int blocks = 0;
            for (int i = 0; i < p.n; ++i) { p.start[i] = blocks; blocks += p.s[i].rows * p.ks; }
            p.start[p.n] = blocks;
            if (blocks > 0) {
                const size_t smem = (!fl && p.yf) ? (size_t) W * (k / 32) * sizeof(A8g) : 0;
                if (smem > 48 * 1024) return fail(std::string(what) + ": input too long for the in-block quantizer");
                if (fl) {
                    switch (t) {
                        case T_F32: go("k_fprod<0>", k_fprod<T_F32>, dim3(blocks), dim3(FG_NW * 32), 0, p); break;
                        case T_F16: go("k_fprod<1>", k_fprod<T_F16>, dim3(blocks), dim3(FG_NW * 32), 0, p); break;
                        default:    go("k_fprod<30>", k_fprod<T_BF16>, dim3(blocks), dim3(FG_NW * 32), 0, p); break;
                    }
                } else {
                    const bool wide = blocks < 1024 && k >= 4096;   // few long rows (mixers): 8 warps a row
                    switch (t) {
#define X(T) case T: { if (wide) go("k_wprod<" #T ",8>", k_wprod<T, 8>, dim3(blocks), dim3(256), smem, p); \
                     else go("k_wprod<" #T ",4>", k_wprod<T, 4>, dim3(blocks), dim3(128), smem, p); } break;
                        Q4_TYPES(X)
#undef X
                        default: return fail(std::string(what) + ": weight type " + type_info(t).name + " isn't read by the engine");
                    }
                }
            }
            list.swap(rest);
        }
        return err.empty();
    }

    // a stream mixer: norm, down/inject (split-K parts), up and the gated mean; h and hq out (and injf)
    bool mixer(const Mixer & mx, bool inject, int W, const char * what) {
        const int rank = m.hc_rank;
        const float s = m.hc_prescaled ? 1.0f : 1.0f / HC;
        go("k_hcnorm", k_hcnorm, dim3(HC * (E / 256), W), dim3(256), 0, X, mx.norm, xn, xq, E, HC, m.rms_eps, (const Step *) d_step);
        auto splits = [&](const Mat & w) { return !w.data || (qtype_ok(w.type) && (HC * E / blk_of(w.type)) % HC == 0); };
        const int ks = (mx.di.data ? splits(mx.di) : splits(mx.down) && (!inject || splits(mx.inj))) ? HC : 1;
        std::vector<Prod> l;
        if (mx.di.data) {
            l.push_back({mx.di, seg(mx.di, EPI_PART, sd, ks * rank, s, 0, rank)});
            if (inject) l.push_back({mx.di, seg(mx.di, EPI_PART, inj, ks * HC, s, rank, HC)});
        } else {
            l.push_back({mx.down, seg(mx.down, EPI_PART, sd, ks * rank, s)});
            if (inject) l.push_back({mx.inj, seg(mx.inj, EPI_PART, inj, ks * HC, s)});
        }
        if (!products(l, xq, HC * E / 32, xn, HC * E, HC * E, W, what, ks)) return false;
        MixP mp;
        std::memset(&mp, 0, sizeof mp);
        mp.up = (const uint8_t *) mx.up.data; mp.rowb = (int64_t) mx.up.nb1; mp.sd = sd; mp.rank = rank; mp.parts = ks; mp.xn = xn;
        mp.h = h; mp.hq = hq; mp.E = E; mp.HC = HC; mp.scale = s; mp.injr = inj; mp.injf = inject ? injf : nullptr; mp.st = d_step;
        const size_t smem = (size_t) (rank / 32) * sizeof(A8g);
        switch (mx.up.type) {
#define X(T) case T: go("k_hcmix<" #T ">", k_hcmix<T>, dim3(E / 32, W), dim3(1024), smem, mp); break;
            Q4_TYPES(X)
#undef X
            default: return fail(std::string(what) + ": the mixer's up weights are " + type_info(mx.up.type).name);
        }
        return err.empty();
    }

    // copy a trace point (device) out of an internal buffer: [W][n] floats, column stride cs
    void trace_copy(const TraceDst * t, int idx, const float * src, int n, int cs, int W) {
        if (!t) return;
        float * dst = (float *) ((char *) t->base + t->offsets[idx]);
        for (int c = 0; c < W; ++c) copy(dst + (size_t) c * n, src + (size_t) c * cs, (size_t) n * 4, D2D);
    }
    float * trace_ptr(const TraceDst * t, int idx) const { return t ? (float *) ((char *) t->base + t->offsets[idx]) : nullptr; }

    // ---- one window of W columns, every kernel queued on the stream ----
    bool record_step(int W, const TraceDst * tr) {
        const int F = m.n_ff_exp, NU = m.n_expert_used, F2 = m.n_ff_shexp;
        if (!family) {
            copy(d_step, h_step, sizeof(Step), H2D);
            if (m.tok_embd.data) copy(tok, h_tok, (size_t) W * 4, H2D);
            else copy(embd, h_embd, (size_t) W * E * 4, H2D);
            if (K_ple > 0) copy(ple_in, h_ple, (size_t) W * K_ple * 4, H2D);
        } else {
            go("k_args", k_args, dim3(1), dim3(1), 0, d_step, o.dev_n_tok, o.dev_pos0, o.dev_undo, o.dev_n_keep, (const int32_t *) nullptr);
            if (K_ple > 0) copy(ple_in, o.dev_ple_rows, (size_t) W * K_ple * 4, D2D);
        }
        {
            EmbedP ep;
            std::memset(&ep, 0, sizeof ep);
            ep.X = X; ep.E = E; ep.HC = HC; ep.st = d_step; ep.scale = m.embd_scale;
            if (m.tok_embd.data) {
                ep.tok = family ? o.dev_tokens : tok; ep.table = (const uint8_t *) m.tok_embd.data; ep.type = m.tok_embd.type;
                ep.row_bytes = (int64_t) m.tok_embd.nb1; ep.blk = type_info(m.tok_embd.type).blk; ep.bbytes = type_info(m.tok_embd.type).bytes;
            } else ep.rows = embd;
            go("k_embed", k_embed, dim3((E + 255) / 256, W), dim3(256), 0, ep);
        }
        int tp = 0;                                         // trace point index
        for (int li = 0; li < m.n_layer; ++li) {
            const Layer & L = m.layers[li];
            if (L.ple_key.data) {                           // the n-gram embedding
                go("k_quant", k_quant, dim3(8), dim3(128), 0, (const float *) ple_in, K_ple, K_ple, pleq, K_ple / 32, (const Step *) d_step);
                if (!products({{L.ple_key, seg(L.ple_key, EPI_STORE, pkey, HC * E)}, {L.ple_value, seg(L.ple_value, EPI_STORE, pval, E)}},
                              pleq, K_ple / 32, ple_in, K_ple, K_ple, W, "PLE")) return false;
                PleP pp;
                std::memset(&pp, 0, sizeof pp);
                pp.X = X; pp.key = pkey; pp.val = pval; pp.nk = L.ple_norm_key; pp.nq = L.ple_norm_query; pp.nc = L.ple_norm_conv;
                pp.conv = L.ple_conv; pp.state = L.ple_state; pp.g = pg; pp.E = E; pp.HC = HC; pp.K = m.ple_kernel; pp.DIL = m.ple_dil;
                pp.eps = m.rms_eps; pp.st = d_step;
                go("k_ple", k_ple, dim3(HC), dim3(1024), 0, pp);
            }
            if (!mixer(L.mix_attn, true, W, "attention mixer")) return false;
            if (L.kind == DELTANET) {
                const int g = gdn_index[li];
                const int ps = CD + S * Hv;
                std::vector<Prod> l;
                if (L.qkvz.data) l.push_back({L.qkvz, seg(L.qkvz, EPI_DNCONV, proj[g], ps)});
                else { l.push_back({L.qkv, seg(L.qkv, EPI_DNCONV, proj[g], ps)}); l.push_back({L.z, seg(L.z, EPI_STORE, proj[g] + CD, ps)}); }
                if (L.ba.data) l.push_back({L.ba, seg(L.ba, EPI_STORE, bab[g], 2 * Hv)});
                else { l.push_back({L.beta, seg(L.beta, EPI_STORE, bab[g], 2 * Hv)}); l.push_back({L.alpha, seg(L.alpha, EPI_STORE, bab[g] + Hv, 2 * Hv)}); }
                const DnCfg dc{L.conv_w, L.conv_state, dcv[g], xin[g]};
                if (!products(l, hq, E / 32, h, E, E, W, "DeltaNet in", 1, &dc)) return false;
                DnP dp;
                std::memset(&dp, 0, sizeof dp);
                dp.state = L.ssm_state; dp.cv = dcv[g]; dp.cvs = CD; dp.ba = bab[g]; dp.bas = 2 * Hv; dp.dt = L.dt; dp.A = L.a;
                dp.o = dno; dp.os = S * Hv; dp.z = proj[g] + CD; dp.zs = ps; dp.norm_w = L.ssm_norm; dp.oq = oq; dp.oqs = oq_cols();
                dp.cnt = dncnt; dp.sig_gate = m.dn_sigmoid_gate ? 1 : 0; dp.Hk = Hk; dp.Hv = Hv; dp.eps = m.rms_eps; dp.st = d_step;
                go("k_dnrec", k_dnrec, dim3(Hv, 4), dim3(128), 0, dp);
                if (tr && !products({{L.ssm_out, seg(L.ssm_out, EPI_STORE, trace_ptr(tr, tp), E)}}, oq, oq_cols(), nullptr, 0, S * Hv, W, "trace")) return false;
                ++tp;
                if (!products({{L.ssm_out, seg(L.ssm_out, EPI_INJECT, nullptr, 0)}}, oq, oq_cols(), nullptr, 0, S * Hv, W, "DeltaNet out")) return false;
            } else {
                std::vector<Prod> l = {{L.wq, seg(L.wq, EPI_STORE, qg, 2 * nh * hd)}, {L.wk, seg(L.wk, EPI_STORE, kk, nkv * hd)},
                                       {L.wv, seg(L.wv, EPI_STORE, vv, nkv * hd)}};
                const int D = m.qsa_dim, QH = m.qsa_heads;
                if (L.qsa_ratio) { l.push_back({L.idx_q, seg(L.idx_q, EPI_STORE, iq, QH * D)}); l.push_back({L.idx_k, seg(L.idx_k, EPI_STORE, ik, D)}); }
                if (!products(l, hq, E / 32, h, E, E, W, "attention in")) return false;
                AttnP ap;
                std::memset(&ap, 0, sizeof ap);
                ap.qg = qg; ap.qgs = 2 * nh * hd; ap.kk = kk; ap.kks = nkv * hd; ap.vv = vv; ap.vvs = nkv * hd;
                ap.q_norm = L.q_norm; ap.k_norm = L.k_norm; ap.k_cache = (uint16_t *) L.k_cache; ap.v_cache = (uint16_t *) L.v_cache;
                ap.k_row = (int64_t) (L.k_row / 2); ap.v_row = (int64_t) (L.v_row / 2); ap.qbuf = qbuf;
                ap.n_head = nh; ap.n_head_kv = nkv; ap.hd = hd; ap.n_rot = m.n_rot;
                ap.base = m.rope_base; ap.fscale = m.rope_scale; ap.mscale = m.rope_attn_factor; ap.eps = m.rms_eps;
                ap.iq = iq; ap.iqs = QH * D; ap.ik = ik; ap.iks = D; ap.iq_norm = L.idx_q_norm; ap.ik_norm = L.idx_k_norm;
                ap.kc = (uint16_t *) L.kc; ap.iqbuf = iqbuf; ap.ik_out = idxk + (size_t) (L.qsa_slot > 0 ? L.qsa_slot : 0) * D;
                ap.ik_outs = m.n_qsa * D; ap.qsa_heads = QH; ap.qsa_dim = D; ap.ratio = L.qsa_ratio; ap.st = d_step;
                go("k_attprep", k_attprep, dim3(nh + nkv + (L.qsa_ratio ? 1 : 0), W), dim3(hd), 0, ap);
                AttP at;
                std::memset(&at, 0, sizeof at);
                at.q = qbuf; at.k_cache = ap.k_cache; at.v_cache = ap.v_cache; at.k_row = ap.k_row; at.v_row = ap.v_row;
                at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_head_kv = nkv; at.hd = hd;
                at.scale = m.kq_scale > 0 ? m.kq_scale : 1.0f / std::sqrt((float) hd);
                at.R = L.qsa_ratio ? L.qsa_ratio : 1; at.st = d_step;
                if (L.qsa_ratio) {
                    QsaP qp;
                    std::memset(&qp, 0, sizeof qp);
                    qp.kc = (const uint16_t *) L.kc; qp.iq = iqbuf; qp.score = score; qp.ss = ss; qp.sel = qsel; qp.info = qinfo;
                    qp.heads = QH; qp.D = D; qp.R = L.qsa_ratio; qp.top = m.qsa_budget / L.qsa_ratio; qp.st = d_step;
                    go("k_qsa_score", k_qsa_score, dim3(256, W), dim3(256), (size_t) QH * D * 4, qp);
                    go("k_qsa_select", k_qsa_select, dim3(W), dim3(1024), 0, qp);
                    at.sel = qsel; at.top = qp.top; at.info = qinfo;
                }
                if (hd == 256) go("k_attn<256>", k_attn<256>, dim3(nkv, ATT_SPLIT, W), dim3(256), 0, at);
                else           go("k_attn<128>", k_attn<128>, dim3(nkv, ATT_SPLIT, W), dim3(256), 0, at);
                CombP cp;
                std::memset(&cp, 0, sizeof cp);
                cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.qg = qg; cp.qgs = 2 * nh * hd; cp.oq = oq; cp.oqs = oq_cols();
                cp.hd = hd; cp.n_head = nh; cp.st = d_step;
                go("k_attcomb", k_attcomb, dim3(nh, W), dim3(hd), 0, cp);
                if (tr && !products({{L.wo, seg(L.wo, EPI_STORE, trace_ptr(tr, tp), E)}}, oq, oq_cols(), nullptr, 0, nh * hd, W, "trace")) return false;
                ++tp;
                if (!products({{L.wo, seg(L.wo, EPI_INJECT, nullptr, 0)}}, oq, oq_cols(), nullptr, 0, nh * hd, W, "attention out")) return false;
            }
            if (!mixer(L.mix_ffn, true, W, "feed-forward mixer")) return false;
            // ---- the experts (the shared expert on the side stream) ----
            const bool shx = L.down_s.data != nullptr;
#if !defined(TLM_HOST_EMU)
            const bool br = shx && !hashing_only_;
            if (br) { cudaEventRecord(ev_fork, stream); cudaStreamWaitEvent(side, ev_fork, 0); std::swap(stream, side); }
#endif
            if (shx) {
                if (!products({{L.gate_s, seg(L.gate_s, EPI_STORE, shg, F2)}, {L.up_s, seg(L.up_s, EPI_STORE, shu, F2)}}, hq, E / 32, h, E, E, W, "shared expert gate/up")) return false;
                if (!products({{L.down_s, seg(L.down_s, EPI_STORE, ysh, E)}}, nullptr, 0, shg, F2, F2, W, "shared expert down", 1, nullptr, shu)) return false;
            }
#if !defined(TLM_HOST_EMU)
            if (br) { cudaEventRecord(ev_join, stream); std::swap(stream, side); }
#endif
            std::vector<Prod> rl = {{L.router, seg(L.router, EPI_STORE, rlog, m.n_expert)}};
            if (L.gate_inp_s.data) rl.push_back({L.gate_inp_s, seg(L.gate_inp_s, EPI_STORE, sgraw, 1)});
            if (!products(rl, hq, E / 32, h, E, E, W, "router")) return false;
            TopkP tk;
            std::memset(&tk, 0, sizeof tk);
            tk.logits = rlog; tk.ls = m.n_expert; tk.ne = m.n_expert; tk.nu = NU; tk.renorm = m.expert_renorm ? 1 : 0;
            tk.wscale = m.expert_scale != 0.0f ? m.expert_scale : 1.0f; tk.sel = sel; tk.wsel = wsel; tk.st = d_step;
            if (m.n_expert <= 8 * WS) go("k_topk<8>", k_topk<8>, dim3(W), dim3(32), 0, tk);
            else                      go("k_topk<32>", k_topk<32>, dim3(W), dim3(32), 0, tk);
            ExpP ep;
            std::memset(&ep, 0, sizeof ep);
            int et;
            if (L.gate_up.data) { ep.gu = (const uint8_t *) L.gate_up.data; ep.gu_nb1 = L.gate_up.nb1; ep.gu_nb2 = L.gate_up.nb2; ep.sc_gu = L.sc_gu; et = L.gate_up.type; }
            else {
                ep.g = (const uint8_t *) L.gate.data; ep.g_nb1 = L.gate.nb1; ep.g_nb2 = L.gate.nb2; ep.sc_g = L.sc_gate;
                ep.u = (const uint8_t *) L.up.data; ep.u_nb1 = L.up.nb1; ep.u_nb2 = L.up.nb2; ep.sc_u = L.sc_up;
                et = L.gate.type;
            }
            ep.hq = hq; ep.sel = sel; ep.actq = actq; ep.F = F; ep.K = E; ep.nu = NU; ep.st = d_step;
            switch (et) {
#define X(T) case T: go("k_expgu<" #T ">", k_expgu<T>, dim3(F / GU_RB, NU, W), dim3(GU_RB * 32), 0, ep); break;
                Q4_TYPES(X)
#undef X
                default: return fail(std::string("expert weights of type ") + type_info(et).name);
            }
            DownP dp;
            std::memset(&dp, 0, sizeof dp);
            dp.d = (const uint8_t *) L.down.data; dp.nb1 = L.down.nb1; dp.nb2 = L.down.nb2; dp.sel = sel; dp.wsel = wsel; dp.sc_down = L.sc_down;
            dp.actq = actq; dp.y = trace_ptr(tr, tp++); dp.X = X; dp.inj = injf; dp.ysh = shx ? ysh : nullptr;
            dp.sg = shx && L.gate_inp_s.data ? sgraw : nullptr; dp.F = F; dp.nu = NU; dp.E = E; dp.HC = HC; dp.st = d_step;
#if !defined(TLM_HOST_EMU)
            if (br) cudaStreamWaitEvent(stream, ev_join, 0);
#endif
            switch (L.down.type) {
#define X(T) case T: go("k_expdown<" #T ">", k_expdown<T>, dim3(E / 4, W), dim3(NU * 32), 0, dp); break;
                Q4_TYPES(X)
#undef X
                default: return fail(std::string("expert weights of type ") + type_info(L.down.type).name);
            }
            if (!err.empty()) return false;
        }
        // ---- the last mixer and the head ----
        if (!mixer(m.out, false, W, "last mixer")) return false;
        trace_copy(tr, tp++, h, E, E, W);
        float * lg = family ? o.dev_logits : logits;
        const int ls = family ? o.vocab_stride : vstride;
        if (!products({{m.head, seg(m.head, EPI_STORE, lg, ls, 1.0f, 0, m.n_vocab)}}, hq, E / 32, h, E, E, W, "output head")) return false;
        if (!family) {
            copy(h_logits, logits, (size_t) W * vstride * 4, D2H);
            if (m.n_qsa > 0) copy(h_idx, idxk, (size_t) W * m.n_qsa * m.qsa_dim * 4, D2H);
        }
        return err.empty();
    }
    bool hashing_only_ = false;
    int oq_cols() const { return (S * Hv > nh * hd ? S * Hv : nh * hd) / 32; }

    bool record_commit_k() {
        if (n_gdn == 0 && ple_layer < 0) return true;
        CommitP cp;
        std::memset(&cp, 0, sizeof cp);
        cp.L = dn_tab; cp.cvs = CD; cp.bas = 2 * Hv; cp.Hk = Hk; cp.Hv = Hv; cp.cd = CD; cp.kc = m.ssm_conv; cp.eps = m.rms_eps; cp.st = d_step;
        if (ple_layer >= 0) { cp.ple_state = m.layers[ple_layer].ple_state; cp.ple_g = pg; cp.ple_C = HC * E; cp.ple_SL = (m.ple_kernel - 1) * m.ple_dil; }
        if (family) go("k_args", k_args, dim3(1), dim3(1), 0, d_step, o.dev_n_tok, o.dev_pos0, o.dev_undo, o.dev_n_keep, (const int32_t *) nullptr);
        if (n_gdn > 0) go("k_dncommit", k_dncommit, dim3(Hv, 4, n_gdn), dim3(128), 0, cp);
        const int C = std::max(CD, ple_layer >= 0 ? HC * E : 0);
        go("k_convcommit", k_convcommit, dim3((C + 255) / 256, n_gdn + (ple_layer >= 0 ? 1 : 0)), dim3(256), 0, cp);
        return err.empty();
    }

    // ---- create ----
    bool build(const Model & mm, const Options & oo) {
        m = mm; o = oo;
        family = o.scratch != nullptr;            // (family mode: the core's scratch; its stream may be a null handle)
        E = m.n_embd; HC = m.hc; S = m.ssm_state; Hk = m.ssm_k_heads; Hv = m.ssm_v_heads; CD = 2 * S * Hk + S * Hv;
        nh = m.n_head; nkv = m.n_head_kv; hd = m.head_dim; K_ple = m.ple_heads * m.ple_dim;
        if (!check_shapes()) return false;
        // 16-bit n-gram taps: F32 copies (made below, once the stream exists)
        gdn_index.assign((size_t) m.n_layer, -1);
        for (int i = 0; i < m.n_layer; ++i) {
            if (m.layers[i].kind == DELTANET) gdn_index[i] = n_gdn++;
            if (m.layers[i].ple_key.data) { if (ple_layer >= 0) return fail("more than one n-gram embedding layer"); ple_layer = i; }
        }
        top = m.qsa_budget > 0 ? m.qsa_budget : 1;
        ss = m.ctx + 16;
        vstride = m.n_vocab;
#if !defined(TLM_HOST_EMU)
        if (family) stream = (rstream_t) o.stream;
        else if (cudaSetDevice(o.device) != cudaSuccess || cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return fail("couldn't make a GPU stream");
        if (cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking) != cudaSuccess || cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming) != cudaSuccess) return fail("couldn't make a GPU stream");
#if !defined(TLM_HIP)
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, o.device);
        pdl = o.pdl && cc_major >= 9;
#endif
        if (!tlm_check_wave(o.device)) return fail("the card's wave size isn't the build's (32)");
#endif
        // the arena: sizes first, then pointers
        const size_t need = layout(nullptr);
        if (family) { arena = o.scratch; if (!arena) return fail("no scratch memory"); r_zero(arena, need, stream); }
        else { if (!r_alloc(&arena, need)) return fail("not enough VRAM for the engine's working memory"); own_arena = true; }
        layout((char *) arena);
        if (!family) {
            if (!r_alloc_host((void **) &h_step, sizeof(Step)) || !r_alloc_host((void **) &h_embd, (size_t) WMAX * E * 4) ||
                !r_alloc_host((void **) &h_tok, WMAX * 4) || !r_alloc_host((void **) &h_ple, (size_t) WMAX * (K_ple > 0 ? K_ple : 1) * 4) ||
                !r_alloc_host((void **) &h_logits, (size_t) WMAX * vstride * 4) ||
                !r_alloc_host((void **) &h_idx, (size_t) WMAX * (m.n_qsa > 0 ? m.n_qsa * m.qsa_dim : 1) * 4)) return fail("couldn't pin host memory for the engine");
        }
        for (Layer & L : m.layers) {
            if (!L.ple_key.data || L.ple_conv) continue;
            const int64_t n = (int64_t) m.ple_kernel * HC * E;
            void * f = nullptr;
            if (!r_alloc(&f, (size_t) n * 4)) return fail("not enough VRAM for the n-gram convolution");
            extra.push_back(f);
            if (L.ple_conv_type == T_F16) go("k_to_f32<1>", k_to_f32<T_F16>, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (const uint8_t *) L.ple_conv_raw, (float *) f, n);
            else if (L.ple_conv_type == T_BF16) go("k_to_f32<30>", k_to_f32<T_BF16>, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (const uint8_t *) L.ple_conv_raw, (float *) f, n);
            else return fail("an n-gram convolution of an unexpected type");
            L.ple_conv = (const float *) f;
        }
        // DeltaNet table for the commit
        std::vector<DnLayer> tab;
        for (int i = 0; i < m.n_layer; ++i) {
            const int g = gdn_index[i];
            if (g < 0) continue;
            const Layer & L = m.layers[i];
            tab.push_back({L.ssm_state, L.conv_state, dcv[g], bab[g], xin[g], L.dt, L.a});
        }
        if (!tab.empty()) r_copy(dn_tab, tab.data(), tab.size() * sizeof(DnLayer), H2D, stream);
        register_ranges(need);
        std::string e2;
        if (!r_sync(stream, e2)) return fail(e2);
        return err.empty();
    }

    // Every buffer a step uses, laid out in the arena (base null: only the size). 256-byte aligned pieces.
    size_t layout(char * base) {
        size_t off = 0;
        auto take = [&](size_t bytes) -> void * { off = (off + 255) & ~(size_t) 255; void * p = base ? base + off : nullptr; off += bytes < 16 ? 16 : bytes; return p; };
#define TAKE(ptr, T, n) ptr = (T *) take((size_t) (n) * sizeof(T))
        const size_t Wn = WMAX;
        TAKE(d_step, Step, 1);
        TAKE(X, float, Wn * HC * E); TAKE(xn, float, Wn * HC * E); TAKE(xq, A8g, Wn * HC * E / 32);
        TAKE(sd, float, Wn * HC * m.hc_rank); TAKE(inj, float, Wn * HC * HC); TAKE(injf, float, Wn * HC);
        TAKE(h, float, Wn * E); TAKE(hq, A8g, Wn * E / 32);
        proj.assign((size_t) n_gdn, nullptr); dcv.assign((size_t) n_gdn, nullptr); xin.assign((size_t) n_gdn, nullptr); bab.assign((size_t) n_gdn, nullptr);
        for (int g = 0; g < n_gdn; ++g) {
            TAKE(proj[g], float, Wn * (CD + S * Hv)); TAKE(dcv[g], float, Wn * CD); TAKE(xin[g], float, Wn * CD); TAKE(bab[g], float, Wn * 2 * Hv);
        }
        TAKE(dno, float, Wn * S * Hv); TAKE(dncnt, int, Hv > 0 ? Hv : 1);
        TAKE(oq, A8g, Wn * oq_cols());
        TAKE(qg, float, Wn * 2 * nh * hd); TAKE(kk, float, Wn * nkv * hd); TAKE(vv, float, Wn * nkv * hd); TAKE(qbuf, float, Wn * nh * hd);
        const int QD = m.qsa_heads * m.qsa_dim > 0 ? m.qsa_heads * m.qsa_dim : 1;
        TAKE(iq, float, Wn * QD); TAKE(ik, float, Wn * (m.qsa_dim > 0 ? m.qsa_dim : 1)); TAKE(iqbuf, float, Wn * QD);
        TAKE(score, float, Wn * ss); TAKE(qsel, int, Wn * top); TAKE(qinfo, int, Wn * 2);
        TAKE(part_o, float, Wn * nh * ATT_SPLIT * hd); TAKE(part_m, float, Wn * nh * ATT_SPLIT); TAKE(part_l, float, Wn * nh * ATT_SPLIT);
        TAKE(rlog, float, Wn * m.n_expert); TAKE(sgraw, float, Wn); TAKE(sel, int, Wn * m.n_expert_used); TAKE(wsel, float, Wn * m.n_expert_used);
        TAKE(actq, A8g, Wn * m.n_expert_used * m.n_ff_exp / 32);
        TAKE(shg, float, Wn * m.n_ff_shexp); TAKE(shu, float, Wn * m.n_ff_shexp); TAKE(ysh, float, Wn * E);
        const int K = K_ple > 0 ? K_ple : 32;
        TAKE(ple_in, float, Wn * K); TAKE(pleq, A8g, Wn * K / 32); TAKE(pkey, float, Wn * HC * E); TAKE(pval, float, Wn * E); TAKE(pg, float, Wn * HC * E);
        TAKE(embd, float, Wn * E); TAKE(tok, int32_t, Wn);
        if (!family) TAKE(logits, float, Wn * vstride);
        TAKE(idxk, float, Wn * (m.n_qsa > 0 ? m.n_qsa * m.qsa_dim : 1));
        TAKE(dn_tab, DnLayer, n_gdn > 0 ? n_gdn : 1);
#undef TAKE
        return off;
    }

    // check G's allocation numbers: the arena first, then every model buffer in the order the model lists them
    void register_ranges(size_t arena_bytes) {
        ranges.clear();
        add_range(arena, arena_bytes);
        for (void * p : extra) add_range(p, (size_t) m.ple_kernel * HC * E * 4);
        auto mat = [&](const Mat & w) { add_range(w.data, mat_bytes(w)); };
        auto vec = [&](const void * p, size_t n) { add_range(p, n * 4); };
        auto mix = [&](const Mixer & x) { vec(x.norm, (size_t) HC * E); mat(x.di); mat(x.down); mat(x.inj); mat(x.up); };
        for (const Layer & L : m.layers) {
            mix(L.mix_attn); mix(L.mix_ffn);
            for (const Mat * w : {&L.qkvz, &L.qkv, &L.z, &L.ba, &L.beta, &L.alpha, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.idx_q, &L.idx_k,
                                  &L.router, &L.gate_up, &L.gate, &L.up, &L.down, &L.gate_s, &L.up_s, &L.down_s, &L.gate_inp_s, &L.ple_key, &L.ple_value}) mat(*w);
            vec(L.conv_w, (size_t) CD * m.ssm_conv); vec(L.dt, Hv); vec(L.a, Hv); vec(L.ssm_norm, S);
            vec(L.conv_state, (size_t) CD * (m.ssm_conv - 1)); vec(L.ssm_state, (size_t) Hv * S * S);
            vec(L.q_norm, hd); vec(L.k_norm, hd);
            add_range(L.k_cache, L.k_row * (size_t) m.ctx); add_range(L.v_cache, L.v_row * (size_t) m.ctx);
            vec(L.idx_q_norm, m.qsa_dim); vec(L.idx_k_norm, m.qsa_dim); add_range(L.kc, (size_t) m.ctx * m.qsa_dim * 2);
            vec(L.sc_gu, m.n_expert); vec(L.sc_gate, m.n_expert); vec(L.sc_up, m.n_expert); vec(L.sc_down, m.n_expert);
            vec(L.ple_norm_key, (size_t) HC * E); vec(L.ple_norm_query, (size_t) HC * E); vec(L.ple_norm_conv, (size_t) HC * E);
            if (L.ple_conv && L.ple_conv_raw == nullptr) vec(L.ple_conv, (size_t) m.ple_kernel * HC * E);
            vec(L.ple_state, (size_t) (m.ple_kernel - 1) * m.ple_dil * HC * E);
        }
        mix(m.out); mat(m.head); mat(m.tok_embd);
        if (family) {
            add_range(o.dev_logits, (size_t) o.vocab_stride * WMAX * 4);
            add_range(o.dev_n_tok, 4); add_range(o.dev_pos0, 8); add_range(o.dev_undo, 4); add_range(o.dev_n_keep, 4);
            add_range(o.dev_tokens, WMAX * 4); add_range(o.dev_ple_rows, (size_t) WMAX * K_ple * 4);
        }
    }

    bool check_shapes() {
        auto bad = [&](const std::string & w) { return fail(w); };
        if (HC < 1 || HC > 8) return bad("hyper-connection copies other than 1 to 8");
        if (E % 256) return bad("a width that isn't a multiple of 256");
        if (m.hc_rank % 32 || m.hc_rank <= 0 || m.hc_rank > 4096) return bad("a mixer rank that isn't a multiple of 32 (up to 4096)");
        if (S != 128) return bad("DeltaNet heads other than 128 wide");
        if (Hk <= 0 || Hv % Hk) return bad("DeltaNet value heads that aren't a multiple of the key heads");
        if (m.ssm_conv < 2 || m.ssm_conv > DN_KC_MAX) return bad("an unexpected DeltaNet convolution");
        if (hd != 128 && hd != 256) return bad("attention heads other than 128 or 256 wide");
        if (nkv <= 0 || nh % nkv || nh / nkv > ATT_GMAX) return bad("more than 16 query heads a key/value head");
        if (m.n_rot > hd || m.n_rot % 2) return bad("an unexpected rotation width");
        if (m.n_qsa > 0 && (m.qsa_dim % 32 || m.qsa_dim > 256 || m.qsa_dim < m.n_rot || m.qsa_budget <= 0)) return bad("an unexpected QSA indexer");
        if (m.n_expert > 1024 || m.n_expert_used > 16 || m.n_expert_used < 1 || m.n_ff_exp % 32 || m.n_ff_shexp % 32 || E % 4) return bad("unexpected expert sizes");
        if (K_ple > 0 && (K_ple % 32 || (m.ple_kernel - 1) * m.ple_dil > PLE_SL_MAX || m.ple_kernel < 1)) return bad("unexpected n-gram embedding sizes");
        if (m.n_vocab <= 0 || m.head.ne1 < m.n_vocab) return bad("the output head has fewer rows than the vocabulary");
        if (m.tok_embd.data && !(qtype_ok(m.tok_embd.type) || ftype_ok(m.tok_embd.type) || m.tok_embd.type == T_Q8_0)) return bad("an embedding type the engine can't read");
        auto ok = [&](const Mat & w, int64_t k, const char * what, bool block_only = false) {
            if (!w.data) return bad(std::string(what) + " is missing");
            if (!qtype_ok(w.type) && !ftype_ok(w.type)) return bad(std::string(what) + ": weight type " + type_info(w.type).name + " isn't read by the engine");
            if (block_only && !qtype_ok(w.type)) return bad(std::string(what) + " isn't a block type");
            if (w.ne0 != k) return bad(std::string(what) + ": unexpected input width");
            if (!ftype_ok(w.type) && k % blk_of(w.type)) return bad(std::string(what) + ": width not whole blocks");
            return true;
        };
        auto mix_ok = [&](const Mixer & x, bool inject) {
            if (!x.norm) return bad("a mixer's norm is missing");
            if (x.di.data) { if (!ok(x.di, (int64_t) HC * E, "mixer down/inject")) return false; }
            else if (!ok(x.down, (int64_t) HC * E, "mixer down") || (inject && !ok(x.inj, (int64_t) HC * E, "mixer inject"))) return false;
            return ok(x.up, m.hc_rank, "mixer up", true);
        };
        for (const Layer & L : m.layers) {
            if (!mix_ok(L.mix_attn, true) || !mix_ok(L.mix_ffn, true)) return false;
            if (L.kind == DELTANET) {
                if (L.qkvz.data ? !ok(L.qkvz, E, "DeltaNet qkvz") : (!ok(L.qkv, E, "DeltaNet qkv") || !ok(L.z, E, "DeltaNet gate"))) return false;
                if (L.ba.data ? !ok(L.ba, E, "DeltaNet beta/alpha") : (!ok(L.beta, E, "DeltaNet beta") || !ok(L.alpha, E, "DeltaNet alpha"))) return false;
                if (!ok(L.ssm_out, S * Hv, "DeltaNet out", true)) return false;
                if (!L.conv_w || !L.dt || !L.a || !L.ssm_norm || !L.conv_state || !L.ssm_state) return bad("a DeltaNet tensor is missing");
            } else {
                if (!ok(L.wq, E, "attn_q") || !ok(L.wk, E, "attn_k") || !ok(L.wv, E, "attn_v") || !ok(L.wo, hd * nh, "attn_output", true)) return false;
                if (L.wq.ne1 != 2 * nh * hd) return bad("attention without its output gate");
                if (!L.q_norm || !L.k_norm || !L.k_cache || !L.v_cache) return bad("an attention tensor is missing");
                if (L.qsa_ratio && (!ok(L.idx_q, E, "indexer q") || !ok(L.idx_k, E, "indexer k") || !L.idx_q_norm || !L.idx_k_norm || !L.kc)) return false;
            }
            if (!ok(L.router, E, "router")) return false;
            const Mat & gx = L.gate_up.data ? L.gate_up : L.gate;
            if (!gx.data || !L.down.data) return bad("the experts are missing");
            if (!qtype_ok(gx.type) || !qtype_ok(L.down.type) || (!L.gate_up.data && (!L.up.data || L.up.type != L.gate.type)))
                return bad("expert weights of a type the engine doesn't read");
            if (!ok(L.gate_s, E, "shared gate") || !ok(L.up_s, E, "shared up") || !ok(L.down_s, m.n_ff_shexp, "shared down", true)) return false;
            if (L.gate_inp_s.data && !ok(L.gate_inp_s, E, "shared expert gate")) return false;
            if (L.ple_key.data && (!ok(L.ple_key, K_ple, "PLE key") || !ok(L.ple_value, K_ple, "PLE value") || !L.ple_norm_key || !L.ple_norm_query ||
                                   !L.ple_norm_conv || (!L.ple_conv && !L.ple_conv_raw) || !L.ple_state)) return false;
            if (L.ple_key.data && L.ple_key.ne1 != (int64_t) HC * E) return bad("PLE key rows aren't one a copy");
        }
        if (!mix_ok(m.out, false) || !ok(m.head, E, "output head")) return false;
        return true;
    }

    ~Impl() override {
#if !defined(TLM_HOST_EMU)
        for (auto & g : graphs) if (g) cudaGraphExecDestroy(g);
        if (ev_fork) cudaEventDestroy(ev_fork);
        if (ev_join) cudaEventDestroy(ev_join);
        if (side) cudaStreamDestroy(side);
        if (stream && !family) cudaStreamDestroy(stream);
#endif
        if (own_arena && arena) r_free(arena);
        for (void * p : extra) r_free(p);
        for (void * p : {(void *) h_step, (void *) h_embd, (void *) h_tok, (void *) h_ple, (void *) h_logits, (void *) h_idx}) if (p) r_free_host(p);
    }

    // ---- standalone steps ----
    void print_trace(int n, int pos0, const float * dev) {
        std::vector<std::string> names; std::vector<int> layers, widths;
        trace_names(names, layers, widths);
        size_t off = 0;
        std::vector<float> v;
        for (size_t i = 0; i < names.size(); ++i) {
            const size_t cnt = (size_t) widths[i] * n;
            v.resize(cnt);
#if defined(TLM_HOST_EMU)
            std::memcpy(v.data(), dev + off, cnt * 4);
#else
            cudaMemcpy(v.data(), dev + off, cnt * 4, cudaMemcpyDeviceToHost);
#endif
            off += (size_t) widths[i] * WMAX;
            double sm = 0, sq = 0;
            for (float f : v) { sm += f; sq += (double) f * f; }
            const float * last = v.data() + (size_t) widths[i] * (n - 1);
            std::fprintf(stderr, "trace %-16s [%d,%d,1] sum %.6g rms %.6g pos %d | last: %.5g %.5g %.5g %.5g\n", names[i].c_str(), widths[i], n, sm,
                         std::sqrt(sq / (double) (cnt ? cnt : 1)), pos0 + n - 1, last[0], widths[i] > 1 ? last[1] : 0.0f, widths[i] > 2 ? last[2] : 0.0f,
                         widths[i] > 3 ? last[3] : 0.0f);
        }
    }

    int step(int n, int pos0, const float * e, const int32_t * tokens, const float * pl, bool undo, float * out_logits, float * out_idx) override {
        if (family) { err = "step() is the standalone call"; return 1; }
        if (n < 1 || n > WMAX) { err = "window of " + std::to_string(n) + " tokens"; return 1; }
        if (pos0 < 0 || pos0 + n > m.ctx) { err = "position " + std::to_string(pos0 + n - 1) + " is past the context"; return 1; }
        if (pending_undo) { err = "a check wasn't accepted before the next step"; return 1; }
        h_step->n = n; h_step->pos0 = pos0; h_step->undo = undo ? 1 : 0; h_step->n_keep = n;
        if (m.tok_embd.data) { if (!tokens) { err = "token ids needed"; return 1; } std::memcpy(h_tok, tokens, (size_t) n * 4); }
        else { if (!e) { err = "embedding rows needed"; return 1; } std::memcpy(h_embd, e, (size_t) n * E * 4); }
        if (K_ple > 0) { if (!pl) { err = "n-gram rows needed"; return 1; } std::memcpy(h_ple, pl, (size_t) n * K_ple * 4); }
        const int W = n;
        if (o.trace) {                                      // traced: never captured
            std::vector<std::string> names; std::vector<int> layers, widths;
            trace_names(names, layers, widths);
            std::vector<size_t> offs(names.size());
            size_t tot = 0;
            for (size_t i = 0; i < names.size(); ++i) { offs[i] = tot * 4; tot += (size_t) widths[i] * WMAX; }
            void * tb = nullptr;
            if (!r_alloc(&tb, tot * 4)) { err = "no VRAM for the trace"; return 1; }
            TraceDst td{(float *) tb, offs.data()};
            const bool ok = record_step(W, &td);
            std::string e2;
            if (!ok || !r_sync(stream, e2)) { if (err.empty()) err = e2; r_free(tb); return 1; }
            print_trace(n, pos0, (const float *) tb);
            r_free(tb);
        } else {
#if defined(TLM_HOST_EMU)
            const bool rec = !have_hash(W);
            if (rec) begin_hash();
            const bool ok = record_step(W, nullptr);
            if (rec) end_hash("decode", W);
            if (!ok) return 1;
#else
            if (o.graphs) {
                if (!graphs[W]) {
                    cudaGraph_t g = nullptr;
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) { err = "graph capture failed to start"; return 1; }
                    begin_hash();
                    const bool ok = record_step(W, nullptr);
                    end_hash("decode", W);
                    if (cudaStreamEndCapture(stream, &g) != cudaSuccess || !ok) { if (g) cudaGraphDestroy(g); (void) cudaGetLastError(); if (err.empty()) err = "graph capture failed"; return 1; }
                    if (cudaGraphInstantiateWithFlags(&graphs[W], g, 0) != cudaSuccess) { cudaGraphDestroy(g); (void) cudaGetLastError(); err = "graph instantiate failed"; return 1; }
                    cudaGraphDestroy(g);
                }
                if (cudaGraphLaunch(graphs[W], stream) != cudaSuccess) { (void) cudaGetLastError(); err = "graph launch failed"; return 1; }
            } else {
                const bool rec = !have_hash(W);
                if (rec) begin_hash();
                const bool ok = record_step(W, nullptr);
                if (rec) end_hash("decode", W);
                if (!ok) return 1;
            }
#endif
        }
        std::string e2;
        if (!r_sync(stream, e2)) { err = e2; return 1; }
        if (out_logits) std::memcpy(out_logits, h_logits, (size_t) n * vstride * 4);
        if (out_idx && m.n_qsa > 0) std::memcpy(out_idx, h_idx, (size_t) n * m.n_qsa * m.qsa_dim * 4);
        pending_undo = undo;
        pending_n = n;
        return 0;
    }
    bool have_hash(int W) const { for (const GraphLine & g : glines) if (g.kind == "decode" && g.width == W) return true; return false; }

    int accept(int n_keep) override {
        if (!pending_undo) return 0;
        pending_undo = false;
        if (n_keep < 0 || n_keep > pending_n) { err = "accept of more tokens than the check had"; return 1; }
        h_step->n = pending_n; h_step->n_keep = n_keep; h_step->undo = 0;
        copy(d_step, h_step, sizeof(Step), H2D);
        bool rec = true;
        for (const GraphLine & g : glines) if (g.kind == "accept" && g.width == pending_n) rec = false;
        if (rec) begin_hash();
        const bool ok = record_commit_k();
        if (rec) end_hash("accept", pending_n);
        std::string e2;
        if (!ok || !r_sync(stream, e2)) { if (err.empty()) err = e2; return 1; }
        return 0;
    }

    int record(int width, const TraceDst * tr) override {
        if (!family) { err = "record() is the family call"; return 1; }
        const bool rec = !tr;
        if (rec) begin_hash();
        const bool ok = record_step(width, tr);
        if (rec) end_hash("decode", width);
        return ok ? 0 : 1;
    }
    int record_commit() override { return record_commit_k() ? 0 : 1; }
    void reset() override {}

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
    e.m = m;
    e.family = true;
    e.E = m.n_embd; e.HC = m.hc; e.S = m.ssm_state; e.Hk = m.ssm_k_heads; e.Hv = m.ssm_v_heads; e.CD = 2 * e.S * e.Hk + e.S * e.Hv;
    e.nh = m.n_head; e.nkv = m.n_head_kv; e.hd = m.head_dim; e.K_ple = m.ple_heads * m.ple_dim;
    for (const Layer & L : m.layers) if (L.kind == DELTANET) ++e.n_gdn;
    e.top = m.qsa_budget > 0 ? m.qsa_budget : 1; e.ss = m.ctx + 16; e.vstride = m.n_vocab;
    return e.layout(nullptr);
}

} // namespace q4x
} // namespace tlm
