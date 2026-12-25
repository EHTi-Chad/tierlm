// An embedding model (BERT, nomic-embed) on the processor by our own kernels (cpu.h): the whole text at once, every token sees every other.
// A block's inputs are made ready once for all the products that read them (q, k and v; up and gate).
#include "tlm/embed.h"
#include "cpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace tlm {
namespace {
using namespace cpu;

struct Room {                                       // working memory: grows only, 64-byte aligned
    std::unique_ptr<uint8_t[]> p; size_t n = 0;
    uint8_t * get(size_t want) {
        if (want > n) { n = want + want / 4; p.reset(new uint8_t[n + 64]); }
        return (uint8_t *) (((uintptr_t) p.get() + 63) & ~(uintptr_t) 63);
    }
    float * f(size_t want) { return (float *) get(want * sizeof(float)); }
};

class CpuEmbedder final : public Embedder {
    EmbCpuModel m;
    int nt = 1;
    std::unique_ptr<Pool> pool;
    const Kernels & K = kernels(cpu_level());
    const FloatKernels & F = *K.f;
    struct Local { Room a, b, c; std::vector<float *> out; std::vector<const float *> xs; };
    std::vector<Local> loc;
    Room in, bx, bq, bt, bf;
    std::vector<ActRow> act;

    template <class Fn> void par(int n, Fn && fn) {  // fn(first, last, thread)
        const int want = std::min(n, nt * 4);
        if (nt == 1 || want < 2) { fn(0, n, 0); return; }
        pool->run(want, [&](int t, int th) {
            const int a = (int) ((int64_t) n * t / want), b = (int) ((int64_t) n * (t + 1) / want);
            if (a < b) fn(a, b, th);
        });
    }
    struct Job { const EmbCpuMat * w; float * out; size_t stride; };
    // each job's matrix times the N rows of x (n numbers each)
    void products(const Job * jobs, int nj, const float * x, int n, int N) {
        bool blk = false;
        for (int j = 0; j < nj; ++j) blk = blk || jobs[j].w->type != 0;
        act.assign((size_t) N, ActRow());
        const size_t each = (act_bytes(n) + 63) / 64 * 64;
        uint8_t * const mem = blk ? in.get(each * N) : nullptr;
        par(N, [&](int a, int b, int) {
            for (int t = a; t < b; ++t) {
                ActRow & r = act[(size_t) t];
                const float * const xt = x + (size_t) t * n;
                if (blk) {
                    view_act(n, mem + (size_t) t * each, r);
                    float * d = (float *) r.d, * ds16 = (float *) r.ds16, * d8 = (float *) r.d8;
                    int16_t * s16 = (int16_t *) r.s16;
                    F.quant_act(xt, n, (int8_t *) r.q, (uint8_t *) r.qu, d, (float *) r.ds, s16);
                    for (int k = 0; k < n / 32; ++k) {
                        ds16[2 * k] = d[k] * s16[2 * k]; ds16[2 * k + 1] = d[k] * s16[2 * k + 1];
                        for (int i = 0; i < 8; ++i) d8[8 * k + i] = d[k];
                    }
                }
                r.x = xt;
            }
        });
        struct Piece { int j, r0, nr; };
        std::vector<Piece> ps;
        int all = 0;
        for (int j = 0; j < nj; ++j) all += jobs[j].w->rows;
        const int chunk = std::max(16, (all / (nt * 8) + 15) / 16 * 16);
        for (int j = 0; j < nj; ++j) for (int r = 0; r < jobs[j].w->rows; r += chunk) ps.push_back({j, r, std::min(chunk, jobs[j].w->rows - r)});
        pool->run((int) ps.size(), [&](int task, int th) {
            const Piece & p = ps[(size_t) task];
            const Job & jb = jobs[p.j];
            const EmbCpuMat & w = *jb.w;
            Local & L = loc[(size_t) th];
            L.out.resize((size_t) N); L.xs.resize((size_t) N);
            for (int t = 0; t < N; ++t) { L.out[(size_t) t] = jb.out + (size_t) t * jb.stride + p.r0; L.xs[(size_t) t] = act[(size_t) t].x; }
            const uint8_t * const wp = w.data.data() + (size_t) p.r0 * w.rs;
            if (w.type == 0) { F.fmat((const float *) wp, w.rs / 4, p.nr, n, L.xs.data(), N, L.out.data()); }
            else {
                int done = 0;
                if (F.panel && N >= 13) {
                    done = p.nr / F.panel * F.panel;
                    if (done) F.panel_rows(w.type, wp, w.rs, done, n, act.data(), N, L.out.data(), L.a.get(F.panel_bytes(n)));
                }
                if (done < p.nr) {
                    for (int t = 0; t < N; ++t) L.out[(size_t) t] += done;
                    for (int t = 0; t < N; t += kMaxTok) K.rows(w.type, wp + (size_t) done * w.rs, w.rs, p.nr - done, n, act.data() + t, std::min(kMaxTok, N - t), L.out.data() + t);
                }
            }
            if (!w.bias.empty()) for (int t = 0; t < N; ++t) { float * o = jb.out + (size_t) t * jb.stride + p.r0; F.bin(B_ADD, p.nr, o, o, w.bias.data() + p.r0, false); }
        });
    }
    void norm(float * o, const float * x, const std::vector<float> & w, const std::vector<float> & b) {
        F.norm(N_LAYER, m.E, o, x, m.eps);
        F.bin(B_MUL, m.E, o, o, w.data(), false);
        if (!b.empty()) F.bin(B_ADD, m.E, o, o, b.data(), false);
    }
    // q, k, v: [N][3][E], heads together in each; out [N][E]
    void attention_all(float * qkv, int N, const float * cs, const float * sn, float * out) {
        const int E = m.E, H = m.H, hd = E / H, hp = (hd + 15) / 16 * 16, TB = 32, QC = 64;
        const size_t pad = (size_t) (N + TB - 1) / TB * TB;
        // [H][N][hp]: queries scaled, values; keys turned, 32 positions side by side
        float * const q = bq.f(3 * (size_t) H * pad * hp), * const k = q + (size_t) H * pad * hp, * const v = k + (size_t) H * pad * hp;
        const float scale = 1.0f / std::sqrt((float) hd);
        pool->run(H, [&](int h, int th) {
            float * const kh = loc[(size_t) th].b.f(pad * hp);
            std::memset(kh, 0, pad * hp * 4);
            for (int t = 0; t < N; ++t) {
                float * const s = qkv + (size_t) t * 3 * E + (size_t) h * hd;
                if (cs) for (int j = 0; j < 2; ++j) F.rot(hd / 2, s + (size_t) j * E, s + (size_t) j * E + hd / 2, cs + (size_t) t * (hd / 2), sn + (size_t) t * (hd / 2));
                float * const qo = q + ((size_t) h * pad + t) * hp, * const vo = v + ((size_t) h * pad + t) * hp;
                F.affine(hd, qo, s, scale, 0.0f);
                std::memcpy(kh + (size_t) t * hp, s + E, (size_t) hd * 4);
                std::memcpy(vo, s + 2 * (size_t) E, (size_t) hd * 4);
                for (int i = hd; i < hp; ++i) qo[i] = vo[i] = 0.0f;
            }
            for (int c = 0; c < N; c += TB) F.turn32(kh + (size_t) c * hp, (size_t) hp, std::min(TB, N - c), hd, k + ((size_t) h * pad + c) * hp);
        });
        const int nq = (N + QC - 1) / QC;
        pool->run(H * nq, [&](int task, int th) {
            const int h = task / nq, q0 = task % nq * QC, n = std::min(QC, N - q0);
            Local & L = loc[(size_t) th];
            const size_t rec = (size_t) hp + 16;    // a query's largest score, its sum, .., its values
            float * const own = L.b.f(rec * n), * const sc = L.c.f((size_t) n * TB);
            std::memset(own, 0, rec * n * 4);
            for (int i = 0; i < n; ++i) own[rec * i] = -INFINITY;
            for (int c = 0; c < N; c += TB) {
                const int nb = std::min(TB, N - c);
                F.scores32(q + ((size_t) h * pad + q0) * hp, (size_t) hp, n, k + ((size_t) h * pad + c) * hp, hd, sc);
                for (int i = 0; i < n; ++i) {
                    float * const a = own + rec * i, * const s = sc + (size_t) i * TB;
                    const float top = F.max(nb, s);
                    if (top > a[0]) {
                        if (c) { const float f = std::exp(a[0] - top); a[1] *= f; F.affine(hd, a + 16, a + 16, f, 0.0f); }
                        a[0] = top;
                    }
                    a[1] += F.expsum(nb, s, a[0]);
                    F.accum(a + 16, s, v + ((size_t) h * pad + c) * hp, (size_t) hp, nb, hp);
                }
            }
            for (int i = 0; i < n; ++i) F.affine(hd, out + (size_t) (q0 + i) * E + (size_t) h * hd, own + rec * i + 16, 1.0f / own[rec * i + 1], 0.0f);
        });
    }
public:
    explicit CpuEmbedder(EmbCpuModel && mm) : m(std::move(mm)) { threads(1); }
    void threads(int n) override {
        n = std::max(1, n);
        if (pool && n == nt) return;
        nt = n;
        pool.reset(new Pool(n));
        loc.clear(); loc.resize((size_t) n);
    }
    Status run(const float * rows, int N, float * out) override {
        const int E = m.E, FF = m.FF, hr = E / m.H / 2;
        float * const x = bx.f((size_t) N * E * 2), * const at = x + (size_t) N * E;
        float * const qkv = bt.f((size_t) N * 3 * E), * const ff = bf.f((size_t) N * 2 * FF);
        std::vector<float> cs, sn;
        if (m.rope_base > 0) {
            cs.resize((size_t) N * hr); sn.resize(cs.size());
            for (int i = 0; i < hr; ++i) {
                const double w = std::pow((double) m.rope_base, -2.0 * i / (2 * hr));
                for (int t = 0; t < N; ++t) { cs[(size_t) t * hr + i] = (float) std::cos(w * t); sn[(size_t) t * hr + i] = (float) std::sin(w * t); }
            }
        }
        par(N, [&](int a, int b, int) { for (int t = a; t < b; ++t) norm(x + (size_t) t * E, rows + (size_t) t * E, m.ln, m.ln_b); });
        for (const EmbCpuBlock & B : m.blocks) {
            Job js[3];
            int nj = 0, off = 0;
            for (const EmbCpuMat & w : B.qkv) { js[nj++] = {&w, qkv + off, (size_t) 3 * E}; off += w.rows; }
            products(js, nj, x, E, N);
            attention_all(qkv, N, cs.empty() ? nullptr : cs.data(), sn.data(), at);
            js[0] = {&B.out, qkv, (size_t) E};      // (qkv is free again)
            products(js, 1, at, E, N);
            par(N, [&](int a, int b, int) {
                for (int t = a; t < b; ++t) { float * o = x + (size_t) t * E; F.bin(B_ADD, E, o, o, qkv + (size_t) t * E, false); norm(o, o, B.ln1, B.ln1_b); }
            });
            const bool gated = !B.gate.data.empty();
            js[0] = {&B.up, ff, (size_t) FF};
            js[1] = {&B.gate, ff + (size_t) N * FF, (size_t) FF};
            products(js, gated ? 2 : 1, x, E, N);
            par(N, [&](int a, int b, int) {
                for (int t = a; t < b; ++t) {
                    float * u = ff + (size_t) t * FF;
                    if (gated) F.glu(G_SWIGLU, FF, u, ff + (size_t) (N + t) * FF, u, 0, 0); else F.unary(U_GELU_ERF, FF, u, u, 0, 0);
                }
            });
            js[0] = {&B.down, qkv, (size_t) E};
            products(js, 1, ff, FF, N);
            par(N, [&](int a, int b, int) {
                for (int t = a; t < b; ++t) { float * o = x + (size_t) t * E; F.bin(B_ADD, E, o, o, qkv + (size_t) t * E, false); norm(o, o, B.ln2, B.ln2_b); }
            });
        }
        std::memcpy(out, x, (size_t) N * E * 4);
        return Status::good();
    }
};
}

bool embed_cpu_type(int type, int n) { return type != 0 && n % 32 == 0 && cpu::kernels(cpu::cpu_level()).type_ok(type); }

Status embed_open_cpu(EmbCpuModel && m, std::unique_ptr<Embedder> & out) {
    if (m.E < 1 || m.H < 1 || m.FF < 1 || m.E % m.H || (m.rope_base > 0 && m.E / m.H % 2)) return Status::no(Code::NotSupported, "head sizes");
    out.reset(new CpuEmbedder(std::move(m)));
    return Status::good();
}

} // namespace tlm
