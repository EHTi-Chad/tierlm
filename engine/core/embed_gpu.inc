// An embedding model on the card (tlm/embed.h). Part of vision_gpu.cu: the same kernels, one copy of them.
#include "tlm/embed.h"

namespace tlm {
namespace {

std::vector<Piece> emb_pieces(const EmbModel & m, const EmbBlock & b) {
    const size_t E = m.E, F = m.FF, h = 2, f = 4;
    return {{b.qkv, 3 * E * E * h}, {b.out, E * E * h}, {b.up, F * E * h}, {b.gate, b.gate ? F * E * h : 0}, {b.down, E * F * h}, {b.qkv_b, 3 * E * f}, {b.out_b, E * f},
            {b.up_b, F * f}, {b.down_b, E * f}, {b.ln1, E * f}, {b.ln1_b, E * f}, {b.ln2, E * f}, {b.ln2_b, E * f}};
}
int emb_pad(const EmbModel & m) { return m.E / m.H <= 64 ? 64 : 80; }
struct EmbSizes { size_t x, qkv, kv, a, b, pos; };
EmbSizes emb_sizes(const EmbModel & m, int N) {
    const size_t n = N, E = m.E;
    return {up16(n * E * 4), up16(n * 3 * E * 2), up16(vis_kv_halves(N, m.H, emb_pad(m)) * 2), up16(n * E * 2), up16(n * m.FF * 2), up16(n * 4)};
}
size_t emb_work(const EmbModel & m, int N) { const EmbSizes s = emb_sizes(m, N); return s.x + s.qkv + s.kv + s.a + s.b + s.pos; }
size_t emb_weights(const EmbModel & m) {
    size_t n = 2 * up16((size_t) m.E * 4);
    for (const EmbBlock & b : m.blocks) for (const Piece & p : emb_pieces(m, b)) n += up16(p.bytes);
    return n;
}

class CardEmbedder final : public Embedder {
public:
    int dev = 0, most = 0;
    EmbModel m;                                                              // (its pointers: on the card)
    uint8_t * mem = nullptr, * work = nullptr;
    cudaStream_t q = nullptr;
    ~CardEmbedder() override {
        (void) cudaSetDevice(dev);
        if (q) { (void) cudaStreamSynchronize(q); (void) cudaStreamDestroy(q); }
        if (mem) (void) cudaFree(mem);
    }
    Status open(const EmbModel & from, int N) {
        VIS_TRY(cudaSetDevice(dev), "choosing the card");
        VIS_TRY(cudaMalloc((void **) &mem, embed_need(from, N)), "the card's memory for the embedding model");
        VIS_TRY(cudaStreamCreateWithFlags(&q, cudaStreamNonBlocking), "a queue");
        most = N;
        m = from;
        uint8_t * at = mem;
        cudaError_t e = cudaSuccess;
        auto put = [&](const void * p, size_t n) -> const void * {           // (null stays null)
            if (!p) return nullptr;
            uint8_t * to = at;
            if (e == cudaSuccess) e = cudaMemcpy(to, p, n, cudaMemcpyHostToDevice);
            at += up16(n);
            return to;
        };
        m.ln = (const float *) put(from.ln, (size_t) m.E * 4);
        m.ln_b = (const float *) put(from.ln_b, (size_t) m.E * 4);
        for (size_t i = 0; i < m.blocks.size(); ++i) {
            std::vector<const void *> w;
            for (const Piece & p : emb_pieces(from, from.blocks[i])) w.push_back(put(p.from, p.bytes));
            auto h = [&](int k) { return (const uint16_t *) w[k]; };
            auto f = [&](int k) { return (const float *) w[k]; };
            m.blocks[i] = {h(0), h(1), h(2), h(3), h(4), f(5), f(6), f(7), f(8), f(9), f(10), f(11), f(12)};
        }
        VIS_TRY(e, "copying the embedding model to the card");
        work = at;
        return Status::good();
    }
    Status run(const float * rows, int N, float * out) override {
        if (N <= 0 || N > most) return Status::no(Code::NotSupported, "a text longer than the embedding model was opened for");
        VIS_TRY(cudaSetDevice(dev), "choosing the card");
        const int E = m.E, H = m.H, hd = E / H, pad = emb_pad(m);
        const EmbSizes s = emb_sizes(m, N);
        uint8_t * at = work;
        auto take = [&](size_t n) { uint8_t * p = at; at += n; return p; };
        float * x = (float *) take(s.x);                                     // the running sum; after a norm, the normed rows
        uint16_t * qkv = (uint16_t *) take(s.qkv), * kv = (uint16_t *) take(s.kv), * a = (uint16_t *) take(s.a), * b = (uint16_t *) take(s.b);
        int * pos = (int *) take(s.pos);
        auto gemm = [&](const uint16_t * w, const float * bias, const uint16_t * in, void * o, int rows_, int K, int how) {
            const VisGemm g = {w, bias, in, o, rows_, K, N, how};
            return tlm_launch(k_vis_gemm, dim3(parts(N, 64), parts(rows_, 64)), dim3(128), 0, q, false, 0, g);
        };
        auto norm = [&](const float * w, const float * bias) { return tlm_launch(k_vis_norm, dim3(N), dim3(128), 0, q, false, 0, (const float *) x, w, bias, m.eps, a, E, x); };
        const size_t sm = pad == 64 ? sizeof(VisSmem<64>) : sizeof(VisSmem<80>);
#if !defined(TLM_HIP)
        VIS_TRY(cudaFuncSetAttribute(pad == 64 ? k_vis_attn<64> : k_vis_attn<80>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm), "the attention's shared memory");
#endif
        std::vector<int> p((size_t) N);
        for (int i = 0; i < N; ++i) p[(size_t) i] = i;
        VIS_TRY(cudaMemcpyAsync(x, rows, (size_t) N * E * 4, cudaMemcpyHostToDevice, q), "copying the text");
        VIS_TRY(cudaMemcpyAsync(pos, p.data(), (size_t) N * 4, cudaMemcpyHostToDevice, q), "copying the text");
        VIS_TRY(cudaMemsetAsync(kv, 0, s.kv, q), "clearing");
        VIS_TRY(norm(m.ln, m.ln_b), "a kernel");
        const float scale = 1.0f / sqrtf((float) hd);
        for (const EmbBlock & k : m.blocks) {
            VIS_TRY(gemm(k.qkv, k.qkv_b, a, qkv, 3 * E, E, VIS_F16), "a kernel");
            VIS_TRY(tlm_launch(k_vis_rope, dim3(N, 3), dim3(128), 0, q, false, 0, qkv, kv, (const int *) (m.rope_base > 0 ? pos : nullptr), (const int *) nullptr, H, hd, pad, m.rope_base), "a kernel");
            VIS_TRY(tlm_launch(pad == 64 ? k_vis_attn<64> : k_vis_attn<80>, dim3(parts(N, 16 * kVisNW), H), dim3(32 * kVisNW), sm, q, false, 0, (const uint16_t *) qkv, (const uint16_t *) kv, a, N, H,
                               hd, scale), "a kernel");
            VIS_TRY(gemm(k.out, k.out_b, a, x, E, E, VIS_ADD), "a kernel");
            VIS_TRY(norm(k.ln1, k.ln1_b), "a kernel");
            VIS_TRY(gemm(k.up, k.up_b, a, b, m.FF, E, k.gate ? VIS_F16 : VIS_GELU_ERF), "a kernel");
            if (k.gate) VIS_TRY(gemm(k.gate, nullptr, a, b, m.FF, E, VIS_TIMES_SILU), "a kernel");
            VIS_TRY(gemm(k.down, k.down_b, b, x, E, m.FF, VIS_ADD), "a kernel");
            VIS_TRY(norm(k.ln2, k.ln2_b), "a kernel");
        }
        VIS_TRY(cudaMemcpyAsync(out, x, (size_t) N * E * 4, cudaMemcpyDeviceToHost, q), "copying the result");
        VIS_TRY(cudaStreamSynchronize(q), "embedding the text");
        return Status::good();
    }
};

} // namespace

bool embed_fits(const EmbModel & m) {
    if (m.E <= 0 || m.H <= 0 || m.E % m.H || m.FF <= 0 || m.blocks.empty()) return false;
    const int hd = m.E / m.H;
    return m.E % 16 == 0 && m.FF % 16 == 0 && hd % 4 == 0 && hd <= 80;
}
size_t embed_need(const EmbModel & m, int N) { return emb_weights(m) + emb_work(m, N); }
Status embed_open(int device, const EmbModel & m, int N, std::unique_ptr<Embedder> & out) {
    if (!embed_fits(m)) return Status::no(Code::NotSupported, "an embedding model of a shape our kernels don't take");
    std::unique_ptr<CardEmbedder> c(new CardEmbedder());
    c->dev = device;
    const Status s = c->open(m, N);
    if (s.ok()) out = std::move(c);
    return s;
}

} // namespace tlm
