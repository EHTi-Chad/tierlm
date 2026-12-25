// A picture read on the card (tlm/vision.h): the transformer's blocks one after another, each block's weights copied from RAM while the block
// before it is worked out.
#define k_quant_a8 k_quant_a8_vision      // (a kernel of kcommon.cuh this file does not use: the engine has its own copy)
#include "kernels/vision.cuh"
#include "tlm/vision.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace tlm {
namespace {

size_t up16(size_t n) { return (n + 255) & ~(size_t) 255; }

struct Piece { const void * from; size_t bytes; };
// What of a block, or of the last step, goes into a place on the card, in this order.
std::vector<Piece> pieces(const VisModel & m, size_t i) {
    const size_t E = m.E, F = m.FF, EM = E * m.merge * m.merge, h = 2, f = 4;
    if (i < m.blocks.size()) {
        const VisBlock & b = m.blocks[i];
        return {{b.qkv, 3 * E * E * h}, {b.out, E * E * h}, {b.up, F * E * h}, {b.down, E * F * h}, {b.ln1, E * f}, {b.ln1_b, E * f}, {b.qkv_b, 3 * E * f},
                {b.out_b, E * f}, {b.ln2, E * f}, {b.ln2_b, E * f}, {b.up_b, F * f}, {b.down_b, E * f}};
    }
    return {{m.mm0, EM * EM * h}, {m.mm2, (size_t) m.out * EM * h}, {m.post, E * f}, {m.post_b, E * f}, {m.mm0_b, EM * f}, {m.mm2_b, (size_t) m.out * f}};
}
size_t place_bytes(const VisModel & m) {
    size_t most = 0;
    for (size_t i : {(size_t) 0, m.blocks.size()}) { size_t n = 0; for (const Piece & p : pieces(m, i)) n += up16(p.bytes); most = std::max(most, n); }
    return most;
}
int padded(const VisModel & m) { return m.E / m.H <= 64 ? 64 : 80; }                          // a head's width in the tiles
struct Sizes { size_t place, x, qkv, kv, a, b, in, half, table, small; };
Sizes sizes(const VisModel & m, int N) {
    const size_t n = N, E = m.E;
    Sizes s;
    s.place = place_bytes(m);
    s.x = up16(n * E * 4);
    s.qkv = up16(n * 3 * E * 2);
    s.kv = up16(vis_kv_halves(N, m.H, padded(m)) * 2);
    s.a = up16(std::max(n * E * 2, n / (m.merge * m.merge) * (size_t) m.out * 4));          // norms, attention's output, the words
    s.b = up16(std::max(n * m.FF, n * E) * 2);                                              // the wide step; the merged step
    s.in = up16(n * m.in * 4); s.half = up16(n * m.in * 2);                                 // (inside qkv's and b's room when they fit)
    s.table = up16((size_t) m.positions * E * 4) + up16((size_t) m.in * E * 2) + up16(E * 4);
    s.small = up16(n * 4 * 10);
    return s;
}

#define VIS_TRY(call, what) do { const cudaError_t e_ = (call); if (e_ != cudaSuccess) { (void) cudaGetLastError(); \
    return Status::no(e_ == cudaErrorMemoryAllocation ? Code::OutOfMemory : Code::DeviceError, std::string(what) + ": " + cudaGetErrorString(e_)); } } while (0)

struct Run {
    uint8_t * mem = nullptr;
    cudaStream_t work = nullptr, copy = nullptr;
    cudaEvent_t ready[2] = {}, free_[2] = {};
    ~Run() {
        if (work) (void) cudaStreamSynchronize(work);
        if (copy) (void) cudaStreamSynchronize(copy);
        for (cudaEvent_t e : {ready[0], ready[1], free_[0], free_[1]}) if (e) (void) cudaEventDestroy(e);
        if (work) (void) cudaStreamDestroy(work);
        if (copy) (void) cudaStreamDestroy(copy);
        if (mem) (void) cudaFree(mem);
    }
};
unsigned parts(int64_t n, int by) { return (unsigned) ((n + by - 1) / by); }

} // namespace

bool vision_fits(const VisModel & m) {
    if (m.E <= 0 || m.H <= 0 || m.E % m.H || m.merge < 1 || m.blocks.empty() || m.out <= 0) return false;
    const int hd = m.E / m.H;
    return m.E % 16 == 0 && m.FF % 16 == 0 && m.in % 16 == 0 && hd % 4 == 0 && hd <= 80;
}

size_t vision_need(const VisModel & m, int N) {
    const Sizes s = sizes(m, N);
    return 2 * s.place + s.x + std::max(s.qkv, s.in) + s.kv + s.a + std::max(s.b, s.half) + s.table + s.small;
}

Status vision_read(int device, const VisModel & m, const VisPicture & p, float * out) {
    const int N = p.N, E = m.E, H = m.H, hd = E / H, M2 = m.merge * m.merge, EM = E * M2, W = N / M2;
    if (!vision_fits(m) || N <= 0 || N % M2) return Status::no(Code::NotSupported, "a picture or vision file of a shape our kernels don't take");
    VIS_TRY(cudaSetDevice(device), "choosing the card");
    Run r;
    const Sizes s = sizes(m, N);
    VIS_TRY(cudaMalloc((void **) &r.mem, vision_need(m, N)), "the card's memory for a picture");
    VIS_TRY(cudaStreamCreateWithFlags(&r.work, cudaStreamNonBlocking), "a queue");
    VIS_TRY(cudaStreamCreateWithFlags(&r.copy, cudaStreamNonBlocking), "a queue");
    for (int i = 0; i < 2; ++i) {
        VIS_TRY(cudaEventCreateWithFlags(&r.ready[i], cudaEventDisableTiming), "an event");
        VIS_TRY(cudaEventCreateWithFlags(&r.free_[i], cudaEventDisableTiming), "an event");
    }
    uint8_t * at = r.mem;
    auto take = [&](size_t n) { uint8_t * q = at; at += n; return q; };
    uint8_t * place[2] = {take(s.place), nullptr};
    place[1] = take(s.place);
    float * x = (float *) take(s.x);
    uint16_t * qkv = (uint16_t *) take(std::max(s.qkv, s.in));
    uint16_t * kv = (uint16_t *) take(s.kv);
    uint16_t * a = (uint16_t *) take(s.a), * b = (uint16_t *) take(std::max(s.b, s.half));
    uint8_t * table = take(s.table), * small = take(s.small);

    auto gemm = [&](const uint16_t * w, const float * bias, const uint16_t * in, void * o, int rows, int K, int n, int how) {
        const VisGemm g = {w, bias, in, o, rows, K, n, how};
        return tlm_launch(k_vis_gemm, dim3(parts(n, 64), parts(rows, 64)), dim3(128), 0, r.work, false, 0, g);
    };
    auto norm = [&](const float * w, const float * bias) { return tlm_launch(k_vis_norm, dim3(N), dim3(128), 0, r.work, false, 0, (const float *) x, w, bias, m.eps, a, E, (float *) nullptr); };
    // step i's weights into place i % 2, once the step before last is through with it
    auto bring = [&](size_t i) -> cudaError_t {
        const int k = (int) (i & 1);
        cudaError_t e = i >= 2 ? cudaStreamWaitEvent(r.copy, r.free_[k], 0) : cudaSuccess;
        uint8_t * q = place[k];
        for (const Piece & c : pieces(m, i)) {
            if (e == cudaSuccess && c.from) e = cudaMemcpyAsync(q, c.from, c.bytes, cudaMemcpyHostToDevice, r.copy);
            q += up16(c.bytes);
        }
        return e == cudaSuccess ? cudaEventRecord(r.ready[k], r.copy) : e;
    };

    // the patches as vectors, with their places
    VIS_TRY(bring(0), "copying the vision weights");
    uint8_t * tq = table;
    float * pos = (float *) tq; tq += up16((size_t) m.positions * E * 4);
    uint16_t * pw = (uint16_t *) tq; tq += up16((size_t) m.in * E * 2);
    float * pb = (float *) tq;
    int * rows = (int *) small, * cols = rows + N, * idx = cols + N;
    float * tap = (float *) (idx + (size_t) 4 * N);
    VIS_TRY(cudaMemcpyAsync(pos, m.pos, (size_t) m.positions * E * 4, cudaMemcpyHostToDevice, r.work), "copying");
    VIS_TRY(cudaMemcpyAsync(pw, m.patch, (size_t) m.in * E * 2, cudaMemcpyHostToDevice, r.work), "copying");
    if (m.patch_b) VIS_TRY(cudaMemcpyAsync(pb, m.patch_b, (size_t) E * 4, cudaMemcpyHostToDevice, r.work), "copying");
    VIS_TRY(cudaMemcpyAsync(rows, p.rows, (size_t) N * 4, cudaMemcpyHostToDevice, r.work), "copying");
    VIS_TRY(cudaMemcpyAsync(cols, p.cols, (size_t) N * 4, cudaMemcpyHostToDevice, r.work), "copying");
    VIS_TRY(cudaMemcpyAsync(idx, p.tap_idx, (size_t) N * 16, cudaMemcpyHostToDevice, r.work), "copying");
    VIS_TRY(cudaMemcpyAsync(tap, p.tap_w, (size_t) N * 16, cudaMemcpyHostToDevice, r.work), "copying");
    VIS_TRY(cudaMemcpyAsync(qkv, p.patches, (size_t) N * m.in * 4, cudaMemcpyHostToDevice, r.work), "copying the picture");
    const int64_t nin = (int64_t) N * m.in;
    VIS_TRY(tlm_launch(k_vis_half, dim3(parts(nin, 256 * 64)), dim3(256), 0, r.work, false, 0, (const float *) qkv, b, nin), "a kernel");
    VIS_TRY(gemm(pw, m.patch_b ? pb : nullptr, b, x, E, m.in, N, VIS_F32), "a kernel");
    VIS_TRY(tlm_launch(k_vis_embed, dim3(N), dim3(128), 0, r.work, false, 0, x, (const float *) pos, (const int *) idx, (const float *) tap, N, E), "a kernel");

    const size_t sm = padded(m) == 64 ? sizeof(VisSmem<64>) : sizeof(VisSmem<80>);         // (more than 48 KB has to be asked for)
#if !defined(TLM_HIP)
    VIS_TRY(cudaFuncSetAttribute(padded(m) == 64 ? k_vis_attn<64> : k_vis_attn<80>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm), "the attention's shared memory");
#endif
    VIS_TRY(cudaMemsetAsync(kv, 0, s.kv, r.work), "clearing");
    const float scale = 1.0f / sqrtf((float) hd);
    // TIERLM_VISION_PROF=1: waits after every kernel and prints what each kind took (slower as a whole)
    static const bool prof = std::getenv("TIERLM_VISION_PROF") != nullptr;
    double ms[8] = {};
    auto t0 = std::chrono::steady_clock::now();
    auto lap = [&](int k) {
        if (!prof) return;
        (void) cudaStreamSynchronize(r.work);
        const auto t = std::chrono::steady_clock::now();
        ms[k] += std::chrono::duration<double, std::milli>(t - t0).count();
        t0 = t;
    };
    lap(0);
    for (size_t i = 0; i <= m.blocks.size(); ++i) {
        const int k = (int) (i & 1);
        if (i < m.blocks.size()) VIS_TRY(bring(i + 1), "copying the vision weights");
        VIS_TRY(cudaStreamWaitEvent(r.work, r.ready[k], 0), "waiting");
        lap(0);
        std::vector<const void *> w;
        { const uint8_t * q = place[k]; for (const Piece & c : pieces(m, i)) { w.push_back(c.from ? q : nullptr); q += up16(c.bytes); } }
        auto h = [&](int j) { return (const uint16_t *) w[j]; };
        auto f = [&](int j) { return (const float *) w[j]; };
        if (i < m.blocks.size()) {
            VIS_TRY(norm(f(4), f(5)), "a kernel"); lap(1);
            VIS_TRY(gemm(h(0), f(6), a, qkv, 3 * E, E, N, VIS_F16), "a kernel"); lap(2);
            VIS_TRY(tlm_launch(k_vis_rope, dim3(N, 3), dim3(128), 0, r.work, false, 0, qkv, kv, (const int *) rows, (const int *) cols, H, hd, padded(m), m.rope_base), "a kernel"); lap(3);
            VIS_TRY(tlm_launch(padded(m) == 64 ? k_vis_attn<64> : k_vis_attn<80>, dim3(parts(N, 16 * kVisNW), H), dim3(32 * kVisNW), sm,
                               r.work, false, 0, (const uint16_t *) qkv, (const uint16_t *) kv, a, N, H, hd, scale), "a kernel"); lap(4);
            VIS_TRY(gemm(h(1), f(7), a, x, E, E, N, VIS_ADD), "a kernel"); lap(5);
            VIS_TRY(norm(f(8), f(9)), "a kernel"); lap(1);
            VIS_TRY(gemm(h(2), f(10), a, b, m.FF, E, N, VIS_GELU_TANH), "a kernel"); lap(6);
            VIS_TRY(gemm(h(3), f(11), b, x, E, m.FF, N, VIS_ADD), "a kernel"); lap(7);
        } else {                                                                            // 2 x 2 patches a word
            VIS_TRY(norm(f(2), f(3)), "a kernel");
            VIS_TRY(gemm(h(0), f(4), a, b, EM, EM, W, VIS_GELU_ERF), "a kernel");
            VIS_TRY(gemm(h(1), f(5), b, a, m.out, EM, W, VIS_F32), "a kernel");
        }
        VIS_TRY(cudaEventRecord(r.free_[k], r.work), "an event");
    }
    VIS_TRY(cudaStreamSynchronize(r.copy), "copying the vision weights");
    VIS_TRY(cudaMemcpyAsync(out, a, (size_t) W * m.out * 4, cudaMemcpyDeviceToHost, r.work), "copying the picture's words");
    VIS_TRY(cudaStreamSynchronize(r.work), "reading the picture");
    if (prof) std::fprintf(stderr, "vision, ms: start and weights %.1f, norms %.1f, qkv %.1f, rope %.1f, attention %.1f, out %.1f, up %.1f, down %.1f\n",
                           ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], ms[6], ms[7]);
    return Status::good();
}

} // namespace tlm

#include "embed_gpu.inc"
