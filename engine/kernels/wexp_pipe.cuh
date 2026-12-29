// tierlm engine, kernel library: the routed experts of a window (NVFP4 weights as NVIDIA's GGUF stores them) on the f16
// tensor cores, streamed through a producer / consumer pipeline in shared memory. TIERLM_Q4X_EXP2=1; sm_90+ (mbarrier).
//
// Two launches, as experts.cuh: k_xp_gate_up (gate and up of the same rows, SwiGLU) and k_xp_down (then the window's
// weighted sum, as exp_down_finish). The method is the one Basalt's expert_tma kernels use (MIT; the design described in
// rebuild/plan/BASALT_METHODS.md 2c); the code is ours.
//
//   Work item    a block of weight rows of one expert x a tile of up to 8 of the window's (token, pick) pairs that chose
//                it, over the whole K. The router's plan (router.cuh) lists the groups, so no item is empty.
//   Grid         persistent: min(items, blocks that fit the card); block b does items b, b + G, b + 2G, ...
//   Block        4 consumer warps (16 rows each) + 4 producer warps. The producers fill stages of 256 values of K (each
//                weight row's piece and each pair's activations) with 16-byte cp.async copies that land on the stage's
//                `full` barrier, and run ahead into the next item. A consumer warp waits for `full`, decodes, multiplies,
//                and hands the stage back on its `empty` barrier.
//   Arithmetic   a weight is E2M1 x its UE4M3 scale as f16 (exact), made in registers as the A fragments; activations
//                are f16; mma m16n8k16 with f32 sums in four chains per output (chain m: the m-th k16 product of every
//                64 values), added (c0 + c1) + (c2 + c3), then times the expert's f32 scale.
//
// Order of K. Lane c = lane & 3 of a quad takes values 16c .. 16c + 15 of every 64 (one NVFP4 sub-block). Its word j is
// the pair (value j, value j + 8): the two nibbles of code byte j. Activations are kept in that pairing (xp_pos).
//
// The shared expert (Q8_0 after bf16_q8, or NVFP4) is more items of the same grids, in front of the routed ones, so it
// runs beside them with no launches of its own. Basalt gives it its own stream; that needs two event edges a layer, which
// break the dependent-launch chain, so here it rides along. A Q8_0 item is 32 rows (272 bytes a row a stage), which makes
// it the same size in bytes and stages as a routed item of 64 rows (144 bytes): no stragglers. Its codes go in as f16
// (exact) and each 32-value block's f32 scale is applied to that block's f32 sums, since code x scale isn't exact in f16.
//
// A (row, pair) output is made by the same operations whatever the window's width, its tile's other pairs and the grid
// size: bit-identical at every width (tests/wexp_pipe_emu.cpp). Not tier P's bits (f16 activations instead of 8-bit).
//
// Waits. Inside a block only, never on another block: see xp_wait. The combine's counters are never waited on.
#pragma once
#include "experts.cuh"

#if defined(TLM_HOST_EMU) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
#define TLM_HAS_XP 1
#endif
// cvt.rn.f16x2.e2m1x2 exists on the arch-specific targets only (sm_120a; a plain sm_120 build can't assemble it), so
// the other targets make the same f16 pairs with a byte table (xp_fp4_4).
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(TLM_XP_FORCE_CVT)) && \
    (__CUDA_ARCH__ >= 1000 || defined(TLM_XP_FORCE_CVT))
#define TLM_XP_CVT 1
#endif

namespace tlm {

enum XpKind : int { XP_END = -1, XP_ROUTED = 0, XP_SH_FP4 = 1, XP_SH_Q8 = 2 };     // an item's weights (XP_ROUTED as `sh`: no shared expert)

struct XpGuArgs {
    ExpGuArgs e;                        // weights, scales, plan, n (e.x, e.act unused)
    const float * xf; int xf_stride;    // the experts' input as f32: token c at xf + c * xf_stride
    uint16_t * h; int h_stride;         // out: silu(gate) x up as f16 at xp_pos, row c * (topk + 1) + j
    int sh;                             // the shared expert's kind (XP_ROUTED: none)
};
struct XpDownArgs {
    ExpDownArgs e;                      // (e.act unused; e.cnt here: [E / 16] counters, 0 before and after)
    const uint16_t * h; int h_stride;
    int sh;
};

constexpr int kXpK = 256;               // values of K a stage
constexpr int kXpTile = 8;              // pairs a tile
constexpr int kXpCons = 4, kXpProd = 4; // warps
constexpr int kXpThreads = 32 * (kXpCons + kXpProd);
constexpr int kXpWBytes = 64 * 144;     // a stage's weights: 64 NVFP4 rows of 144 bytes (or 32 Q8_0 rows of 272)

// Half-size items (H; TIERLM_Q4X_EX_HALF=1): 32 weight rows an item (Q8_0: 16) in blocks of 2 + 2 warps, so a launch's work splits into twice as many
// pieces, over twice as many blocks where two fit an SM. Every output is made by the same operations in the same order: the same bits.
__device__ __host__ constexpr int xp_cons(bool H) { return H ? kXpCons / 2 : kXpCons; }
__device__ __host__ constexpr int xp_prod(bool H) { return H ? kXpProd / 2 : kXpProd; }
__device__ __host__ constexpr int xp_threads(bool H) { return 32 * (xp_cons(H) + xp_prod(H)); }
__device__ __host__ constexpr int xp_wbytes(bool H) { return H ? kXpWBytes / 2 : kXpWBytes; }

struct XpHdr { int kind, e, m, need; int row[kXpTile]; };       // an item's header, in its first stage
struct XpRec { XpHdr h; int tok[kXpTile]; };                    // what a producer warp looked up
static_assert(sizeof(XpHdr) == 48 && sizeof(XpRec) == 80, "16-byte pieces");

// GU: 4 stages, activations staged as f32 (16-value groups 80 bytes apart: 16 spare keep the lanes' loads in different
// banks) and rounded to f16 as they are read. Down: 2 stages (its K, 512, whole), f16.
#ifndef TLM_XPH_NS
#define TLM_XPH_NS 3            // (half-size gate/up: 3 stages, so that two blocks fit an SM)
#endif
template <bool GU, bool H = false> struct XpShape {
    static constexpr int NS = GU ? (H ? TLM_XPH_NS : 4) : 2;
    static constexpr int WB = xp_wbytes(H);
    static constexpr int APITCH = GU ? 16 * 80 + 64 : 2 * kXpK + 16;
    static constexpr int SLOT = WB + kXpTile * APITCH + (int) sizeof(XpHdr);
    static constexpr int SMEM = NS * SLOT + 16 * NS + xp_prod(H) * (int) sizeof(XpRec);
    static_assert(SLOT % 16 == 0 && SMEM <= 99 * 1024, "stages fit an SM's shared memory");
};
static constexpr size_t xp_gu_smem(bool H = false) { return (size_t) (H ? XpShape<true, true>::SMEM : XpShape<true>::SMEM); }
static constexpr size_t xp_down_smem(bool H = false) { return (size_t) (H ? XpShape<false, true>::SMEM : XpShape<false>::SMEM); }

// where value i of a row sits among the row's f16 numbers: word (i & 7) of its 16-value group, half (i >> 3) & 1
static __device__ __host__ __forceinline__ int xp_pos(int i) { return (i & ~15) + 2 * (i & 7) + ((i >> 3) & 1); }

// can the two launches take these weights? (tr: the routed gate / up and down type; ts: the shared expert's, if any)
static inline int xp_shared_kind(bool shared, int ts) { return !shared ? XP_ROUTED : ts == T_NVFP4 ? XP_SH_FP4 : ts == T_Q8_0 ? XP_SH_Q8 : XP_END; }
static inline bool xp_ok(int tr, int td, const XpGuArgs & g, const XpDownArgs & d) {
    auto al = [](const void * p, int64_t a, int64_t b) { return ((uintptr_t) p) % 16 == 0 && a % 16 == 0 && b % 16 == 0; };
    const int F = g.e.F, Fs = g.e.Fs ? g.e.Fs : F;
    if (tr != T_NVFP4 || td != T_NVFP4 || g.sh == XP_END || d.sh != g.sh) return false;
    if (!g.e.plan || !d.e.plan || d.e.F != F || d.e.Fs != g.e.Fs || g.e.nmax > kWinMax || g.e.nmax != d.e.nmax) return false;
    if (g.e.K <= 0 || F <= 0 || d.e.E <= 0 || g.e.K % kXpK || F % kXpK || Fs % kXpK || d.e.E % 64 || g.h_stride < (F > Fs ? F : Fs) || g.h_stride % 8 || g.xf_stride % 4) return false;
    if (g.e.g_row_bytes != g.e.K / 64 * 36 || g.e.u_row_bytes != g.e.g_row_bytes || d.e.row_bytes != F / 64 * 36) return false;
    if (!al(g.e.g, g.e.g_row_bytes, g.e.g_exp_bytes) || !al(g.e.u, g.e.u_row_bytes, g.e.u_exp_bytes) || !al(d.e.d, d.e.row_bytes, d.e.exp_bytes)) return false;
    if (g.sh != XP_ROUTED) {
        const int64_t gr = g.sh == XP_SH_FP4 ? g.e.K / 64 * 36 : g.e.K / 32 * 34, dr = g.sh == XP_SH_FP4 ? Fs / 64 * 36 : Fs / 32 * 34;
        if (g.e.sh_row_bytes != gr || d.e.sh_row_bytes != dr || !al(g.e.shg, gr, 0) || !al(g.e.shu, gr, 0) || !al(d.e.shd, dr, 0)) return false;
    }
    return true;
}
// items a tile: gate/up 32 + 32 rows (Q8_0: 16 + 16), down 64 rows (Q8_0: 32)
static __device__ __host__ __forceinline__ int xp_gu_items(int kind, int width, bool H = false) { return width / ((kind == XP_SH_Q8 ? 16 : 32) >> (H ? 1 : 0)); }
static __device__ __host__ __forceinline__ int xp_down_items(int kind, int E, bool H = false) { return E / ((kind == XP_SH_Q8 ? 32 : 64) >> (H ? 1 : 0)); }
// the most items a launch of width W can have (a tile holds at least one pair)
static inline int xp_max_items(int W, int topk, int sh, int per_routed, int per_shared) {
    return W * topk * per_routed + (sh != XP_ROUTED ? (W + kXpTile - 1) / kXpTile * per_shared : 0);
}
static inline int xp_gu_grid(const XpGuArgs & p, int fit, bool H = false) {
    const int it = xp_max_items(p.e.nmax, p.e.topk, p.sh, xp_gu_items(XP_ROUTED, p.e.F, H), xp_gu_items(p.sh, p.e.Fs ? p.e.Fs : p.e.F, H));
    return it < fit ? it : fit < 1 ? 1 : fit;
}
static inline int xp_down_grid(const XpDownArgs & p, int fit, bool H = false) {
    const int it = xp_max_items(p.e.nmax, p.e.topk, p.sh, xp_down_items(XP_ROUTED, p.e.E, H), xp_down_items(p.sh, p.e.E, H));
    return it < fit ? it : fit < 1 ? 1 : fit;
}

#if defined(TLM_HAS_XP)
// ---------------------------------------------------------------------------------------------------------------------
// The pipeline's primitives: a stage's copies and barriers, f16 pairs, the f16 tile product by fragments
#if defined(TLM_HOST_EMU)
// Emulated so that a wrong hand-over shows: a copy lands late (at some later wait of any thread, in random order between
// threads), an arrival queued behind a thread's copies counts only when they have landed, and a waiting thread yields.
struct XpEmu {
    struct Op { void * dst; const void * src; uint64_t * bar; };
    std::vector<std::vector<Op>> q;             // per thread, oldest first
    std::vector<size_t> at;
    size_t queued = 0;
    uint32_t rng = 1;
    long copies = 0, waits = 0, late = 0;       // (counters for the tests)
    long bytes = 0;
    uint32_t next() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
};
inline XpEmu & xp_emu() { static XpEmu e; return e; }
struct XpBar { uint32_t count : 12, pending : 12, phase : 8; uint32_t pad; };       // (a barrier's 8 bytes)
static inline void xp_emu_arrive(uint64_t * b) { XpBar & x = *(XpBar *) b; if (--x.pending == 0) { x.pending = x.count; ++x.phase; } }
static inline void xp_emu_pump(int k) {
    XpEmu & e = xp_emu();
    for (; k > 0 && e.queued; --k) {
        size_t t = e.next() % e.q.size();
        while (e.at[t] == e.q[t].size()) t = (t + 1) % e.q.size();
        const XpEmu::Op o = e.q[t][e.at[t]++];
        if (e.at[t] == e.q[t].size()) { e.q[t].clear(); e.at[t] = 0; }
        --e.queued;
        if (o.bar) xp_emu_arrive(o.bar);
        else std::memcpy(o.dst, o.src, 16);
    }
}
static inline void xp_emu_push(XpEmu::Op o) {
    XpEmu & e = xp_emu();
    const size_t t = (size_t) ::tlm_emu::S().cur;
    if (e.q.size() < (size_t) ::tlm_emu::S().nthreads) { e.q.resize((size_t) ::tlm_emu::S().nthreads); e.at.resize(e.q.size(), 0); }
    e.q[t].push_back(o);
    ++e.queued;
}
static inline void xp_bar_init(uint64_t * b, unsigned n) { XpBar x{}; x.count = n; x.pending = n; std::memcpy(b, &x, 8); }
static inline void xp_arrive(uint64_t * b) { xp_emu_arrive(b); }
static inline void xp_copy16(void * d, const void * s) { xp_emu_push({d, s, nullptr}); ++xp_emu().copies; xp_emu().bytes += 16; }
static inline void xp_copies_arrive(uint64_t * b) { xp_emu_push({nullptr, nullptr, b}); }
static inline void xp_wait(uint64_t * b, unsigned parity) {
    ++xp_emu().waits;
#if defined(TLM_XP_BREAK)                       // (tests: 1 the consumers don't wait for a stage's copies, 2 the producers don't wait for its release)
    if ((((const XpBar *) b)->count <= 4) == (TLM_XP_BREAK == 2)) return;
#endif
    for (long spin = 0;; ++spin) {
        if (((((const volatile XpBar *) b)->phase ^ 1u) & 1u) == parity) return;
        if (spin == 0) ++xp_emu().late;
        if (spin > 2000000) {
            const XpBar & x = *(const XpBar *) b;
            std::fprintf(stderr, "wexp_pipe: a barrier never completed (block %u, thread %d, %u of %u arrivals missing, phase %u, waiting for parity %u, %zu copies in flight)\n",
                         ::tlm_emu::S().bid.x, ::tlm_emu::S().cur, (unsigned) x.pending, (unsigned) x.count, (unsigned) x.phase, parity, xp_emu().queued);
            std::abort();
        }
        xp_emu_pump((int) (xp_emu().next() % 7));
        ::tlm_emu::yield_();
    }
}
static inline uint32_t xp_prmt(uint32_t a, uint32_t b, uint32_t sel) {        // prmt.b32 (default mode)
    const uint64_t v = (uint64_t) a | ((uint64_t) b << 32);
    uint32_t r = 0;
    for (int k = 0; k < 4; ++k) {
        const uint32_t s = (sel >> (4 * k)) & 0xfu, by = (uint32_t) (v >> (8 * (s & 7u))) & 0xffu;
        r |= (s & 8u ? (by & 0x80u ? 0xffu : 0u) : by) << (8 * k);
    }
    return r;
}
static inline float xp_i2f(int i) { float f; std::memcpy(&f, &i, 4); return f; }
static inline uint32_t xp_pack(float lo, float hi) { return (uint32_t) f2h_bits(lo) | ((uint32_t) f2h_bits(hi) << 16); }
static inline uint32_t xp_hmul2(uint32_t a, uint32_t b) {
    return xp_pack(tlm_mmh_h2f((uint16_t) a) * tlm_mmh_h2f((uint16_t) b), tlm_mmh_h2f((uint16_t) (a >> 16)) * tlm_mmh_h2f((uint16_t) (b >> 16)));
}
static inline uint32_t xp_hadd2(uint32_t a, uint32_t b) {
    return xp_pack(tlm_mmh_h2f((uint16_t) a) + tlm_mmh_h2f((uint16_t) b), tlm_mmh_h2f((uint16_t) (a >> 16)) + tlm_mmh_h2f((uint16_t) (b >> 16)));
}
// one mma.sync m16n8k16 from the 32 lanes' own fragments (the PTX layout: gpu.h's tlm_mmh_load_a / _b)
static inline void xp_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    struct Fr { uint32_t a[4], b[2]; };
    static Fr fr[1024];
    const int me = ::tlm_emu::S().cur, w0 = me & ~31, g = (me & 31) >> 2, c = me & 3;
    fr[me] = {{a0, a1, a2, a3}, {b0, b1}};
    ::tlm_emu::warp_sync();
    for (int r = 0; r < 2; ++r)
        for (int n = 0; n < 2; ++n) {
            float s = d[2 * r + n];
            for (int k = 0; k < 16; ++k) {
                const int kc = (k & 7) >> 1, hi = k >> 3;       // the lane of the quad, and which of its words
                const uint32_t aw = fr[w0 + 4 * g + kc].a[2 * hi + r], bw = fr[w0 + 4 * (2 * c + n) + kc].b[hi];
                s = std::fma(tlm_mmh_h2f((uint16_t) (aw >> (16 * (k & 1)))), tlm_mmh_h2f((uint16_t) (bw >> (16 * (k & 1)))), s);
            }
            d[2 * r + n] = s;
        }
    ::tlm_emu::warp_sync();
}
#else
static __device__ __forceinline__ unsigned xp_sm(const void * p) { return (unsigned) __cvta_generic_to_shared(p); }
static __device__ __forceinline__ void xp_bar_init(uint64_t * b, unsigned n) { tlm_mbar_init(b, n); }
static __device__ __forceinline__ void xp_arrive(uint64_t * b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(xp_sm(b)) : "memory");
}
static __device__ __forceinline__ void xp_copy16(void * d, const void * s) { tlm_cp_async16(d, s); }
// one arrival, made by the hardware once every cp.async this thread has issued is in shared memory. (.noinc: these
// arrivals are part of the count the barrier was made with.)
static __device__ __forceinline__ void xp_copies_arrive(uint64_t * b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(xp_sm(b)) : "memory");
}
static __device__ __forceinline__ bool xp_try_wait(uint64_t * b, unsigned parity) {
    unsigned ok;                                                // (sleeps up to the hint, 1 ms, instead of spinning)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(ok) : "r"(xp_sm(b)), "r"(parity), "r"(1000000u) : "memory");
    return ok != 0;
}
// Wait until the barrier's phase of this parity is complete. Both sides walk the same items and stages, so every wait is
// matched by arrivals already issued or about to be (the hand-over is argued in xp_produce). Should that ever be wrong,
// 1.5 s without the phase ends the launch with an error the engine reports, instead of a hung card.
static __device__ __forceinline__ void xp_wait(uint64_t * b, unsigned parity) {
    if (xp_try_wait(b, parity)) return;
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (!xp_try_wait(b, parity)) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > 1500000000ull) __trap();
    }
}
static __device__ __forceinline__ uint32_t xp_prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
static __device__ __forceinline__ float xp_i2f(int i) { return __int_as_float(i); }
static __device__ __forceinline__ uint32_t xp_h2u(__half2 h) { return *(const uint32_t *) &h; }
static __device__ __forceinline__ __half2 xp_u2h(uint32_t u) { return *(const __half2 *) &u; }
static __device__ __forceinline__ uint32_t xp_pack(float lo, float hi) { return xp_h2u(__floats2half2_rn(lo, hi)); }
static __device__ __forceinline__ uint32_t xp_hmul2(uint32_t a, uint32_t b) { return xp_h2u(__hmul2(xp_u2h(a), xp_u2h(b))); }
static __device__ __forceinline__ uint32_t xp_hadd2(uint32_t a, uint32_t b) { return xp_h2u(__hadd2(xp_u2h(a), xp_u2h(b))); }
static __device__ __forceinline__ void xp_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Decoding into A fragments

// 4 code bytes (values j and j + 8 in byte j's low and high nibble) -> 4 f16 pairs of the E2M1 values, exact
static __device__ __forceinline__ void xp_fp4_4(uint32_t w, uint32_t * p) {
#if defined(TLM_XP_CVT)
    asm("{\n .reg .b8 c0, c1, c2, c3;\n mov.b32 {c0, c1, c2, c3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, c0;\n cvt.rn.f16x2.e2m1x2 %1, c1;\n cvt.rn.f16x2.e2m1x2 %2, c2;\n cvt.rn.f16x2.e2m1x2 %3, c3;\n}"
        : "=r"(p[0]), "=r"(p[1]), "=r"(p[2]), "=r"(p[3]) : "r"(w));
#else
    // The f16 of 0, .5, 1, 1.5, 2, 3, 4, 6 has a zero low byte: the high byte comes from an 8-entry table (prmt), the
    // sign from the nibble's top bit.
    const uint32_t up = w << 4;
#pragma unroll
    for (int h = 0; h < 2; ++h) {                               // bytes 2h, 2h + 1
        const uint32_t mag = xp_prmt(0x3E3C3800u, 0x46444240u, (h ? w >> 16 : w) & 0x7777u);
        const uint32_t sg = xp_prmt(up, w, h ? 0x7362u : 0x5140u);      // each byte's top nibble: values 2h, 2h + 8, 2h + 1, 2h + 9
        const uint32_t hb = mag | (sg & 0x80808080u);
        p[2 * h] = xp_prmt(hb, 0u, 0x1404u);
        p[2 * h + 1] = xp_prmt(hb, 0u, 0x3424u);
    }
#endif
}
// NVFP4's UE4M3 scale in both halves of an f16 pair, exact; 0x7f reads as 0, bit 7 otherwise ignored (quant.h). The byte's 7 bits
// placed at an f16's exponent and mantissa are the scale x 2^-8 (subnormals included), so one product by 256 makes it.
// (Integer steps instead of the e4m3 conversion: the same count, and every target has them.)
static __device__ __forceinline__ uint32_t xp_fp4_scale(uint32_t b) {
    b = b == 0x7fu ? 0u : b & 0x7fu;
    return xp_hmul2(b * 0x00800080u, 0x5C005C00u);
}
// lane c's 8 words of one 64-value NVFP4 block (36 bytes: 4 scales, 4 x 8 code bytes)
static __device__ __forceinline__ void xp_fp4_words(const uint8_t * blk, int c, uint32_t (&p)[8]) {
    const uint32_t s = xp_fp4_scale(blk[c]);
    xp_fp4_4(*(const uint32_t *) (blk + 4 + 8 * c), p);
    xp_fp4_4(*(const uint32_t *) (blk + 8 + 8 * c), p + 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] = xp_hmul2(p[j], s);
}
// 4 + 4 int8 codes -> 4 f16 pairs (lo[j], hi[j]), exact: 0x6600 + u is 1536 + u in f16 for u < 512
static __device__ __forceinline__ void xp_q8_4(uint32_t lo, uint32_t hi, uint32_t (&p)[4]) {
    lo ^= 0x80808080u; hi ^= 0x80808080u;                       // code + 128
    const uint32_t a = xp_prmt(lo, hi, 0x5140u), b = xp_prmt(lo, hi, 0x7362u);
    p[0] = xp_prmt(a, 0x66666666u, 0x4140u); p[1] = xp_prmt(a, 0x66666666u, 0x4342u);
    p[2] = xp_prmt(b, 0x66666666u, 0x4140u); p[3] = xp_prmt(b, 0x66666666u, 0x4342u);
#pragma unroll
    for (int j = 0; j < 4; ++j) p[j] = xp_hadd2(p[j], 0xE680E680u);     // - 1664
}
// words j0 .. j0 + 3 (j0 = 0 or 4) of a staged activation row's 16-value group
template <bool GU>
static __device__ __forceinline__ void xp_act_words(const uint8_t * row, int grp, int j0, uint32_t * b) {
    if constexpr (GU) {
        const int4 lo = *(const int4 *) (row + grp * 80 + 4 * j0), hi = *(const int4 *) (row + grp * 80 + 32 + 4 * j0);
        b[0] = xp_pack(xp_i2f(lo.x), xp_i2f(hi.x)); b[1] = xp_pack(xp_i2f(lo.y), xp_i2f(hi.y));
        b[2] = xp_pack(xp_i2f(lo.z), xp_i2f(hi.z)); b[3] = xp_pack(xp_i2f(lo.w), xp_i2f(hi.w));
    } else {
        const int4 v = *(const int4 *) (row + grp * 32 + 4 * j0);
        b[0] = (uint32_t) v.x; b[1] = (uint32_t) v.y; b[2] = (uint32_t) v.z; b[3] = (uint32_t) v.w;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// A consumer warp's products of one stage. A rows g and g + 8 are stage rows ra and rb.
template <bool GU, bool H>
static __device__ __forceinline__ void xp_mul_fp4(const uint8_t * st, int ra, int rb, float (&acc)[4][4]) {
    const int g = tlm_lane() >> 2, c = tlm_lane() & 3;
    const uint8_t * a = st + xp_wbytes(H) + g * XpShape<GU>::APITCH;
#pragma unroll
    for (int u = 0; u < kXpK / 64; ++u) {
        uint32_t wa[8], wb[8], b[8];
        xp_fp4_words(st + ra * 144 + 36 * u, c, wa);
        xp_fp4_words(st + rb * 144 + 36 * u, c, wb);
        xp_act_words<GU>(a, 4 * u + c, 0, b);
        xp_act_words<GU>(a, 4 * u + c, 4, b + 4);
#pragma unroll
        for (int m = 0; m < 4; ++m) xp_mma(acc[m], wa[2 * m], wb[2 * m], wa[2 * m + 1], wb[2 * m + 1], b[2 * m], b[2 * m + 1]);
    }
}
// Q8_0: a k16 product has to stay inside one 32-value block (one scale), so lane c takes words 4 (c & 1) .. + 3 of the
// block's group c >> 1: 2 products a block, each scaled into its chain (4 chains: 2 blocks x 2 products of every 64).
template <bool GU, bool H>
static __device__ __forceinline__ void xp_mul_q8(const uint8_t * st, int ra, int rb, float (&acc)[4][4]) {
    const int g = tlm_lane() >> 2, c = tlm_lane() & 3;
    const uint8_t * a = st + xp_wbytes(H) + g * XpShape<GU>::APITCH;
    const int at = 2 + 16 * (c >> 1) + 4 * (c & 1);
#pragma unroll
    for (int u = 0; u < kXpK / 32; ++u) {
        const uint8_t * ba = st + ra * 272 + 34 * u, * bb = st + rb * 272 + 34 * u;
        const float da = h2f_d(ld16(ba)), db = h2f_d(ld16(bb));
        uint32_t wa[4], wb[4], b[4];
        // (block u's codes start on a 4-byte boundary when u is odd)
        if (u & 1) { xp_q8_4(*(const uint32_t *) (ba + at), *(const uint32_t *) (ba + at + 8), wa); xp_q8_4(*(const uint32_t *) (bb + at), *(const uint32_t *) (bb + at + 8), wb); }
        else       { xp_q8_4(ld32a2(ba + at), ld32a2(ba + at + 8), wa); xp_q8_4(ld32a2(bb + at), ld32a2(bb + at + 8), wb); }
        xp_act_words<GU>(a, 2 * u + (c >> 1), 4 * (c & 1), b);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            xp_mma(s, wa[2 * m], wb[2 * m], wa[2 * m + 1], wb[2 * m + 1], b[2 * m], b[2 * m + 1]);
            float (&t)[4] = acc[2 * (u & 1) + m];
            t[0] = tlm_fma(da, s[0], t[0]); t[1] = tlm_fma(da, s[1], t[1]);
            t[2] = tlm_fma(db, s[2], t[2]); t[3] = tlm_fma(db, s[3], t[3]);
        }
    }
}
static __device__ __forceinline__ float xp_sum(const float (&a)[4][4], int i) { return (a[0][i] + a[1][i]) + (a[2][i] + a[3][i]); }

// ---------------------------------------------------------------------------------------------------------------------
// Items

// the walk's numbers, the same for every thread: shared items first, then the routed tiles' items
struct XpWalk {
    const int * plan;
    int topk, n, sh;
    int sh_per, sh_items;               // items a shared tile, and of all shared tiles
    int per;                            // items a routed tile
    int k_routed, k_shared;             // stages an item
};
template <bool H>
static __device__ __forceinline__ XpWalk xp_walk(const XpGuArgs & p) {
    XpWalk w;
    const int n = win_n(p.e.n_dev);
    w.plan = p.e.plan; w.topk = p.e.topk; w.n = n < p.e.nmax ? n : p.e.nmax; w.sh = p.sh;
    w.sh_per = xp_gu_items(p.sh, p.e.Fs ? p.e.Fs : p.e.F, H);
    w.sh_items = p.sh != XP_ROUTED ? (w.n + kXpTile - 1) / kXpTile * w.sh_per : 0;
    w.per = xp_gu_items(XP_ROUTED, p.e.F, H);
    w.k_routed = w.k_shared = p.e.K / kXpK;
    return w;
}
template <bool H>
static __device__ __forceinline__ XpWalk xp_walk(const XpDownArgs & p) {
    XpWalk w;
    const int n = win_n(p.e.n_dev);
    w.plan = p.e.plan; w.topk = p.e.topk; w.n = n < p.e.nmax ? n : p.e.nmax; w.sh = p.sh;
    w.sh_per = xp_down_items(p.sh, p.e.E, H);
    w.sh_items = p.sh != XP_ROUTED ? (w.n + kXpTile - 1) / kXpTile * w.sh_per : 0;
    w.per = xp_down_items(XP_ROUTED, p.e.E, H);
    w.k_routed = p.e.F / kXpK; w.k_shared = (p.e.Fs ? p.e.Fs : p.e.F) / kXpK;
    return w;
}
// Item `item`'s record, by one warp. A window of up to 8 tokens has one tile a group (a token names an expert once), so
// tile t is the plan's group t and one load round reads it; wider windows find the tile with a prefix sum over the
// groups' sizes. need: the tiles that add to each output row (what the combine's counters count to).
static __device__ __forceinline__ void xp_lookup(const XpWalk & w, int item, XpRec & r) {
    const int lane = tlm_lane();
    tlm_warp_barrier();                                         // (the lanes finish an item apart: all are done with the last record)
    int grp = -1, first = 0, tiles = w.plan[0];
    if (tiles > w.n * w.topk) tiles = w.n * w.topk;             // (never, with a plan for this window: keeps the walk finite)
    const int want = item < w.sh_items ? -1 : (item - w.sh_items) / w.per;
    if (w.n <= kXpTile) {
        if (want < tiles) grp = want;                           // (-1 for a shared item)
    } else {
        const int ng = tiles;
        int before = 0;
        for (int g0 = 0; g0 < ng; g0 += TLM_WS) {
            const int g = g0 + lane;
            const int nt = g < ng ? (w.plan[1 + (size_t) g * kPlanInts + 1] + kXpTile - 1) / kXpTile : 0;
            int inc = nt;                                       // inclusive prefix sum over the lanes
#pragma unroll
            for (int o = 1; o < TLM_WS; o <<= 1) {
                const int v = tlm_shfl(inc, lane >= o ? lane - o : 0);
                if (lane >= o) inc += v;
            }
            const int ex = before + inc - nt;
            const uint64_t hit = tlm_ballot(want >= ex && want < ex + nt);
            if (hit) {
                const int src = exp_popc((hit & (~hit + 1)) - 1);
                grp = g0 + src;
                first = (want - tlm_shfl(ex, src)) * kXpTile;
            }
            before += tlm_shfl(inc, TLM_WS - 1);
        }
        tiles = before;
    }
    int kind = XP_ROUTED, e = -1, m = 0;
    if (want < 0) {                                             // the shared expert: tokens 8 u .. in order, pick topk
        const int t = item / w.sh_per * kXpTile + lane;
        kind = w.sh;
        m = w.n - (t - lane) < kXpTile ? w.n - (t - lane) : kXpTile;
        if (lane < kXpTile) { r.tok[lane] = t; r.h.row[lane] = t * (w.topk + 1) + w.topk; }
    } else if (grp < 0) kind = XP_END;                          // past the call's items
    else {
        const int * g = w.plan + 1 + (size_t) grp * kPlanInts;
        const int i = lane & 7, q = lane >> 3;                  // lanes 0..7: tokens, 8..15: picks, 16, 17: expert, count
        const int v = q == 0 ? g[2 + first + i] : q == 1 ? g[2 + kWinMax + first + i] : g[i & 1];
        const int j = tlm_shfl(v, i + 8);
        e = tlm_shfl(v, 16);
        m = tlm_shfl(v, 17) - first;
        if (m > kXpTile) m = kXpTile;
        if (lane < kXpTile) { r.tok[lane] = v; r.h.row[lane] = v * (w.topk + 1) + j; }      // (lanes >= m: unused)
    }
    if (lane == 0) { r.h.kind = kind; r.h.e = e; r.h.m = m; r.h.need = tiles + (w.sh != XP_ROUTED ? (w.n + kXpTile - 1) / kXpTile : 0); }
    tlm_warp_barrier();
}
// an item's weight rows: stage rows 0 .. half - 1 from a, the rest from b; `piece` 16-byte pieces a row a stage
struct XpRows { const uint8_t * a, * b; int64_t rb; int rows, half, piece; };
template <bool H>
static __device__ __forceinline__ XpRows xp_rows(const XpGuArgs & p, int kind, int e, int blk) {
    XpRows r;
    const bool q8 = kind == XP_SH_Q8;
    r.half = (q8 ? 16 : 32) >> (H ? 1 : 0); r.rows = 2 * r.half; r.piece = q8 ? 17 : 9;
    r.rb = kind == XP_ROUTED ? p.e.g_row_bytes : p.e.sh_row_bytes;
    const int64_t at = (int64_t) blk * r.half * r.rb;
    r.a = (kind == XP_ROUTED ? p.e.g + (int64_t) e * p.e.g_exp_bytes : p.e.shg) + at;
    r.b = (kind == XP_ROUTED ? p.e.u + (int64_t) e * p.e.u_exp_bytes : p.e.shu) + at;
    return r;
}
template <bool H>
static __device__ __forceinline__ XpRows xp_rows(const XpDownArgs & p, int kind, int e, int blk) {
    XpRows r;
    const bool q8 = kind == XP_SH_Q8;
    r.rows = r.half = (q8 ? 32 : 64) >> (H ? 1 : 0); r.piece = q8 ? 17 : 9;
    r.rb = kind == XP_ROUTED ? p.e.row_bytes : p.e.sh_row_bytes;
    r.a = r.b = (kind == XP_ROUTED ? p.e.d + (int64_t) e * p.e.exp_bytes : p.e.shd) + (int64_t) blk * r.rows * r.rb;
    return r;
}
// piece q of every row into a stage, split over the producer lanes (pid: 0 .. 32 kXpProd - 1)
template <bool H>
static __device__ __forceinline__ void xp_load_weights(uint8_t * st, const XpRows & r, int q, int pid) {
    for (int id = pid; id < r.rows * r.piece; id += 32 * xp_prod(H)) {
        const int row = id / r.piece, pc = id - row * r.piece;
        const uint8_t * src = row < r.half ? r.a + row * r.rb : r.b + (row - r.half) * r.rb;
        xp_copy16(st + 16 * id, src + 16 * ((int64_t) q * r.piece + pc));
    }
}
template <bool H>
static __device__ __forceinline__ void xp_load_acts(const XpGuArgs & p, uint8_t * st, const XpRec & r, int m, int q, int pid) {
    constexpr int PC = kXpK / 4;                                // f32: 4 values a piece, 4 pieces a group
    for (int id = pid; id < m * PC; id += 32 * xp_prod(H)) {
        const int t = id / PC, pc = id % PC;
        xp_copy16(st + xp_wbytes(H) + t * XpShape<true>::APITCH + (pc >> 2) * 80 + 16 * (pc & 3), p.xf + (size_t) r.tok[t] * p.xf_stride + q * kXpK + 4 * pc);
    }
}
template <bool H>
static __device__ __forceinline__ void xp_load_acts(const XpDownArgs & p, uint8_t * st, const XpRec & r, int m, int q, int pid) {
    constexpr int PC = kXpK / 8;
    for (int id = pid; id < m * PC; id += 32 * xp_prod(H)) {
        const int t = id / PC, pc = id % PC;
        xp_copy16(st + xp_wbytes(H) + t * XpShape<false>::APITCH + 16 * pc, p.h + (size_t) r.h.row[t] * p.h_stride + q * kXpK + 8 * pc);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The producer warps.
//
// The hand-over. Stage s has two barriers. `full` counts 32 kXpProd + 1 arrivals: one per producer lane, made once that
// lane's copies have landed, and one by the lane that wrote the header. `empty` counts kXpCons, one a consumer warp after
// its last read. Producers and consumers visit the same sequence of (item, stage) pairs, stages in ring order, and flip
// their parity each lap; a producer lane arrives on `full` exactly once a visit, a consumer warp on `empty` exactly once
// a visit. So visit v of a stage waits on `full` phase v (completed by visit v's producers, who wait for nothing but
// `empty` phase v - 1) and `empty` phase v - 1 (completed by visit v - 1's consumers, who wait for nothing but `full`
// phase v - 1): each wait depends on strictly earlier visits, down to visit 0, which waits for nothing (a barrier starts
// as if the phase before its first were complete). The end mark is one more visit, after which the consumers leave
// without arriving, and nobody waits for them. The lookup that decides the items is made by each producer warp alone from
// the same constant plan, so the four agree; the consumers take it from the header.
template <bool GU, bool H, class P>
static __device__ __forceinline__ void xp_produce(const P & p, const XpWalk & w, uint8_t * sm, uint64_t * full, uint64_t * empty, XpRec * recs) {
    typedef XpShape<GU, H> S;
    const int pid = (int) threadIdx.x - 32 * xp_cons(H), lane = tlm_lane();
    XpRec & r = recs[pid >> 5];
    int item = (int) blockIdx.x, s = 0;
    unsigned ph = 0;
    bool early = false, waited = false;
    // Weights never change, so the first item's stages are filled before the wait for the launch in front. Down knows
    // its items (the plan was made before gate/up); gate/up doesn't yet, except for the shared expert's.
    if (GU) {
        if (item < w.sh_items) {
            const XpRows rows = xp_rows<H>(p, w.sh, -1, item % w.sh_per);
            for (int q = 0; q < S::NS && q < w.k_shared; ++q) xp_load_weights<H>(sm + q * S::SLOT, rows, q, pid);
            early = true;
        }
        tlm_pdl_wait();
        waited = true;
    }
    for (;; item += (int) gridDim.x) {
        xp_lookup(w, item, r);
        const int kind = r.h.kind, m = r.h.m;
        if (kind == XP_END) break;
        const int nk = kind == XP_ROUTED ? w.k_routed : w.k_shared;
        const XpRows rows = xp_rows<H>(p, kind, r.h.e, kind == XP_ROUTED ? (item - w.sh_items) % w.per : item % w.sh_per);
        if (!waited) {
            for (int q = 0; q < S::NS && q < nk; ++q) xp_load_weights<H>(sm + q * S::SLOT, rows, q, pid);
            early = true;
            tlm_pdl_wait();                                     // (now the activations)
            waited = true;
        }
        for (int q = 0; q < nk; ++q) {
            uint8_t * st = sm + s * S::SLOT;
            xp_wait(empty + s, ph ^ 1u);
            if (pid == 0) {
                if (q == 0) {
                    const int4 * from = (const int4 *) &r.h;
                    int4 * to = (int4 *) (st + S::WB + kXpTile * S::APITCH);
                    to[0] = from[0]; to[1] = from[1]; to[2] = from[2];
                }
                xp_arrive(full + s);
            }
            if (!early || q >= S::NS) xp_load_weights<H>(st, rows, q, pid);
            xp_load_acts<H>(p, st, r, m, q, pid);
            xp_copies_arrive(full + s);
            if (++s == S::NS) { s = 0; ph ^= 1u; }
        }
        early = false;
    }
    if (!waited) tlm_pdl_wait();                                // (a block with no item: the launch still ends after the one in front)
    xp_wait(empty + s, ph ^ 1u);
    if (pid == 0) {
        *(int *) (sm + s * S::SLOT + S::WB + kXpTile * S::APITCH) = XP_END;
        xp_arrive(full + s);
    }
    xp_copies_arrive(full + s);
    (void) lane;
}

// 16 output rows of one tile are in yd: count them; the warp that brings a span to its last tile adds the span up for every
// token, in pick order (exp_down_finish's sums), into the copies or y. Nobody waits: the last to arrive does the work.
static __device__ __forceinline__ void xp_combine(const ExpDownArgs & p, int span, int need, int n) {
    if (p.no_combine) return;
    const int lane = tlm_lane();
    __threadfence();                                            // (every lane: its yd rows are out before the count)
    tlm_warp_barrier();
    int last = 0;
    if (lane == 0) {
        last = atomicAdd(p.cnt + span, 1) == need - 1;
        if (last) p.cnt[span] = 0;
    }
    last = tlm_shfl(last, 0);
    if (!last) return;
    __threadfence();
    const volatile float * yd = p.yd;                           // (other blocks' rows: past the L1)
    for (int i = lane; i < 16 * n; i += TLM_WS) {
        const int c = i / 16, r = 16 * span + i % 16;
        const size_t at = (size_t) c * (p.topk + 1) * p.E + r;
        float s = 0.0f;
        constexpr int GJ = 8, GK = 4;
        if (p.group && p.topk <= GJ && p.X && p.inj && p.HC <= GK) {        // (one wait for the lot; the same sums in the same order)
            float * x = p.X + (size_t) c * p.X_stride + r;
            const float * wj = p.wsel + (size_t) c * p.topk, * ij = p.inj + (size_t) c * p.inj_stride;
            float yv[GJ], wv[GJ], xv[GK], iv[GK], sh = 0.0f, sg = 1.0f;
#pragma unroll
            for (int j = 0; j < GJ; ++j) { yv[j] = j < p.topk ? yd[at + (size_t) j * p.E] : 0.0f; wv[j] = j < p.topk ? wj[j] : 0.0f; }
            if (p.shd) { sh = yd[at + (size_t) p.topk * p.E]; if (p.sg) sg = p.sg[c]; }
#pragma unroll
            for (int k = 0; k < GK; ++k) { xv[k] = k < p.HC ? x[(size_t) k * p.E] : 0.0f; iv[k] = k < p.HC ? ij[k] : 0.0f; }
#pragma unroll
            for (int j = 0; j < GJ; ++j) if (j < p.topk) s = tlm_fma(wv[j], yv[j], s);
            if (p.shd) s = tlm_fma(p.sg ? k_sigm(sg) : 1.0f, sh, s);
#pragma unroll
            for (int k = 0; k < GK; ++k) if (k < p.HC) x[(size_t) k * p.E] = xv[k] + s * iv[k];
            continue;
        }
        for (int j = 0; j < p.topk; ++j) s = tlm_fma(p.wsel[(size_t) c * p.topk + j], yd[at + (size_t) j * p.E], s);
        if (p.shd) s = tlm_fma(p.sg ? k_sigm(p.sg[c]) : 1.0f, yd[at + (size_t) p.topk * p.E], s);
        if (p.X)
            for (int k = 0; k < p.HC; ++k) p.X[(size_t) c * p.X_stride + (size_t) k * p.E + r] += p.inj ? s * p.inj[(size_t) c * p.inj_stride + k] : s;
        else p.y[(size_t) c * p.y_stride + r] = s;
    }
}

// what a consumer lane does with its sums. d: {row ra, tokens 2c, 2c + 1}, {row rb, the same}
template <bool H>
static __device__ __forceinline__ void xp_store(const XpGuArgs & p, const XpWalk &, int kind, int e, int m, int, const int * row, int blk, int w, const float * d) {
    const int g = tlm_lane() >> 2, c = tlm_lane() & 3;
    const float sg = kind != XP_ROUTED ? p.e.sh_sc_g : p.e.sc_g ? p.e.sc_g[e] : 1.0f;
    const float su = kind != XP_ROUTED ? p.e.sh_sc_u : p.e.sc_u ? p.e.sc_u[e] : 1.0f;
    const int at = xp_pos(blk * ((kind == XP_SH_Q8 ? 16 : 32) >> (H ? 1 : 0)) + 8 * w + g);
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (2 * c + i < m) p.h[(size_t) row[i] * p.h_stride + at] = (uint16_t) xp_pack(k_swiglu(d[i] * sg, d[2 + i] * su, kind != XP_ROUTED ? p.e.clamp_s : p.e.clamp), 0.0f);
}
template <bool H>
static __device__ __forceinline__ void xp_store(const XpDownArgs & p, const XpWalk & wk, int kind, int e, int m, int need, const int * row, int blk, int w, const float * d) {
    const int g = tlm_lane() >> 2, c = tlm_lane() & 3;
    const float sc = kind != XP_ROUTED ? p.e.sh_sc : p.e.sc ? p.e.sc[e] : 1.0f;
    const int r0 = blk * ((kind == XP_SH_Q8 ? 32 : 64) >> (H ? 1 : 0)) + 16 * w;
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (2 * c + i < m) {
            float * y = p.e.yd + (size_t) row[i] * p.e.E + r0 + 2 * g;
            y[0] = d[i] * sc; y[1] = d[2 + i] * sc;
        }
    xp_combine(p.e, r0 / 16, need, wk.n);
}

// the consumer warps: each item's header, its products stage by stage, its outputs
template <bool GU, bool H, class P>
static __device__ __forceinline__ void xp_consume(const P & p, const XpWalk & wk, uint8_t * sm, uint64_t * full, uint64_t * empty) {
    typedef XpShape<GU, H> S;
    const int lane = tlm_lane(), w = (int) threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    int s = 0;
    unsigned ph = 0;
    for (int item = (int) blockIdx.x;; item += (int) gridDim.x) {
        xp_wait(full + s, ph);
        const XpHdr * hd = (const XpHdr *) (sm + s * S::SLOT + S::WB + kXpTile * S::APITCH);
        const int kind = hd->kind;
        if (kind == XP_END) break;
        const int e = hd->e, m = hd->m, need = hd->need;
        const int row[2] = {hd->row[2 * c], hd->row[2 * c + 1]};
        const int nk = kind == XP_ROUTED ? wk.k_routed : wk.k_shared;
        const int blk = kind == XP_ROUTED ? (item - wk.sh_items) % wk.per : item % wk.sh_per;
        const bool q8 = kind == XP_SH_Q8, mine = !q8 || w < xp_cons(H) / 2;  // (a Q8_0 item has half the rows: half the warps' worth)
        const int half = (q8 ? 16 : 32) >> (H ? 1 : 0);
        const int ra = GU ? 8 * w + g : 16 * w + 2 * g, rb = GU ? half + ra : ra + 1;
        float acc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[i][0] = 0.0f; acc[i][1] = 0.0f; acc[i][2] = 0.0f; acc[i][3] = 0.0f; }
#pragma unroll 1
        for (int q = 0; q < nk; ++q) {
            xp_wait(full + s, ph);                              // (q = 0: again, at once)
            const uint8_t * st = sm + s * S::SLOT;
            if (q8) { if (mine) xp_mul_q8<GU, H>(st, ra, rb, acc); }
            else xp_mul_fp4<GU, H>(st, ra, rb, acc);
            tlm_warp_barrier();                                 // (every lane's reads are done)
            if (lane == 0) xp_arrive(empty + s);
            if (++s == S::NS) { s = 0; ph ^= 1u; }
        }
        if (mine) {
            const float d[4] = {xp_sum(acc, 0), xp_sum(acc, 1), xp_sum(acc, 2), xp_sum(acc, 3)};
            xp_store<H>(p, wk, kind, e, m, need, row, blk, w, d);
        }
    }
}

template <bool GU, bool H, class P>
static __device__ __forceinline__ void xp_block(const P & p) {
    typedef XpShape<GU, H> S;
    TLM_DYN_SMEM(uint8_t, sm);
    uint64_t * full = (uint64_t *) (sm + S::NS * S::SLOT), * empty = full + S::NS;
    XpRec * recs = (XpRec *) (sm + S::NS * S::SLOT + 16 * S::NS);
    if (threadIdx.x == 0)
        for (int s = 0; s < S::NS; ++s) {
            xp_bar_init(full + s, 32 * xp_prod(H) + 1);
            xp_bar_init(empty + s, xp_cons(H));
        }
    __syncthreads();
    // (the window's width and the shared expert's items don't come from the launch in front; the plan does for gate/up)
    const XpWalk w = xp_walk<H>(p);
    if ((int) threadIdx.x >= 32 * xp_cons(H)) { xp_produce<GU, H>(p, w, sm, full, empty, recs); return; }
    tlm_pdl_wait();                                             // (before any write)
    tlm_pdl_trigger();                                          // the next launch may take free slots and start its own weights
    xp_consume<GU, H>(p, w, sm, full, empty);
}
#endif // TLM_HAS_XP

// grids: xp_gu_grid / xp_down_grid (persistent: any size gives the same results); kXpThreads threads; dynamic shared
// memory xp_gu_smem() (80 KB: past the 48 KB default, the caller raises the kernel's limit) and xp_down_smem()
__global__ void TLM_LB1(256) k_xp_gate_up(const XpGuArgs p) {
#if defined(TLM_HAS_XP)
    xp_block<true, false>(p);
#endif
}
#if defined(TLM_HIP) || defined(TLM_HOST_EMU)
__global__ void __launch_bounds__(256) k_xp_down(const XpDownArgs p) {
#else
__global__ void __launch_bounds__(256, 2) k_xp_down(const XpDownArgs p) {
#endif
#if defined(TLM_HAS_XP)
    xp_block<false, false>(p);
#endif
}
// the same two with half-size items: xp_gu_grid / xp_down_grid / the memory with H, xp_threads(true) threads
__global__ void TLM_LB1(128) k_xp_gate_up_h(const XpGuArgs p) {
#if defined(TLM_HAS_XP)
    xp_block<true, true>(p);
#endif
}
__global__ void __launch_bounds__(128) k_xp_down_h(const XpDownArgs p) {
#if defined(TLM_HAS_XP)
    xp_block<false, true>(p);
#endif
}

#if defined(TLM_HOST_EMU)
static inline void xp_emu_run(const XpGuArgs & g, const XpDownArgs & d, int fit_g, int fit_d) {
    ::tlm_emu::launch(::tlm_emu::dim((unsigned) xp_gu_grid(g, fit_g)), ::tlm_emu::dim(kXpThreads), xp_gu_smem(), [&] { k_xp_gate_up(g); });
    ::tlm_emu::launch(::tlm_emu::dim((unsigned) xp_down_grid(d, fit_d)), ::tlm_emu::dim(kXpThreads), xp_down_smem(), [&] { k_xp_down(d); });
}
#endif

} // namespace tlm
