// tierlm engine, kernel library: the sampler and the accept step on the card (compartment 6, N3).
//
// Matches the host sampler (src/sampler.h / src/sampler.cpp: sample, distribution, accept_by_match, accept_by_ratio)
// token for token for the same logits, settings and generator state, and leaves the generator in the same state.
// The contract is engine/include/tlm/sampler.h; the structs below mirror its types field for field (tests/sampler_emu.cpp
// checks the layouts) so this header needs nothing but gpu.h.
//
// Three kernels, all rows of a window at once:
//   select   grid (chunks of 4096 tokens, rows): bans and penalties applied to the chunk in shared memory, then the
//            chunk's best `keep` tokens by the host's order (higher logit first, equal logits: lower id first). Each
//            token is one 64-bit value, (order key of the float) << 32 | (0xffffffff - id), so the order is plain
//            unsigned order and every value is distinct: a radix select (8 bits a pass) finds exactly `keep`.
//            Greedy (keep 1): a block maximum instead.
//   finish   grid (rows): the chunks' candidates -> the row's best `keep` (radix select again), sorted (bitonic), then
//            weights expf((l - l0) / T), min-p, top-p, probabilities w / cum: one SmpRow per row.
//   resolve  one block: the draws on the one generator, in row order: pick (sample per row), accept_by_match or
//            accept_by_ratio; writes Picked / Kept or the KeepReport, the next anchor token and pos0.
// Vocabulary 248,320: 61 chunks x rows blocks, then one block a row, then one block.
//
// Bit-exactness, and how:
//   - every float/double expression is written with the helpers below (smp_fmul ...), never contracted into an FMA
//     (the host build has no FMA in these expressions: x86-64 baseline, and MSVC /fp:precise);
//   - expf: smp_expf, glibc's algorithm (32-entry table, degree-3 polynomial in double, the x86-64 FMA build's
//     contractions). Checked against this box's glibc 2.39 expf for every float in [-104, 0] (1,120,927,745 inputs,
//     0 differ; the weights only ever take arguments <= 0). MSVC's expf is a different function: see the report;
//   - selection is integer work (counts, keys), so its result does not depend on thread order;
//   - sums: the host adds weights one by one in double. When every weight is 0 or >= 2^-19 (and finite) every partial
//     sum of up to 1024 of them is a multiple of 2^-42 below 2^11, so it is exact and any order gives the same bits:
//     the block adds them with a parallel scan. Otherwise one thread adds them in the host's order. The draw
//     ("r -= w_i until r <= 0") is then "first i with S_(i+1) >= u", which is exact under the same condition (u < cum
//     has ulp <= 2^-43, so r stays exact while it is positive, and rounding never changes a sign); otherwise one
//     thread subtracts in order;
//   - the generator: std::mt19937's state in device memory, with libstdc++'s uniform_real_distribution formulas
//     (double: two outputs, (a + b 2^32) / 2^64; float: one output, (float)a / 2^32; both clamped below 1).
//
// Host emulation: with TLM_HOST_EMU the kernel bodies are plain C++. A block's code is a sequence of "every thread"
// loops (SMP_PFOR) separated by barriers (SMP_SYNC), and no loop reads what another iteration of the same loop writes,
// so running each loop's iterations one after the other on the CPU gives what the block computes on the card.
#pragma once
#include "../gpu.h"

#if defined(TLM_HOST_EMU)
#include <cmath>
#include <cstring>
#include <vector>
#endif

namespace tlm {

constexpr int kSmpKeep = 1024;              // = kMaxKeep (tlm/core.h): most candidates a row keeps
constexpr int kSmpRows = 16;                // = kWidestWindow: most rows (a check of 15 guesses and the token before)
constexpr int kSmpChunk = 4096;             // tokens a select block takes
constexpr int kSmpThreads = 256;            // every kernel's block size
constexpr int kSmpDraws = 2 * kSmpRows;     // generator outputs an accept step takes at most (a double a row; ratio: fewer)
constexpr uint32_t kSmpRaw = 0x80000000u;   // SmpMt::next's top bit: word[] holds outputs made on the host, not the state

// ---- mirrors of the contract's types (tlm/sampler.h, tlm/core.h); same layout, checked in tests/sampler_emu.cpp ----
struct SmpRules {                           // tlm::PickRules
    float temperature, top_p, min_p, repeat_penalty, presence_penalty, frequency_penalty;
    int top_k, repeat_last_n;
};
struct SmpMt { uint32_t word[624]; uint32_t next; };                      // tlm::Mt19937State
struct SmpPicked { int32_t token; float p; };                              // tlm::Picked
struct SmpKept { int n; int32_t id[kSmpKeep]; float p[kSmpKeep]; };        // tlm::Kept
struct SmpDraftCand { int32_t n; int32_t id[kSmpKeep]; float q[kSmpKeep]; };   // tlm::DraftCand
struct SmpKeepReport { int32_t n_keep, n_out, stop; uint32_t serial; int32_t tokens[kSmpRows]; };   // tlm::KeepReport

// One row's candidates after finish: the top-p set, best first.
struct SmpRow {
    int32_t n;                              // top-p count (greedy: 1)
    int32_t greedy;
    int32_t id[kSmpKeep];
    float w[kSmpKeep];                      // weights (not normalised; greedy: 1)
    float p[kSmpKeep];                      // (float)(w / cum), as distribution(); greedy: 1
};

enum SmpMode : int { kSmpPick = 0, kSmpMatch = 1, kSmpRatio = 2 };

// Everything the three kernels read, by value. Pointers are device pointers.
struct SmpJob {
    const float * logits;                   // [rows][stride]
    int64_t stride;
    int vocab;
    int rows;                               // pick: rows picked; accept: rows launched (the window); n_guess decides
    SmpRules r;
    int keep;                               // smp_prepare: greedy 1, else min(top_k > 0 ? top_k : 1024, vocab)
    int n_chunks, keepc;                    // smp_prepare: ceil(vocab / kSmpChunk), min(keep, kSmpChunk)
    // penalties' recent tokens: newest first, end/control tokens left out (row r at recent + r * recent_stride)
    const int32_t * recent;
    int n_recent, recent_stride;
    const int32_t * banned; int n_banned;   // -inf
    const int32_t * end; int n_end;         // accept: tokens that end a reply
    const int32_t * skip; int n_skip;       // accept: tokens never put into the recent list
    // or null; else device ints read when the kernels run, in place of n_recent, n_banned, n_skip (a captured graph
    // keeps its job by value, and the recent list grows and changes from one check to the next)
    const int32_t * dyn;
    int mode;                               // SmpMode
    int32_t * tokens;                       // accept: [0] = anchor x, [1 .. n_guess] = guesses; [0] <- next anchor
    const int32_t * n_guess;                // accept: StepArgs::n_guess (device)
    int64_t * pos0;                         // accept: StepArgs::pos0 (device) or null; += n_keep + 1
    const SmpDraftCand * q;                 // ratio: per guess
    // Inputs for a captured graph (Engine::check), each in place of the ones above when set. The job itself is then in
    // device memory too (k_smp_*_at), written anew before each launch, so settings and lists change without a new graph.
    const int32_t * tflag;                  // accept: [rows], a flag a token of `tokens`: 1 never in the recent list
                                            //   (skip), 2 ends a reply (end). The host knows the anchor and the guesses,
                                            //   so no list of any length is searched here. report->stop then says only
                                            //   that a guess ended the reply
    const int32_t * qn, * qid;              // ratio: guess i's list is qn[i] entries at qid + i * q_stride, qp + i * q_stride
    const float * qp;
    int q_stride;
    const uint32_t * draws; int n_draws;    // the generator's next outputs, made on the host, in place of rng: the host's
    int32_t * n_drawn;                      //   std::mt19937 stays the one state, and moves on by the count written here
    // scratch (smp_scratch_bytes)
    uint64_t * cand;                        // [rows][n_chunks][keepc]
    SmpRow * row;                           // [rows]
    SmpMt * rng;                            // the generator
    // outputs
    SmpPicked * picked;                     // pick: [rows]
    SmpKept * kept;                         // pick: [rows] or null
    SmpKeepReport * report;                 // accept
};

// ---------------------------------------------------------------------------------------------------------------------
// Block structure: "every thread" loops, barriers, thread 0
#if defined(TLM_HOST_EMU)
#define SMP_TID 0
#define SMP_PFOR(i, n) for (int i = 0; i < (int) (n); ++i)
#define SMP_SYNC() ((void) 0)
#define SMP_NOFMA
#else
#define SMP_TID ((int) threadIdx.x)
#define SMP_PFOR(i, n) for (int i = (int) threadIdx.x; i < (int) (n); i += (int) blockDim.x)
#define SMP_SYNC() __syncthreads()
#if defined(__clang__)
#define SMP_NOFMA _Pragma("clang fp contract(off)")
#else
#define SMP_NOFMA
#endif
#endif

// Shared-memory atomics (integers: order never matters)
static __device__ __forceinline__ int smp_atomic_add(int * p, int v) {
#if defined(TLM_HOST_EMU)
    const int o = *p; *p = o + v; return o;
#elif defined(TLM_HIP_SHIM)
    return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    return atomicAdd(p, v);
#endif
}
static __device__ __forceinline__ void smp_atomic_min(int * p, int v) {
#if defined(TLM_HOST_EMU)
    if (v < *p) *p = v;
#elif defined(TLM_HIP_SHIM)
    __hip_atomic_fetch_min(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    atomicMin(p, v);
#endif
}
static __device__ __forceinline__ void smp_atomic_max(int * p, int v) {
#if defined(TLM_HOST_EMU)
    if (v > *p) *p = v;
#elif defined(TLM_HIP_SHIM)
    __hip_atomic_fetch_max(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    atomicMax(p, v);
#endif
}
static __device__ __forceinline__ void smp_atomic_or(int * p, int v) {
#if defined(TLM_HOST_EMU)
    *p |= v;
#elif defined(TLM_HIP_SHIM)
    __hip_atomic_fetch_or(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
    atomicOr(p, v);
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// IEEE arithmetic, one rounding each, never fused
#if defined(TLM_DEVICE_PASS) && !defined(TLM_HIP)
static __device__ __forceinline__ float smp_fadd(float a, float b) { return __fadd_rn(a, b); }
static __device__ __forceinline__ float smp_fsub(float a, float b) { return __fsub_rn(a, b); }
static __device__ __forceinline__ float smp_fmul(float a, float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ float smp_fdiv(float a, float b) { return __fdiv_rn(a, b); }
static __device__ __forceinline__ double smp_dadd(double a, double b) { return __dadd_rn(a, b); }
static __device__ __forceinline__ double smp_dsub(double a, double b) { return __dsub_rn(a, b); }
static __device__ __forceinline__ double smp_dmul(double a, double b) { return __dmul_rn(a, b); }
static __device__ __forceinline__ double smp_ddiv(double a, double b) { return __ddiv_rn(a, b); }
static __device__ __forceinline__ double smp_dfma(double a, double b, double c) { return __fma_rn(a, b, c); }
#else
static __device__ __forceinline__ float smp_fadd(float a, float b) { SMP_NOFMA return a + b; }
static __device__ __forceinline__ float smp_fsub(float a, float b) { SMP_NOFMA return a - b; }
static __device__ __forceinline__ float smp_fmul(float a, float b) { SMP_NOFMA return a * b; }
static __device__ __forceinline__ float smp_fdiv(float a, float b) { SMP_NOFMA return a / b; }
static __device__ __forceinline__ double smp_dadd(double a, double b) { SMP_NOFMA return a + b; }
static __device__ __forceinline__ double smp_dsub(double a, double b) { SMP_NOFMA return a - b; }
static __device__ __forceinline__ double smp_dmul(double a, double b) { SMP_NOFMA return a * b; }
static __device__ __forceinline__ double smp_ddiv(double a, double b) { SMP_NOFMA return a / b; }
static __device__ __forceinline__ double smp_dfma(double a, double b, double c) {
#if defined(TLM_HOST_EMU)
    return std::fma(a, b, c);
#else
    return fma(a, b, c);   // IEEE fused multiply-add on CUDA and HIP devices (nvcc has no __builtin_fma)
#endif
}
#endif

static __device__ __forceinline__ uint32_t smp_fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static __device__ __forceinline__ float smp_bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static __device__ __forceinline__ uint64_t smp_dbits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static __device__ __forceinline__ double smp_bitsd(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }

// ---------------------------------------------------------------------------------------------------------------------
// expf as glibc computes it (x86-64, FMA build): exp(x) = 2^(k/32) * 2^(r/32), r in [-1/2, 1/2], the second factor a
// degree-3 polynomial, all in double, rounded to float once. The table holds 2^(i/32) correctly rounded, minus i << 47
// (so adding k << 47 to its bits scales by 2^(k/32)); generated with tests/sampler_gen_tables.py.
static __device__ __forceinline__ uint64_t smp_exp2_tab(int i) {
    switch (i) {
    case 0: return 0x3ff0000000000000ull; case 1: return 0x3fefd9b0d3158574ull; case 2: return 0x3fefb5586cf9890full;
    case 3: return 0x3fef9301d0125b51ull; case 4: return 0x3fef72b83c7d517bull; case 5: return 0x3fef54873168b9aaull;
    case 6: return 0x3fef387a6e756238ull; case 7: return 0x3fef1e9df51fdee1ull; case 8: return 0x3fef06fe0a31b715ull;
    case 9: return 0x3feef1a7373aa9cbull; case 10: return 0x3feedea64c123422ull; case 11: return 0x3feece086061892dull;
    case 12: return 0x3feebfdad5362a27ull; case 13: return 0x3feeb42b569d4f82ull; case 14: return 0x3feeab07dd485429ull;
    case 15: return 0x3feea47eb03a5585ull; case 16: return 0x3feea09e667f3bcdull; case 17: return 0x3fee9f75e8ec5f74ull;
    case 18: return 0x3feea11473eb0187ull; case 19: return 0x3feea589994cce13ull; case 20: return 0x3feeace5422aa0dbull;
    case 21: return 0x3feeb737b0cdc5e5ull; case 22: return 0x3feec49182a3f090ull; case 23: return 0x3feed503b23e255dull;
    case 24: return 0x3feee89f995ad3adull; case 25: return 0x3feeff76f2fb5e47ull; case 26: return 0x3fef199bdd85529cull;
    case 27: return 0x3fef3720dcef9069ull; case 28: return 0x3fef5818dcfba487ull; case 29: return 0x3fef7c97337b9b5full;
    case 30: return 0x3fefa4afa2a490daull; default: return 0x3fefd0765b6e4540ull;
    }
}
static __device__ __forceinline__ float smp_expf(float x) {
    const uint32_t ux = smp_fbits(x);
    if ((ux & 0x7fffffffu) > 0x7f800000u) return smp_fadd(x, x);          // NaN
    if (ux == 0xff800000u) return 0.0f;                                     // -inf
    if (x < -0x1.9fe368p6f) return 0.0f;                                    // below log(2^-150): underflows to 0
    if (x > 0x1.62e42ep6f) return smp_bitsf(0x7f800000u);                   // above log(2^128): inf (never asked here)
    const double inv_ln2_32 = 0x1.71547652b82fep+0 * 32, shift = 0x1.8p+52;
    const double c0 = 0x1.c6af84b912394p-5 / 32768, c1 = 0x1.ebfce50fac4f3p-3 / 1024, c2 = 0x1.62e42ff0c52d6p-1 / 32;
    const double xd = (double) x;
    double kd = smp_dfma(inv_ln2_32, xd, shift);
    const uint64_t ki = smp_dbits(kd);
    kd = smp_dsub(kd, shift);
    const double r = smp_dfma(inv_ln2_32, xd, -kd);
    const double s = smp_bitsd(smp_exp2_tab((int) (ki % 32)) + (ki << 47));
    const double z = smp_dfma(c0, r, c1), r2 = smp_dmul(r, r);
    double y = smp_dfma(c2, r, 1.0);
    y = smp_dfma(z, r2, y);
    return (float) smp_dmul(y, s);
}

// ---------------------------------------------------------------------------------------------------------------------
// The generator: std::mt19937 and libstdc++'s uniform_real_distribution
static __device__ __forceinline__ void smp_mt_seed(SmpMt & m, uint32_t seed) {
    m.word[0] = seed;
    for (uint32_t i = 1; i < 624; ++i) m.word[i] = 1812433253u * (m.word[i - 1] ^ (m.word[i - 1] >> 30)) + i;
    m.next = 624;
}
static __device__ __forceinline__ uint32_t smp_mt_next(SmpMt & m) {
    if (m.next & kSmpRaw) return m.word[m.next++ & ~kSmpRaw];
    if (m.next >= 624) {
        for (int i = 0; i < 624; ++i) {
            const uint32_t y = (m.word[i] & 0x80000000u) | (m.word[i + 1 < 624 ? i + 1 : 0] & 0x7fffffffu);
            m.word[i] = m.word[i + 397 < 624 ? i + 397 : i + 397 - 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        }
        m.next = 0;
    }
    uint32_t y = m.word[m.next++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}
// uniform_real_distribution<double>(0, range)(rng)
static __device__ __forceinline__ double smp_draw_double(SmpMt & m, double range) {
    const uint32_t a = smp_mt_next(m), b = smp_mt_next(m);
    double c = smp_ddiv(smp_dadd((double) a, smp_dmul((double) b, 4294967296.0)), 18446744073709551616.0);
    if (c >= 1.0) c = 0x1.fffffffffffffp-1;
    return smp_dadd(smp_dmul(c, smp_dsub(range, 0.0)), 0.0);
}
// uniform_real_distribution<float>(0, 1)(rng)
static __device__ __forceinline__ float smp_draw_float(SmpMt & m) {
    const uint32_t a = smp_mt_next(m);
    float c = smp_fdiv(smp_fmul((float) a, 1.0f), 4294967296.0f);
    if (c >= 1.0f) c = 0x1.fffffep-1f;
    return smp_fadd(smp_fmul(c, smp_fsub(1.0f, 0.0f)), 0.0f);
}

// ---------------------------------------------------------------------------------------------------------------------
// Order: a float's 32-bit key (unsigned order = float order; -0 and +0 one key), and the 64-bit candidate value
static __device__ __forceinline__ uint32_t smp_key(float v) {
    uint32_t b = smp_fbits(v);
    if ((b & 0x7fffffffu) == 0) b = 0;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
static __device__ __forceinline__ float smp_unkey(uint32_t k) { return smp_bitsf((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
static __device__ __forceinline__ uint64_t smp_pack(uint32_t key, int32_t id) { return ((uint64_t) key << 32) | (uint64_t) (0xffffffffu - (uint32_t) id); }
static __device__ __forceinline__ int32_t smp_id(uint64_t v) { return (int32_t) (0xffffffffu - (uint32_t) v); }
static __device__ __forceinline__ float smp_val(uint64_t v) { return smp_unkey((uint32_t) (v >> 32)); }

// A weight list's sums are exact in any order (see the top of the file)
static __device__ __forceinline__ bool smp_exact_w(float w) {
    const uint32_t b = smp_fbits(w);
    return b == 0 || (b < 0x7f800000u && b >= 0x36000000u);               // +0, or finite, positive, >= 2^-19
}

// ---------------------------------------------------------------------------------------------------------------------
// Block pieces

struct SmpSelSh {                           // radix select's shared state
    int hist[256];
    int suf[2][256];
    int digit, above, need, done, nout, shift;
    uint64_t prefix;
};

// The best min(keep, M) of M distinct values get(i), written to out in any order.
template <class Get>
static __device__ void smp_select(const Get & get, int M, int keep, uint64_t * out, SmpSelSh & s) {
    if (M <= keep) {
        SMP_PFOR(i, M) out[i] = get(i);
        SMP_SYNC();
        return;
    }
    if (SMP_TID == 0) { s.prefix = 0; s.shift = 64; s.need = keep; s.done = 0; s.nout = 0; }
    SMP_SYNC();
    for (;;) {
        SMP_PFOR(b, 256) s.hist[b] = 0;
        SMP_SYNC();
        const int shift = s.shift, sh = shift - 8;
        const uint64_t pre = s.prefix;
        SMP_PFOR(i, M) {
            const uint64_t v = get(i);
            if (shift == 64 || (v >> shift) == pre) smp_atomic_add(&s.hist[(int) ((v >> sh) & 255)], 1);
        }
        SMP_SYNC();
        SMP_PFOR(b, 256) s.suf[0][b] = s.hist[b];
        SMP_SYNC();
        int cur = 0;
        for (int o = 1; o < 256; o <<= 1) {              // suf[b] = hist[b] + hist[b + 1] + ... + hist[255]
            SMP_PFOR(b, 256) s.suf[cur ^ 1][b] = s.suf[cur][b] + (b + o < 256 ? s.suf[cur][b + o] : 0);
            SMP_SYNC();
            cur ^= 1;
        }
        SMP_PFOR(b, 256) {
            const int ge = s.suf[cur][b], gt = ge - s.hist[b];
            if (gt < s.need && s.need <= ge) { s.digit = b; s.above = gt; }
        }
        SMP_SYNC();
        if (SMP_TID == 0) {
            s.need -= s.above;
            s.prefix = (s.prefix << 8) | (uint64_t) s.digit;
            s.shift = sh;
            if (s.hist[s.digit] == s.need || sh == 0) s.done = 1;
        }
        SMP_SYNC();
        if (s.done) break;
    }
    const int shift = s.shift;
    const uint64_t pre = s.prefix;
    SMP_PFOR(i, M) {
        const uint64_t v = get(i);
        if ((shift == 0 ? v : v >> shift) >= pre) out[smp_atomic_add(&s.nout, 1)] = v;
    }
    SMP_SYNC();
}

// Sorts a[0 .. P) (P a power of two) into descending order.
static __device__ void smp_sort_desc(uint64_t * a, int P) {
    for (int k = 2; k <= P; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            SMP_PFOR(t, P / 2) {
                const int i = (t / j) * 2 * j + (t % j), l = i + j;
                const bool desc = (i & k) == 0;
                const uint64_t x = a[i], y = a[l];
                if (desc ? x < y : x > y) { a[i] = y; a[l] = x; }
            }
            SMP_SYNC();
        }
}
static __device__ __forceinline__ int smp_pow2(int n) { int p = 1; while (p < n) p <<= 1; return p; }

// Inclusive prefix sums of (double) w[0 .. n) into d[0][..] or d[1][..] (returned): exact sums only (smp_exact_w).
static __device__ double * smp_scan(const float * w, int n, double (*d)[kSmpKeep]) {
    const int P = smp_pow2(n);
    SMP_PFOR(i, P) d[0][i] = i < n ? (double) w[i] : 0.0;
    SMP_SYNC();
    int cur = 0;
    for (int o = 1; o < P; o <<= 1) {
        SMP_PFOR(i, P) d[cur ^ 1][i] = i >= o ? smp_dadd(d[cur][i], d[cur][i - o]) : d[cur][i];
        SMP_SYNC();
        cur ^= 1;
    }
    return d[cur];
}

struct SmpDrawSh {
    double d[2][kSmpKeep];
    double u;
    int exact, idx;
};

// draw_weighted(w[0 .. n)) on generator m: total = the double sum in order, u = uniform(0, total), first i whose
// running r = u - w_0 - ... - w_i is <= 0, else n - 1. Returns the index (every thread). m is touched by thread 0 only.
static __device__ int smp_draw_weighted(const float * w, int n, SmpMt & m, SmpDrawSh & s) {
    if (SMP_TID == 0) { s.exact = 1; s.idx = n - 1; }
    SMP_SYNC();
    SMP_PFOR(i, n) if (!smp_exact_w(w[i])) s.exact = 0;
    SMP_SYNC();
    if (s.exact) {
        const double * S = smp_scan(w, n, s.d);
        if (SMP_TID == 0) s.u = smp_draw_double(m, S[n - 1]);
        SMP_SYNC();
        const double u = s.u;
        SMP_PFOR(i, n) if (S[i] >= u) smp_atomic_min(&s.idx, i);
        SMP_SYNC();
    } else {
        if (SMP_TID == 0) {
            double total = 0.0;
            for (int i = 0; i < n; ++i) total = smp_dadd(total, (double) w[i]);
            double r = smp_draw_double(m, total);
            int pick = n - 1;
            for (int i = 0; i < n; ++i) { r = smp_dsub(r, (double) w[i]); if (r <= 0.0) { pick = i; break; } }
            s.idx = pick;
        }
        SMP_SYNC();
    }
    const int idx = s.idx;
    SMP_SYNC();
    return idx;
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernel bodies

static __device__ __forceinline__ int smp_n_recent(const SmpJob & j) { return j.dyn ? j.dyn[0] : j.n_recent; }
static __device__ __forceinline__ int smp_n_banned(const SmpJob & j) { return j.dyn ? j.dyn[1] : j.n_banned; }
static __device__ __forceinline__ int smp_n_skip(const SmpJob & j) { return j.dyn ? j.dyn[2] : j.n_skip; }
static __device__ __forceinline__ int smp_rows_active(const SmpJob & j) {
    return j.mode == kSmpPick ? j.rows : (*j.n_guess + 1 < j.rows ? *j.n_guess + 1 : j.rows);
}

struct SmpSelectSh {
    uint32_t key[kSmpChunk];
    int cnt[kSmpChunk];                     // uses in the penalty window; bit 30: banned
    SmpSelSh sel;
    uint64_t best[kSmpThreads];
    int32_t ext[kSmpRows];
    int skipf[kSmpRows];
    int n_ext, rec0, rec1;
};

struct SmpChunkGet {
    const uint32_t * key; int lo;
    __device__ uint64_t operator()(int i) const { return smp_pack(key[i], lo + i); }
};

// select: block (chunk c, row r)
static __device__ void smp_select_body(const SmpJob & j, int c, int r, SmpSelectSh & sh) {
    if (r >= smp_rows_active(j)) return;
    const int lo = c * kSmpChunk;
    const int len = j.vocab - lo < kSmpChunk ? j.vocab - lo : kSmpChunk;
    if (len <= 0) return;
    const float * lg = j.logits + (int64_t) r * j.stride + lo;
    const SmpRules & R = j.r;
    const bool rep = R.repeat_penalty > 0.0f && R.repeat_penalty != 1.0f;
    const bool pen = rep || R.presence_penalty != 0.0f || R.frequency_penalty != 0.0f;
    const int32_t * recent = j.recent + (int64_t) r * j.recent_stride;
    // the penalty window: pick reads the last min(n, repeat_last_n) recent tokens (as sampling_candidates does);
    // the accept step's row r reads the anchor and the guesses before row r, newest first, without the skip tokens,
    // then the recent list, repeat_last_n in all (as the server's recent_with)
    const int n_recent = smp_n_recent(j), n_skip = smp_n_skip(j);
    const int cap = R.repeat_last_n > 0 ? R.repeat_last_n : 0;
    const int n_tk = j.mode == kSmpPick ? 0 : r + 1;      // the anchor and the guesses before row r
    SMP_PFOR(k, n_tk) sh.skipf[k] = j.tflag ? j.tflag[k] & 1 : 0;
    SMP_SYNC();
    if (!j.tflag) SMP_PFOR(i, n_tk * n_skip) {                          // (a skip list of control tokens can be long: in parallel)
        const int k = i / n_skip, q = i - k * n_skip;
        if (j.skip[q] == j.tokens[k]) sh.skipf[k] = 1;
    }
    SMP_SYNC();
    if (SMP_TID == 0) {
        sh.n_ext = 0;
        if (j.mode == kSmpPick) {
            const int n = n_recent < cap ? n_recent : cap;
            sh.rec0 = n_recent - n; sh.rec1 = n_recent;
        } else {
            for (int k = r; k >= 0 && sh.n_ext < cap; --k)
                if (!sh.skipf[k]) sh.ext[sh.n_ext++] = j.tokens[k];
            const int room = cap - sh.n_ext;
            sh.rec0 = 0; sh.rec1 = n_recent < room ? n_recent : room;
        }
    }
    SMP_PFOR(i, len) sh.cnt[i] = 0;
    SMP_SYNC();
    if (pen) {
        const int n_ext = sh.n_ext, rec0 = sh.rec0, nw = n_ext + sh.rec1 - rec0;
        SMP_PFOR(q, nw) {
            const int32_t t = q < n_ext ? sh.ext[q] : recent[rec0 + q - n_ext];
            if (t >= lo && t < lo + len) smp_atomic_add(&sh.cnt[t - lo], 1);
        }
    }
    const int n_banned = smp_n_banned(j);
    SMP_PFOR(q, n_banned) {
        const int32_t t = j.banned[q];
        if (t >= lo && t < lo + len) smp_atomic_or(&sh.cnt[t - lo], 1 << 30);
    }
    SMP_SYNC();
    SMP_PFOR(i, len) {
        float v = lg[i];
        const int cc = sh.cnt[i], n = cc & 0x3fffffff;
        if (cc & (1 << 30)) v = smp_bitsf(0xff800000u);
        if (n > 0) {
            if (rep) v = v > 0 ? smp_fdiv(v, R.repeat_penalty) : smp_fmul(v, R.repeat_penalty);
            v = smp_fsub(v, smp_fadd(R.presence_penalty, smp_fmul(R.frequency_penalty, (float) n)));
        }
        sh.key[i] = smp_key(v);
    }
    SMP_SYNC();
    uint64_t * out = j.cand + ((int64_t) r * j.n_chunks + c) * j.keepc;
    if (j.keep == 1) {                                   // greedy: the block's best
        SMP_PFOR(t, kSmpThreads) {
            uint64_t b = 0;
            for (int i = t; i < len; i += kSmpThreads) { const uint64_t v = smp_pack(sh.key[i], lo + i); b = v > b ? v : b; }
            sh.best[t] = b;
        }
        SMP_SYNC();
        for (int o = kSmpThreads / 2; o > 0; o >>= 1) {
            SMP_PFOR(t, o) sh.best[t] = sh.best[t + o] > sh.best[t] ? sh.best[t + o] : sh.best[t];
            SMP_SYNC();
        }
        if (SMP_TID == 0) out[0] = sh.best[0];
        return;
    }
    smp_select(SmpChunkGet{sh.key, lo}, len, j.keep, out, sh.sel);
}

struct SmpFinishSh {
    uint64_t S[kSmpKeep];
    float w[kSmpKeep];
    SmpDrawSh dr;
    SmpSelSh sel;
    int m, first, exact;
    double cum;
};

struct SmpCandGet {
    const uint64_t * c;
    __device__ uint64_t operator()(int i) const { return c[i]; }
};

// finish: block (row r)
static __device__ void smp_finish_body(const SmpJob & j, int r, SmpFinishSh & sh) {
    if (r >= smp_rows_active(j)) return;
    const SmpRules & R = j.r;
    SmpRow & row = j.row[r];
    const int keep = j.keep;
    // the chunks' candidates are contiguous apart from the last chunk's shortfall, which is at the very end
    const int last_len = j.vocab - (j.n_chunks - 1) * kSmpChunk;
    const int Mv = (j.n_chunks - 1) * j.keepc + (keep < last_len ? keep : last_len);
    smp_select(SmpCandGet{j.cand + (int64_t) r * j.n_chunks * j.keepc}, Mv, keep, sh.S, sh.sel);
    const int P = smp_pow2(keep);
    SMP_PFOR(i, P - keep) sh.S[keep + i] = 0;
    SMP_SYNC();
    smp_sort_desc(sh.S, P);
    if (R.temperature <= 0.0f) {                         // greedy: the best token, probability 1
        if (SMP_TID == 0) { row.n = 1; row.greedy = 1; row.id[0] = smp_id(sh.S[0]); row.w[0] = 1.0f; row.p[0] = 1.0f; }
        return;
    }
    const float mx = smp_val(sh.S[0]);
    SMP_PFOR(i, keep) sh.w[i] = smp_expf(smp_fdiv(smp_fsub(smp_val(sh.S[i]), mx), R.temperature));
    if (SMP_TID == 0) { sh.m = R.min_p > 0.0f ? 1 : keep; sh.exact = 1; }
    SMP_SYNC();
    if (R.min_p > 0.0f) {                                // min-p: drop from the end while the last is < min_p * w_0
        const float thr = smp_fmul(R.min_p, sh.w[0]);
        SMP_PFOR(i, keep) if (i > 0 && !(sh.w[i] < thr)) smp_atomic_max(&sh.m, i + 1);
        SMP_SYNC();
    }
    const int m = sh.m;
    SMP_PFOR(i, m) if (!smp_exact_w(sh.w[i])) sh.exact = 0;
    SMP_SYNC();
    if (sh.exact) {                                      // top-p on exact prefix sums
        const double * S = smp_scan(sh.w, m, sh.dr.d);
        const double thr = smp_dmul((double) R.top_p, S[m - 1]);
        if (SMP_TID == 0) sh.first = !(0.0 < thr) ? 0 : m;
        SMP_SYNC();
        SMP_PFOR(i, m) if (!(S[i] < thr)) smp_atomic_min(&sh.first, i + 1);
        SMP_SYNC();
        if (SMP_TID == 0) {
            int n = sh.first;
            double cum = n > 0 ? S[n - 1] : 0.0;
            if (n == 0) { n = 1; cum = (double) sh.w[0]; }
            row.n = n; sh.cum = cum;
        }
    } else if (SMP_TID == 0) {                           // the host's loop, as written
        double total = 0.0;
        for (int i = 0; i < m; ++i) total = smp_dadd(total, (double) sh.w[i]);
        double cum = 0.0;
        int n = 0;
        while (n < m && cum < smp_dmul((double) R.top_p, total)) cum = smp_dadd(cum, (double) sh.w[n++]);
        if (n == 0) { n = 1; cum = (double) sh.w[0]; }
        row.n = n; sh.cum = cum;
    }
    SMP_SYNC();
    const int n = row.n;
    const double cum = sh.cum;
    SMP_PFOR(i, n) {
        row.id[i] = smp_id(sh.S[i]);
        row.w[i] = sh.w[i];
        row.p[i] = (float) smp_ddiv((double) sh.w[i], cum);
    }
    if (SMP_TID == 0) row.greedy = 0;
}

struct SmpResolveSh {
    SmpMt mt;
    float w[kSmpKeep];
    int32_t rid[kSmpKeep];
    SmpDrawSh dr;
    int32_t produced[kSmpRows + 1];
    int np, n_keep, flag, idx, go, keep_guess;
};

// Is t an end token? (every thread)
static __device__ bool smp_is_end(const SmpJob & j, int32_t t, SmpResolveSh & sh) {
    if (SMP_TID == 0) sh.flag = 0;
    SMP_SYNC();
    SMP_PFOR(q, j.n_end) if (j.end[q] == t) sh.flag = 1;
    SMP_SYNC();
    const bool e = sh.flag != 0;
    SMP_SYNC();
    return e;
}
// Does token c of j.tokens (t; 1 + i: guess i) end a reply?
static __device__ bool smp_tok_end(const SmpJob & j, int c, int32_t t, SmpResolveSh & sh) {
    return j.tflag ? (j.tflag[c] & 2) != 0 : smp_is_end(j, t, sh);
}
// prob_of: the first entry for t in (id, p)[0 .. n), else 0 (every thread)
static __device__ float smp_prob_of(const int32_t * id, const float * p, int n, int32_t t, SmpResolveSh & sh) {
    if (SMP_TID == 0) sh.idx = n;
    SMP_SYNC();
    SMP_PFOR(q, n) if (id[q] == t) smp_atomic_min(&sh.idx, q);
    SMP_SYNC();
    const float v = sh.idx < n ? p[sh.idx] : 0.0f;
    SMP_SYNC();
    return v;
}
// sample() of one finished row: (index into the row)
static __device__ int smp_sample_row(const SmpRow & row, SmpResolveSh & sh) {
    if (row.greedy) return 0;
    const int n = row.n;
    SMP_PFOR(i, n) sh.w[i] = row.w[i];
    SMP_SYNC();
    return smp_draw_weighted(sh.w, n, sh.mt, sh.dr);
}

// resolve: one block
static __device__ void smp_resolve_body(const SmpJob & j, SmpResolveSh & sh) {
    if (j.draws) { SMP_PFOR(i, j.n_draws) sh.mt.word[i] = j.draws[i]; }
    else { SMP_PFOR(i, 624) sh.mt.word[i] = j.rng->word[i]; }
    if (SMP_TID == 0) { sh.mt.next = j.draws ? kSmpRaw : j.rng->next; sh.np = 0; sh.n_keep = 0; }
    SMP_SYNC();
    if (j.mode == kSmpPick) {
        for (int r = 0; r < j.rows; ++r) {
            const SmpRow & row = j.row[r];
            const int i = smp_sample_row(row, sh);
            if (SMP_TID == 0) { j.picked[r].token = row.id[i]; j.picked[r].p = row.p[i]; }
            if (j.kept) {
                SMP_PFOR(q, row.n) { j.kept[r].id[q] = row.id[q]; j.kept[r].p[q] = row.p[q]; }
                if (SMP_TID == 0) j.kept[r].n = row.n;
            }
            SMP_SYNC();
        }
    } else {
        const int k = smp_rows_active(j) - 1;           // n_guess, at most the window
        for (int i = 0; i <= k; ++i) {
            const SmpRow & row = j.row[i];
            if (j.mode == kSmpMatch) {                   // accept_by_match
                const int32_t t = row.id[smp_sample_row(row, sh)];
                const bool e = i < k && t == j.tokens[1 + i] && smp_tok_end(j, 1 + i, t, sh);
                if (SMP_TID == 0) {
                    sh.produced[sh.np++] = t;
                    sh.go = i < k && t == j.tokens[1 + i] && !e;
                    if (sh.go) ++sh.n_keep;
                }
                SMP_SYNC();
                if (!sh.go) break;
                SMP_SYNC();
                continue;
            }
            // accept_by_ratio
            if (i == k) {
                const int q = smp_draw_weighted(row.p, row.n, sh.mt, sh.dr);
                if (SMP_TID == 0) sh.produced[sh.np++] = row.id[q];
                SMP_SYNC();
                break;
            }
            const int32_t d = j.tokens[1 + i];
            const int32_t * const q_id = j.qn ? j.qid + (int64_t) i * j.q_stride : j.q[i].id;
            const float * const q_p = j.qn ? j.qp + (int64_t) i * j.q_stride : j.q[i].q;
            const int q_n = j.qn ? j.qn[i] : j.q[i].n;
            const float pd = smp_prob_of(row.id, row.p, row.n, d, sh);
            const float qd = smp_prob_of(q_id, q_p, q_n, d, sh);
            if (SMP_TID == 0) sh.keep_guess = qd > 0.0f && smp_fmul(smp_draw_float(sh.mt), qd) < pd;
            SMP_SYNC();
            if (sh.keep_guess) {
                const bool e = smp_tok_end(j, 1 + i, d, sh);
                if (SMP_TID == 0) { sh.produced[sh.np++] = d; if (!e) ++sh.n_keep; }
                SMP_SYNC();
                if (e) break;
                continue;
            }
            // not kept: max(0, p - q) over p's tokens in p's order (p itself if nothing is left)
            const int n = row.n;
            SMP_PFOR(t, n) {
                float qt = 0.0f;
                for (int z = 0; z < q_n; ++z) if (q_id[z] == row.id[t]) { qt = q_p[z]; break; }
                sh.w[t] = smp_fsub(row.p[t], qt);
            }
            SMP_SYNC();
            int32_t * rr = sh.rid;
            if (SMP_TID == 0) {                          // keep the positive ones, in order
                int c = 0;
                for (int t = 0; t < n; ++t) if (sh.w[t] > 0.0f) { sh.w[c] = sh.w[t]; rr[c] = row.id[t]; ++c; }
                if (c == 0) for (int t = 0; t < n; ++t) { sh.w[t] = row.p[t]; rr[t] = row.id[t]; }
                sh.idx = c == 0 ? n : c;
            }
            SMP_SYNC();
            const int q = smp_draw_weighted(sh.w, sh.idx, sh.mt, sh.dr);
            if (SMP_TID == 0) sh.produced[sh.np++] = rr[q];
            SMP_SYNC();
            break;
        }
        const int np = sh.np;
        const int32_t last = sh.produced[np - 1];
        const bool stop = !j.tflag ? smp_is_end(j, last, sh) : np <= k && last == j.tokens[np] && (j.tflag[np] & 2) != 0;
        SMP_PFOR(q, np) j.report->tokens[q] = sh.produced[q];
        if (SMP_TID == 0) {
            j.report->n_keep = sh.n_keep;
            j.report->n_out = np;
            j.report->stop = stop ? 1 : 0;
            j.report->serial = j.report->serial + 1;
            j.tokens[0] = last;
            if (j.pos0) *j.pos0 += sh.n_keep + 1;
        }
    }
    SMP_SYNC();
    if (j.draws) { if (SMP_TID == 0) *j.n_drawn = (int32_t) (sh.mt.next & ~kSmpRaw); return; }
    SMP_PFOR(i, 624) j.rng->word[i] = sh.mt.word[i];
    if (SMP_TID == 0) j.rng->next = sh.mt.next;
}

// One finished row's token drawn as draw_weighted(distribution()) does: guess i of a chain, with generator outputs 2i and 2i + 1
// (j.draws). pick: the token, and its chance as a float. One block.
static __device__ void smp_draw_body(const SmpJob & j, int i, int32_t * pick, SmpResolveSh & sh) {
    SMP_PFOR(t, 2) sh.mt.word[t] = j.draws[2 * i + t];
    if (SMP_TID == 0) sh.mt.next = kSmpRaw;
    SMP_SYNC();
    const SmpRow & row = j.row[0];
    const int q = smp_draw_weighted(row.p, row.n, sh.mt, sh.dr);
    if (SMP_TID == 0) { pick[0] = row.id[q]; *(float *) (pick + 1) = row.p[q]; }
}

// ---------------------------------------------------------------------------------------------------------------------
// Host side: what a job needs, and running it

// false: the host sampler must take this one (top_k above 1024 on a larger vocabulary, or a bad shape)
static inline bool smp_prepare(SmpJob & j) {
    if (j.vocab <= 0 || j.rows <= 0 || j.rows > kSmpRows) return false;
    if (j.r.temperature <= 0.0f) j.keep = 1;
    else {
        const int64_t want = j.r.top_k > 0 ? (int64_t) j.r.top_k : 1024;
        if (want > kSmpKeep && j.vocab > kSmpKeep) return false;
        j.keep = (int) (want < j.vocab ? want : j.vocab);
    }
    j.n_chunks = (j.vocab + kSmpChunk - 1) / kSmpChunk;
    j.keepc = j.keep < kSmpChunk ? j.keep : kSmpChunk;
    return true;
}
// scratch bytes for rows x vocab at the most candidates: cand, then rows, then the generator (each 256-aligned)
static inline size_t smp_scratch_bytes(int rows, int vocab, size_t * off_row = nullptr, size_t * off_rng = nullptr) {
    const size_t nch = (size_t) (vocab + kSmpChunk - 1) / kSmpChunk;
    const size_t a = ((size_t) rows * nch * kSmpKeep * sizeof(uint64_t) + 255) / 256 * 256;
    const size_t b = ((size_t) rows * sizeof(SmpRow) + 255) / 256 * 256;
    if (off_row) *off_row = a;
    if (off_rng) *off_rng = a + b;
    return a + b + sizeof(SmpMt);
}

#if defined(TLM_HOST_EMU)
// The three kernels, block by block on the CPU.
static inline void smp_rows_emu(const SmpJob & j) {          // (select and finish alone: the rows' lists, nothing drawn)
    static std::vector<SmpSelectSh> s1(1);
    static std::vector<SmpFinishSh> s2(1);
    for (int r = 0; r < j.rows; ++r)
        for (int c = 0; c < j.n_chunks; ++c) smp_select_body(j, c, r, s1[0]);
    for (int r = 0; r < j.rows; ++r) smp_finish_body(j, r, s2[0]);
}
static inline void smp_run_emu(const SmpJob & j) {
    static std::vector<SmpResolveSh> s3(1);
    smp_rows_emu(j);
    smp_resolve_body(j, s3[0]);
}
static inline void smp_draw_emu(const SmpJob & j, int i, int32_t * pick) {
    static std::vector<SmpResolveSh> s3(1);
    smp_draw_body(j, i, pick, s3[0]);
}
static inline void smp_seed_emu(SmpMt * m, uint32_t seed) { smp_mt_seed(*m, seed); }
#else
static __global__ void __launch_bounds__(kSmpThreads) k_smp_select(const SmpJob j) {
    __shared__ SmpSelectSh sh;
    tlm_pdl_wait();                                     // (launched with PDL behind the head's product: its logits first)
    smp_select_body(j, (int) blockIdx.x, (int) blockIdx.y, sh);
}
static __global__ void __launch_bounds__(kSmpThreads) k_smp_finish(const SmpJob j) {
    __shared__ SmpFinishSh sh;
    tlm_pdl_wait();
    smp_finish_body(j, (int) blockIdx.x, sh);
}
static __global__ void __launch_bounds__(kSmpThreads) k_smp_resolve(const SmpJob j) {
    __shared__ SmpResolveSh sh;
    tlm_pdl_wait();
    smp_resolve_body(j, sh);
}
// The same with the job in device memory, read when the kernel runs (after the wait: what wrote it comes first)
static __global__ void __launch_bounds__(kSmpThreads) k_smp_select_at(const SmpJob * jp) {
    __shared__ SmpSelectSh sh;
    tlm_pdl_wait();
    const SmpJob j = *jp;
    smp_select_body(j, (int) blockIdx.x, (int) blockIdx.y, sh);
}
static __global__ void __launch_bounds__(kSmpThreads) k_smp_finish_at(const SmpJob * jp) {
    __shared__ SmpFinishSh sh;
    tlm_pdl_wait();
    const SmpJob j = *jp;
    smp_finish_body(j, (int) blockIdx.x, sh);
}
static __global__ void __launch_bounds__(kSmpThreads) k_smp_resolve_at(const SmpJob * jp) {
    __shared__ SmpResolveSh sh;
    tlm_pdl_wait();
    const SmpJob j = *jp;
    smp_resolve_body(j, sh);
}
static __global__ void __launch_bounds__(kSmpThreads) k_smp_draw_at(const SmpJob * jp, int i, int32_t * pick) {
    __shared__ SmpResolveSh sh;
    tlm_pdl_wait();
    const SmpJob j = *jp;
    smp_draw_body(j, i, pick, sh);
}
static __global__ void k_smp_seed(SmpMt * m, uint32_t seed) {
    tlm_pdl_wait();
    if (threadIdx.x == 0 && blockIdx.x == 0) smp_mt_seed(*m, seed);
}
#if !defined(TLM_HIP_SHIM) && !defined(TLM_NO_LAUNCH)
// Enqueues the job's three kernels on s (j from smp_prepare; j.rows = the window for an accept step).
static inline bool smp_launch(const SmpJob & j, cudaStream_t s) {
    k_smp_select<<<dim3((unsigned) j.n_chunks, (unsigned) j.rows), kSmpThreads, 0, s>>>(j);
    k_smp_finish<<<(unsigned) j.rows, kSmpThreads, 0, s>>>(j);
    k_smp_resolve<<<1, kSmpThreads, 0, s>>>(j);
    return cudaGetLastError() == cudaSuccess;
}
static inline bool smp_seed(SmpMt * m, uint32_t seed, cudaStream_t s) {
    k_smp_seed<<<1, 32, 0, s>>>(m, seed);
    return cudaGetLastError() == cudaSuccess;
}
#endif
#endif

} // namespace tlm
