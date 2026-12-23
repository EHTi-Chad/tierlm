// tierlm engine, CPU side (compartment 7): tierlm's own CPU kernels for the work kept in RAM.
//
//   - experts in RAM: one MoE layer's picked experts (gate and up products, the gated activation, the down product,
//     weighted sum over the picks) for one or a few tokens, straight from the GGUF bytes (engine/quant.h formats);
//   - whole layers in RAM: matrix times a few vectors (attention projections, dense FFN) with the same row products;
//   - context memory in RAM: attention of a few query tokens over f16 / q8_0 / q5_0 / q4_0 / f32 keys and values, GQA, full, causal,
//     sliding window (plain or ring), sinks, softcap.
//
// No ggml. One binary for every x86-64 CPU: the row products and attention are compiled several times (scalar,
// AVX2+FMA+F16C, AVX2 + AVX-VNNI, AVX-512 F/BW/VL/DQ, AVX-512 + VNNI) and picked at run time (cpu_level()).
// Weights stay in the file's layout: no repack is needed (a CPU repack can slot in later as its own type numbers).
//
// Numbers: block weight types are multiplied with the input quantized to 8 bits, 32 numbers a block, one float scale
// a block (finer than ggml's 256-number Q8_K, so the error is no larger); the integer products are exact and
// summed in float. F32 / F16 / BF16 weights take the float input as it is.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tlm {
struct Mailbox;
namespace cpu {

// ---- dispatch ---------------------------------------------------------------------------------------------------
enum Level : int { L_SCALAR = 0, L_AVX2 = 1, L_AVX2_VNNI = 2, L_AVX512 = 3, L_AVX512_VNNI = 4, L_COUNT = 5 };
const char* level_name(int l);
int cpu_best_level();               // what this CPU and OS support (cpuid + xgetbv)
int cpu_level();                    // what is used: best, or lower if TLM_CPU_LEVEL=<0..4|name> asks (never higher)
void set_cpu_level(int l);          // tests: force a level (clamped to the best)

// ---- 8-bit input rows ---------------------------------------------------------------------------------------------
// One input vector of n numbers (n a multiple of 32 for the block types), quantized for the row products.
struct ActRow {
    const float* x = nullptr;       // the floats (F32/F16/BF16 weights read these)
    const int8_t* q = nullptr;      // n codes
    const float* d = nullptr;       // n/32 scales: x[i] ~ d[i/32] * q[i]
    const float* ds = nullptr;      // n/32: d * sum of the block's codes (formats with a minimum per block)
    const int16_t* s16 = nullptr;   // n/16: sum of each 16 codes
    // derived, so the kernels load instead of build: (row-independent, made once per input)
    const float* d8 = nullptr;      // n/32 * 8: each block's d, 8 times (one 256-bit load per unit)
    const float* ds16 = nullptr;    // n/16: d * sum of each 16 codes (formats with a minimum per 16 numbers)
};

// Owns the storage of a few input rows (reused; grows only).
class ActBuf {
public:
    void resize(int rows, int n);
    void quantize(int row, const float* x);     // x stays referenced (not copied): keep it alive while in use
    ActRow row(int r) const;
    int n() const { return n_; }
private:
    int n_ = 0, rows_ = 0;
    std::vector<int8_t> q_;
    std::vector<float> d_, ds_;
    std::vector<int16_t> s16_;
    std::vector<float> d8_, ds16_;
    std::vector<const float*> x_;
};
void quantize_act(const float* x, int n, int8_t* q, float* d, float* ds, int16_t* s16);   // the reference quantizer

// ---- row products -----------------------------------------------------------------------------------------------
constexpr int kMaxTok = 4;          // tokens a single row pass serves (callers split more into groups of 4)
bool type_ok(int type);             // weight types the row products read (all levels)
// out[t][r] = row r of W (rows of n numbers, `rs` bytes apart) . input t, for r < nrows and t < ntok (1..kMaxTok).
void rows(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int ntok, float* const* out);
void rows_level(int level, int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int ntok,
                float* const* out);   // the same at a given level (tests, benchmarks)

// ---- thread pool --------------------------------------------------------------------------------------------------
// The calling thread works too. Tasks are taken one at a time from a shared counter, so a slow core (an E-core, a
// core busy with something else) just takes fewer of them: no thread is pinned and nothing assumes equal cores.
// Pinning, priorities and core-type queries are OS calls and belong in src/platform/ (not here).
// Pinning, priorities and core-type queries are OS calls and belong in src/platform/ (not here): the optional
// ThreadInit runs first on each pool thread (thread 1 ..), so the platform layer can set them without this code
// knowing; nothing here assumes a thread is on a fast core.
using ThreadInit = void (*)(int thread, void* user);
class Pool {
public:
    explicit Pool(int threads, ThreadInit init = nullptr, void* init_user = nullptr);   // threads incl. the caller (>= 1)
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    int threads() const { return n_; }
    // fn(ctx, task, thread) for task in [0, n_tasks); returns when all are done.
    void run(int n_tasks, void (*fn)(void* ctx, int task, int thread), void* ctx);
    template <class F> void run(int n_tasks, F&& f) {
        run(n_tasks, [](void* c, int task, int th) { (*(F*)c)(task, th); }, (void*)&f);
    }
    // fn(ctx, thread) once on every thread at the same time (the caller is thread 0): code that splits work by its
    // thread index and meets at a Barrier (a family's CpuLayers::run). Never call run / run_each from inside.
    void run_each(void (*fn)(void* ctx, int thread), void* ctx);
    template <class F> void run_each(F&& f) {
        run_each([](void* c, int th) { (*(F*)c)(th); }, (void*)&f);
    }
    struct Impl;
private:
    int n_;
    Impl* im_;
};

// A reusable meeting point for `n` threads (run_each). Spins briefly, then yields: on a machine with more busy threads
// than cores (a laptop, a shared box) a thread waiting for one that lost its core gives the core up.
class Barrier {
public:
    explicit Barrier(int n) : n_(n) {}
    void wait();
    int size() const { return n_; }
private:
    int n_;
    alignas(64) std::atomic<int> count_{0};
    alignas(64) std::atomic<uint32_t> phase_{0};
};

// ---- dense layers in RAM ------------------------------------------------------------------------------------------
// out[t * out_stride + r] = W[r] . x[t * x_stride ..] (+ bias[r]), r < nrows, t < ntok (any number of tokens).
void gemv(Pool& pool, int type, const uint8_t* w, size_t rs, int nrows, int n, const float* x, size_t x_stride,
          int ntok, float* out, size_t out_stride, const float* bias = nullptr);

// ---- experts in RAM -----------------------------------------------------------------------------------------------
enum class Act : uint8_t {
    SwiGlu,         // silu(g) * u; clamp > 0: DeepSeek V4 (g <= clamp, -clamp <= u <= clamp first)
    GeGlu,          // gelu_tanh(g) * u
    SwiGluOai,      // gpt-oss: g' = min(g, clamp), u' = clamp(u, +-clamp), g' * sigmoid(alpha g') * (u' + 1)
    Relu2,          // relu(u)^2 (no gate rows); clamp > 0: relu(clamp * tanh(u / clamp))^2
    SoftcapSwiGlu,  // alpha tanh(g / alpha) * beta tanh(u / beta) * sigmoid(g)
};
void act_apply(Act a, float clamp, float alpha, float beta, int n, const float* g, const float* u, float* out);

// One expert matrix set: expert e's row r at base + e * es + r * rs, of type `type`.
struct ExpertMat {
    const uint8_t* base = nullptr;
    int type = 0;
    size_t es = 0, rs = 0;
    const uint8_t* const* at = nullptr;   // expert e's rows start at at[e] instead (experts moved about by a RAM pool; read after `ahead`)
    const uint8_t* expert(int e) const { return at ? at[e] : base + (size_t)e * es; }
    const float* scale = nullptr;   // host, per expert (NVFP4 files: the product times scale[e]); may be null
    const float* bias = nullptr;    // host, per expert rows (gpt-oss); expert e's at bias + e * bias_es
    size_t bias_es = 0;
    const int32_t* bias_of = nullptr;   // expert e's bias row is bias_of[e]'s (a RAM part holds some experts, the biases all of them); null: e's
    const float* bias_row(int e) const { return bias ? bias + (size_t)(bias_of ? bias_of[e] : e) * bias_es : nullptr; }
};

struct ExpertLayerCpu {
    int xw = 0, ff = 0, d = 0;      // input width, expert width, output width
    ExpertMat gate_up;              // joined [gate rows; up rows] (2 ff rows), or base == null and gate / up apart
    ExpertMat gate, up, down;       // Relu2: only up (and down)
    Act act = Act::SwiGlu;
    float clamp = 0, alpha = 0, beta = 0;
    // experts whose bytes may be on the drive (a mapped file): told which ones the picks need (each once; by their index
    // in the matrices above), before they are read. False: they can't be had, the job fails
    bool (*ahead)(void* user, const int* experts, int n) = nullptr;
    void* ahead_user = nullptr;
};

// Reusable working memory for one layer's worker (grows only; no allocation in steady state).
struct ExpertScratch {
    ActBuf xin;                     // the tokens' inputs, quantized
    ActBuf pick;                    // each pick's activation, quantized
    std::vector<float> gu;          // [n_tok * nu][2 ff]
    std::vector<float> act;         // [n_tok * nu][ff]
    std::vector<int> order, group_start;   // picks grouped by expert
    std::vector<int> group_expert;
    std::vector<float> tmp;         // per thread down products
};

// out[t * d + r] = sum over k < nu with ids[t * nu + k] >= 0, in k order, of w[t * nu + k] * expert(ids)(x_t)[r].
// x: [n_tok][xw]. Picks of the same expert by several tokens read its weights once.
bool expert_block(Pool& pool, const ExpertLayerCpu& L, int n_tok, int nu, const float* x, const int32_t* ids,
                  const float* w, float* out, ExpertScratch& s);
// The same picks, each pick's own result unweighted and not summed: out[(t * nu + k) * d + r] = expert(ids)(x_t)[r]
// for ids[t * nu + k] >= 0 (other rows untouched; w is not read). For the card's fixed-order combine
// (engine/kernels/mailbox.cuh): it adds every pick, from VRAM or RAM, in pick order with its own weight, so a token's
// sum is the same whichever side ran each expert.
bool expert_picks(Pool& pool, const ExpertLayerCpu& L, int n_tok, int nu, const float* x, const int32_t* ids,
                  float* out, ExpertScratch& s);

// The mailbox job of one layer (contracts/include/tlm/mailbox.h): reads n_tok, ids, w, x; maps each id through
// ram_index (expert id -> index into L's tensors, or -1: not in RAM; null: identity); writes out. Does not touch
// `done` (the worker publishes it after its release fence).
// per_pick: the out array holds [n_tok][n_used][out_dim] (expert_picks; the card's mailbox.cuh sizes it with mbx_size),
// else [n_tok][out_dim] (expert_block).
bool mailbox_job(Pool& pool, Mailbox* mb, const ExpertLayerCpu& L, const int32_t* ram_index, ExpertScratch& s,
                 std::vector<int32_t>& ids_tmp, bool per_pick = false);

// ---- attention over context memory in RAM -------------------------------------------------------------------------
struct KvCache {
    int type = 1;                   // tlm::T_F16, T_Q8_0, T_Q5_0, T_Q4_0 or T_F32 (same for k and v)
    const uint8_t* k = nullptr;     // position slot s, kv head h: k + s * k_row + h * k_head (bytes)
    const uint8_t* v = nullptr;
    size_t k_row = 0, k_head = 0, v_row = 0, v_head = 0;
    int n_kv = 0;                   // positions held: 0 .. n_kv-1 (ring: the last `ring` of them)
    int ring = 0;                   // > 0: position p lives in slot p % ring
};

struct AttnParams {
    int n_head = 0, n_kv_head = 0, hd_k = 0, hd_v = 0;
    float scale = 0;                // score = scale * q.k (0: 1/sqrt(hd_k))
    float softcap = 0;              // > 0: score = softcap * tanh(score / softcap)
    int window = 0;                 // > 0: a query at p sees keys at p-window+1 .. p
    bool causal = true;             // false: every held position (encoders)
    const float* sinks = nullptr;   // [n_head] or null: one extra logit per head in the softmax's sum, no value
};

// q: [n_tok][n_head][hd_k] f32 (token t at q + t * q_stride; 0: n_head * hd_k), qpos[t] = token t's position;
// out: [n_tok][n_head][hd_v] (token t at out + t * out_stride; 0: n_head * hd_v).
struct AttnScratch { std::vector<float> part, work, qs; std::vector<int> lo, hi; };
void attention(Pool& pool, const AttnParams& p, const KvCache& kv, int n_tok, const float* q, const int32_t* qpos,
               float* out, AttnScratch& s, int level = -1, size_t q_stride = 0, size_t out_stride = 0);

// Context-memory rows: the types a cache in RAM may hold, the bytes of one head of hd numbers, and the writer (the
// formats' own rounding: f16 to nearest even; q8_0 d = max|x| / 127, codes rounded half away from zero; q4_0 / q5_0
// d = (the number of largest magnitude) / -8 or / -16, codes truncated after + 8.5 or + 16.5, as every GGUF engine
// writes them, so a cache written here reads the same on the card and back). hd: a multiple of 32 for the block types.
bool kv_type_ok(int type);
size_t kv_head_bytes(int type, int hd);
void kv_store(int type, const float* x, int hd, uint8_t* dst);
uint16_t f32_to_f16(float f);

// ---- internal tables (one per level) --------------------------------------------------------------------------------
constexpr int kAttnStep = 32;       // positions an attention tile scores at a time
struct AttnTile {                   // one kv head, a run of slots, the queries of its group
    const AttnParams* p;
    const KvCache* kv;
    int kvh;
    int s0, s1;                     // slots [s0, s1) hold positions pos0 .. pos0 + (s1 - s0) - 1
    int pos0;
    int nq;                         // queries: g * n_tok + t ... (g: head within the group)
    const float* const* q;          // nq pointers to hd_k floats, already times the scale
    const int* lo;                  // per query: first and last position it may see
    const int* hi;
    float* m;                       // out per query: running max, sum, and hd_v sums (unnormalised)
    float* l;
    float* acc;
    float* scratch;                 // attn_scratch_floats(nq, hd_k, hd_v) floats, the thread's own
};
inline size_t attn_scratch_floats(int nq, int hk, int hv) {
    return (size_t) nq * kAttnStep + (size_t) kAttnStep * ((hk + 15) / 16 * 16 + (hv + 15) / 16 * 16) + 64;
}
// Code tables for the IQ1/IQ2/IQ3, ternary and 1-/2-bit formats, built once from engine/quant.h's code books and shared by
// every level (data only). A "row" packs 8 codes into a uint64 (byte i = code i) or 4 into a uint32, so a level's
// decoder takes a group of 8 numbers with one or two loads.
struct CodeTabs {
    uint64_t g2xxs[256], g2xs[512], g2s[1024];     // IQ2 rows: levels 8 / 25 / 43
    uint64_t g1s8[2048];                           // IQ1 rows times 8: -8 / 0 / 8 (the delta adds -1 or +1 to each)
    uint32_t g3xxs[256], g3s[512];                 // IQ3 rows: 4 codes each
    uint64_t sign7[128];                           // 7 sign bits + parity -> 0xff in the bytes to negate
    uint64_t sign8[256];                           // a plain sign byte -> the same mask
    uint64_t q1[256];                              // Q1_0: a byte -> 8 codes of +-1
    uint32_t q2[256];                              // Q2_0: a byte -> 4 codes of -1..2
    int8_t tq1[5][256];                            // TQ1_0: trit n of a base-3 byte, -1..1
};
const CodeTabs& code_tabs();

struct Kernels {
    void (*rows)(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int ntok, float* const* out);
    bool (*type_ok)(int type);
    void (*attn_tile)(const AttnTile& t);
    // rows with each token's sums independent of ntok (the AVX-512 levels' 2-unit core changes the order from 2 tokens
    // on): what expert_picks uses, so a token's numbers are the same whatever window or expert group it is in
    void (*rows_same)(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int ntok, float* const* out);
};
const Kernels& kernels(int level);

} // namespace cpu
} // namespace tlm
