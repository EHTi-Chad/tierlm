// qwen4exp family: the decode step's host side (see q4x.h). One source for CUDA (nvcc / clang), HIP (hipcc) and the
// host emulator of the tests (TLM_HOST_EMU: compiled as C++, kernels run on engine/kernels/kemu.h). The kernels are
// line m's library (engine/kernels, "Qwen4 step" in its README) plus the few in q4x_kernels.cuh.
//
// Structure: record() enqueues a whole step (~15 kernels a DeltaNet layer, ~20 an
// attention layer), with window widths 1-16: every buffer has 16 columns, every kernel reads n from the Step in device
// memory, and the grids are sized by the recorded width.
#include "q4x.h"
#include "q4x_kernels.cuh"
#include "q4x_dflash.cuh"
#include "q4x_hcfused.cuh"
#include "q4x_hcread.cuh"
#include "q4x_hc_st.cuh"
#include "../../kernels/wgemv_epi.cuh"
#include "../../kernels/wtc.cuh"
#include "../../kernels/wexp_tc.cuh"
#include "../../kernels/wexp_pipe.cuh"
#include "../../kernels/attn_in.cuh"
#include "../../kernels/gdn_mid.cuh"
#include "../../kernels/hc.cuh"
#include "../../kernels/router.cuh"
#include "../../kernels/experts.cuh"
#include "../../kernels/gdn.cuh"
#include "../../kernels/attn.cuh"
#include "../../kernels/sampler.cuh"
#include "../../kernels/mailbox.cuh"
#include "../../kernels/prefill_moe.cuh"
#include "../../kernels/prefill_gdn.cuh"
#include "../../kernels/prefill_hc.cuh"
#include "../../kernels/prefill_hc16.cuh"
#include "q4x_pf16.cuh"
#include "../../kernels/gemm_q8.cuh"
#include "../../kernels/attn_t.cuh"
#include "../../kernels/attn_r.cuh"
#include "../../kernels/attn_u.cuh"
#include "../../kernels/attn_st.cuh"
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU) && defined(TLM_HAS_ATTN_R)
#include "../../kernels/prefill_row1.cuh"
#define TLM_Q4X_ATTN2 1                                 // (TIERLM_Q4X_PREFILL_ATTN2's kernels are compiled in)
#endif
#include "../../kernels/gdn_tc.cuh"
#include "../../kernels/prefill_gdn2.cuh"
#include "../../kernels/mla.cuh"
#include "../../kernels/gemm_fp4.cuh"
#include "../../kernels/gemm_u8.cuh"
#include "../../kernels/gemm_st.cuh"
#include "../../kernels/gemm_i8.cuh"
#include "../../kernels/gemm_i8o.cuh"
#if defined(TLM_NV4)
#include "../../kernels/gemm_nv4.h"
#endif
#include "../../kernels/prefill_attn.cuh"
#include "../nemochonk/nc_kernels.cuh"
#include "../nemochonk/nc_prefill.cuh"
#include "../gptoss/gpo_kernels.cuh"
#include "../gemma4/g4_kernels.cuh"
#include "../deepseek4/d4_kernels.cuh"
#include "../nemotron/nm_kernels.cuh"
#include "../inkling/ink_kernels.cuh"
#include "../sensenova/sn_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <string>
#include <vector>

#if defined(TLM_HIP) && !defined(TLM_HOST_EMU)
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#define cudaEventCreate hipEventCreate
#define cudaFuncSetAttribute hipFuncSetAttribute
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventSynchronize hipEventSynchronize
#define cudaStreamQuery hipStreamQuery
#endif
#include <chrono>

#if defined(TLM_HOST_EMU)
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
#endif

namespace tlm {
namespace q4x {
#if defined(TLM_HOST_EMU)
extern const float * emu_check_logits;
const float * emu_check_logits = nullptr;                   // (tests) check()'s logits given, [n][n_vocab]: no window is run
#endif

// ---- the few runtime calls, three ways ----
#if defined(TLM_HOST_EMU)
typedef void * rstream_t;
enum CopyKind { H2D, D2H, D2D };
static bool r_alloc(void ** p, size_t n) { *p = std::calloc(1, n < 16 ? 16 : n); return *p != nullptr; }
static void r_free(void * p) { std::free(p); }
static bool r_alloc_host(void ** p, size_t n) { return r_alloc(p, n); }
static void r_free_host(void * p) { std::free(p); }
static bool r_alloc_mapped(void ** host, void ** dev, size_t n) { if (!r_alloc(host, n)) return false; *dev = *host; return true; }
static void r_copy(void * d, const void * s, size_t n, CopyKind, rstream_t) { std::memcpy(d, s, n); }
static void r_zero(void * d, size_t n, rstream_t) { std::memset(d, 0, n); }
static bool r_sync(rstream_t, std::string &) { return true; }
static void r_kick(rstream_t) {}
#else
typedef cudaStream_t rstream_t;
enum CopyKind { H2D, D2H, D2D };
// (the zeroing runs on the legacy default stream, which the engine's non-blocking streams don't wait for: without the
// synchronize, a copy queued on the engine's stream right after (the commit table, the drafter's ring positions, the RAM
// experts' homes) could land first and be zeroed after it: the 5090's null-pointer read in k_gdn_commit_all, Dec 21)
static bool r_alloc(void ** p, size_t n) {
    if (cudaMalloc(p, n < 16 ? 16 : n) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return cudaMemset(*p, 0, n < 16 ? 16 : n) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}
static void r_free(void * p) { cudaFree(p); }
static bool r_alloc_host(void ** p, size_t n) { if (cudaMallocHost(p, n < 16 ? 16 : n) != cudaSuccess) { (void) cudaGetLastError(); return false; } std::memset(*p, 0, n); return true; }
static void r_free_host(void * p) { cudaFreeHost(p); }
// mapped pinned memory the card reads and writes over the bus (the RAM experts' mailboxes); HIP: coherent, or the card's
// writes would wait in its L2 until the kernel ended (engine/kernels/MAILBOX_INTEGRATION.md)
static bool r_alloc_mapped(void ** host, void ** dev, size_t n) {
#if defined(TLM_HIP)
    const unsigned flags = cudaHostAllocMapped | hipHostMallocCoherent;
#else
    const unsigned flags = cudaHostAllocMapped;
#endif
    if (cudaHostAlloc(host, n, flags) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    std::memset(*host, 0, n);
    if (cudaHostGetDevicePointer(dev, *host, 0) != cudaSuccess) { (void) cudaGetLastError(); cudaFreeHost(*host); *host = nullptr; return false; }
    return true;
}
#if defined(TLM_HIP)
// AMD on Windows (read in ROCm's source, hip_memory.cpp ihipMemcpy: run on no Radeon yet): a copy to the card from ordinary memory is not queued, the
// call waits until the card has done everything before it; NVIDIA's takes the bytes and returns. A reply makes such copies between a check and the
// next guess (the draft vocabulary's new words), so each one stopped the host until the guess queued behind the check had ended. Small ones go through
// page-locked memory of ours instead, which is queued: 4 MB used in turn, and what was put there since the last wait never outgrows it (past that the
// copy is made the old way, which waits, and the count starts again). Not while a list is being recorded: a recorded copy reads its source at every
// replay. TIERLM_AMD_STAGE=0: the driver's own way.
static std::atomic<size_t> r_staged{0};                     // bytes put in the ring since something last waited for the stream
static bool r_copy_staged(void * d, const void * s, size_t n, rstream_t st) {
    constexpr size_t kRing = 4u << 20, kMost = 256u << 10;
    static const bool off = std::getenv("TIERLM_AMD_STAGE") && std::getenv("TIERLM_AMD_STAGE")[0] == '0';
    if (off || n == 0 || n > kMost) return false;
    hipPointerAttribute_t at;
    if (hipPointerGetAttributes(&at, s) == hipSuccess) return false;       // (the runtime's own memory, page-locked or the card's: queued as it is)
    (void) hipGetLastError();
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(st, &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) { (void) hipGetLastError(); return false; }
    static std::mutex mu;
    static char * ring = nullptr;
    static bool tried = false;
    static size_t at_b = 0;
    std::lock_guard<std::mutex> l(mu);
    if (!tried) {
        tried = true;
        void * p = nullptr;
        if (hipHostMalloc(&p, kRing, hipHostMallocDefault) == hipSuccess) ring = (char *) p; else (void) hipGetLastError();
        if (ring) std::fprintf(stderr, "engine: small copies from ordinary memory go through page-locked memory and are queued (TIERLM_AMD_STAGE=0: the driver's way, which waits for the card)\n");
    }
    const size_t need = (n + 63) & ~(size_t) 63;
    const size_t skip = at_b + need > kRing ? kRing - at_b : 0;                            // (the ring's end, left unused this time round: counted too)
    if (!ring || r_staged.load() + skip + need > kRing) { r_staged.store(0); return false; }   // (the old way waits for the stream: the ring is free again)
    if (skip) at_b = 0;
    std::memcpy(ring + at_b, s, n);
    if (hipMemcpyAsync(d, ring + at_b, n, hipMemcpyHostToDevice, st) != hipSuccess) { (void) hipGetLastError(); return false; }
    at_b += need; r_staged.fetch_add(skip + need);
    return true;
}
#endif
static void r_copy(void * d, const void * s, size_t n, CopyKind k, rstream_t st) {
#if defined(TLM_HIP)
    if (k == H2D && r_copy_staged(d, s, n, st)) return;
#endif
    cudaMemcpyAsync(d, s, n, k == H2D ? cudaMemcpyHostToDevice : k == D2H ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, st);
}
static void r_zero(void * d, size_t n, rstream_t st) { cudaMemsetAsync(d, 0, n, st); }
// what is queued starts now (Windows' driver may hold launches back until something waits for them)
#if defined(TLM_HIP)
// AMD on Windows (read in ROCm's source, hip_stream.cpp and palvirtual.cpp; run on no Radeon yet): asking a stream whether it is done puts a marker in
// its queue that the runtime's worker thread waits at until the card has finished, so what is launched next (the guess behind a check) is not even
// written for the card before then. Recording an event hands over what is queued and waits for nothing. TIERLM_AMD_KICK=0: the question, as before.
static void r_kick(rstream_t st) {
    static const bool ask = std::getenv("TIERLM_AMD_KICK") && std::getenv("TIERLM_AMD_KICK")[0] == '0';
    static thread_local hipEvent_t ev = nullptr;
    static thread_local bool no_ev = false;
    if (!ask && !ev && !no_ev && hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) { (void) hipGetLastError(); ev = nullptr; no_ev = true; }
    if (!ask && ev) { if (hipEventRecord(ev, st) != hipSuccess) (void) hipGetLastError(); return; }
    if (hipStreamQuery(st) != hipSuccess) (void) hipGetLastError();
}
#else
static void r_kick(rstream_t st) { if (cudaStreamQuery(st) != cudaSuccess) (void) cudaGetLastError(); }
#endif
static bool r_sync(rstream_t st, std::string & err) {
    const cudaError_t e = cudaStreamSynchronize(st);
#if defined(TLM_HIP)
    r_staged.store(0);
#endif
    if (e != cudaSuccess) { err = std::string("the step failed: ") + cudaGetErrorString(e); return false; }
    return true;
}
#endif

// The weight types the kernels are built for (each kernel template is made once a type and a card: keep the list to
// what the supported files use; another type refuses at create and the old path runs the model)
#if defined(TLM_DEV_NM)                                          // (developers: the same, for Nemotron 3.5's two files alone)
#define Q4_TYPES(X) X(T_Q8_0) X(T_NVFP4) X(T_Q4_K) X(T_Q6_K) X(T_IQ4_NL)
#define IQ_TYPES(X) X(T_IQ2_XXS)
#define NC_TYPES(X) X(T_Q4_K) X(T_IQ4_NL) IQ_TYPES(X)
#elif defined(TLM_DEV_INK)                                       // (developers: the same, for Inkling 2's file alone)
#define Q4_TYPES(X) X(T_Q8_0) X(T_NVFP4)
#define NC_TYPES(X) X(T_Q8_0)
#define IQ_TYPES(X)
#elif defined(TLM_DEV_TYPES)                                     // (developers: a quick build for the files at hand)
#define Q4_TYPES(X) X(T_Q8_0) X(T_MXFP4) X(T_NVFP4) X(T_Q4_K) X(T_Q5_1) X(T_Q6_K)
#define NC_TYPES(X) X(T_MXFP4) X(T_Q8_0)
#define IQ_TYPES(X)
#else
// The routed experts' types, NemoChonk's and Qwen4's: also the 1- to 3-bit formats the small files use (Q2_0: Flash-Next's UD-IQ3_XXS)
#define IQ_TYPES(X) X(T_IQ1_S) X(T_IQ1_M) X(T_IQ2_XXS) X(T_IQ2_XS) X(T_IQ2_S) X(T_IQ3_XXS) X(T_IQ3_S) X(T_Q2_0)
#define NC_TYPES(X) Q4_TYPES(X) IQ_TYPES(X)
#define Q4_TYPES(X) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_0) X(T_Q2_K) X(T_Q3_K) X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) \
    X(T_IQ4_NL) X(T_IQ4_XS) X(T_MXFP4) X(T_NVFP4)
#endif
// The context memory's types (the app's KV cache setting)
#if defined(TLM_DEV_NM) || defined(TLM_DEV_INK)
#define KV_TYPES(X) X(KV_F16, "f16") X(KV_Q8_0, "q8_0")
#else
#define KV_TYPES(X) X(KV_F16, "f16") X(KV_Q8_0, "q8_0") X(KV_Q5_0, "q5_0") X(KV_Q4_0, "q4_0") X(KV_F32, "f32")
#endif
static bool nc_type_ok(int t) {
#define X(T) if (t == T) return true;
    NC_TYPES(X)
#undef X
    return false;
}
static bool qtype_ok(int t) {
#define X(T) if (t == T) return true;
    Q4_TYPES(X)
#undef X
    return false;
}
static bool iq_type(int t) {
#define X(T) if (t == T) return true;
    IQ_TYPES(X)
#undef X
    return false;
}
// Qwen4's routed experts (TIERLM_Q4X_IQ=0: a file with IQ1 to IQ3 or Q2_0 experts is refused, the old engine runs it)
static bool ex_type_ok(int t) {
    static const bool iq = !(std::getenv("TIERLM_Q4X_IQ") && std::getenv("TIERLM_Q4X_IQ")[0] == '0');
    return qtype_ok(t) || (iq && iq_type(t));
}
static bool ftype_ok(int t) { return t == T_F32 || t == T_F16 || t == T_BF16; }
static int blk_of(int t) { return qtype_info(t).blk; }

static size_t mat_bytes(const Mat & m) { return m.ne2 > 1 ? m.nb2 * (size_t) m.ne2 : m.nb1 * (size_t) m.ne1; }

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
    rstream_t stream{}, side{};
#if !defined(TLM_HOST_EMU)
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    cudaGraphExec_t graphs[5][WMAX + 1] = {};   // a step, an undoable check, a prompt's window (no_head); several conversations' step, their window without the head
    int cc_major = 0;
#endif
    bool pdl = false;
    bool pending_undo = false;
    int pending_n = 0;

    // ---- working memory (one arena) ----
    void * arena = nullptr;
    bool own_arena = false;
    std::vector<void *> extra;          // own allocations besides the arena (F32 copies of 16-bit taps)
    std::vector<std::pair<void *, size_t>> extra_dev;   // other own device allocations (the commit table)
    float * X = nullptr, * xn = nullptr, * sd = nullptr, * inj = nullptr, * injf = nullptr, * h = nullptr;
    A8g * xq = nullptr, * hq = nullptr, * oq = nullptr, * actq = nullptr, * pleq = nullptr;
    std::vector<float *> proj, dcv, bab;           // per DeltaNet layer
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
    Step * d_mstep = nullptr;           // the MTP block's own step numbers
    Step * h_mstep = nullptr;
    float * m_e = nullptr, * m_h = nullptr, * m_a = nullptr, * m_hout = nullptr, * m_logits = nullptr, * m_pick = nullptr;   // device
    A8g * m_enq = nullptr, * m_hnq = nullptr;
    uint8_t * sh_head = nullptr; int32_t * sh_ids = nullptr; int * sh_n = nullptr; float * sh_logits = nullptr; float * sh_full = nullptr;
    std::vector<int32_t> sh_host; std::vector<uint8_t> sh_in;    // the shortlist's ids, membership by id
    long st_in = 0, st_same = 0, st_out = 0;
    float * hm_e = nullptr, * hm_h = nullptr, * hm_hout = nullptr, * hm_logit = nullptr, * hm_pick = nullptr;              // pinned
    ShCols * d_sh = nullptr, * h_sh = nullptr;   // (Model::n_seq > 1) the columns of a step several conversations share
    const ShCols * shc = nullptr;          // d_sh while such a step is recorded, else null
    const int * sh_base() const { return shc ? shc->base : nullptr; }
    Step * cur = nullptr;                  // the Step the kernels being recorded read (d_step or d_mstep)
    // the accept step (check): sampler scratch, the job's inputs, the report.
    // One block of inputs a check, copied to the card at the start of its graph: the sampler's job (settings, sizes and
    // pointers) with its lists, so the graph is the same whatever the settings. Lists of draft candidates past kQs
    // entries (an MTP block sampled with a wide top_k) go in c_q, by a graph of their own (cgraphs[1]).
    static constexpr int kQs = 64;
    static_assert(DFL_NEXT_U >= kSmpDraws + WMAX, "the uniforms of a guess behind a check");
    struct CheckIn {
        SmpJob job;
        int32_t tok[kSmpRows], flag[kSmpRows], n_guess, qn[kSmpRows];
        uint32_t draws[kSmpDraws];
        int32_t banned[kCheckBanned], recent[kCheckRecent];
        struct { int32_t id[kQs]; float p[kQs]; } q[kSmpRows];     // (last: a check of W tokens copies W - 1)
    };
    struct CheckOut { SmpKeepReport rep; int32_t drawn; };
    uint8_t * smp_scr = nullptr; CheckIn * c_in = nullptr, * hc_in = nullptr; SmpDraftCand * c_q = nullptr, * hc_q = nullptr;
    CheckOut * c_out = nullptr, * hc_out = nullptr;
    // (mtp_chain_dist) a job a guess, each with its own row, and the numbers they are drawn with
    struct ChainIn { SmpJob job[WMAX]; uint32_t draws[2 * WMAX]; };
    ChainIn * ch_in = nullptr, * hch_in = nullptr; SmpRow * hch_row = nullptr;
    bool check_mode = false;
    int * rcnt = nullptr, * ecnt = nullptr;
    int * eplan = nullptr;                 // (wave 8) the router's expert plan (router.cuh)
    float * tcws = nullptr; int * tctk = nullptr;   // (wave 8) tensor-core split-K sums and tile tickets (wtc.cuh v2)
    static constexpr size_t kTcWs = (size_t) 1 << 20, kTcTk = 4096;
    // TIERLM_Q4X_EXP2 (on; =0: off): NVFP4 experts on the f16 tensor cores through a producer / consumer pipeline (engine/kernels/
    // wexp_pipe.cuh), the shared expert's work in the same two launches. NVIDIA cards with sm_90+ (else as without it).
    // xp_h: gate/up's output, f16 [c][topk + 1][max(F, Fs)]; xp_cnt: down's counters [E / 16].
    bool xp_on = env_on("TIERLM_Q4X_EXP2");
    bool xp_told = false;
    uint16_t * xp_h = nullptr; int * xp_cnt = nullptr;
    int xp_fit_gu = 8, xp_fit_dn = 16;      // blocks that fit the card at once
    // TIERLM_Q4X_EX_HALF=1: the pipelined experts in half-size items, blocks of half the warps (wexp_pipe.cuh): the same bits. Off: not timed on the 5090 yet
    bool xp_half = env_asked("TIERLM_Q4X_EX_HALF"), xph_told = false, xph_no = false;
    // Six reply switches (GDN_ONE, PLAN_FAST, ATTN_ONE, TAPS_ONE, COMMIT_ASYNC, GROUP) and the direct picks: on for Qwen4 on an RTX 50, =0 turns one
    // off; elsewhere off unless asked for (reply_switches(), called by build(); rebuild/results/5090-2026-12-29-replies)
    // TIERLM_Q4X_GDN_ONE=1: DeltaNet's middle in a check a block a head (gdn_mid.cuh): the same bits. (Not TIERLM_Q4X_GDN_MID, the older fused launch.)
    bool gdn_one = env_asked("TIERLM_Q4X_GDN_ONE");
    bool gdn1_told = false, gdn1_no = false;
    // TIERLM_Q4X_PLAN_FAST=1: the router lists the experts' groups without a walk (router_plan.cuh): the same plan
    bool plan_fast = env_asked("TIERLM_Q4X_PLAN_FAST");
    bool plan_told = false, plan_no = false;
    // TIERLM_Q4X_ATTN_ONE=1: attention's five input products in one launch (attn_in.cuh): the same bits; N > 1: only in windows of up to N tokens
    // (an RTX 5080: faster up to 4, slower from 8; a 5090: 0.1 ms a check faster. By default only on cards of its size)
    bool attn_one = std::getenv("TIERLM_Q4X_ATTN_ONE") && std::atoi(std::getenv("TIERLM_Q4X_ATTN_ONE")) > 0, attn_told = false, attn_no = false;
    const int attn_one_w = [] { const char * e = std::getenv("TIERLM_Q4X_ATTN_ONE"); const int v = e ? std::atoi(e) : 0; return v > 1 ? v : WMAX; }();
    float * yd = nullptr, * yex = nullptr;
    int32_t * picks = nullptr, * h_picks = nullptr;   // (Options::want_picks) [n_layer][WMAX][n_expert_used], the card's and the host's
    A8g * shq = nullptr;
    // pinned host memory (standalone)
    Step * h_step = nullptr;
    float * h_embd = nullptr, * h_ple = nullptr, * h_logits = nullptr, * h_idx = nullptr, * h_hid = nullptr, * h_taps = nullptr;
    float * hid = nullptr, * taps = nullptr;              // device: drafter inputs (Options::want_hidden, tap_layers)
    // TIERLM_Q4X_TAPS_ONE=1: a tap layer's rows in one launch (k_tap_rows) instead of a copy a token, and a check copies to the host once, the taps only
    // when its caller reads them
    bool taps_one = env_asked("TIERLM_Q4X_TAPS_ONE");
    bool taps_host = true, taps_told = false;               // (the check being recorded: its taps go to the host)
    int32_t * h_tok = nullptr;
    // TIERLM_Q4X_MEM_LOG=1 (developers): the card's free memory as the engine is made and each graph captured
    static bool mem_log() { static const bool on = std::getenv("TIERLM_Q4X_MEM_LOG") && std::getenv("TIERLM_Q4X_MEM_LOG")[0] == '1'; return on; }
    size_t mem_last = 0;
    void mem_note(const char * what, int w = 0) {
#if !defined(TLM_HOST_EMU)
        if (!mem_log()) return;
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) mem_last = fr, std::fprintf(stderr, "engine memory: %zu MB free, %s %d\n", fr >> 20, what, w);
#else
        (void) what; (void) w;
#endif
    }
    // ---- experts in RAM (Layer::slot_of): per split layer its mailbox (mapped), slot_of and the kernels' state ----
    // (sc_*: NVFP4's per-expert scales, gate_up / gate / up / down: by expert id on the host, by VRAM slot on the card)
    struct Ramx {
        int layer = -1; void * host = nullptr; Mailbox * dev = nullptr; int32_t * slot_of = nullptr; int * st = nullptr; size_t bytes = 0;
        int cap = 0;                                       // VRAM slots (0: every expert of the layer is in RAM)
        std::vector<float> sc_id[4], sc_slot;              // [n_expert] each; [4][cap], what the card has
        float * sc_dev = nullptr;                          // [4][cap], or null: a file without scales, or no slots
        int32_t * exp_of = nullptr;                        // gpt-oss: the expert in each slot [cap] on the card (its biases go by expert)
        std::vector<int32_t> exp_host;
        std::vector<int32_t> so_host;                      // slot_of as the host last gave it (the prompt's plan)
        // the card's share of the experts in RAM (mailbox.cuh k_mbx_fetch): where they lie, by expert, and their scales. parts 0: the worker does them all
        int parts = 0; const uint8_t * src_h[4] = {}, * src[4] = {}; int64_t part_bytes[4] = {};
        int which[4] = {};                                 // part -> gate_up, gate, up, down
        int32_t * ram_of = nullptr; std::vector<int32_t> ram_host;
        float * sc_all = nullptr;                          // [4][n_expert] by id, or null
    };
    void ram_experts(Ramx & rx, const int32_t * so) {      // (as ram_scales: copied on the engine's stream; the caller syncs)
        if (!rx.exp_of) return;
        std::fill(rx.exp_host.begin(), rx.exp_host.end(), 0);
        for (int e = 0; e < m.n_expert; ++e) if (so[e] >= 0 && so[e] < rx.cap) rx.exp_host[(size_t) so[e]] = e;
        r_copy(rx.exp_of, rx.exp_host.data(), rx.exp_host.size() * 4, H2D, stream);
    }
    // the scales of the experts now in VRAM, in slot order, to the card (copied on the engine's stream; the caller syncs)
    void ram_scales(Ramx & rx, const int32_t * so) {
        if (!rx.sc_dev) return;
        std::fill(rx.sc_slot.begin(), rx.sc_slot.end(), 1.0f);
        for (int k = 0; k < 4; ++k)
            if (!rx.sc_id[k].empty())
                for (int e = 0; e < m.n_expert; ++e)
                    if (so[e] >= 0 && so[e] < rx.cap) rx.sc_slot[(size_t) k * (rx.cap + share_max) + so[e]] = rx.sc_id[k][(size_t) e];
        r_copy(rx.sc_dev, rx.sc_slot.data(), rx.sc_slot.size() * 4, H2D, stream);
    }
    std::vector<Ramx> ramx;
    std::vector<int> ramx_of;           // layer (n_layer + 1 with the MTP block) -> index in ramx or -1
    int * r_selv = nullptr, * r_where = nullptr;   // shared scratch [16][topk]
    int * r_sel0 = nullptr; float * r_one = nullptr;        // (a dense model's feed-forward parts in RAM: expert 0, weight 1)
    float * r_ydummy = nullptr;         // experts.cuh's own combine goes here for split layers (nobody reads it)
    long long r_timeout = 0;
    struct RamGuard {                   // the worker armed around one step's work
        Impl * e; bool on, done = false;
        explicit RamGuard(Impl * x) : e(x), on(!x->ramx.empty() && x->o.ram_begin && x->o.ram_end) { if (on) e->o.ram_begin(e->o.ram_user); }
        bool finish() { done = true; return !on || e->o.ram_end(e->o.ram_user, false); }
        ~RamGuard() { if (on && !done) e->o.ram_end(e->o.ram_user, true); }
    };
    int sh_cap = 0;                     // the shortlist's capacity (the MTP chain's and the drafter's draft vocabulary)

    // ---- the DFlash drafter (Model::dfl) ----
    DflIn * d_din = nullptr, * h_din = nullptr;
    float * dtap = nullptr, * dx = nullptr, * dk = nullptr, * dv = nullptr;
    A8g * dtapq = nullptr, * dxq = nullptr;
    std::vector<uint16_t *> rk, rv;     // per layer: the ring's keys and values [R][KV D] f16
    int * ring_pos = nullptr;
    float * bres = nullptr, * bhid = nullptr, * bx = nullptr, * bx2 = nullptr, * bca = nullptr, * bcm = nullptr, * bq = nullptr, * bk = nullptr,
          * bv = nullptr, * bo = nullptr, * btmp = nullptr, * bg = nullptr, * bu = nullptr, * bemb = nullptr;
    A8g * bxq = nullptr, * bx2q = nullptr, * boq = nullptr, * bmq = nullptr;
    float * dlog = nullptr, * dval = nullptr, * dproj = nullptr, * dsure = nullptr, * dqp = nullptr;
    int32_t * dids = nullptr, * dtoks = nullptr;
    float * dout = nullptr;             // (dtoks, dsure, dids, dqp inside it)
    float * dtpv = nullptr; int32_t * dtpi = nullptr; int dtop_pieces = 1;   // (k_dfl_top_part's lists)
    // the attention split over the ring (k_dfl_attn_part / _merge; TIERLM_Q4X_DFL_ATTN=1: k_dfl_attn, one block a query)
    const bool dfl_attn_split = !(std::getenv("TIERLM_Q4X_DFL_ATTN") && std::getenv("TIERLM_Q4X_DFL_ATTN")[0] == '1');
    float * datt_m = nullptr, * datt_l = nullptr, * datt_acc = nullptr;
    int datt_gb = 1, datt_rows = 1, datt_npc = 1;
    float * h_dtaps = nullptr, * h_dout = nullptr;
    const uint16_t * d_pred = nullptr, * d_succ = nullptr;
    struct DflF { const float * in_norm, * post_norm, * q_norm, * k_norm, * abase, * mbase; };
    std::vector<DflF> dflf;
    const float * dfl_hnorm = nullptr, * dfl_norm = nullptr;
    std::vector<std::pair<void *, size_t>> dfl_extra;    // own allocations for the drafter (F32 copies, codebooks)
    std::vector<float> pend;            // context rows not yet written (host): pend_n rows from position pend_pos
    int pend_n = 0, pend_pos = 0, dfl_cap = 0, TW = 0;
    bool pend_dev = false;              // the pending rows are in dtap on the card (dfl_take_taps), not in pend
    DflIn * h_dinc = nullptr;           // (dfl_take_taps' own update: its inputs, apart from the guess's h_din)
    // a check's rows from the card written at once, before the host's next guess (TIERLM_Q4X_DFL_CTX_NOW=0: by the guess)
    const bool dfl_ctx_now = !(std::getenv("TIERLM_Q4X_DFL_CTX_NOW") && std::getenv("TIERLM_Q4X_DFL_CTX_NOW")[0] == '0');
    // TIERLM_Q4X_DFL_BESIDE=1: the drafter's context update and its next guess queued right behind a check, before the host knows what was kept: k_dfl_next makes
    // the guess's inputs on the card from the accept step's report. The host then compares what the card used (anchor, position, uniforms)
    // with what it would have sent; anything else and the guess is made again the usual way. Off: not timed on the 5090 yet
    const bool dfl_beside = env_asked("TIERLM_Q4X_DFL_BESIDE");
    DflNextIn * h_bin = nullptr, * d_bin = nullptr;         // (d_bin: where the card reads it; pinned host memory on NVIDIA)
    struct Beside { bool on = false, took = false, stale = false, sample = false; int pos0 = 0, keep = 0, pos = 0; int32_t anchor = -1; float u[WMAX] = {}; } bs;
    bool bs_rec = false, bs_fly = false, bs_told = false, bs_no = false;    // (one may still be running; the log lines were written)
    long bs_n = 0, bs_used = 0, bs_words = 0;
    bool dfl_emb_rows = false;          // the block from bemb's rows (dfl_debug; Drafter::embd unset: the anchor's row copied in)
    bool dfl_mask_rows = false;         // bemb's rows 1.. hold the mask token's
    float * h_demb = nullptr;           // pinned: the anchor's row
    // A prompt's rows for the drafter (dfl_context_many): so many rounds of dfl_cap rows are on their way at once, each with pinned
    // memory of its own. TIERLM_Q4X_DFL_PROMPT=0: one round at a time, waited for, as before
    static constexpr int kDflRounds = 16;
    const bool dfl_prompt = !(std::getenv("TIERLM_Q4X_DFL_PROMPT") && std::getenv("TIERLM_Q4X_DFL_PROMPT")[0] == '0');
    float * h_drows = nullptr;          // [kDflRounds][dfl_cap][TW] (null: the old way)
    Step * h_dsc = nullptr;             // [kDflRounds]
#if !defined(TLM_HOST_EMU)
    cudaEvent_t dfl_ev[kDflRounds] = {};    // a round's copies have left its memory
    cudaGraphExec_t dmgraph = nullptr;      // a round without its copies
    cudaEvent_t ev_chk = nullptr;           // (dfl_beside) a check's results are on the host
    cudaGraphExec_t bsgraphs[WMAX + 1] = {};    // [the check's tokens]
#endif

    // sizes
    int E = 0, HC = 0, S = 0, Hk = 0, Hv = 0, CD = 0, nh = 0, nkv = 0, hd = 0, K_ple = 0, n_gdn = 0, ss = 0, top = 0, vstride = 0;
    std::vector<int> gdn_index;         // layer -> DeltaNet index or -1
    GdnCommitLayer * gdn_tab = nullptr; // standalone: k_gdn_commit_all's table (device), one row a DeltaNet layer
    // The commit (DeltaNet memories, convolution inputs, n-gram history advanced by the kept tokens) runs off the
    // critical path (standalone, with gdn_tab): as its own graph on the side stream after a check or accept(), reading
    // its count from d_cmt, while the host and the drafter (MTP / DFlash graphs touch none of that state) go on; the
    // next step, check or prompt read waits for it on the card (wait_commit), the host only in settle().
    Step * d_cmt = nullptr, * h_cmt = nullptr;
    bool cmt_pending = false;
    // TIERLM_Q4X_COMMIT_ASYNC=1: the side-stream commit above; off: in the check's graph / accept()'s own graph with a
    // host sync, as before (it crashed DFlash checks on Dec 21; since the fixes of that week no fault in long chats on a 5080 and a 5090)
    bool cmt_told = false;
    bool cmt_async = std::getenv("TIERLM_Q4X_COMMIT_ASYNC") && std::getenv("TIERLM_Q4X_COMMIT_ASYNC")[0] == '1';
    int ple_layer = -1;

    // ---- check G: launches hashed as recorded ----
    struct Range { uintptr_t lo, hi; int id; };
    std::vector<Range> ranges;
    bool hashing = false;
    uint64_t hsh = 0;
    int nodes = 0;
    std::vector<GraphLine> glines;

    // ---- TIERLM_Q4X_PROF=N: GPU time per stage of step() / check() / accept(), a table every N calls of a kind and width
    // (stderr). Off (unset or 0): no marks are recorded, the graphs are the same as without it. On: each captured graph
    // carries an event at every stage boundary (CUDA: external event nodes; HIP: graphs off, events on the stream);
    // the event nodes cost a little and break PDL overlap at the boundaries, so the stages sum to a bit more than a run
    // without it. Emulator: host clock (the kernels run synchronously there). ----
    enum PStage { P_IN, P_EMBED, P_PLE, P_MIXA, P_GDN_IN, P_GDN, P_GDN_OUT, P_ATT_IN, P_ATT, P_ATT_OUT, P_MIXF, P_ROUTER,
                  P_EXPERTS, P_SHARED, P_COMMIT, P_MIXO, P_HEAD, P_ACCEPT, P_OUT, P_MIXUP, P_END, P_N };
    static const char * pname(int s) {
        static const char * n[P_N] = {"inputs (H2D)", "embed", "n-gram (PLE)", "mixer: attention", "DeltaNet in", "DeltaNet core",
            "DeltaNet out", "attention in", "attention core", "attention out", "mixer: ffn", "router+top-k", "experts", "shared expert",
            "commit", "last mixer", "head (vocab)", "accept (sampler)", "outputs (D2H)", "mixers' 2nd half", "end"};
        return n[s];
    }
    enum PKind { PK_DECODE, PK_WINDOW, PK_CHECK, PK_COMMIT, PK_N };
    int prof_every = [] { const char * e = std::getenv("TIERLM_Q4X_PROF"); const int v = e ? std::atoi(e) : 0; return v == 1 ? 64 : v < 0 ? 0 : v; }();
    bool prof_rec = false;                 // marks wanted in what is being recorded now (step / check / accept only)
    bool prof_capturing = false;
    std::vector<int> prof_lab;             // the stage of each mark of the current recording
    std::vector<int> prof_labs[PK_N][WMAX + 1];   // ... of each captured graph
    static constexpr int kProfEv = 2048;
#if defined(TLM_HOST_EMU)
    std::vector<double> prof_t;            // host clock at each mark
#else
    std::vector<cudaEvent_t> prof_ev;
#endif
    struct PAcc { double st[P_N] = {}; double wall = 0, in = 0, run = 0, out = 0; long n = 0; };
    PAcc prof_acc[PK_N][WMAX + 1];
    static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void pmark(int stage) {
        if (!prof_rec) return;
        const size_t i = prof_lab.size();
        if ((int) i >= kProfEv) return;
        prof_lab.push_back(stage);
#if defined(TLM_HOST_EMU)
        prof_t.resize(kProfEv);
        prof_t[i] = now_ms();
#else
        if (prof_ev.empty()) { prof_lab.pop_back(); return; }
#if defined(TLM_HIP)
        cudaEventRecord(prof_ev[i], stream);
#else
        cudaEventRecordWithFlags(prof_ev[i], stream, prof_capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
#endif
    }
    // the recording about to start: marks on, and (captured or not) the label list starts again
    // HIP: the timing events aren't put in graphs; the profiled run launches straight on the stream
#if defined(TLM_HIP)
    bool prof_uncaptured() const { return prof_every > 0; }
#else
    bool prof_uncaptured() const { return false; }
#endif
    void prof_begin(bool capturing) { if (!prof_every) return; prof_rec = true; prof_capturing = capturing; prof_lab.clear(); }
    void prof_stop(int kind, int W, bool captured) {
        if (!prof_rec) return;
        pmark(P_END);
        prof_rec = false;
        if (captured) prof_labs[kind][W] = prof_lab;
    }
    // after the stream was synchronised: the stage times of the run that just ended (labels: the graph's, or the
    // recording's when not captured), the host parts, and the table every prof_every calls
    void prof_take(int kind, int W, bool from_graph, double t_in, double t_run, double t_out, double t_end) {
        if (!prof_every) return;
        const std::vector<int> & lab = from_graph ? prof_labs[kind][W] : prof_lab;
        PAcc & a = prof_acc[kind][W];
        for (size_t i = 0; i + 1 < lab.size(); ++i) {
#if defined(TLM_HOST_EMU)
            const double ms = prof_t[i + 1] - prof_t[i];
#else
            float f = 0.0f;
            if (cudaEventElapsedTime(&f, prof_ev[i], prof_ev[i + 1]) != cudaSuccess) { (void) cudaGetLastError(); f = 0.0f; }
            const double ms = f;
#endif
            a.st[lab[i]] += ms;
        }
        a.in += t_run - t_in; a.run += t_out - t_run; a.out += t_end - t_out; a.wall += t_end - t_in;
        if (++a.n < prof_every) return;
        static const char * kn[PK_N] = {"plain step", "window (undo)", "check on the card", "accept (commit)"};
        double gpu = 0;
        for (int s = 0; s < P_N; ++s) gpu += a.st[s];
        const double d = (double) a.n;
        std::fprintf(stderr, "[q4x prof] %s, %d token%s, %ld calls: %.3f ms a call = host in %.3f + launch..sync %.3f + host out %.3f; "
                     "GPU stages %.3f ms (%.3f ms a token)\n", kn[kind], W, W > 1 ? "s" : "", a.n, a.wall / d, a.in / d, a.run / d, a.out / d,
                     gpu / d, gpu / d / W);
        for (int s = 0; s < P_N; ++s)
            if (a.st[s] > 0) std::fprintf(stderr, "[q4x prof]    %-18s %8.3f ms %5.1f%%\n", pname(s), a.st[s] / d, gpu > 0 ? 100.0 * a.st[s] / gpu : 0.0);
        a = PAcc{};
    }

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
    // (developers) TIERLM_GRAPH_HASH=2: with each graph's line, how many launches of each kernel and how many copies it holds
    const bool graph_names = std::getenv("TIERLM_GRAPH_HASH") && std::atoi(std::getenv("TIERLM_GRAPH_HASH")) == 2;
    std::map<std::string, int> gnames;
    void begin_hash() { hashing = true; hsh = 0xcbf29ce484222325ull; nodes = 0; gnames.clear(); }
    void end_hash(const char * kind, int width) {
        hashing = false;
        for (const GraphLine & g : glines) if (g.kind == kind && g.width == width) return;
        glines.push_back({kind, width, nodes, hsh});
        if (o.graph_hash) std::fprintf(stderr, "%s\n", graph_line_text(glines.back()).c_str());
        if (o.graph_hash && graph_names) {
            std::string l;
            for (const auto & g : gnames) l += " " + std::to_string(g.second) + " " + g.first + ";";
            std::fprintf(stderr, "graph: %s tokens %d holds:%s\n", kind, width, l.c_str());
        }
    }
    void hash_copy(void * d, const void * s, size_t n, bool host_src, bool host_dst) {
        if (!hashing) return;
        ++nodes;
        if (graph_names) ++gnames[host_src ? "copy in" : host_dst ? "copy out" : "copy on the card"];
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
            if (graph_names) ++gnames[name.substr(0, name.find('<'))];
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
        ::tlm_emu::launch(::tlm_emu::dim(g.x, g.y, g.z), ::tlm_emu::dim(b.x, b.y, b.z), smem, [&]() { k(static_cast<KA>(args)...); });
#else
        if (tlm_launch(k, g, b, smem, stream, pdl, cc_major, static_cast<KA>(args)...) != cudaSuccess) fail(name + ": " + cudaGetErrorString(cudaGetLastError()));
        if (mem_log()) {                                    // (a launch that took card memory: its name)
            size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
                if (mem_last > fr + (8u << 20)) std::fprintf(stderr, "engine memory: %s took %zu MB\n", name.c_str(), (mem_last - fr) >> 20);
                mem_last = fr;
            }
        }
#endif
    }

    // ---- products: line m's window product with epilogues (k_wgemv_epi; tier T k_wgemv_epi_t for windows of 4+) ----
    int sms = 8;
    // AMD: the card's int8 tile gave the right numbers when the model was loaded (tiles_check). RDNA1 and 2 (RX 5000, 6000) have none: the kernels
    // on tiles are empty there, so tier P runs
    bool tiles_ok = true;
    // (tests) TIERLM_Q4X_TEST_AMD=1 on an NVIDIA card: the kernels AMD's build chooses, as far as this build has them. =2: with a tile that fails its check
    static int test_amd() {
#if defined(TLM_HIP) || defined(TLM_HOST_EMU)
        return 0;
#else
        static const int v = std::getenv("TIERLM_Q4X_TEST_AMD") ? std::atoi(std::getenv("TIERLM_Q4X_TEST_AMD")) : 0;
        return v;
#endif
    }
    // Tier T (int8 tiles) from this window width on: TIERLM_Q4X_TIER_T=<w>. Off by default: line m's T kernels sum each
    // (row, token) pair in another order than tier P, so a token checked in a T window gets slightly different numbers
    // than in a plain step and greedy output could change with guessing (WHY_IT_CIRCLED rule 3). Measured here: P only,
    // windows 2-16 bit-identical to one token at a time (57/57); T from 4, 20/57 (logits up to 1.8e-2 apart).
    // attention parts a token (TIERLM_Q4X_ATT_SPLIT=128: up to 128 parts of 64+ cells; default 32: the fixed 32 parts as before)
    // TIERLM_Q4X_ATTN_WIDE=1, the default on NVIDIA cards: replies' attention with k_attn_w (heads of 128 and 256): the same bits. 0: k_attn, as before.
    // 2: that, and a span cut into as many parts as the card has cores (TIERLM_Q4X_ATT_SPLIT unset): faster in long chats; sums in another order, so
    // rounding differs, also for a model k_attn_w isn't used for; short chats can be slower (every part is launched, however short the span). Families with a recipe of their own keep their kernels and their 32 parts with both.
    // AMD and the emulator: off unless asked for, it has never run on an AMD card (5080-2026-12-31-long-chat-attention, 5090-2027-01-01-long-chat-attention).
#if defined(TLM_HIP) || defined(TLM_HOST_EMU)
    static constexpr int kAttnWide = 0;
#else
    static constexpr int kAttnWide = 1;
#endif
    const int attn_wide = std::getenv("TIERLM_Q4X_ATTN_WIDE") ? std::atoi(std::getenv("TIERLM_Q4X_ATTN_WIDE")) : kAttnWide;
    bool attn_w_told = false, att_cores = false;    // (said in the log; the span is cut by the card's cores)
    bool att_recipe() const { return m.nc || m.nm || m.gpo || m.g4 || m.mla || m.d4 || m.ink; }
    // (k_attn was faster for groups of 16 heads, for q5_0, for groups of 8 heads of 128 in f16 and f32, and for several tokens at once with groups of
    // 4 heads of 256 in f16)
    bool attn_w_for(int group, int kv, int hd, int W) const {
        if (attn_wide <= 0 || (hd != 128 && hd != 256) || kv == KV_Q5_0) return false;
        if (group > 2 && group <= 4 && hd == 256 && kv == KV_F16 && W > 1) return false;
        return group <= 4 || (group <= 8 && (hd == 256 || kv == KV_Q8_0 || kv == KV_Q4_0));
    }
    int att_split = [] { const char * e = std::getenv("TIERLM_Q4X_ATT_SPLIT"); const int v = e ? std::atoi(e) : 32; return v < 1 ? 1 : v > 512 ? 512 : v; }();
 float * mix4_vpart = nullptr; int * mix4_cnt = nullptr;   // k_hc_mix4's scratch (TIERLM_Q4X_HC_MIX4=1; default: k_hc_mix)
    // (TIERLM_Q4X_Q8S=1: the staged Q8_0 product; off by default: 0.14 ms slower than k_wgemv_epi on the 5090, Dec 21)
    bool q8s_on = std::getenv("TIERLM_Q4X_Q8S") && std::getenv("TIERLM_Q4X_Q8S")[0] == '1';
    // the DFlash drafter's Q8_0 products keep the staged kernel whatever the step's choice (TIERLM_Q4X_DFL_Q8S=0: they
    // follow it): with it off (f2bc680) the drafter's guess went from 1.1 to about 3 ms on the 5090 (Dec 21)
    const bool dfl_q8s = !(std::getenv("TIERLM_Q4X_DFL_Q8S") && std::getenv("TIERLM_Q4X_DFL_Q8S")[0] == '0');
    bool prod_dfl = false;                  // (set while the drafter records)
    // (k_hc_down: TIERLM_Q4X_HC_DOWN=1; off by default: every block of a copy re-rounds the whole window to 8 bits, work that
    // grows with the width: neutral at 1 token, 1.66 ms slower at 8 on the 5090, Dec 21)
    bool hc_down_on = std::getenv("TIERLM_Q4X_HC_DOWN") && std::getenv("TIERLM_Q4X_HC_DOWN")[0] == '1';
    // On since 0.9.13 on NVIDIA cards (Dec 24; the previews' start file had them on), =0 turns one off; never on for AMD:
    //   TIERLM_Q4X_HC_READ    the mixers as one launch (k_hc_read, q4x_hcread.cuh) instead of three
    //   TIERLM_Q4X_DENSE2     the Q8_0 products' D2 build where TIERLM_Q4X_TC has them on the tensor cores (wtc.cuh:
    //                         k_wq8_tc2's bits), and products on tier P let the next kernel in at their start, not their end
    static bool env_on(const char * name) {
#if defined(TLM_HIP)
        (void) name;
        return false;                       // (NVIDIA's tile product)
#elif defined(TLM_HOST_EMU)
        return env_asked(name);             // (the emulator's tests turn each on themselves)
#else
        const char * e = std::getenv(name);
        return !e || e[0] != '0';
#endif
    }
    static bool env_asked(const char * name) { const char * e = std::getenv(name); return e && e[0] == '1'; }
    // k_router_x: the same, but AMD can ask for it (TIERLM_Q4X_ROUTER2=1): it has never run there
    // guesses by the model itself pick among the experts in VRAM (TIERLM_Q4X_HOT_GUESS=0: among all, as until Dec 27)
    static bool hot_on() { static const bool on = !(std::getenv("TIERLM_Q4X_HOT_GUESS") && std::getenv("TIERLM_Q4X_HOT_GUESS")[0] == '0'); return on; }
    static bool router2_on() { static const bool on = env_on("TIERLM_Q4X_ROUTER2") || env_asked("TIERLM_Q4X_ROUTER2"); return on; }
    bool dense2 = env_on("TIERLM_Q4X_DENSE2"), hc_read = env_on("TIERLM_Q4X_HC_READ");   // (build(): off where the card can't)
    // TIERLM_Q4X_HC_ST=1: the mixers in two launches on int8 tiles (q4x_hc_st.cuh), k_hc_read's bits without its waits between blocks: for AMD's RX 7000 and 9000.
    // Off unless asked for; where HC_READ runs, that one does
    bool hc_st = false, hc_st_told = false, mxs_told = false;
    float * hcr_part = nullptr, * hcr_ssq = nullptr;
    unsigned * hcr_ctr = nullptr;           // two sets of k_hc_read's counters, taken in turn: a mixer may start while the one before ends
    int hcr_turn = 0;
    // the n-gram rows read while a check's first layers run (Engine::late_ple; TIERLM_Q4X_LATE_PLE=0: before its launch, as before; not run on AMD yet)
#if defined(TLM_HOST_EMU) || defined(TLM_HIP)
    const bool ple_late = false;
#else
    const bool ple_late = !(std::getenv("TIERLM_Q4X_LATE_PLE") && std::getenv("TIERLM_Q4X_LATE_PLE")[0] == '0');
#endif
    int * h_ple_ready = nullptr;            // host memory [2]: the rows are in; a wait for them passed its bound
    bool takes_late_ple() const override { return ple_late && h_ple_ready && ple_layer >= 0 && K_ple > 0 && o.graphs && !prof_uncaptured(); }
    void ple_ready(int v) {                 // (the rows' writes land before it)
#if !defined(TLM_HOST_EMU)
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile int *) h_ple_ready = v;
        std::atomic_thread_fence(std::memory_order_seq_cst);
#else
        (void) v;
#endif
    }
    int * h_hcr_gave = nullptr;             // host memory: a wait inside a mixer passed its bound
    // the stream's end, and whether every mixer in it got what it waited for
    bool sync_step(std::string & e2) { return r_sync(stream, e2) && waits_ok(e2); }
    // the check's end, with the drafter's work still running behind it (dfl_beside)
    bool sync_check(std::string & e2) {
#if !defined(TLM_HOST_EMU)
        if (const cudaError_t e = cudaEventSynchronize(ev_chk); e != cudaSuccess) { e2 = std::string("the step failed: ") + cudaGetErrorString(e); return false; }
#endif
        return waits_ok(e2);
    }
    bool waits_ok(std::string & e2) {
        if (h_ple_ready && ((volatile int *) h_ple_ready)[1]) { e2 = "a check waited too long for its n-gram rows (TIERLM_Q4X_LATE_PLE=0 reads them first, as before)"; return false; }
        if (h_hcr_gave && *(volatile int *) h_hcr_gave) { e2 = "a mixer's wait for its first half ran out (TIERLM_Q4X_HC_READ=0 runs the mixers as before)"; return false; }
        return true;
    }
    unsigned * hcf_ctr = nullptr;       // the fused mixer's counters [5] (TIERLM_Q4X_HC_FUSED=1; default: three launches a mixer)
    unsigned * gdn_ctr = nullptr;       // the fused DeltaNet middle's counters [5] (TIERLM_Q4X_GDN_MID=1; default: 3-4 launches)
    bool shared_mx = !(std::getenv("TIERLM_Q4X_SHARED_MX") && std::getenv("TIERLM_Q4X_SHARED_MX")[0] == '0');
    int tier_t_min = std::getenv("TIERLM_Q4X_TIER_T") ? std::atoi(std::getenv("TIERLM_Q4X_TIER_T")) : 99;
    // the DFlash drafter's products on tier T (int8 tiles) at every width, so its context rows come out the same however
    // many a guess folds in; off by default (TIERLM_Q4X_DFL_TIER_T=1 turns it on): on an RTX 5090 (Dec 21) the drafter
    // on tier T made an illegal memory access; prod_t is set while the drafter records
    const bool dfl_tier_t = std::getenv("TIERLM_Q4X_DFL_TIER_T") && std::getenv("TIERLM_Q4X_DFL_TIER_T")[0] == '1';
    bool prod_t = false;
    // the DFlash drafter's Q8_0 products alone on the int8 tensor cores (k_wq8_tc2 / k_wq8_tc, as TIERLM_Q4X_TC=1 runs
    // every product): TIERLM_Q4X_DFL_TC=1 (to measure; off by default); prod_tc is set while the drafter records
    bool prod_tc = false;
    bool dfl_tc() const {
        static const bool on = std::getenv("TIERLM_Q4X_DFL_TC") && std::getenv("TIERLM_Q4X_DFL_TC")[0] == '1';
#if defined(TLM_HOST_EMU) || defined(TLM_HIP)
        return on && tiles_ok;
#else
        return on && cc_major >= 8;
#endif
    }
    // (wave 8) Q8_0 products and the experts on the int8 tensor cores (engine/kernels/wtc.cuh, wexp_tc.cuh) for every
    // width, plain steps included, so a token's numbers don't depend on the window. OFF by default: measured on the
    // 5090 (Dec 21) k_wq8_tc made a plain step 7.29 ms against tier P's 5.90. TIERLM_Q4X_TC=1 turns it on (cards with
    // int8 tiles: NVIDIA sm_80+, RDNA3/4).
    // (wave 8) switches for card comparisons (results identical either way):
    //   TIERLM_Q4X_GDN  DeltaNet window body: 0 by width (default: inputs pre-computed from 4 tokens on), 1 the original
    //                   token-by-token body always, 2 the pre-computed one always.
    static int knob_gdn() { static const int v = std::getenv("TIERLM_Q4X_GDN") ? std::atoi(std::getenv("TIERLM_Q4X_GDN")) : 0; return v; }
    bool tc_on() const {
        static const bool on = !(std::getenv("TIERLM_Q4X_TC") && std::getenv("TIERLM_Q4X_TC")[0] == '0');   // (on by default since Dec 21: correct on the 5090 and ~8% faster with DFlash; 0: tier P)
        static const bool asked = std::getenv("TIERLM_Q4X_TC") != nullptr;
        if (!on || (m.g4 && !asked)) return false;             // (Gemma 4: tier P is 0.6 ms a step faster on the 5090, Dec 23; TIERLM_Q4X_TC=1: the tensor cores)
#if defined(TLM_HOST_EMU) || defined(TLM_HIP)
        return tiles_ok;
#else
        if (test_amd()) return tiles_ok;
        // A dense model: tier P. Q8_0 on an RTX 5080, Dec 25: Qwen3.8-9B a word 11.33 ms against 12.90, two conversations 170 tok/s against 152.
        // On the 5090, Dec 27: SenseNova-Loop 11.8 against 12.9, a check of 3 guesses 12.8 against 13.5; Qwen3.8-27B 19.7 against 20.7, its checks
        // the same (TIERLM_Q4X_TC=1, 0: asked for)
        if (!asked && m.plain && !m.layers.empty() && !m.layers[0].router.data) return false;
        return cc_major >= 8;
#endif
    }
#if !defined(TLM_HOST_EMU)
    // attn_st.cuh's kernels on made-up numbers against the plain attention (a few milliseconds, once a load): AMD's f16 tiles laid out another way than gpu.h says would
    // write nonsense. The dense span and a joined list that holds every block, which must both give the plain kernel's answer. "" when right
    std::string att_st_check() {
        constexpr int HD = 128, N = 40, G = 8, CELLS = 100, AW = G * HD, QT = 64 / G, TILES = (N + QT - 1) / QT, US = 4 + 28;      // (cells 60 to 99 ask)
        std::vector<float> q((size_t) N * AW);
        std::vector<uint16_t> k((size_t) CELLS * HD), v(k.size());
        std::vector<int> pos(N), uni((size_t) TILES * US, 0);
        unsigned r = 12345;
        auto rnd = [&] { r = r * 1664525u + 1013904223u; return (float) ((int) (r >> 12) - 524288) / 262144.0f; };
        for (float & x : q) x = rnd();
        for (uint16_t & x : k) x = f2h_bits(rnd());
        for (uint16_t & x : v) x = f2h_bits(rnd());
        for (int c = 0; c < N; ++c) pos[c] = CELLS - N + c;
        for (int t = 0; t < TILES; ++t) { int * u = &uni[(size_t) t * US]; u[0] = 28; for (int b = 0; b < CELLS / 4; ++b) u[4 + b] = b << 8 | 255; }
        const size_t bq = q.size() * 4, bk = k.size() * 2, bp = 256, bu = uni.size() * 4, bo = (size_t) N * AW / 32 * sizeof(A8g);
        void * mem = nullptr;
        if (!r_alloc(&mem, bq + 2 * bk + bp + bu + 3 * bo)) return "no room on the card to check it";
        uint8_t * d = (uint8_t *) mem;
        UniAttArgs u;
        std::memset(&u, 0, sizeof u);
        u.a.q = (const float *) d; u.a.q_stride = AW; u.a.k_cache = d + bq; u.a.v_cache = d + bq + bk; u.a.k_cell = u.a.v_cell = HD * 2;
        u.a.pos = (const int *) (d + bq + 2 * bk); u.uni = (const int *) (d + bq + 2 * bk + bp); u.uni_stride = US; u.cells = CELLS;
        u.a.oq_stride = AW / 32; u.a.n_head = G; u.a.n_kv = 1; u.a.N = N; u.a.scale = 0.0883883f;
        r_copy(d, q.data(), bq, H2D, stream); r_copy(d + bq, k.data(), bk, H2D, stream); r_copy(d + bq + bk, v.data(), bk, H2D, stream);
        r_copy(d + bq + 2 * bk, pos.data(), (size_t) N * 4, H2D, stream); r_copy(d + bq + 2 * bk + bp, uni.data(), bu, H2D, stream);
        A8g * const out = (A8g *) (d + bq + 2 * bk + bp + bu);
        const size_t per = bo / sizeof(A8g);
        const dim3 g((unsigned) TILES, 1);
        u.a.oq = out; go("k_pf_attn<128,f16>", k_pf_attn<HD, KV_F16>, g, dim3(256), pf_attn_smem(HD), u.a);
        u.a.oq = out + per; go("k_attn_st<128,f16>", k_attn_st<HD, KV_F16, false>, g, dim3(kAstThreads), attn_st_smem(HD), u);
        u.a.oq = out + 2 * per; go("k_attn_st<128,f16,sparse>", k_attn_st<HD, KV_F16, true>, g, dim3(kAstThreads), attn_st_smem(HD), u);
        std::vector<A8g> o(3 * per);
        r_copy(o.data(), out, 3 * bo, D2H, stream);
        std::string e2;
        const bool ran = r_sync(stream, e2) && err.empty();
        r_free(mem);
        if (!ran) { const std::string w = err.empty() ? e2 : err; err.clear(); return "the card did not run it: " + w; }
        for (int w = 1; w < 3; ++w) {
            double num = 0, den = 0;
            for (size_t i = 0; i < per; ++i)
                for (int j = 0; j < 32; ++j) { const double x = (double) o[i].d * o[i].q[j], y = (double) o[w * per + i].d * o[w * per + i].q[j]; num += (x - y) * (x - y); den += x * x; }
            if (!(den > 0) || !(num <= 1e-3 * den)) return w == 1 ? "its numbers are not the plain kernel's" : "its sparse numbers are not the plain kernel's";
        }
        return "";
    }
    // The card's int8 tile and its 8-bit dot product against a plain loop (a millisecond, once a load). No card of AMD's had run either when this was
    // written: a tile laid out another way than gpu.h says would write nonsense, so then the products run without tiles.
    bool tiles_check() {
        int8_t a[512], b[512];
        int32_t got[257], want[257];
        for (int i = 0; i < 512; ++i) { a[i] = (int8_t) ((i * 37 + 11) % 255 - 127); b[i] = (int8_t) ((i * 53 + 5) % 255 - 127); }
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c) {
                int32_t s = 0;
                for (int k = 0; k < 32; ++k) s += (int32_t) a[r * 32 + k] * b[c * 32 + k];
                want[r * 16 + c] = 2 * s;
            }
        want[256] = 0;
        for (int i = 0; i < 512; ++i) want[256] += (int32_t) a[i] * b[i];
        void * mem = nullptr;
        if (!r_alloc(&mem, 1024 + sizeof got)) return fail("not enough VRAM for the engine's working memory");
        char * d = (char *) mem;
        r_copy(d, a, 512, H2D, stream);
        r_copy(d + 512, b, 512, H2D, stream);
        go("k_tile_check", k_tile_check, dim3(1), dim3(32), 0, (const int8_t *) d, (const int8_t *) (d + 512), (int32_t *) (d + 1024));
        r_copy(got, d + 1024, sizeof got, D2H, stream);
        std::string e2;
        const bool ran = r_sync(stream, e2) && err.empty();
        r_free(mem);
        if (!ran) return fail(err.empty() ? "the card's first kernel: " + e2 : err);
        if (got[256] != want[256]) return fail("the card's 8-bit dot product gives wrong numbers (" + std::to_string(got[256]) + ", not " + std::to_string(want[256]) + ")");
        tiles_ok = std::memcmp(got, want, 256 * sizeof(int32_t)) == 0 && test_amd() != 2;
        if (!tiles_ok) tier_t_min = 99;
        std::fprintf(stderr, "engine: the card's matrix units: %s\n", tiles_ok ? "checked, right" : "none, or not as expected: the plain products run");
        if (env_asked("TIERLM_Q4X_PREFILL_TC")) std::fprintf(stderr, "engine: prompts: products on the matrix units %s (TIERLM_Q4X_PREFILL_TC=1)\n", pf_tc() ? "as asked" : "asked for, not used");
        return true;
    }
#endif
    static WSeg wseg(const Mat & w, int epi, float * out, int ostride, float scale = 1.0f, int64_t row0 = 0, int rows = -1) {
        WSeg s;
        std::memset(&s, 0, sizeof s);
        s.w = (const uint8_t *) w.data + row0 * (int64_t) w.nb1;
        s.row_bytes = (int64_t) w.nb1;
        s.rows = rows >= 0 ? rows : (int) w.ne1;
        s.epi = epi; s.out = out; s.out_stride = ostride; s.scale = scale;
        return s;
    }
    struct Prod { Mat w; WSeg s; };
    struct ConvCfg { const float * cw; const float * cst; float * cout; int64_t next = 0; };
    // Matrices reading one 8-bit input (column stride xs blocks): grouped by type, up to 4 a launch
    // xf: the same input as floats (stride xfs), for the matrices kept as floats (TIERLM_Q4X_FLOAT_IN=0: the 8-bit input, as before)
    const bool float_in = !(std::getenv("TIERLM_Q4X_FLOAT_IN") && std::getenv("TIERLM_Q4X_FLOAT_IN")[0] == '0');
    // the kernel for them reads 16 bytes at a time (TIERLM_Q4X_FLOAT_WIDE=0: a number at a time, as until Dec 28; the same bits)
    const bool float_wide = !(std::getenv("TIERLM_Q4X_FLOAT_WIDE") && std::getenv("TIERLM_Q4X_FLOAT_WIDE")[0] == '0');
    // reads issued together instead of one after another, the same numbers: 1 the experts' last sum, 2 attention's values and parts, 4 DeltaNet lets the next
    // launch load early (TIERLM_Q4X_GROUP: the sum of those wanted). No gain on the 5080 with experts in RAM (5080-2026-12-28-replies), where 1 never
    // runs; 1 is faster on a 5090 that holds every expert
    int group_reads = std::getenv("TIERLM_Q4X_GROUP") ? std::atoi(std::getenv("TIERLM_Q4X_GROUP")) : 0;
    bool products(const std::vector<Prod> & all, const A8g * x, int xs, int k, int W, const char * what, int parts = 1, const ConvCfg * cv = nullptr,
                  const float * xf = nullptr, int xfs = 0) {
        std::vector<Prod> list = all;
        while (!list.empty()) {
            const int t = list[0].w.type;
            WgemvEpiArgs p;
            std::memset(&p, 0, sizeof p);
            p.k = k; p.parts = qtype_ok(t) ? parts : 1; p.x = x; p.x_stride = xs; p.n_dev = &cur->n;
            p.X = X; p.X_stride = (int64_t) HC * E; p.E = E; p.HC = HC; p.inj = injf; p.inj_stride = HC;
            if (cv) { p.conv_w = cv->cw; p.conv_state = cv->cst; p.cout = cv->cout; p.cout_stride = CD; p.cd = CD; p.kc = m.ssm_conv; p.sh = shc; p.sh_stride = cv->next; }
            if (float_in && ftype_ok(t)) { p.xf = xf; p.xf_stride = xfs; }
            std::vector<Prod> rest;
            for (auto & e : list) { if (e.w.type == t && p.nseg < 4) p.s[p.nseg++] = e.s; else rest.push_back(e); }
            p.xf_wide = float_wide && wepi_wide_ok(t, p) ? 1 : 0;
#if !defined(TLM_HIP)
            if ((prod_dfl ? prod_tc : tc_on()) && !test_amd() && wtc2_ok(t, p)) {            // (wave 8) Q8_0, NVIDIA: fragments straight from the ring (wtc.cuh v2)
                // split-K (from the shape only): opt-in, TIERLM_Q4X_TC_SPLIT=1; measured slower as first built (Dec 21)
                static const bool tc_split = std::getenv("TIERLM_Q4X_TC_SPLIT") && std::getenv("TIERLM_Q4X_TC_SPLIT")[0] == '1';
                if (dense2) {
                    go("k_wq8_tc2<D2>", k_wq8_tc2<T_Q8_0, true>, dim3((unsigned) wtc2_d2_blocks(p, sms)), dim3(256), wtc2_d2_smem(), p);
                    list.swap(rest);
                    continue;
                }
                p.tc_ws = tcws; p.tc_tk = tctk; p.tc_ks = tc_split ? wtc2_split(p, sms, kTcWs, (int) kTcTk) : 1;
                go("k_wq8_tc2", k_wq8_tc2<T_Q8_0>, dim3((unsigned) wtc2_blocks(p, sms)), dim3(256), wtc2_smem(), p);
                list.swap(rest);
                continue;
            }
#endif
            if ((prod_dfl ? prod_tc : tc_on()) && wtc_ok(t, p)) {             // (wave 8) Q8_0: the streamed tensor-core product, every width
                go("k_wq8_tc", k_wq8_tc<T_Q8_0>, dim3((unsigned) wtc_blocks(p, sms)), dim3(128), wtc_smem(), p);
                list.swap(rest);
                continue;
            }
            const bool tt = (W >= tier_t_min || prod_t) && qtype_ok(t);
            p.early = dense2 && !prod_dfl ? 1 : 0;
            int blocks = ((tt ? wepi_tiles(p) : wepi_items(p)) + 3) / 4;
            if (blocks > 4 * sms) blocks = 4 * sms;
            if (blocks < 1) blocks = 1;
            // Q8_0 whole rows: the staged kernel (q4x_hcfused.cuh k_wgemv_q8s; TIERLM_Q4X_Q8S=0 off), bit-identical
            if ((q8s_on || (prod_dfl && dfl_q8s)) && !tt && t == T_Q8_0 && p.parts == 1 && p.k % 256 == 0 && p.k / 32 * 34 <= kQ8sMaxRow) {
                bool al = true;
                for (int i = 0; i < p.nseg; ++i) al = al && ((uintptr_t) p.s[i].w % 16 == 0) && (p.s[i].row_bytes % 16 == 0);
                if (al) {
                    const size_t sm = (size_t) 4 * ((p.k / 32 * 34 + 15) / 16 * 16);
                    go("k_wgemv_q8s", k_wgemv_q8s, dim3(blocks), dim3(128), sm, p);
                    list.swap(rest);
                    continue;
                }
            }
            switch (t) {
#define X(T) case T: if (tt) go("k_wgemv_epi_t<" #T ">", k_wgemv_epi_t<T>, dim3(blocks), dim3(128), wgemv_smem(T), p); \
                     else go("k_wgemv_epi<" #T ">", k_wgemv_epi<T>, dim3(blocks), dim3(128), wgemv_smem(T), p); break;
                Q4_TYPES(X)
#undef X
#define X(T) case T: go("k_wgemv_epi<" #T ">", k_wgemv_epi<T>, dim3(blocks), dim3(128), wgemv_smem(T), p); break;
                IQ_TYPES(X)                             // (Nemotron 3.5 Bolt's shared experts)
#undef X
                case T_F32: go("k_wgemv_epi<T_F32>", k_wgemv_epi<T_F32>, dim3(blocks), dim3(128), 0, p); break;
                case T_F16: go("k_wgemv_epi<T_F16>", k_wgemv_epi<T_F16>, dim3(blocks), dim3(128), 0, p); break;
                case T_BF16: go("k_wgemv_epi<T_BF16>", k_wgemv_epi<T_BF16>, dim3(blocks), dim3(128), 0, p); break;
                default: return fail(std::string(what) + ": weight type " + qtype_info(t).name + " isn't read by the engine");
            }
            list.swap(rest);
        }
        return err.empty();
    }

    // attention's input products in one launch, if they are what attn_in.cuh takes (false: the usual ones run)
    bool attn_in_one(const std::vector<Prod> & l) {
#if defined(TLM_HIP) || defined(TLM_HOST_EMU)
        (void) l;
        if (!attn_no) { attn_no = true; std::fprintf(stderr, "engine: TIERLM_Q4X_ATTN_ONE asked for, not used: this build has no kernel for it (NVIDIA builds only)\n"); }
        return false;
#else
        AttnInArgs a;
        std::memset(&a, 0, sizeof a);
        bool ok = float_in;
        for (const Prod & e : l) {
            WgemvEpiArgs & p = e.w.type == T_Q8_0 ? a.q : a.f;
            if ((e.w.type != T_Q8_0 && e.w.type != T_BF16) || p.nseg >= 4) { ok = false; break; }
            p.s[p.nseg++] = e.s;
        }
        for (WgemvEpiArgs * p : {&a.q, &a.f}) { p->k = E; p->parts = 1; p->x = hq; p->x_stride = E / 32; p->n_dev = &cur->n; p->X = X; p->X_stride = (int64_t) HC * E; p->E = E; p->HC = HC; p->inj = injf; p->inj_stride = HC; }
        a.f.xf = h; a.f.xf_stride = E; a.f.xf_wide = float_wide && wepi_wide_ok(T_BF16, a.f) ? 1 : 0;
        if (!ok || a.q.nseg < 1 || a.f.nseg < 1 || !wtc2_ok(T_Q8_0, a.q)) {
            if (!attn_no && std::getenv("TIERLM_Q4X_ATTN_ONE")) { attn_no = true; std::fprintf(stderr, "engine: TIERLM_Q4X_ATTN_ONE asked for, not used in some layers: their weights aren't Q8_0 with a BF16 indexer\n"); }
            return false;
        }
        if (!attn_told) { attn_told = true; std::fprintf(stderr, "engine: attention's %d input products in one launch, windows of up to %d tokens (TIERLM_Q4X_ATTN_ONE)\n", a.q.nseg + a.f.nseg, std::min(attn_one_w, WMAX)); }
        go("k_attn_in<T_BF16>", k_attn_in<T_BF16>, dim3((unsigned) attn_in_blocks(a, sms)), dim3(256), wtc2_d2_smem(), a);
        return true;
#endif
    }

#if !defined(TLM_HIP)
    // the mixer's matrices as k_hc_read takes them: Q8_0, rows back to back, 16-byte aligned
    template <int ME, int MR>
    static bool hcr_reads(const Mixer & mx, bool inject) {
        using G = Hcr<ME, MR, 16>;
        auto ok = [](const Mat & w, int64_t rb, int64_t rows) { return w.data && w.type == T_Q8_0 && (int64_t) w.nb1 == rb && w.ne1 >= rows && (uintptr_t) w.data % 16 == 0; };
        if (!ok(mx.up, G::UROW, (int64_t) 4 * ME)) return false;
        if (mx.di.data) return ok(mx.di, G::DROW, MR + (inject ? 4 : 0));
        return ok(mx.down, G::DROW, MR) && (!inject || ok(mx.inj, G::DROW, 4));
    }
    // the mixer in one launch (q4x_hcread.cuh)
    template <int ME, int MR>
    bool mixer1(const Mixer & mx, bool inject, int W, float s) {
        using G = Hcr<ME, MR, 16>;
        HcReadArgs a;
        std::memset(&a, 0, sizeof a);
        a.X = X; a.X_stride = (int64_t) 4 * ME; a.w = mx.norm;
        a.down = (const uint8_t *) (mx.di.data ? mx.di.data : mx.down.data);
        a.inject = !inject ? nullptr : mx.di.data ? a.down + (int64_t) MR * G::DROW : (const uint8_t *) mx.inj.data;
        a.up = (const uint8_t *) mx.up.data; a.part = hcr_part; a.ssq = hcr_ssq; a.h = h; a.h_stride = ME; a.hq = hq; a.hq_stride = ME / 32;
        a.injf = inject ? injf : nullptr; a.injf_stride = 4; a.s = s; a.up_scale = 1.0f; a.eps = m.rms_eps; a.n_dev = &cur->n;
        a.ctr = hcr_ctr + (size_t) hcr_turn * 4 * kHcrApart; a.gave_up = h_hcr_gave;
        hcr_turn ^= 1;
        const int nc = hcr_nc(W);
        const dim3 g((unsigned) hcr_blocks(G::items(inject), sms));
        const size_t sm = hcr_smem<ME, MR>(nc);
        if (nc == 1) go("k_hc_read<1>", k_hc_read<ME, MR, 1>, g, dim3(256), sm, a);
        else if (nc == 8) go("k_hc_read<8>", k_hc_read<ME, MR, 8>, g, dim3(256), sm, a);
        else go("k_hc_read<16>", k_hc_read<ME, MR, 16>, g, dim3(256), sm, a);
        return err.empty();
    }
#endif
#if !defined(TLM_HOST_EMU)
    // the mixer in two launches (q4x_hc_st.cuh). false: not for this one's matrices (or an error, in err)
    bool mixer2(const Mixer & mx, bool inject, int W, float s) {
        const int R = m.hc_rank;
        const int64_t drow = (int64_t) HC * E / 32 * 34, urow = (int64_t) R / 32 * 34;
        auto ok = [](const Mat & w, int64_t rb, int64_t rows) { return w.data && w.type == T_Q8_0 && (int64_t) w.nb1 == rb && w.ne1 >= rows; };
        if (!hcr_part || !hc_st_shape(E, HC, R) || W > kHstNC || !ok(mx.up, urow, (int64_t) HC * E)) return false;
        if (mx.di.data ? !ok(mx.di, drow, R + (inject ? HC : 0)) : !ok(mx.down, drow, R) || (inject && !ok(mx.inj, drow, HC))) return false;
        HcReadArgs a;
        std::memset(&a, 0, sizeof a);
        a.X = X; a.X_stride = (int64_t) HC * E; a.w = mx.norm;
        a.down = (const uint8_t *) (mx.di.data ? mx.di.data : mx.down.data);
        a.inject = !inject ? nullptr : mx.di.data ? a.down + (int64_t) R * drow : (const uint8_t *) mx.inj.data;
        a.up = (const uint8_t *) mx.up.data; a.part = hcr_part; a.ssq = hcr_ssq; a.h = h; a.h_stride = E; a.hq = hq; a.hq_stride = E / 32;
        a.injf = inject ? injf : nullptr; a.injf_stride = HC; a.s = s; a.up_scale = 1.0f; a.eps = m.rms_eps; a.n_dev = &cur->n;
        go("k_hc_dn_st", k_hc_dn_st, dim3((unsigned) kHstHS, (unsigned) (R / 32 + (inject ? 1 : 0))), dim3(256), hc_dn_st_smem(), a, R);
        go("k_hc_up_st", k_hc_up_st, dim3((unsigned) (E / 32)), dim3(256), hc_up_st_smem(), a, R);
        if (!hc_st_told) { hc_st_told = true; std::fprintf(stderr, "engine: the mixers in two launches on the matrix units run (TIERLM_Q4X_HC_ST)\n"); }
        return true;
    }
#endif
    // a stream mixer: norm, down/inject (split-K parts), up and the gated mean; h and hq out (and injf)
    bool mixer(const Mixer & mx, bool inject, int W, const char * what) {
        const int rank = m.hc_rank;
        const float s = m.hc_prescaled ? 1.0f : 1.0f / HC;
        if (m.d4) return d4_mixer(mx, inject, W);
        if (m.plain) {                                  // one stream: the RMS norm alone, into h and hq (injf holds ones)
            HcNormArgs pn;
            std::memset(&pn, 0, sizeof pn);
            pn.X = X; pn.X_stride = E; pn.w = mx.norm; pn.xn = h; pn.xn_stride = E; pn.xq = hq; pn.xq_stride = E / 32;
            pn.E = E; pn.HC = 1; pn.eps = m.rms_eps; pn.n_dev = &cur->n;
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
            // TIERLM_Q4X_NORM_WIDE=0: the block of 256 threads, which reads the stream twice
            static const bool wide = !(std::getenv("TIERLM_Q4X_NORM_WIDE") && std::getenv("TIERLM_Q4X_NORM_WIDE")[0] == '0');
            if (wide && E % 32 == 0 && E <= 6144) {
                if (E <= 2048) go("k_norm_wide<2>", k_norm_wide<2>, dim3((unsigned) W), dim3(1024), 0, pn);
                else if (E <= 4096) go("k_norm_wide<4>", k_norm_wide<4>, dim3((unsigned) W), dim3(1024), 0, pn);
                else go("k_norm_wide<6>", k_norm_wide<6>, dim3((unsigned) W), dim3(1024), 0, pn);
                return err.empty();
            }
#endif
            go("k_hc_norm", k_hc_norm, dim3(1, W), dim3(256), 0, pn);
            return err.empty();
        }
#if !defined(TLM_HIP)
        if (hc_read && HC == 4) {
            if (E == 2048 && rank == 256 && hcr_reads<2048, 256>(mx, inject)) return mixer1<2048, 256>(mx, inject, W, s);
#if defined(TLM_HOST_EMU)
            if (E == 1024 && rank == 32 && hcr_reads<1024, 32>(mx, inject)) return mixer1<1024, 32>(mx, inject, W, s);   // (tests)
#endif
        }
#endif
#if !defined(TLM_HOST_EMU)
        if (hc_st && mixer2(mx, inject, W, s)) return err.empty();
#endif
        HcNormArgs na;
        std::memset(&na, 0, sizeof na);
        na.X = X; na.X_stride = (int64_t) HC * E; na.w = mx.norm; na.xn = xn; na.xn_stride = (int64_t) HC * E; na.xq = xq;
        na.xq_stride = (int64_t) HC * E / 32; na.E = E; na.HC = HC; na.eps = m.rms_eps; na.n_dev = &cur->n;
        auto splits = [&](const Mat & w) { return !w.data || (qtype_ok(w.type) && (HC * E / blk_of(w.type)) % HC == 0); };
        const int ks = (mx.di.data ? splits(mx.di) : splits(mx.down) && (!inject || splits(mx.inj))) ? HC : 1;
        std::vector<Prod> l;
        if (mx.di.data) {
            l.push_back({mx.di, wseg(mx.di, WE_PART, sd, rank, s, 0, rank)});
            if (inject) l.push_back({mx.di, wseg(mx.di, WE_PART, inj, HC, s, rank, HC)});
        } else {
            l.push_back({mx.down, wseg(mx.down, WE_PART, sd, rank, s)});
            if (inject) l.push_back({mx.inj, wseg(mx.inj, WE_PART, inj, HC, s)});
        }
        const bool fuse = hcf_ctr != nullptr && mx.up.type == T_Q8_0 && l[0].w.type == T_Q8_0 && (l.size() < 2 || l[1].w.type == T_Q8_0) &&
                          rank <= kRankMax && rank % 32 == 0;
        // norm folded into the down/inject product (k_hc_down, q4x_hcfused.cuh): one launch instead of two, bit-identical
        const bool down1 = !fuse && hc_down_on && ks == HC && l[0].w.type == T_Q8_0 && (l.size() < 2 || l[1].w.type == T_Q8_0);
        if (down1) {
            WgemvEpiArgs pb;
            std::memset(&pb, 0, sizeof pb);
            pb.k = HC * E; pb.parts = ks; pb.x = xq; pb.x_stride = HC * E / 32; pb.n_dev = &cur->n;
            pb.X = X; pb.X_stride = (int64_t) HC * E; pb.E = E; pb.HC = HC; pb.inj = injf; pb.inj_stride = HC;
            int rows = 0;
            for (auto & e : l) { pb.s[pb.nseg++] = e.s; rows += e.s.rows; }
            go("k_hc_down<Q8_0>", k_hc_down<T_Q8_0>, dim3((unsigned) ((rows + 7) / 8), (unsigned) HC), dim3(256), hc_down_smem(W, E), na, pb);
        } else if (!fuse) {
            go("k_hc_norm", k_hc_norm, dim3(HC, W), dim3(256), 0, na);
            if (!products(l, xq, HC * E / 32, HC * E, W, what, ks, nullptr, xn, HC * E)) return false;
        }
        HcMixArgs mp;
        std::memset(&mp, 0, sizeof mp);
        mp.up = (const uint8_t *) mx.up.data; mp.up_row_bytes = (int64_t) mx.up.nb1; mp.up_scale = 1.0f;
        mp.sd = sd; mp.sd_stride = rank; mp.inj = inject ? inj : nullptr; mp.inj_stride = HC; mp.parts = ks;
        mp.xn = xn; mp.xn_stride = (int64_t) HC * E; mp.h = h; mp.h_stride = E; mp.hq = hq; mp.hq_stride = E / 32;
        mp.injf = inject ? injf : nullptr; mp.injf_stride = HC; mp.E = E; mp.HC = HC; mp.rank = rank; mp.s = s; mp.n_dev = &cur->n;
        if (fuse) {                                     // norm, down/inject and mix in one persistent launch (q4x_hcfused.cuh)
            HcFusedArgs fa;
            std::memset(&fa, 0, sizeof fa);
            fa.na = na; fa.pc = mp; fa.W = W; fa.ctr = hcf_ctr;
            WgemvEpiArgs & pb = fa.pb;
            pb.k = HC * E; pb.parts = ks; pb.x = xq; pb.x_stride = HC * E / 32; pb.n_dev = &cur->n;
            pb.X = X; pb.X_stride = (int64_t) HC * E; pb.E = E; pb.HC = HC; pb.inj = injf; pb.inj_stride = HC;
            for (auto & e : l) pb.s[pb.nseg++] = e.s;
            fa.nb = (wepi_items(pb) + 7) / 8;
            const int items = HC * W + fa.nb + E / 32;
            const int blocks = std::max(1, std::min(2 * sms, items));   // (2 resident a SM at 106 registers; more just exit)
            go("k_hc_fused<Q8_0,Q8_0>", k_hc_fused<T_Q8_0, T_Q8_0>, dim3((unsigned) blocks), dim3(256), hc_fused_smem(rank), fa);
            return err.empty();
        }
        pmark(P_MIXUP);                                 // (the up product and gated mean of every mixer, all layers together)
        if (mix4_vpart && mx.up.type == T_Q8_0 && HC <= 4) {   // a block per (32 positions, copy): 4x the blocks, bit-identical
            go("k_hc_mix4<Q8_0>", k_hc_mix4<T_Q8_0>, dim3(E / 32, HC), dim3(256), hc_mix_smem(T_Q8_0, rank), mp, mix4_vpart, mix4_cnt);
            return err.empty();
        }
        switch (mx.up.type) {
#define X(T) case T: go("k_hc_mix<" #T ">", k_hc_mix<T>, dim3(E / 32), dim3(256), hc_mix_smem(T, rank), mp); break;
            Q4_TYPES(X)
#undef X
            default: return fail(std::string(what) + ": the mixer's up weights are " + qtype_info(mx.up.type).name);
        }
        return err.empty();
    }

    void trace_copy(const TraceDst * t, int idx, const float * src, int n, int cs, int W) {
        if (!t) return;
        float * dst = (float *) ((char *) t->base + t->offsets[idx]);
        for (int c = 0; c < W; ++c) copy(dst + (size_t) c * n, src + (size_t) c * cs, (size_t) n * 4, D2D);
    }
    float * trace_ptr(const TraceDst * t, int idx) const { return t ? (float *) ((char *) t->base + t->offsets[idx]) : nullptr; }

    GdnArgs gdn_args(int li) {
        const int g = gdn_index[li];
        const Layer & L = m.layers[li];
        GdnArgs a;
        std::memset(&a, 0, sizeof a);
        a.state = L.ssm_state; a.cv = dcv[g]; a.cv_stride = CD; a.ba = bab[g]; a.ba_stride = 2 * Hv; a.dt = L.dt; a.A = L.a;
        a.o = dno; a.o_stride = S * Hv; a.z = proj[g] + CD; a.z_stride = CD + S * Hv; a.norm_w = L.ssm_norm; a.oq = oq; a.oq_stride = oq_cols();
        a.cnt = dncnt; a.sig_gate = m.dn_sigmoid_gate ? 1 : 0; a.Hk = Hk; a.Hv = Hv; a.grouped = a.ba_khead = m.v_grouped ? 1 : 0; a.eps = m.rms_eps; a.n_dev = &cur->n; a.gdn_v = knob_gdn(); a.sh = shc; a.sh_stride = L.ssm_next;
        a.early = group_reads & 4 ? 1 : 0;
        return a;
    }
    // the conversation state advanced by Step::n_keep tokens: DeltaNet memories and convolution inputs, n-gram history
    bool commits(int W, bool ple = true) {
        if (m.nc) { cur = d_step; return nc_commits(); }
        if (m.nm) { cur = d_step; return nm_commits(); }
        // ple false: in a window's own graph, where k_ple already advanced it
        cur = gdn_tab ? d_cmt : d_step;
        if (gdn_tab) {                       // standalone: every DeltaNet layer's replay and convolution advance in one launch
            if (n_gdn > 0)                   // (engine/kernels gdn.cuh: the same operations as the per-layer pair below)
                go("k_gdn_commit_all", k_gdn_commit_all, dim3((unsigned) Hv, 5, (unsigned) n_gdn), dim3(128), 0, (const GdnCommitLayer *) gdn_tab);
        }
        for (int li = 0; li < m.n_layer && !gdn_tab; ++li) {
            if (gdn_index[li] < 0) continue;
            GdnArgs a = gdn_args(li);
            a.n_dev = &cur->n_keep;
            go("k_gdn<0,1>", k_gdn<false, true>, dim3(Hv, 4), dim3(128), 0, a);
            go("k_gdn_conv_commit", k_gdn_conv_commit, dim3((CD + 255) / 256), dim3(256), 0, m.layers[li].conv_state,
               (const float *) proj[gdn_index[li]], CD + S * Hv, CD, m.ssm_conv, (const int *) &cur->n_keep);
        }
        if (ple && ple_layer >= 0)
            go("k_plecommit", k_plecommit, dim3((HC * E + 255) / 256), dim3(256), 0, m.layers[ple_layer].ple_state, (const float *) pg,
               HC * E, (m.ple_kernel - 1) * m.ple_dil, (const Step *) cur);
        (void) W;
        return err.empty();
    }

#include "../nemochonk/nc_recipe.inc"
#include "../gptoss/gpo_recipe.inc"
#include "../gemma4/g4_recipe.inc"
#include "../deepseek/ds_recipe.inc"
#include "../deepseek4/d4_recipe.inc"
#include "../nemotron/nm_recipe.inc"
#include "../inkling/ink_recipe.inc"
#include "../sensenova/sn_recipe.inc"

    int gate_of(const Layer & L) const { return L.wq.ne1 == 2 * (int64_t) nh * hd ? 1 : 0; }   // (attention with an output gate: q's rows hold both)
    void prep_plain(AttnPrepArgs & ap, const Layer & L) const { ap.bq = L.bq; ap.bk = L.bk; ap.bv = L.bv; ap.pairs = m.rope_pairs ? 1 : 0; ap.ff = m.rope_ff_dev; ap.whole = m.norm_whole ? 1 : 0; }
    // One layer of a window (the model's, or the MTP block's: li = n_layer, an attention layer). kv_only (an attention
    // layer: the MTP block's catch-up): only what the context memory needs, the mixer, the key and value products and
    // their rows into the cache (k_attn_prep's key heads); no queries, attention, experts. The rows are the same bytes.
    bool layer(int li, const Layer & L, int W, const TraceDst * tr, int & tp, bool undo_mode, bool kv_only = false) {
        if (m.nc) return nc_layer(li, L, W, tr, tp, undo_mode);
        if (m.nm) return nm_layer(li, L, W, tr, tp, undo_mode);
        if (m.gpo) return gpo_layer(li, L, W, tr, tp);
        if (m.g4) return g4_layer(li, L, W, tr, tp);
        const int F = m.n_ff_exp, NU = m.n_expert_used, F2 = m.plain && !L.router.data && L.down_s.data ? (int) L.down_s.ne0 : m.n_ff_shexp;   // (a dense layer's own width)
        const int * pos = cur->pos;
        if (L.ple_key.data) {                           // the n-gram embedding
            pmark(P_PLE);
#if !defined(TLM_HOST_EMU) && !defined(TLM_HIP)
            if (check_mode && takes_late_ple()) go("k_ple_late", k_ple_late, dim3((unsigned) W), dim3(256), 0, (const float *) h_ple, ple_in, K_ple, (const int *) h_ple_ready, h_ple_ready + 1);
#endif
            go("k_quant", k_quant, dim3(8), dim3(128), 0, (const float *) ple_in, K_ple, K_ple, pleq, K_ple / 32, (const Step *) cur);
            if (!products({{L.ple_key, wseg(L.ple_key, WE_STORE, pkey, HC * E)}, {L.ple_value, wseg(L.ple_value, WE_STORE, pval, E)}},
                          pleq, K_ple / 32, K_ple, W, "PLE")) return false;
            PleP pp;
            std::memset(&pp, 0, sizeof pp);
            pp.X = X; pp.key = pkey; pp.val = pval; pp.nk = L.ple_norm_key; pp.nq = L.ple_norm_query; pp.nc = L.ple_norm_conv;
            pp.conv = L.ple_conv; pp.state = L.ple_state; pp.g = pg; pp.E = E; pp.HC = HC; pp.K = m.ple_kernel; pp.DIL = m.ple_dil;
            pp.eps = m.rms_eps; pp.st = cur; pp.sh = shc; pp.sh_stride = L.ple_next;
            if (shc) go("k_ple<1>", k_ple<true>, dim3(HC), dim3(1024), 0, pp);
            else go("k_ple", k_ple<false>, dim3(HC), dim3(1024), 0, pp);
        }
        pmark(P_MIXA);
        const bool two = m.sn && L.sn.aw;
        const SnStreams streams(*this, two);            // (SenseNova-Loop: X, injf and HC are the two streams' from here on)
        if (!(two ? sn_mixer(L, false, W) : mixer(L.mix_attn, true, W, "attention mixer"))) return false;
        for (size_t j = 0; j < o.tap_layers.size(); ++j)       // a DFlash tap: this layer's attention input
            if (o.tap_layers[j] == li && taps_one) {
                const TapRowsP tr1{h, taps + j * E, (int) o.tap_layers.size() * E, E, cur};
                go("k_tap_rows", k_tap_rows, dim3((unsigned) ((E / 4 + 255) / 256), W), dim3(256), 0, tr1);
            } else if (o.tap_layers[j] == li)
                for (int c = 0; c < W; ++c) copy(taps + ((size_t) c * o.tap_layers.size() + j) * E, h + (size_t) c * E, (size_t) E * 4, D2D);
        if (L.kind == DELTANET) {
            const int g = gdn_index[li], ps = CD + S * Hv;
            std::vector<Prod> l;
            if (L.qkvz.data) l.push_back({L.qkvz, wseg(L.qkvz, WE_CONV, proj[g], ps)});
            else { l.push_back({L.qkv, wseg(L.qkv, WE_CONV, proj[g], ps)}); l.push_back({L.z, wseg(L.z, WE_STORE, proj[g] + CD, ps)}); }
            if (L.ba.data) l.push_back({L.ba, wseg(L.ba, WE_STORE, bab[g], 2 * Hv)});
            else { l.push_back({L.beta, wseg(L.beta, WE_STORE, bab[g], 2 * Hv)}); l.push_back({L.alpha, wseg(L.alpha, WE_STORE, bab[g] + Hv, 2 * Hv)}); }
            const ConvCfg cc{L.conv_w, L.conv_state, dcv[g], L.conv_next};
            pmark(P_GDN_IN);
            bool same_t = gdn_ctr != nullptr && !tr && l.size() <= 4 && L.ssm_out.type == T_Q8_0;
            for (auto & e : l) same_t = same_t && e.w.type == T_Q8_0;
            if (same_t) {                               // in-product, recurrence (+ convolution advance), out-product: one launch
                GdnMidArgs ga;
                std::memset(&ga, 0, sizeof ga);
                WgemvEpiArgs & pi = ga.pin;
                pi.k = E; pi.parts = 1; pi.x = hq; pi.x_stride = E / 32; pi.n_dev = &cur->n;
                pi.X = X; pi.X_stride = (int64_t) HC * E; pi.E = E; pi.HC = HC; pi.inj = injf; pi.inj_stride = HC;
                pi.conv_w = cc.cw; pi.conv_state = cc.cst; pi.cout = cc.cout; pi.cout_stride = CD; pi.cd = CD; pi.kc = m.ssm_conv; pi.sh = shc; pi.sh_stride = cc.next;
                for (auto & e : l) pi.s[pi.nseg++] = e.s;
                ga.g = gdn_args(li); ga.write = undo_mode ? 0 : 1;
                ga.conv_state = L.conv_state; ga.raw = proj[g]; ga.raw_stride = ps; ga.cd = CD; ga.kc = m.ssm_conv; ga.acc_dev = &cur->n;
                WgemvEpiArgs & po = ga.pout;
                po.k = S * Hv; po.parts = 1; po.x = oq; po.x_stride = oq_cols(); po.n_dev = &cur->n;
                po.X = X; po.X_stride = (int64_t) HC * E; po.E = E; po.HC = HC; po.inj = injf; po.inj_stride = HC;
                po.s[po.nseg++] = wseg(L.ssm_out, WE_INJECT, nullptr, 0);
                ga.n1 = (wepi_items(pi) + 3) / 4; ga.n3 = (wepi_items(po) + 3) / 4; ga.ctr = gdn_ctr;
                const int items = ga.n1 + Hv * 4 + (undo_mode ? 0 : (CD + 127) / 128) + ga.n3;
                if (shc) go("k_gdn_mid<Q8_0,Q8_0,1>", k_gdn_mid<T_Q8_0, T_Q8_0, true>, dim3((unsigned) std::max(1, std::min(4 * sms, items))), dim3(128), 0, ga);
                else go("k_gdn_mid<Q8_0,Q8_0>", k_gdn_mid<T_Q8_0, T_Q8_0>, dim3((unsigned) std::max(1, std::min(4 * sms, items))), dim3(128), 0, ga);
                ++tp;                                   // (the trace point this layer would have written: traced steps never fuse)
            } else {
            if (!products(l, hq, E / 32, E, W, "DeltaNet in", 1, &cc, h, E)) return false;
            pmark(P_GDN);
            const GdnArgs ga = gdn_args(li);
            const bool one = gdn_one && undo_mode && !shc && S == 128;
            if (one && !gdn1_told) { gdn1_told = true; std::fprintf(stderr, "engine: DeltaNet's middle in a check: a block a head (TIERLM_Q4X_GDN_ONE=1)\n"); }
            if (gdn_one && undo_mode && !one && !gdn1_no && env_asked("TIERLM_Q4X_GDN_ONE")) { gdn1_no = true; std::fprintf(stderr, "engine: TIERLM_Q4X_GDN_ONE asked for, not used in some checks: %s\n", shc ? "several conversations in one" : "memories of another size than 128"); }
            if (shc) {
                go("k_gdn_sh", k_gdn_sh, dim3(Hv, 4), dim3(128), 0, ga);
                go("k_gdn_conv_commit_sh", k_gdn_conv_commit_sh, dim3((CD + 255) / 256), dim3(256), 0, L.conv_state, shc, L.conv_next, (const float *) proj[g], ps, CD,
                   m.ssm_conv, (const int *) &cur->n);
            } else if (one) go("k_gdn_one", k_gdn_one, dim3((unsigned) Hv), dim3(512), 0, ga);
            else if (undo_mode) go("k_gdn<1,0>", k_gdn<true, false>, dim3(Hv, 4), dim3(128), 0, ga);
            else {
                go("k_gdn<1,1>", k_gdn<true, true>, dim3(Hv, 4), dim3(128), 0, ga);
                go("k_gdn_conv_commit", k_gdn_conv_commit, dim3((CD + 255) / 256), dim3(256), 0, L.conv_state, (const float *) proj[g], ps, CD,
                   m.ssm_conv, (const int *) &cur->n);
            }
            pmark(P_GDN_OUT);
            if (tr && !products({{L.ssm_out, wseg(L.ssm_out, WE_STORE, trace_ptr(tr, tp), E)}}, oq, oq_cols(), S * Hv, W, "trace")) return false;
            ++tp;
            if (!products({{L.ssm_out, wseg(L.ssm_out, WE_INJECT, nullptr, 0)}}, oq, oq_cols(), S * Hv, W, "DeltaNet out")) return false;
            }
        } else if (m.mla) {
            if (!mla_layer(L, W, tr, tp)) return false;
        } else if (m.d4) {
            if (!d4_attention(L, W, tr, tp)) return false;
        } else {
            const int D = m.qsa_dim, QH = m.qsa_heads, gated = gate_of(L), qs = (1 + gated) * nh * hd;
            std::vector<Prod> l;
            if (!kv_only) l.push_back({L.wq, wseg(L.wq, WE_STORE, qg, qs)});
            l.push_back({L.wk, wseg(L.wk, WE_STORE, kk, nkv * hd)});
            l.push_back({L.wv, wseg(L.wv, WE_STORE, vv, nkv * hd)});
            if (L.qsa_ratio) { l.push_back({L.idx_q, wseg(L.idx_q, WE_STORE, iq, QH * D)}); l.push_back({L.idx_k, wseg(L.idx_k, WE_STORE, ik, D)}); }
            pmark(P_ATT_IN);
            if (!(attn_one && W <= attn_one_w && attn_in_one(l)) && !products(l, hq, E / 32, E, W, "attention in", 1, nullptr, h, E)) return false;
            pmark(P_ATT);
            AttnPrepArgs ap;
            std::memset(&ap, 0, sizeof ap);
            prep_plain(ap, L);
            ap.qg = qg; ap.qg_stride = qs; ap.gated = gated; ap.kk = kk; ap.kk_stride = nkv * hd; ap.vv = vv; ap.vv_stride = nkv * hd;
            ap.q_norm = L.q_norm; ap.k_norm = L.k_norm; ap.k_cache = (uint8_t *) L.k_cache; ap.v_cache = (uint8_t *) L.v_cache;
            ap.k_cell = (int64_t) L.k_row; ap.v_cell = (int64_t) L.v_row; ap.kv_type = m.kv_type; ap.qbuf = qbuf; ap.qbuf_stride = nh * hd;
            ap.n_head = nh; ap.n_kv = nkv; ap.hd = hd; ap.n_rot = m.n_rot;
            ap.base = m.rope_base; ap.fscale = m.rope_scale; ap.mscale = m.rope_attn_factor; ap.eps = m.rms_eps; ap.pos = pos;
            ap.r3 = &cur->r3[0][0]; ap.b3 = &cur->b3[0][0]; ap.r3_stride = WMAX; ap.sec1 = m.rope_sec[1]; ap.sec2 = m.rope_sec[2];
            if (L.qsa_ratio) {
                ap.iq = iq; ap.iq_stride = QH * D; ap.ik = ik; ap.ik_stride = D; ap.iq_norm = L.idx_q_norm; ap.ik_norm = L.idx_k_norm;
                ap.kc = (uint16_t *) L.kc; ap.iqbuf = iqbuf; ap.iqbuf_stride = QH * D;
                ap.ik_out = idxk + (size_t) (L.qsa_slot > 0 ? L.qsa_slot : 0) * D; ap.ik_out_stride = m.n_qsa * D;
                ap.qsa_heads = QH; ap.qsa_dim = D; ap.ratio = L.qsa_ratio;
            }
            ap.n_dev = &cur->n; ap.base_c = sh_base();
            if (kv_only) ap.n_head = 0;                 // (block b is then key head b: no query heads)
            go("k_attn_prep", k_attn_prep, dim3(ap.n_head + nkv + (L.qsa_ratio ? 1 : 0), W), dim3(hd), 0, ap);
            if (kv_only) return err.empty();
            AttArgs at;
            std::memset(&at, 0, sizeof at);
            at.q = qbuf; at.q_stride = nh * hd; at.k_cache = ap.k_cache; at.v_cache = ap.v_cache; at.k_cell = ap.k_cell; at.v_cell = ap.v_cell;
            at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_kv = nkv;
            at.scale = m.kq_scale > 0 ? m.kq_scale : 1.0f / std::sqrt((float) hd); at.R = L.qsa_ratio ? L.qsa_ratio : 1; at.pos = pos; at.n_dev = &cur->n; at.base_c = sh_base();
            if (attn_wide > 0 && !attn_w_told && (att_cores || attn_w_for(nh / nkv, m.kv_type, hd, W))) {
                attn_w_told = true;
                std::fprintf(stderr, "engine: replies' attention: the %s kernel, a span in up to %d parts (TIERLM_Q4X_ATTN_WIDE=%d)\n",
                             attn_w_for(nh / nkv, m.kv_type, hd, 1) ? "second" : "first", att_split, attn_wide);
            }
            at.split = att_split; at.min_chunk = att_split != kAttSplit ? 64 : 0;   // (parts of 64+ cells, up to att_split of them)
            at.group = group_reads & 2 ? 1 : 0;
            if (L.qsa_ratio) {
                QsaArgs qp;
                std::memset(&qp, 0, sizeof qp);
                qp.kc = (const uint16_t *) L.kc; qp.iq = iqbuf; qp.iq_stride = QH * D; qp.score = score; qp.score_stride = ss;
                qp.sel = qsel; qp.sel_stride = top; qp.info = qinfo; qp.heads = QH; qp.D = D; qp.R = L.qsa_ratio; qp.top = m.qsa_budget / L.qsa_ratio;
                qp.pos = pos; qp.n_dev = &cur->n; qp.base_c = sh_base();
                go("k_qsa_score", k_qsa_score, dim3(2 * sms), dim3(256), qsa_score_smem(QH, D), qp);
                go("k_qsa_select", k_qsa_select, dim3(W), dim3(1024), 0, qp);
                at.sel = qsel; at.sel_stride = top; at.info = qinfo;
            }
            switch (m.kv_type) {
#define X(KV, NM) case KV: if (attn_w_for(nh / nkv, KV, hd, W) && hd == 256) { if (nh / nkv <= 4) go("k_attn_w<256,4," NM ">", k_attn_w<256, KV, 4>, dim3(nkv, att_split, W), dim3(256), 0, at); else go("k_attn_w<256,8," NM ">", k_attn_w<256, KV, 8>, dim3(nkv, att_split, W), dim3(256), 0, at); } \
                           else if (attn_w_for(nh / nkv, KV, hd, W) && hd == 128) { if (nh / nkv <= 4) go("k_attn_w<128,4," NM ">", k_attn_w<128, KV, 4>, dim3(nkv, att_split, W), dim3(256), 0, at); else go("k_attn_w<128,8," NM ">", k_attn_w<128, KV, 8>, dim3(nkv, att_split, W), dim3(256), 0, at); } \
                           else if (hd == 256) go("k_attn<256," NM ">", k_attn<256, KV>, dim3(nkv, att_split, W), dim3(256), 0, at); \
                           else if (hd == 64) go("k_attn<64," NM ">", k_attn<64, KV>, dim3(nkv, att_split, W), dim3(256), 0, at); \
                           else           go("k_attn<128," NM ">", k_attn<128, KV>, dim3(nkv, att_split, W), dim3(256), 0, at); break;
                KV_TYPES(X)
#undef X
                default: return fail("a context memory of a type the engine doesn't have");
            }
            AttCombArgs cp;
            std::memset(&cp, 0, sizeof cp);
            cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.qg = gated ? qg : nullptr; cp.qg_stride = qs;
            cp.oq = oq; cp.oq_stride = oq_cols(); cp.n_head = nh; cp.hd = hd; cp.n_dev = &cur->n; cp.split = att_split;
            cp.group = group_reads & 2 ? 1 : 0;
            go("k_attn_comb", k_attn_comb, dim3(nh, W), dim3(hd), 0, cp);
            pmark(P_ATT_OUT);
            if (tr && !products({{L.wo, wseg(L.wo, WE_STORE, trace_ptr(tr, tp), E)}}, oq, oq_cols(), nh * hd, W, "trace")) return false;
            ++tp;
            if (!products({{L.wo, wseg(L.wo, WE_INJECT, nullptr, 0)}}, oq, oq_cols(), nh * hd, W, "attention out")) return false;
        }
        pmark(P_MIXF);
        if (!(two ? sn_mixer(L, true, W) : mixer(L.mix_ffn, true, W, "feed-forward mixer"))) return false;
        if (m.plain && !L.router.data) {                // a dense model: gate and up, SwiGLU, down
            const int fxi = li < (int) ramx_of.size() ? ramx_of[(size_t) li] : -1;
            if (fxi >= 0) {                             // in RAM: the CPU worker's, posted and waited for as a split layer's only pick
                const Ramx & rx = ramx[(size_t) fxi];
                MbxPostArgs pa; MbxCombArgs ca;
                std::memset(&pa, 0, sizeof pa); std::memset(&ca, 0, sizeof ca);
                pa.sel = r_sel0; pa.wsel = r_one; pa.topk = 1; pa.nmax = W; pa.n_expert = 1; pa.slot_of = rx.slot_of;
                pa.x = h; pa.x_stride = E; pa.x_dim = E; pa.sel_v = r_selv; pa.where = r_where; pa.st = rx.st; pa.n_dev = &cur->n;
                mbx_bind_arrays(*(const Mailbox *) rx.host, rx.dev, &pa, &ca);
                pmark(P_EXPERTS);
                go("k_mbx_post", k_mbx_post<256>, dim3((unsigned) mbx_post_blocks(W, E)), dim3(256), 0, pa);
                ca.where = r_where; ca.st = pa.st; ca.timeout = r_timeout; ca.wsel = r_one; ca.yd = yd; ca.E = E; ca.topk = 1; ca.nmax = W; ca.n_dev = &cur->n;
                float * fy = tr ? trace_ptr(tr, tp) : nullptr;
                ++tp;
                if (fy) { ca.y = fy; ca.y_stride = E; }
                else { ca.X = X; ca.X_stride = (int64_t) HC * E; ca.inj = injf; ca.inj_stride = HC; ca.HC = HC; }
                go("k_mbx_combine", k_mbx_combine<128>, dim3((unsigned) (E / 32)), dim3(128), 0, ca);
                if (fy) go("k_add_inject", k_add_inject, dim3((E + 255) / 256, W), dim3(256), 0, X, fy, (const float *) nullptr, (const float *) injf, E, HC, (const Step *) cur);
                return err.empty();
            }
            pmark(P_SHARED);
            if (!products({{L.gate_s, wseg(L.gate_s, WE_STORE, shg, F2)}, {L.up_s, wseg(L.up_s, WE_STORE, shu, F2)}}, hq, E / 32, E, W, "feed-forward", 1, nullptr, h, E)) return false;
            go("k_swiglu_quant", k_swiglu_quant, dim3((unsigned) std::max(8, std::min(2 * sms, W * F2 / 128))), dim3(128), 0, (const float *) shg, (const float *) shu, F2,
               (const float *) nullptr, shq, 0.0f, (const Step *) cur);
            if (tr && !products({{L.down_s, wseg(L.down_s, WE_STORE, trace_ptr(tr, tp), E)}}, shq, F2 / 32, F2, W, "trace")) return false;
            ++tp;
            return products({{L.down_s, wseg(L.down_s, WE_INJECT, nullptr, 0)}}, shq, F2 / 32, F2, W, "feed-forward down");
        }
        pmark(P_ROUTER);
        // ---- the experts: router (+ shared gate) and top-k in one launch, grouped gate/up and down ----
        const bool sh_slot = L.down_s.data && L.gate_s.type == L.gate.type && L.up_s.type == L.gate.type && L.down_s.type == L.down.type;
        RouterArgs ra;
        std::memset(&ra, 0, sizeof ra);
        ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1;
        if (L.gate_inp_s.data) { ra.wg = (const uint8_t *) L.gate_inp_s.data; ra.wg_row_bytes = (int64_t) L.gate_inp_s.nb1; ra.sg = sgraw; }
        ra.h = h; ra.h_stride = E; ra.hq = hq; ra.hq_stride = E / 32; ra.ne = m.n_expert; ra.k = E; ra.topk = NU;
        ra.mode = m.router_sigmoid ? RT_SIGMOID : RT_SOFTMAX; ra.bias = L.router_bias; ra.renorm = m.expert_renorm ? 1 : 0; ra.wscale = m.expert_scale != 0.0f ? m.expert_scale : 1.0f;
        if (m.d4) { ra.mode = RT_SQRT_SOFTPLUS; ra.table = L.d4.table; ra.tok = tok; }
        // The router writes its picks straight into the table that goes back to the host (want_picks), a row of 16 columns a layer: no copy a layer.
        // (A prompt's pieces have rows of their own: copied, as before.) TIERLM_Q4X_PICKS: as the reply switches; off: a copy a layer, as before
        const bool pick_row = pick_direct && picks && li < m.n_layer && (!sv_sel || sel == sv_sel);
        int * const lsel = pick_row ? picks + (size_t) li * WMAX * NU : sel;
        ra.logits = rlog; ra.cnt = rcnt; ra.sel = lsel; ra.wsel = wsel; ra.n_dev = &cur->n;
        const int rxi = li < (int) ramx_of.size() ? ramx_of[(size_t) li] : -1;
        const bool use_plan = rxi < 0 && !(std::getenv("TIERLM_Q4X_PLAN") && std::getenv("TIERLM_Q4X_PLAN")[0] == '0');
        const bool hot_b = rxi >= 0 && !m.d4 && hot_on();
        if (hot_b) { ra.slot_of = ramx[(size_t) rxi].slot_of; ra.hot = &cur->hot; }
        if (plan_fast && !use_plan && !plan_no && env_asked("TIERLM_Q4X_PLAN_FAST")) { plan_no = true; std::fprintf(stderr, "engine: TIERLM_Q4X_PLAN_FAST asked for, not used in some layers: experts split between VRAM and RAM have no plan\n"); }
        if (use_plan) ra.plan = eplan;      // (wave 8) groups listed once by the router; TIERLM_Q4X_PLAN=0: each block scans
        // (a block a row pair, weights fetched before the wait: router.cuh k_router_x; TIERLM_Q4X_ROUTER2=0: k_router)
        if (m.d4) {                                     // (its own build of it: router_pick)
            const dim3 g((unsigned) router_x_blocks(ra));
            if (L.router.type == T_F32) go("k_router_x<T_F32,16,V4>", k_router_x<T_F32, 16, true>, g, dim3(kRxThreads), 0, ra);
            else if (L.router.type == T_F16) go("k_router_x<T_F16,16,V4>", k_router_x<T_F16, 16, true>, g, dim3(kRxThreads), 0, ra);
            else go("k_router_x<T_BF16,16,V4>", k_router_x<T_BF16, 16, true>, g, dim3(kRxThreads), 0, ra);
        }
        else if (hot_b && router2_on() && router_x_ok(L.router.type, ra)) switch (L.router.type) {
            case T_F32: go("k_router_x<T_F32,HOT>", k_router_x<T_F32, kRxPer, false, kTopkMax, true>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra); break;
            case T_F16: go("k_router_x<T_F16,HOT>", k_router_x<T_F16, kRxPer, false, kTopkMax, true>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra); break;
            default:    go("k_router_x<T_BF16,HOT>", k_router_x<T_BF16, kRxPer, false, kTopkMax, true>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra); break;
        }
        else if (plan_fast && use_plan && router2_on() && router_x_ok(L.router.type, ra)) {
            if (!plan_told) {
                plan_told = true;
                int whole = 0, all = 0;
                for (int i = 0; i < m.n_layer; ++i) if (m.layers[i].router.data) { ++all; whole += i >= (int) ramx_of.size() || ramx_of[(size_t) i] < 0; }
                std::fprintf(stderr, "engine: the experts' plan without a walk, in the %d of %d layers whose experts are all in VRAM (TIERLM_Q4X_PLAN_FAST=1)\n", whole, all);
            }
            const dim3 g((unsigned) router_x_blocks(ra));
            if (L.router.type == T_F32) go("k_router_x<T_F32,FAST>", k_router_x<T_F32, kRxPer, false, kTopkMax, false, true>, g, dim3(kRxThreads), 0, ra);
            else if (L.router.type == T_F16) go("k_router_x<T_F16,FAST>", k_router_x<T_F16, kRxPer, false, kTopkMax, false, true>, g, dim3(kRxThreads), 0, ra);
            else go("k_router_x<T_BF16,FAST>", k_router_x<T_BF16, kRxPer, false, kTopkMax, false, true>, g, dim3(kRxThreads), 0, ra);
        }
        else if (router2_on() && router_x_ok(L.router.type, ra)) switch (L.router.type) {
            case T_F32: go("k_router_x<T_F32>", k_router_x<T_F32>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra); break;
            case T_F16: go("k_router_x<T_F16>", k_router_x<T_F16>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra); break;
            default:    go("k_router_x<T_BF16>", k_router_x<T_BF16>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra); break;
        }
        else switch (L.router.type) {
#define X(T) case T: go("k_router<" #T ">", k_router<T>, dim3(sms), dim3(128), wgemv_smem(T), ra); break;
            Q4_TYPES(X) X(T_F32) X(T_F16) X(T_BF16)
#undef X
            default: return fail(std::string("router weights of type ") + qtype_info(L.router.type).name);
        }
        if (picks && li < m.n_layer && !pick_row) copy(picks + (size_t) li * WMAX * NU, sel, (size_t) W * NU * 4, D2D);
        pmark(P_EXPERTS);
        MbxPostArgs pa; MbxCombArgs ca;
        std::memset(&pa, 0, sizeof pa); std::memset(&ca, 0, sizeof ca);
        uint8_t * share_at[4] = {};                     // (gate_up, gate, up, down: the experts the card brings over; null: none)
        const int cap2 = rxi >= 0 && ramx[(size_t) rxi].parts ? ramx[(size_t) rxi].cap : 0;
        if (rxi >= 0) {                                 // a split layer: the RAM picks posted to the CPU worker now
            const Ramx & rx = ramx[(size_t) rxi];
            pa.sel = lsel; pa.wsel = wsel; pa.topk = NU; pa.nmax = W; pa.n_expert = m.n_expert; pa.slot_of = rx.slot_of;
            pa.x = h; pa.x_stride = E; pa.x_dim = E; pa.sel_v = r_selv; pa.where = r_where; pa.st = rx.st; pa.n_dev = &cur->n;
            mbx_bind_arrays(*(const Mailbox *) rx.host, rx.dev, &pa, &ca);
            if (rx.parts) { pa.share_max = share_max; pa.share_a = share_a; pa.share_b = share_b; pa.cap2 = rx.cap; pa.fetch = share_list; }
            go("k_mbx_post", k_mbx_post<256>, dim3((unsigned) mbx_post_blocks(W, E)), dim3(256), 0, pa);
            if (rx.parts) {
                MbxFetchArgs fa;
                share_args(rx, fa, share_at);
                go("k_mbx_fetch", k_mbx_fetch, dim3(336), dim3(128), 0, fa);
            }
        }
        ExpGuArgs ep;
        std::memset(&ep, 0, sizeof ep);
        const Mat & gm = L.gate_up.data ? L.gate_up : L.gate;
        ep.g = (const uint8_t *) gm.data; ep.g_row_bytes = (int64_t) gm.nb1; ep.g_exp_bytes = (int64_t) gm.nb2;
        if (L.gate_up.data) { ep.u = ep.g + (size_t) F * gm.nb1; ep.u_row_bytes = ep.g_row_bytes; ep.u_exp_bytes = ep.g_exp_bytes; ep.sc_g = ep.sc_u = L.sc_gu; }
        else { ep.u = (const uint8_t *) L.up.data; ep.u_row_bytes = (int64_t) L.up.nb1; ep.u_exp_bytes = (int64_t) L.up.nb2; ep.sc_g = L.sc_gate; ep.sc_u = L.sc_up; }
        if (cap2) { ep.cap2 = cap2; ep.g2 = L.gate_up.data ? share_at[0] : share_at[1]; ep.u2 = L.gate_up.data ? share_at[0] + (size_t) F * gm.nb1 : share_at[2]; }
        const bool tt = W >= tier_t_min;
        // A shared expert of another type (NVIDIA's NVFP4 file: Q8_0 after bf16_q8, routed NVFP4) rides as the 9th slot
        // of the same two launches (engine/kernels experts.cuh k_exp_*_mx<T, Q8_0>) instead of 4 launches of its own
        // (TIERLM_Q4X_SHARED_MX=0: the separate products, as before)
        auto mx_t = [](int t) { return t == T_NVFP4 || t == T_MXFP4 || t == T_Q4_K || t == T_Q5_K || t == T_Q3_K || t == T_Q2_K || t == T_IQ4_XS || iq_type(t); };
        // TIERLM_Q4X_SHARED_SPLIT=1 (off): also in a layer whose experts are split between VRAM and RAM, where the shared expert took four launches of its
        // own (two products, the activation, the add). The picks left to the processor then count as a group nobody reads, as with a shared expert of the routed type.
        static const bool mx_split = env_asked("TIERLM_Q4X_SHARED_SPLIT");
        if (mx_split && rxi >= 0 && !mxs_told) { mxs_told = true; std::fprintf(stderr, "engine: the shared expert rides in the experts' two launches in split layers too (TIERLM_Q4X_SHARED_SPLIT=1)\n"); }
        const bool mx = shared_mx && !sh_slot && L.down_s.data && (rxi < 0 || mx_split) && L.gate_s.type == T_Q8_0 && L.up_s.type == T_Q8_0 &&
                        L.down_s.type == T_Q8_0 && L.up_s.nb1 == L.gate_s.nb1 && mx_t(gm.type) && mx_t(L.down.type);
        const int Fs = (mx || sh_slot) && F2 != F ? F2 : 0, fbw = Fs ? (F > F2 ? F : F2) / 32 : 0;
        if (sh_slot || mx) { ep.shg = (const uint8_t *) L.gate_s.data; ep.shu = (const uint8_t *) L.up_s.data; ep.sh_row_bytes = (int64_t) L.gate_s.nb1; ep.sh_sc_g = ep.sh_sc_u = 1.0f; }
        ep.F = F; ep.K = E; ep.topk = NU; ep.nmax = W; ep.sel = rxi >= 0 ? r_selv : lsel; ep.x = hq; ep.x_stride = E / 32; ep.act = actq; ep.n_dev = &cur->n; ep.plan = use_plan ? eplan : nullptr;
        ep.Fs = Fs; ep.act_stride = fbw; ep.clamp = L.d4.clamp; ep.clamp_s = L.d4.clamp_s;
        // (wave 8) the experts on the int8 tensor cores, weights streamed (engine/kernels/wexp_tc.cuh), every width
        ExpDownArgs dshape;
        std::memset(&dshape, 0, sizeof dshape);
        dshape.d = (const uint8_t *) L.down.data; dshape.row_bytes = (int64_t) L.down.nb1; dshape.exp_bytes = (int64_t) L.down.nb2; dshape.F = F;
        if (sh_slot) { dshape.shd = (const uint8_t *) L.down_s.data; dshape.sh_row_bytes = (int64_t) L.down_s.nb1; }
        // (the expert kernels on the tensor cores have their own switch, TIERLM_Q4X_TC_EXPERTS=1, on top of TIERLM_Q4X_TC=1: on
        // the 5090 (Dec 21) TC=1 with them gave 1 accepted guess in 13,986 while the emulator, at the file's shapes, matches
        // tier P; off until the card says otherwise)
        static const bool tc_x = std::getenv("TIERLM_Q4X_TC_EXPERTS") && std::getenv("TIERLM_Q4X_TC_EXPERTS")[0] == '1';
        const bool xtc = !mx && tc_on() && tc_x && gm.type == L.down.type && wexp_ok(gm.type, ep, dshape);
        const bool xmx = mx && tc_on() && tc_x && gm.type == L.down.type && wexp_ok_mx(gm.type, ep, dshape);   // (routed on the tensor cores)
        // the pipelined kernels, when the file's shapes fit them (wexp_pipe.cuh's xp_ok); the shared expert rides in the same
        // launches as it does in the others (sh_slot: NVFP4, mx: Q8_0), or runs apart as before
        XpGuArgs xg; XpDownArgs xd;
        bool xp = false;
        if (xp_on && use_plan) {
            std::memset(&xg, 0, sizeof xg); std::memset(&xd, 0, sizeof xd);
            xg.sh = xd.sh = sh_slot ? XP_SH_FP4 : mx ? XP_SH_Q8 : XP_ROUTED;
            xg.e = ep; xg.e.Fs = xg.sh != XP_ROUTED && F2 != F ? F2 : 0;
            xg.xf = h; xg.xf_stride = E; xg.h = xp_h; xg.h_stride = std::max(m.n_ff_exp, m.n_ff_shexp);
            xd.e = dshape; xd.e.E = E; xd.e.Fs = xg.e.Fs; xd.e.topk = NU; xd.e.nmax = W; xd.e.plan = eplan;
            if (mx) { xd.e.shd = (const uint8_t *) L.down_s.data; xd.e.sh_row_bytes = (int64_t) L.down_s.nb1; }
            xp = xp_ok(gm.type, L.down.type, xg, xd);
            if (!xp && !xp_told && env_asked("TIERLM_Q4X_EXP2")) { xp_told = true; std::fprintf(stderr, "experts: TIERLM_Q4X_EXP2: this file's experts don't fit the pipelined kernels; the usual ones run\n"); }
        }
        // (a layer with no expert in VRAM and its shared expert apart: nothing for the card's expert kernels)
        if (xp_half && !xp && !xph_no) { xph_no = true; std::fprintf(stderr, "engine: TIERLM_Q4X_EX_HALF asked for, not used in some layers: %s\n", rxi >= 0 ? "their experts are split between VRAM and RAM, which other kernels run" : "the pipelined kernels don't run them"); }
        const bool no_vram = rxi >= 0 && ramx[(size_t) rxi].cap < 1 && !sh_slot && !mx;
        if (no_vram) {}
        else if (xp && xp_half) {
            if (!xph_told) { xph_told = true; std::fprintf(stderr, "engine: the experts in half-size items (%d and %d blocks fit the card; TIERLM_Q4X_EX_HALF=1)\n", xp_fit_gu, xp_fit_dn); }
            go("k_xp_gate_up_h", k_xp_gate_up_h, dim3((unsigned) xp_gu_grid(xg, xp_fit_gu, true)), dim3(xp_threads(true)), xp_gu_smem(true), xg);
        }
        else if (xp) go("k_xp_gate_up", k_xp_gate_up, dim3((unsigned) xp_gu_grid(xg, xp_fit_gu)), dim3(kXpThreads), xp_gu_smem(), xg);
        else if (mx) {
            const dim3 g((unsigned) ((Fs > F ? Fs : F) / 32), (unsigned) (W * NU + 1));
            switch (gm.type) {
#define X(T) case T: if constexpr (XcOk<T>::v) if (xmx) { go("k_exp_gu_tc_mx<" #T ",Q8_0>", k_exp_gu_tc_mx<T, T_Q8_0>, g, dim3(128), wexp_gu_smem<T>(), ep); break; } \
                     if (tt) go("k_exp_gate_up_t_mx<" #T ",Q8_0>", k_exp_gate_up_t_mx<T, T_Q8_0>, g, dim3(128), wgemv_smem(T), ep); \
                     else go("k_exp_gate_up_mx<" #T ",Q8_0>", k_exp_gate_up_mx<T, T_Q8_0>, g, dim3(256), wgemv_smem(T), ep); break;
                X(T_NVFP4) X(T_MXFP4) X(T_Q4_K) X(T_Q5_K) X(T_Q3_K) X(T_Q2_K) X(T_IQ4_XS) IQ_TYPES(X)
#undef X
                default: return fail("shared expert slot: routed type");
            }
        } else
        switch (gm.type) {
#define X(T) case T: if constexpr (XcOk<T>::v) if (xtc) { go("k_exp_gu_tc<" #T ">", k_exp_gu_tc<T>, dim3((Fs > F ? Fs : F) / 32, W * NU + 1), dim3(128), wexp_gu_smem<T>(), ep); break; } \
                 if (tt) go("k_exp_gate_up_t<" #T ">", k_exp_gate_up_t<T>, dim3((Fs > F ? Fs : F) / 32, W * NU + 1), dim3(128), wgemv_smem(T), ep); \
                 else go("k_exp_gate_up<" #T ">", k_exp_gate_up<T>, dim3((Fs > F ? Fs : F) / 32, W * NU + 1), dim3(256), wgemv_smem(T), ep); break;
            Q4_TYPES(X) IQ_TYPES(X)
#undef X
            default: return fail(std::string("expert weights of type ") + qtype_info(gm.type).name);
        }
        if (L.down_s.data && !sh_slot && !mx) {        // a shared expert of another type than the routed ones: products
            pmark(P_SHARED);
            if (!products({{L.gate_s, wseg(L.gate_s, WE_STORE, shg, F2)}, {L.up_s, wseg(L.up_s, WE_STORE, shu, F2)}}, hq, E / 32, E, W, "shared expert")) return false;
            go("k_swiglu_quant", k_swiglu_quant, dim3(8), dim3(128), 0, (const float *) shg, (const float *) shu, F2,
               (const float *) (L.gate_inp_s.data ? sgraw : nullptr), shq, L.d4.clamp_s, (const Step *) cur);
            if (!products({{L.down_s, wseg(L.down_s, WE_STORE, ysh, E)}}, shq, F2 / 32, F2, W, "shared expert down")) return false;
            pmark(P_EXPERTS);
        }
        ExpDownArgs dp;
        std::memset(&dp, 0, sizeof dp);
        dp.d = (const uint8_t *) L.down.data; dp.row_bytes = (int64_t) L.down.nb1; dp.exp_bytes = (int64_t) L.down.nb2; dp.sc = L.sc_down;
        if (sh_slot || mx) { dp.shd = (const uint8_t *) L.down_s.data; dp.sh_row_bytes = (int64_t) L.down_s.nb1; dp.sh_sc = 1.0f; dp.sg = L.gate_inp_s.data ? sgraw : nullptr; }
        if (cap2) { dp.cap2 = cap2; dp.d2 = share_at[3]; }
        dp.E = E; dp.F = F; dp.topk = NU; dp.nmax = W; dp.sel = rxi >= 0 ? r_selv : lsel; dp.wsel = wsel; dp.act = actq; dp.yd = yd; dp.cnt = ecnt; dp.n_dev = &cur->n; dp.plan = use_plan ? eplan : nullptr;
        dp.group = group_reads & 1;
        dp.Fs = Fs; dp.act_stride = fbw;
        const bool apart = L.down_s.data && !sh_slot && !mx;   // (then the block's sum is stored, the shared part added, one add kernel)
        float * ty = tr ? trace_ptr(tr, tp) : apart ? yex : nullptr;
        ++tp;
        if (rxi >= 0) { dp.y = r_ydummy; dp.y_stride = E; }   // (split: k_mbx_combine sums the picks below)
        else if (ty) { dp.y = ty; dp.y_stride = E; }   // (traced: the block's output stored, then added below)
        else { dp.X = X; dp.X_stride = (int64_t) HC * E; dp.inj = injf; dp.inj_stride = HC; dp.HC = HC; }
        if (no_vram) {}
        else if (xp) {
            const int fs = xd.e.Fs;
            xd.e = dp; xd.e.Fs = fs; xd.e.act_stride = 0; xd.e.cnt = xp_cnt; xd.h = xg.h; xd.h_stride = xg.h_stride;
            if (xp_half) go("k_xp_down_h", k_xp_down_h, dim3((unsigned) xp_down_grid(xd, xp_fit_dn, true)), dim3(xp_threads(true)), xp_down_smem(true), xd);
            else go("k_xp_down", k_xp_down, dim3((unsigned) xp_down_grid(xd, xp_fit_dn)), dim3(kXpThreads), xp_down_smem(), xd);
        } else if (mx) {
            switch (L.down.type) {
#define X(T) case T: if constexpr (XcOk<T>::v) if (xmx) { go("k_exp_down_tc_mx<" #T ",Q8_0>", k_exp_down_tc_mx<T, T_Q8_0>, dim3(E / 32, W * NU + 1), dim3(128), wexp_down_smem<T>(), dp); break; } \
                     if (tt) go("k_exp_down_t_mx<" #T ",Q8_0>", k_exp_down_t_mx<T, T_Q8_0>, dim3(E / 32, W * NU + 1), dim3(64), wgemv_smem(T), dp); \
                     else go("k_exp_down_mx<" #T ",Q8_0>", k_exp_down_mx<T, T_Q8_0>, dim3(E / 32, W * NU + 1), dim3(128), wgemv_smem(T), dp); break;
                X(T_NVFP4) X(T_MXFP4) X(T_Q4_K) X(T_Q5_K) X(T_Q3_K) X(T_Q2_K) X(T_IQ4_XS) IQ_TYPES(X)
#undef X
                default: return fail("shared expert slot: routed type");
            }
        } else
        switch (L.down.type) {
#define X(T) case T: if constexpr (XcOk<T>::v) if (xtc) { go("k_exp_down_tc<" #T ">", k_exp_down_tc<T>, dim3(E / 32, W * NU + 1), dim3(128), wexp_down_smem<T>(), dp); break; } \
                 if (tt) go("k_exp_down_t<" #T ">", k_exp_down_t<T>, dim3(E / 32, W * NU + 1), dim3(64), wgemv_smem(T), dp); \
                 else go("k_exp_down<" #T ">", k_exp_down<T>, dim3(E / 32, W * NU + 1), dim3(128), wgemv_smem(T), dp); break;
            Q4_TYPES(X) IQ_TYPES(X)
#undef X
            default: return fail(std::string("expert weights of type ") + qtype_info(L.down.type).name);
        }
        if (rxi >= 0) {                                 // every pick in router order, each with its weight, then the shared expert
            ca.where = r_where; ca.st = pa.st; ca.timeout = r_timeout; ca.wsel = wsel; ca.has_shared = sh_slot || mx ? 1 : 0;
            ca.sg = (sh_slot || mx) && L.gate_inp_s.data ? sgraw : nullptr; ca.yd = yd; ca.E = E; ca.topk = NU; ca.nmax = W; ca.n_dev = &cur->n;
            if (ty) { ca.y = ty; ca.y_stride = E; }
            else { ca.X = X; ca.X_stride = (int64_t) HC * E; ca.inj = injf; ca.inj_stride = HC; ca.HC = HC; }
            go("k_mbx_combine", k_mbx_combine<128>, dim3((unsigned) (E / 32)), dim3(128), 0, ca);
        }
        if (ty) go("k_add_inject", k_add_inject, dim3((E + 255) / 256, W), dim3(256), 0, X, ty,
                   (const float *) (apart ? ysh : nullptr), (const float *) injf, E, HC, (const Step *) cur);
        return err.empty();
    }

    // ---- a check: the window (undo-style), the accept step on the card, the state advanced by its count. A check of
    // one token (no guesses: a plain reply word whose pick is made on the card) is a plain step, its state written as it
    // goes: the anchor is always kept, so there is nothing to undo or replay ----
    bool record_check(int W, bool big_q) {
        copy(c_in, hc_in, offsetof(CheckIn, q) + (size_t) (W - 1) * sizeof(hc_in->q[0]), H2D);
        if (big_q) copy(c_q, hc_q, sizeof(SmpDraftCand) * (size_t) (W - 1), H2D);
#if defined(TLM_HOST_EMU)
        const bool given = emu_check_logits != nullptr;
        if (given) for (int c = 0; c < W; ++c) std::memcpy(logits + (size_t) c * vstride, emu_check_logits + (size_t) c * m.n_vocab, (size_t) m.n_vocab * 4);
#else
        const bool given = false;
#endif
        check_mode = true;
        const bool ok = given || record_step(W, nullptr, W > 1);
        check_mode = false;
        if (!ok) return false;
        pmark(P_ACCEPT);
        const SmpJob * dj = &c_in->job;
#if defined(TLM_HOST_EMU)
        smp_run_emu(*dj);
#else
        const unsigned nch = (unsigned) ((m.n_vocab + kSmpChunk - 1) / kSmpChunk);
        go("k_smp_select", k_smp_select_at, dim3(nch, (unsigned) W), dim3(kSmpThreads), 0, dj);
        go("k_smp_finish", k_smp_finish_at, dim3((unsigned) W), dim3(kSmpThreads), 0, dj);
        go("k_smp_resolve", k_smp_resolve_at, dim3(1), dim3(kSmpThreads), 0, dj);
#endif
        cur = d_step;
        if (W > 1 && !given) {                              // (the kept count for the commit: in the graph after a check
            go("k_keep_commit", k_keep_commit, dim3(1), dim3(1), 0, gdn_tab ? d_cmt : cur, (const int32_t *) &c_out->rep.n_keep);
            pmark(P_COMMIT);                                //  with gdn_tab, as its own graph after it otherwise)
            if (!(gdn_tab && cmt_async) && !commits(W, true)) return false;
        }
        pmark(P_OUT);
        copy(hc_out, c_out, sizeof(CheckOut), D2H);
        if (o.want_hidden) copy(h_hid, hid, (size_t) W * hid_w() * 4, D2H);
        if (picks) copy(h_picks, picks, (size_t) pick_rows() * WMAX * m.n_expert_used * 4, D2H);
        if (!o.tap_layers.empty() && taps_host) copy(h_taps, taps, (size_t) W * o.tap_layers.size() * E * 4, D2H);
        if (m.n_qsa > 0) copy(h_idx, idxk, (size_t) W * m.n_qsa * m.qsa_dim * 4, D2H);
        return err.empty();
    }
#if !defined(TLM_HOST_EMU)
    cudaGraphExec_t cgraphs[4][WMAX + 1] = {};             // [draft candidates in c_q, + 2: the taps not copied to the host]
    cudaGraphExec_t agraphs[WMAX + 1] = {};
#endif
#if !defined(TLM_HOST_EMU)
    cudaGraphExec_t cmt_graphs[2] = {};                    // the commit after a check (count already on the card), after accept()
#endif
    // rec() (the commit) as a graph on the side stream behind what the main stream has queued so far
    bool commit_async(int which, const char * kind, const std::function<bool()> & rec) {
        if (!cmt_told) { cmt_told = true; std::fprintf(stderr, "engine: the kept state is written on a stream of its own (%s; TIERLM_Q4X_COMMIT_ASYNC=1)\n", gdn_ctr ? "with the fused DeltaNet middle" : "the DeltaNet middle in 3-4 launches"); }
#if defined(TLM_HOST_EMU)
        (void) which;
        return run_rec(nullptr, kind, 1, rec);
#else
        void * slot = prof_uncaptured() ? nullptr : &cmt_graphs[which];
        if (cudaEventRecord(ev_fork, stream) != cudaSuccess || cudaStreamWaitEvent(side, ev_fork, 0) != cudaSuccess) return fail("the commit's stream order failed");
        std::swap(stream, side);
        const bool ok = run_rec(slot, kind, 1, rec);
        std::swap(stream, side);
        if (!ok) return false;
        if (cudaEventRecord(ev_join, side) != cudaSuccess) return fail("the commit's event failed");
        cmt_pending = true;
        return true;
#endif
    }
    void wait_commit() {                                    // the main stream behind the pending commit (no host wait)
#if !defined(TLM_HOST_EMU)
        if (cmt_pending) { cudaStreamWaitEvent(stream, ev_join, 0); cmt_pending = false; }
#endif
    }
    int settle() override {                                 // the host behind the pending commit
#if !defined(TLM_HOST_EMU)
        if (cmt_pending) {
            std::string e2;
            if (!r_sync(side, e2)) { err = e2; return 1; }
            cmt_pending = false;
        }
#endif
        return 0;
    }
    // The sampler's job for rows of logits on the card, its lists in the block d (host copy h) that goes there before it runs
    bool smp_job(SmpJob & j, const float * lg, int rows, const CheckRules & r, int mode, CheckIn * d, CheckIn * h) {
        std::memset(&j, 0, sizeof j);
        j.logits = lg; j.stride = vstride; j.vocab = m.n_vocab; j.rows = rows; j.mode = mode;
        j.r.temperature = r.temperature; j.r.top_p = r.top_p; j.r.min_p = r.min_p; j.r.top_k = r.top_k;
        j.r.repeat_penalty = r.repeat_penalty; j.r.presence_penalty = r.presence_penalty; j.r.frequency_penalty = r.frequency_penalty;
        j.r.repeat_last_n = r.repeat_last_n;
        std::copy(r.recent.begin(), r.recent.end(), h->recent); j.recent = d->recent; j.n_recent = (int) r.recent.size();
        std::copy(r.banned.begin(), r.banned.end(), h->banned); j.banned = d->banned; j.n_banned = (int) r.banned.size();
        size_t off_row = 0;
        smp_scratch_bytes(kSmpRows, m.n_vocab, &off_row);
        j.cand = (uint64_t *) smp_scr; j.row = (SmpRow *) (smp_scr + off_row);
        return smp_prepare(j);
    }
    int check(int n, int pos0, const int32_t * tokens, const float * e, const float * pl, const CheckRules & r, CheckReport & rep,
              float * out_idx, float * out_hid, float * out_taps) override {
        gap_host(3);
        if (family) { err = "check() is the standalone call"; return 1; }
        if (n < 1 || n > WMAX || pos0 < 0 || pos0 + n > m.ctx) { err = "check window out of range"; return 1; }
        if (pending_undo) { err = "a check wasn't accepted before the next step"; return 1; }
        if (const char * why = check_refuse(r)) { err = std::string("the accept step on the card: ") + why; return 1; }
        if (!r.flags.empty() && (int) r.flags.size() != n) { err = "a check's flags: one a token"; return 1; }
        if (r.ratio && n > 1 && (!r.q || (int) r.q->size() < n - 1)) { err = "ratio accept without the draft's probabilities (q: one list a guess)"; return 1; }
        if (!dn_back()) return 1;
        const double pt0 = prof_every ? now_ms() : 0.0;
        bool pgraph = false;
        h_step->n = n; h_step->pos0 = pos0; h_step->undo = n > 1 ? 1 : 0; h_step->n_keep = n > 1 ? 0 : 1;   // (one token: a plain step)
        for (int c = 0; c < WMAX; ++c) h_step->pos[c] = pos0 + c;
        fill_rope(*h_step, pos0);
        h_step->hot = hot_only ? 1 : 0;
        if (m.tok_embd.data) std::memcpy(h_tok, tokens, (size_t) n * 4);
        else { std::memcpy(h_embd, e, (size_t) n * E * 4); if (m.d4) std::memcpy(h_tok, tokens, (size_t) n * 4); }
        const bool late = K_ple > 0 && !pl && late_ple && takes_late_ple();
        if (K_ple > 0 && !late) { if (!pl) { err = "n-gram rows needed"; return 1; } std::memcpy(h_ple, pl, (size_t) n * K_ple * 4); }
        if (h_ple_ready) ple_ready(late ? 0 : 1);
        CheckIn & in = *hc_in;
        SmpJob & j = in.job;
        if (!smp_job(j, logits, n, r, r.ratio ? kSmpRatio : kSmpMatch, c_in, hc_in)) { err = "the accept step can't take these settings on the card"; return 1; }
        for (int c = 0; c < n; ++c) { in.tok[c] = tokens[c]; in.flag[c] = r.flags.empty() ? 0 : r.flags[(size_t) c]; }
        in.n_guess = n - 1;
        j.tokens = c_in->tok; j.tflag = c_in->flag; j.n_guess = &c_in->n_guess; j.report = &c_out->rep;
        // the generator's next outputs (std::mt19937 gives the same ones in every library); it moves on by those used, below
        j.draws = c_in->draws; j.n_draws = kSmpDraws; j.n_drawn = &c_out->drawn;
        if (r.temperature > 0.0f) { std::mt19937 g = *r.rng; for (uint32_t & u : in.draws) u = (uint32_t) g(); }
        bool big_q = false;
        if (r.ratio && n > 1) {
            for (int i = 0; i < n - 1; ++i) big_q = big_q || (*r.q)[(size_t) i].size() > (size_t) kQs;
            for (int i = 0; i < n - 1; ++i) {
                const DraftList & l = (*r.q)[(size_t) i];
                int32_t * id = big_q ? hc_q[i].id : in.q[i].id;
                float * p = big_q ? hc_q[i].q : in.q[i].p;
                in.qn[i] = (int32_t) l.size();
                for (size_t t = 0; t < l.size(); ++t) { id[t] = l[t].first; p[t] = l[t].second; }
            }
            j.qn = c_in->qn;
            j.qid = big_q ? c_q[0].id : c_in->q[0].id; j.qp = big_q ? c_q[0].q : c_in->q[0].p;
            j.q_stride = (int) ((big_q ? sizeof(SmpDraftCand) : sizeof(in.q[0])) / 4);
        }
        const int W = n;
        const bool stay = std::exchange(taps_stay, false), behind = bs_ready(n, r, stay && !out_taps);
        bs.on = false;
        if (behind && bs_fly) { std::string e3; if (!r_sync(stream, e3)) { err = e3; return 1; } bs_fly = false; }   // (h_bin is about to be written)
        bool committed = false;
        RamGuard rg(this);
        wait_commit();
        const double pt1 = prof_every ? now_ms() : 0.0;
#if defined(TLM_HOST_EMU)
        (void) behind;
        bool rec = true;
        for (const GraphLine & g : glines) if (g.kind == "accept" && g.width == W) rec = false;
        if (rec) begin_hash();
        prof_begin(false);
        const bool ok = record_check(W, big_q);
        prof_stop(PK_CHECK, W, false);
        if (rec) end_hash("accept", W);
        if (!ok) return 1;
#else
        taps_host = !(taps_one && !out_taps);
        struct TapsBack { bool & f; ~TapsBack() { f = true; } } taps_back{taps_host};
        if (taps_one && !taps_told && !o.tap_layers.empty() && !taps_host) {
            taps_told = true;
            std::fprintf(stderr, "engine: the drafter's %d taps: one launch each, a check's rows stay on the card (TIERLM_Q4X_TAPS_ONE=1)\n", (int) o.tap_layers.size());
        }
        cudaGraphExec_t & gx = cgraphs[(big_q ? 1 : 0) + (taps_host ? 0 : 2)][W];
        if (o.graphs && !prof_uncaptured()) {
            pgraph = true;
            if (!gx) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) { err = "graph capture failed to start"; return 1; }
                begin_hash();
                prof_begin(true);
                const bool ok = record_check(W, big_q);
                prof_stop(PK_CHECK, W, true);
                end_hash("accept", W);
                if (cudaStreamEndCapture(stream, &g) != cudaSuccess || !ok) { if (g) cudaGraphDestroy(g); (void) cudaGetLastError(); if (err.empty()) err = "graph capture failed"; return 1; }
                if (cudaGraphInstantiateWithFlags(&gx, g, 0) != cudaSuccess) { cudaGraphDestroy(g); (void) cudaGetLastError(); err = "graph instantiate failed"; return 1; }
                mem_note("a graph captured, tokens wide:", W);
                cudaGraphDestroy(g);
            }
            gap_mark(2); gap_host(4);
            if (cudaGraphLaunch(gx, stream) != cudaSuccess) { (void) cudaGetLastError(); err = "graph launch failed"; return 1; }
            gap_host(5); gap_mark(3);
            if (late) {
                r_kick(stream);
                bool ok = false;
                try { ok = late_ple(h_ple); } catch (...) {}
                ple_ready(1);                               // (either way: the card isn't left waiting)
                if (!ok) { std::string e3; (void) r_sync(stream, e3); err = "the n-gram rows couldn't be read"; return 1; }
            }
            if (behind) {
                // (the state's commit forks off before the drafter's work, or it would wait for it; it reads its count on the card)
                if (W > 1 && gdn_tab && cmt_async) { if (!commit_async(0, "commit-after-check", [&] { return commits(W, true); })) return 1; committed = true; }
                gap_was = gap_g;
                if (!bs_launch(W, pos0)) return 1;
            }
        } else {
            prof_begin(false);
            const bool ok = record_check(W, big_q);
            prof_stop(PK_CHECK, W, false);
            if (!ok) return 1;
        }
#endif
        std::string e2;
        if (!(behind ? sync_check(e2) : sync_step(e2))) { err = e2; return 1; }
        if (!rg.finish()) { err = "the RAM experts' worker didn't answer this check"; return 1; }
        gap_host(6);
        if (o.graphs) gap_take(W);
        const double pt2 = prof_every ? now_ms() : 0.0;
        const SmpKeepReport & hr = hc_out->rep;
        rep.n_keep = hr.n_keep; rep.n_out = hr.n_out; rep.stop = hr.stop != 0;
        for (int i = 0; i < 16; ++i) rep.tokens[i] = hr.tokens[i];
        if (r.temperature > 0.0f) r.rng->discard((unsigned long long) hc_out->drawn);
        if (behind) {                                       // (what k_dfl_next made of the same report)
            bs = Beside{};
            bs.on = hr.n_out > 0 && hr.n_out <= WMAX; bs.sample = h_bin_fill; bs.pos0 = pos0; bs.keep = hr.n_keep + 1; bs.pos = pos0 + bs.keep;
            bs.anchor = bs.on ? hr.tokens[hr.n_out - 1] : -1;
            const int dr = h_bin_fill ? hc_out->drawn : 0;
            if (dr < 0 || dr > DFL_NEXT_U - WMAX) bs.on = false;
            for (int c = 0; bs.on && h_bin_fill && c < m.dfl.block - 1; ++c) bs.u[c] = bs_u[dr + c];
        }
        if (out_hid && o.want_hidden) std::memcpy(out_hid, h_hid, (size_t) n * hid_w() * 4);
        if (out_taps && !o.tap_layers.empty()) std::memcpy(out_taps, h_taps, (size_t) n * o.tap_layers.size() * E * 4);
        if (out_idx && m.n_qsa > 0) std::memcpy(out_idx, h_idx, (size_t) n * m.n_qsa * m.qsa_dim * 4);
        if (prof_every) prof_take(PK_CHECK, W, pgraph, pt0, pt1, pt2, now_ms());
        if (W > 1 && gdn_tab && cmt_async && !committed && !commit_async(0, "commit-after-check", [&] { return commits(W, true); })) return 1;
        return 0;
    }

    // ---- the MTP block over W columns: input, its layer, its own mixer, the head, the last column's pick ----
    int mh() const { return m.nc ? 1 : HC; }               // the streams the block reads and writes (NemoChonk's has one)
    bool record_mtp(int W) {
        cur = d_mstep;
        copy(d_mstep, h_mstep, sizeof(Step), H2D);
        copy(m_e, hm_e, (size_t) W * E * 4, H2D);
        copy(m_h, hm_h, (size_t) W * mh() * E * 4, H2D);
        if (!mtp_body(W, m_pick)) return false;
        copy(hm_pick, m_pick, 8, D2H);
        copy(hm_hout, m_hout, (size_t) W * mh() * E * 4, D2H);
        return err.empty();
    }
    // k chained guesses of one column each: guess i reads guess i-1's pick (its embedding row gathered here) and the
    // block's own copies; picks to m_pick[2i], m_pick[2i + 1]
    bool record_mtp_chain(int k, bool drawn = false) {
        cur = d_mstep;
        copy(d_mstep, h_mstep, sizeof(Step), H2D);
        copy(m_e, hm_e, (size_t) E * 4, H2D);
        copy(m_h, hm_h, (size_t) mh() * E * 4, H2D);
        if (drawn) copy(ch_in, hch_in, sizeof(ChainIn), H2D);
        const Mat & te = m.mtp.embd;
        for (int i = 0; i < k; ++i) {
            if (i > 0) {
                go("k_step_next", k_step_next, dim3(1), dim3(1), 0, cur);
                EmbedP ep;
                std::memset(&ep, 0, sizeof ep);
                ep.X = m_e; ep.E = E; ep.HC = 1; ep.st = cur; ep.scale = m.mtp.embd_scale;
                ep.tok = (const int32_t *) (m_pick + 2 * (i - 1)); ep.table = (const uint8_t *) te.data; ep.type = te.type;
                ep.row_bytes = (int64_t) te.nb1; ep.blk = qtype_info(te.type).blk; ep.bbytes = qtype_info(te.type).bytes;
                go("k_embed", k_embed, dim3((E + 255) / 256, 1), dim3(256), 0, ep);
                copy(m_h, m_hout, (size_t) mh() * E * 4, D2D);
            }
            if (drawn) {                                    // its row's list, then the guess drawn from it
                if (!mtp_body(1, m_pick + 2 * i)) return false;
                const SmpJob * dj = &ch_in->job[i];
                int32_t * pk = (int32_t *) (m_pick + 2 * i);
#if defined(TLM_HOST_EMU)
                smp_rows_emu(*dj);
                smp_draw_emu(*dj, i, pk);
#else
                go("k_smp_select", k_smp_select_at, dim3((unsigned) hch_in->job[i].n_chunks), dim3(kSmpThreads), 0, dj);
                go("k_smp_finish", k_smp_finish_at, dim3(1), dim3(kSmpThreads), 0, dj);
                go("k_smp_draw", k_smp_draw_at, dim3(1), dim3(kSmpThreads), 0, dj, i, pk);
#endif
                continue;
            }
            if (!mtp_body(1, m_pick + 2 * i, m.mtp.draft_vocab > 0)) return false;
            if (m.mtp.draft_vocab > 0 && m.mtp.draft_vocab_check)      // (tests: the full head's pick beside it)
                go("k_pick_last", k_pick_last, dim3(1), dim3(1024), 0, (const float *) m_logits, vstride, m.n_vocab, (int32_t *) (sh_full + 2 * i), sh_full + 2 * i + 1, (const Step *) cur);
        }
        copy(hm_pick, m_pick, (size_t) 2 * k * 4, D2H);
        if (drawn) {
            copy(hch_row, hch_in->job[0].row, (size_t) k * sizeof(SmpRow), D2H);
            copy(hm_hout, m_hout, (size_t) mh() * E * 4, D2H);
            return err.empty();
        }
        if (m.mtp.draft_vocab > 0 && m.mtp.draft_vocab_check) copy(hm_pick + 2 * WMAX, sh_full, (size_t) 2 * k * 4, D2H);
        return err.empty();
    }
    bool mtp_body(int W, float * pick, bool shortlist = false, bool catchup = false) {
        if (m.nc) return nc_mtp_body(W, pick, catchup);
        if (m.nm) return nm_mtp_body(W, pick, catchup);
        const MtpBlock & B = m.mtp;
        MtpInP ip;
        std::memset(&ip, 0, sizeof ip);
        ip.e = m_e; ip.h = m_h; ip.enorm = B.enorm; ip.hnorm = B.hnorm; ip.enq = m_enq; ip.hnq = m_hnq; ip.E = E; ip.HC = HC;
        ip.eps = m.rms_eps; ip.st = cur;
        go("k_mtp_in", k_mtp_in, dim3(1 + HC, W), dim3(256), 0, ip);
        Mat left = B.eh_proj, right = B.eh_proj;           // eh_proj's two halves: the embedding's, the copy's
        left.ne0 = right.ne0 = E;
        right.data = (const uint8_t *) B.eh_proj.data + row_bytes(B.eh_proj.type, E);
        if (!products({{left, wseg(left, WE_STORE, m_a, E)}}, m_enq, E / 32, E, W, "MTP input")) return false;
        for (int k = 0; k < HC; ++k)
            if (!products({{right, wseg(right, WE_STORE, X + (size_t) k * E, HC * E)}}, m_hnq + (size_t) k * E / 32, HC * E / 32, E, W, "MTP input")) return false;
        go("k_add_copies", k_add_copies, dim3((E + 255) / 256, W), dim3(256), 0, X, (const float *) m_a, E, HC, (const Step *) cur);
        int tp = 0;
        // A catch-up wants only the MTP cache's rows: since the idea of PR #3 (cache-only MTP updates), the layer stops
        // once they're written (TIERLM_Q4X_MTP_KV_ONLY=0: the whole layer, as before)
        if (!layer(m.n_layer, B.layer, W, nullptr, tp, false, catchup && mtp_kv_only && B.layer.kind != DELTANET)) return false;
        if (catchup) return err.empty();
        if (!m.plain) copy(m_hout, X, (size_t) W * HC * E * 4, D2D);
        if (!mixer(B.head, false, W, "MTP mixer")) return false;
        if (m.plain) copy(m_hout, h, (size_t) W * E * 4, D2D);   // (Qwen3.5's: the next guess reads what its norm gives)
        if (shortlist) {                                    // the draft vocabulary: its rows only, ids mapped back on the card
            Mat sh = m.head;
            sh.data = sh_head; sh.ne1 = sh_cap;
            if (!products({{sh, wseg(sh, WE_STORE, sh_logits, sh_cap)}}, hq, E / 32, E, W, "MTP draft head")) return false;
            go("k_pick_short", k_pick_short, dim3(1), dim3(1024), 0, (const float *) sh_logits, (const int32_t *) sh_ids, (const int *) sh_n, (int32_t *) pick, pick + 1);
            if (!m.mtp.draft_vocab_check) return err.empty();
        }
        if (!products({{m.head, wseg(m.head, WE_STORE, m_logits, vstride, 1.0f, 0, m.n_vocab)}}, hq, E / 32, E, W, "MTP head")) return false;
        if (shortlist) return err.empty();
        go("k_pick_last", k_pick_last, dim3(1), dim3(1024), 0, (const float *) m_logits, vstride, m.n_vocab, (int32_t *) pick, pick + 1, (const Step *) cur);
        return err.empty();
    }
#if !defined(TLM_HOST_EMU)
    cudaGraphExec_t kgraphs[WMAX + 1] = {};
#endif
    // ---- the MTP catch-up (after a check: the kept tokens' rows into the block's cache) waits for the next chain's
    // graph and runs at its start (TIERLM_Q4X_MTP_FOLD=0: at once, as before) ----
    int mp_n = 0, mp_pos = 0;
    Step * d_cstep = nullptr, * h_cstep = nullptr;
    float * hm_ce = nullptr, * hm_ch = nullptr;
    bool mtp_fold = !(std::getenv("TIERLM_Q4X_MTP_FOLD") && std::getenv("TIERLM_Q4X_MTP_FOLD")[0] == '0');
    bool mtp_kv_only = !(std::getenv("TIERLM_Q4X_MTP_KV_ONLY") && std::getenv("TIERLM_Q4X_MTP_KV_ONLY")[0] == '0');
#if !defined(TLM_HOST_EMU)
    cudaGraphExec_t kcgraphs[WMAX + 1][WMAX + 1] = {}, cugraphs[WMAX + 1] = {};
    cudaGraphExec_t ksgraphs[WMAX + 1][WMAX + 1] = {};       // (drawn guesses: [guesses][rows caught up first])
#endif
#if defined(TLM_HOST_EMU)
    // (tests: Q4X_MTP_KV_HASH=1 prints a hash of the MTP block's context memory, cells 0..n-1, after each chain)
    void mtp_kv_hash(int n) const {
        static const bool on = std::getenv("Q4X_MTP_KV_HASH") && std::getenv("Q4X_MTP_KV_HASH")[0] == '1';
        if (!on || !m.mtp.layer.k_cache) return;
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](const void * p, size_t b) { for (size_t i = 0; i < b; ++i) { h ^= ((const uint8_t *) p)[i]; h *= 1099511628211ull; } };
        mix(m.mtp.layer.k_cache, (size_t) n * m.mtp.layer.k_row);
        mix(m.mtp.layer.v_cache, (size_t) n * m.mtp.layer.v_row);
        std::fprintf(stderr, "mtp kv: %d cells %016llx\n", n, (unsigned long long) h);
    }
#endif
    bool record_catchup(int W) {
        cur = d_cstep;
        copy(d_cstep, h_cstep, sizeof(Step), H2D);
        copy(m_e, hm_ce, (size_t) W * E * 4, H2D);
        copy(m_h, hm_ch, (size_t) W * mh() * E * 4, H2D);
        return mtp_body(W, m_pick + 2 * WMAX, false, true);
    }
    int mtp_flush() {                                       // the waiting catch-up alone
        if (!mp_n) return 0;
        const int W = mp_n;
        mp_n = 0;
#if !defined(TLM_HOST_EMU)
        void * slot = &cugraphs[W];
#else
        void * slot = nullptr;
#endif
        if (!run_rec(slot, "catchup", W, [&] { return record_catchup(W); })) return 1;
        std::string e2;
        if (!sync_step(e2)) { err = e2; return 1; }
        return 0;
    }
    // set_rope: the next call's rotary positions ([n][3] a token, [n][3] its block's first cell); none: the cells
    int rope_n = 0, rope_r[WMAX][3] = {}, rope_b[WMAX][3] = {};
    void set_rope(const int * r, const int * b, int n) override {
        rope_n = r && b && n > 0 ? (n < WMAX ? n : WMAX) : 0;
        for (int c = 0; c < rope_n; ++c) for (int j = 0; j < 3; ++j) { rope_r[c][j] = r[3 * c + j]; rope_b[c][j] = b[3 * c + j]; }
    }
    void fill_rope(Step & s, int pos0) const {
        int R = 4;
        for (const Layer & L : m.layers) if (L.qsa_ratio) { R = L.qsa_ratio; break; }
        for (int c = 0; c < WMAX; ++c) for (int j = 0; j < 3; ++j) {
            const int k = c < rope_n ? c : rope_n - 1;      // (columns past the window: never read)
            s.r3[j][c] = rope_n ? rope_r[k][j] : pos0 + c; s.b3[j][c] = rope_n ? rope_b[k][j] : pos0 + c - R + 1;
        }
    }
    int mtp_chain_dist(int k, int pos0, const float * e, const float * h_in, float * h_out, const CheckRules & r, const uint32_t * raw,
                       int32_t * toks, std::vector<DraftList> & dist) override {
        if (family || !m.mtp.on || !m.mtp.embd.data || !ch_in) { err = "no chained MTP guesses in this engine"; return 1; }
        if (k < 1 || k > WMAX || pos0 < 0 || pos0 + k > m.ctx) { err = "MTP chain out of range"; return 1; }
        if (!(r.temperature > 0.0f) || r.repeat_penalty != 1.0f || r.presence_penalty != 0.0f || r.frequency_penalty != 0.0f) { err = "drawn guesses in one graph: these settings"; return 1; }
        size_t off_row = 0;
        smp_scratch_bytes(kSmpRows, m.n_vocab, &off_row);
        for (int i = 0; i < k; ++i) {
            SmpJob & j = hch_in->job[i];
            if (!smp_job(j, m_logits, 1, r, kSmpPick, c_in, hc_in)) { err = "these settings can't be sampled on the card"; return 1; }
            j.row = (SmpRow *) (smp_scr + off_row) + i;
            j.draws = ch_in->draws; j.n_draws = 2 * WMAX;
        }
        std::memcpy(hch_in->draws, raw, (size_t) 2 * k * 4);
        h_mstep->n = 1; h_mstep->pos0 = pos0; h_mstep->undo = 0; h_mstep->n_keep = 1;
        for (int c = 0; c < WMAX; ++c) h_mstep->pos[c] = pos0 + c;
        fill_rope(*h_mstep, pos0);
        std::memcpy(hm_e, e, (size_t) E * 4);
        std::memcpy(hm_h, h_in, (size_t) mh() * E * 4);
        const int pn = mp_n;                                // (a catch-up waiting goes first, in the same graph, as in mtp_chain)
        mp_n = 0;
#if !defined(TLM_HOST_EMU)
        void * slot = (void *) &ksgraphs[k][pn];
#else
        void * slot = nullptr;
#endif
        gap_mark(0);
        if (!run_rec(slot, pn ? "drawn+catchup" : "drawn", k * 100 + pn, [&] { return (!pn || record_catchup(pn)) && record_mtp_chain(k, true); })) return 1;
        gap_mark(1);
        std::string e2;
        if (!sync_step(e2)) { err = e2; return 1; }
        dist.resize((size_t) k);
        for (int i = 0; i < k; ++i) {
            std::memcpy(&toks[i], hm_pick + 2 * i, 4);
            const SmpRow & row = hch_row[i];
            if (row.n < 1 || row.n > kSmpKeep || toks[i] < 0 || toks[i] >= m.n_vocab) { err = "a drawn guess came back wrong"; return 1; }
            dist[(size_t) i].resize((size_t) row.n);
            for (int t = 0; t < row.n; ++t) dist[(size_t) i][(size_t) t] = {row.id[t], row.p[t]};
        }
        if (h_out) std::memcpy(h_out, hm_hout, (size_t) mh() * E * 4);
        return 0;
    }
    int mtp_chain(int k, int pos0, const float * e, const float * h_in, int32_t * toks, float * probs) override {
        if (family || !m.mtp.on || !m.mtp.embd.data) { err = "no chained MTP guesses in this engine"; return 1; }
        if (k < 1 || k > WMAX || pos0 < 0 || pos0 + k > m.ctx) { err = "MTP chain out of range"; return 1; }
        h_mstep->n = 1; h_mstep->pos0 = pos0; h_mstep->undo = 0; h_mstep->n_keep = 1;
        for (int c = 0; c < WMAX; ++c) h_mstep->pos[c] = pos0 + c;
        fill_rope(*h_mstep, pos0);
        std::memcpy(hm_e, e, (size_t) E * 4);
        std::memcpy(hm_h, h_in, (size_t) mh() * E * 4);
        // a catch-up waiting (mtp_step with nothing wanted): its rows go into the MTP cache first, in the same graph
        const int pn = mp_n;
        mp_n = 0;
#if !defined(TLM_HOST_EMU)
        void * slot = pn ? (void *) &kcgraphs[k][pn] : (void *) &kgraphs[k];
#else
        void * slot = nullptr;
#endif
        if (!run_rec(slot, pn ? "draft+catchup" : "draft", pn ? k * 100 + pn : k, [&] { return (!pn || record_catchup(pn)) && record_mtp_chain(k); })) return 1;
        std::string e2;
        if (!sync_step(e2)) { err = e2; return 1; }
#if defined(TLM_HOST_EMU)
        mtp_kv_hash(pos0 + k);
#endif
        for (int i = 0; i < k; ++i) { std::memcpy(&toks[i], hm_pick + 2 * i, 4); probs[i] = hm_pick[2 * i + 1]; }
        if (m.mtp.draft_vocab > 0 && m.mtp.draft_vocab_check)
            for (int i = 0; i < k; ++i) {
                int32_t full; std::memcpy(&full, hm_pick + 2 * WMAX + 2 * i, 4);
                if (full >= 0 && full < (int32_t) sh_in.size() && sh_in[(size_t) full]) { ++st_in; st_same += full == toks[i]; } else ++st_out;
            }
        return 0;
    }
    int short_add(const int32_t * ids, int n) override {
        if (sh_cap <= 0) return 0;
        if (sh_in.empty()) sh_in.assign((size_t) m.n_vocab, 0);
        const int first = (int) sh_host.size();
        for (int i = 0; i < n && (int) sh_host.size() < sh_cap; ++i)
            if (ids[i] >= 0 && ids[i] < m.n_vocab && !sh_in[(size_t) ids[i]]) { sh_in[(size_t) ids[i]] = 1; sh_host.push_back(ids[i]); }
        const int added = (int) sh_host.size() - first;
        if (added == 0) return 0;
        bs.stale = true;                                    // (a guess queued behind the last check was made without these words; this follows it on the stream)
        r_copy(sh_ids + first, sh_host.data() + first, (size_t) added * 4, H2D, stream);
        const int nn = (int) sh_host.size();
        r_copy(sh_n, &nn, 4, H2D, stream);
        Step * keep = cur;
        go("k_gather_rows", k_gather_rows, dim3((unsigned) ((added + 3) / 4)), dim3(128), 0, (const uint8_t *) m.head.data, (int64_t) m.head.nb1,
           (const int32_t *) sh_ids, first, added, sh_head);
        cur = keep;
        // (no sync: the next guess's graph follows on the stream, and both copies' sources are pageable host memory, which
        //  the runtime has copied out by the time cudaMemcpyAsync returns; a sync here made every guess that added a
        //  conversation token wait for the card, and launch its graph only after)
#if !defined(TLM_HOST_EMU)
        if (cudaGetLastError() != cudaSuccess) { err = "the draft vocabulary's update failed"; return 1; }
#endif
        return 0;
    }
    void short_stats(long & in, long & same, long & out) const override { in = st_in; same = st_same; out = st_out; }
#if !defined(TLM_HOST_EMU)
    cudaGraphExec_t mgraphs[WMAX + 1] = {};
#endif
    int mtp_step(int n, int pos0, const float * e, const float * h_in, float * h_out, int32_t * tok, float * prob, float * lg) override {
        if (family || !m.mtp.on) { err = "no MTP block in this engine"; return 1; }
        if (n == 0) return mtp_flush();                     // (the caller's MTP graph is about to read the cache)
        if (!h_out && !tok && !prob && !lg && !md_rules && mtp_fold && (m.mtp.embd.data || m.nc) && n <= WMAX && pos0 >= 0 && pos0 + n <= m.ctx) {
            if (mp_n && mtp_flush()) return 1;              // (only the cache's rows wanted: they wait for the next chain)
            h_cstep->n = n; h_cstep->pos0 = pos0; h_cstep->undo = 0; h_cstep->n_keep = n;
            for (int c = 0; c < WMAX; ++c) h_cstep->pos[c] = pos0 + c;
            fill_rope(*h_cstep, pos0);
            std::memcpy(hm_ce, e, (size_t) n * E * 4);
            std::memcpy(hm_ch, h_in, (size_t) n * mh() * E * 4);
            mp_n = n; mp_pos = pos0;
            return 0;
        }
        if (mp_n && mtp_flush()) return 1;
        if (n < 1 || n > WMAX || pos0 < 0 || pos0 + n > m.ctx) { err = "MTP window out of range"; return 1; }
        h_mstep->n = n; h_mstep->pos0 = pos0; h_mstep->undo = 0; h_mstep->n_keep = n;
        for (int c = 0; c < WMAX; ++c) h_mstep->pos[c] = pos0 + c;
        fill_rope(*h_mstep, pos0);
        std::memcpy(hm_e, e, (size_t) n * E * 4);
        std::memcpy(hm_h, h_in, (size_t) n * mh() * E * 4);
        const int W = n;
        bool rec = true;
        for (const GraphLine & g : glines) if (g.kind == "mtp" && g.width == W) rec = false;
#if defined(TLM_HOST_EMU)
        if (rec) begin_hash();
        const bool ok = record_mtp(W);
        if (rec) end_hash("mtp", W);
        if (!ok) return 1;
#else
        if (o.graphs) {
            if (!mgraphs[W]) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) { err = "graph capture failed to start"; return 1; }
                begin_hash();
                const bool ok = record_mtp(W);
                end_hash("mtp", W);
                if (cudaStreamEndCapture(stream, &g) != cudaSuccess || !ok) { if (g) cudaGraphDestroy(g); (void) cudaGetLastError(); if (err.empty()) err = "graph capture failed"; return 1; }
                if (cudaGraphInstantiateWithFlags(&mgraphs[W], g, 0) != cudaSuccess) { cudaGraphDestroy(g); (void) cudaGetLastError(); err = "graph instantiate failed"; return 1; }
                mem_note("a graph captured, tokens wide:", W);
                cudaGraphDestroy(g);
            }
            if (cudaGraphLaunch(mgraphs[W], stream) != cudaSuccess) { (void) cudaGetLastError(); err = "graph launch failed"; return 1; }
        } else {
            if (rec) begin_hash();
            const bool ok = record_mtp(W);
            if (rec) end_hash("mtp", W);
            if (!ok) return 1;
        }
#endif
        if (lg) copy(hm_logit, m_logits + (size_t) (n - 1) * vstride, (size_t) m.n_vocab * 4, D2H);
        if (md_rules) {                                     // (mtp_dist) select and finish on the block's row; the row's list back
            if (!smp_job(hc_in->job, m_logits + (size_t) (n - 1) * vstride, 1, *md_rules, kSmpPick, c_in, hc_in)) { err = "these settings can't be sampled on the card"; return 1; }
            copy(c_in, hc_in, offsetof(CheckIn, q), H2D);
            const SmpJob * dj = &c_in->job;
#if defined(TLM_HOST_EMU)
            smp_rows_emu(*dj);
#else
            go("k_smp_select", k_smp_select_at, dim3((unsigned) hc_in->job.n_chunks), dim3(kSmpThreads), 0, dj);
            go("k_smp_finish", k_smp_finish_at, dim3(1), dim3(kSmpThreads), 0, dj);
            if (!err.empty()) return 1;
#endif
            copy(hc_row, hc_in->job.row, sizeof(SmpRow), D2H);
        }
        std::string e2;
        if (!sync_step(e2)) { err = e2; return 1; }
        if (h_out) std::memcpy(h_out, hm_hout, (size_t) n * mh() * E * 4);
        if (tok) std::memcpy(tok, hm_pick, 4);
        if (prob) std::memcpy(prob, hm_pick + 1, 4);
        if (lg) std::memcpy(lg, hm_logit, (size_t) m.n_vocab * 4);
        return 0;
    }

    const CheckRules * md_rules = nullptr;                  // (mtp_dist, for the mtp_step it runs)
    SmpRow * hc_row = nullptr;
    int mtp_dist(int pos0, const float * e, const float * h_in, float * h_out, const CheckRules & r, DraftList & dist) override {
        CheckRules q = r;
        q.ratio = false; q.q = nullptr;
        // (a list drawn from on the host: no generator is read here. The sampler's own list is oldest first and reads its
        //  last repeat_last_n; ours is newest first: cut to those, then the order doesn't matter)
        const size_t cap = (size_t) std::max(0, q.repeat_last_n);
        if (q.recent.size() > cap) q.recent.resize(cap);
        std::mt19937 none;
        if (!q.rng) q.rng = &none;
        if (const char * why = check_refuse(q)) { err = std::string("the draft's distribution on the card: ") + why; return 1; }
        md_rules = &q;
        const int rc = mtp_step(1, pos0, e, h_in, h_out, nullptr, nullptr, nullptr);
        md_rules = nullptr;
        if (rc) return rc;
        dist.resize((size_t) hc_row->n);
        for (int i = 0; i < hc_row->n; ++i) dist[(size_t) i] = {hc_row->id[i], hc_row->p[i]};
        return 0;
    }

    // ---- the DFlash drafter (Model::dfl): the context update and the guess, as dflash_ctx_nodes / dflash_block_nodes
    // and DflashSelector::walk do them; one graph a width of context rows folded in (0..16), one for updates alone ----
#if !defined(TLM_HOST_EMU)
    cudaGraphExec_t dgraphs[2][WMAX + 1] = {}, dcgraphs[2][WMAX + 1] = {};   // [pend_dev]
    cudaGraphExec_t dagraphs[WMAX + 1] = {};                                  // dfl_take_taps' updates
    cudaGraphExec_t dpgraphs[3][WMAX + 1] = {};                               // (TIERLM_Q4X_DFL_PROF=3's parts)
#endif
    bool have_line(const char * kind, int w) const { for (const GraphLine & g : glines) if (g.kind == kind && g.width == w) return true; return false; }
    // TIERLM_Q4X_DFL_PROF=1: each guess timed in parts (GPU events; the emulator: the host clock), graphs off for
    // the guess while timing; every 64 guesses a line: taps in (copy, 8-bit), context update (fc, keys and values of
    // the rows a check kept), forward (the block through the layers), selector (head, top candidates, projection,
    // walk), copy to host; and the whole call's wall time. Off: nothing recorded, the guess's graph as before.
    // TIERLM_Q4X_DFL_PROF=2: the guess as it runs (its graph), timed whole: GPU ms between events around it, and the call's
    // wall ms (mode 1 runs without graphs, so on Windows each of its ~85 launches adds the driver's launch time to the parts)
    // TIERLM_Q4X_DFL_PROF=3: the guess as three captured graphs (context rows, forward, selector) with GPU events between:
    // each part's time without mode 1's launch gaps (a graph launch between parts adds a few microseconds)
    const int dprof_mode = [] { const char * e = std::getenv("TIERLM_Q4X_DFL_PROF"); return e && e[0] >= '1' && e[0] <= '3' ? e[0] - '0' : 0; }();
    const bool dprof = dprof_mode == 1;
    double dprof_whole = 0;
    bool dprof_live = false;
    double dprof_ms[6] = {}, dprof_wall = 0;
    long dprof_n = 0, dprof_rows = 0;
#if defined(TLM_HOST_EMU)
    std::chrono::steady_clock::time_point dprof_t[6];
    void dprof_mark(int i) { if (dprof_live) dprof_t[i] = std::chrono::steady_clock::now(); }
#else
    cudaEvent_t dprof_ev[6] = {};
    void dprof_mark(int i) {
        if (!dprof_live) return;
        if (!dprof_ev[i] && cudaEventCreate(&dprof_ev[i]) != cudaSuccess) { (void) cudaGetLastError(); dprof_ev[i] = nullptr; return; }
        cudaEventRecord(dprof_ev[i], stream);
    }
#endif
    // TIERLM_Q4X_GAPS=1: every 64 checks, how long the card worked on guesses and checks and how long it had neither (events around the
    // graphs, none inside, so they run as without it)
    const bool gaps_on = std::getenv("TIERLM_Q4X_GAPS") && std::getenv("TIERLM_Q4X_GAPS")[0] == '1';
#if defined(TLM_HOST_EMU)
    long gap_ahead = 0;
    void gap_mark(int) {}
    void gap_host(int) {}
    void gap_take(int) {}
#else
    cudaEvent_t gap_ev[2][4] = {};                         // [this round, the last][guess starts, ends, check starts, ends]
    int gap_r = 0, gap_w = 0; bool gap_g = false, gap_last = false;
    double gap_ms[4] = {}; long gap_n = 0;                  // last check -> guess, guess, guess -> check, check
    // the host's side of the same round: when it began the guess's launch, had it launched, had its results, entered check(), began the
    // check's launch, had it launched, had its results
    double gap_h[7] = {}, gap_hs[7] = {}, gap_h_last = 0; long gap_ahead = 0;
    void gap_host(int i) { if (gaps_on) gap_h[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void gap_mark(int i) {
        if (!gaps_on) return;
        cudaEvent_t & e = gap_ev[gap_r][i];
        if (!e && cudaEventCreate(&e) != cudaSuccess) { (void) cudaGetLastError(); e = nullptr; return; }
        cudaEventRecord(e, stream);
        if (i == 1) gap_g = true;
    }
    void gap_take(int W) {                                  // (after a check's wait)
        if (!gaps_on) return;
        auto d = [&](cudaEvent_t a, cudaEvent_t b) { float f = 0; if (!a || !b || cudaEventElapsedTime(&f, a, b) != cudaSuccess) { (void) cudaGetLastError(); return 0.0; } return (double) f; };
        if (gap_g && gap_last) {
            if (gap_n > 0) {
                const double f[7] = {gap_h[0] - gap_h_last, gap_h[1] - gap_h[0], gap_h[2] - gap_h[1], gap_h[3] - gap_h[2], gap_h[4] - gap_h[3], gap_h[5] - gap_h[4], gap_h[6] - gap_h[5]};
                for (int i = 0; i < 7; ++i) gap_hs[i] += f[i];
                gap_ms[0] += d(gap_ev[1 - gap_r][3], gap_ev[gap_r][0]); gap_ms[1] += d(gap_ev[gap_r][0], gap_ev[gap_r][1]);
                gap_ms[2] += d(gap_ev[gap_r][1], gap_ev[gap_r][2]); gap_ms[3] += d(gap_ev[gap_r][2], gap_ev[gap_r][3]); gap_w += W;
            }
            if (++gap_n == 65) {
                std::fprintf(stderr, "[q4x gaps] 64 checks, %.1f tokens wide: check to guess %.3f ms, guess %.3f, guess to check %.3f, check %.3f; together %.3f\n", gap_w / 64.0,
                             gap_ms[0] / 64, gap_ms[1] / 64, gap_ms[2] / 64, gap_ms[3] / 64, (gap_ms[0] + gap_ms[1] + gap_ms[2] + gap_ms[3]) / 64);
                std::fprintf(stderr, "[q4x gaps]   host: check done to guess launch %.3f, launching %.3f, waiting %.3f, to check() %.3f, inside it to its launch %.3f, launching %.3f, waiting %.3f; %ld guesses found made\n",
                             gap_hs[0] / 64, gap_hs[1] / 64, gap_hs[2] / 64, gap_hs[3] / 64, gap_hs[4] / 64, gap_hs[5] / 64, gap_hs[6] / 64, gap_ahead);
                for (double & x : gap_ms) x = 0;
                for (double & x : gap_hs) x = 0;
                gap_ahead = 0;
                gap_n = 0; gap_w = 0;
            }
        }
        gap_last = true; gap_g = false; gap_r = 1 - gap_r; gap_h_last = gap_h[6];
    }
#endif
    void dprof_add(int rows, double wall) {
        for (int i = 1; i < 6 && (dprof_mode == 1 || dprof_mode == 3); ++i) {
#if defined(TLM_HOST_EMU)
            dprof_ms[i] += std::chrono::duration<double, std::milli>(dprof_t[i] - dprof_t[i - 1]).count();
#else
            float ms = 0.0f;
            if (dprof_ev[i - 1] && dprof_ev[i] && cudaEventElapsedTime(&ms, dprof_ev[i - 1], dprof_ev[i]) == cudaSuccess) dprof_ms[i] += ms;
            else (void) cudaGetLastError();
#endif
        }
        dprof_wall += wall; dprof_rows += rows;
        if (++dprof_n == 64 && dprof_mode == 2) {
            std::fprintf(stderr, "DFlash drafter on the engine, 64 guesses (graphs): %.3f ms on the GPU (%.1f context rows); the whole call %.3f ms\n",
                         dprof_whole / dprof_n, (double) dprof_rows / dprof_n, dprof_wall / dprof_n);
            dprof_whole = dprof_wall = 0; dprof_n = dprof_rows = 0;
        } else if (dprof_n == 64) {
            const double n = (double) dprof_n, gpu = (dprof_ms[1] + dprof_ms[2] + dprof_ms[3] + dprof_ms[4] + dprof_ms[5]) / n;
            std::fprintf(stderr, "DFlash drafter on the engine, 64 guesses: taps in %.3f ms + context update %.3f (%.1f rows) + forward %.3f + "
                         "selector %.3f + copy to host %.3f = %.3f ms on the GPU; the whole call %.3f ms\n", dprof_ms[1] / n, dprof_ms[2] / n,
                         dprof_rows / n, dprof_ms[3] / n, dprof_ms[4] / n, dprof_ms[5] / n, gpu, dprof_wall / n);
            for (double & x : dprof_ms) x = 0;
            dprof_wall = 0; dprof_n = dprof_rows = 0;
        }
    }
    // rec() enqueued as the captured graph *gx (made on first use), or straight on the stream; hashed the first time
    bool run_rec(void * gslot, const char * kind, int width, const std::function<bool()> & rec) {
        const bool first = !have_line(kind, width);
#if !defined(TLM_HOST_EMU)
        cudaGraphExec_t * gx = (cudaGraphExec_t *) gslot;
        if (o.graphs && gx) {
            if (!*gx) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) return fail("graph capture failed to start");
                begin_hash();
                const bool ok = rec();
                end_hash(kind, width);
                if (cudaStreamEndCapture(stream, &g) != cudaSuccess || !ok) { if (g) cudaGraphDestroy(g); (void) cudaGetLastError(); return fail("graph capture failed"); }
                if (cudaGraphInstantiateWithFlags(gx, g, 0) != cudaSuccess) { cudaGraphDestroy(g); (void) cudaGetLastError(); return fail("graph instantiate failed"); }
                mem_note("a graph captured, tokens wide:", width);
                cudaGraphDestroy(g);
            }
            if (cudaGraphLaunch(*gx, stream) != cudaSuccess) { (void) cudaGetLastError(); return fail("graph launch failed"); }
            return true;
        }
#else
        (void) gslot;
#endif
        if (first) begin_hash();
        const bool ok = rec();
        if (first) end_hash(kind, width);
        return ok;
    }
    void dfl_norm_go(const float * a, float * res, const float * w, float * xo, A8g * xq, int W, const Step * st) {
        DflNormP np{a, res, w, xo, xq, E, m.dfl.eps, st};
        go("k_dfl_norm", k_dfl_norm, dim3(W), dim3(256), 0, np);
    }
    // the convolution's side 1 into out, then the norm adding it into res (xo, xq out), in one launch (k_dfl_conv_norm);
    // TIERLM_Q4X_DFL_FUSE=0: the two kernels, as before
    const bool dfl_fuse = !(std::getenv("TIERLM_Q4X_DFL_FUSE") && std::getenv("TIERLM_Q4X_DFL_FUSE")[0] == '0');
    void dfl_conv_norm_go(const float * x, const float * coef, const float * base, float * out, float * res, const float * w, float * xo, A8g * xq) {
        const Drafter & d = m.dfl;
        if (!dfl_fuse) { dfl_conv_go(x, coef, base, 1, out, nullptr); dfl_norm_go(out, res, w, xo, xq, d.block, &d_din->sb); return; }
        const int G = E / d.conv_group;
        DflConvNormP cn{DflConvP{x, coef, 2 * d.conv_taps * G, base, 1, d.conv_taps, d.conv_group, G, E, out, nullptr, (const Step *) &d_din->sb},
                        DflNormP{nullptr, res, w, xo, xq, E, d.eps, (const Step *) &d_din->sb}};
        go("k_dfl_conv_norm", k_dfl_conv_norm, dim3(d.block), dim3(256), 0, cn);
    }
    void dfl_conv_go(const float * x, const float * coef, const float * base, int side, float * out, A8g * outq) {
        const Drafter & d = m.dfl;
        const int G = E / d.conv_group;
        DflConvP cp{x, coef, 2 * d.conv_taps * G, base, side, d.conv_taps, d.conv_group, G, E, out, outq, (const Step *) &d_din->sb};
        go("k_dfl_conv", k_dfl_conv, dim3((E / 32 + 3) / 4, d.block), dim3(128), 0, cp);
    }
    unsigned qblocks(int n, int k) const { const int w = n * (k / 32); int b = (w + 3) / 4; return (unsigned) (b < 1 ? 1 : b > 4 * sms ? 4 * sms : b); }
    // W context rows (h_dtaps, positions in DflIn::sc) -> fc, hidden norm -> each layer's keys (normed, rotated) and
    // values, f16 into the ring rows pos % window
    struct ProdT { bool & f; bool was; ProdT(bool & x, bool on) : f(x), was(x) { f = on; } ~ProdT() { f = was; } };
    bool dfl_ctx_part(int W, bool there = false, const float * from = nullptr) {   // (there: the rows are in dtap already, as with pend_dev; from: they are there)
        const ProdT pt(prod_t, dfl_tier_t && tiles_ok), ptc(prod_tc, dfl_tc()), pdf(prod_dfl, true);
        const Drafter & d = m.dfl;
        const int KD = d.n_kv * d.head_dim;
        const Step * st = &d_din->sc;
        cur = &d_din->sc;
        if (!pend_dev && !there && !from) copy(dtap, h_dtaps, (size_t) W * TW * 4, H2D);   // (pend_dev: the rows are in dtap already)
        go("k_quant", k_quant, dim3(qblocks(W, TW)), dim3(128), 0, from ? from : (const float *) dtap, TW, TW, dtapq, TW / 32, st);
        dprof_mark(1);
        if (!products({{d.fc, wseg(d.fc, WE_STORE, dx, E)}}, dtapq, TW / 32, TW, W, "drafter fc")) return false;
        dfl_norm_go(nullptr, dx, dfl_hnorm, nullptr, dxq, W, st);
        for (size_t l = 0; l < d.layers.size(); ++l) {
            const DflLayer & L = d.layers[l];
            if (!products({{L.wk, wseg(L.wk, WE_STORE, dk, KD)}, {L.wv, wseg(L.wv, WE_STORE, dv, KD)}}, dxq, E / 32, E, W, "drafter context")) return false;
            DflRopeP rp{nullptr, 0, dk, d.n_kv, nullptr, dflf[l].k_norm, d.head_dim, d.eps, d.rope_theta, st, rk[l], rv[l], dv, ring_pos, d.window};
            go("k_dfl_rope", k_dfl_rope, dim3(d.n_kv, W), dim3(32), 0, rp);
        }
        dprof_mark(2);
        return err.empty();
    }
    // The block (DflIn::ids at DflIn::sb's positions; dfl_emb_rows: bemb's rows) through the layers; then the head over
    // the mask places, their top candidates, the selector's projection and walk, and the results to h_dout
    bool dfl_block_part() {
        if (!dfl_forward_part()) return false;
        if (dfl_emb_rows) return err.empty();
        return dfl_select_part();
    }
    // the block through the layers to the final norm (bx, bxq)
    bool dfl_forward_part() {
        const ProdT pt(prod_t, dfl_tier_t && tiles_ok), ptc(prod_tc, dfl_tc()), pdf(prod_dfl, true);
        const Drafter & d = m.dfl;
        const int B = d.block, S1 = B - 1, K = d.sel_k, KD = d.n_kv * d.head_dim, QD = d.n_head * d.head_dim;
        const int CR = 2 * d.conv_taps * (E / d.conv_group);
        const Step * sb = &d_din->sb;
        cur = &d_din->sb;
        {
            EmbedP ep;
            std::memset(&ep, 0, sizeof ep);
            ep.X = bres; ep.E = E; ep.HC = 1; ep.st = sb; ep.scale = 1.0f;
            if (dfl_emb_rows || (!d.embd.data && !bs_rec)) {
                if (!dfl_emb_rows) copy(bemb, h_demb, (size_t) E * 4, H2D);
                ep.rows = bemb;
            }
            else {
                const Mat & te = d.embd.data ? d.embd : d.embd_ram;
                ep.tok = d_din->ids; ep.table = (const uint8_t *) te.data; ep.type = te.type; ep.row_bytes = (int64_t) te.nb1;
                ep.blk = qtype_info(te.type).blk; ep.bbytes = qtype_info(te.type).bytes;
            }
            go("k_embed", k_embed, dim3((E + 255) / 256, B), dim3(256), 0, ep);
        }
        for (size_t l = 0; l < d.layers.size(); ++l) {
            const DflLayer & L = d.layers[l];
            const DflF & F = dflf[l];
            if (l == 0 || !dfl_fuse) dfl_norm_go(l == 0 ? nullptr : bhid, bres, F.in_norm, bx, bxq, B, sb);   // (else fused below)
            if (!products({{L.aconv_proj, wseg(L.aconv_proj, WE_STORE, bca, CR)}}, bxq, E / 32, E, B, "drafter attention convolution")) return false;
            dfl_conv_go(bx, bca, F.abase, 0, bx2, bx2q);
            if (!products({{L.wq, wseg(L.wq, WE_STORE, bq, QD)}, {L.wk, wseg(L.wk, WE_STORE, bk, KD)}, {L.wv, wseg(L.wv, WE_STORE, bv, KD)}},
                          bx2q, E / 32, E, B, "drafter qkv")) return false;
            // (the split attention rotates q and the block's k itself: one launch fewer a layer; TIERLM_Q4X_DFL_FUSE=0: apart)
            const bool rope_in = dfl_attn_split && dfl_fuse && d.head_dim * B * 4 <= DFL_AP_HALVES * 2;
            DflRopeP rp{bq, d.n_head, bk, d.n_kv, F.q_norm, F.k_norm, d.head_dim, d.eps, d.rope_theta, sb, nullptr, nullptr, nullptr, nullptr, d.window};
            if (!rope_in) go("k_dfl_rope", k_dfl_rope, dim3(d.n_head + d.n_kv, B), dim3(32), 0, rp);
            const bool oq = dfl_fuse && d.head_dim % 32 == 0;    // (the attention's output in 8 bits from the attention itself)
            if (dfl_attn_split) {
                DflAttnPart ap{bq, bk, bv, rk[l], rv[l], ring_pos, d.window, d.window, d.n_head, d.n_kv, d.head_dim, datt_gb, datt_rows, datt_npc,
                               1.0f / std::sqrt((float) d.head_dim), datt_m, datt_l, datt_acc, sb,
                               rope_in ? F.q_norm : nullptr, rope_in ? F.k_norm : nullptr, d.eps, d.rope_theta};
                go("k_dfl_attn_part", k_dfl_attn_part, dim3(d.n_kv, datt_npc, d.n_head / d.n_kv / datt_gb), dim3(256), 0, ap);
                DflAttnMerge mp{datt_m, datt_l, datt_acc, d.n_head, d.head_dim, datt_npc, bo, oq ? boq : nullptr, sb};
                go("k_dfl_attn_merge", k_dfl_attn_merge, dim3(d.n_head, B), dim3(128), 0, mp);
            } else {
            DflAttnP ap{bq, bk, bv, rk[l], rv[l], ring_pos, d.window, d.window, d.n_head, d.n_kv, d.head_dim, 1.0f / std::sqrt((float) d.head_dim), bo, sb,
                        oq ? boq : nullptr};
            go("k_dfl_attn", k_dfl_attn, dim3(d.n_head, B), dim3(128), (size_t) (d.window + WMAX) * 4, ap);
            }
            if (!oq) go("k_quant", k_quant, dim3(qblocks(B, QD)), dim3(128), 0, (const float *) bo, QD, QD, boq, QD / 32, sb);
            if (!products({{L.wo, wseg(L.wo, WE_STORE, btmp, E)}}, boq, QD / 32, QD, B, "drafter o")) return false;
            dfl_conv_norm_go(btmp, bca, F.abase, bx2, bres, F.post_norm, bx, bxq);
            if (!products({{L.mconv_proj, wseg(L.mconv_proj, WE_STORE, bcm, CR)}}, bxq, E / 32, E, B, "drafter MLP convolution")) return false;
            dfl_conv_go(bx, bcm, F.mbase, 0, bx2, bx2q);
            if (!products({{L.gate, wseg(L.gate, WE_STORE, bg, d.ffn)}, {L.up, wseg(L.up, WE_STORE, bu, d.ffn)}}, bx2q, E / 32, E, B, "drafter MLP")) return false;
            go("k_swiglu_quant", k_swiglu_quant, dim3(qblocks(B, d.ffn)), dim3(128), 0, (const float *) bg, (const float *) bu, d.ffn, (const float *) nullptr, bmq, 0.0f, sb);
            if (!products({{L.down, wseg(L.down, WE_STORE, btmp, E)}}, bmq, d.ffn / 32, d.ffn, B, "drafter down")) return false;
            if (dfl_fuse) dfl_conv_norm_go(btmp, bcm, F.mbase, bhid, bres, l + 1 < d.layers.size() ? dflf[l + 1].in_norm : dfl_norm, bx, bxq);
            else dfl_conv_go(btmp, bcm, F.mbase, 1, bhid, nullptr);
        }
        if (!dfl_fuse) dfl_norm_go(bhid, bres, dfl_norm, bx, bxq, B, sb);
        dprof_mark(3);
        return err.empty();
    }
    // the mask places (columns 1..): the target's head (or its shortlist rows), the best K each; the selector's
    // projection and walk; the results to h_dout
    bool dfl_select_part() {
        const ProdT pt(prod_t, dfl_tier_t && tiles_ok), ptc(prod_tc, dfl_tc()), pdf(prod_dfl, true);
        const Drafter & d = m.dfl;
        const int S1 = d.block - 1, K = d.sel_k;
        cur = &d_din->ss;
        const A8g * hx = bxq + E / 32;
        DflTopP tp;
        std::memset(&tp, 0, sizeof tp);
        tp.l = dlog; tp.K = K; tp.ids = dids; tp.val = dval;
        if (d.draft_vocab > 0) {
            Mat sh = m.head;
            sh.data = sh_head; sh.ne1 = sh_cap;
            if (!products({{sh, wseg(sh, WE_STORE, dlog, sh_cap)}}, hx, E / 32, E, S1, "drafter draft head")) return false;
            tp.ls = sh_cap; tp.n_dev = sh_n; tp.map = sh_ids;
        } else {
            if (!products({{m.head, wseg(m.head, WE_STORE, dlog, vstride, 1.0f, 0, m.n_vocab)}}, hx, E / 32, E, S1, "drafter head")) return false;
            tp.ls = vstride; tp.n_fix = m.n_vocab;
        }
        tp.pv = dtpv; tp.pi = dtpi; tp.pieces = dtop_pieces;
        go("k_dfl_top_part", k_dfl_top_part, dim3(S1, dtop_pieces), dim3(256), 0, tp);
        go("k_dfl_top_merge", k_dfl_top_merge, dim3(S1), dim3(256), 0, tp);
        if (!products({{d.sel_proj, wseg(d.sel_proj, WE_STORE, dproj, d.sel_rank)}}, hx, E / 32, E, S1, "drafter selector")) return false;
        DflWalkP wp{d_pred, d_succ, dproj, d.sel_rank, dids, dval, K, S1, d_din, dtoks, dsure, dqp};
        go("k_dfl_walk", k_dfl_walk, dim3(1), dim3(256), dfl_walk_smem(d.sel_rank, K), wp);
        dprof_mark(4);
        copy(h_dout, dout, ((size_t) 2 * WMAX + WMAX * DFL_KMAX + (size_t) S1 * K) * 4, D2H);   // (one copy: dout is h_dout's layout)
        dprof_mark(5);
        return err.empty();
    }
    // the first k pending rows as DflIn::sc and h_dtaps
    void dfl_stage(int k) {
        Step & sc = h_din->sc;
        sc.n = k < 1 ? 1 : k; sc.pos0 = pend_pos; sc.undo = 0; sc.n_keep = k;
        for (int c = 0; c < WMAX; ++c) sc.pos[c] = pend_pos + (c < k ? c : (k > 0 ? k - 1 : 0));
        if (k > 0 && !pend_dev) std::memcpy(h_dtaps, pend.data(), (size_t) k * TW * 4);
    }
    void dfl_pop(int k) {                    // (rows on the card go all at once: dfl_take_taps flushes before they'd overflow)
        if (!pend_dev) pend.erase(pend.begin(), pend.begin() + (ptrdiff_t) k * TW);
        pend_pos += k; pend_n -= k;
        if (pend_n == 0) pend_dev = false;
    }
    int dfl_flush(int k) {
        dfl_stage(k);
#if !defined(TLM_HOST_EMU)
        void * slot = &dcgraphs[pend_dev ? 1 : 0][k];
#else
        void * slot = nullptr;
#endif
        if (!run_rec(slot, pend_dev ? "dflash-context-dev" : "dflash-context", k, [&] { cur = &d_din->sc; copy(d_din, h_din, sizeof(DflIn), H2D); return dfl_ctx_part(k); })) return 1;
        std::string e2;
        if (!r_sync(stream, e2)) { err = e2; return 1; }
        dfl_pop(k);
        return 0;
    }
    // The rows kept (pend, on the host) and n more right after them, many rounds of dfl_cap: the same rounds dfl_flush would make, the same
    // kernels on the same rows in the same order, but queued one behind the other and waited for once, at the end. The last 1 to
    // dfl_cap rows stay in pend, as there. A round's rows and Step are copied from pinned memory of its own, written again only once
    // the card has taken them (its event); on the card every round uses dtap and d_din->sc in turn (one stream: in order).
    int dfl_context_many(const float * taps, int n) {
        const int have = pend_n, total = have + n, cap = dfl_cap;
        int at = total > m.dfl.window ? total - m.dfl.window : 0;      // (rows a later one of the same ring row replaces: left out)
        bool ok = true;
        for (int b = 0; ok && total - at > cap; at += cap, ++b) {
            const int j = b % kDflRounds;
#if !defined(TLM_HOST_EMU)
            if (b >= kDflRounds && cudaEventSynchronize(dfl_ev[j]) != cudaSuccess) { ok = fail("the drafter's rows failed on the card"); break; }
#endif
            float * rows = h_drows + (size_t) j * cap * TW;
            const int old = at < have ? std::min(cap, have - at) : 0;  // (rows of this round still in pend)
            if (old > 0) std::memcpy(rows, pend.data() + (size_t) at * TW, (size_t) old * TW * 4);
            std::memcpy(rows + (size_t) old * TW, taps + (size_t) (at + old - have) * TW, (size_t) (cap - old) * TW * 4);
            Step & sc = h_dsc[j];
            sc.n = cap; sc.pos0 = pend_pos + at; sc.undo = 0; sc.n_keep = cap;
            for (int c = 0; c < WMAX; ++c) sc.pos[c] = sc.pos0 + (c < cap ? c : cap - 1);
            r_copy(dtap, rows, (size_t) cap * TW * 4, H2D, stream);
            r_copy(&d_din->sc, &sc, sizeof(Step), H2D, stream);
#if !defined(TLM_HOST_EMU)
            if (cudaEventRecord(dfl_ev[j], stream) != cudaSuccess) { ok = fail("the drafter's rows failed on the card"); break; }
            void * slot = &dmgraph;
#else
            void * slot = nullptr;
#endif
            ok = run_rec(slot, "dflash-context-rows", cap, [&] { return dfl_ctx_part(cap, true); });
            if (b % 4 == 3) r_kick(stream);
        }
        std::string e2;
        if (!r_sync(stream, e2) && ok) ok = fail(e2);                  // (after an error too: nothing may still read the pinned memory)
        if (!ok) return 1;
        pend.assign(taps + (size_t) (at - have) * TW, taps + (size_t) n * TW);   // (at > have here: dfl_context sends more than 2 dfl_cap rows)
        pend_pos += at; pend_n = total - at;
        return 0;
    }
    int dfl_context(const float * taps, int n, int pos0) override {
        if (!m.dfl.on || family) { err = "no DFlash drafter in this engine"; return 1; }
        if (n <= 0) return 0;
        if (dfl_drop_ahead()) return 1;
        if (pend_dev && pend_n > 0 && dfl_flush(pend_n)) return 1;     // (rows from the card first: they come before these)
        const int skip = n > m.dfl.window ? n - m.dfl.window : 0;      // (only the last window rows can be seen)
        taps += (size_t) skip * TW; pos0 += skip; n -= skip;
        if (pend_n > 0 && pos0 != pend_pos + pend_n && dfl_flush(pend_n)) return 1;   // (not the next rows: what's kept first)
        while (pend_n > dfl_cap) if (dfl_flush(dfl_cap)) return 1;
        if (pend_n == 0) pend_pos = pos0;
        if (h_drows && pend_n + n > 2 * dfl_cap) return dfl_context_many(taps, n);
        pend.insert(pend.end(), taps, taps + (size_t) n * TW);
        pend_n += n;
        if (pend_n > m.dfl.window) dfl_pop(pend_n - m.dfl.window);     // (rows a later one of the same ring row replaces)
        while (pend_n > dfl_cap) if (dfl_flush(dfl_cap)) return 1;
        return 0;
    }
    int dfl_take_taps(int n, int pos0) override {
        if (!m.dfl.on || family) { err = "no DFlash drafter in this engine"; return 1; }
        if (o.tap_layers.empty() || !taps) { err = "this engine keeps no taps"; return 1; }
        if (n <= 0) return 0;
        if (bs.on && !bs.took && bs.pos0 == pos0 && bs.keep == n && pend_n == 0) { bs.took = true; return 0; }   // (written behind the check already: bs_launch)
        if (dfl_drop_ahead()) return 1;
        if (n > WMAX) { err = "more taps than a step has"; return 1; }
        int off = 0;
        if (n > dfl_cap) { off = n - dfl_cap; n = dfl_cap; pos0 += off; }   // (window < 16: earlier rows' ring rows are rewritten by later ones)
        if (pend_n > 0 && (!pend_dev || pos0 != pend_pos + pend_n || pend_n + n > dfl_cap))
            while (pend_n > 0) if (dfl_flush(pend_n < dfl_cap ? pend_n : dfl_cap)) return 1;
        if (pend_n == 0) { pend_pos = pos0; pend_dev = true; }
        r_copy(dtap + (size_t) pend_n * TW, taps + (size_t) off * TW, (size_t) n * TW * 4, D2D, stream);
        pend_n += n;
        if (dfl_ctx_now) {
            // written now, without a sync: the card does it while the host finishes this check and prepares the next
            // guess (which then has no rows to fold in). Its inputs from h_dinc: the guess rewrites h_din before this
            // update's copy of them may have run. The same kernels on the same rows as the guess's fold: the same ring.
            const int k = pend_n;
            Step & sc = h_dinc->sc;
            sc.n = k; sc.pos0 = pend_pos; sc.undo = 0; sc.n_keep = k;
            for (int c = 0; c < WMAX; ++c) sc.pos[c] = pend_pos + (c < k ? c : k - 1);
#if !defined(TLM_HOST_EMU)
            void * slot = &dagraphs[k];
#else
            void * slot = nullptr;
#endif
            if (!run_rec(slot, "dflash-context-now", k, [&] { cur = &d_din->sc; copy(d_din, h_dinc, sizeof(DflIn), H2D); return dfl_ctx_part(k); })) return 1;
            dfl_pop(k);
            r_kick(stream);
        }
        return 0;
    }
    // a guess started ahead: what it was made for; its results are good until the next guess or change of the context
    struct Ahead { bool on = false; int32_t anchor = -1; int pos = -1; bool sample = false; float u[WMAX] = {}; } ahead;
    int dfl_drop_ahead() {                                  // (its inputs and results are about to be written again: it ends first)
        bs.on = false;                                      // (one queued behind a check has inputs of its own, and what follows it on the stream comes after it)
        if (!ahead.on) return 0;
        ahead.on = false;
        std::string e2;
        if (!r_sync(stream, e2)) { err = e2; return 1; }
        bs_fly = false;
        return 0;
    }
    // may this check have the context update and the next guess queued behind it?
    bool bs_ready(int n, const CheckRules & r, bool stay) {
        if (!dfl_beside || !stay || !m.dfl.on) return false;
        const char * why = !h_bin ? "no memory for it" : !m.dfl.embd.data && !m.dfl.embd_ram.data ? "the word table isn't where the card can read it" : !o.graphs || prof_uncaptured() ? "no captured graphs here" :
                           dprof_mode ? "the drafter is being timed in parts" : nullptr;
#if defined(TLM_HOST_EMU)
        why = "not in the emulator";
#endif
        if (why) { if (!bs_no) { bs_no = true; std::fprintf(stderr, "engine: TIERLM_Q4X_DFL_BESIDE asked for, not used: %s\n", why); } return false; }
        if (pend_n > 0 || n > dfl_cap) return false;
        // the uniforms the host will draw for that guess: the generator's outputs right after those the accept step uses, however many those are
        h_bin_fill = r.temperature > 0.0f;
        if (h_bin_fill) {
            struct Given { typedef std::mt19937::result_type result_type; const result_type * v; static constexpr result_type (min)() { return (std::mt19937::min)(); }
                           static constexpr result_type (max)() { return (std::mt19937::max)(); } result_type operator()() { return *v++; } };
            std::mt19937 g = *r.rng;
            std::mt19937::result_type raw[DFL_NEXT_U + 4];
            for (auto & x : raw) x = g();
            std::uniform_real_distribution<float> ud(0.0f, 1.0f);
            for (int j = 0; j < DFL_NEXT_U; ++j) {
                Given q{raw + j};
                bs_u[j] = ud(q);
                if (q.v != raw + j + 1) { if (!bs_no) { bs_no = true; std::fprintf(stderr, "engine: TIERLM_Q4X_DFL_BESIDE asked for, not used: a uniform isn't one of the generator's numbers here\n"); } return false; }
            }
        }
        return true;
    }
    bool h_bin_fill = false; float bs_u[DFL_NEXT_U] = {};
#if !defined(TLM_HOST_EMU)
    // behind the check of W tokens at pos0 just launched
    bool bs_launch(int W, int pos0) {
        if (!ev_chk && cudaEventCreateWithFlags(&ev_chk, cudaEventDisableTiming) != cudaSuccess) { (void) cudaGetLastError(); ev_chk = nullptr; return fail("no event for the check's end"); }
        if (cudaEventRecord(ev_chk, stream) != cudaSuccess) return fail("the check's event failed");
        const Drafter & d = m.dfl;
        DflNextIn & in = *h_bin;
        in.pos0 = pos0; in.block = d.block; in.mask_id = d.mask_id; in.vocab = m.n_vocab; in.sample = h_bin_fill ? 1 : 0; in.sharp = dfl_sharp;
        std::memcpy(in.u, bs_u, sizeof in.u);
        if (gaps_on) gap_r = 1 - gap_r;                     // (the guess belongs to the next round: gap_take)
        gap_mark(0);
        const bool ok = run_rec(&bsgraphs[W], "dflash-behind", W, [&] {
            cur = &d_din->sb;
            if ((void *) d_bin != (void *) h_bin) copy(d_bin, h_bin, sizeof(DflNextIn), H2D);
            go("k_dfl_next", k_dfl_next, dim3(1), dim3(32), 0, d_din, (const DflNextIn *) d_bin, (const int32_t *) &c_out->rep.n_keep, (const int32_t *) &c_out->rep.n_out,
               (const int32_t *) c_out->rep.tokens, (const int32_t *) &c_out->drawn);
            bs_rec = true;                              // (the anchor's row from the word table, wherever it is)
            const bool done = dfl_ctx_part(W, false, taps) && dfl_block_part();
            bs_rec = false;
            return done;
        });
        gap_mark(1);
        if (gaps_on) { gap_r = 1 - gap_r; gap_g = gap_was; }
        if (!ok) return false;
        r_kick(stream);
        bs_fly = true; ++bs_n;
        if (!bs_told) { bs_told = true; std::fprintf(stderr, "engine: the drafter's context update and next guess run right behind each check, without the host between (TIERLM_Q4X_DFL_BESIDE=1)\n"); }
        if (bs_n == 64 || bs_n == 512 || bs_n % 4096 == 0)
            std::fprintf(stderr, "engine: guesses queued behind a check: %ld, used %ld (%ld of them made before the newest words joined the draft vocabulary), not used %ld (a reply's end, a rest of the drafter)\n",
                         bs_n, bs_used, bs_words, bs_n - 1 - bs_used);
        return true;
    }
#endif
    bool gap_was = false;
    // the guess queued behind the last check, if it is the one wanted now: then it is the guess started ahead
    bool bs_adopt(int32_t anchor, int pos, const float * uniforms) {
        const bool in = bs.on && bs.took;
        bs.on = false;
        if (!in || pend_n > 0) return false;
        bool same = bs.anchor == anchor && bs.pos == pos && bs.sample == (uniforms != nullptr);
        for (int c = 0; same && uniforms && c < m.dfl.block - 1; ++c) same = bs.u[c] == uniforms[c];
        if (!same) return false;
        ahead.on = true; ahead.anchor = anchor; ahead.pos = pos; ahead.sample = bs.sample;
        for (int c = 0; c < WMAX; ++c) ahead.u[c] = bs.u[c];
        ++bs_used; bs_words += bs.stale;                    // (made before the last words joined the draft vocabulary: its candidates and their chances are its own, so still a right guess)
#if !defined(TLM_HOST_EMU)
        gap_host(0); gap_host(1);
        if (gaps_on) gap_g = true;
#endif
        return true;
    }
    int dfl_guess_ahead(int32_t anchor, int pos, const float * uniforms, const float * rows) override {
        const Drafter & d = m.dfl;
        if (!d.on || family || dprof_mode || pend_n > 0 || (!d.embd.data && (!rows || !dfl_mask_rows)) || anchor < 0 || anchor >= m.n_vocab || pos < 0 || !o.graphs) return 1;
        if (bs.on && !ahead.on && bs_adopt(anchor, pos, uniforms)) return 0;
        if (dfl_drop_ahead()) return 1;
        if (!d.embd.data) std::memcpy(h_demb, rows, (size_t) E * 4);
        dfl_stage(0);
        dfl_fill(anchor, pos, uniforms);
        if (!dfl_launch(0)) return 1;
        r_kick(stream);
        ahead.on = true; ahead.anchor = anchor; ahead.pos = pos; ahead.sample = uniforms != nullptr;
        for (int c = 0; c < WMAX; ++c) ahead.u[c] = h_din->u[c];
        return 0;
    }
    // TIERLM_DFL_TEMP: sampled guesses are drawn at this temperature (src/dflash.h dflash_temp: the same rule, the same default; 1: as before Dec 28)
    const float dfl_sharp = [] { const char * e = std::getenv("TIERLM_DFL_TEMP"); const double t = e ? std::atof(e) : 0.4; return (float) (1.0 / (t >= 0.05 && t <= 1.0 ? t : 1.0)); }();
    void dfl_fill(int32_t anchor, int pos, const float * uniforms) {
        const Drafter & d = m.dfl;
        const int B = d.block, S1 = B - 1;
        Step & sb = h_din->sb;
        sb.n = B; sb.pos0 = pos; sb.undo = 0; sb.n_keep = B;
        for (int c = 0; c < WMAX; ++c) sb.pos[c] = pos + c;
        Step & ss = h_din->ss;
        ss = sb; ss.n = S1; ss.n_keep = S1;
        for (int c = 0; c < WMAX; ++c) h_din->ids[c] = c == 0 ? anchor : d.mask_id;
        h_din->sample = uniforms ? 1 : 0;
        h_din->sharp = dfl_sharp;
        for (int c = 0; c < WMAX; ++c) h_din->u[c] = uniforms && c < S1 ? uniforms[c] : 0.0f;
    }
    bool dfl_launch(int w) {                                // (w: context rows folded in first)
#if !defined(TLM_HOST_EMU)
        void * slot = dprof ? nullptr : &dgraphs[pend_dev ? 1 : 0][w];   // (timing the parts: straight on the stream, no graph)
#else
        void * slot = nullptr;
#endif
        gap_mark(0); gap_host(0);
        const bool ok = run_rec(slot, pend_dev && w > 0 ? "dflash-dev" : "dflash", w, [&] {
                cur = &d_din->sb;
                dprof_mark(0);
                copy(d_din, h_din, sizeof(DflIn), H2D);
                if (w > 0 && !dfl_ctx_part(w)) return false;
                if (w == 0) { dprof_mark(1); dprof_mark(2); }
                return dfl_block_part();
            });
        gap_host(1); gap_mark(1);
        return ok;
    }
    int dfl_forget(int from) override {
        if (!m.dfl.on || family) { err = "no DFlash drafter in this engine"; return 1; }
        if (dfl_drop_ahead()) return 1;
        if (pend_n > 0 && from < pend_pos + pend_n) {
            const int keep = from > pend_pos ? from - pend_pos : 0;
            if (!pend_dev) pend.resize((size_t) keep * TW);
            pend_n = keep;
            if (pend_n == 0) pend_dev = false;
        }
        go("k_dfl_forget", k_dfl_forget, dim3((unsigned) ((m.dfl.window + 255) / 256)), dim3(256), 0, ring_pos, m.dfl.window, from);
        std::string e2;
        if (!r_sync(stream, e2)) { err = e2; return 1; }
        return 0;
    }
    int dfl_guess(int32_t anchor, int pos, const float * uniforms, int32_t * toks, float * sure, int32_t * cand, float * q,
                  const float * rows) override {
        if (!m.dfl.on || family) { err = "no DFlash drafter in this engine"; return 1; }
        const Drafter & d = m.dfl;
        const int B = d.block, S1 = B - 1, K = d.sel_k;
        if (anchor < 0 || anchor >= m.n_vocab || pos < 0) { err = "a guess out of range"; return 1; }
        if (bs.on && !ahead.on) (void) bs_adopt(anchor, pos, uniforms);
        bool same = ahead.on && ahead.anchor == anchor && ahead.pos == pos && ahead.sample == (uniforms != nullptr) && pend_n == 0;
        for (int c = 0; same && uniforms && c < S1; ++c) same = ahead.u[c] == uniforms[c];
        if (ahead.on && !same && dfl_drop_ahead()) return 1;   // (before its anchor's row is written over)
        if (!d.embd.data && !same) {                 // (rows from the host: the anchor's each guess, the mask's once)
            if (!rows) { err = "the guess's embedding rows are needed"; return 1; }
            std::memcpy(h_demb, rows, (size_t) E * 4);
            if (!dfl_mask_rows) {
                for (int c = 1; c < B; ++c) r_copy(bemb + (size_t) c * E, rows + E, (size_t) E * 4, H2D, stream);
                dfl_mask_rows = true;
            }
        }
        if (ahead.on) {
            if (while_guessing) while_guessing();
            if (dfl_drop_ahead()) return 1;                 // (the wait for it)
            gap_host(2); ++gap_ahead;
            dfl_read(toks, sure, cand, q);
            return 0;
        }
        while (pend_n > dfl_cap) if (dfl_flush(dfl_cap)) return 1;
        const int w = pend_n;
        dfl_stage(w);
        dfl_fill(anchor, pos, uniforms);
        const auto wall0 = std::chrono::steady_clock::now();
        dprof_live = dprof;
#if !defined(TLM_HOST_EMU)
        if (dprof_mode == 2) { dprof_live = true; dprof_mark(0); dprof_live = false; }
#endif
#if !defined(TLM_HOST_EMU)
        if (dprof_mode == 3) {                       // (the parts as their own graphs, events between them)
            dprof_live = true; dprof_mark(0); dprof_live = false;
            if (!run_rec(&dpgraphs[pend_dev && w > 0 ? 1 : 0][w], pend_dev && w > 0 ? "dflash-p0-dev" : "dflash-p0", w, [&] {
                    cur = &d_din->sb; copy(d_din, h_din, sizeof(DflIn), H2D);
                    return w > 0 ? dfl_ctx_part(w) : err.empty(); })) { dprof_live = false; return 1; }
            dprof_live = true; dprof_mark(1); dprof_mark(2); dprof_live = false;
            if (!run_rec(&dpgraphs[2][0], "dflash-p1", 0, [&] { return dfl_forward_part(); })) { dprof_live = false; return 1; }
            dprof_live = true; dprof_mark(3); dprof_live = false;
            if (!run_rec(&dpgraphs[2][1], "dflash-p2", 0, [&] { return dfl_select_part(); })) { dprof_live = false; return 1; }
            dprof_live = true; dprof_mark(4); dprof_mark(5);
            dprof_live = false;
        } else
#endif
        if (!dfl_launch(w)) { dprof_live = false; return 1; }
        if (while_guessing) { r_kick(stream); while_guessing(); }
        dprof_live = false;
#if !defined(TLM_HOST_EMU)
        if (dprof_mode == 2) { dprof_live = true; dprof_mark(5); dprof_live = false; }
#endif
        std::string e2;
        if (!r_sync(stream, e2)) { err = e2; return 1; }
#if !defined(TLM_HOST_EMU)
        if (dprof_mode == 2) {
            float ms = 0.0f;                         // (the end event went in right after the graph, before the sync)
            if (dprof_ev[0] && dprof_ev[5] && cudaEventElapsedTime(&ms, dprof_ev[0], dprof_ev[5]) == cudaSuccess) dprof_whole += ms;
            (void) cudaGetLastError();
        }
#endif
        if (dprof_mode) dprof_add(w, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count());
        if (w > 0) dfl_pop(w);
        gap_host(2);
        dfl_read(toks, sure, cand, q);
        return 0;
    }
    void dfl_read(int32_t * toks, float * sure, int32_t * cand, float * q) const {
        const int S1 = m.dfl.block - 1, K = m.dfl.sel_k;
        for (int e = 0; e < S1; ++e) {
            if (toks) std::memcpy(&toks[e], h_dout + e, 4);
            if (sure) sure[e] = h_dout[WMAX + e];
        }
        if (cand) std::memcpy(cand, h_dout + 2 * WMAX, (size_t) S1 * K * 4);
        if (q) std::memcpy(q, h_dout + 2 * WMAX + WMAX * DFL_KMAX, (size_t) S1 * K * 4);
    }
    // (tests) the candidates' logits and the selector's projections of the last guess: [block - 1][sel_k], [block - 1][rank]
    int dfl_last(float * unary, float * proj) override {
        const int S1 = m.dfl.block - 1;
        if (unary) r_copy(unary, dval, (size_t) S1 * m.dfl.sel_k * 4, D2H, stream);
        if (proj) r_copy(proj, dproj, (size_t) S1 * m.dfl.sel_rank * 4, D2H, stream);
        std::string e2;
        if (!r_sync(stream, e2)) { err = e2; return 1; }
        return 0;
    }
    int dfl_debug(const float * emb, int pos, float * hidden, float * ring_k) override {
        if (!m.dfl.on || family) { err = "no DFlash drafter in this engine"; return 1; }
        const Drafter & d = m.dfl;
        if (emb) {
            while (pend_n > 0) if (dfl_flush(pend_n < dfl_cap ? pend_n : dfl_cap)) return 1;
            Step & sb = h_din->sb;
            sb.n = d.block; sb.pos0 = pos; sb.undo = 0; sb.n_keep = d.block;
            for (int c = 0; c < WMAX; ++c) sb.pos[c] = pos + c;
            h_din->ss = sb;
            r_copy(bemb, emb, (size_t) d.block * E * 4, H2D, stream);
            dfl_emb_rows = true; dfl_mask_rows = false;
            copy(d_din, h_din, sizeof(DflIn), H2D);
            const bool ok = dfl_block_part();
            dfl_emb_rows = false;
            if (!ok) return 1;
            if (hidden) r_copy(hidden, bx, (size_t) d.block * E * 4, D2H, stream);
        } else if (hidden) r_copy(hidden, bx, (size_t) d.block * E * 4, D2H, stream);
        std::string e2;
        if (!r_sync(stream, e2)) { err = e2; return 1; }
        if (ring_k) {
            const size_t per = (size_t) d.window * d.n_kv * d.head_dim;
            std::vector<uint16_t> tmp(per);
            for (size_t l = 0; l < d.layers.size(); ++l) {
                r_copy(tmp.data(), rk[l], per * 2, D2H, stream);
                if (!r_sync(stream, e2)) { err = e2; return 1; }
                for (size_t i = 0; i < per; ++i) ring_k[l * per + i] = h2f(tmp[i]);
            }
        }
        return 0;
    }

    // ---- prompt reading (TIERLM_Q4X_PREFILL=1): n columns (17..pf_max) layer by layer. The products, experts,
    // DeltaNet and attention run over all n columns at once (engine/kernels gemm.cuh, prefill_moe/gdn/attn.cuh); the
    // per-column pieces the decode kernels already do (mixers, router, n-gram embedding) run 16 columns at a time on the
    // same buffers rebased to the chunk. Not captured (one prompt, one shape); the state advances by all n columns. ----
    const int kKvSlice = std::getenv("TIERLM_KV_SLICE") ? std::max(64, std::atoi(std::getenv("TIERLM_KV_SLICE")) / 64 * 64) : 4096;   // cells
    uint8_t * kvx_k = nullptr, * kvx_v = nullptr; float * kvx_carry = nullptr;
    int pf_max = 0;
    void * pf_mem = nullptr;
    bool pf_lent = false;                               // (pf_mem is the caller's: Options::prompt_range)
    void pf_drop() { if (pf_mem && !pf_lent) r_free(pf_mem); pf_mem = nullptr; pf_lent = false; }
    float * Xp = nullptr, * hp = nullptr, * injfp = nullptr, * embp = nullptr, * plep = nullptr, * yp = nullptr, * projp = nullptr, * bap = nullptr,
          * cvp = nullptr, * op = nullptr, * ctlp = nullptr, * qgp = nullptr, * kkp = nullptr, * vvp = nullptr, * qbufp = nullptr, * iqp = nullptr,
          * ikp = nullptr, * iqbufp = nullptr, * idxp = nullptr, * wselp = nullptr, * sgp = nullptr, * gup = nullptr, * ydp = nullptr,
          * shgup = nullptr, * yshp = nullptr, * tapsp = nullptr, * h_pf = nullptr;
    A8g * hqp = nullptr, * oqp = nullptr, * actp = nullptr, * shactp = nullptr;
    int * posp = nullptr, * selp = nullptr, * mcnt = nullptr, * mpos = nullptr, * minv = nullptr, * mte = nullptr, * mtp0 = nullptr, * mtn = nullptr, * mnt = nullptr;
    Step * pfst = nullptr, * h_pfst = nullptr;
    int * h_pos = nullptr;
    float * xnp = nullptr, * dnp = nullptr, * gp = nullptr, * rlogp = nullptr; A8g * xqp = nullptr, * zqp = nullptr;   // (the mixers and router over all columns)
    int pf_tiles = 0;
    std::string prefill_refuse(int n, int pos0, int n_logits) const override {
        if (n <= 16 || n_logits < 1) return "17 tokens at least, and some logits";
        if (pos0 < 0 || pos0 + n > m.ctx) return "past the context";
        // the pieces the caller reads (prefill_piece); the conditions only tighten with the position, so the first piece
        // and the last are checked
        int c0 = 0, k = 0;
        while ((k = prefill_piece(n - c0, prefill_max())) < n - c0) c0 += k;
        const std::string a = pf_refuse(prefill_piece(n, prefill_max()), pos0, 1);
        return !a.empty() ? a : pf_refuse(k, pos0 + c0, n_logits);
    }
    int prefill_max() const override { return pf_max > 0 ? pf_max : pf_cap(); }
    int pf_cap() const {
        const char * e = std::getenv("TIERLM_Q4X_PREFILL_MAX");
        const int v = e ? std::atoi(e) : o.prefill_most > 0 ? o.prefill_most : 2048, most = !e && pf_big_ok() ? 8192 : 4096;
        return v < 48 ? 48 : v > most ? most : v / 16 * 16;
    }
    // ---- pieces of 4,096 or 8,192 tokens (the caller's TIERLM_Q4X_PREFILL_PIECE, through Options::prefill_most): Qwen4's family only ----
    // Their working memory shares places: what only DeltaNet, only attention, only the experts or only the n-gram step uses lies in one place (a layer
    // runs them one after another on one stream), and the mixers' and gp's rows are for a slice of the columns. TIERLM_Q4X_PREFILL_SHARE=1: the same
    // layout at 2,048 (tests: the same bits as without)
    static constexpr int kPfBase = 2048;
    bool pf_big_ok() const { return !m.plain && !m.nc && !m.nm && !m.mla && !m.d4 && !m.ink && !m.g4 && !m.gpo && !m.sn && HC > 1 && !dn_model(); }
    bool pf_share = false;
    size_t pf_gpf = 0;                                  // floats gp holds (0: pf_max rows of all the streams)
    size_t pf_gp_room() const { return pf_gpf ? pf_gpf : (size_t) pf_max * HC * E; }
    float * plkp = nullptr, * plgp = nullptr;           // the n-gram step's keys and gated values, [n][HC E] each (not shared: gp and xnp)
    enum { PG_OWN = 0, PG_GDN, PG_ATT, PG_EXP, PG_PLE, PG_N };      // whose place a buffer lies in
    struct PfItem { void ** p; size_t bytes; int g; };
    static size_t pf_al(size_t b) { return (b + 255) & ~(size_t) 255; }
    // the buffers from base on: each one's own first, then the groups', all from the same place. Null: only how many bytes
    static size_t pf_place(const std::vector<PfItem> & list, char * base) {
        size_t own = 0, top = 0;
        for (const PfItem & e : list) if (e.g == PG_OWN) { if (base) *e.p = base + own; own += pf_al(e.bytes); }
        top = own;
        for (int g = 1; g < PG_N; ++g) {
            size_t at = own;
            for (const PfItem & e : list) if (e.g == g) { if (base) *e.p = base + at; at += pf_al(e.bytes); }
            top = std::max(top, at);
        }
        return top;
    }
    // lent memory: the piece sizes it can be used for and what each needs from the range's start on, smallest first; and the size to use from now on
    std::vector<std::pair<int, size_t>> pf_steps;
    double prefill_sent() const override { return pf_sent + (dn_model() ? dn_sent : 0.0); }
    int prefill_steps(int * n, size_t * bytes, int most) const override {
        if (!pf_lent) return 0;
        int k = 0;
        for (const auto & s : pf_steps) if (k < most) { n[k] = s.first; bytes[k++] = s.second; }
        return k;
    }
    bool prefill_use(int n) override {
        if (n == pf_max) return true;
        bool ok = false;
        for (const auto & s : pf_steps) ok = ok || s.first == n;
        if (!pf_mem || !ok) return false;
        std::vector<PfItem> list;
        pf_list(n, list);
        pf_place(list, (char *) pf_mem);
        if (!pf_share) { plkp = gp; plgp = xnp; }
        pf_max = n;
        return true;
    }
    bool pf_ones(int N) {                               // (one stream: every block's output is added whole)
        if (!m.plain) return true;
        const std::vector<float> one((size_t) N, 1.0f);
        std::string e1;
        r_copy(injfp, one.data(), one.size() * 4, H2D, stream);
        return r_sync(stream, e1) || fail(e1);
    }
    // the reader's buffers for pieces of N tokens, and the counts that go with N (pf_tiles, pf_pairs, ncp_*)
    void pf_list(int N, std::vector<PfItem> & list) {
        const int NU = m.n_expert_used, F = m.n_ff_exp, F2 = ff_w(), D = m.qsa_dim > 0 ? m.qsa_dim : 32;
        const int ps = CD + S * Hv, QD = m.qsa_heads * m.qsa_dim > 0 ? m.qsa_heads * m.qsa_dim : 32, NQ = m.n_qsa > 0 ? m.n_qsa * m.qsa_dim : 1;
        const int oqw = m.mla ? nh * m.v_dim / 32 : (S * Hv > nh * hd ? S * Hv : nh * hd) / 32, ntap = (int) o.tap_layers.size();
        pf_tiles = (N * NU + 15) / 16 + m.n_expert;        // (tiles of 16 columns: the most there can be)
        // (experts in RAM: the products run a batch at a time, so their working memory is smaller)
        const bool dense_ram = dn_model(), in_ram = (!ramx.empty() || m.ink) && !dense_ram;   // (Inkling 2: the same path for experts in VRAM)
        pf_pairs = in_ram ? std::min(N * NU, std::max(N, 8192)) : N * NU;
        if (in_ram) { ncp_pairs = pf_pairs; ncp_tiles = N * NU / 16 + 2 * m.n_expert + 16; ncp_ords = m.n_expert + N * NU / ncp_pairs + 4; pf_ring_size(); }
        const int nti = std::max(pf_tiles, ncp_tiles);
        const bool sh = pf_share;
        const int sub = std::min(N, pf_sub());          // (shared: columns the mixers' own buffers hold)
        int grp = PG_OWN;
        auto place_in = [&](int g) { grp = sh ? g : PG_OWN; };
        auto take = [&](void ** p, size_t bytes) { list.push_back({p, bytes, grp}); };
#define PT(ptr, T, n) take((void **) &ptr, (size_t) (n) * sizeof(T))
        PT(injfp, float, (size_t) N * HC);              // (first: it keeps its values, dn_lend's parts lie behind it)
        PT(Xp, float, (size_t) N * HC * E); PT(hp, float, (size_t) N * E); PT(hqp, A8g, (size_t) N * E / 32);
        PT(embp, float, (size_t) N * E); PT(plep, float, (size_t) N * (K_ple > 0 ? K_ple : 32)); PT(yp, float, (size_t) N * E);
        const size_t w1 = m.d4 || m.ink ? 0 : 1, w2 = m.d4 ? 0 : 1;     // (V4, Inkling 2: its streams and attention run in the step's own memory)
        place_in(PG_GDN);
        PT(projp, float, (size_t) N * ps); PT(bap, float, (size_t) N * 2 * Hv); PT(cvp, float, (size_t) N * CD); PT(op, float, (size_t) N * S * Hv);
        PT(ctlp, float, (size_t) (Hv > 0 ? Hv : 1) * ((N + kPfGdnC - 1) / kPfGdnC) * kPfGdnCtl);
        place_in(PG_OWN);
        PT(oqp, A8g, (size_t) N * oqw * w1);
        place_in(PG_ATT);
        if (m.mla) {
            const int sub = mla_sub(N), ql = std::max(32, m.q_lora);
            PT(qgp, float, (size_t) N * nh * mla_qw()); PT(kkp, float, (size_t) N * hd); PT(qbufp, float, (size_t) sub * nh * hd); PT(mla_op, float, (size_t) sub * nh * kMlaR);
            PT(mla_qap, float, (size_t) N * ql); PT(mla_qaqp, A8g, (size_t) N * ql / 32);
        } else if (!m.d4 && !m.ink) {
        PT(qgp, float, (size_t) N * 2 * nh * hd); PT(kkp, float, (size_t) N * nkv * hd); PT(vvp, float, (size_t) N * nkv * hd); PT(qbufp, float, (size_t) N * nh * hd);
        }
        PT(iqp, float, (size_t) N * QD * w1); PT(ikp, float, (size_t) N * D * w1); PT(iqbufp, float, (size_t) N * QD * w1);
        place_in(PG_OWN);
        PT(idxp, float, (size_t) N * NQ);
        place_in(PG_ATT);
        if (pf_u_can()) {
            const int G = nh / nkv, tb = m.qsa_budget / 4;
            PT(pfsel, int, (size_t) N * tb); PT(pfinfo, int, (size_t) N * 2); PT(pfuni, int, (size_t) (N / (64 / G) + 1) * pf_uni_stride(G, tb));
        }
        place_in(PG_OWN);
        PT(selp, int, (size_t) N * NU); PT(wselp, float, (size_t) N * NU); PT(sgp, float, N); PT(posp, int, N);
        PT(mcnt, int, m.n_expert); PT(mpos, int, (size_t) N * NU); PT(minv, int, (size_t) N * NU); PT(mte, int, nti); PT(mtp0, int, nti);
        PT(mtn, int, nti); PT(mnt, int, std::max(4, ncp_ords));
        place_in(PG_EXP);
        PT(gup, float, (size_t) pf_pairs * 2 * F); PT(actp, A8g, (size_t) pf_pairs * F / 32);
        PT(ydp, float, (size_t) N * NU * E); PT(shgup, float, (size_t) N * 2 * (F2 > 0 ? F2 : 32)); PT(shactp, A8g, (size_t) N * (F2 > 0 ? F2 : 32) / 32);
        place_in(PG_OWN);
        PT(yshp, float, (size_t) N * E); PT(tapsp, float, (size_t) N * (ntap > 0 ? ntap : 1) * E); PT(pfst, Step, N / 16 + 1);
        if (sh) {                                       // (the norms' factors, not whole rows; dnp: the pieces of a slice (pf_mixer_part), or the n-gram step's gates)
            PT(xnp, float, (size_t) sub * HC); PT(xqp, A8g, (size_t) sub * HC * E / 32); PT(dnp, float, std::max((size_t) std::max(sub * 4, 8192) * (m.hc_rank + HC), (size_t) N * HC)); PT(zqp, A8g, (size_t) sub * std::max(32, m.hc_rank) / 32);
            pf_gpf = (size_t) std::min(N, std::max(sub, kPfBase)) * HC * E;
            PT(gp, float, pf_gpf);
            place_in(PG_PLE);
            if (K_ple > 0) { PT(plkp, float, (size_t) N * HC * E); PT(plgp, float, (size_t) N * HC * E); }
            place_in(PG_OWN);
        } else {
        PT(xnp, float, (size_t) N * HC * E * w1); PT(xqp, A8g, (size_t) N * HC * E / 32 * w1); PT(dnp, float, (size_t) std::max(N * 4, 8192) * (m.hc_rank + HC) * w1); PT(zqp, A8g, (size_t) N * std::max(32, m.hc_rank) / 32);
        PT(gp, float, (size_t) N * HC * E * w2);
        }
        PT(ptok, int32_t, N); PT(pleqp, A8g, (size_t) N * std::max(32, K_ple) / 32); PT(h16p, uint16_t, (size_t) N * E * w2);
        place_in(PG_EXP);
        PT(act16p, uint16_t, (size_t) pf_pairs * F * w2);
        place_in(PG_OWN);
        PT(rlogp, float, (size_t) N * (m.n_expert + 1));
        if (m.sn) { PT(X2p, float, (size_t) N * sn::kMS * E); PT(injf2p, float, (size_t) N * sn::kMS); }
        if (m.ink) ink_pf_list(N, [&](void ** p, size_t bytes) { take(p, bytes); });
        size_t hk = 0, hv = 0;                          // (keys and values in RAM: a slice of them, and the rows' running sums)
        for (const Layer & L : m.layers) if (L.kv_host) { hk = std::max(hk, L.k_row); hv = std::max(hv, L.v_row); }
        if (hk && m.mla) take((void **) &kvx_k, (size_t) m.ctx * hk);     // (a layer's whole context memory at a time)
        else if (hk) { take((void **) &kvx_k, kKvSlice * hk); take((void **) &kvx_v, kKvSlice * hv); PT(kvx_carry, float, (size_t) N * nh * (hd + 2)); }
        if (m.g4 && g4_wbytes(true)) { take((void **) &g4_wk, (size_t) (m.n_swa + N) * g4_wbytes(true)); take((void **) &g4_wv, (size_t) (m.n_swa + N) * g4_wbytes(false)); }
        if (dense_ram) take((void **) &dn_ring, (size_t) dn_n * dn_bytes);
        if (in_ram) { PT(xscp, float, (size_t) 4 * m.n_expert); take((void **) &ncp_ring, (size_t) kNcPfRing * ncp_room * ncp_xb); }
#undef PT
    }
    bool pf_alloc() {
        if (m.nc || m.nm) return nc_pf_alloc();
        if (pf_mem) return true;
        const int NU = m.n_expert_used;
        const bool dense_ram = dn_model(), in_ram = (!ramx.empty() || m.ink) && !dense_ram;
        if (dense_ram && !dn_plan()) return fail("feed-forward parts in RAM the engine can't copy itself");
        int N = pf_cap();
        {
            const char * se = std::getenv("TIERLM_Q4X_PREFILL_SHARE");
            pf_share = pf_big_ok() && ((N > kPfBase && !std::getenv("TIERLM_Q4X_PREFILL_MAX")) || (se && se[0] == '1'));
        }
        std::vector<PfItem> list;
        size_t off = 0;
        for (;; N /= 2) {                               // (a larger piece without room: half of it, down to 2,048)
            list.clear();
            pf_list(N, list);
            off = pf_place(list, nullptr);
            if (dense_ram) { const size_t more = dn_even(off - pf_al(list[0].bytes)); if (more) { list.push_back({&dn_pad, more, PG_OWN}); off += more; } }
            if (o.prompt_range && in_ram && !m.d4 && !m.ink) { pf_mem = o.prompt_range(o.prompt_range_user, off); pf_lent = pf_mem != nullptr; }
            if (pf_mem || r_alloc(&pf_mem, off)) break;
            pf_mem = nullptr;
            if (!pf_share || N / 2 < kPfBase) return fail("not enough VRAM for reading prompts at once (TIERLM_Q4X_PREFILL_MAX smaller?)");
            std::fprintf(stderr, "engine: no room to read prompts %d tokens at once (%.0f MB): %d\n", N, off / 1e6, N / 2);
        }
        pf_place(list, (char *) pf_mem);
        if (!pf_share) { plkp = gp; plgp = xnp; }
        pf_steps.clear();
        if (pf_share && pf_lent) {                      // (lent: a short prompt takes only what a smaller piece needs)
            std::vector<PfItem> l2;
            for (int k = std::min(N, kPfBase); k < N; k *= 2) { l2.clear(); pf_list(k, l2); pf_steps.push_back({k, pf_place(l2, nullptr)}); }
            pf_steps.push_back({N, off});
            l2.clear();
            pf_list(N, l2);                             // (the counts of N again)
        }
        std::fprintf(stderr, "engine: long prompts are read %d tokens at once (%.0f MB on the card%s)\n", N, off / 1e6, pf_lent ? ", between prompts lent to experts" : "");
        if (!pf_lent && !pf_ones(N)) return false;
        if (!r_alloc_host((void **) &h_pfst, sizeof(Step) * (N / 16 + 1)) || !r_alloc_host((void **) &h_pos, (size_t) N * 4) ||
            !r_alloc_host((void **) &h_pf, (size_t) N * (E + (K_ple > 0 ? K_ple : 0)) * 4)) return fail("couldn't pin host memory for prompts");
        if (m.d4 && !r_alloc_host((void **) &h_d4tok, (size_t) N * 4)) return fail("couldn't pin host memory for prompts");
        if (dense_ram) {
            if (!dn_open()) return false;
            dn_lend((uint8_t *) Xp, off - (size_t) ((uint8_t *) Xp - (uint8_t *) pf_mem));
            if (!dn_guest.empty()) std::fprintf(stderr, "engine: between prompts that memory holds %d of them, so replies run them on the card\n", (int) dn_guest.size());
            std::fprintf(stderr, "engine: long prompts: %d feed-forward parts outside VRAM are copied over layer by layer, %.0f MB each, %d buffers\n", (int) dn.size(), dn_bytes / 1e6, dn_n);
        }
        if (in_ram) {
            if (!r_alloc_host((void **) &h_nsel, (size_t) N * NU * 4) || !r_alloc_host((void **) &h_nplan, ((size_t) 2 * N * NU + 3 * ncp_tiles + ncp_ords) * 4) ||
                !r_alloc_host((void **) &h_xsc, (size_t) 8 * m.n_expert * 4)) return fail("couldn't pin host memory for prompts");   // (the second half: q4x_prefill_ahead.inc's late batches)
            if (o.ram_pairs && pf_cpu_most() > 0 && (!r_alloc_host((void **) &h_cx, (size_t) N * E * 4) || !r_alloc_host((void **) &h_cy, (size_t) kPfCpuPairs * E * 4))) {
                if (h_cx) r_free_host(h_cx);            // (without them every picked expert is copied to the card)
                h_cx = h_cy = nullptr;
            }
            if (!pf_ring_queue()) return false;
            std::fprintf(stderr, "engine: long prompts: read by the new engine, %d tokens at once, %.2f GB of working memory (experts in RAM copied over as picked, %d at a time)\n", N, off / 1e9, ncp_room);
            if (!pfa_setup()) return false;
        }
        pf_max = N;
        return true;
    }
    // the decode kernels' buffers rebased to chunk k's 16 columns (restored by pf_base)
    float * sv_X = nullptr, * sv_h = nullptr, * sv_injf = nullptr, * sv_sgraw = nullptr, * sv_wsel = nullptr; A8g * sv_hq = nullptr; int * sv_sel = nullptr;
    void pf_save() { sv_X = X; sv_h = h; sv_injf = injf; sv_sgraw = sgraw; sv_wsel = wsel; sv_hq = hq; sv_sel = sel; }
    void pf_base() { X = sv_X; h = sv_h; injf = sv_injf; sgraw = sv_sgraw; wsel = sv_wsel; hq = sv_hq; sel = sv_sel; cur = d_step; }
    void pf_chunk(int k) {
        const size_t c0 = (size_t) k * 16;
        cur = pfst + k; X = Xp + c0 * HC * E; h = hp + c0 * E; hq = hqp + c0 * E / 32; injf = injfp + c0 * HC;
        sel = selp + c0 * m.n_expert_used; wsel = wselp + c0 * m.n_expert_used; sgraw = sgp + c0;
    }
    // TIERLM_Q4X_PREFILL_TC=0: the products by dot-product instructions instead of the int8 tensor cores (the same integers, the same results)
    bool pf_tc() const {
        static const bool on = !(std::getenv("TIERLM_Q4X_PREFILL_TC") && std::getenv("TIERLM_Q4X_PREFILL_TC")[0] == '0');
#if defined(TLM_HOST_EMU)
        return false;
#elif defined(TLM_HIP)
        static const bool asked = env_asked("TIERLM_Q4X_PREFILL_TC");      // (AMD: only when asked for, until a card with matrix units has run it)
        return asked && tiles_ok;
#else
        if (test_amd()) return env_asked("TIERLM_Q4X_PREFILL_TC") && tiles_ok;
        return on && cc_major >= 8;
#endif
    }
    // TIERLM_Q4X_PREFILL_Q8=0: Q8_0 products by gemm.cuh's kernel, not the streamed one (gemm_q8.cuh; NVIDIA with int8 tiles of 32)
    bool pf_q8 = false;
    bool pf_q8_runs = false;                            // TIERLM_Q4X_Q8_RUNS=0: its inputs loaded in pieces of 16 and 4 bytes, not a column's whole run at once (the same bits)
    // TIERLM_Q4X_PREFILL_UNPACK=0: dense weights that aren't Q8_0 unpacked by every block that needs them (k_gemm), not once a piece (gemm_u8.cuh; the same bits).
    // The unpacked slice has its own place on the card, taken with the engine's own memory (so the load counts it): 384 KB a processor block (65 MB on an RTX 5090)
    bool pf_u8 = false;
    uint8_t * u8buf = nullptr;
    size_t u8_room = 0;
    int u8_min = 192;                                   // (tokens from which it pays; TIERLM_Q4X_UNPACK_MIN)
    // TIERLM_Q4X_PREFILL_STREAM=1: AMD's streamed products (gemm_st.cuh: RX 7000 and 9000), Q8_0 as it is and the other types unpacked once a piece into u8buf; the
    // same bits as k_gemm. Off unless asked for, until an AMD card has run it. Under TIERLM_Q4X_TEST_AMD it runs on an NVIDIA card
    bool pf_st = false;
    // TIERLM_Q4X_PREFILL_STREAM_CUT=1: products with few rows, or few tokens, cut in pieces of K there too, as k_gemm_q8's are (gemm_cut, the mixers' down, DeltaNet's
    // beta and alpha), so they fill the card. Any type the streamed products take. The pieces are added up after: rounding, not the same bits. Off unless asked for
    bool pf_st_cut = false;
    bool st_cuts(const Mat & w, int N, int parts) const {
        if (!pf_st_cut || !w.data || w.ne0 % (32 * kGstUnits * parts)) return false;
        if (w.type == T_Q8_0) return true;
        bool known = false;
        switch (w.type) {
#define X(T) case T: known = gu8_type<T>(); break;
            Q4_TYPES(X)
#undef X
            default: break;
        }
        return known && u8buf && N >= u8_min && (int64_t) u8_room >= gu8_row_bytes((int) w.ne0) * kGstB;
    }
    // TIERLM_Q4X_PREFILL_ATT_ST=1: a prompt's attention on AMD's f16 matrix units (attn_st.cuh: RX 7000 and 9000), the dense span and QSA's sparse one a whole piece
    // at once. As far from the exact sums as the kernels it replaces, not their bits. Off unless asked for, until an AMD card has run it; before it is used the card's
    // answer is held against the plain kernel's (att_st_check). Under TIERLM_Q4X_TEST_AMD it runs on an NVIDIA card
    bool pf_ast = false;
    // TIERLM_Q4X_PREFILL_I8=1: dense products in whole numbers over 128, not scaled every 16 or 32 (the two above; gemm_i8.cuh: both sides rounded once more, about
    // twice as fast). Off: run with Qwen4 NVFP4 only (5080-2026-12-28-prefill). Its rewritten weights and inputs have their own place on the card
    bool pf_i8 = false;
    uint8_t * i8w = nullptr, * i8x = nullptr;
    size_t i8w_room = 0, i8x_room = 0;
    // TIERLM_Q4X_PREFILL_I8=2: the same tiles and copies with nothing rounded again: the file's own codes and scales, the inputs' own (gemm_i8o.cuh: the
    // old kernels' sums to the last bit, k_gemm's and k_gemm_u8's; 5080-2026-12-28-teams/i8-accuracy, gdn2-i8o-engine). =3: the same, and Q8_0 rows that
    // k_gemm_q8 would take summed in k_gemm_q8's own order (slower): a Q8_0 model's output is then the same bytes as with =0, the check that the engine
    // feeds the kernel right. Formats whose scale changes every 16 numbers (Q6_K, Q3_K) stay on gemm_u8.cuh's kernel. Off unless asked for
    int pf_i8o = 0;
    long i8o_n[4] = {0, 0, 0, 0};                       // products so far: one scale a block, wide (scale and offset), in k_gemm_q8's order; slices of rows (the proof in the log)
    // which of the tiles' layouts a weight type takes: 0 one scale a block of 32, 1 wide (an offset too); -1: not for these kernels
    static int i8o_kind(int type) {
        switch (type) {
#define X(T) case T: return gi8o_type<T>() && !Split16<T>::v ? (gi8o_wide<T>() ? 1 : 0) : -1;
            Q4_TYPES(X)
#undef X
            default: return -1;
        }
    }
    bool pf_upgate = false;                             // (TIERLM_Q4X_HC_UPGATE=0: not) a mixer's up product and its gate in one kernel (k_pf_hc_upgate; the same bits)
    // TIERLM_Q4X_PREFILL_BF16=1: a prompt's streams kept as BF16, not floats (prefill_hc16.cuh: the mixers' norm waits for memory alone, and this halves what
    // it moves; the inject rows' products are made in the norm, so the down product has two full tiles of rows, not three). Off: run with Qwen4 NVFP4 on an
    // RTX 5080 only (5080-2026-12-28-teams/mixers). Xp then holds 16-bit numbers in its first half; what else touches the streams has its own kernel
    // (the embedding, pf_settle, the n-gram step), and at a prompt's end they are made floats again in place, for the last mixer and the drafters
    bool pf_bf = false, pf_bf_on = false;               // asked for and its kernels can run; this model's mixers take it (bf_setup)
    uint16_t * bf_wi = nullptr;                         // every mixer's inject rows as BF16 [2 n_layer][HC E / 8][HC][8]
    float * bf_injd = nullptr, * bf_col = nullptr;      // a slice's inject products [sub][HC][HC]; one column of floats [HC E]
    long bf_mixers = 0;                                 // mixers run that way (the proof in the log)
    bool pf_fp4 = false;                                // TIERLM_Q4X_PREFILL_FP4=0: NVFP4 experts by gemm.cuh's kernel (gemm_fp4.cuh; NVIDIA sm_90+)
    bool pf_fuse = false;                               // TIERLM_Q4X_PREFILL_FUSE=1: their gate, up and SwiGLU in one kernel (GF4_GLU); off unless asked for
    bool pf_att_r = false;                              // TIERLM_Q4X_PREFILL_ATT=0: attention by threads (k_pf_attn), 1: attn_t.cuh's, else attn_r.cuh's (NVIDIA sm_80+)
    struct PfGrp { const uint8_t * w; int t0, nt, ord; };   // a run of the experts plan's tiles and the matrices they index (nc_prefill.inc)
    const PfGrp * pf_grp = nullptr;                     // what a grouped product takes; null: the whole plan
    bool pf_by_id = false;
    int32_t * ptok = nullptr;                           // the prompt's tokens on the card
    A8g * pleqp = nullptr;                              // the n-gram rows of every column
    // TIERLM_Q4X_PF_SPARSE: attention past QSA's budget for a whole piece at once (attn_u.cuh); 0: 16 tokens at a time
    bool pf_att_u = false;
    // TIERLM_Q4X_GDN_TC: DeltaNet's scan on the f16 tensor cores (gdn_tc.cuh; NVIDIA sm_80+). 1: every operand in two parts; 2: the memory, q and k in f16
    // alone (faster, coarser); 0, for now the default: by threads
    int pf_gdn_tc = 0;
    // TIERLM_Q4X_PREFILL_GDN2=1: DeltaNet in prompts, second version (prefill_gdn2.cuh; 5080-2026-12-28-teams/deltanet, gdn2-i8o-engine): the convolution, the
    // norm of q and k and the tables in one kernel per key head, the scan in chunks of 16 on f16 packets, the gated norm a warp a head. =2: the same without
    // bulk copies (16 bytes a thread at a time). NVIDIA sm_80+, heads of 128, 4 convolution taps. Off unless asked for; a layer it can't take runs as before
    int pf_gdn2 = 0, gdn2_rb = 32;                      // (TIERLM_Q4X_GDN2_ROWS=64: value rows a scan block, to time them)
    bool gdn2_bulk = false, gdn2_told = false;
    int pf_mem_notes = 0;
    long gdn2_n[3] = {0, 0, 0};                         // so far: layers read this way, their segments, layers that fell back (the proof in the log)
    int * pfsel = nullptr, * pfinfo = nullptr, * pfuni = nullptr;   // each token's blocks, whether it is past the budget, the tiles' joined lists
    // TIERLM_Q4X_PREFILL_ATTN2=1: sparse attention in prompts, second version (5080-2026-12-28-teams/attention, attention-engine). Off unless asked for.
    //   1: the choice with 256 threads a token below at2_t1 blocks, 512 below at2_t2, 1,024 beyond (the same lists); the attention's weights as 2^x by one
    //      instruction (k_attn_u<256, f16, 1>: 256-wide heads and f16 context memory only); the shared expert's gate row a warp a token (k_pf_row1)
    //   2: also the indexer's products on the f16 tensor cores (pf_idx16). The only part that can change which blocks a token chooses (f16 rounding)
    int pf_at2 = 0, at2_t1 = 8192, at2_t2 = 20000;      // (TIERLM_Q4X_ATTN2_SEL=a,b: other limits, to time them)
    long at2_n[6] = {0, 0, 0, 0, 0, 0};                 // launches so far: the choice at 256, 512, 1,024 threads; 2^x cores; gate rows; indexer products (the proof in the log)
    uint16_t * h16p = nullptr, * act16p = nullptr;
    // TIERLM_Q4X_PREFILL_PROF=1: where a prompt's time goes, waiting for the card after each stage (so the total is slower than without)
    const bool pf_prof = std::getenv("TIERLM_Q4X_PREFILL_PROF") && std::getenv("TIERLM_Q4X_PREFILL_PROF")[0] != '0';
    std::vector<std::pair<std::string, double>> pf_ms;
    double pf_t0 = 0;
    // TIERLM_Q4X_PREFILL_PROF=2: also kernel by kernel inside the mixers, the experts and DeltaNet (pf_fine)
    const bool pf_prof2 = pf_prof2_env();
    static bool pf_prof2_env() { const char * v = std::getenv("TIERLM_Q4X_PREFILL_PROF"); return v && v[0] == '2'; }
    void pf_fine(const char * done) { if (pf_prof2) pf_mark(done); }
    void pf_mark(const char * done) {
        if (!pf_prof) return;
        std::string e2;
        r_sync(stream, e2);
        const double t = now_ms();
        if (done) {
            size_t i = 0;
            while (i < pf_ms.size() && pf_ms[i].first != done) ++i;
            if (i == pf_ms.size()) pf_ms.push_back({done, 0.0});
            pf_ms[i].second += t - pf_t0;
        }
        pf_t0 = t;
    }
    float gemm_scale = 1.0f;                            // on every product until set back (Nemotron's NVFP4 Mamba matrices have one each)
    bool gemm_go(const Mat & w, const A8g * x, int xs, int K, float * y, int64_t ys, int N, const char * what, const float * exp_scale = nullptr,
                 const int * in_idx = nullptr, bool grouped = false, int bn = 0, int64_t row0 = 0, int rows = -1,
                 int parts = 1, int64_t part_stride = 0) {
        GemmArgs p;
        std::memset(&p, 0, sizeof p);
        p.w = (const uint8_t *) w.data + row0 * (int64_t) w.nb1; p.row_bytes = (int64_t) w.nb1; p.exp_bytes = (int64_t) w.nb2;
        p.M = rows >= 0 ? rows : (int) w.ne1; p.K = K; p.x = x; p.x_stride = xs; p.in_idx = in_idx; p.y = y; p.y_stride = ys; p.scale = gemm_scale;
        p.exp_scale = exp_scale; p.N = N;
        if (grouped) { p.t_exp = mte; p.t_p0 = mtp0; p.t_n = mtn; p.ntiles = mnt; }
        if (grouped && pf_grp) { p.w = pf_grp->w; p.t_exp += pf_grp->t0; p.t_p0 += pf_grp->t0; p.t_n += pf_grp->t0; p.ntiles += pf_grp->ord; }
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
        if (const int kind = pf_i8o && i8w && !grouped && parts == 1 && N >= u8_min && gemm_i8_ok(p, parts) ? i8o_kind(w.type) : -1;
            kind >= 0 && (size_t) gi8o_bytes(N, K, kind == 1) <= i8x_room) {
            const bool wide = kind == 1, bulk = cc_major >= 9;
            // (=3: where the streamed Q8_0 kernel would have run, its order of the sums)
            const bool q8sum = pf_i8o == 3 && pf_q8 && w.type == T_Q8_0 && gemm_q8_ok(p, parts);
            const int most = (int) std::min<int64_t>((int64_t) i8w_room / gi8o_bytes(kGq8B, K, wide) * kGq8B, 65536 - kGq8B);
            if (most > 0) {
                const unsigned gk = (unsigned) ((K / kGi8Run + 7) / 8);
                if (wide) go("k_gi8o_x<wide>", k_gi8o_x<true>, dim3(gk, (unsigned) N), dim3(256), 0, x, xs, K, i8x);
                else go("k_gi8o_x", k_gi8o_x<false>, dim3(gk, (unsigned) N), dim3(256), 0, x, xs, K, i8x);
                const GemmArgs whole = p;
                for (int r = 0; r < whole.M; r += most) {
                    GemmArgs q = whole;
                    q.M = std::min(most, whole.M - r); q.w = i8w; q.y = whole.y + r;
                    const uint8_t * from = whole.w + (int64_t) r * whole.row_bytes;
                    const dim3 g((unsigned) ((N + kGq8B - 1) / kGq8B), (unsigned) ((q.M + kGq8B - 1) / kGq8B), (unsigned) parts);
                    const size_t sm = gemm_i8o_smem(wide);
                    switch (w.type) {
#define X(T) case T: if constexpr (gi8o_type<T>() && !Split16<T>::v) { \
                        go("k_gi8o_w<" #T ">", k_gi8o_w<T>, dim3(gk, (unsigned) q.M), dim3(256), 0, from, whole.row_bytes, K, i8w); \
                        if (q8sum) { if (bulk) go("k_gemm_i8o<bulk,q8sum>", k_gemm_i8o<true, true, false, false>, g, dim3(kGq8Threads), sm, q, (const uint8_t *) i8x, part_stride); \
                                     else go("k_gemm_i8o<q8sum>", k_gemm_i8o<false, true, false, false>, g, dim3(kGq8Threads), sm, q, (const uint8_t *) i8x, part_stride); } \
                        else if (bulk) go("k_gemm_i8o<bulk," #T ">", k_gemm_i8o<true, false, false, W<T>::OFF>, g, dim3(kGq8Threads), sm, q, (const uint8_t *) i8x, part_stride); \
                        else go("k_gemm_i8o<" #T ">", k_gemm_i8o<false, false, false, W<T>::OFF>, g, dim3(kGq8Threads), sm, q, (const uint8_t *) i8x, part_stride); } break;
                        Q4_TYPES(X)
#undef X
                        default: break;
                    }
                    ++i8o_n[3];
                }
                ++i8o_n[q8sum ? 2 : wide ? 1 : 0];
                if (pf_prof) {                          // (which products take these kernels: once each)
                    static std::set<std::string> told;
                    if (told.insert(std::string(what) + qtype_info(w.type).name).second)
                        std::fprintf(stderr, "[prefill] %s: type %s, %d rows of %d by %d tokens, on tiles with its own scales%s\n", what, qtype_info(w.type).name, whole.M, K, N,
                                     q8sum ? ", summed in k_gemm_q8's order" : wide ? " (scale and offset)" : "");
                }
                return err.empty();
            }
        }
        if (pf_i8 && i8w && !grouped && parts == 1 && N >= u8_min && gemm_i8_ok(p, parts) && (size_t) gi8_bytes(N, K) <= i8x_room) {
            const int most = (int) std::min<int64_t>((int64_t) i8w_room / gi8_bytes(kGq8B, K) * kGq8B, 65536 - kGq8B);
            bool known = false;
            switch (w.type) {
#define X(T) case T: known = gi8_type<T>(); break;
                Q4_TYPES(X)
#undef X
                default: break;
            }
            if (known && most > 0) {
                const unsigned gk = (unsigned) ((K / kGi8Run + 7) / 8);
                go("k_gi8_x", k_gi8_x, dim3(gk, (unsigned) N), dim3(256), 0, x, xs, K, i8x);
                const GemmArgs whole = p;
                for (int r = 0; r < whole.M; r += most) {
                    GemmArgs q = whole;
                    q.M = std::min(most, whole.M - r); q.w = i8w; q.y = whole.y + r;
                    const uint8_t * from = whole.w + (int64_t) r * whole.row_bytes;
                    switch (w.type) {
#define X(T) case T: if constexpr (gi8_type<T>()) go("k_gi8_w<" #T ">", k_gi8_w<T>, dim3(gk, (unsigned) q.M), dim3(256), 0, from, whole.row_bytes, K, i8w); break;
                        Q4_TYPES(X)
#undef X
                        default: break;
                    }
                    const dim3 g((unsigned) ((N + kGq8B - 1) / kGq8B), (unsigned) ((q.M + kGq8B - 1) / kGq8B), (unsigned) parts);
                    if (cc_major >= 9) go("k_gemm_i8<bulk>", k_gemm_i8<true>, g, dim3(kGq8Threads), gemm_i8_smem(), q, (const uint8_t *) i8x, part_stride);
                    else go("k_gemm_i8", k_gemm_i8<false>, g, dim3(kGq8Threads), gemm_i8_smem(), q, (const uint8_t *) i8x, part_stride);
                }
                return err.empty();
            }
        }
        if (pf_q8 && w.type == T_Q8_0 && !grouped && gemm_q8_ok(p, parts)) {
            const dim3 g((unsigned) ((N + kGq8B - 1) / kGq8B), (unsigned) ((p.M + kGq8B - 1) / kGq8B), (unsigned) parts);
            if (pf_q8_runs) go("k_gemm_q8<runs>", k_gemm_q8<true>, g, dim3(kGq8Threads), gemm_q8_smem(true), p, part_stride);
            else go("k_gemm_q8", k_gemm_q8<false>, g, dim3(kGq8Threads), gemm_q8_smem(false), p, part_stride);
            return err.empty();
        }
#endif
        if (parts != 1 && (grouped || !st_cuts(w, N, parts))) return fail(std::string(what) + ": pieces of a row need the streamed kernel");
#if !defined(TLM_HOST_EMU)
        if (pf_st && !grouped && gemm_st_ok(p, parts)) {
            static bool told = false;
            auto ran = [&] { if (!told) { told = true; std::fprintf(stderr, "engine: prompts: the streamed products have run (%s, %s)\n", what, qtype_info(w.type).name); } return err.empty(); };
            auto grid = [&](int M) { return dim3((unsigned) ((N + kGstB - 1) / kGstB), (unsigned) ((M + kGstB - 1) / kGstB), (unsigned) parts); };
            if (parts > 1) { static bool told2 = false; if (!told2) { told2 = true; std::fprintf(stderr, "engine: prompts: streamed products in pieces have run (%s, %s, %d pieces)\n", what, qtype_info(w.type).name, parts); } }
            if (w.type == T_Q8_0) {
                go("k_gemm_st<Q8_0>", k_gemm_st<true, false, false>, grid(p.M), dim3(kGstThreads), gemm_st_smem(), p, part_stride);
                return ran();
            }
            bool known = false;
            switch (w.type) {
#define X(T) case T: known = gu8_type<T>(); break;
                Q4_TYPES(X)
#undef X
                default: break;
            }
            const int64_t rb = gu8_row_bytes(K);
            const int most = u8buf && N >= u8_min ? (int) std::min<int64_t>((int64_t) u8_room / rb / kGstB * kGstB, 65536 - kGstB) : 0;
            if (known && most > 0) {
                for (int r0 = 0; r0 < p.M; r0 += most) {
                    GemmArgs q = p;
                    q.M = std::min(most, p.M - r0); q.w = u8buf; q.row_bytes = rb; q.y = p.y + r0;
                    const uint8_t * from = p.w + (int64_t) r0 * p.row_bytes;
                    const dim3 ug((unsigned) ((K / 16 + 255) / 256), (unsigned) q.M);
                    switch (w.type) {
#define X(T) case T: if constexpr (gu8_type<T>()) { \
                        go("k_gu8_unpack<" #T ">", k_gu8_unpack<T>, ug, dim3(256), 0, from, p.row_bytes, K, u8buf); \
                        go("k_gemm_st<" #T ">", k_gemm_st<false, Split16<T>::v, W<T>::OFF>, grid(q.M), dim3(kGstThreads), gemm_st_smem(), q, part_stride); } break;
                        Q4_TYPES(X)
#undef X
                        default: break;
                    }
                }
                return ran();
            }
        }
#endif
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
        if (pf_u8 && !grouped && N >= u8_min && gemm_u8_ok(p)) {
            bool known = false;
            switch (w.type) {
#define X(T) case T: known = gu8_type<T>(); break;
                Q4_TYPES(X)
#undef X
                default: break;
            }
            const int64_t rb = gu8_row_bytes(K);
            const int most = u8buf ? (int) std::min<int64_t>((int64_t) u8_room / rb / kGq8B * kGq8B, 65536 - kGq8B) : 0;
            if (known && most > 0) {
                const GemmArgs whole = p;
                for (int r = 0; r < whole.M; r += most) {
                    GemmArgs q = whole;
                    q.M = std::min(most, whole.M - r); q.w = u8buf; q.row_bytes = rb; q.y = whole.y + r;
                    const uint8_t * from = whole.w + (int64_t) r * whole.row_bytes;
                    const dim3 ug((unsigned) ((K / 16 + 255) / 256), (unsigned) q.M), g((unsigned) ((N + kGq8B - 1) / kGq8B), (unsigned) ((q.M + kGq8B - 1) / kGq8B));
                    switch (w.type) {
#define X(T) case T: if constexpr (gu8_type<T>()) { \
                        go("k_gu8_unpack<" #T ">", k_gu8_unpack<T>, ug, dim3(256), 0, from, whole.row_bytes, K, u8buf); \
                        go("k_gemm_u8<" #T ">", k_gemm_u8<Split16<T>::v, W<T>::OFF>, g, dim3(kGq8Threads), gemm_u8_smem(), q); } break;
                        Q4_TYPES(X)
#undef X
                        default: break;
                    }
                }
                return err.empty();
            }
        }
#endif
        if (pf_prof) {                                  // (which products don't run streamed, and why: once each)
            static std::set<std::string> told;
            if (told.insert(what).second) std::fprintf(stderr, "[prefill] %s: type %s, row %lld bytes, address %% 16 = %d, streamed kernel %s\n", what, qtype_info(w.type).name, (long long) w.nb1,
                                                       (int) ((uintptr_t) w.data % 16), pf_q8 ? "on" : "off");
        }
        if (bn == 0) bn = gemm_pick_bn(N, false) == 32 ? 32 : 64;
        const int nct = grouped && pf_grp ? pf_grp->nt : grouped ? std::min(pf_tiles, (N + bn - 1) / bn + m.n_expert) : (N + bn - 1) / bn;
        const dim3 g((unsigned) nct, (unsigned) ((p.M + kGemmBM - 1) / kGemmBM));
        switch (w.type) {
#define X(T) case T: if (pf_tc()) { if (bn == 32) go("k_gemm<" #T ",32,tc>", k_gemm<T, 32, true>, g, dim3(gemm_threads(32)), gemm_smem_bytes(T), p); \
                                      else go("k_gemm<" #T ",64,tc>", k_gemm<T, 64, true>, g, dim3(gemm_threads(64)), gemm_smem_bytes(T), p); break; } \
                     if (bn == 32) go("k_gemm<" #T ",32>", k_gemm<T, 32, false>, g, dim3(gemm_threads(32)), gemm_smem_bytes(T), p); \
                     else go("k_gemm<" #T ",64>", k_gemm<T, 64, false>, g, dim3(gemm_threads(64)), gemm_smem_bytes(T), p); break;
            Q4_TYPES(X) IQ_TYPES(X)
#undef X
            case T_F32: if (bn == 32) go("k_gemm_f<F32,32>", k_gemm_f<T_F32, 32>, g, dim3(kGemmThreads), 0, p); else go("k_gemm_f<F32,64>", k_gemm_f<T_F32, 64>, g, dim3(kGemmThreads), 0, p); break;
            case T_F16: if (bn == 32) go("k_gemm_f<F16,32>", k_gemm_f<T_F16, 32>, g, dim3(kGemmThreads), 0, p); else go("k_gemm_f<F16,64>", k_gemm_f<T_F16, 64>, g, dim3(kGemmThreads), 0, p); break;
            case T_BF16: if (bn == 32) go("k_gemm_f<BF16,32>", k_gemm_f<T_BF16, 32>, g, dim3(kGemmThreads), 0, p); else go("k_gemm_f<BF16,64>", k_gemm_f<T_BF16, 64>, g, dim3(kGemmThreads), 0, p); break;
            default: return fail(std::string(what) + ": weight type " + qtype_info(w.type).name + " isn't read by the prompt kernels");
        }
        return err.empty();
    }
    // A dense product cut in pieces of K when its blocks would leave most of the card idle (a short prompt: 32 blocks for 170 SMs), the pieces
    // added up after. The pieces lie in gp: only where nothing in it is still needed. TIERLM_Q4X_PREFILL_CUT=0: whole rows, as first written
    bool gemm_cut(const Mat & w, const A8g * x, int xs, int K, float * y, int64_t ys, int N, const char * what) {
        static const bool on = !(std::getenv("TIERLM_Q4X_PREFILL_CUT") && std::getenv("TIERLM_Q4X_PREFILL_CUT")[0] == '0');
#if !defined(TLM_HOST_EMU)
        const int M = (int) w.ne1, blocks = ((N + kGstB - 1) / kGstB) * ((M + kGstB - 1) / kGstB);
        int q = 1;
        while (on && !m.d4 && q < 8 && blocks * q * 2 <= sms + sms / 4 && st_cuts(w, N, q * 2) && (size_t) N * M * q * 2 <= pf_gp_room()) q *= 2;
        if (on && pf_q8 && !m.d4 && w.type == T_Q8_0 && w.nb1 % 16 == 0 && (uintptr_t) w.data % 16 == 0)
            while (q < 8 && blocks * q * 2 <= sms + sms / 4 && K % (128 * q * 2) == 0 && (size_t) N * M * q * 2 <= pf_gp_room()) q *= 2;
        if (q > 1) {
            if (!gemm_go(w, x, xs, K, gp, M, N, what, nullptr, nullptr, false, 0, 0, -1, q, (int64_t) N * M)) return false;
            go("k_pf_router_sum", k_pf_router_sum, dim3((unsigned) ((M + 255) / 256), (unsigned) N), dim3(256), 0, (const float *) gp, q, M, N, y, (int) ys);
            return err.empty();
        }
#endif
        (void) on;
        return gemm_go(w, x, xs, K, y, ys, N, what);
    }
    // float rows against the float input, in pieces of K over the whole card (one row alone, the shared gate, kept 32 blocks busy: 12 ms). false: not for it
    bool pf_rows_f(const Mat & w, int rows, float * out, int stride, int n) {
        const int rk = E / kPfRtK;
        if ((w.type != T_F32 && w.type != T_F16 && w.type != T_BF16) || E % kPfRtK || (size_t) rk * rows > (size_t) HC * E) return false;
        const uint8_t * rw = (const uint8_t *) w.data;
        const int64_t rb = (int64_t) w.nb1;
        const int most = pf_gpf ? (int) std::min((size_t) n, pf_gpf / ((size_t) rk * rows) / 32 * 32) : n;      // (columns gp has room for at a time)
        if (most < 1) return false;
        for (int c0 = 0; c0 < n; c0 += most) {
            const int c = std::min(most, n - c0);
            const dim3 rg((unsigned) ((c + 31) / 32), (unsigned) ((rows + 63) / 64), (unsigned) rk);
            const float * const x = hp + (size_t) c0 * E;
            if (w.type == T_F32) go("k_pf_router<F32>", k_pf_router<T_F32>, rg, dim3(256), 0, rw, rb, x, E, rows, c, gp);
            else if (w.type == T_F16) go("k_pf_router<F16>", k_pf_router<T_F16>, rg, dim3(256), 0, rw, rb, x, E, rows, c, gp);
            else go("k_pf_router<BF16>", k_pf_router<T_BF16>, rg, dim3(256), 0, rw, rb, x, E, rows, c, gp);
            go("k_pf_router_sum", k_pf_router_sum, dim3((unsigned) ((rows + 255) / 256), (unsigned) c), dim3(256), 0, (const float *) gp, rk, rows, c, out + (size_t) c0 * stride, stride);
        }
        return true;
    }
    static constexpr int kPfGridRows = 32768;           // rows a launch: a grid's y goes to 65,535, and 8,192 tokens have 65,536 picks
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
    // TIERLM_Q4X_PREFILL_NV4: the RTX 50's own 4-bit products (gemm_nv4.cu), each activation the sum of nv4_terms 4-bit numbers. On (Qwen4 NVFP4, 5090: prompts 7%
    // faster than the f16 kernel, as near word by word or nearer over 49 lengths); 0: the f16 kernel; g: gate and up only; d: down only
    enum { NV_GU = 1, NV_DOWN = 2 };
    // TIERLM_Q4X_NV4_TERMS (2): 1 to 3 (1: faster, about twice as far from word by word). TIERLM_Q4X_NV4_TRIES (1): scales tried for every 16 numbers of a term
    int nv4 = 0, nv4_tries = 1, nv4_terms = 2;
    void nv_did(cudaError_t e, const char * what) { if (e != cudaSuccess) { fail(std::string(what) + ": " + cudaGetErrorString(e)); (void) cudaGetLastError(); } }
    // gate and up's inputs, n rows of E; down's, P rows of silu(gate) x up
    void fp4_in(const float * h, int K, int n, uint16_t * out) {
#if defined(TLM_NV4)
        if (nv4 & NV_GU) { if (err.empty()) nv_did(nv4_quant(stream, pdl, cc_major, h, K, K, n, (uint8_t *) out, nv4_tries, nv4_terms), "nv4_quant"); return; }
#endif
        go("k_pf_f16", k_pf_f16, dim3((unsigned) ((K + 255) / 256), (unsigned) n), dim3(256), 0, h, K, out);
    }
    void fp4_mid(const float * gu, int F, int P, uint16_t * out) {
#if defined(TLM_NV4)
        if (nv4 & NV_DOWN) { if (err.empty()) nv_did(nv4_quant_swiglu(stream, pdl, cc_major, gu, 2 * F, F, P, (uint8_t *) out, nv4_tries, nv4_terms), "nv4_quant_swiglu"); return; }
#endif
        for (int p0 = 0; p0 < P; p0 += kPfGridRows)
            go("k_pf_swiglu_f16", k_pf_swiglu_f16, dim3((unsigned) ((F + 255) / 256), (unsigned) std::min(kPfGridRows, P - p0)), dim3(256), 0, gu + (size_t) p0 * 2 * F, (int64_t) 2 * F, F, out + (size_t) p0 * F);
    }
    // NVFP4 experts on the f16 tensor cores: nt tiles of bn columns; w2: a second matrix beside the first. down: the down matrix (else gate, up)
    // w2 without a y2 (pf_fuse only): gate, up and silu(gate) x up at once, p.y the f16 rows for down
    void fp4_go(int bn, int nt, const GemmArgs & p, const uint16_t * x, int K, const uint8_t * w2, const float * sc2, float * y2, bool down) {
#if defined(TLM_NV4)
        if (nv4 & (down ? NV_DOWN : NV_GU)) {
            Nv4Args a;
            std::memset(&a, 0, sizeof a);
            a.w = p.w; a.w2 = w2; a.row_bytes = p.row_bytes; a.exp_bytes = p.exp_bytes; a.M = p.M; a.K = K; a.x = (const uint8_t *) x; a.x_stride = nv4_row_bytes(K, nv4_terms); a.terms = nv4_terms; a.in_idx = p.in_idx;
            a.y = p.y; a.y2 = y2; a.y_stride = p.y_stride; a.scale = p.scale; a.sc = p.exp_scale; a.sc2 = sc2; a.t_exp = p.t_exp; a.t_p0 = p.t_p0; a.t_n = p.t_n; a.ntiles = p.ntiles;
            if (err.empty()) nv_did(nv4_gemm(stream, pdl, cc_major, bn, nt, a), "nv4_gemm");
            return;
        }
#endif
        (void) down;
        if (pf_fuse) {
            const bool glu = w2 && !y2;
            const int br = glu ? kGf4M / 2 : kGf4M;
            const dim3 gr((unsigned) nt, (unsigned) ((p.M + br - 1) / br), w2 && !glu ? 2u : 1u);
#define X(BN) if (glu) go("k_gemm_fp4<" #BN ", glu>", k_gemm_fp4<BN, GF4_GLU>, gr, dim3(BN * 8), gemm_fp4_smem<BN>(), p, x, K, w2, sc2, y2); \
              else     go("k_gemm_fp4<" #BN ", skip>", k_gemm_fp4<BN, GF4_SKIP>, gr, dim3(BN * 8), gemm_fp4_smem<BN>(), p, x, K, w2, sc2, y2);
            if (bn == 64) { X(64) } else if (bn == 32) { X(32) } else { X(16) }
#undef X
            return;
        }
        const dim3 g((unsigned) nt, (unsigned) ((p.M + kGf4M - 1) / kGf4M), w2 ? 2u : 1u);
        if (bn == 64)      go("k_gemm_fp4<64>", k_gemm_fp4<64>, g, dim3(512), gemm_fp4_smem<64>(), p, x, K, w2, sc2, y2);
        else if (bn == 32) go("k_gemm_fp4<32>", k_gemm_fp4<32>, g, dim3(256), gemm_fp4_smem<32>(), p, x, K, w2, sc2, y2);
        else               go("k_gemm_fp4<16>", k_gemm_fp4<16>, g, dim3(128), gemm_fp4_smem<16>(), p, x, K, w2, sc2, y2);
    }
#endif
    // a stream mixer over all n columns (prefill_hc.cuh). TIERLM_Q4X_PREFILL_WIDE=0: 16 at a time, as first written
    bool pf_wide(const Mixer & mx, bool inject) const {
        static const bool on = !(std::getenv("TIERLM_Q4X_PREFILL_WIDE") && std::getenv("TIERLM_Q4X_PREFILL_WIDE")[0] == '0');
        if (m.plain) return (on || m.sn) && HC == 1 && E <= kPfHcPer * 1024;
        return on && HC * E <= kPfHcPer * 1024 && HC <= kHcMax && E % 32 == 0 && m.hc_rank % 32 == 0 && mx.up.data && (mx.di.data || (mx.down.data && (!inject || mx.inj.data)));
    }
    // TIERLM_Q4X_PREFILL_SUB=n (default 1024): the mixers n columns at a time (512 to 2,048: within 3%, Dec 23)
    int pf_sub() const { static const int v = std::getenv("TIERLM_Q4X_PREFILL_SUB") ? std::max(128, std::atoi(std::getenv("TIERLM_Q4X_PREFILL_SUB")) / 128 * 128) : 1024; return v; }
    // a block output [c][E] not yet added to the streams (with injfp, the shares its mixer gave)
    const float * pf_owed = nullptr;
    void pf_settle(int n) {
#if defined(TLM_HAS_PF16)
        if (pf_owed && pf_bf_on) { go("k_pf_hc16_inject", k_pf_hc16_inject, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, (uint16_t *) Xp, pf_owed, (const float *) injfp, E, HC); pf_owed = nullptr; }
#endif
        if (pf_owed) go("k_pf_inject", k_pf_inject, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, Xp, pf_owed, (const float *) injfp, E, HC);
        pf_owed = nullptr;
    }
#if defined(TLM_HAS_PF16)
    // Can this model's prompts run on BF16 streams? Its inject rows are made here, once. Qwen4's layout: 4 streams of 2,048, every mixer's down and
    // inject rows one Q8_0 matrix, every layer's mixers and n-gram step over all columns at once
    void bf_setup() {
        const int R = m.hc_rank, KH = HC * E;
        auto fits = [&](const Mat & w) { return w.data && w.type == T_Q8_0 && w.nb1 % 16 == 0 && (uintptr_t) w.data % 16 == 0; };
        std::string why;
        if (!err.empty()) why = "an error earlier in the load";       // (nothing is launched then, and that error isn't this path's to clear)
        else if (family || m.plain || m.g4 || m.sn || m.nc || m.nm || m.d4 || m.ink || m.gpo || m.mla || dn_model()) why = "a family it isn't written for";
        else if (HC != 4 || E != 2048 || R < 128 || R % 128 || KH % (128 * 32)) why = "streams of another shape than 4 x 2,048";
        else if (std::getenv("TIERLM_Q4X_PREFILL_EMBED1") && std::getenv("TIERLM_Q4X_PREFILL_EMBED1")[0] == '0') why = "TIERLM_Q4X_PREFILL_EMBED1=0";
        else for (const Layer & L : m.layers) {
            for (const Mixer * mx : {&L.mix_attn, &L.mix_ffn}) {
                const Mat & dm = mx->di.data ? mx->di : mx->down, & im = mx->di.data ? mx->di : mx->inj;
                if (why.empty() && (!pf_wide(*mx, true) || !fits(dm) || (int) dm.ne1 != (mx->di.data ? R + HC : R) || !im.data || (int) im.ne0 != KH || (!mx->di.data && (int) im.ne1 != HC) || !fits(mx->up) || (int) mx->up.ne1 != KH || !mx->norm || (uintptr_t) mx->norm % 16)) {
                    char b[400];
                    std::snprintf(b, sizeof b, "a mixer of another layout than Q8_0 down and up rows (wide %d; down: one matrix %d, type %d, %d rows of %d bytes, address %% 16 = %d; inject: type %d, %d rows of %d bytes, address %% 16 = %d; up: type %d, %d rows of %d bytes, address %% 16 = %d; norm %% 16 = %d)",
                                  (int) pf_wide(*mx, true), mx->di.data ? 1 : 0, (int) dm.type, (int) dm.ne1, (int) dm.nb1, (int) ((uintptr_t) dm.data % 16), (int) im.type, (int) im.ne1, (int) im.nb1, (int) ((uintptr_t) im.data % 16),
                                  (int) mx->up.type, (int) mx->up.ne1, (int) mx->up.nb1, (int) ((uintptr_t) mx->up.data % 16), (int) ((uintptr_t) mx->norm % 16));
                    why = b;
                }
            }
            if (L.ple_key.data && K_ple % 32) why = "n-gram rows that aren't read all at once";
        }
        const size_t wi_bytes = (size_t) 2 * m.n_layer * KH * HC * 2, d_bytes = (size_t) pf_sub() * HC * HC * 4, all = wi_bytes + d_bytes + (size_t) KH * 4;
        if (why.empty() && !r_alloc((void **) &bf_wi, all)) { bf_wi = nullptr; why = "no room on the card for the inject rows"; }
        if (!why.empty()) { std::fprintf(stderr, "engine: prompts: streams as BF16 asked for, not used: %s\n", why.c_str()); return; }
        bf_injd = (float *) ((uint8_t *) bf_wi + wi_bytes); bf_col = bf_injd + (size_t) pf_sub() * HC * HC;
        for (int li = 0; li < m.n_layer; ++li)
            for (int f = 0; f < 2; ++f) {
                const Mixer & mx = f ? m.layers[(size_t) li].mix_ffn : m.layers[(size_t) li].mix_attn;
                const Mat & im = mx.di.data ? mx.di : mx.inj;       // (the inject rows: after the down rows, or a matrix of their own)
                go("k_pf_hc16_wi", k_pf_hc16_wi, dim3((unsigned) ((KH + 255) / 256)), dim3(256), 0, (const uint8_t *) im.data + (mx.di.data ? (int64_t) R * (int64_t) im.nb1 : 0), (int64_t) im.nb1, im.type, (int) qtype_info(im.type).blk, (int) qtype_info(im.type).bytes, KH, HC, bf_wi + (size_t) (2 * li + f) * KH * HC);
            }
        std::string e1;
        if (!err.empty() || !r_sync(stream, e1)) {         // (err was empty when this began: what is cleared here is this path's own)
            std::fprintf(stderr, "engine: prompts: streams as BF16 asked for, not used: %s\n", (err + e1).c_str());
            err.clear();
            std::string e2;
            (void) r_sync(stream, e2);
            r_free(bf_wi);
            bf_wi = nullptr; bf_injd = bf_col = nullptr;
            return;
        }
        pf_bf_on = true;
        std::fprintf(stderr, "engine: prompts: the streams as BF16, the inject rows' products in the mixers' norm (TIERLM_Q4X_PREFILL_BF16; %.1f MB on the card)\n", all / 1e6);
    }
    // the streams made floats again where they lie (column c's 16-bit numbers start at half its floats' place): the upper half of the columns first,
    // whose floats land past every 16-bit number, then the upper half of what is left; column 0 through bf_col
    void bf_widen(int n) {
        const int KH = HC * E;
        const dim3 g1((unsigned) ((KH + 255) / 256), 1u);
        for (int hi = n; hi > 1; ) {
            const int lo = (hi + 1) / 2;
            go("k_pf_hc16_to", k_pf_hc16_to, dim3(g1.x, (unsigned) (hi - lo)), dim3(256), 0, Xp + (size_t) lo * KH, (int64_t) KH, (const uint16_t *) Xp + (size_t) lo * KH, (int64_t) KH, KH);
            hi = lo;
        }
        go("k_pf_hc16_to", k_pf_hc16_to, g1, dim3(256), 0, bf_col, (int64_t) KH, (const uint16_t *) Xp, (int64_t) KH, KH);
        go("k_pf_rows", k_pf_rows, g1, dim3(256), 0, Xp, (int64_t) KH, (const float *) bf_col, (int64_t) KH, KH);
    }
    // pf_mixer_part on BF16 streams. wi: this mixer's inject rows (bf_wi)
    bool pf_mixer16_part(const Mixer & mx, const uint16_t * wi, int c0, int n) {
        const int R = m.hc_rank, KH = HC * E;
        static const bool more = !(std::getenv("TIERLM_Q4X_PREFILL_CUT") && std::getenv("TIERLM_Q4X_PREFILL_CUT")[0] == '0');
        const int parts = more && n <= 256 ? 32 : more && n <= 512 ? 16 : pf_sub() <= 512 ? 16 : pf_sub() <= 1024 ? 8 : 4;
        PfHc16Args a;
        std::memset(&a, 0, sizeof a);
        a.X = (uint16_t *) Xp + (size_t) c0 * KH; a.w = mx.norm; a.rn = xnp; a.xq = xqp;
        if (pf_owed) { a.add = pf_owed + (size_t) c0 * E; a.add_inj = injfp + (size_t) c0 * HC; }
        a.wi = wi; a.injd = bf_injd; a.d = dnp; a.d_stride = R; a.d_parts = parts; a.part_stride = (int64_t) n * R; a.zq = zqp; a.injf = injfp + (size_t) c0 * HC;
        a.E = E; a.HC = HC; a.rank = R; a.s = m.hc_prescaled ? 1.0f : 1.0f / HC; a.eps = m.rms_eps;
        go("k_pf_hc16_norm<1>", k_pf_hc16_norm<1>, dim3((unsigned) HC, (unsigned) n), dim3(256), 0, a);
        pf_fine("mix norm");
        if (!gemm_go(mx.di.data ? mx.di : mx.down, xqp, KH / 32, KH, dnp, R, n, "mixer down", nullptr, nullptr, false, 0, 0, R, parts, (int64_t) n * R)) return false;
        pf_fine("mix down");
        go("k_pf_hc16_z", k_pf_hc16_z, dim3((unsigned) n), dim3(256), 0, a);
        pf_fine("mix z");
        PfHcArgs b;
        std::memset(&b, 0, sizeof b);
        b.X = (float *) a.X; b.w = mx.norm; b.rn = xnp; b.h = hp + (size_t) c0 * E; b.hq = hqp + (size_t) c0 * E / 32; b.E = E; b.HC = HC; b.rank = R; b.s = a.s; b.eps = a.eps;
        GemmArgs u;
        std::memset(&u, 0, sizeof u);
        u.w = (const uint8_t *) mx.up.data; u.row_bytes = (int64_t) mx.up.nb1; u.M = KH; u.K = R; u.x = zqp; u.x_stride = R / 32; u.scale = gemm_scale; u.N = n;
        if (!gemm_q8_ok(u, 1)) return fail("mixer up: not the layout the BF16 streams were set up for");
        const dim3 g((unsigned) ((n + kGq8B - 1) / kGq8B), (unsigned) (E / 32));
        if (pf_q8_runs) go("k_pf_hc_upgate<runs,bf16>", k_pf_hc_upgate<true, true>, g, dim3(kGq8Threads), pf_upgate_smem(true), b, u);
        else go("k_pf_hc_upgate<bf16>", k_pf_hc_upgate<false, true>, g, dim3(kGq8Threads), pf_upgate_smem(false), b, u);
        pf_fine("mix up+gate");
        return err.empty();
    }
#endif
    // one stream: the block output before it added, then the RMS norm alone, into hp and hqp (injfp holds ones, see pf_alloc)
    bool pf_norm(const Mixer & mx, int n) {
        PfHcArgs a;
        std::memset(&a, 0, sizeof a);
        a.X = Xp; a.w = mx.norm; a.rn = xnp; a.xq = hqp; a.h = hp; a.E = E; a.HC = 1; a.eps = m.rms_eps;
        if (pf_owed) { a.add = pf_owed; a.add_inj = injfp; }
        if (E == 2048) go("k_pf_hc_norm1<8>", k_pf_hc_norm1<8>, dim3(1, (unsigned) n), dim3(256), 0, a);
        else if (E == 4096) go("k_pf_hc_norm1<16>", k_pf_hc_norm1<16>, dim3(1, (unsigned) n), dim3(256), 0, a);
        else go("k_pf_hc_norm", k_pf_hc_norm, dim3((unsigned) n), dim3(1024), 0, a);
        go("k_pf_norm_f", k_pf_norm_f, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, a);
        pf_owed = nullptr;
        return err.empty();
    }
    bool pf_mixer(const Mixer & mx, bool inject, int n, int bf_slot = -1) {     // bf_slot: 2 layer + (1: the feed-forward mixer), on BF16 streams
        if (m.plain) return pf_norm(mx, n);
#if defined(TLM_HAS_PF16)
        if (pf_bf_on) {
            if (bf_slot < 0 || !inject) return fail("a mixer the BF16 streams have no rows for");
            if (!bf_mixers++) std::fprintf(stderr, "engine: prompts: the mixers run on BF16 streams (%d tokens, %d at a time)\n", n, std::min(n, pf_sub()));
            for (int c0 = 0; c0 < n; c0 += pf_sub())
                if (!pf_mixer16_part(mx, bf_wi + (size_t) bf_slot * HC * E * HC, c0, std::min(pf_sub(), n - c0))) return false;
            pf_owed = nullptr;
            return true;
        }
#endif
        (void) bf_slot;
        for (int c0 = 0; c0 < n; c0 += pf_sub())
            if (!pf_mixer_part(mx, inject, c0, std::min(pf_sub(), n - c0))) return false;
        pf_owed = nullptr;
        return true;
    }
    bool pf_mixer_part(const Mixer & mx, bool inject, int c0, int n) {
        const int R = m.hc_rank, KH = HC * E;
        PfHcArgs a;
        std::memset(&a, 0, sizeof a);
        a.X = Xp + (size_t) c0 * KH; a.w = mx.norm; a.rn = xnp; a.xq = xqp; if (pf_owed) { a.add = pf_owed + (size_t) c0 * E; a.add_inj = injfp + (size_t) c0 * HC; } a.d = dnp; a.d_stride = R + HC; a.zq = zqp; a.g = gp; a.h = hp + (size_t) c0 * E; a.hq = hqp + (size_t) c0 * E / 32;
        a.injf = inject ? injfp + (size_t) c0 * HC : nullptr;
        a.E = E; a.HC = HC; a.rank = R; a.s = m.hc_prescaled ? 1.0f : 1.0f / HC; a.eps = m.rms_eps;
        auto fits = [&](const Mat & w) { return w.type == T_Q8_0 && w.nb1 % 16 == 0 && (uintptr_t) w.data % 16 == 0; };
        auto cuts = [&](const Mat & w, int parts) { return pf_st_cut ? st_cuts(w, n, parts) : pf_q8 && fits(w); };
        const Mat & dm = mx.di.data ? mx.di : mx.down;
        // (more pieces for fewer columns, so the blocks fill the card; they lie n columns apart, so dnp's room is the same)
        static const bool more = !(std::getenv("TIERLM_Q4X_PREFILL_CUT") && std::getenv("TIERLM_Q4X_PREFILL_CUT")[0] == '0');
        const int want = more && n <= 256 ? 32 : more && n <= 512 ? 16 : pf_sub() <= 512 ? 16 : pf_sub() <= 1024 ? 8 : 4;
        const bool cut = cuts(dm, want) && KH % (128 * want) == 0;
        const int parts = cut ? want : 1;
        const int64_t ps = (int64_t) n * (R + HC);
        a.d_parts = parts; a.part_stride = ps;
        // TIERLM_Q4X_PREFILL_NORM1=0: a whole token's copies in one block, as first written
        static const bool norm1 = !(std::getenv("TIERLM_Q4X_PREFILL_NORM1") && std::getenv("TIERLM_Q4X_PREFILL_NORM1")[0] == '0');
        if (norm1 && E == 2048) go("k_pf_hc_norm1<8>", k_pf_hc_norm1<8>, dim3((unsigned) HC, (unsigned) n), dim3(256), 0, a);
        else if (norm1 && E == 1024) go("k_pf_hc_norm1<4>", k_pf_hc_norm1<4>, dim3((unsigned) HC, (unsigned) n), dim3(256), 0, a);
        else go("k_pf_hc_norm", k_pf_hc_norm, dim3((unsigned) n), dim3(1024), 0, a);
        pf_fine("mix norm");
        if (!gemm_go(dm, xqp, KH / 32, KH, dnp, R + HC, n, "mixer down", nullptr, nullptr, false, 0, 0, inject && mx.di.data ? R + HC : R, parts, ps)) return false;
        if (inject && !mx.di.data) {
            // (inject rows of another kind than the down rows, floats beside Q8_0 in Qwen3.8-Flash-Next UD-IQ3_XXS: only Q8_0 rows can be cut, so these whole)
            const bool whole = parts > 1 && !cuts(mx.inj, parts);
            a.inj_whole = whole;
            if (!gemm_go(mx.inj, xqp, KH / 32, KH, dnp + R, R + HC, n, "mixer inject", nullptr, nullptr, false, 0, 0, HC, whole ? 1 : parts, whole ? 0 : ps)) return false;
        }
        pf_fine("mix down");
        go("k_pf_hc_z", k_pf_hc_z, dim3((unsigned) n), dim3(256), 0, a);
        pf_fine("mix z");
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
        if (pf_upgate && HC == 4 && E % 32 == 0 && fits(mx.up) && (int) mx.up.ne1 == KH) {
            GemmArgs u;
            std::memset(&u, 0, sizeof u);
            u.w = (const uint8_t *) mx.up.data; u.row_bytes = (int64_t) mx.up.nb1; u.M = KH; u.K = R; u.x = zqp; u.x_stride = R / 32; u.scale = gemm_scale; u.N = n;
            if (gemm_q8_ok(u, 1)) {                     // (a rank that isn't a multiple of 128, Flash-Next's: the two kernels below)
                static bool told = false;
                if (!told) { told = true; std::fprintf(stderr, "engine: prompts: the mixers' up product and gate in one kernel\n"); }
                const dim3 g((unsigned) ((n + kGq8B - 1) / kGq8B), (unsigned) (E / 32));
                if (pf_q8_runs) go("k_pf_hc_upgate<runs>", k_pf_hc_upgate<true>, g, dim3(kGq8Threads), pf_upgate_smem(true), a, u);
                else go("k_pf_hc_upgate", k_pf_hc_upgate<false>, g, dim3(kGq8Threads), pf_upgate_smem(false), a, u);
                pf_fine("mix up+gate");
                return err.empty();
            }
        }
#endif
        if (!gemm_go(mx.up, zqp, R / 32, R, gp, KH, n, "mixer up")) return false;
        pf_fine("mix up");
        go("k_pf_hc_gate", k_pf_hc_gate, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, a);
        pf_fine("mix gate");
        return err.empty();
    }
    // why a prompt can't be read at once here (empty: it can)
    // Prompts of a file with IQ1 to IQ3 or Q2_0 experts at once too, since Dec 27 (checked with Qwen4 UD-IQ3_XXS: 5080-2026-12-27-iq3-prompts).
    // TIERLM_Q4X_PREFILL_IQ=0: 16 at a time; load.cpp's reader_refuses reads the same switch
    static bool pf_iq_on() { static const bool on = !(std::getenv("TIERLM_Q4X_PREFILL_IQ") && std::getenv("TIERLM_Q4X_PREFILL_IQ")[0] == '0'); return on; }
    std::string pf_refuse(int n, int pos0, int n_logits) const {
        if (family) return "family mode";
        if (m.nc) return nc_pf_refuse(n, pos0, n_logits);
        if (m.d4) return d4_pf_refuse(n, n_logits);
        if (m.nm) return nm_pf_refuse(n, n_logits);
        if (m.ink) return ink_pf_refuse(n, n_logits);
        if (m.gpo) return "a family whose prompts are read 16 tokens at a time";
        if (m.g4) { const std::string why = g4_pf_refuse(); if (!why.empty()) return why; if (!pf_wide(m.out, false)) return "a wider stream than the reader takes"; }
        if (dn_model() && !pf_ram_on()) return "feed-forward parts in RAM (TIERLM_Q4X_PREFILL_RAM=0)";
        if (pf_none) return "no room on the card for the prompt reader's memory";
        if (!ramx.empty() && !dn_model() && (!pf_ram_on() || (!o.ram_expert && !o.ram_fetch))) return !pf_ram_on() ? "experts in RAM (TIERLM_Q4X_PREFILL_RAM=0)" : "experts in RAM the engine can't copy itself";
        if (!ramx.empty() && !pf_mem) return "the prompt reader's memory wasn't made with the engine";
        if (rope_n) return "positions after a picture";
        if (n_logits > 16 || n_logits > n - (n - 1) / 16 * 16) return "logits of more tokens than the last 16 wanted";
        if (!m.mla && (nh % nkv || nh / nkv > 64)) return "more than 64 query heads a key head";
        static const bool sparse_on = !(std::getenv("TIERLM_Q4X_PREFILL_SPARSE") && std::getenv("TIERLM_Q4X_PREFILL_SPARSE")[0] == '0');   // (=0: past the budget, 16 tokens at a time)
        if (m.n_qsa > 0 && pos0 + n > m.qsa_budget && !sparse_on) return "past QSA's budget (TIERLM_Q4X_PREFILL_SPARSE=0)";
        for (const Layer & L : m.layers) {
            if (L.kind == DELTANET && !L.qkvz.data && !L.qkv.data) return "DeltaNet without its projections";
            if (L.sc_gu && !L.gate_up.data) return "joined scales on split experts";
            if (!pf_iq_on() && (iq_type((L.gate_up.data ? L.gate_up : L.gate).type) || iq_type(L.down.type))) return "IQ1 to IQ3 or Q2_0 experts";
        }
        return "";
    }
    // a prompt's inputs, and the streams' first values
    void pf_inputs(int n, int pos0) {
        const int nch = (n + 15) / 16;
        // inputs: the embedding rows and n-gram rows, the positions, a Step per 16 columns
        for (int k = 0; k < nch; ++k) {
            Step & s = h_pfst[k];
            const int w = n - 16 * k < 16 ? n - 16 * k : 16;
            s.n = w; s.pos0 = pos0 + 16 * k; s.undo = 0; s.n_keep = w;
            for (int c = 0; c < WMAX; ++c) s.pos[c] = s.pos0 + (c < w ? c : w - 1);
        }
        for (const PfSegAt & g : pfs) for (int c = 0; c < g.n; ++c) h_pos[g.c0 + c] = g.pos0 + c;
        copy(pfst, h_pfst, sizeof(Step) * nch, H2D);
        copy(posp, h_pos, (size_t) n * 4, H2D);
        if (pf_by_id) copy(ptok, h_pf, (size_t) n * 4, H2D);
        else copy(embp, h_pf, (size_t) n * E * 4, H2D);
        if (K_ple > 0) copy(plep, h_pf + (size_t) n * E, (size_t) n * K_ple * 4, H2D);
        // the streams' first values, every token in one launch (TIERLM_Q4X_PREFILL_EMBED1=0: 16 a launch)
        static const bool embed1 = !(std::getenv("TIERLM_Q4X_PREFILL_EMBED1") && std::getenv("TIERLM_Q4X_PREFILL_EMBED1")[0] == '0');
        for (int k = 0; k < (embed1 ? 1 : nch); ++k) {
            pf_chunk(k);
            EmbedP ep;
            std::memset(&ep, 0, sizeof ep);
            ep.X = X; ep.E = E; ep.HC = HC; ep.st = cur; ep.scale = 1.0f; ep.rows = embp + (size_t) k * 16 * E;
            if (pf_by_id) {
                const Mat & te = m.tok_embd;
                ep.rows = nullptr; ep.scale = m.embd_scale; ep.tok = ptok + (size_t) k * 16; ep.table = (const uint8_t *) te.data; ep.type = te.type; ep.row_bytes = (int64_t) te.nb1;
                ep.blk = qtype_info(te.type).blk; ep.bbytes = qtype_info(te.type).bytes;
            }
#if defined(TLM_HAS_PF16)
            if (pf_bf_on && !m.plain) {                 // (BF16 streams: the rows into hp, free until the first mixer, then every copy from there)
                ep.X = hp; ep.HC = 1;
                go("k_pf_embed", k_pf_embed, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, ep, n);
                go("k_pf_hc16_spread", k_pf_hc16_spread, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, (uint16_t *) Xp, (const float *) hp, E, HC);
            } else
#endif
            if (embed1) go("k_pf_embed", k_pf_embed, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, ep, n);
            else go("k_embed", k_embed, dim3((E + 255) / 256, 16), dim3(256), 0, ep);
        }
        pf_base();
    }
    // can this model's sparse attention be worked out a whole piece at a time? (its shape; a layer's own memory is looked at in pf_sparse)
    bool pf_u_can() const {
#if !defined(TLM_HOST_EMU)
        if (!(pf_att_u || pf_ast) || m.n_qsa <= 0 || m.nc || m.nm || m.mla || m.d4 || m.ink || nkv < 1 || nh % nkv || (hd != 128 && hd != 256)) return false;
        const int G = nh / nkv;
        if (G > 64 || 64 / G > 8 || m.qsa_heads != 4 || m.qsa_dim != 128 || m.qsa_budget % 4 || pf_uni_smem(G, m.qsa_budget / 4) > 47 * 1024 || (m.kv_type != KV_F16 && m.kv_type != KV_Q8_0)) return false;
        for (const Layer & L : m.layers) if (L.qsa_ratio && L.qsa_ratio != 4) return false;
        return true;
#else
        return false;
#endif
    }
#if !defined(TLM_HOST_EMU)
    // the whole piece at once: scores (as many tokens as the step's score memory holds), each token's blocks, 8 tokens' lists joined, attention over them
    bool pf_sparse_u(const Layer & L, int n, int pos0, const AttnPrepArgs & ap) {
        const int D = m.qsa_dim, QH = m.qsa_heads, aw = nh * hd, G = nh / nkv, QT = 64 / G, R = L.qsa_ratio, tb = m.qsa_budget / R;
        PfQsaArgs a;
        std::memset(&a, 0, sizeof a);
        a.kc = (const uint16_t *) L.kc; a.iq = iqbufp; a.iq_stride = QH * D; a.score = score; a.sel = pfsel; a.sel_stride = tb; a.info = pfinfo;
        a.pos = ap.pos; a.heads = QH; a.D = D; a.R = R; a.top = tb; a.G = G; a.uni = pfuni; a.uni_stride = pf_uni_stride(G, tb);
        for (int c0 = 0; c0 < n;) {
            // (a row of scores is as long as the window's last token needs; the window is cut again until both agree)
            int w = n - c0;
            for (;;) {
                const int64_t row = ((int64_t) (pos0 + c0 + w) / R + 63) / 64 * 64, fit = (int64_t) WMAX * ss / row / 16 * 16;
                if (w <= fit || w <= 16) { a.score_stride = row; break; }
                w = (int) std::max<int64_t>(16, fit);
            }
            PfQsaArgs b = a;
            b.iq += (size_t) c0 * a.iq_stride; b.sel += (size_t) c0 * tb; b.info += 2 * (size_t) c0; b.pos += c0; b.N = w;
            const int groups = (w + 15) / 16, stages = (int) ((a.score_stride + kQstB - 1) / kQstB);
            const int cut = std::max(1, std::min((3 * sms + groups - 1) / groups, stages));
            if (pf_ast) go("k_pf_qsa_score_st", k_pf_qsa_score_st, dim3((unsigned) cut, (unsigned) groups), dim3(128), pf_qsa_score_st_smem(), b);
#if defined(TLM_HAS_ATTN_R)
            else go("k_pf_qsa_score", k_pf_qsa_score, dim3((unsigned) cut, (unsigned) groups), dim3(128), pf_qsa_score_smem(), b);
#endif
            unsigned sel_t = 1024;                          // (threads a token)
            if (pf_at2 || pf_ast) { const int k = a.score_stride < at2_t1 ? 0 : a.score_stride < at2_t2 ? 1 : 2; sel_t = 256u << k; ++at2_n[k]; }
            go("k_pf_qsa_select", k_pf_qsa_select, dim3((unsigned) w), dim3(sel_t), 0, b);
            c0 += w;
        }
        pf_fine("qsa choice");
        a.N = n;
        go("k_pf_qsa_union", k_pf_qsa_union, dim3((unsigned) ((n + QT - 1) / QT)), dim3(256), pf_uni_smem(G, tb), a);
        pf_fine("qsa union");
        UniAttArgs u;
        std::memset(&u, 0, sizeof u);
        PfAttArgs & pa = u.a;
        pa.q = qbufp; pa.q_stride = aw; pa.k_cache = ap.k_cache; pa.v_cache = ap.v_cache; pa.k_cell = ap.k_cell; pa.v_cell = ap.v_cell;
        pa.qg = qgp; pa.qg_stride = 2 * aw; pa.oq = oqp; pa.oq_stride = aw / 32; pa.n_head = nh; pa.n_kv = nkv; pa.N = n;
        pa.scale = m.kq_scale > 0 ? m.kq_scale : 1.0f / std::sqrt((float) hd); pa.pos = ap.pos;
        u.uni = pfuni; u.uni_stride = a.uni_stride; u.cells = pos0 + n;
        const dim3 g((unsigned) ((n + QT - 1) / QT), (unsigned) nkv);
        if (pf_ast) { att_st_go<true>(g, u); return err.empty(); }
#if defined(TLM_HAS_ATTN_R)
#if defined(TLM_Q4X_ATTN2)
        if (pf_at2 && hd == 256 && m.kv_type == KV_F16) { go("k_attn_u<256,f16,2^x>", k_attn_u<256, KV_F16, 1>, g, dim3(128), attn_u_smem(256), u); ++at2_n[3]; }
        else
#endif
        if (hd == 256 && m.kv_type == KV_F16) go("k_attn_u<256,f16>", k_attn_u<256, KV_F16>, g, dim3(128), attn_u_smem(256), u);
        else if (hd == 256) go("k_attn_u<256,q8_0>", k_attn_u<256, KV_Q8_0>, g, dim3(128), attn_u_smem(256), u);
        else if (m.kv_type == KV_F16) go("k_attn_u<128,f16>", k_attn_u<128, KV_F16>, g, dim3(128), attn_u_smem(128), u);
        else go("k_attn_u<128,q8_0>", k_attn_u<128, KV_Q8_0>, g, dim3(128), attn_u_smem(128), u);
#endif
        return err.empty();
    }
    // attn_st.cuh's attention for this model's heads and context memory (f16 or q8_0, 128 or 256)
    template <bool SP> void att_st_go(const dim3 & g, const UniAttArgs & u) {
        static bool told = false;
        if (hd == 256 && m.kv_type == KV_F16) go("k_attn_st<256,f16>", k_attn_st<256, KV_F16, SP>, g, dim3(kAstThreads), attn_st_smem(256), u);
        else if (hd == 256) go("k_attn_st<256,q8_0>", k_attn_st<256, KV_Q8_0, SP>, g, dim3(kAstThreads), attn_st_smem(256), u);
        else if (m.kv_type == KV_F16) go("k_attn_st<128,f16>", k_attn_st<128, KV_F16, SP>, g, dim3(kAstThreads), attn_st_smem(128), u);
        else go("k_attn_st<128,q8_0>", k_attn_st<128, KV_Q8_0, SP>, g, dim3(kAstThreads), attn_st_smem(128), u);
        if (!told) { told = true; std::fprintf(stderr, "engine: prompts: attention on the matrix units has run (%s)\n", SP ? "sparse" : "dense"); }
    }
#if defined(TLM_Q4X_ATTN2)
    // TIERLM_Q4X_PREFILL_ATTN2=2: the indexer's query and key rows against every token on the f16 tensor cores, as the router's (k_gemm_h16): the rows as
    // f16 in one block (act16p: queries, then keys), the input rounded to f16 (h16p), K in 4 pieces (gp), the pieces added into iqp and ikp.
    // false: not for this layer (the float kernel then)
    bool pf_idx16(const Layer & L, int n) {
        const int D = m.qsa_dim, QD = m.qsa_heads * D, M = QD + D;
        auto f32 = [&](const Mat & w, int rows) { return w.data && (w.type == T_F32 || w.type == T_F16 || w.type == T_BF16) && (int) w.ne0 == E && (int) w.ne1 == rows; };
        auto to16 = [&](const Mat & w, int rows, uint16_t * out) {
            const dim3 g((unsigned) ((E + 255) / 256), (unsigned) rows);
            if (w.type == T_F32) go("k_pf_w16<F32>", k_pf_w16<T_F32>, g, dim3(256), 0, (const uint8_t *) w.data, (int64_t) w.nb1, E, out);
            else if (w.type == T_F16) go("k_pf_w16<F16>", k_pf_w16<T_F16>, g, dim3(256), 0, (const uint8_t *) w.data, (int64_t) w.nb1, E, out);
            else go("k_pf_w16<BF16>", k_pf_w16<T_BF16>, g, dim3(256), 0, (const uint8_t *) w.data, (int64_t) w.nb1, E, out);
        };
        if (pf_at2 < 2) return false;
        const int most = (int) std::min((size_t) n, pf_gp_room() / ((size_t) 4 * M) / 64 * 64);     // (columns gp has room for at a time)
        if (!pf_fp4 || !f32(L.idx_q, QD) || !f32(L.idx_k, D) || E % 256 || (size_t) M * E > (size_t) pf_pairs * m.n_ff_exp || most < 1) {
            static bool told = false;                       // (once: why the float kernel still runs)
            if (!told) std::fprintf(stderr, "engine: sparse attention in prompts: the indexer in f16 not used: its rows are %s, %d and %d of %lld bytes (float, f16 or BF16 rows of %d numbers wanted), room for %zu of %zu numbers, %d columns at a time\n",
                                    qtype_info(L.idx_q.type).name, (int) L.idx_q.ne1, (int) L.idx_k.ne1, (long long) L.idx_q.nb1, E, (size_t) pf_pairs * m.n_ff_exp, (size_t) M * E, most);
            told = true;
            return false;
        }
        const dim3 fg((unsigned) ((E + 255) / 256), (unsigned) n);
        go("k_pf_f16", k_pf_f16, fg, dim3(256), 0, (const float *) hp, E, h16p);
        to16(L.idx_q, QD, act16p);
        to16(L.idx_k, D, act16p + (size_t) QD * E);
        for (int c0 = 0; c0 < n; c0 += most) {
            const int c = std::min(most, n - c0);
            go("k_gemm_h16", k_gemm_h16, dim3((unsigned) ((c + 63) / 64), (unsigned) ((M + 63) / 64), 4), dim3(256), 0, (const uint16_t *) act16p, (const uint16_t *) h16p + (size_t) c0 * E, E, M, c, gp);
            go("k_pf_pieces_sum", k_pf_pieces_sum, dim3((unsigned) ((QD + 255) / 256), (unsigned) c), dim3(256), 0, (const float *) gp, 4, M, c, 0, QD, iqp + (size_t) c0 * QD, (int64_t) QD);
            go("k_pf_pieces_sum", k_pf_pieces_sum, dim3((unsigned) ((D + 255) / 256), (unsigned) c), dim3(256), 0, (const float *) gp, 4, M, c, QD, D, ikp + (size_t) c0 * D, (int64_t) D);
        }
        ++at2_n[5];
        return true;
    }
#endif
    // TIERLM_Q4X_PF_SPARSE_CHECK=1 (tests): the old way after the new one, and how far apart their choices and outputs are
    bool pf_sparse_check(const Layer & L, int n, int pos0, const AttnPrepArgs & ap) {
        const int G = nh / nkv, QT = 64 / G, tb = m.qsa_budget / L.qsa_ratio, aw = nh * hd, tiles = (n + QT - 1) / QT;
        const size_t us = (size_t) pf_uni_stride(G, tb);
        std::vector<int> sn((size_t) n * tb), in((size_t) n * 2), un((size_t) tiles * us), so((size_t) n * tb), io((size_t) n * 2);
        std::vector<A8g> on((size_t) n * aw / 32), oo(on.size());
        std::string e1;
        r_copy(sn.data(), pfsel, sn.size() * 4, D2H, stream); r_copy(in.data(), pfinfo, in.size() * 4, D2H, stream);
        r_copy(un.data(), pfuni, un.size() * 4, D2H, stream); r_copy(on.data(), oqp, on.size() * sizeof(A8g), D2H, stream);
        if (!r_sync(stream, e1)) return fail(e1);
        pf_chk_sel = so.data(); pf_chk_info = io.data();
        const bool ok = pf_sparse_16(L, n, ap);
        pf_chk_sel = pf_chk_info = nullptr;
        r_copy(oo.data(), oqp, oo.size() * sizeof(A8g), D2H, stream);
        if (!ok || !r_sync(stream, e1)) return ok ? fail(e1) : false;
        long long diff = 0, toks = 0, bad = 0, sum = 0;
        int most = 0, big = 0;
        for (int c = 0; c < n; ++c) {
            bad += in[2 * c] != io[2 * c] || in[2 * c + 1] != io[2 * c + 1];
            if (!io[2 * c]) continue;
            std::vector<int> x;
            std::set_difference(&sn[(size_t) c * tb], &sn[(size_t) c * tb] + tb, &so[(size_t) c * tb], &so[(size_t) c * tb] + tb, std::back_inserter(x));
            diff += (long long) x.size(); toks += !x.empty();
        }
        // the joined lists hold each token's own list, once each?
        for (int t = 0; t < tiles; ++t) {
            const int * u = &un[(size_t) t * us];
            sum += u[0]; most = std::max(most, u[0]); big += u[0] > 2048;
            for (int k = 0; k < QT && t * QT + k < n; ++k) {
                const int c = t * QT + k, pos = pos0 + c, nb = (pos + 1) / 4;
                std::vector<int> x, y;
                for (int i = 0; i < u[0]; ++i) if (u[4 + i] >> k & 1) x.push_back(u[4 + i] >> 8);
                std::sort(x.begin(), x.end());
                if (in[2 * c]) y.assign(&sn[(size_t) c * tb], &sn[(size_t) c * tb] + tb); else for (int i = 0; i < nb; ++i) y.push_back(i);
                if ((pos + 1) % 4) y.push_back(nb);
                bad += x != y;
            }
        }
        double num = 0, den = 0, worst = 0;
        for (int c = 0; c < n; ++c) {
            double a = 0, b = 0;
            for (int i = 0; i < aw; ++i) {
                const A8g & x = on[(size_t) c * aw / 32 + i / 32], & y = oo[(size_t) c * aw / 32 + i / 32];
                const double p = x.d * x.q[i % 32], q = y.d * y.q[i % 32];
                a += (p - q) * (p - q); b += q * q;
            }
            num += a; den += b; worst = std::max(worst, std::sqrt(a / (b > 0 ? b : 1)));
        }
        std::fprintf(stderr, "[sparse check] %d tokens from %d: %lld wrong lists, %lld tokens chose otherwise (%lld blocks), joined %lld a tile (most %d, %d of %d past 2048), output off by %.5f (worst token %.5f)\n",
                     n, pos0, bad, toks, diff, sum / tiles, most, big, tiles, std::sqrt(num / (den > 0 ? den : 1)), worst);
        return true;
    }
#endif
    int * pf_chk_sel = nullptr, * pf_chk_info = nullptr;
    bool pf_sparse(const Layer & L, int n, int pos0, const AttnPrepArgs & ap) {
        go("k_pf_qsa_q", k_pf_qsa_q, dim3((unsigned) m.qsa_heads, (unsigned) n), dim3(hd), 0, ap);
#if !defined(TLM_HOST_EMU)
        const auto even = [](const void * p) { return (uintptr_t) p % 16 == 0; };
        if (pfuni && !L.kv_host && even(L.kc) && even(ap.k_cache) && even(ap.v_cache) && ap.k_cell % 16 == 0 && ap.v_cell % 16 == 0) {
            if (!pf_sparse_u(L, n, pos0, ap)) return false;
            static const bool check = std::getenv("TIERLM_Q4X_PF_SPARSE_CHECK") && std::getenv("TIERLM_Q4X_PF_SPARSE_CHECK")[0] == '1';
            return !check || pf_sparse_check(L, n, pos0, ap);
        }
#endif
        return pf_sparse_16(L, n, ap);
    }
    // Attention past QSA's budget the old way: the reply step's own kernels (block scores, the best blocks, attention over them), 16 columns at a time over the
    // prompt's queries. Every column's keys and block keys are in the cache by now; a column looks only at blocks that end at or before it.
    bool pf_sparse_16(const Layer & L, int n, const AttnPrepArgs & ap) {
        const int D = m.qsa_dim, QH = m.qsa_heads, aw = nh * hd;
        for (int k = 0; k * 16 < n; ++k) {
            const Step * sk = pfst + k;
            const int W = std::min(16, n - 16 * k);
            const size_t at0 = (size_t) k * 16;
            QsaArgs qp;
            std::memset(&qp, 0, sizeof qp);
            qp.kc = (const uint16_t *) L.kc; qp.iq = iqbufp + at0 * QH * D; qp.iq_stride = QH * D; qp.score = score; qp.score_stride = ss;
            qp.sel = qsel; qp.sel_stride = top; qp.info = qinfo; qp.heads = QH; qp.D = D; qp.R = L.qsa_ratio; qp.top = m.qsa_budget / L.qsa_ratio;
            qp.pos = sk->pos; qp.n_dev = &sk->n;
            go("k_qsa_score", k_qsa_score, dim3(2 * sms), dim3(256), qsa_score_smem(QH, D), qp);
            go("k_qsa_select", k_qsa_select, dim3((unsigned) W), dim3(1024), 0, qp);
            if (pf_chk_sel) {
                const int tb = qp.top;
                std::string e1;
                for (int c = 0; c < W; ++c) r_copy(pf_chk_sel + (at0 + c) * tb, qsel + (size_t) c * top, (size_t) tb * 4, D2H, stream);
                r_copy(pf_chk_info + 2 * at0, qinfo, (size_t) W * 8, D2H, stream);
                if (!r_sync(stream, e1)) return fail(e1);
            }
            AttArgs at;
            std::memset(&at, 0, sizeof at);
            at.q = qbufp + at0 * aw; at.q_stride = aw; at.k_cache = ap.k_cache; at.v_cache = ap.v_cache; at.k_cell = ap.k_cell; at.v_cell = ap.v_cell;
            at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_kv = nkv;
            at.scale = m.kq_scale > 0 ? m.kq_scale : 1.0f / std::sqrt((float) hd); at.R = L.qsa_ratio; at.pos = sk->pos; at.n_dev = &sk->n;
            at.split = att_split; at.min_chunk = att_split != kAttSplit ? 64 : 0;
            at.sel = qsel; at.sel_stride = top; at.info = qinfo;
            switch (m.kv_type) {
#define X(KV, NM) case KV: if (attn_w_for(nh / nkv, KV, hd, W) && hd == 256) { if (nh / nkv <= 4) go("k_attn_w<256,4," NM ">", k_attn_w<256, KV, 4>, dim3(nkv, att_split, W), dim3(256), 0, at); else go("k_attn_w<256,8," NM ">", k_attn_w<256, KV, 8>, dim3(nkv, att_split, W), dim3(256), 0, at); } \
                           else if (attn_w_for(nh / nkv, KV, hd, W) && hd == 128) { if (nh / nkv <= 4) go("k_attn_w<128,4," NM ">", k_attn_w<128, KV, 4>, dim3(nkv, att_split, W), dim3(256), 0, at); else go("k_attn_w<128,8," NM ">", k_attn_w<128, KV, 8>, dim3(nkv, att_split, W), dim3(256), 0, at); } \
                           else if (hd == 256) go("k_attn<256," NM ">", k_attn<256, KV>, dim3(nkv, att_split, W), dim3(256), 0, at); \
                           else if (hd == 64) go("k_attn<64," NM ">", k_attn<64, KV>, dim3(nkv, att_split, W), dim3(256), 0, at); \
                           else           go("k_attn<128," NM ">", k_attn<128, KV>, dim3(nkv, att_split, W), dim3(256), 0, at); break;
                KV_TYPES(X)
#undef X
                default: return fail("a context memory of a type the engine doesn't have");
            }
            AttCombArgs cp;
            std::memset(&cp, 0, sizeof cp);
            cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.qg = qgp + at0 * 2 * aw; cp.qg_stride = 2 * aw;
            cp.oq = oqp + at0 * (aw / 32); cp.oq_stride = aw / 32; cp.n_head = nh; cp.hd = hd; cp.n_dev = &sk->n; cp.split = att_split;
            go("k_attn_comb", k_attn_comb, dim3(nh, W), dim3(hd), 0, cp);
        }
        return err.empty();
    }
    // ---- the conversations of a prompt pass, one after another in its columns (one, but for prefill_shared) ----
    struct PfSegAt { int seq, c0, n, pos0; };
    std::vector<PfSegAt> pfs, pf_segs;
    struct SegLayer {                               // a layer's memories at a conversation's, for the launches made while it lives
        Impl & e; int li, s;
        SegLayer(Impl & e_, int li_, int s_) : e(e_), li(li_), s(s_) { if (s) e.layer_shift(e.m.layers[(size_t) li], s); }
        ~SegLayer() { if (s) e.layer_shift(e.m.layers[(size_t) li], -s); }
        SegLayer(const SegLayer &) = delete;
        SegLayer & operator=(const SegLayer &) = delete;
    };
    // the convolution before a linear-attention memory, and its state after it: projp [n][ps] -> cvp [n][CD]
    void pf_conv(int li, int ps) {
        const Layer & L = m.layers[(size_t) li];
        for (const PfSegAt & g : pfs) {
            const SegLayer on(*this, li, g.seq);
            const float * const raw = projp + (size_t) g.c0 * ps;
            go("k_pf_gdn_conv", k_pf_gdn_conv, dim3((unsigned) ((CD + 255) / 256), (unsigned) ((g.n + 63) / 64)), dim3(256), 0, raw, (int64_t) ps, g.n, CD,
               m.ssm_conv, L.conv_w, (const float *) L.conv_state, cvp + (size_t) g.c0 * CD, (int64_t) CD);
            go("k_pf_gdn_conv_state", k_pf_gdn_conv_state, dim3((unsigned) ((CD + 255) / 256)), dim3(256), 0, L.conv_state, raw, (int64_t) ps, g.n, CD, m.ssm_conv);
        }
    }
    // the chunks of a DeltaNet memory in order: on the tensor cores where they take it, else by threads
    void pf_gdn_scan(const PfGdnArgs & s) {
#if defined(TLM_HAS_GDN_TC)
        if (pf_gdn_tc && gdn_tc_ok(s)) {
            const int rb = gdn_tc_rows(Hv, sms);
            const dim3 g((unsigned) Hv, (unsigned) (S / rb)), b((unsigned) (4 * rb));
            if (pf_gdn_tc == 2) go("k_pf_gdn_scan_tc<f16>", k_pf_gdn_scan_tc<false>, g, b, gdn_tc_smem(rb), s);
            else go("k_pf_gdn_scan_tc", k_pf_gdn_scan_tc<true>, g, b, gdn_tc_smem(rb), s);
            return;
        }
#endif
        go("k_pf_gdn_scan", k_pf_gdn_scan, dim3((unsigned) Hv, (unsigned) (S / 32)), dim3(128), 0, s);
    }
    // TIERLM_Q4X_PREFILL_GDN2: a DeltaNet layer of a prompt by prefill_gdn2.cuh's three kernels, projp [n][ps] and bap -> oqp. Its packets lie in cvp (which
    // holds no convolution output on this path), its records in ctlp; each segment's from their start, as the segments run one after another.
    // false: not for this layer (it says why once), and nothing was launched: the old kernels run
    bool pf_gdn2_layer(int li, int n, int ps) {
#if defined(TLM_HAS_GDN2)
        if (!pf_gdn2) return false;
        const Layer & L = m.layers[(size_t) li];
        const size_t qk_room = (size_t) pf_max * CD * 4, ctl_room = (size_t) Hv * ((pf_max + kPfGdnC - 1) / kPfGdnC) * kPfGdnCtl * 4;
        auto args = [&](const PfSegAt & g) {            // (the layer's memories as they are when it is called: inside a SegLayer for the launches)
            PfGdn2Args a;
            std::memset(&a, 0, sizeof a);
            a.state = L.ssm_state; a.raw = projp + (size_t) g.c0 * ps; a.raw_stride = ps; a.conv_w = L.conv_w; a.conv_state = L.conv_state;
            a.ba = bap + (size_t) g.c0 * 2 * Hv; a.ba_stride = 2 * Hv; a.dt = L.dt; a.A = L.a; a.qk = (uint8_t *) cvp; a.ctl = (uint8_t *) ctlp;
            a.o = op + (size_t) g.c0 * S * Hv; a.o_stride = S * Hv; a.Hk = Hk; a.Hv = Hv; a.grouped = a.ba_khead = m.v_grouped ? 1 : 0; a.write_state = 1;
            a.t0 = 0; a.n = g.n; a.eps = m.rms_eps;
            return a;
        };
        const char * why = nullptr;
        for (const PfSegAt & g : pfs) {
            const PfGdn2Args a = args(g);
            if (!gdn2_ok(a, S, m.ssm_conv)) why = "its rows don't lie as the kernels need them (16-byte addresses, heads of 128, 4 taps)";
            else if (gdn2_qk_bytes(Hk, g.n) > qk_room || gdn2_ctl_bytes(Hv, g.n) > ctl_room) why = "no room for its packets in the prompt's working memory";
        }
        if (why) {
            ++gdn2_n[2];
            if (!gdn2_told) { gdn2_told = true; std::fprintf(stderr, "engine: DeltaNet in prompts: second version not used for layer %d (and maybe others), the old kernels run: %s\n", li, why); }
            return false;
        }
        for (const PfSegAt & g : pfs) {
            const SegLayer on(*this, li, g.seq);
            const PfGdn2Args a = args(g);
            go("k_pf_gdn2_prep", k_pf_gdn2_prep, dim3((unsigned) Hk, (unsigned) gdn2_chunks(g.n)), dim3(256), 0, a);
            pf_fine("gdn prep");
            const dim3 sg((unsigned) Hv, (unsigned) (S / gdn2_rb)), sb((unsigned) (4 * gdn2_rb));
            if (gdn2_rb == 32) {
                if (gdn2_bulk) go("k_pf_gdn2_scan<3,32,bulk>", k_pf_gdn2_scan<3, 32, true>, sg, sb, gdn2_smem(32, 3), a);
                else go("k_pf_gdn2_scan<3,32>", k_pf_gdn2_scan<3, 32, false>, sg, sb, gdn2_smem(32, 3), a);
            } else {
                if (gdn2_bulk) go("k_pf_gdn2_scan<3,64,bulk>", k_pf_gdn2_scan<3, 64, true>, sg, sb, gdn2_smem(64, 3), a);
                else go("k_pf_gdn2_scan<3,64>", k_pf_gdn2_scan<3, 64, false>, sg, sb, gdn2_smem(64, 3), a);
            }
            pf_fine("gdn scan");
            // (after the scan: both kernels above read the inputs before the segment's first token from it)
            go("k_pf_gdn_conv_state", k_pf_gdn_conv_state, dim3((unsigned) ((CD + 255) / 256)), dim3(256), 0, L.conv_state, a.raw, (int64_t) ps, g.n, CD, m.ssm_conv);
            pf_fine("gdn conv");
            ++gdn2_n[1];
        }
        go("k_pf_gdn2_norm", k_pf_gdn2_norm, dim3((unsigned) (((size_t) n * Hv + 7) / 8)), dim3(256), 0, (const float *) op, (int64_t) S * Hv, (const float *) (projp + CD), (int64_t) ps,
           L.ssm_norm, oqp, (int64_t) S * Hv / 32, m.dn_sigmoid_gate ? 1 : 0, m.rms_eps, Hv, n);
        pf_fine("gdn norm");
        ++gdn2_n[0];
        return true;
#else
        (void) li; (void) n; (void) ps;
        return false;
#endif
    }
    // segment i's last column of x moved to column i (in order: column i is never a later segment's last one)
    template <class T> void pf_front(T * x, size_t width, size_t i) {
        const size_t last = (size_t) pfs[i].c0 + pfs[i].n - 1;
        if (last != i) copy(x + i * width, x + last * width, width * sizeof(T), D2D);
    }
#include "../nemochonk/nc_prefill.inc"
#include "../nemotron/nm_prefill.inc"
#include "q4x_prefill_ahead.inc"
#include "q4x_prefill_ram.inc"
#include "q4x_prefill_dense.inc"
#include "../deepseek4/d4_prefill.inc"
#include "../inkling/ink_prefill.inc"
    bool record_prefill(int n, int pos0, bool want_hid, int n_logits) {
        const int NU = m.n_expert_used, F = m.n_ff_exp, NE = m.n_expert, nch = (n + 15) / 16;
        pf_save();
        pf_owed = nullptr;
        pf_sent = 0;
        pf_cpu_ms = pf_cpu_wait = pf_cpu_bytes = 0;
        const bool dense_ram = dn_model(), in_ram = !ramx.empty() && !dense_ram;          // (some layers' experts in RAM: q4x_prefill_ram.inc)
        if (in_ram) ncp_picks.assign((size_t) m.n_layer * n * NU, -1); else ncp_picks.clear();
        if (dense_ram && !dn_begin()) return false;
        if (in_ram && !pfa_begin(n)) return false;      // (TIERLM_Q4X_PREFILL_AHEAD: the first layer's experts in RAM leave for the card now)
        pf_inputs(n, pos0);
        const int ntap = (int) o.tap_layers.size();
        pf_mark("embedding");
        for (int li = 0; li < m.n_layer; ++li) {
            const Layer & L = m.layers[(size_t) li];
            // the n-gram embedding and the attention mixer, 16 columns at a time
            if (L.ple_key.data || !pf_wide(L.mix_attn, true)) pf_settle(n);
            const bool ple_wide = L.ple_key.data && pf_wide(L.mix_attn, true) && HC <= 4 && K_ple % 32 == 0;
            if (ple_wide) {                             // all columns at once
                const int KH = HC * E;
                go("k_pf_quant", k_pf_quant, dim3((unsigned) (((size_t) n * (K_ple / 32) + 7) / 8)), dim3(256), 0, (const float *) plep, K_ple, n, pleqp);
                if (!gemm_go(L.ple_key, pleqp, K_ple / 32, K_ple, plkp, KH, n, "n-gram key") || !gemm_go(L.ple_value, pleqp, K_ple / 32, K_ple, yp, E, n, "n-gram value")) return false;
                PfPleP q;
                std::memset(&q, 0, sizeof q);
                q.X = Xp; q.key = plkp; q.val = yp; q.nk = L.ple_norm_key; q.nq = L.ple_norm_query; q.nc = L.ple_norm_conv; q.conv = L.ple_conv; q.state = L.ple_state;
                q.g = plgp; q.gt = dnp; q.E = E; q.HC = HC; q.K = m.ple_kernel; q.DIL = m.ple_dil; q.N = n; q.eps = m.rms_eps;
#if defined(TLM_HAS_PF16)
                if (pf_bf_on) go("k_pf16_ple_gate", k_pf16_ple_gate, dim3((unsigned) n), dim3(1024), 0, q, (const uint16_t *) Xp);
                else
#endif
                go("k_pf_ple_gate", k_pf_ple_gate, dim3((unsigned) n), dim3(1024), 0, q);
                for (const PfSegAt & g : pfs) {
                    const SegLayer on(*this, li, g.seq);
                    PfPleP s = q;
                    s.X += (size_t) g.c0 * KH; s.val += (size_t) g.c0 * E; s.g += (size_t) g.c0 * KH; s.gt += (size_t) g.c0 * HC; s.state = L.ple_state; s.N = g.n;
#if defined(TLM_HAS_PF16)
                    if (pf_bf_on) go("k_pf16_ple_conv", k_pf16_ple_conv, dim3((unsigned) ((KH + 255) / 256), (unsigned) ((g.n + 31) / 32)), dim3(256), 0, s, (uint16_t *) Xp + (size_t) g.c0 * KH);
                    else
#endif
                    go("k_pf_ple_conv", k_pf_ple_conv, dim3((unsigned) ((KH + 255) / 256), (unsigned) ((g.n + 31) / 32)), dim3(256), 0, s);
                    go("k_pf_ple_state", k_pf_ple_state, dim3((unsigned) ((KH + 255) / 256)), dim3(256), 0, s);
                }
            }
            for (int k = 0; k < nch; ++k) {
                pf_chunk(k);
                if (L.ple_key.data && !ple_wide) {
                    go("k_quant", k_quant, dim3(8), dim3(128), 0, (const float *) (plep + (size_t) k * 16 * K_ple), K_ple, K_ple, pleq, K_ple / 32, (const Step *) cur);
                    if (!products({{L.ple_key, wseg(L.ple_key, WE_STORE, pkey, HC * E)}, {L.ple_value, wseg(L.ple_value, WE_STORE, pval, E)}},
                                  pleq, K_ple / 32, K_ple, 16, "PLE")) return false;
                    PleP pp;
                    std::memset(&pp, 0, sizeof pp);
                    pp.X = X; pp.key = pkey; pp.val = pval; pp.nk = L.ple_norm_key; pp.nq = L.ple_norm_query; pp.nc = L.ple_norm_conv;
                    pp.conv = L.ple_conv; pp.state = L.ple_state; pp.g = pg; pp.E = E; pp.HC = HC; pp.K = m.ple_kernel; pp.DIL = m.ple_dil;
                    pp.eps = m.rms_eps; pp.st = cur;
                    go("k_ple", k_ple<false>, dim3(HC), dim3(1024), 0, pp);
                }
                if (!pf_wide(L.mix_attn, true) && !mixer(L.mix_attn, true, 16, "attention mixer")) return false;
            }
            pf_base();
            if (L.ple_key.data) pf_mark("n-gram");
            if (pf_wide(L.mix_attn, true) && !(m.g4 && li > 0) && !(m.sn && L.sn.aw ? sn_pf_mixer(L, false, n) : pf_mixer(L.mix_attn, true, n, 2 * li))) return false;   // (Gemma: with the launch before it)
            pf_mark("mixers");
            for (int j = 0; j < ntap; ++j)
                if (o.tap_layers[(size_t) j] == li)
                    go("k_pf_rows", k_pf_rows, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, tapsp + (size_t) j * E, (int64_t) ntap * E, (const float *) hp, (int64_t) E, E);
            if (L.kind == DELTANET) {
                const int ps = CD + S * Hv;
                if (L.qkvz.data) { if (!gemm_cut(L.qkvz, hqp, E / 32, E, projp, ps, n, "DeltaNet in")) return false; }
                else {
                    if (!gemm_cut(L.qkv, hqp, E / 32, E, projp, ps, n, "DeltaNet in")) return false;
                    if (!gemm_cut(L.z, hqp, E / 32, E, projp + CD, ps, n, "DeltaNet gate")) return false;
                }
                if (L.ba.data) { if (!gemm_go(L.ba, hqp, E / 32, E, bap, 2 * Hv, n, "DeltaNet beta/alpha")) return false; }
                else {
                    // (few rows: in 8 pieces of K, or 16 blocks would do all of it)
                    auto few = [&](const Mat & w) { return (pf_st_cut ? st_cuts(w, n, 8) : pf_q8 && w.type == T_Q8_0 && w.nb1 % 16 == 0 && (uintptr_t) w.data % 16 == 0) && E % (128 * 8) == 0 && 16 * Hv <= HC * E && (size_t) 16 * Hv * n <= pf_gp_room(); };
                    if (few(L.beta) && few(L.alpha)) {
                        const int64_t ps8 = (int64_t) n * 2 * Hv;
                        if (!gemm_go(L.beta, hqp, E / 32, E, gp, 2 * Hv, n, "DeltaNet beta", nullptr, nullptr, false, 0, 0, Hv, 8, ps8) ||
                            !gemm_go(L.alpha, hqp, E / 32, E, gp + Hv, 2 * Hv, n, "DeltaNet alpha", nullptr, nullptr, false, 0, 0, Hv, 8, ps8)) return false;
                        go("k_pf_router_sum", k_pf_router_sum, dim3((unsigned) ((2 * Hv + 255) / 256), (unsigned) n), dim3(256), 0, (const float *) gp, 8, 2 * Hv, n, bap, 2 * Hv);
                    } else {
                    if (!gemm_go(L.beta, hqp, E / 32, E, bap, 2 * Hv, n, "DeltaNet beta")) return false;
                    if (!gemm_go(L.alpha, hqp, E / 32, E, bap + Hv, 2 * Hv, n, "DeltaNet alpha")) return false;
                    }
                }
                pf_mark("DeltaNet in");
                if (pf_gdn2_layer(li, n, ps)) {
                    pf_mark("DeltaNet");
                    if (!gemm_cut(L.ssm_out, oqp, S * Hv / 32, S * Hv, yp, E, n, "DeltaNet out")) return false;
                } else {
                pf_conv(li, ps);
                pf_fine("gdn conv");
                PfGdnArgs ga;
                std::memset(&ga, 0, sizeof ga);
                ga.cv = cvp; ga.cv_stride = CD; ga.ba = bap; ga.ba_stride = 2 * Hv; ga.dt = L.dt; ga.A = L.a; ga.o = op; ga.o_stride = S * Hv;
                ga.ctl = ctlp; ga.Hk = Hk; ga.Hv = Hv; ga.grouped = ga.ba_khead = m.v_grouped ? 1 : 0; ga.N = n; ga.write_state = 1; ga.eps = m.rms_eps;
                go("k_pf_gdn_unit", k_pf_gdn_unit, dim3((unsigned) ((n * 2 * Hk + 7) / 8)), dim3(256), 0, cvp, (int64_t) CD, Hk, n, m.rms_eps);
                ga.unit = 1;
                for (const PfSegAt & g : pfs) {
                    const SegLayer on(*this, li, g.seq);
                    PfGdnArgs s = ga;
                    s.state = L.ssm_state; s.cv += (size_t) g.c0 * CD; s.ba += (size_t) g.c0 * 2 * Hv; s.o += (size_t) g.c0 * S * Hv; s.N = g.n;
                    go("k_pf_gdn_prep", k_pf_gdn_prep, dim3((unsigned) Hv, (unsigned) pf_gdn_chunks(g.n)), dim3(128), 0, s);
                    pf_fine("gdn prep");
                    pf_gdn_scan(s);
                    pf_fine("gdn scan");
                }
                go("k_pf_gdn_norm", k_pf_gdn_norm, dim3((unsigned) Hv, (unsigned) n), dim3(128), 0, (const float *) op, (int64_t) S * Hv, (const float *) (projp + CD), (int64_t) ps,
                   L.ssm_norm, oqp, (int64_t) S * Hv / 32, m.dn_sigmoid_gate ? 1 : 0, m.rms_eps);
                pf_fine("gdn norm");
                pf_mark("DeltaNet");
                if (!gemm_cut(L.ssm_out, oqp, S * Hv / 32, S * Hv, yp, E, n, "DeltaNet out")) return false;
                }
            } else if (m.mla) {
                if (!mla_pf(L, n, pos0)) return false;
            } else {
                const bool mgate = m.muse && L.g4.gate.data;            // (Muse Glimmer: the gate is a matrix of its own)
                const int D = m.qsa_dim, QH = m.qsa_heads, gated = mgate ? 1 : gate_of(L), qs = (1 + gated) * nh * hd;
                if (mgate) {                                                // q and the gates side by side (in the feed-forward part's buffer, free here), then head by head
                    if (!gemm_cut(L.wq, hqp, E / 32, E, shgup, qs, n, "attention q") || !gemm_cut(L.g4.gate, hqp, E / 32, E, shgup + nh * hd, qs, n, "attention gate")) return false;
                    go("k_muse_qg", g4::k_muse_qg, dim3((unsigned) nh, (unsigned) n), dim3(hd), 0, (const float *) shgup, qgp, nh, hd);
                }
                if ((!mgate && !gemm_cut(L.wq, hqp, E / 32, E, qgp, qs, n, "attention q")) || !gemm_cut(L.wk, hqp, E / 32, E, kkp, nkv * hd, n, "attention k") ||
                    !gemm_cut(L.wv, hqp, E / 32, E, vvp, nkv * hd, n, "attention v")) return false;
                pf_fine("q, k, v");
                static const bool ix_f = !(std::getenv("TIERLM_Q4X_PREFILL_IXF") && std::getenv("TIERLM_Q4X_PREFILL_IXF")[0] == '0');   // (=0: gemm.cuh's)
                bool ix16 = false;
#if defined(TLM_Q4X_ATTN2)
                ix16 = L.qsa_ratio && pf_idx16(L, n);
#endif
                if (!ix16 && L.qsa_ratio && ((!(ix_f && pf_rows_f(L.idx_q, QH * D, iqp, QH * D, n)) && !gemm_go(L.idx_q, hqp, E / 32, E, iqp, QH * D, n, "indexer q")) ||
                                    (!(ix_f && pf_rows_f(L.idx_k, D, ikp, D, n)) && !gemm_go(L.idx_k, hqp, E / 32, E, ikp, D, n, "indexer k")))) return false;
                pf_mark("attention in");
                for (const PfSegAt & g : pfs) {             // each conversation's own context memory
                const SegLayer on(*this, li, g.seq);
                const int n = g.n, pos0 = g.pos0;
                const size_t c0 = (size_t) g.c0;
                AttnPrepArgs ap;
                std::memset(&ap, 0, sizeof ap);
                prep_plain(ap, L);
                ap.qg = qgp + c0 * qs; ap.qg_stride = qs; ap.gated = gated; ap.kk = kkp + c0 * nkv * hd; ap.kk_stride = nkv * hd; ap.vv = vvp + c0 * nkv * hd; ap.vv_stride = nkv * hd;
                ap.q_norm = L.q_norm; ap.k_norm = L.k_norm; ap.k_cache = (uint8_t *) L.k_cache; ap.v_cache = (uint8_t *) L.v_cache;
                ap.k_cell = (int64_t) L.k_row; ap.v_cell = (int64_t) L.v_row; ap.kv_type = m.kv_type; ap.qbuf = qbufp + c0 * nh * hd; ap.qbuf_stride = nh * hd;
                ap.n_head = nh; ap.n_kv = nkv; ap.hd = hd; ap.n_rot = m.n_rot;
                ap.base = m.rope_base; ap.fscale = m.rope_scale; ap.mscale = m.rope_attn_factor; ap.eps = m.rms_eps; ap.pos = posp + c0;
                const bool slide = m.g4 && L.g4.swa, flat = slide && g4_ringed(L);
                const int g4_b = flat ? std::max(0, pos0 - m.n_swa + 1) : 0;        // (the straight copy's first position)
                if (slide) { ap.base = m.rope_base_swa; ap.fscale = 1.0f; }
                if (m.g4) ap.n_rot = L.g4.n_rot;
                if (m.muse) ap.pairs = 1;                                   // (neighbours rotated together; n_rot 0: a layer without positions)
                if (flat) {
                    g4_ring_copy(L, g4_b, pos0 - g4_b, g4_b, false);
                    ap.k_cache = g4_wk - (int64_t) g4_b * ap.k_cell; ap.v_cache = g4_wv - (int64_t) g4_b * ap.v_cell;
                }
                if (L.qsa_ratio) {
                    ap.iq = iqp + c0 * QH * D; ap.iq_stride = QH * D; ap.ik = ikp + c0 * D; ap.ik_stride = D; ap.iq_norm = L.idx_q_norm; ap.ik_norm = L.idx_k_norm;
                    ap.kc = (uint16_t *) L.kc; ap.iqbuf = iqbufp + c0 * QH * D; ap.iqbuf_stride = QH * D;
                    ap.ik_out = idxp + (c0 * m.n_qsa + (size_t) (L.qsa_slot > 0 ? L.qsa_slot : 0)) * D; ap.ik_out_stride = m.n_qsa * D;
                    ap.qsa_heads = QH; ap.qsa_dim = D; ap.ratio = L.qsa_ratio;
                }
                go("k_pf_attn_prep", k_pf_attn_prep, dim3((unsigned) (nh + nkv + (L.qsa_ratio ? 1 : 0)), (unsigned) n), dim3(hd), 0, ap);
                if (L.qsa_ratio) go("k_pf_qsa_bkeys", k_pf_qsa_bkeys, dim3((unsigned) n), dim3(hd), 0, ap);
                if (L.qsa_ratio && pos0 + n > m.qsa_budget) { if (!pf_sparse(L, n, pos0, ap)) return false; }
                else {
                PfAttArgs pa;
                std::memset(&pa, 0, sizeof pa);
                pa.q = qbufp + c0 * nh * hd; pa.q_stride = nh * hd; pa.k_cache = ap.k_cache; pa.v_cache = ap.v_cache; pa.k_cell = ap.k_cell; pa.v_cell = ap.v_cell;
                pa.qg = gated ? qgp + c0 * qs : nullptr; pa.qg_stride = qs; pa.oq = oqp + c0 * (nh * hd / 32); pa.oq_stride = nh * hd / 32; pa.n_head = nh; pa.n_kv = nkv; pa.N = n;
                pa.scale = m.kq_scale > 0 ? m.kq_scale : 1.0f / std::sqrt((float) hd); pa.pos = posp + c0;
                pa.win = slide ? m.n_swa : 0;
                const int QT = kPfAttRows / (nh / nkv);
                const dim3 ag((unsigned) ((n + QT - 1) / QT), (unsigned) nkv);
                // keys and values in RAM: a slice of cells at a time on the card, each copied once (read from there, every block would fetch them again)
                const int cells = pos0 + n, cut = L.kv_host && kvx_k && kvx_carry ? kKvSlice : cells;
                for (int lo = 0; lo < cells; lo += cut) {
                if (cut < cells || (L.kv_host && kvx_k)) {
                    const int hi = std::min(cells, lo + cut);
                    copy(kvx_k, (const uint8_t *) L.k_cache + (size_t) lo * L.k_row, (size_t) (hi - lo) * L.k_row, H2D);
                    copy(kvx_v, (const uint8_t *) L.v_cache + (size_t) lo * L.v_row, (size_t) (hi - lo) * L.v_row, H2D);
                    pa.k_cache = kvx_k - (int64_t) lo * pa.k_cell; pa.v_cache = kvx_v - (int64_t) lo * pa.v_cell;
                    pa.lo = lo; pa.hi = hi; pa.more = hi < cells ? 1 : 0; pa.carry = kvx_carry;
                }
                // TIERLM_Q4X_PREFILL_ATT=1: attention on the f16 tensor cores (attn_t.cuh; 52 ms of 2,000 tokens against 20 on the 5090, Dec 23)
                static const bool att_t = std::getenv("TIERLM_Q4X_PREFILL_ATT") && std::getenv("TIERLM_Q4X_PREFILL_ATT")[0] == '1';
                if (att_t && !pa.win && !L.kv_host && pf_tc() && nh / nkv <= 16 && (m.kv_type == KV_F16 || m.kv_type == KV_Q8_0) && (hd == 128 || hd == 256)) {
                    const int rows = hd == 256 ? AttT<256>::ROWS : AttT<128>::ROWS;
                    const dim3 tg((unsigned) ((n * (nh / nkv) + rows - 1) / rows), (unsigned) nkv);
                    if (hd == 256 && m.kv_type == KV_F16) go("k_attn_t<256,f16>", k_attn_t<256, KV_F16>, tg, dim3(32 * AttT<256>::NW), 0, pa);
                    else if (hd == 256) go("k_attn_t<256,q8_0>", k_attn_t<256, KV_Q8_0>, tg, dim3(32 * AttT<256>::NW), 0, pa);
                    else if (m.kv_type == KV_F16) go("k_attn_t<128,f16>", k_attn_t<128, KV_F16>, tg, dim3(32 * AttT<128>::NW), 0, pa);
                    else go("k_attn_t<128,q8_0>", k_attn_t<128, KV_Q8_0>, tg, dim3(32 * AttT<128>::NW), 0, pa);
                } else
#if !defined(TLM_HOST_EMU)
                if (pf_ast && (m.kv_type == KV_F16 || m.kv_type == KV_Q8_0) && (hd == 128 || hd == 256) &&
                    (m.kv_type != KV_F16 || ((uintptr_t) pa.k_cache % 16 == 0 && (uintptr_t) pa.v_cache % 16 == 0 && pa.k_cell % 16 == 0 && pa.v_cell % 16 == 0))) {
                    UniAttArgs ua;
                    std::memset(&ua, 0, sizeof ua);
                    ua.a = pa;
                    att_st_go<false>(ag, ua);
                } else
#endif
#if defined(TLM_HAS_ATTN_R)
                if (pf_att_r && (m.kv_type == KV_F16 || m.kv_type == KV_Q8_0) && (hd == 128 || hd == 256) &&
                    (m.kv_type != KV_F16 || ((uintptr_t) pa.k_cache % 16 == 0 && (uintptr_t) pa.v_cache % 16 == 0 && pa.k_cell % 16 == 0 && pa.v_cell % 16 == 0))) {
                    if (hd == 256 && m.kv_type == KV_F16) go("k_attn_r<256,f16>", k_attn_r<256, KV_F16>, ag, dim3(kAttRThreads), attn_r_smem(256), pa);
                    else if (hd == 256) go("k_attn_r<256,q8_0>", k_attn_r<256, KV_Q8_0>, ag, dim3(kAttRThreads), attn_r_smem(256), pa);
                    else if (m.kv_type == KV_F16) go("k_attn_r<128,f16>", k_attn_r<128, KV_F16>, ag, dim3(kAttRThreads), attn_r_smem(128), pa);
                    else go("k_attn_r<128,q8_0>", k_attn_r<128, KV_Q8_0>, ag, dim3(kAttRThreads), attn_r_smem(128), pa);
                } else
#endif
                switch (m.kv_type) {
#define X(KV, NM) case KV: if (hd == 256) go("k_pf_attn<256," NM ">", k_pf_attn<256, KV>, ag, dim3(256), pf_attn_smem(256), pa); \
                           else if (hd == 64) go("k_pf_attn<64," NM ">", k_pf_attn<64, KV>, ag, dim3(256), pf_attn_smem(64), pa); \
                           else           go("k_pf_attn<128," NM ">", k_pf_attn<128, KV>, ag, dim3(256), pf_attn_smem(128), pa); break;
                    KV_TYPES(X)
#undef X
                    default: return fail("a context memory of a type the engine doesn't have");
                }
                }
                }
                if (flat) { const int back = std::min(n, L.g4.ring); g4_ring_copy(L, pos0 + n - back, back, g4_b, true); }
                }
                pf_mark("attention");
                if (!gemm_cut(L.wo, oqp, nh * hd / 32, nh * hd, yp, E, n, "attention out")) return false;
            }
            pf_mark("products out");
            if (m.g4) {                                 // Gemma: a norm after each part too
                g4_pf_post(yp, L.g4.attn_post, L.mix_ffn.norm, n);
                pf_mark("norms");
                if (dense_ram && dn_k < (int) dn.size() && dn[(size_t) dn_k].li == li ? !dn_run(li, n) : !pf_shared(L, n)) return false;
                pf_mark("feed-forward");
                g4_pf_post(yshp, L.g4.ffn_post, li + 1 < m.n_layer ? m.layers[(size_t) li + 1].mix_attn.norm : nullptr, n);
                pf_mark("norms");
                continue;
            }
            pf_owed = yp;                               // (added to the streams by the next mixer's norm, or by pf_settle)
            if (!pf_wide(L.mix_ffn, true)) pf_settle(n);
            if (m.plain && !L.router.data) {            // a dense model: gate and up, SwiGLU, down
                if (pf_wide(L.mix_ffn, true)) { if (!(m.sn && L.sn.aw ? sn_pf_mixer(L, true, n) : pf_mixer(L.mix_ffn, true, n))) return false; }
                else {
                    for (int k = 0; k < nch; ++k) { pf_chunk(k); if (!mixer(L.mix_ffn, true, 16, "feed-forward norm")) return false; }
                    pf_base();
                }
                if (dense_ram && dn_k < (int) dn.size() && dn[(size_t) dn_k].li == li ? !dn_run(li, n) : !pf_shared(L, n)) return false;
                pf_owed = yshp;
                if (L.sn.leave) sn_pf_leave(n);
                pf_mark("feed-forward");
                continue;
            }
            // the feed-forward mixer and the router: all columns at once, or 16 at a time
            if (pf_wide(L.mix_ffn, true)) {
                if (!pf_mixer(L.mix_ffn, true, n, 2 * li + 1)) return false;
                RouterArgs ra;
                std::memset(&ra, 0, sizeof ra);
                ra.ne = NE; ra.k = E; ra.topk = NU; ra.mode = m.router_sigmoid ? RT_SIGMOID : RT_SOFTMAX; ra.bias = L.router_bias; ra.renorm = m.expert_renorm ? 1 : 0; ra.wscale = m.expert_scale != 0.0f ? m.expert_scale : 1.0f;
                ra.logits = rlogp; ra.sel = selp; ra.wsel = wselp;
                auto rows_f = [&](const Mat & w, int rows, float * out, int stride) { return pf_rows_f(w, rows, out, stride, n); };
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
                // the router on the f16 tensor cores (TIERLM_Q4X_PREFILL_RT=0: threads); its rows as f16 made each time (1 MB)
                static const bool rt_on = !(std::getenv("TIERLM_Q4X_PREFILL_RT") && std::getenv("TIERLM_Q4X_PREFILL_RT")[0] == '0');
                const bool rt_t = rt_on && pf_fp4 && L.router.type == T_F32 && L.router.nb1 == (size_t) E * 4 && E % 256 == 0 && (size_t) 8 * NE <= (size_t) HC * E && (size_t) 4 * NE * n <= pf_gp_room() && NE * NU > 0 && (size_t) NE * E <= (size_t) pf_pairs * F;
                if (rt_t) {
                    go("k_pf_f16", k_pf_f16, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, (const float *) hp, E, h16p);
                    go("k_pf_f16", k_pf_f16, dim3((unsigned) ((E + 255) / 256), (unsigned) NE), dim3(256), 0, (const float *) L.router.data, E, act16p);
                    go("k_gemm_h16", k_gemm_h16, dim3((unsigned) ((n + 63) / 64), (unsigned) ((NE + 63) / 64), 4), dim3(256), 0, (const uint16_t *) act16p, (const uint16_t *) h16p, E, NE, n, gp);
                    go("k_pf_router_sum", k_pf_router_sum, dim3((unsigned) ((NE + 255) / 256), (unsigned) n), dim3(256), 0, (const float *) gp, 4, NE, n, rlogp, NE + 1);
                } else
#endif
                if (!rows_f(L.router, NE, rlogp, NE + 1) && !gemm_go(L.router, hqp, E / 32, E, rlogp, NE + 1, n, "router", nullptr, nullptr, false, 0, 0, NE)) return false;
                pf_fine("router");
                bool row1 = false;
#if defined(TLM_Q4X_ATTN2)
                if (const Mat & w = L.gate_inp_s; pf_at2 && w.data && E % 32 == 0 && E <= kPfRow1K && (w.type == T_F32 || w.type == T_F16 || w.type == T_BF16)) {
                    const dim3 rg((unsigned) ((n + 7) / 8));
                    if (w.type == T_F32) go("k_pf_row1<F32>", k_pf_row1<T_F32>, rg, dim3(256), pf_row1_smem(E), (const uint8_t *) w.data, (const float *) hp, (int64_t) E, E, n, sgp, (int64_t) 1);
                    else if (w.type == T_F16) go("k_pf_row1<F16>", k_pf_row1<T_F16>, rg, dim3(256), pf_row1_smem(E), (const uint8_t *) w.data, (const float *) hp, (int64_t) E, E, n, sgp, (int64_t) 1);
                    else go("k_pf_row1<BF16>", k_pf_row1<T_BF16>, rg, dim3(256), pf_row1_smem(E), (const uint8_t *) w.data, (const float *) hp, (int64_t) E, E, n, sgp, (int64_t) 1);
                    row1 = true; ++at2_n[4];
                }
#endif
                if (!row1 && L.gate_inp_s.data && !rows_f(L.gate_inp_s, 1, sgp, 1) && !gemm_go(L.gate_inp_s, hqp, E / 32, E, sgp, 1, n, "shared gate row", nullptr, nullptr, false, 0, 0, 1)) return false;
                pf_fine("gate row");
                go("k_pf_pick", k_pf_pick, dim3((unsigned) ((n + 7) / 8)), dim3(256), 0, ra, n);
            } else
            for (int k = 0; k < nch; ++k) {
                pf_chunk(k);
                if (!mixer(L.mix_ffn, true, 16, "feed-forward mixer")) return false;
                RouterArgs ra;
                std::memset(&ra, 0, sizeof ra);
                ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1;
                if (L.gate_inp_s.data) { ra.wg = (const uint8_t *) L.gate_inp_s.data; ra.wg_row_bytes = (int64_t) L.gate_inp_s.nb1; ra.sg = sgraw; }
                ra.h = h; ra.h_stride = E; ra.hq = hq; ra.hq_stride = E / 32; ra.ne = NE; ra.k = E; ra.topk = NU;
                ra.mode = m.router_sigmoid ? RT_SIGMOID : RT_SOFTMAX; ra.bias = L.router_bias; ra.renorm = m.expert_renorm ? 1 : 0; ra.wscale = m.expert_scale != 0.0f ? m.expert_scale : 1.0f;
                ra.logits = rlog; ra.cnt = rcnt; ra.sel = sel; ra.wsel = wsel; ra.n_dev = &cur->n;
                switch (L.router.type) {
#define X(T) case T: go("k_router<" #T ">", k_router<T>, dim3(sms), dim3(128), wgemv_smem(T), ra); break;
                    Q4_TYPES(X) X(T_F32) X(T_F16) X(T_BF16)
#undef X
                    default: return fail(std::string("router weights of type ") + qtype_info(L.router.type).name);
                }
            }
            pf_base();
            pf_mark("mixers and router");
            // the experts, grouped by expert over every (token, pick); the shared expert over every token
            const int P = n * NU, per = P / (NE > 0 ? NE : 1);
#if defined(TLM_HIP) || defined(TLM_HOST_EMU)
            const bool fp4 = false;
#else
            const bool fp4 = pf_fp4 && L.gate_up.nb1 == 0 && !L.gate_up.data && L.gate.type == T_NVFP4 && L.up.type == T_NVFP4 && L.down.type == T_NVFP4 && E % kGf4K == 0 && F % kGf4K == 0;
#endif
            // columns a tile: NVFP4 32 (the fastest from 250 to 2,000 tokens, Dec 24), else by the tokens an average expert has. TIERLM_Q4X_PREFILL_BN=16, 32 or 64 (tests, NVFP4): that many
            static const int bn_env = std::getenv("TIERLM_Q4X_PREFILL_BN") ? std::atoi(std::getenv("TIERLM_Q4X_PREFILL_BN")) : 0;
            const int bn = fp4 && (bn_env == 16 || bn_env == 32 || bn_env == 64) ? bn_env : !fp4 && per >= 48 ? 64 : 32;
            if (in_ram) {
                if (!pf_experts_ram(li, L, n, bn, fp4)) return false;
            } else {
            MoePlan mp{mcnt, mpos, minv, mte, mtp0, mtn, mnt};
            go("k_moe_count", k_moe_count, dim3((unsigned) NE), dim3(256), 0, (const int *) selp, P, mcnt);
            if (bn == 16) go("k_moe_fill<16>", k_moe_fill<16>, dim3((unsigned) NE), dim3(256), 0, (const int *) selp, P, NU, NE, mp);
            else if (bn == 32) go("k_moe_fill<32>", k_moe_fill<32>, dim3((unsigned) NE), dim3(256), 0, (const int *) selp, P, NU, NE, mp);
            else          go("k_moe_fill<64>", k_moe_fill<64>, dim3((unsigned) NE), dim3(256), 0, (const int *) selp, P, NU, NE, mp);
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
            if (fp4) {                                  // NVFP4: f16 activations, the scales inside the products
                auto prod = [&](const Mat & w, const uint16_t * x, int K, float * y, int64_t ys, const float * sc, const int * idx, const Mat * w2 = nullptr, const float * sc2 = nullptr, float * y2 = nullptr) {
                    GemmArgs p;
                    std::memset(&p, 0, sizeof p);
                    p.w = (const uint8_t *) w.data; p.row_bytes = (int64_t) w.nb1; p.exp_bytes = (int64_t) w.nb2; p.M = (int) w.ne1; p.K = K; p.in_idx = idx; p.y = y; p.y_stride = ys;
                    p.scale = 1.0f; p.exp_scale = sc; p.N = P; p.t_exp = mte; p.t_p0 = mtp0; p.t_n = mtn; p.ntiles = mnt;
                    if (!gemm_fp4_ok(p)) return fail("NVFP4 experts of an unexpected layout (TIERLM_Q4X_PREFILL_FP4=0)");
                    fp4_go(bn, std::min(pf_tiles, (P + bn - 1) / bn + NE), p, x, K, (const uint8_t *) (w2 ? w2->data : nullptr), sc2, y2, K == F && x == act16p);
                    return err.empty();
                };
                pf_fine("exp plan");
                fp4_in((const float *) hp, E, n, h16p);
                pf_fine("exp f16");
                const bool both = L.up.nb1 == L.gate.nb1 && L.up.nb2 == L.gate.nb2 && L.up.ne1 == L.gate.ne1 && (uintptr_t) L.up.data % 8 == 0;
                const bool fuse = pf_fuse && both && L.gate.ne1 == F;
                if (fuse) { if (!prod(L.gate, h16p, E, (float *) act16p, F, L.sc_gate, mpos, &L.up, L.sc_up)) return false; }
                else if (both) {
                    if (!prod(L.gate, h16p, E, gup, 2 * F, L.sc_gate, mpos, &L.up, L.sc_up, gup + F)) return false;
                }
                else if (!prod(L.gate, h16p, E, gup, 2 * F, L.sc_gate, mpos) || !prod(L.up, h16p, E, gup + F, 2 * F, L.sc_up, mpos)) return false;
                pf_fine(fuse ? "exp gate, up, swiglu" : "exp gate, up");
                if (!fuse) { fp4_mid((const float *) gup, F, P, act16p); pf_fine("exp swiglu"); }
                if (!prod(L.down, act16p, F, ydp, E, L.sc_down, nullptr)) return false;
            } else {
#endif
            if (L.gate_up.data) { if (!gemm_go(L.gate_up, hqp, E / 32, E, gup, 2 * F, P, "experts gate/up", L.sc_gu, mpos, true, bn)) return false; }
            else if (!gemm_go(L.gate, hqp, E / 32, E, gup, 2 * F, P, "experts gate", L.sc_gate, mpos, true, bn) ||
                     !gemm_go(L.up, hqp, E / 32, E, gup + F, 2 * F, P, "experts up", L.sc_up, mpos, true, bn)) return false;
            for (int p0 = 0; p0 < P; p0 += kPfGridRows)
                go("k_moe_swiglu", k_moe_swiglu, dim3((unsigned) ((F / 32 + 7) / 8), (unsigned) std::min(kPfGridRows, P - p0)), dim3(256), 0, (const float *) gup + (size_t) p0 * 2 * F, (int64_t) 2 * F, F,
                   actp + (size_t) p0 * (F / 32), (int64_t) F / 32);
            if (!gemm_go(L.down, actp, F / 32, F, ydp, E, P, "experts down", L.sc_down, nullptr, true, bn)) return false;
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
            }
#endif
            (void) fp4;
            }
            pf_mark("experts");
            const bool shared = L.down_s.data != nullptr;
            if (!in_ram && !pf_shared(L, n)) return false;      // (else done while the first experts were copied)
            MoeCombArgs cb;
            std::memset(&cb, 0, sizeof cb);
            cb.yd = ydp; cb.yd_stride = E; cb.inv = minv; cb.wsel = wselp; cb.ysh = shared ? yshp : nullptr; cb.ysh_stride = E;
            cb.sg = shared && L.gate_inp_s.data ? sgp : nullptr; cb.y = yp; cb.y_stride = E; pf_owed = yp;
            cb.E = E; cb.topk = NU;
            go("k_moe_combine", k_moe_combine, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, cb);
            pf_mark("shared expert, sum");
        }
        pf_settle(n);
        if (m.plain && want_hid && !pf_norm(m.out, n)) return false;   // (every column's last norm, for its MTP block)
        // the last mixer and the head for the last chunk's columns; the drafters' inputs for every column
        const bool many = pfs.size() > 1;           // (each conversation's last column, brought to the front)
#if defined(TLM_HAS_PF16)
        if (pf_bf_on) bf_widen(n);                  // (floats from here on: the last mixer, the drafters' inputs)
#endif
        if (many) for (size_t i = 0; i < pfs.size(); ++i) pf_front(Xp, (size_t) HC * E, i);
        const int kl = many ? 0 : nch - 1, wl = many ? (int) pfs.size() : n - 16 * kl;
        if (many) n_logits = wl;
        pf_chunk(kl);
        if (!mixer(m.out, false, wl, "last mixer")) return false;
        if (!products({{m.head, wseg(m.head, WE_STORE, logits, vstride, 1.0f, 0, m.n_vocab)}}, hq, E / 32, E, wl, "output head")) return false;
        if (m.muse) go("k_g4_softcap_s", g4::k_g4_softcap_s, dim3(m.n_vocab / 256 + 1, (unsigned) wl), dim3(256), 0, logits, vstride, m.n_vocab, m.final_softcap, m.logit_scale, (const g4::Step *) nullptr, wl);
        pf_base();
        copy(h_logits, logits + (size_t) (wl - n_logits) * vstride, (size_t) n_logits * vstride * 4, D2H);
        (void) want_hid;
        return err.empty();
    }
    int pf_seq = 0;                             // set_prefill_seq
    void set_prefill_seq(int s) override { pf_seq = s > 0 && s < m.n_seq ? s : 0; }
    // the layers' memories moved to the s-th conversation after (before, s < 0) the one they are at. For kernels launched now, never for a
    // graph: a graph keeps the addresses it was recorded with
    void seq_shift(int s) { if (s) for (Layer & L : m.layers) layer_shift(L, s); }
    void layer_shift(Layer & L, int s) {
        const int64_t rows = (int64_t) s * m.seq_ctx;
        {
            if (L.conv_state) L.conv_state += s * L.conv_next;
            if (L.ssm_state) L.ssm_state += s * L.ssm_next;
            if (L.ple_state) L.ple_state += s * L.ple_next;
            if (L.k_cache) L.k_cache = (uint8_t *) L.k_cache + rows * (int64_t) L.k_row;
            if (L.v_cache) L.v_cache = (uint8_t *) L.v_cache + rows * (int64_t) L.v_row;
            if (L.kc) L.kc = (uint8_t *) L.kc + rows * m.qsa_dim * 2;
        }
    }
    std::string prefill_shared_refuse(const PrefillSeg * segs, int nseg) const override {
        if (nseg < 1 || nseg > WMAX || m.n_seq < 2) return "not several conversations";
        int n = 0;
        std::vector<char> used((size_t) m.n_seq, 0);
        for (int i = 0; i < nseg; ++i) {
            const PrefillSeg & g = segs[i];
            if (g.seq < 0 || g.seq >= m.n_seq || used[(size_t) g.seq] || g.n < 1 || g.pos0 < 0 || g.pos0 + g.n > m.seq_ctx) return "conversations out of range";
            used[(size_t) g.seq] = 1;
            n += g.n;
            if (nseg > 1 && m.n_qsa > 0 && g.pos0 + g.n > m.qsa_budget) return "a conversation past the sparse attention's budget";
        }
        if (n <= 16 || n > prefill_max()) return "too few or too many tokens";
        if (nseg > 1 && !m.nc) for (const Layer & L : m.layers) if (L.ple_key.data && !(pf_wide(L.mix_attn, true) && HC <= 4 && K_ple % 32 == 0)) return "n-gram rows 16 columns at a time";
        return pf_refuse(n, segs[0].pos0, 1);
    }
    int prefill_shared(const PrefillSeg * segs, int nseg, const float * e, const float * pl, float * out_logits, float * out_idx) override {
        const std::string why = prefill_shared_refuse(segs, nseg);
        if (!why.empty()) { err = "prefill: " + why; return 2; }
        pf_segs.clear();
        int n = 0;
        for (int i = 0; i < nseg; ++i) { pf_segs.push_back({segs[i].seq, n, segs[i].n, segs[i].pos0}); n += segs[i].n; }
        struct Done { Impl & e; ~Done() { e.pf_segs.clear(); } } done{*this};
        pf_seq = 0;
        return prefill(n, segs[0].pos0, e, pl, 1, out_logits, out_idx, nullptr, nullptr);
    }
    int prefill(int n, int pos0, const float * e, const float * pl, int n_logits, float * out_logits, float * out_idx, float * out_hid, float * out_taps) override {
        if (pf_segs.empty()) pfs.assign(1, PfSegAt{0, 0, n, pos0}); else pfs = pf_segs;    // (one conversation: its memories are moved to by seq_shift)
        if (n <= 16 || n_logits < 1) { err = "prefill: 17 tokens at least, and some logits"; return 1; }
        if (pending_undo) { err = "a check wasn't accepted before the prompt"; return 1; }
        if (!pf_alloc()) return 1;
        if (n > pf_max || pos0 < 0 || pos0 + n > (m.n_seq > 1 ? m.seq_ctx : m.ctx)) { err = "prefill: out of range"; return 2; }
        const std::string why = pf_refuse(n, pos0, n_logits);
        if (!why.empty()) { err = "prefill: " + why; return 2; }
        if (pf_lent && !pf_ones(n)) return 1;           // (lent memory comes back with other numbers in it)
        pf_by_id = !e;
        if (e) std::memcpy(h_pf, e, (size_t) n * E * 4);
        else if (prefill_ids && m.tok_embd.data) std::memcpy(h_pf, prefill_ids, (size_t) n * 4);
        else { err = "prefill: no embedding rows and no tokens to read them for"; return 1; }
        if (m.d4) { if (!prefill_ids) { err = "prefill: DeepSeek V4 needs the tokens"; return 1; } std::memcpy(h_d4tok, prefill_ids, (size_t) n * 4); }
        if (K_ple > 0) { if (!pl) { err = "n-gram rows needed"; return 1; } std::memcpy(h_pf + (size_t) n * E, pl, (size_t) n * K_ple * 4); }
        wait_commit();
        pf_ms.clear();
        pf_mark(nullptr);
        struct SeqAt { Impl & e; int s; ~SeqAt() { e.seq_shift(-s); e.pf_seq = 0; } } seq_at{*this, pf_seq};
        seq_shift(pf_seq);
        pf_locked_b = 0; pf_staged_b = 0; pf_stage_ms = 0;
        if (!(m.nc ? nc_record_prefill(n, pos0, n_logits) : m.nm ? nm_record_prefill(n, pos0, n_logits) : m.d4 ? d4_record_prefill(n, pos0, n_logits) : m.ink ? ink_record_prefill(n, pos0, n_logits) : record_prefill(n, pos0, out_hid != nullptr, n_logits)) || !pf_sends_done()) { if (!dn.empty()) dn_finish(false); pf_sends_done(); pfa_end(false); pf_base(); return 1; }
        std::string e2;
        if (!pfa_end(true)) return 1;                   // (nothing is on its way into the reader's memory any more)
        if (!dn.empty() && !dn_finish(true)) return 1;
        if (!sync_step(e2)) { err = e2; return 1; }
        if (mem_log() && pf_mem_notes < 3) { ++pf_mem_notes; mem_note("after a prompt read at once, tokens:", n); }     // (what a kernel's first launch makes the driver set aside)
        if (pf_prof) {
            if (dn_sent > 0) std::fprintf(stderr, "[prefill] %.2f GB of feed-forward parts copied over\n", dn_sent / 1e9);
            pf_mark("head");
            std::string l = "[prefill] " + std::to_string(n) + " tokens:";
            double sum = 0;
            for (auto & q : pf_ms) { char b[80]; std::snprintf(b, sizeof b, " %s %.2f,", q.first.c_str(), q.second); l += b; sum += q.second; }
            std::fprintf(stderr, "%s total %.2f ms\n", l.c_str(), sum);
            if (pf_bf_on) std::fprintf(stderr, "[prefill] %ld mixers so far on BF16 streams\n", bf_mixers);
            if (pf_gdn2) std::fprintf(stderr, "[prefill] DeltaNet, second version: %ld layers so far (%ld segments; prep, scan with %d rows a block and %s, norm), %ld layers the old way\n",
                                      gdn2_n[0], gdn2_n[1], gdn2_rb, gdn2_bulk ? "bulk copies" : "16-byte copies", gdn2_n[2]);
            if (pf_i8o) std::fprintf(stderr, "[prefill] dense products on tiles with their own scales so far: %ld with one scale a block, %ld with an offset too, %ld in the streamed Q8_0 kernel's order; %ld slices of rows\n",
                                     i8o_n[0], i8o_n[1], i8o_n[2], i8o_n[3]);
            if (pf_at2) std::fprintf(stderr, "[prefill] sparse attention, second version, launches so far: choice at 256 / 512 / 1,024 threads %ld / %ld / %ld, 2^x cores %ld, gate rows %ld, indexer products in f16 %ld\n",
                                     at2_n[0], at2_n[1], at2_n[2], at2_n[3], at2_n[4], at2_n[5]);
            if (pf_sent > 0) std::fprintf(stderr, "[prefill] %.2f GB of experts copied from RAM\n", pf_sent / 1e9);
            if (pf_sent > 0 && (pf_stage.n > 0 || pf_pin_parts())) {
                const double lk = (double) pf_locked_b.load(), sg = (double) pf_staged_b.load(), old = std::max(0.0, pf_sent - lk - sg);
                char rest[96] = "";
                if (old > 0) std::snprintf(rest, sizeof rest, ", %.2f GB from ordinary RAM or the drive as before", old / 1e9);
                std::fprintf(stderr, "[prefill] %.2f GB from page-locked RAM, %.2f GB staged by %d threads at %.1f GB/s%s\n", lk / 1e9, sg / 1e9, pf_stage.n, pf_stage_ms > 0 ? sg / 1e6 / pf_stage_ms : 0.0, rest);
            }
            pfa_report();
            if (pf_cpu_bytes > 0) std::fprintf(stderr, "[prefill] %.2f GB of experts worked out on the processor in %.1f ms (waited for %.1f), %.0f GB/s\n", pf_cpu_bytes / 1e9, pf_cpu_ms, pf_cpu_wait, pf_cpu_rate / 1e6);
        }
        if (out_logits && pfs.size() > 1) for (size_t i = 0; i < pfs.size(); ++i) std::memcpy(out_logits + i * m.n_vocab, h_logits + i * vstride, (size_t) m.n_vocab * 4);
        else if (out_logits) std::memcpy(out_logits, h_logits, (size_t) n_logits * vstride * 4);
        if (out_idx && m.n_qsa > 0) r_copy(out_idx, idxp, (size_t) n * m.n_qsa * m.qsa_dim * 4, D2H, stream);
        if (out_hid) r_copy(out_hid, m.nc || m.nm || m.plain ? hp : Xp, (size_t) n * hid_w() * 4, D2H, stream);
        if (out_taps && !o.tap_layers.empty()) r_copy(out_taps, tapsp, (size_t) n * o.tap_layers.size() * E * 4, D2H, stream);
        if (!sync_step(e2)) { err = e2; return 1; }
        return 0;
    }

    // ---- one window of W columns, every kernel queued on the stream. undo_mode: the DeltaNet step leaves its memory
    // alone and the commits run at the end with Step::n_keep (0 for a check: accept() runs them again with the count) ----
    bool no_head = false;                       // (a prompt's window whose next words nobody reads: no last mixer, no head)
    bool record_step(int W, const TraceDst * tr, bool undo_mode) {
        cur = d_step;
        const int F = m.n_ff_exp, NU = m.n_expert_used, F2 = m.n_ff_shexp;
        pmark(P_IN);
        if (!family) {
            copy(d_step, h_step, sizeof(Step), H2D);
            if (shc) copy(d_sh, h_sh, sizeof(ShCols), H2D);
            if (m.tok_embd.data) copy(tok, h_tok, (size_t) W * 4, H2D);
            else {
                copy(embd, h_embd, (size_t) W * E * 4, H2D);
                if (m.d4) copy(tok, h_tok, (size_t) W * 4, H2D);        // (its first layers' experts go by the token)
            }
            if (K_ple > 0 && !(check_mode && takes_late_ple())) copy(ple_in, h_ple, (size_t) W * K_ple * 4, H2D);
        } else {
            go("k_args", k_args, dim3(1), dim3(1), 0, cur, o.dev_n_tok, o.dev_pos0, o.dev_undo, (const int32_t *) nullptr, (const int32_t *) nullptr);
            if (K_ple > 0) copy(ple_in, o.dev_ple_rows, (size_t) W * K_ple * 4, D2D);
        }
        pmark(P_EMBED);
        {
            EmbedP ep;
            std::memset(&ep, 0, sizeof ep);
            ep.X = X; ep.E = E; ep.HC = HC; ep.st = cur; ep.scale = m.embd_scale;
            if (m.tok_embd.data) {
                ep.tok = family ? o.dev_tokens : tok; ep.table = (const uint8_t *) m.tok_embd.data; ep.type = m.tok_embd.type;
                ep.row_bytes = (int64_t) m.tok_embd.nb1; ep.blk = qtype_info(m.tok_embd.type).blk; ep.bbytes = qtype_info(m.tok_embd.type).bytes;
                if (!family) ep.pic = h_embd;
            } else ep.rows = embd;
            go("k_embed", k_embed, dim3((E + 255) / 256, W), dim3(256), 0, ep);
        }
        int tp = 0;
        if (m.gpo && !gpo_begin()) return false;
        if (m.g4 && !g4_begin(W)) return false;
        if (m.ink) { if (!ink_body(W)) return false; }
        else for (int li = 0; li < m.n_layer; ++li)
            { if (!layer(li, m.layers[li], W, tr, tp, undo_mode)) return false; if (m.layers[li].sn.leave) sn_leave(W); }
        // (family mode: the core's n_keep in device memory. Standalone undo steps always carry n_keep 0 (accept() or the
        // check's own accept step advances the state), so the replay here would read and rewrite every DeltaNet memory
        // unchanged: skipped)
        if (undo_mode && family && !commits(W, false)) return false;
        // ---- the last mixer and the head ----
        pmark(P_MIXO);
        if (m.ink) {}                                   // (its last part ends with them)
        else if (m.nc || m.nm) {                        // (the last read and norm came with the last layer; its MTP block reads them)
            if (o.want_hidden) copy(hid, h, (size_t) W * E * 4, D2D);
        } else {
        if (o.want_hidden && !m.plain) copy(hid, X, (size_t) W * HC * E * 4, D2D);   // (MTP's input: the copies before the last mixer)
        if ((!no_head || (m.plain && o.want_hidden)) && !mixer(m.out, false, W, "last mixer")) return false;
        if (o.want_hidden && m.plain) copy(hid, h, (size_t) W * E * 4, D2D);          // (Qwen3.5's: after the last norm)
        }
        trace_copy(tr, tp++, h, E, E, W);
        float * lg = family ? o.dev_logits : logits;
        const int ls = family ? o.vocab_stride : vstride;
        pmark(P_HEAD);
        if (!no_head && !products({{m.head, wseg(m.head, WE_STORE, lg, ls, 1.0f, 0, m.n_vocab)}}, hq, E / 32, E, W, "output head")) return false;
        if (m.g4 && !no_head && !g4_softcap(lg, ls, W)) return false;
        if (m.ink && !no_head && m.final_softcap > 0.0f) go("k_ink_cap", k_ink_cap, dim3(m.n_vocab / 256 + 1, W), dim3(256), 0, lg, ls, m.n_vocab, m.final_softcap, (const int *) &cur->n);
        pmark(P_OUT);
        if (!family && !(check_mode && taps_one)) {         // (record_check copies the same rows, after the accept)
            if (!check_mode && !no_head) copy(h_logits, logits, (size_t) W * vstride * 4, D2H);
            if (o.want_hidden) copy(h_hid, hid, (size_t) W * hid_w() * 4, D2H);
            if (picks && !check_mode) copy(h_picks, picks, (size_t) pick_rows() * WMAX * NU * 4, D2H);
            if (!o.tap_layers.empty()) copy(h_taps, taps, (size_t) W * o.tap_layers.size() * E * 4, D2H);
            if (m.n_qsa > 0) copy(h_idx, idxk, (size_t) W * m.n_qsa * m.qsa_dim * 4, D2H);
        }
        return err.empty();
    }
    int hid_w() const { return m.nc ? E : HC * E; }                    // a token's hidden state (Options::want_hidden)
    const int32_t * last_picks() const override { return h_picks; }
    int oq_cols() const { return (S * Hv > nh * hd ? S * Hv : nh * hd) / 32; }

    // Qwen4 on an RTX 50
    bool pick_direct = env_asked("TIERLM_Q4X_PICKS");
    bool q4_rtx50() const {
#if defined(TLM_HOST_EMU) || defined(TLM_HIP)
        return false;
#else
        return !family && m.n_qsa > 0 && !m.nc && !m.nm && !m.mla && !m.d4 && !m.ink && cc_major >= 9;
#endif
    }
    void reply_switches() {
        const bool q = q4_rtx50();
        if (o.picks_rtx50 && !q) o.want_picks = false;
        if (!q) return;
        auto unset = [](const char * name) { const char * e = std::getenv(name); return !e || !*e; };
        if (unset("TIERLM_Q4X_GDN_ONE")) gdn_one = true;
        if (unset("TIERLM_Q4X_PLAN_FAST")) plan_fast = true;
        if (unset("TIERLM_Q4X_TAPS_ONE")) taps_one = true;
        if (unset("TIERLM_Q4X_COMMIT_ASYNC")) cmt_async = true;
        if (unset("TIERLM_Q4X_GROUP")) group_reads = 1;
        if (unset("TIERLM_Q4X_PICKS")) pick_direct = true;
        if (unset("TIERLM_Q4X_ATTN_ONE")) attn_one = sms >= 128;        // (a 5090 has 170, a 5080 84: slower there)
    }

    // ---- create ----
    bool build(const Model & mm, const Options & oo) {
        m = mm; o = oo;
        family = o.scratch != nullptr;            // (family mode: the core's scratch; its stream may be a null handle)
#if !defined(TLM_HOST_EMU)
        for (Layer & L : m.layers) L.kv_host = L.k_cache && card_reads(L.k_cache) != nullptr;
#endif
        E = m.n_embd; HC = m.hc; S = m.ssm_state; Hk = m.ssm_k_heads; Hv = m.ssm_v_heads; CD = m.nc ? S * Hv * (1 + m.gdp_updates) + m.gdp_vdim * Hv * m.gdp_updates : m.nm ? S * Hv + 2 * m.nm_groups * m.nm_state : 2 * S * Hk + S * Hv;
        nh = m.n_head; nkv = m.n_head_kv; hd = m.head_dim; K_ple = m.ple_heads * m.ple_dim;
        if (m.nc) { xp_on = hc_read = false; m.dfl.on = false; m.mtp.draft_vocab = 0; }   // (qwen4exp's own kernels and drafter)
        if (m.plain) { hc_read = false; if (HC != 1) return fail("more than one stream"); }
        if (m.gpo || m.g4) { xp_on = false; m.dfl.on = false; m.mtp.on = false; }
        if (m.d4) { hc_read = false; m.dfl.on = false; m.mtp.on = false; }
        if (m.nm) { xp_on = hc_read = false; m.dfl.on = false; m.mtp.draft_vocab = 0; }
        if (m.ink) { xp_on = hc_read = false; m.dfl.on = false; m.mtp.on = false; o.want_hidden = o.trace = false; o.tap_layers.clear(); }
        if (m.nc ? !nc_shapes() : m.gpo ? !gpo_shapes() : m.g4 ? !g4_shapes() : m.d4 ? !d4_shapes() : m.nm ? !nm_shapes() : m.ink ? !ink_shapes() : !check_shapes() || !sn_shapes()) return false;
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
        // (tests: an older card's choices on this one, in a build for that card's code alone, which the driver compiles for this card: TIERLM_Q4X_TEST_CC=8)
        if (const char * te = std::getenv("TIERLM_Q4X_TEST_CC"); te && std::atoi(te) >= 7) { cc_major = std::min(cc_major, std::atoi(te)); std::fprintf(stderr, "engine: a test: kernels chosen as for compute capability %d\n", cc_major); }
        if (test_amd()) { cc_major = 7; std::fprintf(stderr, "engine: a test: kernels chosen as on an AMD card\n"); }
        pdl = o.pdl && cc_major >= 9;
#endif
        // the grids' block counts follow the card's SMs / CUs (CUDA and HIP alike)
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, o.device) != cudaSuccess || sms < 1) { (void) cudaGetLastError(); sms = 8; }
        if (attn_wide > 1 && !family && !att_recipe() && !std::getenv("TIERLM_Q4X_ATT_SPLIT") && sms > kAttSplit) {   // (before the part buffers are taken)
            att_split = std::min(512, sms); att_cores = true;
        }
        reply_switches();
        if (!tlm_check_wave(o.device)) return fail("the card's wave size isn't the build's (32)");
#if defined(TLM_HIP)
        if (!tiles_check()) return false;
#else
        if (test_amd() && !tiles_check()) return false;
#endif
        if (env_asked("TIERLM_Q4X_PREFILL_ATT_ST")) {
            std::string why = !tiles_ok ? "the card's matrix units aren't there, or not as expected" : "";
#if !defined(TLM_HIP)
            if (why.empty() && !test_amd()) why = "an NVIDIA card has its own";
            const std::pair<const void *, size_t> ks[] = {{(const void *) k_attn_st<256, KV_F16, false>, attn_st_smem(256)}, {(const void *) k_attn_st<256, KV_F16, true>, attn_st_smem(256)},
                {(const void *) k_attn_st<256, KV_Q8_0, false>, attn_st_smem(256)}, {(const void *) k_attn_st<256, KV_Q8_0, true>, attn_st_smem(256)}};      // (HD 128 fits the default)
            for (const auto & k : ks) if (why.empty() && cudaFuncSetAttribute(k.first, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) k.second) != cudaSuccess) { (void) cudaGetLastError(); why = "the card refused a kernel's shared memory"; }
#endif
            if (why.empty()) why = att_st_check();
            pf_ast = why.empty();
            std::fprintf(stderr, "engine: prompts: attention on the matrix units %s%s\n", pf_ast ? "as asked (checked against the plain kernel, right)" : "asked for, not used: ", why.c_str());
            if (pf_ast && pf_u_can()) std::fprintf(stderr, "engine: sparse attention in prompts: a whole piece at once\n");
        }
        if (env_asked("TIERLM_Q4X_HC_ST")) {
            const char * why = !tiles_ok ? "the card's matrix units aren't there, or not as expected" : !hc_st_shape(E, HC, m.hc_rank) ? "not this model's mixers" : nullptr;
#if !defined(TLM_HIP)
            for (const auto & k : {std::pair<const void *, size_t>{(const void *) k_hc_dn_st, hc_dn_st_smem()}, {(const void *) k_hc_up_st, hc_up_st_smem()}})
                if (!why && cudaFuncSetAttribute(k.first, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) k.second) != cudaSuccess) { (void) cudaGetLastError(); why = "the card refused a kernel's shared memory"; }
#endif
            hc_st = !why;
            if (why) std::fprintf(stderr, "engine: the mixers in two launches asked for, not used: %s\n", why);
        }
        if (env_asked("TIERLM_Q4X_PREFILL_STREAM")) {
            const char * why = !tiles_ok ? "the card's matrix units aren't there, or not as expected" : nullptr;
#if !defined(TLM_HIP)
            if (!why && !test_amd()) why = "an NVIDIA card has its own";
            for (const void * k : {(const void *) k_gemm_st<true, false, false>, (const void *) k_gemm_st<false, true, false>, (const void *) k_gemm_st<false, false, true>, (const void *) k_gemm_st<false, false, false>})
                if (!why && cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_st_smem()) != cudaSuccess) { (void) cudaGetLastError(); why = "the card refused a kernel's shared memory"; }
#endif
            pf_st = !why;
            pf_st_cut = pf_st && env_asked("TIERLM_Q4X_PREFILL_STREAM_CUT");
            if (pf_st_cut) std::fprintf(stderr, "engine: prompts: streamed products with few rows or few tokens in pieces, as asked\n");
            if (const char * me = std::getenv("TIERLM_Q4X_UNPACK_MIN")) u8_min = std::max(1, std::atoi(me));
            std::fprintf(stderr, "engine: prompts: streamed products on the matrix units %s%s\n", why ? "asked for, not used: " : "as asked", why ? why : "");
        }
        // k_hc_down keeps a window's 8-bit copy in shared memory: 48 KB at 16 tokens, past the default with its scratch
        if (cudaFuncSetAttribute((const void *) k_hc_down<T_Q8_0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) hc_down_smem(WMAX, E) + 1024) != cudaSuccess) {
            (void) cudaGetLastError(); hc_down_on = false;
        }
#if !defined(TLM_HIP)
        // (shared memory past the default 48 KB: the launches of these opt in)
        auto opt = [](const void * k, size_t bytes) {
            const cudaError_t ee = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
            if (ee == cudaSuccess) return true;
            std::fprintf(stderr, "engine: a kernel can't have %zu bytes of shared memory: %s\n", bytes, cudaGetErrorString(ee));
            (void) cudaGetLastError();
            return false;
        };
        { const char * qe = std::getenv("TIERLM_Q4X_PREFILL_Q8"); pf_q8 = cc_major >= 8 && !(qe && qe[0] == '0') && opt((const void *) k_gemm_q8<false>, gemm_q8_smem(false));
          const char * up8 = std::getenv("TIERLM_Q4X_PREFILL_UNPACK");
          pf_u8 = cc_major >= 8 && !(up8 && up8[0] == '0') && opt((const void *) k_gemm_u8<true, false>, gemm_u8_smem()) && opt((const void *) k_gemm_u8<false, true>, gemm_u8_smem()) && opt((const void *) k_gemm_u8<false, false>, gemm_u8_smem());
          // Qwen4 on an RTX 50: the four prompt paths below are on unless their switch says 0 (checked: rebuild/results/5080-2026-12-28-teams/check-all)
          const bool q4_fast = m.n_qsa > 0 && !m.nc && !m.nm && !m.mla && !m.d4 && !m.ink && cc_major >= 9;    // (q4_rtx50(), family mode too)
          auto pf_def = [&](const char * name, const char * dflt) -> const char * { const char * e = std::getenv(name); return e ? e : q4_fast ? dflt : nullptr; };
          const char * ie = pf_def("TIERLM_Q4X_PREFILL_I8", "2");
          pf_i8 = cc_major >= 8 && ie && ie[0] == '1' && (cc_major >= 9 ? opt((const void *) k_gemm_i8<true>, gemm_i8_smem()) : opt((const void *) k_gemm_i8<false>, gemm_i8_smem()));
          if (ie && (ie[0] == '2' || ie[0] == '3')) {
              const bool b9 = cc_major >= 9;
              const bool can = cc_major >= 8 &&
                  (b9 ? opt((const void *) k_gemm_i8o<true, false, false, false>, gemm_i8o_smem(false)) && opt((const void *) k_gemm_i8o<true, false, false, true>, gemm_i8o_smem(true))
                      : opt((const void *) k_gemm_i8o<false, false, false, false>, gemm_i8o_smem(false)) && opt((const void *) k_gemm_i8o<false, false, false, true>, gemm_i8o_smem(true))) &&
                  (ie[0] != '3' || (b9 ? opt((const void *) k_gemm_i8o<true, true, false, false>, gemm_i8o_smem(false)) : opt((const void *) k_gemm_i8o<false, true, false, false>, gemm_i8o_smem(false))));
              if (can) pf_i8o = ie[0] - '0';
              else std::fprintf(stderr, "engine: prompts: dense products on tiles with their own scales asked for, not used: %s\n", cc_major < 8 ? "a card without the 8-bit tensor cores (RTX 30 or later)" : "the card refused a kernel's shared memory");
          }
          if (const char * me = std::getenv("TIERLM_Q4X_UNPACK_MIN")) u8_min = std::max(1, std::atoi(me));
          const char * re = std::getenv("TIERLM_Q4X_Q8_RUNS"); pf_q8_runs = pf_q8 && !(re && re[0] == '0') && opt((const void *) k_gemm_q8<true>, gemm_q8_smem(true));
          const char * ge = std::getenv("TIERLM_Q4X_HC_UPGATE"); pf_upgate = pf_q8 && !(ge && ge[0] == '0') &&
              (pf_q8_runs ? opt((const void *) k_pf_hc_upgate<true>, pf_upgate_smem(true)) : opt((const void *) k_pf_hc_upgate<false>, pf_upgate_smem(false)));
#if defined(TLM_HAS_PF16)
          if (const char * be = pf_def("TIERLM_Q4X_PREFILL_BF16", "1"); be && be[0] == '1') {
              const char * why = cc_major < 8 ? "a card without the streamed kernels (RTX 30 or later)"
                  : !pf_q8 ? "it needs the streamed Q8_0 kernel (TIERLM_Q4X_PREFILL_Q8=0, or the card refused its shared memory)"
                  : !pf_upgate ? "it needs the mixers' up+gate kernel (TIERLM_Q4X_HC_UPGATE=0, or the card refused its shared memory)"
                  : !(pf_q8_runs ? opt((const void *) k_pf_hc_upgate<true, true>, pf_upgate_smem(true)) : opt((const void *) k_pf_hc_upgate<false, true>, pf_upgate_smem(false))) ? "the card refused a kernel's shared memory" : nullptr;
              if (why) std::fprintf(stderr, "engine: prompts: streams as BF16 asked for, not used: %s\n", why);
              else pf_bf = true;
          }
#endif
          if (pf_prof && pf_q8) std::fprintf(stderr, "[prefill] Q8_0 products: inputs loaded %s\n", pf_q8_runs ? "in whole runs" : "piece by piece");
          const char * fe = std::getenv("TIERLM_Q4X_PREFILL_FP4"); pf_fp4 = cc_major >= 9 && !(fe && fe[0] == '0') && opt((const void *) k_gemm_fp4<64>, gemm_fp4_smem<64>()) &&
              opt((const void *) k_gemm_fp4<32>, gemm_fp4_smem<32>()) && opt((const void *) k_gemm_fp4<16>, gemm_fp4_smem<16>());
#if defined(TLM_NV4)
          if (const char * ne = std::getenv("TIERLM_Q4X_PREFILL_NV4"); !(ne && ne[0] == '0') && pf_fp4 && !m.ink) {      // (Inkling 2 makes down's inputs itself, as f16)
              int minor = 0, dev = 0;
              (void) cudaGetDevice(&dev);
              (void) cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
              if (nv4_can(cc_major, minor)) nv4 = ne && ne[0] == 'g' ? NV_GU : ne && ne[0] == 'd' ? NV_DOWN : NV_GU | NV_DOWN;
              if (const char * te = std::getenv("TIERLM_Q4X_NV4_TRIES")) nv4_tries = std::max(1, std::atoi(te));
              if (const char * te = std::getenv("TIERLM_Q4X_NV4_TERMS")) nv4_terms = std::min(kNv4Terms, std::max(1, std::atoi(te)));
              bool any = false;
              for (const Layer & L : m.layers) any = any || (L.gate.type == T_NVFP4 && L.up.type == T_NVFP4 && L.down.type == T_NVFP4 && !(L.gate_up.nb1 > 0) && L.router.data);
              if (any && nv4 && !m.nc && !m.nm && !m.d4) std::fprintf(stderr, "engine: prompts' NVFP4 experts in native 4-bit, each input as %d 4-bit numbers%s\n", nv4_terms, nv4 == NV_GU ? " (gate and up)" : nv4 == NV_DOWN ? " (down)" : "");
          }
#endif
#if !defined(TLM_HOST_EMU)
          // (Inkling 2 has another activation; the native 4-bit products take other inputs: both as before)
          if (const char * ge = std::getenv("TIERLM_Q4X_PREFILL_FUSE"); ge && ge[0] == '1') {
              bool any = false;
              for (const Layer & L : m.layers) any = any || (!(L.gate_up.nb1 > 0) && L.gate.type == T_NVFP4 && L.up.type == T_NVFP4 && L.down.type == T_NVFP4);
              pf_fuse = any && pf_fp4 && !nv4 && !m.ink;
              for (const void * k : {(const void *) k_gemm_fp4<64, GF4_GLU>, (const void *) k_gemm_fp4<64, GF4_SKIP>}) pf_fuse = pf_fuse && opt(k, gemm_fp4_smem<64>());
              for (const void * k : {(const void *) k_gemm_fp4<32, GF4_GLU>, (const void *) k_gemm_fp4<32, GF4_SKIP>}) pf_fuse = pf_fuse && opt(k, gemm_fp4_smem<32>());
              for (const void * k : {(const void *) k_gemm_fp4<16, GF4_GLU>, (const void *) k_gemm_fp4<16, GF4_SKIP>}) pf_fuse = pf_fuse && opt(k, gemm_fp4_smem<16>());
              std::fprintf(stderr, "engine: prompts' NVFP4 experts, gate, up and SwiGLU in one kernel: %s\n", pf_fuse ? "on" : "not with this model, card or setting (needs TIERLM_Q4X_PREFILL_NV4=0)");
          }
#endif
          const char * ae = std::getenv("TIERLM_Q4X_PREFILL_ATT"); pf_att_r = cc_major >= 8 && !(ae && (ae[0] == '0' || ae[0] == '1')) &&
              opt((const void *) k_attn_r<256, KV_F16>, attn_r_smem(256)) && opt((const void *) k_attn_r<256, KV_Q8_0>, attn_r_smem(256));
#if defined(TLM_HAS_ATTN_R)
          const char * ue = std::getenv("TIERLM_Q4X_PF_SPARSE");
          pf_att_u = cc_major >= 8 && !(ae && (ae[0] == '0' || ae[0] == '1')) && !(ue && ue[0] == '0');
          if (pf_u_can()) std::fprintf(stderr, "engine: sparse attention in prompts: a whole piece at once\n");
#if defined(TLM_Q4X_ATTN2)
          if (const char * a2 = pf_def("TIERLM_Q4X_PREFILL_ATTN2", "2"); a2 && a2[0] && a2[0] != '0') {
              const char * why = a2[0] != '1' && a2[0] != '2' ? "its values are 1 and 2"
                  : !pf_u_can() ? "this model has no sparse attention that is read a whole piece at once"
                  : hd != 256 || m.kv_type != KV_F16 ? "written for heads of 256 and f16 context memory"
                  : E % 32 || E > kPfRow1K ? "a width the gate row's kernel doesn't take"
                  : !opt((const void *) k_attn_u<256, KV_F16, 1>, attn_u_smem(256)) || !opt((const void *) k_pf_row1<T_F32>, pf_row1_smem(E)) ||
                    !opt((const void *) k_pf_row1<T_F16>, pf_row1_smem(E)) || !opt((const void *) k_pf_row1<T_BF16>, pf_row1_smem(E)) ? "the card refused a kernel's shared memory" : nullptr;
              if (why) std::fprintf(stderr, "engine: sparse attention in prompts: second version asked for, not used: %s\n", why);
              else {
                  pf_at2 = a2[0] - '0';
                  if (pf_at2 == 2 && !pf_fp4) { pf_at2 = 1; std::fprintf(stderr, "engine: sparse attention in prompts: the indexer in f16 asked for, not used: it needs the f16 tensor-core products of the experts (TIERLM_Q4X_PREFILL_FP4, RTX 50)\n"); }
                  if (const char * se = std::getenv("TIERLM_Q4X_ATTN2_SEL")) { int x = 0, y = 0; if (std::sscanf(se, "%d,%d", &x, &y) == 2 && x >= 0 && y >= x) { at2_t1 = x; at2_t2 = y; } }
                  std::fprintf(stderr, "engine: sparse attention in prompts: second version (choice 256 threads, 2^x, gate row%s)\n", pf_at2 == 2 ? ", indexer f16" : "");
              }
          }
#endif
#endif
#if defined(TLM_HAS_GDN_TC)
          const char * gt = std::getenv("TIERLM_Q4X_GDN_TC");            // (default 1; 0: the plain scan)
          if (const char * ge = gt && *gt ? gt : "1"; (ge[0] == '1' || ge[0] == '2') && cc_major >= 8 && S == kGdnS &&
              opt(ge[0] == '1' ? (const void *) k_pf_gdn_scan_tc<true> : (const void *) k_pf_gdn_scan_tc<false>, gdn_tc_smem(kGtRowsMax))) {
              pf_gdn_tc = ge[0] - '0';
              std::fprintf(stderr, "engine: DeltaNet's scan in prompts: on the tensor cores%s\n", pf_gdn_tc == 2 ? ", the memory in f16 alone" : "");
          }
#endif
          if (const char * g2 = pf_def("TIERLM_Q4X_PREFILL_GDN2", "1"); g2 && g2[0] && g2[0] != '0') {
#if defined(TLM_HAS_GDN2)
              bool any = false;
              for (const Layer & L : m.layers) any = any || L.kind == DELTANET;
              if (const char * re = std::getenv("TIERLM_Q4X_GDN2_ROWS"); re && std::atoi(re) == 64) gdn2_rb = 64;
              gdn2_bulk = g2[0] == '1' && cc_major >= 9;
              const char * why = g2[0] != '1' && g2[0] != '2' ? "its values are 1 and 2 (2: without bulk copies)"
                  : cc_major < 8 ? "a card without the f16 tensor cores (RTX 30 or later)"
                  : !any || m.nc || m.nm || m.d4 || m.ink ? "this model has no DeltaNet layers read by the Qwen4 prompt reader"
                  : S != kGdnS || m.ssm_conv != 4 ? "written for heads of 128 and 4 convolution taps"
                  : Hk < 1 || Hv % Hk || Hv / Hk > kG2GMax || S % gdn2_rb ? "written for 1 to 4 value heads a key head"
                  : !(gdn2_rb == 32 ? (gdn2_bulk ? opt((const void *) k_pf_gdn2_scan<3, 32, true>, gdn2_smem(32, 3)) : opt((const void *) k_pf_gdn2_scan<3, 32, false>, gdn2_smem(32, 3)))
                                    : (gdn2_bulk ? opt((const void *) k_pf_gdn2_scan<3, 64, true>, gdn2_smem(64, 3)) : opt((const void *) k_pf_gdn2_scan<3, 64, false>, gdn2_smem(64, 3))))
                    ? "the card refused a kernel's shared memory" : nullptr;
              if (why) std::fprintf(stderr, "engine: DeltaNet in prompts: second version asked for, not used: %s\n", why);
              else {
                  pf_gdn2 = g2[0] - '0';
                  std::fprintf(stderr, "engine: DeltaNet in prompts: second version (chunks of 16, f16 packets, %d value rows a block, %s; the exact maximum every %d chunks)\n",
                               gdn2_rb, gdn2_bulk ? "bulk copies" : "16-byte copies", kG2Fresh);
              }
#else
              std::fprintf(stderr, "engine: DeltaNet in prompts: second version asked for, not used: this build has no kernels for it (NVIDIA builds only)\n");
#endif
          }
#if defined(TLM_HAS_MLA_R)
          mla_r = m.mla && cc_major >= 8 && !(ae && ae[0] == '0') && opt((const void *) k_mla_attn_r<KV_F16>, mla_r_smem()) && opt((const void *) k_mla_attn_r<KV_Q8_0>, mla_r_smem()) &&
              opt((const void *) k_mla_attn_r<KV_Q5_0>, mla_r_smem()) && opt((const void *) k_mla_attn_r<KV_Q4_0>, mla_r_smem());
#endif
        }
        if (dense2 && (cc_major < 8 || !opt((const void *) k_wq8_tc2<T_Q8_0, true>, wtc2_d2_smem()))) {
            dense2 = false;
            if (env_asked("TIERLM_Q4X_DENSE2")) std::fprintf(stderr, "engine: TIERLM_Q4X_DENSE2 isn't for this card: the products run as before\n");
        }
        if (attn_one && (!dense2 || !tc_on() || test_amd() || !opt((const void *) k_attn_in<T_BF16>, wtc2_d2_smem()))) {
            attn_one = false;
            if (std::getenv("TIERLM_Q4X_ATTN_ONE")) std::fprintf(stderr, "engine: TIERLM_Q4X_ATTN_ONE asked for, not used: the dense products don't run on the tensor cores' second version here\n");
        }
        if (hc_read && ((cc_major < 8 && !(test_amd() && env_asked("TIERLM_Q4X_HC_READ"))) || !opt((const void *) k_hc_read<2048, 256, 1>, hcr_smem<2048, 256>(1)) ||
                        !opt((const void *) k_hc_read<2048, 256, 8>, hcr_smem<2048, 256>(8)) || !opt((const void *) k_hc_read<2048, 256, 16>, hcr_smem<2048, 256>(16)))) {
            hc_read = false;
            if (env_asked("TIERLM_Q4X_HC_READ")) std::fprintf(stderr, "engine: TIERLM_Q4X_HC_READ isn't for this card: the mixers run as before\n");
        }
        if (xp_on) {                                    // (gate/up keeps 80 KB of stages: past the 48 KB a kernel gets unasked)
            int a = 0, b = 0;
            const bool ok = cc_major >= 9 &&
                cudaFuncSetAttribute((const void *) k_xp_gate_up, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) xp_gu_smem()) == cudaSuccess &&
                cudaFuncSetAttribute((const void *) k_xp_down, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) xp_down_smem()) == cudaSuccess &&
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, (const void *) k_xp_gate_up, kXpThreads, xp_gu_smem()) == cudaSuccess &&
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, (const void *) k_xp_down, kXpThreads, xp_down_smem()) == cudaSuccess && a > 0 && b > 0;
            if (!ok) { (void) cudaGetLastError(); xp_on = false; }
            if (ok && xp_half) {                        // (smaller blocks: how many fit is their own number)
                int c = 0, d = 0;
                xp_half = cudaFuncSetAttribute((const void *) k_xp_gate_up_h, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) xp_gu_smem(true)) == cudaSuccess &&
                          cudaFuncSetAttribute((const void *) k_xp_down_h, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) xp_down_smem(true)) == cudaSuccess &&
                          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&c, (const void *) k_xp_gate_up_h, xp_threads(true), xp_gu_smem(true)) == cudaSuccess &&
                          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&d, (const void *) k_xp_down_h, xp_threads(true), xp_down_smem(true)) == cudaSuccess && c > 0 && d > 0;
                if (xp_half) { a = c; b = d; }
                else { (void) cudaGetLastError(); std::fprintf(stderr, "engine: TIERLM_Q4X_EX_HALF asked for, not used: the card won't take the half-size blocks\n"); }
            }
            xp_fit_gu = a * sms; xp_fit_dn = b * sms;
            if (ok || env_asked("TIERLM_Q4X_EXP2")) std::fprintf(stderr, ok ? "experts: pipelined f16 tensor-core kernels (TIERLM_Q4X_EXP2; %d and %d blocks fit the card)\n"
                                    : "experts: TIERLM_Q4X_EXP2 needs a card with compute capability 9.0 or later; the usual kernels run\n", xp_fit_gu, xp_fit_dn);
        }
#else
        xp_on = false;
#endif
#endif
#if defined(TLM_HIP) || defined(TLM_HOST_EMU)
        for (const char * sw : {"TIERLM_Q4X_PREFILL_BF16", "TIERLM_Q4X_PREFILL_GDN2", "TIERLM_Q4X_PREFILL_I8"})        // (asked for in a build without their kernels: say so)
            if (const char * v = std::getenv(sw); v && v[0] && v[0] != '0') std::fprintf(stderr, "engine: prompts: %s asked for, not used: this build has no kernels for it (NVIDIA builds only)\n", sw);
#endif
        if (!family && ple_late && ple_layer >= 0 && !r_alloc_host((void **) &h_ple_ready, 2 * sizeof(int))) return fail("couldn't pin host memory for the engine");
        if (h_ple_ready) h_ple_ready[0] = 1, h_ple_ready[1] = 0;
        if (hc_read && !r_alloc_host((void **) &h_hcr_gave, sizeof(int))) return fail("couldn't pin host memory for the engine");
        // the arena: sizes first, then pointers
        const size_t need = layout(nullptr);
        mem_note("before the arena, MB of it:", (int) (need >> 20));
        if (family) { arena = o.scratch; if (!arena) return fail("no scratch memory"); r_zero(arena, need, stream); }
        else { if (!r_alloc(&arena, need)) return fail("not enough VRAM for the engine's working memory"); own_arena = true; }
        layout((char *) arena);
        if (hcr_ctr) r_zero(hcr_ctr, 8 * kHcrApart * sizeof(unsigned), stream);
        if (m.plain) { static const std::vector<float> one(WMAX, 1.0f); r_copy(injf, one.data(), one.size() * 4, H2D, stream); }
        if (m.nc || m.nm) { static const float one[4] = {1.0f, 1.0f, 1.0f, 1.0f}; r_copy(nc_one, one, sizeof one, H2D, stream); }
        r_zero(tctk, kTcTk * sizeof(int), stream);     // (the tensor-core tile tickets start at zero; kernels leave them so)
        if (!family) {
            if (m.n_seq > 1 && !r_alloc_host((void **) &h_sh, sizeof(ShCols))) return fail("not enough memory for the step's buffers");
            if (!r_alloc_host((void **) &h_step, sizeof(Step)) || !r_alloc_host((void **) &h_embd, (size_t) WMAX * E * 4) ||
                !r_alloc_host((void **) &h_tok, WMAX * 4) || !r_alloc_host((void **) &h_ple, (size_t) WMAX * (K_ple > 0 ? K_ple : 1) * 4) ||
                !r_alloc_host((void **) &h_logits, (size_t) WMAX * vstride * 4) ||
                !r_alloc_host((void **) &hc_out, sizeof(CheckOut)) || !r_alloc_host((void **) &hc_in, sizeof(CheckIn)) ||
                !r_alloc_host((void **) &hc_q, sizeof(SmpDraftCand) * kSmpRows) || !r_alloc_host((void **) &hc_row, sizeof(SmpRow)) ||
                !r_alloc_host((void **) &h_mstep, sizeof(Step)) || !r_alloc_host((void **) &h_cstep, sizeof(Step)) || !r_alloc_host((void **) &h_cmt, sizeof(Step)) ||
                !r_alloc_host((void **) &hm_ce, (size_t) WMAX * E * 4) || !r_alloc_host((void **) &hm_ch, (size_t) WMAX * HC * E * 4) || !r_alloc_host((void **) &hm_e, (size_t) WMAX * E * 4) ||
                !r_alloc_host((void **) &hm_h, (size_t) WMAX * HC * E * 4) || !r_alloc_host((void **) &hm_hout, (size_t) WMAX * HC * E * 4) ||
                !r_alloc_host((void **) &hm_logit, (size_t) vstride * 4) || !r_alloc_host((void **) &hm_pick, (4 * WMAX + 8) * 4) ||
                !r_alloc_host((void **) &hch_in, sizeof(ChainIn)) || !r_alloc_host((void **) &hch_row, sizeof(SmpRow) * WMAX) ||
                (o.want_picks && !r_alloc_host((void **) &h_picks, (size_t) pick_rows() * WMAX * m.n_expert_used * 4)) ||
                !r_alloc_host((void **) &h_hid, (size_t) WMAX * HC * E * 4) ||
                !r_alloc_host((void **) &h_taps, (size_t) WMAX * (o.tap_layers.size() + 1) * E * 4) ||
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
        mem_note("before the drafter's tables");
        if (m.dfl.on && !family && !dfl_build()) return false;
        if (!ram_build()) return false;
        mem_note("the RAM experts' state made");
        if (family) prof_every = 0;                         // (TIERLM_Q4X_PROF: standalone steps only)
#if !defined(TLM_HOST_EMU)
        if (prof_every) { prof_ev.resize(kProfEv); for (auto & e : prof_ev) cudaEventCreate(&e); }   // (made here, not during a capture)
#endif
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
#if defined(TLM_HAS_PF16)
        if (pf_bf && o.prompts) bf_setup();
        else if (pf_bf) std::fprintf(stderr, "engine: prompts: streams as BF16 asked for, not used: this engine reads no prompts at once\n");
#endif
        if (pf_i8o && !o.prompts) std::fprintf(stderr, "engine: prompts: dense products on tiles with their own scales asked for, not used: this engine reads no prompts at once\n");
        if (pf_gdn2 && !o.prompts) std::fprintf(stderr, "engine: DeltaNet in prompts: second version asked for, not used: this engine reads no prompts at once\n");
        if ((pf_i8 || pf_i8o) && o.prompts) {               // (both places before the load counts what is left; without them the kernels above)
            size_t wide = 0;
            // (the tiles with their own scales: the same bytes for one scale a block, 176 / 144 of them with an offset too)
            auto see = [&](const Mat & w, int n) {
                if (!(w.data || w.nb1) || ftype_ok(w.type)) return;
                if (pf_i8o) { if (const int k = i8o_kind(w.type); k >= 0) wide = std::max(wide, (size_t) gi8o_bytes(n, (int) w.ne0, k == 1)); }
                else wide = std::max(wide, (size_t) gi8_bytes(n, (int) w.ne0));
            };
            for (const Layer & L : m.layers) {
                for (const Mat * w : {&L.qkvz, &L.qkv, &L.z, &L.ba, &L.beta, &L.alpha, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.gate_s, &L.up_s, &L.down_s}) see(*w, pf_cap());
                for (const Mixer * mx : {&L.mix_attn, &L.mix_ffn}) for (const Mat * w : {&mx->di, &mx->down, &mx->inj, &mx->up}) see(*w, std::min(pf_cap(), pf_sub()));
                if (!L.router.data) for (const Mat * w : {&L.gate, &L.up, &L.gate_up, &L.down}) see(*w, pf_cap());
            }
            i8w_room = (size_t) sms * 384 << 10; i8x_room = wide;
            if (!wide) {
                if (pf_i8o) std::fprintf(stderr, "engine: prompts: dense products on tiles with their own scales asked for, not used: no dense matrix of a type they take\n");
                pf_i8 = false; pf_i8o = 0;
            } else if (!r_alloc((void **) &i8w, i8w_room + i8x_room)) {
                i8w = nullptr;
                std::fprintf(stderr, pf_i8o ? "engine: prompts: dense products on tiles with their own scales asked for, not used: no room on the card (%.0f MB)\n"
                                            : "engine: no room for a prompt's products in whole numbers (%.0f MB)\n", (i8w_room + i8x_room) / 1e6);
                pf_i8 = false; pf_i8o = 0;
            } else {
                i8x = i8w + i8w_room;
                if (pf_i8o) std::fprintf(stderr, "engine: prompts: dense products on tiles, each block's own scales (TIERLM_Q4X_PREFILL_I8=%d%s; %.0f MB on the card)\n", pf_i8o,
                                         pf_i8o == 3 ? ": Q8_0 summed in the streamed kernel's order" : "", (i8w_room + i8x_room) / 1e6);
                else std::fprintf(stderr, "engine: prompts: dense products in whole numbers (%.0f MB on the card)\n", (i8w_room + i8x_room) / 1e6);
            }
        }
#endif
#if !defined(TLM_HOST_EMU)
        if ((pf_u8 || pf_st) && o.prompts) {                // (its place, when a dense matrix has a type that is unpacked)
            const char * of = nullptr;
            auto see = [&](const Mat & w) {
                if (!w.data && !w.nb1) return;
                switch (w.type) {
#define X(T) case T: if (gu8_type<T>()) of = qtype_info(T).name; break;
                    Q4_TYPES(X)
#undef X
                    default: break;
                }
            };
            for (const Layer & L : m.layers) {
                for (const Mat * w : {&L.qkvz, &L.qkv, &L.z, &L.ba, &L.beta, &L.alpha, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.gate_s, &L.up_s, &L.down_s}) see(*w);
                for (const Mixer * mx : {&L.mix_attn, &L.mix_ffn}) { see(mx->di); see(mx->down); see(mx->inj); see(mx->up); }
                if (!L.router.data) { see(L.gate); see(L.up); see(L.gate_up); see(L.down); }
            }
            u8_room = (size_t) sms * 384 << 10;
            if (!of && !m.nm) pf_u8 = false;
            else if (!r_alloc((void **) &u8buf, u8_room)) { u8buf = nullptr; pf_u8 = false; std::fprintf(stderr, "engine: no room to unpack weights once a piece (%.0f MB)\n", u8_room / 1e6); }
            else std::fprintf(stderr, "engine: prompts: dense weights (%s) unpacked once a piece (%.0f MB on the card)\n", of ? of : "NVFP4", u8_room / 1e6);
        }
#endif
        if (m.nc) { if (n_gdn > 0 && !nc_commit_table()) return false;
            if (o.prompts && !nc_pf_alloc()) {
                if (!o.ram_fetch) return false;
                std::fprintf(stderr, "engine: long prompts are read 16 tokens at a time (%s)\n", err.c_str());   // (a RAM pool's PC: little RAM to pin)
                err.clear();
                pf_none = true;
                nc_pf_free();
                if (pf_mem) { r_free(pf_mem); pf_mem = nullptr; }
            } }
        else if (m.nm) {
            if (n_gdn > 0 && !nm_commit_table()) return false;
            if (o.prompts && nm_pf_on() && !nc_pf_alloc()) {        // (no room: 16 tokens at a time)
                std::fprintf(stderr, "engine: long prompts are read 16 tokens at a time (%s)\n", err.c_str());
                err.clear();
                pf_none = true;
                nc_pf_free();
                if (pf_mem) { r_free(pf_mem); pf_mem = nullptr; }
            }
        }
        else if (!family && n_gdn > 0 && !(std::getenv("TIERLM_Q4X_COMMIT_ALL") && std::getenv("TIERLM_Q4X_COMMIT_ALL")[0] == '0')) {   // (the null read compute-sanitizer caught was r_alloc's zeroing racing the table's upload, fixed in 3b980be; on again after a clean 5090 run, 0.2 ms saved per check; 0: per-layer launches)
            std::vector<GdnCommitLayer> tab;
            for (int li = 0; li < m.n_layer; ++li) {
                if (gdn_index[li] < 0) continue;
                cur = d_step;
                GdnArgs a = gdn_args(li);
                a.n_dev = &d_cmt->n_keep;
                GdnCommitLayer L{};
                L.g = a; L.conv_state = m.layers[li].conv_state; L.raw = proj[gdn_index[li]]; L.raw_stride = CD + S * Hv;
                L.cd = CD; L.kc = m.ssm_conv; L.acc_dev = &d_cmt->n_keep;
                tab.push_back(L);
            }
            void * t = nullptr;
            if (!r_alloc(&t, tab.size() * sizeof(GdnCommitLayer))) return fail("not enough VRAM for the commit table");
            extra_dev.push_back({t, tab.size() * sizeof(GdnCommitLayer)});
            r_copy(t, tab.data(), tab.size() * sizeof(GdnCommitLayer), H2D, stream);
            std::string e3;
            if (!r_sync(stream, e3)) return fail(e3);
            gdn_tab = (GdnCommitLayer *) t;
        }
        if ((m.mla || (m.plain && !m.gpo && !m.g4)) && !m.rope_ff.empty()) {
            void * t = nullptr;
            const size_t fb = m.rope_ff.size() * sizeof(float);
            if ((int) m.rope_ff.size() != m.n_rot / 2) return fail("rotation divisors of an unexpected count");
            if (!r_alloc(&t, fb)) return fail("not enough VRAM for the rotation's divisors");
            extra_dev.push_back({t, fb});
            r_copy(t, m.rope_ff.data(), fb, H2D, stream);
            std::string e3;
            if (!r_sync(stream, e3)) return fail(e3);
            if (m.mla) mla_ff = (float *) t; else m.rope_ff_dev = (float *) t;
        }
        if (!m.nc && !m.nm && !m.gpo && (!m.ink || ink_pf_on()) && (!m.d4 || d4_pf_on()) && (!m.g4 || g4_pf_refuse().empty()) && o.prompts && (ramx.empty() || (pf_ram_on() && (o.ram_expert || o.ram_fetch) && m.n_expert > 0) || (pf_ram_on() && dn_model())) && !pf_alloc()) {   // (no room: prompts are read 16 tokens at a time)
            std::fprintf(stderr, "engine: long prompts are read 16 tokens at a time (%s)\n", err.c_str());
            err.clear();
            pf_none = true;
            dn_free();
            pf_drop();
        }
        register_ranges(need);
        std::string e2;
        if (!r_sync(stream, e2)) return fail(e2);
#if !defined(TLM_HOST_EMU)
        if (env_asked("TIERLM_Q4X_PROBE") && err.empty()) probe();
#endif
        return err.empty();
    }
#if !defined(TLM_HOST_EMU)
    // TIERLM_Q4X_PROBE=1: once a load, what this card and its driver take for the engine's smallest steps, in the log. A check is some 700 launches in one
    // recorded list and up to 40 words to the processor and back; no Radeon had said what those cost when this was written.
    void probe() {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        constexpr int N = 1000, R = 200;
        void * d = nullptr, * hb = nullptr, * db = nullptr;
        if (!r_alloc(&d, 64)) return;
        if (!r_alloc_mapped(&hb, &db, 64)) { r_free(d); std::fprintf(stderr, "engine: probe: no mapped memory\n"); return; }
        std::string e2;
        const std::string err0 = err;
        auto nop = [&] { go("k_probe_nop", k_probe_nop, dim3(1), dim3(32), 0, (int *) d); };
        nop();
        bool ok = r_sync(stream, e2);
        double one_l = 0, one_a = 0, g_l = 1e9, g_a = 1e9, each = 0, trip[2] = {};
        if (ok) {
            const auto t0 = clk::now();
            for (int i = 0; i < N; ++i) nop();
            const auto t1 = clk::now();
            ok = r_sync(stream, e2);
            one_l = ms(t0, t1); one_a = ms(t0, clk::now());
        }
        bool graph = false;
        if (ok) {
            cudaGraph_t g = nullptr; cudaGraphExec_t gx = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                for (int i = 0; i < N; ++i) nop();
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g && cudaGraphInstantiateWithFlags(&gx, g, 0) == cudaSuccess) {
                    graph = true;
                    for (int t = 0; t < 4 && graph; ++t) {
                        const auto t0 = clk::now();
                        graph = cudaGraphLaunch(gx, stream) == cudaSuccess;
                        const auto t1 = clk::now();
                        graph = r_sync(stream, e2) && graph;
                        if (t > 0) { g_l = std::min(g_l, ms(t0, t1)); g_a = std::min(g_a, ms(t0, clk::now())); }   // (the first play is left out)
                    }
                    cudaGraphExecDestroy(gx);
                }
                if (g) cudaGraphDestroy(g);
            }
            if (!graph) (void) cudaGetLastError();
        }
        if (ok) {
            const auto t0 = clk::now();
            for (int i = 0; i < R && ok; ++i) { nop(); ok = r_sync(stream, e2); }
            each = ms(t0, clk::now()) * 1000.0 / R;
        }
        int late = 0;
        for (int w = 0; w < 2 && ok; ++w) {                 // the card's clock asked at every look, then at every 32nd
            volatile uint32_t * box = (volatile uint32_t *) hb;
            const auto t0 = clk::now();
            for (int i = 1; i <= R && ok; ++i) {
                const uint32_t seq = (uint32_t) (w * R + i);
                go("k_probe_wait", k_probe_wait, dim3(1), dim3(32), 0, (volatile uint32_t *) db, seq, r_timeout > 0 ? r_timeout : mbx_ticks(2000.0), w ? 32 : 1);
                r_kick(stream);
                const auto s0 = clk::now();
                while (box[0] != seq && ms(s0, clk::now()) < 500.0) {}
                if (box[0] != seq) ++late;                  // (the card's word never came while its kernel ran)
                std::atomic_thread_fence(std::memory_order_seq_cst);
                box[1] = seq;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                ok = r_sync(stream, e2);
            }
            trip[w] = ms(t0, clk::now()) * 1000.0 / R;
        }
        (void) r_sync(stream, e2);
        r_free(d); cudaFreeHost(hb);
        if (!ok || !err.empty()) { std::fprintf(stderr, "engine: probe: the card did not run it: %s\n", err.empty() ? e2.c_str() : err.c_str()); err = err0; return; }
        std::fprintf(stderr, "engine: probe: %d empty launches one by one: %.2f ms to hand over, %.2f ms until done (%.1f us each)\n", N, one_l, one_a, one_a * 1000.0 / N);
        if (graph) std::fprintf(stderr, "engine: probe: the same as one recorded list: %.2f ms to hand over, %.2f ms until done (%.1f us each)\n", g_l, g_a, g_a * 1000.0 / N);
        else std::fprintf(stderr, "engine: probe: a recorded list of %d launches: the card refused it\n", N);
        std::fprintf(stderr, "engine: probe: one launch, waited for: %.1f us; with a word to the processor and back: %.1f us, %.1f with the clock asked every 32nd look%s\n",
                     each, trip[0], trip[1], late ? "; THE CARD'S WORD CAME LATE (its kernel had to give up first)" : "");
    }
#endif
    // ---- the card's share of the experts in RAM ----
    // TIERLM_RAMX_SHARE=n: at most n experts a layer and step brought over by the card itself (0 or not set: none, the worker does them all). "auto": 8 where
    // the card reads the PC's memory at 35 GB/s or more, measured at load (PCIe 5.0 x16; slower ones aren't tuned).
    // TIERLM_RAMX_SHARE_A, _B: of R experts in RAM it takes R A - B
    int share_max = 0; bool share_auto = false; float share_a = 0.38f, share_b = 0.5f;
    uint8_t * share_mem = nullptr; int * share_list = nullptr;
    // where the layer's experts in RAM lie now (the caller syncs)
    bool ram_places(Ramx & rx) {
        if (!rx.parts) return true;
        for (int e = 0; e < m.n_expert; ++e) {
            if (rx.so_host[(size_t) e] >= 0) continue;
            const uint8_t * at[4] = {};
            if (!o.ram_expert(o.ram_expert_user, rx.layer, e, at)) return false;
            for (int q = 0; q < rx.parts; ++q) {
                const uint8_t * w = at[rx.which[q]];
                const int64_t off = w ? (int64_t) (w - rx.src_h[q]) : 1;
                if (off % rx.part_bytes[q] || (q > 0 && off / rx.part_bytes[q] != rx.ram_host[(size_t) e])) return false;
                rx.ram_host[(size_t) e] = (int32_t) (off / rx.part_bytes[q]);
            }
        }
        r_copy(rx.ram_of, rx.ram_host.data(), rx.ram_host.size() * 4, H2D, stream);
        return true;
    }
    void share_args(const Ramx & rx, MbxFetchArgs & fa, uint8_t ** where) const {
        std::memset(&fa, 0, sizeof fa);
        fa.fetch = share_list; fa.ram_of = rx.ram_of; fa.parts = rx.parts;
        uint8_t * at = share_mem;
        for (int q = 0; q < rx.parts; ++q) {
            fa.src[q] = rx.src[q]; fa.bytes[q] = rx.part_bytes[q]; fa.dst[q] = at;
            if (where) where[rx.which[q]] = at;
            at += (rx.part_bytes[q] * share_max + 255) / 256 * 256;
        }
        if (rx.sc_all && rx.sc_dev) { fa.sc_id = rx.sc_all; fa.sc = rx.sc_dev; }
        fa.n_expert = m.n_expert; fa.sc_stride = rx.cap + share_max; fa.cap2 = rx.cap;
    }
    void share_build() {
#if !defined(TLM_HOST_EMU)
        if (!share_max || !o.ram_expert) return;
        int64_t most = 0;
        int on = 0;
        for (Ramx & rx : ramx) {
            const Layer & L = m.layers[(size_t) rx.layer];
            if (rx.cap < 1) continue;
            const Mat * const w[4] = {&L.gate_up, &L.gate, &L.up, &L.down};
            int first = -1;
            for (int e = 0; e < m.n_expert && first < 0; ++e) if (rx.so_host[(size_t) e] < 0) first = e;
            const uint8_t * at[4] = {};
            if (first < 0 || !o.ram_expert(o.ram_expert_user, rx.layer, first, at)) continue;
            int n = 0; int64_t sum = 0; bool ok = true;
            for (int q = 0; q < 4 && ok; ++q) {
                if (!at[q]) continue;
                void * dv = nullptr;
                ok = w[q]->data && w[q]->nb2 > 0 && w[q]->nb2 % 16 == 0 && (uintptr_t) at[q] % 16 == 0 && cudaHostGetDevicePointer(&dv, (void *) at[q], 0) == cudaSuccess && dv;
                if (!ok) { (void) cudaGetLastError(); break; }               // (not pinned: the card can't read it)
                rx.which[n] = q; rx.src_h[n] = at[q]; rx.src[n] = (const uint8_t *) dv; rx.part_bytes[n] = (int64_t) w[q]->nb2; ++n;
                sum += ((int64_t) w[q]->nb2 * share_max + 255) / 256 * 256;
            }
            if (!ok || n < 2) continue;
            void * ro = nullptr, * sa = nullptr;
            if (!r_alloc(&ro, (size_t) m.n_expert * 4)) continue;
            extra_dev.push_back({ro, (size_t) m.n_expert * 4});
            if (rx.sc_dev) {
                if (!r_alloc(&sa, (size_t) 4 * m.n_expert * 4)) continue;
                extra_dev.push_back({sa, (size_t) 4 * m.n_expert * 4});
                std::vector<float> all((size_t) 4 * m.n_expert, 1.0f);
                for (int k = 0; k < 4; ++k) if (!rx.sc_id[k].empty()) std::copy(rx.sc_id[k].begin(), rx.sc_id[k].end(), all.begin() + (size_t) k * m.n_expert);
                r_copy(sa, all.data(), all.size() * 4, H2D, stream);
                std::string e2; if (!r_sync(stream, e2)) return;
            }
            rx.ram_of = (int32_t *) ro; rx.sc_all = (float *) sa; rx.ram_host.assign((size_t) m.n_expert, 0);
            rx.parts = n;
            if (!ram_places(rx)) { rx.parts = 0; continue; }
            most = std::max(most, sum); ++on;
        }
        void * a = nullptr, * b = nullptr;
        if (on && r_alloc(&a, (size_t) most + 256)) extra_dev.push_back({a, (size_t) most + 256});
        if (on && a && r_alloc(&b, (size_t) (1 + share_max) * 4)) extra_dev.push_back({b, (size_t) (1 + share_max) * 4});
        if (!a || !b) { for (Ramx & rx : ramx) rx.parts = 0; return; }
        share_mem = (uint8_t *) (((uintptr_t) a + 255) / 256 * 256); share_list = (int *) b;
        if (share_auto) {                                       // how fast does the card read them?
            const Ramx * rx = nullptr;
            for (const Ramx & r : ramx) if (r.parts) { rx = &r; break; }
            std::vector<int> l(1 + (size_t) share_max, 0);
            for (int e = 0; e < m.n_expert && l[0] < share_max; ++e) if (rx->so_host[(size_t) e] < 0) l[(size_t) ++l[0]] = e;
            r_copy(share_list, l.data(), l.size() * 4, H2D, stream);
            MbxFetchArgs fa; double bytes = 0;
            share_args(*rx, fa, nullptr);
            for (int q = 0; q < rx->parts; ++q) bytes += (double) rx->part_bytes[q] * l[0];
            std::string e2; double best = 0;
            if (!r_sync(stream, e2)) { for (Ramx & r : ramx) r.parts = 0; return; }
            for (int i = 0; i < 40; ++i) {                      // (an idle link needs a moment to wake)
                const auto t0 = std::chrono::steady_clock::now();
                k_mbx_fetch<<<dim3(336), dim3(128), 0, stream>>>(fa);
                if (!r_sync(stream, e2)) { for (Ramx & r : ramx) r.parts = 0; return; }
                best = std::max(best, bytes / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 1e9);
            }
            ram_scales(ramx[(size_t) (rx - ramx.data())], rx->so_host.data());
            if (best < 35) {
                for (Ramx & r : ramx) r.parts = 0;
                std::fprintf(stderr, "engine: experts in RAM: the processor does them all (the card reads RAM at %.0f GB/s)\n", best);
                return;
            }
        }
        std::fprintf(stderr, "engine: experts in RAM: the card brings over some itself in %d layers, %d a layer at most (%.0f MB of scratch)\n", on, share_max, most / 1048576.0);
#endif
    }
    // The split layers' mailboxes (mapped), slot_of copies and kernel state, and the shared scratch
    bool ram_build() {
        if (const char * e = std::getenv("TIERLM_RAMX_SHARE"); e && *e) {
            share_auto = !std::strcmp(e, "auto");
            share_max = share_auto ? 8 : std::max(0, std::min(32, std::atoi(e)));
        }
        if (const char * e = std::getenv("TIERLM_RAMX_SHARE_A"); e && *e) share_a = (float) std::atof(e);
        if (const char * e = std::getenv("TIERLM_RAMX_SHARE_B"); e && *e) share_b = (float) std::atof(e);
        if (m.nc || m.nm || m.gpo || m.ink || m.g4 || m.n_expert < 2) share_max = 0;      // (their steps have expert launches of their own)
        ramx_of.assign((size_t) m.n_layer + 1, -1);
        const bool dense = m.plain && m.n_expert == 0;           // (a dense model's feed-forward part: one expert, always picked)
        const int NU = dense ? 1 : m.n_expert_used, NE = dense ? 1 : m.n_expert, XW = m.nc || m.nm ? m.latent : E;   // (the experts' own width)
        for (int li = 0; li < m.n_layer; ++li) {
            Layer & L = m.layers[(size_t) li];
            if (!L.slot_of) continue;
            Ramx rx;
            rx.layer = li;
            rx.bytes = mbx_size(NU, WMAX, XW, XW);
            void * dv = nullptr;
            if (!r_alloc_mapped(&rx.host, &dv, rx.bytes)) return fail("couldn't map host memory for the RAM experts' mailbox");
            rx.dev = (Mailbox *) dv;
            Mailbox * mb = (Mailbox *) rx.host;
            mb->n_used = NU; mb->x_dim = XW; mb->out_dim = XW; mb->max_tok = WMAX;
            void * so = nullptr, * st = nullptr;
            if (!r_alloc(&so, (size_t) NE * 4) || !r_alloc(&st, MBX_ST_INTS * 4)) return fail("not enough VRAM for the RAM experts' state");
            rx.slot_of = (int32_t *) so; rx.st = (int *) st;
            rx.so_host.assign(L.slot_of, L.slot_of + NE);
            r_copy(rx.slot_of, L.slot_of, (size_t) NE * 4, H2D, stream);
            rx.cap = dense ? 0 : (int) L.down.ne2;
            const float ** const sc[4] = {&L.sc_gu, &L.sc_gate, &L.sc_up, &L.sc_down};
            for (int k = 0; k < 4; ++k) if (*sc[k]) rx.sc_id[k].assign(*sc[k], *sc[k] + m.n_expert);   // (a layer wholly in RAM too: a prompt's experts need them)
            if (rx.cap < 1) L.sc_gu = L.sc_gate = L.sc_up = L.sc_down = nullptr;
            if (L.sc_gu || L.sc_gate || L.sc_up || L.sc_down) {
                void * sd = nullptr;
                if (!r_alloc(&sd, (size_t) 4 * (rx.cap + share_max) * 4)) {
                    r_free(rx.slot_of); r_free(rx.st); r_free_host(rx.host);
                    return fail("not enough VRAM for the RAM experts' scales");
                }
                rx.sc_dev = (float *) sd;
                rx.sc_slot.resize((size_t) 4 * (rx.cap + share_max));
                for (int k = 0; k < 4; ++k)
                    if (*sc[k]) *sc[k] = rx.sc_dev + (size_t) k * (rx.cap + share_max);
            }
            if (m.gpo && rx.cap > 0) {
                void * eo = nullptr;
                if (!r_alloc(&eo, (size_t) rx.cap * 4)) return fail("not enough VRAM for the RAM experts' state");
                rx.exp_of = (int32_t *) eo; rx.exp_host.assign((size_t) rx.cap, 0);
            }
            ramx_of[(size_t) li] = (int) ramx.size();
            ramx.push_back(std::move(rx));
            ram_scales(ramx.back(), L.slot_of);
            ram_experts(ramx.back(), L.slot_of);
        }
        if (ramx.empty()) return true;
        void * a = nullptr, * b = nullptr, * c = nullptr;
        if (!r_alloc(&a, (size_t) WMAX * NU * 4) || !r_alloc(&b, (size_t) WMAX * NU * 4) || !r_alloc(&c, (size_t) WMAX * E * 4))
            return fail("not enough VRAM for the RAM experts' scratch");
        r_selv = (int *) a; r_where = (int *) b; r_ydummy = (float *) c;
        if (dense) {                                        // (the pick's list: expert 0 with weight 1 for every token)
            void * z = nullptr, * w1 = nullptr;
            if (!r_alloc(&z, WMAX * 4) || !r_alloc(&w1, WMAX * 4)) return fail("not enough VRAM for the RAM experts' scratch");
            extra_dev.push_back({z, WMAX * 4}); extra_dev.push_back({w1, WMAX * 4});
            r_sel0 = (int *) z; r_one = (float *) w1;
            static const std::vector<float> one(WMAX, 1.0f);
            r_copy(r_one, one.data(), WMAX * 4, H2D, stream);
        }
        int khz = 0;
#if defined(TLM_HIP) && !defined(TLM_HOST_EMU)
        if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, o.device) != hipSuccess) khz = 100000;
#endif
        r_timeout = mbx_ticks(o.ram_wait_ms, khz);
        std::string e2;
        share_build();
        if (!r_sync(stream, e2)) return fail(e2);          // (the maps and scales are there before the first step)
        return err.empty();
    }
    void * ram_mailbox(int layer) override {
        for (Ramx & rx : ramx) if (rx.layer == layer) return rx.host;     // (also a part that replies run on the card: dn_lend)
        return nullptr;
    }
    int set_slot_of(int layer, const int32_t * so) override {
        const int i = layer >= 0 && layer < (int) ramx_of.size() ? ramx_of[(size_t) layer] : -1;
        if (i < 0 || !so) { err = "set_slot_of: not a split layer"; return 1; }
        for (int e = 0; e < m.n_expert; ++e)
            if (so[e] >= ramx[(size_t) i].cap) { err = "set_slot_of: a VRAM slot past the slot array"; return 1; }
        r_copy(ramx[(size_t) i].slot_of, so, (size_t) m.n_expert * 4, H2D, stream);
        ramx[(size_t) i].so_host.assign(so, so + m.n_expert);
        ram_scales(ramx[(size_t) i], so);
        ram_experts(ramx[(size_t) i], so);
        if (!ram_places(ramx[(size_t) i])) { err = "set_slot_of: an expert isn't where the card can read it"; return 1; }
        std::string e2;
        if (!r_sync(stream, e2)) { err = e2; return 1; }
        return 0;
    }
    // The drafter's own memory besides the arena: F32 copies of its small vectors, the selector's codebooks on the
    // card, pinned rows; the ring's positions start unseen
    const float * dfl_f32(const DflVec & v, const char * what) {
        if (!v.data || v.n <= 0) { fail(std::string("the drafter's ") + what + " is missing"); return nullptr; }
        if (v.type == T_F32) return (const float *) v.data;
        void * f = nullptr;
        if (!r_alloc(&f, (size_t) v.n * 4)) { fail("not enough VRAM for the drafter"); return nullptr; }
        dfl_extra.push_back({f, (size_t) v.n * 4});
        const unsigned g = (unsigned) ((v.n + 255) / 256);
        if (v.type == T_F16) go("k_to_f32<1>", k_to_f32<T_F16>, dim3(g), dim3(256), 0, (const uint8_t *) v.data, (float *) f, v.n);
        else if (v.type == T_BF16) go("k_to_f32<30>", k_to_f32<T_BF16>, dim3(g), dim3(256), 0, (const uint8_t *) v.data, (float *) f, v.n);
        else { fail(std::string("the drafter's ") + what + " is of an unexpected type"); return nullptr; }
        return (const float *) f;
    }
    bool dfl_build() {
        const Drafter & d = m.dfl;
        const int cw = std::min(WMAX, d.window);
        dfl_cap = cw;
        if (!r_alloc_host((void **) &h_din, sizeof(DflIn)) || !r_alloc_host((void **) &h_dinc, sizeof(DflIn)) || !r_alloc_host((void **) &h_dtaps, (size_t) cw * TW * 4) ||
            !r_alloc_host((void **) &h_dout, (size_t) (2 * WMAX + 2 * WMAX * DFL_KMAX) * 4) || !r_alloc_host((void **) &h_demb, (size_t) E * 4))
            return fail("couldn't pin host memory for the drafter");
        if (dfl_prompt) {                                // (without this memory a prompt's rows go the old way)
            bool ok = r_alloc_host((void **) &h_drows, (size_t) kDflRounds * cw * TW * 4) && r_alloc_host((void **) &h_dsc, kDflRounds * sizeof(Step));
#if !defined(TLM_HOST_EMU)
            for (auto & ev : dfl_ev) if (ok && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) { (void) cudaGetLastError(); ev = nullptr; ok = false; }
#endif
            if (!ok && h_drows) { r_free_host(h_drows); h_drows = nullptr; }
        }
        dfl_hnorm = dfl_f32(d.hidden_norm, "hidden norm"); dfl_norm = dfl_f32(d.norm, "norm");
        for (const DflLayer & L : d.layers)
            dflf.push_back({dfl_f32(L.in_norm, "input norm"), dfl_f32(L.post_norm, "post-attention norm"), dfl_f32(L.q_norm, "q norm"),
                            dfl_f32(L.k_norm, "k norm"), dfl_f32(L.aconv_base, "attention convolution"), dfl_f32(L.mconv_base, "MLP convolution")});
        if (dfl_beside) {                                 // (without this memory the host stays between: bs_ready says so)
            if (!r_alloc_host((void **) &h_bin, sizeof(DflNextIn))) h_bin = nullptr;
            d_bin = h_bin;
#if defined(TLM_HIP)
            void * db = nullptr;
            if (h_bin && r_alloc(&db, sizeof(DflNextIn))) { dfl_extra.push_back({db, sizeof(DflNextIn)}); d_bin = (DflNextIn *) db; }
            else if (h_bin) { r_free_host(h_bin); h_bin = nullptr; }
#endif
        }
        const size_t cb = (size_t) m.n_vocab * d.sel_rank * 2;
        void * pr = nullptr, * su = nullptr;
        if (!r_alloc(&pr, cb) || !r_alloc(&su, cb)) { if (pr) r_free(pr); return fail("not enough VRAM for the drafter's selector"); }
        dfl_extra.push_back({pr, cb}); dfl_extra.push_back({su, cb});
        r_copy(pr, d.pred, cb, H2D, stream); r_copy(su, d.succ, cb, H2D, stream);
        d_pred = (const uint16_t *) pr; d_succ = (const uint16_t *) su;
        std::vector<int> unseen((size_t) d.window, -1);
        r_copy(ring_pos, unseen.data(), unseen.size() * 4, H2D, stream);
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
        if (!family) TAKE(d_cmt, Step, 1);
        if (!family && m.n_seq > 1) TAKE(d_sh, ShCols, 1);
        if (m.mtp.on) {
            TAKE(d_mstep, Step, 1); TAKE(d_cstep, Step, 1); TAKE(m_e, float, Wn * E); TAKE(m_h, float, Wn * HC * E); TAKE(m_a, float, Wn * E);
            TAKE(m_hout, float, Wn * HC * E); TAKE(m_logits, float, Wn * vstride); TAKE(m_pick, float, 2 * Wn + 4);
            if (!family) TAKE(ch_in, ChainIn, 1);
            TAKE(m_enq, A8g, Wn * E / 32); TAKE(m_hnq, A8g, Wn * HC * E / 32);
            if (m.mtp.draft_vocab > 0) TAKE(sh_full, float, 2 * Wn + 4);
        }
        sh_cap = std::max(m.mtp.on ? m.mtp.draft_vocab : 0, m.dfl.on && !family ? m.dfl.draft_vocab : 0);
        if (sh_cap > 0) {
            TAKE(sh_head, uint8_t, (size_t) sh_cap * m.head.nb1); TAKE(sh_ids, int32_t, sh_cap);
            TAKE(sh_n, int, 4); TAKE(sh_logits, float, sh_cap);
        }
        if (m.dfl.on && !family) {                       // the drafter: context rows, ring, block, head, walk
            const Drafter & d = m.dfl;
            const int KD = d.n_kv * d.head_dim, QD = d.n_head * d.head_dim, B = d.block, S1 = B - 1, G = E / d.conv_group;
            const int cw = std::min(WMAX, d.window);
            TW = d.n_taps * E;
            TAKE(d_din, DflIn, 1); TAKE(dtap, float, (size_t) cw * TW); TAKE(dtapq, A8g, (size_t) cw * TW / 32);
            TAKE(dx, float, (size_t) cw * E); TAKE(dxq, A8g, (size_t) cw * E / 32); TAKE(dk, float, (size_t) cw * KD); TAKE(dv, float, (size_t) cw * KD);
            rk.assign(d.layers.size(), nullptr); rv.assign(d.layers.size(), nullptr);
            for (size_t l = 0; l < d.layers.size(); ++l) { TAKE(rk[l], uint16_t, (size_t) d.window * KD); TAKE(rv[l], uint16_t, (size_t) d.window * KD); }
            TAKE(ring_pos, int, d.window);
            TAKE(bres, float, (size_t) B * E); TAKE(bhid, float, (size_t) B * E); TAKE(bx, float, (size_t) B * E); TAKE(bx2, float, (size_t) B * E);
            TAKE(bemb, float, (size_t) B * E); TAKE(btmp, float, (size_t) B * E);
            TAKE(bca, float, (size_t) B * 2 * d.conv_taps * G); TAKE(bcm, float, (size_t) B * 2 * d.conv_taps * G);
            TAKE(bq, float, (size_t) B * QD); TAKE(bk, float, (size_t) B * KD); TAKE(bv, float, (size_t) B * KD); TAKE(bo, float, (size_t) B * QD);
            TAKE(bg, float, (size_t) B * d.ffn); TAKE(bu, float, (size_t) B * d.ffn);
            TAKE(bxq, A8g, (size_t) B * E / 32); TAKE(bx2q, A8g, (size_t) B * E / 32); TAKE(boq, A8g, (size_t) B * QD / 32); TAKE(bmq, A8g, (size_t) B * d.ffn / 32);
            TAKE(dlog, float, (size_t) S1 * std::max(vstride, sh_cap)); TAKE(dval, float, (size_t) S1 * d.sel_k);
            dtop_pieces = (std::max(m.n_vocab, sh_cap) + DFL_TOP_PIECE - 1) / DFL_TOP_PIECE;
            {   // the split attention's sizes: query heads a block (a divisor of the group), ring rows a piece, pieces
                const int G = d.n_head / d.n_kv, D = d.head_dim;
                datt_gb = G;
                while (datt_gb > 1 && (G % datt_gb || datt_gb * B * D > DFL_AP_QF)) --datt_gb;
                datt_rows = std::min({256, DFL_AP_HALVES / (D + 2), DFL_AP_SC / (datt_gb * B)});
                datt_npc = (d.window + datt_rows - 1) / datt_rows + 1;
            }
            TAKE(datt_m, float, (size_t) d.n_head * B * datt_npc); TAKE(datt_l, float, (size_t) d.n_head * B * datt_npc);
            TAKE(datt_acc, float, (size_t) d.n_head * B * datt_npc * d.head_dim);
            TAKE(dtpv, float, (size_t) S1 * dtop_pieces * d.sel_k); TAKE(dtpi, int32_t, (size_t) S1 * dtop_pieces * d.sel_k);
            TAKE(dproj, float, (size_t) S1 * d.sel_rank);
            // the guess's results in h_dout's layout, so one copy brings them back: tokens, sureness, candidates, probabilities
            TAKE(dout, float, (size_t) 2 * WMAX + 2 * WMAX * DFL_KMAX);
            dtoks = (int32_t *) dout; dsure = dout + WMAX; dids = (int32_t *) (dout + 2 * WMAX); dqp = dout + 2 * WMAX + WMAX * DFL_KMAX;
        }
        if (m.sn) { TAKE(X2, float, Wn * sn::kMS * E); TAKE(injf2, float, Wn * sn::kMS); TAKE(sn_part, float, Wn * (sn::kMS * E / sn::kSlice) * (sn::kRows + 1)); }
        TAKE(X, float, Wn * HC * E); TAKE(xn, float, Wn * HC * E); TAKE(xq, A8g, Wn * HC * E / 32);
        TAKE(sd, float, Wn * HC * m.hc_rank); TAKE(inj, float, Wn * HC * HC); TAKE(injf, float, Wn * HC);
        TAKE(h, float, Wn * E); TAKE(hq, A8g, Wn * E / 32);
        proj.assign((size_t) n_gdn, nullptr); dcv.assign((size_t) n_gdn, nullptr); bab.assign((size_t) n_gdn, nullptr);
        for (int g = 0; g < n_gdn; ++g) {
            TAKE(proj[g], float, Wn * (m.nc ? nc_ps() : CD + S * Hv)); TAKE(dcv[g], float, Wn * CD); TAKE(bab[g], float, Wn * 2 * Hv);
        }
        TAKE(dno, float, Wn * S * Hv); TAKE(dncnt, int, Hv > 0 ? Hv : 1);
        TAKE(oq, A8g, Wn * oq_cols());
        TAKE(qg, float, Wn * 2 * nh * hd); TAKE(kk, float, Wn * nkv * hd); TAKE(vv, float, Wn * nkv * hd); TAKE(qbuf, float, Wn * nh * hd);
        const int QD = m.qsa_heads * m.qsa_dim > 0 ? m.qsa_heads * m.qsa_dim : 1;
        TAKE(iq, float, Wn * QD); TAKE(ik, float, Wn * (m.qsa_dim > 0 ? m.qsa_dim : 1)); TAKE(iqbuf, float, Wn * QD);
        TAKE(score, float, Wn * ss); TAKE(qsel, int, Wn * top); TAKE(qinfo, int, Wn * 2);
        if (m.mla) { TAKE(mla_qa, float, Wn * std::max(32, m.q_lora)); TAKE(mla_qaq, A8g, Wn * std::max(32, m.q_lora) / 32); TAKE(mla_o, float, Wn * nh * kMlaR); }
        TAKE(part_o, float, Wn * nh * (m.mla ? mla_split() * kMlaR : att_split * hd)); const size_t halves = m.g4 ? 2 : 1;                // (512-wide heads: two halves)
        TAKE(part_m, float, Wn * nh * att_split * halves); TAKE(part_l, float, Wn * nh * att_split * halves);
        if (m.nc || m.nm) {
            size_t fw = (size_t) m.n_ff_shexp;
            for (const Layer & L : m.layers) fw = std::max(fw, (size_t) L.nc.up_d.ne1);
            TAKE(nc_one, float, 4);
            TAKE(ya, float, Wn * E); TAKE(yb, float, Wn * E); TAKE(h2, float, Wn * E); TAKE(h2q, A8g, Wn * E / 32); TAKE(lnq, A8g, Wn * E / 32);
            TAKE(ffu, float, Wn * fw); TAKE(ffq, A8g, Wn * fw / 32); TAKE(lat, float, Wn * m.latent); TAKE(latq, A8g, Wn * m.latent / 32);
            TAKE(moe, float, Wn * m.latent); TAKE(moeq, A8g, Wn * m.latent / 32); TAKE(iwt, float, Wn * m.qsa_heads);
        }
        if (m.g4) {
            const size_t P = (size_t) std::max(32, m.g4_ple), pl = m.g4_ple > 0 ? P * m.n_layer : 32;
            TAKE(g4_st, g4::Step, 1); TAKE(g4_sel, int, Wn * std::max(1, m.n_swa)); TAKE(g4_info, int, Wn * 2);
            TAKE(g4_y1, float, Wn * E); TAKE(g4_y2, float, Wn * E); TAKE(g4_rn, float, Wn * E); TAKE(g4_en, float, Wn * E); TAKE(g4_rq, A8g, Wn * E / 32); TAKE(g4_eq, A8g, Wn * E / 32);
            TAKE(g4_gt, float, m.muse ? Wn * nh * hd : 32);
            TAKE(g4_pq, A8g, Wn * P / 32); TAKE(g4_pg, float, Wn * P); TAKE(g4_pp, float, Wn * P * g4::kGateParts); TAKE(g4_pr, float, Wn * pl); TAKE(g4_pl, float, Wn * pl);
        }
        if (m.d4) {
            const size_t ql = (size_t) m.q_lora, ol = (size_t) m.d4_og * m.d4_ol, id = (size_t) std::max(1, m.qsa_dim);
            TAKE(d4_part, float, Wn * (HC * E / d4::kSlice) * (d4::kRows + 1)); TAKE(d4_qa, float, Wn * ql); TAKE(d4_qaq, A8g, Wn * ql / 32); TAKE(d4_iqr, float, Wn * QD);
            TAKE(d4_raw[0], float, Wn * 2 * hd); TAKE(d4_raw[1], float, Wn * 2 * hd); TAKE(d4_raw[2], float, Wn * 2 * id); TAKE(d4_raw[3], float, Wn * 2 * id);
            TAKE(d4_iw, float, Wn * std::max(1, m.qsa_heads)); TAKE(d4_oa, float, Wn * ol); TAKE(d4_oaq, A8g, Wn * ol / 32);
        }
        if (m.ink) {
            ink_b.assign(ink_bufs(), nullptr);
            for (float *& b : ink_b) TAKE(b, float, Wn * E);
            for (int j = 0; j < 3; ++j) { TAKE(ink_h[j], float, Wn * E); TAKE(ink_hq[j], A8g, Wn * E / 32); TAKE(ink_c[j], float, Wn * E); TAKE(ink_g[j], float, Wn * E); TAKE(ink_ci[j], float, Wn); }
            for (int j = 0; j < 4; ++j) { TAKE(ink_m[j], float, Wn * E); TAKE(ink_mi[j], float, Wn); }
            TAKE(ink_raw, float, Wn * ink_rs()); TAKE(ink_bias, float, Wn * nh * std::max(m.ink_ext, m.n_swa)); TAKE(ink_d, float, Wn * 3 * kInkRank); TAKE(ink_y, float, Wn * E);
        }
        if (m.gpo) { TAKE(g_st, gpo::Step, 1); TAKE(g_sel, int, Wn * std::max(1, m.n_swa)); TAKE(g_info, int, Wn * 2); }
        if (o.want_picks && !family) TAKE(picks, int32_t, (size_t) pick_rows() * Wn * m.n_expert_used);
        TAKE(rlog, float, Wn * (m.n_expert + 1)); TAKE(sgraw, float, Wn); TAKE(sel, int, Wn * m.n_expert_used); TAKE(wsel, float, Wn * m.n_expert_used);
        TAKE(actq, A8g, Wn * (m.n_expert_used + 1) * std::max(m.n_ff_exp, m.n_ff_shexp) / 32);   // [c][topk + 1][max(F, Fs) / 32]: the library's layout (shared slot last)
        TAKE(shg, float, Wn * ff_w()); TAKE(shu, float, Wn * ff_w()); TAKE(ysh, float, Wn * E);
        const int K = K_ple > 0 ? K_ple : 32;
        TAKE(ple_in, float, Wn * K); TAKE(pleq, A8g, Wn * K / 32); TAKE(pkey, float, Wn * HC * E); TAKE(pval, float, Wn * E); TAKE(pg, float, Wn * HC * E);
        TAKE(embd, float, Wn * E); TAKE(tok, int32_t, Wn);
        if (o.want_hidden) TAKE(hid, float, Wn * HC * E);
        if (!family) {
            TAKE(smp_scr, uint8_t, smp_scratch_bytes(kSmpRows, m.n_vocab)); TAKE(c_in, CheckIn, 1);
            TAKE(c_q, SmpDraftCand, kSmpRows); TAKE(c_out, CheckOut, 1);
        }
        if (!o.tap_layers.empty()) TAKE(taps, float, Wn * o.tap_layers.size() * E);
        if (!family) TAKE(logits, float, Wn * vstride);
        TAKE(idxk, float, Wn * (m.n_qsa > 0 ? m.n_qsa * m.qsa_dim : 1));
        TAKE(rcnt, int, 1); TAKE(ecnt, int, E / 32 > 0 ? E / 32 : 1); TAKE(eplan, int, router_plan_ints(m.n_expert_used)); TAKE(tcws, float, kTcWs); TAKE(tctk, int, kTcTk);
        if (env_on("TIERLM_Q4X_HC_READ") || env_asked("TIERLM_Q4X_HC_ST")) { TAKE(hcr_part, float, Wn * 2 * HC * (m.hc_rank + 8)); TAKE(hcr_ssq, float, Wn * 2 * HC); TAKE(hcr_ctr, unsigned, 8 * kHcrApart); }
        if (std::getenv("TIERLM_Q4X_HC_FUSED") && std::getenv("TIERLM_Q4X_HC_FUSED")[0] == '1') TAKE(hcf_ctr, unsigned, 8);   // (off by default:
        if (std::getenv("TIERLM_Q4X_HC_MIX4") && std::getenv("TIERLM_Q4X_HC_MIX4")[0] == '1') { TAKE(mix4_vpart, float, Wn * HC * E); TAKE(mix4_cnt, int, E / 32); }   // (off by default:
        // measured 0.2 ms slower than the three launches on the 5090, Dec 21)
        if (std::getenv("TIERLM_Q4X_GDN_MID") && std::getenv("TIERLM_Q4X_GDN_MID")[0] == '1') TAKE(gdn_ctr, unsigned, 8);   // (off by default:
        // neutral on the 5090, and its in-product doesn't use the staged Q8_0 rows of k_wgemv_q8s)
        if (xp_on) { TAKE(xp_h, uint16_t, Wn * (m.n_expert_used + 1) * std::max(m.n_ff_exp, m.n_ff_shexp)); TAKE(xp_cnt, int, E / 16 > 0 ? E / 16 : 1); }
        TAKE(yd, float, Wn * (m.n_expert_used + 1) * E); TAKE(yex, float, Wn * E); TAKE(shq, A8g, Wn * (ff_w() > 0 ? ff_w() : 32) / 32);
#undef TAKE
        return off;
    }

    // check G's allocation numbers: the arena first, then every model buffer in the order the model lists them
    void register_ranges(size_t arena_bytes) {
        ranges.clear();
        add_range(arena, arena_bytes);
        for (void * p : extra) add_range(p, (size_t) m.ple_kernel * HC * E * 4);
        for (auto & pe : dfl_extra) add_range(pe.first, pe.second);
        for (auto & pe : extra_dev) add_range(pe.first, pe.second);
        for (const Ramx & rx : ramx) { add_range(rx.dev, rx.bytes); add_range(rx.slot_of, (size_t) m.n_expert * 4); add_range(rx.st, MBX_ST_INTS * 4); add_range(rx.sc_dev, rx.sc_slot.size() * 4); }
        add_range(r_selv, (size_t) WMAX * m.n_expert_used * 4); add_range(r_where, (size_t) WMAX * m.n_expert_used * 4); add_range(r_ydummy, (size_t) WMAX * E * 4);
        auto mat = [&](const Mat & w) { add_range(w.data, mat_bytes(w)); };
        auto vec = [&](const void * p, size_t n) { add_range(p, n * 4); };
        auto mix = [&](const Mixer & x) { vec(x.norm, (size_t) HC * E); mat(x.di); mat(x.down); mat(x.inj); mat(x.up); };
        auto reg_layer = [&](const Layer & L) {
            mix(L.mix_attn); mix(L.mix_ffn);
            for (const float * w : {L.sn.aw, L.sn.fw}) vec(w, (size_t) sn::kRows * 2 * E);
            for (const float * b : {L.sn.ab, L.sn.fb}) vec(b, sn::kRows);
            for (const Mat * w : {&L.qkvz, &L.qkv, &L.z, &L.ba, &L.beta, &L.alpha, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.idx_q, &L.idx_k,
                                  &L.router, &L.gate_up, &L.gate, &L.up, &L.down, &L.gate_s, &L.up_s, &L.down_s, &L.gate_inp_s, &L.ple_key, &L.ple_value, &L.mla.wq_a, &L.mla.wkv_a}) mat(*w);
            if (m.mla) { add_range(L.mla.kb.data, L.mla.kb.nb2 * (size_t) nh); add_range(L.mla.vb.data, L.mla.vb.nb2 * (size_t) nh); vec(L.mla.q_a_norm, m.q_lora); vec(L.mla.kv_a_norm, m.kv_lora); vec(L.router_bias, m.n_expert); }
            vec(L.conv_w, (size_t) CD * m.ssm_conv); vec(L.dt, Hv); vec(L.a, Hv); vec(L.ssm_norm, S);
            vec(L.conv_state, (size_t) CD * (m.ssm_conv - 1)); vec(L.ssm_state, (size_t) Hv * S * S);
            vec(L.q_norm, (size_t) (m.norm_whole ? nh : 1) * hd); vec(L.k_norm, (size_t) (m.norm_whole ? nkv : 1) * hd); if (L.bq) vec(L.bq, (size_t) nh * hd); if (L.bk) vec(L.bk, (size_t) nkv * hd); if (L.bv) vec(L.bv, (size_t) nkv * hd);
            add_range(L.k_cache, L.k_row * (size_t) m.ctx); add_range(L.v_cache, L.v_row * (size_t) m.ctx);
            vec(L.idx_q_norm, m.qsa_dim); vec(L.idx_k_norm, m.qsa_dim); add_range(L.kc, (size_t) m.ctx * m.qsa_dim * 2);
            if (!L.slot_of) { vec(L.sc_gu, m.n_expert); vec(L.sc_gate, m.n_expert); vec(L.sc_up, m.n_expert); vec(L.sc_down, m.n_expert); }
            vec(L.ple_norm_key, (size_t) HC * E); vec(L.ple_norm_query, (size_t) HC * E); vec(L.ple_norm_conv, (size_t) HC * E);
            if (L.ple_conv && L.ple_conv_raw == nullptr) vec(L.ple_conv, (size_t) m.ple_kernel * HC * E);
            vec(L.ple_state, (size_t) (m.ple_kernel - 1) * m.ple_dil * HC * E);
        };
        for (const Layer & L : m.layers) reg_layer(L);
        if (m.mtp.on) { reg_layer(m.mtp.layer); mat(m.mtp.eh_proj); mat(m.mtp.embd); vec(m.mtp.enorm, E); vec(m.mtp.hnorm, (size_t) HC * E); mix(m.mtp.head); }
        mix(m.out); mat(m.head); mat(m.tok_embd); if (m.rope_ff_dev) vec(m.rope_ff_dev, (size_t) m.n_rot / 2);
        if (m.dfl.on && !family) {
            mat(m.dfl.fc); mat(m.dfl.sel_proj); mat(m.dfl.embd);
            for (const DflLayer & L : m.dfl.layers)
                for (const Mat * w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down, &L.aconv_proj, &L.mconv_proj}) mat(*w);
            auto dv = [&](const DflVec & v) { if (v.type == T_F32) add_range(v.data, (size_t) v.n * 4); };
            dv(m.dfl.hidden_norm); dv(m.dfl.norm);
            for (const DflLayer & L : m.dfl.layers) for (const DflVec * v : {&L.in_norm, &L.post_norm, &L.q_norm, &L.k_norm, &L.aconv_base, &L.mconv_base}) dv(*v);
        }
        if (family) {
            add_range(o.dev_logits, (size_t) o.vocab_stride * WMAX * 4);
            add_range(o.dev_n_tok, 4); add_range(o.dev_pos0, 8); add_range(o.dev_undo, 4); add_range(o.dev_n_keep, 4);
            add_range(o.dev_tokens, WMAX * 4); add_range(o.dev_ple_rows, (size_t) WMAX * K_ple * 4);
        }
    }

    bool dfl_shapes() {
        const Drafter & d = m.dfl;
        auto bad = [&](const std::string & w) { return fail("DFlash drafter: " + w); };
        if (family) return bad("standalone mode only");
        if (d.layers.empty() || d.n_taps < 1 || d.head_dim < 2 || d.head_dim % 2 || d.head_dim > 256) return bad("unexpected heads or layers");
        if (d.n_kv < 1 || d.n_head % d.n_kv || (d.n_head * d.head_dim) % 32 || (d.n_kv * d.head_dim) % 2) return bad("heads that don't divide");
        if (d.block < 2 || d.block > WMAX || d.sel_k < 1 || d.sel_k > DFL_KMAX || d.sel_k > m.n_vocab) return bad("a block or candidate count past the kernels' limits");
        if (E % 32 || d.conv_group < 1 || E % d.conv_group || d.conv_taps < 1 || d.conv_taps > 8 || d.ffn % 32 || d.ffn <= 0) return bad("unexpected widths");
        // (k_dfl_attn: (window + 16) scores and a 16 KB piece of the ring in 48 KB of shared memory)
        if (d.window < 1 || (d.window + WMAX) * 4 + DFL_ATT_STAGE * 2 + 1280 > 48 * 1024 || d.sel_rank < 1 || dfl_walk_smem(d.sel_rank, d.sel_k) > 48 * 1024 || d.mask_id < 0 || d.mask_id >= m.n_vocab || !d.pred || !d.succ) return bad("unexpected window, selector or mask token");
        if (d.embd.data && (d.embd.ne0 != E || !(qtype_ok(d.embd.type) || ftype_ok(d.embd.type)))) return bad("an embedding table the engine can't read");
        if (d.embd_ram.data && (d.embd_ram.ne0 != E || !(qtype_ok(d.embd_ram.type) || ftype_ok(d.embd_ram.type)))) m.dfl.embd_ram = Mat{};
        if (m.n_vocab <= 0 || m.head.ne1 < m.n_vocab || m.head.ne0 != E) return bad("no output head");
        auto ok = [&](const Mat & w, int64_t k, int64_t rows, const char * what) {
            if (!w.data) return bad(std::string(what) + " is missing");
            if (!qtype_ok(w.type) && !ftype_ok(w.type)) return bad(std::string(what) + ": weight type " + qtype_info(w.type).name + " isn't read by the engine");
            if (w.ne0 != k || w.ne1 != rows) return bad(std::string(what) + ": unexpected shape");
            if (!ftype_ok(w.type) && k % blk_of(w.type)) return bad(std::string(what) + ": width not whole blocks");
            return true;
        };
        const int64_t QD = (int64_t) d.n_head * d.head_dim, KD = (int64_t) d.n_kv * d.head_dim, CR = 2LL * d.conv_taps * (E / d.conv_group);
        if (!ok(d.fc, (int64_t) d.n_taps * E, E, "fc") || !ok(d.sel_proj, E, d.sel_rank, "selector projection") || !ok(m.head, E, m.head.ne1, "output head")) return false;
        for (const DflLayer & L : d.layers)
            if (!ok(L.wq, E, QD, "q") || !ok(L.wk, E, KD, "k") || !ok(L.wv, E, KD, "v") || !ok(L.wo, QD, E, "o") || !ok(L.gate, E, d.ffn, "gate") ||
                !ok(L.up, E, d.ffn, "up") || !ok(L.down, d.ffn, E, "down") || !ok(L.aconv_proj, E, CR, "attention convolution") ||
                !ok(L.mconv_proj, E, CR, "MLP convolution")) return false;
        auto vok = [&](const DflVec & v, int64_t n) { return v.data && v.n == n && (v.type == T_F32 || v.type == T_F16 || v.type == T_BF16); };
        if (!vok(d.hidden_norm, E) || !vok(d.norm, E)) return bad("norms of an unexpected shape");
        for (const DflLayer & L : d.layers)
            if (!vok(L.in_norm, E) || !vok(L.post_norm, E) || !vok(L.q_norm, d.head_dim) || !vok(L.k_norm, d.head_dim) ||
                !vok(L.aconv_base, 2LL * d.conv_taps * E) || !vok(L.mconv_base, 2LL * d.conv_taps * E)) return bad("a layer's vectors of an unexpected shape");
        return true;
    }
    bool check_shapes() {
        if (m.n_layer == 0 && m.dfl.on) return dfl_shapes();   // (tests: the drafter alone)
        if (m.dfl.on && !dfl_shapes()) {                     // (the step still runs; no drafter on the engine)
            std::fprintf(stderr, "engine: %s: the drafter isn't run by the engine\n", err.c_str());
            err.clear(); m.dfl.on = false;
        }
        auto bad = [&](const std::string & w) { return fail(w); };
        if (HC < 1 || HC > kHcMax) return bad("more stream copies than the mixer kernel takes");
        if (m.hc_rank > kRankMax || m.n_expert > kExpertsMax || m.n_expert_used > kTopkMax) return bad("mixer rank or experts past the kernels' limits");
        if (E % 256) return bad("a width that isn't a multiple of 256");
        if (!m.plain && (m.hc_rank % 32 || m.hc_rank <= 0 || m.hc_rank > 4096)) return bad("a mixer rank that isn't a multiple of 32 (up to 4096)");
        if (S != 128) return bad("DeltaNet heads other than 128 wide");
        if (Hk <= 0 || Hv % Hk) return bad("DeltaNet value heads that aren't a multiple of the key heads");
        if (m.ssm_conv < 2 || m.ssm_conv > 8) return bad("an unexpected DeltaNet convolution");
        if (m.mla ? !mla_shapes() : false) return false;
        if (!m.mla && hd != 128 && hd != 256 && !(hd == 64 && m.plain)) return bad("attention heads other than 64, 128 or 256 wide");
        if (m.kv_type < KV_F16 || m.kv_type > KV_Q4_0) return bad("a context memory of a type the engine doesn't have");
        if (nkv <= 0 || nh % nkv || (!m.mla && nh / nkv > kAttGMax)) return bad("more than 16 query heads a key/value head");
        if (m.n_rot > hd || m.n_rot % 2) return bad("an unexpected rotation width");
        if (m.n_qsa > 0 && (m.qsa_dim % 32 || m.qsa_dim > 256 || m.qsa_dim < m.n_rot || m.qsa_budget <= 0)) return bad("an unexpected QSA indexer");
        const bool dense = m.plain && m.n_expert == 0;
        if (m.n_expert > 1024 || m.n_expert_used > 16 || (!dense && m.n_expert_used < 1) || (dense && m.n_ff_shexp < 32) || m.n_ff_exp % 32 || m.n_ff_shexp % 32 || m.n_ff_lead % 32 || E % 4) return bad("unexpected expert sizes");
        if (K_ple > 0 && (K_ple % 32 || (m.ple_kernel - 1) * m.ple_dil > PLE_SL_MAX || m.ple_kernel < 1)) return bad("unexpected n-gram embedding sizes");
        if (m.n_vocab <= 0 || m.head.ne1 < m.n_vocab) return bad("the output head has fewer rows than the vocabulary");
        if (m.tok_embd.data && !(qtype_ok(m.tok_embd.type) || ftype_ok(m.tok_embd.type) || m.tok_embd.type == T_Q8_0)) return bad("an embedding type the engine can't read");
        auto ok = [&](const Mat & w, int64_t k, const char * what, bool block_only = false) {
            if (!w.data) return bad(std::string(what) + " is missing");
            if (!qtype_ok(w.type) && !ftype_ok(w.type)) return bad(std::string(what) + ": weight type " + qtype_info(w.type).name + " isn't read by the engine");
            if (block_only && !qtype_ok(w.type)) return bad(std::string(what) + " isn't a block type");
            if (w.ne0 != k) return bad(std::string(what) + ": unexpected input width");
            if (!ftype_ok(w.type) && k % blk_of(w.type)) return bad(std::string(what) + ": width not whole blocks");
            return true;
        };
        auto mix_ok = [&](const Mixer & x, bool inject) {
            if (!x.norm) return bad("a mixer's norm is missing");
            if (m.plain) return true;
            if (x.di.data) { if (!ok(x.di, (int64_t) HC * E, "mixer down/inject")) return false; }
            else if (!ok(x.down, (int64_t) HC * E, "mixer down") || (inject && !ok(x.inj, (int64_t) HC * E, "mixer inject"))) return false;
            return ok(x.up, m.hc_rank, "mixer up", true);
        };
        for (const Layer & L : m.layers) {
            if (!mix_ok(L.mix_attn, true) || !mix_ok(L.mix_ffn, true)) return false;
            if (L.kind == DELTANET) {
                if (L.qkvz.data ? !ok(L.qkvz, E, "DeltaNet qkvz") : (!ok(L.qkv, E, "DeltaNet qkv") || !ok(L.z, E, "DeltaNet gate"))) return false;
                if (L.ba.data ? !ok(L.ba, E, "DeltaNet beta/alpha") : (!ok(L.beta, E, "DeltaNet beta") || !ok(L.alpha, E, "DeltaNet alpha"))) return false;
                if (m.v_grouped && (!L.ba.data || L.ba.ne1 != 2 * Hv)) return bad("beta and alpha that aren't stored per key head");
                if (!ok(L.ssm_out, S * Hv, "DeltaNet out", true)) return false;
                if (!L.conv_w || !L.dt || !L.a || !L.ssm_norm || !L.conv_state || !L.ssm_state) return bad("a DeltaNet tensor is missing");
            } else if (!m.mla) {                        // (latent attention: mla_shapes)
                if (!ok(L.wq, E, "attn_q") || !ok(L.wk, E, "attn_k") || !ok(L.wv, E, "attn_v") || !ok(L.wo, hd * nh, "attn_output", true)) return false;
                if (L.wq.ne1 != 2 * nh * hd && !(m.plain && L.wq.ne1 == nh * hd)) return bad("attention without its output gate");
                if ((gate_of(L) && (!L.q_norm || !L.k_norm)) || !L.k_cache || !L.v_cache) return bad("an attention tensor is missing");
                if (L.qsa_ratio && (!ok(L.idx_q, E, "indexer q") || !ok(L.idx_k, E, "indexer k") || !L.idx_q_norm || !L.idx_k_norm || !L.kc)) return false;
            }
            if (dense || (m.mla && !L.router.data)) {
                const int fw = dense ? m.n_ff_shexp : m.n_ff_lead;
                if (L.slot_of) { if (family) return bad("a feed-forward part in RAM: standalone mode only"); continue; }
                if (!ok(L.gate_s, E, "feed-forward gate") || !ok(L.up_s, E, "feed-forward up") || !ok(L.down_s, fw, "feed-forward down")) return false;
                if (L.gate_s.ne1 != fw || L.up_s.ne1 != fw || L.down_s.ne1 != E) return bad("a feed-forward part of an unexpected width");
                continue;
            }
            if (!ok(L.router, E, "router")) return false;
            if (L.slot_of) {
                if (family) return bad("experts in RAM: standalone mode only");
                for (int e = 0; e < m.n_expert; ++e) {
                    const int s = L.slot_of[e], cap = (int) (L.down.ne2 > 0 ? L.down.ne2 : 0);
                    if (s >= cap) return bad("a VRAM slot past the slot array");
                }
            }
            const Mat & gx = L.gate_up.data ? L.gate_up : L.gate;
            if (!gx.data || !L.down.data) return bad("the experts are missing");
            if (!ex_type_ok(gx.type) || !ex_type_ok(L.down.type) || (!L.gate_up.data && (!L.up.data || L.up.type != L.gate.type)))
                return bad("expert weights of a type the engine doesn't read");
            const bool no_shared = m.plain && !L.gate_s.data && !L.up_s.data && !L.down_s.data;      // (Qwen3 MoE, OLMoE)
            if (!no_shared && (!ok(L.gate_s, E, "shared gate") || !ok(L.up_s, E, "shared up") || !ok(L.down_s, m.n_ff_shexp, "shared down", true))) return false;
            if (L.gate_inp_s.data && !ok(L.gate_inp_s, E, "shared expert gate")) return false;
            if (L.gate_inp_s.data && L.gate_inp_s.type != L.router.type) return bad("the shared expert's gate isn't the router's type");
            if (L.down_s.data && L.gate_s.type != L.up_s.type) return bad("shared gate and up of different types");
            if (L.ple_key.data && (!ok(L.ple_key, K_ple, "PLE key") || !ok(L.ple_value, K_ple, "PLE value") || !L.ple_norm_key || !L.ple_norm_query ||
                                   !L.ple_norm_conv || (!L.ple_conv && !L.ple_conv_raw) || !L.ple_state)) return false;
            if (L.ple_key.data && L.ple_key.ne1 != (int64_t) HC * E) return bad("PLE key rows aren't one a copy");
        }
        if (!mix_ok(m.out, false) || !ok(m.head, E, "output head")) return false;
        if (m.mtp.on) {
            const Layer & L = m.mtp.layer;
            if (L.kind != ATTENTION || L.qsa_ratio || !mix_ok(L.mix_attn, true) || !mix_ok(L.mix_ffn, true) || !mix_ok(m.mtp.head, false)) return bad("this MTP block");
            if (!ok(m.mtp.eh_proj, 2 * E, "MTP eh_proj", true) || !m.mtp.enorm || !m.mtp.hnorm || !L.k_cache || !L.v_cache) return bad("this MTP block");
            if (!ok(L.wq, E, "MTP attn_q") || !ok(L.wo, hd * nh, "MTP attn_output", true) || (dense ? !L.gate_s.data || !L.up_s.data || !L.down_s.data || L.down_s.ne0 != m.n_ff_shexp : !L.down.data || !L.router.data)) return bad("this MTP block");
        }
        return true;
    }

    ~Impl() override {
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
        if (i8w || bf_wi) { std::string e8; (void) r_sync(stream, e8); if (i8w) r_free(i8w); if (bf_wi) r_free(bf_wi); }
#endif
#if !defined(TLM_HOST_EMU)
        if (u8buf) { std::string e8; (void) r_sync(stream, e8); r_free(u8buf); }
        (void) dfl_drop_ahead();
        if (bs_fly) cudaStreamSynchronize(stream);
        for (auto & g : bsgraphs) if (g) cudaGraphExecDestroy(g);
        if (ev_chk) cudaEventDestroy(ev_chk);
        for (auto & gg : gap_ev) for (auto & e : gg) if (e) cudaEventDestroy(e);
        for (auto & gg : graphs) for (auto & g : gg) if (g) cudaGraphExecDestroy(g);
        for (auto & g : mgraphs) if (g) cudaGraphExecDestroy(g);
        for (auto & g : kgraphs) if (g) cudaGraphExecDestroy(g);
        for (auto & gg : cgraphs) for (auto & g : gg) if (g) cudaGraphExecDestroy(g);
        for (auto & gg : dgraphs) for (auto & g : gg) if (g) cudaGraphExecDestroy(g);
        for (auto & gg : dcgraphs) for (auto & g : gg) if (g) cudaGraphExecDestroy(g);
        for (auto & g : dagraphs) if (g) cudaGraphExecDestroy(g);
        if (dmgraph) cudaGraphExecDestroy(dmgraph);
        for (auto & ev : dfl_ev) if (ev) cudaEventDestroy(ev);
        for (auto & gg : dpgraphs) for (auto & g : gg) if (g) cudaGraphExecDestroy(g);
        for (auto & ev : dprof_ev) if (ev) cudaEventDestroy(ev);
        for (auto & gg : ksgraphs) for (auto & g : gg) if (g) cudaGraphExecDestroy(g);
        for (auto & gg : kcgraphs) for (auto & g : gg) if (g) cudaGraphExecDestroy(g);
        for (auto & g : cugraphs) if (g) cudaGraphExecDestroy(g);
        for (auto & g : agraphs) if (g) cudaGraphExecDestroy(g);
        if (cmt_pending && side) cudaStreamSynchronize(side);
        for (auto & g : cmt_graphs) if (g) cudaGraphExecDestroy(g);
        for (auto & e : prof_ev) if (e) cudaEventDestroy(e);
        nc_pf_free();
        dn_free();
        if (ev_fork) cudaEventDestroy(ev_fork);
        if (ev_join) cudaEventDestroy(ev_join);
        if (side) cudaStreamDestroy(side);
        if (stream && !family) cudaStreamDestroy(stream);
#endif
        if (own_arena && arena) r_free(arena);
        for (void * p : extra) r_free(p);
        for (auto & pe : dfl_extra) r_free(pe.first);
        for (auto & pe : extra_dev) r_free(pe.first);
        for (Ramx & rx : ramx) {
#if defined(TLM_HOST_EMU)
            r_free(rx.host);
#else
            if (rx.host) cudaFreeHost(rx.host);
#endif
            r_free(rx.slot_of); r_free(rx.st);
            if (rx.sc_dev) r_free(rx.sc_dev);
            if (rx.exp_of) r_free(rx.exp_of);
        }
        for (void * p : {(void *) r_selv, (void *) r_where, (void *) r_ydummy}) if (p) r_free(p);
        pf_drop();
        if (h_hcr_gave) r_free_host(h_hcr_gave);
        if (h_ple_ready) r_free_host(h_ple_ready);
        for (void * p : {(void *) h_pfst, (void *) h_pos, (void *) h_pf, (void *) h_xsc, (void *) h_cx, (void *) h_cy, (void *) h_d4tok}) if (p) r_free_host(p);
        for (void * p : {(void *) h_din, (void *) h_dinc, (void *) h_bin, (void *) h_dtaps, (void *) h_drows, (void *) h_dsc, (void *) h_dout, (void *) h_demb, (void *) h_cstep, (void *) hm_ce, (void *) hm_ch, (void *) h_cmt}) if (p) r_free_host(p);
        if (h_sh) r_free_host(h_sh);
        for (void * p : {(void *) h_step, (void *) h_embd, (void *) h_tok, (void *) h_ple, (void *) h_logits, (void *) h_idx, (void *) h_hid, (void *) h_taps,
                          (void *) hc_out, (void *) hc_in, (void *) hc_q, (void *) hc_row, (void *) h_picks, (void *) h_mstep, (void *) hm_e, (void *) hm_h, (void *) hm_hout, (void *) hm_logit, (void *) hm_pick, (void *) hch_in, (void *) hch_row}) if (p) r_free_host(p);
    }

    // ---- standalone steps ----
    // check L lines (engine/include/tlm/CHECK_LINES.md "L"), and the whole last column of each vector as
    // <TIERLM_TRACE_DIR>/p<P>/<NAME>.f32 when the step's last position P is in TIERLM_TRACE_POS
    void print_trace(int n, int pos0, const float * dev) {
        std::vector<std::string> names; std::vector<int> layers, widths;
        trace_names(names, layers, widths);
        std::string vdir;
        if (const char * td = std::getenv("TIERLM_TRACE_DIR"); td && *td && std::getenv("TIERLM_TRACE_POS")) {
            const std::string want = std::string(",") + std::getenv("TIERLM_TRACE_POS") + ",";
            if (want.find("," + std::to_string(pos0 + n - 1) + ",") != std::string::npos) {
                vdir = std::string(td) + "/p" + std::to_string(pos0 + n - 1);
                std::error_code ec;
                std::filesystem::create_directories(vdir, ec);
            }
        }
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
            if (!vdir.empty())
                if (FILE * f = std::fopen((vdir + "/" + names[i] + ".f32").c_str(), "wb")) { std::fwrite(last, 4, (size_t) widths[i], f); std::fclose(f); }
            std::fprintf(stderr, "trace %-16s [%d,%d,1] sum %.6g rms %.6g pos %d | last: %.5g %.5g %.5g %.5g\n", names[i].c_str(), widths[i], n, sm,
                         std::sqrt(sq / (double) (cnt ? cnt : 1)), pos0 + n - 1, last[0], widths[i] > 1 ? last[1] : 0.0f, widths[i] > 2 ? last[2] : 0.0f,
                         widths[i] > 3 ? last[3] : 0.0f);
        }
    }

    int shd_n = 0, sh_seq[WMAX] = {}, sh_pos[WMAX] = {};      // set_shared: the next step's
    void set_shared(const int * seq, const int * pos, int n) override {
        shd_n = seq && pos && n > 0 && n <= WMAX ? n : 0;
        for (int c = 0; c < shd_n; ++c) { sh_seq[c] = seq[c]; sh_pos[c] = pos[c]; }
    }
    // the shared step's columns; false: they aren't as set_shared wants them
    bool fill_shared(int n) {
        if (shd_n != n || m.n_seq < 2 || !h_sh) { err = "a shared step without its conversations"; return false; }
        const int R = m.n_qsa > 0 ? qsa_R() : 1;
        bool used[256] = {};
        for (int c = 0; c < n; ) {
            const int s = sh_seq[c];
            if (s < 0 || s >= m.n_seq || s >= 256 || used[s]) { err = "a shared step's conversations aren't in order"; return false; }
            used[s] = true;
            int e = c;
            while (e < n && sh_seq[e] == s) {
                if (sh_pos[e] < 0 || sh_pos[e] >= m.seq_ctx || sh_pos[e] != sh_pos[c] + e - c) { err = "a position past its conversation's context"; return false; }
                ++e;
            }
            for (int j = c; j < e; ++j) { h_sh->seq[j] = s; h_sh->start[j] = c; h_sh->end[j] = e; h_sh->base[j] = s * m.seq_ctx; h_step->pos[j] = sh_pos[j]; }
            c = e;
        }
        for (int c = n; c < WMAX; ++c) { h_sh->seq[c] = 0; h_sh->start[c] = c; h_sh->end[c] = c + 1; h_sh->base[c] = 0; h_step->pos[c] = 0; }
        if (!rope_n)
            for (int j = 0; j < 3; ++j) for (int c = 0; c < WMAX; ++c) { h_step->r3[j][c] = h_step->pos[c]; h_step->b3[j][c] = h_step->pos[c] - R + 1; }
        return true;
    }
    int qsa_R() const { for (const Layer & L : m.layers) if (L.qsa_ratio) return L.qsa_ratio; return 1; }

    int step(int n, int pos0, const float * e, const int32_t * tokens, const float * pl, bool undo, float * out_logits, float * out_idx,
             float * out_hid, float * out_taps) override {
        const bool sh_ = shd_n > 0;
        struct Shared { Impl & e; ~Shared() { e.shd_n = 0; e.shc = nullptr; } } sh_guard{*this};
        if (sh_) { if (undo) { err = "a check of several conversations"; return 1; } pos0 = 0; }
        if (family) { err = "step() is the standalone call"; return 1; }
        if (n < 1 || n > WMAX) { err = "window of " + std::to_string(n) + " tokens"; return 1; }
        if (pos0 < 0 || pos0 + n > m.ctx) { err = "position " + std::to_string(pos0 + n - 1) + " is past the context"; return 1; }
        if (pending_undo) { err = "a check wasn't accepted before the next step"; return 1; }
        if (!dn_back()) return 1;
        const double pt0 = prof_every ? now_ms() : 0.0;
        const int pk = undo ? PK_WINDOW : PK_DECODE;
        bool pgraph = false;
        h_step->n = n; h_step->pos0 = pos0; h_step->undo = undo ? 1 : 0; h_step->n_keep = undo ? 0 : n;
        for (int c = 0; c < WMAX; ++c) h_step->pos[c] = pos0 + c;
        fill_rope(*h_step, pos0);
        h_step->hot = hot_only ? 1 : 0;
        if (sh_) { if (!fill_shared(n)) return 1; shc = d_sh; }
        if (m.tok_embd.data) {
            if (!tokens) { err = "token ids needed"; return 1; }
            std::memcpy(h_tok, tokens, (size_t) n * 4);
            for (int c = 0; c < n; ++c) if (tokens[c] < 0) {        // a picture's word: its row
                if (!e) { err = "a picture's rows needed"; return 1; }
                std::memcpy(h_embd + (size_t) c * E, e + (size_t) c * E, (size_t) E * 4);
            }
        }
        else {
            if (!e || (m.d4 && !tokens)) { err = "embedding rows needed"; return 1; }
            std::memcpy(h_embd, e, (size_t) n * E * 4);
            if (m.d4) std::memcpy(h_tok, tokens, (size_t) n * 4);
        }
        if (K_ple > 0) { if (!pl) { err = "n-gram rows needed"; return 1; } std::memcpy(h_ple, pl, (size_t) n * K_ple * 4); }
        const bool nh_ = !out_logits && !undo && !o.trace;
        struct NoHead { bool & f; ~NoHead() { f = false; } } nh_guard{no_head};
        no_head = nh_;
        const int W = n;
        RamGuard rg(this);                                  // (split layers: the CPU worker armed for this step)
        wait_commit();
        const double pt1 = prof_every ? now_ms() : 0.0;
        if (o.trace) {                                      // traced: never captured
            std::vector<std::string> names; std::vector<int> layers, widths;
            trace_names(names, layers, widths);
            std::vector<size_t> offs(names.size());
            size_t tot = 0;
            for (size_t i = 0; i < names.size(); ++i) { offs[i] = tot * 4; tot += (size_t) widths[i] * WMAX; }
            void * tb = nullptr;
            if (!r_alloc(&tb, tot * 4)) { err = "no VRAM for the trace"; return 1; }
            TraceDst td{(float *) tb, offs.data()};
            const bool ok = record_step(W, &td, undo);
            std::string e2;
            if (!ok || !r_sync(stream, e2)) { if (err.empty()) err = e2; r_free(tb); return 1; }
            print_trace(n, pos0, (const float *) tb);
            r_free(tb);
        } else {
#if defined(TLM_HOST_EMU)
            const bool rec = !have_hash(W, undo);
            if (rec) begin_hash();
            prof_begin(false);
            const bool ok = record_step(W, nullptr, undo);
            prof_stop(pk, W, false);
            if (rec) end_hash(undo ? "check" : "decode", W);
            if (!ok) return 1;
#else
            if (o.graphs && !prof_uncaptured()) {
                cudaGraphExec_t & gx = graphs[sh_ ? (nh_ ? 4 : 3) : nh_ ? 2 : undo ? 1 : 0][W];
                pgraph = true;
                if (!gx) {
                    cudaGraph_t g = nullptr;
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) { err = "graph capture failed to start"; return 1; }
                    begin_hash();
                    prof_begin(true);
                    const bool ok = record_step(W, nullptr, undo);
                    prof_stop(pk, W, true);
                    end_hash(undo ? "check" : "decode", W);
                    if (cudaStreamEndCapture(stream, &g) != cudaSuccess || !ok) { if (g) cudaGraphDestroy(g); (void) cudaGetLastError(); if (err.empty()) err = "graph capture failed"; return 1; }
                    if (cudaGraphInstantiateWithFlags(&gx, g, 0) != cudaSuccess) { cudaGraphDestroy(g); (void) cudaGetLastError(); err = "graph instantiate failed"; return 1; }
                mem_note("a graph captured, tokens wide:", W);
                    cudaGraphDestroy(g);
                }
                if (cudaGraphLaunch(gx, stream) != cudaSuccess) { (void) cudaGetLastError(); err = "graph launch failed"; return 1; }
            } else {
                const bool rec = !have_hash(W, undo);
                if (rec) begin_hash();
                prof_begin(false);
                const bool ok = record_step(W, nullptr, undo);
                prof_stop(pk, W, false);
                if (rec) end_hash(undo ? "check" : "decode", W);
                if (!ok) return 1;
            }
#endif
        }
        std::string e2;
        if (!sync_step(e2)) { err = e2; return 1; }
        if (!rg.finish()) { err = "the RAM experts' worker didn't answer this step (its numbers are dropped)"; return 1; }
        const double pt2 = prof_every ? now_ms() : 0.0;
        if (out_logits) std::memcpy(out_logits, h_logits, (size_t) n * vstride * 4);
        if (out_hid && o.want_hidden) std::memcpy(out_hid, h_hid, (size_t) n * hid_w() * 4);
        if (out_taps && !o.tap_layers.empty()) std::memcpy(out_taps, h_taps, (size_t) n * o.tap_layers.size() * E * 4);
        if (out_idx && m.n_qsa > 0) std::memcpy(out_idx, h_idx, (size_t) n * m.n_qsa * m.qsa_dim * 4);
        if (prof_every && !o.trace) prof_take(pk, W, pgraph, pt0, pt1, pt2, now_ms());
        pending_undo = undo;
        pending_n = n;
        return 0;
    }
    bool have_hash(int W, bool undo) const { for (const GraphLine & g : glines) if (g.kind == (undo ? "check" : "decode") && g.width == W) return true; return false; }

    int accept(int n_keep) override {
        if (!pending_undo) return 0;
        pending_undo = false;
        if (n_keep < 0 || n_keep > pending_n) { err = "accept of more tokens than the check had"; return 1; }
        h_step->n = pending_n; h_step->n_keep = n_keep; h_step->undo = 0;
        const int W = pending_n;
        const double pt0 = prof_every ? now_ms() : 0.0;
        if (gdn_tab) h_cmt->n = W, h_cmt->n_keep = n_keep, h_cmt->undo = 0;   // (the commit reads its count from d_cmt)
        if (gdn_tab && cmt_async) {                         // off the critical path: queued on the side stream, no host wait
            if (!commit_async(1, "commit", [&] {
                    prof_begin(o.graphs && !prof_uncaptured());
                    pmark(P_IN);
                    copy(d_cmt, h_cmt, sizeof(Step), H2D);
                    pmark(P_COMMIT);
                    const bool r = commits(W);
                    prof_stop(PK_COMMIT, 1, o.graphs && !prof_uncaptured());
                    return r;
                })) return 1;
            if (prof_every) {
                if (settle()) return 1;
                const double t = now_ms();
#if defined(TLM_HOST_EMU)
                prof_take(PK_COMMIT, 1, false, pt0, pt0, t, t);
#else
                prof_take(PK_COMMIT, 1, o.graphs && !prof_uncaptured(), pt0, pt0, t, t);
#endif
            }
            return 0;
        }
#if !defined(TLM_HOST_EMU)
        void * slot = prof_uncaptured() ? nullptr : &agraphs[W];   // (captured once a width: the commits are ~2 launches a
        const bool pgraph = slot && o.graphs;                         //  layer otherwise, each paid on the host)
#else
        void * slot = nullptr;
        const bool pgraph = false;
#endif
        const bool ok = run_rec(slot, "commit", W, [&] {
            prof_begin(pgraph);
            pmark(P_IN);
            if (gdn_tab) copy(d_cmt, h_cmt, sizeof(Step), H2D);
            else copy(d_step, h_step, sizeof(Step), H2D);
            pmark(P_COMMIT);
            const bool r = commits(W);
            prof_stop(PK_COMMIT, W, pgraph);
            return r;
        });
        std::string e2;
        if (!ok || !r_sync(stream, e2)) { if (err.empty()) err = e2; return 1; }
        if (prof_every) { const double t = now_ms(); prof_take(PK_COMMIT, W, pgraph, pt0, pt0, t, t); }
        return 0;
    }

    int record(int width, const TraceDst * tr) override {
        if (!family) { err = "record() is the family call"; return 1; }
        const bool rec = !tr;
        if (rec) begin_hash();
        const bool ok = record_step(width, tr, width > 1);   // (family: windows undo-style, plain steps write state)
        if (rec) end_hash("decode", width);
        return ok ? 0 : 1;
    }
    int record_commit() override {
        cur = d_step;
        go("k_args", k_args, dim3(1), dim3(1), 0, cur, o.dev_n_tok, o.dev_pos0, o.dev_undo, o.dev_n_keep, (const int32_t *) nullptr);
        return commits(0) ? 0 : 1;
    }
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

const void * card_reads(const void * host) {
#if defined(TLM_HOST_EMU)
    return host;
#elif defined(TLM_HIP) || defined(TLM_HIP_SHIM)
    (void) host;                                            // (AMD: not tried yet)
    return nullptr;
#else
    cudaPointerAttributes a;
    if (!host) return nullptr;
    auto ask = [&]() -> const void * {
        if (cudaPointerGetAttributes(&a, host) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
        return a.type == cudaMemoryTypeHost ? a.devicePointer : nullptr;
    };
    if (const void * d = ask()) return d;
    // (a thread that hasn't used the card yet gets no answer: a context made longer from the page left every reply after it refused)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaSetDevice(dev) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    return ask();
#endif
}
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
