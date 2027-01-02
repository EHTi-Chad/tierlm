// tierlm's engine behind Model: replies' words, checks of guesses and prompts (engine/families).
//
// The engine runs a whole step of the models it knows, on one NVIDIA or AMD card, from the weights and caches the loader made: nothing is
// copied, the KV cache, the DeltaNet memories and the QSA keys are read and written where they are. Experts in RAM are the processor's
// (engine/cpu). A step it can't take fails with the reason; there is no other engine.
#include "tmem.h"
#include <set>
#include "gap_clock.h"
#include "engine_model.h"
#include "model.h"
#include "prompt_times.h"
#include "par_for.h"
#if defined(TIERLM_Q4X_ENGINE)
#include <memory>
#include "families/qwen4exp/q4x.h"
#include "cpu/cpu.h"
#include "cpu/worker.h"
#include "backends.h"
#include "tlm/mailbox.h"
#include "platform/mapped_file.h"
#include <thread>
#endif

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <chrono>

static inline bool cuda_like(const char* name) {               // (as model.cpp's: NVIDIA's CUDA0, AMD's ROCm0)
    return name && (std::strncmp(name, "CUDA", 4) == 0 || std::strncmp(name, "ROCm", 4) == 0);
}

namespace tierlm {

void Model::engine_free() {
    if (tlm_ && tlm_short_stats_ && std::getenv("TIERLM_Q4X_DRAFT_VOCAB_CHECK")) {
        long in = 0, same = 0, out = 0;
        tlm_short_stats_(tlm_, &in, &same, &out);
        std::fprintf(stderr, "draft vocabulary: %ld guesses with the full head's best token in the shortlist, %ld of them picked the same; %ld outside it\n", in, same, out);
    }
    if (tlm_dfl_card_ > 0 && std::getenv("TIERLM_Q4X_DFLASH_CHECK"))
        std::fprintf(stderr, "DFlash on the engine: %ld context updates from the card's taps\n", tlm_dfl_card_);
    if (tlm_dfl_walks_ > 0 && std::getenv("TIERLM_Q4X_DFLASH_CHECK"))
        std::fprintf(stderr, "DFlash on the engine: %ld of %ld walks gave the host walk's tokens and probabilities\n", tlm_dfl_walk_same_, tlm_dfl_walks_);
    if (tlm_ && tlm_free_) tlm_free_(tlm_);
    tlm_ = nullptr;
    tlm_dfl_ctx_ = nullptr; tlm_dfl_forget_ = nullptr; tlm_dfl_guess_ = nullptr; tlm_dfl_ahead_ = nullptr; dfl_ah_.on = false; tlm_dfl_last_ = nullptr; tlm_dfl_walks_ = tlm_dfl_walk_same_ = 0;
    tlm_dfl_take_ = nullptr; tlm_taps_keep_ = false; tlm_taps_n_ = 0; tlm_taps_pos_ = -1; tlm_dfl_card_ = 0;
    tlm_prefill_ = nullptr; tlm_prefill_max_ = nullptr; tlm_prefill_ok_ = nullptr;
    tlm_tried_ = false;
    tlm_window_ = nullptr; tlm_accept_ = nullptr; tlm_mtp_ = nullptr; tlm_check_ = nullptr; tlm_mtpd_ = nullptr; tlm_mtpk_ = nullptr; tlm_short_add_ = nullptr; tlm_short_stats_ = nullptr; tlm_short_seen_ = 0; tlm_pending_n_ = 0; tlm_pending_committed_ = false;
    tlm_chk_armed_ = tlm_chk_done_ = false;
    tlm_bk_ok_ = false;
}

namespace {
bool on_card(const Tensor* t) {
    if (!t) return false;
    Mem* b = t->buffer ? t->buffer : t->view_src ? t->view_src->buffer : nullptr;
    return b && !tmem::place_is_host(b);
}
em::mat mat_of(const Tensor* t) {
    em::mat m{};
    if (!t) return m;
    m.data = t->data; m.type = (int)t->type; m.ne0 = t->ne[0]; m.ne1 = t->ne[1]; m.nb1 = t->nb[1];
    return m;
}
em::exp exps(const Tensor* t) {
    em::exp m{};
    if (!t) return m;
    m.data = t->data; m.type = (int)t->type; m.ne0 = t->ne[0]; m.ne1 = t->ne[1]; m.ne2 = t->ne[2]; m.nb1 = t->nb[1]; m.nb2 = t->nb[2];
    return m;
}
const float* f32p(const Tensor* t) { return t && t->type == NT_F32 ? (const float*)t->data : nullptr; }

#if defined(TIERLM_Q4X_ENGINE)
// ---- TIERLM_ENGINE=2: the qwen4exp step behind the engine's entry points ----
bool env_off(const char* k) { const char* e = std::getenv(k); return e && e[0] == '0'; }
tlm::q4x::Mat q4m(const em::mat& a) {
    tlm::q4x::Mat w; w.data = a.data; w.type = a.type; w.ne0 = a.ne0; w.ne1 = a.ne1; w.nb1 = a.nb1; return w;
}
tlm::q4x::Mat q4m(const em::exp& a) {
    tlm::q4x::Mat w; w.data = a.data; w.type = a.type; w.ne0 = a.ne0; w.ne1 = a.ne1; w.ne2 = a.ne2; w.nb1 = a.nb1; w.nb2 = a.nb2; return w;
}
tlm::q4x::Mixer q4mix(const em::mixer& x) {
    tlm::q4x::Mixer o; o.norm = x.norm; o.di = q4m(x.di); o.down = q4m(x.down); o.inj = q4m(x.inj); o.up = q4m(x.up); return o;
}
// A layer whose experts are split between VRAM and RAM (Layer::gate_xh / down_xc ...): the engine runs its VRAM picks,
// the CPU worker (engine/cpu) its RAM picks from the RAM part, through the engine's mailbox (TIERLM_Q4X_RAMX=0: such
// models are refused)
// experts read from the model's file as used (RAM too small for them all, or a whole layer on the drive): the picks' bytes
// asked for together, before the worker reads them; the keep set counts them, and the ones it holds need no reading
bool read_ahead(void* user, const int* experts, int n) {
    const SsdPrefetch& pf = *(const SsdPrefetch*)user;
    thread_local std::vector<std::pair<const void*, size_t>> v;
    thread_local std::vector<char> kept;
    v.clear(); kept.clear();
    if (pf.keep) pf.keep->picked(pf.layer, experts, n, &kept);
    for (int i = 0; i < n; ++i) {
        if ((size_t)experts[i] < kept.size() && kept[(size_t)experts[i]]) continue;
        for (const Tensor* t : pf.parts) if (t) v.push_back({(const char*)t->data + (size_t)experts[i] * t->nb[2], t->nb[2]});
    }
    if (pf.n_expert != 1) { MappedFile::prefetch_many(v); return true; }
    if (pf.skip > 0) { --pf.skip; return true; }
    size_t bytes = 0;
    for (const auto& x : v) bytes += x.second;
    const auto t0 = std::chrono::steady_clock::now();
    MappedFile::prefetch_many(v);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (s * 25e9 < (double)bytes) pf.skip = 15;     // (faster than any drive: it was all there)
    return true;
}
// a model with a RAM pool: the picks are in it when this returns
struct PoolJob { RamPool* pool; int layer; };
bool pool_ahead(void* user, const int* experts, int n) {
    const PoolJob& j = *(const PoolJob*)user;
    try { j.pool->acquire(j.layer, experts, n); return true; }
    catch (const std::exception& e) { std::fprintf(stderr, "RAM pool: %s\n", e.what()); return false; }   // (the step fails and says so)
}
struct Q4xRamx {
    std::shared_ptr<PoolJob> pool;               // (cpu.ahead's)
    std::shared_ptr<SsdPrefetch> file;           // (cpu.ahead's, a dense model's feed-forward part)
    int layer = -1, live = -1;                   // live: its entry in Model::live_ (homes may move), or -1 (fixed)
    std::vector<int32_t> slot_of, ram_index;     // expert -> VRAM slot or -1; expert -> index in the RAM part or -1
    tlm::cpu::ExpertLayerCpu cpu;                // the RAM part (host memory)
    // NVFP4 files: each expert's scale (gate_up, gate, up, down), by expert id and, for the worker, by index in the RAM
    // part (cpu.*.scale point into ram_sc: sized once, rewritten when experts move)
    std::vector<float> sc[4], ram_sc[4];
    bool pinned = false;                         // a dense model's part: in page-locked RAM
    bool locked = false;                         // the experts' RAM part lies whole in page-locked RAM (set by q4x_open)
    std::vector<int32_t> ram_id;                 // gpt-oss: index in the RAM part -> expert id (its biases go by expert; sized once)
    void ram_scales() {
        for (size_t e = 0; e < ram_index.size() && !ram_id.empty(); ++e)
            if (ram_index[e] >= 0 && (size_t)ram_index[e] < ram_id.size()) ram_id[(size_t)ram_index[e]] = (int32_t)e;
        for (int k = 0; k < 4; ++k)
            for (size_t e = 0; e < ram_index.size() && !sc[k].empty(); ++e)
                if (ram_index[e] >= 0 && (size_t)ram_index[e] < ram_sc[k].size()) ram_sc[k][(size_t)ram_index[e]] = sc[k][e];
    }
    // (after ram_index is set) reads the file's scales (null: none) and hands the worker's order to cpu
    bool take_scales(const Tensor* const (&t)[4], int n_expert) {
        tlm::cpu::ExpertMat* const to[4] = {&cpu.gate_up, &cpu.gate, &cpu.up, &cpu.down};
        for (int k = 0; k < 4; ++k) {
            if (!t[k]) continue;
            if (t[k]->type != NT_F32 || tmem::count(t[k]) != n_expert) return false;
            sc[k].resize((size_t)n_expert); ram_sc[k].assign((size_t)n_expert, 1.0f);
            tmem::read(const_cast<Tensor*>(t[k]), sc[k].data(), 0, sizeof(float) * (size_t)n_expert);
            to[k]->scale = ram_sc[k].data();
        }
        ram_scales();
        return true;
    }
    std::vector<std::vector<uint8_t>> own;       // (tests: slot arrays made here)
};
struct Q4xBox {
    int wk_threads = 0;                          // (the worker's, for keep_on_fast_core; before wk: its threads read it)
    std::unique_ptr<tlm::cpu::Worker> wk;        // (before e: destroyed after the engine that posts to it)
    std::unique_ptr<tlm::q4x::Engine> e;
    std::string err;
    std::vector<Q4xRamx> ramx;
    tlm::cpu::ExpertScratch pairs;               // (a prompt's experts on the processor: Options::ram_pairs)
    std::vector<int32_t> pair_ids;
    RamPool* pool = nullptr;                     // the model's RAM pool (the split layers' ramx point to it too)
    size_t fetch_bytes = 0;                      // Options::ram_fetch_bytes with a pool
    // a layer whole in RAM beside the pool (its experts of another size, place::Input::pool_whole), or null
    const Q4xRamx* beside(int layer) const { for (const Q4xRamx& r : ramx) if (r.layer == layer) return r.pool || r.cpu.ahead ? nullptr : &r; return nullptr; }
    static size_t beside_bytes(const Q4xRamx& r) {
        size_t n = 0;
        for (const tlm::cpu::ExpertMat* w : {&r.cpu.gate_up, &r.cpu.gate, &r.cpu.up, &r.cpu.down}) if (w->base) n += (w->es + 4095) & ~(size_t)4095;
        return n;
    }
};
std::vector<Q4xRamx> q4x_ramx;                   // (set by engine_make just before tlm_create_; moved into the box)
// The processor's threads for the part in RAM: the panel's "CPU threads" (0: not said, the physical cores), one of them
// left for the card's own. TIERLM_Q4X_RAM_THREADS: that many, whatever the panel says
int ram_threads(int panel) {
    static const int fixed = [] { const char* e = std::getenv("TIERLM_Q4X_RAM_THREADS"); return e ? std::atoi(e) : 0; }();
    return fixed > 0 ? fixed : std::max(1, (panel > 0 ? panel : (int)std::thread::hardware_concurrency() / 2) - 1);
}
Q4xBox* q4x_box = nullptr;                       // the engine made last (one model, one engine)
// (set by engine_make just before tlm_create_: the drafter inputs the engine writes every step, and the MTP block)
bool q4x_want_hidden = false;
std::vector<int> q4x_tap_layers;
tlm::q4x::MtpBlock q4x_mtp;
tlm::q4x::Drafter q4x_dfl;
// the token embedding where the step reads it on the card (TIERLM_Q4X_EMBD_CARD=0: rows made on the host, as before);
// set by engine_make before tlm_create_. q4x_tok_on_card: the engine made last reads rows from token ids, and
// q4x_ids (set by engine_step / engine_window around a call) carries them
tlm::q4x::Mat q4x_tok;
float q4x_tok_scale = 1.0f;
bool q4x_tok_on_card = false;
bool q4x_need_ids = false;                       // (set by engine_make: DeepSeek V4's first layers choose experts by the token)
const int32_t* q4x_ids = nullptr;
tlm::q4x::Mat q4t(const Tensor* t) {
    tlm::q4x::Mat w;
    if (!t) return w;
    w.data = t->data; w.type = (int)t->type; w.ne0 = t->ne[0]; w.ne1 = t->ne[1]; w.ne2 = t->ne[2]; w.nb1 = t->nb[1]; w.nb2 = t->nb[2];
    return w;
}
// The word table for chained MTP guesses: on the card, or in pinned RAM the card reads a row of at a time (TIERLM_Q4X_WORDS_RAM=0: not).
bool mtp_words(const Tensor* t, tlm::q4x::Mat& out, bool emu, bool say = true) {
    if (!t) return false;
    if (emu || on_card(t)) { out = q4t(t); return true; }
    static const bool off = std::getenv("TIERLM_Q4X_WORDS_RAM") && std::getenv("TIERLM_Q4X_WORDS_RAM")[0] == '0';
    bool type_ok = false;
    for (int k : {0, 1, 30, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 23, 39, 40}) type_ok = type_ok || (int)t->type == k;
    const uint8_t* a = (const uint8_t*)t->data;
    const void* d = off || !type_ok || !a ? nullptr : tlm::q4x::card_reads(a);
    // (its last byte too, at the same distance: the whole table is mapped)
    const size_t last = tmem::bytes(t) - 1;
    if (d && tlm::q4x::card_reads(a + last) != (const uint8_t*)d + last) d = nullptr;
    if (!off && say) std::fprintf(stderr, d ? "engine: MTP guesses read the word table in RAM from the card\n" : "engine: the word table is in RAM and the card can't read it: MTP guesses go one at a time\n");
    if (!d) return false;
    out = q4t(t);
    out.data = (decltype(out.data))d;
    return true;
}
// A layer's keys and values where the kernels can read and write them: on the card, or whole in page-locked RAM it reaches at the same address
// (a dense model whose context memory doesn't all fit: place::Input::kv_layers_ram)
bool cache_ok(const Tensor* t) {
    if (!t || on_card(t)) return t != nullptr;
    const uint8_t* a = (const uint8_t*)t->data;
    return a && tlm::q4x::card_reads(a) == a && tlm::q4x::card_reads(a + tmem::bytes(t) - 1) == a + tmem::bytes(t) - 1;
}
const float* q4f(const Tensor* t) { return t && t->type == NT_F32 ? (const float*)t->data : nullptr; }
void* q4x_open(int dev, tlm::q4x::Model& m, char* err, size_t err_len);
tlm::q4x::Model nc_model;                        // (NemoChonk: set by engine_make just before tlm_create_)
void* nc_create(int dev, const void*, char* err, size_t err_len) { return q4x_open(dev, nc_model, err, err_len); }
bool q4x_picks_rtx50 = false;                    // (only for the page's expert map: the engine drops them but for Qwen4 on an RTX 50)
bool q4x_want_picks = false;                     // (experts that follow the conversation: every step's picks come back)
bool q4x_own_prompts = false;                 // Options::prompts
void* (*q4x_prompt_range)(void*, size_t) = nullptr;   // Options::prompt_range
void* q4x_prompt_range_user = nullptr;
int q4x_prefill_most = 0;                    // tokens a prompt is read at once (0: the engine's own)
std::vector<float> q4x_rope_ff;                  // (set by engine_make: DeepSeek's rotation divisors, YaRN)
int q4x_rope_sec[4] = {0, 0, 0, 0};              // (set by engine_make: the 3-part positions' sections)
// (set by engine_make) several conversations: how many, the rows each has, and from one's memories to the next one's, in floats, a layer
struct Q4xSeqs { int n = 1, ctx = 0; std::vector<std::array<int64_t, 3>> next; };
Q4xSeqs q4x_seqs;
int q4x_kv_type = 0;                             // (set by engine_make: the context memory's type)
bool q4x_plain = false;                          // (set by engine_make: Qwen3.5's layers, q4x.h Model::plain)
void* q4x_create(int dev, const void* gm, char* err, size_t err_len) {
    const em::model& g = *(const em::model*)gm;
    tlm::q4x::Model m;
    m.kv_type = q4x_kv_type;
    m.plain = q4x_plain;
    m.norm_whole = g.norm_whole != 0; m.rope_pairs = g.rope_pairs != 0; m.rope_ff_dev = g.rope_ff;
    for (int j = 0; j < 4; ++j) m.rope_sec[j] = q4x_rope_sec[j];
    m.n_layer = g.n_layer; m.n_embd = g.n_embd; m.hc = g.hc; m.hc_rank = g.hc_rank; m.rms_eps = g.rms_eps; m.hc_prescaled = g.hc_prescaled != 0;
    m.ssm_state = g.ssm_state; m.ssm_k_heads = g.ssm_k_heads; m.ssm_v_heads = g.ssm_v_heads; m.ssm_conv = g.ssm_conv;
    m.dn_sigmoid_gate = g.dn_sigmoid_gate != 0; m.v_grouped = g.v_grouped != 0;
    m.n_head = g.n_head; m.n_head_kv = g.n_head_kv; m.head_dim = g.head_dim; m.n_rot = g.n_rot;
    m.rope_base = g.rope_base; m.rope_scale = g.rope_scale; m.rope_attn_factor = g.rope_attn_factor; m.kq_scale = g.kq_scale;
    m.qsa_heads = g.qsa_heads; m.qsa_dim = g.qsa_dim; m.qsa_budget = g.qsa_budget; m.n_qsa = g.n_qsa; m.ctx = g.ctx;
    m.n_expert = g.n_expert; m.n_expert_used = g.n_expert_used; m.n_ff_exp = g.n_ff_exp; m.n_ff_shexp = g.n_ff_shexp;
    m.expert_renorm = g.expert_renorm != 0; m.expert_scale = g.expert_scale != 0.0f ? g.expert_scale : 1.0f;
    m.mla = g.mla != 0; m.q_lora = g.q_lora; m.kv_lora = g.kv_lora; m.nope = g.nope; m.v_dim = g.v_dim; m.n_ff_lead = g.n_ff_lead; m.router_sigmoid = g.router_sigmoid != 0;
    m.rope_ff = q4x_rope_ff;
    m.sn = g.sn != 0; m.sn_iters = g.sn_iters; m.sn_fixed = g.sn_fixed != 0; m.sn_pre = g.sn_pre;
    m.ple_dim = g.ple_dim; m.ple_heads = g.ple_heads; m.ple_kernel = g.ple_kernel; m.ple_dil = g.ple_dil;
    m.n_vocab = g.n_vocab;
    m.out.norm = g.out_norm; m.out.down = q4m(g.out_down); m.out.up = q4m(g.out_up);
    m.head = q4m(g.head);
    m.layers.resize((size_t)g.n_layer);
    for (int i = 0; i < g.n_layer; ++i) {
        const em::layer& a = g.layers[i];
        tlm::q4x::Layer& L = m.layers[(size_t)i];
        L.kind = a.kind == em::DELTANET ? tlm::q4x::DELTANET : tlm::q4x::ATTENTION;
        L.mix_attn = q4mix(a.mix_attn); L.mix_ffn = q4mix(a.mix_ffn);
        L.sn.aw = a.sn_aw; L.sn.ab = a.sn_ab; L.sn.fw = a.sn_fw; L.sn.fb = a.sn_fb; L.sn.enter = a.sn_enter != 0; L.sn.leave = a.sn_leave != 0;
        L.qkvz = q4m(a.qkvz); L.qkv = q4m(a.qkv); L.z = q4m(a.z); L.ba = q4m(a.ba); L.beta = q4m(a.beta); L.alpha = q4m(a.alpha);
        L.ssm_out = q4m(a.ssm_out);
        L.conv_w = a.conv_w; L.dt = a.dt; L.a = a.a; L.ssm_norm = a.ssm_norm; L.conv_state = a.conv_state; L.ssm_state = a.ssm_state;
        L.wq = q4m(a.wq); L.wk = q4m(a.wk); L.wv = q4m(a.wv); L.wo = q4m(a.wo); L.q_norm = a.q_norm; L.k_norm = a.k_norm;
        L.bq = a.bq; L.bk = a.bk; L.bv = a.bv;
        L.mla.wq_a = q4m(a.wq_a); L.mla.wkv_a = q4m(a.wkv_a); L.mla.kb = q4m(a.kb); L.mla.vb = q4m(a.vb); L.mla.q_a_norm = a.q_a_norm; L.mla.kv_a_norm = a.kv_a_norm; L.router_bias = a.router_bias;
        L.k_cache = a.k_cache; L.v_cache = a.v_cache; L.k_row = a.k_row; L.v_row = a.v_row;
        L.idx_q = q4m(a.idx_q); L.idx_k = q4m(a.idx_k); L.idx_q_norm = a.idx_q_norm; L.idx_k_norm = a.idx_k_norm; L.kc = a.kc;
        L.qsa_ratio = a.qsa_ratio; L.qsa_slot = a.qsa_slot;
        L.router = q4m(a.router); L.gate_up = q4m(a.gate_up); L.gate = q4m(a.gate); L.up = q4m(a.up); L.down = q4m(a.down);
        L.sc_gu = a.sc_gu; L.sc_gate = a.sc_gate; L.sc_up = a.sc_up; L.sc_down = a.sc_down;
        L.gate_s = q4m(a.gate_s); L.up_s = q4m(a.up_s); L.down_s = q4m(a.down_s); L.gate_inp_s = q4m(a.gate_inp_s);
        L.ple_key = q4m(a.ple_key); L.ple_value = q4m(a.ple_value);
        L.ple_norm_key = a.ple_norm_key; L.ple_norm_query = a.ple_norm_query; L.ple_norm_conv = a.ple_norm_conv;
        L.ple_conv = a.ple_conv; L.ple_conv_raw = a.ple_conv_raw; L.ple_conv_type = a.ple_conv_type; L.ple_state = a.ple_state;
    }
    return q4x_open(dev, m, err, err_len);
}
void* q4x_open(int dev, tlm::q4x::Model& m, char* err, size_t err_len) {
    tlm::q4x::Options o;
    o.device = dev;
    o.graphs = !env_off("TIERLM_ENGINE_GRAPH");
    o.pdl = !env_off("TIERLM_ENGINE_PDL");
    o.trace = std::getenv("TIERLM_ENGINE_TRACE") != nullptr;
    o.graph_hash = std::getenv("TIERLM_GRAPH_HASH") && std::strcmp(std::getenv("TIERLM_GRAPH_HASH"), "0") != 0;
    o.want_hidden = q4x_want_hidden;
    o.tap_layers = q4x_tap_layers;
    o.want_picks = q4x_want_picks;
    o.picks_rtx50 = q4x_picks_rtx50;
    o.prompts = q4x_own_prompts;
    o.prefill_most = q4x_prefill_most;
    o.prompt_range = q4x_prompt_range; o.prompt_range_user = q4x_prompt_range_user;
    m.mtp = q4x_mtp;
    m.dfl = q4x_dfl;
    m.n_seq = q4x_seqs.n; m.seq_ctx = q4x_seqs.ctx;
    for (size_t i = 0; i < q4x_seqs.next.size() && i < m.layers.size(); ++i) {
        m.layers[i].conv_next = q4x_seqs.next[i][0]; m.layers[i].ssm_next = q4x_seqs.next[i][1]; m.layers[i].ple_next = q4x_seqs.next[i][2];
    }
    m.tok_embd = q4x_tok;
    m.embd_scale = q4x_tok_scale;
    auto* b = new Q4xBox();
    b->ramx = std::move(q4x_ramx);
    q4x_ramx.clear();
    if (!b->ramx.empty()) {                      // experts in RAM: the CPU worker, armed around each step
        tlm::cpu::Worker::Options wo;
        wo.threads = b->wk_threads = ram_threads(0);
        wo.init = [](int i, void* u) { keep_on_fast_core(i, ((Q4xBox*)u)->wk_threads); };
        wo.init_user = b;
        b->wk.reset(new tlm::cpu::Worker(wo));
        o.ram_user = b->wk.get();
        o.ram_begin = [](void* u) { ((tlm::cpu::Worker*)u)->begin(); };
        o.ram_end = [](void* u, bool abort) { return ((tlm::cpu::Worker*)u)->end(abort); };
        // TIERLM_Q4X_GAPS=1: every 64 steps, where the RAM experts' time goes, the processor's and the card's
        if (const char* gt = std::getenv("TIERLM_Q4X_GAPS"); gt && gt[0] == '1') {
            b->wk->time_experts(true);
            o.ram_end = [](void* u, bool abort) {
                auto* w = (tlm::cpu::Worker*)u;
                const bool ok = w->end(abort);
                static int n = 0;
                if (++n % 64) return ok;
                const tlm::cpu::ExpertTimes t = w->take_times();
                const double all = t.ms[0] + t.ms[1] + t.ms[2] + t.ms[3], a = 1000.0 / std::max<double>(1.0, (double)t.windows);
                std::fprintf(stderr, "[ram experts] %.1f layers a step: %.2f picks, %.2f experts; processor %.1f us a layer (sorting and rounding %.1f, gate and up %.1f, activation %.1f, down %.1f); card: waits %.1f, reads and adds %.1f; a step: processor %.2f ms, card waits %.2f\n",
                             t.windows / 64.0, t.picks * a / 1000, t.experts * a / 1000, all * a, t.ms[0] * a, t.ms[1] * a, t.ms[2] * a, t.ms[3] * a, t.card_wait_ms * a, t.card_read_ms * a, all / 64, t.card_wait_ms / 64);
                return ok;
            };
        }
        // a prompt's experts are copied to the card from where the worker reads them (not with a RAM pool or a drive: those move or load on demand)
        bool fixed = true;
        for (const Q4xRamx& r : b->ramx)
            fixed = fixed && !r.cpu.ahead && !r.cpu.gate_up.at && !r.cpu.gate.at && !r.cpu.up.at && !r.cpu.down.at && (r.cpu.gate_up.base || r.cpu.up.base) && r.cpu.down.base;
        if (fixed) {
            o.ram_expert_user = b;
            o.ram_expert = [](void* u, int layer, int e, const uint8_t** part) {
                for (const Q4xRamx& r : ((Q4xBox*)u)->ramx) {
                    if (r.layer != layer) continue;
                    if (e < 0 || e >= (int)r.ram_index.size() || r.ram_index[(size_t)e] < 0) return false;
                    const tlm::cpu::ExpertMat* const w[4] = {&r.cpu.gate_up, &r.cpu.gate, &r.cpu.up, &r.cpu.down};
                    for (int k = 0; k < 4; ++k) part[k] = w[k]->base ? w[k]->expert(r.ram_index[(size_t)e]) : nullptr;
                    return true;
                }
                return false;
            };
        }
        const auto pairs = [](void* u, int layer, int n_tok, const float* x, int np, const int32_t* expert, const int32_t* tok, float* out) {
            auto& bx = *(Q4xBox*)u;
            for (const Q4xRamx& r : bx.ramx) {
                if (r.layer != layer) continue;
                bx.pair_ids.resize((size_t)np);
                for (int i = 0; i < np; ++i) if ((bx.pair_ids[(size_t)i] = r.ram_index[(size_t)expert[i]]) < 0) return false;
                tlm::cpu::ExpertLayerCpu L = r.cpu;
                L.ahead = nullptr;                               // (all in RAM already, and a pool belongs to the thread that fetches)
                return tlm::cpu::expert_pairs(bx.wk->pool(), L, n_tok, x, np, bx.pair_ids.data(), tok, out, bx.pairs);
            }
            return false;
        };
        if (fixed) o.ram_pairs = pairs;
        if (fixed) {                             // which layers' RAM parts are page-locked (all, none, or with TIERLM_PIN_PARTS the first ones)
            for (Q4xRamx& r : b->ramx) {
                int n = 0;
                for (const int32_t x : r.ram_index) n = std::max(n, x + 1);
                r.locked = n > 0;
                for (const tlm::cpu::ExpertMat* w : {&r.cpu.gate_up, &r.cpu.gate, &r.cpu.up, &r.cpu.down})
                    if (w->base) r.locked = r.locked && tmem::host_locked(w->base, (size_t)n * w->es);
            }
            o.ram_locked = [](void* u, int layer, int) {
                for (const Q4xRamx& r : ((Q4xBox*)u)->ramx) if (r.layer == layer) return r.locked;
                return false;
            };
        }
        // a RAM pool: its experts move, so they are copied out, from the pool or the drive, a batch at a time
        for (const Q4xRamx& r : b->ramx) if (r.pool && !b->pool) b->pool = r.pool->pool;
        bool pooled = b->pool && b->pool->prompts_at_once;
        // (knows: a layer whole on the drive, read through it. A layer whole in RAM beside the pool, its experts of another size: copied from where it lies)
        for (const Q4xRamx& r : b->ramx) pooled = pooled && (r.pool || b->pool->knows(r.layer) || (!r.cpu.ahead && !r.cpu.up.at && !r.cpu.down.at && r.cpu.down.base));
        if (pooled) {
            o.ram_expert_user = b;
            o.ram_fetch_bytes = b->pool->slot_bytes();
            for (const Q4xRamx& r : b->ramx) if (!b->pool->knows(r.layer)) o.ram_fetch_bytes = std::max(o.ram_fetch_bytes, b->beside_bytes(r));
            b->fetch_bytes = o.ram_fetch_bytes;
            o.ram_here = [](void* u, int layer, int e) {
                const auto* const bx = (Q4xBox*)u;
                return bx->pool->knows(layer) ? bx->pool->has(layer, e) : bx->beside(layer) != nullptr;
            };
            o.ram_pairs = pairs;
            o.ram_used = [](void* u, int layer, const int* experts, int n) {
                if (((Q4xBox*)u)->pool->knows(layer)) ((Q4xBox*)u)->pool->used(layer, experts, n);
            };
            o.ram_locked = [](void* u, int layer, int e) { return ((Q4xBox*)u)->pool->locked(layer, e); };
            o.ram_at = [](void* u, int layer, int e, const uint8_t** part) {
                const RamPool* const pool = ((Q4xBox*)u)->pool;
                if (!pool->knows(layer)) {
                    const Q4xRamx* const r = ((Q4xBox*)u)->beside(layer);
                    if (!r || e < 0 || e >= (int)r->ram_index.size() || r->ram_index[(size_t)e] < 0) return false;
                    const tlm::cpu::ExpertMat* const w[4] = {&r->cpu.gate_up, &r->cpu.gate, &r->cpu.up, &r->cpu.down};
                    for (int k = 0; k < 4; ++k) part[k] = w[k]->base ? w[k]->expert(r->ram_index[(size_t)e]) : nullptr;
                    return true;
                }
                if (!pool->has(layer, e)) return false;
                for (int k = 0; k < 4; ++k) { const uint8_t* const* at = pool->at(layer, k); part[k] = at ? at[e] : nullptr; }
                return true;
            };
            o.ram_fetch = [](void* u, int layer, const int* experts, int n, uint8_t* dst, const uint8_t* (*part)[4]) {
                {
                    RamPool* const pool = ((Q4xBox*)u)->pool;
                    if (!pool->knows(layer)) {                    // (whole in RAM beside the pool)
                        const Q4xBox& bx = *(Q4xBox*)u;
                        const Q4xRamx* const r = bx.beside(layer);
                        if (!r) return false;
                        const tlm::cpu::ExpertMat* const w[4] = {&r->cpu.gate_up, &r->cpu.gate, &r->cpu.up, &r->cpu.down};
                        for (int i = 0; i < n; ++i) {
                            const int at = experts[i] >= 0 && experts[i] < (int)r->ram_index.size() ? r->ram_index[(size_t)experts[i]] : -1;
                            if (at < 0) return false;
                            uint8_t* to = dst + (size_t)i * bx.fetch_bytes;
                            for (int k = 0; k < 4; ++k) {
                                part[i][k] = nullptr;
                                if (!w[k]->base) continue;
                                std::memcpy(to, w[k]->expert(at), w[k]->es);
                                part[i][k] = to;
                                to += (w[k]->es + 4095) & ~(size_t)4095;
                            }
                        }
                        return true;
                    }
                    try { pool->fetch(layer, experts, n, (char*)dst, part); return true; }
                    catch (const std::exception& e) { std::fprintf(stderr, "RAM pool: %s\n", e.what()); return false; }
                }
            };
        }
        for (const Q4xRamx& r : b->ramx) {
            if (r.cpu.ahead) o.ram_wait_ms = 8000.0;                 // (a slow read from the drive is waited for)
            tlm::q4x::Layer& L = m.layers[(size_t)r.layer];
            L.slot_of = r.slot_of.data();
            if (m.n_expert == 0 && m.plain) {                        // a dense part: prompts copy it over (q4x_prefill_dense.inc)
                auto mat = [](const tlm::cpu::ExpertMat& x, int64_t k, int64_t rows) { tlm::q4x::Mat w; w.data = x.base; w.type = x.type; w.ne0 = k; w.ne1 = rows; w.nb1 = x.rs; w.nb2 = x.es; return w; };
                L.ram_gate = mat(r.cpu.gate, m.n_embd, r.cpu.ff); L.ram_up = mat(r.cpu.up, m.n_embd, r.cpu.ff); L.ram_down = mat(r.cpu.down, r.cpu.ff, m.n_embd);
                L.ram_pinned = r.pinned;
                if (r.file) {
                    o.ram_dense_user = b;
                    o.ram_dense_ahead = [](void* u, int layer) {
                        static const int one = 0;
                        for (const Q4xRamx& x : ((Q4xBox*)u)->ramx) if (x.layer == layer && x.file) read_ahead(x.file.get(), &one, 1);
                    };
                }
            }
            auto by_id = [&](int k) { return r.sc[k].empty() ? nullptr : r.sc[k].data(); };   // (split: the scales by expert id, see q4x.h)
            L.sc_gu = by_id(0); L.sc_gate = by_id(1); L.sc_up = by_id(2); L.sc_down = by_id(3);
        }
    }
    std::string why;
    tlm::q4x::Engine* e = tlm::q4x::Engine::create(m, o, why);
    if (!e) { if (err && err_len) std::snprintf(err, err_len, "%s", why.c_str()); delete b; return nullptr; }
    b->e.reset(e);
    q4x_tok_on_card = m.tok_embd.data != nullptr;
    for (const Q4xRamx& r : b->ramx)
        if (b->wk->add_experts((tlm::Mailbox*)e->ram_mailbox(r.layer), r.cpu, r.ram_index.data(), std::max(1, m.n_expert), true) < 0) {
            if (err && err_len) std::snprintf(err, err_len, "the CPU worker can't read layer %d's experts in RAM (their type)", r.layer);
            delete b; return nullptr;
        }
    q4x_box = b;
    return b;
}
int q4x_step(void* p, const float* embd, const float* ple, int pos, float* logits, float* idx) {
    auto* b = (Q4xBox*)p;
    return b->e->step(1, pos, embd, q4x_tok_on_card || q4x_need_ids ? q4x_ids : nullptr, ple, false, logits, idx);
}
const float* q4x_dfl_rows = nullptr;            // (set by engine_dflash_guess: the anchor's and the mask's rows, embedding off the card)
float* q4x_hidden_out = nullptr;                 // (set by engine_window around tlm_window_: where hidden / taps go)
float* q4x_taps_out = nullptr;
int q4x_window(void* p, int n, const float* embd, const float* ple, int pos, int undo, float* logits, float* idx) {
    return ((Q4xBox*)p)->e->step(n, pos, embd, q4x_tok_on_card || q4x_need_ids ? q4x_ids : nullptr, ple, undo != 0, logits, idx, q4x_hidden_out, q4x_taps_out);
}
int q4x_accept(void* p, int n_keep) { return ((Q4xBox*)p)->e->accept(n_keep); }
tlm::q4x::CheckRules q4x_rules(const Model::CardCheck& c) {
    tlm::q4x::CheckRules r;
    r.temperature = c.s.temperature; r.top_p = c.s.top_p; r.min_p = c.s.min_p; r.top_k = c.s.top_k;
    r.repeat_penalty = c.s.repeat_penalty; r.presence_penalty = c.s.presence_penalty; r.frequency_penalty = c.s.frequency_penalty;
    r.repeat_last_n = c.s.repeat_last_n;
    r.ratio = c.ratio; r.recent = c.recent; r.flags = c.flags; r.q = c.q; r.rng = c.rng;
    return r;
}
int q4x_check(void* p, int n, int pos0, const int32_t* toks, const float* embd, const float* ple, const Model::CardCheck* c,
              int32_t* out, int* n_keep, int* n_out, float* idx, float* hidden, float* taps) {
    const tlm::q4x::CheckRules r = q4x_rules(*c);
    tlm::q4x::CheckReport rep;
    const int rc = ((Q4xBox*)p)->e->check(n, pos0, toks, embd, ple, r, rep, idx, hidden, taps);
    if (rc) return rc;
    for (int i = 0; i < rep.n_out; ++i) out[i] = rep.tokens[i];
    *n_keep = rep.n_keep; *n_out = rep.n_out;
    return 0;
}
int q4x_mtp_dist(void* p, int pos0, const float* e, const float* h, float* h_out, const Model::CardCheck* c, Weights* q) {
    return ((Q4xBox*)p)->e->mtp_dist(pos0, e, h, h_out, q4x_rules(*c), *q);
}
int q4x_mtp_chain(void* p, int k, int pos0, const float* e, const float* h, int32_t* toks, float* probs) {
    return ((Q4xBox*)p)->e->mtp_chain(k, pos0, e, h, toks, probs);
}
int q4x_short_add(void* p, const int32_t* ids, int n) { return ((Q4xBox*)p)->e->short_add(ids, n); }
void q4x_short_stats(void* p, long* a, long* b, long* c) { ((Q4xBox*)p)->e->short_stats(*a, *b, *c); }
int q4x_mtp_step(void* p, int n, int pos0, const float* e, const float* h, float* h_out, int32_t* tok, float* prob, float* lg) {
    return ((Q4xBox*)p)->e->mtp_step(n, pos0, e, h, h_out, tok, prob, lg);
}
int q4x_dfl_ctx(void* p, const float* taps, int n, int pos0) { return ((Q4xBox*)p)->e->dfl_context(taps, n, pos0); }
int q4x_dfl_forget(void* p, int from) { return ((Q4xBox*)p)->e->dfl_forget(from); }
int q4x_dfl_guess(void* p, int32_t anchor, int pos, const float* u, int32_t* toks, float* sure, int32_t* cand, float* q) {
    return ((Q4xBox*)p)->e->dfl_guess(anchor, pos, u, toks, sure, cand, q, q4x_dfl_rows);
}
int q4x_dfl_ahead(void* p, int32_t anchor, int pos, const float* u) { return ((Q4xBox*)p)->e->dfl_guess_ahead(anchor, pos, u, q4x_dfl_rows); }
int q4x_dfl_last(void* p, float* unary, float* proj) { return ((Q4xBox*)p)->e->dfl_last(unary, proj); }
int q4x_dfl_take(void* p, int n, int pos0) { return ((Q4xBox*)p)->e->dfl_take_taps(n, pos0); }
int q4x_prefill(void* p, int n, int pos0, const float* e, const float* pl, int nl, float* lg, float* idx, float* hid, float* taps) {
    ((Q4xBox*)p)->e->prefill_ids = e && !q4x_need_ids ? nullptr : q4x_ids;
    return ((Q4xBox*)p)->e->prefill(n, pos0, e, pl, nl, lg, idx, hid, taps);
}
int q4x_prefill_max(void* p) { return ((Q4xBox*)p)->e->prefill_max(); }
void q4x_rope(void* p, const int* r3, const int* b3, int n) { ((Q4xBox*)p)->e->set_rope(r3, b3, n); }
bool q4x_prefill_ok(void* p, int n, int pos0, int nl) {
    const std::string why = ((Q4xBox*)p)->e->prefill_refuse(n, pos0, nl);
    static std::set<std::string> told;
    if (!why.empty() && told.insert(why).second) std::fprintf(stderr, "engine: a prompt isn't read at once (%s)\n", why.c_str());
    return why.empty();
}
const char* q4x_error(void* p) { return ((Q4xBox*)p)->e->error().c_str(); }
void q4x_free(void* p) {
    auto* b = (Q4xBox*)p;
    if (b == q4x_box) q4x_box = nullptr;
    if (b && b->wk) {
        const tlm::cpu::WorkerStats st = b->wk->take_stats();
        std::fprintf(stderr, "engine: experts in RAM: %lld windows answered by the CPU worker (%.1f ms busy), %lld refused, %lld cancelled\n",
                     (long long)st.jobs, st.busy_ms, (long long)st.errors, (long long)st.cancelled);
    }
    delete b;
}
#endif
}

// the engine's queued state commit finished on the host: called before anything outside the
// engine reads or writes the DeltaNet / n-gram state (saves, resets); a no-op otherwise
void engine_settle() {
#if defined(TIERLM_Q4X_ENGINE)
    if (q4x_box && q4x_box->e) q4x_box->e->settle();
#endif
}

// Muse Glimmer: a token's embedding row enters the model RMS-normed, without weights (x / sqrt(mean x^2 + eps))
static void muse_embd_norm(float* o, int n, float eps) {
    double ss = 0;
    for (int j = 0; j < n; ++j) ss += (double)o[j] * o[j];
    const float r = (float)(1.0 / std::sqrt(ss / n + eps));
    for (int j = 0; j < n; ++j) o[j] *= r;
}

std::vector<std::string> new_engine_families() {
#if defined(TIERLM_Q4X_ENGINE)
    return {"qwen4exp", "nemochonk", "qwen35", "qwen35moe", "qwen3next", "gpt-oss", "gemma4", "gemma3", "llama", "qwen2", "qwen3", "qwen3moe", "olmoe", "deepseek2", "deepseek4", "nemotron_h_moe", "inkling2", "inkling2_loop", "sensenova_loop", "muse-glimmer"};
#else
    return {};
#endif
}

bool new_engine_on() {
    const char* e = std::getenv("TIERLM_ENGINE");
    return !(e && !std::strcmp(e, "0")) && !new_engine_families().empty();
}

const char* Model::engine_running() const {
    if (tlm_) return "new";
    return tlm_tried_ || !tlm_on_ ? "off" : "";
}

// Makes the engine for this model, or says (once) why it can't be used. True: made.
#if defined(TIERLM_Q4X_ENGINE)
// Layer i's latent experts (NemoChonk, Nemotron: up, squared relu, down in a narrower width), NE of them, for the engine: on the card, or
// split with RAM (into q4x_ramx). "": done; else why not.
std::string Model::engine_latent_experts(int i, void* layer, int NE) {
    const Hparams& hp = hp_;
    tlm::q4x::Model& m = nc_model;
    tlm::q4x::Layer& L = *(tlm::q4x::Layer*)layer;
    const Layer& y = layers_[i];
    std::string bad;
    auto need = [&](const Tensor* t, const char* what) { if (bad.empty() && (!t || !on_card(t))) bad = std::string(what) + (t ? " isn't on the card" : " is missing"); return t; };
    auto M = [&](const Tensor* t, const char* what) { return q4t(need(t, what)); };
    auto V = [&](const Tensor* t, const char* what) { const float* p = q4f(need(t, what)); if (bad.empty() && !p) bad = std::string(what) + " isn't 32-bit"; return p; };
    const bool split = y.up_xh != nullptr;
    const Tensor *vu = split ? y.up_xh : y.up_x, *vd = split ? y.down_xh : y.down_x;      // (the card's part)
    const Tensor *ru = split ? y.up_xc : y.up_x, *rd = split ? y.down_xc : y.down_x;      // (RAM's)
    if (!vu || !vd || !ru || !rd) return "this kind of experts";
    m.n_ff_exp = std::max(m.n_ff_exp, (int)rd->ne[0]); L.nc.ff = (int)rd->ne[0]; L.nc.ne = NE;
    const bool in_ram = split || !on_card(vu);
    if (!in_ram) {
        L.up = M(vu, "the experts"); L.down = M(vd, "the experts");
        if (y.x_scale_up) L.sc_up = V(y.x_scale_up, "the experts' scales");
        if (y.exp_scale) L.sc_down = V(y.exp_scale, "the experts' scales");
        return bad;
    }
    if (env_off("TIERLM_Q4X_RAMX")) return "experts in RAM";
    for (const Tensor* c : {ru, rd}) {
        const Mem* cb = c->buffer ? c->buffer : c->view_src ? c->view_src->buffer : nullptr;
        if (!cb || !tmem::place_is_host(cb)) return "experts in RAM not in host memory in the file's layout";
    }
    Q4xRamx r;
    r.layer = i;
    r.slot_of.assign((size_t)hp.n_expert, -1); r.ram_index.assign((size_t)hp.n_expert, -1);   // (the engine's lists are as long for every block)
    if (split) {
        if (!y.map_hot || !y.map_cold || !y.hot_mask) return "this split of the experts";
        L.up = M(vu, "the experts"); L.down = M(vd, "the experts");
        for (size_t k = 0; k < live_.size(); ++k) if (live_[k].layer == i) r.live = (int)k;
        std::vector<int32_t> mh((size_t)NE), mc((size_t)NE);
        std::vector<float> mk((size_t)NE);
        tmem::read(y.map_hot, mh.data(), 0, sizeof(int32_t) * NE);
        tmem::read(y.map_cold, mc.data(), 0, sizeof(int32_t) * NE);
        tmem::read(y.hot_mask, mk.data(), 0, sizeof(float) * NE);
        for (int e = 0; e < NE; ++e) { if (mk[e] > 0.0f) r.slot_of[e] = mh[e]; else r.ram_index[e] = mc[e]; }
    } else {                                  // the layer's experts all in RAM: types and strides, no slots
        L.up = q4t(vu); L.down = q4t(vd); L.up.ne2 = L.down.ne2 = 0;
        for (int e = 0; e < NE; ++e) r.ram_index[e] = e;
    }
    auto em = [](const Tensor* t) { tlm::cpu::ExpertMat x; x.base = (const uint8_t*)t->data; x.type = (int)t->type; x.es = t->nb[2]; x.rs = t->nb[1]; return x; };
    r.cpu.xw = r.cpu.d = hp.latent; r.cpu.ff = (int)rd->ne[0];
    r.cpu.up = em(ru); r.cpu.down = em(rd);
    r.cpu.act = tlm::cpu::Act::Relu2; r.cpu.clamp = hp.relu2_clamp;
    if (pool_ && (split ? y.cold_mapped : pool_->knows(i) && place_.pool_whole)) {   // (not split: no expert of the layer in VRAM, LoadState::sec_pool)
        r.pool = std::make_shared<PoolJob>(PoolJob{pool_.get(), i});
        r.cpu.ahead = pool_ahead; r.cpu.ahead_user = r.pool.get();
        r.cpu.up.at = pool_->at(i, 2); r.cpu.down.at = pool_->at(i, 3);
    } else if (y.ssd) { r.cpu.ahead = read_ahead; r.cpu.ahead_user = &ssd_pf_[(size_t)i]; }
    if (!r.take_scales({nullptr, nullptr, y.x_scale_up, y.exp_scale}, NE)) return "expert scales of an unexpected shape";
    q4x_ramx.push_back(std::move(r));
    return bad;
}

// NemoChonk's weights, caches and settings as the engine takes them, into nc_model (experts in RAM into q4x_ramx).
// "": done; else why the engine can't run it.
std::string Model::engine_nc_model() {
    const Hparams& hp = hp_;
    tlm::q4x::Model& m = nc_model;
    m = tlm::q4x::Model{};
    m.nc = true;
    m.kv_type = q4x_kv_type;
    m.n_layer = hp.n_layer; m.n_embd = hp.n_embd; m.hc = hp.nc_streams; m.rms_eps = hp.rms_eps; m.ln_eps = hp.ln_eps; m.relu2_clamp = hp.relu2_clamp;
    m.ssm_state = hp.ssm_state; m.ssm_k_heads = hp.ssm_k_heads; m.ssm_v_heads = hp.ssm_v_heads; m.ssm_conv = hp.ssm_conv;
    m.gdp_updates = hp.gdp_updates; m.gdp_vdim = hp.gdp_vdim; m.latent = hp.latent;
    m.n_head = hp.n_head; m.n_head_kv = 1; m.head_dim = hp.head_dim;
    m.qsa_heads = hp.nc_ih; m.qsa_dim = hp.nc_id; m.qsa_budget = hp.nc_topk;
    m.n_expert = hp.n_expert; m.n_expert_used = hp.n_expert_used; m.expert_renorm = hp.expert_renorm;
    m.expert_scale = hp.expert_scale != 0.0f ? hp.expert_scale : 1.0f;
    m.n_vocab = hp.n_vocab;
    std::string bad;
    auto need = [&](const Tensor* t, const char* what) { if (bad.empty() && (!t || !on_card(t))) bad = std::string(what) + (t ? " isn't on the card" : " is missing"); return t; };
    auto M = [&](const Tensor* t, const char* what) { return q4t(need(t, what)); };
    auto V = [&](const Tensor* t, const char* what) { const float* p = q4f(need(t, what)); if (bad.empty() && !p) bad = std::string(what) + " isn't 32-bit"; return p; };
    int ctx = 0;
    for (int i = 0; i < hp.n_layer; ++i) {
        const Layer& y = layers_[i];
        m.layers.emplace_back();
        tlm::q4x::Layer& L = m.layers.back();
        tlm::q4x::NcLayer& N = L.nc;
        N.ra = V(y.nc_ra, "a stream weight"); N.wa = V(y.nc_wa, "a stream weight"); N.ma = V(y.nc_ma, "a stream weight");
        N.attn_norm = V(y.attn_norm, "a norm");
        L.wq = M(y.wq, "q"); L.wk = M(y.wk, "k"); L.wv = M(y.wv, "v");
        if (y.recurrent) {
            L.kind = tlm::q4x::DELTANET;
            L.z = M(y.wgate, "a GDP layer"); L.beta = M(y.ssm_beta, "a GDP layer"); L.alpha = M(y.ssm_alpha, "a GDP layer"); L.ssm_out = M(y.ssm_out, "a GDP layer");
            L.conv_w = V(y.ssm_conv1d, "a GDP layer"); L.dt = V(y.ssm_dt, "a GDP layer"); L.a = V(y.ssm_a, "a GDP layer"); L.ssm_norm = V(y.ssm_norm, "a GDP layer");
            if (y.conv_states.empty() || y.ssm_states.empty()) return "GDP memories missing";
            L.conv_state = const_cast<float*>(V(y.conv_states[0], "a GDP memory")); L.ssm_state = const_cast<float*>(V(y.ssm_states[0], "a GDP memory"));
        } else {
            L.kind = tlm::q4x::ATTENTION;
            L.wo = M(y.wo, "attention"); L.idx_q = M(y.nc_iq, "the indexer"); L.idx_k = M(y.nc_ik, "the indexer"); N.iw = M(y.nc_iw, "the indexer");
            N.iqn = V(y.nc_iqn, "the indexer"); N.iqn_b = V(y.nc_iqn_b, "the indexer"); N.ikn = V(y.nc_ikn, "the indexer"); N.ikn_b = V(y.nc_ikn_b, "the indexer");
            need(y.k_cache, "the context memory"); need(y.v_cache, "the context memory");
            if (!bad.empty()) return bad;
            L.k_cache = y.k_cache->data; L.v_cache = y.v_cache->data; L.k_row = y.k_cache->nb[2]; L.v_row = y.v_cache->nb[2];
            ctx = ctx ? std::min(ctx, (int)y.k_cache->ne[2]) : (int)y.k_cache->ne[2];
        }
        N.ffn = hp.nc_ffn[i];
        if (!N.ffn) continue;
        N.rf = V(y.nc_rf, "a stream weight"); N.wf = V(y.nc_wf, "a stream weight"); N.mf = V(y.nc_mf, "a stream weight"); N.ffn_norm = V(y.ffn_norm, "a norm");
        if (N.ffn == '-') { N.up_d = M(y.up, "a dense part"); N.down_d = M(y.down, "a dense part"); continue; }
        N.rm = V(y.nc_rm, "a stream weight"); N.exp_norm = V(y.nc_short_norm, "a norm"); N.routed_norm = V(y.routed_norm, "a norm");
        N.lat_down = M(y.lat_down, "the experts' way in"); N.lat_up = M(y.lat_up, "the experts' way out");
        L.router = M(y.router, "the router");
        if (y.exp_probs_b) N.bias = V(y.exp_probs_b, "the router's bias");
        L.up_s = M(y.up_s, "the shared expert"); L.down_s = M(y.down_s, "the shared expert");
        m.n_ff_shexp = std::max(m.n_ff_shexp, (int)L.up_s.ne1);
        if (const std::string why = engine_latent_experts(i, &L, hp.n_expert); !why.empty()) return bad.empty() ? why : bad;
    }
    m.nc_head_read = V(nc_head_read_, "the last read"); m.nc_out_norm = V(out_norm_, "the output norm");
    m.head = M(output_, "the output head");
    m.ctx = ctx;
    return bad;
}

// gpt-oss's weights, caches and settings as the engine takes them, into nc_model (experts in RAM into q4x_ramx).
// "": done; else why the engine can't run it.
std::string Model::engine_gpo_model() {
    const Hparams& hp = hp_;
    tlm::q4x::Model& m = nc_model;
    m = tlm::q4x::Model{};
    m.plain = m.gpo = true;
    m.kv_type = q4x_kv_type;
    m.n_layer = hp.n_layer; m.n_embd = hp.n_embd; m.hc = 1; m.rms_eps = hp.rms_eps;
    m.n_head = hp.n_head; m.n_head_kv = hp.n_head_kv; m.head_dim = hp.head_dim; m.n_rot = hp.n_rot;
    m.rope_base = hp.rope_base; m.rope_ff = hp.rope_ff; m.rope_attn_factor = hp.rope_attn_factor; m.kq_scale = hp.kq_scale;
    m.n_swa = hp.n_swa; m.n_expert = hp.n_expert; m.n_expert_used = hp.n_expert_used;
    m.n_vocab = hp.n_vocab;
    if (rope_freqs_ || hp.rope_scale != 1.0f) return "this rotary scaling";
    if (dfl_ || mtp_) return "a drafter for gpt-oss";
    std::string bad;
    auto need = [&](const Tensor* t, const char* what) { if (bad.empty() && (!t || !on_card(t))) bad = std::string(what) + (t ? " isn't on the card" : " is missing"); return t; };
    auto M = [&](const Tensor* t, const char* what) { return q4t(need(t, what)); };
    auto V = [&](const Tensor* t, const char* what) { const float* p = q4f(need(t, what)); if (bad.empty() && !p) bad = std::string(what) + " isn't 32-bit"; return p; };
    auto B = [&](const Tensor* t, const char* what) { return t ? V(t, what) : nullptr; };   // (a bias, if the file has it)
    int ctx = 0;
    for (int i = 0; i < hp.n_layer; ++i) {
        const Layer& y = layers_[i];
        m.layers.emplace_back();
        tlm::q4x::Layer& L = m.layers.back();
        tlm::q4x::GpoLayer& G = L.gpo;
        L.kind = tlm::q4x::ATTENTION;
        L.mix_attn.norm = V(y.attn_norm, "a norm"); L.mix_ffn.norm = V(y.ffn_norm, "a norm");
        L.wq = M(y.wq, "attention"); L.wk = M(y.wk, "attention"); L.wv = M(y.wv, "attention"); L.wo = M(y.wo, "attention");
        G.bq = B(y.bq, "attention"); G.bk = B(y.bk, "attention"); G.bv = B(y.bv, "attention"); G.bo = B(y.bo, "attention"); G.sinks = B(y.sinks, "attention");
        need(y.k_cache, "the context memory"); need(y.v_cache, "the context memory");
        if (!bad.empty()) return bad;
        L.k_cache = y.k_cache->data; L.v_cache = y.v_cache->data; L.k_row = y.k_cache->nb[2]; L.v_row = y.v_cache->nb[2];
        G.swa = y.swa;
        if (ringed(y)) G.ring = swa_R_;
        else ctx = ctx ? std::min(ctx, (int)y.k_cache->ne[2]) : (int)y.k_cache->ne[2];
        if (!y.router || y.exp_probs_b || y.gate_s || y.x_scale_gu || y.x_scale_gate || y.x_scale_up || y.exp_scale) return "this kind of experts";
        L.router = M(y.router, "the router"); G.router_b = B(y.router_b, "the router");
        const bool split = y.gate_xh || y.gate_up_xh;
        const Tensor* vis[4] = {split ? y.gate_up_xh : y.gate_up_x, split ? y.gate_xh : y.gate_x, split ? y.up_xh : y.up_x, split ? y.down_xh : y.down_x};   // the card's part
        const Tensor* ram[4] = {split ? y.gate_up_xc : y.gate_up_x, split ? y.gate_xc : y.gate_x, split ? y.up_xc : y.up_x, split ? y.down_xc : y.down_x};   // RAM's
        for (const Tensor* const* s : {vis, ram}) if (!s[3] || (!s[0] && (!s[1] || !s[2]))) return "this split of the experts";
        m.n_ff_exp = (int)ram[3]->ne[0];
        const bool in_ram = split || !on_card(vis[3]);
        const Tensor* bc[3] = {split ? y.gate_xbh : y.gate_xb, split ? y.up_xbh : y.up_xb, split ? y.down_xbh : y.down_xb};   // the biases on the card
        if (!in_ram || split) {
            if (vis[0]) L.gate_up = M(vis[0], "the experts"); else { L.gate = M(vis[1], "the experts"); L.up = M(vis[2], "the experts"); }
            L.down = M(vis[3], "the experts");
            G.gate_b = B(bc[0], "the experts' biases"); G.up_b = B(bc[1], "the experts' biases"); G.down_b = B(bc[2], "the experts' biases");
            if ((y.gate_xb && !bc[0]) || (y.up_xb && !bc[1]) || (y.down_xb && !bc[2])) return "the experts' biases aren't on the card";
        }
        if (!in_ram) continue;
        if (env_off("TIERLM_Q4X_RAMX")) return "experts in RAM";
        const Tensor* bh[3] = {y.gate_xb, y.up_xb, y.down_xb};                               // the biases in RAM, all the experts'
        for (const Tensor* t : {ram[0], ram[1], ram[2], ram[3], bh[0], bh[1], bh[2]}) {
            const Mem* cb = t ? (t->buffer ? t->buffer : t->view_src ? t->view_src->buffer : nullptr) : nullptr;
            if (t && (!cb || !tmem::place_is_host(cb))) return "experts in RAM not in host memory in the file's layout";
        }
        for (const Tensor* t : bh) if (t && t->type != NT_F32) return "biases that aren't 32-bit";
        Q4xRamx r;
        r.layer = i;
        const int NE = hp.n_expert;
        r.slot_of.assign((size_t)NE, -1); r.ram_index.assign((size_t)NE, -1);
        if (split) {
            if (!y.map_hot || !y.map_cold || !y.hot_mask) return "this split of the experts";
            for (size_t k = 0; k < live_.size(); ++k) if (live_[k].layer == i) r.live = (int)k;
            std::vector<int32_t> mh((size_t)NE), mc((size_t)NE);
            std::vector<float> mk((size_t)NE);
            tmem::read(y.map_hot, mh.data(), 0, sizeof(int32_t) * NE);
            tmem::read(y.map_cold, mc.data(), 0, sizeof(int32_t) * NE);
            tmem::read(y.hot_mask, mk.data(), 0, sizeof(float) * NE);
            for (int e = 0; e < NE; ++e) { if (mk[e] > 0.0f) r.slot_of[e] = mh[e]; else r.ram_index[e] = mc[e]; }
        } else {                                  // the layer's experts all in RAM: types and strides, no slots
            L.gate_up = q4t(vis[0]); L.gate = q4t(vis[1]); L.up = q4t(vis[2]); L.down = q4t(vis[3]);
            L.gate_up.ne2 = L.gate.ne2 = L.up.ne2 = L.down.ne2 = 0;
            for (int e = 0; e < NE; ++e) r.ram_index[e] = e;
        }
        auto em = [](const Tensor* t) { tlm::cpu::ExpertMat x; if (t) { x.base = (const uint8_t*)t->data; x.type = (int)t->type; x.es = t->nb[2]; x.rs = t->nb[1]; } return x; };
        r.cpu.xw = r.cpu.d = hp.n_embd; r.cpu.ff = m.n_ff_exp;
        r.cpu.gate_up = em(ram[0]); r.cpu.gate = em(ram[1]); r.cpu.up = em(ram[2]); r.cpu.down = em(ram[3]);
        r.cpu.act = tlm::cpu::Act::SwiGluOai; r.cpu.clamp = m.swiglu_limit; r.cpu.alpha = m.swiglu_alpha;
        r.ram_id.assign((size_t)std::max<int64_t>(NE, ram[3]->ne[2]) + 1, 0);
        tlm::cpu::ExpertMat* const to3[3] = {&r.cpu.gate, &r.cpu.up, &r.cpu.down};
        for (int k = 0; k < 3; ++k) if (bh[k]) { to3[k]->bias = (const float*)bh[k]->data; to3[k]->bias_es = (size_t)bh[k]->ne[0]; to3[k]->bias_of = r.ram_id.data(); }
        if (pool_ && split && y.cold_mapped) {
            r.pool = std::make_shared<PoolJob>(PoolJob{pool_.get(), i});
            r.cpu.ahead = pool_ahead; r.cpu.ahead_user = r.pool.get();
            tlm::cpu::ExpertMat* const to[RamPool::kParts] = {&r.cpu.gate_up, &r.cpu.gate, &r.cpu.up, &r.cpu.down};
            for (int k = 0; k < RamPool::kParts; ++k) if (to[k]->base) to[k]->at = pool_->at(i, k);
        } else if (y.ssd) { r.cpu.ahead = read_ahead; r.cpu.ahead_user = &ssd_pf_[(size_t)i]; }
        r.ram_scales();                           // (fills ram_id)
        q4x_ramx.push_back(std::move(r));
    }
    m.out.norm = V(out_norm_, "the last norm");
    m.head = M(output_ ? output_ : tok_embd_, "the output head");
    m.ctx = ctx > 0 ? ctx : max_ctx_;
    return bad;
}

// Inkling 2's weights, memories and settings as the engine takes them, into nc_model (experts in RAM into q4x_ramx).
std::string Model::engine_ink_model() {
    const Hparams& hp = hp_;
    tlm::q4x::Model& m = nc_model;
    m = tlm::q4x::Model{};
    m.ink = true;
    m.kv_type = q4x_kv_type;
    m.n_layer = hp.n_layer; m.n_embd = hp.n_embd; m.hc = 1; m.rms_eps = hp.rms_eps;
    m.n_head = hp.n_head; m.n_head_kv = hp.n_head_kv; m.head_dim = hp.head_dim;
    m.n_swa = hp.n_swa; m.n_expert = hp.n_expert; m.n_expert_used = hp.n_expert_used; m.expert_scale = hp.expert_scale != 0.0f ? hp.expert_scale : 1.0f; m.router_sigmoid = true;
    m.ink_passes = std::max(1, hp.loop_passes); m.ink_lo = m.ink_passes > 1 ? hp.loop_lo : 0; m.ink_hi = m.ink_passes > 1 ? hp.loop_hi : 0;
    m.ink_block = hp.ink_res_block; m.ink_conv = hp.ink_conv; m.ink_rd = hp.ink_rel_dim; m.ink_ext = hp.ink_rel_extent;
    m.ink_qk = hp.ink_qk_clip; m.ink_rclip = hp.ink_rel_clip; m.ink_floor = (float)hp.ink_log_floor; m.ink_alpha = hp.ink_log_alpha; m.situ_b = hp.situ_beta; m.situ_lb = hp.situ_lbeta;
    m.final_softcap = hp.final_softcap; m.n_vocab = hp.n_vocab;
    if (dfl_ || mtp_) return "a drafter for Inkling 2";
    std::string bad;
    auto need = [&](const Tensor* t, const char* what) { if (bad.empty() && (!t || !on_card(t))) bad = std::string(what) + (t ? " isn't on the card" : " is missing"); return t; };
    auto M = [&](const Tensor* t, const char* what) { return q4t(need(t, what)); };
    auto V = [&](const Tensor* t, const char* what) { const float* p = q4f(need(t, what)); if (bad.empty() && !p) bad = std::string(what) + " isn't 32-bit"; return p; };
    int ctx = 0;
    for (int i = 0; i < hp.n_layer; ++i) {
        const Layer& y = layers_[i];
        m.layers.emplace_back();
        tlm::q4x::Layer& L = m.layers.back();
        tlm::q4x::InkLayer& I = L.ink;
        const char* const at = "attention", * const lp = "the loop's gates";
        L.kind = tlm::q4x::ATTENTION;
        if (hp.nh_at(i) != hp.n_head || hp.kvh_at(i) != hp.n_head_kv || hp.hd_at(i) != hp.head_dim) return "layers with different heads";
        I.full = !y.swa;
        L.wq = M(y.wq, at); L.wk = M(y.wk, at); L.wv = M(y.wv, at); L.wo = M(y.wo, at); I.gate = M(y.ink_gate, at); I.rel = M(y.ink_rel, at); I.sink = M(y.ink_sink, at);
        I.qclip = V(y.ink_qclip, at); I.relclip = V(y.ink_relclip, at); I.relb = V(y.ink_relb, at);
        I.kconv = V(y.ink_kconv, "a convolution"); I.vconv = V(y.ink_vconv, "a convolution"); I.aconv = V(y.ink_aconv, "a convolution"); I.fconv = V(y.ink_fconv, "a convolution");
        if (I.full) {
            I.norm[0] = V(y.ink_qn, "a norm"); I.norm[1] = V(y.ink_kn, "a norm"); I.norm[2] = V(y.ink_vn, "a norm");
            I.kcp = M(y.ink_kconvp, "a convolution"); I.vcp = M(y.ink_vconvp, "a convolution");
        } else I.norm[0] = I.norm[1] = I.norm[2] = V(y.attn_norm, "a norm");
        if (i > 0) I.ares = V(y.ink_ares, "a query over the depth");
        I.fres = V(y.ink_fres, "a query over the depth"); I.ffn_norm = V(y.ffn_norm, "a norm");
        const int passes = m.ink_passes > 1 && i >= m.ink_lo && i < m.ink_hi ? m.ink_passes : 1;
        if (passes > 1) {
            // the queries of its four messages (q, k, v, experts): the layer's own tensor, or (the earlier layout) rows of two tensors of the whole model
            const int64_t E = hp.n_embd, at = 2 * (int64_t)(i - m.ink_lo);
            if (hp.ink_earlier) {
                const float *r = V(ink_res_q_, lp), *kv = V(ink_kv_q_, lp);
                if (r && kv) { I.msgq[0] = r + at * E; I.msgq[1] = kv + at * E; I.msgq[2] = kv + (at + 1) * E; I.msgq[3] = r + (at + 1) * E; }
            } else if (const float* q = V(y.ink_msgq, lp)) for (int k = 0; k < 4; ++k) I.msgq[k] = q + k * E;
            for (int k = 0; k < 4; ++k) { I.down[k] = M(y.ink_down[k], lp); I.gain[k] = M(y.ink_gain[k], lp); I.forget[k] = M(y.ink_forget[k], lp); }
        }
        if (!y.swa || !ringed(y)) ctx = ctx ? std::min(ctx, (int)y.k_cache->ne[2]) : (int)y.k_cache->ne[2];
        else I.ring = swa_R_;
        for (int p = 0; p < passes; ++p) {
            const Layer& s = loop_slot(i, p);
            need(s.k_cache, "the context memory"); need(s.v_cache, "the context memory"); need(s.ink_states.empty() ? nullptr : s.ink_states[0], "the convolutions' memory");
            if (!bad.empty()) return bad;
            if (s.ink_states[0]->ne[0] != hp.ink_conv_ch(i) || s.ink_states[0]->ne[1] != Hparams::kInkRing) return "a convolutions' memory of an unexpected shape";
            I.kc.push_back(s.k_cache->data); I.vc.push_back(s.v_cache->data); I.st.push_back((float*)s.ink_states[0]->data);
            L.k_row = s.k_cache->nb[2]; L.v_row = s.v_cache->nb[2];
        }
        L.router = M(y.router, "the router"); L.router_bias = V(y.exp_probs_b, "the router's bias");
        const bool split = y.gate_xh || y.gate_up_xh;
        const Tensor* vis[4] = {split ? y.gate_up_xh : y.gate_up_x, split ? y.gate_xh : y.gate_x, split ? y.up_xh : y.up_x, split ? y.down_xh : y.down_x};   // the card's part
        const Tensor* ram[4] = {split ? y.gate_up_xc : y.gate_up_x, split ? y.gate_xc : y.gate_x, split ? y.up_xc : y.up_x, split ? y.down_xc : y.down_x};   // RAM's
        for (const Tensor* const* s : {vis, ram}) if (!s[3] || (!s[0] && (!s[1] || !s[2]))) return "this split of the experts";
        m.n_ff_exp = (int)ram[3]->ne[0];
        const bool in_ram = split || !on_card(vis[3]);
        if (!in_ram || split) {
            if (vis[0]) L.gate_up = M(vis[0], "the experts"); else { L.gate = M(vis[1], "the experts"); L.up = M(vis[2], "the experts"); }
            L.down = M(vis[3], "the experts");
        }
        if (!in_ram) {
            const char* const sc = "the experts' scales";
            if (y.x_scale_gu) L.sc_gu = V(y.x_scale_gu, sc);
            if (y.x_scale_gate) L.sc_gate = V(y.x_scale_gate, sc);
            if (y.x_scale_up) L.sc_up = V(y.x_scale_up, sc);
            if (y.exp_scale) L.sc_down = V(y.exp_scale, sc);
            continue;
        }
        if (env_off("TIERLM_Q4X_RAMX")) return "experts in RAM";
        for (const Tensor* t : ram) {
            const Mem* cb = t ? (t->buffer ? t->buffer : t->view_src ? t->view_src->buffer : nullptr) : nullptr;
            if (t && (!cb || !tmem::place_is_host(cb))) return "experts in RAM not in host memory in the file's layout";
        }
        Q4xRamx r;
        r.layer = i;
        const int NE = hp.n_expert;
        r.slot_of.assign((size_t)NE, -1); r.ram_index.assign((size_t)NE, -1);
        if (split) {
            if (!y.map_hot || !y.map_cold || !y.hot_mask) return "this split of the experts";
            for (size_t k = 0; k < live_.size(); ++k) if (live_[k].layer == i) r.live = (int)k;
            std::vector<int32_t> mh((size_t)NE), mc((size_t)NE);
            std::vector<float> mk((size_t)NE);
            tmem::read(y.map_hot, mh.data(), 0, sizeof(int32_t) * NE);
            tmem::read(y.map_cold, mc.data(), 0, sizeof(int32_t) * NE);
            tmem::read(y.hot_mask, mk.data(), 0, sizeof(float) * NE);
            for (int e = 0; e < NE; ++e) { if (mk[e] > 0.0f) r.slot_of[e] = mh[e]; else r.ram_index[e] = mc[e]; }
        } else {                                  // the layer's experts all in RAM: types and strides, no slots
            L.gate_up = q4t(vis[0]); L.gate = q4t(vis[1]); L.up = q4t(vis[2]); L.down = q4t(vis[3]);
            L.gate_up.ne2 = L.gate.ne2 = L.up.ne2 = L.down.ne2 = 0;
            for (int e = 0; e < NE; ++e) r.ram_index[e] = e;
        }
        auto em = [](const Tensor* t) { tlm::cpu::ExpertMat x; if (t) { x.base = (const uint8_t*)t->data; x.type = (int)t->type; x.es = t->nb[2]; x.rs = t->nb[1]; } return x; };
        r.cpu.xw = r.cpu.d = hp.n_embd; r.cpu.ff = m.n_ff_exp;
        r.cpu.gate_up = em(ram[0]); r.cpu.gate = em(ram[1]); r.cpu.up = em(ram[2]); r.cpu.down = em(ram[3]);
        r.cpu.act = tlm::cpu::Act::SoftcapSwiGlu; r.cpu.alpha = hp.situ_beta; r.cpu.beta = hp.situ_lbeta;
        if (pool_ && split && y.cold_mapped) {
            r.pool = std::make_shared<PoolJob>(PoolJob{pool_.get(), i});
            r.cpu.ahead = pool_ahead; r.cpu.ahead_user = r.pool.get();
            tlm::cpu::ExpertMat* const to[RamPool::kParts] = {&r.cpu.gate_up, &r.cpu.gate, &r.cpu.up, &r.cpu.down};
            for (int k = 0; k < RamPool::kParts; ++k) if (to[k]->base) to[k]->at = pool_->at(i, k);
        } else if (y.ssd) { r.cpu.ahead = read_ahead; r.cpu.ahead_user = &ssd_pf_[(size_t)i]; }
        if (!r.take_scales({y.x_scale_gu, y.x_scale_gate, y.x_scale_up, y.exp_scale}, NE)) return "expert scales of an unexpected shape";
        q4x_ramx.push_back(std::move(r));
    }
    m.out.norm = V(out_norm_, "the last norm"); m.ink_tok_norm = V(tok_norm_, "the embedding's norm"); m.ink_out_q = V(ink_out_res_, "the last query over the depth");
    m.head = M(output_ ? output_ : tok_embd_, "the output head");
    m.ctx = ctx > 0 ? ctx : max_ctx_;
    return bad;
}

// Nemotron 3.5's weights, memories and settings as the engine takes them, into nc_model (experts in RAM into q4x_ramx).
// "": done; else why the engine can't run it.
std::string Model::engine_nm_model() {
    const Hparams& hp = hp_;
    tlm::q4x::Model& m = nc_model;
    m = tlm::q4x::Model{};
    m.nm = true;
    m.kv_type = q4x_kv_type;
    m.n_layer = hp.n_layer; m.n_embd = hp.n_embd; m.hc = 1; m.rms_eps = hp.rms_eps;
    m.ssm_state = hp.m_inner / hp.m_heads; m.ssm_k_heads = 1; m.ssm_v_heads = hp.m_heads; m.ssm_conv = hp.ssm_conv; m.nm_state = hp.m_state; m.nm_groups = hp.m_groups;
    m.latent = hp.latent;
    m.n_head = hp.n_head; m.n_head_kv = hp.n_head_kv; m.head_dim = hp.head_dim;
    m.n_expert = hp.n_expert; m.n_expert_used = hp.n_expert_used; m.expert_renorm = hp.expert_renorm; m.expert_scale = hp.expert_scale != 0.0f ? hp.expert_scale : 1.0f;
    m.n_vocab = hp.n_vocab;
    if (dfl_) return "a DFlash drafter for Nemotron";
    std::string bad;
    auto need = [&](const Tensor* t, const char* what) { if (bad.empty() && (!t || !on_card(t))) bad = std::string(what) + (t ? " isn't on the card" : " is missing"); return t; };
    auto M = [&](const Tensor* t, const char* what) { return q4t(need(t, what)); };
    auto V = [&](const Tensor* t, const char* what) { const float* p = q4f(need(t, what)); if (bad.empty() && !p) bad = std::string(what) + " isn't 32-bit"; return p; };
    auto one = [&](const Tensor* t) {             // (an NVFP4 file's scale on a whole product)
        float v = 1.0f;
        if (t && t->type == NT_F32 && tmem::count(t) == 1) tmem::read(const_cast<Tensor*>(t), &v, 0, sizeof v);
        else if (t && bad.empty()) bad = "a Mamba product's scale of an unexpected shape";
        return v;
    };
    int ctx = 0;
    for (int i = 0; i < hp.n_layer; ++i) {
        const Layer& y = layers_[i];
        m.layers.emplace_back();
        tlm::q4x::Layer& L = m.layers.back();
        tlm::q4x::NcLayer& N = L.nc;
        const char* const mb = "a Mamba block";
        N.attn_norm = V(y.attn_norm, "a norm");
        L.kind = tlm::q4x::ATTENTION;
        if (hp.block_kind(i) == Hparams::kMamba) {
            L.kind = tlm::q4x::DELTANET;
            L.qkvz = M(y.ssm_in, mb); L.ssm_out = M(y.ssm_out, mb); N.in_scale = one(y.ssm_in_s); N.out_scale = one(y.ssm_out_s);
            L.conv_w = V(y.ssm_conv1d, mb); if (y.ssm_conv_b) N.conv_b = V(y.ssm_conv_b, mb);
            L.dt = V(y.ssm_dt, mb); L.a = V(y.ssm_a, mb); N.ssm_d = V(y.ssm_d, mb); L.ssm_norm = V(y.ssm_norm, mb);
            if (y.conv_states.empty() || y.ssm_states.empty()) return "the Mamba blocks' memories are missing";
            L.conv_state = const_cast<float*>(V(y.conv_states[0], "a Mamba memory")); L.ssm_state = const_cast<float*>(V(y.ssm_states[0], "a Mamba memory"));
        } else if (hp.block_kind(i) == Hparams::kAttn) {
            if (y.bo) return "attention with a bias";
            L.wq = M(y.wq, "attention"); L.wk = M(y.wk, "attention"); L.wv = M(y.wv, "attention"); L.wo = M(y.wo, "attention");
            need(y.k_cache, "the context memory"); need(y.v_cache, "the context memory");
            if (!bad.empty()) return bad;
            L.k_cache = y.k_cache->data; L.v_cache = y.v_cache->data; L.k_row = y.k_cache->nb[2]; L.v_row = y.v_cache->nb[2];
            ctx = ctx ? std::min(ctx, (int)y.k_cache->ne[2]) : (int)y.k_cache->ne[2];
        } else {
            N.ffn = 'E';
            if (hp.n_used_at(i) != hp.n_expert_used) return "blocks that use different numbers of experts a word";
            N.lat_down = M(y.lat_down, "the experts' way in"); N.lat_up = M(y.lat_up, "the experts' way out"); L.router = M(y.router, "the router");
            if (y.exp_probs_b) N.bias = V(y.exp_probs_b, "the router's bias");
            L.up_s = M(y.up_s, "the shared expert"); L.down_s = M(y.down_s, "the shared expert");
            m.n_ff_shexp = std::max(m.n_ff_shexp, (int)L.up_s.ne1);
            if (const std::string why = engine_latent_experts(i, &L, hp.n_expert_at(i)); !why.empty()) return bad.empty() ? why : bad;
        }
        if (!bad.empty()) return bad;
    }
    m.nc_out_norm = V(out_norm_, "the output norm");
    m.head = M(output_ ? output_ : tok_embd_, "the output head");
    m.ctx = ctx;
    return bad;
}

// DeepSeek V4's weights, rings, entries and settings as the engine takes them, into nc_model (experts in RAM into q4x_ramx).
// "": done; else why the engine can't run it.
std::string Model::engine_d4_model() {
    const Hparams& hp = hp_;
    tlm::q4x::Model& m = nc_model;
    m = tlm::q4x::Model{};
    m.d4 = true;
    m.kv_type = q4x_kv_type == 2 ? 2 : 0;         // (the entries: 16-bit unless 32-bit is asked for, as make_kv makes them)
    m.n_layer = hp.n_layer; m.n_embd = hp.n_embd; m.hc = hp.d4_hc; m.rms_eps = hp.rms_eps;
    m.n_head = hp.n_head; m.n_head_kv = 1; m.head_dim = hp.head_dim; m.n_rot = hp.n_rot;
    m.rope_base = hp.rope_base; m.rope_base_swa = hp.d4_cbase; m.rope_ff = hp.d4_rope_ff;
    m.q_lora = hp.q_lora; m.d4_og = hp.d4_og; m.d4_ol = hp.d4_ol; m.d4_hc_iters = hp.d4_hc_iters; m.d4_hc_eps = hp.d4_hc_eps; m.n_swa = hp.d4_win;
    m.qsa_heads = hp.d4_ih; m.qsa_dim = hp.d4_id; m.qsa_budget = hp.d4_itopk;
    m.n_expert = hp.n_expert; m.n_expert_used = hp.n_expert_used; m.expert_renorm = hp.expert_renorm; m.expert_scale = hp.expert_scale;
    m.n_vocab = hp.n_vocab;
    if (dfl_ || mtp_) return "a drafter for DeepSeek V4";
    std::string bad;
    auto need = [&](const Tensor* t, const char* what) { if (bad.empty() && (!t || !on_card(t))) bad = std::string(what) + (t ? " isn't on the card" : " is missing"); return t; };
    auto M = [&](const Tensor* t, const char* what) { return q4t(need(t, what)); };
    auto V = [&](const Tensor* t, const char* what) { const float* p = q4f(need(t, what)); if (bad.empty() && !p) bad = std::string(what) + " isn't 32-bit"; return p; };
    auto mix = [&](tlm::q4x::Mixer& x, const Tensor* norm, const Tensor* fn, const Tensor* base, const Tensor* scale) {
        x.norm = V(norm, "a norm"); x.down = M(fn, "a stream mixer"); x.hc_base = V(base, "a stream mixer"); x.hc_scale = V(scale, "a stream mixer");
    };
    for (int i = 0; i < hp.n_layer; ++i) {
        const Layer& y = layers_[i];
        m.layers.emplace_back();
        tlm::q4x::Layer& L = m.layers.back();
        tlm::q4x::D4Layer& D = L.d4;
        const char* const at = "attention", * const mem = "the context memory";
        L.kind = tlm::q4x::ATTENTION;
        mix(L.mix_attn, y.attn_norm, y.d4_hc_fn[0], y.d4_hc_base[0], y.d4_hc_scale[0]);
        mix(L.mix_ffn, y.ffn_norm, y.d4_hc_fn[1], y.d4_hc_base[1], y.d4_hc_scale[1]);
        D.ratio = hp.d4_ratio_at(i);
        D.q_a = M(y.d4_q_a, at); D.q_a_norm = V(y.d4_q_a_norm, at); L.wq = M(y.d4_q_b, at); D.kv = M(y.d4_kv, at); D.kv_norm = V(y.d4_kv_norm, at);
        D.o_a = M(y.d4_o_a, at); L.wo = M(y.d4_o_b, at); D.sinks = V(y.sinks, at);
        need(y.d4_win, mem);
        if (!bad.empty()) return bad;
        D.win = (float*)y.d4_win->data; D.ring = (int)y.d4_win->ne[1];
        if (D.ratio) {
            D.c_kv = M(y.d4_c_kv, at); D.c_gate = M(y.d4_c_gate, at); D.c_ape = M(y.d4_c_ape, at); D.c_norm = V(y.d4_c_norm, at);
            need(y.d4_ce, mem); need(y.d4_c_rkv, mem); need(y.d4_c_rgate, mem);
            if (!bad.empty()) return bad;
            D.ce = (uint8_t*)y.d4_ce->data; D.keep[0] = (float*)y.d4_c_rkv->data; D.keep[1] = (float*)y.d4_c_rgate->data; D.rr = (int)y.d4_c_rkv->ne[1];
        }
        if (D.ratio == 4) {
            D.i_q_b = M(y.d4_i_q_b, at); D.i_proj = M(y.d4_i_proj, at);
            D.ic_kv = M(y.d4_ic_kv, at); D.ic_gate = M(y.d4_ic_gate, at); D.ic_ape = M(y.d4_ic_ape, at); D.ic_norm = V(y.d4_ic_norm, at);
            need(y.d4_ie, mem); need(y.d4_i_rkv, mem); need(y.d4_i_rgate, mem);
            if (!bad.empty()) return bad;
            D.ie = (uint8_t*)y.d4_ie->data; D.keep[2] = (float*)y.d4_i_rkv->data; D.keep[3] = (float*)y.d4_i_rgate->data;
        }
        D.clamp = i < (int)hp.d4_clamp.size() ? hp.d4_clamp[i] : 0.0f; D.clamp_s = i < (int)hp.d4_clamp_s.size() ? hp.d4_clamp_s[i] : 0.0f;
        L.router = M(y.router, "the router");
        if (i < hp.d4_hash) {
            const Tensor* t = need(y.d4_tid2eid, "the experts by token");
            if (!bad.empty()) return bad;
            if (t->type != NT_I32 || t->ne[0] != hp.n_expert_used || t->ne[1] < hp.n_vocab) return "a table of experts by token of an unexpected shape";
            D.table = (const int32_t*)t->data;
        } else if (y.exp_probs_b) L.router_bias = V(y.exp_probs_b, "the router's bias");
        L.gate_s = M(y.gate_s, "the shared expert"); L.up_s = M(y.up_s, "the shared expert"); L.down_s = M(y.down_s, "the shared expert");
        if (!bad.empty()) return bad;
        m.n_ff_shexp = (int)y.down_s->ne[0];
        if (y.x_scale_gu || y.x_scale_gate || y.x_scale_up || y.exp_scale) return "experts with scales of their own";
        const bool split = y.gate_xh || y.gate_up_xh;
        const Tensor* vis[4] = {split ? y.gate_up_xh : y.gate_up_x, split ? y.gate_xh : y.gate_x, split ? y.up_xh : y.up_x, split ? y.down_xh : y.down_x};   // the card's part
        const Tensor* ram[4] = {split ? y.gate_up_xc : y.gate_up_x, split ? y.gate_xc : y.gate_x, split ? y.up_xc : y.up_x, split ? y.down_xc : y.down_x};   // RAM's
        for (const Tensor* const* s : {vis, ram}) if (!s[3] || (!s[0] && (!s[1] || !s[2]))) return "this split of the experts";
        m.n_ff_exp = (int)ram[3]->ne[0];
        const bool in_ram = split || !on_card(vis[3]);
        if (!in_ram || split) {
            if (vis[0]) L.gate_up = M(vis[0], "the experts"); else { L.gate = M(vis[1], "the experts"); L.up = M(vis[2], "the experts"); }
            L.down = M(vis[3], "the experts");
        }
        if (!in_ram) continue;
        if (env_off("TIERLM_Q4X_RAMX")) return "experts in RAM";
        for (const Tensor* t : ram) {
            const Mem* cb = t ? (t->buffer ? t->buffer : t->view_src ? t->view_src->buffer : nullptr) : nullptr;
            if (t && (!cb || !tmem::place_is_host(cb))) return "experts in RAM not in host memory in the file's layout";
        }
        Q4xRamx r;
        r.layer = i;
        const int NE = hp.n_expert;
        r.slot_of.assign((size_t)NE, -1); r.ram_index.assign((size_t)NE, -1);
        if (split) {
            if (!y.map_hot || !y.map_cold || !y.hot_mask) return "this split of the experts";
            for (size_t k = 0; k < live_.size(); ++k) if (live_[k].layer == i) r.live = (int)k;
            std::vector<int32_t> mh((size_t)NE), mc((size_t)NE);
            std::vector<float> mk((size_t)NE);
            tmem::read(y.map_hot, mh.data(), 0, sizeof(int32_t) * NE);
            tmem::read(y.map_cold, mc.data(), 0, sizeof(int32_t) * NE);
            tmem::read(y.hot_mask, mk.data(), 0, sizeof(float) * NE);
            for (int e = 0; e < NE; ++e) { if (mk[e] > 0.0f) r.slot_of[e] = mh[e]; else r.ram_index[e] = mc[e]; }
        } else {                                  // the layer's experts all in RAM: types and strides, no slots
            L.gate_up = q4t(vis[0]); L.gate = q4t(vis[1]); L.up = q4t(vis[2]); L.down = q4t(vis[3]);
            L.gate_up.ne2 = L.gate.ne2 = L.up.ne2 = L.down.ne2 = 0;
            for (int e = 0; e < NE; ++e) r.ram_index[e] = e;
        }
        auto em = [](const Tensor* t) { tlm::cpu::ExpertMat x; if (t) { x.base = (const uint8_t*)t->data; x.type = (int)t->type; x.es = t->nb[2]; x.rs = t->nb[1]; } return x; };
        r.cpu.xw = r.cpu.d = hp.n_embd; r.cpu.ff = m.n_ff_exp;
        r.cpu.gate_up = em(ram[0]); r.cpu.gate = em(ram[1]); r.cpu.up = em(ram[2]); r.cpu.down = em(ram[3]);
        r.cpu.act = tlm::cpu::Act::SwiGlu; r.cpu.clamp = D.clamp;
        r.ram_id.assign((size_t)std::max<int64_t>(NE, ram[3]->ne[2]) + 1, 0);
        if (pool_ && split && y.cold_mapped) {
            r.pool = std::make_shared<PoolJob>(PoolJob{pool_.get(), i});
            r.cpu.ahead = pool_ahead; r.cpu.ahead_user = r.pool.get();
            tlm::cpu::ExpertMat* const to[RamPool::kParts] = {&r.cpu.gate_up, &r.cpu.gate, &r.cpu.up, &r.cpu.down};
            for (int k = 0; k < RamPool::kParts; ++k) if (to[k]->base) to[k]->at = pool_->at(i, k);
        } else if (y.ssd) { r.cpu.ahead = read_ahead; r.cpu.ahead_user = &ssd_pf_[(size_t)i]; }
        r.ram_scales();                           // (fills ram_id)
        q4x_ramx.push_back(std::move(r));
    }
    mix(m.out, out_norm_, d4_out_fn_, d4_out_base_, d4_out_scale_);
    m.head = M(output_, "the output head");
    m.ctx = max_ctx_;
    return bad;
}

// Gemma 4's (and Gemma 3's) weights, caches and settings as the engine takes them, into nc_model (experts, or a dense model's feed-forward parts, in RAM into
// q4x_ramx). "": done; else why the engine can't run it.
std::string Model::engine_g4_model() {
    const Hparams& hp = hp_;
    tlm::q4x::Model& m = nc_model;
    m = tlm::q4x::Model{};
    m.plain = m.g4 = true;
    m.g4_v_raw = !hp.gemma4; m.kq_scale = hp.kq_scale;      // (Gemma 3: values as they come, the scores times 1 / sqrt(head size))
    m.muse = hp.muse; m.post_eps = hp.post_eps; m.logit_scale = hp.logit_scale;
    if (hp.attn_softcap > 0) return "capped attention scores";
    m.kv_type = q4x_kv_type;
    m.n_layer = hp.n_layer; m.n_embd = hp.n_embd; m.hc = 1; m.rms_eps = hp.rms_eps; m.n_head = hp.n_head;
    m.rope_base = hp.rope_base; m.rope_base_swa = hp.rope_base_swa; m.rope_scale = hp.rope_scale; m.n_swa = hp.n_swa;
    m.n_expert = hp.is_moe() ? hp.n_expert : 0; m.n_expert_used = m.n_expert ? hp.n_expert_used : 0;
    m.final_softcap = hp.final_softcap; m.n_vocab = hp.n_vocab;
    if (!hp.rope_ff.empty()) return "scaled rotary positions";
    if (dfl_ || mtp_) return "a drafter for Gemma 4";
    std::string bad;
    auto need = [&](const Tensor* t, const char* what) { if (bad.empty() && (!t || !on_card(t))) bad = std::string(what) + (t ? " isn't on the card" : " is missing"); return t; };
    auto M = [&](const Tensor* t, const char* what) { return q4t(need(t, what)); };
    auto V = [&](const Tensor* t, const char* what) { const float* p = q4f(need(t, what)); if (bad.empty() && !p) bad = std::string(what) + " isn't 32-bit"; return p; };
    auto host = [](const Tensor* t) { const Mem* b = t->buffer ? t->buffer : t->view_src ? t->view_src->buffer : nullptr; return b && tmem::place_is_host(b); };
    auto em = [](const Tensor* t) { tlm::cpu::ExpertMat x; if (t) { x.base = (const uint8_t*)t->data; x.type = (int)t->type; x.es = t->nb[2]; x.rs = t->nb[1]; } return x; };
    if (rope_freqs_) m.g4_rope_freqs = V(rope_freqs_, "rope_freqs");
    if (g4_ple_tok_) {
        m.g4_ple = hp.g4_ple; m.ple_heads = 1; m.ple_dim = hp.g4_ple * hp.n_layer;
        m.g4_ple_proj = M(g4_ple_proj_, "the per-layer projection"); m.g4_ple_norm = V(g4_ple_norm_, "the per-layer projection");
    }
    int ctx = 0;
    for (int i = 0; i < hp.n_layer; ++i) {
        const Layer& y = layers_[i];
        m.layers.emplace_back();
        tlm::q4x::Layer& L = m.layers.back();
        tlm::q4x::G4Layer& G = L.g4;
        L.kind = tlm::q4x::ATTENTION;
        if (y.bq || y.sinks || y.idx_k) return "this attention variant";
        G.swa = y.swa; G.hd = hp.hd_at(i); G.n_kv = hp.kvh_at(i); G.n_rot = y.rope ? hp.rot_at(i) : 0; G.kv_src = hp.kv_src(i);
        if (hp.muse) G.gate = M(y.wgate, "attention");
        m.head_dim = std::max(m.head_dim, G.hd); m.n_head_kv = std::max(m.n_head_kv, G.n_kv);
        L.mix_attn.norm = V(y.attn_norm, "a norm"); L.mix_ffn.norm = V(y.ffn_norm, "a norm"); G.attn_post = V(y.attn_post_norm, "a norm"); G.ffn_post = V(y.ffn_post_norm, "a norm");
        L.wq = M(y.wq, "attention"); L.wo = M(y.wo, "attention"); L.q_norm = V(y.q_norm, "attention");
        if (G.kv_src < 0) { L.wk = M(y.wk, "attention"); if (y.wv) L.wv = M(y.wv, "attention"); L.k_norm = V(y.k_norm, "attention"); }
        if (bad.empty() && (!cache_ok(y.k_cache) || !cache_ok(y.v_cache) || (ringed(y) && !on_card(y.k_cache)))) bad = "the context memory isn't where the card can use it";
        if (!bad.empty()) return bad;
        L.k_cache = y.k_cache->data; L.v_cache = y.v_cache->data; L.k_row = y.k_cache->nb[2]; L.v_row = y.v_cache->nb[2];
        G.ring = ringed(y) ? swa_R_ : (int)y.k_cache->ne[2];
        if (!ringed(y)) ctx = ctx ? std::min(ctx, G.ring) : G.ring;
        if (y.out_scale) G.out_scale = V(y.out_scale, "the layer's scale");
        if (m.g4_ple) { G.ple_gate = M(y.ple_gate, "a per-layer input"); G.ple_out = M(y.ple_proj, "a per-layer input"); G.ple_post = V(y.ple_post, "a per-layer input"); }
        if (!y.gate || !y.up || !y.down) return "this feed-forward part";
        m.n_ff_shexp = std::max(m.n_ff_shexp, (int)y.down->ne[0]);
        if (m.n_expert == 0 && !on_card(y.gate) && !on_card(y.up) && !on_card(y.down)) {   // a dense model's part in RAM (or on the drive): the CPU worker's
            if (env_off("TIERLM_Q4X_RAMX")) return "feed-forward parts in RAM";
            for (const Tensor* t : {y.gate, y.up, y.down}) if (!host(t)) return "feed-forward parts not in host memory in the file's layout";
            Q4xRamx r;
            r.layer = i;
            r.slot_of.assign(1, -1); r.ram_index.assign(1, 0);
            r.cpu.xw = r.cpu.d = hp.n_embd; r.cpu.ff = (int)y.down->ne[0]; r.cpu.act = hp.muse ? tlm::cpu::Act::SwiGlu : tlm::cpu::Act::GeGlu;
            r.cpu.gate = em(y.gate); r.cpu.up = em(y.up); r.cpu.down = em(y.down);
            if (place_.ssd_weights > 0) {
                r.file = std::make_shared<SsdPrefetch>();
                r.file->parts[0] = y.gate; r.file->parts[1] = y.up; r.file->parts[2] = y.down; r.file->n_expert = 1; r.file->layer = i;
                r.cpu.ahead = read_ahead; r.cpu.ahead_user = r.file.get();
            }
            q4x_ramx.push_back(std::move(r));
            continue;
        }
        L.gate_s = M(y.gate, "a feed-forward part"); L.up_s = M(y.up, "a feed-forward part"); L.down_s = M(y.down, "a feed-forward part");
        if (m.n_expert == 0) continue;
        if (!y.router || y.router_b || y.exp_probs_b || y.gate_s || y.x_scale_gu || y.x_scale_gate || y.x_scale_up) return "this kind of experts";
        L.router = M(y.router, "the router"); G.router_scale = V(y.router_scale, "the router");
        G.pre2 = V(y.ffn_pre_norm2, "a norm"); G.post1 = V(y.ffn_post_norm1, "a norm"); G.post2 = V(y.ffn_post_norm2, "a norm");
        const bool split = y.gate_xh || y.gate_up_xh;
        const Tensor* vis[4] = {split ? y.gate_up_xh : y.gate_up_x, split ? y.gate_xh : y.gate_x, split ? y.up_xh : y.up_x, split ? y.down_xh : y.down_x};   // the card's part
        const Tensor* ram[4] = {split ? y.gate_up_xc : y.gate_up_x, split ? y.gate_xc : y.gate_x, split ? y.up_xc : y.up_x, split ? y.down_xc : y.down_x};   // RAM's
        for (const Tensor* const* s : {vis, ram}) if (!s[3] || (!s[0] && (!s[1] || !s[2]))) return "this split of the experts";
        m.n_ff_exp = (int)ram[3]->ne[0];
        const bool in_ram = split || !on_card(vis[3]);
        if (!in_ram || split) {
            if (vis[0]) L.gate_up = M(vis[0], "the experts"); else { L.gate = M(vis[1], "the experts"); L.up = M(vis[2], "the experts"); }
            L.down = M(vis[3], "the experts");
        }
        if (!in_ram) { if (y.exp_scale) L.sc_down = V(y.exp_scale, "the experts' scales"); continue; }
        if (env_off("TIERLM_Q4X_RAMX")) return "experts in RAM";
        for (const Tensor* t : ram) if (t && !host(t)) return "experts in RAM not in host memory in the file's layout";
        Q4xRamx r;
        r.layer = i;
        const int NE = hp.n_expert;
        r.slot_of.assign((size_t)NE, -1); r.ram_index.assign((size_t)NE, -1);
        if (split) {
            if (!y.map_hot || !y.map_cold || !y.hot_mask) return "this split of the experts";
            for (size_t k = 0; k < live_.size(); ++k) if (live_[k].layer == i) r.live = (int)k;
            std::vector<int32_t> mh((size_t)NE), mc((size_t)NE);
            std::vector<float> mk((size_t)NE);
            tmem::read(y.map_hot, mh.data(), 0, sizeof(int32_t) * NE);
            tmem::read(y.map_cold, mc.data(), 0, sizeof(int32_t) * NE);
            tmem::read(y.hot_mask, mk.data(), 0, sizeof(float) * NE);
            for (int e = 0; e < NE; ++e) { if (mk[e] > 0.0f) r.slot_of[e] = mh[e]; else r.ram_index[e] = mc[e]; }
        } else {                                  // the layer's experts all in RAM: types and strides, no slots
            L.gate_up = q4t(vis[0]); L.gate = q4t(vis[1]); L.up = q4t(vis[2]); L.down = q4t(vis[3]);
            L.gate_up.ne2 = L.gate.ne2 = L.up.ne2 = L.down.ne2 = 0;
            for (int e = 0; e < NE; ++e) r.ram_index[e] = e;
        }
        r.cpu.xw = r.cpu.d = hp.n_embd; r.cpu.ff = m.n_ff_exp; r.cpu.act = tlm::cpu::Act::GeGlu;
        r.cpu.gate_up = em(ram[0]); r.cpu.gate = em(ram[1]); r.cpu.up = em(ram[2]); r.cpu.down = em(ram[3]);
        if (pool_ && split && y.cold_mapped) {
            r.pool = std::make_shared<PoolJob>(PoolJob{pool_.get(), i});
            r.cpu.ahead = pool_ahead; r.cpu.ahead_user = r.pool.get();
            tlm::cpu::ExpertMat* const to[RamPool::kParts] = {&r.cpu.gate_up, &r.cpu.gate, &r.cpu.up, &r.cpu.down};
            for (int k = 0; k < RamPool::kParts; ++k) if (to[k]->base) to[k]->at = pool_->at(i, k);
        } else if (y.ssd) { r.cpu.ahead = read_ahead; r.cpu.ahead_user = &ssd_pf_[(size_t)i]; }
        if (!r.take_scales({nullptr, nullptr, nullptr, y.exp_scale}, NE)) return "expert scales of an unexpected shape";
        q4x_ramx.push_back(std::move(r));
    }
    m.out.norm = V(out_norm_, "the last norm");
    m.head = M(output_ ? output_ : tok_embd_, "the output head");
    m.ctx = ctx > 0 ? ctx : max_ctx_;
    return bad;
}
#endif

void Model::engine_g4_rows(const int32_t* ids, int n, float* out) {
    const int64_t w = g4_ple_tok_->ne[0];
    const size_t rb = g4_ple_tok_->nb[1];
    std::vector<uint8_t> raw(rb);
    for (int c = 0; c < n; ++c) {
        if (ids[c] < 0 || ids[c] >= g4_ple_tok_->ne[1]) throw std::runtime_error("token id out of range");
        tmem::read(g4_ple_tok_, raw.data(), (size_t)ids[c] * rb, rb);
        float* o = out + (size_t)c * (size_t)w;
        if (!tmem::unpack(g4_ple_tok_->type, raw.data(), o, w)) throw std::runtime_error("the per-layer table's type can't be read");
    }
}

bool Model::engine_make() {
    if (tlm_) return true;
    if (tlm_tried_) return false;
    tlm_tried_ = true;
    const Hparams& hp = hp_;
    auto no = [&](const std::string& why) {
        tlm_why_ = why;
        std::fprintf(stderr, "engine: this model can't run (%s)\n", why.c_str());
        return false;
    };
    if (!tlm_v2_) return no("this build has no engine");
#if defined(TIERLM_Q4X_ENGINE)
    const bool nc = tlm_v2_ && hp.nemochonk;       // (NemoChonk: the engine only, engine/families/nemochonk)
    const bool ptf = tlm_v2_ && (hp.plain_tf() || hp.plain_moe() || hp.deepseek()); // (Llama, Mistral, Qwen2, Qwen3, and Qwen3 MoE, OLMoE, Mixtral: the same step, every layer attention without a gate)
    const bool q35 = tlm_v2_ && hp.one_stream();   // (Qwen3.5 / 3.6 / 3.8, and those)
    q4x_plain = q35;
    const bool gpo = tlm_v2_ && hp.gptoss();   // (gpt-oss)
    const bool g4 = tlm_v2_ && hp.gemma;    // (Gemma 4, and Gemma 3 in the same step)
    const bool d4 = tlm_v2_ && hp.dsv4;     // (DeepSeek V4)
    const bool nm = tlm_v2_ && hp.mamba;    // (Nemotron 3.5)
    const bool ink = tlm_v2_ && hp.ink && !(std::getenv("TIERLM_INK") && std::getenv("TIERLM_INK")[0] == '0');   // (Inkling 2; TIERLM_INK=0: off)
    q4x_need_ids = d4;
#else
    const bool nc = false, q35 = false, ptf = false, gpo = false, g4 = false, d4 = false, nm = false, ink = false;
#endif
    const bool own = nc || gpo || g4 || d4 || nm || ink;                  // (a model of its own, made whole: engine_nc_model, engine_gpo_model, engine_g4_model)
    if (!own && !q35 && (hp.arch != "qwen4exp" || !hp.hc)) return no("only Qwen4-35B-A3B's family, NemoChonk, Qwen3.5 to 3.8, Qwen3-Next, gpt-oss, Gemma 3 and 4, Llama, Mixtral, Qwen2, Qwen3, OLMoE, DeepSeek V2, V3 and V4, Nemotron 3.5, Inkling 2 and SenseNova-Loop so far");
#if defined(TIERLM_Q4X_EMU)                      // (tests: the engine's kernels on the host emulator, weights in RAM)
    const bool emu = tlm_v2_;
#else
    const bool emu = false;
#endif
    if (!emu) {
    if (gpus_.size() != 1) return no(gpus_.empty() ? "no graphics card in use" : "more than one GPU");
    const char* bn = tmem::queue_name(gpus_[0]);
    if (!cuda_like(bn)) return no(std::string("not a CUDA or ROCm card (") + bn + ")");
    }
#if defined(TIERLM_Q4X_ENGINE)
    const bool ramx_ok = tlm_v2_ && !env_off("TIERLM_Q4X_RAMX");   // (the new step takes experts in RAM)
    q4x_ramx.clear();
#else
    const bool ramx_ok = false;
#endif
    if (hot_only_ || (!live_.empty() && !ramx_ok)) return no("experts in RAM");
#if defined(TIERLM_Q4X_ENGINE)
    // the context memory's type as the engine numbers it (q4x.h Model::kv_type); TIERLM_Q4X_KV=0: 16-bit only
    q4x_kv_type = kv_t_ == NT_F16 ? 0 : !tlm_v2_ || env_off("TIERLM_Q4X_KV") ? -1 : kv_t_ == NT_Q8_0 ? 1 : kv_t_ == NT_F32 ? 2 :
                  kv_t_ == NT_Q5_0 ? 3 : kv_t_ == NT_Q4_0 ? 4 : -1;
    if (q4x_kv_type < 0) return no("a context memory other than 16-bit");
    for (int j = 0; j < 4; ++j) q4x_rope_sec[j] = hp.mrope ? hp.mrope_sections[j] : 0;
#else
    if (kv_t_ != NT_F16) return no("a context memory other than 16-bit");
#endif
    if (kv_stream_ || (swa_R_ && !gpo && !g4 && !ink)) return no("this context memory layout");
    const int n_seq = n_seq_max(), region = n_seq > 1 ? (seq_region_ ? seq_region_ : max_ctx_ / n_seq / 64 * 64) : 0;
    if (n_seq > 1 && (!own_conns(hp.arch, n_seq) || !tlm_v2_)) return no("several connections");
    if (n_seq > 1 && region < 64) return no("several connections with so little context each");
    if (n_seq > 1 && !seq_region_ && hi_ > 0) return no("several connections, after conversations have begun");
    // the layers in the order a word runs them, (layer, pass). SenseNova-Loop: the engine takes every visit as a layer, the weights shared, the memories
    // each pass's own (Inkling 2 hands its passes over itself)
    std::vector<std::pair<int, int>> run;
    for (int i = 0; i < hp.n_layer; ++i) {
        if (hp.sensenova && hp.looped() && i == hp.loop_lo)
            for (int p = 0; p < hp.loop_passes; ++p) for (int k = hp.loop_lo; k < hp.loop_hi; ++k) run.push_back({k, p});
        if (!(hp.sensenova && hp.looped() && i >= hp.loop_lo && i < hp.loop_hi)) run.push_back({i, 0});
    }
    const int n_run = (int)run.size();
#if defined(TIERLM_Q4X_ENGINE)
    q4x_seqs = Q4xSeqs{};
    q4x_rope_ff.clear();
    if (hp.sensenova) q4x_rope_ff = hp.rope_ff;
    if (n_seq > 1) {
        q4x_seqs.n = n_seq; q4x_seqs.ctx = region;
        for (const QsaLayer& Q : qsa_) if (Q.ratio < 1 || region % Q.ratio) return no("several connections with these attention blocks");
        bool even = true;
        auto next = [&](const std::vector<Tensor*>& t) -> int64_t {   // (the same way from each conversation's to the next one's)
            if (t.empty()) return 0;
            if ((int)t.size() != n_seq) { even = false; return 0; }
            const int64_t d = (const char*)t[1]->data - (const char*)t[0]->data;
            for (int s = 1; s < n_seq; ++s) even = even && t[s]->data && (const char*)t[s]->data - (const char*)t[s - 1]->data == d && on_card(t[s]);
            even = even && d % 4 == 0;
            return d / 4;
        };
        for (int v = 0; v < n_run; ++v) { const Layer& y = loop_slot(run[v].first, run[v].second); q4x_seqs.next.push_back({next(y.conv_states), next(y.ssm_states), next(y.ple_states)}); }
        if (!even) return no("several connections, their memories not laid out evenly");
    }
#endif
    if (!gpo && !g4 && !d4 && ((rope_freqs_ && !ptf) || (!hp.rope_ff.empty() && !hp.deepseek() && !hp.sensenova))) return no("scaled rotary positions");
    if ((hp.mla && !hp.deepseek()) || (hp.mamba && !nm) || (hp.nemochonk && !nc) || (hp.dsv4 && !d4) || (hp.ink && !ink) || (hp.mhc && (!hp.sensenova || hp.mhc != 2)) || (hp.looped() && !ink && !hp.sensenova)) return no("this architecture");
#if defined(TIERLM_Q4X_ENGINE)
    const bool v2 = tlm_v2_;
    if (v2) { tlm_create_ = q4x_create; tlm_step_ = q4x_step; tlm_err_ = q4x_error; tlm_free_ = q4x_free; tlm_window_ = q4x_window; tlm_accept_ = q4x_accept; tlm_mtp_ = q4x_mtp_step; tlm_check_ = q4x_check; tlm_mtpd_ = q4x_mtp_dist; tlm_mtpk_ = q4x_mtp_chain; tlm_short_add_ = q4x_short_add; tlm_short_stats_ = q4x_short_stats;
              tlm_dfl_ctx_ = q4x_dfl_ctx; tlm_dfl_forget_ = q4x_dfl_forget; tlm_dfl_guess_ = q4x_dfl_guess; tlm_dfl_ahead_ = q4x_dfl_ahead; tlm_dfl_last_ = q4x_dfl_last; tlm_dfl_take_ = q4x_dfl_take;
              if (prompt_switch(hp.nemochonk)) { tlm_prefill_ = q4x_prefill; tlm_prefill_max_ = q4x_prefill_max; tlm_prefill_ok_ = q4x_prefill_ok; } }
#endif
    if (!tlm_create_ || !tlm_step_ || !tlm_err_ || !tlm_free_) return no("this build has no new engine");

    em::model m{};
    m.sn = hp.sensenova && hp.mhc ? 1 : 0; m.sn_iters = hp.mhc_iters; m.sn_fixed = hp.mhc_fixed ? 1 : 0; m.sn_pre = hp.mhc_pre_scale;
    m.n_layer = n_run; m.n_embd = hp.n_embd; m.hc = q35 ? 1 : hp.hc; m.rms_eps = hp.rms_eps;
    m.hc_prescaled = hc_pre_ ? 1 : 0;
    m.ssm_state = hp.ssm_state; m.ssm_k_heads = hp.ssm_k_heads; m.ssm_v_heads = hp.ssm_v_heads; m.ssm_conv = hp.ssm_conv;
    m.dn_sigmoid_gate = hp.dn_sigmoid_gate ? 1 : 0; m.v_grouped = hp.v_grouped ? 1 : 0;
    if (ptf) { m.ssm_state = 128; m.ssm_k_heads = m.ssm_v_heads = 1; m.ssm_conv = 4; }   // (no DeltaNet layer: sizes its checks take, nothing uses them)
    m.n_head = hp.n_head; m.n_head_kv = hp.n_head_kv; m.head_dim = hp.head_dim; m.n_rot = hp.n_rot;
    m.rope_base = hp.rope_base; m.rope_scale = hp.rope_scale; m.rope_attn_factor = hp.rope_attn_factor; m.kq_scale = hp.kq_scale;
    m.qsa_heads = hp.qsa_heads; m.qsa_dim = hp.qsa_dim; m.qsa_budget = hp.qsa_budget; m.n_qsa = (int)qsa_.size();
    m.n_expert = hp.n_expert; m.n_expert_used = hp.n_expert_used;
    m.expert_renorm = hp.expert_renorm ? 1 : 0; m.expert_scale = hp.expert_scale;
    if (!gpo && hp.n_expert > 0 && !hp.expert_softmax_first) return no("routers that pick before their softmax");
#if defined(TIERLM_Q4X_ENGINE)
    if (own) {
        if (const std::string why = nc ? engine_nc_model() : g4 ? engine_g4_model() : d4 ? engine_d4_model() : nm ? engine_nm_model() : ink ? engine_ink_model() : engine_gpo_model(); !why.empty()) return no(why);
        tlm_create_ = nc_create;
    }
#endif
    if (hp.deepseek()) {
        if (hp.n_group > 1) return no("experts chosen by groups");
        m.mla = 1; m.q_lora = hp.q_lora; m.kv_lora = hp.kv_lora; m.nope = hp.nope; m.v_dim = hp.v_dim; m.router_sigmoid = hp.expert_sigmoid ? 1 : 0;
#if defined(TIERLM_Q4X_ENGINE)
        q4x_rope_ff = hp.rope_ff;
#endif
    } else if (hp.expert_sigmoid && !own) return no("routers with a sigmoid");
    m.n_vocab = hp.n_vocab;
    if (hp.any_ple()) {
        if (!ple_embd_) return no("the n-gram table is missing");
        m.ple_dim = hp.ple_dim; m.ple_heads = hp.ngram.heads(); m.ple_kernel = hp.ple_kernel; m.ple_dil = hp.ngram.ngram;
    }
    std::vector<em::layer> L((size_t)n_run);
    int ctx = 0;
#if defined(TIERLM_Q4X_ENGINE)
    if (own) ctx = nc_model.ctx;
#endif
    // every tensor the engine reads must be in the card's memory
    std::string where;
    auto need = [&](const Tensor* t, const char* what) {
        if (t && !emu && !on_card(t) && where.empty()) where = what;
        return t;
    };
    const tmem::Kind pin_kind = gpus_.empty() ? nullptr : tmem::dev_host_kind(tmem::queue_device(gpus_[0]));   // (page-locked RAM)
    const char* const pin_name = pin_kind ? tmem::kind_name(pin_kind) : nullptr;
    for (int v = 0; v < n_run && !own; ++v) {
        const int i = run[v].first;
        const Layer& y = run[v].second ? loop_slot(i, run[v].second) : layers_[i];
        em::layer& l = L[(size_t)v];
        if (m.sn && i >= hp.mhc_lo && i < hp.mhc_hi) {
            l.sn_aw = f32p(need(y.mhc_a_w, "a stream router")); l.sn_ab = f32p(need(y.mhc_a_b, "a stream router"));
            l.sn_fw = f32p(need(y.mhc_f_w, "a stream router")); l.sn_fb = f32p(need(y.mhc_f_b, "a stream router"));
            if (!l.sn_aw || !l.sn_ab || !l.sn_fw || !l.sn_fb) return no("stream routers that aren't 32-bit");
            l.sn_enter = i == hp.mhc_lo; l.sn_leave = i == hp.mhc_hi - 1;
        }
        auto mixer = [&](em::mixer& mx, Tensor* norm, Tensor* di, Tensor* down, Tensor* inj, Tensor* up) {
            mx.norm = f32p(need(norm, "a mixer's norm"));
            mx.di = mat_of(need(di, "a mixer")); mx.down = mat_of(need(down, "a mixer")); mx.inj = mat_of(need(inj, "a mixer")); mx.up = mat_of(need(up, "a mixer"));
        };
        if (q35) {                               // (no mixers: the layer's two norms in their place)
            mixer(l.mix_attn, y.attn_norm, nullptr, nullptr, nullptr, nullptr);
            mixer(l.mix_ffn, y.ffn_norm, nullptr, nullptr, nullptr, nullptr);
        } else {
        mixer(l.mix_attn, y.hc_a_norm, y.hc_a_di, y.hc_a_down, y.hc_a_inj, y.hc_a_up);
        mixer(l.mix_ffn, y.hc_f_norm, y.hc_f_di, y.hc_f_down, y.hc_f_inj, y.hc_f_up);
        }
        if (i == 0) m.hc_rank = y.hc_a_up ? (int)y.hc_a_up->ne[0] : 0;
        if (y.recurrent) {
            l.kind = em::DELTANET;
            if (!y.wqkv_z && (!y.wqkv || !y.wgate)) return no("DeltaNet layers without their projections");
            Tensor* const ba = hp.v_grouped ? y.ssm_ba : y.ssm_beta_alpha;   // (Qwen3-Next's: per key head)
            if (!ba && (!y.ssm_beta || !y.ssm_alpha)) return no("DeltaNet layers without beta and alpha");
            if (y.ssm_beta && y.ssm_beta->ne[1] != hp.ssm_v_heads) return no("DeltaNet with several updates a token");
            l.qkv = mat_of(need(y.wqkv_z ? nullptr : y.wqkv, "DeltaNet")); l.z = mat_of(need(y.wqkv_z ? nullptr : y.wgate, "DeltaNet"));
            l.beta = mat_of(need(ba ? nullptr : y.ssm_beta, "DeltaNet")); l.alpha = mat_of(need(ba ? nullptr : y.ssm_alpha, "DeltaNet"));
            if (y.conv_states.empty() || y.ssm_states.empty()) return no("DeltaNet memories missing");
            l.qkvz = mat_of(need(y.wqkv_z, "DeltaNet")); l.ba = mat_of(need(ba, "DeltaNet")); l.ssm_out = mat_of(need(y.ssm_out, "DeltaNet"));
            l.conv_w = f32p(need(y.ssm_conv1d, "DeltaNet")); l.dt = f32p(need(y.ssm_dt, "DeltaNet")); l.a = f32p(need(y.ssm_a, "DeltaNet"));
            l.ssm_norm = f32p(need(y.ssm_norm, "DeltaNet"));
            Tensor *cs = y.conv_states[0], *ss = y.ssm_states[0];
            if (!cs || !ss || cs->type != NT_F32 || ss->type != NT_F32 || (!emu && !on_card(cs)) || (!emu && !on_card(ss))) return no("DeltaNet memories not on the card");
            l.conv_state = (float*)cs->data; l.ssm_state = (float*)ss->data;
            if (y.ssm_conv_b) return no("this DeltaNet variant");
        } else if (hp.deepseek()) {              // latent attention: one row a token for all the heads
            l.kind = em::ATTENTION;
            l.wq_a = mat_of(need(y.wq_a, "attention")); l.wq = mat_of(need(hp.q_lora ? y.wq_b : y.wq, "attention")); l.wkv_a = mat_of(need(y.wkv_a, "attention")); l.wo = mat_of(need(y.wo, "attention"));
            l.kb = exps(need(y.wk_b, "attention")); l.vb = exps(need(y.wv_b, "attention"));
            l.q_a_norm = f32p(need(y.q_a_norm, "attention")); l.kv_a_norm = f32p(need(y.kv_a_norm, "attention"));
            if (!y.k_cache || (!emu && !cache_ok(y.k_cache))) return no("context memory not on the card");
            l.k_cache = y.k_cache->data; l.k_row = y.k_cache->nb[2];
            ctx = ctx ? std::min(ctx, (int)y.k_cache->ne[2]) : (int)y.k_cache->ne[2];
        } else {
            l.kind = em::ATTENTION;
            if ((!hp.gated_attn && !ptf) || (y.bq && !ptf) || y.bo || y.attn_post_norm || y.sinks) return no("this attention variant");
            if (ptf) { l.bq = f32p(need(y.bq, "attention")); l.bk = f32p(need(y.bk, "attention")); l.bv = f32p(need(y.bv, "attention"));
                       if ((y.bq && !l.bq) || (y.bk && !l.bk) || (y.bv && !l.bv)) return no("attention biases that aren't 32-bit"); }
            l.wq = mat_of(need(y.wq, "attention")); l.wk = mat_of(need(y.wk, "attention")); l.wv = mat_of(need(y.wv, "attention")); l.wo = mat_of(need(y.wo, "attention"));
            l.q_norm = f32p(need(y.q_norm, "attention")); l.k_norm = f32p(need(y.k_norm, "attention"));
            if (!y.k_cache || !y.v_cache || (!emu && !(hp.dense_reader() ? cache_ok(y.k_cache) && cache_ok(y.v_cache) : on_card(y.k_cache) && on_card(y.v_cache)))) return no("context memory not on the card");
            l.k_cache = y.k_cache->data; l.v_cache = y.v_cache->data;
            l.k_row = y.k_cache->nb[2]; l.v_row = y.v_cache->nb[2];
            ctx = ctx ? std::min(ctx, (int)y.k_cache->ne[2]) : (int)y.k_cache->ne[2];
            if (y.idx_k) {
                if (y.qsa < 0 || !y.qsa_kc || (!emu && !on_card(y.qsa_kc)) || y.qsa_kc->type != NT_F16) return no("QSA's keys not on the card");
                l.idx_q = mat_of(need(y.idx_q, "QSA")); l.idx_k = mat_of(need(y.idx_k, "QSA"));
                l.idx_q_norm = f32p(need(y.idx_q_norm, "QSA")); l.idx_k_norm = f32p(need(y.idx_k_norm, "QSA"));
                l.kc = y.qsa_kc->data;
                l.qsa_ratio = qsa_[y.qsa].ratio;
                l.qsa_slot = y.qsa;
                ctx = std::min(ctx, (int)y.qsa_kc->ne[1]);
            }
        }
        if (q35 && !y.router && hp.n_expert == 0) {  // a dense model's feed-forward part, in the shared expert's place
            if (!y.gate || !y.up || !y.down) return no("this feed-forward part");
            m.n_ff_shexp = (int)y.down->ne[0];
            if (!emu && !on_card(y.gate) && !on_card(y.up) && !on_card(y.down)) {   // in RAM (or on the drive): the CPU worker's, as one expert
#if defined(TIERLM_Q4X_ENGINE)
                if (!ramx_ok) return no("feed-forward parts in RAM");
                for (const Tensor* c : {y.gate, y.up, y.down}) {
                    const Mem* cb = c->buffer ? c->buffer : c->view_src ? c->view_src->buffer : nullptr;
                    if (!cb || !tmem::place_is_host(cb)) return no("feed-forward parts not in host memory in the file's layout");
                }
                Q4xRamx r;
                r.layer = v;
                r.slot_of.assign(1, -1); r.ram_index.assign(1, 0);
                auto em = [](const Tensor* t) { tlm::cpu::ExpertMat x; x.base = (const uint8_t*)t->data; x.type = (int)t->type; x.es = t->nb[2]; x.rs = t->nb[1]; return x; };
                r.cpu.xw = r.cpu.d = hp.n_embd; r.cpu.ff = (int)y.down->ne[0];
                r.cpu.gate = em(y.gate); r.cpu.up = em(y.up); r.cpu.down = em(y.down);
                r.pinned = pin_name;
                for (const Tensor* c : {y.gate, y.up, y.down}) {
                    const Mem* cb = c->buffer ? c->buffer : c->view_src->buffer;
                    r.pinned = r.pinned && !std::strcmp(tmem::place_name(const_cast<Mem*>(cb)), pin_name);
                }
                if (place_.ssd_weights > 0 && !r.pinned) {    // (some of them on the drive: their pages asked for together, before they are read)
                    r.file = std::make_shared<SsdPrefetch>();
                    r.file->parts[0] = y.gate; r.file->parts[1] = y.up; r.file->parts[2] = y.down; r.file->n_expert = 1; r.file->layer = i;
                    r.cpu.ahead = read_ahead; r.cpu.ahead_user = r.file.get();
                }
                q4x_ramx.push_back(std::move(r));
                continue;
#endif
            }
            l.gate_s = mat_of(need(y.gate, "a feed-forward part")); l.up_s = mat_of(need(y.up, "a feed-forward part")); l.down_s = mat_of(need(y.down, "a feed-forward part"));
            continue;
        }
        if (hp.deepseek() && !y.router) {        // its first layers: a dense part, on the card
            if (!y.gate || !y.up || !y.down) return no("this feed-forward part");
            m.n_ff_lead = std::max(m.n_ff_lead, (int)y.down->ne[0]);
            l.gate_s = mat_of(need(y.gate, "a feed-forward part")); l.up_s = mat_of(need(y.up, "a feed-forward part")); l.down_s = mat_of(need(y.down, "a feed-forward part"));
            continue;
        }
        if (y.exp_probs_b && hp.deepseek()) {
            l.router_bias = f32p(need(y.exp_probs_b, "the router's bias"));
            if (!l.router_bias) return no("a router bias that isn't 32-bit");
        }
        if (!y.router || y.router_b || (y.exp_probs_b && !hp.deepseek()) || y.lat_down || y.routed_norm || y.router_scale) return no("this kind of experts");
        l.router = mat_of(need(y.router, "the router"));
        // a layer whose experts are all in RAM (whole layers of experts, or none of its experts chosen for VRAM)
        const Tensor* const gx = y.gate_up_x ? y.gate_up_x : y.gate_x;
        const bool whole_ram = !emu && !(y.gate_xh || y.gate_up_xh) && gx && !on_card(gx);
        if (y.gate_xh || y.gate_up_xh) {         // split: the VRAM part's slot arrays here, the RAM part to the CPU worker
#if defined(TIERLM_Q4X_ENGINE)
            if (!ramx_ok) return no("experts split between VRAM and RAM");
            if (!y.down_xh || !y.down_xc || !y.map_hot || !y.map_cold || !y.hot_mask || (y.gate_up_xh ? !y.gate_up_xc : (!y.gate_xc || !y.up_xc)))
                return no("this split of the experts");
            for (const Tensor* c : {y.gate_up_xc, y.gate_xc, y.up_xc, y.down_xc}) {
                const Mem* cb = c ? (c->buffer ? c->buffer : c->view_src ? c->view_src->buffer : nullptr) : nullptr;
                if (c && !emu && (!cb || !tmem::place_is_host(cb))) return no("experts in RAM not in host memory");
            }
            l.gate_up = exps(need(y.gate_up_xh, "the experts")); l.gate = exps(need(y.gate_xh, "the experts")); l.up = exps(need(y.up_xh, "the experts"));
            l.down = exps(need(y.down_xh, "the experts"));
            Q4xRamx r;
            r.layer = i;
            for (size_t k = 0; k < live_.size(); ++k) if (live_[k].layer == i) r.live = (int)k;
            const int NE = hp.n_expert;
            std::vector<int32_t> mh((size_t)NE), mc((size_t)NE);
            std::vector<float> mk((size_t)NE);
            tmem::read(y.map_hot, mh.data(), 0, sizeof(int32_t) * NE);
            tmem::read(y.map_cold, mc.data(), 0, sizeof(int32_t) * NE);
            tmem::read(y.hot_mask, mk.data(), 0, sizeof(float) * NE);
            r.slot_of.assign((size_t)NE, -1); r.ram_index.assign((size_t)NE, -1);
            for (int e = 0; e < NE; ++e) { if (mk[e] > 0.0f) r.slot_of[e] = mh[e]; else r.ram_index[e] = mc[e]; }
            auto em = [](const Tensor* t) { tlm::cpu::ExpertMat x; if (t) { x.base = (const uint8_t*)t->data; x.type = (int)t->type; x.es = t->nb[2]; x.rs = t->nb[1]; } return x; };
            r.cpu.xw = hp.n_embd; r.cpu.d = hp.n_embd; r.cpu.ff = (int)y.down_xc->ne[0];
            r.cpu.gate_up = em(y.gate_up_xc); r.cpu.gate = em(y.gate_xc); r.cpu.up = em(y.up_xc); r.cpu.down = em(y.down_xc);
            if (pool_ && y.cold_mapped) {        // the RAM pool holds them (or fetches them from the file)
                r.pool = std::make_shared<PoolJob>(PoolJob{pool_.get(), i});
                r.cpu.ahead = pool_ahead; r.cpu.ahead_user = r.pool.get();
                tlm::cpu::ExpertMat* const to[RamPool::kParts] = {&r.cpu.gate_up, &r.cpu.gate, &r.cpu.up, &r.cpu.down};
                for (int k = 0; k < RamPool::kParts; ++k) if (to[k]->base) to[k]->at = pool_->at(i, k);
            } else if (y.ssd) { r.cpu.ahead = read_ahead; r.cpu.ahead_user = &ssd_pf_[(size_t)i]; }
            if (!r.take_scales({y.x_scale_gu, y.x_scale_gate, y.x_scale_up, y.exp_scale}, NE)) return no("expert scales of an unexpected shape");
            q4x_ramx.push_back(std::move(r));
#else
            return no("experts split between VRAM and RAM");
#endif
        } else if (whole_ram) {                  // no VRAM slots: every pick is the CPU worker's
#if defined(TIERLM_Q4X_ENGINE)
            if (!ramx_ok) return no("experts in RAM");
            if (!y.down_x || (!y.gate_up_x && !y.up_x)) return no("this kind of experts");
            for (const Tensor* c : {y.gate_up_x, y.gate_up_x ? nullptr : y.gate_x, y.gate_up_x ? nullptr : y.up_x, y.down_x}) {
                const Mem* cb = c ? (c->buffer ? c->buffer : c->view_src ? c->view_src->buffer : nullptr) : nullptr;
                if (c && (!cb || !tmem::place_is_host(cb))) return no("experts in RAM not in host memory in the file's layout");
            }
            auto shape = [](const Tensor* t) { em::exp x = exps(t); x.ne2 = 0; return x; };   // (types and strides; no slot, so never read on the card)
            l.gate_up = shape(y.gate_up_x); l.gate = shape(y.gate_up_x ? nullptr : y.gate_x); l.up = shape(y.gate_up_x ? nullptr : y.up_x); l.down = shape(y.down_x);
            Q4xRamx r;
            r.layer = i;
            const int NE = hp.n_expert;
            r.slot_of.assign((size_t)NE, -1); r.ram_index.resize((size_t)NE);
            for (int e = 0; e < NE; ++e) r.ram_index[e] = e;
            auto em = [](const Tensor* t) { tlm::cpu::ExpertMat x; if (t) { x.base = (const uint8_t*)t->data; x.type = (int)t->type; x.es = t->nb[2]; x.rs = t->nb[1]; } return x; };
            r.cpu.xw = hp.n_embd; r.cpu.d = hp.n_embd; r.cpu.ff = (int)y.down_x->ne[0];
            if (y.ssd) { r.cpu.ahead = read_ahead; r.cpu.ahead_user = &ssd_pf_[(size_t)i]; }
            r.cpu.gate_up = em(y.gate_up_x); r.cpu.gate = em(y.gate_up_x ? nullptr : y.gate_x); r.cpu.up = em(y.gate_up_x ? nullptr : y.up_x); r.cpu.down = em(y.down_x);
            if (!r.take_scales({y.x_scale_gu, y.x_scale_gate, y.x_scale_up, y.exp_scale}, NE)) return no("expert scales of an unexpected shape");
            q4x_ramx.push_back(std::move(r));
#else
            return no("experts in RAM");
#endif
        } else {
            l.gate_up = exps(need(y.gate_up_x, "the experts")); l.gate = exps(need(y.gate_x, "the experts")); l.up = exps(need(y.up_x, "the experts"));
            l.down = exps(need(y.down_x, "the experts"));
#if defined(TIERLM_Q4X_EMU)
            // (tests, the host emulator: TIERLM_Q4X_RAMX_TEST=k splits every layer as a placement would: experts e % k == 0
            // in VRAM slots, last first, the rest answered by the CPU worker from the file's tensors)
            if (const char* rt = std::getenv("TIERLM_Q4X_RAMX_TEST"); rt && std::atoi(rt) > 0 && ramx_ok) {
                const int k = std::atoi(rt), NE = hp.n_expert;
                Q4xRamx r;
                r.layer = i;
                std::vector<int> vram;
                for (int e = NE - 1; e >= 0; --e) if (e % k == 0) vram.push_back(e);
                r.slot_of.assign((size_t)NE, -1); r.ram_index.assign((size_t)NE, -1);
                for (size_t sl = 0; sl < vram.size(); ++sl) r.slot_of[(size_t)vram[sl]] = (int32_t)sl;
                for (int e = 0; e < NE; ++e) if (r.slot_of[e] < 0) r.ram_index[e] = e;
                auto slots = [&](const Tensor* t, em::exp& x) {
                    if (!t) return;
                    r.own.emplace_back(vram.size() * t->nb[2]);
                    for (size_t sl = 0; sl < vram.size(); ++sl) std::memcpy(r.own.back().data() + sl * t->nb[2], (const uint8_t*)t->data + (size_t)vram[sl] * t->nb[2], t->nb[2]);
                    x.data = r.own.back().data(); x.ne2 = (int64_t)vram.size();
                };
                slots(y.gate_up_x, l.gate_up); slots(y.gate_x, l.gate); slots(y.up_x, l.up); slots(y.down_x, l.down);
                auto em = [](const Tensor* t) { tlm::cpu::ExpertMat x; if (t) { x.base = (const uint8_t*)t->data; x.type = (int)t->type; x.es = t->nb[2]; x.rs = t->nb[1]; } return x; };
                r.cpu.xw = hp.n_embd; r.cpu.d = hp.n_embd; r.cpu.ff = (int)y.down_x->ne[0];
                r.cpu.gate_up = em(y.gate_up_x); r.cpu.gate = em(y.gate_x); r.cpu.up = em(y.up_x); r.cpu.down = em(y.down_x);
                if (!r.take_scales({y.x_scale_gu, y.x_scale_gate, y.x_scale_up, y.exp_scale}, NE)) return no("expert scales of an unexpected shape");
                q4x_ramx.push_back(std::move(r));
            }
#endif
        }
        if (!(y.gate_xh || y.gate_up_xh) && !whole_ram) {   // (with experts in RAM they sit there too: Q4xRamx::take_scales has them)
            l.sc_gu = f32p(need(y.x_scale_gu, "the experts' scales")); l.sc_gate = f32p(need(y.x_scale_gate, "the experts' scales"));
            l.sc_up = f32p(need(y.x_scale_up, "the experts' scales"));
            l.sc_down = f32p(need(y.exp_scale, "the experts' scales"));
        }
        if (y.gate_xb || y.up_xb || y.down_xb) return no("experts with biases");
        if ((y.gate_s || y.up_s || y.down_s || !ptf) && (!y.gate_s || !y.up_s || !y.down_s)) return no("experts without a shared expert");
        l.gate_s = mat_of(need(y.gate_s, "the shared expert")); l.up_s = mat_of(need(y.up_s, "the shared expert"));
        l.down_s = mat_of(need(y.down_s, "the shared expert")); l.gate_inp_s = mat_of(need(y.gate_inp_s, "the shared expert"));
        if (m.n_ff_exp == 0) { m.n_ff_exp = (int)(y.down_x ? y.down_x->ne[0] : y.down_xh ? y.down_xh->ne[0] : 0); m.n_ff_shexp = y.down_s ? (int)y.down_s->ne[0] : 0; }
        if (y.ple_key) {
            if (y.ple_states.empty() || !y.ple_states[0] || (!emu && !on_card(y.ple_states[0])) || y.ple_states[0]->type != NT_F32)
                return no("the n-gram memory not on the card");
            if (!y.ple_conv || (y.ple_conv->type != NT_F32 && y.ple_conv->type != NT_F16 && y.ple_conv->type != NT_BF16))
                return no("an n-gram convolution of an unexpected type");
            l.ple_key = mat_of(need(y.ple_key, "the n-gram embedding")); l.ple_value = mat_of(need(y.ple_value, "the n-gram embedding"));
            l.ple_norm_key = f32p(need(y.ple_norm_key, "the n-gram embedding")); l.ple_norm_query = f32p(need(y.ple_norm_query, "the n-gram embedding"));
            l.ple_norm_conv = f32p(need(y.ple_norm_conv, "the n-gram embedding")); l.ple_conv = f32p(need(y.ple_conv, "the n-gram embedding"));
            if (!l.ple_conv) { l.ple_conv_raw = y.ple_conv->data; l.ple_conv_type = (int)y.ple_conv->type; }
            l.ple_state = (float*)y.ple_states[0]->data;
        }
    }
    if (!own) {
    m.out_norm = f32p(need(q35 ? out_norm_ : out_hc_norm_, "the last mixer"));
    m.out_down = mat_of(need(out_hc_down_, "the last mixer"));
    m.out_up = mat_of(need(out_hc_up_, "the last mixer"));
    }
    if (ptf) {
        m.norm_whole = hp.qk_norm == Hparams::kFull ? 1 : 0;
        m.rope_pairs = hp.rope_neox ? 0 : 1; m.rope_ff = f32p(need(rope_freqs_, "rope_freqs"));
        if (rope_freqs_ && (!m.rope_ff || rope_freqs_->ne[0] != hp.n_rot / 2)) return no("these rotary factors");
    }
    m.head = mat_of(need(output_ || !(gpo || g4 || ptf) ? output_ : tok_embd_, "the output head"));
    if (!where.empty()) return no(where + " isn't on the card");
    m.ctx = ctx;
    m.layers = L.data();
    char err[512] = {};
    const char* dn = emu ? "the host emulator" : tmem::dev_name(tmem::queue_device(gpus_[0]));
    const char* digits = dn + std::strlen(dn);
    while (digits > dn && digits[-1] >= '0' && digits[-1] <= '9') --digits;
    const int dev = *digits ? std::atoi(digits) : 0;
    if (!emu) tmem::queue_wait(gpus_[0]);
#if defined(TIERLM_Q4X_ENGINE)
    if (v2) {                                    // the drafters' inputs: MTP reads the copies, DFlash its tapped layers
        q4x_want_hidden = !dfl_;                 // (a DFlash drafter replaces the MTP block: nothing reads the hidden states)
        q4x_tap_layers.clear();
        if (dfl_) {
            q4x_tap_layers.assign(dfl_->cf.taps.size(), -1);
            for (int li = 0; li < (int)dfl_->tap_slot.size(); ++li)
                if (dfl_->tap_slot[li] >= 0) q4x_tap_layers[(size_t)dfl_->tap_slot[li]] = li;
            for (int l : q4x_tap_layers) if (l < 0) return no("a DFlash tap past the last layer");
        }
        // the MTP block (TIERLM_Q4X_MTP=0: off): one full-attention layer with its own cache
        q4x_mtp = tlm::q4x::MtpBlock{};
        const char* qm = std::getenv("TIERLM_Q4X_MTP");
        const Layer* y = mtp_.get();
        if ((nc || nm) && y && (!qm || qm[0] != '0')) {  // NemoChonk's: one stream, the same attention and latent experts. Nemotron 3.5 Super's: plain attention, then latent experts
            std::string why;
            auto need = [&](const Tensor* t, const char* what) { if (why.empty() && (!t || !on_card(t))) why = std::string(what) + (t ? " isn't on the card" : " is missing"); return t; };
            auto M = [&](const Tensor* t, const char* what) { return q4t(need(t, what)); };
            auto V = [&](const Tensor* t, const char* what) { const float* p = q4f(need(t, what)); if (why.empty() && !p) why = std::string(what) + " isn't 32-bit"; return p; };
            tlm::q4x::Layer& L = q4x_mtp.layer;
            tlm::q4x::NcLayer& N = L.nc;
            L.kind = tlm::q4x::ATTENTION; N.ffn = 'E';
            q4x_mtp.eh_proj = M(y->eh_proj, "eh_proj"); q4x_mtp.enorm = V(y->enorm, "a norm"); q4x_mtp.hnorm = V(y->hnorm, "a norm");
            q4x_mtp.head_norm = V(y->head_norm ? y->head_norm : out_norm_, "the last norm");
            if (y->head) q4x_mtp.own_head = M(y->head, "the head");
            N.attn_norm = V(y->attn_norm, "a norm"); N.ffn_norm = V(y->ffn_norm, "a norm");
            if (nc) { N.exp_norm = V(y->nc_short_norm, "the experts' norm"); N.routed_norm = V(y->routed_norm, "a norm"); }
            L.wq = M(y->wq, "q"); L.wk = M(y->wk, "k"); L.wv = M(y->wv, "v"); L.wo = M(y->wo, "attention");
            if (nc) {
                L.idx_q = M(y->nc_iq, "the indexer"); L.idx_k = M(y->nc_ik, "the indexer"); N.iw = M(y->nc_iw, "the indexer");
                N.iqn = V(y->nc_iqn, "the indexer"); N.iqn_b = V(y->nc_iqn_b, "the indexer"); N.ikn = V(y->nc_ikn, "the indexer"); N.ikn_b = V(y->nc_ikn_b, "the indexer");
            }
            L.router = M(y->router, "the router"); if (y->exp_probs_b) N.bias = V(y->exp_probs_b, "the router's bias");
            N.lat_down = M(y->lat_down, "the experts' way in"); N.lat_up = M(y->lat_up, "the experts' way out");
            L.up_s = M(y->up_s, "the shared expert"); L.down_s = M(y->down_s, "the shared expert");
            if (y->up_xh || y->down_xh) why = "its experts are split between VRAM and RAM";
            L.up = M(y->up_x, "the experts"); L.down = M(y->down_x, "the experts");
            if (y->x_scale_up) L.sc_up = V(y->x_scale_up, "the experts' scales");
            if (y->exp_scale) L.sc_down = V(y->exp_scale, "the experts' scales");
            need(y->k_cache, "the context memory"); need(y->v_cache, "the context memory");
            if (why.empty() && (y->mtp_embd || (int)y->k_cache->type != (int)kv_t_)) why = "an embedding or a context memory of its own kind";
            if (why.empty()) {
                L.k_cache = y->k_cache->data; L.v_cache = y->v_cache->data; L.k_row = y->k_cache->nb[2]; L.v_row = y->v_cache->nb[2];
                nc_model.n_ff_shexp = std::max(nc_model.n_ff_shexp, (int)L.up_s.ne1);
                N.ff = (int)y->down_x->ne[0]; N.ne = (int)y->down_x->ne[2];
                if (nm) nc_model.n_ff_exp = std::max(nc_model.n_ff_exp, N.ff);
                nc_model.ctx = ctx = std::min(ctx, (int)y->k_cache->ne[2]);
                const char* qc = std::getenv("TIERLM_Q4X_CHAIN");
                if (!(qc && qc[0] == '0') && mtp_words(tok_embd_, q4x_mtp.embd, emu)) { q4x_mtp.embd_scale = hp.embd_scale > 0 ? hp.embd_scale : 1.0f; }
                q4x_mtp.on = true;
            } else {
                q4x_mtp = tlm::q4x::MtpBlock{};
                std::fprintf(stderr, "engine: the MTP block can\'t run, so no guessing with it (%s)\n", why.c_str());
            }
        }
        if (!nc && !q35 && y && (!qm || qm[0] != '0') && y->k_cache && y->v_cache && (int)y->k_cache->type == (int)kv_t_ && !y->head && !y->head_norm &&
            !y->mtp_embd && y->hc_head_norm && y->eh_proj && !y->idx_q && y->router && y->down_x && y->down_s && !y->gate_xh && !y->up_xh &&
            !y->down_xh && !y->gate_up_xh && !y->router_b && !y->exp_probs_b) {
            tlm::q4x::Layer& L = q4x_mtp.layer;
            auto mx = [&](tlm::q4x::Mixer& x, Tensor* nrm, Tensor* di, Tensor* dn, Tensor* inj, Tensor* up) {
                x.norm = q4f(nrm); x.di = q4t(di); x.down = q4t(dn); x.inj = q4t(inj); x.up = q4t(up);
            };
            L.kind = tlm::q4x::ATTENTION;
            mx(L.mix_attn, y->hc_a_norm, y->hc_a_di, y->hc_a_down, y->hc_a_inj, y->hc_a_up);
            mx(L.mix_ffn, y->hc_f_norm, y->hc_f_di, y->hc_f_down, y->hc_f_inj, y->hc_f_up);
            L.wq = q4t(y->wq); L.wk = q4t(y->wk); L.wv = q4t(y->wv); L.wo = q4t(y->wo); L.q_norm = q4f(y->q_norm); L.k_norm = q4f(y->k_norm);
            L.k_cache = y->k_cache->data; L.v_cache = y->v_cache->data; L.k_row = y->k_cache->nb[2]; L.v_row = y->v_cache->nb[2];
            L.router = q4t(y->router); L.gate_up = q4t(y->gate_up_x); L.gate = q4t(y->gate_x); L.up = q4t(y->up_x); L.down = q4t(y->down_x);
            L.sc_gu = q4f(y->x_scale_gu); L.sc_gate = q4f(y->x_scale_gate); L.sc_up = q4f(y->x_scale_up); L.sc_down = q4f(y->exp_scale);
            L.gate_s = q4t(y->gate_s); L.up_s = q4t(y->up_s); L.down_s = q4t(y->down_s); L.gate_inp_s = q4t(y->gate_inp_s);
            q4x_mtp.eh_proj = q4t(y->eh_proj); q4x_mtp.enorm = q4f(y->enorm); q4x_mtp.hnorm = q4f(y->hnorm);
            mx(q4x_mtp.head, y->hc_head_norm, nullptr, y->hc_head_down, nullptr, y->hc_head_up);
            q4x_mtp.on = q4x_mtp.enorm && q4x_mtp.hnorm && L.q_norm && L.k_norm;
            // chained guesses read the embedding on the card (TIERLM_Q4X_CHAIN=0: a guess at a time)
            const char* qc = std::getenv("TIERLM_Q4X_CHAIN");
            if (!(qc && qc[0] == '0') && mtp_words(tok_embd_, q4x_mtp.embd, emu)) { q4x_mtp.embd_scale = hp.embd_scale > 0 ? hp.embd_scale : 1.0f; }
            // the draft vocabulary (TIERLM_Q4X_DRAFT_VOCAB=rows, off by default): the chained guesses read these head rows only
            if (const char* dv = std::getenv("TIERLM_Q4X_DRAFT_VOCAB"); dv && std::atoi(dv) > 0 && q4x_mtp.embd.data)
                q4x_mtp.draft_vocab = std::min(std::atoi(dv), hp.n_vocab);
            q4x_mtp.draft_vocab_check = std::getenv("TIERLM_Q4X_DRAFT_VOCAB_CHECK") != nullptr;
            if (q4x_mtp.on && !emu)
                for (const Tensor* t : {y->eh_proj, y->wq, y->wo, y->down_x, y->k_cache, y->hc_head_up})
                    if (!on_card(t)) q4x_mtp.on = false;
            // (block types where the step needs them; otherwise there is no guessing with the block and the engine still runs
            // the model: NVIDIA's NVFP4 file keeps nextn.* in BF16 unless bf16_q8 turns them into Q8_0)
            auto blk_t = [](const Tensor* t) {
                if (!t) return true;
                for (int k : {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 23, 39, 40}) if ((int)t->type == k) return true;
                return false;
            };
            for (const Tensor* t : {y->eh_proj, y->hc_a_up, y->hc_f_up, y->hc_head_up, y->wo, y->down_s, y->down_x, y->gate_x, y->up_x,
                                         y->gate_up_x})
                if (q4x_mtp.on && !blk_t(t)) {
                    std::fprintf(stderr, "engine: the MTP block can\'t run, so no guessing with it (%s is %s)\n", tmem::name(t), tmem::type_name(t->type));
                    q4x_mtp.on = false;
                }
            ctx = std::min(ctx, (int)y->k_cache->ne[2]);
        }
        if (q35 && y && (!qm || qm[0] != '0')) {   // Qwen3.5's block: the model's kind of layer, then its own norm
            std::string why;
            auto need1 = [&](const Tensor* t, const char* what) { if (why.empty() && (!t || (!emu && !on_card(t)))) why = std::string(what) + (t ? " isn't on the card" : " is missing"); return t; };
            auto M = [&](const Tensor* t, const char* what) { return q4t(need1(t, what)); };
            auto V = [&](const Tensor* t, const char* what) { const float* p = q4f(need1(t, what)); if (why.empty() && !p) why = std::string(what) + " isn't 32-bit"; return p; };
            tlm::q4x::Layer& L = q4x_mtp.layer;
            L.kind = tlm::q4x::ATTENTION;
            L.mix_attn.norm = V(y->attn_norm, "a norm"); L.mix_ffn.norm = V(y->ffn_norm, "a norm");
            q4x_mtp.head.norm = V(y->head_norm ? y->head_norm : out_norm_, "the last norm");
            q4x_mtp.eh_proj = M(y->eh_proj, "eh_proj"); q4x_mtp.enorm = V(y->enorm, "a norm"); q4x_mtp.hnorm = V(y->hnorm, "a norm");
            L.wq = M(y->wq, "q"); L.wk = M(y->wk, "k"); L.wv = M(y->wv, "v"); L.wo = M(y->wo, "attention");
            L.q_norm = V(y->q_norm, "a norm"); L.k_norm = V(y->k_norm, "a norm");
            if (hp.n_expert == 0) { L.gate_s = M(y->gate, "the feed-forward part"); L.up_s = M(y->up, "the feed-forward part"); L.down_s = M(y->down, "the feed-forward part"); }
            else if (y->gate_xh || y->gate_up_xh || y->up_xh || y->down_xh || y->router_b || y->exp_probs_b) why = "its experts are split between VRAM and RAM";
            else {
                L.router = M(y->router, "the router"); L.down = M(y->down_x, "the experts");
                if (y->gate_up_x) L.gate_up = M(y->gate_up_x, "the experts"); else { L.gate = M(y->gate_x, "the experts"); L.up = M(y->up_x, "the experts"); }
                L.sc_gu = q4f(y->x_scale_gu); L.sc_gate = q4f(y->x_scale_gate); L.sc_up = q4f(y->x_scale_up); L.sc_down = q4f(y->exp_scale);
                L.gate_s = M(y->gate_s, "the shared expert"); L.up_s = M(y->up_s, "the shared expert"); L.down_s = M(y->down_s, "the shared expert");
                if (y->gate_inp_s) L.gate_inp_s = M(y->gate_inp_s, "the shared expert");
            }
            need1(y->k_cache, "the context memory"); need1(y->v_cache, "the context memory");
            if (why.empty() && (y->mtp_embd || y->head || (int)y->k_cache->type != (int)kv_t_)) why = "an embedding, a head or a context memory of its own kind";
            if (why.empty()) {
                L.k_cache = y->k_cache->data; L.v_cache = y->v_cache->data; L.k_row = y->k_cache->nb[2]; L.v_row = y->v_cache->nb[2];
                m.ctx = ctx = std::min(ctx, (int)y->k_cache->ne[2]);
                const char* qc = std::getenv("TIERLM_Q4X_CHAIN");
                if (!(qc && qc[0] == '0') && mtp_words(tok_embd_, q4x_mtp.embd, emu)) { q4x_mtp.embd_scale = hp.embd_scale > 0 ? hp.embd_scale : 1.0f; }
                q4x_mtp.on = true;
            } else {
                q4x_mtp = tlm::q4x::MtpBlock{};
                std::fprintf(stderr, "engine: the MTP block can\'t run, so no guessing with it (%s)\n", why.c_str());
            }
        }
        // the DFlash drafter (TIERLM_Q4X_DFLASH=0: off): its weights as the loader left
        // them, the selector's codebooks copied to the card
        // the token embedding on the card: the step reads its rows from the token ids (no host fetch and conversion a
        // token, no row copied in); prompts read at once still take host rows
        q4x_tok = tlm::q4x::Mat{};
        q4x_tok_scale = hp.embd_scale > 0 ? hp.embd_scale : 1.0f;
        auto embd_type_ok = [](int t) {                // (the types the step's k_embed reads, q4x_engine.cu Q4_TYPES + floats)
            for (int k : {0, 1, 30, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 23, 39, 40}) if (t == k) return true;
            return false;
        };
        if (!env_off("TIERLM_Q4X_EMBD_CARD") && tok_embd_ && (emu || on_card(tok_embd_)) && tok_embd_->ne[0] == hp.n_embd &&
            embd_type_ok((int)tok_embd_->type))
            q4x_tok = q4t(tok_embd_);
        q4x_dfl = tlm::q4x::Drafter{};
        const char* qd = std::getenv("TIERLM_Q4X_DFLASH");
        if (dfl_ && (!qd || qd[0] != '0')) {
            const Dflash& D = *dfl_;
            const DflashConfig& cf = D.cf;
            tlm::q4x::Drafter& d = q4x_dfl;
            auto vec = [](const Tensor* t) { tlm::q4x::DflVec v; if (t) { v.data = t->data; v.type = (int)t->type; v.n = tmem::count(t); } return v; };
            d.n_taps = (int)cf.taps.size(); d.n_head = cf.n_head; d.n_kv = cf.n_kv; d.head_dim = cf.head_dim; d.ffn = cf.ffn; d.block = cf.block;
            d.window = cf.window; d.conv_taps = cf.conv_taps; d.conv_group = cf.conv_group; d.sel_rank = cf.sel_rank; d.sel_k = cf.sel_k;
            d.mask_id = cf.mask_id; d.eps = cf.eps; d.rope_theta = cf.rope_theta;
            d.fc = q4t(D.w.fc); d.sel_proj = q4t(D.w.sel_proj); d.hidden_norm = vec(D.w.hidden_norm); d.norm = vec(D.w.norm);
            std::vector<const Tensor*> card = {D.w.fc, D.w.sel_proj, D.w.hidden_norm, D.w.norm};
            for (const DflashLayer& y : D.w.layers) {
                tlm::q4x::DflLayer l;
                l.in_norm = vec(y.in_norm); l.post_norm = vec(y.post_norm); l.q_norm = vec(y.q_norm); l.k_norm = vec(y.k_norm);
                l.aconv_base = vec(y.aconv_base); l.mconv_base = vec(y.mconv_base);
                l.wq = q4t(y.wq); l.wk = q4t(y.wk); l.wv = q4t(y.wv); l.wo = q4t(y.wo); l.gate = q4t(y.gate); l.up = q4t(y.up); l.down = q4t(y.down);
                l.aconv_proj = q4t(y.aconv_proj); l.mconv_proj = q4t(y.mconv_proj);
                d.layers.push_back(l);
                for (const Tensor* t : {y.wq, y.wk, y.wv, y.wo, y.gate, y.up, y.down, y.aconv_proj, y.mconv_proj, y.in_norm, y.aconv_base}) card.push_back(t);
            }
            d.pred = D.sel.pred; d.succ = D.sel.succ;
            if (tok_embd_ && (emu || on_card(tok_embd_))) d.embd = q4t(tok_embd_);   // (else the guess's two rows from the host)
            else if (const char* b = std::getenv("TIERLM_Q4X_DFL_BESIDE"); b && b[0] == '1') (void)mtp_words(tok_embd_, d.embd_ram, false, false);
            d.on = true;
            for (const Tensor* t : card) if (!t || (!emu && !on_card(t))) d.on = false;
            // the drafter's head over a draft vocabulary of 32K rows by default (the lowest ids, then the conversation's
            // tokens): RTX 5090, Qwen4 NVFP4 (Dec 21): 1.23 ms a guess against 1.42 with the whole 248K head, 398/812
            // guesses kept against 396/826. TIERLM_Q4X_DRAFT_VOCAB=N: N rows; 0: the whole vocabulary.
            if (const char* dv = std::getenv("TIERLM_Q4X_DRAFT_VOCAB"); d.on && (dv ? std::atoi(dv) : 32768) > 0)
                d.draft_vocab = (dv ? std::atoi(dv) : 32768) < hp.n_vocab ? (dv ? std::atoi(dv) : 32768) : 0;   // (not smaller: the whole head)
            if (!d.on) std::fprintf(stderr, "engine: the DFlash drafter can\'t run, so no guessing with it (its weights aren't all on the card)\n");
        }
    }
#endif
#if defined(TIERLM_Q4X_ENGINE)
    q4x_own_prompts = v2 && ((hp.nemochonk && !pool_blocks_reader() && (pool_ || place_.ssd_layers == 0)) || prompt_room_mb_ > 0);
    q4x_prefill_most = dense_in_ram() ? dense_piece() : prompt_piece_ > 2048 && prompt_room_mb_ > 0 ? prompt_piece_ : prompt_most_;
    q4x_prompt_range = prompt_lend_ && lend_buf_ ? +[](void* u, size_t n) { return ((Model*)u)->prompt_range(n); } : nullptr;
    q4x_prompt_range_user = this;
    // (with every expert in VRAM too, for the page's expert map and the learned use: Qwen4 on an RTX 50; TIERLM_Q4X_PICKS=1: any; =0: never)
    const char* const pk = std::getenv("TIERLM_Q4X_PICKS");
    q4x_picks_rtx50 = q4x_ramx.empty() && !(pk && pk[0] == '1');
    q4x_want_picks = v2 && hp.n_expert > 0 && !env_off("TIERLM_Q4X_PICKS");
#endif
    tlm_ = tlm_create_(dev, &m, err, sizeof err);
#if defined(TIERLM_Q4X_ENGINE)
    place_.ffn_lent = v2 && tlm_ && dense_in_ram() ? ((Q4xBox*)tlm_)->e->ram_lent() : 0;
    if (v2 && !q4x_mtp.on) { tlm_mtp_ = nullptr; tlm_mtpd_ = nullptr; }   // (no MTP block)
    mtp_off_ = mtp_ && !q4x_mtp.on;
    if (v2 && (!q4x_mtp.on || !q4x_mtp.embd.data)) tlm_mtpk_ = nullptr;
    if (v2 && tlm_ && q4x_dfl.on && tlm_dfl_forget_(tlm_, 0) != 0) {    // (the engine refused the drafter)
        std::fprintf(stderr, "engine: the DFlash drafter can\'t run, so no guessing with it (%s)\n", tlm_err_(tlm_));
        q4x_dfl.on = false;
    }
    if (v2 && !q4x_dfl.on) { tlm_dfl_ctx_ = nullptr; tlm_dfl_forget_ = nullptr; tlm_dfl_guess_ = nullptr; tlm_dfl_ahead_ = nullptr; dfl_ah_.on = false; tlm_dfl_last_ = nullptr; tlm_dfl_take_ = nullptr; }
    dfl_off_ = dfl_ && !q4x_dfl.on;
    const int dv_cap = std::max(q4x_mtp.on ? q4x_mtp.draft_vocab : 0, q4x_dfl.on ? q4x_dfl.draft_vocab : 0);
    if (v2 && tlm_ && dv_cap > 0) {                               // the shortlist's start: the lowest ids (in byte-level BPE
        std::vector<int32_t> first((size_t)(dv_cap * 3 / 4));     //  vocabularies, the earliest merges: the most common)
        for (size_t i = 0; i < first.size(); ++i) first[i] = (int32_t)i;
        if (tlm_short_add_(tlm_, first.data(), (int)first.size()) != 0) return no(tlm_err_(tlm_));
        tlm_short_seen_ = 0;
    }
#endif
    if (!tlm_) return no(err);
    if (n_seq > 1) { seq_region_ = region; std::fprintf(stderr, "engine: %d conversations at once, %d tokens each\n", n_seq, region); }
    tlm_idx_.assign((size_t)std::max(1, m.n_qsa * m.qsa_dim), 0.0f);
    tlm_embd_.assign((size_t)hp.n_embd, 0.0f);
    tlm_ple_.assign((size_t)std::max(1, m.ple_heads * m.ple_dim), 0.0f);
#if defined(TIERLM_Q4X_ENGINE)
    if (v2) std::fprintf(stderr, "engine: replies run the %s step (%d layers on %s%s)\n", nc ? "nemochonk" : q35 || gpo || g4 || d4 || nm || ink ? hp.arch.c_str() : "qwen4exp", hp.n_layer, dn,
                         (nc || q35 || nm) && q4x_mtp.on ? "; its MTP block too" : q4x_dfl.on ? "; the DFlash drafter too" : dfl_ ? "; without its DFlash drafter" : "");
#endif
    return true;
}

// TIERLM_ENGINE=2 builds: windows and hidden-state steps go to the engine too (it is made by the first of them if no
// plain step came first). Elsewhere only one-token steps, as before.
bool Model::engine_takes_windows() {
#if defined(TIERLM_Q4X_ENGINE)
    return tlm_window_ || (tlm_v2_ && !tlm_tried_);
#else
    return false;
#endif
}

bool Model::engine_takes_prompts() {
#if defined(TIERLM_Q4X_ENGINE)
    return tlm_v2_ && tlm_on_;                   // (whole, or in windows of 16: see engine_step)
#else
    return false;
#endif
}

// The piece sizes the prompt reader's lent memory can be used for (Engine::prefill_steps), and the one to use from now on
int Model::engine_steps(int* n, size_t* bytes, int most) const {
#if defined(TIERLM_Q4X_ENGINE)
    if (tlm_ && q4x_box && q4x_box == tlm_ && q4x_box->e) return q4x_box->e->prefill_steps(n, bytes, most);
#endif
    (void)n; (void)bytes; (void)most;
    return 0;
}
bool Model::engine_use_piece(int n) {
#if defined(TIERLM_Q4X_ENGINE)
    if (tlm_ && q4x_box && q4x_box == tlm_ && q4x_box->e) return q4x_box->e->prefill_use(n);
#endif
    (void)n;
    return false;
}

// Will the engine read this prompt at once? (Qwen4 with experts in RAM: the lent VRAM experts then stay where they are. False
// before the engine is made: nothing is lent yet.)
bool Model::engine_reads_prompt(int n, int pos, int n_logits) const {
#if defined(TIERLM_Q4X_ENGINE)
    return prompt_room_mb_ > 0 && tlm_on_ && tlm_ && tlm_prefill_ && n > (prompt_mem_ && !prompt_mapped_ ? prompt_lend_min_ : 16) && tlm_prefill_ok_(tlm_, n, pos, std::max(1, n_logits));
#else
    (void)n; (void)pos; (void)n_logits;
    return false;
#endif
}

// The rotary positions of the next engine call's n tokens, from cell pos on (step.cpp: a picture's word has its start, row and
// column, and the text after it goes on at start + max(rows, columns), not at its cell). TIERLM_Q4X_ROPE_TEST=n (tests): n more each.
void Model::engine_rope_at(int pos, int n) {
#if defined(TIERLM_Q4X_ENGINE)
    if (!tlm_ || !tlm_v2_) return;
    static const int test = std::getenv("TIERLM_Q4X_ROPE_TEST") ? std::atoi(std::getenv("TIERLM_Q4X_ROPE_TEST")) : 0;
    static const std::vector<std::array<int, 3>> none;
    const auto& r = seq_rope_.empty() ? none : seq_rope_[0];
    const int have = (int)r.size(), next = seq_next_.empty() ? have : seq_next_[0];
    auto at = [&](int q) -> std::array<int, 3> {
        if (step_rope_ && q >= step_rope_pos_ && q - step_rope_pos_ < (int)step_rope_->size()) return (*step_rope_)[(size_t)(q - step_rope_pos_)];
        if (q >= 0 && q < have) return r[(size_t)q];
        const int v = next + (q - have);
        return {v, v, v};
    };
    const int R = qsa_.empty() ? 4 : std::max(1, qsa_[0].ratio);
    int a[16][3], b[16][3];
    bool plain = test == 0;
    n = std::max(1, std::min(n, 16));
    for (int c = 0; c < n; ++c) {
        const auto x = at(pos + c), y = at(std::max(0, pos + c - R + 1));
        for (int j = 0; j < 3; ++j) { a[c][j] = x[j] + test; b[c][j] = y[j] + test; plain = plain && x[j] == pos + c && (pos + c - R + 1 < 0 || y[j] == pos + c - R + 1); }
    }
    q4x_rope(tlm_, plain ? nullptr : &a[0][0], plain ? nullptr : &b[0][0], n);
#else
    (void)pos; (void)n;
#endif
}

// The engine reads every prompt: at once where its reader takes it, else in windows of 16 tokens. A picture's words need a model with
// 3-part positions.
bool Model::engine_reads_short(int n, bool image) const {
#if defined(TIERLM_Q4X_ENGINE)
    static const bool pics = !env_off("TIERLM_Q4X_PICS");
    return tlm_v2_ && tlm_on_ && (tlm_ || !tlm_tried_) && (!image || (pics && hp_.mrope));

#else
    (void)n; (void)image;
    return false;
#endif
}

// The n-gram table on the drive: every row this step reads asked for together, not one page fault after another
// n rows of the n-gram table as floats
void Model::engine_ngram_read(const int32_t* ids, int n, float* out) const {
    const size_t pb = ple_embd_->nb[1];
    const int D = hp_.ple_dim;
    const char* host = ple_embd_->buffer && tmem::place_is_host(ple_embd_->buffer) ? (const char*)ple_embd_->data : nullptr;
    std::vector<uint8_t> raw(host ? 0 : pb);
    for (int k = 0; k < n; ++k, out += D) {
        const void* row = host ? (const void*)(host + (size_t)ids[k] * pb) : raw.data();
        if (!host) tmem::read(ple_embd_, raw.data(), (size_t)ids[k] * pb, pb);
        if (!tmem::unpack(ple_embd_->type, row, out, D)) throw std::runtime_error("the n-gram table's type can't be read");
        if (ple_embd_scale_ != 1.0f) for (int j = 0; j < D; ++j) out[j] *= ple_embd_scale_;
    }
}
// The rows of the word a guess starts from, which the next check needs whatever is guessed: read while the card guesses
void Model::engine_ngram_first(int32_t anchor, int pos) {
    if (!hp_.any_ple() || seq_tok_.empty() || (int)seq_tok_[0].size() < pos) return;
    const int NH = hp_.ngram.heads(), lo = std::max(0, pos - std::max(64, hp_.ngram.ngram));
    std::vector<int32_t> h(seq_tok_[0].begin() + lo, seq_tok_[0].begin() + pos);
    h.push_back(anchor);
    for (int32_t& v : h) if (is_image_id(v)) v = hp_.ple_image_tok >= 0 ? hp_.ple_image_tok : hp_.ngram.eos;
    std::vector<int32_t> ids((size_t)NH);
    hp_.ngram.rows(h.data(), (int64_t)(pos - lo), ids.data());
    ngram_first_ids_.clear();
    ngram_first_.resize((size_t)NH * hp_.ple_dim);
    engine_ngram_ahead(ids);
    engine_ngram_read(ids.data(), NH, ngram_first_.data());
    ngram_first_ids_ = std::move(ids);
}
void Model::engine_ngram_ahead(const std::vector<int32_t>& rows) {
    static const bool off = std::getenv("TIERLM_NO_NGRAM_PREFETCH") != nullptr;
    if (off || !place_.ssd_ngram || !ple_embd_->buffer || !tmem::place_is_host(ple_embd_->buffer)) return;
    std::vector<std::pair<const void*, size_t>> r;
    r.reserve(rows.size());
    for (int32_t id : rows) r.push_back({(const char*)ple_embd_->data + (size_t)id * ple_embd_->nb[1], ple_embd_->nb[1]});
    MappedFile::prefetch_many(r);
}

// One reply word by the engine. False: not taken, nothing changed; tlm_why_ says why.
void Model::engine_threads(int n) {
#if defined(TIERLM_Q4X_ENGINE)
    if (n <= 0 || !tlm_) return;
    Q4xBox* b = (Q4xBox*)tlm_;
    if (b->wk && ram_threads(n) != b->wk->threads()) { b->wk_threads = ram_threads(n); b->wk->set_threads(b->wk_threads); }
#else
    (void)n;
#endif
}

bool Model::engine_step(const int32_t* ids, int n_tok, int pos, int cell, int seq, bool image, int snapshots, bool want_hidden,
                        int n_logits, const void* groups, EvalOut& res) {
#if defined(TIERLM_Q4X_ENGINE)
    if (tlm_v2_ && !tlm_tried_ && !engine_make()) { tlm_on_ = false; return false; }
#endif
    if (groups && seq_region_ && engine_make()) return engine_shared(ids, n_tok, *(const std::vector<SeqGroup>*)groups, res);
    // (a one-token step whose pick the caller armed for the card: a 1-wide check, only the token comes back)
    const bool pick_on_card = n_tok == 1 && tlm_chk_armed_ && tlm_check_;
    prompt_picks_.clear(); prompt_extra_.clear();
    prompt_whole_ = false;
    const bool brief = (!pool_ || image) && !groups && engine_reads_short(n_tok, image);
    if (brief && !tlm_window_) engine_make();
    // (past the short ones, a prompt the reader takes at once isn't read in windows)
    static const int short_most = std::getenv("TIERLM_Q4X_SHORT") ? std::atoi(std::getenv("TIERLM_Q4X_SHORT")) : 32;
    const bool whole = !pool_blocks_reader() && !image && !groups && n_tok > std::max(16, short_most) && snapshots <= 1 && seq == 0 && cell == pos &&
                       tlm_prefill_ && tlm_ && prompt_mem_ready() && tlm_prefill_ok_(tlm_, n_tok, pos, std::max(1, n_logits));
    if (!whole && (image ? brief : pool_ || brief) && tlm_window_ && n_tok > 16 && snapshots <= 1 && seq == 0 && cell == pos && !groups) {
        // A prompt of a model with a RAM pool: windows of 16 tokens, each reading only the experts its tokens pick. The VRAM experts follow window by window.
        std::vector<int32_t> seen, later;                         // (kept apart until the end: engine_picks gives a whole prompt's back when prompt_picks_ has the step's length)
        std::vector<float> hid, taps;                             // (a drafter's inputs: MTP's hidden states, DFlash's taps)
        const size_t hw = want_hidden && !dfl_ ? (size_t)hp_.hidden_width() : 0;
        for (int off = 0; off < n_tok; off += 16) {
            const int k = std::min(16, n_tok - off);
            const bool last = off + k == n_tok;
            EvalOut r;
            if (!engine_window(ids + off, k, pos + off, 1, last ? std::min(k, std::max(1, n_logits)) : 0, want_hidden, r, off)) return false;
            if (hw) hid.insert(hid.end(), r.hidden.begin(), r.hidden.end());
            taps.insert(taps.end(), r.taps.begin(), r.taps.end());
            std::vector<int32_t> part;
            if (engine_picks(k, part)) {
                if (!last && !live_.empty() && !live_frozen_) adapt_hot(part, k);
                seen.insert(seen.end(), part.begin(), part.end());
                later.insert(later.end(), extra_picks_.begin(), extra_picks_.end());
            }
            if (last) res.logits = std::move(r.logits);
        }
        prompt_picks_ = std::move(seen); prompt_extra_ = std::move(later);
        if (hw) res.hidden = std::move(hid);
        res.taps = std::move(taps);
        return true;
    }
    if (tlm_window_ && (n_tok >= 2 || snapshots > 1 || want_hidden || pick_on_card || (image && brief)) && n_tok <= 16 && seq == 0 && cell == pos && (!image || brief) && !groups && n_logits <= n_tok)
        return engine_window(ids, n_tok, pos, snapshots, n_logits, want_hidden, res);
#if defined(TIERLM_Q4X_ENGINE)
    if (n_tok > 16 && !tlm_ && !tlm_tried_ && tlm_v2_ && prompt_switch(hp_.nemochonk)) engine_make();
#endif
    if (tlm_prefill_ && n_tok > 16 && snapshots <= 1 && seq == 0 && cell == pos && !image && !groups && prompt_mem_ready() && tlm_prefill_ok_(tlm_, n_tok, pos, std::max(1, n_logits))) {   // (TIERLM_Q4X_PREFILL=1: the prompt at once)
        prompt_whole_ = engine_window(ids, n_tok, pos, 1, n_logits, want_hidden, res);
        return prompt_whole_;
    }
    if (n_tok != 1 || seq != 0 || cell != pos || image || snapshots > 1 || want_hidden || n_logits > 1 || groups) {
        tlm_why_ = n_tok != 1 ? "several tokens at once" : seq != 0 ? "a second conversation" : cell != pos ? "a cache cell apart from its position"
                        : image ? "an image" : snapshots > 1 ? "an undoable check of guesses" : want_hidden ? "the hidden state wanted"
                        : n_logits > 1 ? "several tokens' logits wanted" : "several conversations at once";
        return false;
    }
    if (!engine_make()) { tlm_on_ = false; return false; }
    const Hparams& hp = hp_;
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    // QSA: every whole block's key where the engine keeps them (see qsa_upload_blocks), once after the host's copy changed
    if (!qsa_.empty() && !tlm_bk_ok_) {
        if (!qsa_kc_ok_) qsa_upload();
        qsa_upload_blocks();
        tlm_bk_ok_ = true;
    }
    // the token's embedding row (and its n-gram rows), as floats; the engine reads the row on the card from the id
    const int32_t id = ids[0];
    if (id < 0 || id >= tok_embd_->ne[1]) throw std::runtime_error("token id out of range");
#if defined(TIERLM_Q4X_ENGINE)
    const bool embd_card = tlm_v2_ && q4x_tok_on_card;
    q4x_ids = ids;
#else
    const bool embd_card = false;
#endif
    if (!embd_card) {
        const size_t rb = tok_embd_->nb[1];
        std::vector<uint8_t> raw(rb);
        tmem::read(tok_embd_, raw.data(), (size_t)id * rb, rb);
        if (!tmem::unpack(tok_embd_->type, raw.data(), tlm_embd_.data(), hp.n_embd)) throw std::runtime_error("the embedding's type can't be read");
        if (hp.embd_scale > 0) for (float& v : tlm_embd_) v *= hp.embd_scale;
        if (hp.muse) muse_embd_norm(tlm_embd_.data(), hp.n_embd, hp.rms_eps);
    }
    if (hp.any_ple()) {
        const int NH = hp.ngram.heads(), back = std::max(1, hp.ngram.ngram) - 1, D = hp.ple_dim;
        const auto& all = seq_tok_[0];
        const int lo = std::max(0, pos - back);
        if ((int)all.size() < pos) throw std::runtime_error("the n-gram history is out of step with the conversation");
        std::vector<int32_t> h(all.begin() + lo, all.begin() + pos);
        h.push_back(id);
        std::vector<int32_t> rows((size_t)NH);
        hp.ngram.rows(h.data(), (int64_t)(pos - lo), rows.data());
        const size_t rb = ple_embd_->nb[1];
        engine_ngram_ahead(rows);
        std::vector<uint8_t> raw(rb);
        for (int k = 0; k < NH; ++k) {
            tmem::read(ple_embd_, raw.data(), (size_t)rows[(size_t)k] * rb, rb);
            float* out = tlm_ple_.data() + (size_t)k * D;
            if (!tmem::unpack(ple_embd_->type, raw.data(), out, D)) throw std::runtime_error("the n-gram table's type can't be read");
            if (ple_embd_scale_ != 1.0f) for (int j = 0; j < D; ++j) out[j] *= ple_embd_scale_;
        }
    }
    if (g4_ple_tok_) { tlm_ple_.resize((size_t)g4_ple_tok_->ne[0]); engine_g4_rows(ids, 1, tlm_ple_.data()); }
    res.logits.resize((size_t)hp.n_vocab);
    const auto t1 = clk::now();
    engine_ramx_sync();
    engine_rope_at(pos, 1);
    if (tlm_step_(tlm_, tlm_embd_.data(), hp.any_ple() || g4_ple_tok_ ? tlm_ple_.data() : nullptr, pos, res.logits.data(), tlm_idx_.data()) != 0) {
        const std::string why = tlm_err_(tlm_);
        engine_free();
        tlm_on_ = false;                                          // (its caches may be half written: the conversation can't go on)
        throw std::runtime_error("the engine failed (" + why + "); load the model again");
    }
    const auto t2 = clk::now();
    // QSA: this word's raw indexer keys, kept on the host (for saves and restores)
    for (size_t qi = 0; qi < qsa_.size(); ++qi) {
        const int D = hp.qsa_dim;
        auto& v = qsa_[qi].keys[0];
        v.resize((size_t)pos * D);
        auto& bl = qsa_[qi].blocks[0];
        if (bl.size() > (size_t)(pos / qsa_[qi].ratio) * D) bl.resize((size_t)(pos / qsa_[qi].ratio) * D);
        v.insert(v.end(), tlm_idx_.begin() + (size_t)qi * D, tlm_idx_.begin() + (size_t)(qi + 1) * D);
    }
    static const bool prof = std::getenv("TIERLM_PROFILE") != nullptr;
    if (prof) {
        static double acc = 0, a_in = 0, a_step = 0; static int n = 0;
        using ms = std::chrono::duration<double, std::milli>;
        const auto t3 = clk::now();
        acc += ms(t3 - t0).count(); a_in += ms(t1 - t0).count(); a_step += ms(t2 - t1).count();
        if (++n == 64) {
            std::fprintf(stderr, "profile: engine, 64 words: %.2f ms each (inputs %.3f, step %.3f, after %.3f)\n", acc / n, a_in / n, a_step / n,
                         (acc - a_in - a_step) / n);
            acc = a_in = a_step = 0; n = 0;
        }
    }
    return true;
}

// A window of n tokens by the engine: a check of guesses (snapshots > 1: undoable, Model::accept
// keeps the first n_keep) or a plain window. Cells must be the positions (one conversation; engine_step checked the first).
// before: ids[-before .. -1] are the step's earlier tokens (a prompt read window by window: not in seq_tok_ until it is done).
bool Model::engine_window(const int32_t* ids, int n, int pos, int snapshots, int n_logits, bool want_hidden, EvalOut& res, int before) {
    if (!engine_make() || !tlm_window_) return false;
    struct Count { int n; ~Count() { if (n > 1) g_tokens_read += n; } } count{n};
    const Hparams& hp = hp_;
    if (pos == 0) engine_settle();                                // (a queued commit lands before the states are zeroed)
    if (pos == 0)                                                 // a conversation's start: its running states from zero
        for (const Layer& y : layers_)                            // (the engine reads them)
            for (Tensor* t : {y.conv_states.empty() ? nullptr : y.conv_states[0], y.ssm_states.empty() ? nullptr : y.ssm_states[0],
                                   y.ple_states.empty() ? nullptr : y.ple_states[0]})
                if (t) tmem::fill(t, 0, 0, tmem::bytes(t));
    if (pos == 0 && hp.sensenova) for (Tensor* t : loop_states_of(0)) tmem::fill(t, 0, 0, tmem::bytes(t));   // (and the later passes' own)
    const int E = hp.n_embd;
    if (!qsa_.empty() && !tlm_bk_ok_) {
        if (!qsa_kc_ok_) qsa_upload();
        qsa_upload_blocks();
        tlm_bk_ok_ = true;
    }
    // embedding rows as floats on the host, unless the engine reads them on the card from the ids
#if defined(TIERLM_Q4X_ENGINE)
    bool embd_card = q4x_tok_on_card;
    if (n > 16) for (int c = 0; c < n; ++c) embd_card = embd_card && !is_image_id(ids[c]);   // (a prompt with a picture's words: host rows)
    q4x_ids = ids;
#else
    const bool embd_card = false;
#endif
    bool pic = false;                                             // a picture's words: their rows from the host, ids below 0
    for (int c = 0; c < n; ++c) pic = pic || is_image_id(ids[c]);
    std::vector<int32_t> pid;
    if (pic) { pid.assign(ids, ids + n); for (int32_t& v : pid) if (is_image_id(v)) v = -1; }
#if defined(TIERLM_Q4X_ENGINE)
    if (pic) q4x_ids = pid.data();
#endif
    // (the large buffers are kept between prompts: 26 MB of fresh pages a 2,000-token prompt cost milliseconds; one engine a process)
    static std::vector<int32_t> ngram_ids;
    bool late_rows = false;
    static std::vector<float> ple, idx;                           // (not thread_local: the n-gram rows are read by helper threads)
    ple.clear();
    std::vector<float> embd(embd_card && !pic ? 0 : (size_t)n * E);
    const size_t rb = tok_embd_->nb[1];
    std::vector<uint8_t> raw(rb);
    for (int c = 0; c < n; ++c) {
        if (is_image_id(ids[c])) {
            const ImageRec* im = image_of(ids[c]);
            if (!im) throw std::runtime_error("an image this conversation refers to is no longer known; send it again");
            std::copy_n(im->words.data() + (size_t)(ids[c] - im->first) * E, E, embd.data() + (size_t)c * E);
            continue;
        }
        if (ids[c] < 0 || ids[c] >= tok_embd_->ne[1]) throw std::runtime_error("token id out of range");
        if (embd_card) continue;
        tmem::read(tok_embd_, raw.data(), (size_t)ids[c] * rb, rb);
        float* o = embd.data() + (size_t)c * E;
        if (!tmem::unpack(tok_embd_->type, raw.data(), o, E)) throw std::runtime_error("the embedding's type can't be read");
        if (hp.embd_scale > 0) for (int j = 0; j < E; ++j) o[j] *= hp.embd_scale;
        if (hp.muse) muse_embd_norm(o, E, hp.rms_eps);
    }
    gap_tick("window: word rows");
    prompt_times::Scope pt_rows(prompt_times::NGRAM);
    if (hp.any_ple()) {
        const int NH = hp.ngram.heads(), D = hp.ple_dim;
        const auto& all = seq_tok_[0];
        if ((int)all.size() < pos - before) throw std::runtime_error("the n-gram history is out of step with the conversation");
        const int lo = std::max(0, pos - before - std::max(64, hp.ngram.ngram));   // (a row looks back over an n-gram, not the whole conversation)
        std::vector<int32_t> h(all.begin() + lo, all.begin() + (pos - before));
        h.insert(h.end(), ids - before, ids + n);
        for (int32_t& v : h) if (is_image_id(v)) v = hp.ple_image_tok >= 0 ? hp.ple_image_tok : hp.ngram.eos;   // (as step_done keeps them)
        ngram_ids.resize((size_t)n * NH);
        for (int c = 0; c < n; ++c) hp.ngram.rows(h.data(), (int64_t)(pos - lo + c), ngram_ids.data() + (size_t)c * NH);
#if defined(TIERLM_Q4X_ENGINE)
        // (a check picked on the card starts first; its rows are read while its first layers run: Engine::late_ple)
        late_rows = tlm_chk_armed_ && (snapshots > 1 || n == 1) && n <= 16 && tlm_check_ && q4x_box && q4x_box == tlm_ && q4x_box->e && q4x_box->e->takes_late_ple();
#endif
        if (!late_rows) {
            ple.resize((size_t)n * NH * D);
            engine_ngram_ahead(ngram_ids);
            // (a long prompt's rows by several threads: they are plain reads of host memory)
            const int nth = n >= 256 && ple_embd_->buffer && tmem::place_is_host(ple_embd_->buffer) ? std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 8) : 1;
            auto part = [&](int from, int to) { engine_ngram_read(ngram_ids.data() + (size_t)from * NH, (to - from) * NH, ple.data() + (size_t)from * NH * D); };
            std::vector<std::thread> more;
            for (int t = 1; t < nth; ++t) more.emplace_back(part, (int)((int64_t)n * t / nth), (int)((int64_t)n * (t + 1) / nth));
            part(0, (int)((int64_t)n / nth));
            for (auto& t : more) t.join();
        }
    }
    pt_rows.stop();
    gap_tick("window: n-gram rows");
    if (g4_ple_tok_) { ple.resize((size_t)n * (size_t)g4_ple_tok_->ne[0]); engine_g4_rows(ids, n, ple.data()); }
    const int nq = std::max(1, (int)qsa_.size() * hp.qsa_dim);
    idx.resize((size_t)n * nq);
    // the logits land where they're read: a window whose every row is wanted (a check) straight into res.logits; else a
    // buffer kept between windows and the wanted last rows copied (no fresh n x vocab buffer zeroed and copied twice)
    const int nl_w = std::max(1, n_logits);
    const bool dev_check = tlm_chk_armed_ && (snapshots > 1 || n == 1) && tlm_check_;   // (no logits come back)
    const bool silent = n_logits == 0 && n <= 16 && snapshots <= 1 && !dev_check;   // (a prompt's window but the last: no next words)
    const bool direct = n <= 16 && nl_w >= n && !dev_check;
    float* lg = nullptr;
    if (silent) {}
    else if (direct) { res.logits.resize((size_t)n * hp.n_vocab); lg = res.logits.data(); }
    else {                                                        // (one engine a process, as q4x_box: one buffer)
        static std::vector<float> keep;
        const size_t want = (size_t)std::min(n, 16) * hp.n_vocab;
        if (keep.size() < want) keep.resize(want);
        lg = keep.data();
    }
    const bool undo = snapshots > 1;
    // the drafters' inputs, as build() makes them: the hidden states for the MTP block (a DFlash drafter replaces it),
    // the taps for a DFlash drafter unless they stay on the card for it (engine_dflash_keep_taps, one step)
    const bool keep = tlm_taps_keep_ && n <= 16;
    tlm_taps_keep_ = false;
    tlm_taps_n_ = 0; tlm_taps_pos_ = -1;
    const bool want_taps = want_hidden && dflash_tap_width() > 0 && !keep;
    if (want_hidden && !dfl_) res.hidden.assign((size_t)n * hp.hidden_width(), 0.0f);
    if (want_taps) res.taps.assign((size_t)n * dflash_tap_width(), 0.0f);
#if defined(TIERLM_Q4X_ENGINE)
    q4x_hidden_out = want_hidden && !dfl_ ? res.hidden.data() : nullptr;
    q4x_taps_out = want_taps ? res.taps.data() : nullptr;
#endif
    gap_tick("window: buffers");
    engine_ramx_sync();
    gap_tick("window: moved experts");
    engine_rope_at(pos, n);
    prompt_times::Scope pt_read(n > 16 ? prompt_times::READER : prompt_times::SHORT_STEPS);
    if (n > 16) {                                                 // a prompt read at once, in pieces of prefill_max() tokens
        const int pm = tlm_prefill_max_(tlm_), nq_ = std::max(1, (int)qsa_.size() * hp.qsa_dim), nl = std::max(1, n_logits);
        const int hw = hp.hidden_width(), tw = dflash_tap_width();
        for (int c0 = 0, k = 0; c0 < n; c0 += k) {
            k = n - c0 <= pm ? n - c0 : n - c0 - pm <= 16 ? (n - c0) / 2 : pm;   // (q4x.h prefill_piece)
            const bool last = c0 + k == n;
            const size_t pw = hp.any_ple() ? ple.size() / (size_t)n : 0;
#if defined(TIERLM_Q4X_ENGINE)
            q4x_ids = ids + c0;
#endif
            const auto t_piece = std::chrono::steady_clock::now();
            if (tlm_prefill_(tlm_, k, pos + c0, embd.empty() ? nullptr : embd.data() + (size_t)c0 * E, hp.any_ple() ? ple.data() + (size_t)c0 * pw : nullptr, last ? nl : 1, lg,
                             idx.data() + (size_t)c0 * nq_, want_hidden && !dfl_ ? res.hidden.data() + (size_t)c0 * hw : nullptr,
                             want_hidden && tw > 0 ? res.taps.data() + (size_t)c0 * tw : nullptr) != 0) {
                const std::string why = tlm_err_(tlm_);
                engine_free();
                tlm_on_ = false;
                throw std::runtime_error("the engine's prompt read failed (" + why + "); load the model again");
            }
#if defined(TIERLM_Q4X_ENGINE)
            if (q4x_box && q4x_box == tlm_ && q4x_box->e)            // (Model info's "Long prompts")
                prompt_sent(q4x_box->e->prefill_sent(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_piece).count());
            if (const int32_t* p = q4x_box && q4x_box == tlm_ && q4x_box->e ? q4x_box->e->prefill_picks() : nullptr) {   // [layer][token][pick] -> [token][layer][pick]
                const int L = hp.n_layer, K = hp.n_expert_used;
                const size_t at = prompt_picks_.size();
                prompt_picks_.resize(at + (size_t)k * L * K);
                if (host_fast()) par_for((k + 255) / 256, [&](int b) {      // (256 tokens at a time)
                    for (int t = b * 256; t < std::min(k, (b + 1) * 256); ++t)
                        for (int l = 0; l < L; ++l) std::memcpy(&prompt_picks_[at + ((size_t)t * L + l) * K], p + ((size_t)l * k + t) * K, sizeof(int32_t) * K);
                });
                else for (int l = 0; l < L; ++l)
                    for (int t = 0; t < k; ++t) std::memcpy(&prompt_picks_[at + ((size_t)t * L + l) * K], p + ((size_t)l * k + t) * K, sizeof(int32_t) * K);
                if (const int32_t* q = q4x_box->e->prefill_later_picks()) {   // a loop's later passes
                    const int NL = hp.loop_n();
                    std::lock_guard<std::mutex> lk(extra_mu_);
                    extra_counts_.resize((size_t)L * hp.n_expert, 0.0f);
                    for (int r = 0; r < (hp.loop_passes - 1) * NL; ++r)
                        for (int i = 0; i < k * K; ++i, ++q)
                            if (*q >= 0 && *q < hp.n_expert) { prompt_extra_.push_back((hp.loop_lo + r % NL) * hp.n_expert + *q); extra_counts_[(size_t)prompt_extra_.back()] += 1.0f; }
                }
            }
#endif
        }
        tlm_pending_n_ = 0;
        res.logits.assign(lg, lg + (size_t)nl * hp.n_vocab);
    } else if (dev_check) {                                       // the check accepted on the card
        tlm_chk_armed_ = false;
        std::vector<int32_t> prod(16);
        int nk = 0, no_ = 0;
#if defined(TIERLM_Q4X_ENGINE)
        struct Late { ~Late() { if (q4x_box && q4x_box->e) q4x_box->e->late_ple = nullptr; } } late_guard;
        if (late_rows) q4x_box->e->late_ple = [&](float* out) {
            const int NH = hp.ngram.heads();
            const bool first = ngram_first_ids_.size() == (size_t)NH && std::equal(ngram_first_ids_.begin(), ngram_first_ids_.end(), ngram_ids.begin());   // (read while the card guessed)
            const int from = first ? NH : 0, left = n * NH - from;
            static const int stall = std::getenv("TIERLM_TEST_ROWS_STALL_MS") ? std::atoi(std::getenv("TIERLM_TEST_ROWS_STALL_MS")) : 0;   // (tests: a drive that doesn't answer, every 100th check)
            static int stalled = 0;
            if (stall > 0 && ++stalled % 100 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(stall));
            if (first) std::copy(ngram_first_.begin(), ngram_first_.end(), out);
            if (left > 0) { engine_ngram_ahead({ngram_ids.begin() + from, ngram_ids.end()}); engine_ngram_read(ngram_ids.data() + from, left, out + (size_t)from * hp.ple_dim); }
            return true;
        };
#endif
        gap_tick("window: the rest");
#if defined(TIERLM_Q4X_ENGINE)
        if (q4x_box && q4x_box == tlm_ && q4x_box->e) q4x_box->e->taps_stay = keep;
#endif
        if (tlm_check_(tlm_, n, pos, ids, embd.data(), !ple.empty() ? ple.data() : nullptr, &tlm_chk_,
                       prod.data(), &nk, &no_, idx.data(), want_hidden && !dfl_ ? res.hidden.data() : nullptr,
                       want_taps ? res.taps.data() : nullptr) != 0) {
            const std::string why = tlm_err_(tlm_);
            engine_free();
            tlm_on_ = false;
            throw std::runtime_error("the engine's check failed (" + why + "); load the model again");
        }
        gap_tick("CHECK");
        prod.resize((size_t)no_);
        tlm_chk_prod_ = prod; tlm_chk_keep_ = nk; tlm_chk_done_ = true;
        tlm_pending_n_ = n; tlm_pending_committed_ = true;
        res.logits.clear();
    } else if (tlm_window_(tlm_, n, embd.data(), !ple.empty() ? ple.data() : nullptr, pos, undo ? 1 : 0, lg, idx.data()) != 0) {
        const std::string why = tlm_err_(tlm_);
        engine_free();
        tlm_on_ = false;
        throw std::runtime_error("the engine failed (" + why + "); load the model again");
    }
    else {
        tlm_pending_n_ = undo ? n : 0;
        if (!direct && !silent) res.logits.assign(lg + (size_t)(n - nl_w) * hp.n_vocab, lg + (size_t)n * hp.n_vocab);
    }
    pt_read.stop();
    prompt_times::Scope pt_keys(prompt_times::KEYS);
    if (host_fast() && n > 16) {                                  // (a prompt's piece: the memory once for the whole prompt, a thread a layer; the same rows)
        const int D = hp.qsa_dim;
        const size_t need = (size_t)(pos + n) * D;
        for (QsaLayer& Q : qsa_) {
            auto& v = Q.keys[0];
            v.resize((size_t)pos * D);
            auto& bl = Q.blocks[0];
            if (bl.size() > (size_t)(pos / Q.ratio) * D) bl.resize((size_t)(pos / Q.ratio) * D);
            if (v.capacity() < need) v.reserve(std::max({need, (size_t)expect_tokens_ * D, std::min(v.capacity() + v.capacity() / 2, (size_t)max_ctx_ * D)}));
        }
        par_for((int)qsa_.size(), [&](int qi) {
            auto& v = qsa_[(size_t)qi].keys[0];
            for (int c = 0; c < n; ++c) { const float* r = idx.data() + (size_t)c * nq + (size_t)qi * D; v.insert(v.end(), r, r + D); }
        });
    } else
    for (size_t qi = 0; qi < qsa_.size(); ++qi) {                 // the window's raw indexer keys, as engine_step keeps them
        const int D = hp.qsa_dim;
        auto& v = qsa_[qi].keys[0];
        v.resize((size_t)pos * D);
        auto& bl = qsa_[qi].blocks[0];
        if (bl.size() > (size_t)(pos / qsa_[qi].ratio) * D) bl.resize((size_t)(pos / qsa_[qi].ratio) * D);
        for (int c = 0; c < n; ++c) v.insert(v.end(), idx.begin() + (size_t)c * nq + qi * D, idx.begin() + (size_t)c * nq + (qi + 1) * D);
    }
    pt_keys.stop();
    if (keep && want_hidden) { tlm_taps_n_ = n; tlm_taps_pos_ = pos; }   // (the taps on the card, for engine_dflash_take)
    return true;
}

// A step of several conversations (Connections above 1): each group's tokens go on from its conversation's end. A long piece is read at
// once, by that conversation alone; the rest share windows of up to 16 tokens, so the weights are read once for all of them.
// res.logits: each group's last token's, in order.
bool Model::engine_shared(const int32_t* ids, int n_tok, const std::vector<SeqGroup>& groups, EvalOut& res) {
#if defined(TIERLM_Q4X_ENGINE)
    if (!tlm_ || !q4x_box || q4x_box != tlm_ || !q4x_box->e || !step_rope_ || (int)step_rope_->size() != n_tok) return false;
    const Hparams& hp = hp_;
    tlm::q4x::Engine* const e = q4x_box->e.get();
    const int E = hp.n_embd, V = hp.n_vocab, D = hp.qsa_dim, nq = std::max(1, (int)qsa_.size() * D);
    const int NH = hp.any_ple() ? hp.ngram.heads() : 0, W = NH * hp.ple_dim, R = qsa_.empty() ? 1 : std::max(1, qsa_[0].ratio);
    const int L = hp.n_layer, K = hp.n_expert_used;
    tlm_taps_keep_ = false; tlm_taps_n_ = 0; tlm_taps_pos_ = -1; tlm_pending_n_ = 0;
    prompt_picks_.clear(); prompt_extra_.clear(); prompt_whole_ = false;
    auto check = [&](int rc) {
        if (!rc) return;
        const std::string why = e->error();
        engine_free();
        tlm_on_ = false;                                          // (its caches may be half written: the conversations can't go on)
        throw std::runtime_error("the engine failed (" + why + "); load the model again");
    };
    // each token's conversation, position and first token of its group
    std::vector<int> seq((size_t)n_tok), pos((size_t)n_tok), first((size_t)n_tok);
    int t = 0;
    for (const SeqGroup& g : groups) {
        const int p0 = seq_past(g.seq) - g.n;                     // (its cells are taken already)
        if (p0 == 0) {                                            // a conversation's start: its running memories from zero
            engine_settle();
            for (const Layer& y : layers_)
                for (const auto* v : {&y.conv_states, &y.ssm_states, &y.ple_states})
                    if (g.seq < (int)v->size() && (*v)[g.seq]) tmem::fill((*v)[g.seq], 0, 0, tmem::bytes((*v)[g.seq]));
            if (hp_.sensenova) for (Tensor* t : loop_states_of(g.seq)) tmem::fill(t, 0, 0, tmem::bytes(t));
        }
        for (int i = 0; i < g.n; ++i, ++t) { seq[t] = g.seq; pos[t] = p0 + i; first[t] = t - i; }
    }
    if (!qsa_.empty() && !tlm_bk_ok_) {
        if (!qsa_kc_ok_) qsa_upload();
        qsa_upload_blocks();
        tlm_bk_ok_ = true;
    }
    // the words: read on the card from their ids, or their rows from the host (a picture's always)
    const bool card = q4x_tok_on_card;
    std::vector<int32_t> id(ids, ids + n_tok);
    std::vector<float> embd;
    std::vector<char> pic((size_t)n_tok, 0);
    bool any_pic = false;
    for (int i = 0; i < n_tok; ++i) { pic[i] = is_image_id(ids[i]); any_pic = any_pic || pic[i]; if (!pic[i] && (id[i] < 0 || id[i] >= tok_embd_->ne[1])) throw std::runtime_error("token id out of range"); }
    if (!card || any_pic) {
        embd.assign((size_t)n_tok * E, 0.0f);
        for (int i = 0; i < n_tok; ++i) {
            float* o = embd.data() + (size_t)i * E;
            if (!pic[i]) { if (!card) engine_embd_rows(ids + i, 1, o); continue; }
            const ImageRec* im = image_of(ids[i]);
            if (!im) throw std::runtime_error("an image this conversation refers to is no longer known; send it again");
            std::copy_n(im->words.data() + (size_t)(ids[i] - im->first) * E, E, o);
            id[i] = -1;
        }
    }
    std::vector<float> ple;
    if (NH) {                                                     // the n-gram rows, each token's own conversation behind it
        std::vector<int32_t> rows((size_t)n_tok * NH);
        for (int a = 0; a < n_tok; ) {
            int b = a;
            while (b < n_tok && first[b] == a) ++b;
            const auto& all = seq_tok_[seq[a]];
            if ((int)all.size() < pos[a]) throw std::runtime_error("the n-gram history is out of step with the conversation");
            const int lo = std::max(0, pos[a] - std::max(64, hp.ngram.ngram));
            std::vector<int32_t> h(all.begin() + lo, all.begin() + pos[a]);
            h.insert(h.end(), ids + a, ids + b);
            for (int32_t& v : h) if (is_image_id(v)) v = hp.ple_image_tok >= 0 ? hp.ple_image_tok : hp.ngram.eos;
            for (int c = a; c < b; ++c) hp.ngram.rows(h.data(), (int64_t)(pos[c] - lo), rows.data() + (size_t)c * NH);
            a = b;
        }
        ple.resize((size_t)n_tok * W);
        engine_ngram_ahead(rows);
        engine_ngram_read(rows.data(), n_tok * NH, ple.data());
    }
    // the rotary positions, and those of the first token of the block each token ends (as engine_rope_at)
    const auto& rope = *step_rope_;
    auto back = [&](int i) -> std::array<int, 3> {
        const int q = std::max(0, pos[i] - R + 1), j = i - (pos[i] - q);
        return j >= first[i] ? rope[j] : seq_rope_[seq[i]][(size_t)q];
    };
    auto plain = [&](int i) {
        const auto b = back(i);
        for (int j = 0; j < 3; ++j) if (rope[i][j] != pos[i] || (pos[i] >= R - 1 && b[j] != pos[i] - R + 1)) return false;
        return true;
    };
    engine_ramx_sync();
    std::vector<float> idx((size_t)n_tok * nq);
    std::vector<float>& lg = seq_rows_;
    res.logits = std::move(seq_lg_);                              // (eval_seqs gives it back)
    res.logits.resize(groups.size() * (size_t)V);
    std::vector<int32_t> picks;
    bool have_picks = true;
    auto take_picks = [&](const int32_t* p, int stride, const int* col, int n) {   // [layer][stride][pick] -> [token][layer][pick]
        if (!p || !K) { have_picks = false; return; }
        if (picks.empty()) picks.assign((size_t)n_tok * L * K, -1);
        for (int l = 0; l < L; ++l) {
            if (!layers_[l].router) continue;
            for (int c = 0; c < n; ++c) std::memcpy(&picks[((size_t)col[c] * L + l) * K], p + ((size_t)l * stride + c) * K, sizeof(int32_t) * K);
        }
    };
    // a window of tokens `cols`, in conversation order
    std::vector<int> cols;
    std::vector<int> last_of((size_t)n_tok, -1);                  // the group whose last token this is
    { int at = 0; for (size_t g = 0; g < groups.size(); ++g) { at += groups[g].n; last_of[(size_t)at - 1] = (int)g; } }
    auto flush = [&] {
        if (cols.empty()) return;
        const int n = (int)cols.size();
        int sq[16], ps[16], r3[16][3], b3[16][3];
        int32_t tk[16];
        std::vector<float> em(embd.empty() ? 0 : (size_t)n * E), pl((size_t)n * W), ix((size_t)n * nq);
        bool want = false, flat = true;
        for (int c = 0; c < n; ++c) {
            const int i = cols[c];
            sq[c] = seq[i]; ps[c] = pos[i]; tk[c] = id[i];
            const auto b = back(i);
            for (int j = 0; j < 3; ++j) { r3[c][j] = rope[i][j]; b3[c][j] = b[j]; }
            flat = flat && plain(i);
            want = want || last_of[i] >= 0;
            if (!embd.empty()) std::copy_n(embd.data() + (size_t)i * E, E, em.data() + (size_t)c * E);
            if (W) std::copy_n(ple.data() + (size_t)i * W, W, pl.data() + (size_t)c * W);
        }
        // a word a conversation, the usual step: every column's scores are wanted, in the groups' order, so they go straight there
        bool direct = n == (int)groups.size();
        for (int c = 0; direct && c < n; ++c) direct = last_of[cols[c]] == c;
        if (want && !direct && lg.size() < (size_t)n * V) lg.resize((size_t)n * V);
        float* const to = !want ? nullptr : direct ? res.logits.data() : lg.data();
        e->set_rope(flat ? nullptr : &r3[0][0], flat ? nullptr : &b3[0][0], n);
        e->set_shared(sq, ps, n);
        check(e->step(n, 0, em.empty() ? nullptr : em.data(), card ? tk : nullptr, W ? pl.data() : nullptr, false, to, ix.data()));
        take_picks(e->last_picks(), 16, cols.data(), n);
        for (int c = 0; c < n; ++c) {
            std::copy_n(ix.data() + (size_t)c * nq, nq, idx.data() + (size_t)cols[c] * nq);
            if (const int g = last_of[cols[c]]; g >= 0 && !direct) std::copy_n(lg.data() + (size_t)c * V, V, res.logits.data() + (size_t)g * V);
        }
        cols.clear();
    };
    static const int short_most = std::getenv("TIERLM_Q4X_SHORT") ? std::atoi(std::getenv("TIERLM_Q4X_SHORT")) : 32;
    // All of it in one pass (TIERLM_Q4X_JOINT=0: each prompt alone or in windows): the experts are fetched once for every conversation's tokens.
    // TIERLM_Q4X_JOINT=n: from n tokens on (17 at least)
    static const int joint_min = std::getenv("TIERLM_Q4X_JOINT") ? std::atoi(std::getenv("TIERLM_Q4X_JOINT")) : 17;
    bool joint = joint_min > 0 && n_tok >= std::max(17, joint_min) && groups.size() > 1 && groups.size() <= 16 && tlm_prefill_ && !pool_blocks_reader();
    for (int i = 0; joint && i < n_tok; ++i) joint = !pic[i] && plain(i);
    if (joint) {
        std::vector<tlm::q4x::Engine::PrefillSeg> segs;
        int a = 0;
        for (const SeqGroup& g : groups) { segs.push_back({g.seq, g.n, pos[a]}); a += g.n; }
        e->set_rope(nullptr, nullptr, 0);
        joint = e->prefill_shared_refuse(segs.data(), (int)segs.size()).empty();
        if (joint) {
            e->prefill_ids = embd.empty() ? id.data() : nullptr;
            const auto t_piece = std::chrono::steady_clock::now();
            check(e->prefill_shared(segs.data(), (int)segs.size(), embd.empty() ? nullptr : embd.data(), W ? ple.data() : nullptr, res.logits.data(), idx.data()));
            prompt_sent(e->prefill_sent(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_piece).count());
            std::vector<int> col((size_t)n_tok);
            for (int i = 0; i < n_tok; ++i) col[i] = i;
            take_picks(e->prefill_picks(), n_tok, col.data(), n_tok);
            static bool told = false;
            if (!told) { told = true; std::fprintf(stderr, "engine: several conversations' prompts are read in one pass\n"); }
        }
    }
    t = 0;
    for (size_t g = 0; g < groups.size() && !joint; ++g) {
        const int n = groups[g].n, a = t;
        t += n;
        bool whole = tlm_prefill_ && !pool_blocks_reader() && n > std::max(16, short_most);
        for (int i = a; whole && i < a + n; ++i) whole = !pic[i] && plain(i);
        if (whole) { e->set_rope(nullptr, nullptr, 0); whole = tlm_prefill_ok_(tlm_, n, pos[a], 1); }
        if (!whole) {
            for (int i = a; i < a + n; ++i) { cols.push_back(i); if (cols.size() == 16) flush(); }
            continue;
        }
        const int pm = tlm_prefill_max_(tlm_);
        for (int c0 = 0, k = 0; c0 < n; c0 += k) {
            k = tlm::q4x::prefill_piece(n - c0, pm);
            e->set_prefill_seq(groups[g].seq);
            e->prefill_ids = embd.empty() ? id.data() + a + c0 : nullptr;
            const auto t_piece = std::chrono::steady_clock::now();
            check(e->prefill(k, pos[a] + c0, embd.empty() ? nullptr : embd.data() + (size_t)(a + c0) * E, W ? ple.data() + (size_t)(a + c0) * W : nullptr, 1,
                             res.logits.data() + g * (size_t)V, idx.data() + (size_t)(a + c0) * nq, nullptr, nullptr));
            prompt_sent(e->prefill_sent(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_piece).count());
            std::vector<int> col((size_t)k);
            for (int i = 0; i < k; ++i) col[i] = a + c0 + i;
            take_picks(e->prefill_picks(), k, col.data(), k);
        }
    }
    flush();
    if (have_picks && !picks.empty()) prompt_picks_ = std::move(picks);
    // QSA: the tokens' raw indexer keys, kept on the host as the other steps keep them
    for (size_t qi = 0; qi < qsa_.size(); ++qi)
        for (int i = 0; i < n_tok; ++i) {
            auto& v = qsa_[qi].keys[seq[i]];
            if (i == first[i]) {
                v.resize((size_t)pos[i] * D);
                auto& bl = qsa_[qi].blocks[seq[i]];
                if (bl.size() > (size_t)(pos[i] / qsa_[qi].ratio) * D) bl.resize((size_t)(pos[i] / qsa_[qi].ratio) * D);
            }
            v.insert(v.end(), idx.begin() + (size_t)i * nq + qi * D, idx.begin() + (size_t)i * nq + (qi + 1) * D);
        }
    return true;
#else
    (void)ids; (void)n_tok; (void)groups; (void)res;
    return false;
#endif
}

// The tokens' embedding rows as floats (host), as the engine's steps take them
void Model::engine_embd_rows(const int32_t* ids, int n, float* out) {
    const Hparams& hp = hp_;
    const int E = hp.n_embd;
    const size_t rb = tok_embd_->nb[1];
    std::vector<uint8_t> raw(rb);
    for (int c = 0; c < n; ++c) {
        float* o = out + (size_t)c * E;
        if (is_image_id(ids[c])) {                                // a picture's word
            const ImageRec* im = image_of(ids[c]);
            if (!im) throw std::runtime_error("an image this conversation refers to is no longer known; send it again");
            std::copy_n(im->words.data() + (size_t)(ids[c] - im->first) * E, E, o);
            continue;
        }
        if (ids[c] < 0 || ids[c] >= tok_embd_->ne[1]) throw std::runtime_error("token id out of range");
        tmem::read(tok_embd_, raw.data(), (size_t)ids[c] * rb, rb);
        if (!tmem::unpack(tok_embd_->type, raw.data(), o, E)) throw std::runtime_error("the embedding's type can't be read");
        if (hp.embd_scale > 0) for (int j = 0; j < E; ++j) o[j] *= hp.embd_scale;
        if (hp.muse) muse_embd_norm(o, E, hp.rms_eps);
    }
}

// The MTP block's step on the engine: n tokens (a guess, or catching up after a check), their stream
// copies h [n][HC E]; want: MtpOut (Logits: the last token's logits; Pick: its best token and probability; Nothing).
bool Model::engine_mtp(const int32_t* ids, const float* h, int n, int pos0, std::vector<float>* h_out, int want, void* pick,
                       std::vector<float>& logits) {
    // a prompt's rows too, 16 at a time (only the block's context memory is wanted), so nothing of it is left over
    if (tlm_on_ && !tlm_ && engine_takes_windows()) engine_make();
    if (tlm_on_ && tlm_ && tlm_mtp_ && n > 16 && want == (int)MtpOut::Nothing && !h_out) {
        const int hw = hp_.hidden_width();
        for (int off = 0; off < n; off += 16)
            if (!engine_mtp(ids + off, h + (size_t)off * hw, std::min(16, n - off), pos0 + off, nullptr, want, nullptr, logits)) return false;
        return true;
    }
    if (!tlm_on_ || !tlm_mtp_ || n < 1 || n > 16) return false;
    if (!tlm_ && !(engine_takes_windows() && engine_make())) return false;
    if (!tlm_ || !tlm_mtp_) return false;
    const Hparams& hp = hp_;
    if (pos0 + n > max_ctx_) throw std::runtime_error("MTP: past the end of the context");
    kv_ensure(kv_span(pos0 + n));                                 // (the block's cache grows with the conversation too)
    std::vector<float> e((size_t)n * hp.n_embd);
    engine_embd_rows(ids, n, e.data());
    std::vector<float> ho((size_t)n * hp.hidden_width());
    int32_t tok = -1; float p = 0.0f;
    if (want == (int)MtpOut::Logits) logits.assign((size_t)hp.n_vocab, 0.0f); else logits.clear();
    const bool nothing = want == (int)MtpOut::Nothing && !h_out;   // (only the cache's rows: the engine may keep them for its next chain)
    engine_rope_at(pos0, n);
    if (tlm_mtp_(tlm_, n, pos0, e.data(), h, nothing ? nullptr : ho.data(), nothing ? nullptr : &tok, nothing ? nullptr : &p,
                 want == (int)MtpOut::Logits ? logits.data() : nullptr) != 0) {
        // (the draft block's cache is the engine's to write: a failure turns the engine off, the model has to be loaded again)
        const std::string why = tlm_err_(tlm_);
        engine_free();
        tlm_on_ = false;
        throw std::runtime_error("the engine's MTP step failed (" + why + "); load the model again");
    }
    if (h_out) *h_out = std::move(ho);
    if (want == (int)MtpOut::Pick && pick) { ((MtpPick*)pick)->tok = tok; ((MtpPick*)pick)->p = p; }
    return true;
}

bool Model::engine_check_able() {
#if defined(TIERLM_Q4X_ENGINE)
    return tlm_on_ && (tlm_check_ || (tlm_v2_ && !tlm_tried_));
#else
    return false;
#endif
}
void Model::engine_check_arm(CardCheck c) {
    tlm_chk_armed_ = tlm_chk_done_ = false;
#if defined(TIERLM_Q4X_ENGINE)
    if (const char* why = tlm::q4x::check_refuse(q4x_rules(c))) {
        static std::set<std::string> told;
        if (told.insert(why).second) std::fprintf(stderr, "engine: a reply's words are picked on the host (%s)\n", why);
        return;
    }
    tlm_chk_ = std::move(c);
    tlm_chk_armed_ = true;
#else
    (void)c;
#endif
}
bool Model::engine_check_take(std::vector<int32_t>& produced, int& n_keep) {
    tlm_chk_armed_ = false;
    if (!tlm_chk_done_) return false;
    tlm_chk_done_ = false;
    produced = tlm_chk_prod_;
    n_keep = tlm_chk_keep_;
    return true;
}

bool Model::engine_mtp_dist(int32_t id, const float* h, int pos0, const CardCheck& c, std::vector<float>& h_out, Weights& q) {
#if defined(TIERLM_Q4X_ENGINE)
    if (!tlm_on_ || is_image_id(id) || tlm::q4x::check_refuse(q4x_rules(c))) return false;
    if (!tlm_ && !(engine_takes_windows() && engine_make())) return false;
    if (!tlm_ || !tlm_mtpd_ || pos0 + 1 > max_ctx_) return false;
    kv_ensure(kv_span(pos0 + 1));
    std::vector<float> e((size_t)hp_.n_embd);
    engine_embd_rows(&id, 1, e.data());
    h_out.resize((size_t)hp_.hidden_width());
    engine_rope_at(pos0, 1);
    if (tlm_mtpd_(tlm_, pos0, e.data(), h, h_out.data(), &c, &q) != 0) {
        const std::string why = tlm_err_(tlm_);
        engine_free();
        tlm_on_ = false;
        throw std::runtime_error("the engine's MTP step failed (" + why + "); load the model again");
    }
    return true;
#else
    (void)id; (void)h; (void)pos0; (void)c; (void)h_out; (void)q;
    return false;
#endif
}

// The next guesses drawn on the card in one graph, with the generator's next numbers (raw: 2 a guess); false: one at a time
bool Model::engine_mtp_chain_dist(int32_t x, const float* h, int pos0, int k, const CardCheck& c, const uint32_t* raw, std::vector<float>& h_out,
                                  std::vector<int32_t>& toks, std::vector<Weights>& q) {
#if defined(TIERLM_Q4X_ENGINE)
    static const bool off = std::getenv("TIERLM_Q4X_CHAIN_DRAWN") && std::getenv("TIERLM_Q4X_CHAIN_DRAWN")[0] == '0';
    if (off || !tlm_on_ || k < 1 || k > 16 || is_image_id(x) || !(c.s.temperature > 0.0f) || c.s.repeat_penalty != 1.0f || c.s.presence_penalty != 0.0f ||
        c.s.frequency_penalty != 0.0f || pos0 + k > max_ctx_ || tlm::q4x::check_refuse(q4x_rules(c))) return false;
    if (!tlm_ && !(engine_takes_windows() && engine_make())) return false;
    if (!tlm_ || !tlm_mtpk_ || !q4x_box || q4x_box != tlm_) return false;
    kv_ensure(kv_span(pos0 + k));
    std::vector<float> e((size_t)hp_.n_embd);
    engine_embd_rows(&x, 1, e.data());
    toks.assign((size_t)k, -1);
    h_out.resize((size_t)hp_.hidden_width());
    engine_rope_at(pos0, 16);
    if (q4x_box->e->mtp_chain_dist(k, pos0, e.data(), h, h_out.data(), q4x_rules(c), raw, toks.data(), q) != 0) {
        const std::string why = tlm_err_(tlm_);
        engine_free();
        tlm_on_ = false;
        throw std::runtime_error("the engine's drawn guesses failed (" + why + "); load the model again");
    }
    return true;
#else
    (void)x; (void)h; (void)pos0; (void)k; (void)c; (void)raw; (void)h_out; (void)toks; (void)q;
    return false;
#endif
}

bool Model::engine_mtp_chain(int32_t x, const float* h, int pos0, int k, std::vector<int32_t>& toks, std::vector<float>& probs) {
    if (!tlm_on_ || k < 2 || k > 16 || is_image_id(x)) return false;
    if (!tlm_ && !(engine_takes_windows() && engine_make())) return false;
    if (!tlm_ || !tlm_mtpk_) return false;
    if (pos0 + k > max_ctx_) return false;
    kv_ensure(kv_span(pos0 + k));
    if (tlm_short_add_ && !seq_tok_.empty()) {                    // conversation tokens join the draft vocabulary
        const auto& all = seq_tok_[0];
        if (tlm_short_seen_ > all.size()) tlm_short_seen_ = 0;
        std::vector<int32_t> fresh(all.begin() + (ptrdiff_t)tlm_short_seen_, all.end());
        fresh.push_back(x);
        tlm_short_seen_ = all.size();
        if (tlm_short_add_(tlm_, fresh.data(), (int)fresh.size()) != 0) return false;
    }
    std::vector<float> e((size_t)hp_.n_embd);
    engine_embd_rows(&x, 1, e.data());
    toks.assign((size_t)k, -1); probs.assign((size_t)k, 0.0f);
    engine_rope_at(pos0, 16);
    if (tlm_mtpk_(tlm_, k, pos0, e.data(), h, toks.data(), probs.data()) != 0) {
        const std::string why = tlm_err_(tlm_);
        engine_free();
        tlm_on_ = false;
        throw std::runtime_error("the engine's chained guesses failed (" + why + "); load the model again");
    }
    if (std::getenv("TIERLM_Q4X_GUESS_LOG")) {                    // (tests: the chained guesses, to compare runs)
        std::fprintf(stderr, "guesses at %d:", pos0);
        for (int i = 0; i < k; ++i) std::fprintf(stderr, " %d/%.6g", toks[(size_t)i], probs[(size_t)i]);
        std::fprintf(stderr, "\n");
    }
    return true;
}

bool Model::picks_back() const {
#if defined(TIERLM_Q4X_ENGINE)
    return q4x_box && q4x_box == tlm_ && q4x_box->e && q4x_box->e->last_picks();
#else
    return false;
#endif
}

bool Model::engine_picks(int n_tok, std::vector<int32_t>& routing) {
#if defined(TIERLM_Q4X_ENGINE)
    if (prompt_picks_.size() == (size_t)n_tok * hp_.n_layer * hp_.n_expert_used && !prompt_picks_.empty()) {
        if (host_fast()) routing.swap(prompt_picks_); else routing = prompt_picks_;   // (swapped: both keep their memory for the next piece; cleared before it)
        extra_picks_ = prompt_extra_;
        return true;
    }
    extra_picks_.clear();
    const int32_t* p = q4x_box && q4x_box == tlm_ && q4x_box->e && n_tok <= 16 ? q4x_box->e->last_picks() : nullptr;
    if (!p) return false;
    const int L = hp_.n_layer, K = hp_.n_expert_used;            // [layer][16][pick] -> [token][layer][pick]
    routing.assign((size_t)n_tok * L * K, -1);
    for (int l = 0; l < L; ++l) {
        if (!layers_[l].router) continue;
        for (int t = 0; t < n_tok; ++t) std::memcpy(&routing[((size_t)t * L + l) * K], p + ((size_t)l * 16 + t) * K, sizeof(int32_t) * K);
    }
    extra_picks_.clear();
    if (hp_.ink && hp_.loop_passes > 1) {                        // the loop's later passes: rows after the layers' own
        const int NL = hp_.loop_n(), R = (hp_.loop_passes - 1) * NL;
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < n_tok * K; ++i) {
                const int e = p[((size_t)(L + r) * 16) * K + i];
                if (e >= 0 && e < hp_.n_expert) extra_picks_.push_back((hp_.loop_lo + r % NL) * hp_.n_expert + e);
            }
        std::lock_guard<std::mutex> lk(extra_mu_);
        extra_counts_.resize((size_t)L * hp_.n_expert, 0.0f);
        for (int32_t le : extra_picks_) extra_counts_[(size_t)le] += 1.0f;
    }
    return true;
#else
    (void)n_tok; (void)routing;
    return false;
#endif
}

// experts in RAM whose homes moved since the last step (live hot experts, lent VRAM): the engine's
// slot map and the worker's RAM map follow, after the moves' copies are done
void Model::engine_ramx_sync() {
#if defined(TIERLM_Q4X_ENGINE)
    if (!q4x_box || q4x_box != tlm_ || q4x_box->ramx.empty()) return;
    if (q4x_box->e) q4x_box->e->hot_only = hot_only_;
    bool synced = false;
    for (Q4xRamx& r : q4x_box->ramx) {
        if (r.live < 0 || r.live >= (int)live_.size()) continue;
        const LiveLayer& ll = live_[(size_t)r.live];
        bool same = ll.slot_of.size() == r.slot_of.size();
        for (size_t e = 0; same && e < r.slot_of.size(); ++e) same = ll.slot_of[e] == r.slot_of[e] && (ll.slot_of[e] >= 0 || r.ram_index[e] == ll.cold_of[e]);
        if (same) continue;
        if (!synced && !gpus_.empty()) { tmem::queue_wait(gpus_[0]); synced = true; }
        for (size_t e = 0; e < r.slot_of.size(); ++e) {
            r.slot_of[e] = ll.slot_of[e];
            r.ram_index[e] = ll.slot_of[e] >= 0 ? -1 : ll.cold_of[e];
            // An expert with no place in VRAM or RAM would count as zeros: wrong text, and nothing said so (0.9.13). Never quietly again.
            if (r.slot_of[e] < 0 && r.ram_index[e] < 0 && (int)e < hp_.n_expert_at(ll.layer)) {
                std::fprintf(stderr, "engine: error: expert %d of layer %d has no place\n", (int)e, ll.layer);
                engine_free(); tlm_on_ = false;                  // (no later request runs on these places)
                throw std::runtime_error("an expert lost its place in memory: load the model again");
            }
        }
        r.ram_scales();
        if (q4x_box->e->set_slot_of(r.layer, r.slot_of.data()) != 0) {
            const std::string why = q4x_box->e->error();
            engine_free(); tlm_on_ = false;
            throw std::runtime_error("the engine couldn't follow the experts' moves (" + why + "); load the model again");
        }
    }
#endif
}

// the DFlash drafter on the engine: false when the engine doesn't run it
bool Model::engine_dflash_context(const float* taps, int n_tok, int pos0) {
    if (!tlm_on_) return false;
    if (!tlm_ && !(engine_takes_windows() && engine_make())) return false;   // (a prompt's context may come before any step)
    if (!tlm_ || !tlm_dfl_ctx_) return false;
    if (tlm_dfl_ctx_(tlm_, taps, n_tok, pos0) != 0) {
        const std::string why = tlm_err_(tlm_);
        engine_free();
        tlm_on_ = false;
        throw std::runtime_error("the engine's drafter context failed (" + why + "); load the model again");
    }
    return true;
}
bool Model::engine_dflash_keep_taps() {
    if (!tlm_ || !tlm_on_ || !tlm_dfl_take_ || !tlm_window_) return false;
    static const bool on = !(std::getenv("TIERLM_Q4X_DFL_TAPS_HOST") && std::getenv("TIERLM_Q4X_DFL_TAPS_HOST")[0] == '1');
    if (!on) return false;                       // (TIERLM_Q4X_DFL_TAPS_HOST=1: the taps through the host, as before)
    tlm_taps_keep_ = true;
    return true;
}
bool Model::engine_dflash_take(int n, int pos0) {
    tlm_taps_keep_ = false;                      // (also when the step didn't go to the engine: the next one copies out)
    if (!tlm_ || !tlm_dfl_take_ || tlm_taps_pos_ != pos0 || n < 1 || n > tlm_taps_n_) return false;
    tlm_taps_n_ = 0; tlm_taps_pos_ = -1;
    if (tlm_dfl_take_(tlm_, n, pos0) != 0) {
        const std::string why = tlm_err_(tlm_);
        engine_free();
        tlm_on_ = false;
        throw std::runtime_error("the engine's drafter context failed (" + why + "); load the model again");
    }
    ++tlm_dfl_card_;
    return true;
}
bool Model::engine_dflash_forget(int from) {
    if (!tlm_ || !tlm_dfl_forget_) return false;
    return tlm_dfl_forget_(tlm_, from) == 0;
}
// The next guess started while the last check's words are still being handed out (TIERLM_Q4X_AHEAD=0: off). Its random numbers are drawn
// now, in the order they would be drawn then; a guess that isn't wanted after all gives them back.
void Model::engine_dflash_ahead(int32_t anchor, int pos, bool sample, std::mt19937* rng) {
    static const bool off = std::getenv("TIERLM_Q4X_AHEAD") && std::getenv("TIERLM_Q4X_AHEAD")[0] == '0';
    if (off || !dfl_ || !tlm_ || !tlm_on_ || !tlm_dfl_ahead_ || is_image_id(anchor) || !dflash_offer(anchor)) return;
    const int S = dfl_->cf.block - 1;
    DflAhead& a = dfl_ah_;
    a.on = false; a.anchor = anchor; a.pos = pos; a.sample = sample && rng; a.rng = rng;
    a.u.assign((size_t)S, 0.0f);
    if (a.sample) { a.before = *rng; std::uniform_real_distribution<float> ud(0.0f, 1.0f); for (float& x : a.u) x = ud(*rng); a.after = *rng; }
#if defined(TIERLM_Q4X_ENGINE)
    std::vector<float> row;
    if (!q4x_dfl.embd.data) { row.resize((size_t)hp_.n_embd); engine_embd_rows(&anchor, 1, row.data()); }   // (its table isn't on the card)
    q4x_dfl_rows = row.empty() ? nullptr : row.data();
    struct Rows { ~Rows() { q4x_dfl_rows = nullptr; } } rows_guard;
#endif
    if (tlm_dfl_ahead_(tlm_, anchor, pos, a.sample ? a.u.data() : nullptr) == 0) a.on = true;
    else if (a.sample) *rng = a.before;
}
// conversation tokens (and the guess's anchor) join the draft vocabulary; false: the engine couldn't take them
bool Model::dflash_offer(int32_t anchor) {
    if (!tlm_short_add_ || seq_tok_.empty()) return true;
    const auto& all = seq_tok_[0];
    if (tlm_short_seen_ > all.size()) tlm_short_seen_ = 0;
    std::vector<int32_t> fresh(all.begin() + (ptrdiff_t)tlm_short_seen_, all.end());
    fresh.push_back(anchor);
    tlm_short_seen_ = all.size();
    return tlm_short_add_(tlm_, fresh.data(), (int)fresh.size()) == 0;
}
bool Model::engine_dflash_guess(int32_t anchor, int pos, bool sample, std::mt19937* rng, DflashGuess& out) {
    if (!tlm_ || !tlm_on_ || !tlm_dfl_guess_ || is_image_id(anchor)) return false;
    const DflashConfig& cf = dfl_->cf;
    const int S = cf.block - 1, K = cf.sel_k;
    const bool made = dfl_ah_.on && dfl_ah_.anchor == anchor && dfl_ah_.pos == pos && dfl_ah_.sample == (sample && rng) && (!dfl_ah_.sample || dfl_ah_.rng == rng);
    if (dfl_ah_.on && !made && dfl_ah_.sample && rng == dfl_ah_.rng && *rng == dfl_ah_.after) *rng = dfl_ah_.before;
    dfl_ah_.on = false;
    if (!made && !dflash_offer(anchor)) return false;
    std::vector<float> u(S, 0.0f), q((size_t)S * K), rows;
    if (made) u = dfl_ah_.u;
    else if (sample && rng) { std::uniform_real_distribution<float> ud(0.0f, 1.0f); for (float& x : u) x = ud(*rng); }   // (as the host's draws)
    // the anchor's and the mask's embedding rows, only for an engine that doesn't read the table on the card (each
    // row was a read from VRAM waiting on the copy queue, every guess, for nothing when the table is on the card)
#if defined(TIERLM_Q4X_ENGINE)
    const bool need_rows = !q4x_dfl.embd.data && !made;
#else
    const bool need_rows = true;
#endif
    if (need_rows) {
        rows.resize((size_t)2 * hp_.n_embd);
        const int32_t two[2] = {anchor, cf.mask_id};
        engine_embd_rows(two, 2, rows.data());
    }
    std::vector<int32_t> cand((size_t)S * K);
    out.toks.assign((size_t)S, -1); out.sure.assign((size_t)S, 0.0f); out.q.clear();
    out.best = sample && rng && dflash_temp() != 1.0f;
#if defined(TIERLM_Q4X_ENGINE)
    q4x_dfl_rows = need_rows ? rows.data() : nullptr;
    struct Busy { ~Busy() { if (q4x_box && q4x_box->e) q4x_box->e->while_guessing = nullptr; } } busy;
    if (q4x_box && q4x_box == tlm_ && q4x_box->e) {
        const bool rows_first = q4x_box->e->takes_late_ple();
        if (rows_first || moves_tok_) q4x_box->e->while_guessing = [&, rows_first] { if (rows_first) engine_ngram_first(anchor, pos); moves_now(); };
    }
#endif
    const int rc = tlm_dfl_guess_(tlm_, anchor, pos, sample && rng ? u.data() : nullptr, out.toks.data(), out.sure.data(), cand.data(), q.data());
#if defined(TIERLM_Q4X_ENGINE)
    q4x_dfl_rows = nullptr;
#endif
    if (rc != 0) {
        const std::string why = tlm_err_(tlm_);
        engine_free();
        tlm_on_ = false;
        throw std::runtime_error("the engine's drafter failed (" + why + "); load the model again");
    }
    if (sample)
        for (int e = 0; e < S; ++e) {
            std::vector<std::pair<int32_t, float>> w;
            for (int c = 0; c < K; ++c) w.push_back({cand[(size_t)e * K + c], q[(size_t)e * K + c]});
            out.q.push_back(std::move(w));
        }
    if (std::getenv("TIERLM_Q4X_DFLASH_CHECK") && tlm_dfl_last_) {    // (tests) the host's walk over the same candidates
        std::vector<float> unary((size_t)S * K), proj((size_t)S * cf.sel_rank), qh;
        std::vector<int> chosen;
        if (tlm_dfl_last_(tlm_, unary.data(), proj.data()) == 0) {
            const std::vector<int32_t> w = dfl_->sel.walk(cand.data(), unary.data(), proj.data(), S, anchor, sample ? dflash_temp() : 0.0f,
                                                          sample && rng ? u.data() : nullptr, &qh, &chosen);
            bool same = w == out.toks;
            for (size_t i = 0; i < q.size() && same; ++i) same = std::fabs(q[i] - qh[i]) <= 1e-6f * std::max(1.0f, std::fabs(qh[i]));
            ++tlm_dfl_walks_; tlm_dfl_walk_same_ += same;
        }
    }
    return true;
}

} // namespace tierlm
