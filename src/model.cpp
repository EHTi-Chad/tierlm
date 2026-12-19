#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include "model.h"
#include "gguf_split.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "backends.h"
#include "gguf.h"
#include "gguf_read.h"
#include <algorithm>
#include <atomic>
#include <set>
#include <functional>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <mutex>
#include <new>
#include <thread>

// (0.9.12) ggml's CUDA engine, built for NVIDIA ("CUDA0") or for AMD with ROCm/HIP ("ROCm0"): the same code, so the
// same paths in tierlm (pinned weights, streaming, the fused kernels, graphs)
static inline bool cuda_like(const char* name) {
    return name && (std::strncmp(name, "CUDA", 4) == 0 || std::strncmp(name, "ROCm", 4) == 0);
}

namespace tierlm {

static const char* kArchs[] = { "llama", "qwen2", "qwen3", "qwen3moe", "olmoe", "qwen35", "qwen35moe", "qwen3next", "gpt-oss", "flint", "deepseek2", "qwen4exp", "nemotron_h_moe", "deepseek4", "gemma3", "gemma4", "inkling2", "inkling2_loop", "sensenova_loop", "nemochonk" };
bool arch_supported(const std::string& arch) {
    for (const char* a : kArchs) if (arch == a) return true;
    return false;
}
std::vector<std::string> supported_archs() { return std::vector<std::string>(std::begin(kArchs), std::end(kArchs)); }

static constexpr int kGraphSize = 16384;

// The speed of the link from pinned RAM to the card, in GB/s (0 if it can't be measured): 64 MB copied a few times,
// the best kept. About 30 ms. Decides how much context memory the split layout may stream (see kv_split below).
static constexpr double kFastLinkGBs = 20;   // (provisional: set from the laptop's and the desktops' measured speeds)
static double link_gbs_measure(ggml_backend_t gpu);
// (the fastest seen for each card while tierlm runs: a load after another must choose the same, and a busy moment
// can only read low)
static double link_gbs(ggml_backend_t gpu) {
    static std::mutex mu;
    static std::vector<std::pair<ggml_backend_dev_t, double>> seen;
    ggml_backend_dev_t dev = ggml_backend_get_device(gpu);
    const double now = link_gbs_measure(gpu);
    std::lock_guard<std::mutex> lk(mu);
    for (auto& p : seen) if (p.first == dev) { p.second = std::max(p.second, now); return p.second; }
    seen.push_back({dev, now});
    return now;
}
static double link_gbs_measure(ggml_backend_t gpu) {
    ggml_backend_dev_t dev = ggml_backend_get_device(gpu);
    ggml_backend_buffer_type_t hb = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    if (!hb) return 0;
    const size_t n = (size_t)64 << 20;
    ggml_backend_buffer_t h = ggml_backend_buft_alloc_buffer(hb, n);
    ggml_backend_buffer_t g = h ? ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(gpu), n + 4096) : nullptr;
    double best = 0;
    if (h && g) {
        ggml_init_params ip = { ggml_tensor_overhead() + 64, nullptr, true };
        ggml_context* c = ggml_init(ip);
        ggml_tensor* t = ggml_new_tensor_1d(c, GGML_TYPE_I8, (int64_t)n);
        if (ggml_backend_tensor_alloc(g, t, ggml_backend_buffer_get_base(g)) == GGML_STATUS_SUCCESS) {
            void* src = ggml_backend_buffer_get_base(h);
            std::memset(src, 1, n);
            // An idle card runs its link slower to save power and speeds it up under load, which takes a moment: copies
            // for at least 0.2 s, the best kept (an RTX 5080 measured 3.7 and 7 GB/s from cold with four copies, 57 warm).
            // (0.2 s wasn't always enough: a fresh start read 3.7 GB/s after it, 57.6 a minute later. So it copies until
            // the speed has stopped rising for 0.3 s, up to 2 s.)
            const auto start = std::chrono::steady_clock::now();
            auto last_up = start;
            for (int i = 0; i < 4000; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                ggml_backend_tensor_set(t, src, 0, n);
                const auto t1 = std::chrono::steady_clock::now();
                const double s = std::chrono::duration<double>(t1 - t0).count();
                if (i > 0 && s > 0 && n / s / 1e9 > best * 1.03) { best = n / s / 1e9; last_up = t1; }
                const double since_up = std::chrono::duration<double>(t1 - last_up).count();
                const double total = std::chrono::duration<double>(t1 - start).count();
                if ((total > 0.4 && since_up > 0.3) || total > 2.0) break;
            }
        }
        ggml_free(c);
    }
    if (g) ggml_backend_buffer_free(g);
    if (h) ggml_backend_buffer_free(h);
    return best;
}

bool Model::ink_fa() const {
    // (CUDA's and the CPU's kernels read a mask per head; others may not, and would hand it to the CPU)
    static const bool off = std::getenv("TIERLM_INK_FA") && !std::strcmp(std::getenv("TIERLM_INK_FA"), "0");
    return hp_.ink && !off && (gpus_.empty() || cuda_like(ggml_backend_name(gpus_[0])));
}

uint64_t Model::ram_table_bytes() const {
    return tok_embd_ && tok_embd_->buffer && ggml_backend_buffer_is_host(tok_embd_->buffer) ? ggml_nbytes(tok_embd_) : 0;
}

Model::~Model() {
    release_pending();
    mb_worker_.reset();                                         // (before the mailboxes it reads)
    ssd_keep_.reset();                                          // (its locked pages are in maps_)
    if (stream_.copy) ggml_backend_synchronize(stream_.copy);
    for (auto* e : stream_.ev) if (e) ggml_backend_event_free(e);
    if (stream_.buf) ggml_backend_buffer_free(stream_.buf);
    if (stream_.zeros) ggml_backend_buffer_free(stream_.zeros);
    if (swap_pin_) ggml_backend_buffer_free(swap_pin_);
    if (out_pin_) ggml_backend_buffer_free(out_pin_);
    if (stream_.ctx) ggml_free(stream_.ctx);
    if (stream_.copy) ggml_backend_free(stream_.copy);
    if (dfl_) {
        if (dfl_->sched) ggml_backend_sched_free(dfl_->sched);
        if (dfl_->sched_ctx) ggml_backend_sched_free(dfl_->sched_ctx);
        if (dfl_->sched_ctx8) ggml_backend_sched_free(dfl_->sched_ctx8);
        if (dfl_->q8_buf) ggml_backend_buffer_free(dfl_->q8_buf);
        if (dfl_->q8_ctx) ggml_free(dfl_->q8_ctx);
        if (dfl_->ctx_ctx8) ggml_free(dfl_->ctx_ctx8);
        if (dfl_->ctx_blk) ggml_free(dfl_->ctx_blk);
        if (dfl_->ctx_ctx) ggml_free(dfl_->ctx_ctx);
        if (dfl_->ring_buf) ggml_backend_buffer_free(dfl_->ring_buf);
        if (dfl_->ring_ctx) ggml_free(dfl_->ring_ctx);
    }
    for (auto* b : draft_buf_) ggml_backend_buffer_free(b);
    for (ggml_context* c : draft_ctx_) ggml_free(c);
    drop_plans();
    if (check_.sched) ggml_backend_sched_free(check_.sched);
    if (mtp1_.sched) ggml_backend_sched_free(mtp1_.sched);
    if (mtpk_.sched) ggml_backend_sched_free(mtpk_.sched);
    if (sched_) ggml_backend_sched_free(sched_);
    free_kv();
    for (auto* b : wbufs_) if (b) ggml_backend_buffer_free(b);
    engine_free();                                               // (engine: before the memory it reads goes)
    if (lend_buf_) ggml_backend_buffer_free(lend_buf_);        // (0.9.13: the lent region, see lend_)
    if (lend_ctx_) ggml_free(lend_ctx_);
    release_kept_ram(kept_ram_);
    if (pack_views_) ggml_free(pack_views_);
    if (join_ctx_) ggml_free(join_ctx_);
    if (wctx_) ggml_free(wctx_);
    reuse_.moe_jobs.reset(); check_.g.moe_jobs.reset();
    for (void* p : mb_mem_) { if (mb_free_) mb_free_(p); else ::operator delete(p, std::align_val_t(256)); }
    if (mb_cpu_) { forget_cpu_backend(mb_cpu_); ggml_backend_free(mb_cpu_); }
    for (auto* b : gpus_) if (b && b != cpu_) ggml_backend_free(b);
    if (cpu_) { forget_cpu_backend(cpu_); ggml_backend_free(cpu_); }
}

// (0.9.13) The MoE mailbox (see moe_worker.h and Model::mb_on_): a mailbox for each layer whose experts it can take.
// For now on with TIERLM_MAILBOX=1 (one CUDA or ROCm GPU); TIERLM_MAILBOX_TEST=1 (CPU only, tests): every MoE layer's
// experts go through the worker.
void Model::mb_setup(const LoadOptions& opt) {
    const char* on = std::getenv("TIERLM_MAILBOX");
    const char* te = std::getenv("TIERLM_MAILBOX_TEST");
    mb_test_ = te && std::atoi(te) > 0 && main_ == cpu_;
    const bool asked = on && std::atoi(on) > 0;                // (asked for: says why not, where it can't be used)
    mb_on_ = mb_test_ || (on ? asked : opt.mailbox);
    if (main_ == cpu_ && !mb_test_) mb_on_ = false;            // (no GPU: nothing to post from)
    if (!mb_on_) return;
    if (const char* e = std::getenv("TIERLM_MAILBOX_MAX_TOK")) mb_max_tok_ = std::clamp(std::atoi(e), 1, 64);
    const Hparams& hp = hp_;
    if (!mb_test_) {
        ggml_backend_dev_t dev = gpus_.size() == 1 ? ggml_backend_get_device(gpus_[0]) : nullptr;
        ggml_backend_reg_t reg = dev && cuda_like(ggml_backend_name(gpus_[0])) ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            mb_alloc_ = (void* (*)(size_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_mailbox_alloc");
            mb_free_ = (void (*)(void*))ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_mailbox_free");
        }
        if (!mb_alloc_ || !mb_free_) {
            if (asked) std::fprintf(stderr, "mailbox: not available here (one CUDA or ROCm GPU only)\n");
            mb_on_ = false; mb_alloc_ = nullptr; mb_free_ = nullptr;
            return;
        }
    }
    // Not (yet) for: the experts' biases (gpt-oss), their scales (NVFP4 files), Inkling 2's capped experts and loop
    int n = 0;
    for (Layer& L : layers_) {
        const bool split = L.map_hot_g && L.hot_mask_g && L.down_xc && L.down_xh;
        // a layer whose experts are all in RAM ("experts in RAM"), its attention on the card; and every MoE layer in tests
        const bool whole = L.down_x && !L.map_hot && L.down_x->buffer &&
                           (mb_test_ || (ggml_backend_buffer_is_host(L.down_x->buffer) && main_ != cpu_));
        if (!split && !whole) continue;
        if (L.gate_xb || L.up_xb || L.down_xb || L.x_scale_gu || L.x_scale_gate || L.x_scale_up || hp.situ_beta > 0 || hp.ink ||
            hp.looped() || (hp.dsv4 && hp.d4_clamp[L.index] > 0))
            continue;
        const ggml_tensor* in_t = split ? (L.gate_up_xc ? L.gate_up_xc : L.up_xc) : (L.gate_up_x ? L.gate_up_x : L.up_x);
        const ggml_tensor* dn_t = split ? L.down_xc : L.down_x;
        if (!in_t || !dn_t) continue;
        const int nu = hp.n_used_at(L.index), xd = (int)in_t->ne[0], od = (int)dn_t->ne[1];
        const size_t sz = ggml_moe_mailbox_size(nu, mb_max_tok_, xd, od);
        void* p = mb_alloc_ ? mb_alloc_(sz) : ::operator new(sz, std::align_val_t(256));
        if (!p) continue;
        if (!mb_alloc_) std::memset(p, 0, sz);
        auto* mb = (ggml_moe_mailbox*)p;
        mb->n_used = nu; mb->x_dim = xd; mb->out_dim = od; mb->max_tok = mb_max_tok_;
        mb_mem_.push_back(p);
        L.mb = mb;
        ++n;
    }
    if (!n) { mb_on_ = false; return; }
    mb_cpu_ = cpu_backend_init();
    mb_worker_ = std::make_unique<MoeWorker>(mb_cpu_);
    {   // the fused path's functions, from the worker's CPU engine (see MoeFused)
        ggml_backend_reg_t creg = ggml_backend_dev_backend_reg(ggml_backend_get_device(mb_cpu_));
        mb_fns_.traits = (const ggml_type_traits_cpu* (*)(ggml_type))ggml_backend_reg_get_proc_address(creg, "ggml_backend_cpu_type_traits");
        mb_fns_.swiglu = (void (*)(int, float*, const float*, const float*))ggml_backend_reg_get_proc_address(creg, "ggml_backend_cpu_vec_swiglu_f32");
        if (const char* e = std::getenv("TIERLM_MOE_FUSED")) mb_fused_ = std::strcmp(e, "0") != 0;
        if (!mb_fns_.traits || !mb_fns_.swiglu) mb_fused_ = false;
    }
    std::fprintf(stderr, "mailbox: %d expert layers through the CPU worker (steps of up to %d tokens)%s%s\n", n, mb_max_tok_,
                 mb_fused_ ? ", fused" : "", mb_test_ ? " (test: all experts)" : "");
}

// A DFlash drafter for this model (0.9.11): a folder holding config.json (with a "dflash_config") and
// model.safetensors, as Hugging Face repos like RadixArk/Qwen4-35B-A3B-Dflash2 are laid out. Looked for beside the
// model file and in the two folders above it, in a folder whose name has "dflash" in it (any case), the newest if
// several. TIERLM_DFLASH=folder: that one; TIERLM_DFLASH=0: none. Whether it suits the model is checked at load.
std::string dflash_companion(const std::string& model_path) {
    namespace fs = std::filesystem;
    if (const char* e = std::getenv("TIERLM_DFLASH"); e && *e) return std::strcmp(e, "0") ? std::string(e) : std::string();
    std::error_code ec;
    fs::path dir = fs::u8path(model_path).parent_path();
    std::string best;
    fs::file_time_type best_t{};
    for (int up = 0; up < 3 && !dir.empty(); ++up, dir = dir.parent_path()) {
        for (const auto& de : fs::directory_iterator(dir, ec)) {
            if (!de.is_directory(ec)) continue;
            std::string n = de.path().filename().u8string();
            std::transform(n.begin(), n.end(), n.begin(), [](unsigned char ch) { return (char)std::tolower(ch); });
            if (n.find("dflash") == std::string::npos) continue;
            const fs::path cfg = de.path() / "config.json", st = de.path() / "model.safetensors";
            if (!fs::is_regular_file(cfg, ec) || !fs::is_regular_file(st, ec)) continue;
            const auto t = fs::last_write_time(st, ec);
            if (best.empty() || t > best_t) { best = de.path().u8string(); best_t = t; }
        }
        if (dir == dir.parent_path()) break;
    }
    return best;
}

// A separate MTP draft file for this model (Unsloth publishes the draft block as "mtp-<model>.gguf"): a GGUF whose
// name starts with "mtp-", for the same architecture, width and layer count, holding only the draft block. Looked for
// (0.9.10) in the model's folder, the two folders above it, and an "MTP" folder in any of those, as Unsloth's repos
// lay them out (UD-Q4_K_XL/ beside MTP/) and tierlm's downloads do; until 0.9.10 only beside the model file. Away
// from the model's own folder, only a file named for this model (see named_for). Several: the newest.
std::string mtp_companion(const std::string& model_path) {
    namespace fs = std::filesystem;
    auto header = [](const std::string& p, std::string& arch, uint32_t& embd, uint32_t& nextn, uint32_t& blocks, bool& has_layer0) {
        gguf_init_params ip{ true, nullptr };
        gguf_context* g = gguf_init_from_file(p.c_str(), ip);
        if (!g) return false;
        auto s = [&](const std::string& k) { int64_t id = gguf_find_key(g, k.c_str()); return id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING ? std::string(gguf_get_val_str(g, id)) : std::string(); };
        auto u = [&](const std::string& k) { int64_t id = gguf_find_key(g, k.c_str()); return id >= 0 && gg::whole_type(gguf_get_kv_type(g, id)) ? (uint32_t)std::max<int64_t>(0, std::min<int64_t>(gg::int_val(g, id), UINT32_MAX)) : 0u; };
        arch = s("general.architecture");
        embd = u(arch + ".embedding_length"); nextn = u(arch + ".nextn_predict_layers"); blocks = u(arch + ".block_count");
        has_layer0 = false;                              // any layer-0 tensor (Flash-Next's layers have no attn_norm)
        for (int64_t k = 0; k < gguf_get_n_tensors(g) && !has_layer0; ++k) has_layer0 = std::strncmp(gguf_get_tensor_name(g, k), "blk.0.", 6) == 0;
        gguf_free(g);
        return true;
    };
    std::string arch; uint32_t embd = 0, nextn = 0, blocks = 0; bool l0 = false;
    if (!header(model_path, arch, embd, nextn, blocks, l0)) return {};
    const uint32_t n_layer = blocks - nextn;
    std::error_code ec;
    fs::path dir = fs::u8path(model_path).parent_path();
    if (dir.empty()) dir = fs::path(".");
    // (with how far up each is: away from the model's own folder a file must be named for this model, its name
    // after "mtp-" sharing the model's first 6 letters or more; one folder up, a name that is only a precision,
    // mtp-Q8_0, is fine too: that folder can only be this model's)
    std::vector<std::pair<fs::path, int>> dirs;
    for (int up = 0; up < 3 && !dir.empty(); ++up) {
        dirs.push_back({dir, up});
        std::set<std::string> seen;                      // (Windows: MTP and mtp are the same folder)
        for (const auto& sub : fs::directory_iterator(dir, ec)) {
            if (!sub.is_directory(ec)) continue;
            std::string n = sub.path().filename().u8string();
            for (char& ch : n) ch = (char)std::tolower((unsigned char)ch);
            if (n == "mtp" && seen.insert(n).second) dirs.push_back({sub.path(), up});
        }
        if (dir.parent_path() == dir || dir == dir.root_path()) break;
        dir = dir.parent_path();
    }
    auto lower = [](std::string x) { for (char& ch : x) ch = (char)std::tolower((unsigned char)ch); return x; };
    const std::string stem = lower(fs::u8path(model_path).stem().u8string());
    auto named_for = [&](const std::string& file, int up) {
        if (up == 0) return true;
        std::string bare = lower(fs::u8path(file).stem().u8string());
        if (bare.rfind("mtp-", 0) == 0) bare.erase(0, 4);
        size_t common = 0;
        while (common < bare.size() && common < stem.size() && bare[common] == stem[common]) ++common;
        if (common >= 6) return true;
        std::string what = bare;                          // (the name without its precision)
        for (const char* p : { "bf16", "f16", "f32", "q8_0", "q8", "q6_k", "q5_k", "q4_k", "q4_0" })
            if (const size_t at = what.find(p); at != std::string::npos) what.erase(at, std::strlen(p));
        what.erase(std::remove_if(what.begin(), what.end(), [](char ch) { return ch == '-' || ch == '_' || ch == '.'; }), what.end());
        return what.empty() && up == 1;
    };
    std::string best;
    fs::file_time_type best_t{};
    for (const auto& [d, up] : dirs) {
        for (const auto& e : fs::directory_iterator(d, ec)) {
            const std::string name = e.path().filename().u8string();
            if (name.size() < 4 || (name.rfind("mtp-", 0) != 0 && name.rfind("MTP-", 0) != 0) || e.path().extension() != ".gguf" ||
                fs::equivalent(e.path(), fs::u8path(model_path), ec)) continue;
            if (!named_for(name, up)) continue;
            std::string a2; uint32_t e2 = 0, n2 = 0, b2 = 0; bool l02 = true;
            if (!header(e.path().u8string(), a2, e2, n2, b2, l02)) continue;
            if (!(a2 == arch && e2 == embd && n2 > 0 && b2 - n2 == n_layer && !l02)) continue;
            const fs::file_time_type t = fs::last_write_time(e.path(), ec);
            if (best.empty() || t > best_t) { best = e.path().u8string(); best_t = t; }
        }
    }
    return best;
}

// Loads, then checks the VRAM left for the GPU's working memory against what this model, context and batch really
// need (measured: the compute buffers the scheduler reserved, plus room for the GPU engine's scratch memory and the
// driver). Too little: loads again with that much kept free, and notes it in opt.vram_note for next time, so it
// happens once per model and context size.
static std::string engine_for(const std::string& device);
// (0.9.13) A VRAM limit is a hard limit: the GPU's working memory is kept inside it, as on a card of that size.
// Up to 0.9.12 a limit kept 512 MB free whatever was needed, and the working memory went over it: a 16 GB limit
// on an RTX 5090 with Qwen4-35B-A3B at 256K used about 18.6 GB (2,823 MB of working memory for 4,096-token
// prompt steps), so it measured like a bigger card than it stood for (3,010 experts in VRAM against 1,525), and
// VRAM meant to be left to other programs wasn't. The room checks then read the card as if it ended at the limit
// (Model::limit_hide_mb_). TIERLM_LIKE_CARD=0: as before.
static bool limit_like_card() {
    static const bool on = !(std::getenv("TIERLM_LIKE_CARD") && std::strcmp(std::getenv("TIERLM_LIKE_CARD"), "0") == 0);
    return on;
}
std::unique_ptr<Model> Model::load(const std::string& path, const LoadOptions& opt) {
    LoadOptions o = opt;
    // (per context, batch, connections and placement kind: the hot-expert split needs more than whole layers)
    // ("v2": 0.8.4 sizes the scratch to the card; a note from 0.8.3 held 640 MB of scratch on every card, so isn't read;
    // "v3": 0.9.4 needs less at long contexts (batch_at); "v4": and nothing beside it for checking guesses; "v5":
    // 0.9.8's split context memory needs a different amount than whole layers did under the same settings, and
    // notes from before it could be raised for good by other programs' VRAM)
    // (0.9.12: other engines than CUDA name themselves in it; CUDA's notes keep the key they had)
    const std::string engine = engine_for(opt.device);
    const std::string key = "v5 " + std::to_string(opt.max_ctx) + " " + std::to_string(opt.batch) + " " + std::to_string(opt.parallel) + " " +
                            opt.split_mode + (opt.expert_usage.empty() ? "" : "+hot") + (opt.live_hot ? "+live" : "") +
                            (engine.empty() || engine == "CUDA" ? "" : " " + engine) +
                            // (0.9.12: with a DFlash drafter, its working memory: its own note, so turning it off
                            // gives its VRAM back to experts at once; CUDA notes with no drafter keep their key)
                            (opt.mtp && opt.dflash ? " +dflash" : "") + " ";
    // "min <key>": the least a long prompt was seen to need on this card (see check_room): never kept below
    int floor_mb = 0, key_mb = 0;                                  // (key_mb: what a load before this one measured)
    bool warmed = false;                                           // "ok <key>": a full prompt step fitted (see warm, below)
    if (!o.vram_note.empty()) {
        std::ifstream f(std::filesystem::u8path(o.vram_note));
        for (std::string line; std::getline(f, line); ) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (opt.vram_reserve_mb <= 0 && line.compare(0, key.size(), key) == 0) key_mb = o.vram_reserve_mb = std::atoi(line.c_str() + key.size());
            if (line.compare(0, 4, "min ") == 0 && line.compare(4, key.size(), key) == 0) floor_mb = std::atoi(line.c_str() + 4 + key.size());
            if (line.compare(0, 3, "ok ") == 0 && line.compare(3, key.size(), key) == 0) warmed = true;
        }
        if (opt.vram_reserve_mb <= 0 && floor_mb > o.vram_reserve_mb) o.vram_reserve_mb = floor_mb;
        // (0.9.12) A first load of the busiest experts in VRAM (or of them following the conversation) has no note of
        // its own yet, but the same model and settings with whole layers may: start from that, a quarter more (the
        // split needs more than whole layers did), not from 512 MB. On NVIDIA under Windows a card that runs out
        // borrows system memory and the next load is corrected; AMD's ROCm driver doesn't, and the first prompt
        // stopped the engine with "out of memory" (an RX 9070 XT with Qwen4-35B-A3B: 2,885 MB measured with whole
        // layers, 512 kept for the busiest experts, in Find the fastest settings).
        const std::string tail = (engine.empty() || engine == "CUDA" ? "" : " " + engine) + (opt.mtp && opt.dflash ? " +dflash" : "") + " ";
        const std::string plain = "v5 " + std::to_string(opt.max_ctx) + " " + std::to_string(opt.batch) + " " + std::to_string(opt.parallel) + " " +
                                  opt.split_mode + tail;
        // Not on CUDA (an NVIDIA card): there a first load keeps 512 MB, measures what it needs and is loaded again when
        // that was too little, as up to 0.9.11.1, so its first session has the card as full as it will be. With the rule,
        // an RTX 5080 (Qwen4-35B-A3B NVFP4 with a DFlash 2 drafter) kept 2,722 MB where 1,557 was needed: 1,301 MB of
        // the card stayed free for the whole first session and for all that Find the fastest settings measured.
        if (opt.vram_reserve_mb <= 0 && key_mb == 0 && floor_mb == 0 && plain != key && !engine.empty() && engine != "CUDA") {
            std::ifstream g(std::filesystem::u8path(o.vram_note));
            int plain_mb = 0;
            for (std::string line; std::getline(g, line); ) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.compare(0, plain.size(), plain) == 0) plain_mb = std::max(plain_mb, std::atoi(line.c_str() + plain.size()));
                if (line.compare(0, 4, "min ") == 0 && line.compare(4, plain.size(), plain) == 0)
                    plain_mb = std::max(plain_mb, std::atoi(line.c_str() + 4 + plain.size()));
            }
            if (plain_mb > 0) {
                o.vram_reserve_mb = plain_mb + plain_mb / 4;
                std::fprintf(stderr, "VRAM: first load of this kind: keeping %d MB free, from the %d MB this model needed with whole layers\n",
                             o.vram_reserve_mb, plain_mb);
            }
        }
    }
    // A first load of a kind (the busiest experts in VRAM, say) has nothing noted yet and keeps 512 MB free; on a small
    // card the GPU's working memory may not fit in that, and the load stopped with "failed to reserve compute memory"
    // (an RTX 2070 Super, 8 GB, with Qwen3.6-35B-A3B: 664 MB wanted, and Find the fastest settings ended there). It
    // loads again keeping twice as much free, up to twice; what it really needs is then measured and noted below.
    std::unique_ptr<Model> m;
    for (int attempt = 0;; ++attempt) {
        try { m = load_once(path, o); break; }
        catch (const std::runtime_error& e) {
            if (attempt >= 2 || std::strcmp(e.what(), "failed to reserve compute memory") != 0 || (opt.vram_budget_mb > 0 && !limit_like_card())) throw;
            const int was = o.vram_reserve_mb > 0 ? o.vram_reserve_mb : 512;
            o.vram_reserve_mb = was * 2;
            std::fprintf(stderr, "VRAM: the GPU's working memory didn't fit with %d MB kept free; loading again with %d MB kept\n",
                         was, o.vram_reserve_mb);
        }
    }
    // Scratch beyond the measured compute buffers (the GPU engine's own scratch memory, the driver): a share of the
    // card, 192 to 640 MB. Measured on an RTX 3070 Laptop (8 GB) with Qwen3.6-35B-A3B: 400 MB kept free in all (100
    // of it scratch) never touched shared memory over a 1,500-token reply, with 1 GB of the card still free, and fit
    // 2,865 VRAM experts instead of 2,459 with 936 MB kept (40.0 against 38.7 tok/s). 640 on a 20 GB+ card, as before.
    size_t vram_total = 0;
    if (!m->gpus_.empty()) { size_t fr = 0; ggml_backend_dev_memory(ggml_backend_get_device(m->gpus_[0]), &fr, &vram_total); }
    if (opt.vram_budget_mb > 0) vram_total = std::min(vram_total, (size_t)opt.vram_budget_mb << 20);   // (a limit: sized as that card)
    const int runtime = [&]{ const char* e = std::getenv("TIERLM_VRAM_SCRATCH_MB");
                             return e ? std::atoi(e) : std::clamp((int)(vram_total >> 20) / 32, 192, 640); }();
    auto need_of = [&](const Model& mm) { return (int)(mm.place_.compute_gpu >> 20) + runtime; };
    // From here on the card's free memory is followed (room_start), so check_room can tell this model's working memory
    // from other programs' VRAM, and bring a "min" note that asks for too much back down.
    auto follow = [&](Model& mm) {
        mm.room_start(std::max(need_of(mm), key_mb), opt.vram_reserve_mb <= 0 && (opt.vram_budget_mb <= 0 || limit_like_card()) && floor_mb > 0 &&
                                                     !std::getenv("TIERLM_VRAM_BYTES"));
    };
    // The first load of a kind on a CUDA card, once the measured room is kept: one full prompt step of made-up tokens,
    // then the card's free memory is read (check_room), so room that turns out short is found now, while the user
    // waits for the load anyway, not at the first long prompt (which read at a tenth of the speed, with a load after
    // it). Short: loaded again with what check_room asks for, and tried once more. Noted either way ("ok <key>" or
    // check_room's "min <key>"), so later loads skip it. The conversation is forgotten again; the VRAM experts
    // don't follow it. TIERLM_WARM=0: not done.
    auto warm = [&, warmed](std::unique_ptr<Model> mm) -> std::unique_ptr<Model> {
        static const bool off = (std::getenv("TIERLM_WARM") && !std::strcmp(std::getenv("TIERLM_WARM"), "0")) ||
                                (std::getenv("TIERLM_ROOM_CHECK") && !std::strcmp(std::getenv("TIERLM_ROOM_CHECK"), "0"));
        // (0.9.11) a DFlash 2 drafter's GPU parts (its Q8_0 weights, its context and working memory) now, at load,
        // not at its first guess: the free memory measured from here on then includes them
        if (mm->dfl_) {
            try { mm->dflash_runtime(); }
            catch (const std::exception& e) { std::fprintf(stderr, "speculative decoding: the DFlash 2 drafter couldn't be set up (%s)\n", e.what()); }
        }
        follow(*mm);
        // (with a "min" note and no "ok" yet, the step also checks the note: see check_room)
        if (off || warmed || o.vram_note.empty() || opt.vram_reserve_mb > 0 || (opt.vram_budget_mb > 0 && !limit_like_card()) ||
            std::getenv("TIERLM_VRAM_BYTES")) return mm;
        for (int round = 0; round < 2; ++round) {
            Model& M = *mm;
            if (M.gpus_.empty() || M.integrated_gpu() || M.place_.compute_gpu == 0 || M.hp_.dsv4 ||
                !cuda_like(ggml_backend_name(M.gpus_[0]))) return mm;
            const int n = std::min(M.batch_, M.max_ctx_ / 2);
            if (n < 256) return mm;
            std::vector<int32_t> ids((size_t)n);
            const int nv = std::max(2, std::min(M.hp_.n_vocab_real > 0 ? M.hp_.n_vocab_real : M.hp_.n_vocab, 30000));
            for (int i = 0; i < n; ++i) ids[(size_t)i] = 1 + (int32_t)(((int64_t)i * 7919) % (nv - 1));
            const bool frozen = M.live_frozen_;
            M.live_frozen_ = true;
            M.room_warm_ = true;
            bool ran = true;
            try { M.eval(ids, std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 8)); }
            catch (const std::exception&) { ran = false; }
            M.live_frozen_ = frozen;
            M.room_warm_ = false;
            M.reset();
            M.reset_stats();
            M.reset_live_stats();
            { std::lock_guard<std::mutex> lk(M.extra_mu_); M.extra_counts_.clear(); }
            const int want = M.vram_short_mb_;
            if (!ran || want <= 0) {
                if (ran) {                                         // enough room: say so for the next loads
                    std::ofstream f(std::filesystem::u8path(o.vram_note), std::ios::app);
                    f << "ok " << key << "1\n";
                }
                return mm;
            }
            std::fprintf(stderr, "VRAM: loading again with %d MB kept free (once: it's remembered)\n", want);
            mm.reset();
            o.vram_reserve_mb = want;
            mm = load_once(path, o);
            mm->note_path_ = o.vram_note; mm->note_key_ = key;
            follow(*mm);
        }
        return mm;
    };
    const int used = m->place_.vram_reserve_mb;
    int need = std::max(need_of(*m), opt.vram_reserve_mb <= 0 ? floor_mb : 0);
    // (a VRAM limit: as a card of that size, see limit_like_card)
    const bool like_card = limit_like_card();
    const bool tight = m->place_.compute_gpu > 0 && need > used + 64 && (opt.vram_budget_mb <= 0 || like_card) && !std::getenv("TIERLM_VRAM_BYTES");
    // Keeping more free leaves fewer experts in VRAM, so each layer has more in RAM, and the two slots long prompts
    // stream them through (setup_stream) grow with the biggest layer's: about a 24th of what's given up (48 layers).
    if (tight && m->stream_.buf) need += (need - used) / 20;
    auto note = [&](int mb) {
        std::vector<std::string> keep;
        { std::ifstream f(std::filesystem::u8path(o.vram_note)); for (std::string line; std::getline(f, line); ) { if (!line.empty() && line.back() == '\r') line.pop_back(); if (line.compare(0, key.size(), key) != 0 && !line.empty()) keep.push_back(line); } }
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::u8path(o.vram_note).parent_path(), ec);
        std::ofstream f(std::filesystem::u8path(o.vram_note), std::ios::trunc);
        for (const auto& l : keep) f << l << "\n";
        f << key << std::max(mb, 512) << "\n";
    };
    // remember it: the most seen (no reload back and forth), unless far more was noted than is needed now (a newer
    // tierlm that needs less: the next load keeps less free)
    if (!o.vram_note.empty() && m->place_.compute_gpu > 0 && (need > o.vram_reserve_mb || (opt.vram_reserve_mb <= 0 && need + 256 < o.vram_reserve_mb)))
        note(need);
    m->note_path_ = o.vram_note; m->note_key_ = key;
    if (!tight) return warm(std::move(m));
    std::fprintf(stderr, "VRAM: this model needs %d MB free for the GPU's working memory and %d MB was kept; loading again "
                         "with %d MB kept, so replies don't slow down when VRAM runs out (once: it's remembered)\n", need, used, need);
    m.reset();
    o.vram_reserve_mb = need;
    m = load_once(path, o);
    // (what it needs with that much kept, if still more: for next time)
    if (!o.vram_note.empty() && m->place_.compute_gpu > 0 && need_of(*m) > need + 64) note(need_of(*m));
    m->note_path_ = o.vram_note; m->note_key_ = key;
    return warm(std::move(m));
}

// After a long prompt's step (the card waited for): how much of the card is still free. The GPU engine takes its own
// working memory as it goes (CUDA's memory pool, cuBLAS, graphs), beyond the compute buffers load measures, and for
// long prompts that grows with the batch; other programs take VRAM after the load too. Flash-Next at 256K with
// 4,096-token batches on an RTX 5090 needed about 5.75 GB kept free where load had noted 5.0 to 5.3. Short of it,
// Windows doesn't fail the allocation: it lends the card RAM over PCIe ("shared GPU memory"), and prompts read at 60
// to 220 tok/s instead of 2,000 (replies a little slower too). So when a long step leaves the card out of room, the
// least this kind of load needs is noted ("min <key>" in the note file, which load never keeps less than) and the
// server loads the model again when it's idle. Once per load, on a card of its own (built-in graphics share the
// system's memory: nothing to run out of), and never more than 2 GB above what load measured: beyond that it is
// other programs filling the card, and giving them the model's VRAM for good would cost more than it saves.
// TIERLM_ROOM_CHECK=0: off. TIERLM_ROOM_LOG=1: a line after every long step.
bool Model::room_others(int& others_mb) const {
    others_mb = 0;
    if (gpus_.empty()) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(gpus_[0]);
    const long long own = process_vram_bytes(ggml_backend_dev_description(dev));
    size_t fr = 0, tot = 0;
    ggml_backend_dev_memory(dev, &fr, &tot);
    if (own < 0 || tot == 0) return false;
    others_mb = (int)(((long long)tot - (long long)fr - own) / (1 << 20));
    return true;
}

void Model::room_start(int need_mb, bool lower_ok) {
    note_need_mb_ = need_mb;
    room_lower_ok_ = lower_ok;
    room_own_ok_ = false; room_others0_mb_ = 0; room_unfilled_mb_ = 0;
    static const bool off = std::getenv("TIERLM_ROOM_CHECK") && !std::strcmp(std::getenv("TIERLM_ROOM_CHECK"), "0");
    if (off || gpus_.empty() || integrated_gpu()) return;
    size_t fr = 0, tot = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(gpus_[0]), &fr, &tot);
    if (tot == 0) return;
    fr = (size_t)std::max<long long>(0, (long long)fr - ((long long)limit_hide_mb_ << 20) - (long long)kv_unmapped());   // (a VRAM limit: see limit_hide_mb_; context memory not mapped yet: kv_grow_)
    // free now = what the placement couldn't fill + what's kept free - the compute buffers already taken from it
    room_unfilled_mb_ = std::max(0, (int)(fr >> 20) - (place_.vram_reserve_mb - (int)(place_.compute_gpu >> 20)));
    room_own_ok_ = room_others(room_others0_mb_);
    if (room_own_ok_ && std::getenv("TIERLM_ROOM_LOG")) {
        long long bud = -1;
        const long long own = process_vram_bytes(ggml_backend_dev_description(ggml_backend_get_device(gpus_[0])), &bud);
        std::fprintf(stderr, "VRAM: %d MB of the card free after the load; other programs hold %d MB of it (this program %lld MB; "
                             "Windows' budget for it %lld MB)\n", (int)(fr >> 20), room_others0_mb_, own >> 20, bud >> 20);
    }
}

void Model::check_room(int n_tok) {
    if (gpus_.empty() || vram_short_mb_ > 0 || room_done_) return;
    static const bool off = std::getenv("TIERLM_ROOM_CHECK") && !std::strcmp(std::getenv("TIERLM_ROOM_CHECK"), "0");
    if (off || integrated_gpu()) { room_done_ = true; return; }
    size_t fr = 0, tot = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(gpus_[0]), &fr, &tot);
    if (tot == 0) { room_done_ = true; return; }
    const int real_free_mb = std::max(0, (int)(fr >> 20) - limit_hide_mb_ - (int)(kv_unmapped() >> 20));   // (a VRAM limit: the card as ending there; the context memory not mapped yet is spoken for, see kv_grow_)
    if (limit_mb_ > 0) tot = std::min(tot, (size_t)limit_mb_ << 20);
    // Other programs' VRAM isn't this model's working memory. What they took since the load (a browser's video, a game
    // started later, a second tierlm) is counted back in, so a card they filled is never noted as this model needing
    // more kept free: noted, it stayed for every later load, with them long closed (0.9.7: 3 of a 27B model's layers
    // left in RAM and replies about 30% slower from then on). Known where the system tells this program's own share
    // of the card from theirs (Windows); elsewhere nothing is counted back, as before. What they gave back since the
    // load is left out the same way below.
    // (asked only when it can matter: the card nearly full, a note that may come down, or every step logged)
    static const bool log_all = std::getenv("TIERLM_ROOM_LOG") != nullptr;
    int others_now = 0, others_since = 0, over_mb = 0;
    long long own_b = -1, budget_b = -1;
    const bool may_lower = room_lower_ok_ && !room_lowered_ && place_.vram_reserve_mb > note_need_mb_ + 32;
    if (room_own_ok_ && (log_all || may_lower || real_free_mb < 256) && room_others(others_now)) {
        others_since = others_now - room_others0_mb_;
        // Windows' budget for this program: the card less what the other programs hold, as Windows counts it. With
        // another program at work on the card it falls below what this one holds (an RTX 5090, a 27B model holding
        // 24.6 GB, a second tierlm's 12 GB model writing: 30.0 GB down to 17.5), and Windows moves this one's memory
        // off the card and back. That shows them too when they were already there as this model loaded, which the
        // change since the load can't. Alone, a program never holds more than its budget: the card has no more.
        own_b = process_vram_bytes(ggml_backend_dev_description(ggml_backend_get_device(gpus_[0])), &budget_b);
        if (own_b >= 0 && budget_b > 0) over_mb = (int)((own_b - budget_b) / (1 << 20));
    }
    // (their share moves by a few hundred MB on its own, a desktop's windows and a browser: under 512 MB it isn't
    // counted back, so a model that really outgrew its room is never excused by it; over the budget: from 1 GB)
    const int others_mb = others_since >= 512 ? others_since : over_mb >= 1024 ? over_mb : 0;
    const int free_mb = real_free_mb + others_mb;
    if (!room_told_ || log_all) {
        room_told_ = true;
        std::fprintf(stderr, "VRAM: %d MB of the %s free after a %d-token prompt step (%d MB kept free at load", real_free_mb,
                     limit_mb_ > 0 ? "VRAM limit" : "card", n_tok, place_.vram_reserve_mb);
        if (room_own_ok_ && (others_mb > 0 || log_all)) std::fprintf(stderr, "; other programs hold %d MB, %d more than at the load", others_now, others_since);
        if (room_own_ok_ && log_all && own_b >= 0)
            std::fprintf(stderr, "; this program %lld MB, Windows' budget for it %lld MB", own_b >> 20, budget_b >> 20);
        std::fprintf(stderr, ")\n");
    }
    // A "min" note that asks for more than this model uses: after a full-size prompt step, what's still free beyond
    // the VRAM the placement couldn't fill and 656 MB of margin (the 256 the step at load asks for, and the 400 more
    // a real session's image turns and wider checks took) was kept for nothing. The note comes down by that much for
    // the next load (never under what load itself measured), so a note other programs once inflated, or an older
    // tierlm that needed more, corrects itself. Once a load; the least it leaves is far above "short" (16 MB), so the
    // two never chase each other.
    if (room_lower_ok_ && !room_lowered_ && !note_path_.empty() &&
        place_.vram_reserve_mb > note_need_mb_ + 32 && n_tok >= std::min(batch_at(0), std::min(batch_, max_ctx_ / 2))) {
        const int spare = real_free_mb + others_since - room_unfilled_mb_ - 656;
        if (spare >= 256) {
            room_lowered_ = true;
            const int now = std::max(note_need_mb_, place_.vram_reserve_mb - spare);
            std::vector<std::string> keep;
            const std::string mk = "min " + note_key_;
            { std::ifstream f(std::filesystem::u8path(note_path_));
              for (std::string line; std::getline(f, line); ) { if (!line.empty() && line.back() == '\r') line.pop_back();
                                                                if (!line.empty() && line.compare(0, mk.size(), mk) != 0) keep.push_back(line); } }
            std::ofstream f(std::filesystem::u8path(note_path_), std::ios::trunc);
            for (const auto& l : keep) f << l << "\n";
            if (now > note_need_mb_ + 32) f << mk << now << "\n";
            std::fprintf(stderr, "VRAM: %d MB of the %d MB kept free went unused over a full %d-token prompt step; the next "
                                 "load of this model keeps %d MB free and puts more of it on the card\n",
                         spare + 656, place_.vram_reserve_mb, n_tok, now);
        }
    }
    // Out of room reads 0 (seen three times); a card that is merely full read 41 to 500 MB and ran at full speed. So
    // under 16 MB is short. The made-up step at load asks for more, 256 MB: a real session's image turns and wider
    // checks took up to 400 MB more than it. Between the two it only notes a little more for the next fresh load.
    const int spill = 16, tight = 256;
    if (free_mb >= (room_warm_ ? tight : spill)) {
        // The card is out of room all the same, through them. Nothing is noted, and the model isn't loaded again:
        // a load reads the card as free whatever another program holds (Windows moves the idle program's memory off
        // the card for the one at work), so it came back in the same layout 15 s later (measured, an RTX 5090: a 27B
        // model beside a second tierlm's 12 GB one). Said once a load.
        if (real_free_mb < spill && !room_others_told_) {
            room_others_told_ = true;
            if (others_since >= 512)
                std::fprintf(stderr, "VRAM: a %d-token prompt step left %d MB of the card free: other programs took %d MB of its "
                                     "memory since this model loaded. ", n_tok, real_free_mb, others_since);
            else
                std::fprintf(stderr, "VRAM: a %d-token prompt step left %d MB of the card free: other programs are using its "
                                     "memory (this model holds %lld MB, and Windows now gives this program %lld MB). ",
                             n_tok, real_free_mb, own_b >> 20, budget_b >> 20);
            std::fprintf(stderr, "While they work, Windows moves this model's memory off the card and back, and its replies "
                                 "and long prompts are slow until it is back. Nothing is changed or remembered: with them "
                                 "closed or idle the model has the card again\n");
        }
        return;
    }
    const int scratch = std::clamp((int)(tot >> 20) / 32, 192, 640);
    const int most = (int)(place_.compute_gpu >> 20) + scratch + 2048;
    auto note_min = [&](int mb) {
        if (note_path_.empty()) return;
        std::vector<std::string> keep;
        const std::string mk = "min " + note_key_;
        { std::ifstream f(std::filesystem::u8path(note_path_));
          for (std::string line; std::getline(f, line); ) { if (!line.empty() && line.back() == '\r') line.pop_back();
                                                            if (!line.empty() && line.compare(0, mk.size(), mk) != 0) keep.push_back(line); } }
        std::ofstream f(std::filesystem::u8path(note_path_), std::ios::trunc);
        for (const auto& l : keep) f << l << "\n";
        f << mk << mb << "\n";
    };
    if (free_mb >= spill) {                                        // (the step at load, tight: for the next fresh load)
        const int more = std::min(place_.vram_reserve_mb + (tight - free_mb) + 64, most);
        if (more > place_.vram_reserve_mb + 32) note_min(more);
        return;
    }
    const int want = std::min(place_.vram_reserve_mb + 896, most);  // (how far short isn't known: 0.9 GB did it at 256K)
    room_done_ = true;                                             // (either way: said once, acted on once)
    if (want < place_.vram_reserve_mb + 128) {
        std::fprintf(stderr, "VRAM: a %d-token prompt step left %d MB of the card free with %d MB kept for the GPU's working "
                             "memory: other programs are using the card's memory, and long prompts may be slow until they "
                             "are closed\n", n_tok, free_mb, place_.vram_reserve_mb);
        return;
    }
    vram_short_mb_ = want;
    if (limit_mb_ > 0)
        std::fprintf(stderr, "VRAM: a %d-token prompt step left %d MB of the VRAM limit free: the GPU's working memory outgrew "
                             "the %d MB kept for it and went over the limit; from now on loads keep %d MB free\n",
                     n_tok, free_mb, place_.vram_reserve_mb, want);
    else
    std::fprintf(stderr, "VRAM: a %d-token prompt step left %d MB of the card free: the GPU's working memory outgrew the %d MB "
                         "kept for it, and long prompts slow down several times while Windows lends the card RAM; from now "
                         "on loads keep %d MB free\n", n_tok, free_mb, place_.vram_reserve_mb, want);
    note_min(want);
}

// The GPU "auto" loads on: a dedicated GPU (the one with the most memory), then an integrated one. The same NVIDIA
// card can appear twice (CUDA and Vulkan); CUDA wins when the memory is about equal. (Backends loaded first.)
static ggml_backend_dev_t auto_gpu() {
    ggml_backend_dev_t dev = nullptr;
    size_t best = 0;
    auto is_cuda = [](ggml_backend_dev_t d) {
        ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
        return r && cuda_like(ggml_backend_reg_name(r));
    };
    const size_t slack = (size_t)512 << 20;
    for (enum ggml_backend_dev_type want : { GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU }) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) != want) continue;
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(d, &free, &total);
            const bool better = !dev || total > best + slack ||
                                (total + slack >= best && is_cuda(d) && !is_cuda(dev));
            if (better) { dev = d; best = total; }
        }
        if (dev) break;
    }
    return dev;
}
// The GPU engine a load will use ("CUDA", "Vulkan", ... or "" for the CPU), for the VRAM note's key: what one engine
// needs beyond the weights isn't what another does (on an RTX 5090, Qwen4 at 256K: CUDA 3,016 MB, Vulkan 1,602), and a
// note from one was read by the other.
static std::string engine_for(const std::string& device) {
    load_backends();
    ggml_backend_dev_t d = device == "cpu" ? nullptr : (device == "auto" || device == "gpu") ? auto_gpu() : ggml_backend_dev_by_name(device.c_str());
    if (!d || ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) return "";
    ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
    std::string n = r ? ggml_backend_reg_name(r) : "";
    return n.substr(0, n.find('['));
}

std::unique_ptr<Model> Model::load_once(const std::string& path, const LoadOptions& opt) {
    std::unique_ptr<Model> m(new Model());
    const std::string& device = opt.device;
    const int max_ctx = opt.max_ctx;
    m->batch_ = opt.batch > 0 ? std::min(opt.batch, 8192) : 256;

    // ---- pick the device ----
    load_backends();
    m->cpu_ = cpu_backend_init();
    if (!m->cpu_) throw std::runtime_error("failed to start the CPU backend");
    m->main_ = m->cpu_;
    if (device != "cpu") {
        ggml_backend_dev_t dev = nullptr;
        if (device == "auto" || device == "gpu") {
            dev = auto_gpu();
        } else {
            dev = ggml_backend_dev_by_name(device.c_str());   // a specific device, e.g. "Vulkan0" or "CUDA0"
            if (!dev) throw std::runtime_error("unknown device '" + device + "' (tierlm-devices lists them)");
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) dev = nullptr;
        }
        if (dev) {
            m->dev_ = dev;
            m->main_ = ggml_backend_dev_init(dev, nullptr);
            if (!m->main_) throw std::runtime_error(std::string("failed to start ") + ggml_backend_dev_name(dev));
            m->gpus_.push_back(m->main_);
            m->device_name_ = std::string(ggml_backend_dev_name(dev)) + " (" + ggml_backend_dev_description(dev) + ")";
            // More GPUs of the same kind (the same engine: CUDA, Vulkan...) become further VRAM tiers. Only the
            // same engine, so one card that shows up under both CUDA and Vulkan isn't counted twice.
            if (opt.multi_gpu && (device == "auto" || device == "gpu")) {
                auto family = [](ggml_backend_dev_t d) {
                    ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
                    std::string n = r ? ggml_backend_reg_name(r) : "";
                    return n.substr(0, n.find('['));             // RPC registries are named RPC[host:port]
                };
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t d = ggml_backend_dev_get(i);
                    if (d == dev || ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU || family(d) != family(dev)) continue;
                    ggml_backend* b = ggml_backend_dev_init(d, nullptr);
                    if (!b) { std::fprintf(stderr, "note: could not start %s; not using it\n", ggml_backend_dev_name(d)); continue; }
                    m->gpus_.push_back(b);
                    m->device_name_ += std::string(" + ") + ggml_backend_dev_name(d) + " (" + ggml_backend_dev_description(d) + ")";
                }
            }
        } else if (device == "gpu") {
            throw std::runtime_error("no GPU backend in this build (or no GPU found)");
        }
    }
    if (m->main_ == m->cpu_) {
        m->device_name_ = "CPU";
        m->dev_ = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    // Experts split between VRAM and RAM: the batch size from which the GPU does the RAM experts' work too (they are
    // copied over for the batch, every batch). ggml's own rule is 32 tokens. Measured on the RTX 5090 + Ryzen 9
    // 9950X3D with Flash-Next (28 GB of experts in RAM, the VRAM experts serving 45-80% of the picks), prompt
    // tokens/s with the CPU doing them against the GPU, batches of up to 1,024: 39 tokens 133-156 against 22-28,
    // 121 tokens 120-141 against 70, 285 tokens 367 against 182, 505 tokens 347-498 against 307, 772 tokens 305
    // against 386, 1,031 tokens 484 against 490. With the usual batches of 256, a 1,031-token prompt: 323-490 against
    // 154-168. So from 512 tokens on a 24 GB card or more (reached only with a bigger batch size set); elsewhere
    // (not measured yet) from 128, below which a copy of every RAM expert can't pay. TIERLM_COLD_OFFLOAD_MIN: another size.
    if (const char* e = std::getenv("TIERLM_COLD_OFFLOAD_MIN")) m->cold_offload_min_ = std::max(1, std::atoi(e));
    else if (m->main_ != m->cpu_) {
        size_t vfree = 0, vtotal = 0;
        m->device_memory(vfree, vtotal);
        m->cold_offload_min_ = vtotal >= ((size_t)23 << 30) && !m->integrated_gpu() ? 512 : 128;
    }

    // ---- read the headers: tensor shapes/types only, no data yet ----
    // A model may be split over several files; part 1 has the settings, every part has some tensors.
    const SplitInfo split = gguf_split_info(path);
    if (!split.missing.empty())
        throw std::runtime_error("this model has " + std::to_string(split.count) + " parts, but " + split.missing + " is missing");
    struct Source { int part; size_t offset; ggml_tensor* t; };
    std::vector<Source> sources;
    gguf_context* g = nullptr;                                     // part 1: the model's settings
    {
        std::vector<gguf_context*> gs;
        std::vector<ggml_context*> cs;
        auto cleanup = [&] { for (auto* x : gs) if (x && x != g) gguf_free(x); for (auto* c : cs) if (c) ggml_free(c); };
        size_t n_total = 0;
        for (const auto& p : split.paths) {
            ggml_context* c = nullptr;
            gguf_init_params params{ /*no_alloc=*/true, /*ctx=*/&c };
            gguf_context* gi = gguf_init_from_file(p.c_str(), params);
            if (!gi) { cleanup(); if (g) gguf_free(g); throw std::runtime_error("failed to load GGUF: " + p); }
            if (!g) g = gi;
            gs.push_back(gi); cs.push_back(c);
            n_total += (size_t)gguf_get_n_tensors(gi);
        }
        ggml_init_params wp{ (2 * n_total + 512) * ggml_tensor_overhead(), nullptr, /*no_alloc=*/true };   // + an MTP file or DFlash drafter, hot-expert parts
        m->wctx_ = ggml_init(wp);
        for (size_t pi = 0; pi < gs.size(); ++pi) {
            const size_t data_off = gguf_get_data_offset(gs[pi]);
            for (int64_t k = 0; k < gguf_get_n_tensors(gs[pi]); ++k) {
                const char* name = gguf_get_tensor_name(gs[pi], k);
                if (ggml_get_tensor(m->wctx_, name)) { cleanup(); gguf_free(g); throw std::runtime_error(std::string("tensor ") + name + " appears in two parts"); }
                ggml_tensor* t = ggml_dup_tensor(m->wctx_, ggml_get_tensor(cs[pi], name));
                ggml_set_name(t, name);
                sources.push_back({(int)pi, data_off + gguf_get_tensor_offset(gs[pi], k), t});
            }
        }
        cleanup();
    }
    // From here the settings file is freed however loading ends (an error anywhere below throws).
    std::unique_ptr<gguf_context, void (*)(gguf_context*)> g_owner(g, gguf_free);
    // (engine, see LoadOptions::bf16_q8) BF16 matrices of the plain products as Q8_0 from here on: their size, where
    // they go and what reads them all see Q8_0; the file's BF16 bytes are turned into it as they're read (bf16_conv).
    std::set<const ggml_tensor*> bf16_conv;
    {
        const char* e = std::getenv("TIERLM_BF16_Q8");
        const bool want = e ? std::strcmp(e, "0") != 0 : opt.bf16_q8;
        static const char* roles[] = { "attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv", "attn_gate", "attn_qkv_gate",
                                       "ssm_out", "ssm_beta_alpha", "ssm_in", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                                       "ffn_gate", "ffn_up", "ffn_down", "hc_attn_down_inject", "hc_ffn_down_inject", "hc_attn_up",
                                       "hc_ffn_up", "output_hc_down", "output_hc_up",
                                       // (files that keep them apart: the mixers' down and inject, DeltaNet's beta and alpha)
                                       "hc_attn_down", "hc_attn_inject", "hc_ffn_down", "hc_ffn_inject", "ssm_beta", "ssm_alpha" };
        size_t saved = 0;
        if (want) for (const Source& s : sources) {
            ggml_tensor* t = s.t;
            if (t->type != GGML_TYPE_BF16 || t->ne[2] != 1 || t->ne[3] != 1 || t->ne[1] < 2 || t->ne[0] % 32 != 0) continue;
            const std::string n = ggml_get_name(t);
            bool ok = n == "output.weight" || n == "output_hc_down.weight" || n == "output_hc_up.weight";
            if (!ok && n.compare(0, 4, "blk.") == 0) {
                const size_t d1 = n.find('.', 4), d2 = n.rfind('.');
                if (d1 != std::string::npos && d2 > d1 && n.compare(d2, std::string::npos, ".weight") == 0) {
                    const std::string role = n.substr(d1 + 1, d2 - d1 - 1);
                    for (const char* r : roles) if (role == r) { ok = true; break; }
                }
            }
            if (!ok) continue;
            const size_t before = ggml_nbytes(t);
            t->type = GGML_TYPE_Q8_0;
            t->nb[0] = ggml_type_size(GGML_TYPE_Q8_0);
            t->nb[1] = ggml_row_size(GGML_TYPE_Q8_0, t->ne[0]);
            for (int d = 2; d < GGML_MAX_DIMS; ++d) t->nb[d] = t->nb[d - 1] * t->ne[d - 1];
            saved += before - ggml_nbytes(t);
            bf16_conv.insert(t);
        }
        if (!bf16_conv.empty())
            std::fprintf(stderr, "weights: %zu BF16 matrices read as Q8_0 (%.2f GB less to read each word; bf16_q8)\n", bf16_conv.size(), saved / 1e9);
    }
    // a converted tensor's file bytes (BF16) into dst as Q8_0, rows spread over a few threads
    auto bf16_to_q8 = [](const ggml_tensor* t, const char* src, char* dst) {
        const int64_t n0 = t->ne[0], n1 = t->ne[1];
        const int nt = (int)std::max<int64_t>(1, std::min<int64_t>(8, n1 / 64));
        std::vector<std::thread> th;
        for (int w = 0; w < nt; ++w) th.emplace_back([=] {
            std::vector<float> f((size_t)n0 * 64);
            const int64_t r0 = n1 * w / nt, r1 = n1 * (w + 1) / nt;
            for (int64_t r = r0; r < r1; r += 64) {
                const int64_t nr = std::min<int64_t>(64, r1 - r);
                ggml_bf16_to_fp32_row((const ggml_bf16_t*)(src + (size_t)r * n0 * 2), f.data(), nr * n0);
                ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), dst + (size_t)r * ggml_row_size(GGML_TYPE_Q8_0, n0), 0, nr, n0, nullptr);
            }
        });
        for (auto& x : th) x.join();
    };

    auto str = [&](const char* k) -> std::string { int64_t id = gguf_find_key(g, k); return id < 0 ? "" : gg::str_val(g, id); };
    // A whole number per layer: the key holds a list (Nemotron), or one number for every layer; missing: zeros.
    auto per_layer = [&](const std::string& k, int n) -> std::vector<int> {
        std::vector<int> v((size_t)n, 0);
        const int64_t id = gguf_find_key(g, k.c_str());
        if (id < 0) return v;
        if (!gg::is_array(g, id)) { std::fill(v.begin(), v.end(), gg::clamp_int(gg::int_val(g, id))); return v; }
        const size_t cnt = gguf_get_arr_n(g, id);
        for (size_t i = 0; i < (size_t)n && i < cnt; ++i) v[i] = gg::clamp_int(gg::arr_int(g, id, i));
        return v;
    };
    // (a key that holds a list gives its largest entry)
    auto u32 = [&](const std::string& k, bool required) -> int {
        int64_t id = gguf_find_key(g, k.c_str());
        if (id < 0) { if (required) throw std::runtime_error("missing key " + k); return 0; }
        if (gguf_get_kv_type(g, id) == GGUF_TYPE_ARRAY) {
            int mx = 0;
            for (int v : per_layer(k, (int)std::min<size_t>(gguf_get_arr_n(g, id), 1 << 16))) mx = std::max(mx, v);
            return mx;
        }
        return gg::clamp_int(gg::int_val(g, id));
    };
    auto f32 = [&](const std::string& k, float def) -> float {
        int64_t id = gguf_find_key(g, k.c_str());
        return id < 0 ? def : (float)gg::num_val(g, id);
    };

    const std::string arch = str("general.architecture");
    if (!arch_supported(arch)) throw std::runtime_error("the " + arch + " architecture is not supported yet");
    // PrismML's Bonsai 2: weights stored rotated (a Hadamard transform, declared under prism.hadamard.*). Without the
    // matching transform on the way in, the model loads and writes gibberish, so it is refused until tierlm has it.
    for (int64_t i = 0; i < gguf_get_n_kv(g); ++i)
        if (std::strncmp(gguf_get_key(g, i), "prism.hadamard", 14) == 0) {
           
            throw std::runtime_error("Bonsai 2 (ternary weights stored in a rotated form) is not supported yet");
        }
    Hparams& hp = m->hp_;
    hp.arch          = arch;
    hp.n_layer       = u32(arch + ".block_count", true);
    hp.n_embd        = u32(arch + ".embedding_length", true);
    hp.n_head        = u32(arch + ".attention.head_count", true);
    hp.n_head_kv     = u32(arch + ".attention.head_count_kv", false);
    hp.head_dim      = u32(arch + ".attention.key_length", false);
    hp.n_rot         = u32(arch + ".rope.dimension_count", false);
    hp.n_ff          = u32(arch + ".feed_forward_length", false);
    hp.n_ff_exp      = u32(arch + ".expert_feed_forward_length", false);
    hp.n_expert      = u32(arch + ".expert_count", false);
    hp.n_expert_used = u32(arch + ".expert_used_count", false);
    hp.n_ctx         = u32(arch + ".context_length", false);
    hp.rope_base     = f32(arch + ".rope.freq_base", 10000.0f);
    hp.rms_eps       = f32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f);
    if (hp.n_head_kv == 0) hp.n_head_kv = hp.n_head;
    if (hp.head_dim == 0) hp.head_dim = hp.n_head > 0 ? hp.n_embd / hp.n_head : 0;
    if (hp.n_rot == 0) hp.n_rot = hp.head_dim;
    if (hp.n_ctx == 0) hp.n_ctx = 4096;
    if (hp.n_expert > 0 && hp.n_ff_exp == 0) hp.n_ff_exp = hp.n_ff;
    if (hp.n_expert > 0 && hp.n_expert_used == 0) throw std::runtime_error("missing key " + arch + ".expert_used_count");
    {   // A damaged or made-up file must be refused here, not crash later: sizes are allocated and divided by below.
        auto bad = [&](const char* what) { throw std::runtime_error(std::string("this file's settings don't make sense: ") + what); };
        if (hp.n_layer < 1 || hp.n_layer > 4096) bad("layer count");
        if (hp.n_embd < 1 || hp.n_embd > (1 << 20)) bad("width");
        if (hp.n_head < 1 || hp.n_head > (1 << 14) || hp.n_head_kv < 1 || hp.n_head_kv > (1 << 14)) bad("head count");
        if (hp.head_dim < 1 || hp.head_dim > (1 << 14) || hp.n_rot < 0 || hp.n_rot > (1 << 14)) bad("head size");
        if (hp.n_ff < 0 || hp.n_ff > (1 << 22) || hp.n_ff_exp < 0 || hp.n_ff_exp > (1 << 22)) bad("feed-forward size");
        if (hp.n_expert < 0 || hp.n_expert > (1 << 16) || hp.n_expert_used < 0 || hp.n_expert_used > std::max(hp.n_expert, 0)) bad("expert count");
        if (hp.n_ctx < 0 || hp.n_ctx > (1 << 28)) bad("context length");
        if (!std::isfinite(hp.rope_base) || hp.rope_base <= 0 || !std::isfinite(hp.rms_eps) || hp.rms_eps < 0) bad("rope or norm setting");
    }
    {   // RoPE scaling: "linear" stretches positions; Llama 3.1-style factors come as a rope_freqs tensor instead
        const std::string type = str((arch + ".rope.scaling.type").c_str());
        const float factor = f32(arch + ".rope.scaling.factor", 1.0f);
        if (type == "linear" && factor > 0) hp.rope_scale = 1.0f / factor;
        else if (type == "yarn" && factor > 1.0f) {
            // YaRN, exactly as Hugging Face computes it (transformers' _compute_yarn_parameters): each rotation
            // frequency is blended between its original value and value / factor along a ramp between two
            // "correction" dimensions; cos and sin are scaled by 0.1 ln(factor) + 1. ggml's own YaRN rounds the
            // ramp's ends to whole dimensions; gpt-oss is trained without that rounding ("truncate": false), so the
            // frequencies are computed here and given to ggml as per-dimension factors instead.
            const int dim = hp.n_rot > 0 ? hp.n_rot : (hp.head_dim > 0 ? hp.head_dim : hp.n_embd / hp.n_head);
            const double base = hp.rope_base, orig = u32(arch + ".rope.scaling.original_context_length", false);
            const double beta_fast = f32(arch + ".rope.scaling.yarn_beta_fast", 32.0f), beta_slow = f32(arch + ".rope.scaling.yarn_beta_slow", 1.0f);
            const bool truncate = arch != "gpt-oss";
            if (orig > 0 && dim > 0) {
                auto corr = [&](double rot) { return dim * std::log(orig / (rot * 2 * 3.14159265358979323846)) / (2 * std::log(base)); };
                double lo = corr(beta_fast), hi = corr(beta_slow);
                if (truncate) { lo = std::floor(lo); hi = std::ceil(hi); }
                lo = std::max(lo, 0.0); hi = std::min(hi, (double)dim - 1);
                if (lo == hi) hi += 0.001;
                hp.rope_ff.resize(dim / 2);
                for (int i = 0; i < dim / 2; ++i) {
                    const double ramp = std::min(1.0, std::max(0.0, (i - lo) / (hi - lo)));
                    const double e = 1.0 - ramp;                         // share of the original (extrapolated) frequency
                    hp.rope_ff[i] = (float)(1.0 / ((1.0 - e) / factor + e));
                }
                hp.rope_attn_factor = (float)(0.1 * std::log((double)factor) + 1.0);
            }
        }
        else if (!type.empty() && type != "none" && factor > 1.0f)
            std::fprintf(stderr, "warning: rope scaling '%s' is not supported yet; contexts beyond the original length will degrade\n", type.c_str());
    }
    // The variations
    hp.rope_neox     = arch != "llama";
    hp.qk_norm       = arch == "olmoe" ? Hparams::kFull : (arch == "qwen3" || arch == "qwen3moe" || arch == "flint") ? Hparams::kPerHead : Hparams::kNone;
    hp.qkv_bias      = arch == "qwen2" || arch == "gpt-oss";
    hp.expert_renorm = arch == "qwen3moe" || arch == "qwen35moe" || arch == "qwen3next" || arch == "qwen4exp" || arch == "llama";   // OLMoE doesn't renormalise
    hp.expert_scale  = f32(arch + ".expert_weights_scale", 0.0f);
    if (arch == "qwen3moe" || arch == "qwen35moe" || arch == "qwen3next" || arch == "qwen4exp" || arch == "flint") {
        int64_t id = gguf_find_key(g, (arch + ".expert_weights_norm").c_str());
        if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_BOOL) hp.expert_renorm = gguf_get_val_bool(g, id);
    }
    if (arch == "gpt-oss") {
        // Router: pick the top experts by score, then softmax over just those. Every other layer (the even ones,
        // from the first) attends only to the last n_swa tokens, unless the file lists the layers itself.
        hp.expert_softmax_first = false;
        hp.expert_renorm = false;
        hp.swiglu_oai = true;
        hp.n_swa = u32(arch + ".attention.sliding_window", false);
        hp.swa.assign(hp.n_layer, false);
        const int64_t pid = gguf_find_key(g, (arch + ".attention.sliding_window_pattern").c_str());
        if (pid >= 0 && gguf_get_kv_type(g, pid) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, pid) == GGUF_TYPE_BOOL) {
            const bool* d = (const bool*)gguf_get_arr_data(g, pid);
            for (int i = 0; i < hp.n_layer && i < (int)gguf_get_arr_n(g, pid); ++i) hp.swa[i] = d[i];
        } else {
            const int pattern = pid >= 0 ? (int)u32(arch + ".attention.sliding_window_pattern", false) : 2;
            for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = pattern <= 0 || i % pattern < pattern - 1;
        }
    }
    if (arch == "gemma3") {
        // Gemma 3: every sixth layer (5, 11, ...) attends to everything, the others to the last n_swa tokens (unless the
        // file lists the layers). The sliding ones rotate positions with base 10,000, the full ones with the file's base
        // and its linear scaling. Attention scale 1/sqrt(query_pre_attn_scalar), which Hugging Face's configs set to
        // the head size, except the 27B's (n_embd / n_head). The file's norm weights already include Gemma's + 1.
        hp.gemma = true;
        hp.rope_neox = true;
        hp.qk_norm = Hparams::kPerHead;
        hp.gelu_ffn = true;
        hp.embd_scale = std::sqrt((float)hp.n_embd);
        hp.rope_base_swa = f32(arch + ".rope.freq_base_swa", 10000.0f);
        hp.n_swa = u32(arch + ".attention.sliding_window", false);
        hp.swa.assign(hp.n_layer, false);
        const int64_t pid = gguf_find_key(g, (arch + ".attention.sliding_window_pattern").c_str());
        if (pid >= 0 && gguf_get_kv_type(g, pid) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, pid) == GGUF_TYPE_BOOL) {
            const bool* d = (const bool*)gguf_get_arr_data(g, pid);
            for (int i = 0; i < hp.n_layer && i < (int)gguf_get_arr_n(g, pid); ++i) hp.swa[i] = d[i];
        } else {
            const int pattern = pid >= 0 ? (int)u32(arch + ".attention.sliding_window_pattern", false) : 6;
            for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = pattern > 0 && (i + 1) % pattern != 0;
        }
        hp.kq_scale = f32(arch + ".attention.scale", 0.0f);
        if (hp.kq_scale <= 0) hp.kq_scale = 1.0f / std::sqrt((float)(hp.n_layer == 62 ? hp.n_embd / hp.n_head : hp.head_dim));
        hp.final_softcap = f32(arch + ".final_logit_softcapping", 0.0f);
        hp.attn_softcap = f32(arch + ".attn_logit_softcapping", 0.0f);
    }
    if (arch == "gemma4") {
        // Gemma 4 (text): see Hparams::gemma4. Unlike Gemma 3, the file's norm weights are used as they are.
        hp.gemma = hp.gemma4 = true;
        hp.rope_neox = true;
        hp.qk_norm = Hparams::kPerHead;
        hp.gelu_ffn = true;
        hp.embd_scale = std::sqrt((float)hp.n_embd);
        hp.kq_scale = 1.0f;
        hp.rope_base_swa = f32(arch + ".rope.freq_base_swa", 10000.0f);
        hp.n_swa = u32(arch + ".attention.sliding_window", false);
        hp.swa.assign(hp.n_layer, false);
        {
            const int64_t pid = gguf_find_key(g, (arch + ".attention.sliding_window_pattern").c_str());
            if (pid >= 0 && gguf_get_kv_type(g, pid) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, pid) == GGUF_TYPE_BOOL) {
                const bool* d = (const bool*)gguf_get_arr_data(g, pid);
                for (int i = 0; i < hp.n_layer && i < (int)gguf_get_arr_n(g, pid); ++i) hp.swa[i] = d[i];
            } else
                for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = (i + 1) % 6 != 0 && i != hp.n_layer - 1;   // (Hugging Face's default)
        }
        const int hd_full = (int)u32(arch + ".attention.key_length", true);
        const int hd_swa = gguf_find_key(g, (arch + ".attention.key_length_swa").c_str()) >= 0 ? (int)u32(arch + ".attention.key_length_swa", false) : hd_full;
        const int rot_full = gguf_find_key(g, (arch + ".rope.dimension_count").c_str()) >= 0 ? (int)u32(arch + ".rope.dimension_count", false) : hd_full;
        const int rot_swa = gguf_find_key(g, (arch + ".rope.dimension_count_swa").c_str()) >= 0 ? (int)u32(arch + ".rope.dimension_count_swa", false) : hd_swa;
        const std::vector<int> kvh = per_layer(arch + ".attention.head_count_kv", hp.n_layer);
        hp.hd_l.resize(hp.n_layer); hp.kvh_l.resize(hp.n_layer); hp.rot_l.resize(hp.n_layer);
        for (int i = 0; i < hp.n_layer; ++i) {
            hp.hd_l[i] = hp.swa[i] ? hd_swa : hd_full;
            hp.rot_l[i] = hp.swa[i] ? rot_swa : rot_full;
            hp.kvh_l[i] = kvh[i] > 0 ? kvh[i] : hp.n_head_kv;
        }
        hp.head_dim = std::max(hd_full, hd_swa);
        const int shared = (int)u32(arch + ".attention.shared_kv_layers", false);
        if (shared > 0) {
            hp.kv_from = hp.n_layer - shared;
            if (hp.kv_from < 2) throw std::runtime_error("Gemma 4: too many layers share an earlier one's cache");
        }
        hp.g4_ple = (int)u32(arch + ".embedding_length_per_layer_input", false);
        hp.final_softcap = f32(arch + ".final_logit_softcapping", 0.0f);
        hp.expert_renorm = true;                                  // (softmax over all, the top ones renormalised)
    }
    if (arch == "inkling2" || arch == "inkling2_loop") {
        // Inkling 2 (text): see Hparams::ink. Values as llama.cpp's converter writes them (convert_hf_to_gguf.py,
        // conversion/inkling2.py), checked against Hugging Face's Inkling2(Loop)ForCausalLM (tests/tiny_inkling2.py).
        auto bad = [&](const char* what) { throw std::runtime_error(std::string("this Inkling 2 file's settings don't make sense: ") + what); };
        hp.ink = true;
        hp.hybrid = true;                                         // (the convolutions' kept inputs can't be rewound: see truncate)
        hp.n_swa = u32(arch + ".attention.sliding_window", true);
        // Two layouts of a looped model. llama.cpp's converter writes arch "inkling2_loop": the layers once, and the
        // loop as loop.start / loop.end / loop.count. An earlier one, which Unsloth's files have (Inkling-2-Mini-UD-*),
        // is arch "inkling2" with num_loops: the settings that go by layer are written out visit by visit (the layers
        // before the loop, every pass over the loop's layers, the layers after), block_count counts the visits, and
        // the loop is loop.core_start / loop.core_end / num_loops. The tensors are stored once either way. Here the
        // visits are folded back onto the layers (a pass must repeat its layers' settings), and from then on the two
        // are one. (The mapping as Unsloth's llama.cpp reads that layout: unslothai/llama.cpp #395.)
        hp.ink_earlier = arch == "inkling2" && gguf_find_key(g, (arch + ".num_loops").c_str()) >= 0;
        const int n_visit = hp.n_layer;
        int v_lo = 0, v_hi = 0, v_extra = 0;
        if (hp.ink_earlier) {
            v_lo = u32(arch + ".loop.core_start", true);
            v_hi = u32(arch + ".loop.core_end", true);
            hp.loop_passes = u32(arch + ".num_loops", true);
            hp.ink_loop_rank = u32(arch + ".loop.gate_rank", true);
            if (v_lo < 1 || v_hi <= v_lo || hp.loop_passes < 2 || hp.loop_passes > 64 ||
                (int64_t)v_hi + (int64_t)(hp.loop_passes - 1) * (v_hi - v_lo) > n_visit) bad("loop");
            v_extra = (hp.loop_passes - 1) * (v_hi - v_lo);
            hp.loop_lo = v_lo; hp.loop_hi = v_hi;
            hp.n_layer = n_visit - v_extra;
        }
        auto layer_of = [&](int v) { return v < v_hi + v_extra ? (v < v_lo ? v : v_lo + (v - v_lo) % std::max(1, v_hi - v_lo)) : v - v_extra; };
        // a setting per visit -> per layer (every visit of a layer must say the same)
        auto folded = [&](const std::vector<int>& by_visit) {
            std::vector<int> by_layer((size_t)hp.n_layer, 0);
            std::vector<char> seen((size_t)hp.n_layer, 0);
            for (int v = 0; v < n_visit; ++v) {
                const int l = layer_of(v);
                if (seen[l] && by_layer[l] != by_visit[v]) bad("a pass of the loop differs from its layers");
                by_layer[l] = by_visit[v]; seen[l] = 1;
            }
            return by_layer;
        };
        const int64_t pid = gguf_find_key(g, (arch + ".attention.sliding_window_pattern").c_str());
        if (pid < 0 || gguf_get_kv_type(g, pid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, pid) != GGUF_TYPE_BOOL ||
            (int)gguf_get_arr_n(g, pid) != n_visit) bad("sliding-window pattern");
        const bool* sw = (const bool*)gguf_get_arr_data(g, pid);
        std::vector<int> sw_v((size_t)n_visit);
        for (int i = 0; i < n_visit; ++i) sw_v[i] = sw[i] ? 1 : 0;
        const std::vector<int> sw_l = folded(sw_v);
        hp.swa.assign(hp.n_layer, false);
        for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = sw_l[i] != 0;
        const int hd_full = (int)u32(arch + ".attention.key_length", true);
        const int hd_swa = gguf_find_key(g, (arch + ".attention.key_length_swa").c_str()) >= 0 ? (int)u32(arch + ".attention.key_length_swa", false) : hd_full;
        const std::vector<int> nh = folded(per_layer(arch + ".attention.head_count", n_visit));
        const std::vector<int> kvh = folded(per_layer(arch + ".attention.head_count_kv", n_visit));
        hp.hd_l.resize(hp.n_layer); hp.kvh_l.resize(hp.n_layer); hp.nh_l.resize(hp.n_layer);
        for (int i = 0; i < hp.n_layer; ++i) {
            hp.hd_l[i] = hp.swa[i] ? hd_swa : hd_full;
            hp.nh_l[i] = nh[i];
            hp.kvh_l[i] = kvh[i];
            if (nh[i] < 1 || kvh[i] < 1 || nh[i] % kvh[i] || nh[i] > (1 << 12)) bad("head counts");
        }
        if (hd_full < 1 || hd_full > 4096 || hd_swa < 1 || hd_swa > 4096) bad("head size");
        hp.head_dim = std::max(hd_full, hd_swa);
        hp.n_rot = 0;
        hp.rope_layer.assign(hp.n_layer, false);                  // no RoPE: the relative bias carries the positions
        hp.ink_conv = u32(arch + ".shortconv.l_cache", true);
        hp.ink_rel_dim = u32(arch + ".attention.relative_length", true);
        hp.ink_rel_extent = u32(arch + ".attention.relative_extent", true);
        hp.ink_res_block = u32(arch + ".attn_res.block_size", true);
        hp.ink_log_floor = u32(arch + ".attention.log_scale_floor", true);
        hp.ink_qk_clip = f32(arch + ".attention.qk_clip", 0.0f);
        hp.ink_rel_clip = f32(arch + ".attention.relative_clip", 0.0f);
        hp.ink_log_alpha = f32(arch + ".attention.log_scale_alpha", -1.0f);
        hp.situ_beta = f32(arch + ".activation.situ_beta", 0.0f);
        hp.situ_lbeta = f32(arch + ".activation.situ_linear_beta", 0.0f);
        hp.final_softcap = f32(arch + ".final_logit_softcapping", 0.0f);
        hp.expert_scale = f32(arch + ".expert_weights_scale", 1.0f);
        hp.expert_sigmoid = true;                                 // each expert scored on its own, chosen with a bias,
        hp.expert_softmax_first = true;                           // (no softmax over the chosen ones)
        hp.expert_renorm = true;                                  // the chosen weights sum to 1, then scaled
        hp.n_vocab_real = u32(arch + ".vocab_size_unpadded", false);
        if (arch == "inkling2_loop") {
            hp.loop_lo = u32(arch + ".loop.start", true);
            hp.loop_hi = u32(arch + ".loop.end", true);
            hp.loop_passes = u32(arch + ".loop.count", true);
            hp.ink_loop_rank = u32(arch + ".loop.gate_rank", true);
            const int64_t vid = gguf_find_key(g, (arch + ".loop.varying").c_str());
            if (vid >= 0 && gguf_get_kv_type(g, vid) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, vid))
                throw std::runtime_error("Inkling 2 with a varying number of loop passes is not supported yet");
        }
        if (hp.ink_conv < 2 || hp.ink_conv > 64 || hp.ink_rel_dim < 1 || hp.ink_rel_dim > 4096 || hp.ink_rel_extent < 1 ||
            hp.ink_rel_extent > (1 << 20) || hp.n_swa < 1 || hp.n_swa > (1 << 20) || hp.ink_res_block < 1 || hp.ink_log_floor < 1)
            bad("convolution, relative bias or block sizes");
        for (float v : {hp.ink_qk_clip, hp.ink_rel_clip, hp.situ_beta, hp.situ_lbeta, hp.rms_eps})
            if (!std::isfinite(v) || v <= 0) bad("clip, softcap or norm settings");
        if (!std::isfinite(hp.ink_log_alpha) || hp.ink_log_alpha < 0) bad("logarithmic scale");
        if (hp.loop_passes > 1 || arch == "inkling2_loop" || hp.ink_earlier) {
            const int lo = hp.loop_lo, hi = hp.loop_hi, B = hp.ink_res_block;
            if (lo < 1 || hi <= lo || hi > hp.n_layer || lo % B || hi % B ||
                hp.loop_passes < 1 || hp.loop_passes > 64 || hp.ink_loop_rank < 1) bad("loop");
        }
    }
    if (arch == "flint") {
        // Flint (Recursive): experts scored by a sigmoid, the top ones' scores renormalised; the first layers dense;
        // sliding-window layers (with attention sinks, as gpt-oss) and full-attention layers, and only the sliding
        // ones rotate positions: the full-attention layers use none.
        hp.expert_sigmoid = true;
        if (gguf_find_key(g, (arch + ".expert_gating_func").c_str()) >= 0 && u32(arch + ".expert_gating_func", false) == 1)
            hp.expert_sigmoid = false;                                // (1 = softmax)
        hp.n_dense_lead = (int)u32(arch + ".leading_dense_block_count", false);
        hp.n_swa = u32(arch + ".attention.sliding_window", false);
        auto bools = [&](const std::string& key, std::vector<bool>& out) {
            const int64_t id = gguf_find_key(g, key.c_str());
            if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, id) != GGUF_TYPE_BOOL) return false;
            const bool* d = (const bool*)gguf_get_arr_data(g, id);
            out.assign(hp.n_layer, false);
            for (int i = 0; i < hp.n_layer && i < (int)gguf_get_arr_n(g, id); ++i) out[i] = d[i];
            return true;
        };
        if (!bools(arch + ".attention.sliding_window_pattern", hp.swa)) {   // Hugging Face's default layout
            hp.swa.assign(hp.n_layer, false);
            for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = !(i < 2 || i % 4 == 1 || i == hp.n_layer - 1);
        }
        if (!bools(arch + ".attention.rope_pattern", hp.rope_layer)) hp.rope_layer = hp.swa;
        if (hp.n_swa <= 0) hp.swa.assign(hp.n_layer, false);
    }
    // DeepSeek V2/V3, Kimi K2.x, Moonlight: multi-head latent attention (see Hparams::mla) and DeepSeek's experts.
    // The per-head key/value expansion is stored three ways in GGUF files: one attn_kv_b tensor ([kv_lora,
    // n_head*(nope+v_dim)], as Hugging Face has it), or attn_k_b and attn_v_b, either already in the layout used here
    // or transposed. Sizes come from the tensors themselves, which can't disagree with the data; whatever isn't in
    // the layout used here is rearranged once at load (mla_derive below).
    struct MlaDerive { int layer; ggml_tensor *kv = nullptr, *k = nullptr, *v = nullptr; bool k_t = false, v_t = false; ggml_tensor *kb = nullptr, *vb = nullptr; };
    std::vector<MlaDerive> mla_derive;
    std::set<const ggml_tensor*> skip_load;                        // in the file but not loaded (rearranged instead)
    // Inkling 2 (lean): weights that read the same input, or that are applied together, packed into one tensor at load,
    // so one GPU step does what several did (a token is thousands of small steps: see ink_layers). Only parts of one
    // type and row length; their bytes one after the other, as in the file. The parts aren't loaded: from then on they
    // are views of the pack (bound below), so nothing is stored twice.
    struct InkPack { ggml_tensor* t; std::vector<ggml_tensor*> parts; };
    std::vector<InkPack> ink_packs;
    if (hp.ink && std::getenv("TIERLM_INK_PLAIN") == nullptr && std::getenv("TIERLM_INK_NOPACK") == nullptr) {
        auto get = [&](const std::string& n) { return ggml_get_tensor(m->wctx_, n.c_str()); };
        // parts: each [ne0, rows] (or [ne0]); slices > 1: a 3-d pack of that many equal slices
        auto pack = [&](const std::string& name, const std::vector<ggml_tensor*>& parts, int64_t slices) {
            int64_t rows = 0;
            for (ggml_tensor* t : parts) {
                if (!t || t->type != parts[0]->type || t->ne[0] != parts[0]->ne[0] || t->ne[2] != 1 || t->ne[3] != 1 || skip_load.count(t)) return;
                rows += t->ne[1];
            }
            if (rows % slices) return;
            ggml_tensor* t = slices > 1 ? ggml_new_tensor_3d(m->wctx_, parts[0]->type, parts[0]->ne[0], rows / slices, slices)
                                        : ggml_new_tensor_2d(m->wctx_, parts[0]->type, parts[0]->ne[0], rows);
            ggml_set_name(t, name.c_str());
            for (ggml_tensor* p : parts) skip_load.insert(p);
            ink_packs.push_back({t, parts});
        };
        for (int i = 0; i < hp.n_layer; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            std::vector<ggml_tensor*> qx = {get(b + "attn_q.weight"), get(b + "attn_rel.weight"), get(b + "attn_gate.weight")};
            if (hp.swa[i]) { qx.push_back(get(b + "attn_k.weight")); qx.push_back(get(b + "attn_v.weight")); }
            pack(b + "attn_qx.tierlm", qx, 1);
            if (!hp.swa[i]) pack(b + "attn_qkv_norm.tierlm", {get(b + "attn_q_inp_norm.weight"), get(b + "attn_k_inp_norm.weight"),
                                                               get(b + "attn_v_inp_norm.weight")}, 1);
            if (hp.loop_passes > 1 && i >= hp.loop_lo && i < hp.loop_hi) {
                const char* site[4] = {"q", "k", "v", "ffn"};
                const char* site_e[4] = {"attn", "k", "v", "mlp"};
                std::vector<ggml_tensor*> down, gf;
                for (int k = 0; k < 4; ++k) {
                    const std::string p = hp.ink_earlier ? b + "loop_" + site_e[k] + "_" : b + "loop_" + site[k] + "_ctrl_";
                    down.push_back(get(p + "down.weight"));
                    gf.push_back(get(p + "gain.weight")); gf.push_back(get(p + "forget.weight"));
                }
                pack(b + "loop_down.tierlm", down, 4);
                pack(b + "loop_gain_forget.tierlm", gf, 4);
            }
        }
    }
    if (arch == "deepseek2") {
        hp.mla = true;
        hp.rope_neox = false;                                     // rotated in adjacent pairs (Hugging Face's "interleave")
        hp.q_lora  = (int)u32(arch + ".attention.q_lora_rank", false);
        hp.kv_lora = (int)u32(arch + ".attention.kv_lora_rank", true);
        hp.n_rot   = (int)u32(arch + ".rope.dimension_count", true);
        const int kl = gguf_find_key(g, (arch + ".attention.key_length_mla").c_str()) >= 0 ? (int)u32(arch + ".attention.key_length_mla", false) : (int)u32(arch + ".attention.key_length", false);
        const int vl = gguf_find_key(g, (arch + ".attention.value_length_mla").c_str()) >= 0 ? (int)u32(arch + ".attention.value_length_mla", false) : (int)u32(arch + ".attention.value_length", false);
        hp.nope = kl - hp.n_rot; hp.v_dim = vl;
        const int H = hp.n_head, R = hp.kv_lora;
        for (int il = 0; il < hp.n_layer; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            MlaDerive d; d.layer = il;
            d.kv = ggml_get_tensor(m->wctx_, (b + "attn_kv_b.weight").c_str());
            d.k  = ggml_get_tensor(m->wctx_, (b + "attn_k_b.weight").c_str());
            d.v  = ggml_get_tensor(m->wctx_, (b + "attn_v_b.weight").c_str());
            if (d.k && d.v) {
                const int64_t kn = ggml_nelements(d.k), vn = ggml_nelements(d.v);
                if (kn % ((int64_t)H * R) || vn % ((int64_t)H * R)) throw std::runtime_error("unexpected attn_k_b/attn_v_b sizes in " + b);
                hp.nope = (int)(kn / ((int64_t)H * R)); hp.v_dim = (int)(vn / ((int64_t)H * R));
                d.k_t = d.k->ne[0] != hp.nope;                     // stored with kv_lora first: rearrange
                d.v_t = d.v->ne[0] != R;
                if (d.kv) skip_load.insert(d.kv);                  // (both kinds in one file: the split ones are used)
                if (!d.k_t && !d.v_t) continue;                    // used as they are
            } else if (d.kv) {
                if (d.kv->ne[0] != R || d.kv->ne[1] % H) throw std::runtime_error("unexpected attn_kv_b shape in " + b);
                if (hp.nope <= 0 || hp.v_dim <= 0 || d.kv->ne[1] / H != hp.nope + hp.v_dim) {   // trust the tensor over the keys
                    const int per = (int)(d.kv->ne[1] / H);
                    if (hp.v_dim > 0 && per > hp.v_dim) hp.nope = per - hp.v_dim; else throw std::runtime_error("can't tell this model's key and value sizes apart");
                }
                d.k = d.v = nullptr;
            } else throw std::runtime_error("missing attn_kv_b (or attn_k_b and attn_v_b) in " + b);
            // rearranged copies, kept in f32 when the file is f32 (the tests) and f16 otherwise
            const ggml_type src_t = (d.kv ? d.kv : d.k)->type, ty = src_t == GGML_TYPE_F32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
            if (d.kv || d.k_t) { d.kb = ggml_new_tensor_3d(m->wctx_, ty, hp.nope, R, H); ggml_set_name(d.kb, (b + "attn_k_b.tierlm").c_str()); }
            if (d.kv || d.v_t) { d.vb = ggml_new_tensor_3d(m->wctx_, ty, R, hp.v_dim, H); ggml_set_name(d.vb, (b + "attn_v_b.tierlm").c_str()); }
            if (d.kv) skip_load.insert(d.kv);
            if (d.k_t) skip_load.insert(d.k);
            if (d.v_t) skip_load.insert(d.v);
            mla_derive.push_back(d);
        }
        hp.head_dim  = R + hp.n_rot;                               // the cache: one compressed vector per token...
        hp.n_head_kv = 1;                                          // ...shared by every head
        // Scale: 1/sqrt of the real per-head key size, times YaRN's mscale squared when the context is extended
        // (Hugging Face's yarn_get_mscale(factor, mscale_all_dim); the file keeps 0.1 * mscale_all_dim as
        // yarn_log_multiplier). cos/sin stay unscaled: DeepSeek's mscale and mscale_all_dim are equal.
        float mscale = 1.0f;
        const float factor = f32(arch + ".rope.scaling.factor", 1.0f);
        if (str((arch + ".rope.scaling.type").c_str()) == "yarn" && factor > 1.0f)
            mscale = 1.0f + f32(arch + ".rope.scaling.yarn_log_multiplier", 0.1f) * std::log(factor);
        hp.kq_scale = mscale * mscale / std::sqrt((float)(hp.nope + hp.n_rot));
        hp.rope_attn_factor = 1.0f;
        // experts: the first layers dense; a shared expert; softmax (V2) or sigmoid with a bias for choosing (V3)
        hp.n_dense_lead  = (int)u32(arch + ".leading_dense_block_count", false);
        hp.expert_sigmoid = gguf_find_key(g, (arch + ".expert_gating_func").c_str()) >= 0 && u32(arch + ".expert_gating_func", false) == 2;
        {
            const int64_t id = gguf_find_key(g, (arch + ".expert_weights_norm").c_str());
            hp.expert_renorm = id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, id);
        }
        hp.n_group    = (int)u32(arch + ".expert_group_count", false);
        hp.topk_group = (int)u32(arch + ".expert_group_used_count", false);
        hp.group_sum2 = hp.expert_sigmoid;
        if (hp.n_group <= 1 || hp.topk_group <= 0 || hp.topk_group >= hp.n_group || hp.n_expert % std::max(1, hp.n_group)) hp.n_group = hp.topk_group = 0;
    }
    if (arch == "deepseek4") {
        // DeepSeek V4 (see Hparams::dsv4). The file's YaRN is the compressed layers' (their own base); the
        // sliding-window-only layers rotate plainly with rope.freq_base, as Hugging Face's DeepseekV4Config sets it.
        hp.dsv4 = true;
        hp.rope_neox = false;                                     // interleaved pairs
        hp.rope_ff.clear(); hp.rope_attn_factor = 1.0f; hp.rope_scale = 1.0f;
        hp.n_head_kv = 1;
        hp.q_lora   = (int)u32(arch + ".attention.q_lora_rank", true);
        hp.d4_win   = (int)u32(arch + ".attention.sliding_window", true);
        hp.d4_og    = (int)u32(arch + ".attention.output_group_count", true);
        hp.d4_ol    = (int)u32(arch + ".attention.output_lora_rank", true);
        hp.d4_ih    = (int)u32(arch + ".attention.indexer.head_count", false);
        hp.d4_id    = (int)u32(arch + ".attention.indexer.key_length", false);
        hp.d4_itopk = (int)u32(arch + ".attention.indexer.top_k", false);
        hp.d4_hc    = (int)u32(arch + ".hyper_connection.count", true);
        hp.d4_hc_iters = std::max(1, (int)u32(arch + ".hyper_connection.sinkhorn_iterations", false));
        hp.d4_hc_eps = f32(arch + ".hyper_connection.epsilon", 1e-6f);
        hp.d4_hash  = (int)u32(arch + ".hash_layer_count", false);
        hp.d4_cbase = f32(arch + ".attention.compress_rope_freq_base", 160000.0f);
        hp.d4_ratio = per_layer(arch + ".attention.compress_ratios", hp.n_layer);
        auto floats = [&](const std::string& k, float def) {
            std::vector<float> v((size_t)hp.n_layer, def);
            const int64_t id = gguf_find_key(g, k.c_str());
            if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, id) == GGUF_TYPE_FLOAT32) {
                const float* d = (const float*)gguf_get_arr_data(g, id);
                for (int i = 0; i < hp.n_layer && i < (int)gguf_get_arr_n(g, id); ++i) v[i] = d[i];
            } else if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT32) std::fill(v.begin(), v.end(), gguf_get_val_f32(g, id));
            return v;
        };
        hp.d4_clamp = floats(arch + ".swiglu_clamp_exp", 0.0f);
        hp.d4_clamp_s = floats(arch + ".swiglu_clamp_shexp", 0.0f);
        {
            const int64_t id = gguf_find_key(g, (arch + ".expert_weights_norm").c_str());
            hp.expert_renorm = id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, id);
        }
        hp.expert_softmax_first = true;                           // (the scores below are what's picked and weighted)
        if (u32(arch + ".expert_gating_func", false) != 4) throw std::runtime_error("this DeepSeek V4 file's expert scoring isn't known (expected sqrt-softplus)");
        // the compressed layers' YaRN, as Hugging Face computes it (truncated ramp ends), as frequency factors
        const float factor = f32(arch + ".rope.scaling.factor", 1.0f);
        const double orig = u32(arch + ".rope.scaling.original_context_length", false);
        if (str((arch + ".rope.scaling.type").c_str()) == "yarn" && factor > 1.0f && orig > 0) {
            const int dim = hp.n_rot;
            const double base = hp.d4_cbase;
            const double bf = f32(arch + ".rope.scaling.yarn_beta_fast", 32.0f), bs = f32(arch + ".rope.scaling.yarn_beta_slow", 1.0f);
            auto corr = [&](double rot) { return dim * std::log(orig / (rot * 2 * 3.14159265358979323846)) / (2 * std::log(base)); };
            double lo = std::max(std::floor(corr(bf)), 0.0), hi = std::min(std::ceil(corr(bs)), (double)dim - 1);
            if (lo == hi) hi += 0.001;
            hp.d4_rope_ff.resize(dim / 2);
            for (int i = 0; i < dim / 2; ++i) {
                const double e = 1.0 - std::min(1.0, std::max(0.0, (i - lo) / (hi - lo)));
                hp.d4_rope_ff[i] = (float)(1.0 / ((1.0 - e) / factor + e));
            }
        }
    }
    // Qwen3.8 Flash-Next: Qwen3.5's DeltaNet and gated-attention layers and experts, plus hyper-connections, the
    // per-layer n-gram embedding and sparse attention (see Hparams::hc, ple_layer, qsa_budget).
    if (arch == "qwen4exp") {
        hp.hc = (int)u32(arch + ".hyper_connection.count", true);
        hp.ple_layer.assign(hp.n_layer, false);
        const int64_t pid = gguf_find_key(g, (arch + ".ple.layers").c_str());
        if (pid >= 0 && gg::is_array(g, pid))
            for (size_t i = 0; i < gguf_get_arr_n(g, pid); ++i) {
                const int64_t l = gg::arr_int(g, pid, i);
                if (l >= 0 && l < hp.n_layer) hp.ple_layer[l] = true;
            }
        if (hp.any_ple()) {
            auto u64s = [&](const std::string& k) {
                std::vector<int64_t> v;
                const int64_t id = gguf_find_key(g, k.c_str());
                if (id < 0 || !gg::is_array(g, id)) return v;
                for (size_t i = 0; i < gguf_get_arr_n(g, id); ++i) v.push_back(gg::arr_int(g, id, i));
                return v;
            };
            const int ngram = (int)u32(arch + ".ple.ngram_size", true), hpn = (int)u32(arch + ".ple.heads_per_ngram", true);
            const int32_t eos = (int32_t)u32(arch + ".ple.eos_token_id", true);
            auto mult = u64s(arch + ".ple.layer_multipliers"), size = u64s(arch + ".ple.head_vocab_sizes"), off = u64s(arch + ".ple.head_offsets");
            if ((int)mult.size() != ngram || (int)size.size() != (ngram - 1) * hpn || size.size() != off.size()) {
                throw std::runtime_error("this Flash-Next file's n-gram settings are incomplete");
            }
            hp.ngram.set(ngram, hpn, eos, mult, size, off);
            hp.ple_dim = (int)u32(arch + ".embedding_length_per_layer_input", true);
            hp.ple_kernel = (int)u32(arch + ".ple.conv_kernel", false);
            if (hp.ple_kernel <= 0) hp.ple_kernel = 4;
        }
        hp.qsa_budget = (int)u32(arch + ".attention.indexer.top_k", false);
        hp.qsa_heads  = (int)u32(arch + ".attention.indexer.head_count", false);
        hp.qsa_dim    = (int)u32(arch + ".attention.indexer.key_length", false);
        hp.qsa_ratio.assign(hp.n_layer, 0);
        if (const int64_t rid = gguf_find_key(g, (arch + ".attention.compress_ratios").c_str()); rid >= 0 && gg::is_array(g, rid))
            for (int i = 0; i < hp.n_layer && i < (int)gguf_get_arr_n(g, rid); ++i) hp.qsa_ratio[i] = gg::clamp_int(gg::arr_int(g, rid, i));
        if (gguf_find_key(g, (arch + ".ple.image_token_id").c_str()) >= 0) hp.ple_image_tok = (int32_t)u32(arch + ".ple.image_token_id", false);
    }
    if (arch == "nemotron_h_moe") {
        // Which block is which isn't written down: a block with no key/value heads and no feed-forward width is a
        // Mamba-2 mixer, one with heads is attention, the rest are experts.
        hp.mamba = hp.hybrid = true;
        const std::vector<int> kvh = per_layer(arch + ".attention.head_count_kv", hp.n_layer);
        const std::vector<int> ff = per_layer(arch + ".feed_forward_length", hp.n_layer);
        hp.n_expert_used_l = per_layer(arch + ".expert_used_count", hp.n_layer);
        hp.block.assign(hp.n_layer, Hparams::kFfn);
        hp.recurrent.assign(hp.n_layer, false);
        hp.n_expert_l.assign(hp.n_layer, 0);
        for (int i = 0; i < hp.n_layer; ++i) {
            if (kvh[i] > 0) { hp.block[i] = Hparams::kAttn; if (kvh[i] != hp.n_head_kv) throw std::runtime_error("attention blocks with different head counts are not supported yet"); }
            else if (ff[i] == 0) { hp.block[i] = Hparams::kMamba; hp.recurrent[i] = true; }
            else {
                const ggml_tensor* r = ggml_get_tensor(m->wctx_, ("blk." + std::to_string(i) + ".ffn_gate_inp.weight").c_str());
                if (!r) throw std::runtime_error("Nemotron blocks without experts are not supported yet");
                hp.n_expert_l[i] = (int)r->ne[1];
                if (hp.n_expert_used_l[i] <= 0 || hp.n_expert_used_l[i] > hp.n_expert_l[i]) throw std::runtime_error("unexpected experts-per-token count");
            }
        }
        hp.ssm_conv = u32(arch + ".ssm.conv_kernel", true);
        hp.m_state  = u32(arch + ".ssm.state_size", true);
        hp.m_groups = u32(arch + ".ssm.group_count", true);
        hp.m_inner  = u32(arch + ".ssm.inner_size", true);
        hp.m_heads  = u32(arch + ".ssm.time_step_rank", true);
        if (hp.m_heads <= 0 || hp.m_groups <= 0 || hp.m_inner % hp.m_heads || hp.m_heads % hp.m_groups || hp.m_inner % hp.m_groups) {
            throw std::runtime_error("unexpected Mamba sizes");
        }
        hp.latent = u32(arch + ".moe_latent_size", false);
        hp.rope_layer.assign(hp.n_layer, false);                  // no position encoding: the Mamba blocks carry the order
        hp.expert_sigmoid = true;                                 // each expert scored on its own, chosen with a bias,
        hp.expert_softmax_first = true;                           // (no softmax over the chosen ones)
        hp.expert_relu2 = true;
        const int64_t id = gguf_find_key(g, (arch + ".expert_weights_norm").c_str());
        hp.expert_renorm = id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, id);
    }
    if (arch == "nemochonk") {
        // Which block is which isn't written down either: a block with a key/value head is sparse MQA, the rest GDP; a
        // feed-forward width makes a dense part, an expert width experts, neither none (see Hparams::nemochonk). As
        // llama.cpp's converter writes the file: the streams' read and write weights already through their sigmoids
        // (and the write's 2x), each retention as a diagonal matrix, ssm_a = -exp(A_log), and each GDP key, value
        // and strength laid out update by update (all heads of the first, then the second...).
        hp.nemochonk = hp.hybrid = true;
        const std::vector<int> kvh = per_layer(arch + ".attention.head_count_kv", hp.n_layer);
        const std::vector<int> ff = per_layer(arch + ".feed_forward_length", hp.n_layer);
        const std::vector<int> fe = per_layer(arch + ".expert_feed_forward_length", hp.n_layer);
        hp.nc_streams = u32(arch + ".hyper_connection.count", true);
        hp.nc_ih   = u32(arch + ".attention.indexer.head_count", true);
        hp.nc_id   = u32(arch + ".attention.indexer.key_length", true);
        hp.nc_topk = u32(arch + ".attention.indexer.top_k", true);
        hp.ln_eps  = f32(arch + ".attention.layer_norm_epsilon", 1e-6f);
        hp.relu2_clamp = 16.0f;                                   // (the converter takes no other)
        hp.ssm_conv    = u32(arch + ".ssm.conv_kernel", true);
        hp.ssm_state   = u32(arch + ".ssm.state_size", true);
        hp.ssm_k_heads = u32(arch + ".ssm.group_count", true);
        hp.ssm_v_heads = u32(arch + ".ssm.time_step_rank", true);
        const int inner = u32(arch + ".ssm.inner_size", true);
        if (hp.nc_streams < 1 || hp.nc_streams > 8 || hp.ssm_k_heads <= 0 || hp.ssm_v_heads != hp.ssm_k_heads ||
            inner % hp.ssm_v_heads || hp.nc_ih <= 0 || hp.nc_id <= 0 || hp.nc_topk <= 0)
            throw std::runtime_error("unexpected NemoChonk sizes");
        hp.gdp_vdim = inner / hp.ssm_v_heads;
        if (hp.gdp_vdim > hp.ssm_state) throw std::runtime_error("NemoChonk values wider than its keys are not supported yet");
        hp.recurrent.assign(hp.n_layer, false);
        hp.nc_ffn.assign(hp.n_layer, 0);
        hp.hd_l.assign(hp.n_layer, 0);
        hp.rope_layer.assign(hp.n_layer, false);                  // no positions (the GDP blocks carry the order)
        for (int i = 0; i < hp.n_layer; ++i) {
            if (kvh[i] > 1) throw std::runtime_error("NemoChonk attention with more than one key/value head is not supported yet");
            hp.recurrent[i] = kvh[i] == 0;
            if (kvh[i]) hp.hd_l[i] = hp.head_dim + hp.nc_id;     // (a cache row: the key, then the indexer's key)
            hp.nc_ffn[i] = ff[i] > 0 ? '-' : fe[i] > 0 ? 'E' : 0;
            if (hp.recurrent[i] && hp.gdp_updates == 1) {         // updates a token: from the first GDP block's keys
                const ggml_tensor* k = ggml_get_tensor(m->wctx_, ("blk." + std::to_string(i) + ".attn_k.weight").c_str());
                const int64_t per = (int64_t)hp.ssm_k_heads * hp.ssm_state;
                if (!k || k->ne[1] % per) throw std::runtime_error("NemoChonk: unexpected GDP key projection");
                hp.gdp_updates = (int)(k->ne[1] / per);
            }
        }
        hp.latent = u32(arch + ".moe_latent_size", false);
        hp.expert_sigmoid = true;                                 // each expert scored on its own, chosen with a bias,
        hp.expert_softmax_first = true;                           // (no softmax over the chosen ones)
        hp.expert_relu2 = true;
        const int64_t id = gguf_find_key(g, (arch + ".expert_weights_norm").c_str());
        hp.expert_renorm = id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, id);
        if (const int64_t bs = gguf_find_key(g, (arch + ".router_bias_space").c_str());
            bs >= 0 && gguf_get_kv_type(g, bs) == GGUF_TYPE_STRING && std::string(gguf_get_val_str(g, bs)) != "score")
            throw std::runtime_error("NemoChonk routers with their bias on the logits are not supported yet");
    }
    if (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next" || arch == "qwen4exp" || arch == "sensenova_loop") {
        hp.hybrid = true;
        hp.gated_attn = true;
        // Qwen3-Next (Qwen3-Coder-Next) files keep the linear-attention value heads grouped by key head, as
        // Hugging Face stores them; Qwen3.5's converter reorders them so ggml can broadcast the key heads.
        hp.v_grouped = arch == "qwen3next";
        // Qwen3.8 Flash-Next gates DeltaNet's output with sigmoid(z), where Qwen3.5 uses silu(z). The file doesn't say:
        // it is the released model's output_gate_type ("sigmoid"; Hugging Face's code defaults to silu when unset).
        hp.dn_sigmoid_gate = arch == "qwen4exp";
        hp.qk_norm = Hparams::kPerHead;
        // Multi-token-prediction (MTP) draft blocks are stored after the real layers. They only run for
        // speculative decoding (LoadOptions::mtp), and then only the first one.
        hp.n_nextn   = u32(arch + ".nextn_predict_layers", false);
        hp.n_layer  -= hp.n_nextn;
        // SenseNova-Loop: a Qwen3.5 whose layers [loop.start, loop.end) run loop.count times a token. Its file counts
        // the visits (block_count = the layers before the loop, every pass over the loop, the layers after, then the
        // MTP block) and stores each layer's tensors once, under its first visit's number. Here the visits are folded
        // back onto the layers (the layers after the loop and the MTP block renamed to their own numbers), and each
        // later pass gets its own caches (Model::loop_slots_). (The layout as OpenSenseNova's llama.cpp writes it.)
        int v_extra = 0;
        const int n_visit = hp.n_layer;
        if (arch == "sensenova_loop") {
            hp.sensenova = true;
            auto bad = [&](const char* what) { throw std::runtime_error(std::string("this file's settings don't make sense: ") + what); };
            hp.loop_lo = (int)u32(arch + ".loop.start", true);
            hp.loop_hi = (int)u32(arch + ".loop.end", true);
            hp.loop_passes = (int)u32(arch + ".loop.count", true);
            if (hp.loop_lo < 0 || hp.loop_hi <= hp.loop_lo || hp.loop_passes < 1 || hp.loop_passes > 64) bad("loop");
            v_extra = (hp.loop_passes - 1) * (hp.loop_hi - hp.loop_lo);
            if ((int64_t)hp.loop_hi + v_extra > n_visit) bad("loop");
            hp.n_layer = n_visit - v_extra;
            hp.mhc = (int)u32(arch + ".mhc.streams", false);
            if (hp.mhc) {
                hp.mhc_lo = (int)u32(arch + ".mhc.start", true);
                hp.mhc_hi = (int)u32(arch + ".mhc.end", true);
                hp.mhc_iters = (int)u32(arch + ".mhc.iterations", true);
                hp.mhc_pre_scale = f32(arch + ".mhc.pre_scale", 1.0f);
                const int64_t fid = gguf_find_key(g, (arch + ".mhc.fixed_identity").c_str());
                hp.mhc_fixed = fid >= 0 && gguf_get_kv_type(g, fid) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, fid);
                const bool phase = hp.mhc_hi <= hp.loop_lo || (hp.mhc_lo >= hp.loop_lo && hp.mhc_hi <= hp.loop_hi) || hp.mhc_lo >= hp.loop_hi;
                if (hp.mhc < 2 || hp.mhc > 8 || hp.mhc_lo < 0 || hp.mhc_hi <= hp.mhc_lo || hp.mhc_hi > hp.n_layer || !phase ||
                    hp.mhc_iters < 1 || hp.mhc_iters > 1000 || !std::isfinite(hp.mhc_pre_scale) || hp.mhc_pre_scale <= 0) bad("mHC");
            }
            // the layers after the loop, and the MTP block: from their first visit's number to their own
            std::vector<std::pair<ggml_tensor*, std::string>> moved;
            for (ggml_tensor* t = ggml_get_first_tensor(m->wctx_); t; t = ggml_get_next_tensor(m->wctx_, t)) {
                int v = -1, off = 0;
                if (std::sscanf(t->name, "blk.%d.%n", &v, &off) != 1 || off <= 0) continue;
                if (v >= hp.loop_hi && v < hp.loop_hi + v_extra) bad("a later pass of the loop has tensors of its own");
                if (v >= hp.loop_hi + v_extra) moved.push_back({t, "blk." + std::to_string(v - v_extra) + "." + std::string(t->name + off)});
            }
            for (auto& [t, name] : moved) ggml_set_name(t, name.c_str());
        }
        hp.ssm_conv    = u32(arch + ".ssm.conv_kernel", true);
        hp.ssm_state   = u32(arch + ".ssm.state_size", true);
        hp.ssm_k_heads = u32(arch + ".ssm.group_count", true);
        hp.ssm_v_heads = u32(arch + ".ssm.time_step_rank", true);
        hp.recurrent.assign(hp.n_layer, false);
        const int64_t rid = gguf_find_key(g, (arch + ".attention.recurrent_layers").c_str());
        if (rid >= 0 && gg::is_array(g, rid)) {
            for (int i = 0; i < hp.n_layer; ++i) {                  // (by visit: a layer after a loop at its first visit)
                const int v = i < hp.loop_hi ? i : i + v_extra;
                if (v < (int)gguf_get_arr_n(g, rid)) hp.recurrent[i] = gg::arr_num(g, rid, v) != 0;
            }
        } else {
            int interval = u32(arch + ".full_attention_interval", false);
            if (interval <= 0) interval = 4;
            for (int i = 0; i < hp.n_layer; ++i) hp.recurrent[i] = ((i < hp.loop_hi ? i : i + v_extra) + 1) % interval != 0;
        }
        if (hp.ssm_k_heads <= 0 || hp.ssm_v_heads <= 0 || hp.ssm_v_heads % hp.ssm_k_heads != 0) throw std::runtime_error("unexpected linear attention head counts");
        // Qwen3.5 reads images too (with its vision file): 3-part positions, sections from the file.
        const int64_t sid = gguf_find_key(g, (arch + ".rope.dimension_sections").c_str());
        if (arch != "qwen3next" && sid >= 0 && gguf_get_kv_type(g, sid) == GGUF_TYPE_ARRAY &&
            (gguf_get_arr_type(g, sid) == GGUF_TYPE_INT32 || gguf_get_arr_type(g, sid) == GGUF_TYPE_UINT32)) {
            const int32_t* d = (const int32_t*)gguf_get_arr_data(g, sid);
            for (int i = 0; i < 4 && i < (int)gguf_get_arr_n(g, sid); ++i) hp.mrope_sections[i] = d[i];
            hp.mrope = hp.mrope_sections[0] + hp.mrope_sections[1] + hp.mrope_sections[2] > 0;
        } else if (arch != "qwen3next" && hp.n_rot == 64) {          // files without the key: Qwen3.5's own sizes
            hp.mrope_sections[0] = 11; hp.mrope_sections[1] = 11; hp.mrope_sections[2] = 10;
            hp.mrope = true;
        }
    }
    m->n_expert_used_file_ = hp.n_expert_used;
    // Speculation with a separate MTP draft file: add its draft-block tensors as one more part. A model with its own
    // draft block takes the separate file's instead when there is one (0.9.10): an "mtp-" file is put there on
    // purpose, and is how a newer draft block comes (Qwen4-35B-A3B's of Dec 7, its built-in one being the old one).
    // Only when every tensor has the same shape as the built-in one (its type may differ: Unsloth's quants hold the
    // block in their own types, the file is Q8_0); otherwise the built-in one stays. A built-in tensor of another type
    // is renamed and not loaded, and the file's takes its name.
    // TIERLM_MTP_FILE=0: the built-in one always, and a separate file only beside the model, as before.
    std::vector<std::string> paths = split.paths;
    // A DFlash drafter (0.9.11): when one suits this model, it's used instead of the MTP draft block (which then
    // isn't loaded: Qwen4's is 2 GB). Its tensors join the model's as "dflash." + their names, read from the
    // safetensors file as they are (BF16), and placed like the model's own small tensors (VRAM first); the selector's
    // two tables stay in the file, read where they lie (only the rows of each guess's candidates are touched).
    bool use_dflash = false;
    if (opt.mtp && opt.dflash && !hp.dsv4) {
        const std::string dir = dflash_companion(path);
        if (!dir.empty()) {
            try {
                namespace fs = std::filesystem;
                const fs::path d = fs::u8path(dir);
                const std::string cfg_path = (fs::is_directory(d) ? d / "config.json" : d.parent_path() / "config.json").u8string();
                const std::string st_path = (fs::is_directory(d) ? d / "model.safetensors" : d).u8string();
                auto dfl = std::make_unique<Dflash>();
                dfl->cf = DflashConfig::from_json_file(cfg_path);
                dfl->dir = dir; dfl->file = st_path;
                const DflashConfig& cf = dfl->cf;
                auto refuse = [&](bool bad, const std::string& what) { if (bad) throw std::runtime_error(what); };
                refuse(cf.hidden != hp.n_embd, "its width (" + std::to_string(cf.hidden) + ") isn't this model's (" + std::to_string(hp.n_embd) + ")");
                const ggml_tensor* te = ggml_get_tensor(m->wctx_, "token_embd.weight");
                const int64_t n_vocab = te ? te->ne[1] : 0;
                refuse(n_vocab == 0, "this model has no token table");
                refuse(cf.vocab != 0 && cf.vocab != n_vocab, "its vocabulary (" + std::to_string(cf.vocab) + " words) isn't this model's (" + std::to_string(n_vocab) + ")");
                for (int t : cf.taps) refuse(t < 0 || t + 1 >= hp.n_layer, "it reads layer " + std::to_string(t + 1) + ", past this model's " + std::to_string(hp.n_layer));
                refuse(cf.mask_id >= n_vocab, "its mask token isn't in this model's vocabulary");
                refuse(hp.looped() || hp.mhc_hi > hp.mhc_lo, "this model's layers repeat or mix streams in a way the drafter wasn't made for");
                const std::vector<SafeTensor> ts = read_safetensors_header(st_path);
                size_t n_found = 0;
                for (const SafeTensor& t : ts) {
                    if (t.name == "candidate_selector.predecessor_codebook" || t.name == "candidate_selector.successor_codebook") {
                        refuse(t.dtype != "BF16" || t.shape.size() != 2 || t.shape[0] != n_vocab || t.shape[1] != cf.sel_rank,
                               "its selector table " + t.name + " has another shape or type");
                        continue;
                    }
                    const ggml_type ty = t.dtype == "BF16" ? GGML_TYPE_BF16 : t.dtype == "F16" ? GGML_TYPE_F16 : GGML_TYPE_F32;
                    int64_t ne[4] = {1, 1, 1, 1};
                    refuse(t.shape.empty() || t.shape.size() > 4, "tensor " + t.name + " has " + std::to_string(t.shape.size()) + " dimensions");
                    for (size_t k = 0; k < t.shape.size(); ++k) ne[k] = t.shape[t.shape.size() - 1 - k];
                    ggml_tensor* x = ggml_new_tensor(m->wctx_, ty, (int)t.shape.size(), ne);
                    ggml_set_name(x, ("dflash." + t.name).c_str());
                    sources.push_back({(int)paths.size(), (size_t)t.offset, x});
                    ++n_found;
                }
                refuse(n_found == 0, "it has no tensors");
                paths.push_back(st_path);
                m->dfl_ = std::move(dfl);
                use_dflash = true;
                std::fprintf(stderr, "speculative decoding: DFlash 2 drafter from %s (instead of the MTP draft block)\n", dir.c_str());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "speculative decoding: the DFlash drafter in %s isn't used: %s\n", dir.c_str(), e.what());
                for (ggml_tensor* t = ggml_get_first_tensor(m->wctx_); t; t = ggml_get_next_tensor(m->wctx_, t))
                    if (std::strncmp(ggml_get_name(t), "dflash.", 7) == 0) skip_load.insert(t);
                sources.erase(std::remove_if(sources.begin(), sources.end(), [&](const Source& src) { return skip_load.count(src.t) && std::strncmp(ggml_get_name(src.t), "dflash.", 7) == 0; }), sources.end());
                m->dfl_.reset();
            }
        }
    }
    const bool opt_mtp = opt.mtp && !use_dflash;
    static const bool mtp_file_on = !(std::getenv("TIERLM_MTP_FILE") && !std::strcmp(std::getenv("TIERLM_MTP_FILE"), "0"));
    const bool built_in = ggml_get_tensor(m->wctx_, ("blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight").c_str()) != nullptr;
    if (opt_mtp && (!built_in || mtp_file_on)) {
        std::string comp = mtp_companion(path);
        if (!mtp_file_on && !comp.empty() && std::filesystem::u8path(comp).parent_path() != std::filesystem::u8path(path).parent_path()) comp.clear();
        if (!comp.empty()) {
            ggml_context* c = nullptr;
            gguf_init_params ip{ true, &c };
            gguf_context* gc = gguf_init_from_file(comp.c_str(), ip);
            bool replace_ok = true;                       // (a built-in block: the file's tensors must fit its places)
            if (gc && built_in) {
                const std::string prefix = "blk." + std::to_string(hp.n_layer) + ".";
                for (int64_t k = 0; k < gguf_get_n_tensors(gc) && replace_ok; ++k) {
                    const char* name = gguf_get_tensor_name(gc, k);
                    if (std::string(name).rfind(prefix, 0) != 0) continue;
                    const ggml_tensor* have = ggml_get_tensor(m->wctx_, name);
                    const ggml_tensor* got = ggml_get_tensor(c, name);
                    replace_ok = have && got && ggml_are_same_shape(have, got);
                }
                if (!replace_ok)
                    std::fprintf(stderr, "speculative decoding: %s doesn't match this model's own draft block (its shapes), so the built-in one is used\n", comp.c_str());
            }
            if (gc && replace_ok) {
                const std::string prefix = "blk." + std::to_string(hp.n_layer) + ".";
                const size_t data_off = gguf_get_data_offset(gc);
                for (int64_t k = 0; k < gguf_get_n_tensors(gc); ++k) {
                    const char* name = gguf_get_tensor_name(gc, k);
                    if (std::string(name).rfind(prefix, 0) != 0) continue;
                    if (ggml_tensor* have = ggml_get_tensor(m->wctx_, name)) {     // (the built-in one: read from the file instead)
                        if (have->type == ggml_get_tensor(c, name)->type) {
                            for (Source& src : sources) if (src.t == have) { src.part = (int)paths.size(); src.offset = data_off + gguf_get_tensor_offset(gc, k); }
                            continue;
                        }
                        ggml_format_name(have, "%s.builtin", name);             // (another type: set aside, not loaded)
                        skip_load.insert(have);
                    }
                    ggml_tensor* t = ggml_dup_tensor(m->wctx_, ggml_get_tensor(c, name));
                    ggml_set_name(t, name);
                    sources.push_back({(int)paths.size(), data_off + gguf_get_tensor_offset(gc, k), t});
                }
                const int64_t id = gguf_find_key(gc, (arch + ".nextn_predict_layers").c_str());
                if (id >= 0) hp.n_nextn = gg::clamp_int(gg::int_val(gc, id));
                paths.push_back(comp);
                gguf_free(gc);
                if (c) ggml_free(c);
                std::fprintf(stderr, "speculative decoding: draft block from %s%s\n", comp.c_str(), built_in ? " (instead of the model's own)" : "");
            }
        }
    }
    {   // (the same for what the architecture-specific settings above added, per layer)
        auto bad = [&](const char* what) { throw std::runtime_error(std::string("this file's settings don't make sense: ") + what); };
        if (hp.n_layer < 1 || hp.n_nextn < 0 || hp.n_nextn > 16) bad("layer count");
        if (hp.head_dim < 1 || hp.head_dim > (1 << 14) || hp.n_rot < 0 || hp.n_rot > (1 << 14)) bad("head size");
        for (size_t i = 0; i < hp.hd_l.size(); ++i)
            if (hp.hd_l[i] < 0 || hp.hd_l[i] > (1 << 14) || (i < hp.rot_l.size() && (hp.rot_l[i] < 0 || hp.rot_l[i] > (1 << 14)))) bad("head size");
        for (int v : hp.kvh_l) if (v < 0 || v > (1 << 14)) bad("head count");
        if (hp.n_swa < 0) bad("sliding window");
        // The settings against the weights' own shapes, where every architecture agrees on them: a mismatch would
        // otherwise stop the program at an assertion inside ggml while the graph is built.
        auto tensor = [&](const std::string& n) { return ggml_get_tensor(m->wctx_, n.c_str()); };
        if (const ggml_tensor* te = tensor("token_embd.weight"); te && te->ne[0] != hp.n_embd) bad("width (against token_embd)");
        for (int i = 0; i < hp.n_layer; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            const int hd = hp.nemochonk ? hp.head_dim : hp.hd_at(i), rot = hp.rot_at(i);   // (NemoChonk: hd_at is a cache row)
            if (hp.nemochonk && hp.is_recurrent(i)) continue;         // (its GDP blocks: checked as they load)
            if (rot > hd && !hp.mla && !hp.nemochonk) bad("rotated size larger than the head");
            if (rot % 2) bad("rotated size must be even");
            if (hp.gemma4 && hp.kv_from > 0 && i >= hp.kv_from && hp.kv_src(i) < 0) bad("layers sharing a cache with no earlier layer of their kind");
            if (const ggml_tensor* q = tensor(b + "attn_q.weight")) {
                if (q->ne[0] != hp.n_embd) bad("width (against attn_q)");
                if (!hp.mla && (q->ne[1] % hd || (q->ne[1] / hd != hp.nh_at(i) && q->ne[1] / hd != 2 * hp.nh_at(i)))) bad("head count or size (against attn_q)");
            }
            if (const ggml_tensor* k = tensor(b + "attn_k.weight"); k && !hp.mla && k->ne[1] != (int64_t)hp.kvh_at(i) * hd)
                bad("key heads or size (against attn_k)");
            if (const ggml_tensor* r = tensor(b + "ffn_gate_inp.weight"); r && hp.n_expert > 0 && hp.n_expert_l.empty() && r->ne[1] != hp.n_expert)
                bad("expert count (against ffn_gate_inp)");
        }
    }
    // Layers to load: the model's, plus the MTP draft block (stored as layer n_layer) when speculating.
    const bool want_mtp = opt_mtp && hp.n_nextn > 0 &&
                          ggml_get_tensor(m->wctx_, ("blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight").c_str());
    const int nl_all = hp.n_layer + (want_mtp ? 1 : 0);
    if (opt.experts_used > 0 && hp.n_expert > 0) hp.n_expert_used = std::min(opt.experts_used, hp.n_expert);

    // ---- tier loader: decide where each weight lives, VRAM first, then system RAM ----
    // Priority for VRAM: small always-used tensors, then attention, router and output, then the KV cache,
    // then dense feed-forward layers, then expert layers. What doesn't fit stays in RAM, where the CPU
    // computes with it (the scheduler moves activations between the two).
    m->max_ctx_ = max_ctx > 0 ? max_ctx : hp.n_ctx;
    // KV cache precision: f16 by default; f32 is exact (the tests use it to check the attention math, via
    // TIERLM_KV_F32=1); q8_0 halves the memory again with practically no quality loss, q5_0 takes a third,
    // q4_0 a little over a quarter.
    // Quantized caches are read by flash attention, so they turn it on, and need a head size that is a whole
    // number of 32-value blocks.
    {
        std::string want = opt.kv_type;
        if (want.empty()) {
            if (const char* e = std::getenv("TIERLM_KV_TYPE")) want = e;
            else want = (opt.kv_f32 >= 0 ? opt.kv_f32 == 1 : std::getenv("TIERLM_KV_F32") != nullptr) ? "f32" : "f16";
        }
        m->kv_t_ = want == "f32" ? GGML_TYPE_F32 : want == "q8_0" ? GGML_TYPE_Q8_0 : want == "q5_0" ? GGML_TYPE_Q5_0 :
                   want == "q4_0" ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
        // Intel graphics through Vulkan: an 8-bit (or smaller) cache gave garbage (OLMoE 1B-7B on an Arc 140V, 0.9.7:
        // "IP_ADDRESS" over and over; 16-bit was right), so those cards keep a 16-bit cache. TIERLM_INTEL_KV_QUANT=1:
        // allowed anyway (to check a newer driver).
        if (ggml_is_quantized((ggml_type)m->kv_t_) && !std::getenv("TIERLM_INTEL_KV_QUANT"))
            for (ggml_backend_t gb : m->gpus_) {
                ggml_backend_dev_t gd = ggml_backend_get_device(gb);
                const std::string dn = ggml_backend_dev_name(gd), ds = ggml_backend_dev_description(gd);
                if (dn.compare(0, 6, "Vulkan") == 0 && ds.find("Intel") != std::string::npos) {
                    std::fprintf(stderr, "note: Intel graphics (%s): a 16-bit context memory instead of %s, which gives wrong "
                                         "words with this driver\n", ds.c_str(), want.c_str());
                    m->kv_t_ = GGML_TYPE_F16;
                    break;
                }
            }
        if (ggml_is_quantized((ggml_type)m->kv_t_) && hp.head_dim % 32 != 0) {
            std::fprintf(stderr, "note: this model's head size (%d) can't use a %s cache; using f16\n", hp.head_dim, want.c_str());
            m->kv_t_ = GGML_TYPE_F16;
        }
        m->kv_f32_ = m->kv_t_ == GGML_TYPE_F32;
    }
    // Sliding-window layers: rings instead of the whole context (see swa_R_), when that's smaller
    {
        // TIERLM_SWA_RING=0: off; =1: on even when the context is shorter (tests); TIERLM_SWA_RING_EXTRA: the
        // room beyond the window (tests: small, so a short conversation goes round the ring)
        const char* e = std::getenv("TIERLM_SWA_RING");
        const char* x = std::getenv("TIERLM_SWA_RING_EXTRA");
        m->ring_extra_ = x && std::atoi(x) >= 10 ? std::atoi(x) : kRingStep + kRingSlack;
        const int R = hp.n_swa + m->ring_extra_, nseq = std::max(1, opt.parallel);
        const bool force = e && !std::strcmp(e, "1"), off = e && !std::strcmp(e, "0");
        if (hp.n_swa > 0 && !hp.mla && !hp.dsv4 && !off && (force || (int64_t)R * nseq < m->max_ctx_)) m->swa_R_ = R;
        if (m->swa_R_) std::fprintf(stderr, "sliding-window layers: a ring of %d tokens per conversation instead of the whole context\n", R);
    }
    auto ring_il = [&](int il) {
        return m->swa_R_ > 0 && il < hp.n_layer && hp.is_swa(il) && !(hp.qsa_budget > 0 && il < (int)hp.qsa_ratio.size() && hp.qsa_ratio[il] > 0);
    };
    // Conversation memory per layer: a KV cache for attention layers, a small fixed-size state for DeltaNet layers.
    auto layer_mem = [&](int il) -> size_t {
        if (hp.is_recurrent(il))                                    // (a loop's layers: once a pass)
            return ((size_t)(hp.ssm_conv - 1) * hp.ssm_conv_dim() + (size_t)hp.ssm_mem_elems()) * 4 *
                   (size_t)std::max(1, opt.parallel) * (hp.looped() && il >= hp.loop_lo && il < hp.loop_hi ? (size_t)hp.loop_passes : 1);
        if (hp.block_kind(il) == Hparams::kFfn) return 0;          // Nemotron's expert blocks keep nothing
        if (hp.dsv4 && il < hp.n_layer) {                           // DeepSeek V4: see make_kv
            const int r = hp.d4_ratio_at(il);
            const size_t es = m->kv_t_ == GGML_TYPE_F32 ? 4 : 2, hd = hp.head_dim, id = hp.d4_id;
            size_t b = hd * 4 * (size_t)m->d4_ring(hp.d4_win);
            if (r) {
                const size_t ne = (size_t)m->max_ctx_ / r + 1, rr = m->d4_ring(r == 4 ? 8 : r);
                b += es * hd * ne + 2 * (r == 4 ? 2 : 1) * hd * 4 * rr;
                if (r == 4) b += es * id * ne + 2 * 2 * id * 4 * rr;
            }
            return b;
        }
        // keys and values; MLA keeps one compressed vector per token, which is both. QSA layers: the indexer's keys too
        if (il < hp.n_layer && hp.kv_src(il) >= 0) return 0;          // (Gemma 4: an earlier layer's cache)
        const bool qsa = hp.qsa_budget > 0 && il < (int)hp.qsa_ratio.size() && hp.qsa_ratio[il] > 0;
        const int64_t width = il < hp.n_layer ? (int64_t)hp.hd_at(il) * hp.kvh_at(il) : (int64_t)hp.head_dim * hp.n_head_kv;
        const size_t rows = ring_il(il) ? (size_t)m->swa_R_ * std::max(1, opt.parallel) : (size_t)m->max_ctx_;
        size_t b = (size_t)(hp.mla ? 1 : 2) * ggml_row_size((ggml_type)m->kv_t_, width) * rows +
                   (qsa ? (size_t)hp.qsa_dim * 2 * (size_t)m->max_ctx_ : 0);
        if (hp.ink && il < hp.n_layer)                              // Inkling 2: the convolutions' inputs
            b += (size_t)(hp.ink_conv - 1) * hp.ink_conv_ch(il) * 4 * (size_t)std::max(1, opt.parallel);
        if (hp.looped() && il >= hp.loop_lo && il < hp.loop_hi) b *= (size_t)hp.loop_passes;   // loop layers: once a pass
        return b;
    };
    // TIERLM_KV_RAM=1 (0.9.8 test): every attention layer's keys and values in RAM, the weights on the card. Each word's
    // attention over the cache then runs on the CPU (the rest of the layer on the card), so the VRAM the cache took
    // holds weights instead: a model that only just misses the card (Qwen3.8-27B Q8_0, 29 GB, an RTX 5090) fits whole.
    // One GPU, plain attention layers (not MLA, DeepSeek V4, QSA or Inkling 2); running memories stay with their layer.
    const bool kv_plain = (int)m->gpus_.size() == 1 && !hp.mla && !hp.dsv4 && !hp.ink && hp.qsa_budget <= 0;
    bool kv_ram_all = [&] { const char* e = std::getenv("TIERLM_KV_RAM"); return e && !std::strcmp(e, "1"); }() && kv_plain;
    // Split context memory (0.9.8): a dense model whose layers all fit on the card without their keys and values, but
    // not with them: every layer on the card, as many layers' keys and values beside them as still fit, the rest in
    // pinned RAM, copied to the card for each step (see kv_stream_). Short chats then run with every layer on the card,
    // and a long one copies only what didn't fit. Decided below, once the weights' sizes are known.
    // By default only on NVIDIA (CUDA) and only when what spills is small (measured faster on an RTX 5090 at up to
    // 1.14 GB streamed; streaming all of it was slower than today's layout in long chats). TIERLM_KV_SPLIT=1 uses it
    // whenever it applies (any card, any amount), TIERLM_KV_SPLIT=0 never.
    const int kv_split_env = [] { const char* e = std::getenv("TIERLM_KV_SPLIT"); return !e ? -1 : !std::strcmp(e, "1") ? 1 : 0; }();
    const bool kv_split_cuda = !m->gpus_.empty() && cuda_like(ggml_backend_name(m->gpus_[0]));
    // The page's setting "Split context memory" (opt.kv_split): Off keeps the layout of 0.9.7 whatever is measured.
    // Find the fastest settings measures both layouts and loads the winner with opt.kv_split 1 (on, whatever the link
    // measures now) or 2 (off: whole layers measured faster on this PC).
    const bool kv_split_on = kv_split_env == 1 || (kv_split_env == -1 && opt.kv_split == 1);
    const bool kv_split_want = kv_plain && (kv_split_env == 1 || (kv_split_env == -1 && (opt.kv_split == -1 || opt.kv_split == 1) && kv_split_cuda));
    auto kv_part = [&](int il) -> size_t {                          // the keys and values in layer_mem(il)
        if (!kv_ram_all || hp.is_recurrent(il) || hp.block_kind(il) == Hparams::kFfn) return 0;
        if (il < hp.n_layer && hp.kv_src(il) >= 0) return 0;
        const int64_t width = il < hp.n_layer ? (int64_t)hp.hd_at(il) * hp.kvh_at(il) : (int64_t)hp.head_dim * hp.n_head_kv;
        const size_t rows = ring_il(il) ? (size_t)m->swa_R_ * std::max(1, opt.parallel) : (size_t)m->max_ctx_;
        size_t b = 2 * ggml_row_size((ggml_type)m->kv_t_, width) * rows;
        if (hp.looped() && il >= hp.loop_lo && il < hp.loop_hi) b *= (size_t)hp.loop_passes;
        return b;
    };
    auto card_mem = [&](int il) -> size_t { return layer_mem(il) - kv_part(il); };   // what a layer's memory asks of VRAM
    size_t kv_need = 0, kv_ram_bytes = 0;
    for (int il = 0; il < nl_all; ++il) { kv_need += card_mem(il); kv_ram_bytes += kv_part(il); }
    const bool tied = ggml_get_tensor(m->wctx_, "output.weight") == nullptr;
    const int G = (int)m->gpus_.size();                  // GPUs in use (0: CPU only)
    ggml_backend_buffer_type_t gpu_buft = G ? ggml_backend_get_default_buffer_type(m->main_) : nullptr;
    ggml_backend_buffer_type_t cpu_buft = cpu_buffer_type();
    std::vector<ggml_backend_buffer_type_t> bufts(G);
    std::vector<size_t> budgets(G, 0);                     // VRAM each GPU can give to weights and the KV cache
    // Integrated graphics (Intel Arc / Iris in a laptop, AMD Radeon in an APU) have no memory of their own: their
    // "VRAM" is borrowed from system RAM, and the driver reports up to about half of RAM as available. Counting that
    // as VRAM and then giving the rest of the model the same RAM again overcommitted memory (a laptop with Intel Arc
    // graphics locked up). So an integrated GPU gets at most 40% of the RAM that's free, and what it takes comes off
    // the RAM budget below.
    size_t igpu_taken = 0;
    {
        std::vector<size_t> forced;                        // tests: TIERLM_VRAM_BYTES=n[,n...] per GPU
        if (const char* e = std::getenv("TIERLM_VRAM_BYTES")) {
            std::string v = e;
            for (size_t q = 0; q <= v.size(); ) {
                size_t comma = v.find(',', q);
                if (comma == std::string::npos) comma = v.size();
                forced.push_back((size_t)std::strtoull(v.substr(q, comma - q).c_str(), nullptr, 10));
                q = comma + 1;
            }
        }
        for (int d = 0; d < G; ++d) {
            bufts[d] = ggml_backend_get_default_buffer_type(m->gpus_[d]);
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(m->gpus_[d]), &free, &total);
            size_t avail = free;
            if (d == 0 && std::getenv("TIERLM_ROOM_LOG")) {           // (what the placement goes by, beside what Windows says)
                long long bud = -1;
                const long long own = process_vram_bytes(ggml_backend_dev_description(ggml_backend_get_device(m->gpus_[0])), &bud);
                if (own >= 0)
                    std::fprintf(stderr, "VRAM: before the load %zu MB of the card's %zu MB read free (this program holds %lld MB; "
                                         "Windows' budget for it %lld MB)\n", free >> 20, total >> 20, own >> 20, bud >> 20);
            }
            const bool igpu = ggml_backend_dev_type(ggml_backend_get_device(m->gpus_[d])) == GGML_BACKEND_DEVICE_TYPE_IGPU;
            if (igpu) {
                size_t fr = 0, tr = 0;
                if (ggml_backend_dev_t cd = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) ggml_backend_dev_memory(cd, &fr, &tr);
                if (fr) avail = std::min(avail, (size_t)(fr * 0.4));
            }
            if (opt.vram_budget_mb > 0) avail = std::min(avail, (size_t)opt.vram_budget_mb << 20);
            if (d == 0) {                                             // (the room checks read the card as ending at the limit)
                m->limit_mb_ = opt.vram_budget_mb > 0 && limit_like_card() ? opt.vram_budget_mb : 0;
                m->limit_hide_mb_ = m->limit_mb_ > 0 ? std::max(0, (int)(free >> 20) - m->limit_mb_) : 0;
            }
            const size_t reserve = (size_t)(opt.vram_reserve_mb > 0 ? opt.vram_reserve_mb : 512) << 20;   // compute memory, scratch, driver (measured after: see load)
            m->place_.vram_reserve_mb = (int)(reserve >> 20);
            budgets[d] = avail > reserve ? avail - reserve : 0;
            if (!forced.empty()) budgets[d] = forced[std::min((size_t)d, forced.size() - 1)];
            if (igpu) igpu_taken += budgets[d] + reserve;
        }
    }
    size_t budget = G ? budgets[0] : 0;
    struct Group { int prio, layer; std::vector<ggml_tensor*> t; size_t bytes = 0; };
    std::vector<Group> groups;
    // "auto": mixture-of-experts models keep attention (and DeltaNet) on the GPU with the experts in RAM, since
    // the CPU then only reads the few experts each token picks; dense models move whole layers.
    const bool by_layer = opt.split_mode == "auto" ? !hp.is_moe() : opt.split_mode != "experts";
    m->place_.mode = by_layer ? "layers" : "experts";
    auto find_group = [&](int prio, int layer) -> Group& {
        for (auto& gr : groups) if (gr.prio == prio && gr.layer == layer) return gr;
        groups.push_back({prio, layer, {}, 0});
        return groups.back();
    };
    for (ggml_tensor* t = ggml_get_first_tensor(m->wctx_); t; t = ggml_get_next_tensor(m->wctx_, t)) {
        if (skip_load.count(t)) continue;                                // rearranged at load instead (MLA)
        const std::string name = ggml_get_name(t);
        int prio = 1, layer = -1;
        bool own = false;                                                // a group of its own
        // (TIERLM_EMBD_VRAM=1, developers: the table in VRAM when it fits, to measure what its place costs)
        if (name == "token_embd.weight") { prio = tied || std::getenv("TIERLM_EMBD_VRAM") ? 1 : 9; own = true; }   // only looked up by row: fine in RAM
        else if (name == "per_layer_token_embd.weight") { prio = 9; own = true; }   // Flash-Next's n-gram table: 16 rows a token
        else if (name == "output.weight") { prio = 1; layer = hp.n_layer; own = true; }
        else if (name.compare(0, 4, "blk.") == 0) {
            layer = std::atoi(name.c_str() + 4);
            if (layer >= nl_all) continue;                               // draft (MTP) blocks: only when speculating
            const std::string rest = name.substr(name.find('.', 4) + 1);
            if (by_layer) prio = 2;                                      // the whole layer moves together
            else if (rest.find("_exps") != std::string::npos)
                // The draft block's experts go into VRAM before the model's: every guess and every catch-up runs
                // them, and left in RAM (where they landed whenever the model's experts filled VRAM) each of those
                // calls went GPU - CPU - GPU. TIERLM_MTP_VRAM=0: after the model's, as before 0.8.7.
                prio = layer == hp.n_layer && !(std::getenv("TIERLM_MTP_VRAM") && !std::strcmp(std::getenv("TIERLM_MTP_VRAM"), "0")) ? 3 : 4;
            else if (rest.compare(0, 9, "ffn_gate.") == 0 || rest.compare(0, 7, "ffn_up.") == 0 || rest.compare(0, 9, "ffn_down.") == 0) prio = 3;
            else own = true;
        } else { prio = 0; own = true; }
        Group& gr = own ? (groups.push_back({prio, layer, {}, 0}), groups.back()) : find_group(prio, layer);
        gr.t.push_back(t);
        if (gpu_buft) gr.bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(gpu_buft, t), ggml_backend_buft_get_alignment(gpu_buft));
    }
    // Layer mode fills VRAM from the last layer backwards, so the hand-off to the GPU happens once, and the
    // output layer (also in VRAM) follows straight on.
    std::stable_sort(groups.begin(), groups.end(), [&](const Group& a, const Group& b) {
        if (a.prio != b.prio) return a.prio < b.prio;
        return a.prio == 2 ? a.layer > b.layer : a.layer < b.layer;
    });
    std::vector<ggml_tensor*> on_gpu, on_cpu;
    std::vector<bool> kv_gpu(nl_all, false);
    std::vector<std::vector<ggml_tensor*>> on_dev(G);       // per GPU
    std::vector<int> ldev(nl_all, -1);                      // per layer: the GPU holding its KV cache, or -1
    // Hot experts (experts in RAM, one GPU, with usage counts from earlier use): once the attention, router and KV
    // cache are placed, the VRAM left goes to the most-used individual experts rather than to whole expert layers.
    // A layer whose chosen experts are only some of its experts is split in two (see Layer::map_hot).
    struct HotSplit { ggml_tensor *orig, *hot, *cold; };
    // (bias: the experts' biases, gpt-oss. They are small, so they aren't split: the file's tensor stays in RAM for
    // the RAM part and a whole copy goes into VRAM for the VRAM part, both looked up with the router's own ids.)
    struct HotLayer { std::vector<int> ids; std::vector<HotSplit> parts; std::vector<std::pair<ggml_tensor*, ggml_tensor*>> bias;
                      ggml_tensor *map_hot = nullptr, *map_cold = nullptr, *mask = nullptr;
                      ggml_tensor *map_hot_g = nullptr, *hot_bias_g = nullptr, *hot_mask_g = nullptr;
                      bool cold_mapped = false; };
    std::map<int, HotLayer> hot_layers;
    const int E = hp.n_expert;
    std::vector<float> usage_env;                                     // tests: TIERLM_EXPERT_USAGE=<seed> makes up usage counts
    if (const char* e = std::getenv("TIERLM_EXPERT_USAGE"); e && opt.expert_usage.empty() && hp.is_moe()) {
        uint32_t x = (uint32_t)std::strtoul(e, nullptr, 10) * 2654435761u + 1;
        usage_env.resize((size_t)hp.n_layer * E);
        for (auto& u : usage_env) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; u = (float)(x % 1000) * (x % 3 == 0 ? 0.0f : 1.0f); }
    }
    const std::vector<float>& usage = opt.expert_usage.empty() ? usage_env : opt.expert_usage;
    hp.expert_bias = ggml_get_tensor(m->wctx_, "blk.0.ffn_down_exps.bias") != nullptr;
    auto is_bias = [](const ggml_tensor* t) { const std::string nm = ggml_get_name(t); return nm.size() > 5 && nm.compare(nm.size() - 5, 5, ".bias") == 0; };
    // (Not yet for Nemotron, whose blocks have different numbers of experts: whole expert layers there.)
    const bool use_hot = G == 1 && !by_layer && hp.is_moe() && !hp.mamba && usage.size() == (size_t)hp.n_layer * E;
    bool live = use_hot && (opt.live_hot || std::getenv("TIERLM_LIVE_EXPERTS"));
    // (0.9.13) VRAM lent to experts (see Model::lend_): live layers on one CUDA card with virtual memory management
    size_t lend_gran = 0;
    ggml_backend_buffer_t (*lend_alloc)(int, size_t) = nullptr;
    int lend_dev = 0;
    {
        const char* le = std::getenv("TIERLM_LEND_VRAM");
        const bool want = le ? std::strcmp(le, "0") != 0 : opt.lend_vram;
        const char* te = std::getenv("TIERLM_ENGINE");          // (engine, see LoadOptions::engine)
        m->tlm_on_ = te ? std::strcmp(te, "0") != 0 : opt.engine;
        if (live && want && G == 1 && cuda_like(ggml_backend_name(m->gpus_[0]))) {
            ggml_backend_dev_t dev = ggml_backend_get_device(m->gpus_[0]);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto gran = (size_t (*)(int))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_granularity");
            lend_alloc = (ggml_backend_buffer_t (*)(int, size_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_alloc");
            m->lend_commit_ = (bool (*)(ggml_backend_buffer_t, size_t, size_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_commit");
            m->lend_decommit_ = (size_t (*)(ggml_backend_buffer_t, size_t, size_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_decommit");
            m->lend_trim_ = (void (*)(ggml_backend_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_trim_pools");
            const char* dn = ggml_backend_dev_name(dev);              // ("CUDA0": the engine's own device number)
            const char* digits = dn + std::strlen(dn);
            while (digits > dn && digits[-1] >= '0' && digits[-1] <= '9') --digits;
            lend_dev = *digits ? std::atoi(digits) : 0;
            if (gran && lend_alloc && m->lend_commit_ && m->lend_decommit_) lend_gran = gran(lend_dev);
            if (!lend_gran) std::fprintf(stderr, "VRAM lent to experts: not available on this card's engine (no virtual memory management)\n");
        }
    }
    struct LendTh { int layer; ggml_tensor* hot; };
    std::vector<LendTh> lend_th;                                   // the VRAM parts laid out in the lent region
    std::map<const ggml_tensor*, LendPart> lend_info;              // ... and where (bind_layer)
    std::vector<std::vector<int>> hot_ids(hp.n_layer);
    bool hot_decided = false;
    auto choose_hot = [&]() {
        std::vector<size_t> per(hp.n_layer, 0);                      // VRAM per expert, per layer
        for (const Group& gr : groups)
            if (gr.prio == 4 && gr.layer >= 0 && gr.layer < hp.n_layer) {
                size_t bias = 0;                                         // (their VRAM copies are whole: taken off the budget first)
                for (const ggml_tensor* t : gr.t)
                    if (is_bias(t)) bias += GGML_PAD(ggml_backend_buft_get_alloc_size(gpu_buft, t), ggml_backend_buft_get_alignment(gpu_buft));
                per[gr.layer] = (gr.bytes - bias) / E + 1;
                budget -= std::min(budget, bias);
            }
        struct Cand { float u; int l, e; };
        std::vector<Cand> cs;
        for (int l = 0; l < hp.n_layer; ++l)
            for (int e = 0; e < E; ++e)
                if (per[l] && usage[(size_t)l * E + e] > 0 && !(hp.dsv4 && l < hp.d4_hash))   // (V4's table-routed layers: whole)
                    cs.push_back({usage[(size_t)l * E + e], l, e});
        std::stable_sort(cs.begin(), cs.end(), [](const Cand& a, const Cand& b) { return a.u > b.u; });
        std::vector<std::vector<char>> taken(hp.n_layer, std::vector<char>(E, 0));
        auto take = [&](int l, int e) {
            const size_t need = per[l] * (hot_ids[l].empty() ? 2 : 1);   // the first one also pays for the zero expert
            if (need > budget) return false;
            budget -= need;
            hot_ids[l].push_back(e);
            taken[l][e] = 1;
            return true;
        };
        for (const Cand& c : cs) take(c.l, c.e);
        // VRAM still free: the never-used experts too, layer by layer (whole layers need no split)
        for (int l = 0; l < hp.n_layer; ++l)
            for (int e = 0; e < E && per[l]; ++e)
                if (!taken[l][e]) take(l, e);
        // Both parts of a split layer need at least n_used experts (the zero expert included), so each token's
        // picks can be made distinct there (see distinct_ids). Too few in VRAM: the layer stays in RAM; too few
        // left in RAM: the least-used chosen ones go back (they were taken busiest first).
        const int need_part = std::max(1, hp.n_expert_used);
        for (int l = 0; l < hp.n_layer; ++l) {
            int H = (int)hot_ids[l].size();
            if (H == 0 || H == E) continue;
            if (H + 1 < need_part) { budget += per[l] * (H + 1); hot_ids[l].clear(); continue; }
            while (E - H + 1 < need_part) { hot_ids[l].pop_back(); budget += per[l]; --H; }
        }
        for (int l = 0; l < hp.n_layer; ++l) {
            if ((int)hot_ids[l].size() == E) budget += per[l];        // complete layer: no zero expert needed
            std::sort(hot_ids[l].begin(), hot_ids[l].end());
        }
    };
    bool kv_split = false;
    double kv_link = 0;                                          // the link's speed, when it was measured (GB/s)
    // m->kv_split_why_: what was decided and why, for this model on this PC, in plain words (shown on the page)
    const bool kv_split_able = kv_plain && (kv_split_cuda || kv_split_env == 1) && !kv_ram_all && by_layer && G == 1 && gpu_buft;
    if (kv_split_able) {
        size_t w = 0, mem = 0, kvb = 0;
        for (const Group& gr : groups) if (gr.prio < 9) w += gr.bytes;
        kv_ram_all = true;                                       // (card_mem: a layer's memory without its keys and values)
        for (int il = 0; il < nl_all; ++il) { mem += card_mem(il); kvb += kv_part(il); }
        kv_ram_all = false;
        char why[512];
        if (w + mem + kvb <= budget)
            m->kv_split_why_ = "Not needed: the whole model and its context memory fit on the card.";
        else if (w + mem > budget) {
            std::snprintf(why, sizeof why, "Not used: even without its context memory the model needs %.1f GB, more than the %.1f GB "
                          "tierlm can use on the card, so some layers run on the CPU.", (w + mem) / 1e9, budget / 1e9);
            m->kv_split_why_ = why;
        } else if (!kv_split_want && kv_split_env == -1 && opt.kv_split == 2)
            m->kv_split_why_ = "Off for this model: Find the fastest settings measured both ways on this PC, and moving some whole "
                               "layers to the CPU was faster.";
        else if (!kv_split_want)
            m->kv_split_why_ = "Off (your setting): the model and its context memory don't all fit on the card, so some whole "
                               "layers run on the CPU, as in 0.9.7.";
        else {
            kv_split = true;
            if (!kv_split_on) {
                // Automatic. A small spill (at most 1.5 GB and 30% of the keys and values) is streamed on any link. A bigger
                // one only over a fast link: the copy each step grows with the chat, and over a laptop's link (an RTX 3070
                // laptop, 1.7 GB of 2.3 streamed) it was slower than moving layers to the CPU past ~30K tokens, while over an
                // RTX 5080's PCIe 5 link (3.4 GB of 4.9) it was 2.7x faster even at 87K. TIERLM_LINK_GBS=x sets the speed (tests).
                const size_t spill = w + mem + kvb - budget;
                const bool small = spill <= (size_t)1536 << 20 && spill * 10 <= kvb * 3;
                if (!small) {
                    const char* le = std::getenv("TIERLM_LINK_GBS");
                    kv_link = le ? std::atof(le) : link_gbs(m->gpus_[0]);
                    kv_split = kv_link >= kFastLinkGBs;
                    std::fprintf(stderr, "context memory: %.2f GB would be streamed; the link to the card runs at %.1f GB/s (%s %.0f): %s\n",
                                 spill / 1e9, kv_link, kv_split ? "at least" : "under", kFastLinkGBs,
                                 kv_split ? "splitting" : "moving layers instead");
                    if (!kv_split) {
                        std::snprintf(why, sizeof why, "Off for this model and context length: about %.1f GB of context memory would have "
                                      "to be copied to the card for each word, and the link to your card measured %.0f GB/s, too slow for "
                                      "that to win in long chats. Some whole layers run on the CPU instead, as in 0.9.7.", spill / 1e9, kv_link);
                        m->kv_split_why_ = why;
                    }
                }
            }
        }
        if (kv_split) {
            kv_ram_all = true;
            std::fprintf(stderr, "context memory: every layer fits on the card without its keys and values (%.2f of %.2f GB); "
                                 "splitting them%s\n", (w + mem) / 1e9, budget / 1e9, kv_split_env == 1 ? " (TIERLM_KV_SPLIT=1)" : "");
        }
    }
    if (G <= 1) {
        bool kv_decided = false, layers_full = false;
        for (const Group& gr : groups) {
            if (!by_layer && gr.prio >= 3 && !kv_decided) {                  // the KV cache goes before the FFNs
                const bool fit = gpu_buft && kv_need <= budget;
                if (fit) budget -= kv_need;
                std::fill(kv_gpu.begin(), kv_gpu.end(), fit);
                kv_decided = true;
            }
            if (use_hot && gr.prio == 4 && gr.layer >= 0 && gr.layer < hp.n_layer) {
                if (!hot_decided) {
                    // (lent region: each VRAM part's own experts are mapped in whole pieces of the card's granularity,
                    // up to one more piece each than they fill; the rest of it holds lent experts)
                    if (lend_gran) budget -= std::min(budget, (size_t)hp.n_layer * 3 * lend_gran);
                    choose_hot();
                    hot_decided = true;
                    // Live: an expert moving into VRAM trades places with the one it replaces, which goes into
                    // its RAM slot, so the RAM part stays the size of the fixed set's (no second copy).
                }
                const int H = (int)hot_ids[gr.layer].size();
                if (H == E || H == 0) { for (ggml_tensor* t : gr.t) (H ? on_gpu : on_cpu).push_back(t); continue; }
                HotLayer& hl = hot_layers[gr.layer];
                hl.ids = hot_ids[gr.layer];
                for (ggml_tensor* t : gr.t) {
                    const std::string nm = ggml_get_name(t);
                    if (is_bias(t)) {
                        ggml_tensor* tv = ggml_dup_tensor(m->wctx_, t);
                        ggml_set_name(tv, (nm + ".vram").c_str());
                        on_gpu.push_back(tv);
                        on_cpu.push_back(t);
                        hl.bias.push_back({t, tv});
                        continue;
                    }
                    if (nm.size() < 12 || nm.compare(nm.size() - 12, 12, "_exps.weight") != 0 || t->ne[2] != E) {
                        on_cpu.push_back(t);                                 // not an expert matrix (Gemma 4's per-expert scale):
                        continue;                                            // whole, read where the router weights are made (CPU)
                    }
                    ggml_tensor* th = ggml_new_tensor_3d(m->wctx_, t->type, t->ne[0], t->ne[1], H + 1);
                    ggml_tensor* tc = ggml_new_tensor_3d(m->wctx_, t->type, t->ne[0], t->ne[1], E - H + 1);
                    ggml_set_name(th, (nm + ".hot").c_str());
                    ggml_set_name(tc, (nm + ".cold").c_str());
                    if (lend_gran && ggml_backend_buft_get_alloc_size(gpu_buft, th) == ggml_nbytes(th)) lend_th.push_back({gr.layer, th});
                    else on_gpu.push_back(th);
                    on_cpu.push_back(tc);
                    hl.parts.push_back({t, th, tc});
                }
                const std::string b = "blk." + std::to_string(gr.layer) + ".tier_";
                hl.map_hot = ggml_new_tensor_2d(m->wctx_, GGML_TYPE_I32, 1, E);  ggml_set_name(hl.map_hot, (b + "map_hot").c_str());
                hl.map_cold = ggml_new_tensor_2d(m->wctx_, GGML_TYPE_I32, 1, E); ggml_set_name(hl.map_cold, (b + "map_cold").c_str());
                hl.mask = ggml_new_tensor_2d(m->wctx_, GGML_TYPE_F32, 1, E);    ggml_set_name(hl.mask, (b + "mask").c_str());
                on_cpu.push_back(hl.map_hot); on_cpu.push_back(hl.map_cold); on_cpu.push_back(hl.mask);
                hl.map_hot_g = ggml_new_tensor_2d(m->wctx_, GGML_TYPE_I32, 1, E);   ggml_set_name(hl.map_hot_g, (b + "map_hot_g").c_str());
                hl.hot_bias_g = ggml_new_tensor_2d(m->wctx_, GGML_TYPE_F32, E, 1);  ggml_set_name(hl.hot_bias_g, (b + "hot_bias_g").c_str());
                hl.hot_mask_g = ggml_new_tensor_2d(m->wctx_, GGML_TYPE_F32, 1, E);  ggml_set_name(hl.hot_mask_g, (b + "hot_mask_g").c_str());
                on_gpu.push_back(hl.map_hot_g); on_gpu.push_back(hl.hot_bias_g); on_gpu.push_back(hl.hot_mask_g);
                continue;
            }
            size_t need = gr.bytes + (by_layer && gr.prio == 2 && gr.layer >= 0 && gr.layer < nl_all ? card_mem(gr.layer) : 0);
            bool gpu = gpu_buft && gr.prio < 9 && need <= budget && !(gr.prio == 2 && layers_full);
            if (gr.prio == 2 && !gpu) layers_full = true;                    // keep the VRAM layers contiguous
            if (gpu) budget -= need;
            if (gpu && by_layer && gr.prio == 2 && gr.layer >= 0 && gr.layer < nl_all) kv_gpu[gr.layer] = true;
            for (ggml_tensor* t : gr.t) (gpu ? on_gpu : on_cpu).push_back(t);
        }
        if (!by_layer && !kv_decided) {
            const bool fit = gpu_buft && kv_need <= budget;
            std::fill(kv_gpu.begin(), kv_gpu.end(), fit);
        }
        if (G == 1) { on_dev[0] = on_gpu; for (int i = 0; i < nl_all; ++i) ldev[i] = kv_gpu[i] ? 0 : -1; }
    } else if (by_layer) {
        // Several GPUs, whole layers: from the last layer backwards, fill the first GPU, then the next, then RAM.
        // The output layer and the small global tensors go on the first GPU, next to the last layers.
        int cur = 0;
        for (const Group& gr : groups) {
            const bool layer_group = gr.prio == 2 && gr.layer >= 0 && gr.layer < nl_all;
            const size_t need = gr.bytes + (layer_group ? layer_mem(gr.layer) : 0);
            int d = -1;
            if (gr.prio == 2) { while (cur < G && need > budgets[cur]) ++cur; if (cur < G) d = cur; }   // contiguous
            else if (gr.prio < 9) for (int k = 0; k < G && d < 0; ++k) if (need <= budgets[k]) d = k;
            if (d >= 0) { budgets[d] -= need; for (ggml_tensor* t : gr.t) on_dev[d].push_back(t); if (layer_group) ldev[gr.layer] = d; }
            else for (ggml_tensor* t : gr.t) on_cpu.push_back(t);
        }
    } else {
        // Several GPUs, experts in RAM: each layer's attention, router and KV cache go on a GPU (from the last
        // layer backwards, filling one GPU, then the next), then the experts: on their layer's GPU if it has room,
        // else on another GPU, else in RAM.
        std::vector<size_t> core(nl_all, 0);
        for (const Group& gr : groups) if (gr.prio < 3 && gr.layer >= 0 && gr.layer < nl_all) core[gr.layer] += gr.bytes;
        int cur = 0;
        for (int il = nl_all - 1; il >= 0; --il) {
            const size_t need = core[il] + layer_mem(il);
            while (cur < G && need > budgets[cur]) ++cur;
            if (cur == G) break;                                     // the remaining layers stay in RAM
            ldev[il] = cur;
            budgets[cur] -= need;
        }
        for (const Group& gr : groups) {
            int d = -1;
            if (gr.prio >= 9) d = -1;
            else if (gr.prio < 3 && gr.layer >= 0 && gr.layer < nl_all) d = ldev[gr.layer];   // already counted
            else {
                const int pref = gr.layer >= 0 && gr.layer < nl_all ? ldev[gr.layer] : 0;
                if (pref >= 0 && gr.bytes <= budgets[pref]) d = pref;
                for (int k = 0; k < G && d < 0; ++k) if (gr.bytes <= budgets[k]) d = k;
                if (d >= 0) budgets[d] -= gr.bytes;
            }
            for (ggml_tensor* t : gr.t) (d >= 0 ? on_dev[d] : on_cpu).push_back(t);
        }
    }
    if (G > 1) for (int i = 0; i < nl_all; ++i) kv_gpu[i] = ldev[i] >= 0;
    for (bool k : kv_gpu) m->place_.kv_gpu_layers += k;
    m->place_.kv_on_gpu = gpu_buft && m->place_.kv_gpu_layers == nl_all;
    m->layer_kv_gpu_ = kv_gpu;
    m->layer_dev_ = ldev;
    m->kv_ram_.assign(nl_all, false);
    if (kv_ram_all) {
        for (int il = 0; il < nl_all; ++il) m->kv_ram_[il] = kv_part(il) > 0;
        m->place_.kv_on_gpu = false;
        if (kv_split) {
            // the VRAM left after every layer: keys and values back on the card, from the last layer down, while they fit
            size_t on = 0, off = 0;
            int n_on = 0, n_off = 0;
            for (int il = nl_all - 1; il >= 0; --il) {
                const size_t b = kv_part(il);
                if (!b) continue;
                if (b <= budget) { budget -= b; m->kv_ram_[il] = false; on += b; ++n_on; }
                else { off += b; ++n_off; }
            }
            m->kv_stream_ = true;
            m->kv_streamed_bytes_ = off;
            std::fprintf(stderr, "context memory: %d layers' keys and values on the card (%.2f GB), %d in pinned RAM streamed to the card "
                                 "each step (%.2f GB)\n", n_on, on / 1e9, n_off, off / 1e9);
            char why[512];
            const std::string over = kv_link > 0 ? ", over a link that measured " + std::to_string((int)std::lround(kv_link)) + " GB/s" : "";
            std::snprintf(why, sizeof why, "On: every layer of the model is on the card. Its context memory doesn't all fit beside "
                          "them, so %.1f GB of it waits in RAM and is copied to the card as each word is written%s. Short chats run "
                          "at full speed; long ones slow a little as the copy grows. Without this, whole layers would run on the CPU.",
                          off / 1e9, over.c_str());
            m->kv_split_why_ = why;
        } else
            std::fprintf(stderr, "context memory: %.2f GB of keys and values in RAM, attention over them on the CPU (TIERLM_KV_RAM=1)\n",
                         kv_ram_bytes / 1e9);
    }
    // ---- the SSD tier: what doesn't fit in RAM is read from a drive as it's used ----
    // The weights left for RAM are checked against the RAM there is (less a margin for Windows and the other
    // programs). If they don't fit, whole groups of them are memory-mapped from a file instead of loaded: the
    // least-used expert layers first (each token reads only the experts it picks, and the operating system keeps the
    // recently read ones in spare RAM), then, for models without experts or still too big, the first layers. A layer
    // whose experts are split for the hot-expert placement keeps its RAM part in RAM (that part isn't laid out as
    // in the file). TIERLM_SSD_LAYERS=n (tests): exactly n groups go to the drive, whatever fits.
    std::vector<ggml_tensor*> on_ssd;
    std::vector<ggml_tensor*> cold_inplace;                 // split layers' RAM parts read from the model file (RAM short)
    {
        std::map<const ggml_tensor*, const Source*> src_of;
        for (const Source& s : sources) src_of[s.t] = &s;
        size_t ram_need = 0;
        for (ggml_tensor* t : on_cpu) ram_need += ggml_backend_buft_get_alloc_size(cpu_buft, t);
        size_t free_ram = 0, total_ram = 0;
        if (ggml_backend_dev_t cd = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) ggml_backend_dev_memory(cd, &free_ram, &total_ram);
        free_ram = free_ram > igpu_taken ? free_ram - igpu_taken : 0;   // what integrated graphics borrow is RAM too
        size_t ram_budget = 0;
        if (opt.ram_budget_mb > 0) ram_budget = (size_t)opt.ram_budget_mb << 20;
        else if (free_ram) {
            // The margin is for programs opened after the load: what's open now is already out of free_ram. 0.9.13: 3 GB or
            // 12% of RAM (0.9.11 kept 25% up to 40 GB, after a 32 GB work PC with a browser and mail open was paged out with
            // 1.5 GB kept; on a PC that runs models that left 7.8 GB of 31 unused and read 27 GB from a SATA drive instead).
            // ram_keep_mb (the setup screen's "RAM to keep free") sets it by hand.
            const size_t margin = opt.ram_keep_mb > 0 ? (size_t)opt.ram_keep_mb << 20 : std::max((size_t)3 << 30, (size_t)(total_ram * 0.12));
            // the KV cache and compute memory of the layers on the CPU come out of RAM too
            size_t kv_ram = 0;
            for (int il = 0; il < nl_all; ++il) kv_ram += kv_gpu[il] ? kv_part(il) : layer_mem(il);
            const size_t other = margin + kv_ram + ((size_t)1 << 30);
            ram_budget = free_ram > other ? free_ram - other : 0;
#ifdef _WIN32
            // and what Windows can still promise (RAM and page file together, less what programs have asked for
            // already), less 4 GB: near that limit Windows grows the page file and pages programs out
            MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
            if (GlobalMemoryStatusEx(&ms) && ms.ullAvailPageFile > 0) {
                const size_t commit_left = ms.ullAvailPageFile > ((uint64_t)4 << 30) ? (size_t)(ms.ullAvailPageFile - ((uint64_t)4 << 30)) : 0;
                if (commit_left < ram_budget) {
                    std::fprintf(stderr, "RAM: Windows can promise %.1f GB more (programs have asked for %.1f of %.1f GB, page file included): "
                                 "keeping the model's RAM part under %.1f GB\n", ms.ullAvailPageFile / 1e9,
                                 (ms.ullTotalPageFile - ms.ullAvailPageFile) / 1e9, ms.ullTotalPageFile / 1e9, commit_left / 1e9);
                    ram_budget = commit_left;
                }
            }
#endif
        }
        int forced = -1;
        if (const char* e = std::getenv("TIERLM_SSD_LAYERS")) forced = std::atoi(e);
        const char* off_env = std::getenv("TIERLM_SSD");             // TIERLM_SSD=0: never (tests)
        const int force_cold = std::getenv("TIERLM_COLD_MAPPED") ? std::atoi(std::getenv("TIERLM_COLD_MAPPED")) : -1;   // tests
        const bool want = opt.ssd != 0 && !(off_env && std::string(off_env) == "0") && (forced > 0 || force_cold > 0 || (opt.ssd == 1 && ram_budget && ram_need > ram_budget) ||
                                           (opt.ssd < 0 && ram_budget && ram_need > ram_budget));
        if (want) {
            // Groups that can go: per layer, its expert tensors (MoE), else all of its weights; in the file's layout.
            struct Cand { int layer; bool experts; float use; std::vector<ggml_tensor*> t; size_t bytes = 0; };
            std::map<std::pair<int, int>, Cand> cand;                 // (0 experts / 1 other, layer)
            std::vector<Cand> first;                                  // tables looked up by row: the drive suits them best
            for (ggml_tensor* t : on_cpu) {
                const std::string n = ggml_get_name(t);
                if (n == "per_layer_token_embd.weight" && src_of.count(t)) {
                    Cand c; c.layer = -1; c.experts = true; c.use = -1; c.t.push_back(t); c.bytes = ggml_nbytes(t);
                    first.push_back(c);
                    continue;
                }
                if (n.compare(0, 4, "blk.") != 0 || n.find("tier_") != std::string::npos || !src_of.count(t) || bf16_conv.count(t)) continue;
                if (n.size() > 5 && (n.compare(n.size() - 5, 5, ".cold") == 0 || n.compare(n.size() - 4, 4, ".hot") == 0)) continue;
                const int l = std::atoi(n.c_str() + 4);
                const bool ex = n.find("_exps") != std::string::npos;
                Cand& c = cand[{ex ? 0 : 1, l}];
                c.layer = l; c.experts = ex;
                c.t.push_back(t);
                c.bytes += ggml_nbytes(t);
            }
            std::vector<Cand> order;
            for (auto& [k, c] : cand) {
                c.use = 0;
                if (c.experts && usage.size() == (size_t)hp.n_layer * E && c.layer < hp.n_layer)
                    for (int e = 0; e < E; ++e) c.use += usage[(size_t)c.layer * E + e];
                order.push_back(c);
            }
            std::stable_sort(order.begin(), order.end(), [](const Cand& a, const Cand& b) {
                if (a.experts != b.experts) return a.experts;            // expert layers first
                if (a.use != b.use) return a.use < b.use;                // the least used first
                return a.layer < b.layer;
            });
            order.insert(order.begin(), first.begin(), first.end());
            std::set<const ggml_tensor*> moved;
            std::set<int> ssd_layer_set;
            int taken = 0;
            for (const Cand& c : order) {
                // Tables looked up by row (the n-gram table) go to the drive once RAM is short; expert layers only when
                // they can't fit at all (more than the PC's RAM less 3 GB): Windows makes room for weights a little over
                // the budget above, and running them from RAM is much faster (see the RAM parts of split layers below).
                // (0.9.11: less 6 GB or 20% of RAM, not 3 GB: see the margin above; and never past the budget's own
                // limit when Windows can't promise more)
                // Below 48 GB of RAM not at all: there the model's RAM part keeps to the budget, and expert layers go to
                // the drive like the rest (a 32 GB PC with an RTX 5080 held 23.1 GB of Qwen4 in RAM and stopped responding).
                const size_t keep = std::max((size_t)6 << 30, (size_t)(total_ram * 0.12));
                size_t relaxed = total_ram >= ((size_t)48 << 30) && total_ram > keep ? total_ram - keep : 0;
#ifdef _WIN32
                { MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
                  if (GlobalMemoryStatusEx(&ms) && ms.ullAvailPageFile > ((uint64_t)4 << 30)) relaxed = std::min(relaxed, (size_t)(ms.ullAvailPageFile - ((uint64_t)4 << 30))); }
#endif
                if (forced >= 0 ? taken >= forced : ram_need <= (c.layer < 0 ? ram_budget : std::max(ram_budget, relaxed))) break;
                for (ggml_tensor* t : c.t) { moved.insert(t); on_ssd.push_back(t); ram_need -= std::min(ram_need, ggml_backend_buft_get_alloc_size(cpu_buft, t)); }
                if (c.layer >= 0) ssd_layer_set.insert(c.layer); else m->place_.ssd_ngram = true;
                ++taken;
            }
            if (!moved.empty()) {
                std::vector<ggml_tensor*> keep;
                for (ggml_tensor* t : on_cpu) if (!moved.count(t)) keep.push_back(t);
                on_cpu.swap(keep);
            }
            // Still too much, and the layers are split between VRAM and RAM (their RAM parts are made at load, so they
            // aren't in the file to read from): the least-used layers' RAM parts become the file's own expert tensors,
            // read where they are, as used. The picks still go to the experts in VRAM first; the ones in RAM are read
            // from the file, which Windows keeps in spare RAM and can drop when short (without writing it to its page
            // file, as it would the RAM part's memory: that is what slowed a 64 GB PC down to a crawl).
            // Only when it can't fit at all (more than the PC's RAM less 3 GB): measured on a 64 GB PC with Flash-Next, RAM parts
            // 10 GB over the usual budget still ran at 48 tok/s held in RAM (Windows makes room), against 31 read from the file.
            const bool cannot_fit = total_ram && ram_need + ((size_t)3 << 30) > total_ram;
            if (((forced < 0 && cannot_fit && force_cold != 0) || force_cold > 0) && !hot_layers.empty()) {   // (TIERLM_COLD_MAPPED=0: never)
                struct Cold { float use; int layer; size_t bytes; };
                std::vector<Cold> cs;
                for (auto& [l, hl] : hot_layers) {
                    bool ok = true;
                    size_t bytes = 0;
                    for (const HotSplit& sp : hl.parts) {
                        auto it = src_of.find(sp.orig);
                        if (it == src_of.end() || it->second->offset % 32 != 0) ok = false;
                        bytes += ggml_backend_buft_get_alloc_size(cpu_buft, sp.cold);
                    }
                    if (!ok) continue;
                    float use = 0;
                    std::vector<char> hot(E, 0);
                    for (int e : hl.ids) hot[e] = 1;
                    for (int e = 0; e < E; ++e) if (!hot[e]) use += usage[(size_t)l * E + e];
                    cs.push_back({use, l, bytes});
                }
                std::stable_sort(cs.begin(), cs.end(), [](const Cold& a, const Cold& b) { return a.use < b.use; });
                std::set<const ggml_tensor*> gone;
                for (const Cold& c : cs) {
                    if (force_cold > 0 ? m->place_.cold_mapped_layers >= force_cold : ram_need <= ram_budget) break;
                    HotLayer& hl = hot_layers[c.layer];
                    for (HotSplit& sp : hl.parts) { gone.insert(sp.cold); cold_inplace.push_back(sp.orig); sp.cold = sp.orig; }
                    hl.cold_mapped = true;
                    ram_need -= std::min(ram_need, c.bytes);
                    ++m->place_.cold_mapped_layers;
                }
                if (!gone.empty()) {
                    std::vector<ggml_tensor*> keep;
                    for (ggml_tensor* t : on_cpu) if (!gone.count(t)) keep.push_back(t);
                    on_cpu.swap(keep);
                    std::fprintf(stderr, "RAM: the experts in RAM of %d split layers are read from the model's file as used "
                                 "(RAM is too small to hold them all)\n", m->place_.cold_mapped_layers);
                }
            }
            m->place_.ssd_layers = (int)ssd_layer_set.size();
            if (forced < 0 && ram_need > ram_budget)
                std::fprintf(stderr, "note: the weights left for RAM (%.1f GB) are still more than it has room for (%.1f GB)\n",
                             ram_need / 1e9, ram_budget / 1e9);
        }
        if (!on_cpu.empty()) {
            m->place_.ram_need = ram_need + ((size_t)1 << 30);
            m->place_.ram_free = free_ram;
            if (const char* e = std::getenv("TIERLM_TEST_RAM_FREE_MB")) m->place_.ram_free = (uint64_t)std::atoll(e) << 20;   // tests: the warning
        }
    }
    auto alloc = [&](ggml_backend_buffer_type_t buft, std::vector<ggml_tensor*>& ts, uint64_t& bytes) {
        if (ts.empty()) return;
        ggml_backend_buffer* b = ggml_backend_buft_alloc_buffer_n(buft, ts.data(), (int)ts.size());
        if (!b) throw std::runtime_error(std::string("not enough memory for the weights in ") + ggml_backend_buft_name(buft));
        ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        bytes += ggml_backend_buffer_get_size(b);
        m->wbufs_.push_back(b);
    };
    // Weights the CPU computes with are stored in ggml's repacked layout where it has one (Q4_0, Q4_K, IQ4_NL, and
    // Q2_K with AVX-512, on x86): blocks of several rows interleaved, which its matrix kernels read faster. Only for
    // weights used in matrix multiplies (not the embedding table, which is looked up by row). TIERLM_NO_REPACK=1 or
    // LoadOptions::repack = false keeps the plain layout.
    // The weights in RAM in pinned (page-locked) memory, from the first GPU's engine when that's CUDA: the GPU
    // copies them over at full PCIe speed for a long prompt (ggml's op offload) and for the live VRAM experts.
    // From ordinary memory the driver goes through a staging copy: about 10 GB/s on the RTX 5090 (a 2,048-token
    // batch of Flash-Next spent 3 s copying its 28 GB of RAM experts). Only with room to spare (pinned memory can't
    // be paged out: Windows needs what's left), and ggml falls back to ordinary memory if pinning fails.
    // TIERLM_PIN_WEIGHTS=0: never, =1: whenever there's a CUDA GPU.
    // a dedicated (not integrated) GPU on Vulkan: AMD's and Intel's cards, NVIDIA's when chosen as Vulkan
    const bool vk_gpu = G > 0 && std::strncmp(ggml_backend_dev_name(ggml_backend_get_device(m->gpus_[0])), "Vulkan", 6) == 0 &&
                        !m->integrated_gpu();
    ggml_backend_buffer_type_t pin_buft = nullptr;
    {
        const char* e = std::getenv("TIERLM_PIN_WEIGHTS");
        ggml_backend_dev_t gd = G > 0 ? ggml_backend_get_device(m->gpus_[0]) : nullptr;
        const bool cuda = gd && cuda_like(ggml_backend_dev_name(gd));
        // (0.9.12) Vulkan's pinned host memory too, on a dedicated card, so the card takes the RAM experts' prompt
        // work there as well: an RTX 5090 on Vulkan, capped like a 16 GB card, Qwen4 IQ3_XXS at 256K, 512-token
        // batches: 2,900 tok/s against 1,786 unpinned, replies the same (68). Not with 2,048-token batches there:
        // their working memory took 4 expert layers off the card and replies fell to 60 (see the batch, below).
        const bool vk = gd && std::strncmp(ggml_backend_dev_name(gd), "Vulkan", 6) == 0;
        const bool room = m->place_.ram_free >= m->place_.ram_need + ((uint64_t)8 << 30);
        const bool want = e ? std::strcmp(e, "0") != 0 && (cuda || (vk && !m->integrated_gpu() && !on_cpu.empty()))
                            : (cuda || vk) && room && !on_cpu.empty() && !m->integrated_gpu();
        if (want) pin_buft = ggml_backend_dev_host_buffer_type(gd);
        // Too little RAM to pin them (the RTX 5080 PC with 31 GB, Qwen3.8-27B Q8_0: 15.9 GB of layers in RAM), a layer
        // split still lends its RAM layers' prompt work to the card (pin_cpu_layers): the copies come from ordinary
        // memory, at the driver's staging speed instead of PCIe's, but a prompt read on the CPU was 20 tok/s. So the
        // weights stay in the file's layout here too (the card can't read a repacked tensor). TIERLM_LEND=0: as before.
        const char* le = std::getenv("TIERLM_LEND");
        m->lend_plain_ = !want && cuda && G == 1 && !m->integrated_gpu() && !on_cpu.empty() &&
                         m->place_.mode == "layers" && !(le && !std::strcmp(le, "0"));
    }
    // ... and then not repacked for the CPU (below): the GPU can't read a repacked tensor, so it can't take over the
    // RAM weights' work for a prompt. gpt-oss-120b on the RTX 5090 (38 GB of experts in RAM), a 32K prompt: 240 tok/s
    // repacked (all of it on the CPU), 2,149 pinned in the file's layout; replies 41 tok/s against 39-40.
    std::vector<ggml_tensor*> on_repack;
    ggml_backend_buffer_type_t repack_buft = nullptr;
    if (opt.repack && !std::getenv("TIERLM_NO_REPACK") && !pin_buft && !m->lend_plain_) {
        ggml_backend_dev_t cdev = ggml_backend_get_device(m->cpu_);
        auto get_extra = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(cdev), "ggml_backend_dev_get_extra_bufts");
        for (ggml_backend_buffer_type_t* p = get_extra ? get_extra(cdev) : nullptr; p && *p; ++p)
            if (std::string(ggml_backend_buft_name(*p)).find("REPACK") != std::string::npos) repack_buft = *p;
        ggml_backend_buffer_t probe = repack_buft ? ggml_backend_buft_alloc_buffer(repack_buft, 0) : nullptr;
        if (probe) {
            ggml_init_params tp{ 16 * ggml_tensor_overhead(), nullptr, /*no_alloc=*/true };
            ggml_context* tc = ggml_init(tp);
            std::vector<ggml_tensor*> keep;
            for (ggml_tensor* t : on_cpu) {
                const std::string n = ggml_get_name(t);
                const bool matmul = ggml_n_dims(t) >= 2 && t->ne[1] > 1 && n.find("embd") == std::string::npos &&
                                    n.find("embed") == std::string::npos && n.find("norm") == std::string::npos &&
                                    n.find("conv1d") == std::string::npos && n.find("tier_") == std::string::npos &&
                                    // live hot experts copy experts out of the RAM part into VRAM, which needs the
                                    // file's layout (a repacked tensor can't be read back)
                                    !(live && n.size() > 5 && n.compare(n.size() - 5, 5, ".cold") == 0);
                bool ok = false;
                if (matmul) {                             // would the CPU engine run a multiply with it repacked?
                    ggml_reset(tc);
                    ggml_tensor* w = ggml_dup_tensor(tc, t);
                    w->buffer = probe;
                    ggml_tensor* op;
                    if (t->ne[2] > 1) {                   // experts
                        ggml_tensor* x = ggml_new_tensor_3d(tc, GGML_TYPE_F32, t->ne[0], 1, 8);
                        ggml_tensor* ids = ggml_new_tensor_2d(tc, GGML_TYPE_I32, 1, 8);
                        op = ggml_mul_mat_id(tc, w, x, ids);
                    } else {
                        op = ggml_mul_mat(tc, w, ggml_new_tensor_2d(tc, GGML_TYPE_F32, t->ne[0], 8));
                    }
                    ok = ggml_backend_dev_supports_op(cdev, op);
                }
                (ok ? on_repack : keep).push_back(t);
            }
            on_cpu.swap(keep);
            ggml_free(tc);
            ggml_backend_buffer_free(probe);
        }
    }
    {
        m->place_.gpus.resize(G);
        for (int d = 0; d < G; ++d) {
            m->place_.gpus[d].name = ggml_backend_dev_name(ggml_backend_get_device(m->gpus_[d]));
            alloc(bufts[d], on_dev[d], m->place_.gpus[d].weights);
            m->place_.gpu_weights += m->place_.gpus[d].weights;
        }
        // (0.9.13) The VRAM parts of the live layers in the lent region (see Model::lend_). Each: its own experts and
        // the zero expert from the start of a piece, mapped now up to the end of the piece they end in (the rest of
        // that piece is lent room that's always there), then room for every other expert of its layer, mapped as
        // experts are lent.
        if (!lend_th.empty()) {
            const size_t g = lend_gran;
            auto up = [g](size_t x) { return (x + g - 1) / g * g; };
            size_t va = 0;
            for (const LendTh& lt : lend_th) {
                const size_t per = lt.hot->nb[2], own = ggml_nbytes(lt.hot), cap = (size_t)(E - (lt.hot->ne[2] - 1)) * per;
                va += up(own + cap) + g;
            }
            m->lend_buf_ = lend_alloc(lend_dev, va);
            if (!m->lend_buf_) throw std::runtime_error("not enough memory for the weights in CUDA (the lent region's address range)");
            ggml_backend_buffer_set_usage(m->lend_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            char* base = (char*)ggml_backend_buffer_get_base(m->lend_buf_);
            ggml_init_params lp{ (lend_th.size() + 8) * ggml_tensor_overhead(), nullptr, /*no_alloc=*/true };
            m->lend_ctx_ = ggml_init(lp);
            size_t cursor = 0, mapped = 0;
            for (const LendTh& lt : lend_th) {
                ggml_tensor* th = lt.hot;
                const int H = (int)th->ne[2] - 1;
                const size_t per = th->nb[2], own = ggml_nbytes(th), cap = (size_t)(E - H) * per;
                const size_t perm_end = up(cursor + own);
                if (!m->lend_commit_(m->lend_buf_, cursor, perm_end - cursor))
                    throw std::runtime_error("not enough memory for the weights in CUDA (the lent region)");
                mapped += perm_end - cursor;
                th->buffer = m->lend_buf_;
                th->data = base + cursor;
                ggml_tensor* v = ggml_new_tensor_3d(m->lend_ctx_, th->type, th->ne[0], th->ne[1], th->ne[2] + (E - H));
                ggml_set_name(v, (std::string(ggml_get_name(th)) + ".lend").c_str());
                v->buffer = m->lend_buf_;
                v->data = th->data;
                LendPart lp2;
                lp2.view = v; lp2.at = cursor + own; lp2.per = per; lp2.perm = perm_end - (cursor + own); lp2.mapped = lp2.perm; lp2.cap = cap;
                lend_info[th] = lp2;
                cursor = up(cursor + own + cap);
            }
            m->place_.gpus[0].weights += mapped;
            m->place_.gpu_weights += mapped;
            m->lend_gran_ = g;
            std::fprintf(stderr, "VRAM lent to experts: %zu VRAM parts in a %.1f GB address range, %.2f GB of it mapped now\n",
                         lend_th.size(), va / 1e9, mapped / 1e9);
        }
        if (pin_buft) {                                        // (see pin_buft above)
            const size_t before = m->place_.cpu_weights;
            alloc(pin_buft, on_cpu, m->place_.cpu_weights);
            m->place_.pinned_weights = m->wbufs_.empty() || !ggml_backend_buffer_is_host(m->wbufs_.back()) ||
                std::strcmp(ggml_backend_buffer_name(m->wbufs_.back()), ggml_backend_buft_name(pin_buft)) != 0 ? 0 : m->place_.cpu_weights - before;
            std::fprintf(stderr, "RAM: %.1f GB of weights %s\n", (m->place_.cpu_weights - before) / 1e9,
                         m->place_.pinned_weights ? "pinned" : "in ordinary memory (pinning failed)");
            if (!m->place_.pinned_weights && m->place_.mode == "layers" && G == 1 && !vk_gpu) m->lend_plain_ = !std::getenv("TIERLM_LEND") || std::strcmp(std::getenv("TIERLM_LEND"), "0") != 0;
            on_cpu.clear();
            // Prompt batch size "auto" (0): 2,048 when the RAM weights are pinned, so a long prompt goes in batches big
            // enough for the GPU to take over their work (from cold_offload_min_ tokens); 256 otherwise.
            if (opt.batch <= 0 && m->place_.pinned_weights > 0 && !hp.ink) m->batch_ = std::min(vk_gpu ? 512 : 2048, std::max(256, max_ctx));   // (Inkling 2: see batch_span_)
        }
        // (0.9.12) On a dedicated Vulkan card, prompts go in batches of 512 rather than 256 either way: the same
        // working memory there and the same replies, prompts read 80% faster (1,786 tok/s against 980, as above)
        if (opt.batch <= 0 && vk_gpu && !hp.ink) m->batch_ = std::max(m->batch_, std::min(512, std::max(256, max_ctx)));
        alloc(cpu_buft, on_cpu, m->place_.cpu_weights);
        // (lend_plain_, above: the same prompt batches as pinned weights, so the RAM layers are copied over fewer times)
        if (m->lend_plain_ && opt.batch <= 0 && !hp.ink) m->batch_ = std::min(2048, std::max(256, max_ctx));
        if (!on_repack.empty()) alloc(repack_buft, on_repack, m->place_.cpu_weights);
    }
    m->place_.repacked = (int)on_repack.size();
    // The SSD tier's weights: mapped from the model's own file where it is (ssd_dir empty), or from tierlm's copy of
    // just those weights in ssd_dir (written now if it isn't there or doesn't match this model).
    std::set<const ggml_tensor*> ssd_set(on_ssd.begin(), on_ssd.end());
    size_t copy_total = 0;                                   // bytes copied to the drive now (progress)
    if (!on_ssd.empty()) {
        std::map<const ggml_tensor*, const Source*> src_of;
        for (const Source& s : sources) src_of[s.t] = &s;
        std::string ssd_dir = opt.ssd_dir;
        if (const char* e = std::getenv("TIERLM_SSD_DIR"); e && ssd_dir.empty()) ssd_dir = e;   // tests
        bool in_place = ssd_dir.empty();
        for (ggml_tensor* t : on_ssd) if (src_of.at(t)->offset % 32 != 0) in_place = false;   // ggml needs aligned data
        auto map_into = [&](const std::string& file, const std::vector<std::pair<ggml_tensor*, size_t>>& at) {
            auto mf = std::make_unique<MappedFile>();
            mf->open(file);
            ggml_backend_buffer_t b = ggml_backend_cpu_buffer_from_ptr((void*)mf->data(), mf->size());
            if (!b) throw std::runtime_error("cannot use " + file + " for the SSD tier");
            ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (auto [t, off] : at) {
                if (off + ggml_nbytes(t) > mf->size()) throw std::runtime_error(file + " is shorter than expected");
                ggml_backend_tensor_alloc(b, t, (char*)mf->data() + off);
                m->place_.ssd_weights += ggml_nbytes(t);
            }
            m->wbufs_.push_back(b);
            m->maps_.push_back(std::move(mf));
            m->place_.ssd_file = file;
        };
        {
            if (in_place) {
                std::map<int, std::vector<std::pair<ggml_tensor*, size_t>>> by_part;
                for (ggml_tensor* t : on_ssd) by_part[src_of.at(t)->part].push_back({t, src_of.at(t)->offset});
                for (auto& [part, at] : by_part) map_into(paths.at(part), at);
            } else {
                // The copies: a text header naming each tensor, then the tensors, each at a 4 KB boundary. Tables looked
                // up by row (Flash-Next's n-gram table, 35 GB) get a file of their own, written once; the expert layers
                // another, named after which layers it holds, so trying other settings (Find the fastest settings)
                // doesn't rewrite tens of GB each time. The last few layer sets are kept.
                const std::string dir = ssd_dir.empty() ? std::filesystem::u8path(path).parent_path().u8string() : ssd_dir;
                const std::string stem = std::filesystem::u8path(path).stem().u8string();
                unsigned long long model_bytes = 0;
                for (const auto& pp : paths) { std::error_code ec; model_bytes += std::filesystem::file_size(std::filesystem::u8path(pp), ec); }
                std::vector<ggml_tensor*> tables, layers;
                for (ggml_tensor* t : on_ssd) (std::string(ggml_get_name(t)) == "per_layer_token_embd.weight" ? tables : layers).push_back(t);
                size_t want_all = 0;
                for (ggml_tensor* t : on_ssd) want_all += ggml_nbytes(t);
                bool wrote = false;
                auto use_copy = [&](const std::vector<ggml_tensor*>& ts, bool is_tables) {
                    std::string head = "tierlm-ssd 1\nmodel " + std::filesystem::u8path(path).filename().u8string() + " " + std::to_string(model_bytes) + "\n";
                    for (ggml_tensor* t : ts) head += std::string(ggml_get_name(t)) + " " + std::to_string(ggml_nbytes(t)) + "\n";
                    head += "end\n";
                    uint64_t hsh = 1469598103934665603ull;                     // FNV-1a of the header: which tensors
                    for (unsigned char ch : head) { hsh ^= ch; hsh *= 1099511628211ull; }
                    char tag[24];
                    std::snprintf(tag, sizeof tag, "%08llx", (unsigned long long)(hsh & 0xffffffffull));
                    const std::string file = (std::filesystem::u8path(dir) / (stem + (is_tables ? ".tables" : std::string(".") + tag) + ".tierlm-ssd")).u8string();
                    std::vector<std::pair<ggml_tensor*, size_t>> at;
                    size_t off = GGML_PAD(head.size(), 4096);
                    for (ggml_tensor* t : ts) { at.push_back({t, off}); off = GGML_PAD(off + ggml_nbytes(t), 4096); }
                    const size_t want_size = off;
                    bool ok = false;
                    {
                        std::error_code ec;
                        if (std::filesystem::file_size(std::filesystem::u8path(file), ec) == want_size && !ec) {
                            std::ifstream f(std::filesystem::u8path(file), std::ios::binary);
                            std::string got(head.size(), '\0');
                            ok = f.read(got.data(), (std::streamsize)got.size()) && got == head;
                        }
                    }
                    if (!ok) {
                        std::error_code ec;
                        std::filesystem::create_directories(std::filesystem::u8path(dir), ec);
                        // room: the old single-file copy (tierlm 0.8.2) and the oldest layer sets go first
                        std::filesystem::remove(std::filesystem::u8path(dir) / (stem + ".tierlm-ssd"), ec);
                        if (!is_tables) {
                            std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> olds;
                            for (const auto& de : std::filesystem::directory_iterator(std::filesystem::u8path(dir), ec)) {
                                const std::string fn = de.path().filename().u8string();
                                if (fn.size() > stem.size() + 12 && fn.compare(0, stem.size() + 1, stem + ".") == 0 &&
                                    fn.find(".tables.") == std::string::npos && fn.size() >= 11 && fn.compare(fn.size() - 11, 11, ".tierlm-ssd") == 0)
                                    olds.push_back({de.last_write_time(ec), de.path()});
                            }
                            std::sort(olds.begin(), olds.end());
                            while (olds.size() > 2) { std::filesystem::remove(olds.front().second, ec); olds.erase(olds.begin()); }
                        }
                        unsigned long long fr = 0, tot = 0;
                        if (drive_space(dir, fr, tot) && fr < want_size + ((unsigned long long)1 << 30))
                            throw std::runtime_error("the SSD tier needs " + std::to_string((want_size + (1ull << 30) - 1) >> 30) + " GB free on the drive of " +
                                                     dir + "; it has " + std::to_string(fr >> 30) + " GB");
                        std::fprintf(stderr, "SSD tier: copying %.1f GB of weights to %s (once)\n", want_size / 1e9, file.c_str());
                        const std::string tmp = file + ".part";
                        {
                            std::ofstream o(std::filesystem::u8path(tmp), std::ios::binary | std::ios::trunc);
                            if (!o) throw std::runtime_error("cannot write " + tmp);
                            std::vector<char> pad(4096, 0), buf((size_t)64 << 20);
                            o.write(head.data(), (std::streamsize)head.size());
                            size_t pos = head.size();
                            std::vector<std::ifstream> in;
                            for (const auto& pp : paths) in.emplace_back(std::filesystem::u8path(pp), std::ios::binary);
                            for (auto [t, toff] : at) {
                                o.write(pad.data(), (std::streamsize)(toff - pos)); pos = toff;
                                const Source* sr = src_of.at(t);
                                auto& f = in.at(sr->part);
                                f.seekg((std::streamoff)sr->offset);
                                for (size_t left = ggml_nbytes(t); left; ) {
                                    const size_t n = std::min(left, buf.size());
                                    if (!f.read(buf.data(), (std::streamsize)n)) throw std::runtime_error("short read on " + paths.at(sr->part));
                                    o.write(buf.data(), (std::streamsize)n);
                                    left -= n; pos += n; copy_total += n;
                                    if (opt.progress) opt.progress(0.5f * (float)((double)copy_total / (double)std::max<size_t>(want_all, 1)));
                                }
                            }
                            o.write(pad.data(), (std::streamsize)(want_size - pos));
                            if (!o) throw std::runtime_error("writing " + tmp + " failed (drive full?)");
                        }
                        // On the drive now, not later: Windows would otherwise write it out over the next minutes,
                        // while the model runs (and is measured), slowing down everything that reads the drives.
                        flush_to_disk(tmp);
                        std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(file), ec);
                        if (ec) throw std::runtime_error("cannot rename " + tmp + ": " + ec.message());
                        wrote = true;
                    }
                    map_into(file, at);
                };
                if (!tables.empty()) use_copy(tables, true);
                if (!layers.empty()) use_copy(layers, false);
                (void)wrote;
            }
        }
        std::fprintf(stderr, "SSD tier: %s%d layers, %.1f GB, read as needed from %s\n", m->place_.ssd_ngram ? "the n-gram table + " : "", m->place_.ssd_layers,
                     m->place_.ssd_weights / 1e9, m->place_.ssd_file.c_str());
    }
    m->weights_bytes_ = m->place_.gpu_weights + m->place_.cpu_weights + m->place_.ssd_weights;
    m->place_.layers = hp.n_layer;
    if (G) {
        std::set<const ggml_tensor*> vram;
        for (const auto& v : on_dev) vram.insert(v.begin(), v.end());
        // per layer: every one of its weights is in VRAM (for layers without the named part: Nemotron-H's layers each
        // hold one of Mamba, attention or experts, so most have no attention norm and no experts)
        std::vector<char> layer_all(hp.n_layer, 1);
        for (ggml_tensor* t = ggml_get_first_tensor(m->wctx_); t; t = ggml_get_next_tensor(m->wctx_, t)) {
            int l = -1;
            if (skip_load.count(t)) continue;                                // (not loaded: packed or rearranged)
            if (std::sscanf(ggml_get_name(t), "blk.%d.", &l) == 1 && l >= 0 && l < hp.n_layer && !vram.count(t)) layer_all[l] = 0;
        }
        for (int i = 0; i < hp.n_layer; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            auto has = [&](const char* n) { return ggml_get_tensor(m->wctx_, (b + n).c_str()) != nullptr; };
            auto in_vram = [&](const char* n) {
                ggml_tensor* t = ggml_get_tensor(m->wctx_, (b + n).c_str());
                return t && vram.count(t) > 0;
            };
            m->place_.attn_gpu += (has("attn_norm.weight") || has("hc_attn_norm.weight"))
                                      ? in_vram("attn_norm.weight") || in_vram("hc_attn_norm.weight")   // (Flash-Next: its mixer's norm)
                                      : (bool)layer_all[i];
            const char* fn = hp.n_expert > 0 ? "ffn_down_exps.weight" : "ffn_up.weight";
            const bool f = has(fn) ? in_vram(fn) : (bool)layer_all[i];
            m->place_.ffn_gpu += f;
            m->place_.ffn_vram.push_back(f);
        }
        if (use_hot) {
            m->place_.hot.assign(hp.n_layer, {});
            for (int i = 0; i < hp.n_layer; ++i) {
                m->place_.hot[i] = hot_ids[i];
                m->place_.hot_experts += (int)hot_ids[i].size();
            }
        }
    }

    if (!cold_inplace.empty()) {                            // (see "RAM: ..." above) mapped from the model's own file
        std::map<const ggml_tensor*, const Source*> src_of;
        for (const Source& s : sources) src_of[s.t] = &s;
        std::map<int, std::vector<std::pair<ggml_tensor*, size_t>>> by_part;
        for (ggml_tensor* t : cold_inplace) by_part[src_of.at(t)->part].push_back({t, src_of.at(t)->offset});
        {
            for (auto& [part, at] : by_part) {
                auto mf = std::make_unique<MappedFile>();
                mf->open(paths.at(part));
                ggml_backend_buffer_t b = ggml_backend_cpu_buffer_from_ptr((void*)mf->data(), mf->size());
                if (!b) throw std::runtime_error("cannot map " + paths.at(part));
                ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                for (auto [t, off] : at) {
                    if (off + ggml_nbytes(t) > mf->size()) throw std::runtime_error(paths.at(part) + " is shorter than expected");
                    ggml_backend_tensor_alloc(b, t, (char*)mf->data() + off);
                }
                m->wbufs_.push_back(b);
                m->maps_.push_back(std::move(mf));
            }
        }
    }
    // ---- stream every tensor's data from its file into wherever the tier loader put it ----
    std::vector<std::ifstream> files;
    for (const auto& p : paths) {
        files.emplace_back(std::filesystem::u8path(p), std::ios::binary);   // UTF-8 path, also on Windows
        if (!files.back()) throw std::runtime_error("cannot open " + p);
    }
    std::vector<char> chunk;
    // The VRAM part and the RAM part of a split expert tensor, put together here, kept from tensor to tensor (not made
    // and zeroed again for each: for gpt-oss-120b that took longer than reading the file). Freed when the load ends:
    // kept for good (static, in 0.8.8) they held up to one expert tensor's size of RAM (about 0.8 GB for Flash-Next
    // Q4_K_M) that the model's own RAM part then lacked.
    std::vector<char> hb, cb;
    std::map<const ggml_tensor*, std::pair<const HotLayer*, const HotSplit*>> split_of;
    std::map<const ggml_tensor*, ggml_tensor*> bias_copy;
    for (const auto& [l, hl] : hot_layers) {
        for (const HotSplit& sp : hl.parts) split_of[sp.orig] = {&hl, &sp};
        for (const auto& [orig, vram] : hl.bias) bias_copy[orig] = vram;
        // Each expert's place in the VRAM part and the RAM part; picks that live in the other part go to the zero expert.
        const int H = (int)hl.ids.size();
        std::vector<int32_t> mh(E, H), mc(E, E - H);
        std::vector<float> mk(E, 0.0f);
        int ci = 0;
        std::vector<char> is_hot(E, 0);
        for (int k = 0; k < H; ++k) { mh[hl.ids[k]] = k; mk[hl.ids[k]] = 1.0f; is_hot[hl.ids[k]] = 1; }
        for (int e = 0; e < E; ++e) if (!is_hot[e]) mc[e] = ci++;
        // read from the file: every expert at its own index, and no zero expert (E: none, see skip_zero_ids)
        if (hl.cold_mapped) for (int e = 0; e < E; ++e) mc[e] = is_hot[e] ? E : e;
        ggml_backend_tensor_set(hl.map_hot, mh.data(), 0, ggml_nbytes(hl.map_hot));
        ggml_backend_tensor_set(hl.map_cold, mc.data(), 0, ggml_nbytes(hl.map_cold));
        ggml_backend_tensor_set(hl.mask, mk.data(), 0, ggml_nbytes(hl.mask));
        std::vector<float> hb(E);
        for (int e = 0; e < E; ++e) hb[e] = is_hot[e] ? 0.0f : -1e9f;
        ggml_backend_tensor_set(hl.map_hot_g, mh.data(), 0, ggml_nbytes(hl.map_hot_g));
        ggml_backend_tensor_set(hl.hot_bias_g, hb.data(), 0, ggml_nbytes(hl.hot_bias_g));
        if (hl.hot_mask_g) ggml_backend_tensor_set(hl.hot_mask_g, mk.data(), 0, ggml_nbytes(hl.hot_mask_g));
    }
    size_t total_bytes = 0, done_bytes = 0, next_report = 0;
    for (const Source& s : sources) if ((s.t->buffer && !ssd_set.count(s.t)) || split_of.count(s.t)) total_bytes += ggml_nbytes(s.t);
    // after a copy to the drive: the copy was the first half of the progress bar, reading the rest the second
    const float pbase = copy_total ? 0.5f : 0.0f, pscale = copy_total ? 0.5f : 1.0f;
    auto report = [&](float f) { if (opt.progress) opt.progress(pbase + pscale * f); };
    double read_s = 0, split_s = 0, set_s = 0;                         // (TIERLM_LOAD_TRACE: where loading's time goes)
    using lclock = std::chrono::steady_clock;
    auto since = [](lclock::time_point t) { return std::chrono::duration<double>(lclock::now() - t).count(); };
    for (const Source& s : sources) {
        if (ssd_set.count(s.t)) continue;                              // read from the drive when used
        if (auto it = split_of.find(s.t); it != split_of.end()) {      // an expert tensor split into VRAM and RAM parts
            const HotLayer& hl = *it->second.first;
            const HotSplit& sp = *it->second.second;
            const size_t n = ggml_nbytes(s.t), per = s.t->nb[2];
            done_bytes += n;
            chunk.resize(n);
            auto& f = files[s.part];
            const auto t_read = lclock::now();
            f.seekg((std::streamoff)s.offset);
            if (!f.read(chunk.data(), (std::streamsize)n)) throw std::runtime_error("short read on " + paths[s.part]);
            read_s += since(t_read);
            // The VRAM part and the RAM part, each put together in hb and cb (above), then set in one go. The last
            // expert of each part is the zero expert.
            const size_t hn = ggml_nbytes(sp.hot), cn = ggml_nbytes(sp.cold);
            const auto t_split = lclock::now();
            if (hb.size() < hn) hb.resize(hn);
            if (!hl.cold_mapped && cb.size() < cn) cb.resize(cn);
            std::vector<char> is_hot(E, 0);
            for (int k = 0; k < (int)hl.ids.size(); ++k) { std::memcpy(hb.data() + (size_t)k * per, chunk.data() + (size_t)hl.ids[k] * per, per); is_hot[hl.ids[k]] = 1; }
            if (hn > hl.ids.size() * per) std::memset(hb.data() + hl.ids.size() * per, 0, hn - hl.ids.size() * per);
            ggml_backend_tensor_set(sp.hot, hb.data(), 0, hn);
            if (!hl.cold_mapped) {                                             // (mapped: the file is it)
                size_t ci = 0;
                for (int e = 0; e < E; ++e)
                    if (!is_hot[e]) std::memcpy(cb.data() + ci++ * per, chunk.data() + (size_t)e * per, per);
                if (cn > ci * per) std::memset(cb.data() + ci * per, 0, cn - ci * per);
                ggml_backend_tensor_set(sp.cold, cb.data(), 0, cn);
            }
            split_s += since(t_split);
            report(total_bytes ? (float)((double)done_bytes / total_bytes) : 1.0f);
            continue;
        }
        if (!s.t->buffer) continue;                                    // not loaded (draft blocks)
        const size_t n = ggml_nbytes(s.t);
        done_bytes += n;
        if (opt.progress && (done_bytes >= next_report || done_bytes == total_bytes)) {
            report(total_bytes ? (float)((double)done_bytes / total_bytes) : 1.0f);
            next_report = done_bytes + total_bytes / 200;
        }
        const bool conv = bf16_conv.count(s.t) != 0;                   // (bf16_q8: the file has BF16, twice as many bytes per row)
        const size_t nf = conv ? (size_t)ggml_nelements(s.t) * 2 : n;
        chunk.resize(nf);
        auto& f = files[s.part];
        const auto t_read = lclock::now();
        f.seekg((std::streamoff)s.offset);
        if (!f.read(chunk.data(), (std::streamsize)nf)) throw std::runtime_error("short read on " + paths[s.part]);
        read_s += since(t_read);
        const auto t_set = lclock::now();
        if (conv) {
            std::vector<char> q(n);
            bf16_to_q8(s.t, chunk.data(), q.data());
            std::memcpy(chunk.data(), q.data(), n);
        }
        ggml_backend_tensor_set(s.t, chunk.data(), 0, n);
        if (auto bc = bias_copy.find(s.t); bc != bias_copy.end()) ggml_backend_tensor_set(bc->second, chunk.data(), 0, n);
        set_s += since(t_set);
    }
    if (!ink_packs.empty()) {                                          // the packs: their parts' bytes one after the other
        std::map<const ggml_tensor*, const Source*> src_of;
        for (const Source& s : sources) src_of[s.t] = &s;
        for (const InkPack& pk : ink_packs) {
            if (!pk.t->buffer) throw std::runtime_error(std::string(ggml_get_name(pk.t)) + " was not placed");
            size_t at = 0;
            for (ggml_tensor* p : pk.parts) {
                const Source* sr = src_of.at(p);
                const size_t n = ggml_nbytes(p);
                const bool conv = bf16_conv.count(p) != 0;
                const size_t nf = conv ? (size_t)ggml_nelements(p) * 2 : n;
                chunk.resize(nf);
                auto& f = files[sr->part];
                f.seekg((std::streamoff)sr->offset);
                if (!f.read(chunk.data(), (std::streamsize)nf)) throw std::runtime_error("short read on " + paths[sr->part]);
                if (conv) { std::vector<char> q(n); bf16_to_q8(p, chunk.data(), q.data()); std::memcpy(chunk.data(), q.data(), n); }
                ggml_backend_tensor_set(pk.t, chunk.data(), at, n);
                at += n;
            }
        }
    }
    std::vector<char>().swap(hb); std::vector<char>().swap(cb); std::vector<char>().swap(chunk);   // (their RAM back now)
    if (std::getenv("TIERLM_LOAD_TRACE"))
        std::fprintf(stderr, "load: reading the file %.1f s, splitting experts between VRAM and RAM %.1f s, copying the rest %.1f s\n",
                     read_s, split_s, set_s);
    // MLA: the per-head key/value expansion rearranged into the layout attention uses (see mla_derive above): read
    // from the file, turned into numbers (whatever the file's type), reordered, and stored.
    if (!mla_derive.empty()) {
        std::map<const ggml_tensor*, const Source*> src_of;
        for (const Source& s : sources) src_of[s.t] = &s;
        auto read_f32 = [&](const ggml_tensor* t) {
            const Source* sr = src_of.at(t);
            std::vector<char> raw(ggml_nbytes(t));
            auto& f = files[sr->part];
            f.seekg((std::streamoff)sr->offset);
            if (!f.read(raw.data(), (std::streamsize)raw.size())) throw std::runtime_error("short read on " + paths[sr->part]);
            std::vector<float> out((size_t)ggml_nelements(t));
            if (t->type == GGML_TYPE_F32) std::memcpy(out.data(), raw.data(), raw.size());
            else {
                const auto* tr = ggml_get_type_traits(t->type);
                if (!tr || !tr->to_float) throw std::runtime_error(std::string("can't read ") + ggml_get_name(t) + " (" + ggml_type_name(t->type) + ")");
                tr->to_float(raw.data(), out.data(), (int64_t)out.size());
            }
            return out;
        };
        auto store = [&](ggml_tensor* dst, const std::vector<float>& v) {
            if (dst->type == GGML_TYPE_F32) { ggml_backend_tensor_set(dst, v.data(), 0, v.size() * 4); return; }
            std::vector<ggml_fp16_t> h(v.size());
            ggml_fp32_to_fp16_row(v.data(), h.data(), (int64_t)v.size());
            ggml_backend_tensor_set(dst, h.data(), 0, h.size() * 2);
        };
        const int H = hp.n_head, R = hp.kv_lora, N = hp.nope, Vd = hp.v_dim;
        {
            for (const MlaDerive& d : mla_derive) {
                std::vector<float> kb, vb;
                if (d.kv) {                                      // rows: per head, N key rows then Vd value rows, each R long
                    const std::vector<float> a = read_f32(d.kv);
                    if (d.kb) { kb.resize((size_t)H * R * N);
                        for (int h = 0; h < H; ++h) for (int n = 0; n < N; ++n) for (int r = 0; r < R; ++r)
                            kb[((size_t)h * R + r) * N + n] = a[((size_t)h * (N + Vd) + n) * R + r]; }
                    if (d.vb) { vb.resize((size_t)H * Vd * R);
                        for (int h = 0; h < H; ++h) for (int v = 0; v < Vd; ++v)
                            std::memcpy(&vb[((size_t)h * Vd + v) * R], &a[((size_t)h * (N + Vd) + N + v) * R], sizeof(float) * R); }
                } else {
                    if (d.kb) {                                  // stored [R, N, H]: per head, N rows of R
                        const std::vector<float> a = read_f32(d.k);
                        kb.resize(a.size());
                        for (int h = 0; h < H; ++h) for (int n = 0; n < N; ++n) for (int r = 0; r < R; ++r)
                            kb[((size_t)h * R + r) * N + n] = a[((size_t)h * N + n) * R + r];
                    }
                    if (d.vb) {                                  // stored [Vd, R, H]: per head, R rows of Vd
                        const std::vector<float> a = read_f32(d.v);
                        vb.resize(a.size());
                        for (int h = 0; h < H; ++h) for (int r = 0; r < R; ++r) for (int v = 0; v < Vd; ++v)
                            vb[((size_t)h * Vd + v) * R + r] = a[((size_t)h * R + r) * Vd + v];
                    }
                }
                if (d.kb) store(d.kb, kb);
                if (d.vb) store(d.vb, vb);
            }
        }
    }
    g_owner.reset(); g = nullptr;                                 // (the settings are all read)

    auto T = [&](const std::string& name, bool required = true) -> ggml_tensor* {
        ggml_tensor* t = ggml_get_tensor(m->wctx_, name.c_str());
        if (!t && required) throw std::runtime_error("missing tensor " + name);
        return t;
    };
    m->tok_embd_   = T("token_embd.weight");
    m->out_norm_   = T("output_norm.weight", hp.hc == 0);             // (Flash-Next: its last stream mixer instead)
    if (hp.nemochonk) m->nc_head_read_ = T("hc_head_read.weight");
    if (hp.hc) {
        m->out_hc_norm_ = T("output_hc_norm.weight");
        m->out_hc_down_ = T("output_hc_down.weight");
        m->out_hc_up_   = T("output_hc_up.weight");
        if (hp.any_ple()) {
            m->ple_embd_ = T("per_layer_token_embd.weight");
            // Files as their makers quantized them (NVIDIA's NVFP4 ones) hold the table in 8-bit floats (FP8 E4M3) with
            // one scale for the whole table beside it: a row's numbers are times that scale.
            if (ggml_tensor* sc = T("per_layer_token_embd.scale", false)) {
                if (sc->type != GGML_TYPE_F32 || ggml_nelements(sc) != 1 || !sc->buffer)
                    throw std::runtime_error("unexpected shape of per_layer_token_embd.scale");
                ggml_backend_tensor_get(sc, &m->ple_embd_scale_, 0, sizeof(float));
            }
        }
    }
    if (hp.dsv4) {
        m->d4_out_fn_ = T("output_hc_fn.weight"); m->d4_out_base_ = T("output_hc_base.weight"); m->d4_out_scale_ = T("output_hc_scale.weight");
    }
    if (hp.ink) {
        m->tok_norm_ = T("token_embd_norm.weight");
        m->ink_out_res_ = T("output_res_query.weight");
        if (hp.ink_earlier) {                                         // the loop layers' message queries: see ink_layers
            m->ink_res_q_ = T("loop_res_query.weight");
            m->ink_kv_q_ = T("loop_kv_res_query.weight");
            for (ggml_tensor* t : {m->ink_res_q_, m->ink_kv_q_})
                if (t->ne[0] != hp.n_embd || t->ne[1] != 2 * hp.loop_n() || t->type != GGML_TYPE_F32)
                    throw std::runtime_error("unexpected shape of the loop's message queries");
        }
    }
    m->output_     = T("output.weight", false);
    m->rope_freqs_ = T("rope_freqs.weight", false);   // Llama 3.1+ long-context frequency factors (Gemma 4: proportional RoPE)
    if (hp.gemma4 && hp.g4_ple > 0) {
        m->g4_ple_tok_ = T("per_layer_token_embd.weight");
        m->g4_ple_proj_ = T("per_layer_model_proj.weight");
        m->g4_ple_norm_ = T("per_layer_proj_norm.weight");
        if (m->g4_ple_tok_->ne[1] < m->tok_embd_->ne[1]) throw std::runtime_error("Gemma 4: the per-layer embedding covers fewer tokens than the vocabulary");
    }
    if (!m->output_) m->output_ = m->tok_embd_;      // tied embeddings
    hp.n_vocab = (int)m->tok_embd_->ne[1];
    if (hp.n_vocab_real > 0 && hp.n_vocab_real < hp.n_vocab) {             // Inkling 2: rows past the vocabulary are padding
        if (m->output_ && m->output_->ne[1] < hp.n_vocab_real) throw std::runtime_error("the output table is smaller than the vocabulary");
        hp.n_vocab = hp.n_vocab_real;
    }

    auto bind_hot = [&](Layer& L, int i) {                         // a layer whose experts are split into VRAM and RAM parts
        auto it = hot_layers.find(i);
        if (it == hot_layers.end()) return;
        // (0.9.13) all of a VRAM part's lent region, when it has one: the maps say which of its places hold an expert
        bool lent_all = !it->second.parts.empty();
        for (const HotSplit& sp : it->second.parts) lent_all = lent_all && lend_info.count(sp.hot);
        for (const HotSplit& sp : it->second.parts) {
            const std::string nm = ggml_get_name(sp.orig);
            ggml_tensor* vh = lent_all ? lend_info.at(sp.hot).view : sp.hot;
            if (nm.find("ffn_gate_up_exps.weight") != std::string::npos) { L.gate_up_xh = vh; L.gate_up_xc = sp.cold; }
            else if (nm.find("ffn_gate_exps.weight") != std::string::npos) { L.gate_xh = vh; L.gate_xc = sp.cold; }
            else if (nm.find("ffn_up_exps.weight") != std::string::npos) { L.up_xh = vh; L.up_xc = sp.cold; }
            else if (nm.find("ffn_down_exps.weight") != std::string::npos) { L.down_xh = vh; L.down_xc = sp.cold; }
        }
        for (const auto& [orig, vram] : it->second.bias) {
            const std::string nm = ggml_get_name(orig);
            if (nm.find("ffn_gate_exps") != std::string::npos) L.gate_xbh = vram;
            else if (nm.find("ffn_up_exps") != std::string::npos) L.up_xbh = vram;
            else if (nm.find("ffn_down_exps") != std::string::npos) L.down_xbh = vram;
        }
        L.map_hot = it->second.map_hot; L.map_cold = it->second.map_cold; L.hot_mask = it->second.mask;
        L.map_hot_g = it->second.map_hot_g; L.hot_bias_g = it->second.hot_bias_g; L.hot_mask_g = it->second.hot_mask_g;
        L.cold_mapped = it->second.cold_mapped;
        if (live && !it->second.cold_mapped) {                        // the starting set; adapt_hot moves experts from here
            LiveLayer ll;
            ll.layer = i;
            ll.H = (int)it->second.ids.size();
            ll.slot_of.assign((size_t)std::max(E, 0), -1);
            ll.cold_of.assign((size_t)std::max(E, 0), -1);
            ll.in_slot = it->second.ids;
            for (int k = 0; k < ll.H; ++k) ll.slot_of[ll.in_slot[k]] = k;
            for (int e = 0, ci = 0; e < E; ++e) if (ll.slot_of[e] < 0) ll.cold_of[e] = ci++;   // (as load lays the RAM part out)
            // Learned use as the starting score, scaled so the busiest expert counts as a few recent picks: the
            // conversation takes over within a few dozen tokens.
            float mx = 0;
            for (int e = 0; e < E; ++e) mx = std::max(mx, usage[(size_t)i * E + e]);
            ll.score.assign((size_t)std::max(E, 0), 0.0f);
            for (int e = 0; e < E; ++e) ll.score[e] = mx > 0 ? 3.0f * usage[(size_t)i * E + e] / mx : 0.0f;
            for (const HotSplit& sp : it->second.parts) ll.parts.push_back({sp.hot, sp.cold});
            ll.map_hot = it->second.map_hot; ll.map_cold = it->second.map_cold; ll.mask = it->second.mask;
            ll.map_hot_g = it->second.map_hot_g; ll.hot_bias_g = it->second.hot_bias_g; ll.hot_mask_g = it->second.hot_mask_g;
            // (0.9.13) its lent region, in the same order as its parts (see Model::lend_)
            LendLayer dl;
            dl.live = (int)m->live_.size();
            if (lent_all && m->lend_buf_) {
                dl.cap = E;
                for (const HotSplit& sp : it->second.parts) {
                    const LendPart& p = lend_info.at(sp.hot);
                    dl.parts.push_back(p);
                    dl.cap = std::min(dl.cap, (int)(p.cap / p.per));
                }
            }
            m->live_.push_back(std::move(ll));
            if (m->lend_buf_) { m->lend_.resize(m->live_.size()); m->lend_.back() = std::move(dl); }
        }
    };
    auto bind_layer = [&](int i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        Layer L;
        L.index = i;
        L.attn_norm = T(b + "attn_norm.weight", hp.hc == 0 && !hp.ink);   // (Flash-Next: its stream mixers' norms; Inkling 2: below)
        if (hp.hc) {
            L.hc_a_norm = T(b + "hc_attn_norm.weight"); L.hc_a_up = T(b + "hc_attn_up.weight");
            L.hc_f_norm = T(b + "hc_ffn_norm.weight");  L.hc_f_up = T(b + "hc_ffn_up.weight");
            // (Qwen4-35B-A3B's files keep a mixer's down and inject weights in one tensor, down's rows first and
            // the hc inject rows after them; the graph multiplies by each part, row ranges of the one tensor)
            for (const char* site : {"attn", "ffn"}) {
                const bool at = site[0] == 'a';
                ggml_tensor*& di = at ? L.hc_a_di : L.hc_f_di;
                di = T(b + "hc_" + site + "_down_inject.weight", false);
                if (di) {
                    ggml_tensor* up = at ? L.hc_a_up : L.hc_f_up;
                    if (di->ne[0] != (int64_t)hp.hc * hp.n_embd || di->ne[1] != up->ne[0] + hp.hc)
                        throw std::runtime_error("layer " + std::to_string(i) + "'s hc_" + site + "_down_inject isn't as expected");
                } else {
                    (at ? L.hc_a_down : L.hc_f_down) = T(b + "hc_" + site + "_down.weight");
                    (at ? L.hc_a_inj : L.hc_f_inj)   = T(b + "hc_" + site + "_inject.weight");
                }
            }
            if (i < (int)hp.ple_layer.size() && hp.ple_layer[i]) {
                L.ple_key = T(b + "ple_key.weight");             L.ple_value = T(b + "ple_value.weight");
                L.ple_norm_key = T(b + "ple_norm_key.weight");   L.ple_norm_query = T(b + "ple_norm_query.weight");
                L.ple_norm_conv = T(b + "ple_norm_conv.weight"); L.ple_conv = T(b + "ple_conv1d.weight");
            }
        }
        L.recurrent = hp.is_recurrent(i);
        if (hp.dsv4) {                                                // DeepSeek V4 (see Hparams::dsv4, Layer::d4_*)
            const char* site[2] = {"attn", "ffn"};
            for (int k = 0; k < 2; ++k) {
                L.d4_hc_fn[k] = T(b + "hc_" + site[k] + "_fn.weight");
                L.d4_hc_base[k] = T(b + "hc_" + site[k] + "_base.weight");
                L.d4_hc_scale[k] = T(b + "hc_" + site[k] + "_scale.weight");
            }
            L.d4_q_a = T(b + "attn_q_a.weight"); L.d4_q_a_norm = T(b + "attn_q_a_norm.weight"); L.d4_q_b = T(b + "attn_q_b.weight");
            L.d4_kv = T(b + "attn_kv.weight"); L.d4_kv_norm = T(b + "attn_kv_a_norm.weight");
            L.d4_o_a = T(b + "attn_output_a.weight"); L.d4_o_b = T(b + "attn_output_b.weight");
            L.sinks = T(b + "attn_sinks.weight");
            const int ratio = hp.d4_ratio_at(i);
            if (ratio) {
                L.d4_c_kv = T(b + "attn_compressor_kv.weight"); L.d4_c_gate = T(b + "attn_compressor_gate.weight");
                L.d4_c_ape = T(b + "attn_compressor_ape.weight"); L.d4_c_norm = T(b + "attn_compressor_norm.weight");
                if (ratio == 4) {
                    L.d4_i_q_b = T(b + "indexer.attn_q_b.weight"); L.d4_i_proj = T(b + "indexer.proj.weight");
                    L.d4_ic_kv = T(b + "indexer_compressor_kv.weight"); L.d4_ic_gate = T(b + "indexer_compressor_gate.weight");
                    L.d4_ic_ape = T(b + "indexer_compressor_ape.weight"); L.d4_ic_norm = T(b + "indexer_compressor_norm.weight");
                }
            }
            L.attn_norm = T(b + "attn_norm.weight");
            L.ffn_norm = T(b + "ffn_norm.weight");
            L.router = T(b + "ffn_gate_inp.weight");
            if (i < hp.d4_hash) L.d4_tid2eid = T(b + "ffn_gate_tid2eid.weight");
            else L.exp_probs_b = T(b + "exp_probs_b.bias", false);
            L.gate_up_x = T(b + "ffn_gate_up_exps.weight", false);
            if (!L.gate_up_x) { L.gate_x = T(b + "ffn_gate_exps.weight"); L.up_x = T(b + "ffn_up_exps.weight"); }
            L.down_x = T(b + "ffn_down_exps.weight");
            L.up_s = T(b + "ffn_up_shexp.weight"); L.gate_s = T(b + "ffn_gate_shexp.weight"); L.down_s = T(b + "ffn_down_shexp.weight");
            return L;
        }
        // Experts kept as a model's makers quantized them (NVFP4) come with a scale for each expert beside the weights:
        // what an expert's matrix gives is times that expert's scale (see ffn_block). The down matrix's is the same
        // thing as Gemma 4's own scale per expert.
        auto expert_scales = [&](Layer& L, const std::string& b) {
            L.x_scale_gu = T(b + "ffn_gate_up_exps.scale", false);
            L.x_scale_gate = T(b + "ffn_gate_exps.scale", false);
            L.x_scale_up = T(b + "ffn_up_exps.scale", false);
            if (!L.exp_scale) L.exp_scale = T(b + "ffn_down_exps.scale", false);
            for (ggml_tensor* sc : {L.x_scale_gu, L.x_scale_gate, L.x_scale_up, L.exp_scale})
                if (sc && (ggml_nelements(sc) != hp.n_expert || sc->type != GGML_TYPE_F32))
                    throw std::runtime_error("unexpected shape of an expert scale in " + b);
        };
        if (hp.ink) {                                                 // Inkling 2 (see Hparams::ink, Layer::ink_*)
            L.swa = hp.is_swa(i);
            L.rope = false;
            const int H = hp.n_embd, nh = hp.nh_at(i), kvh = hp.kvh_at(i), hd = hp.hd_at(i), K = hp.ink_conv;
            const int ext = L.swa ? hp.n_swa : hp.ink_rel_extent;
            auto shaped = [&](const std::string& n, std::initializer_list<int64_t> ne) {
                ggml_tensor* t = T(n);
                int d = 0;
                for (int64_t e : ne) if (t->ne[d++] != e) throw std::runtime_error("unexpected shape of " + n);
                return t;
            };
            L.wq = shaped(b + "attn_q.weight", {H, (int64_t)hd * nh});
            L.wk = shaped(b + "attn_k.weight", {H, (int64_t)hd * kvh});
            L.wv = shaped(b + "attn_v.weight", {H, (int64_t)hd * kvh});
            L.wo = shaped(b + "attn_output.weight", {(int64_t)hd * nh, H});
            L.ink_gate = shaped(b + "attn_gate.weight", {H, (int64_t)hd * nh});
            L.ink_qclip = shaped(b + "attn_q_clip.weight", {hd, nh});
            L.ink_sink = shaped(b + "attn_sink_proj.weight", {H, nh});
            L.ink_rel = shaped(b + "attn_rel.weight", {H, (int64_t)hp.ink_rel_dim * nh});
            L.ink_relb = shaped(b + "attn_rel_bias.weight", {hp.ink_rel_dim, ext});
            L.ink_relclip = shaped(b + "attn_rel_clip.weight", {hp.ink_rel_dim, nh});
            L.ink_kconv = shaped(b + "attn_k_conv.weight", {K, (int64_t)hd * kvh});
            L.ink_vconv = shaped(b + "attn_v_conv.weight", {K, (int64_t)hd * kvh});
            L.ink_aconv = shaped(b + "attn_post_conv.weight", {K, H});
            L.ink_fconv = shaped(b + "ffn_post_conv.weight", {K, H});
            if (L.swa) L.attn_norm = shaped(b + "attn_norm.weight", {H});
            else {
                L.ink_qn = shaped(b + "attn_q_inp_norm.weight", {H});
                L.ink_kn = shaped(b + "attn_k_inp_norm.weight", {H});
                L.ink_vn = shaped(b + "attn_v_inp_norm.weight", {H});
                L.ink_kconvp = shaped(b + "attn_k_conv_proj.weight", {H, (int64_t)K * kvh});
                L.ink_vconvp = shaped(b + "attn_v_conv_proj.weight", {H, (int64_t)K * kvh});
            }
            if (i > 0) L.ink_ares = shaped(b + "attn_res_query.weight", {H, L.swa ? 1 : 3});
            L.ink_fres = shaped(b + "ffn_res_query.weight", {H});
            L.ffn_norm = shaped(b + "ffn_norm.weight", {H});
            L.router = shaped(b + "ffn_gate_inp.weight", {H, hp.n_expert});
            L.exp_probs_b = T(b + "exp_probs_b.bias", false);
            L.gate_up_x = T(b + "ffn_gate_up_exps.weight", false);
            if (!L.gate_up_x) { L.gate_x = T(b + "ffn_gate_exps.weight"); L.up_x = T(b + "ffn_up_exps.weight"); }
            L.down_x = T(b + "ffn_down_exps.weight");
            expert_scales(L, b);
            if (hp.loop_passes > 1 && i >= hp.loop_lo && i < hp.loop_hi) {
                // (the earlier layout: the gates named for where they act, and every layer's message queries in two
                // tensors of the whole model: see ink_layers)
                if (!hp.ink_earlier) L.ink_msgq = shaped(b + "loop_msg_query.weight", {H, 4});
                const char* site[4] = {"q", "k", "v", "ffn"};
                const char* site_e[4] = {"attn", "k", "v", "mlp"};
                for (int k = 0; k < 4; ++k) {
                    const std::string p = hp.ink_earlier ? b + "loop_" + site_e[k] + "_" : b + "loop_" + site[k] + "_ctrl_";
                    L.ink_down[k] = shaped(p + "down.weight", {2 * H, hp.ink_loop_rank});
                    L.ink_gain[k] = shaped(p + "gain.weight", {hp.ink_loop_rank, H});
                    L.ink_forget[k] = shaped(p + "forget.weight", {hp.ink_loop_rank, H});
                }
            }
            return L;
        }
        if (hp.nemochonk) {                                           // NemoChonk (see Hparams::nemochonk)
            L.rope = false;
            auto read3 = [&](const std::string& n) {                    // a stream weight: f32, one per stream
                ggml_tensor* t = T(b + n);
                if (t->type != GGML_TYPE_F32 || ggml_nelements(t) != hp.nc_streams) throw std::runtime_error(b + n + " isn't as expected");
                return t;
            };
            auto mix = [&](const std::string& n) {                      // a retention: diagonal (the graph uses the diagonal)
                ggml_tensor* t = T(b + n);
                if (t->type != GGML_TYPE_F32 || t->ne[0] != hp.nc_streams || t->ne[1] != hp.nc_streams) throw std::runtime_error(b + n + " isn't as expected");
                return t;
            };
            const bool draft = i >= hp.n_layer;                         // the MTP block: one stream, so no stream weights
            if (!draft) { L.nc_ra = read3("hc_attn_read.weight"); L.nc_wa = read3("hc_attn_write.weight"); L.nc_ma = mix("hc_attn_mix.weight"); }
            L.attn_norm = T(b + "attn_norm.weight");
            if (L.recurrent) {
                L.wq = T(b + "attn_q.weight"); L.wk = T(b + "attn_k.weight"); L.wv = T(b + "attn_v.weight");
                L.wgate = T(b + "attn_gate.weight");
                L.ssm_beta = T(b + "ssm_beta.weight"); L.ssm_alpha = T(b + "ssm_alpha.weight");
                L.ssm_conv1d = T(b + "ssm_conv1d.weight"); L.ssm_dt = T(b + "ssm_dt.bias");
                L.ssm_a = T(b + "ssm_a.weight", false); if (!L.ssm_a) L.ssm_a = T(b + "ssm_a");
                L.ssm_norm = T(b + "ssm_norm.weight"); L.ssm_out = T(b + "attn_output.weight");
                if (L.ssm_conv1d->ne[1] != hp.ssm_conv_dim() || L.ssm_beta->ne[1] != (int64_t)hp.ssm_v_heads * hp.gdp_updates ||
                    ggml_nelements(L.ssm_norm) != (int64_t)hp.ssm_v_heads * hp.gdp_vdim)
                    throw std::runtime_error("layer " + std::to_string(i) + "'s GDP tensors aren't as expected");
            } else {
                L.wq = T(b + "attn_q.weight"); L.wk = T(b + "attn_k.weight"); L.wv = T(b + "attn_v.weight");
                L.wo = T(b + "attn_output.weight");
                L.nc_iqn = T(b + "indexer.q_norm.weight"); L.nc_iqn_b = T(b + "indexer.q_norm.bias");
                L.nc_iq = T(b + "indexer.attn_q_b.weight"); L.nc_ik = T(b + "indexer.attn_k.weight");
                L.nc_ikn = T(b + "indexer.k_norm.weight"); L.nc_ikn_b = T(b + "indexer.k_norm.bias");
                L.nc_iw = T(b + "indexer.proj.weight");
            }
            const char f = draft ? (T(b + "ffn_gate_inp.weight", false) ? 'E' : '-') : hp.nc_ffn[i];
            if (f) {
                if (!draft) { L.nc_rf = read3("hc_ffn_read.weight"); L.nc_wf = read3("hc_ffn_write.weight"); L.nc_mf = mix("hc_ffn_mix.weight"); }
                L.ffn_norm = T(b + "ffn_norm.weight");
            }
            if (f == '-') { L.up = T(b + "ffn_up.weight"); L.down = T(b + "ffn_down.weight"); }
            if (f == 'E') {
                if (!draft) L.nc_rm = read3("hc_moe_read.weight");
                L.nc_short_norm = T(b + "ffn_pre_exp_norm.weight", !draft);   // (the MTP block: its shortcut is its input)
                L.router = T(b + "ffn_gate_inp.weight"); L.exp_probs_b = T(b + "exp_probs_b.bias", false);
                L.lat_down = T(b + "ffn_latent_down.weight"); L.lat_up = T(b + "ffn_latent_up.weight");
                L.routed_norm = T(b + "ffn_routed_norm.weight");
                L.up_x = T(b + "ffn_up_exps.weight"); L.down_x = T(b + "ffn_down_exps.weight");
                expert_scales(L, b);
                L.up_s = T(b + "ffn_up_shexp.weight"); L.down_s = T(b + "ffn_down_shexp.weight");
            }
            return L;
        }
        if (hp.mamba) {                                               // Nemotron: one of three kinds of block
            L.kind = hp.block_kind(i);
            L.rope = false;
            if (L.kind == Hparams::kMamba) {
                L.ssm_in = T(b + "ssm_in.weight");          L.ssm_in_s = T(b + "ssm_in.scale", false);
                L.ssm_conv1d = T(b + "ssm_conv1d.weight");  L.ssm_conv_b = T(b + "ssm_conv1d.bias", false);
                L.ssm_dt = T(b + "ssm_dt.bias");            L.ssm_a = T(b + "ssm_a");
                L.ssm_d = T(b + "ssm_d");                   L.ssm_norm = T(b + "ssm_norm.weight", false);
                L.ssm_out = T(b + "ssm_out.weight");        L.ssm_out_s = T(b + "ssm_out.scale", false);
            } else if (L.kind == Hparams::kAttn) {
                L.wq = T(b + "attn_q.weight"); L.wk = T(b + "attn_k.weight"); L.wv = T(b + "attn_v.weight");
                L.wo = T(b + "attn_output.weight"); L.bo = T(b + "attn_output.bias", false);
            } else {
                L.router = T(b + "ffn_gate_inp.weight");    L.exp_probs_b = T(b + "exp_probs_b.bias", false);
                L.lat_down = T(b + "ffn_latent_down.weight", false);
                L.lat_up = T(b + "ffn_latent_up.weight", false);
                L.up_x = T(b + "ffn_up_exps.weight");       L.down_x = T(b + "ffn_down_exps.weight");
                expert_scales(L, b);
                L.up_s = T(b + "ffn_up_shexp.weight", false);
                if (L.up_s) L.down_s = T(b + "ffn_down_shexp.weight");
            }
            return L;
        }
        if (hp.mhc && i >= hp.mhc_lo && i < hp.mhc_hi) {              // SenseNova-Loop: the mHC routers (f32)
            const int64_t n_route = 2 * hp.mhc + (hp.mhc_fixed ? 0 : hp.mhc * hp.mhc);
            for (auto [w, bias, site] : {std::make_tuple(&L.mhc_a_w, &L.mhc_a_b, "attn"), std::make_tuple(&L.mhc_f_w, &L.mhc_f_b, "ffn")}) {
                *w = T(b + "hc_" + site + "_fn.weight");
                *bias = T(b + "hc_" + site + "_fn.bias");
                if ((*w)->type != GGML_TYPE_F32 || (*bias)->type != GGML_TYPE_F32 || (*w)->ne[0] != (int64_t)hp.mhc * hp.n_embd ||
                    (*w)->ne[1] != n_route || ggml_nelements(*bias) != n_route)
                    throw std::runtime_error("SenseNova-Loop: layer " + std::to_string(i) + "'s mHC router isn't as expected");
            }
        }
        if (L.recurrent) {                                            // Gated DeltaNet layer
            if (hp.v_grouped) {                                       // Qwen3-Next
                L.wqkv = T(b + "attn_qkv.weight", false);
                if (L.wqkv) L.wgate = T(b + "attn_gate.weight");
                else L.ssm_in = T(b + "ssm_in.weight");               // older files: q, k, v, z interleaved per key head
                L.ssm_ba = T(b + "ssm_ba.weight");                    // beta and alpha, interleaved per key head
            } else {
                // (newer conversions keep q, k, v and the gate in one tensor, beta and alpha in another: the graph
                // multiplies by each part, row ranges of the one tensor)
                L.wqkv_z = T(b + "attn_qkv_gate.weight", false);
                if (L.wqkv_z) {
                    if (L.wqkv_z->ne[1] != (int64_t)hp.ssm_conv_dim() + (int64_t)hp.ssm_state * hp.ssm_v_heads)
                        throw std::runtime_error("layer " + std::to_string(i) + "'s attn_qkv_gate isn't as expected");
                } else {
                    L.wqkv  = T(b + "attn_qkv.weight");
                    L.wgate = T(b + "attn_gate.weight");
                }
                L.ssm_beta_alpha = T(b + "ssm_beta_alpha.weight", false);
                if (L.ssm_beta_alpha) {
                    if (L.ssm_beta_alpha->ne[1] != 2 * (int64_t)hp.ssm_v_heads)
                        throw std::runtime_error("layer " + std::to_string(i) + "'s ssm_beta_alpha isn't as expected");
                } else {
                    L.ssm_beta  = T(b + "ssm_beta.weight");
                    L.ssm_alpha = T(b + "ssm_alpha.weight");
                }
            }
            L.ssm_conv1d = T(b + "ssm_conv1d.weight");
            L.ssm_dt     = T(b + "ssm_dt.bias");
            L.ssm_a      = T(b + "ssm_a");
            L.ssm_norm   = T(b + "ssm_norm.weight");
            L.ssm_out    = T(b + "ssm_out.weight");
        } else if (hp.mla) {                                          // DeepSeek / Kimi: latent attention
            if (hp.q_lora > 0) {
                L.wq_a     = T(b + "attn_q_a.weight");
                L.q_a_norm = T(b + "attn_q_a_norm.weight");
                L.wq_b     = T(b + "attn_q_b.weight");
            } else L.wq = T(b + "attn_q.weight");
            L.wkv_a     = T(b + "attn_kv_a_mqa.weight");
            L.kv_a_norm = T(b + "attn_kv_a_norm.weight");
            L.wk_b = ggml_get_tensor(m->wctx_, (b + "attn_k_b.tierlm").c_str());
            if (!L.wk_b) L.wk_b = T(b + "attn_k_b.weight");
            L.wv_b = ggml_get_tensor(m->wctx_, (b + "attn_v_b.tierlm").c_str());
            if (!L.wv_b) L.wv_b = T(b + "attn_v_b.weight");
            L.wo = T(b + "attn_output.weight");
        } else {
            if (hp.qsa_budget > 0 && i < (int)hp.qsa_ratio.size() && hp.qsa_ratio[i] > 0) {
                L.idx_q = T(b + "indexer.q_proj.weight");      L.idx_k = T(b + "indexer.k_proj.weight");
                L.idx_q_norm = T(b + "indexer.q_norm.weight"); L.idx_k_norm = T(b + "indexer.k_norm.weight");
            }
            L.wq        = T(b + "attn_q.weight");
            L.wk        = T(b + "attn_k.weight", !hp.gemma4);           // (Gemma 4: none where the cache is shared,
            L.wv        = T(b + "attn_v.weight", !hp.gemma4);           //  no value projection on full layers)
            L.wo        = T(b + "attn_output.weight");
            L.bq        = T(b + "attn_q.bias", hp.qkv_bias);
            L.bk        = T(b + "attn_k.bias", hp.qkv_bias);
            L.bv        = T(b + "attn_v.bias", hp.qkv_bias);
            if (hp.qk_norm != Hparams::kNone) {
                L.q_norm = T(b + "attn_q_norm.weight");
                L.k_norm = T(b + "attn_k_norm.weight", !hp.gemma4 || L.wk);
            }
            if (hp.gemma4 && hp.kv_src(i) < 0 && !L.wk) throw std::runtime_error("Gemma 4: layer " + std::to_string(i) + " has no key projection");
            L.bo    = T(b + "attn_output.bias", false);
            L.sinks = T(b + "attn_sinks.weight", false);
            L.swa   = hp.is_swa(i);
        }
        L.ffn_norm  = T(b + "ffn_norm.weight", false);                 // called post_attention_norm in some families
        if (hp.gemma) {                                                // (Gemma: post_attention_norm is on attention's output)
            L.attn_post_norm = T(b + "post_attention_norm.weight");
            L.ffn_post_norm  = T(b + "post_ffw_norm.weight");
        }
        if (hp.gemma4) {
            L.out_scale = T(b + "layer_output_scale.weight", false);
            if (hp.g4_ple > 0) { L.ple_gate = T(b + "inp_gate.weight"); L.ple_proj = T(b + "proj.weight"); L.ple_post = T(b + "post_norm.weight"); }
            if (hp.is_moe()) {                                         // the dense MLP beside the experts, and both paths' norms
                L.gate = T(b + "ffn_gate.weight"); L.up = T(b + "ffn_up.weight"); L.down = T(b + "ffn_down.weight");
                L.ffn_pre_norm2 = T(b + "pre_ffw_norm_2.weight");
                L.ffn_post_norm1 = T(b + "post_ffw_norm_1.weight"); L.ffn_post_norm2 = T(b + "post_ffw_norm_2.weight");
                L.router_scale = T(b + "ffn_gate_inp.scale");
                L.exp_scale = T(b + "ffn_down_exps.scale", false);
            }
        }
        if (!L.ffn_norm) L.ffn_norm = T(b + "post_attention_norm.weight", hp.hc == 0);
        if (i < (int)hp.rope_layer.size()) L.rope = hp.rope_layer[i];
        if (hp.is_moe() && i >= hp.n_dense_lead) {
            L.exp_probs_b = T(b + "exp_probs_b.bias", false);           // DeepSeek V3: bias for choosing only
            L.router = T(b + "ffn_gate_inp.weight");
            L.gate_up_x = T(b + "ffn_gate_up_exps.weight", false);      // gate and up stored together (newer files)
            if (!L.gate_up_x) {
                L.gate_x = T(b + "ffn_gate_exps.weight", false);
                if (!L.gate_x) throw std::runtime_error("this file stores experts as separate tensors (an old Mixtral GGUF); re-download a newer conversion");
                L.up_x   = T(b + "ffn_up_exps.weight");
            }
            L.down_x = T(b + "ffn_down_exps.weight");
            expert_scales(L, b);
            L.router_b = T(b + "ffn_gate_inp.bias", false);               // gpt-oss: biases on the router and experts
            L.gate_xb  = T(b + "ffn_gate_exps.bias", false);
            L.up_xb    = T(b + "ffn_up_exps.bias", false);
            L.down_xb  = T(b + "ffn_down_exps.bias", false);
            // Shared expert: runs on every token, scaled by its own sigmoid gate (Qwen3.5/3.6 MoE) or added in full (Flint).
            L.up_s = T(b + "ffn_up_shexp.weight", false);
            if (L.up_s) {
                L.gate_s     = T(b + "ffn_gate_shexp.weight");
                L.down_s     = T(b + "ffn_down_shexp.weight");
                L.gate_inp_s = T(b + "ffn_gate_inp_shexp.weight", false);
            }
        } else {
            L.gate = T(b + "ffn_gate.weight");
            L.up   = T(b + "ffn_up.weight");
            L.down = T(b + "ffn_down.weight");
        }
        return L;
    };
    m->ssd_pf_.assign(hp.n_layer, SsdPrefetch{});
    auto host_f32 = [](ggml_tensor* t) {                            // a small F32 tensor's numbers
        std::vector<float> v((size_t)ggml_nelements(t));
        if (t->type != GGML_TYPE_F32) throw std::runtime_error(std::string(ggml_get_name(t)) + " should be F32");
        ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
        return v;
    };
    // Inkling 2 (lean): each short convolution's output is (x + conv(x)) / sqrt(n) with x its newest input. Adding 1 to
    // the newest tap's weights gives x + conv(x) from the convolution itself, and dividing all of them by sqrt(n) the
    // division too: two fewer GPU steps for each (four a layer, 48 layers a token). Not the division where per-token
    // taps are added before it (the keys of full-attention layers: there only the 1), nor for the values (normed next:
    // the division is folded there already); and not weights stored other than as F32 or read from the drive as used.
    auto ink_fold = [&](const Layer& L) {
        if (!hp.ink || std::getenv("TIERLM_INK_PLAIN")) return;
        const float sq = std::sqrt((float)(hp.ink_conv + 1));
        const std::pair<ggml_tensor*, float> convs[4] = {
            {L.ink_kconv, L.ink_kconvp ? 1.0f : sq}, {L.ink_vconv, 1.0f}, {L.ink_aconv, sq}, {L.ink_fconv, sq}};
        for (auto [t, div] : convs) {
            if (!t || !t->buffer || t->type != GGML_TYPE_F32 || ssd_set.count(t) || m->ink_fold_id_.count(t)) continue;
            std::vector<float> w((size_t)ggml_nelements(t));               // [K, channels]: the newest tap last
            ggml_backend_tensor_get(t, w.data(), 0, w.size() * 4);
            const int64_t K = t->ne[0], C = ggml_nelements(t) / K;
            for (int64_t ch = 0; ch < C; ++ch) {
                w[ch * K + K - 1] += 1.0f;
                if (div != 1.0f) for (int64_t k = 0; k < K; ++k) w[ch * K + k] /= div;
            }
            ggml_backend_tensor_set(t, w.data(), 0, w.size() * 4);
            m->ink_fold_id_.insert(t);
            if (div != 1.0f) m->ink_fold_sc_.insert(t);
        }
    };
    // The packed tensors' parts as views of their packs (see ink_packs): the graph takes either
    if (!ink_packs.empty()) {
        ggml_init_params ip{ ggml_tensor_overhead() * 16 * (size_t)hp.n_layer + 1024, nullptr, true };
        m->pack_views_ = ggml_init(ip);
    }
    auto bind_packs = [&](Layer& L, int i) {
        if (!m->pack_views_) return;
        const std::string b = "blk." + std::to_string(i) + ".";
        auto view = [&](ggml_tensor* pk, int64_t ne0, int64_t ne1, size_t off) {
            ggml_tensor* v = ne1 > 0 ? ggml_view_2d(m->pack_views_, pk, ne0, ne1, pk->nb[1], off) : ggml_view_1d(m->pack_views_, pk, ne0, off);
            if (ggml_backend_view_init(v) != GGML_STATUS_SUCCESS) throw std::runtime_error("can't view a packed weight");
            return v;
        };
        if ((L.ink_qx = ggml_get_tensor(m->wctx_, (b + "attn_qx.tierlm").c_str()))) {
            size_t at = 0;
            for (ggml_tensor** w : {&L.wq, &L.ink_rel, &L.ink_gate, &L.wk, &L.wv}) {
                if ((w == &L.wk || w == &L.wv) && !L.swa) break;
                *w = view(L.ink_qx, (*w)->ne[0], (*w)->ne[1], at);
                at += (size_t)(*w)->ne[1] * L.ink_qx->nb[1];
            }
        }
        if ((L.ink_qkvn = ggml_get_tensor(m->wctx_, (b + "attn_qkv_norm.tierlm").c_str()))) {
            L.ink_qn = view(L.ink_qkvn, hp.n_embd, 0, 0);
            L.ink_kn = view(L.ink_qkvn, hp.n_embd, 0, L.ink_qkvn->nb[1]);
            L.ink_vn = view(L.ink_qkvn, hp.n_embd, 0, 2 * L.ink_qkvn->nb[1]);
        }
        if ((L.ink_down4 = ggml_get_tensor(m->wctx_, (b + "loop_down.tierlm").c_str())))
            for (int k = 0; k < 4; ++k) L.ink_down[k] = view(L.ink_down4, L.ink_down4->ne[0], L.ink_down4->ne[1], (size_t)k * L.ink_down4->nb[2]);
        if ((L.ink_gf4 = ggml_get_tensor(m->wctx_, (b + "loop_gain_forget.tierlm").c_str()))) {
            const int64_t H = L.ink_gf4->ne[1] / 2;
            for (int k = 0; k < 4; ++k) {
                L.ink_gain[k] = view(L.ink_gf4, L.ink_gf4->ne[0], H, (size_t)k * L.ink_gf4->nb[2]);
                L.ink_forget[k] = view(L.ink_gf4, L.ink_gf4->ne[0], H, (size_t)k * L.ink_gf4->nb[2] + (size_t)H * L.ink_gf4->nb[1]);
            }
        }
    };
    for (int i = 0; i < hp.n_layer; ++i) {
        Layer L = bind_layer(i); bind_hot(L, i);
        bind_packs(L, i);
        ink_fold(L);
        if (L.down_x && ssd_set.count(L.down_x)) {
            SsdPrefetch& pf = m->ssd_pf_[i];
            pf.parts[0] = L.gate_up_x; pf.parts[1] = L.gate_x; pf.parts[2] = L.up_x; pf.parts[3] = L.down_x;
            pf.n_expert = L.down_x->ne[2];
            pf.layer = i;
            L.ssd = &pf;
        }
        if (L.idx_q) {                                              // QSA: its indexer's norms, for the mask-making op
            QsaLayer Q;
            Q.layer = i; Q.ratio = hp.qsa_ratio[i];
            Q.qn = host_f32(L.idx_q_norm); Q.kn = host_f32(L.idx_k_norm);
            Q.keys.assign(std::max(1, opt.parallel), {});
            Q.blocks.assign(std::max(1, opt.parallel), {});
            L.qsa = (int)m->qsa_.size();
            m->qsa_.push_back(std::move(Q));
        }
        m->layers_.push_back(L);
        if (L.qsa >= 0) m->qsa_calls_.push_back({m.get(), L.qsa});
    }
    // The SSD tier's keep set (ssd_keep.h): the busiest of the experts on the drive locked in RAM, up to what's free
    // beyond a margin (a quarter of RAM, at most 4 GB) and at most what's on the drive.
    if (m->place_.ssd_weights > 0 && SsdKeep::enabled()) {
        auto keep = std::make_unique<SsdKeep>();
        size_t on_drive = 0;
        for (SsdPrefetch& pf : m->ssd_pf_) {
            if (pf.layer < 0) continue;
            std::vector<SsdKeep::Part> parts;
            for (const ggml_tensor* x : pf.parts) if (x) parts.push_back({(const char*)x->data, x->nb[2]});
            keep->add_layer(pf.layer, (int)pf.n_expert, parts);
            for (const auto& p : parts) on_drive += p.stride * (size_t)pf.n_expert;
        }
        size_t budget = 0;
        if (const char* e = std::getenv("TIERLM_SSD_KEEP_MB"); e && *e) budget = (size_t)(std::atof(e) * 1048576.0);   // (fractions: the tests)
        else {
            unsigned long long total = 0, room = 0;
            if (ram_room(total, room, 0, true)) {          // (the baseline: the model's RAM weights are in)
                const unsigned long long margin = std::min<unsigned long long>(total / 4, 4ull << 30);
                budget = room > margin ? (size_t)(room - margin) : 0;
            }
        }
        budget = std::min(budget, on_drive);
        if (budget > 0) {
            keep->start(budget, opt.expert_usage, hp.n_layer);
            for (SsdPrefetch& pf : m->ssd_pf_) if (pf.layer >= 0) pf.keep = keep.get();
            m->ssd_keep_ = std::move(keep);
            std::fprintf(stderr, "SSD tier: up to %.1f GB of the busiest experts on the drive kept in RAM\n", budget / 1e9);
        }
    }
    if (want_mtp) {
        // The MTP block: a full-attention layer like the model's own, plus its input projection: it combines the
        // next token's embedding with the model's last hidden state.
        const std::string b = "blk." + std::to_string(hp.n_layer) + ".";
        Layer L = bind_layer(hp.n_layer);
        L.eh_proj   = T(b + "nextn.eh_proj.weight");
        L.enorm     = T(b + "nextn.enorm.weight");
        L.hnorm     = T(b + "nextn.hnorm.weight");
        L.mtp_embd  = T(b + "nextn.embed_tokens.weight", false);     // usually shared with the model
        L.head_norm = T(b + "nextn.shared_head_norm.weight", false);
        L.head      = T(b + "nextn.shared_head_head.weight", false);
        if (hp.hc) {
            // Flash-Next: the draft block ends in its own stream mixer (the model's last mixer stands in for the final
            // norm, so the block has one too). Its attention runs without the QSA indexer: the same as with it within
            // the token budget; past it, the draft block attends to everything (a guess, checked anyway).
            L.hc_head_norm = T(b + "nextn.hc_head_norm.weight");
            L.hc_head_down = T(b + "nextn.hc_head_down.weight");
            L.hc_head_up   = T(b + "nextn.hc_head_up.weight");
            L.idx_q = L.idx_k = L.idx_q_norm = L.idx_k_norm = nullptr;
        }
        m->mtp_ = std::make_unique<Layer>(L);
    }
    // (0.9.12) Stream mixers on Vulkan (and any GPU engine but CUDA): each mixer's norm weights are divided by HC
    // once here, so the products after the norm come out already divided and their scales by 1/HC are left out
    // (hc_read, pre). HC is 4 (Qwen4-35B-A3B), so the results are the same bit for bit. CUDA keeps the layout its
    // fused kernel reads. All or none: only weights in GPU memory, stored as F32; TIERLM_HC_PRESCALE=0: never.
    if (hp.hc > 0 && !m->gpus_.empty() && !m->strided_views_ok() &&
        !(std::getenv("TIERLM_HC_PRESCALE") && !std::strcmp(std::getenv("TIERLM_HC_PRESCALE"), "0"))) {
        std::vector<ggml_tensor*> ws;
        auto add = [&](ggml_tensor* t) { if (t) ws.push_back(t); };
        for (Layer& L : m->layers_) { add(L.hc_a_norm); add(L.hc_f_norm); }
        if (m->mtp_) { add(m->mtp_->hc_a_norm); add(m->mtp_->hc_f_norm); add(m->mtp_->hc_head_norm); }
        add(m->out_hc_norm_);
        bool ok = !ws.empty();
        for (ggml_tensor* t : ws)
            ok = ok && t->type == GGML_TYPE_F32 && t->buffer && !ggml_backend_buffer_is_host(t->buffer) && !ssd_set.count(t);
        if (ok) {
            std::set<ggml_tensor*> done;
            for (ggml_tensor* t : ws) {
                if (!done.insert(t).second) continue;
                std::vector<float> w((size_t)ggml_nelements(t));
                ggml_backend_tensor_get(t, w.data(), 0, w.size() * 4);
                for (float& v : w) v /= (float)hp.hc;
                ggml_backend_tensor_set(t, w.data(), 0, w.size() * 4);
            }
            m->hc_pre_ = true;
        }
    }
    // (0.9.12) The shared expert's gate and up weights, on a GPU engine other than CUDA: when the file puts them one
    // after the other and they landed so in the same buffer (Qwen3.5 to Qwen4's do), a header over both, so one
    // product makes both (40 fewer GPU steps a token for Qwen4-35B-A3B on Vulkan). Nothing is copied: no more memory.
    // TIERLM_JOIN_SHEXP=0: never. CUDA has its own gate/up fusion.
    if (!m->gpus_.empty() && !m->strided_views_ok() &&
        !(std::getenv("TIERLM_JOIN_SHEXP") && !std::strcmp(std::getenv("TIERLM_JOIN_SHEXP"), "0"))) {
        int joined = 0;
        for (Layer& L : m->layers_) {
            ggml_tensor *g = L.gate_s, *u = L.up_s;
            if (!g || !u || !g->buffer || g->buffer != u->buffer || ggml_backend_buffer_is_host(g->buffer) || g->type != u->type ||
                g->ne[0] != u->ne[0] || g->ne[1] != u->ne[1] || g->ne[2] != 1 || u->ne[2] != 1 ||
                !ggml_is_contiguous(g) || !ggml_is_contiguous(u) || (char*)u->data != (char*)g->data + ggml_nbytes(g)) continue;
            if (!m->join_ctx_) {
                ggml_init_params ip{ ggml_tensor_overhead() * (size_t)(m->layers_.size() + 4), nullptr, true };
                m->join_ctx_ = ggml_init(ip);
                if (!m->join_ctx_) break;
            }
            ggml_tensor* j = ggml_new_tensor_2d(m->join_ctx_, g->type, g->ne[0], 2 * g->ne[1]);
            j->buffer = g->buffer;
            j->data = g->data;
            ggml_format_name(j, "%s+up", ggml_get_name(g));
            L.gate_up_sj = j;
            ++joined;
        }
        if (joined && std::getenv("TIERLM_PROFILE")) std::fprintf(stderr, "shared experts: gate and up as one tensor in %d layers\n", joined);
    }
    if (hp.looped()) {
        // A looped model: the later passes' caches (see Model::loop_slots_). Each slot repeats a loop layer: the same
        // kind (sliding or full, attention or DeltaNet) and device; only its cache and running memories are its own.
        // (Inkling 2's graph reads the weights from the layer itself; other models' from the slot, a copy of the layer.)
        for (int p = 1; p < hp.loop_passes; ++p)
            for (int i = hp.loop_lo; i < hp.loop_hi; ++i) {
                Layer S;
                if (!hp.ink) S = m->layers_[i];
                S.index = i; S.swa = m->layers_[i].swa;
                if (hp.ink) S.rope = false;
                S.k_cache = S.v_cache = S.conv_state = S.ssm_state_t = nullptr;
                S.conv_states.clear(); S.ssm_states.clear(); S.ink_states.clear(); S.ple_states.clear();
                m->loop_slots_.push_back(S);
            }
    }

    // ---- KV cache on the same device, in f16: half the size and memory traffic of f32 ----
    const int n_seq = std::max(1, opt.parallel);
    m->kv_bufts_.assign(bufts.begin(), bufts.end());
    m->kv_bufts_.push_back(cpu_buft);
    // TIERLM_KV_STREAM=1 (0.9.8 test, with TIERLM_KV_RAM=1): the keys and values in RAM are copied to the card for each
    // step and attended to there, instead of on the CPU; in pinned memory, so the copies run at the link's speed.
    {
        const char* e = std::getenv("TIERLM_KV_STREAM");
        bool any = false;
        for (bool b : m->kv_ram_) any |= b;
        if ((m->kv_stream_ || (e && !std::strcmp(e, "1"))) && any && G == 1)
            if (ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(m->gpus_[0]))) {
                m->kv_bufts_.back() = hb;
                if (!m->kv_stream_) std::fprintf(stderr, "context memory: streamed to the card for each step (TIERLM_KV_STREAM=1)\n");
                m->kv_stream_ = true;
            }
    }
    m->make_kv(m->max_ctx_, n_seq);
    for (int i = 0; i < hp.n_layer; ++i) if (m->layer_dev_[i] >= 0) m->place_.gpus[m->layer_dev_[i]].layers++;
    m->cell_seq_.assign(m->max_ctx_, -1);
    m->cell_pos_.assign(m->max_ctx_, -1);
    m->seq_cells_.assign(n_seq, {});
    m->seq_rope_.assign(n_seq, {});
    m->seq_tok_.assign(n_seq, {});
    m->seq_next_.assign(n_seq, 0);
    m->n_free_ = m->max_ctx_;
    // Several conversations in one step: a DeltaNet layer runs once per conversation, so the graph has more nodes.
    if (hp.hybrid && n_seq > 1) m->graph_size_ = 16384 + n_seq * hp.n_layer * 48;
    if (hp.ink) m->graph_size_ = 32768 + (hp.n_layer + (int)m->loop_slots_.size()) * (256 + n_seq * 64);   // (Inkling 2: many small ops a layer)
    // Split context memory: a streamed layer's attention in up to kKvPiecesMax pieces, about 32 nodes each
    if (m->kv_chunk_any()) {
        const int streamed = hp.n_layer;                           // (every attention layer may go in pieces)
        m->graph_size_ += streamed * kKvPiecesMax * 40;
    }

    // Fused flash attention reads the cache once, with no copies. TIERLM_NO_FA=1 uses the plain version.
    m->flash_attn_ = opt.flash_attn >= 0 ? opt.flash_attn == 1 : std::getenv("TIERLM_NO_FA") == nullptr;
    if (ggml_is_quantized((ggml_type)m->kv_t_)) m->flash_attn_ = true;               // only flash attention reads a quantized cache

    // ---- scheduler: runs each op on the device, falling back to the CPU where needed ----
    std::vector<ggml_backend_t> backends(m->gpus_.begin(), m->gpus_.end());
    backends.push_back(m->cpu_);
    const int n_backends = (int)backends.size();
    // The weights in system RAM stay there (see keep_in_ram): not the SSD tier's or other file-mapped parts.
    {
        std::vector<std::pair<const void*, size_t>> ranges;
        for (ggml_backend_buffer_t b : m->wbufs_) {
            if (!b) continue;
            ggml_backend_dev_t d = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b));
            if (!d || ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) continue;
            const char* base = (const char*)ggml_backend_buffer_get_base(b);
            const size_t n = ggml_backend_buffer_get_size(b);
            bool mapped = false;
            for (const auto& mf : m->maps_) if (base >= mf->data() && base < mf->data() + mf->size()) mapped = true;
            if (base && n && !mapped) ranges.push_back({base, n});
        }
        m->kept_ram_ = keep_in_ram(ranges);
    }
    // With weights split between VRAM and RAM, let the scheduler copy RAM weights to the GPU for big
    // batches (reading a long prompt), where that beats computing them on the CPU.
    const bool offload = m->main_ != m->cpu_ && (m->place_.cpu_weights > 0 || !m->place_.kv_on_gpu);
    // Layer split: pin each layer's ops to its device (RAM layers to the CPU; with several GPUs, each layer to its
    // GPU too, so ops without weights don't wander to another card).
    m->pin_layers_ = m->main_ != m->cpu_ && m->place_.mode == "layers" && (m->place_.kv_gpu_layers < hp.n_layer || G > 1);
    // The CPU's working memory in pinned (page-locked) host memory from the first GPU's engine, when that's CUDA:
    // the GPU-to-CPU and CPU-to-GPU copies of each split layer's numbers (two per layer per word) then skip
    // the driver's staging copy. TIERLM_PINNED=0 uses plain memory, =1 pinned with any GPU engine that offers it.
    std::vector<ggml_backend_buffer_type_t> sched_bufts;
    for (ggml_backend_t b : backends) sched_bufts.push_back(ggml_backend_get_default_buffer_type(b));
    {
        const char* e = std::getenv("TIERLM_PINNED");
        ggml_backend_dev_t gd = G > 0 ? ggml_backend_get_device(m->gpus_[0]) : nullptr;
        const bool cuda = gd && cuda_like(ggml_backend_dev_name(gd));
        const bool want = e ? std::strcmp(e, "0") != 0 : cuda;
        ggml_backend_buffer_type_t host = gd && want ? ggml_backend_dev_host_buffer_type(gd) : nullptr;
        if (host && ggml_backend_supports_buft(m->cpu_, host)) sched_bufts.back() = host;
    }
    m->sched_ = ggml_backend_sched_new(backends.data(), sched_bufts.data(), n_backends, m->graph_size_, false, offload);
    if (!m->sched_) throw std::runtime_error("failed to create the scheduler");
    // CPU and GPU at once on split expert layers (TIERLM_OVERLAP=0: one after the other, as before)
    // (TIERLM_OVERLAP=2, for tests: the same graph, but each step still waits for the one before)
    { const char* e = std::getenv("TIERLM_OVERLAP"); m->overlap_ = !(e && !std::strcmp(e, "0")); }
    if (const char* e = std::getenv("TIERLM_COLD_SKIP")) m->cold_skip_ = std::max(0.0f, (float)std::atof(e));
    m->mb_setup(opt);
    if (m->lend_buf_) {                                          // (0.9.13: see lend_)
        if (const char* e = std::getenv("TIERLM_LEND_MARGIN_MB")) m->lend_margin_ = (size_t)std::max(0, std::atoi(e)) << 20;
        if (const char* e = std::getenv("TIERLM_LEND_KEEP_TOK")) m->lend_keep_tok_ = std::max(1, std::atoi(e));
        m->lend_after_prompt_ = true;                            // (the load reserved a long prompt's working memory)
        std::fprintf(stderr, "VRAM lent to experts: on (a long prompt's working memory holds experts while replies are written)\n");
    }
    ggml_backend_sched_set_overlap(m->sched_, m->overlap_ && !(std::getenv("TIERLM_OVERLAP") && !std::strcmp(std::getenv("TIERLM_OVERLAP"), "2")));
    m->graph_mem_size_ = ggml_tensor_overhead() * m->graph_size_ + ggml_graph_overhead_custom(m->graph_size_, false);

    // Reserve compute memory once, for the largest graph we will ever build (a full batch at the end
    // of the context), so it is not re-planned on every token.
    m->setup_stream();
    // Streamed, the RAM experts' pass costs about the same whatever the batch (Flash-Next, RTX 5090, 256K context,
    // 35.8 GB of experts in RAM: 1.0 to 1.15 s for 512 to 1,600 new tokens), and the CPU passes that at about 256
    // tokens (measured over agent sessions, medians: 180 tokens 0.76 s, 230 0.93 s, 290 1.16 s, 385 1.88 s, 480
    // 1.69 s). So streamed batches start at 256 tokens instead of 512 (TIERLM_COLD_OFFLOAD_MIN: at that size).
    // (only the layers that are streamed: a layer whose RAM experts are copied the old way keeps its own size)
    m->stream_min_ = std::getenv("TIERLM_COLD_OFFLOAD_MIN") ? m->cold_offload_min_ : std::min(m->cold_offload_min_, 256);
    // A looped model's prompt steps are small (Inkling 2: 128 tokens at 32K, see batch_span_ below), and without the
    // stream its loop's RAM experts are the CPU's on every pass: about 11 ms a token with 8 GB of them in RAM (RTX
    // 5090, 4 threads), against about 0.3 s a step to stream them. So it streams from 64 tokens.
    if (hp.looped() && !std::getenv("TIERLM_COLD_OFFLOAD_MIN")) m->stream_min_ = std::min(m->stream_min_, 64);
    // Auto prompt batch size: 4,096 when streamed (see setup_stream: the copies then hide behind the work; 2,048
    // was copy-bound, 8,192's working memory pushed experts out of VRAM)
    if (opt.batch <= 0 && !m->stream_.layers.empty()) m->batch_ = std::min(4096, std::max(256, m->max_ctx_));
    if (m->swa_R_) m->batch_ = std::min(m->batch_, m->ring_extra_ * 4 / 5);   // (a step never writes more than the rings allow for)
    if (hp.ink) {
        // Inkling 2's attention has a bias for every head, query and key, so it is worked out in the open: a few
        // tensors of heads x new tokens x cache, 4 bytes each. Mini (24 heads) at 32K with 2,048 new tokens: 6.4 GB a
        // tensor, 20 GB of working memory, which pushed 14 GB of the weights out of an RTX 5090's VRAM. So a prompt
        // step is 256 tokens at most and gets smaller with the cache, in 16s: tokens x cache stays under 256 x 16,384
        // for 24 heads (about 1.3 GB of working memory), 128 tokens a step at 32K, 16 at 256K.
        int nh = 1;
        for (int i = 0; i < hp.n_layer; ++i) nh = std::max(nh, hp.nh_at(i));
        if (opt.batch <= 0) m->batch_ = std::min(m->batch_, 256);
        m->batch_gran_ = 16;
        m->batch_span_ = std::clamp(16384 * 24 / nh / 256 * 256, 1024, 65536);
    }
    if (const char* e = std::getenv("TIERLM_BATCH_SPAN")) m->batch_span_ = std::max(0, std::atoi(e));
    if (m->hp_.dsv4) m->batch_span_ = 0;                             // (DeepSeek V4's attention has its own memory pattern)
    if (m->dfl_) {                                                   // the DFlash drafter's weights, by name
        Dflash& D = *m->dfl_;
        const DflashConfig& cf = D.cf;
        auto T = [&](const std::string& n) {
            ggml_tensor* t = ggml_get_tensor(m->wctx_, ("dflash." + n).c_str());
            if (!t) throw std::runtime_error("the DFlash drafter in " + D.dir + " has no tensor " + n);
            return t;
        };
        auto want = [&](ggml_tensor* t, int64_t a0, int64_t a1, int64_t a2 = 1) {
            if (t->ne[0] != a0 || t->ne[1] != a1 || t->ne[2] != a2)
                throw std::runtime_error(std::string("the DFlash drafter's ") + ggml_get_name(t) + " has another shape than its config.json says");
            return t;
        };
        const int64_t H = cf.hidden, G = H / cf.conv_group;
        D.w.fc = want(T("fc.weight"), (int64_t)cf.taps.size() * H, H);
        D.w.hidden_norm = want(T("hidden_norm.weight"), H, 1);
        D.w.norm = want(T("norm.weight"), H, 1);
        D.w.sel_proj = want(T("candidate_selector.hidden_projection.weight"), H, cf.sel_rank);
        for (int l = 0; l < cf.n_layer; ++l) {
            const std::string b = "layers." + std::to_string(l) + ".";
            DflashLayer L;
            L.in_norm = want(T(b + "input_layernorm.weight"), H, 1);
            L.post_norm = want(T(b + "post_attention_layernorm.weight"), H, 1);
            L.wq = want(T(b + "self_attn.q_proj.weight"), H, (int64_t)cf.n_head * cf.head_dim);
            L.wk = want(T(b + "self_attn.k_proj.weight"), H, (int64_t)cf.n_kv * cf.head_dim);
            L.wv = want(T(b + "self_attn.v_proj.weight"), H, (int64_t)cf.n_kv * cf.head_dim);
            L.wo = want(T(b + "self_attn.o_proj.weight"), (int64_t)cf.n_head * cf.head_dim, H);
            L.q_norm = want(T(b + "self_attn.q_norm.weight"), cf.head_dim, 1);
            L.k_norm = want(T(b + "self_attn.k_norm.weight"), cf.head_dim, 1);
            L.gate = want(T(b + "mlp.gate_proj.weight"), H, cf.ffn);
            L.up = want(T(b + "mlp.up_proj.weight"), H, cf.ffn);
            L.down = want(T(b + "mlp.down_proj.weight"), cf.ffn, H);
            L.aconv_base = want(T(b + "attention_conv.base_kernel"), H, cf.conv_taps, 2);
            L.aconv_proj = want(T(b + "attention_conv.kernel_projection.weight"), H, 2 * cf.conv_taps * G);
            L.mconv_base = want(T(b + "mlp_conv.base_kernel"), H, cf.conv_taps, 2);
            L.mconv_proj = want(T(b + "mlp_conv.kernel_projection.weight"), H, 2 * cf.conv_taps * G);
            D.w.layers.push_back(L);
        }
        D.map = std::make_unique<MappedFile>();
        D.map->open(D.file);
        for (const SafeTensor& t : read_safetensors_header(D.file)) {
            if (t.name == "candidate_selector.predecessor_codebook") D.sel.pred = (const uint16_t*)(D.map->data() + t.offset);
            if (t.name == "candidate_selector.successor_codebook") D.sel.succ = (const uint16_t*)(D.map->data() + t.offset);
        }
        if (!D.sel.pred || !D.sel.succ) throw std::runtime_error("the DFlash drafter in " + D.dir + " has no candidate selector tables");
        D.sel.rank = cf.sel_rank; D.sel.k = cf.sel_k;
        D.tap_slot.assign(hp.n_layer, -1);
        for (size_t j = 0; j < cf.taps.size(); ++j) D.tap_slot[cf.taps[j] + 1] = (int)j;
        D.ring_pos.assign(cf.window, -1);
    }
    const bool plans_on = (m->mtp_ || m->dfl_) && m->flash_attn_ && !(std::getenv("TIERLM_PLANS") && !std::strcmp(std::getenv("TIERLM_PLANS"), "0")) &&
                          !std::getenv("TIERLM_DUMP_SCHED");
    if (plans_on) m->check_main_ = true;
    if (!m->reserve_worst()) throw std::runtime_error("failed to reserve compute memory");
    if (std::getenv("TIERLM_MEM_PROBE")) { m->reserve_worst(true); m->reserve_worst(); }   // (measuring undoes the reservation)
    if (!m->gpus_.empty()) m->place_.compute_gpu = ggml_backend_sched_get_buffer_size(m->sched_, m->gpus_[0]) + m->stream_.bytes;
    if (std::getenv("TIERLM_PROFILE") && !m->gpus_.empty())
        std::fprintf(stderr, "profile: working memory for the largest batch: %.0f MB of VRAM (a check of up to %d tokens fits in it)\n",
                     m->place_.compute_gpu / 1048576.0, m->check_width_);
    // A draft block: the check's graph stays placed on the main scheduler (reserve_worst above made room for it), and
    // the block's own steps (one token for each guess; a few when it catches up) get small schedulers of their own
    // (see Plan). Counted with the compute memory, so the VRAM kept free covers them.
    if (plans_on && m->mtp_) {
        auto make = [&](Plan& p, int w) {
            p.sched = ggml_backend_sched_new(backends.data(), sched_bufts.data(), n_backends, m->graph_size_, false, offload);
            if (!p.sched) return;
            ggml_backend_sched_set_overlap(p.sched, m->overlap_ && !(std::getenv("TIERLM_OVERLAP") && !std::strcmp(std::getenv("TIERLM_OVERLAP"), "2")));
            p.mem.resize(m->graph_mem_size_);
            w = std::min(w, m->max_ctx_);
            Graph g = m->build_mtp(w, m->max_ctx_ - w, &p.mem);
            const bool fits = ggml_backend_sched_reserve(p.sched, g.gf);
            if (std::getenv("TIERLM_MEM_PROBE")) {                // the graph's biggest results
                std::vector<std::pair<size_t, int>> big;
                for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
                    ggml_tensor* t = ggml_graph_node(g.gf, i);
                    if (t->view_src || t->op == GGML_OP_NONE) continue;
                    big.push_back({ggml_nbytes(t), i});
                }
                std::sort(big.rbegin(), big.rend());
                for (size_t k = 0; k < big.size() && k < 10; ++k) {
                    ggml_tensor* t = ggml_graph_node(g.gf, big[k].second);
                    std::fprintf(stderr, "probe: draft block, %d tokens: node %d %s %s %.1f MB [%lld x %lld x %lld x %lld]\n", w, big[k].second, ggml_op_desc(t),
                                 ggml_type_name(t->type), big[k].first / 1048576.0, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
                }
            }
            ggml_free(g.ctx);
            if (!fits) { ggml_backend_sched_free(p.sched); p.sched = nullptr; p.mem = {}; return; }   // (as before)
            if (!m->gpus_.empty()) m->place_.compute_gpu += ggml_backend_sched_get_buffer_size(p.sched, m->gpus_[0]);
            if (std::getenv("TIERLM_PROFILE") && !m->gpus_.empty())
                std::fprintf(stderr, "profile: the draft block's %s working memory: %.0f MB of VRAM\n", w == 1 ? "one-token step's" : "catching-up step's",
                             ggml_backend_sched_get_buffer_size(p.sched, m->gpus_[0]) / 1048576.0);
        };
        make(m->mtp1_, 1);
        // A quantized cache: the GPU's attention reads it as it is for one or two tokens only; for more it first
        // makes f16 copies of the whole cache's keys and values (Flash-Next at 256K: 518 MB for this plan alone). So
        // there the catching-up goes two tokens at a time (see mtp_eval).
        m->mtpk_w_ = ggml_is_quantized((ggml_type)m->kv_t_) ? 2 : 9;
        if (const char* e = std::getenv("TIERLM_MTP_STEP")) m->mtpk_w_ = std::clamp(std::atoi(e), 1, 9);   // (tests)
        make(m->mtpk_, m->mtpk_w_);
    }
    return m;
}

// ggml's scheduler gives any op without weights of its own (norms, RoPE, attention over the cache...) to the
// GPU if it can run it, even in the middle of a layer whose weights are in RAM. Each such op costs two
// GPU<->CPU hand-offs, which on Windows cost more than the GPU saves. So in a layer split, every op of a RAM
// layer is pinned to the CPU, and the work changes device once per token.
void Model::pin_cpu_layers(const Graph& g, ggml_backend_sched* sc) {
    if (!sc) sc = sched_;
    // Debugging: TIERLM_CPU_OPS=SSM_CONV,GATED_DELTA_NET,... runs those op types on the CPU, to find which
    // GPU kernel disagrees with the reference.
    if (const char* ops = std::getenv("TIERLM_CPU_OPS"); ops && main_ != cpu_) {
        const std::string list = std::string(",") + ops + ",";
        for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
            ggml_tensor* t = ggml_graph_node(g.gf, i);
            if (list.find(std::string(",") + ggml_op_name(t->op) + ",") != std::string::npos)
                ggml_backend_sched_set_tensor_backend(sc, t, cpu_);
        }
    }
    for (ggml_tensor* t : g.cpu_ops) ggml_backend_sched_set_tensor_backend(sc, t, cpu_);
    // (said for every return below, and last: nothing after it may send these to the CPU)
    struct GpuOps { const Graph& g; ggml_backend_sched* sc; ggml_backend_t gpu;
                    ~GpuOps() { if (gpu) for (ggml_tensor* t : g.gpu_ops) ggml_backend_sched_set_tensor_backend(sc, t, gpu); } }
        gpu_ops_last{g, sc, gpus_.empty() || main_ == cpu_ ? nullptr : gpus_[0]};
    if (!pin_layers_) return;
    // A big prompt batch with the RAM layers' weights pinned (0.9.7): a RAM layer's work is left to the scheduler
    // instead of pinned to the CPU, so the GPU does it, copying the weights over (from cold_offload_min_ tokens, as for
    // RAM experts) and the layer's memory (cache, running memories) in and its updates back: what writes into a RAM
    // tensor stays with it. Until 0.9.7 a RAM layer ran wholly on the CPU, prompts too: Qwen3.8-27B Q8_0 on a 16 GB
    // RTX 5080 (35 of 64 layers in RAM) read a 2,212-token prompt at 19 tok/s. Qwen3.8-27B Q6_K, an RTX 5090 held
    // to 12 GB (34 layers in RAM, 8 threads), 1,739 tokens: 75 tok/s on the CPU; 229 with only the products with
    // weights handed over (the rest of the layer stayed on the CPU); 1,421 all of it. TIERLM_LEND=0: as before.
    static const int offload_batch = [] { const char* e = getenv("GGML_OP_OFFLOAD_MIN_BATCH"); return e ? atoi(e) : 32; }();
    static const bool lend_off = std::getenv("TIERLM_LEND") && !std::strcmp(std::getenv("TIERLM_LEND"), "0");
    const bool lend = !lend_off && gpus_.size() == 1 && (place_.pinned_weights > 0 || lend_plain_) &&
                      g.n_tok >= std::max(offload_batch, cold_offload_min_);
    if (lend) g.lent_bytes = (double)(place_.cpu_weights - std::min<uint64_t>(place_.cpu_weights, ram_table_bytes()));   // (Data movement)
    // A view computes nothing: it is its source's memory, so it can only be where its source is. A layer that takes a
    // view of what another device holds or made must not pin it (Inkling 2's depth mixers reshape every earlier
    // block's output and the embedding's, and take columns of query tables that are weights of the whole model):
    // those are left to the scheduler, which puts a view with its source and copies for the step that reads it.
    std::unordered_map<const ggml_tensor*, int> dev_of;
    for (const auto& [t, layer] : g.owner)
        if (layer >= 0 && layer < (int)layer_dev_.size()) dev_of[t] = layer_dev_[layer];
    for (const auto& [t, layer] : g.owner) {
        if (layer < 0 || layer >= (int)layer_dev_.size()) continue;
        const int d = layer_dev_[layer];
        static const bool pin_views = std::getenv("TIERLM_PIN_VIEWS") != nullptr;   // (developers: every view pinned, as before 0.9.4)
        if (const ggml_tensor* src = pin_views ? nullptr : t->view_src) {
            const auto it = dev_of.find(src);
            const bool here = it != dev_of.end() ? it->second == d             // made by a layer on this device,
                                                 : src->op == GGML_OP_NONE && !src->buffer;   // or an input of the graph
            if (!here) continue;
        }
        if (d < 0) { if (!lend) ggml_backend_sched_set_tensor_backend(sc, t, cpu_); }
        else if (gpus_.size() > 1) ggml_backend_sched_set_tensor_backend(sc, t, gpus_[d]);
    }
}

// ---- the cache's cells, shared by the conversations ----
std::vector<int> Model::alloc_cells(int s, int n) {
    if (n > n_free_) throw std::runtime_error("context full (" + std::to_string(max_ctx_) + " tokens" +
                                              (n_seq_max() > 1 ? ", shared by all conversations)" : ")"));
    std::vector<int> got;
    got.reserve(n);
    auto& mine = seq_cells_[s];
    for (int c = free_lo_; (int)got.size() < n; ++c) {
        if (c >= (int)cell_seq_.size()) throw std::runtime_error("context cells out of step (no free cell found)");
        if (cell_seq_[c] >= 0) continue;
        cell_seq_[c] = s;
        cell_pos_[c] = (int)mine.size();
        mine.push_back(c);
        got.push_back(c);
        free_lo_ = c + 1;
        hi_ = std::max(hi_, c + 1);
    }
    n_free_ -= n;
    return got;
}

void Model::free_cells_from(int s, int n) {
    auto& mine = seq_cells_[s];
    n = std::max(0, n);
    // Rings: cut back further than they keep, the window the next token reads has been written over: from the start
    if (swa_R_ && n > 0 && n < (int)mine.size() && std::max(0, n - hp_.n_swa + 1) + swa_R_ <= (int)mine.size() - 1) n = 0;
    for (int i = n; i < (int)mine.size(); ++i) {
        const int c = mine[i];
        cell_seq_[c] = cell_pos_[c] = -1;
        free_lo_ = std::min(free_lo_, c);
        ++n_free_;
    }
    if ((int)mine.size() > n) mine.resize(n);
    while (hi_ > 0 && cell_seq_[hi_ - 1] < 0) --hi_;
    rope_truncate(s, n);
}

// Images: the 3-part positions of a conversation's first n positions are kept; the next text position is one
// past the largest of them.
void Model::rope_truncate(int s, int n) {
    if (s >= (int)seq_rope_.size()) return;
    auto& r = seq_rope_[s];
    if ((int)r.size() > n) r.resize(std::max(0, n));
    if (s < (int)seq_tok_.size() && (int)seq_tok_[s].size() > n) seq_tok_[s].resize(std::max(0, n));
    for (QsaLayer& Q : qsa_)
    {
        if (s < (int)Q.keys.size() && Q.keys[s].size() > (size_t)std::max(0, n) * hp_.qsa_dim) Q.keys[s].resize((size_t)std::max(0, n) * hp_.qsa_dim);
        const size_t nb = (size_t)std::max(0, n) / Q.ratio;     // blocks still whole
        if (s < (int)Q.blocks.size() && Q.blocks[s].size() > nb * hp_.qsa_dim) Q.blocks[s].resize(nb * hp_.qsa_dim);
    }
    int next = 0;
    for (const auto& p : r) next = std::max(next, std::max(p[0], std::max(p[1], p[2])) + 1);
    seq_next_[s] = next;
}

const Model::ImageRec* Model::image_of(int32_t id) const {
    for (const ImageRec& im : images_)
        if (id >= im.first && id < im.first + im.rows * im.cols) return &im;
    return nullptr;
}

int32_t Model::find_image(uint64_t key) {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // steps read the images under this lock
    for (ImageRec& im : images_) if (im.key == key) { im.used = ++image_clock_; return im.first; }
    return -1;
}

int32_t Model::add_image(uint64_t key, std::vector<float> words, int rows, int cols) {
    if (rows <= 0 || cols <= 0 || words.size() != (size_t)rows * cols * hp_.n_embd)
        throw std::runtime_error("image words don't match the model (is the vision file for this model?)");
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (const int32_t f = find_image(key); f >= 0) return f;
    // Forget the least recently used images beyond ~1 GB (they can be added again; cached conversations that
    // used them simply read the new ids again).
    size_t bytes = words.size() * sizeof(float);
    for (const ImageRec& im : images_) bytes += im.words.size() * sizeof(float);
    while (bytes > ((size_t)1 << 30) && !images_.empty()) {
        auto old = std::min_element(images_.begin(), images_.end(), [](const ImageRec& a, const ImageRec& b) { return a.used < b.used; });
        bytes -= old->words.size() * sizeof(float);
        images_.erase(old);
    }
    if ((int64_t)next_image_id_ + (int64_t)rows * cols >= INT32_MAX) next_image_id_ = kImageIdBase;   // (never in practice)
    ImageRec im;
    im.key = key; im.first = next_image_id_; im.rows = rows; im.cols = cols; im.words = std::move(words); im.used = ++image_clock_;
    next_image_id_ += rows * cols;
    images_.push_back(std::move(im));
    return images_.back().first;
}

int Model::cells_end() const { return hi_; }

void Model::clear_state(int s) {
    std::vector<uint8_t> zeros;
    for (Layer& L : layers_)
        for (ggml_tensor* t : {L.recurrent ? L.conv_states[s] : nullptr, L.recurrent ? L.ssm_states[s] : nullptr,
                               s < (int)L.ple_states.size() ? L.ple_states[s] : nullptr})
            if (t) {
                zeros.assign(ggml_nbytes(t), 0);
                ggml_backend_tensor_set(t, zeros.data(), 0, zeros.size());
            }
    for (ggml_tensor* t : loop_states_of(s)) {                     // Inkling 2's convolutions' inputs, a loop's later passes
        zeros.assign(ggml_nbytes(t), 0);
        ggml_backend_tensor_set(t, zeros.data(), 0, zeros.size());
    }
}

std::vector<ggml_tensor*> Model::loop_states_of(int s) const {
    std::vector<ggml_tensor*> v;
    for (const Layer& L : layers_) if (s < (int)L.ink_states.size()) v.push_back(L.ink_states[s]);
    for (const Layer& L : loop_slots_) {
        if (s < (int)L.ink_states.size()) v.push_back(L.ink_states[s]);
        if (s < (int)L.conv_states.size()) { v.push_back(L.conv_states[s]); v.push_back(L.ssm_states[s]); }
    }
    return v;
}

// Each token sees the cells of its own conversation up to its own position (sliding-window layers: only the last
// n_swa of those). Cells of other conversations, free cells and the padding past the last used cell: -inf.
void Model::fill_masks(Graph& g, int n_kv, const std::vector<int>& tok_seq, const std::vector<int>& tok_pos) {
    const int n_tok = (int)tok_seq.size();
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> mask((size_t)n_kv * n_tok, ninf);
    const int end = std::min(n_kv, hi_);
    // Usually a conversation's cells are its positions (cell q holds position q: one conversation, never cut in the
    // middle): how far that holds, per conversation, so those rows' seen part is one fill. Past it, its own list is
    // walked (positions up to p), not the whole cache. (Each row walked was 1.1 ms for a 9-token check at 128K.)
    std::map<int, int> plain;                                     // conversation: positions [0, n) are cells [0, n)
    for (int t = 0; t < n_tok; ++t) {
        ggml_fp16_t* row = mask.data() + (size_t)t * n_kv;
        const int s = tok_seq[t], p = tok_pos[t];
        const auto& mine = seq_cells_[s];
        auto it = plain.find(s);
        if (it == plain.end()) {
            int n = 0;
            const int most = (int)mine.size();
            while (n < most && mine[n] == n) ++n;
            it = plain.emplace(s, n).first;
        }
        const int run = std::min(it->second, p + 1);                // positions [0, run) in cells [0, run)
        std::fill(row, row + std::min(run, end), zero);
        for (int q = run; q <= p && q < (int)mine.size(); ++q) if (mine[q] < end) row[mine[q]] = zero;
    }
    // (a mask no layer uses, as with a model whose layers are all sliding-window or none are, gets no memory: skipped)
    if (g.mask && g.mask->buffer) ggml_backend_tensor_set(g.mask, mask.data(), 0, sizeof(ggml_fp16_t) * mask.size());
    if (!g.mask_pieces.empty() && g.mask_piece_rows > 0) {
        // (finite, so a piece of the cache where a token sees nothing still has a sum: about e^-30000 of the others,
        // which is 0 in every float; with -inf its softmax would be 0/0)
        const ggml_fp16_t fin = ggml_fp32_to_fp16(-30000.0f);
        std::vector<ggml_fp16_t> mf;
        for (size_t k = 0; k < g.mask_pieces.size(); ++k) {
            ggml_tensor* mp = g.mask_pieces[k];
            if (!mp || !mp->buffer) continue;
            const int r0 = (int)k * g.mask_piece_rows, rows = (int)mp->ne[0];
            mf.resize((size_t)rows * n_tok);
            for (int t = 0; t < n_tok; ++t) {
                const ggml_fp16_t* src = mask.data() + (size_t)t * n_kv + r0;
                ggml_fp16_t* dst = mf.data() + (size_t)t * rows;
                for (int r = 0; r < rows; ++r) dst[r] = src[r] == ninf ? fin : src[r];
            }
            ggml_backend_tensor_set(mp, mf.data(), 0, sizeof(ggml_fp16_t) * mf.size());
        }
    }
    if (g.mask_swa && g.mask_swa->buffer && swa_R_) {            // rings: each token's window, by slot
        const int W = (int)g.mask_swa->ne[0];
        std::vector<ggml_fp16_t> m((size_t)W * n_tok, ninf);
        for (int t = 0; t < n_tok; ++t) {
            ggml_fp16_t* row = m.data() + (size_t)t * W;
            const int s = tok_seq[t], p = tok_pos[t];
            for (int q = std::max(0, p - hp_.n_swa + 1); q <= p; ++q) {
                const int slot = s * swa_R_ + q % swa_R_;
                if (slot < W) row[slot] = zero;
            }
        }
        ggml_backend_tensor_set(g.mask_swa, m.data(), 0, sizeof(ggml_fp16_t) * m.size());
    } else if (g.mask_swa && g.mask_swa->buffer) {
        for (int t = 0; t < n_tok; ++t) {
            ggml_fp16_t* row = mask.data() + (size_t)t * n_kv;
            const auto& mine = seq_cells_[tok_seq[t]];
            for (int q = 0; q <= tok_pos[t] - hp_.n_swa && q < (int)mine.size(); ++q) if (mine[q] < end) row[mine[q]] = ninf;
        }
        ggml_backend_tensor_set(g.mask_swa, mask.data(), 0, sizeof(ggml_fp16_t) * mask.size());
    }
    if (hp_.ink) fill_ink_inputs(g, n_kv, tok_seq, tok_pos);
}

// Inkling 2's inputs: each token's log scale (full-attention layers), and per token and cache cell, the row of the
// relative-bias table to add: the distance back to that cell's position when it is within the table, else the last
// row (zero bias; cells the mask hides get it too). Sliding layers' tables cover their window.
void Model::fill_ink_inputs(Graph& g, int n_kv, const std::vector<int>& tok_seq, const std::vector<int>& tok_pos) {
    const int n_tok = (int)tok_seq.size();
    if (g.ink_tau && g.ink_tau->buffer) {
        std::vector<float> tau(n_tok);
        for (int t = 0; t < n_tok; ++t)
            tau[t] = 1.0f + hp_.ink_log_alpha * std::log(std::max(1.0f, (float)(tok_pos[t] + 1) / (float)hp_.ink_log_floor));
        ggml_backend_tensor_set(g.ink_tau, tau.data(), 0, sizeof(float) * tau.size());
    }
    const int end = std::min(n_kv, hi_);
    auto by_cells = [&](ggml_tensor* dst, int ext) {              // by cache cell (each conversation's own list)
        const int W = (int)dst->ne[0];
        std::vector<int32_t> idx((size_t)W * n_tok, ext);
        for (int t = 0; t < n_tok; ++t) {
            int32_t* row = idx.data() + (size_t)t * W;
            const auto& mine = seq_cells_[tok_seq[t]];
            const int p = tok_pos[t];
            for (int q = std::max(0, p - ext + 1); q <= p && q < (int)mine.size(); ++q)
                if (mine[q] < end && mine[q] < W) row[mine[q]] = p - q;
        }
        ggml_backend_tensor_set(dst, idx.data(), 0, sizeof(int32_t) * idx.size());
    };
    if (g.ink_rel && g.ink_rel->buffer) by_cells(g.ink_rel, hp_.ink_rel_extent);
    if (g.ink_rel_swa && g.ink_rel_swa->buffer) {
        if (!swa_R_) by_cells(g.ink_rel_swa, hp_.n_swa);
        else {                                                    // rings: by slot
            const int W = (int)g.ink_rel_swa->ne[0], ext = hp_.n_swa;
            std::vector<int32_t> idx((size_t)W * n_tok, ext);
            for (int t = 0; t < n_tok; ++t) {
                int32_t* row = idx.data() + (size_t)t * W;
                const int s = tok_seq[t], p = tok_pos[t];
                for (int q = std::max(0, p - ext + 1); q <= p; ++q) {
                    const int slot = s * swa_R_ + q % swa_R_;
                    if (slot < W) row[slot] = p - q;
                }
            }
            ggml_backend_tensor_set(g.ink_rel_swa, idx.data(), 0, sizeof(int32_t) * idx.size());
        }
    }
}

void Model::seq_reset(int s) {
    if (s == 0) { reset(); return; }
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    free_cells_from(s, 0);
    if (hp_.hybrid) clear_state(s);
}

void Model::seq_truncate(int s, int n) {
    if (s == 0) { truncate(n); return; }
    if (n >= seq_past(s)) return;
    if (hp_.hybrid || hp_.dsv4) { seq_reset(s); return; }      // the running memory can't be rewound
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // (another conversation's step uses the cell tables)
    free_cells_from(s, n);
}

void Model::reset() {
    release_pending();
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    n_past_ = 0;
    free_cells_from(0, 0);
    if (hp_.hybrid) clear_state(0);                             // clear the running memory
    ckpts_.clear();
}

void Model::checkpoint() {
    if (!hp_.hybrid) return;
    release_pending();
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    while (!ckpts_.empty() && ckpts_.back().n_past >= n_past_) ckpts_.pop_back();   // (one here already, or past the end: replaced)
    Snapshot ck;
    ck.n_past = n_past_;
    auto grab = [&](ggml_tensor* t) {
        ck.parts.emplace_back(ggml_nbytes(t));
        ggml_backend_tensor_get(t, ck.parts.back().data(), 0, ggml_nbytes(t));
        ck.bytes += ggml_nbytes(t);
    };
    for (const auto& L : layers_) {
        if (L.conv_state) { grab(L.conv_state); grab(L.ssm_state_t); }
        if (!L.ple_states.empty()) grab(L.ple_states[0]);
    }
    if (mtp_ && mtp_->conv_state) { grab(mtp_->conv_state); grab(mtp_->ssm_state_t); }
    for (ggml_tensor* t : loop_states_of(0)) grab(t);
    ckpts_.push_back(std::move(ck));
    // Too many, or too much RAM: the one whose neighbours are closest together goes (never the first or the last),
    // so the ones kept stay spread over the conversation.
    static const size_t max_n = [] { const char* e = std::getenv("TIERLM_ANCHORS"); return (size_t)std::max(1, e ? std::atoi(e) : 12); }();
    static const size_t max_bytes = [] { const char* e = std::getenv("TIERLM_ANCHORS_MB"); return (size_t)(e ? std::atoll(e) : 1536) << 20; }();
    auto total = [&] { size_t n = 0; for (const Snapshot& c : ckpts_) n += c.bytes; return n; };
    while (ckpts_.size() > 1 && (ckpts_.size() > max_n || total() > max_bytes)) {
        size_t drop = 0;
        int gap = INT_MAX;
        for (size_t i = 1; i + 1 < ckpts_.size(); ++i) {
            const int g = ckpts_[i + 1].n_past - ckpts_[i - 1].n_past;
            if (g < gap) { gap = g; drop = i; }
        }
        ckpts_.erase(ckpts_.begin() + (std::ptrdiff_t)drop);       // (two left: the earlier one)
    }
}

void Model::truncate(int n) {
    release_pending();
    if (n >= n_past_) return;
    // DeepSeek V4: its rings keep d4_slack positions more than they need, so going back that far is just forgetting;
    // further back, what's needed may have been written over: start again
    if (hp_.dsv4 && n_past_ - n > d4_slack) { reset(); return; }
    if (hp_.hybrid) {                                           // the running memory can't be rewound...
        while (!ckpts_.empty() && (ckpts_.back().n_past > n || ckpts_.back().n_past > n_past_)) ckpts_.pop_back();
        if (ckpts_.empty()) { reset(); return; }
        const Snapshot& ck = ckpts_.back();                     // ...but it can go back to the last checkpoint before n
        std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
        n_past_ = ck.n_past;
        free_cells_from(0, n_past_);
        rope_truncate(0, n_past_);
        size_t i = 0;
        auto put = [&](ggml_tensor* t) { const auto& p = ck.parts.at(i++); ggml_backend_tensor_set(t, p.data(), 0, p.size()); };
        for (const auto& L : layers_) {
            if (L.conv_state) { put(L.conv_state); put(L.ssm_state_t); }
            if (!L.ple_states.empty()) put(L.ple_states[0]);
        }
        if (mtp_ && mtp_->conv_state) { put(mtp_->conv_state); put(mtp_->ssm_state_t); }
        for (ggml_tensor* t : loop_states_of(0)) put(t);
        if ((int)seq_cells_[0].size() != n_past_) reset();          // (rings: further back than they hold, start again)
        return;
    }
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // (another conversation's step uses the cell tables)
    n_past_ = n < 0 ? 0 : n;
    free_cells_from(0, n_past_);
    n_past_ = (int)seq_cells_[0].size();                          // (rings: maybe from the start, see free_cells_from)
}

// Conversation 0's positions, in order, as runs of consecutive cache cells: {first cell, count} (one run when it
// has the cache to itself). The KV cache keeps cell c at offset c * nb[2] in each K and V tensor; the MTP block's
// cache is by position (one run from 0). DeltaNet layers' memories are small and copied whole.
static std::vector<std::pair<int, int>> runs_of(const std::vector<int>& cells) {
    std::vector<std::pair<int, int>> r;
    for (int c : cells) {
        if (!r.empty() && r.back().first + r.back().second == c) ++r.back().second;
        else r.push_back({c, 1});
    }
    return r;
}

Model::Snapshot Model::save() const {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    Snapshot s;
    s.n_past = n_past_;
    s.rope = seq_rope_[0];
    if (!seq_tok_.empty()) s.tok = seq_tok_[0];
    for (const QsaLayer& Q : qsa_) s.qsa.push_back(Q.keys[0]);
    const auto runs = runs_of(seq_cells_[0]);
    const std::vector<std::pair<int, int>> by_pos(n_past_ ? 1 : 0, {0, n_past_});
    auto grab = [&](ggml_tensor* t, size_t n) {
        s.parts.emplace_back(n);
        if (n) ggml_backend_tensor_get(t, s.parts.back().data(), 0, n);
        s.bytes += n;
    };
    auto grab_rows = [&](ggml_tensor* t, const std::vector<std::pair<int, int>>& rs) {
        const size_t row = t->nb[2];
        s.parts.emplace_back((size_t)n_past_ * row);
        size_t off = 0;
        for (auto [c, n] : rs) { ggml_backend_tensor_get(t, s.parts.back().data() + off, (size_t)c * row, (size_t)n * row); off += (size_t)n * row; }
        s.bytes += s.parts.back().size();
    };
    auto layer = [&](const Layer& L, bool mtp) {
        if (L.conv_state) { grab(L.conv_state, ggml_nbytes(L.conv_state)); grab(L.ssm_state_t, ggml_nbytes(L.ssm_state_t)); }
        if (!L.ple_states.empty()) grab(L.ple_states[0], ggml_nbytes(L.ple_states[0]));
        if (!L.ink_states.empty()) grab(L.ink_states[0], ggml_nbytes(L.ink_states[0]));
        if (L.k_cache && !mtp && hp_.kv_src(L.index) < 0 && ringed(L)) {   // rings: conversation 0's part whole
            grab(L.k_cache, (size_t)swa_R_ * L.k_cache->nb[2]);
            if (L.v_cache) grab(L.v_cache, (size_t)swa_R_ * L.v_cache->nb[2]);
        } else if (L.k_cache && (mtp || hp_.kv_src(L.index) < 0)) { grab_rows(L.k_cache, mtp ? by_pos : runs); if (L.v_cache) grab_rows(L.v_cache, mtp ? by_pos : runs); }
        if (L.d4_win) {                                           // DeepSeek V4: its rings whole, the entries made so far
            const int m = hp_.d4_ratio_at(L.index);
            grab(L.d4_win, ggml_nbytes(L.d4_win));
            for (ggml_tensor* t : {L.d4_c_rkv, L.d4_c_rgate, L.d4_i_rkv, L.d4_i_rgate}) if (t) grab(t, ggml_nbytes(t));
            for (ggml_tensor* t : {L.d4_ce, L.d4_ie}) if (t) grab(t, std::min(ggml_nbytes(t), (size_t)(n_past_ / m) * t->nb[1]));
        }
    };
    for (const auto& L : layers_) layer(L, false);
    if (mtp_) layer(*mtp_, true);
    for (const auto& L : loop_slots_) layer(L, false);
    return s;
}

void Model::restore(const Snapshot& s) {
    release_pending();
    ckpts_.clear();
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    n_past_ = 0;
    free_cells_from(0, 0);
    alloc_cells(0, s.n_past);                                     // throws if the other conversations left no room
    kv_ensure(cells_end());                                       // (0.9.13: the rows about to be written, see kv_grow_)
    n_past_ = s.n_past;
    seq_rope_[0] = s.rope;
    if ((int)seq_rope_[0].size() != s.n_past) {                   // (saved by a model without 3-part positions)
        seq_rope_[0].resize(s.n_past);
        for (int i = 0; i < s.n_past; ++i) seq_rope_[0][i] = {i, i, i};
    }
    rope_truncate(0, s.n_past);
    if (!seq_tok_.empty()) {
        if (hp_.any_ple() && (int)s.tok.size() != s.n_past) throw std::runtime_error("saved conversation doesn't match this model");
        seq_tok_[0] = s.tok;
    }
    if (!qsa_.empty()) {
        if (s.qsa.size() != qsa_.size()) throw std::runtime_error("saved conversation doesn't match this model");
        for (size_t i = 0; i < qsa_.size(); ++i) { qsa_[i].keys[0] = s.qsa[i]; qsa_[i].blocks[0].clear(); }   // (made again after the next step)
        qsa_upload();                                             // and the GPU's copy
    }
    const auto runs = runs_of(seq_cells_[0]);
    const std::vector<std::pair<int, int>> by_pos(s.n_past ? 1 : 0, {0, s.n_past});
    size_t i = 0;
    auto next = [&](ggml_tensor* t) -> const std::vector<uint8_t>& {
        if (i >= s.parts.size()) throw std::runtime_error("saved conversation doesn't match this model");
        const auto& p = s.parts[i++];
        if (p.size() > ggml_nbytes(t)) throw std::runtime_error("saved conversation doesn't match this model");
        return p;
    };
    auto put = [&](ggml_tensor* t) { const auto& p = next(t); if (!p.empty()) ggml_backend_tensor_set(t, p.data(), 0, p.size()); };
    auto put_rows = [&](ggml_tensor* t, const std::vector<std::pair<int, int>>& rs) {
        const auto& p = next(t);
        const size_t row = t->nb[2];
        if (p.size() != (size_t)s.n_past * row) throw std::runtime_error("saved conversation doesn't match this model");
        size_t off = 0;
        for (auto [c, n] : rs) { ggml_backend_tensor_set(t, p.data() + off, (size_t)c * row, (size_t)n * row); off += (size_t)n * row; }
    };
    auto layer = [&](const Layer& L, bool mtp) {
        if (L.conv_state) { put(L.conv_state); put(L.ssm_state_t); }
        if (!L.ple_states.empty()) put(L.ple_states[0]);
        if (!L.ink_states.empty()) put(L.ink_states[0]);
        if (L.k_cache && !mtp && hp_.kv_src(L.index) < 0 && ringed(L)) { put(L.k_cache); if (L.v_cache) put(L.v_cache); }
        else if (L.k_cache && (mtp || hp_.kv_src(L.index) < 0)) { put_rows(L.k_cache, mtp ? by_pos : runs); if (L.v_cache) put_rows(L.v_cache, mtp ? by_pos : runs); }
        if (L.d4_win) {
            put(L.d4_win);
            for (ggml_tensor* t : {L.d4_c_rkv, L.d4_c_rgate, L.d4_i_rkv, L.d4_i_rgate, L.d4_ce, L.d4_ie}) if (t) put(t);
        }
    };
    for (const auto& L : layers_) layer(L, false);
    if (mtp_) layer(*mtp_, true);
    for (const auto& L : loop_slots_) layer(L, false);
    if (i != s.parts.size()) throw std::runtime_error("saved conversation doesn't match this model");
}

const char* Model::kv_type() const { return ggml_type_name((ggml_type)kv_t_); }

bool Model::draft_ok() const {
    if (!qsa_.empty() || hp_.mamba) return false;                  // (Flash-Next's indexer keys, Mamba: not yet)
    for (const Layer& L : layers_) if (!L.ple_states.empty()) return false;
    return true;
}

bool Model::draft_mark() {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (!draft_ok()) return false;
    if (draft_keep_.empty() && (hp_.hybrid || hp_.ink)) {          // the copies, made once, beside the originals
        // (DeltaNet layers: their memory and convolution inputs; Inkling 2: the convolutions' inputs, every layer and
        // loop pass, of every conversation; draft_pass_: the pass each belongs to, so a guess copies only the ones its
        // passes write)
        std::map<ggml_backend_buffer_type_t, std::vector<std::pair<ggml_tensor*, ggml_tensor*>>> by;
        std::map<ggml_backend_buffer_type_t, std::vector<int>> pass_of;
        std::map<ggml_backend_buffer_type_t, ggml_context*> ctxs;
        const size_t n_t = 2 * (layers_.size() + loop_slots_.size()) * (size_t)std::max<size_t>(1, n_seq_max());
        auto keep = [&](ggml_tensor* t, int pass) {
            if (!t || !t->buffer) return;
            ggml_backend_buffer_type_t bt = ggml_backend_buffer_get_type(t->buffer);
            if (!ctxs.count(bt)) {
                ggml_init_params ip{ ggml_tensor_overhead() * n_t + 1024, nullptr, true };
                ctxs[bt] = ggml_init(ip);
            }
            by[bt].push_back({t, ggml_dup_tensor(ctxs[bt], t)});
            pass_of[bt].push_back(pass);
        };
        for (const Layer& L : layers_) {
            keep(L.ssm_state_t, 0); keep(L.conv_state, 0);
            for (ggml_tensor* t : L.ink_states) keep(t, 0);
        }
        for (size_t i = 0; i < loop_slots_.size(); ++i) {
            const int pass = 1 + (int)(i / (size_t)std::max(1, hp_.loop_n()));
            for (ggml_tensor* t : loop_slots_[i].ink_states) keep(t, pass);
            keep(loop_slots_[i].ssm_state_t, pass); keep(loop_slots_[i].conv_state, pass);
        }
        for (auto& [bt, ctx] : ctxs) {
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(ctx, bt);
            if (!b) { for (auto& [b2, c2] : ctxs) ggml_free(c2); for (auto bb : draft_buf_) ggml_backend_buffer_free(bb); draft_buf_.clear(); return false; }
            draft_buf_.push_back(b); draft_ctx_.push_back(ctx);
            for (auto& pr : by[bt]) draft_keep_.push_back(pr);
            for (int p : pass_of[bt]) draft_pass_.push_back(p);
        }
    }
    release_pending();
    draft_pos_ = n_past_;
    draft_passes_ = loop_draft_ > 0 ? loop_draft_ : hp_.loop_passes;
    std::vector<std::pair<const ggml_tensor*, ggml_tensor*>> cp;
    for (size_t i = 0; i < draft_keep_.size(); ++i)
        if (draft_pass_[i] < draft_passes_) cp.push_back({draft_keep_[i].first, draft_keep_[i].second});
    copy_many(cp);
    return true;
}

void Model::draft_rewind() {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (draft_pos_ < 0) return;
    release_pending();
    if (n_past_ > draft_pos_) {
        n_past_ = draft_pos_;
        free_cells_from(0, n_past_);
        rope_truncate(0, n_past_);
    }
    std::vector<std::pair<const ggml_tensor*, ggml_tensor*>> cp;
    for (size_t i = 0; i < draft_keep_.size(); ++i)
        if (draft_pass_[i] < draft_passes_) cp.push_back({draft_keep_[i].second, draft_keep_[i].first});
    copy_many(cp);
    draft_pos_ = -1;
}

bool Model::has_split_experts() const {
    // (and set_hot_only can be used: every split layer has at least as many experts in VRAM as a token picks)
    bool any = false;
    for (const Layer& L : layers_) {
        if (!L.map_hot) continue;
        if (!L.map_hot_g || !L.down_xh || L.down_xh->ne[2] - 1 < hp_.n_used_at(L.index)) return false;
        any = true;
    }
    return any;
}

bool Model::integrated_gpu() const {
    return dev_ && ggml_backend_dev_type((ggml_backend_dev_t)dev_) == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

void Model::device_memory(size_t& free, size_t& total) const {
    free = total = 0;
    if (dev_) ggml_backend_dev_memory((ggml_backend_dev_t)dev_, &free, &total);
}

// Full attention for one layer: projections, QK-norm, RoPE, writing this batch's keys and values into the layer's
// cache at positions [n_past, n_past + n_tok), then attention over everything cached so far. Returns the output
// projection (to be added to the residual stream). Shared by the model's layers and the MTP draft head.
// Multi-head latent attention (DeepSeek V2/V3, Kimi K2.x): as Hugging Face's DeepseekV3Attention computes it, but on
// the compressed cache. Hugging Face expands every cached token into full per-head keys and values (kv_b); here the
// same products are taken in the compressed space instead: each head's query (its unrotated part) goes through k_b
// into the kv_lora-sized space, attention runs over the cached [compressed | rotated] vectors (one "head" shared by
// all, as in multi-query attention), and each head's result goes through v_b. q.k and the weighted sum of v are the
// same sums in another order, so the result is the same; the cache is kv_lora + n_rot numbers per token per layer.
ggml_tensor* Model::attn_mla(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past) {
    const Hparams& hp = hp_;
    const int H = hp.n_head, R = hp.kv_lora, P = hp.n_rot, N = hp.nope, Vd = hp.v_dim, n_kv = kv_span(n_past + n_tok);
    // queries: [N + P, H, n_tok]
    ggml_tensor* q = L.wq ? ggml_mul_mat(c, L.wq, h)
                          : ggml_mul_mat(c, L.wq_b, ggml_mul(c, ggml_rms_norm(c, ggml_mul_mat(c, L.wq_a, h), hp.rms_eps), L.q_a_norm));
    q = ggml_reshape_3d(c, q, N + P, H, n_tok);
    const size_t es = ggml_element_size(q);
    ggml_tensor* q_nope = ggml_view_3d(c, q, N, H, n_tok, q->nb[1], q->nb[2], 0);
    ggml_tensor* q_pe   = ggml_view_3d(c, q, P, H, n_tok, q->nb[1], q->nb[2], (size_t)N * es);
    // this token's compressed key/value (normalised) and shared rotated key: [R + P, n_tok]
    ggml_tensor* kv = ggml_mul_mat(c, L.wkv_a, h);
    ggml_tensor* ckv = ggml_view_2d(c, kv, R, n_tok, kv->nb[1], 0);
    ckv = ggml_mul(c, ggml_rms_norm(c, ggml_cont(c, ckv), hp.rms_eps), L.kv_a_norm);
    ggml_tensor* k_pe = ggml_view_3d(c, kv, P, 1, n_tok, kv->nb[1], kv->nb[1], (size_t)R * ggml_element_size(kv));
    ggml_tensor* ff = g.rope_ff ? g.rope_ff : rope_freqs_;
    q_pe = ggml_rope_ext(c, ggml_cont(c, q_pe), g.pos, ff, P, 0, hp.n_ctx, hp.rope_base, hp.rope_scale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
    k_pe = ggml_rope_ext(c, ggml_cont(c, k_pe), g.pos, ff, P, 0, hp.n_ctx, hp.rope_base, hp.rope_scale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
    // into the cache: [R + P] per token
    ggml_tensor* krow = ggml_concat(c, ckv, ggml_reshape_2d(c, k_pe, P, n_tok), 0);
    ggml_tensor* krows = ggml_reshape_2d(c, L.k_cache, R + P, L.k_cache->ne[2]);
    ggml_tensor* where = g.cells ? g.cells : g.pos;
    ggml_build_forward_expand(g.gf, ggml_set_rows(c, krows, krow, where));
    // each head's query in the compressed space: k_b[h] (N x R) applied to its unrotated part -> [R, n_tok, H]
    ggml_tensor* qn = ggml_permute(c, q_nope, 0, 2, 1, 3);                // [N, n_tok, H]
    ggml_tensor* kb = L.wk_b->ne[2] == H ? L.wk_b : ggml_reshape_3d(c, L.wk_b, N, R, H);
    ggml_tensor* q_lat = ggml_mul_mat(c, kb, qn);                         // [R, n_tok, H]
    ggml_tensor* Q = ggml_concat(c, q_lat, ggml_permute(c, q_pe, 0, 2, 1, 3), 0);   // [R + P, n_tok, H]
    ggml_tensor* kall = ggml_view_3d(c, L.k_cache, R + P, 1, n_kv, L.k_cache->nb[1], L.k_cache->nb[2], 0);
    ggml_tensor* K = ggml_permute(c, kall, 0, 2, 1, 3);                   // [R + P, n_kv, 1]
    ggml_tensor* vall = ggml_view_3d(c, L.k_cache, R, 1, n_kv, L.k_cache->nb[1], L.k_cache->nb[2], 0);   // the compressed part
    const float scale = hp.kq_scale;
    ggml_tensor* o;                                                       // [R, n_tok, H]
    if (flash_attn_) {
        o = ggml_flash_attn_ext(c, Q, K, ggml_permute(c, vall, 0, 2, 1, 3), g.mask, scale, 0.0f, 0.0f);   // [R, H, n_tok]
        o = ggml_permute(c, o, 0, 2, 1, 3);
    } else {
        ggml_tensor* kq = ggml_mul_mat(c, K, Q);                          // [n_kv, n_tok, H]
        kq = ggml_soft_max_ext(c, kq, g.mask, scale, 0.0f);
        ggml_tensor* Vt = ggml_cont(c, ggml_permute(c, vall, 1, 2, 0, 3)); // [n_kv, R, 1]
        o = ggml_mul_mat(c, Vt, kq);                                      // [R, n_tok, H]
    }
    // each head's result out of the compressed space: v_b[h] (R -> Vd), then all heads through the output projection
    ggml_tensor* vb = L.wv_b->ne[2] == H ? L.wv_b : ggml_reshape_3d(c, L.wv_b, R, Vd, H);
    ggml_tensor* ov = ggml_mul_mat(c, vb, ggml_cont(c, o));              // [Vd, n_tok, H]
    ov = ggml_cont(c, ggml_permute(c, ov, 0, 2, 1, 3));                   // [Vd, H, n_tok]
    return ggml_mul_mat(c, L.wo, ggml_reshape_2d(c, ov, (int64_t)Vd * H, n_tok));
}

// ---- QSA: Flash-Next's sparse attention (Hugging Face's Qwen4ExpTextQSAIndexer) ----
// For each query: its conversation's visible positions are cut into complete blocks of `ratio` tokens; each block's
// key is the mean of its tokens' indexer keys, normed (k_norm) and rotated to the block's first position. The query's
// indexer heads, normed (q_norm) and rotated, score each block: sum over heads of relu(q . key) / sqrt(dim). The
// budget / ratio best blocks are kept, with the positions after the last complete block; everything else this query
// could see is masked out. With no more complete blocks than that, all are kept: plain attention.
static void qsa_op(ggml_tensor* dst, const ggml_tensor* a, const ggml_tensor* b, const ggml_tensor* c, int ith, int nth, void* ud) {
    const auto* call = (const Model::QsaCall*)ud;
    call->m->qsa_mask(call->m->qsa_layer(call->i), a, b, c, dst, ith, nth);
}

// One block's key: the mean of its tokens' raw indexer keys, normed (k_norm) and rotated to its first position.
static void qsa_rotate(const Hparams& hp, float* v, const std::array<int, 3>& pos) {
    const int P = hp.n_rot, half = P / 2;                    // NeoX halves of the first n_rot numbers, 3-part positions
    for (int i = 0; i < half; ++i) {
        int which = 0;                                       // Hugging Face's recomposition_frequencies (T, then H, W)
        if (hp.mrope) {
            if (i % 3 == 1 && i < 3 * hp.mrope_sections[1]) which = 1;
            else if (i % 3 == 2 && i < 3 * hp.mrope_sections[2]) which = 2;
        }
        const double th = pos[which] * std::pow((double)hp.rope_base, -2.0 * i / P);
        const float cs = (float)std::cos(th), sn = (float)std::sin(th), x0 = v[i], x1 = v[i + half];
        v[i] = x0 * cs - x1 * sn;
        v[i + half] = x1 * cs + x0 * sn;
    }
}
static void qsa_rms(const Hparams& hp, float* v, const std::vector<float>& w) {
    const int D = hp.qsa_dim;
    double ss = 0; for (int i = 0; i < D; ++i) ss += (double)v[i] * v[i];
    const float r = (float)(1.0 / std::sqrt(ss / D + hp.rms_eps));
    for (int i = 0; i < D; ++i) v[i] = v[i] * r * w[i];
}
void Model::qsa_block_key(const QsaLayer& Q, const float* const* raw, const std::array<int, 3>& pos, float* out) const {
    const int D = hp_.qsa_dim;
    for (int i = 0; i < D; ++i) out[i] = 0.0f;
    for (int j = 0; j < Q.ratio; ++j) for (int i = 0; i < D; ++i) out[i] += raw[j][i];
    for (int i = 0; i < D; ++i) out[i] /= Q.ratio;
    qsa_rms(hp_, out, Q.kn);
    qsa_rotate(hp_, out, pos);
}

void Model::qsa_mask(const QsaLayer& Q, const ggml_tensor* mask, const ggml_tensor* qraw, const ggml_tensor* kraw, ggml_tensor* dst,
                     int ith, int nth) const {
    const Hparams& hp = hp_;
    const int n_kv = (int)mask->ne[0], n_tok = (int)mask->ne[1], D = hp.qsa_dim, NH = hp.qsa_heads, R = Q.ratio;
    const int top = hp.qsa_budget / R;
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    const QsaBatch& B = qsa_batch_;
    std::vector<float> key(D), qh((size_t)NH * D), score;
    std::vector<int> order;
    for (int t = 0; t < n_tok; ++t) {
        // rows split between threads; each copies its rows of the mask first
        if (t % nth != ith) continue;
        std::memcpy((char*)dst->data + (size_t)t * dst->nb[1], (const char*)mask->data + (size_t)t * mask->nb[1], (size_t)n_kv * sizeof(ggml_fp16_t));
        const int s = B.seq[t], p = B.pos[t], vis = p + 1, nb = vis / R;
        if (nb <= top) continue;                             // within the budget: plain attention
        const auto& stored = Q.keys[s];
        auto raw = [&](int q) -> const float* {              // a position's raw indexer key: stored, or from this batch
            if ((size_t)(q + 1) * D <= stored.size() && !B.at.count({s, q})) return stored.data() + (size_t)q * D;
            const int bt = B.at.at({s, q});
            return (const float*)((const char*)kraw->data + (size_t)bt * kraw->nb[1]);
        };
        auto rope_of = [&](int q) -> std::array<int, 3> {
            auto it = B.at.find({s, q});
            if (it != B.at.end()) return B.rope[it->second];
            return seq_rope_[s][q];
        };
        // the query's heads, normed and rotated
        for (int hh = 0; hh < NH; ++hh) {
            float* v = qh.data() + (size_t)hh * D;
            std::memcpy(v, (const char*)qraw->data + (size_t)t * qraw->nb[1] + (size_t)hh * D * sizeof(float), D * sizeof(float));
            qsa_rms(hp, v, Q.qn);
            qsa_rotate(hp, v, B.rope[t]);
        }
        score.assign(nb, 0.0f);
        const std::vector<float>& cached = Q.blocks[s];         // blocks finished before this step
        std::vector<const float*> parts(R);
        for (int bi = 0; bi < nb; ++bi) {
            const float* bk;
            if ((size_t)(bi + 1) * D <= cached.size()) bk = cached.data() + (size_t)bi * D;
            else {                                               // a block that this step finished: made here
                for (int j = 0; j < R; ++j) parts[j] = raw(bi * R + j);
                qsa_block_key(Q, parts.data(), rope_of(bi * R), key.data());
                bk = key.data();
            }
            float sc = 0;
            for (int hh = 0; hh < NH; ++hh) {
                const float* v = qh.data() + (size_t)hh * D;
                float d = 0; for (int i = 0; i < D; ++i) d += v[i] * bk[i];
                sc += std::max(0.0f, d);
            }
            score[bi] = sc / std::sqrt((float)D);
        }
        order.resize(nb);
        for (int bi = 0; bi < nb; ++bi) order[bi] = bi;
        std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](int x, int y) { return score[x] > score[y]; });
        std::vector<char> keep(nb, 0);
        for (int k = 0; k < top; ++k) keep[order[k]] = 1;
        ggml_fp16_t* row = (ggml_fp16_t*)((char*)dst->data + (size_t)t * dst->nb[1]);
        for (int q = 0; q < nb * R; ++q)
            if (!keep[q / R]) row[seq_cells_[s][q]] = ninf;
    }
}

// QSA's mask made by the graph, on the layer's device: the same choice as qsa_mask (above), for one conversation whose
// cells are its positions. Each complete block's key from the cache of raw keys kc (mean of its R tokens' keys, normed,
// rotated to its first position), every query's score for every block (sum over the indexer's heads of relu(q . key),
// / sqrt(dim)), the budget / R best of the blocks each query can see kept, the rest of them masked out: the causal
// mask, seen as [R, blocks, tokens], gets -inf where a block is left out. Blocks a query can't see yet (or not all of
// them: the last, unfinished one) are left as the causal mask has them. Raw keys are kept as f16 (the CPU keeps f32):
// near-ties can rank differently. Ties (scores of exactly 0, all heads below zero) are broken differently from the
// CPU's sort too; both keep budget / R of them.
ggml_tensor* Model::qsa_mask_gpu(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* kc, ggml_tensor* qr, ggml_tensor* mask, int n_tok) {
    const Hparams& hp = hp_;
    const int D = hp.qsa_dim, NH = hp.qsa_heads, R = qsa_[L.qsa].ratio, top = hp.qsa_budget / R;
    const int64_t nbt = g.qsa_nbt;                                        // blocks the mask covers: n_kv / R
    // No more blocks than the budget keeps: every one is kept, so the causal mask is the answer (a graph measured
    // for a short span, as after remake_kv, would otherwise ask top_k for more blocks than there are)
    if (nbt <= top) return mask;
    // The blocks' keys [D, nbt]. A block's key is final once its last token is in, so a step makes only the keys of
    // the few blocks it touches (g.qsa_crow: their tokens' raw keys in kc, this step's included); making every
    // block's key at each step was most of what a check far into a long context cost over a short one (72K tokens:
    // 18K blocks a layer, 12 layers). A finished block's key is kept where its last token's raw key was (g.qsa_clast):
    // nothing reads that raw key again unless the conversation is cut back into the block, and then the token is read
    // again and writes it anew before the block's key is made again. A block not yet whole gets a key from what's
    // there, in a row its last token will write over: it can't be seen (g.qsa_nb). So every R-th row of kc, from row
    // R - 1, is the blocks' keys (as f16, like the raw keys).
    const int64_t nc = g.qsa_clast->ne[0];
    ggml_tensor* raw = ggml_get_rows(c, kc, g.qsa_crow);                                  // [D, nc * R], f32
    raw = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, raw, D, R, nc), 1, 0, 2, 3));   // [R, D, nc]
    ggml_tensor* ck = ggml_reshape_2d(c, ggml_mean(c, raw), D, nc);
    ck = ggml_mul(c, ggml_rms_norm(c, ck, hp.rms_eps), L.idx_k_norm);
    ck = ggml_rope_ext(c, ggml_reshape_3d(c, ck, D, 1, nc), g.qsa_cpos, nullptr, hp.n_rot, GGML_ROPE_TYPE_NEOX, hp.n_ctx,
                       hp.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor* kc2 = ggml_set_rows(c, kc, ggml_reshape_2d(c, ck, D, nc), g.qsa_clast);
    ggml_tensor* bk = ggml_cast(c, ggml_view_2d(c, kc2, D, nbt, kc2->nb[1] * R, (size_t)(R - 1) * kc2->nb[1]), GGML_TYPE_F32);
    // the queries' heads [D, NH, n_tok], normed and rotated
    ggml_tensor* q = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, qr, D, NH, n_tok), hp.rms_eps), L.idx_q_norm);
    q = ggml_rope_ext(c, q, g.pos, nullptr, hp.n_rot, GGML_ROPE_TYPE_NEOX, hp.n_ctx, hp.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    // scores [nbt, n_tok], head by head (all heads at once would hold nbt x NH x n_tok numbers)
    ggml_tensor* sc = nullptr;
    for (int hh = 0; hh < NH; ++hh) {
        ggml_tensor* qh = ggml_cont(c, ggml_view_2d(c, q, D, n_tok, q->nb[2], (size_t)hh * q->nb[1]));
        ggml_tensor* s = ggml_relu(c, ggml_mul_mat(c, bk, qh));
        sc = sc ? ggml_add(c, sc, s) : s;
    }
    sc = ggml_scale(c, sc, 1.0f / std::sqrt((float)D));
    // which blocks each query can see whole: block b < (pos + 1) / R
    ggml_tensor* bi  = ggml_reshape_2d(c, ggml_arange(c, 0.0f, (float)nbt, 1.0f), nbt, 1);
    ggml_tensor* vis = ggml_step(c, ggml_scale_bias(c, ggml_sub(c, ggml_add(c, ggml_scale(c, sc, 0.0f), g.qsa_nb), bi), 1.0f, -0.5f));
    // the best `top` of those (blocks it can't see score -1e30: never picked while any it can see is left)
    ggml_tensor* idx = ggml_top_k(c, ggml_add(c, sc, ggml_scale_bias(c, vis, 1e30f, -1e30f)), top);   // [top, n_tok]
    ggml_tensor* zero = ggml_reshape_3d(c, ggml_scale(c, ggml_cont(c, ggml_view_2d(c, sc, top, n_tok, sc->nb[1], 0)), 0.0f), 1, top, n_tok);
    ggml_tensor* sel = ggml_reshape_3d(c, ggml_scale_bias(c, sc, 0.0f, -1e9f), 1, nbt, n_tok);
    sel = ggml_reshape_2d(c, ggml_set_rows(c, sel, zero, idx), nbt, n_tok);   // 0: picked, -1e9: not
    // -1e9 only where a block it can see whole wasn't picked: min(0, sel + (1 - vis) * 2e9)
    ggml_tensor* bm = ggml_neg(c, ggml_relu(c, ggml_neg(c, ggml_add(c, sel, ggml_scale_bias(c, vis, -2e9f, 2e9f)))));
    bm = ggml_cast(c, ggml_reshape_3d(c, bm, 1, nbt, n_tok), GGML_TYPE_F16);   // (-1e9 becomes -inf)
    ggml_tensor* m3 = ggml_add(c, ggml_reshape_3d(c, mask, R, nbt, n_tok), bm);   // each block's R positions
    return ggml_reshape_2d(c, m3, mask->ne[0], mask->ne[1]);
}

// Gemma 4's attention (see Hparams::gemma4): the layer's own head size and key/value heads; q and k normed per head
// (weights), v normed without one; a full layer without a value projection uses its key's projection (before the
// norm); sliding layers rotate with rope_base_swa, full ones with rope_base and the file's frequency factors
// (rope_freqs: proportional RoPE, rotating only the first part of each head); attention scale 1. A layer past
// kv_from reads the cache of the last earlier layer of its kind and writes none.
ggml_tensor* Model::attn_gemma4(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past) {
    const Hparams& hp = hp_;
    const int il = L.index, hd = hp.hd_at(il), kvh = hp.kvh_at(il), nrot = hp.rot_at(il), n_kv = kv_span(n_past + n_tok);
    const bool swa = L.swa;
    const float base = swa ? hp.rope_base_swa : hp.rope_base, rscale = swa ? 1.0f : hp.rope_scale;
    ggml_tensor* ff = swa ? nullptr : rope_freqs_;
    auto rope = [&](ggml_tensor* t) {
        return ggml_rope_ext(c, t, g.pos, ff, nrot, GGML_ROPE_TYPE_NEOX, hp.n_ctx, base, rscale, 0.0f, 1.0f, 32.0f, 1.0f);
    };
    ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, L.wq, h), hd, hp.n_head, n_tok);
    q = rope(ggml_mul(c, ggml_rms_norm(c, q, hp.rms_eps), L.q_norm));
    if (hp.kv_src(il) < 0) {                                              // this layer's keys and values, into its cache
        ggml_tensor* kr = ggml_reshape_3d(c, ggml_mul_mat(c, L.wk, h), hd, kvh, n_tok);
        ggml_tensor* v = L.wv ? ggml_reshape_3d(c, ggml_mul_mat(c, L.wv, h), hd, kvh, n_tok) : kr;
        ggml_tensor* k = rope(ggml_mul(c, ggml_rms_norm(c, kr, hp.rms_eps), L.k_norm));
        v = ggml_rms_norm(c, v, hp.rms_eps);
        ggml_tensor* where = ringed(L) ? g.cells_swa : g.cells ? g.cells : g.pos;
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, ggml_reshape_2d(c, L.k_cache, (int64_t)hd * kvh, L.k_cache->ne[2]),
                                                      ggml_reshape_2d(c, k, (int64_t)hd * kvh, n_tok), where));
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, ggml_reshape_2d(c, L.v_cache, (int64_t)hd * kvh, L.v_cache->ne[2]),
                                                      ggml_reshape_2d(c, v, (int64_t)hd * kvh, n_tok), where));
    }
    const int n_at = ringed(L) ? (int)g.mask_swa->ne[0] : n_kv;           // (rings: the slots in use)
    ggml_tensor* kall = ggml_view_3d(c, L.k_cache, hd, kvh, n_at, L.k_cache->nb[1], L.k_cache->nb[2], 0);
    ggml_tensor* vall = ggml_view_3d(c, L.v_cache, hd, kvh, n_at, L.v_cache->nb[1], L.v_cache->nb[2], 0);
    ggml_tensor* Q = ggml_permute(c, q, 0, 2, 1, 3);                     // [hd, n_tok, n_head]
    ggml_tensor* K = ggml_permute(c, kall, 0, 2, 1, 3);                  // [hd, n_kv, kvh]
    ggml_tensor* mask = swa ? g.mask_swa : g.mask;
    ggml_tensor* o;
    if (flash_attn_) {
        o = ggml_flash_attn_ext(c, Q, K, ggml_permute(c, vall, 0, 2, 1, 3), mask, 1.0f, 0.0f, 0.0f);   // [hd, n_head, n_tok]
    } else {
        ggml_tensor* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, K, Q), mask, 1.0f, 0.0f);   // [n_kv, n_tok, n_head]
        o = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, vall, 1, 2, 0, 3)), kq);           // [hd, n_tok, n_head]
        o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));
    }
    return ggml_mul_mat(c, L.wo, ggml_reshape_2d(c, o, (int64_t)hd * hp.n_head, n_tok));
}

// NemoChonk's sparse MQA (see Hparams::nemochonk): one key/value head of head_dim, no positions; a token attends to
// at most nc_topk earlier ones (itself included), the ones its indexer scores highest: per indexer head a query (from
// the input LayerNormed), one key per position (LayerNormed), score = sum over heads of w[h] relu(q[h] . key) with
// w the head weights x 1 / sqrt(nc_id nc_ih). A cache row is the key then the indexer's key (head_dim + nc_id), so
// the indexer's keys go wherever the cache does; the value rows are as wide, the rest unused.
ggml_tensor* Model::attn_nc(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past) {
    const Hparams& hp = hp_;
    const int hd = hp.head_dim, ID = hp.nc_id, IH = hp.nc_ih, H = hp.n_head, row = hd + ID, n_kv = kv_span(n_past + n_tok);
    auto layer_norm = [&](ggml_tensor* t, ggml_tensor* w, ggml_tensor* b) { return ggml_add(c, ggml_mul(c, ggml_norm(c, t, hp.ln_eps), w), b); };
    ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, L.wq, h), hd, H, n_tok);
    ggml_tensor* k = ggml_mul_mat(c, L.wk, h);                                   // [hd, n]
    ggml_tensor* v = ggml_mul_mat(c, L.wv, h);
    ggml_tensor* ik = layer_norm(ggml_mul_mat(c, L.nc_ik, h), L.nc_ikn, L.nc_ikn_b);   // [ID, n]
    ggml_tensor* where = g.cells ? g.cells : g.pos;
    ggml_tensor* kset = ggml_set_rows(c, ggml_reshape_2d(c, L.k_cache, row, L.k_cache->ne[2]), ggml_concat(c, k, ik, 0), where);
    ggml_tensor* vset = ggml_set_rows(c, ggml_reshape_2d(c, L.v_cache, row, L.v_cache->ne[2]), ggml_pad(c, v, ID, 0, 0, 0), where);
    ggml_build_forward_expand(g.gf, kset);
    ggml_build_forward_expand(g.gf, vset);
    const size_t knb = L.k_cache->nb[2], vnb = L.v_cache->nb[2];
    ggml_tensor* kall = ggml_view_3d(c, L.k_cache, hd, 1, n_kv, knb, knb, 0);
    ggml_tensor* vall = ggml_view_3d(c, L.v_cache, hd, 1, n_kv, vnb, vnb, 0);
    ggml_tensor* mask = g.mask;                                                  // [n_kv, n_tok]
    static const bool trace = std::getenv("TIERLM_TRACE") != nullptr;
    auto tr = [&](ggml_tensor* t, const char* what) { if (trace && t) ggml_format_name(t, "tr:%s-%d", what, L.index); return t; };
    tr(q, "nc_q"); tr(k, "nc_k"); tr(v, "nc_v"); tr(ik, "nc_ik");
    if (n_kv > hp.nc_topk) {
        // the scores [n_kv, n_tok], the causal mask added (a position it can't see is never picked while one it can
        // see is left), the best nc_topk kept: 0 in the mask, the rest of what it could see -inf
        ggml_tensor* ikall = ggml_view_2d(c, L.k_cache, ID, n_kv, knb, ggml_row_size(L.k_cache->type, hd));
        ggml_tensor* iq = ggml_mul_mat(c, L.nc_iq, layer_norm(h, L.nc_iqn, L.nc_iqn_b));              // [ID IH, n]
        ggml_tensor* sc = ggml_relu(c, ggml_mul_mat(c, ikall, ggml_reshape_2d(c, iq, ID, (int64_t)IH * n_tok)));   // [n_kv, IH n]
        ggml_tensor* sp = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, sc, n_kv, IH, n_tok), 1, 0, 2, 3)); // [IH, n_kv, n]
        ggml_tensor* w  = ggml_scale(c, ggml_mul_mat(c, L.nc_iw, h), 1.0f / std::sqrt((float)ID * IH));     // [IH, n]
        ggml_tensor* score = ggml_reshape_2d(c, ggml_mul_mat(c, sp, ggml_reshape_3d(c, w, IH, 1, n_tok)), n_kv, n_tok);
        ggml_tensor* idx = ggml_top_k(c, ggml_add(c, score, ggml_cast(c, mask, GGML_TYPE_F32)), hp.nc_topk);   // [topk, n]
        // (made from the scores before the mask: 0 x -inf would be NaN)
        ggml_tensor* zero = ggml_reshape_3d(c, ggml_scale(c, ggml_cont(c, ggml_view_2d(c, score, hp.nc_topk, n_tok, score->nb[1], 0)), 0.0f), 1, hp.nc_topk, n_tok);
        ggml_tensor* sel = ggml_reshape_3d(c, ggml_scale_bias(c, score, 0.0f, -1e30f), 1, n_kv, n_tok);
        sel = ggml_reshape_2d(c, ggml_set_rows(c, sel, zero, idx), n_kv, n_tok);                       // 0: picked
        mask = ggml_cast(c, ggml_add(c, sel, ggml_cast(c, mask, GGML_TYPE_F32)), GGML_TYPE_F16);
    }
    const float scale = 1.0f / std::sqrt((float)hd);
    ggml_tensor* Q = ggml_permute(c, q, 0, 2, 1, 3);                             // [hd, n, H]
    ggml_tensor* K = ggml_permute(c, kall, 0, 2, 1, 3);                          // [hd, n_kv, 1]
    ggml_tensor* o;
    if (flash_attn_) {
        o = ggml_flash_attn_ext(c, Q, K, ggml_permute(c, vall, 0, 2, 1, 3), mask, scale, 0.0f, 0.0f);   // [hd, H, n]
    } else {
        ggml_tensor* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, K, Q), mask, scale, 0.0f);         // [n_kv, n, H]
        o = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, vall, 1, 2, 0, 3)), kq);                // [hd, n, H]
        o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));
    }
    return ggml_mul_mat(c, L.wo, ggml_reshape_2d(c, o, (int64_t)hd * H, n_tok));
}

ggml_tensor* Model::attn_block(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past) {
    if (hp_.mla) return attn_mla(c, g, L, h, n_tok, n_past);
    if (hp_.gemma4) return attn_gemma4(c, g, L, h, n_tok, n_past);
    const Hparams& hp = hp_;
    const int hd = hp.head_dim, n_kv = kv_span(n_past + n_tok);     // padded: see kv_span
    const float scale = hp.kq_scale > 0 ? hp.kq_scale : 1.0f / std::sqrt((float)hd);
    // (Gemma: the sliding-window layers rotate positions with their own base, unscaled)
    const bool own_base = hp.rope_base_swa > 0 && L.swa;
    const float rbase = own_base ? hp.rope_base_swa : hp.rope_base, rscale = own_base ? 1.0f : hp.rope_scale;
        // Qwen3.5's attention layers project each head's query together with an output gate: [q | gate]
        ggml_tensor* qg = hp.gated_attn ? ggml_mul_mat(c, L.wq, h) : nullptr;    // [2*hd*n_head, n_tok]
        ggml_tensor* q = qg ? ggml_view_3d(c, qg, hd, hp.n_head, n_tok, 2 * hd * ggml_element_size(qg),
                                           2 * hd * hp.n_head * ggml_element_size(qg), 0)
                            : ggml_mul_mat(c, L.wq, h);                       // [n_head*hd, n_tok]
        ggml_tensor* k = ggml_mul_mat(c, L.wk, h);
        ggml_tensor* v = ggml_mul_mat(c, L.wv, h);
        if (L.bq) { q = ggml_add(c, q, L.bq); k = ggml_add(c, k, L.bk); v = ggml_add(c, v, L.bv); }
        if (hp.qk_norm == Hparams::kFull) {                                  // OLMoE: over the full width
            q = ggml_mul(c, ggml_rms_norm(c, q, hp.rms_eps), L.q_norm);
            k = ggml_mul(c, ggml_rms_norm(c, k, hp.rms_eps), L.k_norm);
        }
        if (!qg) q = ggml_reshape_3d(c, q, hd, hp.n_head, n_tok);
        k = ggml_reshape_3d(c, k, hd, hp.n_head_kv, n_tok);
        v = ggml_reshape_3d(c, v, hd, hp.n_head_kv, n_tok);
        if (hp.qk_norm == Hparams::kPerHead) {                               // Qwen3: per head
            q = ggml_mul(c, ggml_rms_norm(c, q, hp.rms_eps), L.q_norm);
            k = ggml_mul(c, ggml_rms_norm(c, k, hp.rms_eps), L.k_norm);
        }
        static const bool atrace = std::getenv("TIERLM_TRACE") != nullptr;   // (TIERLM_TRACE: the attention's own steps too)
        auto atr = [&](ggml_tensor* t, const char* what) { if (atrace && t) ggml_format_name(t, "tr:%s-%d", what, L.index); return t; };
        atr(v, "attn_v"); atr(q, "attn_qn");
        const int mode = hp.rope_neox ? GGML_ROPE_TYPE_NEOX : 0;
        ggml_tensor* ff = g.rope_ff ? g.rope_ff : rope_freqs_;           // YaRN (computed) or Llama 3.1 factors (file)
        if (L.rope) {                                                        // (Flint's full-attention layers: no positions)
            if (g.mrope) {                                                   // images: 3-part positions (interleaved)
                int sec[4] = { hp.mrope_sections[0], hp.mrope_sections[1], hp.mrope_sections[2], hp.mrope_sections[3] };
                q = ggml_rope_multi(c, q, g.pos, ff, hp.n_rot, sec, GGML_ROPE_TYPE_IMROPE, hp.n_ctx, hp.rope_base, hp.rope_scale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
                k = ggml_rope_multi(c, k, g.pos, ff, hp.n_rot, sec, GGML_ROPE_TYPE_IMROPE, hp.n_ctx, hp.rope_base, hp.rope_scale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
            } else {
                q = ggml_rope_ext(c, q, g.pos, ff, hp.n_rot, mode, hp.n_ctx, rbase, rscale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
                k = ggml_rope_ext(c, k, g.pos, ff, hp.n_rot, mode, hp.n_ctx, rbase, rscale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
            }
            atr(q, g.mrope ? "attn_qr_m" : "attn_qr");
        }

        // Write this batch's keys/values into the cache at their cells (g.cells; for one conversation alone, its
        // positions n_past, n_past + 1, ...).
        // Written by index rather than into a view at n_past, so the graph is the same from one token to the
        // next (CUDA graphs can replay it). Added to the graph first, so they run before the attention below.
        const size_t knb1 = L.k_cache->nb[1], knb2 = L.k_cache->nb[2];
        const size_t vnb1 = L.v_cache->nb[1], vnb2 = L.v_cache->nb[2];
        ggml_tensor* krows = ggml_reshape_2d(c, L.k_cache, hd * hp.n_head_kv, L.k_cache->ne[2]);
        ggml_tensor* vrows = ggml_reshape_2d(c, L.v_cache, hd * hp.n_head_kv, L.v_cache->ne[2]);
        ggml_tensor* where = ringed(L) ? g.cells_swa                        // (sliding-window layers with rings: their slots)
                           : g.cells ? g.cells : g.pos;                      // (the MTP block's cache: by position)
        // (TIERLM_KV_RAM: the cache is in RAM, so the writes into it and the attention over it run on the CPU; the
        // scheduler copies this batch's keys, values and queries over and the attention's result back)
        // A big prompt batch instead leaves them to the scheduler, which runs the attention on the card and copies the
        // cache over and the new rows back, as for a RAM layer's lent work: attention over a long prompt is the CPU's
        // slowest step.
        static const int kv_lend_min = [] { const char* e = getenv("GGML_OP_OFFLOAD_MIN_BATCH"); return std::max(32, e ? atoi(e) : 32); }();
        const bool kv_cpu = !kv_stream_ && L.index < (int)kv_ram_.size() && kv_ram_[L.index] && main_ != cpu_ &&
                            n_tok < std::max(kv_lend_min, cold_offload_min_);
        ggml_tensor* kset = ggml_set_rows(c, krows, ggml_reshape_2d(c, k, hd * hp.n_head_kv, n_tok), where);
        ggml_tensor* vset = ggml_set_rows(c, vrows, ggml_reshape_2d(c, v, hd * hp.n_head_kv, n_tok), where);
        if (kv_cpu) { g.cpu_ops.push_back(kset); g.cpu_ops.push_back(vset); }
        ggml_build_forward_expand(g.gf, kset);
        ggml_build_forward_expand(g.gf, vset);
        const int n_at = ringed(L) ? (int)g.mask_swa->ne[0] : n_kv;
        ggml_tensor* kall = ggml_view_3d(c, L.k_cache, hd, hp.n_head_kv, n_at, knb1, knb2, 0);   // all tokens so far, padded
        ggml_tensor* vall = ggml_view_3d(c, L.v_cache, hd, hp.n_head_kv, n_at, vnb1, vnb2, 0);

        ggml_tensor* Q = ggml_permute(c, q, 0, 2, 1, 3);                     // [hd, n_tok, n_head]
        ggml_tensor* K = ggml_permute(c, kall, 0, 2, 1, 3);                  // [hd, n_kv, n_head_kv]
        ggml_tensor* o;
        ggml_tensor* mask = L.swa ? g.mask_swa : g.mask;                     // sliding-window layers see the last n_swa tokens
        if (L.idx_k) {
            // QSA (Flash-Next): the indexer's keys for this batch are kept (read after the step); a query further than
            // the budget from its conversation's start attends only to the blocks the indexer ranks highest (the
            // mask is made on the CPU, see Model::qsa_mask). Within the budget it is plain attention.
            ggml_tensor* kr = ggml_mul_mat(c, L.idx_k, h);                   // [qsa_dim, n_tok]
            ggml_set_output(kr);
            ggml_build_forward_expand(g.gf, kr);
            g.qsa_k.push_back({L.qsa, kr});
            // ... and in the layer's own cache of them, by cell (where the GPU makes the masks from)
            ggml_tensor* kc = L.qsa_kc ? ggml_set_rows(c, L.qsa_kc, kr, where) : nullptr;
            if (kc) ggml_build_forward_expand(g.gf, kc);
            if (qsa_long_) {
                ggml_tensor* qr = ggml_mul_mat(c, L.idx_q, h);               // [qsa_heads * qsa_dim, n_tok]
                if (g.qsa_clast && kc) mask = qsa_mask_gpu(c, g, L, kc, qr, mask, n_tok);
                else {
                    mask = ggml_map_custom3(c, mask, qr, kr, qsa_op, GGML_N_TASKS_MAX, (void*)&qsa_calls_[L.qsa]);
                    g.cpu_ops.push_back(mask);
                }
            }
        }
        const bool streamed = kv_stream_ && L.index < (int)kv_ram_.size() && kv_ram_[L.index];
        const int piece = kv_chunk_rows(n_tok, n_at);
        if (flash_attn_ && !g.mask_pieces.empty() && piece == g.mask_piece_rows && mask == g.mask && piece > 0 && n_at > piece && !L.idx_k && !L.sinks &&
            hp.attn_softcap == 0 && !ringed(L) && (kv_stream_ || std::getenv("TIERLM_KV_CHUNK"))) {
            // (with split context memory, the layers whose keys and values stay on the card go in pieces too from 128K
            // rows: ggml's attention turns an 8-bit cache into 16-bit copies of all of it for a check of 3 or more
            // tokens, 2.1 GB a layer at 4 x 128K, which kept 4 x 256K off the card on an RTX 5090. Their pieces combine
            // on the card: nothing to copy, so no reason to split the graph.)
            // Attention in pieces of the cache. Each piece: flash attention over its rows, and the log of its scores'
            // softmax sum (log-sum-exp), from the scores and their softmax p as sum(p * s) - sum(p * log p). Two
            // results combine exactly: o = w o1 + (1 - w) o2 with w = sigmoid(l1 - l2), l = max + log(1 + e^-|l1 - l2|).
            // For a layer streamed from RAM whose context is too much to have on the card at once (kKvStageWhole: 4
            // connections x 256K, 2.28 GB a layer, times about 3 with the 16-bit copies of a prompt step) the combining
            // runs on the CPU: that splits the graph between pieces, so the card copies one piece at a time into the
            // same space.
            ggml_tensor *acc = nullptr, *lse = nullptr;
            const bool cut = streamed && (uint64_t)n_at * (knb2 + vnb2) > kKvStageWhole;   // (see kKvStageWhole)
            for (int r0 = 0, pk = 0; r0 < n_at; r0 += piece, ++pk) {
                const int rows = std::min(piece, n_at - r0);
                ggml_tensor* mc = g.mask_pieces[(size_t)pk];                                          // [rows, n_tok]
                ggml_tensor* Kc = ggml_permute(c, ggml_view_3d(c, L.k_cache, hd, hp.n_head_kv, rows, knb1, knb2, (size_t)r0 * knb2), 0, 2, 1, 3);
                ggml_tensor* Vc = ggml_permute(c, ggml_view_3d(c, L.v_cache, hd, hp.n_head_kv, rows, vnb1, vnb2, (size_t)r0 * vnb2), 0, 2, 1, 3);
                ggml_tensor* oc = ggml_flash_attn_ext(c, Q, Kc, Vc, mc, scale, 0.0f, 0.0f);          // [hd, n_head, n_tok]
                // the piece's log-sum-exp, [1, n_head, n_tok]
                ggml_tensor* kq = ggml_mul_mat(c, Kc, Q);                                            // [rows, n_tok, n_head]
                ggml_tensor* kqs = ggml_scale(c, kq, scale);
                ggml_tensor* mf = ggml_cast(c, mc, GGML_TYPE_F32);
                ggml_tensor* s = ggml_add(c, kqs, mf);
                ggml_tensor* p = ggml_soft_max(c, s);
                ggml_tensor* ps = ggml_mul(c, p, s);
                ggml_tensor* pe = ggml_scale_bias(c, p, 1.0f, 1e-30f);
                ggml_tensor* lp = ggml_log(c, pe);
                ggml_tensor* plp = ggml_mul(c, p, lp);
                ggml_tensor* s1 = ggml_sum_rows(c, ps);
                ggml_tensor* s2 = ggml_sum_rows(c, plp);
                ggml_tensor* ld = ggml_sub(c, s1, s2);
                ggml_tensor* lc = ggml_cont(c, ggml_permute(c, ld, 0, 2, 1, 3));                      // [1, n_head, n_tok]
                // A streamed layer's pieces are worked out on the card, said outright: their keys and values are
                // views of RAM, and between two combining steps pinned to the CPU nothing else tells the scheduler
                // so. Left to it, the scores of every piece went to the CPU (a 672-token step at 131,072 rows on an
                // RTX 5090: minutes, where the card takes a moment).
                if (streamed)
                    for (ggml_tensor* t : {oc, kq, kqs, mf, s, p, ps, pe, lp, plp, s1, s2, ld, lc}) g.gpu_ops.push_back(t);
                if (!acc) { acc = oc; lse = lc; continue; }
                ggml_tensor* d = ggml_sub(c, lc, lse);
                ggml_tensor* w = ggml_sigmoid(c, d);
                ggml_tensor* ad = ggml_abs(c, d);
                ggml_tensor* o2 = ggml_add(c, acc, ggml_mul(c, ggml_sub(c, oc, acc), w));
                ggml_tensor* l2 = ggml_add(c, ggml_scale(c, ggml_add(c, ggml_add(c, lse, lc), ad), 0.5f),
                                           ggml_log(c, ggml_scale_bias(c, ggml_exp(c, ggml_scale(c, ad, -1.0f)), 1.0f, 1.0f)));
                if (cut)
                    for (ggml_tensor* t : {d, w, ad, o2, l2}) g.cpu_ops.push_back(t);
                acc = o2; lse = l2;
            }
            o = acc;
        } else if (flash_attn_) {
            ggml_tensor* V = ggml_permute(c, vall, 0, 2, 1, 3);              // [hd, n_kv, n_head_kv], no copy
            o = ggml_flash_attn_ext(c, Q, K, V, mask, scale, 0.0f, hp.attn_softcap);   // [hd, n_head, n_tok]
            if (L.sinks) ggml_flash_attn_ext_add_sinks(o, L.sinks);          // gpt-oss: one more score per head, never attended to
            if (kv_cpu) g.cpu_ops.push_back(o);
            // QSA: past the budget a query sees the budget's worth of whole blocks and its own unfinished block, nothing
            // else. Told so, the GPU's attention gathers just those keys and values instead of going through the whole
            // cache behind the mask (ggml's sparse attention; it decides by sizes whether that pays: from about 16K
            // tokens of context for a check of 4). The sum is the same. Not for steps of 5 to 23 tokens: up to 4
            // queries each gather their own, more share one gather a tile of 8, and that loses to the mask until there
            // are several tiles (tierlm-attn-check on an RTX 5090, a q8_0 cache of 72K positions, per layer: 4 tokens
            // 0.28 ms told / 0.30 behind the mask, 7 tokens 0.52 / 0.34, 9 tokens 0.55 / 0.41, 24 tokens 0.55 / 0.58,
            // 256 tokens 2.2 / 4.5; at 256K positions 7 tokens 1.60 / 1.09). TIERLM_QSA_SPARSE=0: never told (as
            // before 0.9.4), 1: always.
            static const int qsa_sparse = std::getenv("TIERLM_QSA_SPARSE") ? std::atoi(std::getenv("TIERLM_QSA_SPARSE")) : -1;
            const int64_t nq = Q->ne[1];
            if (L.idx_k && qsa_long_ && L.qsa >= 0 && (qsa_sparse > 0 || (qsa_sparse < 0 && (nq <= 4 || nq >= 24))))
                ggml_flash_attn_ext_set_n_kv_max(o, hp.qsa_budget + qsa_[L.qsa].ratio);
        } else {
            ggml_tensor* kq = ggml_mul_mat(c, K, Q);                         // [n_kv, n_tok, n_head]
            float sm_scale = scale;
            if (hp.attn_softcap > 0) {                                       // cap tanh(scale qk / cap), then softmax
                kq = ggml_scale(c, ggml_tanh(c, ggml_scale(c, kq, scale / hp.attn_softcap)), hp.attn_softcap);
                sm_scale = 1.0f;
            }
            if (mask) {
                kq = ggml_soft_max_ext(c, kq, mask, sm_scale, 0.0f);         // mask: causal (and window)
                if (L.sinks) ggml_soft_max_add_sinks(kq, L.sinks);
            } else {
                kq = ggml_scale(c, kq, sm_scale);
                kq = ggml_diag_mask_inf(c, kq, n_past);                      // causal: no peeking ahead
                kq = ggml_soft_max(c, kq);
            }
            ggml_tensor* V = ggml_cont(c, ggml_permute(c, vall, 1, 2, 0, 3));   // [n_kv, hd, n_head_kv]
            o = ggml_mul_mat(c, V, kq);                                      // [hd, n_tok, n_head]
            if (kv_cpu) for (ggml_tensor* t : {kq, V, o}) g.cpu_ops.push_back(t);   // (the scores' steps follow kq)
            o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));                // [hd, n_head, n_tok]
        }
        o = ggml_reshape_2d(c, o, hd * hp.n_head, n_tok);
        if (qg) {                                                            // output gate (Qwen3.5)
            ggml_tensor* gate = ggml_cont_2d(c, ggml_view_3d(c, qg, hd, hp.n_head, n_tok, 2 * hd * ggml_element_size(qg),
                                                             2 * hd * hp.n_head * ggml_element_size(qg), hd * ggml_element_size(qg)),
                                             hd * hp.n_head, n_tok);
            o = ggml_mul(c, o, ggml_sigmoid(c, gate));
        }
        atr(o, "attn_o");
        o = ggml_mul_mat(c, L.wo, o);
        return L.bo ? ggml_add(c, o, L.bo) : o;
}

// Feed-forward for one layer: dense SwiGLU, or mixture of experts (with an optional shared expert).
// Returns the output to be added to the residual stream.
// Makes the expert ids of each token distinct (see the hot-expert split in ffn_block). ids is I32
// [n_used, n_tok]; userdata is the number of experts in the part. A repeated id is replaced by the lowest id
// this token does not use yet (the placement keeps every part at least n_used experts big).
static void distinct_ids(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* userdata) {
    if (ith != 0) return;
    (void)nth;
    const int64_t n_used = a->ne[0], n_tok = a->ne[1];
    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t* in = (const int32_t*)((const char*)a->data + t * a->nb[1]);
        int32_t* out = (int32_t*)((char*)dst->data + t * dst->nb[1]);
        // userdata: the part's size; negative for a RAM part read from the file, whose "no expert here" is the size
        // itself (out of range: it has no zero expert), moved to an unused expert like a repeat (its weight is 0)
        const int32_t n_part = std::abs((int32_t)(intptr_t)userdata);
        for (int64_t k = 0; k < n_used; ++k) out[k] = in[k];
        for (int64_t k = 0; k < n_used; ++k) {
            bool dup = out[k] < 0 || out[k] >= n_part;
            for (int64_t j = 0; j < k; ++j) if (out[j] == out[k]) { dup = true; break; }
            if (!dup) continue;
            for (int32_t cand = 0; cand < n_part; ++cand) {
                bool used = false;
                for (int64_t j = 0; j < n_used; ++j) if (out[j] == cand) { used = true; break; }
                if (!used) { out[k] = cand; break; }
            }
        }
    }
}

// For the RAM part of a split layer when the CPU computes it (a few tokens): picks that point at the zero expert
// (the part's last one; userdata is the part's size) become -1, which the CPU kernel skips, writing zeros. So
// the CPU computes only the experts that live in RAM, instead of multiplying the zero expert out as well.
// A RAM pick left out (TIERLM_COLD_SKIP): its id becomes -1, so the CPU skips it, where its weight b is 0.
static void drop_unweighted_ids(ggml_tensor* dst, const ggml_tensor* a, const ggml_tensor* b, int ith, int nth, void* userdata) {
    (void)nth; (void)userdata;
    if (ith != 0) return;
    for (int64_t t = 0; t < a->ne[1]; ++t) {
        const int32_t* in = (const int32_t*)((const char*)a->data + t * a->nb[1]);
        const float* w = (const float*)((const char*)b->data + t * b->nb[2]);
        int32_t* out = (int32_t*)((char*)dst->data + t * dst->nb[1]);
        for (int64_t k = 0; k < a->ne[0]; ++k) out[k] = w[k * (b->nb[1] / sizeof(float))] == 0.0f ? -1 : in[k];
    }
}

static void skip_zero_ids(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* userdata) {
    if (ith != 0) return;
    (void)nth;
    const int32_t u = (int32_t)(intptr_t)userdata;
    const int32_t zero = u > 0 ? u - 1 : -u;                  // negative: read from the file, no zero expert (see distinct_ids)
    for (int64_t t = 0; t < a->ne[1]; ++t) {
        const int32_t* in = (const int32_t*)((const char*)a->data + t * a->nb[1]);
        int32_t* out = (int32_t*)((char*)dst->data + t * dst->nb[1]);
        for (int64_t k = 0; k < a->ne[0]; ++k) out[k] = in[k] == zero ? -1 : in[k];
    }
}

// The SSD tier: once the router has picked a layer's experts, the operating system is asked to start reading each
// chosen expert's weights from the drive (all of them at once, in large reads), before the CPU gets to them, instead
// of the CPU waiting on one small page read after another. The ids pass through unchanged. userdata: the Layer.
static std::atomic<unsigned long long> g_ssd_ahead{0};   // bytes asked for ahead (TIERLM_SSD_LOG=1 prints them)
static void prefetch_experts(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* userdata) {
    (void)nth;
    if (ith != 0) return;
    std::memcpy(dst->data, a->data, ggml_nbytes(a));
    if (std::getenv("TIERLM_SSD_PREFETCH") && std::string(std::getenv("TIERLM_SSD_PREFETCH")) == "0") return;
    const auto* pf = (const SsdPrefetch*)userdata;
    const int64_t n_expert = pf->n_expert;
    std::vector<char> seen((size_t)n_expert, 0);
    if (pf->keep) {                                              // the keep set counts the picks; the ones it holds need no reading
        std::vector<int32_t> ids;
        ids.reserve((size_t)(a->ne[0] * a->ne[1]));
        for (int64_t t = 0; t < a->ne[1]; ++t) {
            const int32_t* in = (const int32_t*)((const char*)a->data + t * a->nb[1]);
            for (int64_t k = 0; k < a->ne[0]; ++k) ids.push_back(in[k]);
        }
        pf->keep->picked(pf->layer, ids.data(), (int)ids.size(), &seen);   // (kept: marked seen)
    }
    for (int64_t t = 0; t < a->ne[1]; ++t) {
        const int32_t* in = (const int32_t*)((const char*)a->data + t * a->nb[1]);
        for (int64_t k = 0; k < a->ne[0]; ++k) {
            const int32_t e = in[k];
            if (e < 0 || e >= n_expert || seen[e]) continue;
            seen[e] = 1;
            for (const ggml_tensor* x : pf->parts)
                if (x) { MappedFile::prefetch((const char*)x->data + (size_t)e * x->nb[2], x->nb[2]); g_ssd_ahead += x->nb[2]; }
        }
    }
    static const bool log = std::getenv("TIERLM_SSD_LOG") != nullptr;
    static auto last = std::chrono::steady_clock::now();
    if (log && (std::chrono::steady_clock::now() - last > std::chrono::seconds(2) || std::string(std::getenv("TIERLM_SSD_LOG")) == "2")) {
        last = std::chrono::steady_clock::now();
        std::fprintf(stderr, "SSD tier: %.2f GB asked for ahead so far\n", g_ssd_ahead.load() / 1e9);
    }
}

// TIERLM_ROUTING_FUSED=0: the router's steps where they fall and its weights' sum unclamped, as before 0.9.8.3.
static bool routing_fused() {
    static const bool on = !(std::getenv("TIERLM_ROUTING_FUSED") && !std::strcmp(std::getenv("TIERLM_ROUTING_FUSED"), "0"));
    return on;
}
ggml_tensor* Model::ffn_block(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, bool want_routing,
                              ggml_tensor* router_in, ggml_tensor* shared_in) {
    const Hparams& hp = hp_;
    // relu squared (Nemotron); NemoChonk clamps first: relu(c tanh(x / c))^2
    auto relu2 = [&](ggml_tensor* t) {
        if (hp.relu2_clamp > 0) t = ggml_scale(c, ggml_tanh(c, ggml_scale(c, t, 1.0f / hp.relu2_clamp)), hp.relu2_clamp);
        return ggml_sqr(c, ggml_relu(c, t));
    };
    ggml_tensor* const sh_in = shared_in ? shared_in : h;
        if (!L.router && !L.gate && L.up) return ggml_mul_mat(c, L.down, relu2(ggml_mul_mat(c, L.up, h)));   // (NemoChonk: no gate)
        if (!L.router) {
            // ---- dense SwiGLU feed-forward (dense models, and Flint's first layers) ----
            // one SwiGLU step (not silu, then multiply): the GPU then does both multiplies and it in one kernel
            ggml_tensor* act = hp.gelu_ffn ? ggml_geglu_split(c, ggml_mul_mat(c, L.gate, h), ggml_mul_mat(c, L.up, h))   // (Gemma)
                                           : ggml_swiglu_split(c, ggml_mul_mat(c, L.gate, h), ggml_mul_mat(c, L.up, h));
            return ggml_mul_mat(c, L.down, act);
        }
        // ---- mixture of experts ----
        // (Nemotron: each block has its own number of experts and of experts per token)
        const int NE = hp.n_expert_at(L.index), NU = hp.n_used_at(L.index);
        ggml_tensor* scores = ggml_mul_mat(c, L.router, router_in ? router_in : h);   // [n_expert, n_tok]
        if (L.router_b) scores = ggml_add(c, scores, L.router_b);
        // Most families: softmax over all experts, then the top ones' probabilities. gpt-oss: the top scores, then
        // softmax over just those (same top experts either way: softmax keeps the order).
        ggml_tensor* probs = hp.dsv4 ? ggml_sqrt(c, ggml_softplus(c, scores))     // DeepSeek V4: sqrt(softplus)
                           : hp.expert_sigmoid ? ggml_sigmoid(c, scores)          // Flint: each expert's own sigmoid
                           : hp.expert_softmax_first ? ggml_soft_max(c, scores) : scores;
        // Which experts: by probs, or (DeepSeek V3) by probs plus a per-expert bias, and only from the best groups.
        ggml_tensor* choice = L.exp_probs_b ? ggml_add(c, probs, L.exp_probs_b) : probs;
        if (hp.n_group > 1) {
            // each group's score: the sum of its two best (V3) or its best (V2); groups below the topk_group-th best
            // are shut out by a large negative amount
            const int G = hp.n_group, per = NE / G;
            ggml_tensor* c3 = ggml_reshape_3d(c, ggml_cont(c, choice), per, G, n_tok);
            ggml_tensor* srt = ggml_argsort(c, c3, GGML_SORT_ORDER_DESC);  // [per, G, n_tok]
            const int top = hp.group_sum2 ? std::min(2, per) : 1;
            ggml_tensor* best = ggml_get_rows(c, ggml_reshape_4d(c, c3, 1, per, G, n_tok),
                                              ggml_view_3d(c, srt, top, G, n_tok, srt->nb[1], srt->nb[2], 0));   // [1, top, G, n_tok]
            ggml_tensor* gs = ggml_sum_rows(c, ggml_reshape_3d(c, best, top, G, n_tok));                       // [1, G, n_tok]
            gs = ggml_reshape_2d(c, gs, G, n_tok);
            ggml_tensor* gsrt = ggml_argsort(c, gs, GGML_SORT_ORDER_DESC); // [G, n_tok]
            ggml_tensor* kth = ggml_get_rows(c, ggml_reshape_3d(c, gs, 1, G, n_tok),
                                             ggml_view_2d(c, gsrt, 1, n_tok, gsrt->nb[1], (size_t)(hp.topk_group - 1) * gsrt->nb[0]));   // [1, 1, n_tok]
            ggml_tensor* thr = ggml_reshape_2d(c, kth, 1, n_tok);
            // kept: score >= the topk_group-th best (step of score - threshold, nudged so the threshold group counts)
            ggml_tensor* keep = ggml_step(c, ggml_scale_bias(c, ggml_sub(c, gs, ggml_repeat(c, thr, gs)), 1.0f, 1e-6f));
            ggml_tensor* pen = ggml_scale_bias(c, keep, 1e9f, -1e9f);      // 0 kept, -1e9 shut out
            c3 = ggml_add(c, c3, ggml_repeat(c, ggml_reshape_3d(c, pen, 1, G, n_tok), c3));
            choice = ggml_reshape_2d(c, c3, NE, n_tok);
        }
        if (hot_only_ && L.hot_bias_g) choice = ggml_add(c, choice, L.hot_bias_g);   // (set_hot_only: the best of those in VRAM)
        ggml_tensor* order = ggml_argsort(c, choice, GGML_SORT_ORDER_DESC); // [n_expert, n_tok] best first
        ggml_tensor* sel   = ggml_view_2d(c, order, NU, n_tok, order->nb[1], 0);   // top n_used
        if (L.d4_tid2eid) sel = ggml_get_rows(c, L.d4_tid2eid, g.inp);    // DeepSeek V4's first layers: a table by token
        // Routing for the dashboard and expert learning: just the chosen experts, copied out compactly. The rankings
        // themselves are not made outputs, so the GPU can still fuse the router's steps; all layers are joined and
        // read back in one go at the end (see build), instead of one GPU read per layer.
        if (want_routing) { g.orders.push_back(ggml_cont(c, sel)); g.order_layers.push_back(L.index); }   // [n_used, n_tok]
        ggml_tensor* w     = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, NE, n_tok), sel); // [1, n_used, n_tok]
        if (!hp.expert_softmax_first)
            w = ggml_reshape_3d(c, ggml_soft_max(c, ggml_reshape_2d(c, w, NU, n_tok)), 1, NU, n_tok);
        if (hp.expert_renorm) {                                             // chosen weights sum to 1
            ggml_tensor* w2 = ggml_reshape_2d(c, w, NU, n_tok);
            // (the sum held above a floor that a softmax's top picks never reach below, as llama.cpp does: with it, the
            // steps are the pattern the CUDA engine runs as one kernel, see routing_fused below)
            w2 = ggml_div(c, w2, routing_fused() ? ggml_clamp(c, ggml_sum_rows(c, w2), 6.103515625e-5f, INFINITY) : ggml_sum_rows(c, w2));
            w = ggml_reshape_3d(c, w2, 1, NU, n_tok);
        }
        // Inkling 2 (see ink_layers' lean): its softcaps' two factors go with the weights here, and the picks'
        // outputs are summed with one product instead of an addition a pick.
        static const bool ink_lean = std::getenv("TIERLM_INK_PLAIN") == nullptr;
        const bool cap_lean = ink_lean && hp.situ_beta > 0 && L.gate_up_x;
        const float w_scale = (hp.expert_scale != 0.0f ? hp.expert_scale : 1.0f) * (cap_lean ? hp.situ_beta * hp.situ_lbeta : 1.0f);
        if (w_scale != 1.0f) w = ggml_scale(c, w, w_scale);
        // The router's steps (softmax, ranking, the picks' weights, their sum) put in the graph now, one after another:
        // the CUDA engine then runs them as one kernel (topk-moe) instead of about eight, as it would if the experts'
        // products came in between, which is where they'd land otherwise (the weights are used only after them).
        if (routing_fused() && g.gf) ggml_build_forward_expand(g.gf, w);
        ggml_tensor* sel_flat = nullptr;                                     // the picks in a row, made once for all the lookups by pick
        auto sel1d = [&] { return sel_flat ? sel_flat : (sel_flat = ggml_reshape_1d(c, ggml_cont(c, sel), (int64_t)NU * n_tok)); };
        if (L.exp_scale)                                                     // Gemma 4: each expert's own scale
            w = ggml_mul(c, w, ggml_reshape_3d(c, ggml_get_rows(c, ggml_reshape_2d(c, L.exp_scale, 1, NE), sel1d()), 1, NU, n_tok));
        // LatentMoE (Nemotron): the experts read and write a narrower width, between a down and an up projection;
        // the router above and the shared expert below work at the model's.
        ggml_tensor* hx    = L.lat_down ? ggml_mul_mat(c, L.lat_down, h) : h;
        const int64_t XW   = hx->ne[0];
        ggml_tensor* h3    = ggml_reshape_3d(c, hx, XW, 1, n_tok);
        ggml_tensor* xin   = h3;                                            // what the experts read (see overlap below)
        // Experts with a scale each beside their weights (NVFP4 files): what a pick's matrix gives is times its expert's
        // scale, [1, n_used, n_tok]. By the router's own picks, so a split layer's two parts (whose ids are places in
        // their own tensors) share them.
        auto pick_scale = [&](ggml_tensor* sc) -> ggml_tensor* {
            if (!sc) return nullptr;
            return ggml_reshape_3d(c, ggml_get_rows(c, ggml_reshape_2d(c, sc, 1, NE), sel1d()), 1, NU, n_tok);
        };
        ggml_tensor *s_gu = pick_scale(L.x_scale_gu), *s_gate = pick_scale(L.x_scale_gate), *s_up = pick_scale(L.x_scale_up);
        // The chosen experts' outputs, weighted and summed: [n_embd, n_tok]. ids: [n_used, n_tok] into these tensors.
        auto experts = [&](ggml_tensor* gate_up_x, ggml_tensor* gate_x, ggml_tensor* up_x, ggml_tensor* down_x,
                           ggml_tensor* ids, ggml_tensor* wt, ggml_tensor* gate_b = nullptr, ggml_tensor* up_b = nullptr,
                           ggml_tensor* down_b = nullptr, ggml_tensor* bias_ids = nullptr) {
            if (!bias_ids) bias_ids = ids;                                   // (a split layer: the router's own ids, see below)
            ggml_tensor *up, *gate = nullptr, *gu_all = nullptr;             // (gu_all: gate and up in one, when stored so)
            auto scaled = [&](ggml_tensor* t, ggml_tensor* s) { return s ? ggml_mul(c, t, s) : t; };   // (see pick_scale)
            if (hp.expert_relu2) up = scaled(ggml_mul_mat_id(c, up_x, xin, ids), s_up);   // Nemotron: no gate
            else if (gate_up_x) {                                                 // [2*n_ff_exp, n_used, n_tok]: gate, then up
                ggml_tensor* gu = scaled(ggml_mul_mat_id(c, gate_up_x, xin, ids), s_gu);
                const int64_t f = gu->ne[0] / 2;
                gu_all = gu;
                gate = ggml_view_3d(c, gu, f, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
                up   = ggml_view_3d(c, gu, f, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], f * gu->nb[0]);
            } else {
                up   = scaled(ggml_mul_mat_id(c, up_x, xin, ids), s_up);               // [n_ff_exp, n_used, n_tok]
                gate = scaled(ggml_mul_mat_id(c, gate_x, xin, ids), s_gate);
            }
            if (up_b)   up   = ggml_add_id(c, up, up_b, bias_ids);            // each pick gets its own expert's bias
            if (gate_b) gate = ggml_add_id(c, gate, gate_b, bias_ids);
            if (hp.dsv4 && hp.d4_clamp[L.index] > 0) {                      // DeepSeek V4: SwiGLU's inputs clamped
                const float lim = hp.d4_clamp[L.index];
                gate = ggml_clamp(c, ggml_cont(c, gate), -INFINITY, lim);
                up = ggml_clamp(c, ggml_cont(c, up), -lim, lim);
            }
            ggml_tensor* lean_act = nullptr;
            if (cap_lean && gu_all) {
                // Inkling 2: capped gate and up, cap(t, b) = b tanh(t / b), and act = cap(gate, beta) cap(up, lbeta)
                // sigmoid(gate). Both tanh at once over [gate; up], each row divided by its cap first (capv, an input);
                // beta lbeta is in the picks' weights (w_scale above).
                ggml_tensor* gu = gu_all;                                      // [2 f, n_used, n_tok]: gate, then up
                const int64_t f = gu->ne[0] / 2;
                if (!g.ink_capv) {
                    std::vector<float> v((size_t)(2 * f), 1.0f / hp.situ_lbeta);
                    std::fill(v.begin(), v.begin() + f, 1.0f / hp.situ_beta);
                    g.ink_capv = ggml_new_tensor_1d(c, GGML_TYPE_F32, 2 * f);
                    ggml_set_input(g.ink_capv);
                    g.in_f32.push_back({g.ink_capv, std::move(v)});
                }
                ggml_tensor* th = ggml_tanh(c, ggml_mul(c, gu, g.ink_capv));
                ggml_tensor* tg = ggml_view_3d(c, th, f, th->ne[1], th->ne[2], th->nb[1], th->nb[2], 0);
                ggml_tensor* tu = ggml_view_3d(c, th, f, th->ne[1], th->ne[2], th->nb[1], th->nb[2], f * th->nb[0]);
                ggml_tensor* sg = ggml_sigmoid(c, gu);                         // (of both halves: one step, where the gate's alone needs a copy first)
                sg = ggml_view_3d(c, sg, f, sg->ne[1], sg->ne[2], sg->nb[1], sg->nb[2], 0);
                lean_act = ggml_mul(c, ggml_mul(c, tg, tu), sg);
            } else if (hp.situ_beta > 0) {                                  // Inkling 2: capped gate and up
                gate = ggml_cont(c, gate); up = ggml_cont(c, up);
                auto cap = [&](ggml_tensor* t, float b) { return ggml_scale(c, ggml_tanh(c, ggml_scale(c, t, 1.0f / b)), b); };
                up = ggml_mul(c, cap(up, hp.situ_lbeta), ggml_sigmoid(c, gate));
                gate = cap(gate, hp.situ_beta);
            }
            ggml_tensor* act  = lean_act ? lean_act
                              : hp.situ_beta > 0 ? ggml_mul(c, gate, up)
                              : hp.expert_relu2 ? relu2(up)
                              : hp.swiglu_oai ? ggml_swiglu_oai(c, gate_up_x ? ggml_cont(c, gate) : gate,
                                                                gate_up_x ? ggml_cont(c, up) : up, 1.702f, 7.0f)
                              : hp.gelu_ffn ? ggml_geglu_split(c, gate, up)                          // (Gemma 4)
                              : ggml_swiglu_split(c, gate, up);   // one step (gate_up: on the two halves in place)
            ggml_tensor* down = ggml_mul_mat_id(c, down_x, act, ids);        // [n_embd, n_used, n_tok]
            if (down_b) down = ggml_add_id(c, down, down_b, bias_ids);
            if (ink_lean && hp.ink && !down_b) {                             // the picks' outputs times their weights, summed: one product
                ggml_tensor* dp = ggml_cont(c, ggml_permute(c, down, 1, 0, 2, 3));                    // [n_used, width, n_tok]
                ggml_tensor* s1 = ggml_mul_mat(c, dp, ggml_reshape_3d(c, ggml_is_contiguous(wt) ? wt : ggml_cont(c, wt), NU, 1, n_tok));   // [width, 1, n_tok]
                ggml_mul_mat_set_prec(s1, GGML_PREC_F32);
                return ggml_reshape_2d(c, s1, XW, n_tok);
            }
            down = ggml_mul(c, down, wt);                                    // weight each expert's output
            ggml_tensor* sum = nullptr;
            for (int e = 0; e < NU; ++e) {
                ggml_tensor* s = ggml_view_2d(c, down, XW, n_tok, down->nb[2], e * down->nb[1]);
                sum = sum ? ggml_add(c, sum, s) : s;
            }
            return sum;
        };
        ggml_tensor* moe;
        ggml_tensor* sh_early = nullptr;                                     // the shared expert, if made before the RAM experts
        auto shared_expert = [&]() {
            if (!L.gate_s) return ggml_mul_mat(c, L.down_s, relu2(ggml_mul_mat(c, L.up_s, sh_in)));   // Nemotron, NemoChonk
            if (L.gate_up_sj && !(hp.dsv4 && hp.d4_clamp_s[L.index] > 0)) {      // (see Layer::gate_up_sj)
                ggml_tensor* sh = ggml_mul_mat(c, L.down_s, ggml_swiglu(c, ggml_mul_mat(c, L.gate_up_sj, h)));
                if (L.gate_inp_s) sh = ggml_mul(c, sh, ggml_sigmoid(c, ggml_mul_mat(c, L.gate_inp_s, h)));
                return sh;
            }
            ggml_tensor *sg = ggml_mul_mat(c, L.gate_s, h), *su = ggml_mul_mat(c, L.up_s, h);
            if (hp.dsv4 && hp.d4_clamp_s[L.index] > 0) {
                const float lim = hp.d4_clamp_s[L.index];
                sg = ggml_clamp(c, sg, -INFINITY, lim); su = ggml_clamp(c, su, -lim, lim);
            }
            ggml_tensor* sh = ggml_swiglu_split(c, sg, su);
            sh = ggml_mul_mat(c, L.down_s, sh);                              // [n_embd, n_tok]
            if (L.gate_inp_s) sh = ggml_mul(c, sh, ggml_sigmoid(c, ggml_mul_mat(c, L.gate_inp_s, h)));   // gate: [1, n_tok]
            return sh;
        };
        // A loop's layers (Inkling 2's): their RAM experts are never copied over by the scheduler (they are streamed, a
        // pass at a time, where the card has a stream: see setup_stream). ggml keeps one GPU copy of a weight for
        // the whole step, and the loop reads a layer's experts again two and three passes later, so every loop layer's
        // RAM experts would be in VRAM at once: 7.9 GB of working memory on an 8 GB RTX 3070 Laptop with the busiest
        // experts in VRAM, 6.1 GB with all experts in RAM. Layers outside the loop are read once and handed over as usual.
        const bool in_loop = hp.looped() && L.index >= hp.loop_lo && L.index < hp.loop_hi;
        // (0.9.13) The mailbox (see moe_worker.h): the GPU posts the layer's input, picks and weights to pinned host
        // memory and goes on with the VRAM experts and the shared expert; the CPU worker computes the RAM picks with its
        // own small graph (the same experts() as here, so the same sums) and the GPU picks up their sum when it needs it.
        // No split of the graph, no copies through the scheduler. The worker's graph is made first: if it can't be,
        // the layer goes the usual way.
        auto mailbox = [&](bool split) -> ggml_tensor* {
            ggml_moe_mailbox* mb = L.mb;
            const int od = (int)(split ? L.down_xc : L.down_x)->ne[1];
            if (XW != mb->x_dim || NU != mb->n_used || od != mb->out_dim || n_tok > mb->max_tok) return nullptr;
            if (!g.moe_jobs) g.moe_jobs = std::make_shared<MoeJobs>();
            MoeJob j;
            j.mb = mb; j.n_tok = n_tok; j.n_used = NU; j.out_dim = od;
            j.ids.assign((size_t)NU * n_tok, -1);
            if (split) {
                const int32_t u = L.cold_mapped ? -(int32_t)L.down_xc->ne[2] : (int32_t)L.down_xc->ne[2];
                j.map_cold = (const int32_t*)L.map_cold->data;
                j.none = u > 0 ? u - 1 : -u;
            }
            ggml_init_params ip{ ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(512, false), nullptr, true };
            j.ctx = ggml_init(ip);
            if (!j.ctx) return nullptr;
            char* base = (char*)mb;
            ggml_tensor* xt = ggml_new_tensor_3d(j.ctx, GGML_TYPE_F32, XW, 1, n_tok);
            xt->data = base + ggml_moe_mailbox_x_off(NU, mb->max_tok);
            ggml_tensor* wt = ggml_new_tensor_3d(j.ctx, GGML_TYPE_F32, 1, NU, n_tok);
            wt->data = base + ggml_moe_mailbox_w_off(NU, mb->max_tok);
            ggml_tensor* it = ggml_new_tensor_2d(j.ctx, GGML_TYPE_I32, NU, n_tok);
            it->data = j.ids.data();
            ggml_tensor *w_gu = split ? L.gate_up_xc : L.gate_up_x, *w_g = split ? L.gate_xc : L.gate_x,
                        *w_u = split ? L.up_xc : L.up_x, *w_dn = split ? L.down_xc : L.down_x;
            // the fused path (see MoeFused) where it applies: plain SwiGLU experts, weights in the file's layout in RAM
            auto plain = [&](const ggml_tensor* t) {
                if (!t) return true;
                if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) || !ggml_is_contiguous(t)) return false;
                const std::string bn = ggml_backend_buffer_name(t->buffer);
                if (bn.find("REPACK") != std::string::npos || bn.find("AMX") != std::string::npos) return false;
                const ggml_type_traits_cpu* tr = mb_fns_.traits ? mb_fns_.traits(t->type) : nullptr;
                return tr && tr->vec_dot;
            };
            const bool fuse = mb_fused_ && !hp.expert_relu2 && !hp.swiglu_oai && !hp.gelu_ffn && hp.situ_beta <= 0 &&
                              !(hp.dsv4 && hp.d4_clamp[L.index] > 0) && w_dn && (w_gu || (w_g && w_u)) &&
                              plain(w_gu) && plain(w_g) && plain(w_u) && plain(w_dn) && w_dn->ne[1] == od;
            ggml_tensor* out = nullptr;
            if (fuse) {
                auto fu = std::make_unique<MoeFused>();
                fu->fn = mb_fns_;
                fu->xw = (int)XW; fu->nu = NU; fu->d = od; fu->ff = (int)w_dn->ne[0];
                if (w_gu) { fu->gu = (const char*)w_gu->data; fu->gu_rs = w_gu->nb[1]; fu->gu_es = w_gu->nb[2]; fu->t_gu = w_gu->type; }
                else {
                    fu->g = (const char*)w_g->data; fu->g_rs = w_g->nb[1]; fu->g_es = w_g->nb[2]; fu->t_g = w_g->type;
                    fu->u = (const char*)w_u->data; fu->u_rs = w_u->nb[1]; fu->u_es = w_u->nb[2]; fu->t_u = w_u->type;
                }
                fu->dn = (const char*)w_dn->data; fu->dn_rs = w_dn->nb[1]; fu->dn_es = w_dn->nb[2]; fu->t_dn = w_dn->type;
                ggml_tensor* args_a[2] = { xt, it };
                ggml_tensor* a = ggml_custom_4d(j.ctx, GGML_TYPE_F32, 2 * fu->ff, NU, n_tok, 1, args_a, 2, moe_fused_a, GGML_N_TASKS_MAX, fu.get());
                ggml_tensor* args_b[3] = { a, it, wt };
                out = ggml_custom_4d(j.ctx, GGML_TYPE_F32, od, n_tok, 1, 1, args_b, 3, moe_fused_b, GGML_N_TASKS_MAX, fu.get());
                out->data = base + ggml_moe_mailbox_out_off(NU, mb->max_tok, mb->x_dim);   // straight into the mailbox
                j.out_direct = true;
                j.fused = std::move(fu);
            } else {
                ggml_context* const c0 = c;
                ggml_tensor* const x0 = xin;
                c = j.ctx; xin = xt;
                out = split ? experts(w_gu, w_g, w_u, w_dn, it, wt) : experts(w_gu, w_g, w_u, w_dn, it, wt);
                if (out->view_src || !ggml_is_contiguous(out)) out = ggml_cont(c, out);
                c = c0; xin = x0;
            }
            ggml_set_output(out);
            j.gf = ggml_new_graph_custom(j.ctx, 512, false);
            ggml_build_forward_expand(j.gf, out);
            j.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(mb_cpu_));
            if (!j.galloc || !ggml_gallocr_alloc_graph(j.galloc, j.gf)) {
                if (j.galloc) ggml_gallocr_free(j.galloc);
                ggml_free(j.ctx);
                return nullptr;
            }
            j.ids_t = it; j.out_t = out;
            g.moe_jobs->jobs.push_back(std::move(j));
            // the GPU's side
            ggml_tensor* x2  = ggml_is_contiguous(hx) ? ggml_reshape_2d(c, hx, XW, n_tok) : ggml_cont_2d(c, hx, XW, n_tok);
            ggml_tensor* ids = ggml_is_contiguous(sel) ? sel : ggml_cont(c, sel);
            ggml_tensor* wc  = ggml_is_contiguous(w) ? w : ggml_cont(c, w);
            ggml_tensor* post = ggml_moe_post(c, x2, ids, wc, split ? L.map_hot_g : nullptr, split ? (int)L.down_xh->ne[2] : 1, mb);
            ggml_build_forward_expand(g.gf, post);
            ggml_tensor* hot = nullptr;
            if (split) {
                ggml_tensor* msk = ggml_reshape_3d(c, ggml_get_rows(c, L.hot_mask_g, sel1d()), 1, NU, n_tok);
                hot = experts(L.gate_up_xh, L.gate_xh, L.up_xh, L.down_xh, post, ggml_mul(c, w, msk));
                ggml_build_forward_expand(g.gf, hot);
            }
            if (L.up_s) { sh_early = shared_expert(); ggml_build_forward_expand(g.gf, sh_early); }
            ggml_tensor* cold = ggml_moe_wait(c, post, od, mb);
            return hot ? ggml_add(c, cold, hot) : cold;                  // (cold first, as below)
        };
        ggml_tensor* via_mb = L.mb && g.mb_ok ? mailbox(L.map_hot != nullptr) : nullptr;
        if (via_mb) {
            moe = via_mb;
        } else if (L.map_hot) {
            // Hot-expert split: each pick is computed by the part that holds it (VRAM or RAM); in the other part it
            // goes to the all-zero expert with weight 0, so it adds nothing. The sum is the same as unsplit.
            // Looked up for the whole ranking (contiguous), then the top n_used rows are used, like sel.
            // Only the chosen experts are looked up (until 0.9.1 the whole ranking was, NE rows a token: 512 for
            // Flash-Next, on the CPU in every layer; at 2,048-token batches that was most of a long prompt's time).
            ggml_tensor* sel_c = ggml_cont(c, sel);
            g.cpu_ops.push_back(sel_c);
            ggml_tensor* sel1 = ggml_reshape_1d(c, sel_c, (int64_t)NU * n_tok);
            auto lookup = [&](ggml_tensor* map) {                            // [n_used, n_tok]: map[sel]
                return ggml_reshape_2d(c, ggml_get_rows(c, map, sel1), NU, n_tok);
            };
            // Made contiguous on the CPU before they go anywhere: a strided view copied to the GPU as an input
            // gave CUDA bad ids (an illegal memory access on an RTX 3070).
            // A token's picks that live in the other part all point at the zero expert, so the same id can repeat
            // within one token. GPU kernels assume a token never picks an expert twice (CUDA's sorter then writes
            // past its buffer), so the repeats are moved to distinct unused experts of this part; their weight is
            // 0 there, so the sum does not change.
            // The RAM part needs it only for big batches (a prompt): those are handed to the GPU, which copies the
            // experts over (ggml's op offload, from 32 tokens). For a few tokens the CPU does it: there the zero-expert
            // picks become -1 and are skipped (see skip_zero_ids), so the CPU computes only the experts in RAM.
            auto remap = [&](ggml_tensor* map, const ggml_tensor* part, bool distinct) {
                ggml_tensor* ids = ggml_cont(c, lookup(map));
                g.cpu_ops.push_back(ids);
                const int64_t n_part = part == L.down_xc && L.cold_mapped ? -part->ne[2] : part->ne[2];
                return ggml_map_custom1(c, ids, distinct ? distinct_ids : skip_zero_ids, 1, (void*)(intptr_t)n_part);
            };
            // All the bookkeeping runs on the CPU, next to the RAM experts, so the work changes device only twice
            // per layer (to the CPU after the router, back to the GPU for the VRAM experts), as with whole layers.
            ggml_tensor* mcont  = ggml_cont(c, lookup(L.hot_mask));
            ggml_tensor* mask   = ggml_reshape_3d(c, mcont, 1, NU, n_tok);
            ggml_tensor* w_hot  = ggml_mul(c, w, mask);                     // [1, n_used, n_tok]
            ggml_tensor* w_cold = ggml_sub(c, w, w_hot);
            if (hot_only_ && L.map_hot_g) {
                // Only the VRAM part (set_hot_only): the router picked the best of the experts in VRAM (see hot_bias_g
                // above), so every pick is there and the RAM part is skipped. Their places in the VRAM part come from
                // its VRAM copy of the map, so the whole step stays on the GPU. Not the model's sum: used only for
                // guesses, which the whole model checks.
                ggml_tensor* sidx  = ggml_reshape_1d(c, ggml_cont(c, sel), (int64_t)NU * n_tok);
                ggml_tensor* ids_h = ggml_reshape_2d(c, ggml_get_rows(c, L.map_hot_g, sidx), NU, n_tok);
                ggml_tensor* ids_b = (L.up_xb || L.gate_xb || L.down_xb) ? ggml_cont(c, sel) : nullptr;
                moe = experts(L.gate_up_xh, L.gate_xh, L.up_xh, L.down_xh, ids_h, w, L.gate_xbh, L.up_xbh, L.down_xbh, ids_b);
            } else {
            // Handing the RAM experts' work to the GPU means copying all of a layer's RAM experts over for the batch,
            // the same cost whatever its size, so it only pays for big batches (see cold_offload_min_): below that
            // the CPU computes just the picks that are in RAM, as it does for a reply's steps.
            static const int offload_batch = [] { const char* e = getenv("GGML_OP_OFFLOAD_MIN_BATCH"); return e ? atoi(e) : 32; }();
            // Streamed (see setup_stream): the RAM experts are read from their VRAM slot, filled ahead on another queue
            // (stream_on_: this step is big enough for it, see stream_ready; that is a smaller size than the copy's)
            // (a turn is a visit of a streamed layer, in the order they run: a loop's layers have one a pass, 0.9.7)
            const int turn = (int)g.stream_marks.size();
            const bool streamed = stream_on_ && L.stream_turn >= 0 && turn < (int)stream_.visits.size() &&
                                  stream_.visits[turn] == L.index;
            const bool cold_gpu = streamed || (!in_loop && n_tok >= std::max(offload_batch, cold_offload_min_));
            const auto* sl = streamed ? &stream_.slots[turn] : nullptr;
            ggml_tensor* gu_c = streamed ? (*sl)[0] : L.gate_up_xc;
            ggml_tensor* g_c  = streamed ? (*sl)[1] : L.gate_xc;
            ggml_tensor* u_c  = streamed ? (*sl)[2] : L.up_xc;
            ggml_tensor* d_c  = streamed ? (*sl)[3] : L.down_xc;
            if (cold_gpu && !streamed)                                   // (handed over by the scheduler: counted for Data movement)
                for (ggml_tensor* t : {gu_c, g_c, u_c, d_c}) if (t) g.lent_bytes += (double)ggml_nbytes(t);
            ggml_tensor* ids_c  = remap(L.map_cold, L.down_xc, cold_gpu);
            ggml_tensor* ids_h  = remap(L.map_hot, L.down_xh, true);
            if (cold_skip_ > 0.0f && !cold_gpu) {
                // TIERLM_COLD_SKIP=x (experimental): a RAM pick whose share of the picks' weight is below x is left out
                // (the CPU skips it), and the rest are scaled up to the picks' whole weight. The VRAM picks always
                // run. Faster (RAM experts are the slow part), but not the model's exact sum: an approximation.
                ggml_tensor* wc   = ggml_cont(c, w);                                              // [1, NU, n_tok]
                ggml_tensor* sw   = ggml_sum_rows(c, ggml_reshape_2d(c, wc, NU, n_tok));           // [1, n_tok]
                ggml_tensor* sh   = ggml_div(c, wc, ggml_reshape_3d(c, ggml_clamp(c, sw, 1e-12f, INFINITY), 1, 1, n_tok));
                ggml_tensor* keep = ggml_step(c, ggml_scale_bias(c, sh, 1.0f, -cold_skip_));      // 1: share above x
                ggml_tensor* cm   = ggml_scale_bias(c, mask, -1.0f, 1.0f);                         // 1: a RAM pick
                ggml_tensor* drop = ggml_mul(c, cm, ggml_scale_bias(c, keep, -1.0f, 1.0f));        // 1: left out
                ggml_tensor* wk   = ggml_mul(c, wc, ggml_scale_bias(c, drop, -1.0f, 1.0f));        // the weights kept
                ggml_tensor* sk   = ggml_sum_rows(c, ggml_reshape_2d(c, wk, NU, n_tok));
                ggml_tensor* sc   = ggml_reshape_3d(c, ggml_div(c, sw, ggml_clamp(c, sk, 1e-12f, INFINITY)), 1, 1, n_tok);
                w_hot  = ggml_mul(c, w_hot, sc);
                w_cold = ggml_mul(c, ggml_mul(c, w_cold, ggml_scale_bias(c, drop, -1.0f, 1.0f)), sc);
                ids_c  = ggml_map_custom2(c, ids_c, w_cold, drop_unweighted_ids, 1, nullptr);
                std::set<ggml_tensor*> seen;                                // all of it on the CPU, with the other bookkeeping
                std::function<void(ggml_tensor*)> put = [&](ggml_tensor* t) {
                    if (!t || t == probs || t == order || t->op == GGML_OP_NONE || !seen.insert(t).second) return;
                    const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
                    if (!view) g.cpu_ops.push_back(t);
                    for (ggml_tensor* src : t->src) put(src);
                };
                for (ggml_tensor* t : {w_hot, w_cold, ids_c}) put(t);
            }
            // Biases (gpt-oss) aren't split: each part has all of them (RAM: the file's; VRAM: a copy) and adds them
            // by the router's own ids. A pick that lives in the other part gets a bias here too, on top of the zero
            // expert's zeros, and then its weight of 0, so it still adds nothing.
            ggml_tensor* ids_b = nullptr;
            if (L.up_xb || L.gate_xb || L.down_xb) { ids_b = ggml_cont(c, sel); g.cpu_ops.push_back(ids_b); }
            for (ggml_tensor* t : {mcont->src[0]->view_src, mcont, w_hot, w_cold, ids_c, ids_c->src[0]->src[0]->view_src, ids_h, ids_h->src[0]->src[0]->view_src})
                if (t) g.cpu_ops.push_back(t);
            // The router weights of the chosen experts (picked out of probs, renormalized, scaled) too.
            std::function<void(ggml_tensor*, int)> on_cpu = [&](ggml_tensor* t, int depth) {
                if (!t || t == probs || t == order || depth > 8) return;
                const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
                if (!view && t->op != GGML_OP_NONE) g.cpu_ops.push_back(t);
                for (ggml_tensor* src : t->src) if (src && src != probs && src != order) on_cpu(src, depth + 1);
            };
            on_cpu(w, 0);
            ggml_build_forward_expand(g.gf, w_cold);                        // weights first, then the lookups: one hand-off
            ggml_tensor *cold, *hot;
            if (overlap_) {
                // CPU and GPU at once: all the bookkeeping first (CPU), then the VRAM experts and the shared expert
                // (GPU: the scheduler starts them and goes on), then the RAM experts (CPU, while the GPU works).
                // The sum is the same as below, in the same order, so the result doesn't change.
                // The RAM experts' input is copied to the CPU with the bookkeeping, so their own step has nothing
                // to fetch from the GPU and needn't wait for it.
                ggml_tensor* h_cpu = ggml_cont(c, h3);
                g.cpu_ops.push_back(h_cpu);
                for (ggml_tensor* t : {w_hot, ids_c, ids_h, h_cpu, ids_b}) if (t) ggml_build_forward_expand(g.gf, t);
                hot = experts(L.gate_up_xh, L.gate_xh, L.up_xh, L.down_xh, ids_h, w_hot, L.gate_xbh, L.up_xbh, L.down_xbh, ids_b);
                ggml_build_forward_expand(g.gf, hot);
                if (L.up_s) { sh_early = shared_expert(); ggml_build_forward_expand(g.gf, sh_early); }
                xin = h_cpu;
                cold = experts(gu_c, g_c, u_c, d_c, ids_c, w_cold, L.gate_xb, L.up_xb, L.down_xb, ids_b);
                xin = h3;
            } else {
                cold = experts(gu_c, g_c, u_c, d_c, ids_c, w_cold, L.gate_xb, L.up_xb, L.down_xb, ids_b);
                hot  = experts(L.gate_up_xh, L.gate_xh, L.up_xh, L.down_xh, ids_h, w_hot, L.gate_xbh, L.up_xbh, L.down_xbh, ids_b);
            }
            if (!cold_gpu) {                                                // (the scheduler may hand it to the GPU: keep it on the CPU,
                                                                            // whose ids skip the VRAM part's picks with -1)
                std::set<ggml_tensor*> seen;
                std::function<void(ggml_tensor*)> pin = [&](ggml_tensor* t) {
                    if (!t || t == ids_c || t == ids_b || t == w_cold || t == h3 || t == xin || t == s_gu || t == s_gate || t == s_up ||
                        t->op == GGML_OP_NONE || !seen.insert(t).second) return;      // (what the part reads: not its own steps)
                    g.cpu_ops.push_back(t);
                    for (ggml_tensor* src : t->src) pin(src);
                };
                pin(cold);
            }
            if (streamed) {                                                 // the slot is free once this is done
                ggml_tensor* mk = cold;
                while (mk->op == GGML_OP_VIEW || mk->op == GGML_OP_RESHAPE) mk = mk->src[0];
                g.stream_marks.push_back({mk, turn});
            }
            moe = ggml_add(c, cold, hot);                                   // cold first: the graph runs the RAM part, then the VRAM part
            }
        } else {
            ggml_tensor* ids = sel;
            if (L.ssd && n_tok < 32) {                                       // experts on the drive: read the picks ahead
                ids = ggml_cont(c, sel);
                g.cpu_ops.push_back(ids);
                ids = ggml_map_custom1(c, ids, prefetch_experts, 1, (void*)L.ssd);
                g.cpu_ops.push_back(ids);
            }
            moe = experts(L.gate_up_x, L.gate_x, L.up_x, L.down_x, ids, w, L.gate_xb, L.up_xb, L.down_xb);
            // All of a layer's experts in RAM (not split): ggml's CUDA engine hands their work to the GPU from 32 tokens,
            // copying all of them over for the batch. Since 0.9.1 it can (pinned, not repacked), so below the same size
            // as split layers (cold_offload_min_) they stay on the CPU, or a short message pays for the copy:
            // gpt-oss-120b (38 GB of experts in RAM) took 0.7 s for a 34-token message.
            const ggml_tensor* wx = L.down_x;
            const bool in_ram = wx && wx->buffer && ggml_backend_buffer_is_host(wx->buffer) && main_ != cpu_;
            if (in_ram && n_tok > 1 && (n_tok < cold_offload_min_ || in_loop)) {
                std::set<ggml_tensor*> seen;
                std::function<void(ggml_tensor*)> pin = [&](ggml_tensor* t) {
                    if (!t || t == ids || t == w || t == h3 || t == xin || t->op == GGML_OP_NONE || !seen.insert(t).second) return;
                    const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
                    if (!view) g.cpu_ops.push_back(t);
                    for (ggml_tensor* src : t->src) pin(src);
                };
                pin(moe);
            }
        }
        if (L.routed_norm) moe = ggml_mul(c, ggml_rms_norm(c, moe, hp.rms_eps), L.routed_norm);   // (NemoChonk: normed first)
        if (L.lat_up) moe = ggml_mul_mat(c, L.lat_up, moe);                  // back to the model's width
        if (L.up_s) moe = ggml_add(c, moe, sh_early ? sh_early : shared_expert());   // shared expert
        return moe;
}

// Builds the compute graph for n_tok new tokens placed after n_past cached ones.
// Only a description: the scheduler allocates its memory on the right device later.
// ---- Flash-Next's stream mixers (see build) ----
// The residual stream is HC copies of the width. Reading it for a block is the mean over the copies of
// sigmoid(gate) x copy; writing a block's output back is copy + output x that copy's weight. ggml has one op for each
// (written for DeepSeek V4's hyper-connections; the gated reading is Flash-Next's), on the CPU, CUDA and Vulkan: one
// pass over the copies instead of six ops and four (a sigmoid, a product, three sums and a scale; a copy, a repeat, a
// product and a sum), which for a check of a few tokens is 16 fewer GPU kernels a layer and for a prompt batch that
// many fewer passes over HC x the width x the batch. TIERLM_HC_FUSED=0: the plain ops, as before 0.9.4.
static bool hc_fused() {
    static const bool on = !(std::getenv("TIERLM_HC_FUSED") && !std::strcmp(std::getenv("TIERLM_HC_FUSED"), "0"));
    return on;
}
// xn [HC * E, n_tok] (the normed copies), gate the same shape (before its sigmoid) -> [E, n_tok]
// (pre: xn is already divided by HC, see Model::hc_pre_)
static ggml_tensor* hc_mean(ggml_context* c, ggml_tensor* xn, ggml_tensor* gate, int HC, int E, int64_t n_tok, bool pre = false) {
    if (hc_fused())
        return ggml_dsv4_hc_pre_gated(c, ggml_reshape_3d(c, xn, E, HC, n_tok), ggml_reshape_3d(c, gate, E, HC, n_tok), pre ? 1.0f : 1.0f / HC);
    ggml_tensor* p = ggml_mul(c, ggml_sigmoid(c, gate), xn);              // [HC * E, n_tok]
    ggml_tensor* s = nullptr;
    for (int k = 0; k < HC; ++k) {
        ggml_tensor* v = ggml_view_2d(c, p, E, n_tok, p->nb[1], (size_t)k * E * ggml_element_size(p));
        s = s ? ggml_add(c, s, v) : v;
    }
    return pre ? s : ggml_scale(c, s, 1.0f / HC);
}
// X [HC * E, n_tok] + y [E, n_tok] into every copy, times that copy's weight inj [HC, n_tok]
// A stream mixer's down and inject weights kept in one tensor [HC * E, rank + HC] (Qwen4-35B-A3B): its two row ranges
static void hc_parts(ggml_context* c, ggml_tensor* di, int HC, ggml_tensor*& down, ggml_tensor*& inj) {
    const int64_t rank = di->ne[1] - HC;
    down = ggml_view_2d(c, di, di->ne[0], rank, di->nb[1], 0);
    inj  = ggml_view_2d(c, di, di->ne[0], HC, di->nb[1], (size_t)rank * di->nb[1]);
}
static ggml_tensor* hc_inject(ggml_context* c, ggml_tensor* X, ggml_tensor* y, ggml_tensor* inj, int HC, int E, int64_t n_tok) {
    if (hc_fused())
        return ggml_reshape_2d(c, ggml_dsv4_hc_post(c, ggml_reshape_2d(c, ggml_is_contiguous(y) ? y : ggml_cont(c, y), E, n_tok),
                                                    ggml_reshape_3d(c, X, E, HC, n_tok), inj, nullptr), (int64_t)E * HC, n_tok);
    ggml_tensor* y3 = ggml_reshape_3d(c, ggml_cont(c, y), E, 1, n_tok);
    ggml_tensor* r = ggml_mul(c, ggml_repeat_4d(c, y3, E, HC, n_tok, 1), ggml_reshape_3d(c, inj, 1, HC, n_tok));
    return ggml_add(c, X, ggml_reshape_2d(c, r, (int64_t)E * HC, n_tok));
}
// (a copy only of what isn't in one piece)
static ggml_tensor* whole(ggml_context* c, ggml_tensor* t) { return ggml_is_contiguous(t) ? t : ggml_cont(c, t); }
// A stream mixer's read: s = the gated mean of the normed copies xn, gated by up x silu(down x xn / HC), and each
// copy's share of the block's output inj = 2 sigmoid(inject x xn / HC). When down and inject are one tensor
// (Qwen4-35B-A3B's di), one product and one scale make both (its row ranges are the two), where they were two of
// each: 160 fewer GPU kernels a token for Qwen4's 40 layers. With more than one token (a check of guesses, a prompt)
// the two parts are strided views of the result: on CUDA and the CPU, whose silu and sigmoid take those, as one token
// does everywhere; other engines (Vulkan) get the two products for more than one, until checked there.
// TIERLM_HC_ONE_MM=0: two products, as before 0.9.8.3.
// RMS norm over each of the HC copies in t [HC * E, T], times w [HC * E]. The norm and the product are made one
// after the other in the graph (the weight's reshape put in before them), which is the pattern the CUDA engine runs as
// one kernel: with a reshape between them, as before 0.9.8.3, they were two. TIERLM_NORM_FUSED=0: as before.
static ggml_tensor* hc_norm(ggml_context* c, ggml_cgraph* gf, ggml_tensor* t, ggml_tensor* w, int E, int HC, int64_t T, float eps) {
    static const bool fused = !(std::getenv("TIERLM_NORM_FUSED") && !std::strcmp(std::getenv("TIERLM_NORM_FUSED"), "0"));
    if (fused && gf && w->ne[0] == (int64_t)E * HC && ggml_is_contiguous(w)) {
        ggml_tensor* w2 = ggml_reshape_2d(c, w, E, HC);
        ggml_build_forward_expand(gf, w2);
        ggml_tensor* t3 = ggml_reshape_3d(c, t, E, HC, T);
        ggml_build_forward_expand(gf, t3);
        return ggml_reshape_2d(c, ggml_mul(c, ggml_rms_norm(c, t3, eps), w2), (int64_t)E * HC, T);
    }
    ggml_tensor* r = ggml_rms_norm(c, ggml_reshape_3d(c, t, E, HC, T), eps);
    return ggml_mul(c, ggml_reshape_2d(c, r, (int64_t)E * HC, T), w);
}
// Qwen4-35B-A3B's DeltaNet layers keep q, k, v with the gate, and beta with alpha, in one tensor each: for one
// token, one product per tensor and its row ranges, instead of a product per range (60 fewer GPU kernels a token).
// TIERLM_HC_ONE_MM=0 turns this off too.
static bool joined_one_mm() {
    static const bool one = !(std::getenv("TIERLM_HC_ONE_MM") && !std::strcmp(std::getenv("TIERLM_HC_ONE_MM"), "0"));
    return one;
}
bool Model::strided_views_ok() const {
    for (ggml_backend* b : gpus_) if (!cuda_like(ggml_backend_name(b))) return false;
    return true;
}
// The gates' nodes are put in the graph in one run, product, scale, the sigmoid and its scale, then the silu, which
// the CUDA engine runs as one kernel for one token (ggml-cuda.cu, TIERLM_CUDA_MIX_GATES): 3 fewer GPU kernels a
// stream mixer, 243 a token for Qwen4-35B-A3B. TIERLM_HC_MIX_ORDER=0: the order the graph found by itself.
// (pre, 0.9.12: the mixer's norm weights hold the 1/HC already, so xn comes divided by HC and the scales by 1/HC
// after its products are left out: 2 fewer GPU steps a mixer on Vulkan, 162 a token for Qwen4-35B-A3B; see
// Model::hc_pre_. Without the early ordering CUDA's fused kernel wants, the gates' sigmoid and scale sit beside the
// inject that uses them, where Vulkan runs all three as one.)
static ggml_tensor* hc_read(ggml_context* c, ggml_tensor* xn, ggml_tensor* down, ggml_tensor* up, ggml_tensor* injw,
                            ggml_tensor** inj, ggml_tensor* di, int HC, int E, int64_t n_tok, bool strided_ok, ggml_cgraph* gf = nullptr,
                            bool pre = false) {
    static const bool one = !(std::getenv("TIERLM_HC_ONE_MM") && !std::strcmp(std::getenv("TIERLM_HC_ONE_MM"), "0"));
    static const bool order = !(std::getenv("TIERLM_HC_MIX_ORDER") && !std::strcmp(std::getenv("TIERLM_HC_MIX_ORDER"), "0"));
    if (di && inj && one && (n_tok == 1 || strided_ok)) {
        const int64_t rank = di->ne[1] - HC;
        ggml_tensor* z = pre ? ggml_mul_mat(c, di, xn) : ggml_scale(c, ggml_mul_mat(c, di, xn), 1.0f / HC);   // [rank + HC, n_tok]
        ggml_tensor* d = ggml_view_2d(c, z, rank, n_tok, z->nb[1], 0);
        ggml_tensor* i = ggml_view_2d(c, z, HC, n_tok, z->nb[1], (size_t)rank * ggml_element_size(z));
        *inj = ggml_scale(c, ggml_sigmoid(c, i), 2.0f);                                            // [HC, n_tok]
        ggml_tensor* sd = ggml_silu(c, d);
        if (gf && order && n_tok == 1 && !pre) { ggml_build_forward_expand(gf, *inj); ggml_build_forward_expand(gf, sd); }
        return hc_mean(c, xn, ggml_mul_mat(c, up, sd), HC, E, n_tok, pre);                         // [E, n_tok]
    }
    if (di) hc_parts(c, di, HC, down, injw);                                // (down and inject in one tensor)
    ggml_tensor* dx = ggml_mul_mat(c, down, xn);
    ggml_tensor* s = hc_mean(c, xn, ggml_mul_mat(c, up, ggml_silu(c, pre ? dx : ggml_scale(c, dx, 1.0f / HC))), HC, E, n_tok, pre);
    if (inj) {
        ggml_tensor* ix = ggml_mul_mat(c, injw, xn);
        *inj = ggml_scale(c, ggml_sigmoid(c, pre ? ix : ggml_scale(c, ix, 1.0f / HC)), 2.0f);
    }
    return s;
}

// TIERLM_PROFILE=1: every 64 graphs of up to 8 tokens (replies, not prompts), prints where the time per graph
// went: preparing it, and per device the input copies and the work. Each split is waited for while this is on.
void Model::read_out(const ggml_tensor* t, std::vector<float>& v, size_t n) {
    static const bool pinned = !(std::getenv("TIERLM_PINNED_OUT") && !std::strcmp(std::getenv("TIERLM_PINNED_OUT"), "0"));
    const size_t bytes = n * sizeof(float);
    ggml_backend_buffer_t b = t->buffer ? t->buffer : t->view_src ? t->view_src->buffer : nullptr;
    if (pinned && b && !ggml_backend_buffer_is_host(b) && bytes <= ((size_t)16 << 20)) {   // (replies' steps; not prompt batches)
        ggml_backend_buffer_type_t hb = nullptr;
        if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b))) hb = ggml_backend_dev_host_buffer_type(dev);
        if (hb && (!out_pin_ || ggml_backend_buffer_get_size(out_pin_) < bytes || ggml_backend_buffer_get_type(out_pin_) != hb)) {
            if (out_pin_) ggml_backend_buffer_free(out_pin_);
            out_pin_ = ggml_backend_buft_alloc_buffer(hb, std::max(bytes, (size_t)hp_.n_vocab * sizeof(float)));
        }
        if (hb && out_pin_) {
            const float* p = (const float*)ggml_backend_buffer_get_base(out_pin_);
            ggml_backend_tensor_get(t, (void*)p, 0, bytes);
            v.assign(p, p + n);
            return;
        }
    }
    v.resize(n);
    ggml_backend_tensor_get(t, v.data(), 0, bytes);
}

void Model::profile_step(int n_tok, double prep_ms, double compute_ms, double out_ms, double build_ms, double alloc_ms) {
    if (n_tok > 8) {                                              // a prompt batch: its split times, one line
        double copy[16] = {}, work[16] = {}; int64_t splits[16] = {}, inputs[16] = {}, graphs = 0;
        ggml_backend_sched_profile(copy, work, splits, inputs, &graphs, true);
        if (n_tok > 64) {
            std::fprintf(stderr, "profile: %d-token batch:", n_tok);
            for (int b = 0; b < ggml_backend_sched_get_n_backends(sched_) && b < 16; ++b)
                if (splits[b]) std::fprintf(stderr, " %s copies %.0f ms, work %.0f ms (%lld splits);", ggml_backend_name(ggml_backend_sched_get_backend(sched_, b)),
                                            copy[b] / 1000, work[b] / 1000, (long long)splits[b]);
            std::fprintf(stderr, "\n");
        }
        prof_ = {};
        return;
    }
    prof_.graphs++; prof_.tokens += n_tok; prof_.prep += prep_ms; prof_.compute += compute_ms; prof_.out += out_ms;
    prof_.build += build_ms; prof_.alloc += alloc_ms;
    if (prof_.graphs < 64) return;
    double copy[16], work[16]; int64_t splits[16], inputs[16], graphs = 0;
    ggml_backend_sched_profile(copy, work, splits, inputs, &graphs, true);
    const double n = (double)prof_.graphs;
    std::fprintf(stderr, "profile: %d graphs, %.1f tokens each: %.2f ms each = prepare %.2f (build %.2f, place %.2f) + compute %.2f + read out %.2f\n",
                 prof_.graphs, prof_.tokens / n, (prof_.prep + prof_.compute + prof_.out) / n, prof_.prep / n, prof_.build / n,
                 prof_.alloc / n, prof_.compute / n, prof_.out / n);
    std::vector<ggml_backend_t> bs(gpus_.begin(), gpus_.end());
    bs.push_back(cpu_);
    double accounted = 0;
    for (size_t i = 0; i < bs.size() && i < 16; ++i)
        if (splits[i]) {
            std::fprintf(stderr, "profile:   %-10s %5.1f splits, %6.1f inputs: copy in %6.2f ms, work %6.2f ms per graph\n",
                         ggml_backend_name(bs[i]), splits[i] / n, inputs[i] / n, copy[i] / 1000.0 / n, work[i] / 1000.0 / n);
            accounted += (copy[i] + work[i]) / 1000.0 / n;
        }
    // what's left of the compute time: starting each split, waiting for it, switching devices
    std::fprintf(stderr, "profile:   between splits (starting, waiting, switching) %.2f ms per graph; CPU threads %d\n",
                 std::max(0.0, prof_.compute / n - accounted), n_threads_last_);
    if (mb_worker_) {                                            // (0.9.13) the MoE mailbox's CPU worker
        const MoeWorker::Stats w = mb_worker_->take_stats();
        if (w.jobs > 0)
            std::fprintf(stderr, "profile:   MoE worker: computing %.2f ms, waiting for the GPU %.2f ms per graph; %.1f layers a graph, %.1f with nothing in RAM\n",
                         w.busy_ms / n, w.wait_ms / n, w.jobs / n, w.empty / n);
    }
    prof_ = {};
}

Model::Graph Model::build(int n_tok, int n_kv_end, bool want_routing, int n_logits, bool want_hidden, int snapshots,
                          const std::vector<SeqGroup>* groups, std::vector<uint8_t>* mem) {
    const Hparams& hp = hp_;
    const int n_kv = kv_span(n_kv_end), n_past = n_kv_end - n_tok;   // (attn_block takes the span as n_past + n_tok)
    const SeqGroup one{0, n_tok};
    const std::vector<SeqGroup> single(1, one);
    const std::vector<SeqGroup>& grp = groups ? *groups : single;
    const int hd = hp.head_dim;

    if (!mem) drop_reuse();                                        // (its memory is about to be built over)
    Graph g;
    std::vector<uint8_t>& gm = mem ? *mem : graph_mem(n_tok == 1 ? 0 : 1, n_tok);
    ggml_init_params ip{ gm.size(), gm.data(), /*no_alloc=*/true };
    ggml_context* c = g.ctx = ggml_init(ip);
    g.n_tok = n_tok;
    g.mb_ok = mb_on_ && mb_worker_ && n_tok <= mb_max_tok_ && !hot_only_;   // (see ffn_block: the mailbox)
    g.gf = ggml_new_graph_custom(c, graph_size_, false);

    g.inp = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);
    ggml_set_input(g.inp);
    g.mrope = build_mrope_;
    g.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, g.mrope ? 4 * n_tok : n_tok);
    ggml_set_input(g.pos);
    if (build_images_) {
        g.img = ggml_new_tensor_2d(c, GGML_TYPE_F32, hp.n_embd, n_tok);  ggml_set_input(g.img);
        g.keep = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n_tok);         ggml_set_input(g.keep);
    }
    g.cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);
    ggml_set_input(g.cells);
    if (hp.mamba) { g.zero_id = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1); ggml_set_input(g.zero_id); }
    // Mask (0 = visible, -inf = not): each token sees its own conversation's earlier positions (and itself).
    g.mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv, n_tok);
    ggml_set_input(g.mask);
    if (kv_chunk_any() && kv_chunk_rows(n_tok, n_kv) > 0 && n_kv > kv_chunk_rows(n_tok, n_kv)) {
        g.mask_piece_rows = kv_chunk_rows(n_tok, n_kv);
        for (int r0 = 0; r0 < n_kv; r0 += g.mask_piece_rows) {
            ggml_tensor* mp = ggml_new_tensor_2d(c, GGML_TYPE_F16, std::min(g.mask_piece_rows, n_kv - r0), n_tok);
            ggml_set_input(mp);
            g.mask_pieces.push_back(mp);
        }
    }
    if (hp.n_swa > 0) {                                                    // the same, limited to the last n_swa tokens
        // (rings: over the rings' slots in use, see swa_R_, with each token's slot as an input)
        const int n_kv_swa = swa_R_ ? (swa_kv_build_ > 0 ? swa_kv_build_ : swa_R_ * n_seq_max()) : n_kv;
        g.mask_swa = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv_swa, n_tok);
        ggml_set_input(g.mask_swa);
        if (swa_R_) { g.cells_swa = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok); ggml_set_input(g.cells_swa); }
    }
    if (!hp.rope_ff.empty()) {
        g.rope_ff = ggml_new_tensor_1d(c, GGML_TYPE_F32, (int64_t)hp.rope_ff.size());
        ggml_set_input(g.rope_ff);
    }
    if (hp.ink) {                                                          // Inkling 2: see fill_ink_inputs
        g.ink_tau = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, 1, n_tok);       ggml_set_input(g.ink_tau);
        g.ink_rel = ggml_new_tensor_2d(c, GGML_TYPE_I32, n_kv, n_tok);       ggml_set_input(g.ink_rel);
        g.ink_rel_swa = ggml_new_tensor_2d(c, GGML_TYPE_I32, g.mask_swa->ne[0], n_tok);   ggml_set_input(g.ink_rel_swa);
    }
    if (ple_embd_) {                                                       // Flash-Next: the n-gram rows of every token
        g.ngram = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)hp.ngram.heads() * n_tok);
        ggml_set_input(g.ngram);
    }
    if (qsa_long_ && qsa_gpu_) {                                           // QSA's masks on the GPU (see qsa_mask_gpu)
        const int R = qsa_[0].ratio;
        const int nc = (n_tok + R - 1) / R + 1;                            // the blocks a step of n_tok can touch
        g.qsa_nbt  = n_kv / R;
        g.qsa_crow = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)nc * R); ggml_set_input(g.qsa_crow);
        g.qsa_clast = ggml_new_tensor_1d(c, GGML_TYPE_I32, nc);            ggml_set_input(g.qsa_clast);
        g.qsa_cpos = ggml_new_tensor_1d(c, GGML_TYPE_I32, nc);             ggml_set_input(g.qsa_cpos);
        g.qsa_nb   = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n_tok);       ggml_set_input(g.qsa_nb);
    }

    ggml_tensor* x = ggml_get_rows(c, tok_embd_, g.inp);                   // [n_embd, n_tok]
    if (hp.embd_scale > 0) x = ggml_scale(c, x, hp.embd_scale);           // (Gemma)
    if (tok_norm_) x = ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), tok_norm_);   // (Inkling 2: the embedding normed)
    // Gemma 4 E2B/E4B: per-layer inputs [ple, n_layer, n_tok]: each token's own rows of a table (scaled by sqrt(ple)),
    // plus a projection of the (scaled) embedding (by 1/sqrt(width), then normed), the two added and scaled by 1/sqrt(2)
    ggml_tensor* g4_pl = nullptr;
    if (g4_ple_tok_) {
        const int P = hp.g4_ple, NL = hp.n_layer;
        ggml_tensor* pe = ggml_scale(c, ggml_get_rows(c, g4_ple_tok_, g.inp), std::sqrt((float)P));     // [P NL, n]
        ggml_tensor* pr = ggml_scale(c, ggml_mul_mat(c, g4_ple_proj_, x), 1.0f / std::sqrt((float)hp.n_embd));
        pr = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, pr, P, NL, n_tok), hp.rms_eps), g4_ple_norm_);
        g4_pl = ggml_scale(c, ggml_add(c, pr, ggml_reshape_3d(c, pe, P, NL, n_tok)), 1.0f / std::sqrt(2.0f));
    }
    if (g.img) x = ggml_add(c, ggml_mul(c, x, g.keep), g.img);             // images' words in place of their tokens
    // ---- Flash-Next's hyper-connections (Hugging Face's Qwen4ExpTextGatedResidual) ----
    // The residual stream is HC copies of the width, [HC * E, n_tok], starting as HC copies of the embedding. Before
    // each block, the copies are normed one by one (hc_norm), low-rank mixing weights are made from all of them,
    // sigmoid(up(silu(down(normed) / HC))), and the block's input is the mean over the copies of weights x normed.
    // The block's output is added back to every copy, times 2 sigmoid(inject(normed) / HC) for that copy.
    const int HC = hp.hc, E = hp.n_embd;
    // TIERLM_TRACE=1 (debugging): name some of each layer's results so step() prints a summary of each one
    static const bool trace = std::getenv("TIERLM_TRACE") != nullptr;
    auto tr = [&](ggml_tensor* t, const char* what, int layer) {
        if (trace && t) ggml_format_name(t, "tr:%s-%d", what, layer);
        return t;
    };
    auto gnorm = [&](ggml_tensor* t, ggml_tensor* w, int64_t T) {          // RMS norm over each copy, times w
        return hc_norm(c, g.gf, t, w, E, HC, T, hp.rms_eps);
    };
    auto hc_mix = [&](ggml_tensor* X, ggml_tensor* nw, ggml_tensor* down, ggml_tensor* up, ggml_tensor* injw, ggml_tensor** inj,
                      ggml_tensor* di = nullptr) {
        return hc_read(c, gnorm(X, nw, n_tok), down, up, injw, inj, di, HC, E, n_tok, strided_views_ok(), g.gf, hc_pre_);   // [E, n_tok]
    };
    auto hc_add = [&](ggml_tensor* X, ggml_tensor* y, ggml_tensor* inj) { return hc_inject(c, X, y, inj, HC, E, n_tok); };
    // ---- Flash-Next's per-layer embedding (Hugging Face's Qwen4ExpTextPLELayer) ----
    // The token's n-gram rows (heads x ple_dim numbers) give one value for the width and a key for every copy;
    // each copy's normed activations gate the value: g = sum(key x query) / sqrt(E), sign(g) sqrt(|g|), sigmoid.
    // The gated values, normed, go through a dilated causal convolution (taps ngram_size apart) with silu, added
    // to the gated values. The convolution's last inputs are kept per conversation (Layer::ple_states).
    auto ple = [&](const Layer& L, ggml_tensor* X) -> ggml_tensor* {
        const int NH = hp.ngram.heads(), D = hp.ple_dim, K = hp.ple_kernel, DIL = hp.ngram.ngram, SL = hp.ple_state_len();
        const int64_t C = (int64_t)HC * E;
        ggml_tensor* emb = ggml_get_rows(c, ple_embd_, g.ngram);
        if (ple_embd_scale_ != 1.0f) emb = ggml_scale(c, emb, ple_embd_scale_);          // (FP8 tables: see ple_embd_scale_)
        emb = ggml_reshape_2d(c, emb, (int64_t)D * NH, n_tok);
        ggml_tensor* key = gnorm(ggml_mul_mat(c, L.ple_key, emb), L.ple_norm_key, n_tok);   // [C, n_tok]
        ggml_tensor* val = ggml_mul_mat(c, L.ple_value, emb);                               // [E, n_tok]
        ggml_tensor* qry = gnorm(X, L.ple_norm_query, n_tok);
        ggml_tensor* gt = ggml_sum_rows(c, ggml_reshape_3d(c, ggml_mul(c, key, qry), E, HC, n_tok));   // [1, HC, n_tok]
        gt = ggml_scale(c, gt, 1.0f / std::sqrt((float)E));
        gt = ggml_mul(c, ggml_sgn(c, gt), ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, gt), 1e-6f, 3.0e38f)));
        ggml_tensor* gv = ggml_mul(c, ggml_repeat_4d(c, ggml_reshape_3d(c, val, E, 1, n_tok), E, HC, n_tok, 1), ggml_sigmoid(c, gt));
        gv = ggml_reshape_2d(c, gv, C, n_tok);                                               // [C, n_tok]
        ggml_tensor* gvn = gnorm(gv, L.ple_norm_conv, n_tok);
        // the taps, one [C, 1] each (channel c's taps are K numbers in a row: turned once, [C, K], and tap k is its
        // k-th column)
        std::vector<ggml_tensor*> w(K);
        {
            ggml_tensor* all = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, L.ple_conv, K, C)));
            if (all->type != GGML_TYPE_F32) all = ggml_cast(c, all, GGML_TYPE_F32);
            for (int k = 0; k < K; ++k) w[k] = ggml_view_2d(c, all, C, 1, all->nb[1], (size_t)k * all->nb[1]);
        }
        ggml_tensor* co = nullptr;
        for (int gi = 0, t0 = 0; gi < (int)grp.size(); t0 += grp[gi].n, ++gi) {
            const int n = grp[gi].n;
            ggml_tensor* st = L.ple_states[grp[gi].seq];                                     // [C, SL]
            ggml_tensor* cur = n == n_tok ? gvn : ggml_view_2d(c, gvn, C, n, gvn->nb[1], (size_t)t0 * gvn->nb[1]);
            ggml_tensor* xc = ggml_concat(c, st, cur, 1);                                    // [C, SL + n]
            ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_2d(c, xc, C, SL, xc->nb[1], (size_t)n * xc->nb[1]), st));
            if (snapshots > 1) {
                // For dropping the last d tokens: the inputs kept as they were before them (as DeltaNet's rollback).
                auto& rb = g.ple_rollback[(int)(&L - layers_.data())];
                rb.assign(std::min(snapshots, n), nullptr);
                for (int d = 1; d < (int)rb.size(); ++d) {
                    rb[d] = ggml_cont(c, ggml_view_2d(c, xc, C, SL, xc->nb[1], (size_t)(n - d) * xc->nb[1]));
                    ggml_set_output(rb[d]);
                    ggml_build_forward_expand(g.gf, rb[d]);
                }
            }
            ggml_tensor* sum = nullptr;
            for (int k = 0; k < K; ++k) {
                ggml_tensor* tap = ggml_mul(c, ggml_view_2d(c, xc, C, n, xc->nb[1], (size_t)k * DIL * xc->nb[1]), w[k]);
                sum = sum ? ggml_add(c, sum, tap) : tap;
            }
            sum = ggml_silu(c, sum);
            co = co ? ggml_concat(c, co, sum, 1) : sum;
        }
        return ggml_add(c, gv, co);
    };
    if (HC) x = ggml_reshape_2d(c, ggml_repeat_4d(c, ggml_reshape_3d(c, x, E, 1, n_tok), E, HC, n_tok, 1), (int64_t)E * HC, n_tok);
    // Remember which layer created each tensor, so a layer split can keep RAM layers wholly on the CPU.
    ggml_tensor* mark = nullptr;
    auto tag = [&](int layer) {
        for (ggml_tensor* t = mark ? ggml_get_next_tensor(c, mark) : ggml_get_first_tensor(c); t; t = ggml_get_next_tensor(c, t)) {
            if (layer >= 0 && pin_layers_) g.owner.push_back({t, layer});
            mark = t;
        }
    };
    if (hp.ink) x = ink_layers(c, g, x, n_tok, n_kv, grp, snapshots, want_routing, tag);
    // The layers in the order they run: once each, or a loop's layers [loop_lo, loop_hi) once a pass (each later pass
    // with its own caches: loop_slot; guessing ahead may run fewer passes, see set_loop_draft). (layer, pass)
    std::vector<std::pair<int, int>> visits;
    if (!hp.ink) {
        const int NL = (int)layers_.size(), passes = hp.looped() ? (loop_draft_ > 0 ? loop_draft_ : hp.loop_passes) : 1;
        const int lo = hp.looped() ? hp.loop_lo : NL, hi = hp.looped() ? hp.loop_hi : NL;
        for (int li = 0; li < lo; ++li) visits.push_back({li, 0});
        for (int p = 0; p < passes; ++p) for (int li = lo; li < hi; ++li) visits.push_back({li, p});
        for (int li = hi; li < NL; ++li) visits.push_back({li, 0});
    }
    // ---- SenseNova-Loop's mHC (see Hparams::mhc), as its Hugging Face code computes it ----
    // The streams are [E, MS, n] (stream s's numbers at s E). A router reads them all, normed together (eps 1e-6, no
    // weight): pre (MS), post (MS), and the mixing matrix's logits (MS x MS, row r = the stream written, column c =
    // the stream read), plus the bias. The block's input is the streams weighted by sigmoid(pre); after the block the
    // streams become mix x streams + 2 sigmoid(post) x the block's output. The mixing matrix: softmax over c, then
    // normalised over r, then (c, r) again, mhc_iters times in all: ggml's dsv4_hc_comb does exactly that with its
    // "dst" as c and "src" as r (its logits are laid out as ours, dst + hc src), so its result is turned for hc_post.
    const int MS = hp.mhc;
    ggml_tensor* mhc_one = nullptr;
    if (MS && !hp.mhc_fixed) {
        mhc_one = ggml_new_tensor_1d(c, GGML_TYPE_F32, 3); ggml_set_input(mhc_one);
        g.in_f32.push_back({mhc_one, std::vector<float>(3, 1.0f)});
    }
    auto mhc_in = [&](ggml_tensor* X, ggml_tensor* w, ggml_tensor* bias, ggml_tensor** post, ggml_tensor** comb) {
        ggml_tensor* raw = ggml_mul_mat(c, w, ggml_rms_norm(c, X, 1e-6f));               // [2 MS (+ MS^2), n]
        ggml_tensor* lg = ggml_add(c, raw, bias);
        auto rows = [&](int from) { return ggml_view_2d(c, lg, MS, n_tok, lg->nb[1], (size_t)from * ggml_element_size(lg)); };
        ggml_tensor* pre = ggml_sigmoid(c, rows(0));
        *post = ggml_scale(c, ggml_sigmoid(c, rows(MS)), 2.0f);
        *comb = nullptr;
        if (!hp.mhc_fixed) {
            ggml_tensor* m = ggml_dsv4_hc_comb(c, raw, mhc_one, bias, 0.0f, hp.mhc_iters);   // [c, r, n]
            *comb = ggml_cont(c, ggml_permute(c, m, 1, 0, 2, 3));                            // [r, c, n]: hc_post's [dst, src]
        }
        ggml_tensor* in = ggml_dsv4_hc_pre(c, ggml_reshape_3d(c, X, E, MS, n_tok), pre);    // [E, n]
        return hp.mhc_pre_scale != 1.0f ? ggml_scale(c, in, hp.mhc_pre_scale) : in;
    };
    auto mhc_out = [&](ggml_tensor* X, ggml_tensor* y, ggml_tensor* post, ggml_tensor* comb) {
        return ggml_reshape_2d(c, ggml_dsv4_hc_post(c, whole(c, y), ggml_reshape_3d(c, X, E, MS, n_tok), post, comb),
                               (int64_t)E * MS, n_tok);
    };
    // ---- NemoChonk (see Hparams::nemochonk) ----
    // The streams are [E, NS, n] (stream s's numbers at s E). A read: sum over s of read[s] x_s (then the part's RMS
    // norm); a write: x_s = x_s keep[s] + y write[s], keep being the retention matrix's diagonal.
    const int NS = hp.nc_streams;
    auto nc_read = [&](ggml_tensor* X, ggml_tensor* r) {
        ggml_tensor* m = ggml_mul(c, ggml_reshape_3d(c, X, E, NS, n_tok), ggml_reshape_3d(c, r, 1, NS, 1));
        ggml_tensor* sum = nullptr;
        for (int k = 0; k < NS; ++k) {
            ggml_tensor* v = ggml_view_2d(c, m, E, n_tok, m->nb[2], (size_t)k * m->nb[1]);
            sum = sum ? ggml_add(c, sum, v) : v;
        }
        return sum;                                                          // [E, n]
    };
    auto nc_write = [&](ggml_tensor* X, ggml_tensor* y, ggml_tensor* w, ggml_tensor* mix) {
        ggml_tensor* keep = ggml_reshape_3d(c, ggml_cont(c, ggml_view_2d(c, mix, 1, NS, (size_t)(NS + 1) * mix->nb[0], 0)), 1, NS, 1);
        ggml_tensor* yw = ggml_mul(c, ggml_repeat_4d(c, ggml_reshape_3d(c, whole(c, y), E, 1, n_tok), E, NS, n_tok, 1),
                                   ggml_reshape_3d(c, w, 1, NS, 1));
        return ggml_reshape_2d(c, ggml_add(c, ggml_mul(c, ggml_reshape_3d(c, X, E, NS, n_tok), keep), yw), (int64_t)E * NS, n_tok);
    };
    // GDP: Gated DeltaNet whose token is gdp_updates steps of the delta rule, each with its own key, value and strength,
    // the decay on the first only and the query read after the last; run as ggml's delta net over U steps a token (the
    // query zero but on the last, the decay zero but on the first). The values are padded to the keys' width (the
    // padded part of the memory stays zero); the output is the real part.
    auto nc_gdp = [&](const Layer& L, ggml_tensor* h, int li, int rk) -> ggml_tensor* {
        const int S = hp.ssm_state, Hh = hp.ssm_v_heads, U = hp.gdp_updates, Dv = hp.gdp_vdim, CD = hp.ssm_conv_dim(), KC = hp.ssm_conv;
        ggml_tensor* qkv = ggml_concat(c, ggml_concat(c, ggml_mul_mat(c, L.wq, h), ggml_mul_mat(c, L.wk, h), 0), ggml_mul_mat(c, L.wv, h), 0);
        ggml_tensor* z    = ggml_mul_mat(c, L.wgate, h);                     // [Dv Hh, n]
        ggml_tensor* b_in = ggml_mul_mat(c, L.ssm_beta, h);                  // [Hh U, n]: update by update
        ggml_tensor* a_in = ggml_mul_mat(c, L.ssm_alpha, h);                 // [Hh, n]
        const int K_op = snapshots > 1 ? U * (snapshots - 1) + 1 : 1;       // (memory kept per step: U a token)
        auto l2 = [&](ggml_tensor* t) { return ggml_scale(c, ggml_rms_norm(c, t, 1e-6f / S), 1.0f / std::sqrt((float)S)); };
        auto run = [&](int sq, int t0, int n) -> ggml_tensor* {
            const bool all = n == n_tok;
            auto cols = [&](ggml_tensor* t) { return all ? t : ggml_view_2d(c, t, t->ne[0], n, t->nb[1], (size_t)t0 * t->nb[1]); };
            ggml_tensor* conv_state = L.conv_states[sq];
            ggml_tensor* ssm_state  = L.ssm_states[sq];
            ggml_tensor* cs  = ggml_reshape_3d(c, conv_state, KC - 1, CD, 1);
            ggml_tensor* q_in = all ? qkv : ggml_cont(c, cols(qkv));
            ggml_tensor* cin = ggml_concat(c, cs, ggml_transpose(c, ggml_reshape_3d(c, q_in, CD, n, 1)), 0);
            ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_3d(c, cin, KC - 1, CD, 1, cin->nb[1], cin->nb[2],
                                                                     (size_t)n * ggml_element_size(cin)), cs));
            ggml_tensor* co = ggml_silu(c, ggml_ssm_conv(c, cin, L.ssm_conv1d));   // [CD, n, 1]
            const size_t es = ggml_element_size(co), rs = co->nb[1];
            ggml_tensor* qh = l2(ggml_view_3d(c, co, S, Hh, n, S * es, rs, 0));                         // [S, Hh, n]
            ggml_tensor* kh = ggml_cont(c, ggml_view_4d(c, co, S, Hh, U, n, S * es, (size_t)S * Hh * es, rs, (size_t)S * Hh * es));
            kh = l2(ggml_reshape_3d(c, kh, S, Hh, (int64_t)U * n));                                     // step u + U t
            ggml_tensor* vh = ggml_cont(c, ggml_view_4d(c, co, Dv, Hh, U, n, Dv * es, (size_t)Dv * Hh * es, rs,
                                                        (size_t)S * Hh * (1 + U) * es));
            if (Dv < S) vh = ggml_pad(c, vh, S - Dv, 0, 0, 0);
            vh = ggml_reshape_3d(c, vh, S, Hh, (int64_t)U * n);
            ggml_tensor* qx = ggml_reshape_3d(c, ggml_pad_ext(c, ggml_reshape_4d(c, qh, S, Hh, 1, n), 0, 0, 0, 0, U - 1, 0, 0, 0), S, Hh, (int64_t)U * n);
            ggml_tensor* dec = ggml_mul(c, ggml_softplus(c, ggml_add(c, cols(a_in), L.ssm_dt)), L.ssm_a);  // [Hh, n] log decays
            dec = ggml_reshape_4d(c, ggml_pad_ext(c, ggml_reshape_4d(c, dec, 1, Hh, 1, n), 0, 0, 0, 0, 0, U - 1, 0, 0), 1, Hh, (int64_t)U * n, 1);
            ggml_tensor* beta = ggml_reshape_4d(c, ggml_sigmoid(c, ggml_cont(c, cols(b_in))), 1, Hh, (int64_t)U * n, 1);
            tr(co, "gdp_conv", li); tr(dec, "gdp_decay", li);
            ggml_tensor* st  = ggml_reshape_4d(c, ssm_state, S, S, Hh, 1);
            ggml_tensor* res = ggml_gated_delta_net(c, qx, kh, vh, dec, beta, st, K_op);
            const int64_t steps = (int64_t)U * n;
            ggml_tensor* out = ggml_view_3d(c, res, Dv, Hh, n, (size_t)S * 4, (size_t)S * Hh * U * 4, (size_t)(U - 1) * S * Hh * 4);
            ggml_tensor* ns  = ggml_view_1d(c, res, (int64_t)S * S * Hh, (size_t)S * Hh * steps * 4);
            ggml_build_forward_expand(g.gf, ggml_cpy(c, ns, ggml_view_1d(c, ssm_state, (int64_t)S * S * Hh, 0)));
            if (snapshots > 1) {                                             // (see the DeltaNet layers: a token back is U steps)
                ggml_set_output(res);
                auto& rb = g.rollback[rk];
                rb.resize(std::min(snapshots, n));
                for (int d = 1; d < (int)rb.size(); ++d) {
                    rb[d].first = ggml_view_3d(c, res, S, S, Hh, (size_t)S * 4, (size_t)S * S * 4,
                                               ((size_t)S * Hh * steps + (size_t)U * d * S * S * Hh) * 4);
                    rb[d].second = ggml_cont(c, ggml_view_3d(c, cin, KC - 1, CD, 1, cin->nb[1], cin->nb[2], (size_t)(n - d) * ggml_element_size(cin)));
                    ggml_set_output(rb[d].second);
                    ggml_build_forward_expand(g.gf, rb[d].first);
                    ggml_build_forward_expand(g.gf, rb[d].second);
                }
            }
            // the gated norm, gate first: rms_norm(out silu(z)) w, per head
            ggml_tensor* z_in = ggml_reshape_3d(c, all ? z : ggml_cont(c, cols(z)), Dv, Hh, n);
            ggml_tensor* on = ggml_mul(c, ggml_rms_norm(c, ggml_mul(c, ggml_cont(c, out), ggml_silu(c, z_in)), hp.rms_eps),
                                       ggml_reshape_2d(c, L.ssm_norm, Dv, Hh));
            return ggml_reshape_2d(c, on, (int64_t)Dv * Hh, n);
        };
        ggml_tensor* on = nullptr;
        for (int gi = 0, t0 = 0; gi < (int)grp.size(); t0 += grp[gi].n, ++gi) {
            ggml_tensor* part = run(grp[gi].seq, t0, grp[gi].n);
            on = on ? ggml_concat(c, on, part, 1) : part;
        }
        return ggml_mul_mat(c, L.ssm_out, on);
    };
    auto nc_block = [&](const Layer& L, int li, int rk) {
        if (li == 0) x = ggml_reshape_2d(c, ggml_repeat_4d(c, ggml_reshape_3d(c, x, E, 1, n_tok), E, NS, n_tok, 1), (int64_t)E * NS, n_tok);
        auto normed = [&](ggml_tensor* t, ggml_tensor* w) { return ggml_mul(c, ggml_rms_norm(c, t, hp.rms_eps), w); };
        ggml_tensor* h = normed(nc_read(x, L.nc_ra), L.attn_norm);
        ggml_tensor* sh = L.nc_rm ? normed(nc_read(x, L.nc_rm), L.nc_short_norm) : nullptr;   // the experts' read: before the mixer
        ggml_tensor* mo = L.recurrent ? nc_gdp(L, h, li, rk) : attn_nc(c, g, L, h, n_tok, n_past);
        x = nc_write(x, tr(mo, "attn_out", li), L.nc_wa, L.nc_ma);
        if (L.nc_rf) {
            ggml_tensor* fh = normed(nc_read(x, L.nc_rf), L.ffn_norm);
            ggml_tensor* fo = sh ? ffn_block(c, g, L, sh, n_tok, want_routing, nullptr, fh) : ffn_block(c, g, L, fh, n_tok, want_routing);
            x = nc_write(x, tr(fo, "ffn_out", li), L.nc_wf, L.nc_mf);
        }
        if (li == hp.n_layer - 1) x = nc_read(x, nc_head_read_);           // out of the streams (output_norm follows)
    };
    int prev_li = -1;
    // A DFlash drafter's taps: the attention input of the layers it reads (after the hyper-connection read)
    std::vector<ggml_tensor*> dtaps(want_hidden && dfl_ ? dfl_->cf.taps.size() : 0, nullptr);
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        const int li = visits[vi].first, pass = visits[vi].second;
        tag(prev_li);
        prev_li = li;
        const Layer& L = pass ? loop_slot(li, pass) : layers_[li];
        // (a later pass's DeltaNet undo points: after the layers', see accept)
        const int rk = pass ? hp.n_layer + (pass - 1) * hp.loop_n() + li - hp.loop_lo : li;
        if (hp.nemochonk) { nc_block(L, li, rk); continue; }
        const bool mhc = MS && li >= hp.mhc_lo && li < hp.mhc_hi;
        ggml_tensor *m_post = nullptr, *m_comb = nullptr;
        if (mhc && li == hp.mhc_lo)                                          // into the streams: MS copies
            x = ggml_reshape_2d(c, ggml_repeat_4d(c, ggml_reshape_3d(c, x, E, 1, n_tok), E, MS, n_tok, 1), (int64_t)E * MS, n_tok);
        // ---- attention ----
        ggml_tensor* inj = nullptr;                                          // (Flash-Next: each copy's share)
        if (li == 0) tr(x, "in", -1);
        if (HC && L.ple_key) x = ggml_add(c, x, tr(ple(L, x), "ple", li));
        ggml_tensor* h = HC ? hc_mix(x, L.hc_a_norm, L.hc_a_down, L.hc_a_up, L.hc_a_inj, &inj, L.hc_a_di)
                       : mhc ? ggml_mul(c, ggml_rms_norm(c, mhc_in(x, L.mhc_a_w, L.mhc_a_b, &m_post, &m_comb), hp.rms_eps), L.attn_norm)
                            : ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.attn_norm);
        tr(h, "mix_attn", li); tr(inj, "inj_attn", li);
        if (!dtaps.empty() && pass == 0 && li < (int)dfl_->tap_slot.size() && dfl_->tap_slot[li] >= 0) dtaps[dfl_->tap_slot[li]] = h;
        auto add_back = [&](ggml_tensor* d) { x = HC ? hc_add(x, d, inj) : mhc ? mhc_out(x, d, m_post, m_comb) : ggml_add(c, x, d); };
        if (hp.mamba && L.kind == Hparams::kMamba) {
            // ---- Mamba-2 (Nemotron's running memory) ----
            // One projection gives, per token: z (the output gate), x with B and C (through a short causal
            // convolution and silu), and dt (a step size per head). Each head keeps a state [head width, m_state]:
            //   state = state * exp(dt * A) + dt * x (outer) B,   y = state . C + D * x
            // with dt = softplus(dt + bias), A < 0 per head, and each group's B and C shared by its heads. Then
            // y * silu(z), normed group by group, and back to the model's width.
            const int DI = hp.m_inner, MH = hp.m_heads, DS = hp.m_state, MG = hp.m_groups, KC = hp.ssm_conv;
            const int HDM = DI / MH, CC = hp.ssm_conv_dim();
            ggml_tensor* zx = ggml_mul_mat(c, L.ssm_in, h);                       // [2 DI + 2 MG DS + MH, n_tok]
            if (L.ssm_in_s) zx = ggml_mul(c, zx, L.ssm_in_s);                     // (4-bit files: a scale beside the weights)
            const size_t ez = ggml_element_size(zx);
            auto run = [&](int sq, int t0, int n) -> ggml_tensor* {
                auto rows = [&](int64_t w, int64_t off) {                         // rows [off, off + w) of this conversation's tokens
                    return ggml_cont(c, ggml_view_2d(c, zx, w, n, zx->nb[1], (size_t)t0 * zx->nb[1] + (size_t)off * ez));
                };
                ggml_tensor* conv_state = L.conv_states[sq];
                ggml_tensor* ssm_state  = L.ssm_states[sq];
                ggml_tensor* z = rows(DI, 0);
                // Causal convolution over the last KC inputs: [the KC-1 saved from before | this batch]
                ggml_tensor* cs  = ggml_reshape_3d(c, conv_state, KC - 1, CC, 1);
                ggml_tensor* cin = ggml_concat(c, cs, ggml_transpose(c, ggml_reshape_3d(c, rows(CC, DI), CC, n, 1)), 0);
                ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_3d(c, cin, KC - 1, CC, 1, cin->nb[1], cin->nb[2],
                                                                         (size_t)n * ggml_element_size(cin)), cs));
                ggml_tensor* co = ggml_ssm_conv(c, cin, L.ssm_conv1d);            // [CC, n, 1]
                if (L.ssm_conv_b) co = ggml_add(c, co, L.ssm_conv_b);
                co = ggml_silu(c, co);
                const size_t es = ggml_element_size(co), rs = co->nb[1];
                ggml_tensor* xh = ggml_view_4d(c, co, HDM, MH, n, 1, HDM * es, rs, rs * n, 0);
                ggml_tensor* B  = ggml_view_4d(c, co, DS, MG, n, 1, DS * es, rs, rs * n, (size_t)DI * es);
                ggml_tensor* C  = ggml_view_4d(c, co, DS, MG, n, 1, DS * es, rs, rs * n, (size_t)(DI + MG * DS) * es);
                ggml_tensor* dtb = ggml_add(c, rows(MH, DI + CC), L.ssm_dt);     // [MH, n]: before the softplus
                ggml_tensor* y = nullptr;
                std::vector<ggml_tensor*> back;                                   // the state as it was d tokens back (d >= 1)
                // ggml's scan runs on the CPU and on CUDA (where it also keeps the undo points of a check of guesses:
                // 139 tok/s on an RTX 5090 against 114 written out). Vulkan's scan doesn't keep undo points, so on a
                // GPU other than CUDA a check of guesses has the recurrence written out with ordinary operations,
                // token by token, which keeps the states between the tokens.
                static const int unroll_env = [] { const char* e = std::getenv("TIERLM_MAMBA_UNROLL"); return e ? std::atoi(e) : -1; }();
                const int dev = li < (int)layer_dev_.size() ? layer_dev_[li] : -1;
                const bool cuda_dev = dev >= 0 && dev < (int)gpus_.size() &&
                                      cuda_like(ggml_backend_dev_name(ggml_backend_get_device(gpus_[dev])));
                const bool unroll = unroll_env >= 0 ? n <= unroll_env : snapshots > 1 && dev >= 0 && !cuda_dev;
                if (unroll) {
                    const int R = MH / MG;
                    ggml_tensor* dts = ggml_softplus(c, dtb);                                           // [MH, n]
                    ggml_tensor* dA  = ggml_exp(c, ggml_mul(c, dts, ggml_reshape_2d(c, L.ssm_a, MH, 1)));
                    ggml_tensor* xdt = ggml_mul(c, ggml_reshape_3d(c, ggml_cont(c, xh), HDM, MH, n), ggml_reshape_3d(c, dts, 1, MH, n));
                    auto heads = [&](ggml_tensor* t) {                             // each group's B or C for its R heads in a row
                        t = ggml_repeat_4d(c, ggml_reshape_4d(c, ggml_cont(c, t), DS, 1, MG, n), DS, R, MG, n);
                        return ggml_reshape_3d(c, t, DS, MH, n);
                    };
                    ggml_tensor *Bh = heads(B), *Ch = heads(C);
                    ggml_tensor* S = ssm_state;                                                          // [DS, HDM, MH]
                    std::vector<ggml_tensor*> states;
                    for (int t = 0; t < n; ++t) {
                        auto col = [&](ggml_tensor* a, int64_t d0, int64_t d1, int64_t d2) {             // token t of [.., .., n]
                            const size_t per = (size_t)(ggml_nelements(a) / n) * ggml_element_size(a);
                            return ggml_reshape_3d(c, ggml_view_1d(c, a, ggml_nelements(a) / n, (size_t)t * per), d0, d1, d2);
                        };
                        ggml_tensor* outer = ggml_mul(c, ggml_repeat_4d(c, col(Bh, DS, 1, MH), DS, HDM, MH, 1), col(xdt, 1, HDM, MH));
                        S = ggml_add(c, ggml_mul(c, S, col(dA, 1, 1, MH)), outer);
                        states.push_back(S);
                        ggml_tensor* yt = ggml_reshape_2d(c, ggml_sum_rows(c, ggml_mul(c, S, col(Ch, DS, 1, MH))), DI, 1);
                        y = y ? ggml_concat(c, y, yt, 1) : yt;                                           // [DI, t + 1]
                    }
                    y = ggml_reshape_4d(c, y, HDM, MH, n, 1);
                    ggml_build_forward_expand(g.gf, ggml_cpy(c, S, ssm_state));
                    for (int d = 1; d < std::min(snapshots, n); ++d) back.push_back(ggml_cont(c, states[n - 1 - d]));
                } else {
                    ggml_tensor* st = ggml_reshape_4d(c, ssm_state, DS, HDM, MH, 1);
                    // Outputs [HDM, MH, n], then the new state. With snapshots > 1 the scan also keeps the state as it
                    // was 1, 2, ... tokens back, so a speculative check can be undone for the tokens that weren't accepted.
                    ggml_tensor* res = ggml_ssm_scan(c, st, xh, ggml_reshape_3d(c, dtb, MH, n, 1), L.ssm_a, B, C, g.zero_id,
                                                     std::max(1, std::min(snapshots, n)));       // (the scan does the softplus)
                    const size_t y_bytes = (size_t)DI * n * 4, st_bytes = (size_t)DS * DI * 4;
                    y = ggml_view_4d(c, res, HDM, MH, n, 1, (size_t)HDM * 4, (size_t)DI * 4, y_bytes, 0);
                    ggml_tensor* ns = ggml_view_1d(c, res, (int64_t)DS * DI, y_bytes);
                    ggml_build_forward_expand(g.gf, ggml_cpy(c, ns, ggml_view_1d(c, ssm_state, (int64_t)DS * DI, 0)));
                    if (snapshots > 1) ggml_set_output(res);
                    for (int d = 1; d < std::min(snapshots, n); ++d)
                        back.push_back(ggml_view_3d(c, res, DS, HDM, MH, (size_t)DS * 4, (size_t)DS * HDM * 4, y_bytes + (size_t)d * st_bytes));
                }
                if (snapshots > 1) {
                    auto& rb = g.rollback[li];
                    rb.resize(std::min(snapshots, n));
                    for (int d = 1; d < (int)rb.size(); ++d) {
                        rb[d].first = back[d - 1];
                        rb[d].second = ggml_cont(c, ggml_view_3d(c, cin, KC - 1, CC, 1, cin->nb[1], cin->nb[2],
                                                                 (size_t)(n - d) * ggml_element_size(cin)));
                        if (unroll) ggml_set_output(rb[d].first);                 // (the scan's: views of its one result)
                        ggml_set_output(rb[d].second);
                        ggml_build_forward_expand(g.gf, rb[d].first);
                        ggml_build_forward_expand(g.gf, rb[d].second);
                    }
                }
                y = ggml_add(c, y, ggml_mul(c, xh, L.ssm_d));                     // D: each head's own share of x
                y = ggml_mul(c, ggml_reshape_2d(c, ggml_cont(c, y), DI, n), ggml_silu(c, z));
                if (L.ssm_norm) {                                                 // each group normed on its own
                    y = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, y, DI / MG, MG, n), hp.rms_eps), L.ssm_norm);
                    y = ggml_reshape_2d(c, y, DI, n);
                }
                return y;
            };
            ggml_tensor* y = nullptr;
            for (int gi = 0, t0 = 0; gi < (int)grp.size(); t0 += grp[gi].n, ++gi) {
                ggml_tensor* part = run(grp[gi].seq, t0, grp[gi].n);
                y = y ? ggml_concat(c, y, part, 1) : part;
            }
            ggml_tensor* o = ggml_mul_mat(c, L.ssm_out, y);
            if (L.ssm_out_s) o = ggml_mul(c, o, L.ssm_out_s);
            add_back(tr(o, "mamba_out", li));
            continue;
        }
        if (hp.mamba) {                                                           // attention alone, or the experts alone
            add_back(L.kind == Hparams::kAttn ? tr(attn_block(c, g, L, h, n_tok, n_past), "attn_out", li)
                                              : tr(ffn_block(c, g, L, h, n_tok, want_routing), "ffn_out", li));
            continue;
        }
        if (L.recurrent) {
            // ---- Gated DeltaNet (linear attention with a running memory) ----
            const int S = hp.ssm_state, Hk = hp.ssm_k_heads, Hv = hp.ssm_v_heads, CD = hp.ssm_conv_dim(), KC = hp.ssm_conv;
            const int R = Hv / Hk;                                               // value heads per key head
            ggml_tensor *qkv, *z;
            if (L.ssm_in) {
                // Older Qwen3-Next files: per key head [q | k | R values | R gates]. Gather into [all q | all k | all v].
                ggml_tensor* m  = ggml_reshape_3d(c, ggml_mul_mat(c, L.ssm_in, h), 2 * S + 2 * R * S, Hk, n_tok);
                const size_t e = ggml_element_size(m);
                auto part = [&](int64_t w, int64_t off) {
                    return ggml_cont_2d(c, ggml_view_3d(c, m, w, Hk, n_tok, m->nb[1], m->nb[2], (size_t)off * e), w * Hk, n_tok);
                };
                qkv = ggml_concat(c, ggml_concat(c, part(S, 0), part(S, S), 0), part((int64_t)R * S, 2 * S), 0);   // [CD, n_tok]
                z   = part((int64_t)R * S, 2 * S + (int64_t)R * S);                                                 // [S*Hv, n_tok]
            } else if (L.wqkv_z && n_tok == 1 && joined_one_mm()) {           // one token: one product, its two parts
                ggml_tensor* m = ggml_mul_mat(c, L.wqkv_z, h);
                qkv = ggml_view_2d(c, m, CD, 1, m->nb[1], 0);
                z   = ggml_view_2d(c, m, (int64_t)S * Hv, 1, m->nb[1], (size_t)CD * ggml_element_size(m));
            } else if (L.wqkv_z) {                                               // (one tensor: its two row ranges)
                ggml_tensor* w = L.wqkv_z;
                qkv = ggml_mul_mat(c, ggml_view_2d(c, w, w->ne[0], CD, w->nb[1], 0), h);
                z   = ggml_mul_mat(c, ggml_view_2d(c, w, w->ne[0], (int64_t)S * Hv, w->nb[1], (size_t)CD * w->nb[1]), h);
            } else {
                qkv = ggml_mul_mat(c, L.wqkv, h);                                // [CD, n_tok]
                z   = ggml_mul_mat(c, L.wgate, h);                               // [S*Hv, n_tok]
            }
            ggml_tensor *b_in, *a_in;                                            // [Hv, n_tok] each
            if (L.ssm_ba) {                                                      // Qwen3-Next: per key head [R betas | R alphas]
                ggml_tensor* ba = ggml_reshape_3d(c, ggml_mul_mat(c, L.ssm_ba, h), 2 * R, Hk, n_tok);
                const size_t e = ggml_element_size(ba);
                b_in = ggml_cont_2d(c, ggml_view_3d(c, ba, R, Hk, n_tok, ba->nb[1], ba->nb[2], 0), Hv, n_tok);
                a_in = ggml_cont_2d(c, ggml_view_3d(c, ba, R, Hk, n_tok, ba->nb[1], ba->nb[2], (size_t)R * e), Hv, n_tok);
            } else if (L.ssm_beta_alpha && n_tok == 1 && joined_one_mm()) {
                ggml_tensor* m = ggml_mul_mat(c, L.ssm_beta_alpha, h);
                b_in = ggml_view_2d(c, m, Hv, 1, m->nb[1], 0);
                a_in = ggml_view_2d(c, m, Hv, 1, m->nb[1], (size_t)Hv * ggml_element_size(m));
            } else if (L.ssm_beta_alpha) {
                ggml_tensor* w = L.ssm_beta_alpha;
                b_in = ggml_mul_mat(c, ggml_view_2d(c, w, w->ne[0], Hv, w->nb[1], 0), h);
                a_in = ggml_mul_mat(c, ggml_view_2d(c, w, w->ne[0], Hv, w->nb[1], (size_t)Hv * w->nb[1]), h);
            } else {
                b_in = ggml_mul_mat(c, L.ssm_beta, h);
                a_in = ggml_mul_mat(c, L.ssm_alpha, h);
            }
            // One conversation's tokens [t0, t0 + n) through the convolution and the memory, with that
            // conversation's saved inputs and memory; returns the gated, normed output [S*Hv, n].
            auto run = [&](int sq, int t0, int n) -> ggml_tensor* {
                const bool all = n == n_tok;
                auto cols = [&](ggml_tensor* t) {                                 // columns [t0, t0 + n) of [rows, n_tok]
                    return all ? t : ggml_view_2d(c, t, t->ne[0], n, t->nb[1], (size_t)t0 * t->nb[1]);
                };
                ggml_tensor* conv_state = L.conv_states[sq];
                ggml_tensor* ssm_state  = L.ssm_states[sq];
                ggml_tensor* beta = ggml_sigmoid(c, cols(b_in));                     // how strongly to write, per head
                beta = ggml_reshape_4d(c, beta, 1, Hv, n, 1);
                // log of the memory's decay: -exp(A_log) * softplus(alpha + dt_bias)  (ssm_a holds -exp(A_log))
                ggml_tensor* dec = ggml_mul(c, ggml_softplus(c, ggml_add(c, cols(a_in), L.ssm_dt)), L.ssm_a);
                dec = ggml_reshape_4d(c, dec, 1, Hv, n, 1);
                // Causal convolution over the last KC inputs: [the KC-1 saved from before | this batch]
                ggml_tensor* cs  = ggml_reshape_3d(c, conv_state, KC - 1, CD, 1);
                ggml_tensor* q_in = all ? qkv : ggml_cont(c, cols(qkv));
                ggml_tensor* cin = ggml_concat(c, cs, ggml_transpose(c, ggml_reshape_3d(c, q_in, CD, n, 1)), 0);
                ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_3d(c, cin, KC - 1, CD, 1, cin->nb[1], cin->nb[2],
                                                                         (size_t)n * ggml_element_size(cin)), cs));
                ggml_tensor* co = ggml_silu(c, ggml_ssm_conv(c, cin, L.ssm_conv1d)); // [CD, n, 1]
                tr(q_in, "dn_qkv", li); tr(co, "dn_conv", li); tr(dec, "dn_decay", li); tr(beta, "dn_beta", li);
                const size_t es = ggml_element_size(co), rs = co->nb[1];
                ggml_tensor* qh = ggml_view_4d(c, co, S, Hk, n, 1, S * es, rs, rs * n, 0);
                ggml_tensor* kh = ggml_view_4d(c, co, S, Hk, n, 1, S * es, rs, rs * n, (size_t)S * Hk * es);
                ggml_tensor* vh = ggml_view_4d(c, co, S, Hv, n, 1, S * es, rs, rs * n, (size_t)2 * S * Hk * es);
                // l2-normalise q and k: x / sqrt(sum(x^2) + eps), written with rms_norm so every backend has it
                auto l2 = [&](ggml_tensor* t) { return ggml_scale(c, ggml_rms_norm(c, t, hp.rms_eps / S), 1.0f / std::sqrt((float)S)); };
                qh = l2(qh);
                kh = l2(kh);
                tr(qh, "dn_q", li); tr(kh, "dn_k", li);
                if (hp.v_grouped && R > 1) {
                    // Value heads grouped by key head (head j uses key head j / R): repeat each key head R times in place.
                    auto rep_heads = [&](ggml_tensor* t) {
                        t = ggml_repeat_4d(c, ggml_reshape_4d(c, t, S, 1, Hk, n), S, R, Hk, n);
                        return ggml_reshape_4d(c, t, S, Hv, n, 1);
                    };
                    qh = rep_heads(qh);
                    kh = rep_heads(kh);
                }
                ggml_tensor* st  = ggml_reshape_4d(c, ssm_state, S, S, Hv, 1);
                // Outputs, then the new memory. With snapshots > 1 the op also keeps the memory as it was 1, 2, ...
                // tokens back, so a speculative check can be undone for the tokens that weren't accepted.
                ggml_tensor* res = ggml_gated_delta_net(c, qh, kh, vh, dec, beta, st, snapshots);
                ggml_tensor* out = ggml_view_4d(c, res, S, Hv, n, 1, (size_t)S * 4, (size_t)S * Hv * 4, (size_t)S * Hv * n * 4, 0);
                ggml_tensor* ns  = ggml_view_1d(c, res, (int64_t)S * S * Hv, (size_t)S * Hv * n * 4);
                ggml_build_forward_expand(g.gf, ggml_cpy(c, ns, ggml_view_1d(c, ssm_state, (int64_t)S * S * Hv, 0)));
                if (snapshots > 1) {
                    // For dropping the last d tokens: the memory d tokens back, and the convolution's last inputs before
                    // them. Kept as outputs until Model::accept() has used them. (One conversation only.)
                    ggml_set_output(res);
                    auto& rb = g.rollback[rk];
                    rb.resize(std::min(snapshots, n));
                    for (int d = 1; d < (int)rb.size(); ++d) {
                        rb[d].first = ggml_view_3d(c, res, S, S, Hv, (size_t)S * 4, (size_t)S * S * 4,
                                                   ((size_t)S * Hv * n + (size_t)d * S * S * Hv) * 4);
                        rb[d].second = ggml_cont(c, ggml_view_3d(c, cin, KC - 1, CD, 1, cin->nb[1], cin->nb[2],
                                                                 (size_t)(n - d) * ggml_element_size(cin)));
                        ggml_set_output(rb[d].second);
                        ggml_build_forward_expand(g.gf, rb[d].first);      // views get their memory only as graph nodes
                        ggml_build_forward_expand(g.gf, rb[d].second);
                    }
                }
                // Gated norm: rms_norm(out) * w * silu(z) (Flash-Next: sigmoid(z)), then back to the model width
                ggml_tensor* z_in = all ? z : ggml_cont(c, cols(z));
                tr(out, "dn_out", li); tr(z_in, "dn_z", li);
                ggml_tensor* z4 = ggml_reshape_4d(c, z_in, S, Hv, n, 1);
                ggml_tensor* on = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, out, hp.rms_eps), L.ssm_norm),
                                           hp.dn_sigmoid_gate ? ggml_sigmoid(c, z4) : ggml_silu(c, z4));
                return ggml_reshape_2d(c, on, (int64_t)S * Hv, n);
            };
            ggml_tensor* on = nullptr;
            for (int gi = 0, t0 = 0; gi < (int)grp.size(); t0 += grp[gi].n, ++gi) {
                ggml_tensor* part = run(grp[gi].seq, t0, grp[gi].n);
                on = on ? ggml_concat(c, on, part, 1) : part;
            }
            add_back(tr(ggml_mul_mat(c, L.ssm_out, on), "attn_out", li));
        } else {
            ggml_tensor* ao = attn_block(c, g, L, h, n_tok, n_past);
            if (L.attn_post_norm) ao = ggml_mul(c, ggml_rms_norm(c, ao, hp.rms_eps), L.attn_post_norm);   // (Gemma)
            add_back(tr(ao, "attn_out", li));
        }
        tr(x, "res_attn", li);

        h = HC ? hc_mix(x, L.hc_f_norm, L.hc_f_down, L.hc_f_up, L.hc_f_inj, &inj, L.hc_f_di)
               : mhc ? ggml_mul(c, ggml_rms_norm(c, mhc_in(x, L.mhc_f_w, L.mhc_f_b, &m_post, &m_comb), hp.rms_eps), L.ffn_norm)
               : ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.ffn_norm);
        tr(h, "mix_ffn", li); tr(inj, "inj_ffn", li);
        ggml_tensor* fo;
        if (hp.gemma4 && L.router) {
            // Gemma 4's 26B A4B: the dense MLP on the usual input, and beside it the experts, on the residual stream
            // normed their own way (the router reads it normed without weight, scaled by its own weights and by
            // 1/sqrt(width)); each path normed, then added
            ggml_tensor* xn = ggml_rms_norm(c, x, hp.rms_eps);
            // One token: h kept to the end of the step. The MLP is narrower than the model here, so otherwise its
            // GeGLU's output can take h's memory, and the GPU then won't run gate, up and GeGLU as one kernel (it
            // would write what it still reads). TIERLM_G4_KEEP_H=0: as before.
            static const bool keep_h = !(std::getenv("TIERLM_G4_KEEP_H") && !std::strcmp(std::getenv("TIERLM_G4_KEEP_H"), "0"));
            if (keep_h && n_tok == 1) ggml_set_output(h);
            ggml_tensor* mlp = ggml_mul_mat(c, L.down, ggml_geglu_split(c, ggml_mul_mat(c, L.gate, h), ggml_mul_mat(c, L.up, h)));
            mlp = ggml_mul(c, ggml_rms_norm(c, mlp, hp.rms_eps), L.ffn_post_norm1);
            ggml_tensor* rin = ggml_scale(c, ggml_mul(c, xn, L.router_scale), 1.0f / std::sqrt((float)hp.n_embd));
            ggml_tensor* moe = ffn_block(c, g, L, ggml_mul(c, xn, L.ffn_pre_norm2), n_tok, want_routing, rin);
            moe = ggml_mul(c, ggml_rms_norm(c, moe, hp.rms_eps), L.ffn_post_norm2);
            fo = ggml_add(c, mlp, moe);
        } else fo = ffn_block(c, g, L, h, n_tok, want_routing);
        if (L.ffn_post_norm) fo = ggml_mul(c, ggml_rms_norm(c, fo, hp.rms_eps), L.ffn_post_norm);           // (Gemma)
        add_back(tr(fo, "ffn_out", li));
        if (L.ple_gate && g4_pl) {                                          // Gemma 4 E2B/E4B: this layer's per-layer input
            ggml_tensor* pl = ggml_view_2d(c, g4_pl, hp.g4_ple, n_tok, g4_pl->nb[2], (size_t)li * g4_pl->nb[1]);
            ggml_tensor* p = ggml_mul(c, ggml_gelu(c, ggml_mul_mat(c, L.ple_gate, x)), pl);
            p = ggml_mul(c, ggml_rms_norm(c, ggml_mul_mat(c, L.ple_proj, p), hp.rms_eps), L.ple_post);
            x = ggml_add(c, x, p);
        }
        if (L.out_scale) x = ggml_mul(c, x, L.out_scale);                  // Gemma 4: the layer's output scale
        if (mhc && li == hp.mhc_hi - 1) {                                   // out of the streams: their mean
            ggml_tensor* sum = nullptr;
            for (int k = 0; k < MS; ++k) {
                ggml_tensor* v = ggml_view_2d(c, x, E, n_tok, x->nb[1], (size_t)k * E * ggml_element_size(x));
                sum = sum ? ggml_add(c, sum, v) : v;
            }
            x = ggml_scale(c, sum, 1.0f / MS);
        }
        tr(x, "res", li);
    }
    tag(hp.ink ? (int)layers_.size() - 1 : prev_li);

    if (!g.orders.empty()) {                                               // every layer's picks in one tensor
        // (Nemotron: blocks pick different numbers of experts, so the lists are joined end to end instead)
        bool even = true;
        for (ggml_tensor* o : g.orders) even &= o->ne[0] == g.orders[0]->ne[0];
        ggml_tensor* r = even ? g.orders[0] : ggml_reshape_1d(c, g.orders[0], ggml_nelements(g.orders[0]));
        for (size_t l = 1; l < g.orders.size(); ++l)
            r = even ? ggml_concat(c, r, g.orders[l], 1)                                       // [n_used, n_tok * L]
                     : ggml_concat(c, r, ggml_reshape_1d(c, g.orders[l], ggml_nelements(g.orders[l])), 0);
        ggml_set_output(r);
        ggml_build_forward_expand(g.gf, r);
        g.routing = r;
    }

    if (!dtaps.empty() && std::all_of(dtaps.begin(), dtaps.end(), [](ggml_tensor* t) { return t != nullptr; })) {
        ggml_tensor* t = ggml_cont(c, dtaps[0]);                            // [n_taps * n_embd, n_tok]
        for (size_t j = 1; j < dtaps.size(); ++j) t = ggml_concat(c, t, ggml_cont(c, dtaps[j]), 0);
        g.taps = t; ggml_set_output(t); ggml_build_forward_expand(g.gf, t);
    }
    if (want_hidden && HC) {                                                // [HC * E, n_tok]: the copies, for the MTP block
        g.hidden = ggml_cont(c, x); ggml_set_output(g.hidden); ggml_build_forward_expand(g.gf, g.hidden);
    }
    x = HC ? whole(c, hc_mix(x, out_hc_norm_, out_hc_down_, out_hc_up_, nullptr, nullptr))   // the last mixer
           : ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), out_norm_);
    tr(x, "final", -1);
    if (want_hidden && !HC) { g.hidden = x; ggml_set_output(x); }          // [n_embd, n_tok]: what the MTP head reads
    ggml_tensor* last;
    if (groups) {                                                           // several conversations: each one's last token
        g.out_idx = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)grp.size());
        ggml_set_input(g.out_idx);
        last = ggml_get_rows(c, x, g.out_idx);                              // [n_embd, n_groups]
    } else {
        n_logits = std::max(1, std::min(n_logits, n_tok));                 // predictions for the last n_logits positions
        last = ggml_view_2d(c, x, hp.n_embd, n_logits, x->nb[1], (size_t)(n_tok - n_logits) * x->nb[1]);
    }
    g.logits = ggml_mul_mat(c, output_, last);                             // [n_vocab, n_logits]
    if (hp.final_softcap > 0)                                               // (Gemma 2/4: cap tanh(logits / cap))
        g.logits = ggml_scale(c, ggml_tanh(c, ggml_scale(c, g.logits, 1.0f / hp.final_softcap)), hp.final_softcap);
    if (g.logits->ne[0] > hp.n_vocab)                                       // (Inkling 2: the table's padding dropped)
        g.logits = ggml_cont(c, ggml_view_2d(c, g.logits, hp.n_vocab, g.logits->ne[1], g.logits->nb[1], 0));
    ggml_set_output(g.logits);
    ggml_build_forward_expand(g.gf, g.logits);
    return g;
}

// The MTP draft block (multi-token prediction, as trained with Qwen3.5 / 3.6 / 3.8 and Qwen3-Next). At position p
// it reads the token at p and the model's final hidden state at p - 1, and predicts the token at p + 1:
//   x = eh_proj([rms(embed(token)) * enorm ; rms(h) * hnorm]), then one full-attention layer with its own KV
//   cache, then the shared final norm and output head.
// Its own final hidden state can stand in for the model's, to draft several tokens ahead.
// ---------------- DeepSeek V4 (deepseek4) ----------------
// The stream mixers' weights for each token (Hugging Face's DeepseekV4HyperConnection, after its projection): in
// a = [pre (hc) | post (hc) | comb (hc x hc, row k = the input stream, column j = the output stream)] raw, with
// b = base, c = scale [3]. Out, in the same layout: pre = sigmoid(raw scale0 + base) + eps, post = 2 sigmoid(...),
// comb = softmax over j (+ eps), then made doubly stochastic: columns, then rows and columns again (iters in all).
// On the CPU: a few dozen numbers a token, where ggml would need a long chain of tiny steps.
struct D4HcParams { int hc, iters; float eps; };
static void d4_hc_weights(ggml_tensor* dst, const ggml_tensor* a, const ggml_tensor* b, const ggml_tensor* c, int ith, int nth, void* ud) {
    const D4HcParams& P = *(const D4HcParams*)ud;
    const int HC = P.hc, W = (2 + HC) * HC;
    const float* base = (const float*)b->data;
    const float* scale = (const float*)c->data;
    for (int64_t t = ith; t < a->ne[1]; t += nth) {
        const float* m = (const float*)((const char*)a->data + t * a->nb[1]);
        float* o = (float*)((char*)dst->data + t * dst->nb[1]);
        for (int i = 0; i < HC; ++i) {
            o[i] = 1.0f / (1.0f + std::exp(-(m[i] * scale[0] + base[i]))) + P.eps;
            o[HC + i] = 2.0f / (1.0f + std::exp(-(m[HC + i] * scale[1] + base[HC + i])));
        }
        float* cm = o + 2 * HC;                                       // cm[k * HC + j]
        for (int k = 0; k < HC; ++k) {
            float mx = -INFINITY;
            for (int j = 0; j < HC; ++j) { cm[k * HC + j] = m[2 * HC + k * HC + j] * scale[2] + base[2 * HC + k * HC + j]; mx = std::max(mx, cm[k * HC + j]); }
            float s = 0;
            for (int j = 0; j < HC; ++j) { cm[k * HC + j] = std::exp(cm[k * HC + j] - mx); s += cm[k * HC + j]; }
            for (int j = 0; j < HC; ++j) cm[k * HC + j] = cm[k * HC + j] / s + P.eps;
        }
        auto cols = [&] { for (int j = 0; j < HC; ++j) { float s = 0; for (int k = 0; k < HC; ++k) s += cm[k * HC + j]; for (int k = 0; k < HC; ++k) cm[k * HC + j] /= s + P.eps; } };
        auto rows = [&] { for (int k = 0; k < HC; ++k) { float s = 0; for (int j = 0; j < HC; ++j) s += cm[k * HC + j]; for (int j = 0; j < HC; ++j) cm[k * HC + j] /= s + P.eps; } };
        cols();
        for (int it = 1; it < P.iters; ++it) { rows(); cols(); }
        (void)W;
    }
}

// ---- Inkling 2 (see Hparams::ink), as Hugging Face's Inkling2(Loop)TextModel computes it ----
// x: the normed embedding [n_embd, n_tok]. Returns the last depth mixer's output (before the final norm).
ggml_tensor* Model::ink_layers(ggml_context* c, Graph& g, ggml_tensor* x, int n_tok, int n_kv, const std::vector<SeqGroup>& grp,
                               int snapshots, bool want_routing, const std::function<void(int)>& tag) {
    const Hparams& hp = hp_;
    const int E = hp.n_embd, K = hp.ink_conv;
    const bool one = grp.size() == 1;
    tag(-1);
    // Attention over the depth: the earlier blocks' outputs and cur, each normed (no weight), mixed by attention with
    // nq learned queries (the same at every position). Returns [E, nq, n_tok].
    // Inkling 2 on a GPU: a token's step is thousands of small GPU steps (Mini, an RTX 5090: 8,157, and 13.3 ms for
    // them, whatever they compute), so its time goes with their number. lean: the same values from fewer steps
    // (TIERLM_INK_PLAIN=1, developers: as first written, to compare).
    static const bool lean = std::getenv("TIERLM_INK_PLAIN") == nullptr;
    // (lean: the blocks' outputs normed and stacked once for all the mixers that read the same blocks; a norm is per
    // vector, so it is the same whether a vector is normed alone or in the stack)
    std::map<std::vector<ggml_tensor*>, ggml_tensor*> stacks;                 // [E, blocks, n_tok], the latest block first
    std::function<ggml_tensor*(const std::vector<ggml_tensor*>&)> stack_of = [&](const std::vector<ggml_tensor*>& bl) -> ggml_tensor* {
        if (bl.empty()) return nullptr;
        auto it = stacks.find(bl);
        if (it != stacks.end()) return it->second;
        ggml_tensor* top = ggml_rms_norm(c, ggml_reshape_3d(c, bl.back(), E, 1, n_tok), 1e-6f);
        ggml_tensor* under = stack_of(std::vector<ggml_tensor*>(bl.begin(), bl.end() - 1));
        return stacks[bl] = under ? ggml_concat(c, top, under, 1) : top;
    };
    auto mix = [&](const std::vector<ggml_tensor*>& blocks, ggml_tensor* cur, ggml_tensor* query, int nq) -> ggml_tensor* {
        ggml_tensor* S = ggml_reshape_3d(c, cur, E, 1, n_tok);
        if (lean) {
            S = ggml_rms_norm(c, S, 1e-6f);
            if (ggml_tensor* under = stack_of(blocks)) S = ggml_concat(c, under, S, 1);
        } else {
            for (ggml_tensor* b : blocks) S = ggml_concat(c, ggml_reshape_3d(c, b, E, 1, n_tok), S, 1);
            S = ggml_rms_norm(c, S, 1e-6f);                                   // [E, nb, n_tok]
        }
        const int64_t nb = S->ne[1];
        ggml_tensor* sc;
        if (lean && n_tok == 1)                                               // (one token: the scores laid out as used)
            sc = ggml_reshape_3d(c, ggml_mul_mat(c, ggml_reshape_2d(c, S, E, nb), ggml_reshape_2d(c, query, E, nq)), nb, nq, 1);
        else {
            sc = ggml_mul_mat(c, ggml_reshape_2d(c, query, E, nq), ggml_reshape_2d(c, S, E, nb * n_tok));   // [nq, nb n_tok]
            sc = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, sc, nq, nb, n_tok), 1, 0, 2, 3));      // [nb, nq, n_tok]
        }
        sc = ggml_soft_max_ext(c, sc, nullptr, 1.0f / std::sqrt((float)E), 0.0f);
        return ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, S, 1, 0, 2, 3)), sc);                     // [E, nq, n_tok]
    };
    auto pick = [&](ggml_tensor* m, int j) {                                  // query j's output of mix: [E, n_tok]
        if (lean && m->ne[1] == 1) return ggml_reshape_2d(c, m, E, n_tok);    // (the only one: as it is)
        ggml_tensor* v = ggml_view_2d(c, m, E, n_tok, m->nb[2], (size_t)j * m->nb[1]);
        return lean && n_tok == 1 ? v : ggml_cont(c, v);                      // (one token: one vector, contiguous already)
    };
    // Each vector (over ne0) times scale, then scaled down to a length of at most thr. lean: ggml's l2 norm divides by
    // the length or its eps, whichever is larger (every engine), so with eps thr, times thr, it is that clip in one
    // step: t thr / max(|t|, thr). unscaled: without the last "times thr", for the caller to fold into a later scale.
    auto clip = [&](ggml_tensor* t, ggml_tensor* scale, float thr, bool unscaled = false) {
        if (scale) t = ggml_mul(c, t, scale);
        if (lean) {
            ggml_tensor* d = ggml_l2_norm(c, t, thr);
            return unscaled ? d : ggml_scale(c, d, thr);
        }
        ggml_tensor* d = ggml_scale_bias(c, ggml_sqrt(c, ggml_sum_rows(c, ggml_sqr(c, t))), 1.0f, 1e-6f);
        ggml_tensor* f = ggml_clamp(c, ggml_div(c, ggml_fill(c, d, thr), d), -INFINITY, 1.0f);
        return ggml_mul(c, t, f);
    };
    // A loop layer's message gate: (1 - forget) cur + gain msg, both from the normed pair through a low-rank projection
    auto gate = [&](const Layer& L, int k, ggml_tensor* cur, ggml_tensor* msg) {
        // [2E, n_tok]. (lean: the pair side by side [E, 2, n_tok], normed vector by vector, is that already)
        ggml_tensor* in = lean ? ggml_reshape_2d(c, ggml_rms_norm(c, ggml_concat(c, ggml_reshape_3d(c, cur, E, 1, n_tok),
                                                                                  ggml_reshape_3d(c, msg, E, 1, n_tok), 1), hp.rms_eps), 2 * E, n_tok)
                               : ggml_concat(c, ggml_rms_norm(c, cur, hp.rms_eps), ggml_rms_norm(c, msg, hp.rms_eps), 0);
        ggml_tensor* lo = ggml_mul_mat(c, L.ink_down[k], in);
        ggml_tensor *gain, *forget;
        if (L.ink_gf4) {                                                      // (packed: both from one product)
            ggml_tensor* gf = ggml_tanh(c, ggml_mul_mat(c, ggml_view_2d(c, L.ink_gf4, L.ink_gf4->ne[0], 2 * E, L.ink_gf4->nb[1],
                                                                        (size_t)k * L.ink_gf4->nb[2]), lo));   // [2E, n_tok]
            gain = ggml_view_2d(c, gf, E, n_tok, gf->nb[1], 0);
            forget = ggml_view_2d(c, gf, E, n_tok, gf->nb[1], (size_t)E * ggml_element_size(gf));
        } else {
            gain = ggml_tanh(c, ggml_mul_mat(c, L.ink_gain[k], lo));
            forget = ggml_tanh(c, ggml_mul_mat(c, L.ink_forget[k], lo));
        }
        return ggml_add(c, ggml_sub(c, cur, ggml_mul(c, forget, cur)), ggml_mul(c, gain, msg));
    };
    std::map<int, ggml_tensor*> zero_sinks;                                    // one zero score per head (the sink's value)
    auto sinks0 = [&](int nh) {
        auto it = zero_sinks.find(nh);
        if (it != zero_sinks.end()) return it->second;
        ggml_tensor* t = ggml_new_tensor_1d(c, GGML_TYPE_F32, nh);
        ggml_set_input(t);
        g.in_f32.push_back({t, std::vector<float>(nh, 0.0f)});
        return zero_sinks[nh] = t;
    };
    // One layer (physical li) in the pass whose cache is S; msgs: [E, 4, n_tok] from the previous pass, or null.
    std::vector<ggml_tensor*> blocks;
    auto layer = [&](int li, Layer& S, ggml_tensor* msgs) {
        const Layer& L = layers_[li];
        const bool swa = L.swa;
        const int nh = hp.nh_at(li), kvh = hp.kvh_at(li), hd = hp.hd_at(li), kvd = hd * kvh, D = hp.ink_rel_dim;
        const int ext = swa ? hp.n_swa : hp.ink_rel_extent;
        // Short causal convolutions, conversation by conversation, each with its last K - 1 inputs kept in the
        // state at channel offset off ([K - 1, channels], time first): out = (x + conv(x) [+ per-token taps]) / sqrt(...)
        std::vector<std::pair<int64_t, ggml_tensor*>> conv_in;               // (one conversation: its inputs, for undo)
        // (raw: without the last division, for what is normed next: see v)
        auto conv = [&](ggml_tensor* xin, ggml_tensor* w, ggml_tensor* dyn, int64_t off, bool raw = false) -> ggml_tensor* {
            const int64_t C = xin->ne[0];
            ggml_tensor* out = nullptr;
            for (int gi = 0, t0 = 0; gi < (int)grp.size(); t0 += grp[gi].n, ++gi) {
                const int n = grp[gi].n;
                ggml_tensor* st = S.ink_states[grp[gi].seq];
                ggml_tensor* sv = ggml_view_3d(c, st, K - 1, C, 1, st->nb[1], st->nb[1] * C, (size_t)off * st->nb[1]);
                ggml_tensor* xs = one ? xin : ggml_cont(c, ggml_view_2d(c, xin, C, n, xin->nb[1], (size_t)t0 * xin->nb[1]));
                ggml_tensor* cin = ggml_concat(c, sv, ggml_transpose(c, ggml_reshape_3d(c, xs, C, n, 1)), 0);   // [K-1+n, C, 1]
                ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_3d(c, cin, K - 1, C, 1, cin->nb[1], cin->nb[2],
                                                                         (size_t)n * ggml_element_size(cin)), sv));
                if (one) conv_in.push_back({off, cin});
                ggml_tensor* co = ggml_reshape_2d(c, ggml_ssm_conv(c, cin, w), C, n);                  // [C, n]
                if (dyn) {                                                    // per-token taps, one per key/value head
                    const int64_t nhd = dyn->ne[0] / K;
                    ggml_tensor* dg = one ? dyn : ggml_cont(c, ggml_view_2d(c, dyn, dyn->ne[0], n, dyn->nb[1], (size_t)t0 * dyn->nb[1]));
                    dg = ggml_reshape_3d(c, dg, K, nhd, n);
                    for (int lag = 0; lag < K; ++lag) {
                        ggml_tensor* tap = ggml_cont(c, ggml_view_3d(c, dg, 1, nhd, n, dg->nb[1], dg->nb[2], (size_t)lag * dg->nb[0]));
                        ggml_tensor* win = ggml_view_2d(c, cin, n, C, cin->nb[1], (size_t)(K - 1 - lag) * ggml_element_size(cin));
                        win = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, win)), C / nhd, nhd, n);
                        co = ggml_add(c, co, ggml_reshape_2d(c, ggml_mul(c, win, tap), C, n));
                    }
                }
                ggml_tensor* r = ink_fold_id_.count(w) ? co : ggml_add(c, xs, co);   // (folded in at load: see there)
                if (!raw && !ink_fold_sc_.count(w)) r = ggml_scale(c, r, 1.0f / std::sqrt((float)((dyn ? 2 : 1) * K + 1)));
                out = out ? ggml_concat(c, out, r, 1) : r;
            }
            return out;
        };
        ggml_tensor* inp = x;
        // ---- attention ----
        ggml_tensor* in[3] = {x, x, x};                                       // the query's, key's and value's inputs
        ggml_tensor* m3 = nullptr;                                            // (full attention: the three side by side [E, 3, n_tok])
        if (L.ink_ares) {
            ggml_tensor* m = mix(blocks, x, L.ink_ares, swa ? 1 : 3);
            if (!swa) m3 = m;
            for (int j = 0; j < 3; ++j) in[j] = pick(m, swa ? 0 : j);
        }
        // the three inputs normed and side by side [E, 3] (one token), or [E, 3, n_tok]: in[j] are then views of it
        auto views_of = [&](ggml_tensor* st) { for (int j = 0; j < 3; ++j) in[j] = pick(ggml_reshape_3d(c, st, E, 3, n_tok), j); };
        ggml_tensor* norm3 = L.ink_qkvn ? ggml_reshape_3d(c, L.ink_qkvn, E, 3, 1) : nullptr;   // (full attention, packed)
        if (msgs && lean && n_tok == 1 && L.ink_down4 && L.ink_gf4 && (swa || norm3)) {
            // One token: the q, k and v gates as one, each with its own slice of the packs (a product of 3 at once),
            // and their outputs normed together
            ggml_tensor* msg3 = ggml_view_3d(c, msgs, E, 1, 3, msgs->nb[1], msgs->nb[1], 0);                 // [E, 1, 3]
            ggml_tensor* cur3 = m3 ? ggml_reshape_3d(c, m3, E, 1, 3) : ggml_repeat(c, ggml_reshape_3d(c, in[0], E, 1, 1), msg3);
            ggml_tensor* pair = ggml_rms_norm(c, ggml_concat(c, cur3, msg3, 1), hp.rms_eps);                   // [E, 2, 3]
            ggml_tensor* lo = ggml_mul_mat(c, ggml_view_3d(c, L.ink_down4, L.ink_down4->ne[0], L.ink_down4->ne[1], 3,
                                                           L.ink_down4->nb[1], L.ink_down4->nb[2], 0),
                                           ggml_reshape_3d(c, pair, 2 * E, 1, 3));                              // [rank, 1, 3]
            ggml_tensor* gf = ggml_tanh(c, ggml_mul_mat(c, ggml_view_3d(c, L.ink_gf4, L.ink_gf4->ne[0], L.ink_gf4->ne[1], 3,
                                                                        L.ink_gf4->nb[1], L.ink_gf4->nb[2], 0), lo));   // [2E, 1, 3]
            ggml_tensor* gain = ggml_view_3d(c, gf, E, 1, 3, gf->nb[1], gf->nb[2], 0);
            ggml_tensor* forget = ggml_view_3d(c, gf, E, 1, 3, gf->nb[1], gf->nb[2], (size_t)E * ggml_element_size(gf));
            ggml_tensor* g3 = ggml_add(c, ggml_sub(c, cur3, ggml_mul(c, forget, cur3)), ggml_mul(c, gain, msg3));
            ggml_tensor* st = ggml_rms_norm(c, ggml_reshape_3d(c, g3, E, 3, 1), hp.rms_eps);
            views_of(ggml_mul(c, st, swa ? L.attn_norm : norm3));
        } else if (lean && !msgs && m3 && norm3) {                            // the three normed at once
            views_of(ggml_mul(c, ggml_rms_norm(c, m3, hp.rms_eps), norm3));
        } else {
        if (msgs) for (int j = 0; j < 3; ++j) in[j] = gate(L, j, in[j], pick(msgs, j));
        if (swa && msgs) for (int j = 0; j < 3; ++j) in[j] = ggml_mul(c, ggml_rms_norm(c, in[j], hp.rms_eps), L.attn_norm);
        else if (swa) { in[0] = ggml_mul(c, ggml_rms_norm(c, in[0], hp.rms_eps), L.attn_norm); in[1] = in[2] = in[0]; }
        else {
            in[0] = ggml_mul(c, ggml_rms_norm(c, in[0], hp.rms_eps), L.ink_qn);
            in[1] = ggml_mul(c, ggml_rms_norm(c, in[1], hp.rms_eps), L.ink_kn);
            in[2] = ggml_mul(c, ggml_rms_norm(c, in[2], hp.rms_eps), L.ink_vn);
        }
        }
        // The products that read the query's input, as one where packed (and with the key's and value's when those
        // read the same input: sliding-window layers outside the loop's later passes); each part a view of it
        ggml_tensor *qp = nullptr, *rp = nullptr, *gp = nullptr, *kp = nullptr, *vp = nullptr;
        if (L.ink_qx) {
            const bool kv_too = swa && in[1] == in[0] && in[2] == in[0];
            const int64_t nq = (int64_t)hd * nh, nr = (int64_t)D * nh;
            ggml_tensor* W = kv_too ? L.ink_qx : ggml_view_2d(c, L.ink_qx, L.ink_qx->ne[0], 2 * nq + nr, L.ink_qx->nb[1], 0);
            ggml_tensor* y = ggml_mul_mat(c, W, in[0]);
            auto part = [&](int64_t at, int64_t len) {
                ggml_tensor* v = ggml_view_2d(c, y, len, n_tok, y->nb[1], (size_t)at * ggml_element_size(y));
                return n_tok == 1 ? v : ggml_cont(c, v);
            };
            qp = part(0, nq); rp = part(nq, nr); gp = part(nq + nr, nq);
            if (kv_too) { kp = part(2 * nq + nr, kvd); vp = part(2 * nq + nr + kvd, kvd); }
        }
        // (lean: the query's clip without its last scale, folded into the scores' scale below)
        ggml_tensor* q = clip(ggml_reshape_3d(c, qp ? qp : ggml_mul_mat(c, L.wq, in[0]), hd, nh, n_tok), L.ink_qclip, hp.ink_qk_clip, true);
        const float q_fold = lean ? hp.ink_qk_clip : 1.0f;
        ggml_tensor* k = conv(kp ? kp : ggml_mul_mat(c, L.wk, in[1]), L.ink_kconv, swa ? nullptr : ggml_mul_mat(c, L.ink_kconvp, in[1]), 0);
        // (lean: the values are normed next, and y / s normed with eps is y normed with eps s^2: no division)
        ggml_tensor* v = conv(vp ? vp : ggml_mul_mat(c, L.wv, in[2]), L.ink_vconv, swa ? nullptr : ggml_mul_mat(c, L.ink_vconvp, in[2]), kvd, lean);
        k = clip(ggml_reshape_3d(c, k, hd, kvh, n_tok), nullptr, hp.ink_qk_clip);
        v = ggml_rms_norm(c, ggml_reshape_3d(c, v, hd, kvh, n_tok), lean ? hp.rms_eps * (float)((swa ? 1 : 2) * K + 1) : hp.rms_eps);
        ggml_tensor* r = clip(ggml_reshape_3d(c, rp ? rp : ggml_mul_mat(c, L.ink_rel, in[0]), D, nh, n_tok), L.ink_relclip, hp.ink_rel_clip);
        if (!swa) { q = ggml_mul(c, q, g.ink_tau); r = ggml_mul(c, r, g.ink_tau); }
        // The bias by distance, less the token's sink score (so a zero sink after the softmax stands for it):
        // [ext + 1 rows (the last: beyond the table, zero), nh, n_tok], then each cell's row
        ggml_tensor* sink = ggml_mul_mat(c, L.ink_sink, in[0]);                                    // [nh, n_tok]
        ggml_tensor* tab = ggml_mul_mat(c, ggml_pad(c, L.ink_relb, 0, 1, 0, 0), r);                 // [ext+1, nh, n_tok]
        tab = ggml_sub(c, tab, ggml_reshape_3d(c, sink, 1, nh, n_tok));
        tab = ggml_cont(c, ggml_permute(c, tab, 1, 0, 2, 3));                                        // [nh, ext+1, n_tok]
        ggml_tensor* idx = swa ? g.ink_rel_swa : g.ink_rel;
        ggml_tensor* bias = ggml_get_rows(c, tab, idx);                                              // [nh, n_at, n_tok]
        bias = ggml_cont(c, ggml_permute(c, bias, 2, 0, 1, 3));                                      // [n_at, n_tok, nh]
        (void)ext;
        // keys and values into this pass's cache, then attention over it
        ggml_tensor* krows = ggml_reshape_2d(c, S.k_cache, kvd, S.k_cache->ne[2]);
        ggml_tensor* vrows = ggml_reshape_2d(c, S.v_cache, kvd, S.v_cache->ne[2]);
        ggml_tensor* where = ringed(S) ? g.cells_swa : g.cells;
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, krows, ggml_reshape_2d(c, k, kvd, n_tok), where));
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, vrows, ggml_reshape_2d(c, v, kvd, n_tok), where));
        const int n_at = (int)idx->ne[0];
        ggml_tensor* kall = ggml_view_3d(c, S.k_cache, hd, kvh, n_at, S.k_cache->nb[1], S.k_cache->nb[2], 0);
        ggml_tensor* vall = ggml_view_3d(c, S.v_cache, hd, kvh, n_at, S.v_cache->nb[1], S.v_cache->nb[2], 0);
        ggml_tensor* o = nullptr;
        // Writing (a token or two, 0.9.7): flash attention, the bias by distance and the mask as one mask per head
        // (ggml's vector kernel reads one since tierlm's change 7, docs/GGML_CHANGES.md), the cache read as it is.
        // Worked out in the open, the scores, their softmax and the values turned back into numbers and transposed
        // were all as long as the conversation, 48 times a word: Inkling 2 Mini, all in VRAM on an RTX 5090, wrote
        // at 84 tok/s after a short question and 49 after a 2,800-token prompt.
        if (ink_fa() && n_tok <= 2 && hd % 64 == 0 && hd <= 256 && n_at % 256 == 0) {
            ggml_tensor* m = ggml_add(c, bias, ggml_cast(c, swa ? g.mask_swa : g.mask, GGML_TYPE_F32));   // [n_at, n_tok, nh]
            m = ggml_cast(c, m, GGML_TYPE_F16);
            ggml_tensor* fo = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), ggml_permute(c, kall, 0, 2, 1, 3),
                                                  ggml_permute(c, vall, 0, 2, 1, 3), m, q_fold / std::sqrt((float)hd), 0.0f, 0.0f);
            ggml_flash_attn_ext_add_sinks(fo, sinks0(nh));
            ggml_flash_attn_ext_set_prec(fo, GGML_PREC_F32);
            o = ggml_reshape_2d(c, fo, (int64_t)hd * nh, n_tok);                                     // [hd nh, n_tok]
        } else {
        ggml_tensor* kq = ggml_mul_mat(c, ggml_permute(c, kall, 0, 2, 1, 3), ggml_permute(c, q, 0, 2, 1, 3));   // [n_at, n_tok, nh]
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
        kq = ggml_add(c, ggml_scale(c, kq, q_fold / std::sqrt((float)hd)), bias);
        kq = ggml_soft_max_ext(c, kq, swa ? g.mask_swa : g.mask, 1.0f, 0.0f);
        ggml_soft_max_add_sinks(kq, sinks0(nh));
        // A quantized cache (8-bit and below, since 0.9.5): the keys are read as they are (a product takes them), the
        // values turned back into numbers first, as the transposed copy below can't be made of blocks. Until 0.9.5
        // Inkling 2 took a 16-bit cache whatever was asked: 1.1 GB at 32K, which on an 8 GB card was four layers'
        // attention left in RAM.
        if (ggml_is_quantized(vall->type)) vall = ggml_cast(c, vall, GGML_TYPE_F32);
        o = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, vall, 1, 2, 0, 3)), kq);                    // [hd, n_tok, nh]
        o = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3)), (int64_t)hd * nh, n_tok);
        }
        o = ggml_mul(c, o, ggml_sigmoid(c, gp ? gp : ggml_mul_mat(c, L.ink_gate, in[0])));
        o = conv(ggml_mul_mat(c, L.wo, o), L.ink_aconv, nullptr, 2 * kvd);
        // ---- the residual: a block's first layer starts a new one (its input joins the blocks) ----
        ggml_tensor* res;
        if (li % hp.ink_res_block == 0) { blocks.push_back(inp); res = o; }
        else res = ggml_add(c, inp, o);
        // ---- experts ----
        ggml_tensor* f = pick(mix(blocks, res, L.ink_fres, 1), 0);
        if (msgs) f = gate(L, 3, f, pick(msgs, 3));
        f = ffn_block(c, g, L, ggml_mul(c, ggml_rms_norm(c, f, hp.rms_eps), L.ffn_norm), n_tok, want_routing);
        f = conv(f, L.ink_fconv, nullptr, 2 * kvd + E);
        x = ggml_add(c, res, f);
        if (one && snapshots > 1) {
            // For dropping the last d tokens: the state as it was d tokens back (each convolution's inputs before them)
            auto& rb = g.ink_rollback[S.ink_states[0]];
            const int n = n_tok;
            rb.assign(std::min(snapshots, n), nullptr);
            std::sort(conv_in.begin(), conv_in.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (int d = 1; d < (int)rb.size(); ++d) {
                ggml_tensor* st = nullptr;
                for (auto& [off, cin] : conv_in) {
                    ggml_tensor* part = ggml_view_3d(c, cin, K - 1, cin->ne[1], 1, cin->nb[1], cin->nb[2], (size_t)(n - d) * ggml_element_size(cin));
                    st = st ? ggml_concat(c, st, part, 1) : ggml_cont(c, part);
                }
                rb[d] = ggml_cont(c, ggml_reshape_2d(c, st, K - 1, st->ne[1]));
                ggml_set_output(rb[d]);
                ggml_build_forward_expand(g.gf, rb[d]);
            }
        }
        tag(li);
    };
    const bool loop = hp.loop_passes > 1;
    const int lo = loop ? hp.loop_lo : hp.n_layer, hi = loop ? hp.loop_hi : hp.n_layer;
    const int passes = loop_draft_ > 0 ? loop_draft_ : hp.loop_passes;   // (guessing ahead: fewer, see set_loop_draft)
    // A loop layer's four message queries [H, 4]: for its q, k, v and experts' input. The earlier layout keeps all the
    // layers' in two tensors of the whole model, [H, 2 per loop layer] each: the first holds layer i's q and experts'
    // queries (columns 2i and 2i + 1), the second its k and v queries.
    std::vector<ggml_tensor*> msgq_made((size_t)std::max(0, hi - lo), nullptr);
    auto msgq = [&](int li) -> ggml_tensor* {
        if (layers_[li].ink_msgq) return layers_[li].ink_msgq;
        ggml_tensor*& q = msgq_made[(size_t)(li - lo)];
        if (!q) {
            const int i = li - lo;
            auto cols = [&](ggml_tensor* t, int at, int n) { return ggml_view_2d(c, t, t->ne[0], n, t->nb[1], (size_t)at * t->nb[1]); };
            q = ggml_concat(c, ggml_concat(c, cols(ink_res_q_, 2 * i, 1), cols(ink_kv_q_, 2 * i, 2), 1), cols(ink_res_q_, 2 * i + 1, 1), 1);
        }
        return q;
    };
    for (int li = 0; li < lo; ++li) layer(li, layers_[li], nullptr);
    if (loop) {
        ggml_tensor* pre = x;
        const std::vector<ggml_tensor*> pre_blocks = blocks;
        for (int p = 0; p < passes; ++p) {
            std::vector<ggml_tensor*> bank;                                   // the previous pass: its later blocks...
            ggml_tensor* bank_out = nullptr;                                  // ...and its output
            if (p > 0) {
                bank.assign(blocks.begin() + (std::ptrdiff_t)pre_blocks.size() + 1, blocks.end());
                bank_out = x;
                x = pre;
                blocks = pre_blocks;
            }
            for (int li = lo; li < hi; ++li)
                layer(li, loop_slot(li, p), p > 0 ? mix(bank, bank_out, msgq(li), 4) : nullptr);
        }
    }
    for (int li = hi; li < hp.n_layer; ++li) layer(li, layers_[li], nullptr);
    (void)n_kv;
    return pick(mix(blocks, x, ink_out_res_, 1), 0);
}

Model::Graph Model::build_dsv4(int n_tok, int n_past, bool want_routing, int n_logits, bool want_hidden, std::vector<uint8_t>* mem) {
    const Hparams& hp = hp_;
    const int E = hp.n_embd, HC = hp.d4_hc, H = hp.n_head, HD = hp.head_dim, ROT = hp.n_rot, W = hp.d4_win;
    const int ID = hp.d4_id, IH = hp.d4_ih, OG = hp.d4_og, OL = hp.d4_ol;
    const int p0 = n_past, p1 = n_past + n_tok;
    if (!mem) drop_reuse();
    Graph g;
    std::vector<uint8_t>& gm = mem ? *mem : graph_mem(n_tok == 1 ? 0 : 1, n_tok);
    ggml_init_params ip{ gm.size(), gm.data(), /*no_alloc=*/true };
    ggml_context* c = g.ctx = ggml_init(ip);
    g.gf = ggml_new_graph_custom(c, graph_size_, false);
    g.inp = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok); ggml_set_input(g.inp);
    g.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok); ggml_set_input(g.pos);
    g.cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok); ggml_set_input(g.cells);   // (unused: step sets it if placed)
    auto in_i32 = [&](std::vector<int32_t> v, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor* t = ggml_new_tensor_2d(c, GGML_TYPE_I32, ne0, ne1); ggml_set_input(t);
        g.in_i32.push_back({t, std::move(v)});
        return t;
    };
    auto in_f32 = [&](std::vector<float> v, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor* t = ggml_new_tensor_2d(c, GGML_TYPE_F32, ne0, ne1); ggml_set_input(t);
        g.in_f32.push_back({t, std::move(v)});
        return t;
    };
    std::vector<ggml_tensor*> writes;                                    // memory updates: run after everything reads it
    // positions: the tokens', and negated (the output is rotated back)
    std::vector<int32_t> negp(n_tok);
    for (int t = 0; t < n_tok; ++t) negp[t] = -(p0 + t);
    ggml_tensor* pos_neg = in_i32(negp, n_tok);
    ggml_tensor* cff = hp.d4_rope_ff.empty() ? nullptr : in_f32(hp.d4_rope_ff, (int64_t)hp.d4_rope_ff.size());
    // RoPE on the last ROT dims of each row of t [dim, heads, n]: plain (base rope_base) or the compressed layers'
    auto rope = [&](ggml_tensor* t, ggml_tensor* pos, bool comp) {
        ggml_tensor* r = ggml_rope_ext(c, t, pos, comp ? cff : nullptr, ROT, 0, 0, comp ? hp.d4_cbase : hp.rope_base,
                                       1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_rope_set_offset(r, (int)t->ne[0] - ROT);
    };
    auto rms_w = [&](ggml_tensor* t, ggml_tensor* w) { return ggml_mul(c, ggml_rms_norm(c, t, hp.rms_eps), w); };

    // ---- what this step reads and writes, the same for every layer of a kind ----
    // the window: the keys of positions [qa, p1), from the ring (before p0) and this step (from p0)
    const int WR = d4_ring(W), qa = std::max(0, p0 - (W - 1)), nk = p1 - qa;
    std::vector<int32_t> widx(nk);
    for (int q = qa; q < p1; ++q) widx[q - qa] = q < p0 ? q % WR : WR + (q - p0);
    std::vector<float> wmask((size_t)nk * n_tok, -INFINITY);
    for (int t = 0; t < n_tok; ++t)
        for (int q = qa; q < p1; ++q) if (q <= p0 + t && q > p0 + t - W) wmask[(size_t)t * nk + (q - qa)] = 0.0f;
    ggml_tensor* w_idx = in_i32(widx, nk);
    ggml_tensor* w_mask = in_f32(wmask, nk, n_tok);
    const int nw = std::min(n_tok, WR);                                  // ring writes: the last nw positions
    std::vector<int32_t> wslot(nw);
    for (int i = 0; i < nw; ++i) wslot[i] = (p1 - nw + i) % WR;
    ggml_tensor* w_slot = in_i32(wslot, nw);
    // compression at ratio m: the entries that complete in this step, the rows each reads, padding, positions;
    // and which entries each token may see
    struct Comp { int m = 0, ea = 0, eb = 0, rr = 0, nr = 0; ggml_tensor *idx = nullptr, *pad = nullptr, *epos = nullptr, *eidx = nullptr, *slot = nullptr, *vis = nullptr; };
    std::map<int, Comp> comps;
    for (int il = 0; il < hp.n_layer; ++il) {
        const int m = hp.d4_ratio_at(il);
        if (!m || comps.count(m)) continue;
        Comp k; k.m = m;
        const bool ov = m == 4;
        const int S = ov ? 2 * m : m;
        k.rr = d4_ring(ov ? 8 : m);
        k.ea = (p0 + m) / m - 1; k.eb = p1 / m;
        const int ne = std::max(0, k.eb - k.ea);
        if (ne > 0) {
            std::vector<int32_t> idx((size_t)S * ne), ep(ne), ei(ne);
            std::vector<float> pad((size_t)S * ne, 0.0f);
            for (int e = k.ea; e < k.eb; ++e) {
                const int i = e - k.ea;
                ep[i] = e * m; ei[i] = e;
                for (int j = 0; j < S; ++j) {
                    const int q = ov ? (e - 1) * m + j : e * m + j;
                    if (q < 0) { idx[(size_t)i * S + j] = 0; pad[(size_t)i * S + j] = -INFINITY; continue; }
                    idx[(size_t)i * S + j] = q < p0 ? q % k.rr : k.rr + (q - p0);
                }
            }
            k.idx = in_i32(idx, (int64_t)S * ne);
            k.pad = in_f32(pad, S, ne);
            k.epos = in_i32(ep, ne);
            k.eidx = in_i32(ei, ne);
        }
        k.nr = std::min(n_tok, k.rr);
        std::vector<int32_t> sl(k.nr);
        for (int i = 0; i < k.nr; ++i) sl[i] = (p1 - k.nr + i) % k.rr;
        k.slot = in_i32(sl, k.nr);
        if (k.eb > 0) {
            std::vector<float> vis((size_t)k.eb * n_tok, -INFINITY);
            for (int t = 0; t < n_tok; ++t) for (int e = 0; e < k.eb && e < (p0 + t + 1) / m; ++e) vis[(size_t)t * k.eb + e] = 0.0f;
            k.vis = in_f32(vis, k.eb, n_tok);
        }
        comps[m] = k;
    }

    // ---- the streams ----
    ggml_tensor* x = ggml_get_rows(c, tok_embd_, g.inp);                // [E, n]
    ggml_tensor* X = ggml_reshape_2d(c, ggml_repeat_4d(c, ggml_reshape_3d(c, x, E, 1, n_tok), E, HC, n_tok, 1), (int64_t)E * HC, n_tok);
    static D4HcParams hcp;
    hcp = {HC, hp.d4_hc_iters, hp.d4_hc_eps};
    // a block's input from the streams, and how its output goes back. With 4 streams (DeepSeek V4), ggml's fused
    // hyper-connection ops (dsv4_hc_comb, _pre, _post), which run on the GPU; otherwise d4_hc_weights on the CPU.
    const bool fused = HC == 4;
    auto hc_in = [&](ggml_tensor* Xs, const Layer& L, int k, ggml_tensor** post, ggml_tensor** comb) {
        ggml_tensor* mix = ggml_mul_mat(c, L.d4_hc_fn[k], ggml_rms_norm(c, Xs, hp.rms_eps));       // [(2+HC)HC, n]
        ggml_tensor* X3 = ggml_reshape_3d(c, Xs, E, HC, n_tok);
        if (fused) {
            const size_t es = ggml_element_size(mix);
            auto lin = [&](int which) {                                  // raw * scale[which] + base, [HC, n]
                ggml_tensor* v = ggml_view_2d(c, mix, HC, n_tok, mix->nb[1], (size_t)which * HC * es);
                v = ggml_mul(c, v, ggml_view_1d(c, L.d4_hc_scale[k], 1, (size_t)which * ggml_element_size(L.d4_hc_scale[k])));
                return ggml_add(c, v, ggml_view_1d(c, L.d4_hc_base[k], HC, (size_t)which * HC * ggml_element_size(L.d4_hc_base[k])));
            };
            ggml_tensor* pre = ggml_scale_bias(c, ggml_sigmoid(c, lin(0)), 1.0f, hp.d4_hc_eps);
            *post = ggml_scale(c, ggml_sigmoid(c, lin(1)), 2.0f);
            *comb = ggml_dsv4_hc_comb(c, mix, L.d4_hc_scale[k], L.d4_hc_base[k], hp.d4_hc_eps, hp.d4_hc_iters);   // [j, k, n]
            return ggml_dsv4_hc_pre(c, X3, pre);                         // [E, n]
        }
        ggml_tensor* w = ggml_map_custom3(c, mix, L.d4_hc_base[k], L.d4_hc_scale[k], d4_hc_weights, 1, &hcp);
        g.cpu_ops.push_back(w);
        const size_t es = ggml_element_size(w);
        ggml_tensor* pre = ggml_view_2d(c, w, HC, n_tok, w->nb[1], 0);
        *post = ggml_view_2d(c, w, HC, n_tok, w->nb[1], (size_t)HC * es);
        *comb = ggml_view_3d(c, w, HC, HC, n_tok, (size_t)HC * es, w->nb[1], (size_t)2 * HC * es);   // [j, k, n]
        ggml_tensor* s = nullptr;
        for (int i = 0; i < HC; ++i) {
            ggml_tensor* v = ggml_mul(c, ggml_view_2d(c, X3, E, n_tok, X3->nb[2], (size_t)i * X3->nb[1]),
                                      ggml_view_2d(c, pre, 1, n_tok, pre->nb[1], (size_t)i * es));
            s = s ? ggml_add(c, s, v) : v;
        }
        return s;                                                        // [E, n]
    };
    auto hc_out = [&](ggml_tensor* Xs, ggml_tensor* y, ggml_tensor* post, ggml_tensor* comb) {
        ggml_tensor* X3 = ggml_reshape_3d(c, Xs, E, HC, n_tok);
        if (fused) return ggml_reshape_2d(c, ggml_dsv4_hc_post(c, ggml_cont(c, y), X3, post, comb), (int64_t)E * HC, n_tok);
        ggml_tensor* Xt = ggml_cont(c, ggml_permute(c, X3, 1, 0, 2, 3));                 // [HC (k), E, n]
        ggml_tensor* Ck = ggml_cont(c, ggml_permute(c, comb, 1, 0, 2, 3));               // [k, j, n]
        ggml_tensor* R  = ggml_mul_mat(c, Xt, Ck);                                       // [E, j, n]
        ggml_tensor* yr = ggml_repeat_4d(c, ggml_reshape_3d(c, ggml_cont(c, y), E, 1, n_tok), E, HC, n_tok, 1);
        ggml_tensor* pw = ggml_mul(c, yr, ggml_reshape_3d(c, ggml_cont(c, post), 1, HC, n_tok));
        return ggml_reshape_2d(c, ggml_add(c, R, pw), (int64_t)E * HC, n_tok);
    };

    // ---- the compressor: entries completed in this step, [D, ne] (null if none); ring writes queued ----
    auto compress = [&](const Layer& L, ggml_tensor* hs, const Comp& k, ggml_tensor* kvw, ggml_tensor* gw, ggml_tensor* ape,
                        ggml_tensor* nrm, ggml_tensor* rkv, ggml_tensor* rgate, int D) -> ggml_tensor* {
        const bool ov = k.m == 4;
        const int wid = ov ? 2 * D : D, S = ov ? 2 * k.m : k.m, ne = std::max(0, k.eb - k.ea);
        ggml_tensor* kvb = ggml_mul_mat(c, kvw, hs);                         // [wid, n]
        ggml_tensor* gb  = ggml_mul_mat(c, gw, hs);
        (void)L;
        // ring writes: the last nr positions' raw rows
        auto tail = [&](ggml_tensor* t) { return ggml_view_2d(c, t, wid, k.nr, t->nb[1], (size_t)(n_tok - k.nr) * t->nb[1]); };
        writes.push_back(ggml_set_rows(c, rkv, tail(kvb), k.slot));
        writes.push_back(ggml_set_rows(c, rgate, tail(gb), k.slot));
        if (ne == 0) return nullptr;
        ggml_tensor* skv = ggml_get_rows(c, ggml_concat(c, rkv, kvb, 1), k.idx);   // [wid, S ne]
        ggml_tensor* sg  = ggml_get_rows(c, ggml_concat(c, rgate, gb, 1), k.idx);
        sg = ggml_add(c, ggml_reshape_3d(c, sg, wid, k.m, (int64_t)(S / k.m) * ne), ape);   // + positional bias per slot
        ggml_tensor *kv3, *g3;                                                // [D, S, ne]
        if (ov) {
            // slots [0, m): the window before (its first D channels); [m, 2m): this window (its last D)
            ggml_tensor* k4 = ggml_reshape_4d(c, skv, wid, k.m, 2, ne);
            ggml_tensor* g4 = ggml_reshape_4d(c, sg, wid, k.m, 2, ne);
            const size_t ek = ggml_element_size(k4), eg = ggml_element_size(g4);
            auto half = [&](ggml_tensor* t4, int which, size_t es) {
                return ggml_view_3d(c, t4, D, k.m, ne, t4->nb[1], t4->nb[3], (size_t)which * (D * es + t4->nb[2]));
            };
            kv3 = ggml_concat(c, half(k4, 0, ek), half(k4, 1, ek), 1);
            g3  = ggml_concat(c, half(g4, 0, eg), half(g4, 1, eg), 1);
        } else {
            kv3 = ggml_reshape_3d(c, skv, D, S, ne);
            g3  = ggml_reshape_3d(c, sg, D, S, ne);
        }
        g3 = ggml_add(c, g3, ggml_reshape_3d(c, k.pad, 1, S, ne));         // padding (the first window's "before")
        ggml_tensor* gt = ggml_soft_max(c, ggml_cont(c, ggml_permute(c, g3, 1, 0, 2, 3)));   // [S, D, ne], over S
        ggml_tensor* kt = ggml_cont(c, ggml_permute(c, kv3, 1, 0, 2, 3));
        ggml_tensor* s  = ggml_reshape_2d(c, ggml_sum_rows(c, ggml_mul(c, kt, gt)), D, ne);   // [D, ne]
        s = rms_w(s, nrm);
        return ggml_reshape_2d(c, rope(ggml_reshape_3d(c, s, D, 1, ne), k.epos, true), D, ne);
    };
    // every entry so far, [D, eb]: the cache's (before ea) and this step's; this step's are written to the cache
    auto entries = [&](const Comp& k, ggml_tensor* cache, ggml_tensor* fresh, int D) -> ggml_tensor* {
        ggml_tensor* old = nullptr;
        if (k.ea > 0) {
            old = ggml_view_2d(c, cache, D, k.ea, cache->nb[1], 0);
            if (old->type != GGML_TYPE_F32) old = ggml_cast(c, old, GGML_TYPE_F32);
        }
        if (fresh) writes.push_back(ggml_set_rows(c, cache, fresh, k.eidx));
        if (!fresh) return old;
        return old ? ggml_concat(c, old, fresh, 1) : fresh;
    };

    for (int li = 0; li < (int)layers_.size(); ++li) {
        const Layer& L = layers_[li];
        const int m = hp.d4_ratio_at(li);
        const bool comp = m != 0;
        // ---- attention ----
        ggml_tensor *post, *comb;
        ggml_tensor* hs = rms_w(hc_in(X, L, 0, &post, &comb), L.attn_norm);        // [E, n]
        ggml_tensor* qr = rms_w(ggml_mul_mat(c, L.d4_q_a, hs), L.d4_q_a_norm);       // [QL, n]
        ggml_tensor* q  = ggml_rms_norm(c, ggml_reshape_3d(c, ggml_mul_mat(c, L.d4_q_b, qr), HD, H, n_tok), hp.rms_eps);
        q = rope(q, g.pos, comp);                                                  // [HD, H, n]
        ggml_tensor* kv = rms_w(ggml_mul_mat(c, L.d4_kv, hs), L.d4_kv_norm);
        kv = ggml_reshape_2d(c, rope(ggml_reshape_3d(c, kv, HD, 1, n_tok), g.pos, comp), HD, n_tok);
        ggml_tensor* Kw = ggml_get_rows(c, ggml_concat(c, L.d4_win, kv, 1), w_idx);   // [HD, nk]
        writes.push_back(ggml_set_rows(c, L.d4_win, ggml_view_2d(c, kv, HD, nw, kv->nb[1], (size_t)(n_tok - nw) * kv->nb[1]), w_slot));
        ggml_tensor* Ks = Kw;
        ggml_tensor* Ms = w_mask;                                                  // [keys, n]
        ggml_tensor *Ksel = nullptr, *Msel = nullptr;                              // CSA: [HD, K, n], [K, 1, n]
        if (comp) {
            const Comp& k = comps.at(m);
            ggml_tensor* fresh = compress(L, hs, k, L.d4_c_kv, L.d4_c_gate, L.d4_c_ape, L.d4_c_norm, L.d4_c_rkv, L.d4_c_rgate, HD);
            // CSA reads only the top_k entries a token picks: gathered straight from the cache (this step's written
            // first), not all of them converted every step. HCA attends to every entry: [HD, eb] in f32.
            ggml_tensor* ce = nullptr;
            if (m == 4 && k.eb > 0)
                ce = ggml_view_2d(c, fresh ? ggml_set_rows(c, L.d4_ce, fresh, k.eidx) : L.d4_ce, HD, k.eb, L.d4_ce->nb[1], 0);
            else if (m != 4) ce = entries(k, L.d4_ce, fresh, HD);              // (null: none yet)
            if (m == 4) {
                ggml_tensor* ifresh = compress(L, hs, k, L.d4_ic_kv, L.d4_ic_gate, L.d4_ic_ape, L.d4_ic_norm, L.d4_i_rkv, L.d4_i_rgate, ID);
                ggml_tensor* ie = entries(k, L.d4_ie, ifresh, ID);                 // [ID, eb]
                if (ce && ie) {
                    // the indexer: score every entry, keep the top_k per token
                    ggml_tensor* iq = rope(ggml_reshape_3d(c, ggml_mul_mat(c, L.d4_i_q_b, qr), ID, IH, n_tok), g.pos, true);
                    // per token: sum over heads of w[h] relu(entry . q[h]); scored in chunks of tokens, so the
                    // scores ([heads, entries] a token) of a long prompt never all exist at once
                    ggml_tensor* wts = ggml_scale(c, ggml_mul_mat(c, L.d4_i_proj, hs), 1.0f / std::sqrt((float)IH * ID));  // [IH, n]
                    const int K = std::min(hp.d4_itopk, k.eb);
                    const int tc = (int)std::max<int64_t>(1, std::min<int64_t>(n_tok, ((int64_t)1 << 25) / ((int64_t)k.eb * IH)));
                    ggml_tensor* top = nullptr;
                    for (int t0 = 0; t0 < n_tok; t0 += tc) {
                        const int nt = std::min(tc, n_tok - t0);
                        ggml_tensor* iqc = ggml_view_2d(c, iq, ID, (int64_t)IH * nt, iq->nb[1], (size_t)t0 * iq->nb[2]);
                        ggml_tensor* sc = ggml_relu_inplace(c, ggml_mul_mat(c, iqc, ie));                       // [IH nt, eb]
                        ggml_tensor* sp = ggml_permute(c, ggml_reshape_3d(c, sc, IH, nt, k.eb), 0, 2, 1, 3);   // [IH, eb, nt]
                        ggml_tensor* wc = ggml_reshape_3d(c, ggml_view_2d(c, wts, IH, nt, wts->nb[1], (size_t)t0 * wts->nb[1]), IH, 1, nt);
                        ggml_tensor* score = ggml_reshape_2d(c, ggml_mul_mat(c, ggml_cont(c, sp), wc), k.eb, nt);
                        score = ggml_add(c, score, ggml_view_2d(c, k.vis, k.eb, nt, k.vis->nb[1], (size_t)t0 * k.vis->nb[1]));
                        ggml_tensor* tk = ggml_cont(c, ggml_top_k(c, score, K));                                // [K, nt]
                        top = top ? ggml_concat(c, top, tk, 1) : tk;
                    }
                    Ksel = ggml_reshape_3d(c, ggml_get_rows(c, ce, ggml_reshape_1d(c, top, (int64_t)K * n_tok)), HD, K, n_tok);
                    Msel = ggml_reshape_3d(c, ggml_get_rows(c, ggml_reshape_3d(c, k.vis, 1, k.eb, n_tok), top), K, 1, n_tok);
                }
            } else if (ce) {                                                       // HCA: every entry, masked by position
                Ks = ggml_concat(c, Kw, ce, 1);
                Ms = ggml_concat(c, w_mask, k.vis, 0);
            }
        }
        // logits [keys, n, H]; a sink per head; one shared head of keys = values
        const float scale = 1.0f / std::sqrt((float)HD);
        ggml_tensor* qp = ggml_permute(c, q, 0, 2, 1, 3);                         // [HD, n, H]
        ggml_tensor* lg = ggml_add(c, ggml_mul_mat(c, Ks, qp), ggml_reshape_3d(c, Ms, Ms->ne[0], n_tok, 1));
        const int64_t Kn = Ks->ne[1];
        int64_t Kc = 0;
        if (Ksel) {
            ggml_tensor* lc = ggml_add(c, ggml_mul_mat(c, Ksel, q), Msel);        // [K, H, n]
            Kc = lc->ne[0];
            lg = ggml_concat(c, lg, ggml_cont(c, ggml_permute(c, lc, 0, 2, 1, 3)), 0);   // [Kn + K, n, H]
        }
        ggml_tensor* pr = ggml_soft_max_ext(c, lg, nullptr, scale, 0.0f);
        ggml_soft_max_add_sinks(pr, L.sinks);
        ggml_tensor* ps = ggml_view_3d(c, pr, Kn, n_tok, H, pr->nb[1], pr->nb[2], 0);
        // (contiguous: CUDA's matrix-vector kernel needs the rows' stride even when the keys are, and Kn + K may not be)
        if (Ksel) ps = ggml_cont(c, ps);
        ggml_tensor* out = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, Ks)), ps);   // [HD, n, H]
        if (Ksel) {
            ggml_tensor* pc = ggml_cont(c, ggml_permute(c, ggml_view_3d(c, pr, Kc, n_tok, H, pr->nb[1], pr->nb[2], (size_t)Kn * ggml_element_size(pr)), 0, 2, 1, 3));   // [K, H, n]
            ggml_tensor* oc = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, Ksel, 1, 0, 2, 3)), pc);   // [HD, H, n]
            out = ggml_add(c, out, ggml_permute(c, oc, 0, 2, 1, 3));
        }
        out = ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));                    // [HD, H, n]
        out = rope(out, pos_neg, comp);                                           // rotated back by its own position
        // grouped output projection: each group of heads down to OL, then all of them up to E
        const int64_t per = (int64_t)H * HD / OG;
        ggml_tensor* og = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, out, per, OG, n_tok), 0, 2, 1, 3));   // [per, n, OG]
        ggml_tensor* oa = ggml_mul_mat(c, ggml_reshape_3d(c, L.d4_o_a, per, OL, OG), og);   // [OL, n, OG]
        ggml_tensor* ao = ggml_mul_mat(c, L.d4_o_b, ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, oa, 0, 2, 1, 3)), (int64_t)OG * OL, n_tok));
        X = hc_out(X, ao, post, comb);
        // ---- experts ----
        ggml_tensor* hf = rms_w(hc_in(X, L, 1, &post, &comb), L.ffn_norm);
        X = hc_out(X, ffn_block(c, g, L, hf, n_tok, want_routing), post, comb);
    }
    if (!g.orders.empty()) {
        ggml_tensor* r = g.orders[0];
        for (size_t l = 1; l < g.orders.size(); ++l) r = ggml_concat(c, r, g.orders[l], 1);
        ggml_set_output(r); ggml_build_forward_expand(g.gf, r); g.routing = r;
    }
    // the last mixer: the streams into one (sigmoid weights, no Sinkhorn), then the final norm
    ggml_tensor* mix = ggml_mul_mat(c, d4_out_fn_, ggml_rms_norm(c, X, hp.rms_eps));   // [HC, n]
    ggml_tensor* pre = ggml_scale_bias(c, ggml_sigmoid(c, ggml_add(c, ggml_mul(c, mix, d4_out_scale_), d4_out_base_)), 1.0f, hp.d4_hc_eps);
    {
        ggml_tensor* X3 = ggml_reshape_3d(c, X, E, HC, n_tok);
        ggml_tensor* s = nullptr;
        for (int i = 0; i < HC; ++i) {
            ggml_tensor* v = ggml_mul(c, ggml_view_2d(c, X3, E, n_tok, X3->nb[2], (size_t)i * X3->nb[1]),
                                      ggml_view_2d(c, pre, 1, n_tok, pre->nb[1], (size_t)i * ggml_element_size(pre)));
            s = s ? ggml_add(c, s, v) : v;
        }
        x = rms_w(s, out_norm_);
    }
    if (want_hidden) { g.hidden = x; ggml_set_output(x); }
    n_logits = std::max(1, std::min(n_logits, n_tok));
    ggml_tensor* last = ggml_view_2d(c, x, E, n_logits, x->nb[1], (size_t)(n_tok - n_logits) * x->nb[1]);
    g.logits = ggml_mul_mat(c, output_, last);
    ggml_set_output(g.logits);
    ggml_build_forward_expand(g.gf, g.logits);
    for (ggml_tensor* w : writes) ggml_build_forward_expand(g.gf, w);   // (after everything that reads the memory)
    return g;
}

// The draft block's best token and its probability, worked out where the logits are (the GPU): a guess then copies
// 8 bytes back instead of the whole row (1 MB for a 248K-word vocabulary), and the CPU doesn't scan it. The
// probability is the softmax's at the best token, as Speculator::step worked it out from the row.
static bool mtp_gpu_pick() { static const bool on = !(std::getenv("TIERLM_MTP_GPU_PICK") && !std::strcmp(std::getenv("TIERLM_MTP_GPU_PICK"), "0")); return on; }
void Model::mtp_pick_nodes(ggml_context* c, Graph& g) {
    if (!mtp_gpu_pick()) return;
    const int64_t V = g.logits->ne[0];
    g.top = ggml_argmax(c, g.logits);                                                // [1] I32
    ggml_tensor* sm = ggml_soft_max(c, g.logits);                                     // [V, 1]
    g.top_p = ggml_get_rows(c, ggml_reshape_2d(c, sm, 1, V), g.top);                  // [1, 1]
    ggml_set_output(g.top); ggml_set_output(g.top_p);
    ggml_build_forward_expand(g.gf, g.top); ggml_build_forward_expand(g.gf, g.top_p);
}

Model::Graph Model::build_mtp(int n_tok, int n_past, std::vector<uint8_t>* mem, bool images) {
    const Hparams& hp = hp_;
    const Layer& L = *mtp_;
    const int n_kv = kv_span(n_past + n_tok);
    Graph g;
    std::vector<uint8_t>& gm = mem ? *mem : graph_mem(2, n_tok);
    ggml_init_params ip{ gm.size(), gm.data(), /*no_alloc=*/true };
    ggml_context* c = g.ctx = ggml_init(ip);
    g.gf = ggml_new_graph_custom(c, kGraphSize, false);
    g.n_tok = n_tok;
    g.inp = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);  ggml_set_input(g.inp);
    // Rotary positions apart from the cache's places: after an image the conversation's positions run ahead of its
    // places (see step), and an image's own words have 3-part positions and their own embeddings (`images`: a
    // prompt step with image words in it).
    g.mrope = images && hp.mrope;
    g.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, g.mrope ? 4 * n_tok : n_tok);  ggml_set_input(g.pos);
    g.cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);  ggml_set_input(g.cells);
    if (images) {
        g.img = ggml_new_tensor_2d(c, GGML_TYPE_F32, hp.n_embd, n_tok);  ggml_set_input(g.img);
        g.keep = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n_tok);         ggml_set_input(g.keep);
    }
    g.h_in = ggml_new_tensor_2d(c, GGML_TYPE_F32, hp.hidden_width(), n_tok);  ggml_set_input(g.h_in);
    if (flash_attn_ || hp.nemochonk) { g.mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv, n_tok); ggml_set_input(g.mask); }
    auto embed = [&] {                                            // the tokens' embeddings, images' words in their places
        ggml_tensor* e = ggml_get_rows(c, L.mtp_embd ? L.mtp_embd : tok_embd_, g.inp);
        return g.img ? ggml_add(c, ggml_mul(c, e, g.keep), g.img) : e;
    };
    if (hp.hc) {
        // Flash-Next: the model's hc copies (before its last mixer) are normed one by one; each copy, beside the
        // normed embedding, goes through eh_proj, which gives the block's own hc copies. Then one full-attention
        // block with its stream mixers, as in the model, and the block's own last mixer before the output head.
        // Its copies stand in for the model's, to draft further ahead.
        const int HC = hp.hc, E = hp.n_embd;
        auto gnorm = [&](ggml_tensor* t, ggml_tensor* w) {                  // RMS norm over each copy, times w
            return hc_norm(c, g.gf, t, w, E, HC, n_tok, hp.rms_eps);
        };
        auto mix = [&](ggml_tensor* X, ggml_tensor* nw, ggml_tensor* down, ggml_tensor* up, ggml_tensor* injw, ggml_tensor** inj,
                       ggml_tensor* di = nullptr) {
            return hc_read(c, gnorm(X, nw), down, up, injw, inj, di, HC, E, n_tok, strided_views_ok(), g.gf, hc_pre_);
        };
        auto add = [&](ggml_tensor* X, ggml_tensor* y, ggml_tensor* inj) { return hc_inject(c, X, y, inj, HC, E, n_tok); };
        ggml_tensor* e = ggml_mul(c, ggml_rms_norm(c, embed(), hp.rms_eps), L.enorm);              // [E, n_tok]
        ggml_tensor* e3 = ggml_repeat_4d(c, ggml_reshape_3d(c, e, E, 1, n_tok), E, HC, n_tok, 1);   // [E, HC, n_tok]
        ggml_tensor* hn = ggml_reshape_3d(c, gnorm(g.h_in, L.hnorm), E, HC, n_tok);
        ggml_tensor* x = ggml_mul_mat(c, L.eh_proj, ggml_concat(c, e3, hn, 0));                      // [E, HC, n_tok]
        x = ggml_reshape_2d(c, x, (int64_t)E * HC, n_tok);
        ggml_tensor* inj = nullptr;
        ggml_tensor* h = mix(x, L.hc_a_norm, L.hc_a_down, L.hc_a_up, L.hc_a_inj, &inj, L.hc_a_di);
        x = add(x, attn_block(c, g, L, h, n_tok, n_past), inj);
        h = mix(x, L.hc_f_norm, L.hc_f_down, L.hc_f_up, L.hc_f_inj, &inj, L.hc_f_di);
        x = add(x, ffn_block(c, g, L, h, n_tok, false), inj);
        g.hidden = ggml_cont(c, x); ggml_set_output(g.hidden); ggml_build_forward_expand(g.gf, g.hidden);   // [HC * E, n_tok]
        ggml_tensor* o = whole(c, mix(x, L.hc_head_norm, L.hc_head_down, L.hc_head_up, nullptr, nullptr));   // [E, n_tok]
        ggml_tensor* last = ggml_view_2d(c, o, E, 1, o->nb[1], (size_t)(n_tok - 1) * o->nb[1]);
        g.logits = ggml_mul_mat(c, L.head ? L.head : output_, last);
        ggml_set_output(g.logits);
        ggml_build_forward_expand(g.gf, g.logits);
        mtp_pick_nodes(c, g);
        return g;
    }

    ggml_tensor* e = ggml_mul(c, ggml_rms_norm(c, embed(), hp.rms_eps), L.enorm);
    ggml_tensor* hn = ggml_mul(c, ggml_rms_norm(c, g.h_in, hp.rms_eps), L.hnorm);
    ggml_tensor* x = ggml_mul_mat(c, L.eh_proj, ggml_concat(c, e, hn, 0));  // [n_embd, n_tok]
    ggml_tensor* h = ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.attn_norm);
    if (hp.nemochonk) {
        // NemoChonk's MTP block: one stream; its sparse MQA, then its experts on the block's input (the shortcut,
        // normed its own way) with the shared expert on the stream after the attention
        ggml_tensor* sh = L.nc_short_norm ? ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.nc_short_norm) : nullptr;
        x = ggml_add(c, x, attn_nc(c, g, L, h, n_tok, n_past));
        h = ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.ffn_norm);
        x = ggml_add(c, x, sh ? ffn_block(c, g, L, sh, n_tok, false, nullptr, h) : ffn_block(c, g, L, h, n_tok, false));
    } else {
    x = ggml_add(c, x, attn_block(c, g, L, h, n_tok, n_past));
    h = ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.ffn_norm);
    x = ggml_add(c, x, ffn_block(c, g, L, h, n_tok, false));
    }
    x = ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.head_norm ? L.head_norm : out_norm_);
    g.hidden = x; ggml_set_output(x);
    ggml_tensor* last = ggml_view_2d(c, x, hp.n_embd, 1, x->nb[1], (size_t)(n_tok - 1) * x->nb[1]);
    g.logits = ggml_mul_mat(c, L.head ? L.head : output_, last);
    ggml_set_output(g.logits);
    ggml_build_forward_expand(g.gf, g.logits);
    mtp_pick_nodes(c, g);
    return g;
}

std::vector<float> Model::mtp_eval(const int32_t* ids, const float* h, int n_tok, int pos0, int n_threads, std::vector<float>* h_out,
                                   MtpOut want, MtpPick* pick) {
    using pclk = std::chrono::steady_clock;
    const auto p0 = pclk::now();
    if (!mtp_) throw std::runtime_error("this model has no MTP draft block loaded");
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // another loaded model waits for this step
    if (pos0 + n_tok > max_ctx_) throw std::runtime_error("MTP: past the end of the context");
    release_pending();
    const Hparams& hp = hp_;
    // One token (each guess, and catching up after a check that kept none): the kept plan, run again (see Plan).
    // A few tokens (catching up after a check): a second plan, so the main scheduler keeps the check's graph placed.
    bool any_image = false;                                       // (image words: a prompt step, built for them)
    for (int i = 0; i < n_tok; ++i) any_image = any_image || is_image_id(ids[i]);
    if (!any_image && mtpk_.sched && n_tok > mtpk_w_ && n_tok <= 9) {   // a few tokens, as many at a time as the plan takes
        std::vector<float> lg, part;
        if (h_out) h_out->clear();
        for (int off = 0; off < n_tok; off += mtpk_w_) {
            const int k = std::min(mtpk_w_, n_tok - off);
            lg = mtp_eval(ids + off, h + (size_t)off * hp.hidden_width(), k, pos0 + off, n_threads, h_out ? &part : nullptr,
                          off + k >= n_tok ? want : MtpOut::Nothing, pick);
            if (h_out) h_out->insert(h_out->end(), part.begin(), part.end());
        }
        return lg;
    }
    Plan* const P = any_image ? nullptr : n_tok == 1 && mtp1_.sched ? &mtp1_ : n_tok > 1 && n_tok <= mtpk_w_ && mtpk_.sched ? &mtpk_ : nullptr;
    const bool plan = P != nullptr;
    ReuseKey key{kv_span(pos0 + n_tok)};
    key.n_tok = n_tok;
    ggml_backend_sched* sc = plan ? P->sched : sched_;
    const bool rebuilt = plan && !(P->g.ctx && P->key == key);
    if (plan && !(P->g.ctx && P->key == key)) {
        drop_plan(*P);
        P->g = build_mtp(n_tok, pos0, &P->mem);
        P->g.kept = true;
        P->key = key;
        ggml_backend_sched_reset(sc);
        if (!ggml_backend_sched_alloc_graph(sc, P->g.gf)) { drop_plan(*P); throw std::runtime_error("failed to allocate compute memory"); }
    }
    Graph built;
    if (!plan) {
        built = build_mtp(n_tok, pos0, nullptr, any_image);
        drop_reuse();
        ggml_backend_sched_reset(sched_);
        if (!ggml_backend_sched_alloc_graph(sched_, built.gf)) { ggml_free(built.ctx); throw std::runtime_error("failed to allocate compute memory"); }
    }
    Graph& g = plan ? P->g : built;
    // Each place's rotary position: the conversation's own (they run ahead of the places after an image, whose
    // words have 3-part positions); for the guesses, which the model hasn't read yet, the positions that follow.
    {
        static const std::vector<std::array<int, 3>> none;
        const auto& sr = seq_rope_.empty() ? none : seq_rope_[0];
        const int have = (int)sr.size(), next = seq_next_.empty() ? have : seq_next_[0];
        std::vector<int32_t> cells(n_tok), pos(g.mrope ? 4 * (size_t)n_tok : n_tok, 0);
        for (int i = 0; i < n_tok; ++i) {
            const int at = pos0 + i;
            cells[i] = at;
            if (at >= have && is_image_id(ids[i])) { if (!plan) ggml_free(g.ctx); throw std::runtime_error("MTP: an image's words the model hasn't read"); }
            const std::array<int, 3> r = at < have ? sr[at] : std::array<int, 3>{next + at - have, next + at - have, next + at - have};
            pos[i] = r[0];
            if (g.mrope) { pos[n_tok + i] = r[1]; pos[2 * n_tok + i] = r[2]; }
        }
        // (an input no step reads has no memory: NemoChonk's draft block uses no positions)
        if (g.cells->buffer) ggml_backend_tensor_set(g.cells, cells.data(), 0, sizeof(int32_t) * n_tok);
        if (g.pos->buffer) ggml_backend_tensor_set(g.pos, pos.data(), 0, sizeof(int32_t) * pos.size());
    }
    if (g.img) {                                                  // images: their words replace the embeddings
        std::vector<int32_t> tid(ids, ids + n_tok);
        std::vector<float> keep(n_tok, 1.0f), words((size_t)hp.n_embd * n_tok, 0.0f);
        for (int t = 0; t < n_tok; ++t) {
            if (!is_image_id(ids[t])) continue;
            const ImageRec* im = image_of(ids[t]);
            if (!im) { ggml_free(g.ctx); throw std::runtime_error("an image this conversation refers to is no longer known; send it again"); }
            std::copy_n(im->words.data() + (size_t)(ids[t] - im->first) * hp.n_embd, hp.n_embd, words.data() + (size_t)t * hp.n_embd);
            tid[t] = 0; keep[t] = 0.0f;
        }
        ggml_backend_tensor_set(g.inp, tid.data(), 0, sizeof(int32_t) * n_tok);
        ggml_backend_tensor_set(g.keep, keep.data(), 0, sizeof(float) * n_tok);
        ggml_backend_tensor_set(g.img, words.data(), 0, sizeof(float) * words.size());
    } else ggml_backend_tensor_set(g.inp, ids, 0, sizeof(int32_t) * n_tok);
    ggml_backend_tensor_set(g.h_in, h, 0, sizeof(float) * (size_t)hp.hidden_width() * n_tok);
    kv_ensure(kv_span(pos0 + n_tok));                              // (0.9.13: the draft block's cache grows too, see kv_grow_)
    if (g.mask) {
        const int n_kv = kv_span(pos0 + n_tok);                    // padded columns are future: -inf
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> mask((size_t)n_kv * n_tok);
        for (int t = 0; t < n_tok; ++t) {                         // (row t: columns up to pos0 + t seen, the rest not)
            ggml_fp16_t* row = mask.data() + (size_t)t * n_kv;
            const int seen = std::min(n_kv, std::max(0, pos0 + t + 1));
            std::fill(row, row + seen, zero);
            std::fill(row + seen, row + n_kv, ninf);
        }
        ggml_backend_tensor_set(g.mask, mask.data(), 0, sizeof(ggml_fp16_t) * mask.size());
    }
    set_n_threads(cpu_, n_threads);
    const auto p1 = pclk::now();
    if (ggml_backend_sched_graph_compute(sc, g.gf) != GGML_STATUS_SUCCESS) {
        if (plan) drop_plan(*P); else ggml_free(g.ctx);
        throw std::runtime_error("graph compute failed");
    }
    if (std::getenv("TIERLM_PROFILE")) ggml_backend_sched_synchronize(sc);   // (so compute and read-out are timed apart)
    const auto p2 = pclk::now();
    std::vector<float> out;
    if (want == MtpOut::Pick && pick && g.top && g.top_p) {       // the best token and its probability: 8 bytes
        ggml_backend_tensor_get(g.top, &pick->tok, 0, sizeof(int32_t));
        ggml_backend_tensor_get(g.top_p, &pick->p, 0, sizeof(float));
    } else if (want != MtpOut::Nothing) {
        read_out(g.logits, out, hp.n_vocab);
        if (want == MtpOut::Pick && pick) {                       // (TIERLM_MTP_GPU_PICK=0: worked out here)
            const float* lg = out.data();
            int32_t d = 0;
            for (int i = 1; i < hp.n_vocab; ++i) if (lg[i] > lg[d]) d = i;
            double sum = 0.0;                                     // (tokens e^-20 below the best add nothing that matters)
            for (int i = 0; i < hp.n_vocab; ++i) if (lg[i] > lg[d] - 20.0f) sum += std::exp((double)(lg[i] - lg[d]));
            pick->tok = d; pick->p = (float)(1.0 / sum);
            out.clear();
        }
    }
    if (h_out) {
        h_out->resize((size_t)hp.hidden_width() * n_tok);
        ggml_backend_tensor_get(g.hidden, h_out->data(), 0, sizeof(float) * h_out->size());
    }
    if (std::getenv("TIERLM_PROFILE") && n_tok == 1) {           // every 64 one-token steps: where their time went
        auto& q = prof_mtp_;
        const auto p3 = pclk::now();
        auto msd = [](pclk::time_point a, pclk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        q.calls++; q.rebuilt += rebuilt; q.inputs += msd(p0, p1); q.compute += msd(p1, p2); q.out += msd(p2, p3);
        q.splits += ggml_backend_sched_get_n_splits(sc);
        if (q.calls >= 64) {
            const double n = q.calls;
            std::fprintf(stderr, "profile: draft block, %d one-token steps (%s): %.2f ms each = inputs %.2f + compute %.2f + read out %.2f; "
                         "%.1f splits; graph laid out again %d times\n", q.calls, want == MtpOut::Logits ? "whole row" : want == MtpOut::Pick ? (g.top ? "best token from the GPU" : "best token here") : "nothing back",
                         (q.inputs + q.compute + q.out) / n, q.inputs / n, q.compute / n, q.out / n, q.splits / n, q.rebuilt);
            q = {};
        }
    }
    if (!plan) ggml_free(g.ctx);
    return out;
}

// Streamed prompt batches. With a prompt batch big enough for the GPU to do the RAM experts' work (cold_offload_min_),
// ggml's scheduler copies each split layer's RAM experts over just before the layer, and the card waits for the copy:
// Flash-Next on the RTX 5090 (30 GB of them, pinned), about 0.9 s of each 2,048- or 4,096-token batch. Here they go
// into one of two VRAM slots on a second queue of the card instead, the next layer's while this one computes. A
// layer's slot is filled again (for the layer two on) once its RAM experts' result is made; the card waits for a
// layer's copy only when it gets there. One CUDA card, layers whose RAM part is pinned (not read from the file).
// TIERLM_STREAM=0: as before.
void Model::setup_stream() {
    if (const char* e = std::getenv("TIERLM_STREAM"); e && !std::strcmp(e, "0")) return;
    if (gpus_.size() != 1 || main_ == cpu_) return;
    ggml_backend_dev_t dev = ggml_backend_get_device(gpus_[0]);
    if (!cuda_like(ggml_backend_dev_name(dev))) return;
    size_t dev_total = 0;
    {   size_t fr = 0;
        ggml_backend_dev_memory(dev, &fr, &dev_total);
    }
    ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
    if (!host) return;
    ggml_backend_buffer_type_t vbuft = ggml_backend_get_default_buffer_type(gpus_[0]);
    auto bytes_of = [&](const ggml_tensor* t) -> size_t { return t ? GGML_PAD(ggml_backend_buft_get_alloc_size(vbuft, t), 256) : 0; };   // (CUDA pads quantized rows)
    std::vector<int> ls;
    size_t per = 0;
    for (int i = 0; i < (int)layers_.size(); ++i) {
        const Layer& L = layers_[i];
        if (!L.map_hot || L.cold_mapped || !L.down_xc || !L.down_xc->buffer) continue;
        if (ggml_backend_buffer_get_type(L.down_xc->buffer) != host) continue;   // (not pinned)
        ls.push_back(i);
        per = std::max(per, bytes_of(L.gate_up_xc) + bytes_of(L.gate_xc) + bytes_of(L.up_xc) + bytes_of(L.down_xc));
    }
    if (ls.size() < 2) return;
    {   // 24 GB cards and up: the two slots hold the biggest layer's RAM experts, about 1 GB each for Flash-Next. A
        // looped model (Inkling 2) on smaller cards too, when the slots are small (an eighth of the card at most):
        // without them its loop's RAM experts are worked out by the CPU on every pass of a prompt. Inkling 2 Mini
        // UD-Q8_K_XL held to 16 GB of an RTX 5090 (8 to 12 GB of experts in RAM, 4 threads): 3.1 s a 256-token step
        // that way, 0.39 s streamed (0.19 s all in VRAM), the same answers; replies 38-40 tok/s either way.
        const char* e = std::getenv("TIERLM_STREAM");
        const bool ok = dev_total >= ((size_t)23 << 30) || (hp_.looped() && 2 * per <= dev_total / 8);
        if (!ok && !(e && !std::strcmp(e, "1"))) return;
    }
    // The turns: the streamed layers' visits in the order they run (a loop's layers once a pass)
    std::vector<int> visits;
    {
        const std::set<int> in(ls.begin(), ls.end());
        auto add = [&](int i) { if (in.count(i)) visits.push_back(i); };
        const Hparams& hp = hp_;
        if (hp.looped()) {
            for (int i = 0; i < hp.loop_lo; ++i) add(i);
            for (int p = 0; p < hp.loop_passes; ++p) for (int i = hp.loop_lo; i < hp.loop_hi; ++i) add(i);
            for (int i = hp.loop_hi; i < hp.n_layer; ++i) add(i);
        } else visits = ls;
    }
    static const bool dbg = std::getenv("TIERLM_STREAM_DEBUG") != nullptr;
    if (dbg) std::fprintf(stderr, "stream: %zu layers, %zu bytes a slot\n", ls.size(), per);
    Stream& S = stream_;
    S.copy = ggml_backend_dev_init(dev, nullptr);
    S.ev[0] = S.copy ? ggml_backend_event_new(dev) : nullptr;
    S.ev[1] = S.copy ? ggml_backend_event_new(dev) : nullptr;
    S.buf = S.ev[0] && S.ev[1] ? ggml_backend_buft_alloc_buffer(vbuft, 2 * per) : nullptr;
    if (!S.buf) {
        std::fprintf(stderr, "note: long prompts: no second GPU queue or no room for its two slots (%.0f MB); copied as before\n", 2.0 * per / 1048576.0);
        for (auto*& e : S.ev) { if (e) ggml_backend_event_free(e); e = nullptr; }
        if (S.copy) ggml_backend_free(S.copy);
        S.copy = nullptr;
        return;
    }
    if (dbg) std::fprintf(stderr, "stream: queue, events and slots made\n");
    ggml_init_params ip{ 8 * visits.size() * ggml_tensor_overhead() + 1024, nullptr, /*no_alloc=*/true };
    S.ctx = ggml_init(ip);
    char* base = (char*)ggml_backend_buffer_get_base(S.buf);
    size_t zero_need = 0;
    for (int i : ls) layers_[i].stream_turn = 0;                     // (streamed: see visits for when)
    for (size_t k = 0; k < visits.size(); ++k) {
        Layer& L = layers_[visits[k]];
        size_t off = (k % 2) * per;
        S.pads.emplace_back();
        auto slot = [&](const ggml_tensor* src) -> ggml_tensor* {
            if (!src) return nullptr;
            ggml_tensor* t = ggml_dup_tensor(S.ctx, src);
            ggml_backend_tensor_alloc(S.buf, t, base + off);
            // CUDA pads a quantized tensor whose rows aren't a multiple of 512 wide and its matrix kernels read the
            // padding expecting zeros; the two layers sharing a slot lay out differently, so one's padding can hold
            // the other's weights (read as NaN scales: the reply came out as "!!!!"). Zeroed after each copy.
            const size_t pad = ggml_backend_buft_get_alloc_size(vbuft, src) - ggml_nbytes(src);
            if (pad > 0) {
                ggml_tensor* p = ggml_new_tensor_1d(S.ctx, GGML_TYPE_I8, (int64_t)pad);
                ggml_backend_tensor_alloc(S.buf, p, (char*)t->data + ggml_nbytes(src));
                S.pads.back().push_back(p);
                zero_need = std::max(zero_need, pad);
            }
            off += bytes_of(src);
            return t;
        };
        S.slots.push_back({slot(L.gate_up_xc), slot(L.gate_xc), slot(L.up_xc), slot(L.down_xc)});
        if (dbg && (k == 0 || k + 1 == visits.size())) std::fprintf(stderr, "stream: turn %zu (layer %d)'s slot tensors made\n", k, visits[k]);
    }
    if (zero_need) {
        S.zeros = ggml_backend_buft_alloc_buffer(host, zero_need);
        if (!S.zeros) { std::fprintf(stderr, "note: long prompts: no pinned memory for the slots' padding; copied as before\n"); return; }
        ggml_backend_buffer_clear(S.zeros, 0);
    }
    S.layers = ls;
    S.visits = visits;
    S.bytes = 2 * per;
    if (visits.size() > ls.size())
        std::fprintf(stderr, "long prompts: %zu split layers' RAM experts streamed through two %.0f MB VRAM slots, %zu times a step (the loop's passes)\n",
                     ls.size(), per / 1048576.0, visits.size());
    else
        std::fprintf(stderr, "long prompts: %zu split layers' RAM experts streamed through two %.0f MB VRAM slots\n", ls.size(), per / 1048576.0);
}

bool Model::stream_ready(int n_tok) const {
    static const int offload_batch = [] { const char* e = getenv("GGML_OP_OFFLOAD_MIN_BATCH"); return e ? atoi(e) : 32; }();
    return !stream_.layers.empty() && stream_.buf && n_tok >= std::max(offload_batch, stream_min_) &&
           !std::getenv("TIERLM_OPPROF") && !std::getenv("TIERLM_TRACE");
}

void Model::stream_send(int turn) {
    if (turn < 0 || turn >= (int)stream_.visits.size()) return;
    const Layer& L = layers_[stream_.visits[turn]];
    const auto& sl = stream_.slots[turn];
    const std::pair<ggml_tensor*, ggml_tensor*> parts[4] = { {sl[0], L.gate_up_xc}, {sl[1], L.gate_xc},
                                                             {sl[2], L.up_xc}, {sl[3], L.down_xc} };
    for (auto [dst, src] : parts)
        if (dst && src) { ggml_backend_tensor_set_async(stream_.copy, dst, src->data, 0, ggml_nbytes(src)); stream_sent_ += (double)ggml_nbytes(src); }
    const void* z = stream_.zeros ? ggml_backend_buffer_get_base(stream_.zeros) : nullptr;
    for (ggml_tensor* p : stream_.pads[turn]) if (z) ggml_backend_tensor_set_async(stream_.copy, p, z, 0, ggml_nbytes(p));
    ggml_backend_event_record(stream_.ev[turn % 2], stream_.copy);
}

// Reserves compute memory once, for the largest steps there will ever be, so it is not planned again on every token:
// a full batch at the end of the longest span it is read over and, in a longer context, the last (smaller) batch at
// the context's end. The memory goes with tokens + tokens x span + span, so between those two it is never more.
// Then the check of guesses, whose graph is kept on this scheduler (check_main_): 5 tokens wide (a DFlash drafter: its block), when that is a small
// part of the card (1/32: on a small card the memory holds weights that matter more, and a check that needs more
// makes the scheduler grow when it comes, as before); check_width_ becomes the widest check that fits in what is
// reserved by then, so a wider one is only made where it costs nothing.
// probe (TIERLM_MEM_PROBE=1, developers): prints what steps of other sizes would need, without reserving them.
bool Model::reserve_worst(bool probe) {
    const int n_res = std::min(batch_, max_ctx_);
    std::vector<std::pair<int, int>> steps;                        // (tokens, where the cache ends)
    if (probe) {
        for (int end : {16384, 65536, 131072, 262144})
            for (int n : {256, 1024, 2048, 4096, 8192})
                if (end <= max_ctx_ && n <= end) steps.push_back({n, end});
    } else if (hp_.dsv4 || batch_span_ <= 0 || max_ctx_ <= batch_span_) {
        steps.push_back({n_res, max_ctx_});
    } else {
        steps.push_back({n_res, std::max(n_res, batch_span_)});
        const int G = batch_gran_;
        int b = G;
        while (b + G <= batch_ && (int64_t)(b + G) * max_ctx_ <= (int64_t)batch_ * batch_span_) b += G;
        steps.push_back({std::min(b, max_ctx_), max_ctx_});
    }
    // (split context memory in pieces: long contexts' prompt steps are smaller, see kv_stream_batch_cap)
    if (!probe) for (auto& st : steps) st.first = std::max(1, std::min(st.first, kv_stream_batch_cap(kv_span(st.second))));
    static const bool dbg = std::getenv("TIERLM_STREAM_DEBUG") != nullptr;
    const int nb = ggml_backend_sched_get_n_backends(sched_);
    // What a graph would need on the first GPU. Measuring lets go of the scheduler's own memory when the graph is
    // bigger than it (ggml frees the buffer it would have to grow), so everything is measured first and reserved last.
    auto gpu_size = [&](ggml_cgraph* gf) -> size_t {
        std::vector<size_t> sizes((size_t)nb, 0);
        ggml_backend_sched_reserve_size(sched_, gf, sizes.data());
        ggml_backend_sched_reset(sched_);
        for (int i = 0; i < nb; ++i) if (!gpus_.empty() && ggml_backend_sched_get_backend(sched_, i) == gpus_[0]) return sizes[i];
        return 0;
    };
    auto step_graph = [&](int n, int end) {
        qsa_long_ = qsa_gpu_ = !qsa_.empty() && kv_span(end) % qsa_[0].ratio == 0;   // (QSA: room for the GPU's masks)
        stream_on_ = stream_ready(n);
        if (dbg) std::fprintf(stderr, "stream: building the graph of %d tokens ending at %d (streamed: %d)\n", n, end, (int)stream_on_);
        Graph g = hp_.dsv4 ? build_dsv4(n, end - n, true, 1, false, nullptr) : build(n, end, true);
        qsa_long_ = qsa_gpu_ = stream_on_ = false;
        pin_cpu_layers(g);
        return g;
    };
    auto check_graph = [&](int w) {
        qsa_long_ = qsa_gpu_ = !qsa_.empty() && max_ctx_ % qsa_[0].ratio == 0;
        Graph g = build(w, max_ctx_, true, w, true, w, nullptr, &check_mem(w));
        qsa_long_ = qsa_gpu_ = false;
        pin_cpu_layers(g);
        return g;
    };
    auto check_size = [&](int w) -> size_t { Graph g = check_graph(w); const size_t sz = gpu_size(g.gf); ggml_free(g.ctx); return sz; };
    const bool checks = check_main_ && !hp_.dsv4 && !gpus_.empty();
    if (probe) {
        for (auto [n, end] : steps) {
            Graph g = step_graph(n, end);
            std::fprintf(stderr, "probe: %5d tokens ending at %6d: %.0f MB of VRAM\n", n, end, gpu_size(g.gf) / 1048576.0);
            ggml_free(g.ctx);
        }
        if (checks) for (int w : {2, 5, 7, 9}) if (w <= max_ctx_) std::fprintf(stderr, "probe: a check of %d tokens: %.0f MB of VRAM\n", w, check_size(w) / 1048576.0);
        return true;                                                   // (the caller reserves again)
    }
    // The check of the draft block's guesses stays placed on this scheduler: room for one of w0 tokens (TIERLM_PLAN_WIDTH,
    // default 5: 4 guesses; with a DFlash drafter its block) if the prompt steps don't already give it and it's a small share of the card; and the widest
    // check that fits in what is reserved is noted (check_width).
    int w_res = 0;
    if (checks) {
        size_t have = 0;
        for (auto [n, end] : steps) { Graph g = step_graph(n, end); have = std::max(have, gpu_size(g.gf)); ggml_free(g.ctx); }
        const char* we = std::getenv("TIERLM_PLAN_WIDTH");
        // (with a DFlash drafter: a whole block, 8 for Qwen4's: its guesses come all at once)
        const int w0 = std::min(we ? std::max(2, std::atoi(we)) : dfl_ ? std::min(9, std::max(5, dfl_->cf.block)) : 5, max_ctx_);
        size_t vfree = 0, vtotal = 0;
        device_memory(vfree, vtotal);
        const size_t c0 = check_size(w0);
        if (c0 > have && (std::getenv("TIERLM_PLANS") || (vtotal > 0 && c0 <= vtotal / 32))) { w_res = w0; have = c0; }
        check_width_ = w0;
        for (int w = 9; w > w0; --w) if (w <= max_ctx_ && check_size(w) <= have) { check_width_ = w; break; }
    }
    if (std::getenv("TIERLM_RESERVE_LOG"))                            // (what each engine's working memory must hold for each step)
        for (auto [n, end] : steps) {
            Graph g = step_graph(n, end);
            std::vector<size_t> sizes((size_t)nb, 0);
            ggml_backend_sched_reserve_size(sched_, g.gf, sizes.data());
            const int n_splits = ggml_backend_sched_get_n_splits(sched_);
            ggml_backend_sched_reset(sched_);
            for (int i = 0; i < nb; ++i)
                std::fprintf(stderr, "reserve: %d tokens ending at %d: %s wants %.0f MB (%d graph nodes, %d parts)\n", n, end,
                             ggml_backend_name(ggml_backend_sched_get_backend(sched_, i)), sizes[i] / 1048576.0, ggml_graph_n_nodes(g.gf), n_splits);
            ggml_free(g.ctx);
        }
    bool ok = true;
    for (auto [n, end] : steps) {
        Graph g = step_graph(n, end);
        ok = ggml_backend_sched_reserve(sched_, g.gf) && ok;
        ggml_free(g.ctx);
    }
    if (w_res > 0) {
        Graph g = check_graph(w_res);
        ok = ggml_backend_sched_reserve(sched_, g.gf) && ok;
        ggml_free(g.ctx);
    }
    return ok;
}

uint64_t Model::kv_staging_bytes() const {
    if (!kv_stream_) return 0;
    uint64_t row = 0;                                              // one cache row of the largest streamed layer, K + V
    for (const Layer& L : layers_)
        if (L.index < (int)kv_ram_.size() && kv_ram_[L.index] && L.k_cache && L.v_cache)
            row = std::max<uint64_t>(row, L.k_cache->nb[2] + L.v_cache->nb[2]);
    // (cut into pieces: two of them, one in use and the next being copied; else the layer's whole context)
    if (kv_chunk_rows(1, max_ctx_) > 0 && (uint64_t)max_ctx_ * row > kKvStageWhole)
        return 2 * (uint64_t)std::min(kv_chunk_rows(1, max_ctx_), max_ctx_) * row;
    return (uint64_t)max_ctx_ * row;
}
bool Model::kv_chunk_any() const { return kv_stream_ || std::getenv("TIERLM_KV_CHUNK") != nullptr; }
int Model::kv_chunk_rows(int n_tok, int n_kv) const {
    static const int env = [] { const char* e = std::getenv("TIERLM_KV_CHUNK"); return e ? std::max(0, std::atoi(e)) : -1; }();
    // (never more than kKvPiecesMax pieces: each is about 30 graph nodes a layer, and 4 connections x 256K in pieces
    // of 1,024 rows overflowed the graph's memory on an RTX 5090)
    const int least = (int)(((int64_t)n_kv + kKvPiecesMax - 1) / kKvPiecesMax + 255) / 256 * 256;
    if (env >= 0) return env == 0 ? 0 : std::max({256, env / 256 * 256, least});
    // Below 128K rows the whole context is copied at once, as before (q8_0, Qwen3.8-27B: about 0.6 GB with the
    // 16-bit copies of a prompt step), and a prompt step keeps its full size.
    if (n_kv < 131072) return 0;
    {   // (and whole above that while a layer's context is little enough to have on the card at once: kKvWholeMax)
        uint64_t row = 0;
        bool quant = false;
        for (const Layer& L : layers_)
            if (L.k_cache && L.v_cache) {
                row = std::max<uint64_t>(row, L.k_cache->nb[2] + L.v_cache->nb[2]);
                quant = quant || ggml_is_quantized(L.k_cache->type);
            }
        if ((uint64_t)n_kv * row * (quant ? 3 : 1) <= kKvWholeMax) return 0;
    }
    // Up to 32K rows; fewer when a step has many tokens, so a piece's scores (rows x tokens x heads, 4 bytes, a few
    // copies) stay under about 64 MB each: 32K rows up to 12 tokens with 40 heads, 3K rows for a prompt step of 128.
    const int64_t per_row = (int64_t)std::max(1, n_tok) * std::max(1, hp_.n_head) * 4;
    const int64_t rows = ((int64_t)64 << 20) / per_row;
    return std::max(least, (int)std::clamp<int64_t>(rows / 256 * 256, 1024, 32768));
}
// A prompt step over streamed context in pieces: tokens x the context's rows x heads x 4 bytes over kKvPiecesMax pieces
// stays under about 128 MB a piece (its scores; a few copies), so long contexts take fewer tokens a step (Qwen3.8-27B,
// 24 heads: about 650 tokens at 128K rows, 80 at 1M). INT_MAX when there are no pieces.
int Model::kv_stream_batch_cap(int n_kv) const {
    if (!kv_stream_ || std::getenv("TIERLM_KV_CHUNK") || kv_chunk_rows(1, n_kv) <= 0) return INT_MAX;
    const int64_t limit = ((int64_t)128 << 20) * kKvPiecesMax / ((int64_t)std::max(1, hp_.n_head) * 4);
    return (int)std::max<int64_t>(16, limit / std::max(1, n_kv) / 16 * 16);
}

int Model::batch_at(int n_past) const {
    const int G = batch_gran_;                                     // (256; Inkling 2: 16)
    if (batch_span_ <= 0 || batch_ <= G) return std::min(batch_, kv_stream_batch_cap(kv_span(std::min(max_ctx_, n_past + batch_))));
    const int64_t most = (int64_t)batch_ * batch_span_;            // tokens x span of the largest step
    int b = batch_;
    // (the span a step of b tokens ends at: found from the top, in whole granules)
    while (b > G && (int64_t)b * kv_span(std::min(max_ctx_, n_past + b)) > most) b -= G;
    b = std::max(G, b);
    return std::min(b, kv_stream_batch_cap(kv_span(std::min(max_ctx_, n_past + b))));
}

// Long prompts are processed in batches of up to batch_ tokens (batch_at), which bounds the memory a single graph needs.
std::vector<float> Model::eval(const std::vector<int32_t>& ids, int n_threads, std::vector<int32_t>* routing) {
    if (ids.empty()) return {};
    if (n_past_ + (int)ids.size() > max_ctx_) throw std::runtime_error("context full (" + std::to_string(max_ctx_) + " tokens)");
    if (routing) routing->clear();
    std::vector<float> lg;
    std::vector<int32_t> part;
    for (size_t off = 0; off < ids.size(); ) {
        const size_t n = std::min<size_t>((size_t)batch_at(n_past_), ids.size() - off);
        lg = eval_batch(ids.data() + off, (int)n, n_threads, routing ? &part : nullptr);
        if (routing) routing->insert(routing->end(), part.begin(), part.end());
        off += n;
    }
    return lg;
}

std::vector<float> Model::eval_batch(const int32_t* ids, int n_tok, int n_threads, std::vector<int32_t>* routing) {
    return eval_ex(ids, n_tok, n_threads, 1, false, 1, routing).logits;
}

// The graph of a speculative check, kept until accept() knows how many of its tokens to keep.
// The KV cache (and the hybrid models' fixed-size running memories) at `ctx` positions, for n_seq conversations:
// each layer's part on the device that computes the layer (layer_dev_), one buffer per device. Cleared to zero.
void Model::make_kv(int ctx, int n_seq) {
    engine_free();                                                // (engine: it holds the caches' places; made again when needed)
    const Hparams& hp = hp_;
    // (guessing ahead's copies of the running memories: made again for the new ones, see draft_mark)
    for (auto* b : draft_buf_) ggml_backend_buffer_free(b);
    for (ggml_context* dc : draft_ctx_) ggml_free(dc);
    draft_buf_.clear(); draft_ctx_.clear(); draft_keep_.clear(); draft_pass_.clear();
    const int nl_all = hp.n_layer + (mtp_ ? 1 : 0), G = (int)gpus_.size(), hd = hp.head_dim;
    const ggml_type kv_type = (ggml_type)kv_t_;
    ggml_init_params kp{ (size_t)(hp.dsv4 ? 8 : 3) * (nl_all + loop_slots_.size()) * n_seq * ggml_tensor_overhead() + 1024, nullptr, /*no_alloc=*/true };
    kvctx_ = ggml_init(kp);
    std::vector<std::vector<ggml_tensor*>> kv_t(G + 1);              // per GPU, then RAM
    for (int i = 0; i < nl_all; ++i) {
        auto& L = i < hp.n_layer ? layers_[i] : *mtp_;
        auto& dst = kv_t[layer_dev_[i] >= 0 ? layer_dev_[i] : G];
        if (L.ple_key) {                                              // Flash-Next: the PLE convolution's last inputs
            L.ple_states.clear();
            for (int s = 0; s < n_seq; ++s) {
                L.ple_states.push_back(ggml_new_tensor_2d(kvctx_, GGML_TYPE_F32, (int64_t)hp.hc * hp.n_embd, hp.ple_state_len()));
                dst.push_back(L.ple_states.back());
            }
        }
        if (hp.ink) {                                                 // Inkling 2: the convolutions' last inputs
            L.ink_states.clear();
            for (int s = 0; s < n_seq; ++s) {
                L.ink_states.push_back(ggml_new_tensor_2d(kvctx_, GGML_TYPE_F32, hp.ink_conv - 1, hp.ink_conv_ch(i)));
                dst.push_back(L.ink_states.back());
            }
        }
        if (L.recurrent) {                                            // DeltaNet: fixed-size state, always f32
            L.conv_states.clear(); L.ssm_states.clear();
            for (int s = 0; s < n_seq; ++s) {                         // one running memory per conversation
                L.conv_states.push_back(ggml_new_tensor_2d(kvctx_, GGML_TYPE_F32, hp.ssm_conv - 1, hp.ssm_conv_dim()));
                L.ssm_states.push_back(hp.mamba ? ggml_new_tensor_3d(kvctx_, GGML_TYPE_F32, hp.m_state, hp.m_inner / hp.m_heads, hp.m_heads)
                                                : ggml_new_tensor_3d(kvctx_, GGML_TYPE_F32, hp.ssm_state, hp.ssm_state, hp.ssm_v_heads));
                dst.push_back(L.conv_states.back());
                dst.push_back(L.ssm_states.back());
            }
            L.conv_state = L.conv_states[0];
            L.ssm_state_t = L.ssm_states[0];
            continue;
        }
        if (L.kind == Hparams::kFfn) continue;                       // Nemotron's expert blocks keep nothing
        if (hp.dsv4) {                                               // DeepSeek V4: rings and compressed entries
            const int ratio = hp.d4_ratio_at(i), ID = hp.d4_id;
            const ggml_type et = kv_type == GGML_TYPE_F32 ? GGML_TYPE_F32 : GGML_TYPE_F16;   // (entries: f16 unless exact)
            L.d4_win = ggml_new_tensor_2d(kvctx_, GGML_TYPE_F32, hd, d4_ring(hp.d4_win));
            dst.push_back(L.d4_win);
            if (ratio) {
                const int64_t ne = ctx / ratio + 1, wid = (ratio == 4 ? 2 : 1) * (int64_t)hd, rr = d4_ring(ratio == 4 ? 8 : ratio);
                L.d4_ce = ggml_new_tensor_2d(kvctx_, et, hd, ne);
                L.d4_c_rkv = ggml_new_tensor_2d(kvctx_, GGML_TYPE_F32, wid, rr);
                L.d4_c_rgate = ggml_new_tensor_2d(kvctx_, GGML_TYPE_F32, wid, rr);
                for (ggml_tensor* t : {L.d4_ce, L.d4_c_rkv, L.d4_c_rgate}) dst.push_back(t);
                if (ratio == 4) {
                    L.d4_ie = ggml_new_tensor_2d(kvctx_, et, ID, ne);
                    L.d4_i_rkv = ggml_new_tensor_2d(kvctx_, GGML_TYPE_F32, 2 * ID, rr);
                    L.d4_i_rgate = ggml_new_tensor_2d(kvctx_, GGML_TYPE_F32, 2 * ID, rr);
                    for (ggml_tensor* t : {L.d4_ie, L.d4_i_rkv, L.d4_i_rgate}) dst.push_back(t);
                }
            }
            continue;
        }
        if (i < hp.n_layer && hp.kv_src(i) >= 0) continue;           // Gemma 4: reads an earlier layer's cache (set below)
        const int lhd = i < hp.n_layer ? hp.hd_at(i) : hp.nemochonk ? hd + hp.nc_id : hd, lkv = i < hp.n_layer ? hp.kvh_at(i) : hp.n_head_kv;
        const int64_t rows = ringed(L) ? (int64_t)swa_R_ * n_seq : ctx;   // (sliding-window layers: their rings)
        auto& kvd = i < (int)kv_ram_.size() && kv_ram_[i] ? kv_t[G] : dst;   // (TIERLM_KV_RAM: keys and values in RAM)
        L.k_cache = ggml_new_tensor_3d(kvctx_, kv_type, lhd, lkv, rows);
        kvd.push_back(L.k_cache);
        if (hp.mla) { L.v_cache = nullptr; continue; }               // MLA: the values are part of the one cache
        L.v_cache = ggml_new_tensor_3d(kvctx_, kv_type, lhd, lkv, rows);
        kvd.push_back(L.v_cache);
        if (L.idx_k) {                                               // QSA: the indexer's raw keys, for the GPU's masks
            L.qsa_kc = ggml_new_tensor_2d(kvctx_, GGML_TYPE_F16, hp.qsa_dim, ctx);
            dst.push_back(L.qsa_kc);
        }
    }
    for (Layer& S : loop_slots_) {                                     // a loop's layers' later passes
        const int i = S.index;
        auto& dst = kv_t[layer_dev_[i] >= 0 ? layer_dev_[i] : G];
        if (S.recurrent) {                                             // (SenseNova-Loop: DeltaNet's running memory)
            S.conv_states.clear(); S.ssm_states.clear();
            for (int s = 0; s < n_seq; ++s) {
                S.conv_states.push_back(ggml_new_tensor_2d(kvctx_, GGML_TYPE_F32, hp.ssm_conv - 1, hp.ssm_conv_dim()));
                S.ssm_states.push_back(ggml_new_tensor_3d(kvctx_, GGML_TYPE_F32, hp.ssm_state, hp.ssm_state, hp.ssm_v_heads));
                dst.push_back(S.conv_states.back());
                dst.push_back(S.ssm_states.back());
            }
            S.conv_state = S.conv_states[0];
            S.ssm_state_t = S.ssm_states[0];
            continue;
        }
        S.ink_states.clear();
        for (int s = 0; hp.ink && s < n_seq; ++s) {
            S.ink_states.push_back(ggml_new_tensor_2d(kvctx_, GGML_TYPE_F32, hp.ink_conv - 1, hp.ink_conv_ch(i)));
            dst.push_back(S.ink_states.back());
        }
        const int64_t rows = ringed(S) ? (int64_t)swa_R_ * n_seq : ctx;
        S.k_cache = ggml_new_tensor_3d(kvctx_, kv_type, hp.hd_at(i), hp.kvh_at(i), rows);
        S.v_cache = ggml_new_tensor_3d(kvctx_, kv_type, hp.hd_at(i), hp.kvh_at(i), rows);
        auto& kvd = i < (int)kv_ram_.size() && kv_ram_[i] ? kv_t[G] : dst;
        kvd.push_back(S.k_cache);
        kvd.push_back(S.v_cache);
    }
    kv_bytes_ = 0;
    for (auto& g : place_.gpus) g.kv = 0;
    // (0.9.13) context memory that grows with the conversation (see kv_grow_): the card's keys, values and indexer
    // keys with the context's length as their last dimension, each in a region mapped as the conversation reaches it
    kv_grow_.clear(); kv_rows_ = 0;
    const bool grow = lend_buf_ && lend_commit_ && G == 1 && n_seq == 1 && !kv_stream_ &&
                      !(std::getenv("TIERLM_KV_GROW") && !std::strcmp(std::getenv("TIERLM_KV_GROW"), "0"));
    if (grow) {
        auto alloc_fn = (ggml_backend_buffer_t (*)(int, size_t))nullptr;
        ggml_backend_dev_t dev = ggml_backend_get_device(gpus_[0]);
        if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev))
            alloc_fn = (ggml_backend_buffer_t (*)(int, size_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_alloc");
        const char* dn = ggml_backend_dev_name(dev);
        const char* digits = dn + std::strlen(dn);
        while (digits > dn && digits[-1] >= '0' && digits[-1] <= '9') --digits;
        const int devno = *digits ? std::atoi(digits) : 0;
        std::vector<ggml_tensor*> rest;
        for (ggml_tensor* t : kv_t[0]) {
            const int last = t->ne[2] > 1 ? 2 : 1;                   // (keys, values: [hd, heads, rows]; indexer keys: [dim, rows])
            const bool rows_ctx = t->ne[last] == ctx && (last == 2 || t->ne[2] == 1) && t->ne[3] == 1 && ggml_is_contiguous(t);
            ggml_backend_buffer_t b = rows_ctx && alloc_fn ? alloc_fn(devno, ggml_nbytes(t)) : nullptr;
            if (!b) { rest.push_back(t); continue; }
            t->buffer = b;
            t->data = ggml_backend_buffer_get_base(b);
            kv_grow_.push_back({t, b, t->nb[last], t->ne[last], 0});
            kvbufs_.push_back(b);
            place_.gpus[0].kv += ggml_backend_buffer_get_size(b);
            kv_bytes_ += ggml_backend_buffer_get_size(b);
        }
        kv_t[0] = rest;
    }
    for (int tier = 0; tier <= G; ++tier) {
        auto& ts = kv_t[tier];
        if (ts.empty()) continue;
        ggml_backend_buffer* b = ggml_backend_buft_alloc_buffer_n(kv_bufts_[tier], ts.data(), (int)ts.size());
        if (!b) throw std::runtime_error("not enough memory for the KV cache (try a smaller context)");
        ggml_backend_buffer_clear(b, 0);
        kv_bytes_ += ggml_backend_buffer_get_size(b);
        if (tier < G) place_.gpus[tier].kv += ggml_backend_buffer_get_size(b);
        kvbufs_.push_back(b);
    }
    for (int i = 0; i < hp.n_layer; ++i)                              // Gemma 4: the layers sharing an earlier one's cache
        if (hp.kv_src(i) >= 0) { layers_[i].k_cache = layers_[hp.kv_src(i)].k_cache; layers_[i].v_cache = layers_[hp.kv_src(i)].v_cache; }
    if (!kv_grow_.empty()) {
        kv_ensure(std::min(ctx, 8192));
        size_t full = 0;
        for (const KvGrow& k : kv_grow_) full += ggml_nbytes(k.t);
        std::fprintf(stderr, "context memory: grows with the conversation (%zu tensors, %.2f GB at the full %d tokens, %.2f GB mapped now)\n",
                     kv_grow_.size(), full / 1e9, ctx, (full - kv_unmapped()) / 1e9);
    }
}

// (0.9.13: see kv_grow_) Every growing tensor mapped for its first `rows` rows (in steps of 8,192 and the card's
// granularity), the new memory zeroed (attention reads the cells of a span it hasn't written, masked). Room comes from
// what the card has free beyond lend_margin_, else from the lent experts; without it, the conversation can't grow.
void Model::kv_ensure(int rows) {
    if (kv_grow_.empty() || rows <= kv_rows_) return;
    const int64_t want_rows = std::min<int64_t>((int64_t)(rows + 8191) / 8192 * 8192, kv_grow_[0].rows);
    const size_t g = lend_gran_ ? lend_gran_ : ((size_t)2 << 20);
    auto up = [g](size_t x) { return (x + g - 1) / g * g; };
    size_t need = 0;
    for (const KvGrow& k : kv_grow_) {
        const size_t to = std::min(up((size_t)std::min<int64_t>(want_rows, k.rows) * k.row), ggml_backend_buffer_get_size(k.buf));
        if (to > k.mapped) need += to - k.mapped;
    }
    if (need) {
        auto room = [&]() -> long long {
            size_t fr = 0, tot = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(gpus_[0]), &fr, &tot);
            return (long long)fr - ((long long)limit_hide_mb_ << 20) - (long long)lend_margin_;
        };
        if ((long long)need > room() && lent_experts() > 0) lend_drop();
        for (KvGrow& k : kv_grow_) {
            const size_t to = std::min(up((size_t)std::min<int64_t>(want_rows, k.rows) * k.row), ggml_backend_buffer_get_size(k.buf));
            if (to <= k.mapped) continue;
            if (!lend_commit_(k.buf, k.mapped, to - k.mapped)) {
                if (lent_experts() > 0) { lend_drop(); if (lend_commit_(k.buf, k.mapped, to - k.mapped)) goto mapped; }
                throw std::runtime_error("the card has no room left for more of this conversation's context memory");
            }
        mapped:
            ggml_backend_tensor_memset(k.t, 0, k.mapped, std::min(to, ggml_nbytes(k.t)) - k.mapped);
            k.mapped = to;
        }
    }
    kv_rows_ = (int)want_rows;
    lend_full_ = false;                                               // (what's free changed: the lending looks again)
}

size_t Model::kv_unmapped() const {
    size_t u = 0;
    for (const KvGrow& k : kv_grow_) u += ggml_backend_buffer_get_size(k.buf) - k.mapped;
    return u;
}

bool Model::ringed(const Layer& L) const {
    return swa_R_ > 0 && L.swa && !L.idx_k && L.index < hp_.n_layer && !hp_.mla;
}

size_t Model::kv_bytes_per_token(size_t* in_vram) const {
    size_t all = 0, vram = 0;
    const int nl_all = hp_.n_layer + (mtp_ ? 1 : 0);
    for (int i = 0; i < nl_all; ++i) {
        const auto& L = i < hp_.n_layer ? layers_[i] : *mtp_;
        size_t b = 0;
        if (L.d4_ce) {                                             // DeepSeek V4: an entry per 4 or 128 tokens
            const int r = hp_.d4_ratio_at(i);
            b = (L.d4_ce->nb[1] + (L.d4_ie ? L.d4_ie->nb[1] : 0) + r - 1) / r;
        } else if (L.recurrent || !L.k_cache || (i < hp_.n_layer && hp_.kv_src(i) >= 0) || ringed(L)) continue;   // (rings: a fixed size)
        else b = L.k_cache->nb[2] + (L.v_cache ? L.v_cache->nb[2] : 0) + (L.qsa_kc ? L.qsa_kc->nb[1] : 0);
        all += b;
        if (layer_dev_[i] >= 0 && !(i < (int)kv_ram_.size() && kv_ram_[i])) vram += b;
    }
    for (const Layer& S : loop_slots_) {                            // Inkling 2: the loop's later passes
        if (!S.k_cache || ringed(S)) continue;
        const size_t b = S.k_cache->nb[2] + S.v_cache->nb[2];
        all += b;
        if (layer_dev_[S.index] >= 0 && !(S.index < (int)kv_ram_.size() && kv_ram_[S.index])) vram += b;
    }
    if (in_vram) *in_vram = vram;
    return all;
}

void Model::free_kv() {
    for (auto* b : kvbufs_) if (b) ggml_backend_buffer_free(b);
    kvbufs_.clear();
    if (kvctx_) ggml_free(kvctx_);
    kvctx_ = nullptr;
}

// Live context length (see the header): what's in the cache goes to RAM, the cache is made again at the new size
// on the same devices, and it comes back. Positions stay where they are, so only the cells in use (up to hi_) are
// copied; the running memories of hybrid layers are copied whole. If the new size doesn't fit, the old one is made
// again and the conversations are as they were.
void Model::resize_ctx(int new_ctx) {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (new_ctx == max_ctx_) return;
    if (new_ctx < 256) throw std::runtime_error("the context must be at least 256 tokens");
    if (hi_ > new_ctx)
        throw std::runtime_error("the conversations in the cache use " + std::to_string(hi_) + " tokens, more than " +
                                 std::to_string(new_ctx) + ": start a new chat first, or choose a longer context");
    release_pending();
    drop_plans();                                               // (the kept graphs point at the cache that is about to be freed)
    const Hparams& hp = hp_;
    const int nl_all = hp.n_layer + (mtp_ ? 1 : 0), n_seq = n_seq_max();
    // 1. what to keep, in RAM
    struct Kept { std::vector<uint8_t> k, v; std::vector<std::vector<uint8_t>> conv, ssm, ple, ink; };
    const int n_all = nl_all + (int)loop_slots_.size();          // (Inkling 2: the loop's later passes after the rest)
    std::vector<Kept> kept(n_all);
    auto get = [](ggml_tensor* t, size_t bytes) { std::vector<uint8_t> d(bytes); if (bytes) ggml_backend_tensor_get(t, d.data(), 0, bytes); return d; };
    for (int i = 0; i < n_all; ++i) {
        auto& L = i < hp.n_layer ? layers_[i] : i < nl_all ? *mtp_ : loop_slots_[i - nl_all];
        for (ggml_tensor* t : L.ple_states) kept[i].ple.push_back(get(t, ggml_nbytes(t)));
        for (ggml_tensor* t : L.ink_states) kept[i].ink.push_back(get(t, ggml_nbytes(t)));
        if (L.d4_win) {                                           // DeepSeek V4: rings whole, entries up to hi_
            for (ggml_tensor* t : {L.d4_win, L.d4_c_rkv, L.d4_c_rgate, L.d4_i_rkv, L.d4_i_rgate, L.d4_ce, L.d4_ie})
                kept[i].conv.push_back(t ? get(t, std::min(ggml_nbytes(t), t == L.d4_ce || t == L.d4_ie ?
                                                           (size_t)(hi_ / hp.d4_ratio_at(i) + 1) * t->nb[1] : ggml_nbytes(t))) : std::vector<uint8_t>());
        } else if (L.recurrent) {
            for (int s = 0; s < n_seq; ++s) {
                kept[i].conv.push_back(get(L.conv_states[s], ggml_nbytes(L.conv_states[s])));
                kept[i].ssm.push_back(get(L.ssm_states[s], ggml_nbytes(L.ssm_states[s])));
            }
        } else if (L.k_cache && ringed(L)) {                       // rings: whole (their size doesn't change)
            kept[i].k = get(L.k_cache, ggml_nbytes(L.k_cache));
            if (L.v_cache) kept[i].v = get(L.v_cache, ggml_nbytes(L.v_cache));
        } else if (L.k_cache) {
            kept[i].k = get(L.k_cache, (size_t)hi_ * L.k_cache->nb[2]);
            if (L.v_cache) kept[i].v = get(L.v_cache, (size_t)hi_ * L.v_cache->nb[2]);
        }
    }
    // 2. the cache again, at the new size (or the old one if that doesn't fit)
    const int old_ctx = max_ctx_;
    free_kv();
    std::string err;
    try { make_kv(new_ctx, n_seq); kv_ensure(hi_); }   // (0.9.13: the rows written back, see kv_grow_)
    catch (const std::exception& e) {
        err = e.what();
        free_kv();
        make_kv(old_ctx, n_seq);                                      // (it fitted a moment ago)
        kv_ensure(hi_);
        new_ctx = old_ctx;
    }
    // 3. back in
    for (int i = 0; i < n_all; ++i) {
        auto& L = i < hp.n_layer ? layers_[i] : i < nl_all ? *mtp_ : loop_slots_[i - nl_all];
        for (size_t s = 0; s < L.ple_states.size() && s < kept[i].ple.size(); ++s)
            ggml_backend_tensor_set(L.ple_states[s], kept[i].ple[s].data(), 0, kept[i].ple[s].size());
        for (size_t s = 0; s < L.ink_states.size() && s < kept[i].ink.size(); ++s)
            ggml_backend_tensor_set(L.ink_states[s], kept[i].ink[s].data(), 0, kept[i].ink[s].size());
        if (L.d4_win) {
            size_t j = 0;
            for (ggml_tensor* t : {L.d4_win, L.d4_c_rkv, L.d4_c_rgate, L.d4_i_rkv, L.d4_i_rgate, L.d4_ce, L.d4_ie}) {
                const auto& d = kept[i].conv[j++];
                if (t && !d.empty()) ggml_backend_tensor_set(t, d.data(), 0, std::min(d.size(), ggml_nbytes(t)));
            }
        } else if (L.recurrent) {
            for (int s = 0; s < n_seq; ++s) {
                ggml_backend_tensor_set(L.conv_states[s], kept[i].conv[s].data(), 0, kept[i].conv[s].size());
                ggml_backend_tensor_set(L.ssm_states[s], kept[i].ssm[s].data(), 0, kept[i].ssm[s].size());
            }
        } else if (L.k_cache) {
            if (!kept[i].k.empty()) ggml_backend_tensor_set(L.k_cache, kept[i].k.data(), 0, kept[i].k.size());
            if (!kept[i].v.empty()) ggml_backend_tensor_set(L.v_cache, kept[i].v.data(), 0, kept[i].v.size());
        }
    }
    if (!err.empty()) throw std::runtime_error("the context stays at " + std::to_string(old_ctx) + " tokens: " + err);
    // 4. the cells: new ones free, or the unused end dropped
    cell_seq_.resize(new_ctx, -1);
    cell_pos_.resize(new_ctx, -1);
    n_free_ += new_ctx - max_ctx_;
    max_ctx_ = new_ctx;
    free_lo_ = std::min(free_lo_, max_ctx_);
    // 5. compute memory for the largest graph at the new size
    drop_reuse();
    ggml_backend_sched_reset(sched_);
    if (!reserve_worst()) throw std::runtime_error("failed to reserve compute memory for the new context");
    qsa_upload();                                                 // (the new cache starts empty)
}

void Model::remake_kv(int new_ctx, const std::string& type) {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (new_ctx < 256) throw std::runtime_error("the context must be at least 256 tokens");
    const int want = type == "f32" ? GGML_TYPE_F32 : type == "q8_0" ? GGML_TYPE_Q8_0 : type == "q5_0" ? GGML_TYPE_Q5_0 :
                     type == "q4_0" ? GGML_TYPE_Q4_0 : type == "f16" ? GGML_TYPE_F16 : -1;
    if (want < 0) throw std::runtime_error("unknown context memory type: " + type);
    if (ggml_is_quantized((ggml_type)want) && (!flash_attn_ || hp_.head_dim % 32 != 0))
        throw std::runtime_error("a " + type + " context memory needs flash attention and whole 32-value heads");
    release_pending();
    drop_plans();                                               // (the kept graphs point at the cache that is about to be freed)
    for (int s = 0; s < (int)seq_cells_.size(); ++s) free_cells_from(s, 0);
    n_past_ = 0;
    ckpts_.clear();
    if (dfl_) dflash_forget(0);
    const int n_seq = n_seq_max(), old_ctx = max_ctx_, old_t = kv_t_;
    free_kv();
    kv_t_ = want;
    std::string err;
    try { make_kv(new_ctx, n_seq); kv_ensure(hi_); }   // (0.9.13: the rows written back, see kv_grow_)
    catch (const std::exception& e) {
        err = e.what();
        free_kv();
        kv_t_ = old_t;
        make_kv(old_ctx, n_seq);                                      // (it fitted a moment ago)
        kv_ensure(hi_);
        new_ctx = old_ctx;
    }
    kv_f32_ = kv_t_ == GGML_TYPE_F32;
    cell_seq_.assign(new_ctx, -1);                                    // (all free: make_kv cleared the cache)
    cell_pos_.assign(new_ctx, -1);
    n_free_ = new_ctx;
    max_ctx_ = new_ctx;
    free_lo_ = 0;
    hi_ = 0;
    drop_reuse();
    ggml_backend_sched_reset(sched_);
    if (!reserve_worst()) throw std::runtime_error("failed to reserve compute memory for the context memory");
    qsa_upload();
    if (!err.empty()) throw std::runtime_error("the context memory stays as it was: " + err);
}

// QSA: the keys of the blocks finished so far that aren't made yet (each is made once; after a restore, all again).
void Model::qsa_make_blocks() {
    const int D = hp_.qsa_dim;
    for (QsaLayer& Q : qsa_)
        for (size_t s = 0; s < Q.keys.size() && s < seq_rope_.size(); ++s) {
            const int nb = std::min((int)(Q.keys[s].size() / D), (int)seq_rope_[s].size()) / Q.ratio;
            auto& bl = Q.blocks[s];
            std::vector<const float*> parts(Q.ratio);
            for (int bi = (int)(bl.size() / D); bi < nb; ++bi) {
                for (int j = 0; j < Q.ratio; ++j) parts[j] = Q.keys[s].data() + (size_t)(bi * Q.ratio + j) * D;
                bl.resize((size_t)(bi + 1) * D);
                qsa_block_key(Q, parts.data(), seq_rope_[s][bi * Q.ratio], bl.data() + (size_t)bi * D);
            }
        }
}

// The GPU's copy of the indexer's keys with every whole block's key where it is kept (the row of the block's last
// token: see qsa_mask_gpu), from the host's keys.
void Model::qsa_upload_blocks() {
    kv_ensure(cells_end());                                       // (0.9.13: see kv_grow_)
    qsa_make_blocks();                                            // (after a restore they are made from the keys again)
    for (const Layer& L : layers_) {
        if (!L.qsa_kc || L.qsa < 0) continue;
        const QsaLayer& Q = qsa_[L.qsa];
        static const std::vector<float> none;
        const std::vector<float>& k = Q.keys.empty() ? none : Q.keys[0];
        const std::vector<float>& bl = Q.blocks.empty() ? none : Q.blocks[0];
        const int64_t D = L.qsa_kc->ne[0], n = std::min<int64_t>((int64_t)k.size() / D, L.qsa_kc->ne[1]);
        if (n <= 0) continue;
        std::vector<float> rows(k.begin(), k.begin() + n * D);
        const int64_t nb = std::min<int64_t>((int64_t)bl.size() / D, n / Q.ratio);
        for (int64_t b = 0; b < nb; ++b) std::copy_n(bl.data() + b * D, D, rows.data() + (b * Q.ratio + Q.ratio - 1) * D);
        std::vector<ggml_fp16_t> h((size_t)(n * D));
        ggml_fp32_to_fp16_row(rows.data(), h.data(), n * D);
        ggml_backend_tensor_set(L.qsa_kc, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
    }
}

void Model::qsa_upload() {
    kv_ensure(cells_end());                                       // (0.9.13: see kv_grow_)
    tlm_bk_ok_ = false;
    qsa_kc_ok_ = true;
    qsa_bk_ok_ = false;                                           // (the blocks' keys: sent before the next step that needs them)
    for (const Layer& L : layers_) {
        if (!L.qsa_kc || L.qsa < 0) continue;
        static const std::vector<float> none;          // (one branch a temporary would make the ?: copy keys[0])
        const std::vector<float>& k = qsa_[L.qsa].keys.empty() ? none : qsa_[L.qsa].keys[0];
        const int64_t D = L.qsa_kc->ne[0], n = std::min<int64_t>((int64_t)k.size() / D, L.qsa_kc->ne[1]);
        if (n <= 0) continue;
        std::vector<ggml_fp16_t> h((size_t)(n * D));
        ggml_fp32_to_fp16_row(k.data(), h.data(), n * D);
        ggml_backend_tensor_set(L.qsa_kc, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
    }
}

void Model::release_pending() {
    if (pending_) { if (!((Graph*)pending_)->kept) ggml_free(((Graph*)pending_)->ctx); delete (Graph*)pending_; pending_ = nullptr; }
}

// Copies between tensors, all done when this returns. ggml_backend_tensor_copy waits for each copy on its own (CUDA:
// a cudaStreamSynchronize per copy), and a check whose guesses weren't all kept rolls back every DeltaNet layer's
// memory and convolution inputs (Flash-Next: about a hundred tensors), as does guessing with the model itself
// before and after its guesses: each one a round trip to the card. Copies on one CUDA card, both tensors in its
// memory, are queued on the card's stream instead (behind the step that wrote them, ahead of the next) and waited
// for once. Anything else (Vulkan, the CPU, two cards) is copied as before. TIERLM_COPY_SYNC=1: as before.
void Model::copy_many(const std::vector<std::pair<const ggml_tensor*, ggml_tensor*>>& cp) {
    static const bool each = std::getenv("TIERLM_COPY_SYNC") && std::strcmp(std::getenv("TIERLM_COPY_SYNC"), "0") != 0;
    auto cuda_of = [&](const ggml_tensor* t) -> ggml_backend_t {   // the CUDA backend whose memory holds t, if any
        ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
        if (!b || ggml_backend_buffer_is_host(b)) return nullptr;
        ggml_backend_dev_t d = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b));
        for (ggml_backend_t g : gpus_)
            if (ggml_backend_get_device(g) == d) return cuda_like(ggml_backend_name(g)) ? g : nullptr;
        return nullptr;
    };
    std::vector<ggml_backend_t> used;
    for (const auto& [src, dst] : cp) {
        ggml_backend_t b = each ? nullptr : cuda_of(src);
        if (b && cuda_of(dst) == b) {
            ggml_backend_tensor_copy_async(b, b, src, dst);
            if (std::find(used.begin(), used.end(), b) == used.end()) used.push_back(b);
        } else ggml_backend_tensor_copy(src, dst);
    }
    for (ggml_backend_t b : used) ggml_backend_synchronize(b);
}

void Model::accept(int n_keep) {
    if (!pending_) return;
    Graph& g = *(Graph*)pending_;
    const int d = g.n_tok - n_keep;                               // tokens to drop
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (d > 0) {
        // (checked before anything is rewound, so a refusal leaves the state whole)
        for (auto& [li, rb] : g.rollback) if (d >= (int)rb.size()) throw std::runtime_error("speculative rollback deeper than its snapshots");
        for (auto& [li, rb] : g.ple_rollback) if (d >= (int)rb.size()) throw std::runtime_error("speculative rollback deeper than its snapshots");
        for (auto& [st, rb] : g.ink_rollback) if (d >= (int)rb.size()) throw std::runtime_error("speculative rollback deeper than its snapshots");
        n_past_ -= d;                                             // attention layers: just forget their keys/values
        free_cells_from(0, n_past_);
        std::vector<std::pair<const ggml_tensor*, ggml_tensor*>> cp;
        for (auto& [li, rb] : g.rollback) {                       // DeltaNet layers: restore the memory d tokens back
            Layer& L = li < hp_.n_layer ? layers_[li] : loop_slots_[li - hp_.n_layer];   // (a loop's later passes after the layers)
            cp.push_back({rb[d].first, L.ssm_state_t});
            cp.push_back({rb[d].second, L.conv_state});
        }
        for (auto& [li, rb] : g.ple_rollback) cp.push_back({rb[d], layers_[li].ple_states[0]});   // Flash-Next's PLE convolutions: their kept inputs too
        for (auto& [st, rb] : g.ink_rollback) cp.push_back({rb[d], st});   // Inkling 2's convolutions: likewise
        copy_many(cp);
    }
    release_pending();
}

Model::EvalOut Model::eval_ex(const int32_t* ids, int n_tok, int n_threads, int n_logits, bool want_hidden, int snapshots,
                              std::vector<int32_t>* routing) {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // another loaded model waits for this step
    release_pending();                                            // an unanswered check counts as fully accepted
    return step(ids, n_tok, n_threads, n_logits, want_hidden, snapshots, routing, nullptr);
}

std::vector<std::vector<float>> Model::eval_seqs(const std::vector<SeqInput>& in, int n_threads, std::vector<int32_t>* routing) {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    release_pending();
    std::vector<std::vector<float>> out(in.size());
    if (routing) routing->clear();
    size_t need = 0;
    for (const SeqInput& x : in) {
        if (x.seq < 0 || x.seq >= n_seq_max()) throw std::runtime_error("no such conversation: " + std::to_string(x.seq));
        need += x.ids.size();
    }
    if ((int)need > n_free_) throw std::runtime_error("context full (" + std::to_string(max_ctx_) + " tokens, shared by all conversations)");
    // Packed into batches of at most batch_ tokens; a long input is spread over several, and its logits come
    // from the batch holding its last token.
    std::vector<size_t> done(in.size(), 0);
    std::vector<int32_t> part;
    for (;;) {
        std::vector<int32_t> ids;
        std::vector<SeqGroup> groups;
        std::vector<int> which;
        const int most = batch_at(cells_end());                    // (fewer at a time when the cache is long)
        for (size_t i = 0; i < in.size() && (int)ids.size() < most; ++i) {
            const size_t left = in[i].ids.size() - done[i];
            if (!left) continue;
            const int n = (int)std::min<size_t>(left, (size_t)(most - (int)ids.size()));
            ids.insert(ids.end(), in[i].ids.begin() + done[i], in[i].ids.begin() + done[i] + n);
            groups.push_back({in[i].seq, n});
            which.push_back((int)i);
            done[i] += n;
        }
        if (ids.empty()) break;
        EvalOut r = step(ids.data(), (int)ids.size(), n_threads, 1, false, 1, routing ? &part : nullptr, &groups);
        if (routing) routing->insert(routing->end(), part.begin(), part.end());
        const size_t V = (size_t)hp_.n_vocab;
        for (size_t k = 0; k < which.size(); ++k)
            if (done[which[k]] == in[which[k]].ids.size())
                out[which[k]].assign(r.logits.begin() + k * V, r.logits.begin() + (k + 1) * V);
    }
    return out;
}

// The graphs kept placed on the main scheduler (a reply's one-token graph, the check's): gone when another graph is
// about to be built and placed there.
void Model::drop_reuse() {
    if (reuse_.ctx) ggml_free(reuse_.ctx);
    reuse_ = Graph();
    if (check_main_) drop_plan(check_);
}

void Model::drop_plan(Plan& p) {
    if (!p.g.ctx) return;
    if (pending_ && ((Graph*)pending_)->ctx == p.g.ctx) { delete (Graph*)pending_; pending_ = nullptr; }   // (it was this graph)
    ggml_free(p.g.ctx);
    p.g = Graph();
}

void Model::drop_plans() { drop_reuse(); drop_plan(check_); drop_plan(mtp1_); drop_plan(mtpk_); }

// After a step: its tokens and positions are now the conversations' (the n-gram history, the rotary positions, the next
// position), QSA's whole blocks are made, and the count of tokens in the first conversation.
void Model::step_done(const int32_t* ids, int n_tok, const std::vector<int>& tok_seq, const std::vector<int>& tok_pos,
                      const std::vector<std::array<int, 3>>& rope) {
    const Hparams& hp = hp_;
    if (hp.any_ple())                                             // Flash-Next: the tokens, for later n-grams
        for (int t = 0; t < n_tok; ++t) {
            auto& v = seq_tok_[tok_seq[t]];
            if ((int)v.size() != tok_pos[t]) v.resize(tok_pos[t]);
            v.push_back(is_image_id(ids[t]) ? (hp.ple_image_tok >= 0 ? hp.ple_image_tok : hp.ngram.eos) : ids[t]);
        }
    for (int t = 0; t < n_tok; ++t) {                            // the positions are now part of the conversations
        auto& r = seq_rope_[tok_seq[t]];
        if ((int)r.size() != tok_pos[t]) r.resize(tok_pos[t]);
        r.push_back(rope[t]);
        const auto& p = rope[t];
        seq_next_[tok_seq[t]] = std::max(seq_next_[tok_seq[t]], is_image_id(ids[t]) ? seq_next_[tok_seq[t]] : p[0] + 1);
    }
    for (int t = 0; t < n_tok; ++t)
        if (is_image_id(ids[t])) { const ImageRec* im = image_of(ids[t]); seq_next_[tok_seq[t]] = std::max(seq_next_[tok_seq[t]], rope[t][0] + std::max(im->rows, im->cols)); }
    qsa_make_blocks();                                             // (after the positions above, which they need)
    n_past_ = seq_past(0);
}

Model::EvalOut Model::step(const int32_t* ids, int n_tok, int n_threads, int n_logits, bool want_hidden, int snapshots,
                           std::vector<int32_t>* routing, const std::vector<SeqGroup>* groups) {
    const Hparams& hp = hp_;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto t0 = clk::now();
    // Each token's conversation and position, and a cache cell for it.
    std::vector<int> tok_seq, tok_pos, cells;
    tok_seq.reserve(n_tok); tok_pos.reserve(n_tok); cells.reserve(n_tok);
    std::vector<std::pair<int, int>> undo;                        // (conversation, tokens before) if this step fails
    struct Undo {                                                 // on an exception: give the cells back
        Model& m; std::vector<std::pair<int, int>>& u; bool on = true;
        ~Undo() { if (on) for (auto [s, n] : u) m.free_cells_from(s, n); }
    } undo_guard{*this, undo};
    {
        const SeqGroup one{0, n_tok};
        const std::vector<SeqGroup> single(1, one);
        for (const SeqGroup& gr : groups ? *groups : single) {
            undo.push_back({gr.seq, seq_past(gr.seq)});
            const int p0 = seq_past(gr.seq);
            std::vector<int> got;
            try { got = alloc_cells(gr.seq, gr.n); }
            catch (...) { for (auto [s, n] : undo) free_cells_from(s, n); throw; }
            for (int i = 0; i < gr.n; ++i) { tok_seq.push_back(gr.seq); tok_pos.push_back(p0 + i); cells.push_back(got[i]); }
        }
    }
    // Each token's rotary position. Text: the conversation's next position. An image's word: (start, start + row,
    // start + column), start being where the image began; after the image, text continues at
    // start + max(rows, cols). Without images that is the token's index, as before.
    std::vector<std::array<int, 3>> rope(n_tok);
    bool any_image = false;
    {
        std::map<int, int> next;                                  // per conversation in this step
        for (int t = 0; t < n_tok; ++t) {
            const int s = tok_seq[t];
            auto it = next.find(s);
            if (it == next.end()) it = next.emplace(s, seq_next_[s]).first;
            const int32_t id = ids[t];
            if (!is_image_id(id)) { rope[t] = {it->second, it->second, it->second}; it->second++; continue; }
            const ImageRec* im = image_of(id);
            if (!im) throw std::runtime_error("an image this conversation refers to is no longer known; send it again");
            if (!hp.mrope) throw std::runtime_error("this model doesn't read images");
            any_image = true;
            const int k = id - im->first, row = k / im->cols, col = k % im->cols;
            // the image's start: this word's own position if it is the first, else the first word's
            int start;
            if (k == 0) start = it->second;
            else {
                const int back = t - k;                           // the first word, in this step or earlier
                if (back >= 0 && tok_seq[back] == s) start = rope[back][0];
                else {
                    const int idx = tok_pos[t] - k;
                    if (idx < 0 || idx >= (int)seq_rope_[s].size()) throw std::runtime_error("an image's words arrived out of order");
                    start = seq_rope_[s][idx][0];
                }
            }
            rope[t] = {start, start + row, start + col};
            it->second = start + std::max(im->rows, im->cols);
        }
    }
    const int n_kv_end = cells_end(), n_kv = kv_span(n_kv_end);
    // Rings (see swa_R_): each token's slot, and the slots attention covers (each conversation's part up to the ring
    // or its length, in steps of 256 like the cache)
    std::vector<int32_t> swa_cells;
    int n_kv_swa = 0;
    if (swa_R_) {
        swa_cells.resize(n_tok);
        std::map<int, int> len;
        for (int t = 0; t < n_tok; ++t) {
            swa_cells[t] = tok_seq[t] * swa_R_ + tok_pos[t] % swa_R_;
            int& l = len[tok_seq[t]];
            l = std::max(l, tok_pos[t] + 1);
        }
        for (auto [sq, l] : len) n_kv_swa = std::max(n_kv_swa, sq * swa_R_ + std::min(swa_R_, l));
        n_kv_swa = std::min((n_kv_swa + 255) / 256 * 256, swa_R_ * n_seq_max());
    }
    std::vector<int32_t> live_routing;                            // live hot experts need the picks even if the caller doesn't
    if (!routing && !live_.empty() && !live_frozen_) routing = &live_routing;
    build_images_ = any_image; build_mrope_ = any_image;
    if (!qsa_.empty()) {                                          // QSA: who's who in this step, and is anyone past the budget
        qsa_batch_ = QsaBatch();
        qsa_long_ = false;
        int rmin = 1 << 30;
        for (const QsaLayer& Q : qsa_) rmin = std::min(rmin, Q.ratio);
        for (int t = 0; t < n_tok; ++t) {
            qsa_batch_.seq.push_back(tok_seq[t]); qsa_batch_.pos.push_back(tok_pos[t]); qsa_batch_.rope.push_back(rope[t]);
            qsa_batch_.at[{tok_seq[t], tok_pos[t]}] = t;
            if ((tok_pos[t] + 1) / rmin > hp.qsa_budget / rmin) qsa_long_ = true;
        }
        // The masks on the GPU (qsa_mask_gpu) for one conversation whose cells are its positions, when every indexed
        // layer has the same ratio, the cache span is whole blocks and the GPU's keys are all there (qsa_kc_ok_).
        // Images (3-part positions) and several conversations: on the CPU. TIERLM_QSA_CPU=1: always on the CPU.
        static const bool qsa_cpu = std::getenv("TIERLM_QSA_CPU") && std::strcmp(std::getenv("TIERLM_QSA_CPU"), "0") != 0;
        qsa_gpu_ = false;
        if (qsa_long_ && !qsa_cpu && qsa_kc_ok_ && !any_image && !groups) {
            const int R = qsa_[0].ratio;
            bool ok = n_kv % R == 0;
            for (const QsaLayer& Q : qsa_) ok = ok && Q.ratio == R;
            for (const Layer& L : layers_) if (L.idx_k && !L.qsa_kc) ok = false;
            for (int t = 0; ok && t < n_tok; ++t) ok = tok_seq[t] == 0 && cells[t] == tok_pos[t];
            if (ok && !seq_cells_.empty()) {
                const auto& sc = seq_cells_[0];
                const size_t n = std::min(sc.size(), (size_t)tok_pos[0]);
                for (size_t q = 0; q < n; ++q) if (sc[q] != (int)q) { ok = false; break; }
            }
            qsa_gpu_ = ok;
            if (ok && !qsa_bk_ok_) { qsa_upload_blocks(); qsa_bk_ok_ = true; }   // (the whole blocks so far; this step adds its own)
            static bool told = false;
            if (!told) { told = true; std::fprintf(stderr, "QSA: sparse-attention masks made %s\n", ok ? "by the GPU" : "on the CPU"); }
        }
        if (!qsa_gpu_) qsa_bk_ok_ = false;                         // (this step's blocks don't reach the GPU's cache of them)
    }
    // Replies, one token at a time, make the same graph over and over: positions, cache cells and masks are inputs,
    // and the cache span grows in steps of 256. So it is built, placed and allocated once and then run again, until
    // something about it changes (any other graph, or a new span). Saves ~3 ms a token. TIERLM_REUSE=0: always build.
    static const bool reuse_on = !(std::getenv("TIERLM_REUSE") && !std::strcmp(std::getenv("TIERLM_REUSE"), "0")) &&
                                 !std::getenv("TIERLM_DUMP_SCHED");
    // (DeepSeek V4: its graph's inputs depend on the position, so it's built every step)
    if (hp.dsv4 && groups && groups->size() > 1) throw std::runtime_error("DeepSeek V4 runs one conversation at a time");
    const bool cacheable = reuse_on && n_tok == 1 && !groups && !any_image && snapshots <= 1 && !hp.dsv4;
    // A check of guesses (an undoable step): its graph stays placed on the main scheduler until another graph needs it
    // (a prompt batch; see Plan and check_main_), so check after check runs the same graph again.
    const bool plan = reuse_on && check_main_ && snapshots > 1 && !groups && !any_image && !hp.dsv4;
    lend_before_step(n_tok);                                     // (0.9.13: see lend_)
    kv_ensure(n_kv);                                             // (0.9.13: the span this step reads, see kv_grow_)
    stream_on_ = !plan && !groups && stream_ready(n_tok);
    if (tlm_on_ && n_tok == 1) {                                 // (engine) a reply's word by the token engine
        EvalOut res;
        if (engine_step(ids, n_tok, tok_pos[0], cells[0], tok_seq[0], any_image, snapshots, want_hidden, n_logits, groups, res)) {
            stream_on_ = false;
            if (routing) routing->assign((size_t)n_tok * (hp.is_moe() ? hp.n_layer : 0) * hp.n_expert_used, -1);
            auto t5 = clk::now();
            stats_.calls++; stats_.tokens += n_tok;
            stats_.compute_ms += ms(t0, t5);
            undo_guard.on = false;
            step_done(ids, n_tok, tok_seq, tok_pos, rope);
            return res;
        }
    }
    tlm_bk_ok_ = false;                                          // (engine: this step's keys reach the GPU's cache raw)
    const ReuseKey key{n_kv, routing != nullptr, n_logits, qsa_long_, want_hidden, n_tok, snapshots, hot_only_, qsa_gpu_, n_kv_swa, loop_draft_};
    const bool reuse = plan ? check_.g.ctx && key == check_.key : cacheable && reuse_.ctx && key == reuse_key_;
    ggml_backend_sched* const sc = sched_;
    Graph built;
    if (!reuse) {
        if (plan) { drop_plan(check_); drop_reuse(); }              // (the one-token graph was placed there too)
        swa_kv_build_ = n_kv_swa;
        try {
            built = hp.dsv4 ? build_dsv4(n_tok, tok_pos[0], routing != nullptr, n_logits, want_hidden, nullptr)
                            : build(n_tok, n_kv_end, routing != nullptr, n_logits, want_hidden, snapshots, groups, plan ? &check_mem(n_tok) : nullptr);
        } catch (...) { swa_kv_build_ = 0; throw; }
        swa_kv_build_ = 0;
        if (plan) { built.kept = true; check_.g = built; check_.key = key; }
    }
    Graph& g = plan ? check_.g : reuse ? reuse_ : built;
    build_images_ = build_mrope_ = false;
    g.n_tok = n_tok;
    auto t1 = clk::now();

    if (!reuse) {
        ggml_backend_sched_reset(sc);
        pin_cpu_layers(g, sc);
        if (!ggml_backend_sched_alloc_graph(sc, g.gf)) {
            if (plan) drop_plan(check_); else ggml_free(g.ctx);
            throw std::runtime_error("failed to allocate compute memory");
        }
    }
    lend_after_alloc(n_tok);                                     // (0.9.13: see lend_)
    auto t2 = clk::now();
    // TIERLM_PLAN_DIFF=1 (debugging): a check's graph laid out again should be, to the GPU, the graph it was the last
    // time at this size (the same tensors at the same places with the same inputs), or the GPU's recording of it is
    // made again. Says what differs, if anything.
    if (plan && !reuse && std::getenv("TIERLM_PLAN_DIFF")) {
        struct Sig { const void *node, *data, *buffer, *view_src; size_t view_offs; const void *src[4], *src_data[4]; int64_t ne[4]; int op; };
        static std::vector<Sig> last[10];
        std::vector<Sig> now((size_t)ggml_graph_n_nodes(g.gf));
        for (size_t i = 0; i < now.size(); ++i) {
            const ggml_tensor* t = ggml_graph_node(g.gf, (int)i);
            Sig& x = now[i];
            std::memset(&x, 0, sizeof(x));
            x.node = t; x.data = t->data; x.buffer = t->buffer; x.view_src = t->view_src; x.view_offs = t->view_offs; x.op = (int)t->op;
            for (int j = 0; j < 4; ++j) { x.src[j] = t->src[j]; x.src_data[j] = t->src[j] ? t->src[j]->data : nullptr; x.ne[j] = t->ne[j]; }
        }
        std::vector<Sig>& was = last[std::min(n_tok, 9)];
        if (!was.empty()) {
            int n_diff = 0;
            std::string first;
            const size_t n = std::min(was.size(), now.size());
            for (size_t i = 0; i < n; ++i) {
                const Sig &a = was[i], &b = now[i];
                if (!std::memcmp(&a, &b, sizeof(Sig))) continue;
                if (++n_diff > 4) continue;
                const ggml_tensor* t = ggml_graph_node(g.gf, (int)i);
                first += "\n    node " + std::to_string(i) + " " + ggml_op_name(t->op) + " '" + t->name + "':";
                if (a.node != b.node) first += " the tensor itself";
                if (a.op != b.op) first += " op";
                if (a.data != b.data) first += " its place (by " + std::to_string((long long)((const char*)b.data - (const char*)a.data)) + ")";
                if (a.buffer != b.buffer) first += " buffer";
                if (a.view_src != b.view_src || a.view_offs != b.view_offs) first += " view";
                for (int j = 0; j < 4; ++j) {
                    if (a.src[j] != b.src[j]) first += " src" + std::to_string(j);
                    if (a.src_data[j] != b.src_data[j]) first += " src" + std::to_string(j) + "'s place";
                    if (a.ne[j] != b.ne[j]) first += " ne" + std::to_string(j);
                }
            }
            std::fprintf(stderr, "plan diff: a check of %d tokens laid out again: %zu nodes (%zu before), %d differ%s\n", n_tok, now.size(),
                         was.size(), n_diff, first.c_str());
        }
        was.swap(now);
    }
    if (std::getenv("TIERLM_DUMP_SCHED") && n_tok == 1) {           // debugging: where the work switches device
        ggml_backend_t prev = nullptr;
        int layer = -1, shown = 0;
        for (int i = 0; i < ggml_graph_n_nodes(g.gf) && shown < 60; ++i) {
            ggml_tensor* t = ggml_graph_node(g.gf, i);
            if (t->op == GGML_OP_FLASH_ATTN_EXT || (t->op == GGML_OP_SOFT_MAX && !flash_attn_)) ++layer;
            ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sc, t);
            if (b == prev) continue;
            prev = b;
            ++shown;
            std::string srcs;
            for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                ggml_tensor* x = t->src[s];
                ggml_backend_buffer* buf = x->view_src ? x->view_src->buffer : x->buffer;
                srcs += std::string(" [") + ggml_op_desc(x) + (buf ? std::string(" in ") + ggml_backend_buffer_name(buf) : "") + "]";
            }
            std::fprintf(stderr, "switch at node %4d (layer ~%d): %-14s -> %-8s inputs:%s\n", i, layer, ggml_op_desc(t),
                         b ? ggml_backend_name(b) : "?", srcs.c_str());
        }
        std::fprintf(stderr, "splits %d\n", ggml_backend_sched_get_n_splits(sc));
        // TIERLM_DUMP_SCHED=2: also every step of layers 1-4 (op, where it runs, shape), and the step count per device
        if (std::atoi(std::getenv("TIERLM_DUMP_SCHED")) >= 2) {
            std::map<std::string, int> per_dev, per_op;
            layer = -1;
            for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
                ggml_tensor* t = ggml_graph_node(g.gf, i);
                if (t->op == GGML_OP_FLASH_ATTN_EXT || (t->op == GGML_OP_SOFT_MAX && !flash_attn_)) ++layer;
                ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sc, t);
                const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
                const std::string dev = b ? ggml_backend_name(b) : "?";
                if (!view) { per_dev[dev]++; per_op[ggml_op_desc(t)]++; }
                if (i < 400)
                    std::fprintf(stderr, "node %4d %-8s %-16s %-28s %lld x %lld x %lld%s\n", i, dev.c_str(), ggml_op_desc(t), t->name,
                                 (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], view ? " (view)" : "");
            }
            for (const auto& [d, n] : per_dev) std::fprintf(stderr, "steps on %s: %d per token\n", d.c_str(), n);
            std::vector<std::pair<int, std::string>> kinds;                // (and of each kind, the most first)
            for (const auto& [o, n] : per_op) kinds.push_back({n, o});
            std::sort(kinds.rbegin(), kinds.rend());
            std::string line;
            for (const auto& [n, o] : kinds) line += " " + o + " " + std::to_string(n);
            std::fprintf(stderr, "steps by kind:%s\n", line.c_str());
        }
    }

    if (g.img) {                                                  // images: their words replace the embeddings
        std::vector<int32_t> tid(ids, ids + n_tok);
        std::vector<float> keep(n_tok, 1.0f), words((size_t)hp.n_embd * n_tok, 0.0f);
        for (int t = 0; t < n_tok; ++t) {
            if (!is_image_id(ids[t])) continue;
            const ImageRec* im = image_of(ids[t]);
            std::copy_n(im->words.data() + (size_t)(ids[t] - im->first) * hp.n_embd, hp.n_embd, words.data() + (size_t)t * hp.n_embd);
            tid[t] = 0; keep[t] = 0.0f;
        }
        ggml_backend_tensor_set(g.inp, tid.data(), 0, sizeof(int32_t) * n_tok);
        ggml_backend_tensor_set(g.keep, keep.data(), 0, sizeof(float) * n_tok);
        ggml_backend_tensor_set(g.img, words.data(), 0, sizeof(float) * words.size());
    } else ggml_backend_tensor_set(g.inp, ids, 0, sizeof(int32_t) * n_tok);
    {
        std::vector<int32_t> pos(g.mrope ? 4 * (size_t)n_tok : n_tok, 0);
        for (int t = 0; t < n_tok; ++t) {
            pos[t] = rope[t][0];
            if (g.mrope) { pos[n_tok + t] = rope[t][1]; pos[2 * n_tok + t] = rope[t][2]; }
        }
        // (Nemotron rotates no positions: nothing reads them, so the graph gave them no memory)
        if (g.pos->buffer) ggml_backend_tensor_set(g.pos, pos.data(), 0, sizeof(int32_t) * pos.size());
    }
    if (g.cells->buffer) ggml_backend_tensor_set(g.cells, cells.data(), 0, sizeof(int32_t) * n_tok);
    if (g.cells_swa && g.cells_swa->buffer) ggml_backend_tensor_set(g.cells_swa, swa_cells.data(), 0, sizeof(int32_t) * n_tok);
    if (g.qsa_clast) {                                            // QSA on the GPU: the blocks this step touches, tokens' whole blocks
        // The blocks this step touches (the last one again where it touches fewer than the graph has places for): their
        // tokens' rows in the raw keys, the row each one's key is kept in (its last token's), their first tokens' positions.
        const int R = qsa_[0].ratio, nc = (int)g.qsa_clast->ne[0];
        const auto& sr = seq_rope_.empty() ? std::vector<std::array<int, 3>>() : seq_rope_[0];
        int rows_max = 1 << 30;
        for (const Layer& L : layers_) if (L.qsa_kc) rows_max = std::min(rows_max, (int)L.qsa_kc->ne[1]);
        const int b0 = tok_pos[0] / R, b1 = std::min((tok_pos[0] + n_tok - 1) / R, rows_max / R - 1);
        std::vector<int32_t> crow((size_t)nc * R), clast(nc), cpos(nc);
        for (int j = 0; j < nc; ++j) {
            const int b = std::min(b0 + j, b1), q = b * R;
            clast[j] = q + R - 1;
            for (int r = 0; r < R; ++r) crow[(size_t)j * R + r] = q + r;
            if (q < (int)sr.size() && q < tok_pos[0]) cpos[j] = sr[q][0];
            else if (q >= tok_pos[0] && q - tok_pos[0] < n_tok) cpos[j] = rope[q - tok_pos[0]][0];
            else cpos[j] = q;                                       // (not written yet: can't be seen)
        }
        std::vector<float> nb(n_tok);
        for (int t = 0; t < n_tok; ++t) nb[t] = (float)((tok_pos[t] + 1) / R);
        if (g.qsa_crow->buffer) ggml_backend_tensor_set(g.qsa_crow, crow.data(), 0, sizeof(int32_t) * crow.size());
        if (g.qsa_clast->buffer) ggml_backend_tensor_set(g.qsa_clast, clast.data(), 0, sizeof(int32_t) * nc);
        if (g.qsa_cpos->buffer) ggml_backend_tensor_set(g.qsa_cpos, cpos.data(), 0, sizeof(int32_t) * nc);
        if (g.qsa_nb->buffer) ggml_backend_tensor_set(g.qsa_nb, nb.data(), 0, sizeof(float) * n_tok);
    }
    if (g.zero_id && g.zero_id->buffer) { const int32_t z = 0; ggml_backend_tensor_set(g.zero_id, &z, 0, sizeof z); }
    if (g.ngram) {                                                 // Flash-Next: each token's n-gram rows
        const int NH = hp.ngram.heads(), back = std::max(1, hp.ngram.ngram) - 1;
        std::vector<int32_t> rows((size_t)NH * n_tok);
        // Each conversation's last tokens, this step's included: an n-gram reads only the `back` tokens before its
        // own (copying the whole conversation each step was half a megabyte at 128K). `first`: the position of h[0].
        struct Tail { int first = 0; std::vector<int32_t> h; };
        std::map<int, Tail> hist;
        for (int t = 0; t < n_tok; ++t) {
            const int s = tok_seq[t];
            auto it = hist.find(s);
            if (it == hist.end()) {
                const auto& all = seq_tok_[s];
                const int have = (int)std::min((size_t)tok_pos[t], all.size()), from = std::max(0, have - back);
                it = hist.emplace(s, Tail{from, std::vector<int32_t>(all.begin() + from, all.begin() + have)}).first;
            }
            Tail& tl = it->second;
            if (tl.first + (int)tl.h.size() != tok_pos[t]) throw std::runtime_error("the n-gram history is out of step with the conversation");
            tl.h.push_back(is_image_id(ids[t]) ? (hp.ple_image_tok >= 0 ? hp.ple_image_tok : hp.ngram.eos) : ids[t]);
            // the n-gram of position p reads p - back .. p; rows() takes the start of the conversation for positions
            // before 0, so the window is given from its first real position on (the conversation's start, or `back` back)
            const int p = tok_pos[t], lo = std::max(0, p - back);
            hp.ngram.rows(tl.h.data() + (lo - tl.first), (int64_t)(p - lo), rows.data() + (size_t)t * NH);
        }
        ggml_backend_tensor_set(g.ngram, rows.data(), 0, sizeof(int32_t) * rows.size());
        // The table on the SSD tier: ask the drive for every row this step reads, all at once, before the graph
        // gathers them one page fault after another (16 random reads a token; Flash-Next IQ3_XXS on a 5090 ran
        // 40% slower until the rows it uses were in the file cache).
        if (place_.ssd_ngram && ple_embd_->buffer && ggml_backend_buffer_is_host(ple_embd_->buffer) && !std::getenv("TIERLM_NO_NGRAM_PREFETCH")) {
            std::vector<std::pair<const void*, size_t>> r;
            r.reserve(rows.size());
            for (int32_t id : rows) r.push_back({(const char*)ple_embd_->data + (size_t)id * ple_embd_->nb[1], ple_embd_->nb[1]});
            MappedFile::prefetch_many(r);
        }
    }
    if (!hp.dsv4) fill_masks(g, n_kv, tok_seq, tok_pos);
    if (g.out_idx) {                                               // each conversation's last token
        std::vector<int32_t> idx;
        int t = 0;
        for (const SeqGroup& gr : *groups) { t += gr.n; idx.push_back(t - 1); }
        ggml_backend_tensor_set(g.out_idx, idx.data(), 0, sizeof(int32_t) * idx.size());
    }
    if (g.rope_ff) ggml_backend_tensor_set(g.rope_ff, hp.rope_ff.data(), 0, sizeof(float) * hp.rope_ff.size());
    for (auto& [t, v] : g.in_i32) if (t->buffer) ggml_backend_tensor_set(t, v.data(), 0, sizeof(int32_t) * v.size());
    for (auto& [t, v] : g.in_f32) if (t->buffer) ggml_backend_tensor_set(t, v.data(), 0, sizeof(float) * v.size());
    set_n_threads(cpu_, n_threads);
    n_threads_last_ = n_threads;
    auto t3 = clk::now();

    // TIERLM_TRACE=1: each named result's size, sum, RMS and the last token's first numbers, as it's computed
    static const bool trace = std::getenv("TIERLM_TRACE") != nullptr;
    if (trace) {
        ggml_backend_sched_set_eval_callback(sc, [](ggml_tensor* t, bool ask, void*) -> bool {
            const char* n = ggml_get_name(t);
            const bool mine = std::strncmp(n, "tr:", 3) == 0 && !std::strchr(n, ' ');   // (not the views made from it)
            if (ask) return mine;
            if (!mine || t->type != GGML_TYPE_F32) return true;
            const int64_t ne = ggml_nelements(t);
            std::vector<float> v((size_t)ne);
            if (ggml_is_contiguous(t)) ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
            else return true;
            double s = 0, ss = 0;
            for (float f : v) { s += f; ss += (double)f * f; }
            const int64_t last = ne - t->ne[0];                    // the last column's first numbers
            std::fprintf(stderr, "trace %-16s [%lld,%lld,%lld] sum %.6g rms %.6g | last: %.5g %.5g %.5g %.5g\n", n + 3,
                         (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], s, std::sqrt(ss / std::max<int64_t>(1, ne)),
                         v[(size_t)last], v[(size_t)last + 1], v[(size_t)last + 2], v[(size_t)last + 3]);
            return true;
        }, nullptr);
    }
    // TIERLM_OPPROF=1 (developers): time per kind of step (op and device), each one waited for, so the totals are
    // slower than a real run but show what grows with the number of tokens in a step. Printed every 32 steps of a size.
    static const bool opprof = std::getenv("TIERLM_OPPROF") != nullptr;
    if (std::getenv("TIERLM_SHOW_ROUTER") && n_tok == 1) {              // (developers: the raw nodes from the first softmax on)
        static bool shown = false;
        for (int i = 0; i < ggml_graph_n_nodes(g.gf) && !shown; ++i)
            if (std::strcmp(ggml_op_desc(ggml_graph_node(g.gf, i)), std::getenv("TIERLM_SHOW_ROUTER")) == 0 ||
                (!std::strcmp(std::getenv("TIERLM_SHOW_ROUTER"), "1") && ggml_graph_node(g.gf, i)->op == GGML_OP_SOFT_MAX)) {
                shown = true;
                for (int j = i; j < i + 14 && j < ggml_graph_n_nodes(g.gf); ++j) {
                    ggml_tensor* t = ggml_graph_node(g.gf, j);
                    int s0 = -1, s1 = -1;
                    for (int k = i; k < j; ++k) { if (t->src[0] == ggml_graph_node(g.gf, k)) s0 = k - i; if (t->src[1] == ggml_graph_node(g.gf, k)) s1 = k - i; }
                    std::fprintf(stderr, "router node %d: %s (src0 = node %d, src1 = node %d)\n", j - i, ggml_op_desc(t), s0, s1);
                }
            }
    }
    struct OpProf { Model* m; ggml_backend_sched* sc; clk::time_point last; std::map<std::string, double>* acc; std::map<std::string, int>* n; };
    static std::map<int, std::pair<int, std::map<std::string, double>>> opstats;
    static std::map<int, std::map<std::string, int>> opcounts;   // (how many of each, per step)
    OpProf op_state{this, sc, clk::now(), &opstats[n_tok].second, &opcounts[n_tok]};
    if (opprof && !trace) {
        ggml_backend_sched_set_eval_callback(sc, [](ggml_tensor* t, bool ask, void* ud) -> bool {
            const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                              t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
            if (ask) return !view;
            auto* st = (OpProf*)ud;
            const auto now = clk::now();
            ggml_backend_t b = ggml_backend_sched_get_tensor_backend(st->sc, t);
            std::string key = std::string(b ? ggml_backend_name(b) : "?") + " " + ggml_op_desc(t);
            static const bool names = std::getenv("TIERLM_OPPROF_NAMES") != nullptr;   // (by tensor name, layer numbers taken out)
            if (names) { std::string nm; for (const char* c = t->name; *c; ++c) if (!(*c >= '0' && *c <= '9')) nm += *c; key += " [" + nm + "]"; }
            if (t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_MUL_MAT) key += std::string(" ") + ggml_type_name(t->src[0]->type);
            (*st->acc)[key] += std::chrono::duration<double, std::milli>(now - st->last).count();
            (*st->n)[key]++;
            static int seq = std::getenv("TIERLM_OPPROF_SEQ") ? std::atoi(std::getenv("TIERLM_OPPROF_SEQ")) : 0;   // (the first N ops, in order)
            if (seq > 0 && t->ne[1] == 1 + 0 * seq) {}
            if (seq > 0) { --seq; std::fprintf(stderr, "opseq %s %s [%lld,%lld,%lld] <- %s%s%s\n", ggml_op_desc(t), t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                                                t->src[0] ? ggml_op_desc(t->src[0]) : "", t->src[1] ? ", " : "", t->src[1] ? (t->src[1]->name[0] ? t->src[1]->name : ggml_op_desc(t->src[1])) : ""); }
            st->last = now;
            return true;
        }, &op_state);
    }
    // Streamed: the first two streamed layers' RAM experts are sent now; each time a layer's are done with (its mark),
    // the layer two on is sent into the slot it frees, and the card waits for the next one's before going on.
    struct StreamCb { Model* m; std::unordered_map<const ggml_tensor*, int> at; };
    StreamCb scb{this, {}};
    const bool streaming = stream_on_ && !g.stream_marks.empty() && !opprof && !trace;
    const auto t_stream = clk::now();
    if (streaming) {
        stream_sent_ = 0;
        for (auto [t, k] : g.stream_marks) scb.at[t] = k;
        stream_send(0);
        stream_send(1);
        ggml_backend_event_wait(gpus_[0], stream_.ev[0]);
        ggml_backend_sched_set_eval_callback(sc, [](ggml_tensor* t, bool ask, void* ud) -> bool {
            auto* sb = (StreamCb*)ud;
            auto it = sb->at.find(t);
            if (ask) return it != sb->at.end();
            if (it == sb->at.end()) return true;
            const int k = it->second;
            Model* m = sb->m;
            m->stream_send(k + 2);
            if (k + 1 < (int)m->stream_.visits.size()) ggml_backend_event_wait(m->gpus_[0], m->stream_.ev[(k + 1) % 2]);
            return true;
        }, &scb);
    }
    // (0.9.13) the mailbox: the worker answers this graph's posts, in order (see moe_worker.h)
    const bool mb_run = mb_worker_ && g.moe_jobs && !g.moe_jobs->jobs.empty();
    if (mb_run) {
        // (its pool is never kept to the fast cores: with "fast cores first", the main CPU pool's threads are, and
        // spinning there between its few CPU steps they took turns with the worker's on the same cores, a Windows
        // time slice at each of its waits: seconds a token at 8 threads. Reading experts from RAM gains nothing
        // from those cores anyway.)
        set_n_threads(mb_cpu_, n_threads, false);
        mb_worker_->begin(g.moe_jobs.get());
    }
    const bool computed = ggml_backend_sched_graph_compute(sc, g.gf) == GGML_STATUS_SUCCESS;
    if (mb_run) {
        if (computed) ggml_backend_sched_synchronize(sc);
        if (!mb_worker_->end(!computed) && computed) {
            std::fprintf(stderr, "mailbox: the CPU worker didn't answer in time: off from now on\n");
            mb_on_ = false;
            stream_on_ = false;
            if (!plan && !reuse) ggml_free(g.ctx);
            drop_plans();
            throw std::runtime_error("the experts' CPU worker didn't answer (the mailbox is now off: try again)");
        }
    }
    if (streaming) {
        ggml_backend_sched_set_eval_callback(sc, nullptr, nullptr);
        ggml_backend_synchronize(stream_.copy);
        movement_.stream_steps++;
        movement_.stream_bytes += stream_sent_;
        movement_.stream_ms += std::chrono::duration<double, std::milli>(clk::now() - t_stream).count();
    } else if (computed && g.lent_bytes > 0) {
        // Handed to the GPU by the scheduler (a RAM layer's work, or RAM experts outside the stream): counted as a
        // long prompt's data too, over the step's time (the copies run alongside the GPU's work)
        movement_.stream_steps++;
        movement_.stream_bytes += g.lent_bytes;
        movement_.stream_ms += std::chrono::duration<double, std::milli>(clk::now() - t_stream).count();
    }
    stream_on_ = false;
    if (!computed) {
        if (plan) drop_plan(check_); else if (reuse) drop_reuse(); else ggml_free(g.ctx);
        throw std::runtime_error("graph compute failed");
    }
    if (opprof && !trace) {
        ggml_backend_sched_set_eval_callback(sc, nullptr, nullptr);
        auto& [cnt, acc] = opstats[n_tok];
        if (++cnt == (n_tok > 16 ? 3 : 32)) {                      // (prompt batches are few: every 3)
            std::vector<std::pair<double, std::string>> v;
            double tot = 0;
            auto& nc = opcounts[n_tok];
            int ops = 0;
            for (auto& [k, ms] : acc) { v.push_back({ms / cnt, k}); tot += ms / cnt; ops += nc[k]; }
            std::sort(v.rbegin(), v.rend());
            std::fprintf(stderr, "opprof: %d-token steps, %.2f ms each, %d ops each (each step waited for):", n_tok, tot, ops / cnt);
            const size_t shown = std::getenv("TIERLM_OPPROF_ALL") ? v.size() : 14;
            for (size_t i = 0; i < v.size() && i < shown; ++i) std::fprintf(stderr, "%s %s %.2f (%d)", i ? "," : "", v[i].second.c_str(), v[i].first, nc[v[i].second] / cnt);
            std::fprintf(stderr, "\n");
            cnt = 0; acc.clear(); nc.clear();
        }
    }
    auto t4 = clk::now();
    EvalOut res;
    read_out(g.logits, res.logits, (size_t)hp.n_vocab * g.logits->ne[1]);
    if (n_tok >= 256) check_room(n_tok);
    if (g.hidden) {
        read_out(g.hidden, res.hidden, (size_t)hp.hidden_width() * n_tok);
    }
    if (g.taps) read_out(g.taps, res.taps, (size_t)g.taps->ne[0] * n_tok);
    if (routing) {
        // [token][layer][pick] for every layer; layers without experts (Flint's dense first layers) get -1
        const int L = hp.is_moe() ? hp.n_layer : 0, K = hp.n_expert_used, R = (int)g.orders.size();
        routing->assign((size_t)n_tok * L * K, -1);
        extra_picks_.clear();
        if (g.routing) {                                                  // laid out [moe layer][token][pick]
            std::vector<int32_t> buf((size_t)ggml_nelements(g.routing));
            ggml_backend_tensor_get(g.routing, buf.data(), 0, sizeof(int32_t) * buf.size());
            size_t at = 0;
            std::vector<uint8_t> seen((size_t)std::max(L, 1), 0);
            for (int r = 0; r < R; ++r) {
                const int l = g.order_layers[r];
                const int kl = std::min(K, hp.n_used_at(l));              // (a block that picks fewer leaves the rest -1)
                if (l < L && seen[l]++) {
                    // A later pass of a loop layer (Inkling 2): kept aside (see extra_picks_). Until 0.9.5 it took the
                    // first pass's place, so only the last pass counted toward the VRAM experts and the busiest.
                    const int E = hp.n_expert;
                    std::lock_guard<std::mutex> lk(extra_mu_);
                    if (extra_counts_.size() != (size_t)L * E) extra_counts_.assign((size_t)L * E, 0.0f);
                    for (int t = 0; t < n_tok; ++t)
                        for (int k = 0; k < kl; ++k) {
                            const int32_t e = buf[at + (size_t)t * kl + k];
                            if (e < 0 || e >= E) continue;
                            extra_picks_.push_back(l * E + e);
                            extra_counts_[(size_t)l * E + e] += 1.0f;
                        }
                } else
                    for (int t = 0; t < n_tok; ++t)
                        for (int k = 0; k < kl; ++k)
                            (*routing)[((size_t)t * L + l) * K + k] = buf[at + (size_t)t * kl + k];
                at += (size_t)kl * n_tok;
            }
        }
    }
    // TIERLM_ROUTE_DUMP=file (developers): every step's picks, for trying VRAM-expert rules on a real conversation
    // offline: int32 n_tok, n_layer, n_used, snapshots; then int16 picks [n_tok][n_layer][n_used].
    if (routing && !routing->empty()) {
        static FILE* const dump = [] { const char* e = std::getenv("TIERLM_ROUTE_DUMP"); return e ? std::fopen(e, "wb") : nullptr; }();
        static bool first = true;
        if (dump && first) {                                      // the VRAM experts at the start: int32 -1, layers, n_expert, 0;
            first = false;                                        // per layer int32 layer, slots; float score[E]; uint8 in VRAM[E]
            const int32_t head[4] = { -1, (int32_t)live_.size(), hp.n_expert, 0 };
            std::fwrite(head, sizeof(head), 1, dump);
            for (const LiveLayer& ll : live_) {
                const int32_t lh[2] = { ll.layer, ll.H };
                std::fwrite(lh, sizeof(lh), 1, dump);
                std::fwrite(ll.score.data(), sizeof(float), ll.score.size(), dump);
                std::vector<uint8_t> in(ll.slot_of.size());
                for (size_t e = 0; e < in.size(); ++e) in[e] = ll.slot_of[e] >= 0;
                std::fwrite(in.data(), 1, in.size(), dump);
            }
        }
        if (dump) {
            const int32_t head[4] = { n_tok, hp.n_layer, hp.n_expert_used, snapshots };
            std::fwrite(head, sizeof(head), 1, dump);
            std::vector<int16_t> picks(routing->size());
            for (size_t i = 0; i < picks.size(); ++i) picks[i] = (int16_t)(*routing)[i];
            std::fwrite(picks.data(), sizeof(int16_t), picks.size(), dump);
            std::fflush(dump);
        }
    }
    if (routing && !live_.empty() && !live_frozen_) adapt_hot(*routing, n_tok);
    for (auto [qi, kr] : g.qsa_k) {                                // QSA: this step's indexer keys, kept by position
        const int D = hp.qsa_dim;
        std::vector<float> k((size_t)D * n_tok);
        ggml_backend_tensor_get(kr, k.data(), 0, k.size() * sizeof(float));
        for (int t = 0; t < n_tok; ++t) {
            auto& v = qsa_[qi].keys[tok_seq[t]];
            v.resize((size_t)tok_pos[t] * D);
            auto& bl = qsa_[qi].blocks[tok_seq[t]];                // blocks from here on are made again
            if (bl.size() > (size_t)(tok_pos[t] / qsa_[qi].ratio) * D) bl.resize((size_t)(tok_pos[t] / qsa_[qi].ratio) * D);
            v.insert(v.end(), k.begin() + (size_t)t * D, k.begin() + (size_t)(t + 1) * D);
        }
    }
    if (snapshots > 1) { pending_ = new Graph(g); }              // kept for accept()
    else if (plan) {}                                             // (a check that can't be undone: the plan stays)
    else if (cacheable) { if (!reuse) { reuse_ = g; reuse_key_ = key; } }   // kept to run again
    else ggml_free(g.ctx);
    auto t5 = clk::now();
    stats_.calls++; stats_.tokens += n_tok;
    stats_.build_ms += ms(t0, t1); stats_.alloc_ms += ms(t1, t2); stats_.input_ms += ms(t2, t3);
    stats_.compute_ms += ms(t3, t4); stats_.output_ms += ms(t4, t5);
    stats_.splits = ggml_backend_sched_get_n_splits(sc); stats_.copies = ggml_backend_sched_get_n_copies(sc);
    undo_guard.on = false;
    step_done(ids, n_tok, tok_seq, tok_pos, rope);
    if (std::getenv("TIERLM_PROFILE")) profile_step(n_tok, ms(t0, t3), ms(t3, t4), ms(t4, t5), ms(t0, t1), ms(t1, t2));
    if (n_tok > 64 && std::getenv("TIERLM_PROFILE_PROMPT"))       // a prompt's batches, one line each
        std::fprintf(stderr, "prompt batch: %d tokens at %d: build %.0f, alloc %.0f, inputs %.0f, compute %.0f, after %.0f ms "
                     "(%d splits, %d copies)\n", n_tok, n_past_ - n_tok, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t4, t5),
                     stats_.splits, stats_.copies);
    return res;
}


// Live hot experts: after each step, count which experts the router picked in each split layer, and move the most
// wanted ones that sit in RAM into VRAM in place of the least wanted ones there. Scores fade by 3% a token, so a
// conversation's current topic counts most; a newcomer must beat the expert it replaces clearly (x1.3 + 0.5),
// so two experts of about equal use don't keep swapping. Each step copies at most TIERLM_LIVE_MB (default 32 MB)
// and two experts per layer, starting at a different layer each step so all get their turn. The copy is from the
// RAM part (which holds every expert) into the VRAM slot; then the three small maps change. Results don't change:
// each pick is computed in whichever part holds it, as with a fixed set. Called with the device lock held, after
// the step's work is done, so no graph is using the slot.
void Model::adapt_hot(const std::vector<int32_t>& routing, int n_tok) {
    const Hparams& hp = hp_;
    const int E = hp.n_expert, K = hp.n_expert_used, NL = hp.n_layer;
    // How much to move per step: a share of the step's own time (TIERLM_LIVE_SHARE, default 8%), from how long the
    // last steps took and how fast moves went, at most TIERLM_LIVE_MB (default 32). Measured on an RTX 3070 laptop with
    // Qwen3.6-35B-A3B over five subjects: a fixed 32 MB per word spent a quarter of the time moving experts and ran
    // slower than not moving them at all (28.1 against 30.7 tok/s); 8 MB, about 8% of the time, was the fastest (33.1),
    // 4 MB as fast (fewer moves, a lower VRAM share), 16 MB a little slower.
    static const size_t cap_bytes = [] { const char* e = std::getenv("TIERLM_LIVE_MB"); return (size_t)((e ? std::atof(e) : 32.0) * 1024 * 1024); }();
    static const double share = [] { const char* e = std::getenv("TIERLM_LIVE_SHARE"); return e ? std::atof(e) : 0.08; }();
    static const bool eager = std::getenv("TIERLM_LIVE_EAGER") != nullptr;   // tests: swap at every chance
    const auto now0 = std::chrono::steady_clock::now();
    const bool prompt = n_tok > 16;                                             // (a speculative check is a few tokens: a word's step)
    if (!prompt && live_last_.time_since_epoch().count() != 0) {
        const double step = std::chrono::duration<double, std::milli>(now0 - live_last_).count();
        if (step > 0 && step < 5000) live_step_ms_ = live_step_ms_ > 0 ? 0.8 * live_step_ms_ + 0.2 * step : step;
    }
    // (what a step may spend adds up while unused, so a budget smaller than one expert still moves one now and then)
    size_t allowance = (size_t)8 << 20;                                         // (until moves have been timed)
    if (live_step_ms_ > 0 && live_ms_per_mb_ > 0) allowance = (size_t)(share * live_step_ms_ / live_ms_per_mb_ * 1024 * 1024);
    size_t budget_bytes = std::min(cap_bytes, live_credit_ + allowance);
    if (prompt || eager) budget_bytes = cap_bytes;                              // a prompt: a long step (tests: every chance)
    static const double prompt_ms = [] { const char* e = std::getenv("TIERLM_LIVE_PROMPT_MS"); return e ? std::atof(e) : 250.0; }();
    static const double prompt_hit = [] { const char* e = std::getenv("TIERLM_LIVE_PROMPT_HIT"); return e ? std::atof(e) : 0.62; }();
    const uint64_t picks0 = live_stats_.picks, hits0 = live_stats_.hits;
    static const int per_layer = [] { const char* e = std::getenv("TIERLM_LIVE_PER_LAYER"); return e ? std::max(0, std::atoi(e)) : 2; }();
    static const float margin = [] { const char* e = std::getenv("TIERLM_LIVE_MARGIN"); return e ? (float)std::atof(e) : 1.3f; }();
    if ((int)routing.size() < n_tok * NL * K) return;
    // The RAM parts are kept in the file's layout in plain host memory (see the repack choice in load), so an expert
    // is one contiguous slice to copy. Anything else is never read back (a repacked buffer can't be).
    for (const LiveLayer& ll : live_)
        for (const LivePart& p : ll.parts)
            if (!ggml_backend_buffer_is_host(p.cold->buffer)) return;
    const float decay = std::pow(0.97f, (float)n_tok);
    for (LiveLayer& ll : live_) {
        for (float& s : ll.score) s *= decay;
        for (int t = 0; t < n_tok; ++t)
            for (int k = 0; k < K; ++k) {
                const int e = routing[((size_t)t * NL + ll.layer) * K + k];
                if (e < 0 || e >= E) continue;
                ll.score[e] += 1.0f;
                live_stats_.picks++;
                if (ll.slot_of[e] >= 0) live_stats_.hits++;
            }
    }
    if (!extra_picks_.empty()) {                                     // the loop layers' later passes (Inkling 2)
        std::vector<int> at((size_t)NL, -1);
        for (size_t i = 0; i < live_.size(); ++i) at[live_[i].layer] = (int)i;
        for (int32_t le : extra_picks_) {
            const int l = le / E, e = le % E;
            if (l < 0 || l >= NL || at[l] < 0) continue;
            LiveLayer& ll = live_[at[l]];
            ll.score[e] += 1.0f;
            live_stats_.picks++;
            if (ll.slot_of[e] >= 0) live_stats_.hits++;
        }
    }
    // After a prompt batch whose picks the VRAM experts served poorly (a new subject): as many moves as pay, so the
    // reply starts with the prompt's experts in VRAM instead of catching up 8% of a step at a time. How long it may
    // take goes by how poorly: nothing at 62% served or more, up to a quarter of a second at 45% or less (measured on
    // Flash-Next, RTX 5090: batches on the subject the experts suit were served 65-82%, a new subject's 42-54%; a
    // burst moves about 750 experts in 250 ms, and the next batch is then served 74-80%, so a long prompt pays once).
    // Not for a prompt the experts already suit: there the moves bring in the prompt's own experts in place of ones
    // the reply uses, and replies ran 4-6% slower.
    // TIERLM_LIVE_PROMPT_MS: the longest (0: never, as before 0.8.7); TIERLM_LIVE_PROMPT_HIT: the share where it starts.
    const uint64_t picks = live_stats_.picks - picks0, hits = live_stats_.hits - hits0;
    const double served = picks ? (double)hits / (double)picks : 1.0;
    const double burst_ms = prompt && !eager ? prompt_ms * std::min(1.0, std::max(0.0, (prompt_hit - served) / 0.17)) : 0.0;
    const bool burst = burst_ms >= 10.0;
    if (burst) budget_bytes = live_ms_per_mb_ > 0 ? (size_t)(burst_ms / live_ms_per_mb_ * 1024 * 1024) : (size_t)(burst_ms / 250.0 * 256) << 20;
    const auto t0 = std::chrono::steady_clock::now();
    size_t spent = 0;
    const int n = (int)live_.size();
    // The copies go on the GPU's queue without waiting for each (one wait at the end): the incoming expert's bytes are
    // staged first, since its RAM slot receives the outgoing one. (TIERLM_LIVE_SYNC=1: wait for each copy, as before.)
    static const bool sync_each = std::getenv("TIERLM_LIVE_SYNC") != nullptr;
    ggml_backend* gpu = sync_each || gpus_.empty() ? nullptr : gpus_[0];
    swap_buf_.clear();
    map_stage_.clear();
    if (gpu && map_stage_.capacity() < 4096) map_stage_.reserve(4096);
    // (a burst is staged 64 MB at a time: the copies queued so far are waited for when the staging memory is full)
    const size_t stage = std::min(budget_bytes, (size_t)64 << 20) + ((size_t)64 << 20);
    // The staging memory is pinned (0.9.7): copied to the card from ordinary memory, the incoming experts went at the
    // speed of ordinary memory, 15.8 to 22.3 GB/s on PCIe 5.0 x16 cards that take 57.9 from pinned memory (RTX 5080 and
    // 5090, tierlm-linktest). Held at its largest from then on: 128 MB at most. TIERLM_LIVE_PIN=0: ordinary memory.
    static const bool pin_off = std::getenv("TIERLM_LIVE_PIN") && !std::strcmp(std::getenv("TIERLM_LIVE_PIN"), "0");
    if (gpu && !pin_off && swap_pin_cap_ < stage) {
        if (swap_pin_) { ggml_backend_synchronize(gpu); ggml_backend_buffer_free(swap_pin_); swap_pin_ = nullptr; swap_pin_cap_ = 0; }
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(gpu));
        if (host) swap_pin_ = ggml_backend_buft_alloc_buffer(host, stage);
        if (swap_pin_) swap_pin_cap_ = stage;
    }
    char* const pin = gpu && swap_pin_ ? (char*)ggml_backend_buffer_get_base(swap_pin_) : nullptr;
    size_t pin_used = 0;
    // With pinned staging the copies go in batches (0.9.7): the moves are decided first, then the incoming experts'
    // bytes are copied into the staging memory by several threads at once, then all the transfers are queued. One
    // thread copying each piece as it was decided was most of a move's time: about 0.25 ms an expert on an RTX 5090
    // (16-17 GB/s both ways, on a link that takes 57.9 one way). A batch goes out when the staging memory is full, or
    // when a move would read a RAM slot an earlier move of the batch writes (its expert isn't there yet).
    struct Job { const ggml_tensor* hot; char* ram; size_t at, per, off; };
    std::vector<Job> jobs;
    std::set<const char*> pending;                       // RAM slots the queued batch writes
    bool queued = false;                                 // a batch is on the card's queue, reading the staging memory
    auto flush = [&]() {
        if (jobs.empty()) return;
        if (queued) ggml_backend_synchronize(gpu);       // (the staging memory is read by the batch before)
        size_t total = 0;
        for (const Job& j : jobs) total += j.per;
        const int nt = (int)std::clamp<size_t>(total >> 22, 1, (size_t)std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 8));
        auto copy = [&](int t) {                         // (thread t: every nt-th job)
            for (size_t i = (size_t)t; i < jobs.size(); i += (size_t)nt) std::memcpy(pin + jobs[i].off, jobs[i].ram, jobs[i].per);
        };
        if (nt == 1) copy(0);
        else {
            std::vector<std::thread> th;
            for (int t = 1; t < nt; ++t) th.emplace_back(copy, t);
            copy(0);
            for (auto& x : th) x.join();
        }
        for (const Job& j : jobs) {
            ggml_backend_tensor_get_async(gpu, (ggml_tensor*)j.hot, j.ram, j.at, j.per);   // out: VRAM slot -> its RAM slot
            ggml_backend_tensor_set_async(gpu, (ggml_tensor*)j.hot, pin + j.off, j.at, j.per);   // in: staged -> VRAM slot
        }
        jobs.clear(); pending.clear(); pin_used = 0; queued = true;
    };
    if (gpu && !pin && swap_buf_.capacity() < stage) swap_buf_.reserve(stage);
    static int start = 0;
    start = n ? (start + 1) % n : 0;
    bool any = false;
    long long moved_total = 0;
    for (int pass = 0, moved = 1; moved && pass < (burst ? 64 : 1); ++pass) {     // (a burst: round after round while any layer moves one)
    moved = 0;
    for (int j = 0; j < n && spent < budget_bytes; ++j) {
        LiveLayer& ll = live_[(start + j) % n];
        size_t per_expert = 0;
        for (const LivePart& p : ll.parts) per_expert += 2 * p.hot->nb[2];   // (both ways)
        for (int s = 0; s < per_layer && spent + per_expert <= budget_bytes; ++s) {
            int in = -1, out = -1;                               // the best expert in RAM, the worst in VRAM
            for (int e = 0; e < E; ++e) {
                if (ll.slot_of[e] < 0) { if (in < 0 || ll.score[e] > ll.score[in]) in = e; }
                else if (ll.slot_of[e] < ll.H && (out < 0 || ll.score[e] < ll.score[out])) out = e;   // (not a lent copy: see lend_)
            }
            if (in < 0 || out < 0 || ll.score[in] <= (eager ? ll.score[out] : ll.score[out] * margin + 0.5f)) break;
            // Trade places: `in` from its RAM slot into out's VRAM slot, `out` back into that RAM slot.
            const int slot = ll.slot_of[out], cs = ll.cold_of[in];
            for (const LivePart& p : ll.parts) {
                const size_t per = p.hot->nb[2];
                char* ram = (char*)p.cold->data + (size_t)cs * per;
                const bool on_card = gpu && p.hot->buffer && ggml_backend_buffer_get_type(p.hot->buffer) == ggml_backend_get_default_buffer_type(gpu);
                if (on_card && pin && per <= swap_pin_cap_) {
                    if (pin_used + per > swap_pin_cap_ || pending.count(ram)) flush();
                    jobs.push_back({p.hot, ram, (size_t)slot * per, per, pin_used});
                    pending.insert(ram);
                    pin_used += per;
                } else if (on_card) {
                    flush();
                    if (queued) { ggml_backend_synchronize(gpu); queued = false; }   // (it may write this RAM slot)
                    if (swap_buf_.size() + per > swap_buf_.capacity()) { ggml_backend_synchronize(gpu); swap_buf_.clear(); }
                    const size_t off = swap_buf_.size();
                    swap_buf_.insert(swap_buf_.end(), ram, ram + per);          // (capacity reserved: never moves)
                    ggml_backend_tensor_get_async(gpu, p.hot, ram, (size_t)slot * per, per);
                    ggml_backend_tensor_set_async(gpu, p.hot, swap_buf_.data() + off, (size_t)slot * per, per);
                } else {
                    swap_buf_.assign(ram, ram + per);
                    ggml_backend_tensor_get(p.hot, ram, (size_t)slot * per, per);
                    ggml_backend_tensor_set(p.hot, swap_buf_.data(), (size_t)slot * per, per);
                }
            }
            const int32_t h_in = slot, h_out = ll.H, c_in = E - ll.H, c_out = cs;
            const float m_in = 1.0f, m_out = 0.0f;
            ggml_backend_tensor_set(ll.map_hot, &h_in, sizeof(int32_t) * in, sizeof(int32_t));
            ggml_backend_tensor_set(ll.map_hot, &h_out, sizeof(int32_t) * out, sizeof(int32_t));
            ggml_backend_tensor_set(ll.map_cold, &c_in, sizeof(int32_t) * in, sizeof(int32_t));
            ggml_backend_tensor_set(ll.map_cold, &c_out, sizeof(int32_t) * out, sizeof(int32_t));
            ggml_backend_tensor_set(ll.mask, &m_in, sizeof(float) * in, sizeof(float));
            ggml_backend_tensor_set(ll.mask, &m_out, sizeof(float) * out, sizeof(float));
            if (ll.map_hot_g) {
                const float b_in = 0.0f, b_out = -1e9f;
                // The VRAM copies of the maps: on the GPU's queue with the experts' bytes (each write waited for
                // on its own was four round trips to the card a move; a reply moves one or two a token). Their new
                // entries are staged where they stay put until the wait at the end.
                const bool queue = gpu && ll.map_hot_g->buffer && ll.hot_bias_g->buffer &&
                                   ggml_backend_buffer_get_type(ll.map_hot_g->buffer) == ggml_backend_get_default_buffer_type(gpu) &&
                                   ggml_backend_buffer_get_type(ll.hot_bias_g->buffer) == ggml_backend_get_default_buffer_type(gpu) &&
                                   (!ll.hot_mask_g || (ll.hot_mask_g->buffer &&
                                    ggml_backend_buffer_get_type(ll.hot_mask_g->buffer) == ggml_backend_get_default_buffer_type(gpu)));
                if (queue) {
                    if (map_stage_.size() + 6 > map_stage_.capacity()) { ggml_backend_synchronize(gpu); map_stage_.clear(); }
                    uint32_t v[6];
                    std::memcpy(&v[0], &h_in, 4); std::memcpy(&v[1], &h_out, 4); std::memcpy(&v[2], &b_in, 4); std::memcpy(&v[3], &b_out, 4);
                    std::memcpy(&v[4], &m_in, 4); std::memcpy(&v[5], &m_out, 4);
                    const size_t at = map_stage_.size();
                    map_stage_.insert(map_stage_.end(), v, v + 6);                // (capacity reserved: never moves)
                    ggml_backend_tensor_set_async(gpu, ll.map_hot_g, &map_stage_[at], sizeof(int32_t) * in, sizeof(int32_t));
                    ggml_backend_tensor_set_async(gpu, ll.map_hot_g, &map_stage_[at + 1], sizeof(int32_t) * out, sizeof(int32_t));
                    ggml_backend_tensor_set_async(gpu, ll.hot_bias_g, &map_stage_[at + 2], sizeof(float) * in, sizeof(float));
                    ggml_backend_tensor_set_async(gpu, ll.hot_bias_g, &map_stage_[at + 3], sizeof(float) * out, sizeof(float));
                    if (ll.hot_mask_g) {
                        ggml_backend_tensor_set_async(gpu, ll.hot_mask_g, &map_stage_[at + 4], sizeof(float) * in, sizeof(float));
                        ggml_backend_tensor_set_async(gpu, ll.hot_mask_g, &map_stage_[at + 5], sizeof(float) * out, sizeof(float));
                    }
                } else {
                    ggml_backend_tensor_set(ll.map_hot_g, &h_in, sizeof(int32_t) * in, sizeof(int32_t));
                    ggml_backend_tensor_set(ll.map_hot_g, &h_out, sizeof(int32_t) * out, sizeof(int32_t));
                    ggml_backend_tensor_set(ll.hot_bias_g, &b_in, sizeof(float) * in, sizeof(float));
                    ggml_backend_tensor_set(ll.hot_bias_g, &b_out, sizeof(float) * out, sizeof(float));
                    if (ll.hot_mask_g) {
                        ggml_backend_tensor_set(ll.hot_mask_g, &m_in, sizeof(float) * in, sizeof(float));
                        ggml_backend_tensor_set(ll.hot_mask_g, &m_out, sizeof(float) * out, sizeof(float));
                    }
                }
            }
            ll.slot_of[in] = slot; ll.slot_of[out] = -1; ll.in_slot[slot] = in;
            ll.cold_of[out] = cs; ll.cold_of[in] = -1;
            spent += per_expert;
            live_stats_.swaps++;
            ++moved_total;
            any = true; ++moved;
            if (ll.layer < (int)place_.hot.size()) {             // the dashboard's map of VRAM experts
                auto& v = place_.hot[ll.layer];
                v = ll.in_slot;
                std::sort(v.begin(), v.end());
            }
        }
    }
    }
    if (gpu) flush();
    if (any && gpu) ggml_backend_synchronize(gpu);                // the outgoing experts are in RAM before the CPU's next step
    const auto t1 = std::chrono::steady_clock::now();
    if (any) {
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        live_stats_.swap_ms += ms;
        live_stats_.swap_bytes += (double)spent;
        movement_.moves += moved_total;
        movement_.move_bytes += (double)spent;
        movement_.move_ms += ms;
        const double mb = spent / (1024.0 * 1024.0);
        if (mb > 0) live_ms_per_mb_ = live_ms_per_mb_ > 0 ? 0.8 * live_ms_per_mb_ + 0.2 * (ms / mb) : ms / mb;
    }
    if (prompt && std::getenv("TIERLM_LIVE_TRACE"))                // (developers: what each prompt batch found and did)
        std::fprintf(stderr, "live: prompt batch of %d tokens, VRAM experts served %.0f%% of its picks; moved %zu MB in %.0f ms%s\n", n_tok,
                     picks ? 100.0 * hits / picks : 0.0, spent >> 20, std::chrono::duration<double, std::milli>(t1 - t0).count(), burst ? " (burst)" : "");
    live_last_ = t1;
    live_credit_ = prompt || eager ? 0 : budget_bytes - std::min(spent, budget_bytes);
}

}
