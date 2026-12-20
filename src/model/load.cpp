// src/model/load.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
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
#include "model/internal.h"
#include "tlm/tensor.h"       // check P lines (engine/include/tlm/CHECK_LINES.md)


namespace tierlm {

static const char* kArchs[] = { "llama", "qwen2", "qwen3", "qwen3moe", "olmoe", "qwen35", "qwen35moe", "qwen3next", "gpt-oss", "flint", "deepseek2", "qwen4exp", "nemotron_h_moe", "deepseek4", "gemma3", "gemma4", "inkling2", "inkling2_loop", "sensenova_loop", "nemochonk" };
bool arch_supported(const std::string& arch) {
    for (const char* a : kArchs) if (arch == a) return true;
    return false;
}
std::vector<std::string> supported_archs() { return std::vector<std::string>(std::begin(kArchs), std::end(kArchs)); }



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
    // check P (TIERLM_SHOW_HOMES): the final load's weights, one line each (see LoadState::sec_homes)
    auto homes = [](std::unique_ptr<Model> mm) { if (!mm->homes_lines_.empty()) std::fputs(mm->homes_lines_.c_str(), stderr); return mm; };
    if (!tight) return homes(warm(std::move(m)));
    std::fprintf(stderr, "VRAM: this model needs %d MB free for the GPU's working memory and %d MB was kept; loading again "
                         "with %d MB kept, so replies don't slow down when VRAM runs out (once: it's remembered)\n", need, used, need);
    m.reset();
    o.vram_reserve_mb = need;
    m = load_once(path, o);
    // (what it needs with that much kept, if still more: for next time)
    if (!o.vram_note.empty() && m->place_.compute_gpu > 0 && need_of(*m) > need + 64) note(need_of(*m));
    m->note_path_ = o.vram_note; m->note_key_ = key;
    return homes(warm(std::move(m)));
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

// S2 (rebuild/contracts/SPLIT_PLAN.md): load_once's state, shared by its sections (one member function each). The
// members are the locals that more than one section uses, in the order load_once declared them (so they are
// destroyed in the same order); a section's own locals stay in its function.
struct Model::LoadState {
    LoadState(const std::string& path, const LoadOptions& opt)
        : path(path), opt(opt), m(new Model()), device(opt.device), max_ctx(opt.max_ctx), hp(m->hp_),
          usage(opt.expert_usage.empty() ? usage_env : opt.expert_usage) {}
    const std::string& path;
    const LoadOptions& opt;
    std::unique_ptr<Model> m;
    const std::string& device;
    const int max_ctx;
    SplitInfo split;
    struct Source { int part; size_t offset; ggml_tensor* t; };
    std::vector<Source> sources;
    gguf_context* g = nullptr;                                     // part 1: the model's settings
    std::unique_ptr<gguf_context, void (*)(gguf_context*)> g_owner{nullptr, gguf_free};
    std::set<const ggml_tensor*> bf16_conv;
    void (*bf16_to_q8)(const ggml_tensor* t, const char* src, char* dst) = nullptr;
    std::string arch;
    Hparams& hp;
    struct MlaDerive { int layer; ggml_tensor *kv = nullptr, *k = nullptr, *v = nullptr; bool k_t = false, v_t = false; ggml_tensor *kb = nullptr, *vb = nullptr; };
    std::vector<MlaDerive> mla_derive;
    std::set<const ggml_tensor*> skip_load;                        // in the file but not loaded (rearranged instead)
    struct InkPack { ggml_tensor* t; std::vector<ggml_tensor*> parts; };
    std::vector<InkPack> ink_packs;
    std::vector<std::string> paths;
    bool opt_mtp = false;
    bool want_mtp = false;
    int nl_all = 0;
    std::function<bool(int)> ring_il;
    std::function<size_t(int)> layer_mem;
    bool kv_ram_all = false;
    std::function<size_t(int)> kv_part;
    int G = 0;
    ggml_backend_buffer_type_t cpu_buft = nullptr;
    std::vector<ggml_backend_buffer_type_t> bufts;
    size_t igpu_taken = 0;
    std::vector<ggml_tensor*> on_cpu;
    std::vector<bool> kv_gpu;
    std::vector<std::vector<ggml_tensor*>> on_dev;       // per GPU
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
    int E = 0;
    std::vector<float> usage_env;                                     // tests: TIERLM_EXPERT_USAGE=<seed> makes up usage counts
    const std::vector<float>& usage;
    bool use_hot = false;
    bool live = false;
    size_t lend_gran = 0;
    ggml_backend_buffer_t (*lend_alloc)(int, size_t) = nullptr;
    int lend_dev = 0;
    struct LendTh { int layer; ggml_tensor* hot; };
    std::vector<LendTh> lend_th;                                   // the VRAM parts laid out in the lent region
    std::map<const ggml_tensor*, LendPart> lend_info;              // ... and where (bind_layer)
    std::vector<std::vector<int>> hot_ids;
    std::vector<ggml_tensor*> on_ssd;
    std::vector<ggml_tensor*> cold_inplace;                 // split layers' RAM parts read from the model file (RAM short)
    std::set<const ggml_tensor*> ssd_set;
    size_t copy_total = 0;                                   // bytes copied to the drive now (progress)
    std::vector<std::ifstream> files;
    int n_seq = 0;
    std::vector<ggml_backend_t> backends;
    int n_backends = 0;
    bool offload = false;
    std::vector<ggml_backend_buffer_type_t> sched_bufts;

    void sec_devices();    // pick the device(s), CPU backend, cold-offload threshold
    void sec_headers();    // read the GGUF headers of every part; bf16_q8 setup
    void sec_hparams();    // metadata helpers, hyperparameters of every family, MLA/Inkling load-time plans
    void sec_drafters();   // MTP companion file, DFlash drafter tensors, shape checks
    void sec_placement();  // tier loader: KV precision, rings, per-layer memory, budgets, groups, hot experts, split KV, GPUs
    void sec_ssd();        // the SSD tier: what goes to the drive
    void sec_alloc();      // buffers: VRAM, pinned RAM, CPU repack, SSD files, cold experts mapped in place
    void sec_read();       // read every tensor from the file(s) into place
    void sec_rearrange();  // MLA rearrangement
    void sec_bind();       // bind global tensors and every layer; MTP block; loops
    void sec_kv();         // the KV cache
    void sec_sched();      // graph size, flash attention, scheduler, streaming, batch sizes
    void sec_reserve();    // DFlash weights, compute memory reserve, draft plans
    void sec_homes();      // check P: where every weight lives (TIERLM_SHOW_HOMES; printed by load)
};

std::unique_ptr<Model> Model::load_once(const std::string& path, const LoadOptions& opt) {
    LoadState st(path, opt);
    st.sec_devices();
    st.sec_headers();
    st.sec_hparams();
    st.sec_drafters();
    st.sec_placement();
    st.sec_ssd();
    st.sec_alloc();
    st.sec_read();
    st.sec_rearrange();
    st.sec_bind();
    st.sec_kv();
    st.sec_sched();
    st.sec_reserve();
    st.sec_homes();
    return std::move(st.m);
}

// ---- pick the device(s), CPU backend, cold-offload threshold ----
void Model::LoadState::sec_devices() {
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

}

// ---- read the GGUF headers of every part; bf16_q8 setup ----
void Model::LoadState::sec_headers() {
    // ---- read the headers: tensor shapes/types only, no data yet ----
    // A model may be split over several files; part 1 has the settings, every part has some tensors.
    split = gguf_split_info(path);
    if (!split.missing.empty())
        throw std::runtime_error("this model has " + std::to_string(split.count) + " parts, but " + split.missing + " is missing");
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
    g_owner.reset(g);
    // (engine, see LoadOptions::bf16_q8) BF16 matrices of the plain products as Q8_0 from here on: their size, where
    // they go and what reads them all see Q8_0; the file's BF16 bytes are turned into it as they're read (bf16_conv).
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
    bf16_to_q8 = [](const ggml_tensor* t, const char* src, char* dst) {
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
}

// ---- metadata helpers, hyperparameters of every family, MLA/Inkling load-time plans ----
void Model::LoadState::sec_hparams() {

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

    arch = str("general.architecture");
    if (!arch_supported(arch)) throw std::runtime_error("the " + arch + " architecture is not supported yet");
    // PrismML's Bonsai 2: weights stored rotated (a Hadamard transform, declared under prism.hadamard.*). Without the
    // matching transform on the way in, the model loads and writes gibberish, so it is refused until tierlm has it.
    for (int64_t i = 0; i < gguf_get_n_kv(g); ++i)
        if (std::strncmp(gguf_get_key(g, i), "prism.hadamard", 14) == 0) {
           
            throw std::runtime_error("Bonsai 2 (ternary weights stored in a rotated form) is not supported yet");
        }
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
    // Inkling 2 (lean): weights that read the same input, or that are applied together, packed into one tensor at load,
    // so one GPU step does what several did (a token is thousands of small steps: see ink_layers). Only parts of one
    // type and row length; their bytes one after the other, as in the file. The parts aren't loaded: from then on they
    // are views of the pack (bound below), so nothing is stored twice.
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
}

// ---- MTP companion file, DFlash drafter tensors, shape checks ----
void Model::LoadState::sec_drafters() {
    // Speculation with a separate MTP draft file: add its draft-block tensors as one more part. A model with its own
    // draft block takes the separate file's instead when there is one (0.9.10): an "mtp-" file is put there on
    // purpose, and is how a newer draft block comes (Qwen4-35B-A3B's of Dec 7, its built-in one being the old one).
    // Only when every tensor has the same shape as the built-in one (its type may differ: Unsloth's quants hold the
    // block in their own types, the file is Q8_0); otherwise the built-in one stays. A built-in tensor of another type
    // is renamed and not loaded, and the file's takes its name.
    // TIERLM_MTP_FILE=0: the built-in one always, and a separate file only beside the model, as before.
    paths = split.paths;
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
    opt_mtp = opt.mtp && !use_dflash;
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
}

// ---- tier loader: KV precision, rings, per-layer memory, budgets, groups, hot experts, split KV, GPUs ----
void Model::LoadState::sec_placement() {
    // Layers to load: the model's, plus the MTP draft block (stored as layer n_layer) when speculating.
    want_mtp = opt_mtp && hp.n_nextn > 0 &&
                          ggml_get_tensor(m->wctx_, ("blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight").c_str());
    nl_all = hp.n_layer + (want_mtp ? 1 : 0);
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
    ring_il = [&](int il) {
        return m->swa_R_ > 0 && il < hp.n_layer && hp.is_swa(il) && !(hp.qsa_budget > 0 && il < (int)hp.qsa_ratio.size() && hp.qsa_ratio[il] > 0);
    };
    // Conversation memory per layer: a KV cache for attention layers, a small fixed-size state for DeltaNet layers.
    layer_mem = [&](int il) -> size_t {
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
    kv_ram_all = [&] { const char* e = std::getenv("TIERLM_KV_RAM"); return e && !std::strcmp(e, "1"); }() && kv_plain;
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
    kv_part = [&](int il) -> size_t {                          // the keys and values in layer_mem(il)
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
    G = (int)m->gpus_.size();                  // GPUs in use (0: CPU only)
    ggml_backend_buffer_type_t gpu_buft = G ? ggml_backend_get_default_buffer_type(m->main_) : nullptr;
    cpu_buft = cpu_buffer_type();
    bufts = std::vector<ggml_backend_buffer_type_t>(G);
    std::vector<size_t> budgets(G, 0);                     // VRAM each GPU can give to weights and the KV cache
    // Integrated graphics (Intel Arc / Iris in a laptop, AMD Radeon in an APU) have no memory of their own: their
    // "VRAM" is borrowed from system RAM, and the driver reports up to about half of RAM as available. Counting that
    // as VRAM and then giving the rest of the model the same RAM again overcommitted memory (a laptop with Intel Arc
    // graphics locked up). So an integrated GPU gets at most 40% of the RAM that's free, and what it takes comes off
    // the RAM budget below.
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
    std::vector<ggml_tensor*> on_gpu;
    kv_gpu = std::vector<bool>(nl_all, false);
    on_dev = std::vector<std::vector<ggml_tensor*>>(G);
    std::vector<int> ldev(nl_all, -1);                      // per layer: the GPU holding its KV cache, or -1
    E = hp.n_expert;
    if (const char* e = std::getenv("TIERLM_EXPERT_USAGE"); e && opt.expert_usage.empty() && hp.is_moe()) {
        uint32_t x = (uint32_t)std::strtoul(e, nullptr, 10) * 2654435761u + 1;
        usage_env.resize((size_t)hp.n_layer * E);
        for (auto& u : usage_env) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; u = (float)(x % 1000) * (x % 3 == 0 ? 0.0f : 1.0f); }
    }
    hp.expert_bias = ggml_get_tensor(m->wctx_, "blk.0.ffn_down_exps.bias") != nullptr;
    auto is_bias = [](const ggml_tensor* t) { const std::string nm = ggml_get_name(t); return nm.size() > 5 && nm.compare(nm.size() - 5, 5, ".bias") == 0; };
    // (Not yet for Nemotron, whose blocks have different numbers of experts: whole expert layers there.)
    use_hot = G == 1 && !by_layer && hp.is_moe() && !hp.mamba && usage.size() == (size_t)hp.n_layer * E;
    live = use_hot && (opt.live_hot || std::getenv("TIERLM_LIVE_EXPERTS"));
    // (0.9.13) VRAM lent to experts (see Model::lend_): live layers on one CUDA card with virtual memory management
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
    hot_ids = std::vector<std::vector<int>>(hp.n_layer);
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
}

// ---- the SSD tier: what goes to the drive ----
void Model::LoadState::sec_ssd() {
    // ---- the SSD tier: what doesn't fit in RAM is read from a drive as it's used ----
    // The weights left for RAM are checked against the RAM there is (less a margin for Windows and the other
    // programs). If they don't fit, whole groups of them are memory-mapped from a file instead of loaded: the
    // least-used expert layers first (each token reads only the experts it picks, and the operating system keeps the
    // recently read ones in spare RAM), then, for models without experts or still too big, the first layers. A layer
    // whose experts are split for the hot-expert placement keeps its RAM part in RAM (that part isn't laid out as
    // in the file). TIERLM_SSD_LAYERS=n (tests): exactly n groups go to the drive, whatever fits.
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
}

// ---- buffers: VRAM, pinned RAM, CPU repack, SSD files, cold experts mapped in place ----
void Model::LoadState::sec_alloc() {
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
    ssd_set = std::set<const ggml_tensor*>(on_ssd.begin(), on_ssd.end());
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
}

// ---- read every tensor from the file(s) into place ----
void Model::LoadState::sec_read() {
    // ---- stream every tensor's data from its file into wherever the tier loader put it ----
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
}

// ---- MLA rearrangement ----
void Model::LoadState::sec_rearrange() {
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
}

// ---- bind global tensors and every layer; MTP block; loops ----
void Model::LoadState::sec_bind() {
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
}

// ---- the KV cache ----
void Model::LoadState::sec_kv() {

    // ---- KV cache on the same device, in f16: half the size and memory traffic of f32 ----
    n_seq = std::max(1, opt.parallel);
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
}

// ---- graph size, flash attention, scheduler, streaming, batch sizes ----
void Model::LoadState::sec_sched() {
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
    backends = std::vector<ggml_backend_t>(m->gpus_.begin(), m->gpus_.end());
    backends.push_back(m->cpu_);
    n_backends = (int)backends.size();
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
    offload = m->main_ != m->cpu_ && (m->place_.cpu_weights > 0 || !m->place_.kv_on_gpu);
    // Layer split: pin each layer's ops to its device (RAM layers to the CPU; with several GPUs, each layer to its
    // GPU too, so ops without weights don't wander to another card).
    m->pin_layers_ = m->main_ != m->cpu_ && m->place_.mode == "layers" && (m->place_.kv_gpu_layers < hp.n_layer || G > 1);
    // The CPU's working memory in pinned (page-locked) host memory from the first GPU's engine, when that's CUDA:
    // the GPU-to-CPU and CPU-to-GPU copies of each split layer's numbers (two per layer per word) then skip
    // the driver's staging copy. TIERLM_PINNED=0 uses plain memory, =1 pinned with any GPU engine that offers it.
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
}

// ---- DFlash weights, compute memory reserve, draft plans ----
void Model::LoadState::sec_reserve() {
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
}

// ---- check P (engine/include/tlm/CHECK_LINES.md, "P"): one line per weight saying where it lives ----
// Only with TIERLM_SHOW_HOMES set (nothing is computed otherwise); Model::load prints the last load's lines. Order: the
// weight context's (each file part's tensors in file order, part 1 first, then what the load added: an MTP file's
// or DFlash drafter's tensors, repacks with their own names, the hot-expert split's VRAM bias copies and maps). Not
// printed: tensors that aren't loaded (rearranged or packed instead) and the VRAM and RAM parts of a split expert
// tensor, which is one "split" line under its file name with "home experts" lines (bytes: both parts together).
void Model::LoadState::sec_homes() {
    if (!std::getenv("TIERLM_SHOW_HOMES")) return;
    std::map<const ggml_tensor*, std::pair<const HotLayer*, const HotSplit*>> split;
    std::set<const ggml_tensor*> parts;
    for (const auto& [l, hl] : hot_layers)
        for (const HotSplit& sp : hl.parts) {
            split[sp.orig] = {&hl, &sp};
            parts.insert(sp.hot);
            if (sp.cold != sp.orig) parts.insert(sp.cold);
        }
    auto bytes_of = [](const ggml_tensor* t) { return t->buffer ? ggml_backend_buffer_get_alloc_size(t->buffer, const_cast<ggml_tensor*>(t)) : ggml_nbytes(t); };
    std::string out;
    for (ggml_tensor* t = ggml_get_first_tensor(m->wctx_); t; t = ggml_get_next_tensor(m->wctx_, t)) {
        if (parts.count(t)) continue;
        tlm::TensorDesc d;
        d.name = ggml_get_name(t);
        d.type = (tlm::Type)t->type;
        const bool conv = bf16_conv.count(t) > 0;
        d.file_type = conv ? tlm::T_BF16 : d.type;
        d.layout = conv ? tlm::Layout::Q8FromBf16 : tlm::Layout::File;
        auto it = split.find(t);
        if (it != split.end()) {
            const HotLayer& hl = *it->second.first;
            const HotSplit& sp = *it->second.second;
            d.home = tlm::Home::Split;
            d.device = 0;
            d.bytes = bytes_of(sp.hot) + bytes_of(sp.cold);
            out += tlm::placement_line(d) + "\n";
            const int n = (int)t->ne[2];
            std::vector<char> hot(n, 0);
            for (int e : hl.ids) if (e >= 0 && e < n) hot[e] = 1;
            const tlm::Home cold_home = hl.cold_mapped ? tlm::Home::Ssd : tlm::Home::Ram;
            for (int e = 0; e < n; ) {
                int f = e;
                while (f + 1 < n && hot[f + 1] == hot[e]) ++f;
                out += tlm::placement_experts_line(d, e, f, hot[e] ? tlm::Home::Vram : cold_home) + "\n";
                e = f + 1;
            }
            continue;
        }
        if (!t->buffer) continue;                                   // not loaded (rearranged, packed or a pack's part)
        d.bytes = bytes_of(t);
        ggml_backend_buffer_type_t bt = ggml_backend_buffer_get_type(t->buffer);
        int dev = -1;
        for (int k = 0; k < G && dev < 0; ++k) if (bt == bufts[k]) dev = k;
        if (m->lend_buf_ && t->buffer == m->lend_buf_) dev = 0;
        if (ssd_set.count(t)) d.home = tlm::Home::Ssd;
        else if (dev >= 0) { d.home = tlm::Home::Vram; d.device = dev; }
        else {
            d.home = tlm::Home::Ram;
            if (std::string(ggml_backend_buft_name(bt)).find("REPACK") != std::string::npos) d.layout = tlm::Layout::CpuRepack;
            else if (bt != cpu_buft && ggml_backend_buft_is_host(bt)) d.pinned = true;
        }
        out += tlm::placement_line(d) + "\n";
    }
    m->homes_lines_ = std::move(out);
}

} // namespace tierlm
