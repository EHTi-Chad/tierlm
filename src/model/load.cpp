// src/model/load.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
#include "tmem.h"
#include "model.h"
#include "gguf_split.h"
#include "backends.h"
#include "card_mem.h"
#include "gguf_read.h"
#include "tensor_tab.h"
#include "bf16_q8.h"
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
#include "core/placement.h"


namespace tierlm {

static const char* kArchs[] = { "qwen4exp", "nemochonk", "qwen35", "qwen35moe", "qwen3next", "gpt-oss", "gemma4", "gemma3", "llama", "qwen2", "qwen3", "qwen3moe", "olmoe", "deepseek2", "deepseek4", "nemotron_h_moe", "inkling2", "inkling2_loop", "sensenova_loop", "muse-glimmer" };
bool arch_supported(const std::string& arch) {
    if (arch == "qwen3next") { const char* e = std::getenv("TIERLM_Q3N"); if (e && e[0] == '0') return false; }   // (TIERLM_Q3N=0: off)
    if (arch == "gemma3") { const char* e = std::getenv("TIERLM_G3"); if (e && e[0] == '0') return false; }   // (TIERLM_G3=0: off)
    if (arch == "deepseek2") { const char* e = std::getenv("TIERLM_DS"); if (e && e[0] == '0') return false; }   // (TIERLM_DS=0: off)
    if (arch == "deepseek4") { const char* e = std::getenv("TIERLM_D4"); if (e && e[0] == '0') return false; }   // (TIERLM_D4=0: off)
    if (arch == "nemotron_h_moe") { const char* e = std::getenv("TIERLM_NM"); if (e && e[0] == '0') return false; }   // (TIERLM_NM=0: off)
    if (arch == "inkling2" || arch == "inkling2_loop") { const char* e = std::getenv("TIERLM_INK"); if (e && e[0] == '0') return false; }   // (TIERLM_INK=0: off)
    if (arch == "sensenova_loop") { const char* e = std::getenv("TIERLM_SN"); if (e && e[0] == '0') return false; }   // (TIERLM_SN=0: off)
    if (arch == "muse-glimmer") { const char* e = std::getenv("TIERLM_MUSE"); if (!(e && e[0] == '1')) return false; }   // (Muse Glimmer: being written, off unless TIERLM_MUSE=1)
    for (const char* a : kArchs) if (arch == a) return true;
    return false;
}
std::vector<std::string> supported_archs() { return std::vector<std::string>(std::begin(kArchs), std::end(kArchs)); }



// The speed of the link from pinned RAM to the card, in GB/s (0 if it can't be measured): 64 MB copied a few times,
// the best kept. About 30 ms. Decides how much context memory the split layout may stream (src/core/placement.cpp,
// kFastLinkGBs).
static double link_gbs_measure(Queue* gpu);
// (the fastest seen for each card while tierlm runs: a load after another must choose the same, and a busy moment
// can only read low)
static double link_gbs(Queue* gpu) {
    static std::mutex mu;
    static std::vector<std::pair<Device*, double>> seen;
    Device* dev = tmem::queue_device(gpu);
    const double now = link_gbs_measure(gpu);
    std::lock_guard<std::mutex> lk(mu);
    for (auto& p : seen) if (p.first == dev) { p.second = std::max(p.second, now); return p.second; }
    seen.push_back({dev, now});
    return now;
}
static double link_gbs_measure(Queue* gpu) {
    Device* dev = tmem::queue_device(gpu);
    tmem::Kind hb = dev ? tmem::dev_host_kind(dev) : nullptr;
    if (!hb) return 0;
    const size_t n = (size_t)64 << 20;
    Mem* h = tmem::kind_alloc(hb, n);
    Mem* g = h ? tmem::kind_alloc(tmem::queue_kind(gpu), n + 4096) : nullptr;
    double best = 0;
    if (h && g) {
        TensorBag bag;
        Tensor* t = bag.make(NT_I8, {(int64_t)n});
        if (tmem::put(g, t, tmem::place_base(g))) {
            void* src = tmem::place_base(h);
            std::memset(src, 1, n);
            // An idle card runs its link slower to save power and speeds it up under load, which takes a moment: copies
            // for at least 0.2 s, the best kept (an RTX 5080 measured 3.7 and 7 GB/s from cold with four copies, 57 warm).
            // (0.2 s wasn't always enough: a fresh start read 3.7 GB/s after it, 57.6 a minute later. So it copies until
            // the speed has stopped rising for 0.3 s, up to 2 s.)
            const auto start = std::chrono::steady_clock::now();
            auto last_up = start;
            for (int i = 0; i < 4000; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                tmem::write(t, src, 0, n);
                const auto t1 = std::chrono::steady_clock::now();
                const double s = std::chrono::duration<double>(t1 - t0).count();
                if (i > 0 && s > 0 && n / s / 1e9 > best * 1.03) { best = n / s / 1e9; last_up = t1; }
                const double since_up = std::chrono::duration<double>(t1 - last_up).count();
                const double total = std::chrono::duration<double>(t1 - start).count();
                if ((total > 0.4 && since_up > 0.3) || total > 2.0) break;
            }
        }
    }
    if (g) tmem::place_free(g);
    if (h) tmem::place_free(h);
    return best;
}

// About what q4x_engine.cu's pf_alloc takes with experts in RAM, in MB: worked out from its list, a little over (its log says the real size).
// The same two settings as there: TIERLM_Q4X_PREFILL_MAX (tokens at once, 2,048) and TIERLM_Q4X_PREFILL_RING (MB for experts on their way, 384).
int Model::dense_piece() const {
    const char* me = std::getenv("TIERLM_Q4X_PREFILL_MAX");
    return std::clamp(me ? std::atoi(me) : 2048, 48, 4096) / 16 * 16;
}
// Qwen4's family reads long prompts 4,096 tokens at once (TIERLM_Q4X_PREFILL_PIECE=8192: faster reading, a slower start of the reply; 2048: as in 0.9.14). Not with
// TIERLM_Q4X_PREFILL_MAX, which sets the size itself, and never more than a step brings (batch, 0: its own choice) or the context holds
int Model::prompt_piece_want(int batch) const {
    const char* e = std::getenv("TIERLM_Q4X_PREFILL_PIECE");
    const int v = e && *e ? std::atoi(e) : 4096;
    if ((v != 4096 && v != 8192) || std::getenv("TIERLM_Q4X_PREFILL_MAX") || hp_.arch != "qwen4exp" || !hp_.hc) return 0;
    int n = v;
    while (n > 2048 && (n > max_ctx_ || (batch > 0 && n > batch))) n /= 2;
    return n > 2048 ? n : 0;
}
int Model::prompt_room_want() const {
    if (hp_.plain_tf() || hp_.gemma3()) {       // (its own list, close to what the reader's log says: every MB too many here is a layer less on the card)
        const int64_t N = dense_in_ram() ? dense_piece() : std::clamp(std::getenv("TIERLM_Q4X_PREFILL_MAX") ? std::atoi(std::getenv("TIERLM_Q4X_PREFILL_MAX")) : 2048, 48, 4096);
        const int64_t E = hp_.n_embd, F = hp_.n_ff, Q = (int64_t)hp_.n_head * hp_.head_dim, K = (int64_t)hp_.n_head_kv * hp_.head_dim;
        size_t part = 0;                        // the widest feed-forward part: two of them are on their way at once
        if (dense_in_ram()) for (const Layer& y : layers_) if (y.gate && y.up && y.down) part = std::max(part, tmem::bytes(y.gate) + tmem::bytes(y.up) + tmem::bytes(y.down));
        int64_t room = N * (40 * E + 14 * Q + 9 * K + 10 * F + 512) + 2 * (int64_t)part + (std::find(kv_ram_.begin(), kv_ram_.end(), true) != kv_ram_.end() ? N * Q * 5 + (int64_t)4096 * K * 4 : 0) + (swa_R_ > 0 ? (N + hp_.n_swa) * K * 4 : 0);   // (last: a sliding window laid out straight)
        const char* ee = std::getenv("TIERLM_Q4X_PREFILL_LEND_EVEN");
        if (part && !(ee && ee[0] == '0')) room = (room + (int64_t)part - 1) / (int64_t)part * (int64_t)part;   // (whole parts: dn_even)
        return (int)(room >> 20) + 24;
    }
    const char* me = std::getenv("TIERLM_Q4X_PREFILL_MAX");
    if (hp_.dsv4) {                                // (its list in pf_alloc: the streams once, the picks' outputs, the shared expert; a pair: gate and up, their product)
        const char* rm = std::getenv("TIERLM_Q4X_PREFILL_RING");
        const int64_t N = std::clamp(me ? std::atoi(me) : 2048, 48, 4096), E = hp_.n_embd, NU = hp_.n_expert_used, F = hp_.n_ff_exp;
        return (int)((N * E * 4 * (std::max(1, hp_.hc) + 4 + NU + 6) + std::min(N * NU, std::max<int64_t>(N, 8192)) * F * 10 + N * F * 10) >> 20) + std::max(16, rm ? std::atoi(rm) : 384) + 64;
    }
    if (hp_.ink) {                                 // (pf_alloc's list and ink_pf_list's: the stream's buffers, the picks' outputs; a piece of 512 tokens; a pair)
        const char* rm = std::getenv("TIERLM_Q4X_PREFILL_RING"), * pc = std::getenv("TIERLM_INK_PIECE");
        const int64_t N = std::clamp(me ? std::atoi(me) : 2048, 48, 4096), S = std::min<int64_t>(N, std::max(32, pc ? std::atoi(pc) : 512)), E = hp_.n_embd, NU = hp_.n_expert_used, H = hp_.n_head;
        return (int)((N * E * 4 * (6 + 7 + NU) + S * (E * 4 * 18 + H * 1024 * 4 + H * hp_.head_dim * 24) + std::min(N * NU, std::max<int64_t>(N, 8192)) * hp_.n_ff_exp * 12) >> 20) + std::max(16, rm ? std::atoi(rm) : 384) + 64;
    }
    if (hp_.mamba) {                               // (its list in nc_pf_alloc: a mixer's buffers or the experts', whichever is more)
        const char* rm = std::getenv("TIERLM_Q4X_PREFILL_RING");
        const int64_t N = std::clamp(me ? std::atoi(me) : 2048, 48, 4096), E = hp_.n_embd, NU = hp_.n_expert_used, Q = (int64_t)hp_.n_head * hp_.head_dim, DI = hp_.m_inner, CD = hp_.ssm_conv_dim();
        int64_t F = 0, Fs = 0;
        for (const Layer& y : layers_) { if (y.down_x) F = std::max(F, y.down_x->ne[0]); if (y.down_xh) F = std::max(F, y.down_xh->ne[0]); if (y.down_s) Fs = std::max(Fs, y.down_s->ne[0]); }
        const int64_t mix = N * ((2 * CD + 2 * DI + hp_.m_heads + Q + 2 * hp_.n_head_kv * hp_.head_dim) * 4 + std::max(DI, Q) * 3 / 2), ex = N * (E * 8 + Fs * 6 + hp_.latent * 11 + (hp_.n_expert + 1) * 4 + NU * hp_.latent * 4 + NU * 16) + std::max<int64_t>(N, 8192) * F * 6;
        return (int)((N * (E * 18 + 64) + std::max(mix, ex)) >> 20) + (experts_all_on_card() ? 0 : std::max(16, rm ? std::atoi(rm) : 384)) + 32;
    }
    const char* re = std::getenv("TIERLM_Q4X_PREFILL_RING");
    const int64_t N = std::clamp(me ? std::atoi(me) : prompt_most_ > 0 ? prompt_most_ : 2048, 48, 4096), ring = std::max(16, re ? std::atoi(re) : 384);
    if (prompt_piece_ > 2048 && !me) {             // (pf_alloc's list with shared places: a token's own rows, then the most of DeltaNet's, attention's, the experts' and the n-gram step's)
        const int64_t P = prompt_piece_, W = hp_.n_embd, K = (int64_t)hp_.hc * W, U = hp_.n_expert_used, X = hp_.n_ff_exp;
        const int64_t SV = (int64_t)hp_.ssm_state * hp_.ssm_v_heads, CD = hp_.ssm_conv_dim(), Q = (int64_t)hp_.n_head * hp_.head_dim, KV = (int64_t)hp_.n_head_kv * hp_.head_dim;
        const int64_t KP = hp_.any_ple() ? (int64_t)hp_.ngram.heads() * hp_.ple_dim : 32, taps = dfl_ ? std::max<int64_t>(1, (int64_t)dfl_->cf.taps.size()) : 1;
        // (every pair's room, as if all experts were in VRAM: which of them are isn't known yet)
        const int64_t prs = experts_all_on_card() ? P * U : std::min(P * U, std::max<int64_t>(P, 8192));
        const int64_t own = 4 * K + 20 * W + 5 * KP + 4 * taps * W + std::max(SV, Q) * 5 / 4 + 4 * ((int64_t)hp_.n_expert + 1) + 20 * U + 4 * (int64_t)hp_.qsa_ratio.size() * hp_.qsa_dim + 256;
        const int64_t gdn = 4 * (2 * CD + 2 * SV) + 280 * (int64_t)hp_.ssm_v_heads, att = 4 * (3 * Q + 2 * KV + (2 * (int64_t)hp_.qsa_heads + 1) * hp_.qsa_dim) + 2 * (int64_t)hp_.qsa_budget + 64;
        const int64_t ple = hp_.any_ple() ? 8 * K : 0, ex = 4 * U * W + 10 * (int64_t)std::max(hp_.n_ff, 2 * hp_.n_ff_exp) + 12 * prs * X / P;
        const int64_t slice = 2048 * K * 6 + 8192 * 4 * 512;      // (gp, a mixer's own buffers)
        return (int)((P * (own + std::max({gdn, att, ple, ex})) + slice) >> 20) + (int)ring + 64;
    }
    const int64_t E = hp_.n_embd, HC = std::max(1, hp_.hc), NU = hp_.n_expert_used, F = hp_.n_ff_exp, pairs = std::min(N * NU, std::max<int64_t>(N, 8192));
    // (a token: the streams three times, the picks' outputs, about 16 rows of its own width, a drafter's taps; a pair: gate and up, their product twice)
    const int64_t bytes = N * E * 4 * (3 * HC + hp_.mhc + NU + 16 + 8) + N * 4 * 3 * std::max(0, hp_.is_moe() ? 0 : hp_.n_ff) + pairs * F * 12;
    int64_t lat = 0;                            // latent attention: q twice, and 32,768 rows of queries and sums at a time (ds_recipe.inc)
    if (hp_.mla) { const int64_t H = std::max(1, hp_.n_head), sub = std::min<int64_t>(N, std::max<int64_t>(16, 32768 / H / 16 * 16));
                   lat = N * (H * (hp_.nope + hp_.n_rot) * 4 + hp_.q_lora * 6 + hp_.head_dim * 4 + H * hp_.v_dim * 2 + (int64_t)hp_.n_ff * 10) + sub * H * (hp_.head_dim + hp_.kv_lora) * 4; }
    return (int)((bytes + lat) >> 20) + (int)ring + 64;
}
uint64_t Model::ram_table_bytes() const {
    const auto host = [](const Tensor* t) -> uint64_t { return t && t->buffer && tmem::place_is_host(t->buffer) ? tmem::bytes(t) : 0; };
    return host(tok_embd_) + (place_.ssd_ngram ? 0 : host(ple_embd_));      // (the n-gram table too: rows looked up, never computed with)
}

Model::~Model() {
    pool_.reset();
    ssd_keep_.reset();                                          // (its locked pages are in maps_)
    engine_free();                                              // (before the memory it reads goes)
    tmem::place_free(prompt_mem_);
    tmem::place_free(swap_pin_);
    for (auto* b : draft_buf_) tmem::place_free(b);
    free_kv();
    for (auto* b : wbufs_) tmem::place_free(b);
    tmem::place_free(lend_buf_);                                // (the lent region, see lend_)
    release_kept_ram(kept_ram_);
    for (auto* b : gpus_) if (b != cpu_) tmem::queue_free(b);
    tmem::queue_free(cpu_);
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
        gg::File* g = gg::open(p);
        if (!g) return false;
        auto s = [&](const std::string& k) { int64_t id = gg::find_key(g, k.c_str()); return id >= 0 && gg::kv_type(g, id) == gg::Str ? std::string(gg::val_str(g, id)) : std::string(); };
        auto u = [&](const std::string& k) { int64_t id = gg::find_key(g, k.c_str()); return id >= 0 && gg::whole_type(gg::kv_type(g, id)) ? (uint32_t)std::max<int64_t>(0, std::min<int64_t>(gg::int_val(g, id), UINT32_MAX)) : 0u; };
        arch = s("general.architecture");
        embd = u(arch + ".embedding_length"); nextn = u(arch + ".nextn_predict_layers"); blocks = u(arch + ".block_count");
        has_layer0 = false;                              // any layer-0 tensor (Flash-Next's layers have no attn_norm)
        for (int64_t k = 0; k < gg::n_tensors(g) && !has_layer0; ++k) has_layer0 = std::strncmp(gg::tensor_name(g, k), "blk.0.", 6) == 0;
        gg::close(g);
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
// A line of the memory notes is this key's: the whole key ("" / "ok " / "min " and it), then a number. (One key can be the start of a
// longer one, "... +v2 " of "... +v2 +pf 4897": read as 0, or taken out when the other was saved, the model loaded twice again.)
static bool note_is(const std::string& line, const std::string& key) {
    return line.size() > key.size() && line.compare(0, key.size(), key) == 0 && line[key.size()] >= '0' && line[key.size()] <= '9';
}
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
// (0.9.13; Chad, Dec 27) The card's free memory is read when a model loads; what the engine itself takes is kept, and this much more is left
// for the PC's other programs: 512 MB, 640 on a card of 20 GB and up. After the load the free memory is read again, and only a card left
// clearly shorter than that is loaded once more. TIERLM_APPS_MB=n: another amount; TIERLM_ROOM_OLD=1: the way before (512 MB at the first
// load for the engine and all, then a second load by an estimate).
static bool room_scan() {
    static const bool on = !(std::getenv("TIERLM_ROOM_OLD") && !std::strcmp(std::getenv("TIERLM_ROOM_OLD"), "1"));
    return on;
}
// The amount a load noted for the next one is kept by context memory type, and never costs the model its own memories (see plan_kept).
// TIERLM_NOTE_KV=0: one note for every type, taken as it is, as before.
static bool note_by_kv() {
    static const bool on = !(std::getenv("TIERLM_NOTE_KV") && !std::strcmp(std::getenv("TIERLM_NOTE_KV"), "0"));
    return on;
}
// AMD: more is left, 640 MB to 1.1 GB by the card's size (1.1 GB from 16 GB up), under Windows' budget for this program (tmem::dev_memory). Past the
// budget Windows moves the program's memory off the card and a check takes several times as long; a few hundred experts fewer in VRAM cost a few
// percent. Keyhole stays 0.5 to 0.6 GB under the same budget and grows by up to 0.2 GB in a reply; ours has not been measured on a Radeon.
static bool amd_card() {
    static const bool a = [] { Device* d = tmem::dev_by_type(DevType::Gpu); return d && !std::strcmp(tmem::dev_maker(d), "ROCm"); }();
    return a;
}
static int apps_mb(size_t vram_total) {
    if (const char* e = std::getenv("TIERLM_APPS_MB")) return std::clamp(std::atoi(e), 0, 8192);
    if (amd_card()) return std::clamp((int)(vram_total >> 20) / 14, 640, 1100);
    return std::clamp((int)(vram_total >> 20) / 32, 512, 640);
}
// Experts of the 1- to 3-bit kinds, which the reader of whole prompts refuses (all families' but those with a reader of their own): its
// memory, 1.3 GB of an 8 GB card with Qwen4 UD-IQ3_XXS, is then left to experts.
static bool reader_refuses(const TensorTab& wt, const Hparams& hp) {
    if (hp.dsv4 || hp.mamba || hp.ink || hp.nemochonk) return false;
    if (const char* e = std::getenv("TIERLM_Q4X_PREFILL_IQ"); !(e && e[0] == '0')) return false;   // (the reader takes them: pf_iq_on)
    for (const Tensor* t : wt) {
        if (!std::strstr(tmem::name(t), "_exps.")) continue;
        std::string n = tmem::type_name(t->type);
        for (char& c : n) c = (char)std::toupper((unsigned char)c);
        if (n.rfind("IQ1", 0) == 0 || n.rfind("IQ2", 0) == 0 || n.rfind("IQ3", 0) == 0 || n == "Q2_0") return true;
    }
    return false;
}
static const char* const kNoRoom = "the graphics card has no room for the engine's working memory";
// What Windows can still promise (RAM and page file together), after asking for a page file large enough for `want` more. A model in RAM and on the
// card needs both promised: the card's memory counts too (Dec 28: 77 GB for a server with 48 GB in RAM and 29 on the card). A request for
// page-locked RAM that doesn't fit is refused at once, and what it asked for stays counted until the program ends: none may be made then.
// Windows takes a grown page file back about 20 s later unless it's in use. No such limit: all there is.
// TIERLM_COMMIT_AHEAD=0: none of this, as before; =2 (tests): planned for, but never asked for, as with a page file that can't grow
static bool promise_on() { const char* e = std::getenv("TIERLM_COMMIT_AHEAD"); return !(e && e[0] == '0'); }
static unsigned long long promise(unsigned long long want, const char* what) {
    unsigned long long ct = 0, ca = 0;
    if (!promise_on() || !commit_now(ct, ca)) return ~0ull;
    if (ca >= want) return ca;
    const char* e = std::getenv("TIERLM_COMMIT_AHEAD");
    const bool ask = !(e && e[0] == '2');
    const unsigned long long now = ask ? commit_ahead(want) : ca;
    std::fprintf(stderr, "RAM: %s: %.1f GB wanted, Windows could promise %.1f of %.1f%s %.1f\n", what, want / 1e9, ca / 1e9, ct / 1e9,
                 ask ? "; a larger page file asked for:" : "; not asked for more (TIERLM_COMMIT_AHEAD=2):", now / 1e9);
    return now;
}
static const char* const kNoPin = "this PC gave the engine no page-locked RAM. Closing other programs, or a larger page file, helps";
std::unique_ptr<Model> Model::load(const std::string& path, const LoadOptions& opt) {
    LoadOptions o = opt;
    // (per context, batch, connections and placement kind: the hot-expert split needs more than whole layers)
    // ("v2": 0.8.4 sizes the scratch to the card; a note from 0.8.3 held 640 MB of scratch on every card, so isn't read;
    // "v3": 0.9.4 needs less at long contexts (batch_at); "v4": and nothing beside it for checking guesses; "v5":
    // 0.9.8's split context memory needs a different amount than whole layers did under the same settings, and
    // notes from before it could be raised for good by other programs' VRAM)
    // (0.9.12: other engines than CUDA name themselves in it; CUDA's notes keep the key they had)
    const std::string engine = engine_for(opt.device);
    const std::string file_arch = [&]() -> std::string {
        gg::File* g = gg::open(path);
        if (!g) return "";
        const int64_t id = gg::find_key(g, "general.architecture");
        const std::string a = id >= 0 && gg::kv_type(g, id) == gg::Str ? gg::val_str(g, id) : "";
        gg::close(g);
        return a;
    }();
    if (!file_arch.empty() && !arch_supported(file_arch))
        throw std::runtime_error("models of type '" + file_arch + "' are not supported yet (this version runs Llama, Mistral, Qwen2 to Qwen4, NemoChonk, OLMoE, DeepSeek V2 to V4, Nemotron 3.5, Inkling 2, SenseNova-Loop, gpt-oss, Gemma 3 and Gemma 4)");   // (Muse Glimmer: named here once it is on by default)
    if (o.parallel > 1 && !Model::own_conns(file_arch, o.parallel)) {
        std::fprintf(stderr, "connections: models of type %s take one at a time so far\n", file_arch.c_str());
        o.parallel = 1;
    }
    const std::string piece_key = [&]() -> std::string {           // (larger pieces of a prompt need more: their own note)
        const char* e = std::getenv("TIERLM_Q4X_PREFILL_PIECE");
        const int v = e && *e ? std::atoi(e) : 0;
        return file_arch != "qwen4exp" || (e && *e && v != 4096 && v != 8192) ? "" : "+p" + (v ? std::to_string(v) : std::string("auto")) + " ";
    }();
    const std::string old_key = "v5 " + std::to_string(opt.max_ctx) + " " + std::to_string(opt.batch) + " " + std::to_string(opt.parallel) + " " +
                            opt.split_mode + (opt.expert_usage.empty() ? "" : "+hot") + (opt.live_hot ? (std::getenv("TIERLM_HOT_EVEN") && std::getenv("TIERLM_HOT_EVEN")[0] == '0' ? "+live" : "+live2") : "") +
                            (engine.empty() || engine == "CUDA" ? "" : " " + engine) +
                            // (0.9.12: with a DFlash drafter, its working memory: its own note, so turning it off
                            // gives its VRAM back to experts at once; CUDA notes with no drafter keep their key)
                            (opt.mtp && opt.dflash ? " +dflash" : "") +
                            // (names from when notes were kept for two engines)
                            " +v2" +
                            // (its own prompt reader: its own note)
                            " +own " + piece_key;
    // (the context memory's type too: q8_0's load noted 1,961 MB on an 8 GB card, f16's needs 1,024 and was refused with that much kept)
    const std::string key = old_key + (note_by_kv() ? "+" + opt.kv_type + " " : "") + (room_scan() ? "+app " : "+ns ");   // (+app: an amount that leaves room for other programs)
    bool seeded = false;                                           // (only the note from before that: a start, so there is one load, not two)
    // "min <key>": the least a long prompt was seen to need on this card (see check_room): never kept below
    int floor_mb = 0, key_mb = 0;                                  // (key_mb: what a load before this one measured)
    bool warmed = false;                                           // "ok <key>": a full prompt step fitted (see warm, below)
    if (!o.vram_note.empty()) {
        std::ifstream f(std::filesystem::u8path(o.vram_note));
        for (std::string line; std::getline(f, line); ) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (opt.vram_reserve_mb <= 0 && note_is(line, key)) key_mb = o.vram_reserve_mb = std::atoi(line.c_str() + key.size());
            if (note_is(line, "min " + key)) floor_mb = std::atoi(line.c_str() + 4 + key.size());
            if (note_is(line, "ok " + key)) warmed = true;
        }
        if (opt.vram_reserve_mb <= 0 && key_mb == 0 && !room_scan()) {
            std::ifstream g(std::filesystem::u8path(o.vram_note));
            for (std::string line; std::getline(g, line); ) if (note_is(line, old_key)) { o.vram_reserve_mb = std::atoi(line.c_str() + old_key.size()); seeded = true; }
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
            // Page-locked RAM ran out, not the card: with more of the card kept free, more would go to RAM. Once as it was; then with only
            // what Windows can promise beside the card in RAM, and the rest read from the drive
            unsigned long long ct = 0, ca = 0;
            if (attempt < 2 && !std::strncmp(e.what(), kNoPin, std::strlen(kNoPin)) && promise_on() && commit_now(ct, ca)) {
                if (attempt == 1) {
                    size_t fr = 0, all = 0;
                    if (Device* gd = tmem::dev_by_type(DevType::Gpu)) tmem::dev_memory(gd, &fr, &all);
                    const unsigned long long out = fr + (4ull << 30);
                    const int mb = std::max(4096, ca > out ? (int)((ca - out) >> 20) : 0);
                    if (o.ram_budget_mb <= 0 || (long long)o.ram_budget_mb > mb) o.ram_budget_mb = mb;
                    o.ram_short = true;
                }
                std::fprintf(stderr, "RAM: this PC gave the engine no page-locked RAM; loading again%s\n", attempt == 0 ? "" : " with less of the model in RAM (slower)");
                continue;
            }
            if (attempt >= 2 || std::strncmp(e.what(), kNoRoom, std::strlen(kNoRoom)) != 0 || (opt.vram_budget_mb > 0 && !limit_like_card())) throw;
            const int was = o.vram_reserve_mb > 0 ? o.vram_reserve_mb : room_scan() ? 1536 : 512;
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
    if (!m->gpus_.empty()) { size_t fr = 0; tmem::dev_memory(tmem::queue_device(m->gpus_[0]), &fr, &vram_total); }
    if (opt.vram_budget_mb > 0) vram_total = std::min(vram_total, (size_t)opt.vram_budget_mb << 20);   // (a limit: sized as that card)
    const int runtime = [&]{ const char* e = std::getenv("TIERLM_VRAM_SCRATCH_MB");
                             return e ? std::atoi(e) : room_scan() ? apps_mb(vram_total) : std::clamp((int)(vram_total >> 20) / 32, 192, 640); }();
    // The engine's own memory (its arena, the drafter's tables, its kernels and recorded graphs) stays beside the
    // prompt graph's: about 530 MB for Qwen4-35B-A3B with its DFlash drafter (RTX 5090, Dec 22). It is made at the first
    // reply, after the load's measurements, so it is counted here.
    auto need_of = [&](const Model& mm) {
        int own = mm.tlm_on_ && mm.tlm_v2_ && (mm.hp_.arch == "qwen4exp" || mm.hp_.nemochonk || mm.hp_.one_stream() || mm.hp_.gptoss() || mm.hp_.gemma || mm.hp_.mamba || mm.hp_.ink) ? (mm.hp_.plain_tf() || mm.hp_.gemma3() ? 96 : 544) + (mm.hp_.nemochonk && !mm.pool_blocks_reader() ? 1500 : mm.prompt_room_kept()) : mm.hp_.dsv4 && mm.prompt_room_mb_ > 0 ? 160 + mm.prompt_room_mb_ : 0;
        // A dense model whose engine was made at load: what it really took, and a little for what the first steps record. The estimate was 0.5 to 1 GB
        // over, whole feed-forward parts in RAM for nothing (Qwen3 4B at 40K on a 16 GB card: 48 tok/s with it, 152 without)
        // (not on a card that is full now: part of the engine then went to Windows' shared memory, and the card lost less than it needs)
        size_t left = (size_t)-1, all = 0;
        if (!mm.gpus_.empty()) tmem::dev_memory(tmem::queue_device(mm.gpus_[0]), &left, &all);
        if (mm.hp_.dense_reader() && mm.engine_mb_ > 0 && mm.seq_region_ <= 0 && left >= (size_t)256 << 20) own = std::min(own, mm.engine_mb_ + 128);   // (own_prompts_: the prompt reader's memory, made with the engine)
        // The same for the others: what it took, and what the first steps record or a drafter adds
        else if (room_scan() && mm.engine_mb_ > 0 && mm.seq_region_ <= 0 && left >= (size_t)256 << 20) own = std::min(own, mm.engine_mb_ + 128);
        // Several connections: what the engine took, its prompt reader included, and room for its recorded steps, not the estimate (2,144 MB for
        // Qwen3.8-9B where it took 944: with 4 connections a feed-forward part went to RAM for nothing). Smaller: the reader isn't there, the estimate
        if (mm.seq_region_ > 0 && mm.engine_mb_ > 544) return (int)(mm.place_.compute_gpu >> 20) + runtime + mm.engine_mb_ + 256;
        return (int)(mm.place_.compute_gpu >> 20) + runtime + std::max(own, mm.engine_mb_) + mm.prompt_kept_mb_;   // (engine_mb_: what it really took, when it is made at load)
    };
    auto measured = [](const Model& mm) { return mm.engine_mb_ > 0; };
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
    auto warm = [&, warmed, seeded](std::unique_ptr<Model> mm) -> std::unique_ptr<Model> {
        static const bool off = (std::getenv("TIERLM_WARM") && !std::strcmp(std::getenv("TIERLM_WARM"), "0")) ||
                                (std::getenv("TIERLM_ROOM_CHECK") && !std::strcmp(std::getenv("TIERLM_ROOM_CHECK"), "0"));
        follow(*mm);
        // (with a "min" note and no "ok" yet, the step also checks the note: see check_room)
        if (off || warmed || seeded || o.vram_note.empty() || opt.vram_reserve_mb > 0 || (opt.vram_budget_mb > 0 && !limit_like_card()) ||
            std::getenv("TIERLM_VRAM_BYTES")) return mm;
        for (int round = 0; round < 2; ++round) {
            Model& M = *mm;
            if (M.gpus_.empty() || M.integrated_gpu() || !measured(M) || M.hp_.dsv4 ||
                !cuda_like(tmem::queue_name(M.gpus_[0]))) return mm;
            const int n = std::min(M.batch_, M.max_ctx_ / 2);
            if (n < 256) return mm;
            // (a RAM pool whose prompts are read 16 at a time: three such steps use the same memory, and a whole batch from the drive took 220 s)
            // (the same for a file whose prompts the reader refuses, IQ3 experts in Qwen4: 2,048 tokens took 50 s on an RTX 3070 laptop)
            const int nw = M.pool_blocks_reader() || (M.hp_.is_moe() && !M.hp_.nemochonk && !M.engine_reads_prompt(n, 0, 1)) ? 48 : n;
            std::vector<int32_t> ids((size_t)nw);
            const int nv = std::max(2, std::min(M.hp_.n_vocab_real > 0 ? M.hp_.n_vocab_real : M.hp_.n_vocab, 30000));
            for (int i = 0; i < nw; ++i) ids[(size_t)i] = 1 + (int32_t)(((int64_t)i * 7919) % (nv - 1));
            const bool frozen = M.live_frozen_;
            M.live_frozen_ = true;
            M.room_warm_ = true;
            bool ran = true;
            try { M.eval(ids, std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 8)); }
            catch (const std::exception& e) {
                ran = false;
                std::fprintf(stderr, "engine: the first prompt step, tried at load, failed: %s\n", e.what());
                if (!M.tlm_on_) throw;                             // (the engine is gone: a model loaded like that answered every message with "stopped after an error")
            }
            M.live_frozen_ = frozen;
            M.room_warm_ = false;
            M.reset();
            M.reset_stats();
            M.reset_live_stats();
            M.movement_ = {};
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
    bool tight = measured(*m) && need > used + 64 && (opt.vram_budget_mb <= 0 || like_card) && !std::getenv("TIERLM_VRAM_BYTES");
    if (room_scan() && measured(*m) && !m->gpus_.empty()) {        // the card as it is now, not the estimate
        size_t fr = 0, all = 0;
        tmem::dev_memory(tmem::queue_device(m->gpus_[0]), &fr, &all);
        const int left = std::max(0, (int)(fr >> 20) - m->limit_hide_mb_ - (int)(m->kv_spoken() >> 20));
        const int want = runtime + 96;                             // (other programs', and what the first steps still take: 30 MB seen, Qwen4 with a drafter)
        std::fprintf(stderr, "VRAM: %d MB of the card free after the load (%d MB are left for other programs, %d for the first replies)\n", left, runtime, want - runtime);
        if (tight && left >= 64) {                                 // (under that part of it may be in Windows' shared memory: the estimate)
            tight = want - left > 128;
            if (tight) need = used + want - left;
        }
    }
    auto note = [&](int mb) {
        std::vector<std::string> keep;
        { std::ifstream f(std::filesystem::u8path(o.vram_note)); for (std::string line; std::getline(f, line); ) { if (!line.empty() && line.back() == '\r') line.pop_back(); if (!note_is(line, key) && !line.empty()) keep.push_back(line); } }
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::u8path(o.vram_note).parent_path(), ec);
        std::ofstream f(std::filesystem::u8path(o.vram_note), std::ios::trunc);
        for (const auto& l : keep) f << l << "\n";
        f << key << std::max(mb, 512) << "\n";
    };
    // remember it: the most seen (no reload back and forth), unless far more was noted than is needed now (a newer
    // tierlm that needs less: the next load keeps less free)
    if (!o.vram_note.empty() && measured(*m) && (seeded || need > o.vram_reserve_mb || (opt.vram_reserve_mb <= 0 && need + 256 < o.vram_reserve_mb)))
        note(need);   // (with room_scan: what it took, for the next load)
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
    if (!o.vram_note.empty() && measured(*m) && need_of(*m) > need + 64) note(need_of(*m));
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
    Device* dev = tmem::queue_device(gpus_[0]);
    const long long own = process_vram_bytes(tmem::dev_about(dev));
    size_t fr = 0, tot = 0;
    tmem::dev_memory(dev, &fr, &tot);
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
    tmem::dev_memory(tmem::queue_device(gpus_[0]), &fr, &tot);
    if (tot == 0) return;
    fr = (size_t)std::max<long long>(0, (long long)fr - ((long long)limit_hide_mb_ << 20) - (long long)kv_spoken());   // (a VRAM limit: see limit_hide_mb_; context memory not mapped yet: kv_grow_)
    // free now = what the placement couldn't fill + what's kept free - the compute buffers already taken from it
    room_unfilled_mb_ = std::max(0, (int)(fr >> 20) - (place_.vram_reserve_mb - (int)(place_.compute_gpu >> 20) - engine_mb_));   // (the engine too, when it was made at load)
    room_own_ok_ = room_others(room_others0_mb_);
    if (room_own_ok_ && std::getenv("TIERLM_ROOM_LOG")) {
        long long bud = -1;
        const long long own = process_vram_bytes(tmem::dev_about(tmem::queue_device(gpus_[0])), &bud);
        std::fprintf(stderr, "VRAM: %d MB of the card free after the load; other programs hold %d MB of it (this program %lld MB; "
                             "Windows' budget for it %lld MB)\n", (int)(fr >> 20), room_others0_mb_, own >> 20, bud >> 20);
    }
}

void Model::check_room(int n_tok) {
    if (gpus_.empty() || vram_short_mb_ > 0 || room_done_) return;
    static const bool off = std::getenv("TIERLM_ROOM_CHECK") && !std::strcmp(std::getenv("TIERLM_ROOM_CHECK"), "0");
    if (off || integrated_gpu()) { room_done_ = true; return; }
    size_t fr = 0, tot = 0;
    tmem::dev_memory(tmem::queue_device(gpus_[0]), &fr, &tot);
    if (tot == 0) { room_done_ = true; return; }
    size_t lent = prompt_mapped_;                                  // (the prompt reader's too, see prompt_lend_) (lent experts give their memory back when it's needed: free, as far as this goes)
    for (const LendLayer& dl : lend_) for (const LendPart& p : dl.parts) lent += p.mapped - p.perm;
    const int real_free_mb = std::max(0, (int)((fr + lent) >> 20) - limit_hide_mb_ - (int)(kv_spoken() >> 20));   // (a VRAM limit: the card as ending there; the context memory not mapped yet is spoken for, see kv_grow_)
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
        own_b = process_vram_bytes(tmem::dev_about(tmem::queue_device(gpus_[0])), &budget_b);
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
                                                                if (!line.empty() && !note_is(line, mk)) keep.push_back(line); } }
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
    const int most = std::max(note_need_mb_, place_.vram_reserve_mb) + 2048;
    auto note_min = [&](int mb) {
        if (note_path_.empty()) return;
        std::vector<std::string> keep;
        const std::string mk = "min " + note_key_;
        { std::ifstream f(std::filesystem::u8path(note_path_));
          for (std::string line; std::getline(f, line); ) { if (!line.empty() && line.back() == '\r') line.pop_back();
                                                            if (!line.empty() && !note_is(line, mk)) keep.push_back(line); } }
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

// The card "auto" loads on: the dedicated one with the most memory, else one that shares the PC's.
static Device* auto_gpu() {
    Device* dev = nullptr;
    size_t best = 0;
    for (DevType want : { DevType::Gpu, DevType::Igpu }) {
        for (size_t i = 0; i < tmem::dev_count(); ++i) {
            Device* d = tmem::dev_get(i);
            if (tmem::dev_type(d) != want) continue;
            size_t free = 0, total = 0;
            tmem::dev_memory(d, &free, &total);
            if (!dev || total > best) { dev = d; best = total; }
        }
        if (dev) break;
    }
    return dev;
}
// Whose card a load will use ("CUDA", "ROCm", or "": none), for the VRAM note's key.
static std::string engine_for(const std::string& device) {
    load_backends();
    Device* d = device == "cpu" ? nullptr : (device == "auto" || device == "gpu") ? auto_gpu() : tmem::dev_by_name(device.c_str());
    return !d || tmem::dev_type(d) == DevType::Cpu ? "" : tmem::dev_maker(d);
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
    struct Source { int part; size_t offset; Tensor* t; };
    std::vector<Source> sources;
    gg::File* g = nullptr;                                     // part 1: the model's settings
    std::unique_ptr<gg::File, void (*)(gg::File*)> g_owner{nullptr, gg::close};
    std::set<const Tensor*> bf16_conv;
    void (*bf16_to_q8)(const Tensor* t, const char* src, char* dst) = nullptr;
    std::string arch;
    Hparams& hp;
    struct MlaDerive { int layer; Tensor *kv = nullptr, *k = nullptr, *v = nullptr; bool k_t = false, v_t = false, k_c = false, v_c = false; Tensor *kb = nullptr, *vb = nullptr; };
    std::vector<MlaDerive> mla_derive;
    std::set<const Tensor*> skip_load;                        // in the file but not loaded (rearranged instead)
    std::vector<std::string> paths;
    bool opt_mtp = false;
    bool want_mtp = false;
    int nl_all = 0;
    std::function<bool(int)> ring_il;
    std::function<size_t(int)> layer_mem;
    bool kv_ram_all = false;
    std::function<size_t(int)> kv_part;
    int G = 0;
    tmem::Kind cpu_buft = nullptr;
    std::vector<tmem::Kind> bufts;
    std::vector<Tensor*> on_cpu;
    std::vector<bool> kv_gpu;
    std::vector<std::vector<Tensor*>> on_dev;       // per GPU
    // Hot experts (experts in RAM, one GPU, with usage counts from earlier use): once the attention, router and KV
    // cache are placed, the VRAM left goes to the most-used individual experts rather than to whole expert layers.
    // A layer whose chosen experts are only some of its experts is split in two (see Layer::map_hot).
    struct HotSplit { Tensor *orig, *hot, *cold; };
    // (bias: the experts' biases, gpt-oss. They are small, so they aren't split: the file's tensor stays in RAM for
    // the RAM part and a whole copy goes into VRAM for the VRAM part, both looked up with the router's own ids.)
    struct HotLayer { std::vector<int> ids; std::vector<HotSplit> parts; std::vector<std::pair<Tensor*, Tensor*>> bias;
                      Tensor *map_hot = nullptr, *map_cold = nullptr, *mask = nullptr;
                      Tensor *map_hot_g = nullptr, *hot_bias_g = nullptr, *hot_mask_g = nullptr;
                      bool cold_mapped = false; };
    std::map<int, HotLayer> hot_layers;
    int E = 0;
    std::vector<float> usage_env;                                     // tests: TIERLM_EXPERT_USAGE=<seed> makes up usage counts
    const std::vector<float>& usage;
    bool use_hot = false;
    bool live = false;
    size_t lend_gran = 0;
    Mem* (*lend_alloc)(Device*, size_t) = nullptr;
    Device* lend_dev = nullptr;
    struct LendTh { int layer; Tensor* hot; };
    std::vector<LendTh> lend_th;                                   // the VRAM parts laid out in the lent region
    std::map<const Tensor*, LendPart> lend_info;              // ... and where (bind_layer)
    std::vector<std::vector<int>> hot_ids;
    std::vector<Tensor*> on_ssd;
    std::vector<Tensor*> cold_inplace;                 // split layers' RAM parts read from the model file (RAM short)
    std::set<const Tensor*> ssd_set;
    size_t copy_total = 0;                                   // bytes copied to the drive now (progress)
    std::vector<std::ifstream> files;
    int n_seq = 0;
    place::Plan plan;                            // S3: what sec_placement decided (src/core/placement.h)

    void sec_devices();    // pick the device(s), CPU backend, cold-offload threshold
    void sec_headers();    // read the GGUF headers of every part; bf16_q8 setup
    void sec_hparams();    // metadata helpers, hyperparameters of every family, MLA/Inkling load-time plans
    void sec_drafters();   // MTP companion file, DFlash drafter tensors, shape checks
    void sec_placement();  // tier loader: KV precision, rings, per-layer memory, budgets, groups, hot experts, split KV, GPUs
    void sec_ssd();        // the SSD tier: what goes to the drive
    void sec_alloc();      // buffers: VRAM, pinned RAM, CPU repack, SSD files, cold experts mapped in place
    void sec_pool();       // the engine's RAM pool (ram_pool.h)
    bool pool_ok = false;  // ... may be used: the engine, a family that reads its experts through it
    void sec_read();       // read every tensor from the file(s) into place
    void sec_rearrange();  // MLA rearrangement
    void sec_bind();       // bind global tensors and every layer; MTP block; loops
    void sec_kv();         // the KV cache
    void sec_sched();      // graph size, flash attention, streaming, batch sizes
    void sec_reserve();    // DFlash weights; the engine made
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

    // ---- pick the card ----
    load_backends();
    m->cpu_ = tmem::dev_start(tmem::dev_by_type(DevType::Cpu));
    if (!m->cpu_) throw std::runtime_error("failed to start the processor's part");
    if (device == "cpu") throw std::runtime_error("running a model on the processor alone is not supported yet: choose a graphics card");
    Device* dev = device == "auto" || device == "gpu" ? auto_gpu() : tmem::dev_by_name(device.c_str());
    if (!dev && device != "auto" && device != "gpu") throw std::runtime_error("unknown device '" + device + "' (tierlm-devices lists them)");
    if (!dev || tmem::dev_type(dev) == DevType::Cpu)
        throw std::runtime_error("no graphics card found that this version of tierlm can use (NVIDIA RTX 20 or newer, or AMD RX 5000 or newer, with its own build)");
    m->dev_ = dev;
    m->main_ = tmem::dev_start(dev);
    if (!m->main_) throw std::runtime_error(std::string("failed to start ") + tmem::dev_name(dev));
    m->gpus_.push_back(m->main_);
    m->device_name_ = std::string(tmem::dev_name(dev)) + " (" + tmem::dev_about(dev) + ")";
}

// ---- read the GGUF headers of every part; bf16_q8 setup ----
void Model::LoadState::sec_headers() {
    // ---- read the headers: tensor shapes/types only, no data yet ----
    // A model may be split over several files; part 1 has the settings, every part has some tensors.
    split = gguf_split_info(path);
    if (!split.missing.empty())
        throw std::runtime_error("this model has " + std::to_string(split.count) + " parts, but " + split.missing + " is missing");
    {
        std::vector<gg::File*> gs;
        auto cleanup = [&] { for (auto* x : gs) if (x && x != g) gg::close(x); };
        size_t n_total = 0;
        for (const auto& p : split.paths) {
            std::string why;
            gg::File* gi = gg::open(p, &why);
            if (!gi) { cleanup(); if (g) { gg::close(g); g = nullptr; } throw std::runtime_error("failed to load GGUF: " + why); }
            if (!g) g = gi;
            gs.push_back(gi);
            n_total += (size_t)gg::n_tensors(gi);
        }
        m->wt_.room(2 * n_total + 512);                          // + an MTP file or DFlash drafter, hot-expert parts
        for (size_t pi = 0; pi < gs.size(); ++pi) {
            const size_t data_off = gg::data_offset(gs[pi]);
            for (int64_t k = 0; k < gg::n_tensors(gs[pi]); ++k) {
                const char* name = gg::tensor_name(gs[pi], k);
                if (m->wt_.find(name)) { cleanup(); gg::close(g); throw std::runtime_error(std::string("tensor ") + name + " appears in two parts"); }
                Tensor* t = nullptr;
                try { t = m->wt_.add_file(gs[pi], k); }
                catch (...) { cleanup(); gg::close(g); g = nullptr; throw; }
                sources.push_back({(int)pi, data_off + gg::tensor_offset(gs[pi], k), t});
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
                                       "ssm_out", "ssm_beta_alpha", "ssm_ba", "ssm_in", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                                       "ffn_gate", "ffn_up", "ffn_down", "hc_attn_down_inject", "hc_ffn_down_inject", "hc_attn_up",
                                       "hc_ffn_up", "output_hc_down", "output_hc_up",
                                       // (files that keep them apart: the mixers' down and inject, DeltaNet's beta and alpha)
                                       "hc_attn_down", "hc_attn_inject", "hc_ffn_down", "hc_ffn_inject", "ssm_beta", "ssm_alpha",
                                       // (the MTP block's own input projection and last mixer: blk.<n_layer>.nextn.*)
                                       "nextn.eh_proj", "nextn.hc_head_down", "nextn.hc_head_up" };
        size_t saved = 0;
        if (want) for (const Source& s : sources) {
            Tensor* t = s.t;
            if (t->type != NT_BF16 || t->ne[2] != 1 || t->ne[3] != 1 || t->ne[1] < 2 || t->ne[0] % 32 != 0) continue;
            const std::string n = tmem::name(t);
            bool ok = n == "output.weight" || n == "output_hc_down.weight" || n == "output_hc_up.weight";
            if (!ok && n.compare(0, 4, "blk.") == 0) {
                const size_t d1 = n.find('.', 4), d2 = n.rfind('.');
                if (d1 != std::string::npos && d2 > d1 && n.compare(d2, std::string::npos, ".weight") == 0) {
                    const std::string role = n.substr(d1 + 1, d2 - d1 - 1);
                    for (const char* r : roles) if (role == r) { ok = true; break; }
                }
            }
            if (!ok) continue;
            const size_t before = tmem::bytes(t);
            t->type = NT_Q8_0;
            t->nb[0] = tmem::type_bytes(NT_Q8_0);
            t->nb[1] = tmem::row_bytes(NT_Q8_0, t->ne[0]);
            for (int d = 2; d < 4; ++d) t->nb[d] = t->nb[d - 1] * t->ne[d - 1];
            saved += before - tmem::bytes(t);
            bf16_conv.insert(t);
        }
        if (!bf16_conv.empty())
            std::fprintf(stderr, "weights: %zu BF16 matrices read as Q8_0 (%.2f GB less to read each word; bf16_q8)\n", bf16_conv.size(), saved / 1e9);
    }
    // a converted tensor's file bytes (BF16) into dst as Q8_0, rows spread over a few threads
    bf16_to_q8 = [](const Tensor* t, const char* src, char* dst) {
        const int64_t n0 = t->ne[0], n1 = t->ne[1];
        const int nt = (int)std::max<int64_t>(1, std::min<int64_t>(8, n1 / 64));
        std::vector<std::thread> th;
        for (int w = 0; w < nt; ++w) th.emplace_back([=] {
            const int64_t r0 = n1 * w / nt, r1 = n1 * (w + 1) / nt;
            bf16_rows_to_q8((const uint16_t*)src + (size_t)r0 * n0, (r1 - r0) * n0, (uint8_t*)dst + (size_t)r0 * ((size_t)n0 / 32 * 34));
        });
        for (auto& x : th) x.join();
    };
}

// ---- metadata helpers, hyperparameters of every family, MLA/Inkling load-time plans ----
void Model::LoadState::sec_hparams() {

    auto str = [&](const char* k) -> std::string { int64_t id = gg::find_key(g, k); return id < 0 ? "" : gg::str_val(g, id); };
    // A whole number per layer: the key holds a list (Nemotron), or one number for every layer; missing: zeros.
    auto per_layer = [&](const std::string& k, int n) -> std::vector<int> {
        std::vector<int> v((size_t)n, 0);
        const int64_t id = gg::find_key(g, k.c_str());
        if (id < 0) return v;
        if (!gg::is_array(g, id)) { std::fill(v.begin(), v.end(), gg::clamp_int(gg::int_val(g, id))); return v; }
        const size_t cnt = gg::arr_len(g, id);
        for (size_t i = 0; i < (size_t)n && i < cnt; ++i) v[i] = gg::clamp_int(gg::arr_int(g, id, i));
        return v;
    };
    // (a key that holds a list gives its largest entry)
    auto u32 = [&](const std::string& k, bool required) -> int {
        int64_t id = gg::find_key(g, k.c_str());
        if (id < 0) { if (required) throw std::runtime_error("missing key " + k); return 0; }
        if (gg::kv_type(g, id) == gg::Arr) {
            int mx = 0;
            for (int v : per_layer(k, (int)std::min<size_t>(gg::arr_len(g, id), 1 << 16))) mx = std::max(mx, v);
            return mx;
        }
        return gg::clamp_int(gg::int_val(g, id));
    };
    auto f32 = [&](const std::string& k, float def) -> float {
        int64_t id = gg::find_key(g, k.c_str());
        return id < 0 ? def : (float)gg::num_val(g, id);
    };

    arch = str("general.architecture");
    if (!arch_supported(arch)) throw std::runtime_error("the " + arch + " architecture is not supported yet");
    // PrismML's Bonsai 2: weights stored rotated (a Hadamard transform, declared under prism.hadamard.*). Without the
    // matching transform on the way in, the model loads and writes gibberish, so it is refused until tierlm has it.
    for (int64_t i = 0; i < gg::n_kv(g); ++i)
        if (std::strncmp(gg::key(g, i), "prism.hadamard", 14) == 0) {
           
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
            // "correction" dimensions; cos and sin are scaled by 0.1 ln(factor) + 1. Others round the
            // ramp's ends to whole dimensions; gpt-oss is trained without that rounding ("truncate": false), so the
            // frequencies are computed here, as per-dimension factors.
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
        int64_t id = gg::find_key(g, (arch + ".expert_weights_norm").c_str());
        if (id >= 0 && gg::kv_type(g, id) == gg::Bool) hp.expert_renorm = gg::val_bool(g, id);
    }
    if (arch == "gpt-oss") {
        // Router: pick the top experts by score, then softmax over just those. Every other layer (the even ones,
        // from the first) attends only to the last n_swa tokens, unless the file lists the layers itself.
        hp.expert_softmax_first = false;
        hp.expert_renorm = false;
        hp.swiglu_oai = true;
        hp.n_swa = u32(arch + ".attention.sliding_window", false);
        hp.swa.assign(hp.n_layer, false);
        const int64_t pid = gg::find_key(g, (arch + ".attention.sliding_window_pattern").c_str());
        if (pid >= 0 && gg::kv_type(g, pid) == gg::Arr && gg::arr_type(g, pid) == gg::Bool) {
            const bool* d = (const bool*)gg::arr_data(g, pid);
            for (int i = 0; i < hp.n_layer && i < (int)gg::arr_len(g, pid); ++i) hp.swa[i] = d[i];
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
        const int64_t pid = gg::find_key(g, (arch + ".attention.sliding_window_pattern").c_str());
        if (pid >= 0 && gg::kv_type(g, pid) == gg::Arr && gg::arr_type(g, pid) == gg::Bool) {
            const bool* d = (const bool*)gg::arr_data(g, pid);
            for (int i = 0; i < hp.n_layer && i < (int)gg::arr_len(g, pid); ++i) hp.swa[i] = d[i];
        } else {
            const int pattern = pid >= 0 ? (int)u32(arch + ".attention.sliding_window_pattern", false) : 6;
            for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = pattern > 0 && (i + 1) % pattern != 0;
        }
        hp.kq_scale = f32(arch + ".attention.scale", 0.0f);
        if (hp.kq_scale <= 0) hp.kq_scale = 1.0f / std::sqrt((float)(hp.n_layer == 62 ? hp.n_embd / hp.n_head : hp.head_dim));
        hp.final_softcap = f32(arch + ".final_logit_softcapping", 0.0f);
        hp.attn_softcap = f32(arch + ".attn_logit_softcapping", 0.0f);
    }
    if (arch == "muse-glimmer") {
        // Muse Glimmer 1.5: see Hparams::muse. From the file's keys and Keyhole's description of the model, held against our own plain reference
        // (rebuild/referee/muse_ref.inc). The after-part norms' epsilon (1e-8) is in no key of the file: TIERLM_MUSE_POST_EPS sets another.
        hp.gemma = hp.muse = true;
        hp.rope_neox = false;
        hp.qk_norm = Hparams::kPerHead;
        hp.n_swa = u32(arch + ".attention.sliding_window", false);
        const int64_t pid = gg::find_key(g, (arch + ".attention.sliding_window_pattern").c_str());
        if (pid < 0 || gg::kv_type(g, pid) != gg::Arr || gg::arr_type(g, pid) != gg::Bool || (int)gg::arr_len(g, pid) != hp.n_layer)
            throw std::runtime_error("Muse Glimmer: the file doesn't say which layers see a window (attention.sliding_window_pattern)");
        hp.swa.assign(hp.n_layer, false);
        for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = ((const bool*)gg::arr_data(g, pid))[i];
        if (hp.n_swa <= 0) hp.swa.assign(hp.n_layer, false);
        hp.rope_layer = hp.swa;                                   // the layers that see everything have no positions
        hp.rope_base_swa = hp.rope_base;
        hp.kq_scale = 1.0f / std::sqrt((float)hp.head_dim);
        hp.final_softcap = f32(arch + ".final_logit_softcapping", 0.0f);
        hp.logit_scale = f32(arch + ".logit_scale", 1.0f);
        const char* pe = std::getenv("TIERLM_MUSE_POST_EPS");
        hp.post_eps = pe && std::atof(pe) > 0 ? (float)std::atof(pe) : 1e-8f;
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
            const int64_t pid = gg::find_key(g, (arch + ".attention.sliding_window_pattern").c_str());
            if (pid >= 0 && gg::kv_type(g, pid) == gg::Arr && gg::arr_type(g, pid) == gg::Bool) {
                const bool* d = (const bool*)gg::arr_data(g, pid);
                for (int i = 0; i < hp.n_layer && i < (int)gg::arr_len(g, pid); ++i) hp.swa[i] = d[i];
            } else
                for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = (i + 1) % 6 != 0 && i != hp.n_layer - 1;   // (Hugging Face's default)
        }
        const int hd_full = (int)u32(arch + ".attention.key_length", true);
        const int hd_swa = gg::find_key(g, (arch + ".attention.key_length_swa").c_str()) >= 0 ? (int)u32(arch + ".attention.key_length_swa", false) : hd_full;
        const int rot_full = gg::find_key(g, (arch + ".rope.dimension_count").c_str()) >= 0 ? (int)u32(arch + ".rope.dimension_count", false) : hd_full;
        const int rot_swa = gg::find_key(g, (arch + ".rope.dimension_count_swa").c_str()) >= 0 ? (int)u32(arch + ".rope.dimension_count_swa", false) : hd_swa;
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
        hp.ink_earlier = arch == "inkling2" && gg::find_key(g, (arch + ".num_loops").c_str()) >= 0;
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
        const int64_t pid = gg::find_key(g, (arch + ".attention.sliding_window_pattern").c_str());
        if (pid < 0 || gg::kv_type(g, pid) != gg::Arr || gg::arr_type(g, pid) != gg::Bool ||
            (int)gg::arr_len(g, pid) != n_visit) bad("sliding-window pattern");
        const bool* sw = (const bool*)gg::arr_data(g, pid);
        std::vector<int> sw_v((size_t)n_visit);
        for (int i = 0; i < n_visit; ++i) sw_v[i] = sw[i] ? 1 : 0;
        const std::vector<int> sw_l = folded(sw_v);
        hp.swa.assign(hp.n_layer, false);
        for (int i = 0; i < hp.n_layer; ++i) hp.swa[i] = sw_l[i] != 0;
        const int hd_full = (int)u32(arch + ".attention.key_length", true);
        const int hd_swa = gg::find_key(g, (arch + ".attention.key_length_swa").c_str()) >= 0 ? (int)u32(arch + ".attention.key_length_swa", false) : hd_full;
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
            const int64_t vid = gg::find_key(g, (arch + ".loop.varying").c_str());
            if (vid >= 0 && gg::kv_type(g, vid) == gg::Bool && gg::val_bool(g, vid))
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
        if (gg::find_key(g, (arch + ".expert_gating_func").c_str()) >= 0 && u32(arch + ".expert_gating_func", false) == 1)
            hp.expert_sigmoid = false;                                // (1 = softmax)
        hp.n_dense_lead = (int)u32(arch + ".leading_dense_block_count", false);
        hp.n_swa = u32(arch + ".attention.sliding_window", false);
        auto bools = [&](const std::string& key, std::vector<bool>& out) {
            const int64_t id = gg::find_key(g, key.c_str());
            if (id < 0 || gg::kv_type(g, id) != gg::Arr || gg::arr_type(g, id) != gg::Bool) return false;
            const bool* d = (const bool*)gg::arr_data(g, id);
            out.assign(hp.n_layer, false);
            for (int i = 0; i < hp.n_layer && i < (int)gg::arr_len(g, id); ++i) out[i] = d[i];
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
    if (arch == "deepseek2") {
        hp.mla = true;
        hp.rope_neox = false;                                     // rotated in adjacent pairs (Hugging Face's "interleave")
        hp.q_lora  = (int)u32(arch + ".attention.q_lora_rank", false);
        hp.kv_lora = (int)u32(arch + ".attention.kv_lora_rank", true);
        hp.n_rot   = (int)u32(arch + ".rope.dimension_count", true);
        const int kl = gg::find_key(g, (arch + ".attention.key_length_mla").c_str()) >= 0 ? (int)u32(arch + ".attention.key_length_mla", false) : (int)u32(arch + ".attention.key_length", false);
        const int vl = gg::find_key(g, (arch + ".attention.value_length_mla").c_str()) >= 0 ? (int)u32(arch + ".attention.value_length_mla", false) : (int)u32(arch + ".attention.value_length", false);
        hp.nope = kl - hp.n_rot; hp.v_dim = vl;
        const int H = hp.n_head, R = hp.kv_lora;
        for (int il = 0; il < hp.n_layer; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            MlaDerive d; d.layer = il;
            d.kv = m->wt_.find(b + "attn_kv_b.weight");
            d.k  = m->wt_.find(b + "attn_k_b.weight");
            d.v  = m->wt_.find(b + "attn_v_b.weight");
            if (d.k && d.v) {
                const int64_t kn = tmem::count(d.k), vn = tmem::count(d.v);
                if (kn % ((int64_t)H * R) || vn % ((int64_t)H * R)) throw std::runtime_error("unexpected attn_k_b/attn_v_b sizes in " + b);
                hp.nope = (int)(kn / ((int64_t)H * R)); hp.v_dim = (int)(vn / ((int64_t)H * R));
                d.k_t = d.k->ne[0] != hp.nope;                     // stored with kv_lora first: rearrange
                d.v_t = d.v->ne[0] != R;
                auto packed = [](const Tensor* t) { return t->type != NT_F16 && t->type != NT_F32; };
                d.k_c = !d.k_t && packed(d.k); d.v_c = !d.v_t && packed(d.v);   // (the engine takes these two as 16-bit numbers)
                if (d.kv) skip_load.insert(d.kv);                  // (both kinds in one file: the split ones are used)
                if (!d.k_t && !d.v_t && !d.k_c && !d.v_c) continue;                    // used as they are
            } else if (d.kv) {
                if (d.kv->ne[0] != R || d.kv->ne[1] % H) throw std::runtime_error("unexpected attn_kv_b shape in " + b);
                if (hp.nope <= 0 || hp.v_dim <= 0 || d.kv->ne[1] / H != hp.nope + hp.v_dim) {   // trust the tensor over the keys
                    const int per = (int)(d.kv->ne[1] / H);
                    if (hp.v_dim > 0 && per > hp.v_dim) hp.nope = per - hp.v_dim; else throw std::runtime_error("can't tell this model's key and value sizes apart");
                }
                d.k = d.v = nullptr;
            } else throw std::runtime_error("missing attn_kv_b (or attn_k_b and attn_v_b) in " + b);
            // rearranged copies, kept in f32 when the file is f32 (the tests) and f16 otherwise
            const NumType src_t = (d.kv ? d.kv : d.k)->type, ty = src_t == NT_F32 ? NT_F32 : NT_F16;
            if (d.kv || d.k_t || d.k_c) d.kb = m->wt_.add(b + "attn_k_b.tierlm", ty, hp.nope, R, H);
            if (d.kv || d.v_t || d.v_c) d.vb = m->wt_.add(b + "attn_v_b.tierlm", ty, R, hp.v_dim, H);
            if (d.kv) skip_load.insert(d.kv);
            if (d.k_t || d.k_c) skip_load.insert(d.k);
            if (d.v_t || d.v_c) skip_load.insert(d.v);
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
        hp.expert_sigmoid = gg::find_key(g, (arch + ".expert_gating_func").c_str()) >= 0 && u32(arch + ".expert_gating_func", false) == 2;
        {
            const int64_t id = gg::find_key(g, (arch + ".expert_weights_norm").c_str());
            hp.expert_renorm = id >= 0 && gg::kv_type(g, id) == gg::Bool && gg::val_bool(g, id);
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
            const int64_t id = gg::find_key(g, k.c_str());
            if (id >= 0 && gg::kv_type(g, id) == gg::Arr && gg::arr_type(g, id) == gg::F32) {
                const float* d = (const float*)gg::arr_data(g, id);
                for (int i = 0; i < hp.n_layer && i < (int)gg::arr_len(g, id); ++i) v[i] = d[i];
            } else if (id >= 0 && gg::kv_type(g, id) == gg::F32) std::fill(v.begin(), v.end(), gg::val_f32(g, id));
            return v;
        };
        hp.d4_clamp = floats(arch + ".swiglu_clamp_exp", 0.0f);
        hp.d4_clamp_s = floats(arch + ".swiglu_clamp_shexp", 0.0f);
        {
            const int64_t id = gg::find_key(g, (arch + ".expert_weights_norm").c_str());
            hp.expert_renorm = id >= 0 && gg::kv_type(g, id) == gg::Bool && gg::val_bool(g, id);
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
        const int64_t pid = gg::find_key(g, (arch + ".ple.layers").c_str());
        if (pid >= 0 && gg::is_array(g, pid))
            for (size_t i = 0; i < gg::arr_len(g, pid); ++i) {
                const int64_t l = gg::arr_int(g, pid, i);
                if (l >= 0 && l < hp.n_layer) hp.ple_layer[l] = true;
            }
        if (hp.any_ple()) {
            auto u64s = [&](const std::string& k) {
                std::vector<int64_t> v;
                const int64_t id = gg::find_key(g, k.c_str());
                if (id < 0 || !gg::is_array(g, id)) return v;
                for (size_t i = 0; i < gg::arr_len(g, id); ++i) v.push_back(gg::arr_int(g, id, i));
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
        if (const int64_t rid = gg::find_key(g, (arch + ".attention.compress_ratios").c_str()); rid >= 0 && gg::is_array(g, rid))
            for (int i = 0; i < hp.n_layer && i < (int)gg::arr_len(g, rid); ++i) hp.qsa_ratio[i] = gg::clamp_int(gg::arr_int(g, rid, i));
        if (gg::find_key(g, (arch + ".ple.image_token_id").c_str()) >= 0) hp.ple_image_tok = (int32_t)u32(arch + ".ple.image_token_id", false);
    }
    if (arch == "nemotron_h_moe") {
        // Which block is which isn't written down: a block with no key/value heads and no feed-forward width is a
        // Mamba-2 mixer, one with heads is attention, the rest are experts.
        hp.mamba = hp.hybrid = true;
        hp.n_nextn  = u32(arch + ".nextn_predict_layers", false);   // (the draft block, after the model's own: never run as one of them)
        hp.n_layer -= hp.n_nextn;
        if (hp.n_layer < 1) throw std::runtime_error("unexpected layer count");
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
                const Tensor* r = m->wt_.find("blk." + std::to_string(i) + ".ffn_gate_inp.weight");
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
        const int64_t id = gg::find_key(g, (arch + ".expert_weights_norm").c_str());
        hp.expert_renorm = id >= 0 && gg::kv_type(g, id) == gg::Bool && gg::val_bool(g, id);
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
                const Tensor* k = m->wt_.find("blk." + std::to_string(i) + ".attn_k.weight");
                const int64_t per = (int64_t)hp.ssm_k_heads * hp.ssm_state;
                if (!k || k->ne[1] % per) throw std::runtime_error("NemoChonk: unexpected GDP key projection");
                hp.gdp_updates = (int)(k->ne[1] / per);
            }
        }
        hp.latent = u32(arch + ".moe_latent_size", false);
        hp.expert_sigmoid = true;                                 // each expert scored on its own, chosen with a bias,
        hp.expert_softmax_first = true;                           // (no softmax over the chosen ones)
        hp.expert_relu2 = true;
        const int64_t id = gg::find_key(g, (arch + ".expert_weights_norm").c_str());
        hp.expert_renorm = id >= 0 && gg::kv_type(g, id) == gg::Bool && gg::val_bool(g, id);
        if (const int64_t bs = gg::find_key(g, (arch + ".router_bias_space").c_str());
            bs >= 0 && gg::kv_type(g, bs) == gg::Str && std::string(gg::val_str(g, bs)) != "score")
            throw std::runtime_error("NemoChonk routers with their bias on the logits are not supported yet");
    }
    if (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next" || arch == "qwen4exp" || arch == "sensenova_loop") {
        hp.hybrid = true;
        hp.gated_attn = true;
        // Qwen3-Next (Qwen3-Coder-Next) files keep the linear-attention value heads grouped by key head, as
        // Hugging Face stores them; Qwen3.5's converter reorders them.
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
                const int64_t fid = gg::find_key(g, (arch + ".mhc.fixed_identity").c_str());
                hp.mhc_fixed = fid >= 0 && gg::kv_type(g, fid) == gg::Bool && gg::val_bool(g, fid);
                const bool phase = hp.mhc_hi <= hp.loop_lo || (hp.mhc_lo >= hp.loop_lo && hp.mhc_hi <= hp.loop_hi) || hp.mhc_lo >= hp.loop_hi;
                if (hp.mhc < 2 || hp.mhc > 8 || hp.mhc_lo < 0 || hp.mhc_hi <= hp.mhc_lo || hp.mhc_hi > hp.n_layer || !phase ||
                    hp.mhc_iters < 1 || hp.mhc_iters > 1000 || !std::isfinite(hp.mhc_pre_scale) || hp.mhc_pre_scale <= 0) bad("mHC");
            }
            // the layers after the loop, and the MTP block: from their first visit's number to their own
            std::vector<std::pair<Tensor*, std::string>> moved;
            for (Tensor* t : m->wt_) {
                int v = -1, off = 0;
                if (std::sscanf(t->name, "blk.%d.%n", &v, &off) != 1 || off <= 0) continue;
                if (v >= hp.loop_hi && v < hp.loop_hi + v_extra) bad("a later pass of the loop has tensors of its own");
                if (v >= hp.loop_hi + v_extra) moved.push_back({t, "blk." + std::to_string(v - v_extra) + "." + std::string(t->name + off)});
            }
            for (auto& [t, name] : moved) m->wt_.rename(t, name);
        }
        hp.ssm_conv    = u32(arch + ".ssm.conv_kernel", true);
        hp.ssm_state   = u32(arch + ".ssm.state_size", true);
        hp.ssm_k_heads = u32(arch + ".ssm.group_count", true);
        hp.ssm_v_heads = u32(arch + ".ssm.time_step_rank", true);
        hp.recurrent.assign(hp.n_layer, false);
        const int64_t rid = gg::find_key(g, (arch + ".attention.recurrent_layers").c_str());
        if (rid >= 0 && gg::is_array(g, rid)) {
            for (int i = 0; i < hp.n_layer; ++i) {                  // (by visit: a layer after a loop at its first visit)
                const int v = i < hp.loop_hi ? i : i + v_extra;
                if (v < (int)gg::arr_len(g, rid)) hp.recurrent[i] = gg::arr_num(g, rid, v) != 0;
            }
        } else {
            int interval = u32(arch + ".full_attention_interval", false);
            if (interval <= 0) interval = 4;
            for (int i = 0; i < hp.n_layer; ++i) hp.recurrent[i] = ((i < hp.loop_hi ? i : i + v_extra) + 1) % interval != 0;
        }
        if (hp.ssm_k_heads <= 0 || hp.ssm_v_heads <= 0 || hp.ssm_v_heads % hp.ssm_k_heads != 0) throw std::runtime_error("unexpected linear attention head counts");
        // Qwen3.5 reads images too (with its vision file): 3-part positions, sections from the file.
        const int64_t sid = gg::find_key(g, (arch + ".rope.dimension_sections").c_str());
        if (arch != "qwen3next" && sid >= 0 && gg::kv_type(g, sid) == gg::Arr &&
            (gg::arr_type(g, sid) == gg::I32 || gg::arr_type(g, sid) == gg::U32)) {
            const int32_t* d = (const int32_t*)gg::arr_data(g, sid);
            for (int i = 0; i < 4 && i < (int)gg::arr_len(g, sid); ++i) hp.mrope_sections[i] = d[i];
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
                const Tensor* te = m->wt_.find("token_embd.weight");
                const int64_t n_vocab = te ? te->ne[1] : 0;
                refuse(n_vocab == 0, "this model has no token table");
                refuse(cf.vocab != 0 && cf.vocab != n_vocab, "its vocabulary (" + std::to_string(cf.vocab) + " words) isn't this model's (" + std::to_string(n_vocab) + ")");
                for (int t : cf.taps) refuse(t < 0 || t + 1 >= hp.n_layer, "it reads layer " + std::to_string(t + 1) + ", past this model's " + std::to_string(hp.n_layer));
                refuse(cf.mask_id >= n_vocab, "its mask token isn't in this model's vocabulary");
                refuse(hp.looped() || hp.mhc_hi > hp.mhc_lo, "this model's layers repeat or mix streams in a way the drafter wasn't made for");
                const std::vector<SafeTensor> ts = read_safetensors_header(st_path);
                size_t n_found = 0, n_q8 = 0, q8_saved = 0;
                // its large matrices in Q8_0 from here on, turned as they are read (see Dflash::q8_tab)
                auto env_is = [](const char* k, char c) { const char* e = std::getenv(k); return e && e[0] == c; };
                const bool read_q8 = !env_is("TIERLM_OWN_DRAFT_Q8", '0') && !env_is("TIERLM_DFLASH_Q8", '0') && !env_is("TIERLM_DFLASH_NVFP4", '1');
                auto ends = [](const std::string& s, const char* e) { const size_t n = std::strlen(e); return s.size() >= n && !s.compare(s.size() - n, n, e); };
                for (const SafeTensor& t : ts) {
                    if (t.name == "candidate_selector.predecessor_codebook" || t.name == "candidate_selector.successor_codebook") {
                        refuse(t.dtype != "BF16" || t.shape.size() != 2 || t.shape[0] != n_vocab || t.shape[1] != cf.sel_rank,
                               "its selector table " + t.name + " has another shape or type");
                        continue;
                    }
                    const NumType ty = t.dtype == "BF16" ? NT_BF16 : t.dtype == "F16" ? NT_F16 : NT_F32;
                    int64_t ne[4] = {1, 1, 1, 1};
                    refuse(t.shape.empty() || t.shape.size() > 4, "tensor " + t.name + " has " + std::to_string(t.shape.size()) + " dimensions");
                    for (size_t k = 0; k < t.shape.size(); ++k) ne[k] = t.shape[t.shape.size() - 1 - k];
                    const bool q8 = read_q8 && ty == NT_BF16 && t.shape.size() == 2 && ne[0] % 32 == 0 &&
                                    (t.name == "fc.weight" || ends(t.name, "_proj.weight") || ends(t.name, "_projection.weight"));
                    Tensor* x = m->wt_.add("dflash." + t.name, q8 ? NT_Q8_0 : ty, (int)t.shape.size(), ne);
                    if (q8) { bf16_conv.insert(x); ++n_q8; q8_saved += (size_t)(ne[0] * ne[1]) * 2; }
                    sources.push_back({(int)paths.size(), (size_t)t.offset, x});
                    ++n_found;
                }
                refuse(n_found == 0, "it has no tensors");
                paths.push_back(st_path);
                m->dfl_ = std::move(dfl);
                use_dflash = true;
                std::fprintf(stderr, "speculative decoding: DFlash 2 drafter from %s (instead of the MTP draft block)\n", dir.c_str());
                if (n_q8) std::fprintf(stderr, "speculative decoding: its %zu large matrices are read as Q8_0 (%.2f GB of BF16 not kept on the card)\n", n_q8, q8_saved / 1e9);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "speculative decoding: the DFlash drafter in %s isn't used: %s\n", dir.c_str(), e.what());
                for (Tensor* t : m->wt_)
                    if (std::strncmp(tmem::name(t), "dflash.", 7) == 0) skip_load.insert(t);
                sources.erase(std::remove_if(sources.begin(), sources.end(), [&](const Source& src) { return skip_load.count(src.t) && std::strncmp(tmem::name(src.t), "dflash.", 7) == 0; }), sources.end());
                m->dfl_.reset();
            }
        }
    }
    opt_mtp = opt.mtp && !use_dflash;
    static const bool mtp_file_on = !(std::getenv("TIERLM_MTP_FILE") && !std::strcmp(std::getenv("TIERLM_MTP_FILE"), "0"));
    const bool built_in = m->wt_.find("blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight") != nullptr;
    if (opt_mtp && (!built_in || mtp_file_on)) {
        std::string comp = mtp_companion(path);
        if (!mtp_file_on && !comp.empty() && std::filesystem::u8path(comp).parent_path() != std::filesystem::u8path(path).parent_path()) comp.clear();
        if (!comp.empty()) {
            gg::File* gc = gg::open(comp);
            if (gc) {                                     // (one entry that can't be right: no draft block from it, the model still loads)
                try { TensorTab all; all.add_all(gc); }
                catch (const std::exception& e) { std::fprintf(stderr, "speculative decoding: %s isn't used: %s\n", comp.c_str(), e.what()); gg::close(gc); gc = nullptr; }
            }
            bool replace_ok = true;                       // (a built-in block: the file's tensors must fit its places)
            if (gc && built_in) {
                const std::string prefix = "blk." + std::to_string(hp.n_layer) + ".";
                for (int64_t k = 0; k < gg::n_tensors(gc) && replace_ok; ++k) {
                    const char* name = gg::tensor_name(gc, k);
                    if (std::string(name).rfind(prefix, 0) != 0) continue;
                    const Tensor* have = m->wt_.find(name);
                    replace_ok = have && std::equal(have->ne, have->ne + 4, gg::tensor_ne(gc, k));
                }
                if (!replace_ok)
                    std::fprintf(stderr, "speculative decoding: %s doesn't match this model's own draft block (its shapes), so the built-in one is used\n", comp.c_str());
            }
            if (gc && replace_ok) {
                const std::string prefix = "blk." + std::to_string(hp.n_layer) + ".";
                const size_t data_off = gg::data_offset(gc);
                for (int64_t k = 0; k < gg::n_tensors(gc); ++k) {
                    const char* name = gg::tensor_name(gc, k);
                    if (std::string(name).rfind(prefix, 0) != 0) continue;
                    if (Tensor* have = m->wt_.find(name)) {     // (the built-in one: read from the file instead)
                        if ((int)have->type == gg::tensor_type(gc, k)) {
                            for (Source& src : sources) if (src.t == have) { src.part = (int)paths.size(); src.offset = data_off + gg::tensor_offset(gc, k); }
                            continue;
                        }
                        m->wt_.rename(have, std::string(name) + ".builtin");             // (another type: set aside, not loaded)
                        skip_load.insert(have);
                    }
                    Tensor* t = m->wt_.add_file(gc, k);
                    sources.push_back({(int)paths.size(), data_off + gg::tensor_offset(gc, k), t});
                }
                const int64_t id = gg::find_key(gc, (arch + ".nextn_predict_layers").c_str());
                if (id >= 0) hp.n_nextn = gg::clamp_int(gg::int_val(gc, id));
                paths.push_back(comp);
                gg::close(gc);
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
        // otherwise read past a weight's end.
        auto tensor = [&](const std::string& n) { return m->wt_.find(n); };
        if (const Tensor* te = tensor("token_embd.weight"); te && te->ne[0] != hp.n_embd) bad("width (against token_embd)");
        for (int i = 0; i < hp.n_layer; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            const int hd = hp.nemochonk ? hp.head_dim : hp.hd_at(i), rot = hp.rot_at(i);   // (NemoChonk: hd_at is a cache row)
            if (hp.nemochonk && hp.is_recurrent(i)) continue;         // (its GDP blocks: checked as they load)
            if (rot > hd && !hp.mla && !hp.nemochonk) bad("rotated size larger than the head");
            if (rot % 2) bad("rotated size must be even");
            if (hp.gemma4 && hp.kv_from > 0 && i >= hp.kv_from && hp.kv_src(i) < 0) bad("layers sharing a cache with no earlier layer of their kind");
            if (const Tensor* q = tensor(b + "attn_q.weight")) {
                if (q->ne[0] != hp.n_embd) bad("width (against attn_q)");
                if (!hp.mla && (q->ne[1] % hd || (q->ne[1] / hd != hp.nh_at(i) && q->ne[1] / hd != 2 * hp.nh_at(i)))) bad("head count or size (against attn_q)");
            }
            if (const Tensor* k = tensor(b + "attn_k.weight"); k && !hp.mla && k->ne[1] != (int64_t)hp.kvh_at(i) * hd)
                bad("key heads or size (against attn_k)");
            if (const Tensor* r = tensor(b + "ffn_gate_inp.weight"); r && hp.n_expert > 0 && hp.n_expert_l.empty() && r->ne[1] != hp.n_expert)
                bad("expert count (against ffn_gate_inp)");
        }
    }
}

// ---- tier loader: KV precision, rings, per-layer memory, budgets, groups, hot experts, split KV, GPUs ----
void Model::LoadState::sec_placement() {
    // Layers to load: the model's, plus the MTP draft block (stored as layer n_layer) when speculating.
    want_mtp = opt_mtp && hp.n_nextn > 0 &&
                          m->wt_.find("blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight");
    if (const char* e = std::getenv("TIERLM_NM_MTP"); want_mtp && hp.mamba && e && !std::strcmp(e, "0")) {   // (Nemotron 3.5 Super's)
        std::fprintf(stderr, "speculative decoding: this model's own draft block is off (TIERLM_NM_MTP=0); prompt lookup is used\n");
        want_mtp = false;
    }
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
        m->kv_t_ = want == "f32" ? NT_F32 : want == "q8_0" ? NT_Q8_0 : want == "q5_0" ? NT_Q5_0 :
                   want == "q4_0" ? NT_Q4_0 : NT_F16;
        if (tmem::type_packed((NumType)m->kv_t_) && hp.head_dim % 32 != 0) {
            std::fprintf(stderr, "note: this model's head size (%d) can't use a %s cache; using f16\n", hp.head_dim, want.c_str());
            m->kv_t_ = NT_F16;
        }
        m->kv_f32_ = m->kv_t_ == NT_F32;
    }
    // Sliding-window layers: rings instead of the whole context (see swa_R_), when that's smaller
    {
        // TIERLM_SWA_RING=0: off; =1: on even when the context is shorter (tests); TIERLM_SWA_RING_EXTRA: the
        // room beyond the window (tests: small, so a short conversation goes round the ring)
        const char* e = std::getenv("TIERLM_SWA_RING");
        const char* x = std::getenv("TIERLM_SWA_RING_EXTRA");
        m->ring_extra_ = x && std::atoi(x) >= 10 ? std::atoi(x) : hp.gemma3() ? kRingSlack + 16 : kRingStep + kRingSlack;   // (Gemma 3 on our engine: a step writes 16, and a prompt read at once works on a straight copy)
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
            const size_t es = m->kv_t_ == NT_F32 ? 4 : 2, hd = hp.head_dim, id = hp.d4_id;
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
        size_t b = (size_t)(hp.mla ? 1 : 2) * tmem::row_bytes((NumType)m->kv_t_, width) * rows +
                   (qsa ? (size_t)hp.qsa_dim * 2 * (size_t)m->max_ctx_ : 0);
        if (hp.ink && il < hp.n_layer)                              // Inkling 2: the convolutions' inputs
            b += (size_t)Hparams::kInkRing * hp.ink_conv_ch(il) * 4 * (size_t)std::max(1, opt.parallel);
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
    const bool kv_split_cuda = false;                          // (the old engine's: see in.split_mode below)
    // The page's setting "Split context memory" (opt.kv_split): Off keeps the layout of 0.9.7 whatever is measured.
    // Find the fastest settings measures both layouts and loads the winner with opt.kv_split 1 (on, whatever the link
    // measures now) or 2 (off: whole layers measured faster on this PC). (Decided in place::plan_placement.)
    kv_part = [&](int il) -> size_t {                          // the keys and values in layer_mem(il)
        if (!kv_ram_all || hp.is_recurrent(il) || hp.block_kind(il) == Hparams::kFfn) return 0;
        if (il < hp.n_layer && hp.kv_src(il) >= 0) return 0;
        const int64_t width = il < hp.n_layer ? (int64_t)hp.hd_at(il) * hp.kvh_at(il) : (int64_t)hp.head_dim * hp.n_head_kv;
        const size_t rows = ring_il(il) ? (size_t)m->swa_R_ * std::max(1, opt.parallel) : (size_t)m->max_ctx_;
        size_t b = (size_t)(hp.mla ? 1 : 2) * tmem::row_bytes((NumType)m->kv_t_, width) * rows;
        if (hp.looped() && il >= hp.loop_lo && il < hp.loop_hi) b *= (size_t)hp.loop_passes;
        return b;
    };
    // ---- the placement itself: a pure function of what is gathered here (src/core/placement.*, S3) ----
    G = (int)m->gpus_.size();                            // GPUs in use (0: CPU only)
    tmem::Kind gpu_buft = G ? tmem::queue_kind(m->main_) : nullptr;
    cpu_buft = tmem::ram();
    bufts = std::vector<tmem::Kind>(G);
    place::Input in;
    // hardware: each card's memory (integrated graphics borrow theirs from RAM, see place::plan_placement)
    for (int d = 0; d < G; ++d) {
        bufts[d] = tmem::queue_kind(m->gpus_[d]);
        size_t free = 0, total = 0;
        tmem::dev_memory(tmem::queue_device(m->gpus_[d]), &free, &total);
        if (d == 0 && std::getenv("TIERLM_ROOM_LOG")) {           // (what the placement goes by, beside what Windows says)
            long long bud = -1;
            const long long own = process_vram_bytes(tmem::dev_about(tmem::queue_device(m->gpus_[0])), &bud);
            if (own >= 0)
                std::fprintf(stderr, "VRAM: before the load %zu MB of the card's %zu MB read free (this program holds %lld MB; "
                                     "Windows' budget for it %lld MB)\n", free >> 20, total >> 20, own >> 20, bud >> 20);
        }
        place::Gpu gi;
        gi.free = free; gi.total = total;
        gi.igpu = tmem::dev_type(tmem::queue_device(m->gpus_[d])) == DevType::Igpu;
        in.gpus.push_back(gi);
        if (d == 0) {                                             // (the room checks read the card as ending at the limit)
            m->limit_mb_ = opt.vram_budget_mb > 0 && limit_like_card() ? opt.vram_budget_mb : 0;
            m->limit_hide_mb_ = m->limit_mb_ > 0 ? std::max(0, (int)(free >> 20) - m->limit_mb_) : 0;
        }
    }
    {
        size_t free_ram = 0, total_ram = 0;
        if (Device* cd = tmem::dev_by_type(DevType::Cpu)) tmem::dev_memory(cd, &free_ram, &total_ram);
        // (tests: placed as a PC with this much RAM and this much of it free, in MB: "31700,24000")
        if (const char* e = std::getenv("TIERLM_TEST_PC_RAM_MB")) {
            total_ram = (size_t)std::atoll(e) << 20;
            if (const char* c = std::strchr(e, ',')) free_ram = std::min(free_ram, (size_t)std::atoll(c + 1) << 20);
        }
        in.ram_free = free_ram; in.ram_total = total_ram;
        // what the OS can still promise (Windows: RAM and page file together, less what programs have asked for already)
        unsigned long long ct = 0, ca = 0;
        if (commit_now(ct, ca)) {
            in.commit_known = true; in.commit_avail = ca; in.commit_total = ct;
            // A model that spills fills the card, and that is promised too. Where the page file can't grow enough (a fixed size, a full drive), what is
            // left beside the card, and 2 GB, is what the RAM part can have. (8 GB: the card holds context and working memory too, not weights alone)
            unsigned long long card = 0, model = 0;
            for (const place::Gpu& gi : in.gpus) if (!gi.igpu) card += opt.vram_budget_mb > 0 ? std::min<uint64_t>(gi.free, (uint64_t)opt.vram_budget_mb << 20) : gi.free;
            for (const Source& x : sources) model += tmem::bytes(x.t);
            if (card > 0 && model > card && promise_on()) {
                const unsigned long long want = std::min<unsigned long long>(model - card + (8ull << 30), free_ram) + card + (4ull << 30);
                const unsigned long long now = promise(want, "a model larger than the card");
                in.commit_avail = now >= want ? now : now > card ? now - card + (2ull << 30) : 1;   // (0 would be "not known")
            }
        }
    }
    // settings: LoadOptions and the test switches
    if (const char* e = std::getenv("TIERLM_VRAM_BYTES")) {        // tests: TIERLM_VRAM_BYTES=n[,n...] per GPU
        std::string v = e;
        for (size_t q = 0; q <= v.size(); ) {
            size_t comma = v.find(',', q);
            if (comma == std::string::npos) comma = v.size();
            in.vram_forced.push_back((size_t)std::strtoull(v.substr(q, comma - q).c_str(), nullptr, 10));
            q = comma + 1;
        }
    }
    in.vram_budget_mb = opt.vram_budget_mb;
    in.vram_reserve_mb = opt.vram_reserve_mb;
    // the prompt reader's memory lent to experts between prompts: one CUDA card, one conversation, VRAM experts that follow it (see prompt_lend_)
    int reader_mb = 0;                                             // (what the reserve below holds for the reader, or would)
    {
        const char* pl = std::getenv("TIERLM_PROMPT_LEND"), * ge = std::getenv("TIERLM_KV_GROW"), * le = std::getenv("TIERLM_LEND_VRAM");
        m->prompt_lend_ = !(pl && pl[0] == '0') && !(ge && ge[0] == '0') && (opt.live_hot || std::getenv("TIERLM_LIVE_EXPERTS")) && (le ? le[0] != '0' : opt.lend_vram) && G == 1 && opt.parallel <= 1 && hp.is_moe() && !hp.nemochonk && !hp.mamba && !hp.dsv4 && !hp.ink &&
                          !hp.sensenova && !hp.gptoss() && !hp.gemma && cuda_like(tmem::queue_name(m->gpus_[0])) && card_mem(m->gpus_[0]).granule > 0;
    }
    int fit_most = 0;                                              // (tokens at once on a small card)
    int auto_mb = 0;                                               // (the reserve worked out below, also when a load before this one noted its own)
    if (room_scan() && G == 1 && cuda_like(tmem::queue_name(m->gpus_[0]))) {   // a first load: the engine's need worked out, so one load does
        size_t total = in.gpus[0].total;
        if (opt.vram_budget_mb > 0) total = std::min(total, (size_t)opt.vram_budget_mb << 20);
        // Fewer tokens at once on a small card whose reader keeps its memory for good, so it takes less of the card (Chad, Dec 27; TIERLM_Q4X_PREFILL_FIT=0:
        // always 2,048). Lent between prompts it costs replies nothing, so there it stays at 2,048 (5080-2026-12-27-iq3-prompts)
        const char* const fit = std::getenv("TIERLM_Q4X_PREFILL_FIT");
        if (!(fit && fit[0] == '0') && hp.is_moe() && !hp.nemochonk && !hp.dsv4 && !hp.mamba && !hp.ink)
            fit_most = total <= (size_t)9 << 30 ? 512 : total <= (size_t)13 << 30 ? 1024 : 0;
        if (!m->prompt_lend_) m->prompt_most_ = fit_most;
        const char* const v4 = std::getenv("TIERLM_D4_PREFILL");
        const char* const ramp = std::getenv("TIERLM_Q4X_PREFILL_RAM");
        const bool reader = hp.is_moe() && !hp.gptoss() && !hp.gemma && !(hp.dsv4 && !(v4 && v4[0] == '1')) && !(ramp && ramp[0] == '0') && !reader_refuses(m->wt_, hp);
        reader_mb = reader ? m->prompt_room_want() + 128 : 0;
        const int drafter = m->wt_.find("dflash.fc.weight") ? 320 : 0;   // (its tables: the engine took 410 MB with one, Qwen4 UD-IQ3_XXS)
        auto_mb = apps_mb(total) + 96 + 96 + drafter + (hp.nemochonk ? 1500 : reader ? (m->prompt_lend_ ? 0 : reader_mb) : hp.dense_reader() ? m->prompt_room_want() : 0);
        if (in.vram_reserve_mb <= 0) {
        in.vram_reserve_mb = auto_mb;
        std::fprintf(stderr, "VRAM: %zu of %zu MB free now; keeping %d MB: %d for other programs, the rest for the engine\n", in.gpus[0].free >> 20, in.gpus[0].total >> 20,
                     in.vram_reserve_mb, apps_mb(total));
        }
    }
    // Our engine has one way to split each kind of model: experts, or a dense model's feed-forward parts, in RAM, all else on the
    // card. Whole layers on the processor and context memory copied over each step were the old engine's ("layers" of older
    // pages and saved settings: automatic).
    in.split_mode = "auto";
    in.live_wanted = opt.live_hot || std::getenv("TIERLM_LIVE_EXPERTS");
    in.hot_even = !(std::getenv("TIERLM_HOT_EVEN") && std::getenv("TIERLM_HOT_EVEN")[0] == '0');
    in.embd_vram = std::getenv("TIERLM_EMBD_VRAM") != nullptr;
    { const char* e = std::getenv("TIERLM_TABLE_PIN"); in.table_pin = !(e && !std::strcmp(e, "0")) && !std::getenv("TIERLM_PIN_WEIGHTS"); }
    in.mtp_vram_first = !(std::getenv("TIERLM_MTP_VRAM") && !std::strcmp(std::getenv("TIERLM_MTP_VRAM"), "0"));
    { const char* e = std::getenv("TIERLM_KV_RAM"); in.kv_ram_env = e && !std::strcmp(e, "1"); }
    { const char* e = std::getenv("TIERLM_KV_LAYERS_RAM"); in.kv_layers_ram = m->gpus_.empty() || std::strncmp(tmem::queue_name(m->gpus_[0]), "CUDA", 4) ? 0 : e ? std::atoi(e) :
        opt.kv_split == 0 || opt.kv_split == 2 || (opt.kv_split < 0 && opt.split_mode == "experts") ? -2 : -1; }   // (AMD: its kernels haven't read RAM yet)
    in.kv_split_env = 0;
    in.kv_split_opt = opt.kv_split;
    in.kv_split_card = kv_split_cuda;
    if (const char* le = std::getenv("TIERLM_LINK_GBS")) { in.link_set = true; in.link_gbs = std::atof(le); }
    in.ram_budget_mb = opt.ram_budget_mb;
    in.ram_keep_mb = opt.ram_keep_mb;
    in.ssd = opt.ssd;
    if (const char* e = std::getenv("TIERLM_SSD_LAYERS")) in.ssd_layers_forced = std::atoi(e);
    { const char* off_env = std::getenv("TIERLM_SSD"); in.ssd_off = off_env && std::string(off_env) == "0"; }   // TIERLM_SSD=0: never (tests)
    in.cold_forced = std::getenv("TIERLM_COLD_MAPPED") ? std::atoi(std::getenv("TIERLM_COLD_MAPPED")) : -1;   // tests
    if (const char* e = std::getenv("TIERLM_TEST_RAM_FREE_MB")) { in.test_ram_free_set = true; in.test_ram_free_mb = std::atoll(e); }
    // the model: sizes of every weight and of each layer's context memory
    E = hp.n_expert;
    in.n_layer = hp.n_layer; in.n_expert = hp.n_expert; in.n_expert_used = hp.n_expert_used; in.nl_all = nl_all;
    in.d4_hash = hp.d4_hash; in.moe = hp.is_moe(); in.mamba = hp.mamba; in.n_expert_l = hp.n_expert_l; in.dsv4 = hp.dsv4; in.kv_plain = kv_plain;
    {
        const bool was = kv_ram_all;
        kv_ram_all = true;                                         // (kv_part: the keys and values, were they in RAM)
        for (int il = 0; il < nl_all; ++il) { in.layer_mem.push_back(layer_mem(il)); in.kv_bytes.push_back(kv_part(il)); }
        kv_ram_all = was;
    }
    if (const char* e = std::getenv("TIERLM_EXPERT_USAGE"); e && opt.expert_usage.empty() && hp.is_moe()) {
        uint32_t x = (uint32_t)std::strtoul(e, nullptr, 10) * 2654435761u + 1;
        usage_env.resize((size_t)hp.n_layer * E);
        for (auto& u : usage_env) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; u = (float)(x % 1000) * (x % 3 == 0 ? 0.0f : 1.0f); }
    }
    in.usage = usage;
    // Layers a word runs several times (Inkling 2: 6 to 17, three times): their experts into VRAM first, to the drive last. TIERLM_LOOP_FIRST=0: by number
    if (const char* e = std::getenv("TIERLM_LOOP_FIRST"); hp.looped() && !(e && !std::strcmp(e, "0"))) { in.loop_lo = hp.loop_lo; in.loop_hi = hp.loop_hi; in.loop_passes = hp.loop_passes; }
    std::vector<Tensor*> ts;                                  // place::Input::tensors, in the weight context's order
    {
        std::map<const Tensor*, const Source*> src_of;
        for (const Source& s : sources) src_of[s.t] = &s;
        for (Tensor* t : m->wt_) {
            place::Tensor pt;
            pt.name = tmem::name(t);
            if (gpu_buft) pt.gpu_bytes = tmem::pad(tmem::kind_bytes(gpu_buft, t), tmem::kind_align(gpu_buft));
            pt.cpu_bytes = tmem::kind_bytes(cpu_buft, t);
            pt.nbytes = tmem::bytes(t);
            pt.ne2 = t->ne[2];
            pt.nb2 = t->nb[2];
            pt.skip = skip_load.count(t) > 0;
            auto it = src_of.find(t);
            pt.in_file = it != src_of.end();
            pt.aligned32 = pt.in_file && it->second->offset % 32 == 0;
            pt.bf16_conv = bf16_conv.count(t) > 0;
            in.tensors.push_back(pt);
            ts.push_back(t);
        }
    }
    hp.expert_bias = m->wt_.find("blk.0.ffn_down_exps.bias") != nullptr;
    live = place::live_experts(in);
    // (0.9.13) VRAM lent to experts (see Model::lend_): live layers on one CUDA card with virtual memory management
    {
        const char* le = std::getenv("TIERLM_LEND_VRAM");
        const bool want = le ? std::strcmp(le, "0") != 0 : opt.lend_vram;
        m->tlm_v2_ = m->tlm_on_ = true;
        // (the engine reads any expert from the file into a RAM pool: with too little RAM for a split model, its RAM then
        // holds the experts of every layer used last, not all of some layers'; TIERLM_COLD_ALL=0: off, for Qwen4's
        // family alone TIERLM_Q4X_POOL=0.)
        auto off = [](const char* k) { const char* e = std::getenv(k); return e && !std::strcmp(e, "0"); };
        const bool q4 = ((hp.arch == "qwen4exp" && hp.hc) || ((hp.arch == "qwen35moe" || hp.arch == "qwen3next") && !off("TIERLM_Q35")) || hp.plain_moe() || (hp.deepseek() && !off("TIERLM_DS")) || hp.dsv4 || hp.mamba || (hp.ink && !off("TIERLM_INK")) || (hp.gptoss() && !off("TIERLM_GPO")) || (hp.gemma4 && hp.is_moe() && !off("TIERLM_G4"))) && G == 1 && Model::own_conns(hp.arch, opt.parallel) && (m->kv_t_ == NT_F16 || !off("TIERLM_Q4X_KV")) &&
                        cuda_like(tmem::queue_name(m->gpus_[0])) && !off("TIERLM_Q4X_POOL") && !off("TIERLM_Q4X_RAMX");
        pool_ok = m->tlm_on_ && m->tlm_v2_ && (hp.nemochonk || q4) && !off("TIERLM_COLD_ALL");
        in.dense_ffn = m->tlm_on_ && m->tlm_v2_ && (hp.arch == "qwen35" || hp.sensenova || hp.plain_tf() || (hp.gemma && !hp.is_moe() && !off("TIERLM_G4"))) && G == 1 && Model::own_conns(hp.arch, opt.parallel) && cuda_like(tmem::queue_name(m->gpus_[0])) &&
                       !off("TIERLM_Q35") && !off("TIERLM_FFN_RAM");   // (TIERLM_FFN_RAM=0: whole layers in RAM, as before)
        in.kv_row = hp.deepseek() && m->tlm_on_ && m->tlm_v2_ && opt.parallel <= 1;
        in.cold_all = pool_ok;
        in.cold_when_short = (pool_ok && q4) || opt.ram_short;
        // (Nemotron 3 Ultra: 27.7 GB besides its experts leaves a 32 GB card room for 84 of 24,576, in 4 of its 48 expert layers; the other 44 were left to
        // Windows' file cache, which took the PC's last RAM. TIERLM_POOL_WHOLE=0: as before)
        in.pool_whole = pool_ok && hp.mamba && G == 1 && !off("TIERLM_POOL_WHOLE");
        if (live && want && G == 1 && cuda_like(tmem::queue_name(m->gpus_[0]))) {
            const CardMem cm = card_mem(m->gpus_[0]);
            lend_alloc = cm.alloc; lend_dev = cm.dev; lend_gran = cm.granule;
            m->lend_commit_ = cm.commit;
            m->lend_decommit_ = cm.decommit;
            if (!lend_gran) std::fprintf(stderr, "VRAM lent to experts: not available on this card's engine (no virtual memory management)\n");
        }
    }
    in.lend_gran = lend_gran;
    if (m->prompt_lend_ && !lend_gran) { m->prompt_lend_ = false; if (opt.vram_reserve_mb <= 0) in.vram_reserve_mb += reader_mb; auto_mb += reader_mb; }
    // plan
    double link_measured = -1;
    std::vector<std::string> said;
    const char* record = std::getenv("TIERLM_PLACEMENT_RECORD");
    place::Io io;
    io.measure_link = [&] { link_measured = link_gbs(m->gpus_[0]); return link_measured; };
    io.say = [&](const std::string& s) { std::fputs(s.c_str(), stderr); if (record) said.push_back(s); };
    // Context memory that grows, for a model whose weights all fit the card (see Model::kv_solo_): planned with room for
    // the first kv_solo_ rows only. Taken when that puts every layer on the card; else the plan is as before. (One CUDA
    // card, one conversation, no lent experts. With "lend_vram" off or TIERLM_KV_GROW=0: not done.)
    bool planned = false;
    // (the plan's input with room for `rows` rows of context memory; why a plan made from it doesn't do, or "")
    auto grown = [&](const place::Input& from, int rows, size_t gr) {
        place::Input small = from;
        for (int il = 0; il < nl_all; ++il) {
            if (hp.is_recurrent(il)) continue;
            small.layer_mem[il] = (uint64_t)((double)from.layer_mem[il] * rows / m->max_ctx_) + 3 * gr;
            small.kv_bytes[il] = (uint64_t)((double)from.kv_bytes[il] * rows / m->max_ctx_);
        }
        return small;
    };
    auto grown_why = [&](const place::Plan& p) {
        // (the model's own layers: a draft block that isn't loaded has a place in these lists too)
        std::string why = !p.hot.empty() ? "experts split" : p.kv_stream || p.kv_ram_all ? "context memory in RAM"
                        : !p.on_ssd.empty() ? "weights on the drive" : "";
        for (int il = 0; il < hp.n_layer && why.empty(); ++il)
            if (!p.kv_gpu[il]) why = "layer " + std::to_string(il) + "'s context memory not on the card";
        for (int i : p.on_cpu) {
            if (!why.empty() || i >= (int)in.tensors.size() || in.tensors[i].skip) continue;
            const std::string& n = in.tensors[i].name;
            if (n.find("_exps.weight") != std::string::npos || n.find("attn") != std::string::npos) why = n + " in RAM";
        }
        return why;
    };
    // Prompts in larger pieces (see prompt_piece_): the largest that leaves the model where it is with 2,048. One that would push experts to RAM or context
    // memory off the card isn't worth it: the next smaller one
    if (const int most = m->prompt_piece_want(opt.batch); most > 0) {
        const int base_mb = auto_mb - (m->prompt_lend_ ? 0 : reader_mb);
        const char* ge = std::getenv("TIERLM_KV_GROW"), * se = std::getenv("TIERLM_KV_GROW_ROWS");
        const int rows = se ? std::max(8192, std::atoi(se)) : 65536;
        const size_t gr = cuda_like(tmem::queue_name(m->gpus_[0])) ? card_mem(m->gpus_[0]).granule : 0;
        const bool grows = !live && !lend_gran && opt.lend_vram && !(ge && !std::strcmp(ge, "0")) && G == 1 && opt.parallel <= 1 && m->swa_R_ == 0 && m->max_ctx_ > rows && gr > 0;
        place::Io quiet = io;
        quiet.say = [](const std::string&) {};
        quiet.measure_link = [&] { return link_measured > 0 ? link_measured : io.measure_link(); };
        auto need = [&](int piece) { m->prompt_piece_ = piece; return m->prompt_room_want() + 128; };
        // 0: all in VRAM with context memory that grows, 1: all in VRAM, 2: experts split, 3: the model's own memories don't fit
        auto where = [&](int mb) {
            place::Input t = in;
            t.vram_reserve_mb = base_mb + mb;
            if (grows && grown_why(place::plan_placement(grown(t, rows, gr), quiet)).empty()) return 0;
            const place::Plan p = place::plan_placement(t, quiet);
            bool split = !p.hot.empty(), on = true;
            for (int i : p.on_cpu) split = split || p.items[i].name.find("_exps.") != std::string::npos;
            for (int il = 0; il < hp.n_layer; ++il) on = on && p.kv_gpu[il];
            return !on ? 3 : split ? 2 : 1;
        };
        int piece = 0;
        if (reader_mb > 0 && !(m->prompt_most_ > 0 && m->prompt_most_ < 2048)) {      // (a small card that keeps the reader for good reads fewer at once)
            const int now = where(reader_mb);
            for (int n = most; n > 2048 && now < 3 && !piece; n /= 2) {
                const int mb = need(n);
                if (where(mb) <= now) piece = n;
                else std::fprintf(stderr, "engine: no room to read prompts %d tokens at once (%d MB): %d\n", n, mb, n / 2);
            }
        }
        if (!piece) std::fprintf(stderr, "engine: prompts are read %d tokens at once at most, not %d (TIERLM_Q4X_PREFILL_PIECE)\n", m->prompt_most_ > 0 ? m->prompt_most_ : 2048, most);
        m->prompt_piece_ = piece;
        if (piece) {
            const int was = reader_mb;
            reader_mb = need(piece);
            if (!m->prompt_lend_) {
                auto_mb += reader_mb - was;
                if (opt.vram_reserve_mb <= 0) in.vram_reserve_mb = auto_mb;
            }
            std::fprintf(stderr, "engine: prompts are read %d tokens at once at most (about %d MB for it)\n", piece, reader_mb);
        }
    }
    {
        const char* ge = std::getenv("TIERLM_KV_GROW");
        const char* se = std::getenv("TIERLM_KV_GROW_ROWS");
        const int rows = se ? std::max(8192, std::atoi(se)) : 65536;
        if (!live && !lend_gran && opt.lend_vram && !(ge && !std::strcmp(ge, "0")) && G == 1 && (!hp.mla || hp.deepseek()) && !hp.ink && opt.parallel <= 1 && !hp.dsv4 &&
            m->swa_R_ == 0 && m->max_ctx_ > rows && cuda_like(tmem::queue_name(m->gpus_[0]))) {
            const CardMem cm = card_mem(m->gpus_[0]);
            const size_t gr = cm.granule;
            if (!gr) std::fprintf(stderr, "context memory: all of it kept at load (this card's engine has no virtual memory management)\n");
            if (gr) {
                plan = place::plan_placement(grown(in, rows, gr), io);
                const std::string why = grown_why(plan);
                const bool all = why.empty();
                if (!all) std::fprintf(stderr, "context memory: all of it kept at load (%s with room for %d tokens)\n", why.c_str(), rows);
                if (all) { planned = true; m->kv_solo_ = rows; m->lend_commit_ = cm.commit; m->lend_gran_ = gr; }
            }
        }
    }
    if (!planned) plan = place::plan_placement(in, io);
    if (!planned && reader_mb > 0) {
        // Lent between prompts: room for the reader is kept at load where it fits, and lent experts use it meanwhile. Where it doesn't (8 GB, 128K, f16), less
        // is kept, down to none: a prompt then takes it from what the conversation's context memory hasn't reached yet
        place::Io quiet = io;
        quiet.say = [](const std::string&) {};
        quiet.measure_link = [&] { return link_measured > 0 ? link_measured : io.measure_link(); };
        if (m->prompt_lend_) {
            int kept = -1;
            bool fits = false;
            // Only a layer with experts in VRAM can take lent ones: as much is kept as costs no layer its experts. (Kept whole, or three quarters, it left 37 of
            // 40 without with NVFP4 on 8 GB, and replies 30% slower; a quarter of the layers without: still 12%, and prompts no faster, Dec 28. What fixed
            // experts take is never given back, so a long chat's prompts may be read 16 tokens at a time sooner)
            auto bare = [&](const place::Plan& p) {
                std::set<int> l;
                for (const auto* where : {&p.on_cpu, &p.on_ssd}) for (int i : *where) {
                    const std::string& n = p.items[i].name;
                    if (n.rfind("blk.", 0) != 0 || n.find("_exps.") == std::string::npos) continue;
                    const int il = std::atoi(n.c_str() + 4);
                    if (il >= (int)p.hot_ids.size() || p.hot_ids[il].empty()) l.insert(il);
                }
                return (int)l.size();
            };
            int most_bare = INT_MAX;
            if (in.hot_even) {
                int least = INT_MAX;
                for (int q = 0; q <= 4; ++q) {
                    place::Input t = in;
                    t.vram_reserve_mb = auto_mb + reader_mb * q / 4;
                    const place::Plan p = place::plan_placement(t, quiet);
                    bool on = true;
                    for (int il = 0; il < hp.n_layer; ++il) on = on && p.kv_gpu[il];
                    if (on) least = std::min(least, bare(p));
                }
                if (least != INT_MAX) most_bare = least;
            }
            for (int q = 4; q >= 0 && kept < 0; --q) {
                place::Input t = in;
                t.vram_reserve_mb = auto_mb + reader_mb * q / 4;
                const place::Plan p = place::plan_placement(t, quiet);
                bool split = false, ram = false, on = true;
                for (const place::Item& x : p.items) split = split || x.kind == place::kHot;
                for (int i : p.on_cpu) ram = ram || p.items[i].name.find("_exps.") != std::string::npos;
                for (int il = 0; il < hp.n_layer; ++il) on = on && p.kv_gpu[il];
                if (!split && !ram) { fits = true; break; }                         // (it all fits: nothing to lend to)
                if (split && on && bare(p) <= most_bare) kept = reader_mb * q / 4;
            }
            if (kept < 0) {
                m->prompt_lend_ = false;
                if (!fits && fit_most) { m->prompt_most_ = fit_most; m->prompt_piece_ = 0; reader_mb = m->prompt_room_want() + 128; }
                auto_mb += reader_mb;
            }
            else { m->prompt_kept_mb_ = kept; auto_mb += kept; }
            if (opt.vram_reserve_mb <= 0) { in.vram_reserve_mb = auto_mb; plan = place::plan_placement(in, io); }
        }
        // room kept for the reader that puts the model's own memories off the card (8 GB, 128K, f16: the load was refused): without the reader
        auto off = [&](const place::Plan& p) { for (int il = 0; il < hp.n_layer; ++il) if (!p.kv_gpu[il]) return true; return false; };
        if (!m->prompt_lend_) {
            place::Input with = in, less = in;                     // (with a noted reserve: judged by the one worked out, so every load decides the same)
            with.vram_reserve_mb = auto_mb; less.vram_reserve_mb = auto_mb - reader_mb;
            if (off(opt.vram_reserve_mb > 0 ? place::plan_placement(with, quiet) : plan) && !off(place::plan_placement(less, quiet))) {
                if (opt.vram_reserve_mb <= 0) { in = less; plan = place::plan_placement(in, io); }
                m->prompt_none_ = true;
                std::fprintf(stderr, "engine: prompts are read 16 tokens at a time (this card has no room to read them at once with this much context)\n");
            }
        }
    }
    // plan_kept: more kept free than worked out here (a load before this one noted it), and the model's own memories don't fit beside it: the
    // worked-out amount, when they fit with that. (The engine can't run them off the card.)
    if (!planned && note_by_kv() && opt.vram_reserve_mb > 0 && auto_mb > 0 && in.vram_reserve_mb > auto_mb) {
        auto away = [&](const place::Plan& p) { for (int il = 0; il < hp.n_layer; ++il) if (!p.kv_gpu[il]) return true; return false; };
        place::Io quiet = io;
        quiet.say = [](const std::string&) {};
        place::Input less = in;
        less.vram_reserve_mb = auto_mb;
        if (!plan.by_layer && away(plan) && !away(place::plan_placement(less, quiet))) {
            std::fprintf(stderr, "VRAM: keeping %d MB free, not the %d MB noted by an earlier load: the context memory needs the room\n", auto_mb, in.vram_reserve_mb);
            in = less;
            plan = place::plan_placement(in, io);
        }
    }
    // Context memory stays on the card (Chad's rule): settings whose context memory can't fit there are refused here, before any weight is
    // read, with the ones that fit. Not when a short context wouldn't fit either: then it isn't the context. TIERLM_CTX_CARD=0: as before
    if (const char* e = std::getenv("TIERLM_CTX_CARD"); G >= 1 && !in.kv_ram_env && !(e && !std::strcmp(e, "0"))) {
        place::Io quiet = io;
        quiet.say = [](const std::string&) {};
        quiet.measure_link = [&] { return link_measured > 0 ? link_measured : io.measure_link(); };
        auto is_short = [&](const place::Plan& p) {
            bool away = p.ctx_short;
            for (int il = 0; il < hp.n_layer; ++il) away = away || !p.kv_gpu[il];
            return away;
        };
        if (is_short(planned ? place::plan_placement(in, quiet) : plan)) {
            const uint64_t big = in.kv_bytes.empty() ? 0 : *std::max_element(in.kv_bytes.begin(), in.kv_bytes.end());
            const double bits = m->kv_t_ == NT_F32 ? 2 : m->kv_t_ == NT_Q8_0 ? 34 / 64.0 : m->kv_t_ == NT_Q5_0 ? 22 / 64.0 : m->kv_t_ == NT_Q4_0 ? 18 / 64.0 : 1;
            // the same load with another precision and length (a sliding window's ring doesn't change with the length)
            // (named to the user with 256 MB to spare: another precision's working memory differs a little)
            auto fits = [&](double b, int rows, int spare = 256) {
                place::Input t = in;
                if (t.vram_reserve_mb > 0) t.vram_reserve_mb += spare;
                for (int il = 0; il < nl_all; ++il) {
                    const double len = m->swa_R_ > 0 && in.kv_bytes[il] < big ? 1.0 : (double)rows / m->max_ctx_;
                    const uint64_t kv = (uint64_t)((double)in.kv_bytes[il] * b / bits * len);
                    t.layer_mem[il] = in.layer_mem[il] - std::min(in.layer_mem[il], in.kv_bytes[il]) + kv;
                    t.kv_bytes[il] = kv;
                }
                const place::Plan p = place::plan_placement(t, quiet);
                if (!is_short(p)) return true;
                if (p.ctx_short || m->prompt_lend_ || reader_mb <= 0 || in.vram_reserve_mb <= reader_mb) return false;   // (as above: without the prompt reader's room)
                t.vram_reserve_mb -= reader_mb;
                return t.vram_reserve_mb >= auto_mb - reader_mb && !is_short(place::plan_placement(t, quiet));
            };
            const int conns = std::max(1, opt.parallel);
            if (fits(bits, std::min(m->max_ctx_, 4096), 0)) {
                const bool packs = hp.head_dim % 32 == 0;
                struct Kind { const char* name; double b; };
                std::string same, shorter, now = m->kv_t_ == NT_F32 ? "32-bit" : bits == 1 ? "16-bit" : m->kv_t_ == NT_Q8_0 ? "8-bit" : m->kv_t_ == NT_Q5_0 ? "5-bit" : "4-bit";
                auto tok = [](int n) { return n % 1024 == 0 ? std::to_string(n / 1024) + "K" : std::to_string(n); };
                for (const Kind& k : {Kind{"16-bit", 1}, Kind{"8-bit", 34 / 64.0}, Kind{"5-bit", 22 / 64.0}, Kind{"4-bit", 18 / 64.0}})
                    if (k.b < bits && (k.b == 1 || packs) && same.empty() && fits(k.b, m->max_ctx_)) same = k.name;
                auto longest = [&](double b) {
                    for (int per : {262144, 196608, 131072, 98304, 65536, 49152, 32768, 24576, 16384, 8192, 4096})
                        if ((int64_t)per * conns < m->max_ctx_ && fits(b, per * conns)) return per;
                    return 0;
                };
                const int most = longest(bits);
                if (most) shorter = tok(most);
                // (no precision fits the whole length: how far 8-bit goes, when that is further)
                if (const int far8 = same.empty() && packs && bits > 34 / 64.0 ? longest(34 / 64.0) : 0; far8 > most)
                    shorter = "8-bit at " + tok(far8) + (most ? ", or " + now + " at " + shorter : "");
                else if (most) shorter = now + " at " + shorter;
                uint64_t need = 0;
                for (uint64_t b : in.kv_bytes) need += b;
                char gb[32];
                std::snprintf(gb, sizeof gb, "%.1f GB", need / 1e9);
                std::string s = now + " context memory at " + tok(m->max_ctx_ / conns) + " tokens" + (conns > 1 ? " with " + std::to_string(conns) + " connections" : "") +
                                " is not available " + (opt.vram_budget_mb > 0 && !in.gpus.empty() && ((uint64_t)opt.vram_budget_mb << 20) < in.gpus[0].total ? "under your VRAM limit" : "on this card") + ": it takes " + gb + " and can't fit there. In RAM it would slow this model down drastically.";
                if (!same.empty()) s += " What fits: " + same + " at " + tok(m->max_ctx_ / conns) + (shorter.empty() ? "." : ", or " + shorter + ".");
                else if (!shorter.empty()) s += " What fits: " + shorter + ".";
                throw std::runtime_error(s);
            }
        }
    }
    if (record) {                                                  // recorded inputs (rebuild/loader/tests/placement_replay)
        std::ofstream f(std::filesystem::u8path(record), std::ios::app);
        f.precision(17);                                           // (the replay plans with this link speed: all its digits)
        f << place::write_input(in) << "link " << link_measured << "\n";
        for (const std::string& s : said) f << "say " << s.substr(0, s.size() - (!s.empty() && s.back() == '\n')) << "\n";
        f << place::write_plan(plan);
    }
    // ---- carry the plan out: the hot-expert split's tensors made in the plan's order, the weights' lists, the layers ----
    ts.resize(plan.items.size(), nullptr);
    for (size_t i = in.tensors.size(); i < plan.items.size(); ++i) {
        const place::Item& x = plan.items[i];
        Tensor* src = x.of >= 0 ? ts[x.of] : nullptr;
        Tensor* t = nullptr;
        switch (x.kind) {
            case place::kBiasCopy: t = m->wt_.add(x.name, src->type, 4, src->ne); break;
            case place::kHot: case place::kCold: t = m->wt_.add(x.name, src->type, src->ne[0], src->ne[1], x.experts); break;
            case place::kMapHot: case place::kMapCold: case place::kMapHotG: t = m->wt_.add(x.name, NT_I32, 1, E); break;
            case place::kMask: case place::kHotMaskG: t = m->wt_.add(x.name, NT_F32, 1, E); break;
            case place::kHotBiasG: t = m->wt_.add(x.name, NT_F32, E, 1); break;
            default: throw std::runtime_error("placement: unknown item");
        }
        ts[i] = t;
        // (the plan counted the RAM these take as the CPU buffer type does: check it)
        if (x.kind != place::kHot && x.kind != place::kBiasCopy && tmem::kind_bytes(cpu_buft, t) != x.cpu_bytes)
            std::fprintf(stderr, "placement: %s takes %zu bytes of RAM, not the %llu planned\n", x.name.c_str(),
                         tmem::kind_bytes(cpu_buft, t), (unsigned long long)x.cpu_bytes);
    }
    for (const place::HotLayer& h : plan.hot) {
        HotLayer& hl = hot_layers[h.layer];
        hl.ids = h.ids;
        for (const place::HotPart& sp : h.parts) hl.parts.push_back({ts[sp.orig], ts[sp.hot], ts[sp.cold]});
        for (const auto& [o, c] : h.bias) hl.bias.push_back({ts[o], ts[c]});
        hl.map_hot = ts[h.map_hot]; hl.map_cold = ts[h.map_cold]; hl.mask = ts[h.mask];
        hl.map_hot_g = ts[h.map_hot_g]; hl.hot_bias_g = ts[h.hot_bias_g]; hl.hot_mask_g = ts[h.hot_mask_g];
        hl.cold_mapped = h.cold_mapped;
    }
    on_dev = std::vector<std::vector<Tensor*>>(G);
    for (int d = 0; d < G; ++d)
        for (int i : plan.on_dev[d]) {
            Tensor* t = ts[i];
            if (plan.items[i].kind == place::kHot && lend_gran && tmem::kind_bytes(gpu_buft, t) <= tmem::bytes(t) + 4096)   // (a little more: see LendPart::pad)
                lend_th.push_back({plan.items[i].layer, t});
            else on_dev[d].push_back(t);
        }
    for (int i : plan.on_cpu) on_cpu.push_back(ts[i]);
    for (int i : plan.on_ssd) on_ssd.push_back(ts[i]);
    for (int i : plan.cold_inplace) cold_inplace.push_back(ts[i]);
    use_hot = plan.use_hot;
    hot_ids = plan.hot_ids;
    kv_gpu = plan.kv_gpu;
    kv_ram_all = plan.kv_ram_all;
    m->place_.mode = plan.by_layer ? "layers" : "experts";
    if (plan.vram_reserve_mb >= 0) m->place_.vram_reserve_mb = plan.vram_reserve_mb;
    m->place_.kv_gpu_layers += plan.kv_gpu_layers;
    m->place_.kv_on_gpu = plan.kv_on_gpu;
    m->layer_kv_gpu_ = kv_gpu;
    m->kv_layers_out_ = plan.kv_layers_out;
    m->layer_dev_ = plan.ldev;
    m->kv_ram_ = plan.kv_ram;
    if (plan.kv_stream) { m->kv_stream_ = true; m->kv_streamed_bytes_ = plan.kv_streamed; }
    if (plan.why_set) m->kv_split_why_ = plan.kv_split_why;
}

// ---- the SSD tier: what goes to the drive (decided in place::plan_placement) ----
void Model::LoadState::sec_ssd() {
    m->place_.pool_whole = plan.pool_whole;
    if (plan.ssd_planned) m->place_.ssd_layers = plan.ssd_layers;
    if (plan.ssd_ngram) m->place_.ssd_ngram = true;
    m->place_.cold_mapped_layers += plan.cold_mapped_layers;
    if (plan.ram_set) {
        m->place_.ram_need = plan.ram_need;
        m->place_.ram_free = plan.ram_free;
    }
}

// ---- buffers: VRAM, pinned RAM, CPU repack, SSD files, cold experts mapped in place ----
void Model::LoadState::sec_alloc() {
    auto alloc = [&](tmem::Kind buft, std::vector<Tensor*>& ts, uint64_t& bytes) {
        if (ts.empty()) return;
        Mem* b = tmem::place_all(buft, ts.data(), (int)ts.size());
        if (!b) throw std::runtime_error(std::string("not enough memory for the weights in ") + tmem::kind_name(buft));
        bytes += tmem::place_size(b);
        m->wbufs_.push_back(b);
    };
    // The weights in RAM in pinned (page-locked) memory, so experts go to the card at full PCIe speed. Only with room to spare: pinned memory
    // can't be paged out, and Windows needs what's left. (kind_alloc falls back to ordinary memory.) TIERLM_PIN_WEIGHTS=0: never, =1: always.
    tmem::Kind pin_buft = nullptr;
    {
        const char* e = std::getenv("TIERLM_PIN_WEIGHTS");
        Device* gd = tmem::queue_device(m->gpus_[0]);
        const bool room = m->place_.ram_free >= m->place_.ram_need + place::kPinRoom;
        if (e ? std::strcmp(e, "0") != 0 : room && !on_cpu.empty() && !m->integrated_gpu()) pin_buft = tmem::dev_host_kind(gd);
    }
    // Room in Windows' promise for all of a model that spills, before any of it is taken (see promise)
    unsigned long long host = 0;
    for (const Tensor* t : on_cpu) host += tmem::bytes(t);
    if (host > (4ull << 30) && !m->integrated_gpu()) {
        unsigned long long card = 0;
        for (auto* q : m->gpus_) { size_t fr = 0, all = 0; tmem::dev_memory(tmem::queue_device(q), &fr, &all); card += opt.vram_budget_mb > 0 ? std::min(fr, (size_t)opt.vram_budget_mb << 20) : fr; }
        promise(host + card + (4ull << 30), "the weights in RAM, and the card");
    }
    {
        m->place_.gpus.resize(G);
        for (int d = 0; d < G; ++d) {
            m->place_.gpus[d].name = tmem::dev_name(tmem::queue_device(m->gpus_[d]));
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
            const tmem::Kind lend_buft = tmem::queue_kind(m->gpus_[0]);
            for (const LendTh& lt : lend_th) {
                const size_t per = lt.hot->nb[2], own = tmem::bytes(lt.hot), cap = (size_t)(E - (lt.hot->ne[2] - 1)) * per;
                va += up(own + cap + tmem::kind_bytes(lend_buft, lt.hot) - own) + g;
            }
            m->lend_buf_ = lend_alloc(lend_dev, va);
            if (!m->lend_buf_) throw std::runtime_error("not enough memory for the weights in CUDA (the lent region's address range)");
            char* base = (char*)tmem::place_base(m->lend_buf_);
            m->lend_t_.room(lend_th.size() + 8);
            size_t cursor = 0, mapped = 0;
            for (const LendTh& lt : lend_th) {
                Tensor* th = lt.hot;
                const int H = (int)th->ne[2] - 1;
                const size_t per = th->nb[2], own = tmem::bytes(th), cap = (size_t)(E - H) * per, pad = tmem::kind_bytes(lend_buft, th) - own;
                const size_t perm_end = up(cursor + own + pad);
                if (!m->lend_commit_(m->lend_buf_, cursor, perm_end - cursor))
                    throw std::runtime_error("not enough memory for the weights in CUDA (the lent region)");
                mapped += perm_end - cursor;
                th->buffer = m->lend_buf_;
                th->data = base + cursor;
                Tensor* v = m->lend_t_.add((std::string(tmem::name(th)) + ".lend").substr(0, kMaxTensorName - 1), th->type, th->ne[0], th->ne[1], th->ne[2] + (E - H));
                v->buffer = m->lend_buf_;
                v->data = th->data;
                LendPart lp2;
                lp2.view = v; lp2.at = cursor + own; lp2.per = per; lp2.pad = pad; lp2.perm = perm_end - (cursor + own); lp2.mapped = lp2.perm; lp2.cap = cap;
                lend_info[th] = lp2;
                cursor = up(cursor + own + cap + pad);
            }
            m->place_.gpus[0].weights += mapped;
            m->place_.gpu_weights += mapped;
            m->lend_gran_ = g;
            std::fprintf(stderr, "VRAM lent to experts: %zu VRAM parts in a %.1f GB address range, %.2f GB of it mapped now\n",
                         lend_th.size(), va / 1e9, mapped / 1e9);
        }
        if (pin_buft &&
            promise(host + (1ull << 30), "pinning the weights in RAM") < host + (1ull << 30)) {
            std::fprintf(stderr, "RAM: %.1f GB of weights in ordinary memory (Windows can't promise that much to be pinned)\n", host / 1e9);
            pin_buft = nullptr;
        }
        // TIERLM_PIN_PARTS=1: where the weights in RAM can't all be page-locked (too little RAM would be left to Windows, or Windows refuses
        // the one request), the experts in RAM are locked a layer at a time, each layer its own piece, until what must be left to Windows
        // is reached or a request is refused; the other layers stay in ordinary RAM, and a prompt's copies of them go through page-locked
        // buffers (TIERLM_Q4X_PREFILL_STAGE). Off: all or nothing, as before. TIERLM_PIN_ROOM_MB (tests): what is left, instead of kPinRoom.
        // What one program can page-lock here: Windows gave the 5080 PC's 31 GB no more than half of it (15.6 GB of experts, then a refusal, and
        // nothing after that for the engine's own buffers, so prompts were read 16 tokens at a time). So: half the PC's RAM, less what is locked
        // already and what the engine will ask for (2 GB; TIERLM_PIN_SPARE_MB).
        auto pin_spare = [] { const char* e = std::getenv("TIERLM_PIN_SPARE_MB"); return (unsigned long long)(e ? std::max(0, std::atoi(e)) : 2048) << 20; };
        auto pin_cap = [&](unsigned long long have) -> unsigned long long {
            unsigned long long total = 0, avail = 0;
            if (!ram_now(total, avail)) return 0;
            return total / 2 > have + pin_spare() ? total / 2 - have - pin_spare() : 0;
        };
        const bool pin_parts = [&] {
            const char* e = std::getenv("TIERLM_PIN_PARTS"), * w = std::getenv("TIERLM_PIN_WEIGHTS");
            return !(e && e[0] == '0') && !(w && !std::strcmp(w, "0")) && !m->integrated_gpu();   // (the fixed RAM experts: on unless 0; a RAM pool only when asked, below)
        }();
        auto need_of = [&](tmem::Kind k, const std::vector<Tensor*>& ts) {
            size_t need = 0;
            for (const Tensor* t : ts) if (!t->data && !t->view_src) need += tmem::pad(tmem::kind_bytes(k, t), tmem::kind_align(k));
            return need;
        };
        auto lock_all = [&](tmem::Kind k, std::vector<Tensor*>& ts) -> Mem* {     // one page-locked piece for these, or null (nothing is placed then)
            Mem* b = tmem::kind_alloc_locked(k, need_of(k, ts));
            if (!b) return nullptr;
            tmem::fill_place(b, ts.data(), (int)ts.size());
            m->place_.cpu_weights += tmem::place_size(b);
            m->place_.pinned_weights += tmem::place_size(b);
            m->wbufs_.push_back(b);
            return b;
        };
        if (pin_buft && pin_parts && !on_cpu.empty()) {         // (the one request, without ordinary RAM in its place when it is refused)
            if (lock_all(pin_buft, on_cpu)) {
                std::fprintf(stderr, "RAM: %.1f GB of weights pinned\n", m->place_.pinned_weights / 1e9);
                on_cpu.clear();
            } else std::fprintf(stderr, "RAM: %.1f GB of weights can't be page-locked in one request: the experts are asked for a layer at a time\n", host / 1e9);
            pin_buft = nullptr;
        }
        if (pin_parts && !on_cpu.empty())
            if (tmem::Kind pk = tmem::dev_host_kind(tmem::queue_device(m->gpus_[0]))) {
                std::map<int, std::vector<Tensor*>> by_layer;
                size_t all = 0;
                for (Tensor* t : on_cpu) {
                    const char* n = tmem::name(t);
                    if (t->data || t->view_src || std::strncmp(n, "blk.", 4) != 0 || !std::strstr(n, "_exps.")) continue;
                    by_layer[std::atoi(n + 4)].push_back(t);
                    all += tmem::pad(tmem::kind_bytes(pk, t), tmem::kind_align(pk));
                }
                // What Windows can have afterwards, free or by paging our ordinary RAM out, stays what the one request leaves it: kPinRoom
                const char* re = std::getenv("TIERLM_PIN_ROOM_MB"), * we = std::getenv("TIERLM_PIN_WEIGHTS");
                const unsigned long long keep = re ? (unsigned long long)std::atoll(re) << 20 : place::kPinRoom;
                const unsigned long long rest = m->place_.ram_need > host ? m->place_.ram_need - host : 0;   // (what else the plan counted: 1 GB to work in)
                unsigned long long budget = we ? ~0ull : m->place_.ram_free > rest + keep ? m->place_.ram_free - rest - keep : 0;
                unsigned long long ct = 0, ca = 0;                   // (and never more than Windows can still promise, less 1 GB)
                if (promise_on() && commit_now(ct, ca)) budget = std::min(budget, ca > (1ull << 30) ? ca - (1ull << 30) : 0);
                const unsigned long long spare = pin_spare();
                const bool capped = pin_cap(m->place_.pinned_weights) < budget;
                budget = std::min(budget, pin_cap(m->place_.pinned_weights));
                size_t locked = 0;
                int layers = 0;
                const char* why = "";
                std::vector<std::pair<int, size_t>> got;             // (layer, bytes), in the order they were locked
                for (auto& [il, ts] : by_layer) {
                    const size_t need = need_of(pk, ts);
                    if (locked + need > budget) { why = capped ? "; this PC locks no more beside the engine's own" : "; more would leave Windows too little"; break; }
                    if (!lock_all(pk, ts)) {
                        // refused: the PC is at its limit, and the engine's own page-locked memory is still to come. The last layers go back
                        why = "; Windows refused more";
                        size_t back = 0;
                        while (!got.empty() && back < spare) {
                            const int bl = got.back().first;
                            for (Tensor* t : by_layer[bl]) { t->buffer = nullptr; t->data = nullptr; }
                            Mem* b = m->wbufs_.back();
                            m->wbufs_.pop_back();
                            m->place_.cpu_weights -= tmem::place_size(b); m->place_.pinned_weights -= tmem::place_size(b);
                            tmem::place_free(b);
                            back += got.back().second; locked -= got.back().second; --layers;
                            got.pop_back();
                        }
                        break;
                    }
                    locked += need; ++layers;
                    got.push_back({il, need});
                }
                {
                    std::set<Tensor*> done;
                    for (const auto& g : got) done.insert(by_layer[g.first].begin(), by_layer[g.first].end());
                    on_cpu.erase(std::remove_if(on_cpu.begin(), on_cpu.end(), [&](Tensor* t) { return done.count(t) != 0; }), on_cpu.end());
                }
                // (views of what was just placed: the last request below would have nothing to ask for them)
                for (Tensor* t : on_cpu) if (t->view_src && !t->buffer && t->view_src->buffer) tmem::put_view(t);
                on_cpu.erase(std::remove_if(on_cpu.begin(), on_cpu.end(), [&](Tensor* t) { return t->view_src && t->buffer; }), on_cpu.end());
                if (!by_layer.empty())
                    std::fprintf(stderr, "RAM: %.1f of %.1f GB of the experts in RAM page-locked (%d of %d layers%s)%s\n", locked / 1e9, all / 1e9, layers, (int)by_layer.size(),
                                 layers < (int)by_layer.size() ? why : "", layers < (int)by_layer.size() ? "; the rest are copied through locked buffers" : "");
            }
        if (pin_buft) {                                        // (see pin_buft above)
            const size_t before = m->place_.cpu_weights;
            alloc(pin_buft, on_cpu, m->place_.cpu_weights);
            m->place_.pinned_weights = m->wbufs_.empty() || !tmem::place_is_host(m->wbufs_.back()) ||
                std::strcmp(tmem::place_name(m->wbufs_.back()), tmem::kind_name(pin_buft)) != 0 ? 0 : m->place_.cpu_weights - before;
            std::fprintf(stderr, "RAM: %.1f GB of weights %s\n", (m->place_.cpu_weights - before) / 1e9,
                         m->place_.pinned_weights ? "pinned" : "in ordinary memory (pinning failed)");
            unsigned long long ct = 0, ca = 0;
            if (!m->place_.pinned_weights && commit_now(ct, ca))
                std::fprintf(stderr, "RAM: Windows can promise %.1f GB more of %.1f after that\n", ca / 1e9, ct / 1e9);
            on_cpu.clear();
        }
        alloc(cpu_buft, on_cpu, m->place_.cpu_weights);
    }
    // The SSD tier's weights: mapped from the model's own file where it is (ssd_dir empty), or from tierlm's copy of
    // just those weights in ssd_dir (written now if it isn't there or doesn't match this model).
    ssd_set = std::set<const Tensor*>(on_ssd.begin(), on_ssd.end());
    if (!on_ssd.empty()) {
        std::map<const Tensor*, const Source*> src_of;
        for (const Source& s : sources) src_of[s.t] = &s;
        std::string ssd_dir = opt.ssd_dir;
        if (const char* e = std::getenv("TIERLM_SSD_DIR"); e && ssd_dir.empty()) ssd_dir = e;   // tests
        // (through the RAM pool: which layers these are changes with what is free at each load, and every change was a new copy. Chad's search for Ultra's
        // fastest settings wrote 285 GB before its first word)
        bool in_place = ssd_dir.empty() || plan.pool_whole;
        if (plan.pool_whole && !ssd_dir.empty()) std::fprintf(stderr, "SSD tier: read from the model's own file, not copied to %s\n", ssd_dir.c_str());
        for (Tensor* t : on_ssd) if (src_of.at(t)->offset % 32 != 0) in_place = false;   // (the kernels read aligned data)
        auto map_into = [&](const std::string& file, const std::vector<std::pair<Tensor*, size_t>>& at) {
            auto mf = std::make_unique<MappedFile>();
            mf->open(file);
            Mem* b = tmem::place_over((void*)mf->data(), mf->size());
            if (!b) throw std::runtime_error("cannot use " + file + " for the SSD tier");
            for (auto [t, off] : at) {
                if (off + tmem::bytes(t) > mf->size()) throw std::runtime_error(file + " is shorter than expected");
                tmem::put(b, t, (char*)mf->data() + off);
                m->place_.ssd_weights += tmem::bytes(t);
            }
            m->wbufs_.push_back(b);
            m->maps_.push_back(std::move(mf));
            m->place_.ssd_file = file;
        };
        {
            if (in_place) {
                std::map<int, std::vector<std::pair<Tensor*, size_t>>> by_part;
                for (Tensor* t : on_ssd) by_part[src_of.at(t)->part].push_back({t, src_of.at(t)->offset});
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
                std::vector<Tensor*> tables, layers;
                for (Tensor* t : on_ssd) (std::string(tmem::name(t)) == "per_layer_token_embd.weight" ? tables : layers).push_back(t);
                size_t want_all = 0;
                for (Tensor* t : on_ssd) want_all += tmem::bytes(t);
                bool wrote = false;
                auto use_copy = [&](const std::vector<Tensor*>& ts, bool is_tables) {
                    std::string head = "tierlm-ssd 1\nmodel " + std::filesystem::u8path(path).filename().u8string() + " " + std::to_string(model_bytes) + "\n";
                    for (Tensor* t : ts) head += std::string(tmem::name(t)) + " " + std::to_string(tmem::bytes(t)) + "\n";
                    head += "end\n";
                    uint64_t hsh = 1469598103934665603ull;                     // FNV-1a of the header: which tensors
                    for (unsigned char ch : head) { hsh ^= ch; hsh *= 1099511628211ull; }
                    char tag[24];
                    std::snprintf(tag, sizeof tag, "%08llx", (unsigned long long)(hsh & 0xffffffffull));
                    const std::string file = (std::filesystem::u8path(dir) / (stem + (is_tables ? ".tables" : std::string(".") + tag) + ".tierlm-ssd")).u8string();
                    std::vector<std::pair<Tensor*, size_t>> at;
                    size_t off = tmem::pad(head.size(), 4096);
                    for (Tensor* t : ts) { at.push_back({t, off}); off = tmem::pad(off + tmem::bytes(t), 4096); }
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
                                for (size_t left = tmem::bytes(t); left; ) {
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
    for (const auto& [l, hl] : hot_layers) {                 // (the file's tensor holds every expert: the ones in VRAM are counted there)
        if (!hl.cold_mapped) continue;
        const int out = E - (int)hl.ids.size();
        for (const HotSplit& sp : hl.parts) m->place_.file_weights += (uint64_t)sp.cold->nb[2] * out;
        m->place_.file_experts += out;
    }
    m->place_.file_rest = m->place_.file_weights;            // (less what the RAM pool takes: sec_pool)
    m->place_.file_rest_experts = m->place_.file_experts;
    m->weights_bytes_ = m->place_.gpu_weights + m->place_.cpu_weights + m->place_.ssd_weights + m->place_.file_weights;
    m->place_.layers = hp.n_layer;
    if (G) {
        std::set<const Tensor*> vram;
        for (const auto& v : on_dev) vram.insert(v.begin(), v.end());
        // per layer: every one of its weights is in VRAM (for layers without the named part: Nemotron-H's layers each
        // hold one of Mamba, attention or experts, so most have no attention norm and no experts)
        std::vector<char> layer_all(hp.n_layer, 1);
        for (Tensor* t : m->wt_) {
            int l = -1;
            if (skip_load.count(t)) continue;                                // (not loaded: packed or rearranged)
            if (std::sscanf(tmem::name(t), "blk.%d.", &l) == 1 && l >= 0 && l < hp.n_layer && !vram.count(t)) layer_all[l] = 0;
        }
        for (int i = 0; i < hp.n_layer; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            auto has = [&](const char* n) { return m->wt_.find(b + n) != nullptr; };
            auto in_vram = [&](const char* n) {
                Tensor* t = m->wt_.find(b + n);
                return t && vram.count(t) > 0;
            };
            m->place_.attn_gpu += (has("attn_norm.weight") || has("hc_attn_norm.weight"))
                                      ? in_vram("attn_norm.weight") || in_vram("hc_attn_norm.weight")   // (Flash-Next: its mixer's norm)
                                      : (bool)layer_all[i];
            const char* fn = hp.n_expert > 0 ? "ffn_down_exps.weight" : "ffn_up.weight";
            const bool f = has(fn) ? in_vram(fn) : (bool)layer_all[i];
            m->place_.ffn_gpu += f;
            m->place_.expert_layers += hp.n_expert > 0 && has(fn);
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
        std::map<const Tensor*, const Source*> src_of;
        for (const Source& s : sources) src_of[s.t] = &s;
        std::map<int, std::vector<std::pair<Tensor*, size_t>>> by_part;
        for (Tensor* t : cold_inplace) by_part[src_of.at(t)->part].push_back({t, src_of.at(t)->offset});
        {
            for (auto& [part, at] : by_part) {
                auto mf = std::make_unique<MappedFile>();
                mf->open(paths.at(part));
                Mem* b = tmem::place_over((void*)mf->data(), mf->size());
                if (!b) throw std::runtime_error("cannot map " + paths.at(part));
                for (auto [t, off] : at) {
                    if (off + tmem::bytes(t) > mf->size()) throw std::runtime_error(paths.at(part) + " is shorter than expected");
                    tmem::put(b, t, (char*)mf->data() + off);
                }
                m->wbufs_.push_back(b);
                m->maps_.push_back(std::move(mf));
            }
        }
    }
}

// ---- the engine's RAM pool over the split layers whose RAM part is the model's file (ram_pool.h) ----
void Model::LoadState::sec_pool() {
    const Hparams& hp = m->hp_;
    const int E = hp.n_expert;
    auto pool = std::make_unique<RamPool>();
    std::vector<std::pair<int, int>> first;
    uint64_t whole_bytes = 0;
    int whole_n = 0;
    for (const LiveLayer& ll : m->live_) {
        if (!ll.mapped) return;
        const Layer& y = m->layers_[(size_t)ll.layer];
        RamPool::Part parts[RamPool::kParts];
        const Tensor* const t[RamPool::kParts] = {y.gate_up_xc, y.gate_xc, y.up_xc, y.down_xc};
        for (int k = 0; k < RamPool::kParts; ++k) {
            if (!t[k]) continue;
            for (const auto& mf : m->maps_)
                if ((const char*)t[k]->data >= mf->data() && (const char*)t[k]->data < mf->data() + mf->size()) {
                    parts[k].mapped = (const char*)t[k]->data; parts[k].stride = t[k]->nb[2];
                    parts[k].file = pool->add_file(mf->path()); parts[k].off = (uint64_t)((const char*)t[k]->data - mf->data());
                }
            if (parts[k].file < 0) return;                         // (not from a file: as before)
        }
        pool->add_layer(ll.layer, E, parts);
        for (int e = 0; e < hp.n_expert_at(ll.layer); ++e) if (ll.slot_of[(size_t)e] < 0) first.push_back({ll.layer, e});
    }
    // DeepSeek V4's prompt reader takes every layer's experts from here: those of the layers left whole on the drive too (replies read them as before)
    if (const char* v4p = std::getenv("TIERLM_D4_PREFILL"); plan.pool_whole || (hp.dsv4 && v4p && v4p[0] == '1'))
        for (int i = 0; i < hp.n_layer; ++i) {
            const Layer& y = m->layers_[(size_t)i];
            if (!y.ssd || pool->knows(i)) continue;
            RamPool::Part parts[RamPool::kParts];
            const Tensor* const t[RamPool::kParts] = {y.gate_up_x, y.gate_x, y.up_x, y.down_x};
            bool all = t[3] != nullptr;
            for (int k = 0; k < RamPool::kParts; ++k) {
                if (!t[k]) continue;
                for (const auto& mf : m->maps_)
                    if ((const char*)t[k]->data >= mf->data() && (const char*)t[k]->data < mf->data() + mf->size()) {
                        parts[k].mapped = (const char*)t[k]->data; parts[k].stride = t[k]->nb[2];
                        parts[k].file = pool->add_file(mf->path()); parts[k].off = (uint64_t)((const char*)t[k]->data - mf->data());
                    }
                all = all && parts[k].file >= 0;
            }
            if (!all) continue;
            pool->add_layer(i, E, parts, !plan.pool_whole);          // (pool_whole: replies read them through the pool too, engine_latent_experts)
            if (!plan.pool_whole) continue;
            for (int e = 0; e < hp.n_expert_at(i); ++e) first.push_back({i, e});
            whole_n += hp.n_expert_at(i);
            for (const Tensor* x : t) if (x) whole_bytes += tmem::bytes(x);
        }
    // the busiest first, by what earlier use taught (none yet: some of every layer)
    const std::vector<float>& u = opt.expert_usage;
    auto use = [&](const std::pair<int, int>& x) { const size_t i = (size_t)x.first * E + x.second; return i < u.size() ? u[i] : 0.0f; };
    std::stable_sort(first.begin(), first.end(), [&](const auto& a, const auto& b) { const float x = use(a), y = use(b); return x != y ? x > y : a.second < b.second; });
    // what's free now, less what is kept for other programs ("RAM to keep free", or 3 GB or an eighth of the PC's RAM)
    unsigned long long total = 0, avail = 0;
    if (!ram_now(total, avail)) return;
    const unsigned long long total_real = total;
    if (const char* e = std::getenv("TIERLM_TEST_PC_RAM_MB")) total = (unsigned long long)std::atoll(e) << 20;
    const unsigned long long keep = opt.ram_keep_mb > 0 ? (unsigned long long)opt.ram_keep_mb << 20 : std::max(3ull << 30, total / 8);
    size_t budget = avail > keep ? (size_t)(avail - keep) : 0;
    if (const char* e = std::getenv("TIERLM_RAM_POOL_MB")) budget = (size_t)std::atoll(e) << 20;
    // TIERLM_PIN_PARTS=1: the pool's RAM is page-locked a piece at a time, so a prompt's experts cross to the card at the link's speed from where
    // they lie: as much of it as leaves Windows what the weights' own lock leaves it (kPinRoom and 1 GB of what is free now), or up to the
    // first refusal. (The pool's RAM is kept in the working set anyway, reserve_ram.) TIERLM_PIN_ROOM_MB (tests): that much instead.
    std::vector<void*> lock;
    bool lock_on = false;
    size_t lock_bytes = 0;
    if (const char* e = std::getenv("TIERLM_PIN_PARTS"), * w = std::getenv("TIERLM_PIN_WEIGHTS"); e && e[0] == '1' && !(w && !std::strcmp(w, "0")) && !m->integrated_gpu())
        if (tmem::Kind pk = tmem::dev_host_kind(tmem::queue_device(m->gpus_[0]))) {
            lock_bytes = pool->slots_for(budget) * pool->slot_bytes();
            unsigned long long fr = avail;                               // (tests: a PC with less free, as the plan saw it)
            if (const char* te = std::getenv("TIERLM_TEST_PC_RAM_MB")) if (const char* c = std::strchr(te, ',')) fr = std::min(fr, (unsigned long long)std::atoll(c + 1) << 20);
            const char* re = std::getenv("TIERLM_PIN_ROOM_MB");
            const unsigned long long room = re ? (unsigned long long)std::atoll(re) << 20 : place::kPinRoom + (1ull << 30);
            lock_bytes = (size_t)std::min<unsigned long long>(lock_bytes, fr > room ? fr - room : 0);
            unsigned long long ct = 0, ca = 0;                           // (never more than Windows can still promise, less 1 GB)
            if (promise_on() && commit_now(ct, ca)) lock_bytes = (size_t)std::min<unsigned long long>(lock_bytes, ca > (1ull << 30) ? ca - (1ull << 30) : 0);
            // (and what one program can lock here, less the engine's own: see pin_cap in sec_alloc)
            const char* se = std::getenv("TIERLM_PIN_SPARE_MB");
            const unsigned long long spare = (unsigned long long)(se ? std::max(0, std::atoi(se)) : 2048) << 20, have = m->place_.pinned_weights + spare;
            lock_bytes = (size_t)std::min<unsigned long long>(lock_bytes, total_real / 2 > have ? total_real / 2 - have : 0);
            lock_on = true;
            const size_t all = pool->slots_for(budget) >= 512 ? pool->slots_for(budget) : 0, per = pool->piece_slots();      // (fewer than 512 places: no pool)
            std::vector<Mem*> got;
            for (size_t s = 0; s < all; s += per) {
                const size_t n = std::min(per, all - s) * pool->slot_bytes();
                if ((s + per) * pool->slot_bytes() > lock_bytes) break;
                Mem* b = tmem::kind_alloc_locked(pk, n);
                if (!b) {                                                // (refused: pieces go back, so the engine's own page-locked memory has room)
                    for (size_t back = 0; !got.empty() && back < spare; got.pop_back()) { back += tmem::place_size(got.back()); tmem::place_free(got.back()); }
                    break;
                }
                got.push_back(b);
            }
            for (Mem* b : got) { m->wbufs_.push_back(b); lock.push_back(tmem::place_base(b)); }
        }
    const auto t0 = std::chrono::steady_clock::now();
    if (!pool->start(budget, first, lock)) { std::fprintf(stderr, "RAM pool: not enough RAM free for it (%.1f GB): the experts come from the file\n", budget / 1e9); return; }
    const RamPool::Stats s = pool->take_stats();
    std::fprintf(stderr, "RAM pool: %d of the %d experts outside VRAM in %.1f GB of RAM, the ones used last; the rest read from the drive when picked (filled in %.1f s)\n",
                 s.held, (int)first.size(), s.bytes / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (lock_on) std::fprintf(stderr, "RAM pool: %.1f of its %.1f GB page-locked%s\n", pool->locked_bytes() / 1e9, s.bytes / 1e9,
                           pool->locked_bytes() < s.bytes ? "; the rest are copied through locked buffers" : "");
    {
        Placement& pl = m->place_;
        pl.pool_bytes = s.bytes;
        if (whole_n > 0) {                                           // (counted as the split layers' are: what the pool holds isn't on the drive)
            pl.ssd_weights -= std::min(pl.ssd_weights, whole_bytes);
            pl.file_weights += whole_bytes; pl.file_experts += whole_n;
        }
        pl.file_rest_experts = std::max(0, pl.file_experts - s.held);
        pl.file_rest = pl.file_experts > 0 ? (uint64_t)((double)pl.file_weights * pl.file_rest_experts / pl.file_experts) : 0;
    }
    // Prompts read at once, or 16 tokens at a time? NemoChonk UD-Q8_K_XL on the 5080 PC, 53% of these experts in the pool: a prompt of 8,300 tokens
    // took 26 s against 35, but the replies after it ran at 20 tok/s against 28, and 40 against 51 with no long prompt (Dec 24)
    // Dec 27: those prompts were numbered lines, which pick few experts; real text reads at 11 to 20 tok/s that way, 1,252 tokens at once 2.8 times as fast.
    // The replies' loss is the reader's memory: where experts have it between prompts (prompt_lend_), Qwen3-Coder-Next's replies lose nothing, so at once
    const char* const pp = std::getenv("TIERLM_POOL_PREFILL");
    const char* const v4p = std::getenv("TIERLM_D4_PREFILL");             // (DeepSeek V4: its own switch says so. 1,407 tokens in 29 s against 73, replies 2 to 15% slower)
    pool->prompts_at_once = pp && *pp ? pp[0] != '0' : (hp.dsv4 && v4p && v4p[0] == '1') || m->prompt_lend_ || plan.pool_whole || (double)s.held >= 0.9 * (double)first.size();
    if (!pool->prompts_at_once) std::fprintf(stderr, "RAM pool: prompts are read 16 tokens at a time (%s)\n", pp && *pp ? "TIERLM_POOL_PREFILL=0" : "many experts are on the drive, and replies are faster this way; TIERLM_POOL_PREFILL=1: at once");
    m->pool_ = std::move(pool);
    m->lend_after_prompt_ = true;                                    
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
    std::map<const Tensor*, std::pair<const HotLayer*, const HotSplit*>> split_of;
    std::map<const Tensor*, Tensor*> bias_copy;
    for (const auto& [l, hl] : hot_layers) {
        for (const HotSplit& sp : hl.parts) split_of[sp.orig] = {&hl, &sp};
        for (const auto& [orig, vram] : hl.bias) bias_copy[orig] = vram;
        // Each expert's place in the VRAM part and the RAM part; picks that live in the other part go to the zero expert.
        const int H = (int)hl.ids.size(), El = hp.n_expert_at(l);      // (the lists are E long; a block with fewer experts leaves the rest unused)
        std::vector<int32_t> mh(E, H), mc(E, El - H);
        std::vector<float> mk(E, 0.0f);
        int ci = 0;
        std::vector<char> is_hot(E, 0);
        for (int k = 0; k < H; ++k) { mh[hl.ids[k]] = k; mk[hl.ids[k]] = 1.0f; is_hot[hl.ids[k]] = 1; }
        for (int e = 0; e < El; ++e) if (!is_hot[e]) mc[e] = ci++;
        // read from the file: every expert at its own index, and no zero expert (E: none, see skip_zero_ids)
        if (hl.cold_mapped) for (int e = 0; e < E; ++e) mc[e] = is_hot[e] ? E : e;
        tmem::write(hl.map_hot, mh.data(), 0, tmem::bytes(hl.map_hot));
        tmem::write(hl.map_cold, mc.data(), 0, tmem::bytes(hl.map_cold));
        tmem::write(hl.mask, mk.data(), 0, tmem::bytes(hl.mask));
        std::vector<float> hb(E);
        for (int e = 0; e < E; ++e) hb[e] = is_hot[e] ? 0.0f : -1e9f;
        tmem::write(hl.map_hot_g, mh.data(), 0, tmem::bytes(hl.map_hot_g));
        tmem::write(hl.hot_bias_g, hb.data(), 0, tmem::bytes(hl.hot_bias_g));
        if (hl.hot_mask_g) tmem::write(hl.hot_mask_g, mk.data(), 0, tmem::bytes(hl.hot_mask_g));
    }
    size_t total_bytes = 0, done_bytes = 0, next_report = 0;
    for (const Source& s : sources) if ((s.t->buffer && !ssd_set.count(s.t)) || split_of.count(s.t)) total_bytes += tmem::bytes(s.t);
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
            const size_t n = tmem::bytes(s.t), per = s.t->nb[2];
            done_bytes += n;
            chunk.resize(n);
            auto& f = files[s.part];
            const auto t_read = lclock::now();
            f.seekg((std::streamoff)s.offset);
            if (!f.read(chunk.data(), (std::streamsize)n)) throw std::runtime_error("short read on " + paths[s.part]);
            read_s += since(t_read);
            // The VRAM part and the RAM part, each put together in hb and cb (above), then set in one go. The last
            // expert of each part is the zero expert.
            const size_t hn = tmem::bytes(sp.hot), cn = tmem::bytes(sp.cold);
            const auto t_split = lclock::now();
            if (hb.size() < hn) hb.resize(hn);
            if (!hl.cold_mapped && cb.size() < cn) cb.resize(cn);
            std::vector<char> is_hot(E, 0);
            for (int k = 0; k < (int)hl.ids.size(); ++k) { std::memcpy(hb.data() + (size_t)k * per, chunk.data() + (size_t)hl.ids[k] * per, per); is_hot[hl.ids[k]] = 1; }
            if (hn > hl.ids.size() * per) std::memset(hb.data() + hl.ids.size() * per, 0, hn - hl.ids.size() * per);
            tmem::write(sp.hot, hb.data(), 0, hn);
            if (!hl.cold_mapped) {                                             // (mapped: the file is it)
                size_t ci = 0;
                for (int e = 0; e < (int)s.t->ne[2] && e < E; ++e)
                    if (!is_hot[e]) std::memcpy(cb.data() + ci++ * per, chunk.data() + (size_t)e * per, per);
                if (cn > ci * per) std::memset(cb.data() + ci * per, 0, cn - ci * per);
                tmem::write(sp.cold, cb.data(), 0, cn);
            }
            split_s += since(t_split);
            report(total_bytes ? (float)((double)done_bytes / total_bytes) : 1.0f);
            continue;
        }
        if (!s.t->buffer) continue;                                    // not loaded (draft blocks)
        const size_t n = tmem::bytes(s.t);
        done_bytes += n;
        if (opt.progress && (done_bytes >= next_report || done_bytes == total_bytes)) {
            report(total_bytes ? (float)((double)done_bytes / total_bytes) : 1.0f);
            next_report = done_bytes + total_bytes / 200;
        }
        const bool conv = bf16_conv.count(s.t) != 0;                   // (bf16_q8: the file has BF16, twice as many bytes per row)
        const size_t nf = conv ? (size_t)tmem::count(s.t) * 2 : n;
        chunk.resize(nf);
        auto& f = files[s.part];
        const auto t_read = lclock::now();
        f.seekg((std::streamoff)s.offset);
        if (!f.read(chunk.data(), (std::streamsize)nf)) throw std::runtime_error("short read on " + paths[s.part]);
        read_s += since(t_read);
        const auto t_set = lclock::now();
        if (conv) {
            if (hb.size() < n) hb.resize(n);
            bf16_to_q8(s.t, chunk.data(), hb.data());
            chunk.swap(hb);
        }
        // an older Qwen3-Next file: q, k, v and the gate come key head by key head; put as [q | k | v | gate], as newer files' attn_qkv_gate
        if (hp.v_grouped && hp.ssm_state > 0 && std::strstr(tmem::name(s.t), ".ssm_in.weight")) {
            const size_t rb = s.t->nb[1], S = (size_t)hp.ssm_state, Hk = (size_t)hp.ssm_k_heads, R = (size_t)hp.ssm_v_heads / Hk, per = 2 * S + 2 * R * S;
            if (hb.size() < n) hb.resize(n);
            for (size_t h = 0; h < Hk; ++h) {
                const char* const src = chunk.data() + h * per * rb;
                std::memcpy(hb.data() + h * S * rb, src, S * rb);
                std::memcpy(hb.data() + (Hk + h) * S * rb, src + S * rb, S * rb);
                std::memcpy(hb.data() + (2 * Hk + h * R) * S * rb, src + 2 * S * rb, R * S * rb);
                std::memcpy(hb.data() + (2 * Hk + (Hk + h) * R) * S * rb, src + (2 + R) * S * rb, R * S * rb);
            }
            chunk.swap(hb);
        }
        tmem::write(s.t, chunk.data(), 0, n);
        if (auto bc = bias_copy.find(s.t); bc != bias_copy.end()) tmem::write(bc->second, chunk.data(), 0, n);
        set_s += since(t_set);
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
        std::map<const Tensor*, const Source*> src_of;
        for (const Source& s : sources) src_of[s.t] = &s;
        auto read_f32 = [&](const Tensor* t) {
            const Source* sr = src_of.at(t);
            std::vector<char> raw(tmem::bytes(t));
            auto& f = files[sr->part];
            f.seekg((std::streamoff)sr->offset);
            if (!f.read(raw.data(), (std::streamsize)raw.size())) throw std::runtime_error("short read on " + paths[sr->part]);
            std::vector<float> out((size_t)tmem::count(t));
            if (!tmem::unpack(t->type, raw.data(), out.data(), (int64_t)out.size())) throw std::runtime_error(std::string("can't read ") + tmem::name(t) + " (" + tmem::type_name(t->type) + ")");
            return out;
        };
        auto store = [&](Tensor* dst, const std::vector<float>& v) {
            if (dst->type == NT_F32) { tmem::write(dst, v.data(), 0, v.size() * 4); return; }
            std::vector<uint16_t> h(v.size());
            halves_of(v.data(), h.data(), (int64_t)v.size());
            tmem::write(dst, h.data(), 0, h.size() * 2);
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
                    if (d.kb && d.k_c) kb = read_f32(d.k);
                    if (d.vb && d.v_c) vb = read_f32(d.v);
                    if (d.kb && d.k_t) {                         // stored [R, N, H]: per head, N rows of R
                        const std::vector<float> a = read_f32(d.k);
                        kb.resize(a.size());
                        for (int h = 0; h < H; ++h) for (int n = 0; n < N; ++n) for (int r = 0; r < R; ++r)
                            kb[((size_t)h * R + r) * N + n] = a[((size_t)h * N + n) * R + r];
                    }
                    if (d.vb && d.v_t) {                         // stored [Vd, R, H]: per head, R rows of Vd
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

    auto T = [&](const std::string& name, bool required = true) -> Tensor* {
        Tensor* t = m->wt_.find(name);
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
            if (Tensor* sc = T("per_layer_token_embd.scale", false)) {
                if (sc->type != NT_F32 || tmem::count(sc) != 1 || !sc->buffer)
                    throw std::runtime_error("unexpected shape of per_layer_token_embd.scale");
                tmem::read(sc, &m->ple_embd_scale_, 0, sizeof(float));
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
            for (Tensor* t : {m->ink_res_q_, m->ink_kv_q_})
                if (t->ne[0] != hp.n_embd || t->ne[1] != 2 * hp.loop_n() || t->type != NT_F32)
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
            const std::string nm = tmem::name(sp.orig);
            Tensor* vh = lent_all ? lend_info.at(sp.hot).view : sp.hot;
            if (nm.find("ffn_gate_up_exps.weight") != std::string::npos) { L.gate_up_xh = vh; L.gate_up_xc = sp.cold; }
            else if (nm.find("ffn_gate_exps.weight") != std::string::npos) { L.gate_xh = vh; L.gate_xc = sp.cold; }
            else if (nm.find("ffn_up_exps.weight") != std::string::npos) { L.up_xh = vh; L.up_xc = sp.cold; }
            else if (nm.find("ffn_down_exps.weight") != std::string::npos) { L.down_xh = vh; L.down_xc = sp.cold; }
        }
        for (const auto& [orig, vram] : it->second.bias) {
            const std::string nm = tmem::name(orig);
            if (nm.find("ffn_gate_exps") != std::string::npos) L.gate_xbh = vram;
            else if (nm.find("ffn_up_exps") != std::string::npos) L.up_xbh = vram;
            else if (nm.find("ffn_down_exps") != std::string::npos) L.down_xbh = vram;
        }
        L.map_hot = it->second.map_hot; L.map_cold = it->second.map_cold; L.hot_mask = it->second.mask;
        L.map_hot_g = it->second.map_hot_g; L.hot_bias_g = it->second.hot_bias_g; L.hot_mask_g = it->second.hot_mask_g;
        L.cold_mapped = it->second.cold_mapped;
        // (a RAM part read from the file: only with the engine's keep set, see cold_all)
        const bool follow_file = it->second.cold_mapped && pool_ok;
        if (live && (!it->second.cold_mapped || follow_file)) {       // the starting set; adapt_hot moves experts from here
            LiveLayer ll;
            ll.mapped = it->second.cold_mapped;
            ll.layer = i;
            ll.H = (int)it->second.ids.size();
            ll.slot_of.assign((size_t)std::max(E, 0), -1);
            ll.cold_of.assign((size_t)std::max(E, 0), -1);
            ll.in_slot = it->second.ids;
            for (int k = 0; k < ll.H; ++k) ll.slot_of[ll.in_slot[k]] = k;
            for (int e = 0, ci = 0; e < hp.n_expert_at(i); ++e) if (ll.slot_of[e] < 0) ll.cold_of[e] = ll.mapped ? e : ci++;   // (as load lays the RAM part out; the file: its own place)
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
                dl.cap = hp.n_expert_at(i);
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
                Tensor*& di = at ? L.hc_a_di : L.hc_f_di;
                di = T(b + "hc_" + site + "_down_inject.weight", false);
                if (di) {
                    Tensor* up = at ? L.hc_a_up : L.hc_f_up;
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
            for (Tensor* sc : {L.x_scale_gu, L.x_scale_gate, L.x_scale_up, L.exp_scale})
                if (sc && (tmem::count(sc) != hp.n_expert || sc->type != NT_F32))
                    throw std::runtime_error("unexpected shape of an expert scale in " + b);
        };
        if (hp.ink) {                                                 // Inkling 2 (see Hparams::ink, Layer::ink_*)
            L.swa = hp.is_swa(i);
            L.rope = false;
            const int H = hp.n_embd, nh = hp.nh_at(i), kvh = hp.kvh_at(i), hd = hp.hd_at(i), K = hp.ink_conv;
            const int ext = L.swa ? hp.n_swa : hp.ink_rel_extent;
            auto shaped = [&](const std::string& n, std::initializer_list<int64_t> ne) {
                Tensor* t = T(n);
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
                Tensor* t = T(b + n);
                if (t->type != NT_F32 || tmem::count(t) != hp.nc_streams) throw std::runtime_error(b + n + " isn't as expected");
                return t;
            };
            auto mix = [&](const std::string& n) {                      // a retention: diagonal (the graph uses the diagonal)
                Tensor* t = T(b + n);
                if (t->type != NT_F32 || t->ne[0] != hp.nc_streams || t->ne[1] != hp.nc_streams) throw std::runtime_error(b + n + " isn't as expected");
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
                    tmem::count(L.ssm_norm) != (int64_t)hp.ssm_v_heads * hp.gdp_vdim)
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
            if (i >= hp.n_layer) {                                    // Super's draft block: attention, then experts, a norm before each
                L.wq = T(b + "attn_q.weight"); L.wk = T(b + "attn_k.weight"); L.wv = T(b + "attn_v.weight"); L.wo = T(b + "attn_output.weight");
                L.ffn_norm = T(b + "post_attention_norm.weight");
                L.router = T(b + "ffn_gate_inp.weight"); L.exp_probs_b = T(b + "exp_probs_b.bias", false);
                L.lat_down = T(b + "ffn_latent_down.weight"); L.lat_up = T(b + "ffn_latent_up.weight");
                L.up_x = T(b + "ffn_up_exps.weight"); L.down_x = T(b + "ffn_down_exps.weight");
                expert_scales(L, b);
                L.up_s = T(b + "ffn_up_shexp.weight"); L.down_s = T(b + "ffn_down_shexp.weight");
                return L;
            }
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
                if ((*w)->type != NT_F32 || (*bias)->type != NT_F32 || (*w)->ne[0] != (int64_t)hp.mhc * hp.n_embd ||
                    (*w)->ne[1] != n_route || tmem::count(*bias) != n_route)
                    throw std::runtime_error("SenseNova-Loop: layer " + std::to_string(i) + "'s mHC router isn't as expected");
            }
        }
        if (L.recurrent) {                                            // Gated DeltaNet layer
            if (hp.v_grouped) {                                       // Qwen3-Next
                L.wqkv = T(b + "attn_qkv.weight", false);
                if (L.wqkv) L.wgate = T(b + "attn_gate.weight");
                else {                                                // older files: q, k, v, z interleaved per key head (put in order as they are read, sec_read)
                    L.wqkv_z = T(b + "ssm_in.weight");
                    if (L.wqkv_z->ne[1] != (int64_t)hp.ssm_conv_dim() + (int64_t)hp.ssm_state * hp.ssm_v_heads)
                        throw std::runtime_error("layer " + std::to_string(i) + "'s ssm_in isn't as expected");
                }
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
            L.wk_b = m->wt_.find(b + "attn_k_b.tierlm");
            if (!L.wk_b) L.wk_b = T(b + "attn_k_b.weight");
            L.wv_b = m->wt_.find(b + "attn_v_b.tierlm");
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
            if (hp.muse) L.wgate = T(b + "attn_gate.weight");          // (Muse Glimmer: the attention output's gate, a matrix of its own)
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
    auto host_f32 = [](Tensor* t) {                            // a small F32 tensor's numbers
        std::vector<float> v((size_t)tmem::count(t));
        if (t->type != NT_F32) throw std::runtime_error(std::string(tmem::name(t)) + " should be F32");
        tmem::read(t, v.data(), 0, v.size() * 4);
        return v;
    };
    for (int i = 0; i < hp.n_layer; ++i) {
        Layer L = bind_layer(i); bind_hot(L, i);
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
    }
    // The SSD tier's keep set (ssd_keep.h): the busiest of the experts on the drive locked in RAM, up to what's free
    // beyond a margin (a quarter of RAM, at most 4 GB) and at most what's on the drive.
    if (plan.pool_whole || (m->place_.cold_mapped_layers > 0 && m->live_.size() && m->live_[0].mapped)) sec_pool();
    if (m->place_.ssd_weights > 0 && SsdKeep::enabled()) {
        auto keep = std::make_unique<SsdKeep>();
        size_t on_drive = 0;
        for (SsdPrefetch& pf : m->ssd_pf_) {
            if (pf.layer < 0) continue;
            std::vector<SsdKeep::Part> parts;
            for (const Tensor* x : pf.parts) if (x) parts.push_back({(const char*)x->data, x->nb[2]});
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
        if (any && G == 1 && !m->kv_stream_ && !(e && !std::strcmp(e, "1")))        // (read by the engine's kernels where they lie)
            if (tmem::Kind hb = tmem::dev_host_kind(tmem::queue_device(m->gpus_[0]))) m->kv_bufts_.back() = hb;
        if ((m->kv_stream_ || (e && !std::strcmp(e, "1"))) && any && G == 1)
            if (tmem::Kind hb = tmem::dev_host_kind(tmem::queue_device(m->gpus_[0]))) {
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

// The engine, made at load: only then is it known whether it takes the model, and what it needs of the card.
bool Model::engine_at_load() {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    auto free_mb = [&] { size_t fr = 0, tot = 0; tmem::dev_memory(tmem::queue_device(gpus_[0]), &fr, &tot); return (long long)(fr >> 20); };
    const long long before = free_mb();
    bool made = false;
    try { made = engine_make(); }
    catch (const std::exception& e) { tlm_why_ = e.what(); }
    engine_mb_ = made ? (int)std::max(0LL, before - free_mb()) : 0;
    if (!made) { tlm_on_ = false; return false; }
    return true;
}

// ---- RAM weights kept in RAM, lending, batch sizes ----
void Model::LoadState::sec_sched() {
    // The weights in system RAM stay there (see keep_in_ram): not the SSD tier's or other file-mapped parts.
    {
        std::vector<std::pair<const void*, size_t>> ranges;
        for (Mem* b : m->wbufs_) {
            if (!b) continue;
            Device* d = tmem::kind_device(tmem::place_kind(b));
            if (!d || tmem::dev_type(d) != DevType::Cpu) continue;
            const char* base = (const char*)tmem::place_base(b);
            const size_t n = tmem::place_size(b);
            bool mapped = false;
            for (const auto& mf : m->maps_) if (base >= mf->data() && base < mf->data() + mf->size()) mapped = true;
            if (base && n && !mapped) ranges.push_back({base, n});
        }
        m->kept_ram_ = keep_in_ram(ranges);
    }
    if (const char* e = std::getenv("TIERLM_COLD_SKIP")) m->cold_skip_ = std::max(0.0f, (float)std::atof(e));
    if (m->lend_buf_) {                                          // (0.9.13: see lend_)
        if (room_scan()) {                                       // (lent experts leave other programs their part too)
            size_t fr = 0, all = 0;
            tmem::dev_memory(tmem::queue_device(m->gpus_[0]), &fr, &all);
            m->lend_margin_ = (size_t)(amd_card() ? apps_mb(all) : std::min(512, apps_mb(all))) << 20;   // (AMD: lent experts stay as far under the budget as the load does)
        }
        if (const char* e = std::getenv("TIERLM_LEND_MARGIN_MB")) m->lend_margin_ = (size_t)std::max(0, std::atoi(e)) << 20;
        if (const char* e = std::getenv("TIERLM_LEND_KEEP_TOK")) m->lend_keep_tok_ = std::max(1, std::atoi(e));
        m->lend_after_prompt_ = true;                            // (the load reserved a long prompt's working memory)
        std::fprintf(stderr, "VRAM lent to experts: on (a long prompt's working memory holds experts while replies are written)\n");
    }
    // (Qwen4 with experts in RAM: its prompt reader's memory, see prompt_room_mb_)
    {   const char* dn = m->gpus_.size() == 1 ? tmem::dev_name(tmem::queue_device(m->gpus_[0])) : "";
        const bool off = std::getenv("TIERLM_Q4X_PREFILL_RAM") && std::getenv("TIERLM_Q4X_PREFILL_RAM")[0] == '0';
        const char* const v4p = std::getenv("TIERLM_D4_PREFILL");   // (DeepSeek V4's reader: on with =1)
        const bool nmp = std::getenv("TIERLM_NM_PREFILL") && std::getenv("TIERLM_NM_PREFILL")[0] == '0';   // (Nemotron's: off with =0)
        const bool inkp = std::getenv("TIERLM_INK_PREFILL") && std::getenv("TIERLM_INK_PREFILL")[0] == '0';   // (Inkling 2's: the same)
        if (!off && !m->prompt_none_ && !(room_scan() && reader_refuses(m->wt_, hp)) && prompt_switch(false) && m->tlm_on_ && m->tlm_v2_ && (hp.arch == "qwen4exp" || (hp.mamba && !nmp) || (hp.ink && !inkp) || (hp.dsv4 && v4p && v4p[0] == '1') || ((hp.one_stream() || hp.gemma3()) && (hp.is_moe() || m->dense_in_ram() || m->place_.cpu_weights <= m->ram_table_bytes()))) && cuda_like(dn) && Model::own_conns(hp.arch, opt.parallel) && !m->pool_blocks_reader() &&
            (m->pool_ || m->place_.ssd_layers == 0 || m->dense_in_ram())) m->prompt_room_mb_ = m->prompt_room_want();
    }
    if (opt.batch <= 0) m->batch_ = std::min(m->prompt_room_mb_ > 0 && m->dense_in_ram() ? std::max(2048, m->dense_piece()) : m->prompt_room_mb_ > 0 && m->prompt_piece_ > 2048 ? m->prompt_piece_ : hp.nemochonk || m->prompt_room_mb_ > 0 ? 2048 : 512, std::max(256, m->max_ctx_));   // (the reader's most at once; else what a stop waits for)
    if (m->swa_R_ && !(hp.gemma3() && m->prompt_room_mb_ > 0)) m->batch_ = std::min(m->batch_, m->ring_extra_ * 4 / 5);   // (a step never writes more than the rings allow for)
}

// ---- DFlash weights, compute memory reserve, draft plans ----
void Model::LoadState::sec_reserve() {
    // (the engine's own buffers are pinned, and what was asked for before the weights were read may have been taken back since)
    if (m->place_.cpu_weights + m->place_.pool_bytes > (4ull << 30) && !m->integrated_gpu()) {
        unsigned long long card = 0;
        for (auto* q : m->gpus_) { size_t fr = 0, all = 0; tmem::dev_memory(tmem::queue_device(q), &fr, &all); card += opt.vram_budget_mb > 0 ? std::min(fr, (size_t)opt.vram_budget_mb << 20) : fr; }
        promise(card + (2ull << 30), "the engine");
    }
    if (m->dfl_) {                                                   // the DFlash drafter's weights, by name
        Dflash& D = *m->dfl_;
        const DflashConfig& cf = D.cf;
        auto T = [&](const std::string& n) {
            Tensor* t = m->wt_.find("dflash." + n);
            if (!t) throw std::runtime_error("the DFlash drafter in " + D.dir + " has no tensor " + n);
            return t;
        };
        auto want = [&](Tensor* t, int64_t a0, int64_t a1, int64_t a2 = 1) {
            if (t->ne[0] != a0 || t->ne[1] != a1 || t->ne[2] != a2)
                throw std::runtime_error(std::string("the DFlash drafter's ") + tmem::name(t) + " has another shape than its config.json says");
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
    }
    if (!m->engine_at_load()) {
        const std::string why = m->tlm_why_.empty() ? "no reason given" : m->tlm_why_;
        if (why.find("pin host memory") != std::string::npos) throw std::runtime_error(std::string(kNoPin) + " (" + why + ")");
        for (const char* w : {"memory for", "out of memory", "no room", "not enough"})
            if (why.find(w) != std::string::npos) throw std::runtime_error(std::string(kNoRoom) + " (" + why + ")");
        if (why.rfind("context memory not on the card", 0) == 0) {
            char b[400];
            std::snprintf(b, sizeof b, "the context memory these settings ask for (%.1f GB) is more than the card and this PC's page-locked RAM can hold. "
                          "8-bit context memory takes half of it; a shorter context%s takes less too.", m->kv_bytes() / 1e9, opt.parallel > 1 ? " or fewer connections" : "");
            throw std::runtime_error(b);
        }
        throw std::runtime_error("tierlm's engine can't run this model with these settings yet: " + why);
    }
    // The most tokens a check of guesses has: 5, a DFlash drafter's whole block. Wider is slower: 9 with Qwen3.8-9B's MTP block, RTX 5080: an
    // essay at 90 tok/s, not 126. TIERLM_PLAN_WIDTH: another
    const char* we = std::getenv("TIERLM_PLAN_WIDTH");
    m->check_width_ = std::min(we ? std::clamp(std::atoi(we), 2, 16) : m->dfl_ ? std::min(9, std::max(5, m->dfl_->cf.block)) : 5, m->max_ctx_);
    std::fprintf(stderr, "engine: ready (it took %d MB of the card)\n", m->engine_mb_);
}

// ---- check P (engine/include/tlm/CHECK_LINES.md, "P"): one line per weight saying where it lives ----
// Only with TIERLM_SHOW_HOMES set (nothing is computed otherwise); Model::load prints the last load's lines. Order: the
// weight context's (each file part's tensors in file order, part 1 first, then what the load added: an MTP file's
// or DFlash drafter's tensors, repacks with their own names, the hot-expert split's VRAM bias copies and maps). Not
// printed: tensors that aren't loaded (rearranged or packed instead) and the VRAM and RAM parts of a split expert
// tensor, which is one "split" line under its file name with "home experts" lines (bytes: both parts together).
void Model::LoadState::sec_homes() {
    if (!std::getenv("TIERLM_SHOW_HOMES")) return;
    std::map<const Tensor*, std::pair<const HotLayer*, const HotSplit*>> split;
    std::set<const Tensor*> parts;
    for (const auto& [l, hl] : hot_layers)
        for (const HotSplit& sp : hl.parts) {
            split[sp.orig] = {&hl, &sp};
            parts.insert(sp.hot);
            if (sp.cold != sp.orig) parts.insert(sp.cold);
        }
    auto bytes_of = [](const Tensor* t) { return t->buffer ? tmem::place_bytes(t->buffer, const_cast<Tensor*>(t)) : tmem::bytes(t); };
    std::string out;
    for (Tensor* t : m->wt_) {
        if (parts.count(t)) continue;
        tlm::TensorDesc d;
        d.name = tmem::name(t);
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
        tmem::Kind bt = tmem::place_kind(t->buffer);
        int dev = -1;
        for (int k = 0; k < G && dev < 0; ++k) if (bt == bufts[k]) dev = k;
        if (m->lend_buf_ && t->buffer == m->lend_buf_) dev = 0;
        if (ssd_set.count(t)) d.home = tlm::Home::Ssd;
        else if (dev >= 0) { d.home = tlm::Home::Vram; d.device = dev; }
        else {
            d.home = tlm::Home::Ram;
            if (bt != cpu_buft && tmem::kind_is_host(bt)) d.pinned = true;
        }
        out += tlm::placement_line(d) + "\n";
    }
    m->homes_lines_ = std::move(out);
}

} // namespace tierlm
