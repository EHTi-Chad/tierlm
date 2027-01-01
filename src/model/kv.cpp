// src/model/kv.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "tmem.h"
#include <windows.h>
#endif
#include "bf16_q8.h"
#include "model.h"
#include "gguf_split.h"
#include "backends.h"
#include "card_mem.h"
#include "gguf_read.h"
#include "par_for.h"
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

namespace tierlm {

// sparse attention: a block's key from its positions' raw indexer keys (their mean, normed, turned to its first position)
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

// The KV cache (and the hybrid models' fixed-size running memories) at `ctx` positions, for n_seq conversations:
// each layer's part on the device that computes the layer (layer_dev_), one buffer per device. Cleared to zero.
void Model::make_kv(int ctx, int n_seq) {
    engine_settle();                                              // (the new engine's queued commit first)
    engine_free();                                                // (engine: it holds the caches' places; made again when needed)
    const Hparams& hp = hp_;
    // (guessing ahead's copies of the running memories: made again for the new ones, see draft_mark)
    for (auto* b : draft_buf_) tmem::place_free(b);
    draft_buf_.clear(); draft_tab_.reset(); draft_keep_.clear(); draft_pass_.clear();
    const int nl_all = hp.n_layer + (mtp_ ? 1 : 0), G = (int)gpus_.size(), hd = hp.head_dim;
    const NumType kv_type = (NumType)kv_t_;
    kv_tab_ = std::make_unique<TensorTab>();
    kv_tab_->room((size_t)(hp.dsv4 ? 8 : 5) * (nl_all + loop_slots_.size()) * n_seq);
    auto mk = [&](NumType t, int64_t a, int64_t b, int64_t c = 1) { return kv_tab_->add("kv." + std::to_string(kv_tab_->size()), t, a, b, c); };
    std::vector<std::vector<Tensor*>> kv_t(G + 1);              // per GPU, then RAM
    for (int i = 0; i < nl_all; ++i) {
        auto& L = i < hp.n_layer ? layers_[i] : *mtp_;
        auto& dst = kv_t[layer_dev_[i] >= 0 ? layer_dev_[i] : G];
        if (L.ple_key) {                                              // Flash-Next: the PLE convolution's last inputs
            L.ple_states.clear();
            for (int s = 0; s < n_seq; ++s) {
                L.ple_states.push_back(mk(NT_F32, (int64_t)hp.hc * hp.n_embd, hp.ple_state_len()));
                dst.push_back(L.ple_states.back());
            }
        }
        if (hp.ink) {                                                 // Inkling 2: the convolutions' last inputs
            L.ink_states.clear();
            for (int s = 0; s < n_seq; ++s) {
                L.ink_states.push_back(mk(NT_F32, hp.ink_conv_ch(i), Hparams::kInkRing));
                dst.push_back(L.ink_states.back());
            }
        }
        if (L.recurrent) {                                            // DeltaNet: fixed-size state, always f32
            L.conv_states.clear(); L.ssm_states.clear();
            for (int s = 0; s < n_seq; ++s) {                         // one running memory per conversation
                L.conv_states.push_back(mk(NT_F32, hp.ssm_conv - 1, hp.ssm_conv_dim()));
                L.ssm_states.push_back(hp.mamba ? mk(NT_F32, hp.m_state, hp.m_inner / hp.m_heads, hp.m_heads)
                                                : mk(NT_F32, hp.ssm_state, hp.ssm_state, hp.ssm_v_heads));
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
            const NumType et = kv_type == NT_F32 ? NT_F32 : NT_F16;   // (entries: f16 unless exact)
            L.d4_win = mk(NT_F32, hd, d4_ring(hp.d4_win));
            dst.push_back(L.d4_win);
            if (ratio) {
                const int64_t ne = ctx / ratio + 1, wid = (ratio == 4 ? 2 : 1) * (int64_t)hd, rr = d4_ring(ratio == 4 ? 8 : ratio);
                L.d4_ce = mk(et, hd, ne);
                L.d4_c_rkv = mk(NT_F32, wid, rr);
                L.d4_c_rgate = mk(NT_F32, wid, rr);
                for (Tensor* t : {L.d4_ce, L.d4_c_rkv, L.d4_c_rgate}) dst.push_back(t);
                if (ratio == 4) {
                    L.d4_ie = mk(et, ID, ne);
                    L.d4_i_rkv = mk(NT_F32, 2 * ID, rr);
                    L.d4_i_rgate = mk(NT_F32, 2 * ID, rr);
                    for (Tensor* t : {L.d4_ie, L.d4_i_rkv, L.d4_i_rgate}) dst.push_back(t);
                }
            }
            continue;
        }
        if (i < hp.n_layer && hp.kv_src(i) >= 0) continue;           // Gemma 4: reads an earlier layer's cache (set below)
        const int lhd = i < hp.n_layer ? hp.hd_at(i) : hp.nemochonk ? hd + hp.nc_id : hd, lkv = i < hp.n_layer ? hp.kvh_at(i) : hp.n_head_kv;
        const int64_t rows = ringed(L) ? (int64_t)swa_R_ * n_seq : ctx;   // (sliding-window layers: their rings)
        auto& kvd = i < (int)kv_ram_.size() && kv_ram_[i] ? kv_t[G] : dst;   // (TIERLM_KV_RAM: keys and values in RAM)
        L.k_cache = mk(kv_type, lhd, lkv, rows);
        kvd.push_back(L.k_cache);
        if (hp.mla) { L.v_cache = nullptr; continue; }               // MLA: the values are part of the one cache
        L.v_cache = mk(kv_type, lhd, lkv, rows);
        kvd.push_back(L.v_cache);
        if (L.idx_k) {                                               // QSA: the indexer's raw keys, for the GPU's masks
            L.qsa_kc = mk(NT_F16, hp.qsa_dim, ctx);
            dst.push_back(L.qsa_kc);
        }
    }
    for (Layer& S : loop_slots_) {                                     // a loop's layers' later passes
        const int i = S.index;
        auto& dst = kv_t[layer_dev_[i] >= 0 ? layer_dev_[i] : G];
        if (S.recurrent) {                                             // (SenseNova-Loop: DeltaNet's running memory)
            S.conv_states.clear(); S.ssm_states.clear();
            for (int s = 0; s < n_seq; ++s) {
                S.conv_states.push_back(mk(NT_F32, hp.ssm_conv - 1, hp.ssm_conv_dim()));
                S.ssm_states.push_back(mk(NT_F32, hp.ssm_state, hp.ssm_state, hp.ssm_v_heads));
                dst.push_back(S.conv_states.back());
                dst.push_back(S.ssm_states.back());
            }
            S.conv_state = S.conv_states[0];
            S.ssm_state_t = S.ssm_states[0];
            continue;
        }
        S.ink_states.clear();
        for (int s = 0; hp.ink && s < n_seq; ++s) {
            S.ink_states.push_back(mk(NT_F32, hp.ink_conv_ch(i), Hparams::kInkRing));
            dst.push_back(S.ink_states.back());
        }
        const int64_t rows = ringed(S) ? (int64_t)swa_R_ * n_seq : ctx;
        S.k_cache = mk(kv_type, hp.hd_at(i), hp.kvh_at(i), rows);
        S.v_cache = mk(kv_type, hp.hd_at(i), hp.kvh_at(i), rows);
        auto& kvd = i < (int)kv_ram_.size() && kv_ram_[i] ? kv_t[G] : dst;
        kvd.push_back(S.k_cache);
        kvd.push_back(S.v_cache);
    }
    kv_bytes_ = 0;
    for (auto& g : place_.gpus) g.kv = 0;
    // (0.9.13) context memory that grows with the conversation (see kv_grow_): the card's keys, values and indexer
    // keys with the context's length as their last dimension, each in a region mapped as the conversation reaches it
    kv_grow_.clear(); kv_rows_ = 0;
    const bool grow = (lend_buf_ || kv_solo_ > 0) && lend_commit_ && G == 1 && n_seq == 1 && !kv_stream_ &&
                      !(std::getenv("TIERLM_KV_GROW") && !std::strcmp(std::getenv("TIERLM_KV_GROW"), "0"));
    if (grow) {
        const CardMem cm = card_mem(gpus_[0]);                        // (the same code as lend_commit_: the switch is read once a run)
        std::vector<Tensor*> rest;
        for (Tensor* t : kv_t[0]) {
            const int last = t->ne[2] > 1 ? 2 : 1;                   // (keys, values: [hd, heads, rows]; indexer keys: [dim, rows])
            const bool rows_ctx = t->ne[last] == ctx && (last == 2 || t->ne[2] == 1) && t->ne[3] == 1 && tmem::packed_rows(t);
            Mem* b = rows_ctx && cm.alloc ? cm.alloc(cm.dev, tmem::bytes(t)) : nullptr;
            if (!b) { rest.push_back(t); continue; }
            t->buffer = b;
            t->data = tmem::place_base(b);
            kv_grow_.push_back({t, b, t->nb[last], t->ne[last], 0});
            kvbufs_.push_back(b);
            place_.gpus[0].kv += tmem::place_size(b);
            kv_bytes_ += tmem::place_size(b);
        }
        kv_t[0] = rest;
    }
    for (int tier = 0; tier <= G; ++tier) {
        auto& ts = kv_t[tier];
        if (ts.empty()) continue;
        Mem* b = tmem::place_all(kv_bufts_[tier], ts.data(), (int)ts.size());
        if (!b) throw std::runtime_error("not enough memory for the KV cache (try a smaller context)");
        tmem::place_clear(b, 0);
        kv_bytes_ += tmem::place_size(b);
        if (tier < G) place_.gpus[tier].kv += tmem::place_size(b);
        kvbufs_.push_back(b);
    }
    for (int i = 0; i < hp.n_layer; ++i)                              // Gemma 4: the layers sharing an earlier one's cache
        if (hp.kv_src(i) >= 0) { layers_[i].k_cache = layers_[hp.kv_src(i)].k_cache; layers_[i].v_cache = layers_[hp.kv_src(i)].v_cache; }
    if (!kv_grow_.empty()) {
        kv_ensure(std::min(ctx, 8192));
        size_t full = 0;
        for (const KvGrow& k : kv_grow_) full += tmem::bytes(k.t);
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
        const size_t to = std::min(up((size_t)std::min<int64_t>(want_rows, k.rows) * k.row), tmem::place_size(k.buf));
        if (to > k.mapped) need += to - k.mapped;
    }
    if (need) {
        auto room = [&]() -> long long {
            size_t fr = 0, tot = 0;
            tmem::dev_memory(tmem::queue_device(gpus_[0]), &fr, &tot);
            return (long long)fr - ((long long)limit_hide_mb_ << 20) - (long long)lend_margin_;
        };
        if ((long long)need > room() && lent_experts() > 0) lend_drop();
        if ((long long)need > room()) prompt_mem_give();         // (a long prompt going on: its reader asks again after this)
        for (KvGrow& k : kv_grow_) {
            const size_t to = std::min(up((size_t)std::min<int64_t>(want_rows, k.rows) * k.row), tmem::place_size(k.buf));
            if (to <= k.mapped) continue;
            if (!lend_commit_(k.buf, k.mapped, to - k.mapped)) {
                if (lent_experts() > 0) { lend_drop(); if (lend_commit_(k.buf, k.mapped, to - k.mapped)) goto mapped; }
                throw std::runtime_error("the card has no room left for more of this conversation's context memory (it holds " +
                                         std::to_string(kv_rows_) + " tokens): start a new chat, or load the model with a smaller prompt batch");
            }
        mapped:
            tmem::fill(k.t, 0, k.mapped, std::min(to, tmem::bytes(k.t)) - k.mapped);
            k.mapped = to;
        }
    }
    // (kv_solo_: past what the placement kept room for, said once when the card is nearly full, before Windows starts
    // moving this model's memory off the card)
    if (kv_solo_ > 0 && need && want_rows > kv_solo_ && !kv_tight_told_) {
        size_t fr = 0, tot = 0;
        tmem::dev_memory(tmem::queue_device(gpus_[0]), &fr, &tot);
        if (tot && fr < ((size_t)384 << 20)) {
            kv_tight_told_ = true;
            std::fprintf(stderr, "context memory: this conversation reached %lld tokens and the card is nearly full (%zu MB free): longer than "
                         "this, replies may slow down\n", (long long)want_rows, fr >> 20);
        }
    }
    kv_rows_ = (int)want_rows;
    lend_full_ = false;                                               // (what's free changed: the lending looks again)
}

size_t Model::kv_unmapped() const {
    size_t u = 0;
    for (const KvGrow& k : kv_grow_) u += tmem::place_size(k.buf) - k.mapped;
    return u;
}

// What of the context memory not mapped yet the placement kept room for: all of it, or with kv_solo_ its first rows
size_t Model::kv_spoken() const {
    if (kv_solo_ <= 0) return kv_unmapped();
    size_t u = 0;
    for (const KvGrow& k : kv_grow_) {
        const size_t want = (size_t)std::min<int64_t>(kv_solo_, k.rows) * k.row;
        if (want > k.mapped) u += want - k.mapped;
    }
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
    engine_settle();                                              // (the new engine's queued commit first)
    for (auto* b : kvbufs_) if (b) tmem::place_free(b);
    kvbufs_.clear();
    kv_tab_.reset();
}

// Live context length (see the header): what's in the cache goes to RAM, the cache is made again at the new size
// on the same devices, and it comes back. Positions stay where they are, so only the cells in use (up to hi_) are
// copied; the running memories of hybrid layers are copied whole. If the new size doesn't fit, the old one is made
// again and the conversations are as they were.
void Model::resize_ctx(int new_ctx) {
    engine_settle();                                              // (the new engine's queued commit first)
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (new_ctx == max_ctx_) return;
    if (new_ctx < 256) throw std::runtime_error("the context must be at least 256 tokens");
    // (several conversations on the new engine: each one's cells move to where its part of the new cache starts)
    const int old_region = seq_region_, new_region = old_region ? new_ctx / n_seq_max() / 64 * 64 : 0;
    if (old_region ? ctx_in_use() > new_region * n_seq_max() || new_region < 64 : hi_ > new_ctx)
        throw std::runtime_error("the conversations in the cache use " + std::to_string(ctx_in_use()) + " tokens, more than " +
                                 std::to_string(new_ctx) + ": start a new chat first, or choose a longer context");
    const Hparams& hp = hp_;
    const int nl_all = hp.n_layer + (mtp_ ? 1 : 0), n_seq = n_seq_max();
    // 1. what to keep, in RAM
    struct Kept { std::vector<uint8_t> k, v; std::vector<std::vector<uint8_t>> conv, ssm, ple, ink; };
    const int n_all = nl_all + (int)loop_slots_.size();          // (Inkling 2: the loop's later passes after the rest)
    std::vector<Kept> kept(n_all);
    // the rows in use, one conversation's after another's (or cells 0 to hi_), and back to where they belong
    struct Run { int from, to, n; };
    std::vector<Run> runs;
    if (old_region) { for (int s = 0; s < n_seq; ++s) if (seq_past(s) > 0) runs.push_back({s * old_region, s * new_region, seq_past(s)}); }
    else if (hi_ > 0) runs.push_back({0, 0, hi_});
    auto get_rows = [&](Tensor* t) {
        const size_t row = t->nb[2];
        size_t n = 0, at = 0;
        for (const Run& r : runs) n += (size_t)r.n * row;
        std::vector<uint8_t> d(n);
        for (const Run& r : runs) { tmem::read(t, d.data() + at, (size_t)r.from * row, (size_t)r.n * row); at += (size_t)r.n * row; }
        return d;
    };
    auto put_rows = [&](Tensor* t, const std::vector<uint8_t>& d, bool moved) {
        const size_t row = t->nb[2];
        size_t at = 0;
        for (const Run& r : runs) { tmem::write(t, d.data() + at, (size_t)(moved ? r.to : r.from) * row, (size_t)r.n * row); at += (size_t)r.n * row; }
    };
    auto get = [](Tensor* t, size_t bytes) { std::vector<uint8_t> d(bytes); if (bytes) tmem::read(t, d.data(), 0, bytes); return d; };
    for (int i = 0; i < n_all; ++i) {
        auto& L = i < hp.n_layer ? layers_[i] : i < nl_all ? *mtp_ : loop_slots_[i - nl_all];
        for (Tensor* t : L.ple_states) kept[i].ple.push_back(get(t, tmem::bytes(t)));
        for (Tensor* t : L.ink_states) kept[i].ink.push_back(get(t, tmem::bytes(t)));
        if (L.d4_win) {                                           // DeepSeek V4: rings whole, entries up to hi_
            for (Tensor* t : {L.d4_win, L.d4_c_rkv, L.d4_c_rgate, L.d4_i_rkv, L.d4_i_rgate, L.d4_ce, L.d4_ie})
                kept[i].conv.push_back(t ? get(t, std::min(tmem::bytes(t), t == L.d4_ce || t == L.d4_ie ?
                                                           (size_t)(hi_ / hp.d4_ratio_at(i) + 1) * t->nb[1] : tmem::bytes(t))) : std::vector<uint8_t>());
        } else if (L.recurrent) {
            for (int s = 0; s < n_seq; ++s) {
                kept[i].conv.push_back(get(L.conv_states[s], tmem::bytes(L.conv_states[s])));
                kept[i].ssm.push_back(get(L.ssm_states[s], tmem::bytes(L.ssm_states[s])));
            }
        } else if (L.k_cache && ringed(L)) {                       // rings: whole (their size doesn't change)
            kept[i].k = get(L.k_cache, tmem::bytes(L.k_cache));
            if (L.v_cache) kept[i].v = get(L.v_cache, tmem::bytes(L.v_cache));
        } else if (L.k_cache) {
            kept[i].k = get_rows(L.k_cache);
            if (L.v_cache) kept[i].v = get_rows(L.v_cache);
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
            tmem::write(L.ple_states[s], kept[i].ple[s].data(), 0, kept[i].ple[s].size());
        for (size_t s = 0; s < L.ink_states.size() && s < kept[i].ink.size(); ++s)
            tmem::write(L.ink_states[s], kept[i].ink[s].data(), 0, kept[i].ink[s].size());
        if (L.d4_win) {
            size_t j = 0;
            for (Tensor* t : {L.d4_win, L.d4_c_rkv, L.d4_c_rgate, L.d4_i_rkv, L.d4_i_rgate, L.d4_ce, L.d4_ie}) {
                const auto& d = kept[i].conv[j++];
                if (t && !d.empty()) tmem::write(t, d.data(), 0, std::min(d.size(), tmem::bytes(t)));
            }
        } else if (L.recurrent) {
            for (int s = 0; s < n_seq; ++s) {
                tmem::write(L.conv_states[s], kept[i].conv[s].data(), 0, kept[i].conv[s].size());
                tmem::write(L.ssm_states[s], kept[i].ssm[s].data(), 0, kept[i].ssm[s].size());
            }
        } else if (L.k_cache && !ringed(L)) {
            if (!kept[i].k.empty()) put_rows(L.k_cache, kept[i].k, err.empty());
            if (!kept[i].v.empty()) put_rows(L.v_cache, kept[i].v, err.empty());
        } else if (L.k_cache) {
            if (!kept[i].k.empty()) tmem::write(L.k_cache, kept[i].k.data(), 0, kept[i].k.size());
            if (!kept[i].v.empty()) tmem::write(L.v_cache, kept[i].v.data(), 0, kept[i].v.size());
        }
    }
    if (!err.empty()) throw std::runtime_error("the context stays at " + std::to_string(old_ctx) + " tokens: " + err);
    // 4. the cells: new ones free, or the unused end dropped
    cell_seq_.resize(new_ctx, -1);
    cell_pos_.resize(new_ctx, -1);
    n_free_ += new_ctx - max_ctx_;
    max_ctx_ = new_ctx;
    free_lo_ = std::min(free_lo_, max_ctx_);
    if (old_region) {
        seq_region_ = new_region;
        cell_seq_.assign(new_ctx, -1); cell_pos_.assign(new_ctx, -1);
        hi_ = 0; free_lo_ = 0;
        for (int s = 0; s < n_seq; ++s)
            for (int p = 0; p < seq_past(s); ++p) {
                const int c = s * new_region + p;
                seq_cells_[s][p] = c; cell_seq_[c] = s; cell_pos_[c] = p;
                hi_ = std::max(hi_, c + 1);
            }
    }
    // 5. compute memory for the largest graph at the new size
    qsa_upload();                                                 // (the new cache starts empty)
}

void Model::remake_kv(int new_ctx, const std::string& type) {
    engine_settle();                                              // (the new engine's queued commit first)
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (new_ctx < 256) throw std::runtime_error("the context must be at least 256 tokens");
    const int want = type == "f32" ? NT_F32 : type == "q8_0" ? NT_Q8_0 : type == "q5_0" ? NT_Q5_0 :
                     type == "q4_0" ? NT_Q4_0 : type == "f16" ? NT_F16 : -1;
    if (want < 0) throw std::runtime_error("unknown context memory type: " + type);
    if (tmem::type_packed((NumType)want) && (!flash_attn_ || hp_.head_dim % 32 != 0))
        throw std::runtime_error("a " + type + " context memory needs flash attention and whole 32-value heads");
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
    kv_f32_ = kv_t_ == NT_F32;
    cell_seq_.assign(new_ctx, -1);                                    // (all free: make_kv cleared the cache)
    cell_pos_.assign(new_ctx, -1);
    n_free_ = new_ctx;
    max_ctx_ = new_ctx;
    if (seq_region_) seq_region_ = new_ctx / n_seq / 64 * 64;
    free_lo_ = 0;
    hi_ = 0;
    qsa_upload();
    if (!err.empty()) throw std::runtime_error("the context memory stays as it was: " + err);
}

// QSA: the keys of the blocks finished so far that aren't made yet (each is made once; after a restore, all again).
void Model::qsa_make_blocks() {
    const int D = hp_.qsa_dim;
    if (host_fast()) {                                            // (each layer's by a thread of its own; the same numbers)
        struct Job { QsaLayer* Q; size_t s; int nb; std::vector<const float*> parts; };
        std::vector<Job> jobs;
        for (QsaLayer& Q : qsa_)
            for (size_t s = 0; s < Q.keys.size() && s < seq_rope_.size(); ++s) {
                const int nb = std::min((int)(Q.keys[s].size() / D), (int)seq_rope_[s].size()) / Q.ratio;
                if ((int)(Q.blocks[s].size() / D) >= nb) continue;
                Q.blocks[s].reserve((size_t)nb * D);
                jobs.push_back({&Q, s, nb, std::vector<const float*>(Q.ratio)});
            }
        par_for((int)jobs.size(), [&](int i) {
            Job& J = jobs[(size_t)i];
            QsaLayer& Q = *J.Q;
            auto& bl = Q.blocks[J.s];
            for (int bi = (int)(bl.size() / D); bi < J.nb; ++bi) {
                for (int j = 0; j < Q.ratio; ++j) J.parts[j] = Q.keys[J.s].data() + (size_t)(bi * Q.ratio + j) * D;
                bl.resize((size_t)(bi + 1) * D);
                qsa_block_key(Q, J.parts.data(), seq_rope_[J.s][bi * Q.ratio], bl.data() + (size_t)bi * D);
            }
        });
        return;
    }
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
        // (conversation 0's; every one's when each has cells of its own)
        for (size_t s = 0; s < Q.keys.size() && s < Q.blocks.size() && (s == 0 || seq_region_ > 0); ++s) {
        const std::vector<float>& k = Q.keys[s];
        const std::vector<float>& bl = Q.blocks[s];
        const int64_t D = L.qsa_kc->ne[0], n = std::min<int64_t>((int64_t)k.size() / D, seq_region_ > 0 ? seq_region_ : L.qsa_kc->ne[1]);
        if (n <= 0) continue;
        std::vector<float> rows(k.begin(), k.begin() + n * D);
        const int64_t nb = std::min<int64_t>((int64_t)bl.size() / D, n / Q.ratio);
        for (int64_t b = 0; b < nb; ++b) std::copy_n(bl.data() + b * D, D, rows.data() + (b * Q.ratio + Q.ratio - 1) * D);
        std::vector<uint16_t> h((size_t)(n * D));
        halves_of(rows.data(), h.data(), n * D);
        tmem::write(L.qsa_kc, h.data(), s * (size_t)seq_region_ * L.qsa_kc->nb[1], h.size() * sizeof(uint16_t));
        }
    }
}

void Model::qsa_upload() {
    kv_ensure(cells_end());                                       // (0.9.13: see kv_grow_)
    tlm_bk_ok_ = false;
    qsa_kc_ok_ = true;
    qsa_bk_ok_ = false;                                           // (the blocks' keys: sent before the next step that needs them)
    for (const Layer& L : layers_) {
        if (!L.qsa_kc || L.qsa < 0) continue;
        for (size_t s = 0; s < qsa_[L.qsa].keys.size() && (s == 0 || seq_region_ > 0); ++s) {
        const std::vector<float>& k = qsa_[L.qsa].keys[s];
        const int64_t D = L.qsa_kc->ne[0], n = std::min<int64_t>((int64_t)k.size() / D, seq_region_ > 0 ? seq_region_ : L.qsa_kc->ne[1]);
        if (n <= 0) continue;
        std::vector<uint16_t> h((size_t)(n * D));
        halves_of(k.data(), h.data(), n * D);
        tmem::write(L.qsa_kc, h.data(), s * (size_t)seq_region_ * L.qsa_kc->nb[1], h.size() * sizeof(uint16_t));
        }
    }
}

} // namespace tierlm
