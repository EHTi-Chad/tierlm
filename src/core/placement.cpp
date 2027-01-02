// src/core/placement.cpp: see placement.h. The decisions and their comments are load_once's (src/model/load.cpp up to
// d1ed5db), moved here unchanged in substance: tensors became indices into Input::tensors, the hardware queries
// and switches became Input fields, fprintf(stderr) became io.say.
#include "core/placement.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <sstream>

namespace tierlm::place {

// The speed of the link from pinned RAM to the card above which a big spill of context memory is streamed rather than
// whole layers moved to the CPU (GB/s). (provisional: set from the laptop's and the desktops' measured speeds)
static constexpr double kFastLinkGBs = 20;

static std::string fmt(const char* f, ...) {
    va_list a, b;
    va_start(a, f);
    va_copy(b, a);
    const int n = std::vsnprintf(nullptr, 0, f, a);
    va_end(a);
    std::string s(n > 0 ? (size_t)n : 0, '\0');
    if (n > 0) std::vsnprintf(&s[0], (size_t)n + 1, f, b);
    va_end(b);
    return s;
}

static bool by_layer_of(const Input& in) { return in.split_mode == "auto" ? !in.moe : in.split_mode != "experts"; }

static bool use_hot_of(const Input& in) {
    return (int)in.gpus.size() == 1 && !by_layer_of(in) && in.moe && in.usage.size() == (size_t)in.n_layer * in.n_expert;
}

bool live_experts(const Input& in) { return use_hot_of(in) && in.live_wanted; }

static bool ends_with(const std::string& s, const char* t) {
    const size_t n = std::strlen(t);
    return s.size() >= n && s.compare(s.size() - n, n, t) == 0;
}

Plan plan_placement(const Input& in, const Io& io) {
    Plan p;
    const std::vector<Tensor>& T = in.tensors;
    const int G = (int)in.gpus.size();                   // GPUs in use (0: CPU only)
    const bool gpu_buft = G > 0;                         // (the first card's memory type exists)
    const int E = in.n_expert;
    const int nl_all = in.nl_all;
    for (size_t i = 0; i < T.size(); ++i) {
        Item it; it.kind = kTensor; it.name = T[i].name; it.cpu_bytes = T[i].cpu_bytes;
        p.items.push_back(it);
    }
    bool tied = true;
    for (const Tensor& t : T) if (t.name == "output.weight") { tied = false; break; }

    bool kv_ram_all = in.kv_ram_env && in.kv_plain;
    std::vector<bool> kv_out(nl_all, false);                     // (a dense model on the engine: layers whose keys and values wait in RAM, see below)
    auto kv_part = [&](int il) -> size_t { return kv_ram_all || kv_out[il] ? in.kv_bytes[il] : 0; };
    auto layer_mem = [&](int il) -> size_t { return in.layer_mem[il]; };
    auto card_mem = [&](int il) -> size_t { return layer_mem(il) - kv_part(il); };   // what a layer's memory asks of VRAM
    const int kv_split_env = in.kv_split_env;
    const bool kv_split_cuda = in.kv_split_card;
    const bool kv_plain = in.kv_plain;
    const bool kv_split_on = kv_split_env == 1 || (kv_split_env == -1 && in.kv_split_opt == 1);
    const bool kv_split_want = kv_plain && (kv_split_env == 1 || (kv_split_env == -1 && (in.kv_split_opt == -1 || in.kv_split_opt == 1) && kv_split_cuda));
    size_t kv_need = 0, kv_ram_bytes = 0;
    for (int il = 0; il < nl_all; ++il) { kv_need += card_mem(il); kv_ram_bytes += kv_part(il); }

    // ---- budgets: VRAM each GPU can give to weights and the KV cache ----
    std::vector<size_t> budgets(G, 0);
    // Integrated graphics have no memory of their own: an integrated GPU gets at most 40% of the RAM that's free, and
    // what it takes comes off the RAM budget below.
    size_t igpu_taken = 0;
    for (int d = 0; d < G; ++d) {
        const size_t free = in.gpus[d].free;
        size_t avail = free;
        const bool igpu = in.gpus[d].igpu;
        if (igpu) {
            const size_t fr = in.ram_free;
            if (fr) avail = std::min(avail, (size_t)(fr * 0.4));
        }
        if (in.vram_budget_mb > 0) avail = std::min(avail, (size_t)in.vram_budget_mb << 20);
        const size_t reserve = (size_t)(in.vram_reserve_mb > 0 ? in.vram_reserve_mb : 512) << 20;   // compute memory, scratch, driver (measured after: see load)
        p.vram_reserve_mb = (int)(reserve >> 20);
        budgets[d] = avail > reserve ? avail - reserve : 0;
        if (!in.vram_forced.empty()) budgets[d] = in.vram_forced[std::min((size_t)d, in.vram_forced.size() - 1)];
        if (igpu) igpu_taken += budgets[d] + reserve;
    }
    size_t budget = G ? budgets[0] : 0;

    // ---- groups: what moves together, by priority for VRAM ----
    struct Group { int prio, layer; std::vector<int> t; size_t bytes = 0; };
    std::vector<Group> groups;
    // "auto": mixture-of-experts models keep attention (and DeltaNet) on the GPU with the experts in RAM, since
    // the CPU then only reads the few experts each token picks; dense models move whole layers.
    bool by_layer = by_layer_of(in);
    if (by_layer && in.dense_ffn && G == 1 && in.split_mode == "auto") {
        // The engine runs a feed-forward part in RAM on the CPU, everything else on the card: when the attention, the running
        // memories and the context memory fit there, only feed-forward parts go to RAM (else whole layers)
        size_t core = kv_need, parts = 0;
        for (const Tensor& t : T) {
            if (t.skip || (t.name == "token_embd.weight" && !tied) || t.name == "per_layer_token_embd.weight") continue;
            const size_t dot = t.name.compare(0, 4, "blk.") == 0 ? t.name.find('.', 4) : std::string::npos;
            const bool ffn = dot != std::string::npos && std::atoi(t.name.c_str() + 4) < in.n_layer &&
                             (t.name.compare(dot + 1, 9, "ffn_gate.") == 0 || t.name.compare(dot + 1, 7, "ffn_up.") == 0 || t.name.compare(dot + 1, 9, "ffn_down.") == 0);
            (ffn ? parts : core) += t.gpu_bytes;
        }
        // Not even that fits: the keys and values of as few layers as needed go to page-locked RAM, where the card's own kernels read and write them
        // over the bus (a word reads what the chat has filled, not the whole length). The full-length layers only: a sliding window's is small.
        // By default also while feed-forward parts would be left in RAM: a word reads all of a part's bytes, but only the filled share of a context
        // memory. Gemma 3 27B at 128K on a 16 GB card: 14 words a second against 4.5 (Dec 25). In a long chat it falls, to 8 at 28,000 tokens; from there on past about 88,000 the other way would win (worked out)
        p.ctx_short = core > budget;
        if (core + parts > budget && in.kv_layers_ram != 0 && in.kv_plain && !kv_ram_all && in.n_layer > 0) {
            const size_t big = *std::max_element(in.kv_bytes.begin(), in.kv_bytes.begin() + in.n_layer);
            int n_out = 0;
            const size_t ram = in.ram_free > ((size_t)4 << 30) ? in.ram_free - ((size_t)4 << 30) : 0;     // (page-locked: never more than there is)
            for (int il = 0; il < in.n_layer && big > 0; ++il)
                if (in.kv_bytes[il] == big && (core > budget || (in.kv_layers_ram > 0 ? n_out < in.kv_layers_ram : in.kv_layers_ram == -1 && core + parts > budget && (n_out + 1) * big <= ram))) { kv_out[il] = true; core -= big; ++n_out; }
            if (core > budget) std::fill(kv_out.begin(), kv_out.end(), false);
            else if (n_out) {
                p.kv_layers_out = n_out;
                p.kv_split_why = fmt("In use: %d layers' context memory is in RAM (%.1f GB), and the card reads it from there.", n_out, n_out * big / 1e9); p.why_set = true;
                kv_need -= n_out * big; kv_ram_bytes += n_out * big;
                io.say(fmt("context memory: %d layers' keys and values in RAM, read by the card from there (%.2f GB); the rest on the card (%.2f GB)\n", n_out, n_out * big / 1e9, kv_need / 1e9));
            }
        }
        if (core <= budget) by_layer = false;
    }
    if (!by_layer && in.kv_row && in.kv_layers_ram != 0 && G == 1 && in.split_mode == "auto") {
        // Experts beside latent attention (DeepSeek): everything but the experts has to be on the card. When it isn't all going to fit, the context
        // memory of as few layers as needed waits in page-locked RAM: a word reads what the chat has filled over the bus, a prompt copies it over once
        size_t core = kv_need;
        for (const Tensor& t : T)
            if (!t.skip && (t.name != "token_embd.weight" || tied) && t.name.find("_exps") == std::string::npos) core += t.gpu_bytes;
        const size_t ram = in.ram_free > ((size_t)4 << 30) ? in.ram_free - ((size_t)4 << 30) : 0;     // (page-locked: never more than there is)
        p.ctx_short = core > budget;
        int n_out = 0; size_t out = 0;
        for (int il = 0; il < in.n_layer; ++il)
            if (in.kv_bytes[il] > 0 && out + in.kv_bytes[il] <= ram && (core > budget || n_out < in.kv_layers_ram)) { kv_out[il] = true; core -= in.kv_bytes[il]; out += in.kv_bytes[il]; ++n_out; }
        if (n_out) {
            p.kv_layers_out = n_out;
            kv_need -= out; kv_ram_bytes += out;
            io.say(fmt("context memory: %d of %d layers' in RAM, read by the card from there (%.2f GB); the rest on the card (%.2f GB)\n", n_out, in.n_layer, out / 1e9, kv_need / 1e9));
        }
    }
    p.by_layer = by_layer;
    auto find_group = [&](int prio, int layer) -> Group& {
        for (auto& gr : groups) if (gr.prio == prio && gr.layer == layer) return gr;
        groups.push_back({prio, layer, {}, 0});
        return groups.back();
    };
    for (int ti = 0; ti < (int)T.size(); ++ti) {
        if (T[ti].skip) continue;                                        // rearranged at load instead (MLA)
        const std::string& name = T[ti].name;
        int prio = 1, layer = -1;
        bool own = false;                                                // a group of its own
        // (TIERLM_EMBD_VRAM=1, developers: the table in VRAM when it fits, to measure what its place costs)
        if (name == "token_embd.weight") { prio = tied || in.embd_vram ? 1 : 9; own = true; }   // only looked up by row: fine in RAM
        else if (name == "per_layer_token_embd.weight") { prio = 9; own = true; }   // Flash-Next's n-gram table: 16 rows a token
        else if (name == "output.weight") { prio = 1; layer = in.n_layer; own = true; }
        else if (name.compare(0, 4, "blk.") == 0) {
            layer = std::atoi(name.c_str() + 4);
            if (layer >= nl_all) continue;                               // draft (MTP) blocks: only when speculating
            const std::string rest = name.substr(name.find('.', 4) + 1);
            if (by_layer) prio = 2;                                      // the whole layer moves together
            else if (rest.find("_exps") != std::string::npos)
                // The draft block's experts go into VRAM before the model's: every guess and every catch-up runs
                // them, and left in RAM each of those calls went GPU - CPU - GPU. TIERLM_MTP_VRAM=0: after the model's.
                prio = layer == in.n_layer && in.mtp_vram_first ? 3 : 4;
            else if (rest.compare(0, 9, "ffn_gate.") == 0 || rest.compare(0, 7, "ffn_up.") == 0 || rest.compare(0, 9, "ffn_down.") == 0)
                prio = layer == in.n_layer && in.dense_ffn && in.mtp_vram_first ? 2 : 3;   // (a draft block's part: with the attention)
            else own = true;
        } else { prio = 0; own = true; }
        Group& gr = own ? (groups.push_back({prio, layer, {}, 0}), groups.back()) : find_group(prio, layer);
        gr.t.push_back(ti);
        if (gpu_buft) gr.bytes += T[ti].gpu_bytes;
    }
    // Layer mode fills VRAM from the last layer backwards, so the hand-off to the GPU happens once, and the
    // output layer (also in VRAM) follows straight on.
    std::stable_sort(groups.begin(), groups.end(), [&](const Group& a, const Group& b) {
        if (a.prio != b.prio) return a.prio < b.prio;
        if ((a.prio == 4 || (a.prio == 3 && in.dense_ffn)) && in.visits(a.layer) != in.visits(b.layer)) return in.visits(a.layer) > in.visits(b.layer);   // (experts a word needs several times first)
        return a.prio == 2 ? a.layer > b.layer : a.layer < b.layer;
    });
    std::vector<int> on_gpu, on_cpu;
    std::vector<bool> kv_gpu(nl_all, false);
    std::vector<std::vector<int>> on_dev(G);                 // per GPU
    std::vector<int> ldev(nl_all, -1);                       // per layer: the GPU holding its KV cache, or -1
    const std::vector<float>& usage = in.usage;
    auto is_bias = [&](int ti) { return ti >= 0 && ends_with(T[ti].name, ".bias") && T[ti].name.size() > 5; };
    const bool use_hot = use_hot_of(in);
    const bool live = use_hot && in.live_wanted;
    p.use_hot = use_hot;
    p.live = live;
    const size_t lend_gran = in.lend_gran;
    std::vector<std::vector<int>> hot_ids(in.n_layer);
    bool hot_decided = false;
    // Hot experts: once the attention, router and KV cache are placed, the VRAM left goes to the most-used individual
    // experts rather than to whole expert layers.
    auto choose_hot = [&]() {
        std::vector<size_t> per(in.n_layer, 0);                      // VRAM per expert, per layer
        for (const Group& gr : groups)
            if (gr.prio == 4 && gr.layer >= 0 && gr.layer < in.n_layer) {
                size_t bias = 0;                                         // (their VRAM copies are whole: taken off the budget first)
                for (int ti : gr.t)
                    if (is_bias(ti)) bias += T[ti].gpu_bytes;
                per[gr.layer] = (gr.bytes - bias) / in.experts_at(gr.layer) + 1;
                budget -= std::min(budget, bias);
            }
        struct Cand { float u; int l, e; };
        std::vector<Cand> cs;
        for (int l = 0; l < in.n_layer; ++l)
            for (int e = 0; e < in.experts_at(l); ++e)
                if (per[l] && usage[(size_t)l * E + e] > 0 && !(in.dsv4 && l < in.d4_hash))   // (V4's table-routed layers: whole)
                    cs.push_back({usage[(size_t)l * E + e], l, e});
        std::stable_sort(cs.begin(), cs.end(), [](const Cand& a, const Cand& b) { return a.u > b.u; });
        std::vector<std::vector<char>> taken(in.n_layer, std::vector<char>(E, 0));
        auto take = [&](int l, int e) {
            const size_t need = per[l] * (hot_ids[l].empty() ? 2 : 1);   // the first one also pays for the zero expert
            if (need > budget) return false;
            budget -= need;
            hot_ids[l].push_back(e);
            taken[l][e] = 1;
            return true;
        };
        // Experts that follow the conversation: every layer its smallest set first (need_part - 1, its busiest), since a layer with less has none in VRAM at all
        // (below) and then can't take a lent one either. An 8 GB card with 1.4 MB experts: 14 to 25 of 40 layers shared experts, and replies were a quarter
        // slower. TIERLM_HOT_EVEN=0: as before, by use alone
        if (live && in.hot_even) {
            const int least = std::max(1, in.n_expert_used) - 1;
            std::vector<int> order(in.n_layer);                      // (too little for all: the layers a word runs several times, then the cheapest)
            for (int l = 0; l < in.n_layer; ++l) order[l] = l;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return in.visits(a) != in.visits(b) ? in.visits(a) > in.visits(b) : per[a] < per[b]; });
            for (int l : order) {
                const int n = in.experts_at(l);
                if (!per[l] || least < 1 || n <= least || (in.dsv4 && l < in.d4_hash) || per[l] * (size_t)(least + 1) > budget) continue;
                std::vector<int> by(n);
                for (int e = 0; e < n; ++e) by[e] = e;
                std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return usage[(size_t)l * E + a] > usage[(size_t)l * E + b]; });
                for (int k = 0; k < least; ++k) take(l, by[k]);
            }
        }
        for (const Cand& c : cs) if (!taken[c.l][c.e]) take(c.l, c.e);
        // VRAM still free: the never-used experts too, layer by layer (whole layers need no split)
        // (a looped model: the layers a word runs several times first)
        for (int again = in.loop_passes > 1 ? 1 : 0; again >= 0; --again)
            for (int l = 0; l < in.n_layer; ++l)
                for (int e = 0; e < in.experts_at(l) && per[l] && (in.visits(l) > 1) == (again > 0); ++e)
                    if (!taken[l][e]) take(l, e);
        // Both parts of a split layer need at least n_used experts (the zero expert included), so each token's
        // picks can be made distinct there. Too few in VRAM: the layer stays in RAM; too few left in RAM: the
        // least-used chosen ones go back (they were taken busiest first).
        const int need_part = std::max(1, in.n_expert_used);
        for (int l = 0; l < in.n_layer; ++l) {
            int H = (int)hot_ids[l].size();
            const int E = in.experts_at(l);
            if (H == 0 || H == E) continue;
            if (H + 1 < need_part) { budget += per[l] * (H + 1); hot_ids[l].clear(); continue; }
            while (E - H + 1 < need_part) { hot_ids[l].pop_back(); budget += per[l]; --H; }
        }
        for (int l = 0; l < in.n_layer; ++l) {
            if ((int)hot_ids[l].size() == in.experts_at(l)) budget += per[l];        // complete layer: no zero expert needed
            std::sort(hot_ids[l].begin(), hot_ids[l].end());
        }
    };
    auto made = [&](int kind, int of, int layer, int experts, const std::string& name, uint64_t cpu_bytes) {
        Item it; it.kind = kind; it.of = of; it.layer = layer; it.experts = experts; it.name = name; it.cpu_bytes = cpu_bytes;
        p.items.push_back(it);
        return (int)p.items.size() - 1;
    };

    // ---- split context memory (decided once the weights' sizes are known) ----
    bool kv_split = false;
    double kv_link = 0;                                          // the link's speed, when it was measured (GB/s)
    const bool kv_split_able = kv_plain && (kv_split_cuda || kv_split_env == 1) && !kv_ram_all && by_layer && G == 1 && gpu_buft;
    if (kv_split_able) {
        size_t w = 0, mem = 0, kvb = 0;
        for (const Group& gr : groups) if (gr.prio < 9) w += gr.bytes;
        kv_ram_all = true;                                       // (card_mem: a layer's memory without its keys and values)
        for (int il = 0; il < nl_all; ++il) { mem += card_mem(il); kvb += kv_part(il); }
        kv_ram_all = false;
        char why[512];
        if (w + mem + kvb <= budget) {
            p.kv_split_why = "Not needed: the whole model and its context memory fit on the card."; p.why_set = true;
        } else if (w + mem > budget) {
            std::snprintf(why, sizeof why, "Not used: even without its context memory the model needs %.1f GB, more than the %.1f GB "
                          "tierlm can use on the card, so some layers run on the CPU.", (w + mem) / 1e9, budget / 1e9);
            p.kv_split_why = why; p.why_set = true;
        } else if (!kv_split_want && kv_split_env == -1 && in.kv_split_opt == 2) {
            p.kv_split_why = "Off for this model: Find the fastest settings measured both ways on this PC, and moving some whole "
                             "layers to the CPU was faster."; p.why_set = true;
        } else if (!kv_split_want) {
            p.kv_split_why = "Off (your setting): the model and its context memory don't all fit on the card, so some whole "
                             "layers run on the CPU, as in 0.9.7."; p.why_set = true;
        } else {
            kv_split = true;
            if (!kv_split_on) {
                // Automatic. A small spill (at most 1.5 GB and 30% of the keys and values) is streamed on any link. A bigger
                // one only over a fast link. TIERLM_LINK_GBS=x sets the speed (tests).
                const size_t spill = w + mem + kvb - budget;
                const bool small = spill <= (size_t)1536 << 20 && spill * 10 <= kvb * 3;
                if (!small) {
                    kv_link = in.link_set ? in.link_gbs : io.measure_link();
                    kv_split = kv_link >= kFastLinkGBs;
                    io.say(fmt("context memory: %.2f GB would be streamed; the link to the card runs at %.1f GB/s (%s %.0f): %s\n",
                               spill / 1e9, kv_link, kv_split ? "at least" : "under", kFastLinkGBs,
                               kv_split ? "splitting" : "moving layers instead"));
                    if (!kv_split) {
                        std::snprintf(why, sizeof why, "Off for this model and context length: about %.1f GB of context memory would have "
                                      "to be copied to the card for each word, and the link to your card measured %.0f GB/s, too slow for "
                                      "that to win in long chats. Some whole layers run on the CPU instead, as in 0.9.7.", spill / 1e9, kv_link);
                        p.kv_split_why = why; p.why_set = true;
                    }
                }
            }
        }
        if (kv_split) {
            kv_ram_all = true;
            io.say(fmt("context memory: every layer fits on the card without its keys and values (%.2f of %.2f GB); "
                       "splitting them%s\n", (w + mem) / 1e9, budget / 1e9, kv_split_env == 1 ? " (TIERLM_KV_SPLIT=1)" : ""));
        }
    }

    // ---- every group to a card or RAM ----
    if (G <= 1) {
        bool kv_decided = false, layers_full = false;
        for (const Group& gr : groups) {
            if (!by_layer && gr.prio >= 3 && !kv_decided) {                  // the KV cache goes before the FFNs
                const bool fit = gpu_buft && kv_need <= budget;
                if (fit) budget -= kv_need;
                std::fill(kv_gpu.begin(), kv_gpu.end(), fit);
                kv_decided = true;
            }
            if (use_hot && gr.prio == 4 && gr.layer >= 0 && gr.layer < in.n_layer) {
                if (!hot_decided) {
                    // (lent region: each VRAM part's own experts are mapped in whole pieces of the card's granularity,
                    // up to one more piece each than they fill; the rest of it holds lent experts)
                    if (lend_gran) budget -= std::min(budget, (size_t)in.n_layer * 3 * lend_gran);
                    choose_hot();
                    hot_decided = true;
                }
                const int H = (int)hot_ids[gr.layer].size(), E = in.experts_at(gr.layer);
                if (H == E || H == 0) { for (int ti : gr.t) (H ? on_gpu : on_cpu).push_back(ti); continue; }
                HotLayer hl;
                hl.layer = gr.layer;
                hl.ids = hot_ids[gr.layer];
                for (int ti : gr.t) {
                    const std::string& nm = T[ti].name;
                    if (is_bias(ti)) {
                        const int tv = made(kBiasCopy, ti, gr.layer, 0, nm + ".vram", T[ti].cpu_bytes);
                        on_gpu.push_back(tv);
                        on_cpu.push_back(ti);
                        hl.bias.push_back({ti, tv});
                        continue;
                    }
                    if (nm.size() < 12 || nm.compare(nm.size() - 12, 12, "_exps.weight") != 0 || T[ti].ne2 != E) {
                        on_cpu.push_back(ti);                                // not an expert matrix (Gemma 4's per-expert scale):
                        continue;                                            // whole, read where the router weights are made (CPU)
                    }
                    const int th = made(kHot, ti, gr.layer, H + 1, nm + ".hot", T[ti].nb2 * (uint64_t)(H + 1));
                    const int tc = made(kCold, ti, gr.layer, E - H + 1, nm + ".cold", T[ti].nb2 * (uint64_t)(E - H + 1));
                    on_gpu.push_back(th);                                    // (or the lent region: the loader decides)
                    on_cpu.push_back(tc);
                    hl.parts.push_back({ti, th, tc});
                }
                const std::string b = "blk." + std::to_string(gr.layer) + ".tier_";
                const uint64_t mb = (uint64_t)in.n_expert * 4;                         // [1, E] of I32 or F32
                hl.map_hot = made(kMapHot, -1, gr.layer, 0, b + "map_hot", mb);
                hl.map_cold = made(kMapCold, -1, gr.layer, 0, b + "map_cold", mb);
                hl.mask = made(kMask, -1, gr.layer, 0, b + "mask", mb);
                on_cpu.push_back(hl.map_hot); on_cpu.push_back(hl.map_cold); on_cpu.push_back(hl.mask);
                hl.map_hot_g = made(kMapHotG, -1, gr.layer, 0, b + "map_hot_g", mb);
                hl.hot_bias_g = made(kHotBiasG, -1, gr.layer, 0, b + "hot_bias_g", mb);
                hl.hot_mask_g = made(kHotMaskG, -1, gr.layer, 0, b + "hot_mask_g", mb);
                on_gpu.push_back(hl.map_hot_g); on_gpu.push_back(hl.hot_bias_g); on_gpu.push_back(hl.hot_mask_g);
                p.hot.push_back(hl);
                continue;
            }
            size_t need = gr.bytes + (by_layer && gr.prio == 2 && gr.layer >= 0 && gr.layer < nl_all ? card_mem(gr.layer) : 0);
            bool gpu = gpu_buft && gr.prio < 9 && need <= budget && !(gr.prio == 2 && layers_full);
            if (gr.prio == 2 && !gpu) layers_full = true;                    // keep the VRAM layers contiguous
            if (gpu) budget -= need;
            if (gpu && by_layer && gr.prio == 2 && gr.layer >= 0 && gr.layer < nl_all) kv_gpu[gr.layer] = true;
            for (int ti : gr.t) (gpu ? on_gpu : on_cpu).push_back(ti);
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
            if (d >= 0) { budgets[d] -= need; for (int ti : gr.t) on_dev[d].push_back(ti); if (layer_group) ldev[gr.layer] = d; }
            else for (int ti : gr.t) on_cpu.push_back(ti);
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
            for (int ti : gr.t) (d >= 0 ? on_dev[d] : on_cpu).push_back(ti);
        }
    }
    if (G > 1) for (int i = 0; i < nl_all; ++i) kv_gpu[i] = ldev[i] >= 0;
    for (bool k : kv_gpu) p.kv_gpu_layers += k;
    p.kv_on_gpu = gpu_buft && p.kv_gpu_layers == nl_all;
    p.kv_ram.assign(nl_all, false);
    for (int il = 0; il < nl_all; ++il) if (kv_out[il]) { p.kv_ram[il] = true; p.kv_on_gpu = false; }
    if (kv_ram_all) {
        for (int il = 0; il < nl_all; ++il) p.kv_ram[il] = kv_part(il) > 0;
        p.kv_on_gpu = false;
        if (kv_split) {
            // the VRAM left after every layer: keys and values back on the card, from the last layer down, while they fit
            size_t on = 0, off = 0;
            int n_on = 0, n_off = 0;
            for (int il = nl_all - 1; il >= 0; --il) {
                const size_t b = kv_part(il);
                if (!b) continue;
                if (b <= budget) { budget -= b; p.kv_ram[il] = false; on += b; ++n_on; }
                else { off += b; ++n_off; }
            }
            p.kv_stream = true;
            p.kv_streamed = off;
            io.say(fmt("context memory: %d layers' keys and values on the card (%.2f GB), %d in pinned RAM streamed to the card "
                       "each step (%.2f GB)\n", n_on, on / 1e9, n_off, off / 1e9));
            char why[512];
            const std::string over = kv_link > 0 ? ", over a link that measured " + std::to_string((int)std::lround(kv_link)) + " GB/s" : "";
            std::snprintf(why, sizeof why, "On: every layer of the model is on the card. Its context memory doesn't all fit beside "
                          "them, so %.1f GB of it waits in RAM and is copied to the card as each word is written%s. Short chats run "
                          "at full speed; long ones slow a little as the copy grows. Without this, whole layers would run on the CPU.",
                          off / 1e9, over.c_str());
            p.kv_split_why = why; p.why_set = true;
        } else
            io.say(fmt("context memory: %.2f GB of keys and values in RAM, attention over them on the CPU (TIERLM_KV_RAM=1)\n",
                       kv_ram_bytes / 1e9));
    }

    // ---- the SSD tier: what doesn't fit in RAM is read from a drive as it's used ----
    // The weights left for RAM are checked against the RAM there is (less a margin for Windows and the other
    // programs). If they don't fit, whole groups of them are memory-mapped from a file instead of loaded: the
    // least-used expert layers first, then, for models without experts or still too big, the first layers. A layer
    // whose experts are split for the hot-expert placement keeps its RAM part in RAM (that part isn't laid out as
    // in the file). TIERLM_SSD_LAYERS=n (tests): exactly n groups go to the drive, whatever fits.
    std::vector<int> on_ssd, cold_inplace;
    {
        auto in_file = [&](int item) { return item < (int)T.size() && T[item].in_file; };
        size_t ram_need = 0;
        for (int it : on_cpu) ram_need += p.items[it].cpu_bytes;
        size_t free_ram = in.ram_free, total_ram = in.ram_total;
        free_ram = free_ram > igpu_taken ? free_ram - igpu_taken : 0;   // what integrated graphics borrow is RAM too
        // (and the RAM free now decides what goes to the drive there, not the PC's whole RAM: NemoChonk on a 64 GB PC's built-in Radeon kept 40.8 GB
        // for 23.7 GB of room, and Windows paged it)
        const bool free_decides = in.cold_when_short || igpu_taken > 0;
        size_t ram_budget = 0;
        if (in.ram_budget_mb > 0) ram_budget = (size_t)in.ram_budget_mb << 20;
        else if (free_ram) {
            // The margin is for programs opened after the load: what's open now is already out of free_ram. 3 GB or 12%
            // of RAM; ram_keep_mb (the setup screen's "RAM to keep free") sets it by hand.
            const size_t margin = in.ram_keep_mb > 0 ? (size_t)in.ram_keep_mb << 20 : std::max((size_t)3 << 30, (size_t)(total_ram * 0.12));
            // the KV cache and compute memory of the layers on the CPU come out of RAM too
            size_t kv_ram = 0;
            for (int il = 0; il < nl_all; ++il) kv_ram += kv_gpu[il] ? kv_part(il) : layer_mem(il);
            const size_t other = margin + kv_ram + ((size_t)1 << 30);
            ram_budget = free_ram > other ? free_ram - other : 0;
            // and what Windows can still promise (RAM and page file together, less what programs have asked for
            // already), less 4 GB: near that limit Windows grows the page file and pages programs out
            if (in.commit_known && in.commit_avail > 0) {
                const size_t commit_left = in.commit_avail > ((uint64_t)4 << 30) ? (size_t)(in.commit_avail - ((uint64_t)4 << 30)) : 0;
                if (commit_left < ram_budget) {
                    io.say(fmt("RAM: Windows can promise %.1f GB more (programs have asked for %.1f of %.1f GB, page file included): "
                               "keeping the model's RAM part under %.1f GB\n", in.commit_avail / 1e9,
                               (in.commit_total - in.commit_avail) / 1e9, in.commit_total / 1e9, commit_left / 1e9));
                    ram_budget = commit_left;
                }
            }
            // (0 means "not known" below: with nothing to spare, the SSD tier was off and everything went into RAM that wasn't there)
            if (!ram_budget) ram_budget = 1;
        }
        const int forced = in.ssd_layers_forced;
        const int force_cold = in.cold_forced;   // tests
        // A table looked up by row (the n-gram table) can fit the budget and still leave the PC too little RAM to work in: on
        // a 31 GB PC with 28 GB free, Qwen4 UD-Q4_K_M's table left 0.04 GB at the worst moment of the load, and replies ran at
        // 34 to 58 tok/s against about 90 with the table on the drive, where its few rows a step cost little. So it goes to
        // the drive when that leaves the room the loader wants for pinning the experts (kPinRoom), and RAM doesn't otherwise.
        // (TIERLM_TABLE_PIN=0: as before)
        size_t table_budget = ram_budget;
        if (in.table_pin && forced < 0 && free_ram && !p.hot.empty() && !in.gpus.empty() && !in.gpus[0].igpu) {
            const size_t room = (size_t)kPinRoom + ((size_t)1 << 30);   // (1 GB: as p.ram_need below)
            size_t table = 0;
            for (int it : on_cpu) if (p.items[it].name == "per_layer_token_embd.weight" && in_file(it)) table += p.items[it].cpu_bytes;
            if (table && ram_need + room > free_ram && ram_need - table + room <= free_ram) table_budget = std::min(ram_budget, free_ram - room);
        }
        const bool want = in.ssd != 0 && !in.ssd_off && (table_budget < ram_budget || forced > 0 || force_cold > 0 || (in.ssd == 1 && ram_budget && ram_need > ram_budget) ||
                                           (in.ssd < 0 && ram_budget && ram_need > ram_budget));
        if (want) {
            // Groups that can go: per layer, its expert tensors (MoE), else all of its weights; in the file's layout.
            struct Cand { int layer; bool experts; float use; std::vector<int> t; size_t bytes = 0; };
            std::map<std::pair<int, int>, Cand> cand;                 // (0 experts / 1 other, layer)
            std::vector<Cand> first;                                  // tables looked up by row: the drive suits them best
            for (int it : on_cpu) {
                const std::string& n = p.items[it].name;
                if (n == "per_layer_token_embd.weight" && in_file(it)) {
                    Cand c; c.layer = -1; c.experts = true; c.use = -1; c.t.push_back(it); c.bytes = T[it].nbytes;
                    first.push_back(c);
                    continue;
                }
                if (n.compare(0, 4, "blk.") != 0 || n.find("tier_") != std::string::npos || !in_file(it) || T[it].bf16_conv) continue;
                if (is_bias(it < (int)T.size() ? it : -1)) continue;     // (gpt-oss: a few MB, and split layers have VRAM copies the loader fills from them)
                if (n.size() > 5 && (n.compare(n.size() - 5, 5, ".cold") == 0 || n.compare(n.size() - 4, 4, ".hot") == 0)) continue;
                const int l = std::atoi(n.c_str() + 4);
                const bool ex = n.find("_exps") != std::string::npos;
                Cand& c = cand[{ex ? 0 : 1, l}];
                c.layer = l; c.experts = ex;
                c.t.push_back(it);
                c.bytes += T[it].nbytes;
            }
            std::vector<Cand> order;
            for (auto& [k, c] : cand) {
                c.use = 0;
                if (c.experts && usage.size() == (size_t)in.n_layer * E && c.layer < in.n_layer)
                    for (int e = 0; e < E; ++e) c.use += usage[(size_t)c.layer * E + e];
                order.push_back(c);
            }
            std::stable_sort(order.begin(), order.end(), [&](const Cand& a, const Cand& b) {
                if (a.experts != b.experts) return a.experts;            // expert layers first
                if (a.use != b.use) return a.use < b.use;                // the least used first
                if (in.visits(a.layer) != in.visits(b.layer)) return in.visits(a.layer) < in.visits(b.layer);
                return a.layer < b.layer;
            });
            order.insert(order.begin(), first.begin(), first.end());
            std::set<int> moved;
            std::set<int> ssd_layer_set;
            int taken = 0;
            const size_t ram_all = ram_need;                          // (every weight the card leaves, before any goes to the drive)
            // Every expert layer through the RAM pool (Input::pool_whole), but for one whose experts are larger than the rest: the pool's places are all
            // one size, so it stays whole in RAM while such layers take no more than a quarter of what there is
            size_t usual = 0, odd = 0;
            if (in.pool_whole && forced < 0 && force_cold <= 0 && ram_all > ram_budget) {
                std::vector<size_t> by;
                for (const Cand& c : order) if (c.experts && c.layer >= 0) by.push_back(c.bytes / (size_t)std::max(1, in.experts_at(c.layer)));
                if (!by.empty()) { std::sort(by.begin(), by.end()); usual = by[by.size() / 2]; p.pool_whole = true; }
            }
            auto larger = [&](const Cand& c) { return c.bytes / (size_t)std::max(1, in.experts_at(c.layer)) > usual + usual / 16; };
            if (p.pool_whole) for (const Cand& c : order) if (c.experts && c.layer >= 0 && larger(c)) odd += c.bytes;
            for (const Cand& c : order) {
                if (p.pool_whole && c.experts && c.layer >= 0 && larger(c) && odd <= ram_budget / 4) continue;
                // Tables looked up by row (the n-gram table) go to the drive once RAM is short; expert layers only when
                // they can't fit at all (more than the PC's RAM less 6 GB or 12%), and never past what Windows can
                // promise. Below 48 GB of RAM not at all: there expert layers go to the drive like the rest.
                const size_t keep = std::max((size_t)6 << 30, (size_t)(total_ram * 0.12));
                size_t relaxed = total_ram >= ((size_t)48 << 30) && total_ram > keep && !igpu_taken ? total_ram - keep : 0;
                if (in.commit_known && in.commit_avail > 0) relaxed = std::min(relaxed, in.commit_avail > ((uint64_t)4 << 30) ? (size_t)(in.commit_avail - ((uint64_t)4 << 30)) : (size_t)0);
                // (a model that reads from the drive whatever RAM does, on the engine: the RAM free now decides. Nemotron 3 Ultra filled a 64 GB PC to
                // its last 0.6 GB, and Windows paged its experts out and in again)
                if (in.cold_when_short && ram_all > relaxed) relaxed = 0;
                if (!(p.pool_whole && c.experts && c.layer >= 0))
                if (forced >= 0 ? taken >= forced : ram_need <= (c.layer < 0 ? table_budget : std::max(ram_budget, relaxed))) break;
                for (int it : c.t) { moved.insert(it); on_ssd.push_back(it); ram_need -= std::min(ram_need, (size_t)p.items[it].cpu_bytes); }
                if (c.layer >= 0) ssd_layer_set.insert(c.layer); else p.ssd_ngram = true;
                ++taken;
            }
            if (!moved.empty()) {
                std::vector<int> keep;
                for (int it : on_cpu) if (!moved.count(it)) keep.push_back(it);
                on_cpu.swap(keep);
            }
            // Still too much, and the layers are split between VRAM and RAM (their RAM parts are made at load, so they
            // aren't in the file to read from): the least-used layers' RAM parts become the file's own expert tensors,
            // read where they are, as used. Only when it can't fit at all (more than the PC's RAM less 3 GB).
            // (cold_when_short: the RAM free now decides. The rest would be loaded into RAM that isn't there, and paged)
            const bool cannot_fit = (total_ram && ram_need + ((size_t)3 << 30) > total_ram) || (free_decides && ram_budget && ram_need > ram_budget) || p.pool_whole;
            if (((forced < 0 && cannot_fit && force_cold != 0) || force_cold > 0) && !p.hot.empty()) {   // (TIERLM_COLD_MAPPED=0: never)
                std::map<int, HotLayer*> by_id;                       // (load_once kept them in a map by layer)
                for (HotLayer& hl : p.hot) by_id[hl.layer] = &hl;
                struct Cold { float use; int layer; size_t bytes; };
                std::vector<Cold> cs;
                for (auto& [l, hlp] : by_id) {
                    const HotLayer& hl = *hlp;
                    bool ok = true;
                    size_t bytes = 0;
                    for (const HotPart& sp : hl.parts) {
                        if (!in_file(sp.orig) || !T[sp.orig].aligned32) ok = false;
                        bytes += p.items[sp.cold].cpu_bytes;
                    }
                    if (!ok) continue;
                    float use = 0;
                    std::vector<char> hot(E, 0);
                    for (int e : hl.ids) hot[e] = 1;
                    for (int e = 0; e < E; ++e) if (!hot[e]) use += usage[(size_t)l * E + e];
                    cs.push_back({use, l, bytes});
                }
                std::stable_sort(cs.begin(), cs.end(), [](const Cold& a, const Cold& b) { return a.use < b.use; });
                std::set<int> gone;
                for (const Cold& c : cs) {
                    if (force_cold > 0 ? p.cold_mapped_layers >= force_cold : !in.cold_all && ram_need <= ram_budget) break;
                    HotLayer& hl = *by_id[c.layer];
                    for (HotPart& sp : hl.parts) { gone.insert(sp.cold); cold_inplace.push_back(sp.orig); sp.cold = sp.orig; }
                    hl.cold_mapped = true;
                    p.cold_order.push_back(c.layer);
                    ram_need -= std::min(ram_need, c.bytes);
                    ++p.cold_mapped_layers;
                }
                if (!gone.empty()) {
                    std::vector<int> keep;
                    for (int it : on_cpu) if (!gone.count(it)) keep.push_back(it);
                    on_cpu.swap(keep);
                    io.say(fmt("RAM: the experts in RAM of %d split layers are read from the model's file as used "
                               "(RAM is too small to hold them all)\n", p.cold_mapped_layers));
                }
            }
            p.ssd_planned = true;
            p.ssd_layers = (int)ssd_layer_set.size();
            if (forced < 0 && ram_need > ram_budget)
                io.say(fmt("note: the weights left for RAM (%.1f GB) are still more than it has room for (%.1f GB)\n",
                           ram_need / 1e9, ram_budget / 1e9));
        }
        if (!on_cpu.empty()) {
            p.ram_set = true;
            p.ram_need = ram_need + ((size_t)1 << 30);
            p.ram_free = free_ram;
            if (in.test_ram_free_set) p.ram_free = (uint64_t)in.test_ram_free_mb << 20;   // tests: the warning
        }
    }
    p.on_dev = std::move(on_dev);
    p.on_cpu = std::move(on_cpu);
    p.on_ssd = std::move(on_ssd);
    p.cold_inplace = std::move(cold_inplace);
    p.hot_ids = std::move(hot_ids);
    p.kv_gpu = std::move(kv_gpu);
    p.ldev = std::move(ldev);
    p.kv_ram_all = kv_ram_all;
    p.kv_split = kv_split;
    return p;
}

// ---- recorded inputs ----
// One "key value..." line each; strings last on their line. Tensors: "tensor <gpu_bytes> <cpu_bytes> <nbytes> <ne2> <nb2>
// <skip> <in_file> <aligned32> <bf16_conv> <name>".

static void put_u64s(std::ostringstream& o, const char* k, const std::vector<uint64_t>& v) {
    o << k << ' ' << v.size();
    for (uint64_t x : v) o << ' ' << x;
    o << '\n';
}

std::string write_input(const Input& in) {
    std::ostringstream o;
    o.precision(17);
    o << "tierlm-placement-input 1\n";
    for (const Gpu& g : in.gpus) o << "gpu " << g.free << ' ' << g.total << ' ' << (int)g.igpu << '\n';
    o << "ram " << in.ram_free << ' ' << in.ram_total << '\n';
    o << "commit " << (int)in.commit_known << ' ' << in.commit_avail << ' ' << in.commit_total << '\n';
    o << "lend_gran " << in.lend_gran << '\n';
    o << "vram " << in.vram_budget_mb << ' ' << in.vram_reserve_mb << '\n';
    put_u64s(o, "vram_forced", in.vram_forced);
    o << "split_mode " << in.split_mode << '\n';
    o << "flags " << (int)in.live_wanted << ' ' << (int)in.embd_vram << ' ' << (int)in.mtp_vram_first << ' ' << (int)in.kv_ram_env << ' ' << (int)in.dense_ffn << ' ' << (int)in.table_pin << ' ' << in.kv_layers_ram << ' ' << (int)in.kv_row << ' ' << (int)in.hot_even << '\n';
    o << "kv_split " << in.kv_split_env << ' ' << in.kv_split_opt << ' ' << (int)in.kv_split_card << ' ' << (int)in.link_set << ' ' << in.link_gbs << '\n';
    o << "ram_settings " << in.ram_budget_mb << ' ' << in.ram_keep_mb << ' ' << in.ssd << ' ' << in.ssd_layers_forced << ' '
      << (int)in.ssd_off << ' ' << in.cold_forced << ' ' << (int)in.test_ram_free_set << ' ' << in.test_ram_free_mb << '\n';
    o << "model " << in.n_layer << ' ' << in.n_expert << ' ' << in.n_expert_used << ' ' << in.nl_all << ' ' << in.d4_hash << ' '
      << (int)in.moe << ' ' << (int)in.mamba << ' ' << (int)in.dsv4 << ' ' << (int)in.kv_plain << '\n';
    if (in.loop_passes > 1) o << "loop " << in.loop_lo << ' ' << in.loop_hi << ' ' << in.loop_passes << '\n';
    put_u64s(o, "layer_mem", in.layer_mem);
    put_u64s(o, "kv_bytes", in.kv_bytes);
    o << "usage " << in.usage.size();
    for (float u : in.usage) o << ' ' << u;
    o << '\n';
    for (const Tensor& t : in.tensors)
        o << "tensor " << t.gpu_bytes << ' ' << t.cpu_bytes << ' ' << t.nbytes << ' ' << t.ne2 << ' ' << t.nb2 << ' ' << (int)t.skip << ' '
          << (int)t.in_file << ' ' << (int)t.aligned32 << ' ' << (int)t.bf16_conv << ' ' << t.name << '\n';
    o << "end\n";
    return o.str();
}

bool read_input(const std::string& text, Input& in, std::string& why) {
    in = Input();
    std::istringstream s(text);
    std::string line;
    bool head = false, end = false;
    auto u64s = [](std::istringstream& l, std::vector<uint64_t>& v) {
        size_t n = 0; l >> n; v.resize(n);
        for (auto& x : v) l >> x;
    };
    while (std::getline(s, line)) {
        std::istringstream l(line);
        std::string k;
        l >> k;
        int a = 0, b = 0, c = 0, d = 0;
        if (k == "tierlm-placement-input") { l >> a; head = a == 1; }
        else if (k == "gpu") { Gpu g; l >> g.free >> g.total >> a; g.igpu = a; in.gpus.push_back(g); }
        else if (k == "ram") l >> in.ram_free >> in.ram_total;
        else if (k == "commit") { l >> a >> in.commit_avail >> in.commit_total; in.commit_known = a; }
        else if (k == "lend_gran") l >> in.lend_gran;
        else if (k == "vram") l >> in.vram_budget_mb >> in.vram_reserve_mb;
        else if (k == "vram_forced") u64s(l, in.vram_forced);
        else if (k == "split_mode") l >> in.split_mode;
        else if (k == "flags") { l >> a >> b >> c >> d; in.live_wanted = a; in.embd_vram = b; in.mtp_vram_first = c; in.kv_ram_env = d; int e = 0; if (l >> e) in.dense_ffn = e != 0; if (l >> e) in.table_pin = e != 0; if (l >> e) in.kv_layers_ram = e; if (l >> e) in.kv_row = e != 0; if (l >> e) in.hot_even = e != 0; l.clear(); }
        else if (k == "kv_split") { l >> in.kv_split_env >> in.kv_split_opt >> a >> b >> in.link_gbs; in.kv_split_card = a; in.link_set = b; }
        else if (k == "ram_settings") { l >> in.ram_budget_mb >> in.ram_keep_mb >> in.ssd >> in.ssd_layers_forced >> a >> in.cold_forced >> b >> in.test_ram_free_mb; in.ssd_off = a; in.test_ram_free_set = b; }
        else if (k == "model") { l >> in.n_layer >> in.n_expert >> in.n_expert_used >> in.nl_all >> in.d4_hash >> a >> b >> c >> d; in.moe = a; in.mamba = b; in.dsv4 = c; in.kv_plain = d; }
        else if (k == "loop") l >> in.loop_lo >> in.loop_hi >> in.loop_passes;
        else if (k == "layer_mem") u64s(l, in.layer_mem);
        else if (k == "kv_bytes") u64s(l, in.kv_bytes);
        else if (k == "usage") { size_t n = 0; l >> n; in.usage.resize(n); for (auto& u : in.usage) l >> u; }
        else if (k == "tensor") {
            Tensor t; int sk, inf, al, bf;
            l >> t.gpu_bytes >> t.cpu_bytes >> t.nbytes >> t.ne2 >> t.nb2 >> sk >> inf >> al >> bf >> t.name;
            t.skip = sk; t.in_file = inf; t.aligned32 = al; t.bf16_conv = bf;
            in.tensors.push_back(t);
        } else if (k == "end") { end = true; break; }
        else if (!k.empty()) { why = "unknown line: " + line; return false; }
        if (l.fail()) { why = "bad line: " + line; return false; }
    }
    if (!head || !end) { why = head ? "no end line" : "not a placement input"; return false; }
    if ((int)in.layer_mem.size() != in.nl_all || (int)in.kv_bytes.size() != in.nl_all) { why = "per-layer sizes don't match nl_all"; return false; }
    return true;
}

std::string write_plan(const Plan& p) {
    std::ostringstream o;
    auto list = [&](const char* k, const std::vector<int>& v) {
        o << k;
        for (int x : v) o << ' ' << p.items[x].name;
        o << '\n';
    };
    o << "tierlm-placement-plan 1\n";
    o << "mode " << (p.by_layer ? "layers" : "experts") << " hot " << (int)p.use_hot << " live " << (int)p.live << " reserve_mb " << p.vram_reserve_mb << '\n';
    for (size_t d = 0; d < p.on_dev.size(); ++d) { o << "gpu" << d; list("", p.on_dev[d]); }
    list("ram", p.on_cpu);
    list("ssd", p.on_ssd);
    list("cold_inplace", p.cold_inplace);
    for (const HotLayer& h : p.hot) {
        o << "split " << h.layer << " ids";
        for (int e : h.ids) o << ' ' << e;
        o << " cold_mapped " << (int)h.cold_mapped << '\n';
    }
    o << "kv_gpu";
    for (bool k : p.kv_gpu) o << ' ' << (int)k;
    o << "\nldev";
    for (int d : p.ldev) o << ' ' << d;
    o << "\nkv_ram";
    for (bool k : p.kv_ram) o << ' ' << (int)k;
    o << "\nkv " << (int)p.kv_ram_all << ' ' << (int)p.kv_split << ' ' << (int)p.kv_stream << ' ' << p.kv_streamed << ' ' << p.kv_gpu_layers << ' '
      << (int)p.kv_on_gpu << '\n';
    if (p.why_set) o << "kv_split_why " << p.kv_split_why << '\n';
    o << "ssd " << (int)p.ssd_planned << ' ' << p.ssd_layers << ' ' << p.cold_mapped_layers << ' ' << (int)p.ssd_ngram << '\n';
    o << "ram " << (int)p.ram_set << ' ' << p.ram_need << ' ' << p.ram_free << '\n';
    o << "end\n";
    return o.str();
}

} // namespace tierlm::place
