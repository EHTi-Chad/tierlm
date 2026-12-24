// Prints the last-position logits for a list of token ids. Used by the tests.
//   tierlm-logits model.gguf id [id ...]          whole sequence in one call
//   tierlm-logits model.gguf --step id [id ...]   first id alone, then one id per call (exercises the KV cache)
//   tierlm-logits model.gguf --rollback B KEEP id [id ...]
//       speculative undo: the last B+1 ids are a batch of B (evaluated as an undoable check) and one final id. Only
//       the first KEEP of the batch are accepted; the output must equal plain evaluation of the ids without the
//       other B-KEEP.
//       (an id written @file stands for the ids in that file: a long prompt)
//   tierlm-logits model.gguf --mtp id [id ...]       the MTP draft block's prediction after the last id (fed with the
//                                                   model's hidden states; position 0 gets zeros)
//   tierlm-logits model.gguf --mtp-step id [id ...]  the same, running the draft block one position at a time
//   tierlm-logits model.gguf --fidelity TYPE id [id ...]  the fidelity check (fidelity.h): the ids read with a 16-bit
//       context memory and with a TYPE one (q8_0, q5_0, q4_0); prints the top-word match, mean KL, 99th-percentile KL
//   tierlm-logits model.gguf --gen N id [id ...]      N tokens of greedy generation after the ids (prints their ids)
//   tierlm-logits model.gguf --gen-spec N id [id ...] the same with speculative decoding (MTP draft block). With
//       TIERLM_DRAFT_SCRIPT=t1,t2,... the guesses come from that list (the expected continuation) instead, with every
//       TIERLM_DRAFT_CORRUPT-th one changed, so that both accepted and rejected guesses are exercised.
// Referee switches (rebuild/referee; none of them changes anything when unset):
//   TIERLM_CTX=N          reserve a context of N tokens (at least what the run needs), as a server started with -c N
//   TIERLM_TIMING=1       "time: ..." lines on stderr (steady clock): load, prompt, reply / steps, in seconds
//   TIERLM_TEXT_SPECIAL=1 with TIERLM_TEXT: control tokens in the text (<|im_start|> ...) are read as control tokens
//   TIERLM_IDS_ONLY=1     with TIERLM_TEXT: print the ids (one line) and stop, without loading the weights
//   TIERLM_LOOKUP_MIN=M   prompt lookup's shortest match (default 2; tierlm-server uses 3)
//   TIERLM_SAMPLE_TOPP=P  with TIERLM_SAMPLE_RUNS: after the TOPK cut, keep the likeliest tokens up to probability P
//   TIERLM_SAMPLE_SPEC=1  with TIERLM_SAMPLE_RUNS and --gen-spec: the same guessing settings as a greedy --gen-spec
//                         (TIERLM_LOOKUP, TIERLM_LOOKUP_MIN), and its stats line with lookup
//   TIERLM_STEP_MARK=1    with --step: "step-pos T" on stderr before each position's step (to tell traces apart)
//   TIERLM_SHOW_HOMES=1   "home ..." lines: where each layer's weights and context memory were placed, exact bytes
#include "model.h"
#include "speculate.h"
#include "tokenizer.h"
#include "fidelity.h"
#include "gguf.h"
#include <fstream>
#include <sstream>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>
#include <chrono>
#include "ggml-backend.h"
#include "backends.h"

using namespace tierlm;

namespace {
using clk = std::chrono::steady_clock;
double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }
const bool timing = std::getenv("TIERLM_TIMING") != nullptr;

// The logits, one a line, flushed before main returns. No logits at all is an error, not an empty output with exit 0:
// on the first GPU run (RTX 5090, Windows) several runs printed nothing and exited 0, and the tests could only crash
// on a 0-length array. (Flushed here so nothing printed can be lost to a teardown that ends the process early.)
int print_logits(const std::vector<std::vector<float>>& rows, const char* what) {
    for (size_t s = 0; s < rows.size(); ++s)
        if (rows[s].empty()) {
            std::fprintf(stderr, "error: no logits for %s%s (the model's step returned none)\n", what,
                         rows.size() > 1 ? (" (conversation " + std::to_string(s) + ")").c_str() : "");
            return 1;
        }
    for (const auto& r : rows) for (float v : r) std::printf("%.6g\n", v);
    std::fflush(stdout);
    return 0;
}
}

// one line: the position and the K likeliest next tokens with their log-probabilities, "t id:lp id:lp ..."
static void print_top(const std::vector<float>& l, size_t t, int K) {
    float mx = l[0];
    for (float v : l) mx = std::max(mx, v);
    double se = 0;
    for (float v : l) se += std::exp((double)v - mx);
    const double lse = mx + std::log(se);
    std::vector<int> ord(l.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = (int)i;
    std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) { return l[a] > l[b]; });
    std::printf("%zu", t);
    for (int k = 0; k < K; ++k) std::printf(" %d:%.6f", ord[k], l[ord[k]] - lse);
    std::printf("\n");
}

int main(int argc, char** argv) {
    const auto t_start = clk::now();
    if (argc < 3) { std::fprintf(stderr, "usage: %s model.gguf [--step] id [id ...]\n", argv[0]); return 1; }
    try {
        bool step = !std::strcmp(argv[2], "--step");
        const bool rollback = !std::strcmp(argv[2], "--rollback");
        const bool mtp = !std::strcmp(argv[2], "--mtp"), mtp_step = !std::strcmp(argv[2], "--mtp-step");
        const bool gen = !std::strcmp(argv[2], "--gen"), gen_spec = !std::strcmp(argv[2], "--gen-spec");
        // --parallel K: K conversations made from the ids (conversation s: the ids rotated by 3s, s fewer of them),
        // computed together in mixed steps (see below); prints each one's last logits, conversation 0 first.
        const int par = !std::strcmp(argv[2], "--parallel") ? std::atoi(argv[3]) : 0;
        const std::string fid = !std::strcmp(argv[2], "--fidelity") ? argv[3] : "";
        const int n_gen = gen || gen_spec ? std::atoi(argv[3]) : 0;
        int nb = 0, keep = 0, first = step || mtp || mtp_step ? 3 : gen || gen_spec || par || !fid.empty() ? 4 : 2;
        if (rollback) { nb = std::atoi(argv[3]); keep = std::atoi(argv[4]); first = 5; }
        std::vector<int32_t> ids;
        for (int i = first; i < argc; ++i) {
            if (argv[i][0] != '@') { ids.push_back(std::atoi(argv[i])); continue; }
            std::ifstream f(argv[i] + 1);                                    // @file: ids from a file (a long prompt)
            if (!f) throw std::runtime_error(std::string("can't open ") + (argv[i] + 1));
            for (int32_t t; f >> t;) ids.push_back(t);
        }
        // TIERLM_TEXT=file (tests): the ids are that file's text in the model's own tokenizer (any ids given are ignored)
        if (const char* tf = std::getenv("TIERLM_TEXT")) {
            std::ifstream f(tf, std::ios::binary);
            if (!f) throw std::runtime_error(std::string("can't open ") + tf);
            std::stringstream ss; ss << f.rdbuf();
            ids = Tokenizer::from_gguf(argv[1]).encode(ss.str(), std::getenv("TIERLM_TEXT_SPECIAL") != nullptr);
            std::fprintf(stderr, "TIERLM_TEXT: %zu tokens\n", ids.size());
            if (std::getenv("TIERLM_IDS_ONLY")) {
                for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? " %d" : "%d", ids[i]);
                std::printf("\n");
                return 0;
            }
        }
        // Test hooks: TIERLM_RPC=host:port adds an RPC device (seen as a GPU); TIERLM_VRAM_MB limits the VRAM
        // the tier loader may use, forcing a model to be split between the device and RAM.
        load_backends();
        if (const char* ep = std::getenv("TIERLM_RPC"))
            if (!add_rpc_server(ep)) throw std::runtime_error("TIERLM_RPC needs a build with -DGGML_RPC=ON");
        LoadOptions o;
        o.max_ctx = std::max<int>(512, (int)ids.size() + 8);
        if (const char* v = std::getenv("TIERLM_VRAM_MB")) o.vram_budget_mb = std::atoi(v);
        if (const char* v = std::getenv("TIERLM_VRAM_NOTE")) o.vram_note = v;                 // (a file: the need measured is kept, so the next run loads once)
        if (const char* v = std::getenv("TIERLM_SPLIT")) o.split_mode = v;
        if (const char* v = std::getenv("TIERLM_DEVICE")) o.device = v;      // e.g. cpu, CUDA0, Vulkan0
        if (const char* v = std::getenv("TIERLM_BATCH")) o.batch = std::atoi(v);   // prompt tokens per step (tests: with TIERLM_BATCH_SPAN)
        o.mtp = mtp || mtp_step || (gen_spec && !std::getenv("TIERLM_DRAFT_SCRIPT") && !std::getenv("TIERLM_NO_MTP"));   // (TIERLM_NO_MTP: guessing with the model itself)
        o.dflash = gen_spec;                                               // (a DFlash drafter: TIERLM_DFLASH=folder, or one beside the model)
        o.max_ctx = std::max<int>(o.max_ctx, (int)ids.size() + n_gen + 16);
        if (par) { o.parallel = par + 1; o.max_ctx = std::max<int>(o.max_ctx, (int)ids.size() * par + 64); }
        if (const char* cv = std::getenv("TIERLM_CTX")) {                  // the context a server would reserve
            const int want = std::atoi(cv);
            if (want < o.max_ctx) std::fprintf(stderr, "TIERLM_CTX=%d is less than this run needs: %d\n", want, o.max_ctx);
            o.max_ctx = std::max(o.max_ctx, want);
        }
        // TIERLM_HOT=1 (tests): the busiest experts in VRAM, as the app's "Keep the busiest experts in VRAM", from a
        // made-up usage (lower-numbered experts busier, a different order in each layer); =live: live hot experts
        if (const char* hv = std::getenv("TIERLM_HOT")) {
            gguf_init_params gp{ true, nullptr };
            if (gguf_context* gc = gguf_init_from_file(argv[1], gp)) {
                const int64_t ai = gguf_find_key(gc, "general.architecture");
                const std::string arch = ai >= 0 && gguf_get_kv_type(gc, ai) == GGUF_TYPE_STRING ? gguf_get_val_str(gc, ai) : "";
                auto u = [&](const std::string& k) { const int64_t i = gguf_find_key(gc, k.c_str()); return i >= 0 && gguf_get_kv_type(gc, i) == GGUF_TYPE_UINT32 ? (int)gguf_get_val_u32(gc, i) : 0; };
                int L = u(arch + ".block_count");
                const int E = u(arch + ".expert_count");
                // (Inkling 2's earlier looped layout counts a loop layer once for every pass over it)
                if (const int passes = u(arch + ".num_loops"); passes > 1) L -= (passes - 1) * (u(arch + ".loop.core_end") - u(arch + ".loop.core_start"));
                L -= u(arch + ".nextn_predict_layers");       // (an MTP block's layer isn't one of the model's: with it the usage was ignored)
                gguf_free(gc);
                if (L > 0 && E > 0) {
                    o.expert_usage.assign((size_t)L * E, 0.0f);
                    for (int l = 0; l < L; ++l) for (int e = 0; e < E; ++e) o.expert_usage[(size_t)l * E + e] = 1.0f + (float)((e * 7 + l * 3) % E);
                    o.live_hot = !std::strcmp(hv, "live");
                }
            }
        }
        if (!fid.empty()) o.kv_type = fid;
        auto m = Model::load(argv[1], o);
        if (timing) std::fprintf(stderr, "time: load %.6f s\n", secs(t_start, clk::now()));
        if (std::getenv("TIERLM_CTX")) std::fprintf(stderr, "context: %d tokens\n", m->max_ctx());
        if (!fid.empty()) {
            const int nt = (int)std::max(1u, std::thread::hardware_concurrency());
            const FidelityResult f = fidelity_check(*m, ids, nt, "f16", fid, fid, m->max_ctx());
            std::printf("%.6f %.6e %.6e %.6e %d floor %.6f %.6e\n", f.top_match, f.kl_mean, f.kl_p99, f.kl_max, f.tokens,
                        f.floor_top_match, f.floor_kl_mean);
            // the model works afterwards: the ids' last logits, read again
            const std::vector<float> l = m->eval(ids, nt);
            int best = 0;
            for (size_t i = 1; i < l.size(); ++i) if (l[i] > l[best]) best = (int)i;
            std::fprintf(stderr, "after the check: %d tokens read again, top word %d, context %d, %s\n", (int)ids.size(), best, m->max_ctx(), m->kv_type());
            return 0;
        }
        if (std::getenv("TIERLM_SHOW_PLACEMENT")) {
            const auto& p = m->placement();
            std::fprintf(stderr, "%s: %s, VRAM %.2f MiB, RAM %.2f MiB, KV %d/%d, attention %d/%d, ffn %d/%d layers in VRAM\n",
                         m->device_name().c_str(), p.mode.c_str(), p.gpu_weights / 1048576.0, p.cpu_weights / 1048576.0,
                         p.kv_gpu_layers, p.layers, p.attn_gpu, p.layers, p.ffn_gpu, p.layers);
            std::fprintf(stderr, "working memory on the GPU: %.2f MiB\n", p.compute_gpu / 1048576.0);
            if (p.hot_experts > 0) {
                int split = 0;
                for (size_t l = 0; l < p.hot.size(); ++l) split += !p.hot[l].empty() && !p.ffn_vram[l];
                std::fprintf(stderr, "  hot experts in VRAM: %d, layers split between VRAM and RAM: %d\n", p.hot_experts, split);
            }
            if (p.gpus.size() > 1)
                for (const auto& gp : p.gpus)
                    std::fprintf(stderr, "  %s: %.2f MiB weights, %d layers' KV\n", gp.name.c_str(), gp.weights / 1048576.0, gp.layers);
        }
        if (std::getenv("TIERLM_SHOW_HOMES")) {                           // exact, so two builds' placements can be compared
            const auto& p = m->placement();
            std::fprintf(stderr, "home weights: vram %llu ram %llu pinned %llu ssd %llu bytes, mode %s\n", (unsigned long long)p.gpu_weights,
                         (unsigned long long)p.cpu_weights, (unsigned long long)p.pinned_weights, (unsigned long long)p.ssd_weights, p.mode.c_str());
            std::fprintf(stderr, "home layers: %d, attention in vram %d, ffn in vram %d, kv in vram %d, ssd %d, cold-mapped %d, repacked %d\n",
                         p.layers, p.attn_gpu, p.ffn_gpu, p.kv_gpu_layers, p.ssd_layers, p.cold_mapped_layers, p.repacked);
            for (size_t l = 0; l < p.ffn_vram.size(); ++l) {
                const size_t hot = l < p.hot.size() ? p.hot[l].size() : 0;
                std::fprintf(stderr, "home layer %zu: ffn %s, hot experts %zu\n", l, p.ffn_vram[l] ? "vram" : hot ? "split" : "ram", hot);
            }
            for (const auto& gp : p.gpus)
                std::fprintf(stderr, "home gpu %s: weights %llu kv %llu bytes, %d layers\n", gp.name.c_str(), (unsigned long long)gp.weights,
                             (unsigned long long)gp.kv, gp.layers);
            std::fprintf(stderr, "home context: %d tokens, kv %s, %llu bytes\n", m->max_ctx(), m->kv_type(), (unsigned long long)m->kv_bytes());
        }
        const int nt = std::getenv("TIERLM_THREADS") ? std::atoi(std::getenv("TIERLM_THREADS")) : std::max(1, (int)std::thread::hardware_concurrency() / 2);

        // TIERLM_ROUTING_CHECK=1 (tests): the routing of the tokens given, and the later passes' picks of layers run
        // more than once a token (Inkling 2's loop), then stop: "routing <places set> extra <picks>"
        if (std::getenv("TIERLM_ROUTING_CHECK")) {
            std::vector<int32_t> rt;
            m->eval(ids, nt, &rt);
            size_t set = 0; for (int32_t e : rt) set += e >= 0;
            double extra = 0; for (float v : m->take_extra_counts()) extra += v;
            std::printf("routing %zu extra %.0f\n", set, extra);
            return 0;
        }
        std::vector<float> lg;
        // TIERLM_SAMPLE_RUNS=R (with --gen or --gen-spec): R separate replies of n tokens, drawn with temperature
        // TIERLM_SAMPLE_TEMP over the TIERLM_SAMPLE_TOPK best tokens, one per line (comma-separated): the tests
        // compare how often each reply comes out with and without speculative sampling.
        if ((gen || gen_spec) && std::getenv("TIERLM_SAMPLE_RUNS")) {
            const int R = std::atoi(std::getenv("TIERLM_SAMPLE_RUNS")), V = m->hparams().n_vocab;
            const float T = std::getenv("TIERLM_SAMPLE_TEMP") ? (float)std::atof(std::getenv("TIERLM_SAMPLE_TEMP")) : 1.0f;
            const int K = std::getenv("TIERLM_SAMPLE_TOPK") ? std::atoi(std::getenv("TIERLM_SAMPLE_TOPK")) : 4;
            const float P = std::getenv("TIERLM_SAMPLE_TOPP") ? (float)std::atof(std::getenv("TIERLM_SAMPLE_TOPP")) : 1.0f;
            const bool like_greedy = gen_spec && std::getenv("TIERLM_SAMPLE_SPEC") != nullptr;
            std::mt19937 rng((gen_spec ? 12345u : 777u) + (std::getenv("TIERLM_SAMPLE_SEED") ? 7919u * (unsigned)std::atoi(std::getenv("TIERLM_SAMPLE_SEED")) : 0u));
            auto dist = [&](const float* row, const std::vector<int32_t>&) {
                std::vector<int32_t> idx(V);
                for (int i = 0; i < V; ++i) idx[i] = i;
                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return row[a] > row[b]; });
                std::vector<std::pair<int32_t, float>> out;
                double sum = 0;
                for (int i = 0; i < K; ++i) sum += std::exp((row[idx[i]] - row[idx[0]]) / T);
                for (int i = 0; i < K; ++i) out.push_back({idx[i], (float)(std::exp((row[idx[i]] - row[idx[0]]) / T) / sum)});
                if (P < 1.0f) {                                            // top-p after top-k (the likeliest first)
                    double cum = 0, kept = 0;
                    size_t n = 0;
                    while (n < out.size() && cum < P) cum += out[n++].second;
                    out.resize(std::max<size_t>(1, n));
                    for (const auto& e : out) kept += e.second;
                    for (auto& e : out) e.second = (float)(e.second / kept);
                }
                return out;
            };
            auto draw = [&](const std::vector<std::pair<int32_t, float>>& w) {
                std::uniform_real_distribution<double> u(0.0, 1.0);
                double r = u(rng);
                for (const auto& e : w) { r -= e.second; if (r <= 0) return e.first; }
                return w.back().first;
            };
            int steps = 0, drafted = 0, accepted = 0;
            // (one speculator for all the runs, as a server keeps one for all its replies: what it learns carries over)
            Speculator sp(*m, std::getenv("TIERLM_DRAFT_N") ? std::atoi(std::getenv("TIERLM_DRAFT_N")) : 3);
            { const char* e = std::getenv("TIERLM_Q4X_ACCEPT"); sp.set_device_accept(e && std::atoi(e) == 1); }  // greedy only
            if (const char* ad = std::getenv("TIERLM_DRAFT_ADAPT")) sp.set_adaptive(std::atoi(ad) != 0);
            if (const char* lk = std::getenv("TIERLM_LOOKUP"); lk && like_greedy)
                sp.set_lookup(std::atoi(lk), std::getenv("TIERLM_LOOKUP_MIN") ? std::atoi(std::getenv("TIERLM_LOOKUP_MIN")) : 2);
            int look_ok = 0, looked = 0;
            double t_prompt = 0, t_reply = 0;
            for (int run = 0; run < R; ++run) {
                m->reset();
                std::vector<int32_t> out;
                const auto t0 = clk::now();
                auto t1 = t0;
                if (gen) {
                    lg = m->eval(ids, nt);
                    t1 = clk::now();
                    while ((int)out.size() < n_gen) { out.push_back(draw(dist(lg.data(), {}))); lg = m->eval({out.back()}, nt); }
                } else {
                    sp.set_state(Speculator::State());
                    sp.reset_stats();
                    sp.set_sampling(dist, &rng);
                    lg = sp.prompt(ids, nt);
                    t1 = clk::now();
                    int32_t x = draw(dist(lg.data(), {}));
                    out.push_back(x);
                    while ((int)out.size() < n_gen) {
                        auto prod = sp.step(x, nt, [&](const float* row, const std::vector<int32_t>&) { return draw(dist(row, {})); },
                                            [](int32_t) { return false; });
                        for (int32_t t : prod) out.push_back(t);
                        x = prod.back();
                    }
                    out.resize(n_gen);
                    steps += sp.stats().steps; drafted += sp.stats().drafted; accepted += sp.stats().accepted;
                    look_ok += sp.stats().look_ok; looked += sp.stats().looked;
                }
                t_prompt += secs(t0, t1);
                t_reply += secs(t1, clk::now());
                for (size_t i = 0; i < out.size(); ++i) std::printf(i ? ",%d" : "%d", out[i]);
                std::printf("\n");
            }
            if (timing) {
                std::fprintf(stderr, "time: prompt %d tokens %.6f s\n", (int)ids.size() * R, t_prompt);
                std::fprintf(stderr, "time: reply %d tokens %.6f s\n", n_gen * R, t_reply);
            }
            if (gen_spec && like_greedy) std::fprintf(stderr, "steps %d, drafted %d, accepted %d, lookup %d/%d\n", steps, drafted, accepted, look_ok, looked);
            else if (gen_spec) std::fprintf(stderr, "steps %d, drafted %d, accepted %d\n", steps, drafted, accepted);
            return 0;
        }
        if (gen || gen_spec) {
            auto argmax = [](const float* v, int n) { return (int32_t)(std::max_element(v, v + n) - v); };
            const int V = m->hparams().n_vocab;
            std::vector<int32_t> out;
            auto t0 = clk::now(), t1 = t0;
            // TIERLM_SPEC_OFF=1 (tests, with --gen-spec): the drafter loaded, so the model is placed the same, but no guesses made
            if (gen || std::getenv("TIERLM_SPEC_OFF")) {
                lg = m->eval(ids, nt);
                t1 = clk::now();
                while ((int)out.size() < n_gen) { out.push_back(argmax(lg.data(), V)); lg = m->eval({out.back()}, nt); }
                if (timing) {
                    std::fprintf(stderr, "time: prompt %zu tokens %.6f s\n", ids.size(), secs(t0, t1));
                    std::fprintf(stderr, "time: reply %d tokens %.6f s\n", n_gen, secs(t1, clk::now()));
                }
            } else {
                Speculator sp(*m, std::getenv("TIERLM_DRAFT_N") ? std::atoi(std::getenv("TIERLM_DRAFT_N")) : 3);
            { const char* e = std::getenv("TIERLM_Q4X_ACCEPT"); sp.set_device_accept(e && std::atoi(e) == 1); }  // greedy only
                if (const char* ad = std::getenv("TIERLM_DRAFT_ADAPT")) sp.set_adaptive(std::atoi(ad) != 0);
                if (const char* lk = std::getenv("TIERLM_LOOKUP"))
                    sp.set_lookup(std::atoi(lk), std::getenv("TIERLM_LOOKUP_MIN") ? std::atoi(std::getenv("TIERLM_LOOKUP_MIN")) : 2);
                if (std::getenv("TIERLM_SELF_DRAFT")) {                   // guesses from the VRAM experts only
                    sp.set_self_draft(true);
                    std::fprintf(stderr, "self draft: %s\n", sp.self_draft_ok() ? "on" : "not possible here");
                }
                if (const char* sc = std::getenv("TIERLM_DRAFT_SCRIPT")) {
                    std::vector<int32_t> script;
                    std::stringstream ss(sc);
                    for (std::string t; std::getline(ss, t, ',');) script.push_back(std::atoi(t.c_str()));
                    const int every = std::getenv("TIERLM_DRAFT_CORRUPT") ? std::atoi(std::getenv("TIERLM_DRAFT_CORRUPT")) : 0;
                    const int np = (int)ids.size();
                    sp.set_draft_source([script, every, np, V](int pos, int32_t, int n) {
                        std::vector<int32_t> d;                           // x is script[pos - np]; guess what follows
                        for (int i = 1; i <= n && pos - np + i < (int)script.size(); ++i) {
                            const int j = pos - np + i;
                            d.push_back(every > 0 && j % every == 0 ? (script[j] + 1) % V : script[j]);
                        }
                        return d;
                    });
                }
                t0 = clk::now();
                lg = sp.prompt(ids, nt);
                t1 = clk::now();
                int32_t x = argmax(lg.data(), V);
                out.push_back(x);
                while ((int)out.size() < n_gen) {
                    auto prod = sp.step(x, nt, [&](const float* row, const std::vector<int32_t>&) { return argmax(row, V); },
                                        [](int32_t) { return false; });
                    for (int32_t t : prod) out.push_back(t);
                    x = prod.back();
                }
                out.resize(n_gen);
                const auto& st = sp.stats();
                if (timing) {
                    std::fprintf(stderr, "time: prompt %zu tokens %.6f s\n", ids.size(), secs(t0, t1));
                    std::fprintf(stderr, "time: reply %d tokens %.6f s\n", n_gen, secs(t1, clk::now()));
                }
                std::fprintf(stderr, "steps %d, drafted %d, accepted %d, lookup %d/%d\n", st.steps, st.drafted, st.accepted, st.look_ok, st.looked);
            }
            for (int32_t t : out) std::printf("%d\n", t);
            return 0;
        } else if (par) {
            // 1. a throwaway conversation (the last one) takes some cells, so the others' cells are scattered later;
            // 2. conversation 0's first half through the one-conversation path (eval);
            // 3. the other conversations' first halves together; then the throwaway one is dropped (a hole);
            // 4. the rest in mixed steps: even conversations 1 token per step, odd ones up to 3.
            const int K = par, junk = par, n = (int)ids.size();
            std::vector<std::vector<int32_t>> seq(K);
            for (int s = 0; s < K; ++s) {
                const int len = std::max(1, n - s);
                for (int i = 0; i < len; ++i) seq[s].push_back(ids[(i + 3 * s) % n]);
            }
            m->eval_seqs({{junk, {1, 2, 3, 4, 5, 6, 7}}}, nt);
            std::vector<size_t> at(K, 0);
            std::vector<std::vector<float>> last(K);
            at[0] = std::max<size_t>(1, seq[0].size() / 2);
            last[0] = m->eval(std::vector<int32_t>(seq[0].begin(), seq[0].begin() + at[0]), nt);
            std::vector<Model::SeqInput> in;
            for (int s = 1; s < K; ++s) {
                at[s] = std::max<size_t>(1, seq[s].size() / 2);
                in.push_back({s, std::vector<int32_t>(seq[s].begin(), seq[s].begin() + at[s])});
            }
            auto run = [&](const std::vector<Model::SeqInput>& in) {
                auto r = m->eval_seqs(in, nt);
                for (size_t k = 0; k < in.size(); ++k) last[in[k].seq] = r[k];
            };
            if (!in.empty()) run(in);
            m->seq_reset(junk);
            for (;;) {
                in.clear();
                for (int s = 0; s < K; ++s) {
                    const size_t take = std::min<size_t>(seq[s].size() - at[s], s % 2 ? 3 : 1);
                    if (!take) continue;
                    in.push_back({s, std::vector<int32_t>(seq[s].begin() + at[s], seq[s].begin() + at[s] + take)});
                    at[s] += take;
                }
                if (in.empty()) break;
                run(in);
            }
            return print_logits(last, "--parallel");
        } else if (mtp || mtp_step) {
            const int n = (int)ids.size(), E = m->hparams().hidden_width();
            std::vector<float> hid;
            const char* ld = std::getenv("TIERLM_LOAD_HIDDEN");         // (the block's input from TIERLM_SAVE_HIDDEN's file: the same in every run)
            for (int off = ld ? n : 0, k = 0; off < n; off += k) {
                k = std::min(m->batch_at(off), n - off);
                auto r = m->eval_ex(ids.data() + off, k, nt, 1, true, 1);
                hid.insert(hid.end(), r.hidden.begin(), r.hidden.end());
            }
            std::vector<float> hprev((size_t)n * E, 0.0f);            // h_{t-1}; zeros at position 0
            if (ld) {
                FILE* f = std::fopen(ld, "rb");
                const size_t got = f ? std::fread(hprev.data(), 4, hprev.size(), f) : 0;
                if (f) std::fclose(f);
                if (got != hprev.size()) throw std::runtime_error("TIERLM_LOAD_HIDDEN: not this many tokens' rows");
            } else std::copy(hid.begin(), hid.end() - E, hprev.begin() + E);
            if (const char* sv = std::getenv("TIERLM_SAVE_HIDDEN")) {      // the block's input (n rows of E floats), to check it by other means
                if (FILE* f = std::fopen(sv, "wb")) { std::fwrite(hprev.data(), 4, hprev.size(), f); std::fclose(f); }
            }
            if (mtp) lg = m->mtp_eval(ids.data(), hprev.data(), n, 0, nt);
            else {
                // TIERLM_STEP_TOP=K, as with --step: the block's K likeliest next tokens after each token
                const int K = std::getenv("TIERLM_STEP_TOP") ? std::max(1, std::atoi(std::getenv("TIERLM_STEP_TOP"))) : 0;
                // TIERLM_MTP_FILL=N: the first N tokens go in as a prompt does (only the block's context memory made)
                const int fill = std::getenv("TIERLM_MTP_FILL") ? std::min(n - 1, std::max(0, std::atoi(std::getenv("TIERLM_MTP_FILL")))) : 0;
                if (fill) m->mtp_eval(ids.data(), hprev.data(), fill, 0, nt, nullptr, Model::MtpOut::Nothing);
                for (int t = fill; t < n; ++t) {
                    lg = m->mtp_eval(ids.data() + t, hprev.data() + (size_t)t * E, 1, t, nt);
                    if (K) print_top(lg, (size_t)t, K);
                }
                if (K) return 0;
            }
        } else if (rollback) {
            const size_t np = ids.size() - nb - 1;
            m->eval(std::vector<int32_t>(ids.begin(), ids.begin() + np), nt);
            m->eval_ex(ids.data() + np, nb, nt, nb, true, nb);
            m->accept(keep);
            lg = m->eval({ids.back()}, nt);
        } else if (!step && std::getenv("TIERLM_TRUNCATE")) {
            // Read the first K ids and a different ending, cut the conversation back to K and finish it with the
            // real ending: the same as reading it straight through. (Cut back further than a model can rewind, it
            // starts over: whatever it kept, the rest is read again.)
            const size_t k = std::min(ids.size() - 1, (size_t)std::max(0, std::atoi(std::getenv("TIERLM_TRUNCATE"))));
            std::vector<int32_t> other(ids.begin(), ids.begin() + k);
            other.insert(other.end(), ids.rbegin(), ids.rend() - k);
            m->eval(other, nt);
            m->truncate((int)k);
            lg = m->eval(std::vector<int32_t>(ids.begin() + m->n_past(), ids.end()), nt);
        } else if (!step && std::getenv("TIERLM_SNAPSHOT")) {
            // Save the conversation half way, read a different one, bring the first back and finish it: the result
            // must be the same as reading it straight through.
            const size_t h = ids.size() / 2;
            m->eval(std::vector<int32_t>(ids.begin(), ids.begin() + h), nt);
            Model::Snapshot snap = m->save();
            m->reset();
            m->eval(std::vector<int32_t>(ids.rbegin(), ids.rend()), nt);
            m->restore(snap);
            lg = m->eval(std::vector<int32_t>(ids.begin() + h, ids.end()), nt);
        } else if (!step && std::getenv("TIERLM_SHOW_ROUTING")) {
            // Tests: the experts each token picked in each layer, one line per token to stderr ("routing: ..."),
            // layers separated by "|", -1 where a layer has no experts or picks fewer.
            std::vector<int32_t> routing;
            lg = m->eval(ids, nt, &routing);
            const int NL = m->hparams().n_layer, K = m->hparams().n_expert_used;
            for (size_t t = 0; K > 0 && t < routing.size() / ((size_t)NL * K); ++t) {
                std::string line = "routing:";
                for (int l = 0; l < NL; ++l) {
                    for (int k = 0; k < K; ++k) line += " " + std::to_string(routing[(t * NL + l) * K + k]);
                    if (l + 1 < NL) line += " |";
                }
                std::fprintf(stderr, "%s\n", line.c_str());
            }
        } else if (!step) {
            // TIERLM_PROMPT_LENS=n1,n2,... (tests): the first n1, n2, ... tokens, each read as a prompt in a new conversation; TIERLM_STEP_TOP likeliest next
            // tokens after each, one line, as --step prints them (position n - 1)
            if (const char* ls = std::getenv("TIERLM_PROMPT_LENS")) {
                const int K = std::getenv("TIERLM_STEP_TOP") ? std::max(1, std::atoi(std::getenv("TIERLM_STEP_TOP"))) : 300;
                std::stringstream ss(ls);
                for (std::string t; std::getline(ss, t, ',');) {
                    const size_t k = std::min(ids.size(), (size_t)std::max(1, std::atoi(t.c_str())));
                    const std::vector<int32_t> part(ids.begin(), ids.begin() + (std::ptrdiff_t)k);
                    // with TIERLM_PROMPT_REPEAT=n: each length timed n times after a first one, instead (all in one load)
                    if (const char* rp = std::getenv("TIERLM_PROMPT_REPEAT")) {
                        for (int r = 0; r <= std::max(1, std::atoi(rp)); ++r) {
                            m->reset();
                            const auto t1 = clk::now();
                            m->eval(part, nt);
                            const double s = secs(t1, clk::now());
                            std::fprintf(stderr, "time: %s %zu tokens %.6f s, %.0f tok/s\n", r ? "again" : "first", k, s, (double)k / s);
                        }
                        continue;
                    }
                    m->reset();
                    print_top(m->eval(part, nt), k - 1, K);
                }
                return 0;
            }
            const auto t0 = clk::now();
            lg = m->eval(ids, nt);
            if (timing) std::fprintf(stderr, "time: prompt %zu tokens %.6f s\n", ids.size(), secs(t0, clk::now()));
            // TIERLM_PROMPT_REPEAT=n (tests): the same prompt n more times, each in a new conversation: the card warmed up
            for (int k = std::getenv("TIERLM_PROMPT_REPEAT") ? std::atoi(std::getenv("TIERLM_PROMPT_REPEAT")) : 0; k > 0; --k) {
                m->reset();
                const auto t1 = clk::now();
                lg = m->eval(ids, nt);
                const double s = secs(t1, clk::now());
                std::fprintf(stderr, "time: again %zu tokens %.6f s, %.0f tok/s\n", ids.size(), s, (double)ids.size() / s);
            }
        }
        else if (const char* tk = std::getenv("TIERLM_STEP_TOP")) {
            // TIERLM_STEP_TOP=K (tests, with --step): after each token, its position and the K likeliest next tokens with
            // their log-probabilities, "t id:lp id:lp ...", one line each (to compare two ways of running the model)
            const int K = std::max(1, std::atoi(tk));
            const bool mark = std::getenv("TIERLM_STEP_MARK") != nullptr;
            // TIERLM_STEP_RESET=N: a new conversation every N tokens (many short texts in one load)
            const size_t part = std::getenv("TIERLM_STEP_RESET") ? (size_t)std::max(0, std::atoi(std::getenv("TIERLM_STEP_RESET"))) : 0;
            for (size_t t = 0; t < ids.size(); ++t) {
                if (part && t && t % part == 0) m->reset();
                if (mark) std::fprintf(stderr, "step-pos %zu\n", t);
                const std::vector<float> l = m->eval({ids[t]}, nt);
                print_top(l, t, K);
                // TIERLM_SAVE_AT=p1,p2,... TIERLM_SAVE_DIR=folder: the conversation's whole memory (Model::save) after those
                // positions, parts one after another, their sizes in p<P>.txt (to compare two engines' memories)
                static const std::string at = std::string(",") + (std::getenv("TIERLM_SAVE_AT") ? std::getenv("TIERLM_SAVE_AT") : "") + ",";
                if (const char* dir = std::getenv("TIERLM_SAVE_DIR"); dir && at.find("," + std::to_string(t) + ",") != std::string::npos) {
                    const Model::Snapshot sn = m->save();
                    const std::string base = std::string(dir) + "/p" + std::to_string(t);
                    if (FILE* f = std::fopen((base + ".bin").c_str(), "wb")) { for (const auto& q : sn.parts) std::fwrite(q.data(), 1, q.size(), f); std::fclose(f); }
                    if (FILE* f = std::fopen((base + ".txt").c_str(), "wb")) { for (const auto& q : sn.parts) std::fprintf(f, "%zu\n", q.size()); std::fclose(f); }
                }
            }
            return 0;
        }
        else {
            const bool mark = std::getenv("TIERLM_STEP_MARK") != nullptr;
            const auto t0 = clk::now();
            for (size_t t = 0; t < ids.size(); ++t) {
                if (mark) std::fprintf(stderr, "step-pos %zu\n", t);
                lg = m->eval({ids[t]}, nt);
            }
            if (timing) std::fprintf(stderr, "time: steps %zu tokens %.6f s\n", ids.size(), secs(t0, clk::now()));
        }
        if (m->live_hot() && std::getenv("TIERLM_SHOW_PLACEMENT")) {
            const auto& ls = m->live_stats();
            std::fprintf(stderr, "live experts: %lld picks, %lld served from VRAM, %lld swaps\n", ls.picks, ls.hits, ls.swaps);
        }
        return print_logits({lg}, mtp || mtp_step ? "the MTP block" : step ? "--step" : "the prompt");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
