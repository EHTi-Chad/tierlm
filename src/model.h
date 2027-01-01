#pragma once
#include <chrono>
#include "tmem.h"
#include "mapped_file.h"
#include "ssd_keep.h"
#include "tensor_tab.h"
#include "ram_pool.h"
#include "dflash.h"
#include "ngram.h"
#include "sampler.h"
#include <cstdint>
#include <functional>
#include <random>
#include <map>
#include <set>
#include <array>
#include <memory>
#include <string>
#include <mutex>
#include <vector>

namespace tierlm {

// (TIERLM_ENGINE=2) wait for the new engine's queued state commit (src/model_engine.cpp); a no-op without it
void engine_settle();

// The model types tierlm's engine runs (kArchs in src/model/load.cpp). Any other file is refused with a clear message.
bool arch_supported(const std::string& arch);
// A separate MTP draft file ("mtp-*.gguf") in the same folder that matches this model, or "".
std::string mtp_companion(const std::string& model_path);
// A DFlash drafter folder for this model (see model.cpp), or "".
std::string dflash_companion(const std::string& model_path);
std::vector<std::string> supported_archs();

} // namespace tierlm

#include "model/hparams.h"
#include "model_api.h"

namespace tierlm {

// The SSD tier's read-ahead for one layer: its expert tensors on the drive (see prefetch_experts in model.cpp).
struct SsdPrefetch {
    // a dense model's part, whole for every word: while Windows still has it in memory, asking costs more than it gives (1 to 2 ms for 80 MB), so
    // after an ask that came back at once the next 15 are left out
    mutable int skip = 0; const Tensor* parts[4] = {}; long long n_expert = 0; int layer = -1; SsdKeep* keep = nullptr; };

// A loaded model: its weights in VRAM, RAM and on the SSD, its context memory, and the engine that runs it (model_engine.cpp).
class Model {
public:
    // device: "auto" (the biggest dedicated GPU, else an integrated one), "gpu",
    // or a card's name such as "CUDA0".
    static std::unique_ptr<Model> load(const std::string& path, const LoadOptions& opt);   // throws on failure
    static std::unique_ptr<Model> load_once(const std::string& path, const LoadOptions& opt);
    static std::unique_ptr<Model> load(const std::string& path, int max_ctx = 0, const std::string& device = "auto") {
        LoadOptions o; o.max_ctx = max_ctx; o.device = device; return load(path, o);
    }
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // Appends `ids` after the tokens already in the cache; returns logits for the last one.
    // n_threads applies to whatever runs on the CPU. If `routing` is given (MoE models), it receives the
    // experts the router picked: n_tok x n_layer x n_expert_used ids, best first.
    std::vector<float> eval(const std::vector<int32_t>& ids, int n_threads, std::vector<int32_t>* routing = nullptr);
    void reset();                                 // forget the conversation

    // ---- speculative decoding ----
    struct EvalOut {
        std::vector<float> logits;                // n_logits x n_vocab: predictions for the last n_logits positions
        std::vector<float> hidden;                // n_tok x hidden_width() hidden states (if asked for), for the MTP block
        std::vector<float> taps;                  // with a DFlash drafter (and want_hidden): n_tok x dflash_tap_width()
    };
    // Like eval, for one batch of up to batch() tokens, with more outputs. snapshots > 1 makes the batch undoable:
    // accept(n_keep) then keeps only its first n_keep tokens (snapshots must be at least the batch size).
    EvalOut eval_ex(const int32_t* ids, int n_tok, int n_threads, int n_logits, bool want_hidden, int snapshots,
                    std::vector<int32_t>* routing = nullptr);
    void accept(int n_keep);
    // The MTP draft block (when loaded with LoadOptions::mtp): ids[i] at position pos0 + i, paired with the
    // final hidden state h[i] of the position before it. Writes the block's KV cache at those positions.
    // Returns its prediction for the position after the last one; h_out gets its hidden states (n_tok x n_embd).
    // `out`: what of the prediction comes back from the GPU. Logits: all of them (n_vocab floats). Pick: only the
    // best token and its probability, worked out on the GPU (into *pick), and an empty vector: a guess needs no more,
    // and the whole row was 1 MB to copy and scan for a 248K-word vocabulary. Nothing: an empty vector (catching up).
    // TIERLM_MTP_GPU_PICK=0: Pick reads the whole row and works it out here, as before 0.9.8.2.
    enum class MtpOut { Logits, Pick, Nothing };
    struct MtpPick { int32_t tok = -1; float p = 0.0f; };
    bool has_mtp() const { return mtp_ != nullptr && !mtp_off_; }
    // Which engine writes replies' words: "new" (tierlm's engine), "off" (it stopped, or can't take the model), or "" while undecided (the first reply decides).
    const char* engine_running() const;
    // ---- a DFlash 2 drafter (see dflash.h), loaded with LoadOptions::dflash ----
    bool has_dflash() const { return dfl_ != nullptr && !dfl_off_; }
    const DflashConfig* dflash_config() const;
    const std::string& dflash_path() const;
    int dflash_tap_width() const;                 // the numbers per token in EvalOut::taps
    // (TIERLM_ENGINE=2) a check picked and accepted on the card, as src/sampler.h's sample() / accept_by_match /
    // accept_by_ratio would from its logits, to the token: arm before the check's eval_ex; take after it: true with the
    // produced tokens and the kept guesses' count if the engine did it (no logits came back), false if the step ran
    // elsewhere (the logits are there, the generator untouched: accept on the host). accept() still follows. Arming
    // settings the card doesn't take (top_k above 1024, ...) does nothing, so take then says false.
    // The generator: the host's std::mt19937 stays the only one. Its next outputs go to the card with each check and it
    // moves on by as many as were used, so host and card picks can alternate within a reply at no cost. The numbers
    // are made from those outputs with libstdc++'s formulas; MSVC's library has its own (std::uniform_real_distribution
    // is left to the library), so on Windows a reply with a seed picked on the card can differ from one picked on the
    // host: the same distribution, not the same tokens.
    struct CardCheck {
        Sampling s;
        bool ratio = false;                       // accept_by_ratio (q: a list per guess), else accept_by_match
        std::vector<int32_t> recent;              // the penalties' tokens before x, newest first, skipped ones left out
        std::vector<int32_t> flags;               // x, then the guesses: 1 never penalised (skipped), 2 ends the reply
        const std::vector<Weights>* q = nullptr;
        std::mt19937* rng = nullptr;              // (temperature > 0)
    };
    bool engine_check_able();
    void engine_check_arm(CardCheck c);
    bool engine_check_take(std::vector<int32_t>& produced, int& n_keep);
    // (TIERLM_ENGINE=2) k greedy guesses of the MTP block in one graph from token x at pos0 and the copies h it reads:
    // false if the engine can't (then mtp_eval a guess at a time). TIERLM_Q4X_CHAIN=0: never.
    bool engine_mtp_chain(int32_t x, const float* h, int pos0, int k, std::vector<int32_t>& toks, std::vector<float>& probs);
    // The same with sampling, no penalties: each guess drawn on the card with two of the generator's next outputs (raw [2 k]), its list
    // in q; h_out: the last guess's copies. TIERLM_Q4X_CHAIN_DRAWN=0: never.
    bool engine_mtp_chain_dist(int32_t x, const float* h, int pos0, int k, const CardCheck& c, const uint32_t* raw, std::vector<float>& h_out,
                               std::vector<int32_t>& toks, std::vector<Weights>& q);
    // (TIERLM_ENGINE=2) one step of the MTP block whose guess will be drawn: distribution() of its logits under c's
    // settings (c.recent: every recent token, x's and the guesses' included), worked out on the card. false: not taken
    // (mtp_eval gives the logits).
    bool engine_mtp_dist(int32_t id, const float* h, int pos0, const CardCheck& c, std::vector<float>& h_out, Weights& q);
    // Its guesses for after `anchor` (the token chosen at position pos, not yet in the cache): block - 1 tokens, how
    // sure the selector was of each, and (sample) the probabilities each was drawn from, over its candidates.
    struct DflashGuess { std::vector<int32_t> toks; std::vector<float> sure; std::vector<std::vector<std::pair<int32_t, float>>> q; bool best = false; };   // (best: sure is each place's best chance, whichever word was drawn)
    DflashGuess dflash_guess(int32_t anchor, int pos, int n_threads, bool sample, std::mt19937* rng);
    // The model's taps (EvalOut::taps) for n_tok tokens at positions pos0.. into the drafter's context.
    void dflash_context(const float* taps, int n_tok, int pos0, int n_threads);
    // Positions from `from` on are no longer the conversation's: the drafter's context forgets them.
    void dflash_forget(int from);
    // (TIERLM_ENGINE=2, drafter on the engine) the next step's taps stay on the card: true if so (its EvalOut then has
    // no taps); engine_dflash_take: that step's first n rows at pos0 into the drafter's context from the card (n 0:
    // only clears the request). False: not taken, the host's taps path as before.
    bool engine_dflash_keep_taps();
    bool engine_dflash_take(int n, int pos0);
    // the guess for after `anchor` at pos started now, not waited for: dflash_guess with the same arguments then finds it made
    void engine_dflash_ahead(int32_t anchor, int pos, bool sample, std::mt19937* rng);
    std::vector<float> mtp_eval(const int32_t* ids, const float* h, int n_tok, int pos0, int n_threads,
                                std::vector<float>* h_out = nullptr, MtpOut out = MtpOut::Logits, MtpPick* pick = nullptr);
    // Keep only the first n tokens. Hybrid models can't rewind their running memory, so for them anything
    // short of the whole conversation means starting over (n_past() tells the caller where it stands).
    void truncate(int n);
    // Hybrid models (DeltaNet): their running memory can't be rewound, so truncate starts the conversation over...
    // unless there is a checkpoint (an anchor) to go back to: a copy of the running memories as they were at some
    // position. truncate(n) goes back to the last one at or before n, so a message that repeats the conversation up
    // to there carries on from it instead of reading everything again (the reply as stored in the history often
    // differs a little from what was generated, e.g. without its empty thinking block; a coding agent rewrites
    // earlier turns). Several are kept (the cache's keys and values up to each are still there, so an anchor is
    // only the running memories: about 110 MB each for Flash-Next), at most 12 and 1.5 GB (TIERLM_ANCHORS,
    // TIERLM_ANCHORS_MB); when there are too many, the one closest to its neighbours goes.
    void checkpoint();
    int checkpoint_pos() const { return ckpts_.empty() ? -1 : ckpts_.back().n_past; }   // the last one (-1: none)
    int checkpoint_before(int n) const {                          // where truncate(n) would go back to (-1: the start)
        int best = -1;
        for (const Snapshot& c : ckpts_) if (c.n_past <= n && c.n_past <= n_past_) best = c.n_past;
        return best;
    }
    int checkpoints() const { return (int)ckpts_.size(); }

    // A conversation's memory, copied out to system RAM so another conversation can use the cache meanwhile and
    // this one can come back without being read again: the keys and values of its n_past positions in every
    // attention layer (and the MTP draft block), and the running memories of DeltaNet layers.
    struct Snapshot { int n_past = 0; std::vector<std::vector<uint8_t>> parts; size_t bytes = 0;
                      std::vector<std::array<int, 3>> rope;     // (images) each position's 3-part position
                      std::vector<int32_t> tok;                 // (Flash-Next) the tokens, for its n-grams
                      std::vector<std::vector<float>> qsa; };   // (Flash-Next) each indexed layer's indexer keys
    Snapshot save() const;
    // The engine sends every step's expert picks back (the page's expert map, the learned use).
    bool picks_back() const;
    // Live hot experts (LoadOptions::live_hot): how well VRAM is serving the router's picks.
    struct LiveStats { long long picks = 0, hits = 0, swaps = 0; double swap_ms = 0, swap_bytes = 0; };
    const LiveStats& live_stats() const { return live_stats_; }
    // Data moved between RAM and the GPU since the load (0.9.7, Model info's "Data movement"): experts traded into
    // VRAM as the conversation goes (bytes both ways, and the time from the first copy to the last one done, choosing
    // included), and the RAM experts sent to the card for long prompts (bytes, and the time of the steps they were sent
    // in: the copies run beside the GPU's work, so bytes over that time is what the step got, not the link's speed).
    struct Movement { long long moves = 0, stream_steps = 0; double move_bytes = 0, move_ms = 0, stream_bytes = 0, stream_ms = 0; };
    const Movement& movement() const { return movement_; }
    void prompt_sent(double bytes, double ms) { if (bytes > 0) { movement_.stream_steps++; movement_.stream_bytes += bytes; movement_.stream_ms += ms; } }   // a prompt's piece read at once
    // The word table's bytes, and the n-gram table's, when in RAM (by choice: a word reads a few rows), for Data movement:
    // weights in RAM beyond it are the model's (0.9.7)
    uint64_t ram_table_bytes() const;
    void reset_live_stats() { live_stats_ = LiveStats(); }
    bool live_hot() const { return !live_.empty(); }
    // Find the fastest settings: the VRAM experts held where they are (frozen, a live load serves as the fixed set the
    // busiest experts gave it), so the fixed and the following set are both measured from one load
    void set_live_frozen(bool f) { live_frozen_ = f; }
    bool live_frozen() const { return live_frozen_; }
    // Guessing ahead with the model itself, cut down to what's in VRAM: while on, each split expert layer uses only
    // the router's picks that are in VRAM (their weights scaled up to the picks' whole weight) and skips the RAM part,
    // so a step runs on the GPU alone. An approximation of the model, for guesses that the whole model then checks.
    void set_hot_only(bool on) { hot_only_ = on; }
    // A looped model guessing ahead with itself: while on (n > 0), its loop layers run n passes instead of all of them
    // (the layers after the loop read the last pass that ran). The first pass of each loop layer is the same as the
    // whole model's, so the guesses come from the model's own first thoughts, at a fraction of a step's work; the
    // later passes' caches aren't touched, and the check writes every place the guesses wrote. 0: all passes.
    void set_loop_draft(int n) { loop_draft_ = hp_.looped() ? std::max(0, std::min(n, hp_.loop_passes - 1)) : 0; }
    int loop_draft() const { return loop_draft_; }
    // Guessing with the model itself writes its own memory: draft_mark() remembers where the conversation is (and
    // copies the running memories of DeltaNet layers, which can't be rewound otherwise, next to them in the same
    // memory), draft_rewind() puts it back there. False if this model has memory that can't be put back this way.
    bool draft_mark();
    void draft_rewind();
    bool draft_ok() const;
    bool hot_only() const { return hot_only_; }
    bool has_split_experts() const;
    void restore(const Snapshot& s);          // the cache becomes exactly the saved conversation
    int n_past() const { return n_past_; }
    int max_ctx() const { return max_ctx_; }
    // Change the context length (all conversations' positions together) without loading the model again: the
    // cache is made again at the new size on the same devices, keeping what's in it. Throws if the conversations
    // in the cache are longer than the new size, or if it doesn't fit (the old size is then kept, unchanged).
    // Not while a step runs (the caller holds the engine's lock).
    void resize_ctx(int new_ctx);
    // The fidelity check: the context memory made again EMPTY (every conversation forgotten) at new_ctx tokens and
    // of another type ("f16", "q8_0", ...), the rest of the model as loaded. The check reads its text with the
    // reference type, then with the loaded one, then puts the loaded size and type back. Throws if it doesn't fit
    // (the old size and type are then made again). Not while a step runs (the caller holds the engine's lock).
    void remake_kv(int new_ctx, const std::string& type);
    // the context the conversations in the cache need: what resize_ctx can't go below
    int ctx_in_use() const;
    // the tokens each conversation may hold
    int seq_ctx() const { return seq_region_ > 0 ? seq_region_ : max_ctx_ / std::max(1, n_seq_max()); }
    // The SSD tier's keep set (ssd_keep.h): picks, how many found their expert kept in RAM, bytes kept and the budget
    // (the RAM pool's use since the last call: false when the model has none)
    bool pool_stats(RamPool::Stats& s) { if (!pool_) return false; s = pool_->take_stats(); return true; }
    SsdKeep::Stats ssd_keep_stats() const { return ssd_keep_ ? ssd_keep_->stats() : SsdKeep::Stats{}; }        // one past the highest cache position any conversation uses
    // Bytes the KV cache takes per position, all layers (the hybrid models' fixed running memories aside), and how
    // much of that is in VRAM (the rest is in RAM).
    size_t kv_bytes_per_token(size_t* in_vram = nullptr) const;
    const std::string& device_name() const { return device_name_; }
    const std::string& arch() const { return hp_.arch; }
    uint64_t weights_bytes() const { return weights_bytes_; }
    const Placement& placement() const { return place_; }
    const std::string& kv_split_why() const { return kv_split_why_; }
    bool kv_stream() const { return kv_stream_; }
    int kv_layers_out() const { return kv_layers_out_; }   // layers whose context memory waits in RAM, read there by the card
    uint64_t kv_streamed_bytes() const { return kv_streamed_bytes_; }   // (those keys and values, in bytes)
    uint64_t kv_staging_bytes() const { return 0; }
    const EvalStats& stats() const { return stats_; }
    void reset_stats() { stats_ = EvalStats(); }
    uint64_t kv_bytes() const { return kv_bytes_; }
    bool on_gpu() const { return main_ != cpu_; }
    bool integrated_gpu() const;                  // shares system memory (e.g. Intel Arc in a laptop)
    void device_memory(size_t& free, size_t& total) const;   // of the device holding the weights
    // All of the first card's memory by who has it, bytes, for showing. `mine`: what the system counts as this program's (-1: it doesn't say;
    // then `work` is what the engine took at load, and the rest of what is used counts as other programs').
    struct VramNow { long long total = 0, free = 0, mine = -1, weights = 0, lent = 0, kv = 0, kv_full = 0, work = 0; int lent_n = 0; };
    VramNow vram_now() const;
    // All the memory of the cards in use that this program has, every kind together, and what those cards have. `exact`: as the system
    // counts it, on every card; else some card's part is what was placed there at load, the least it can be.
    struct CardsNow { long long used = 0, total = 0; bool exact = true; };
    CardsNow cards_now() const;
    // A long prompt's step found the card nearly full (see check_room): the GPU engine's own working memory outgrew
    // what was kept free, so Windows lends it RAM over PCIe and long prompts run several times slower. The next load
    // keeps this many MB free (noted); 0: not seen. The server loads the model again when it is idle.
    int vram_short_mb() const { return vram_short_mb_; }
    bool flash_attn() const { return flash_attn_ && !hp_.ink; }   // (Inkling 2's attention has a bias per head and pair: worked out in the open)
    // Inkling 2 writing a reply (0.9.7): flash attention with its bias by distance as a mask per head, on CUDA and the
    // CPU (prompts still work it out in the open). What Model info and Copy specs say, from the same test ink_layers uses.
    const char* kv_type() const;      // "f16", "f32", "q8_0", "q5_0" or "q4_0"
    int batch() const { return batch_; }
    // (0.9.13) the card's free memory beyond a VRAM limit at the load (0: no limit): VRAM that isn't this model's
    int limit_hide_mb() const { return limit_hide_mb_; }
    int vram_limit_mb() const { return limit_mb_; }   // the VRAM limit this model was loaded with (0: none)
    int engine_mb() const { return engine_mb_; }   // of the room kept free, what the new engine took already at load, MB
    // (0.9.13) experts in VRAM lent by a long prompt's memory now (see lend_), and their bytes
    int lent_experts() const;
    size_t lent_bytes() const;
    bool lend_ready() const { return lend_buf_ != nullptr; }
    // The most tokens a check of guesses can have (the token before them and the guesses) without taking more
    // working memory than is kept free: at least 5; up to 9 where a prompt batch's memory is larger anyway.
    int check_width() const { return check_width_; }
    // The most prompt tokens to read in one step that starts at position n_past.
    void expect_tokens(int n) { expect_tokens_ = std::min(n, max_ctx_); }   // (a prompt read in several steps: where it ends; 0: not known)
    int batch_at(int n_past) const { (void)n_past; return batch_; }
    int experts_default() const { return n_expert_used_file_; }   // active experts the model was trained with

    // ---- several conversations at once ----
    // Conversation 0 is the one eval / eval_ex / save / restore / the MTP block work on. With LoadOptions::parallel
    // > 1, conversations 1 .. n_seq_max()-1 exist as well, and eval_seqs advances any of them (0 included) in one
    // step: the weights are read once for all of them. Each conversation has its own positions; their keys and
    // values share the cache (each position goes to any free place in it, and the attention mask keeps every
    // conversation to its own). Returns the logits of each input's last token, in input order.
    struct SeqInput { int seq = 0; std::vector<int32_t> ids; };

    // ---- images (Qwen3.5 with its vision file) ----
    // An image's image words (Vision::encode: rows x cols vectors of n_embd numbers, row by row) are registered
    // once and then fed like tokens, as ids first .. first + rows*cols - 1 (all >= kImageIdBase), between the
    // model's vision start and end tokens. Each word gets the image's 3-part position (start, start + row,
    // start + column); text after it continues from start + max(rows, cols). key identifies the image (a hash
    // of its pixels), so sending the same image again gives the same ids and reuses cached conversations.
    // Images not used for a while are forgotten when they take more than about 1 GB.
    static constexpr int32_t kImageIdBase = 1 << 30;
    static bool is_image_id(int32_t id) { return id >= kImageIdBase; }
    int32_t add_image(uint64_t key, std::vector<float> words, int rows, int cols);
    int32_t find_image(uint64_t key);            // its first id, or -1
    bool has_positions3() const { return hp_.mrope; }
    // (spare: vectors the caller is done with, used again for the scores: a new one of 1 MB costs about 0.1 ms)
    std::vector<std::vector<float>> eval_seqs(const std::vector<SeqInput>& in, int n_threads, std::vector<int32_t>* routing = nullptr,
                                              std::vector<std::vector<float>>* spare = nullptr);
    static bool takes_connections(const std::string& arch) { return own_conns(arch, 2); }   // the others write one reply at a time
    int n_seq_max() const { return (int)seq_cells_.size(); }
    int seq_past(int s) const { return (int)seq_cells_[s].size(); }
    void seq_reset(int s);                        // forget conversation s (s = 0: like reset())
    void seq_truncate(int s, int n);              // keep its first n tokens (hybrid models: all or nothing)
    int free_cells() const { return n_free_; }    // cache positions not used by any conversation

    // Convenience: reset, then evaluate the whole sequence.
    std::vector<float> forward(const std::vector<int32_t>& ids, int n_threads) { reset(); return eval(ids, n_threads); }

    const Hparams& hparams() const { return hp_; }

private:
#include "model/build.inc"
#include "model/experts.inc"
public:
    // The later passes' picks counted since the last call, [layer * n_expert + expert] (empty: none), for the
    // learned busiest experts.
    std::vector<float> take_extra_counts() { std::lock_guard<std::mutex> lk(extra_mu_); std::vector<float> c; c.swap(extra_counts_); return c; }
private:
#include "model/room.inc"
#include "model/layer.inc"
#include "model/load.inc"
    // QSA (Flash-Next's sparse attention): each indexed layer's raw indexer keys, per conversation, by position
    // (qsa_dim numbers each), and that layer's norm weights; kept in RAM, read by the mask-making op.
public:
    struct QsaLayer { int layer = -1, ratio = 0; std::vector<float> qn, kn; std::vector<std::vector<float>> keys;
                      std::vector<std::vector<float>> blocks; };   // per conversation: finished blocks' keys, normed and rotated
    struct QsaBatch {                           // the step being computed: each token's conversation, position, rotation
        std::vector<int> seq, pos; std::vector<std::array<int, 3>> rope; std::map<std::pair<int, int>, int> at;   // (seq, pos) -> token
    };
    const QsaLayer& qsa_layer(int i) const { return qsa_[i]; }
    void qsa_block_key(const QsaLayer& Q, const float* const* raw, const std::array<int, 3>& pos, float* out) const;
private:
#include "model/qsa.inc"
#include "model/homes.inc"
#include "model/step.inc"
#include "model/drafting.inc"
#include "model/engine.inc"
#include "model/state.inc"
};
using OlmoeModel = Model;

}
