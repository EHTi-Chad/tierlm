// qwen4exp family (tlm::Family) over the hand-tuned decode step (q4x.h). Registered for GGUF architecture "qwen4exp".
//
// describe() reads the settings and asks for: DeltaNet memories and convolution inputs (Fixed), keys/values and the
// QSA indexer's keys (Rows), the n-gram convolution's inputs (Fixed), one decode scratch for windows of up to 16.
// bind() makes the engine in family mode: it enqueues on the core's stream into the core's scratch, reads StepArgs and
// token ids from StepIo and writes logits there. Host work a step (before_step): the n-gram rows (hash of the last
// tokens, rows read from the table in RAM), staged and copied ahead of the replay. Undo: windows marked undoable leave
// the conversation state alone; accept() / accept_on_device() advance it by the kept tokens (no undo copies needed).
//
// Not here yet (the old path keeps running such models): experts outside VRAM (ExpertTable slots, the mailbox), RAM
// layers, more than one conversation, scaled rotary positions, prompt chunks (record_prompt: prompts go through decode
// windows), a device-side drafter. Plain C++: no GPU names, no ggml.
#include "q4x.h"
#include "tlm/family.h"
#include "core/registry.h"
#include "quant.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace tlm {
namespace q4x {
namespace {

// Hugging Face's n-gram hash for Flash-Next's per-layer embedding (as src/ngram.h computes it), from the file's numbers
struct Ngram {
    int ngram = 3, heads_per = 0;
    int32_t eos = 0;
    std::vector<int64_t> mult, size, offset;
    int heads() const { return (ngram - 1) * heads_per; }
    void rows(const int32_t * tok, int64_t p, int32_t * out) const {
        std::vector<int64_t> t((size_t) ngram);
        bool cut = false;
        t[0] = tok[p];
        for (int s = 1; s < ngram; ++s) {
            const int64_t q = p - s;
            if (q < 0 || tok[q] == eos) cut = true;
            t[(size_t) s] = cut ? eos : tok[q];
        }
        int k = 0;
        for (int n = 2; n <= ngram; ++n) {
            uint64_t mixed = (uint64_t) t[0] * (uint64_t) mult[0];
            for (int s = 1; s < n; ++s) mixed ^= (uint64_t) t[(size_t) s] * (uint64_t) mult[(size_t) s];
            const int64_t x = (int64_t) mixed;
            for (int h = 0; h < heads_per; ++h, ++k) {
                int64_t r = x % size[(size_t) k];
                if (r < 0) r += size[(size_t) k];
                out[k] = (int32_t) (r + offset[(size_t) k]);
            }
        }
    }
};

struct Hp {
    int n_layer = 0, E = 0, HC = 0, rank = 0, S = 0, Hk = 0, Hv = 0, kc = 0, nh = 0, nkv = 0, hd = 0, n_rot = 0;
    int qsa_heads = 0, qsa_dim = 0, qsa_budget = 0;
    int n_expert = 0, n_used = 0, F = 0, F2 = 0;
    int ple_layer = -1, ple_dim = 0, ple_kernel = 4;
    float eps = 1e-6f, rope_base = 10000.0f, expert_scale = 0.0f;
    int64_t ctx = 0;
    std::vector<int> recurrent, ratio;
    Ngram ng;
};

class Qwen4Family final : public Family {
public:
    const char * name() const override { return "qwen4exp"; }

    Status describe(const ModelInfo & info, FamilyNeeds & out) override {
        if (info.arch() != "qwen4exp") return Status::no(Code::NotSupported, "not a qwen4exp file");
        Hp & h = hp;
        h.n_layer = (int) (info.num("block_count", 0) - info.num("nextn_predict_layers", 0));   // (an MTP block is the last block)
        h.E = (int) info.num("embedding_length", 0);
        h.HC = (int) info.num("hyper_connection.count", 0); h.rank = (int) info.num("hyper_connection.low_rank", 256);
        h.S = (int) info.num("ssm.state_size", 0); h.Hk = (int) info.num("ssm.group_count", 0); h.Hv = (int) info.num("ssm.time_step_rank", 0);
        h.kc = (int) info.num("ssm.conv_kernel", 4);
        h.nh = (int) info.num("attention.head_count", 0); h.nkv = (int) info.num("attention.head_count_kv", 0);
        h.hd = (int) info.num("attention.key_length", 0); h.n_rot = (int) info.num("rope.dimension_count", h.hd);
        h.eps = (float) info.real("attention.layer_norm_rms_epsilon", 1e-6);
        h.rope_base = (float) info.real("rope.freq_base", 10000.0);
        h.qsa_heads = (int) info.num("attention.indexer.head_count", 0); h.qsa_dim = (int) info.num("attention.indexer.key_length", 0);
        h.qsa_budget = (int) info.num("attention.indexer.top_k", 0);
        h.n_expert = (int) info.num("expert_count", 0); h.n_used = (int) info.num("expert_used_count", 0);
        h.F = (int) info.num("expert_feed_forward_length", 0); h.F2 = (int) info.num("expert_shared_feed_forward_length", 0);
        h.expert_scale = (float) info.real("expert_weights_scale", 0.0);
        h.ctx = info.num("context_length", 0);
        if (info.has("rope.scaling.type") || info.has("rope.scaling.factor")) return Status::no(Code::NotSupported, "scaled rotary positions");
        if (h.n_layer <= 0 || h.E <= 0 || h.HC <= 0 || h.ctx <= 0) return Status::no(Code::BadFile, "qwen4exp settings missing");
        const int interval = (int) info.num("full_attention_interval", 4);
        h.recurrent.assign((size_t) h.n_layer, 0);
        for (int i = 0; i < h.n_layer; ++i) h.recurrent[(size_t) i] = (i + 1) % (interval > 0 ? interval : 4) != 0;
        h.ratio = std::vector<int>((size_t) h.n_layer, 0);
        { std::vector<int64_t> r = info.per_layer("attention.compress_ratios", h.n_layer, 0); for (int i = 0; i < h.n_layer; ++i) h.ratio[(size_t) i] = h.recurrent[(size_t) i] ? 0 : (int) r[(size_t) i]; }
        std::vector<int64_t> pl;
        if (info.gguf().get_ints(info.key("ple.layers"), pl) && !pl.empty()) {
            if (pl.size() != 1) return Status::no(Code::NotSupported, "more than one n-gram embedding layer");
            h.ple_layer = (int) pl[0];
            Ngram & g = h.ng;
            g.ngram = (int) info.num("ple.ngram_size", 3); g.heads_per = (int) info.num("ple.heads_per_ngram", 0);
            g.eos = (int32_t) info.num("ple.eos_token_id", 0);
            info.gguf().get_ints(info.key("ple.layer_multipliers"), g.mult);
            info.gguf().get_ints(info.key("ple.head_vocab_sizes"), g.size);
            info.gguf().get_ints(info.key("ple.head_offsets"), g.offset);
            if ((int) g.mult.size() != g.ngram || (int) g.size.size() != g.heads() || g.size.size() != g.offset.size())
                return Status::no(Code::BadFile, "the n-gram settings are incomplete");
            h.ple_dim = (int) info.num("embedding_length_per_layer_input", 0);
            h.ple_kernel = (int) info.num("ple.conv_kernel", 4);
            if (h.ple_kernel <= 0) h.ple_kernel = 4;
        }
        const int CD = 2 * h.S * h.Hk + h.S * h.Hv, SL = (h.ple_kernel - 1) * h.ng.ngram;
        out = FamilyNeeds{};
        for (int i = 0; i < h.n_layer; ++i) {
            if (h.recurrent[(size_t) i]) {
                CacheSpec st; st.kind = CacheSpec::Fixed; st.layer = i; st.part = 0; st.row_bytes = (size_t) h.Hv * h.S * h.S * 4; st.rows = 1; st.type = T_F32;
                CacheSpec cv = st; cv.part = 1; cv.row_bytes = (size_t) CD * (h.kc - 1) * 4;
                out.caches.push_back(st); out.caches.push_back(cv);
            } else {
                CacheSpec k; k.kind = CacheSpec::Rows; k.layer = i; k.part = 0; k.row_bytes = (size_t) h.nkv * h.hd * 2; k.rows = h.ctx; k.type = T_F16;
                CacheSpec v = k; v.part = 1;
                out.caches.push_back(k); out.caches.push_back(v);
                if (h.ratio[(size_t) i]) { CacheSpec q = k; q.part = 2; q.row_bytes = (size_t) h.qsa_dim * 2; out.caches.push_back(q); }
            }
            if (i == h.ple_layer) {
                CacheSpec p; p.kind = CacheSpec::Fixed; p.layer = i; p.part = 3; p.row_bytes = (size_t) SL * h.HC * h.E * 4; p.rows = 1; p.type = T_F32;
                out.caches.push_back(p);
            }
        }
        out.max_window = kWidestWindow;
        // one scratch for every width (the engine sizes its buffers for 16 columns): asked for at the widest
        Model probe = probe_model();
        const size_t sb = Engine::scratch_bytes(probe);
        for (int w = 1; w <= kWidestWindow; ++w) out.scratch_decode[w] = w == kWidestWindow ? sb : 256;
        out.n_vocab = 0;            // (from the head's rows at bind; the core takes the file's vocabulary)
        out.rewindable = true;
        return Status::good();
    }

    Status bind(Core & core) override {
        c = &core;
        const TensorTable & T = core.tensors();
        Model m = probe_model();
        std::string why;
        auto mat = [&](const std::string & n) -> Mat {
            Mat w;
            const TensorDesc * t = T.find(n);
            if (!t) return w;
            if (t->home != Home::Vram || !t->dev) { if (why.empty()) why = n + " isn't on the card"; return w; }
            w.data = t->dev; w.type = (int) t->type; w.ne0 = t->ne[0]; w.ne1 = t->ne[1]; w.ne2 = t->ne[2]; w.nb1 = t->nb[1]; w.nb2 = t->nb[2];
            return w;
        };
        auto lmat = [&](int il, const char * s) { return mat("blk." + std::to_string(il) + "." + s); };
        auto f32 = [&](const std::string & n) -> const float * {
            const TensorDesc * t = T.find(n);
            if (!t) return nullptr;
            if (t->type != T_F32 || t->home != Home::Vram) { if (why.empty()) why = n + ": not F32 on the card"; return nullptr; }
            return (const float *) t->dev;
        };
        auto lf32 = [&](int il, const char * s) { return f32("blk." + std::to_string(il) + "." + s); };
        auto cache = [&](int il, int part) -> void * {
            const int ci = core.context().find(il, 0, part);
            if (ci < 0) return nullptr;
            const CacheView v = core.context().view(ci, 0);
            if (v.home == CacheHome::Ram || !v.base) { if (why.empty()) why = "context memory not on the card"; return nullptr; }
            if (v.rows_reserved > 1 && (m.ctx == 0 || v.rows_reserved < m.ctx)) m.ctx = (int) v.rows_reserved;
            return v.base;
        };
        auto mixer = [&](int il, const char * blk) {
            Mixer x;
            const std::string b = "blk." + std::to_string(il) + ".hc_" + blk;
            x.norm = f32(b + "_norm.weight"); x.di = mat(b + "_down_inject.weight"); x.down = mat(b + "_down.weight");
            x.inj = mat(b + "_inject.weight"); x.up = mat(b + "_up.weight");
            return x;
        };
        for (int i = 0; i < m.n_layer; ++i) {
            Layer & L = m.layers[(size_t) i];
            L.mix_attn = mixer(i, "attn"); L.mix_ffn = mixer(i, "ffn");
            if (L.mix_attn.up.data && L.mix_attn.up.ne0 != m.hc_rank && why.empty()) why = "the mixer rank isn't the file's low_rank";
            if (L.kind == DELTANET) {
                L.qkvz = lmat(i, "attn_qkv_gate.weight"); L.qkv = lmat(i, "attn_qkv.weight"); L.z = lmat(i, "attn_gate.weight");
                L.ba = lmat(i, "ssm_beta_alpha.weight"); L.beta = lmat(i, "ssm_beta.weight"); L.alpha = lmat(i, "ssm_alpha.weight");
                L.ssm_out = lmat(i, "ssm_out.weight");
                L.conv_w = lf32(i, "ssm_conv1d.weight"); L.dt = lf32(i, "ssm_dt.bias"); L.a = lf32(i, "ssm_a"); L.ssm_norm = lf32(i, "ssm_norm.weight");
                L.ssm_state = (float *) cache(i, 0); L.conv_state = (float *) cache(i, 1);
            } else {
                L.wq = lmat(i, "attn_q.weight"); L.wk = lmat(i, "attn_k.weight"); L.wv = lmat(i, "attn_v.weight"); L.wo = lmat(i, "attn_output.weight");
                L.q_norm = lf32(i, "attn_q_norm.weight"); L.k_norm = lf32(i, "attn_k_norm.weight");
                L.k_cache = cache(i, 0); L.v_cache = cache(i, 1);
                L.k_row = L.v_row = (size_t) hp.nkv * hp.hd * 2;
                if (L.qsa_ratio) {
                    L.idx_q = lmat(i, "indexer.q_proj.weight"); L.idx_k = lmat(i, "indexer.k_proj.weight");
                    L.idx_q_norm = lf32(i, "indexer.q_norm.weight"); L.idx_k_norm = lf32(i, "indexer.k_norm.weight");
                    L.kc = cache(i, 2);
                }
            }
            L.router = lmat(i, "ffn_gate_inp.weight");
            L.gate_up = lmat(i, "ffn_gate_up_exps.weight"); L.gate = lmat(i, "ffn_gate_exps.weight"); L.up = lmat(i, "ffn_up_exps.weight");
            L.down = lmat(i, "ffn_down_exps.weight");
            L.sc_gu = lf32(i, "ffn_gate_up_exps.scale"); L.sc_gate = lf32(i, "ffn_gate_exps.scale"); L.sc_up = lf32(i, "ffn_up_exps.scale");
            L.sc_down = lf32(i, "ffn_down_exps.scale");
            L.gate_s = lmat(i, "ffn_gate_shexp.weight"); L.up_s = lmat(i, "ffn_up_shexp.weight"); L.down_s = lmat(i, "ffn_down_shexp.weight");
            L.gate_inp_s = lmat(i, "ffn_gate_inp_shexp.weight");
            if (L.gate_inp_s.data && L.gate_inp_s.ne1 == 1 && L.gate_inp_s.nb1 == 0) L.gate_inp_s.nb1 = (size_t) L.gate_inp_s.ne0 * 4;
            if (i == hp.ple_layer) {
                L.ple_key = lmat(i, "ple_key.weight"); L.ple_value = lmat(i, "ple_value.weight");
                L.ple_norm_key = lf32(i, "ple_norm_key.weight"); L.ple_norm_query = lf32(i, "ple_norm_query.weight");
                L.ple_norm_conv = lf32(i, "ple_norm_conv.weight");
                const Mat cw = lmat(i, "ple_conv1d.weight");
                if (cw.type == T_F32) L.ple_conv = (const float *) cw.data; else { L.ple_conv_raw = cw.data; L.ple_conv_type = cw.type; }
                L.ple_state = (float *) cache(i, 3);
            }
        }
        m.out.norm = f32("output_hc_norm.weight"); m.out.down = mat("output_hc_down.weight"); m.out.up = mat("output_hc_up.weight");
        m.head = mat("output.weight");
        if (!m.head.data) m.head = mat("token_embd.weight");      // (tied)
        m.tok_embd = mat("token_embd.weight");
        m.n_vocab = (int) m.head.ne1;
        if (!why.empty()) return Status::no(Code::NotSupported, why);
        // the n-gram table stays in RAM: rows read on the host each step
        if (hp.ple_layer >= 0) {
            const TensorDesc * t = T.find("per_layer_token_embd.weight");
            if (!t || !t->host) return Status::no(Code::NotSupported, "the n-gram table isn't readable from the host");
            ple_table = (const uint8_t *) t->host; ple_type = (int) t->type; ple_row_bytes = t->nb[1];
            if (const TensorDesc * s = T.find("per_layer_token_embd.scale")) { if (s->host) std::memcpy(&ple_scale, s->host, 4); }
            const size_t K = (size_t) m.ple_heads * m.ple_dim;
            Status st = core.gpu().alloc(MemKind::Pinned, (size_t) kWidestWindow * K * 4, &ple_stage);
            if (st.ok()) st = core.gpu().alloc(MemKind::Device, (size_t) kWidestWindow * K * 4, (void **) &ple_dev);
            if (!st.ok()) return st;
        }
        Status st = core.gpu().alloc(MemKind::Device, 16, (void **) &keep_dev);
        if (!st.ok()) return st;
        const StepIo & io = core.io();
        Options o;
        o.stream = core.compute().p;
        o.scratch = core.scratch().decode(kWidestWindow);
        o.dev_n_tok = &io.args->n_tok; o.dev_pos0 = &io.args->pos0; o.dev_undo = &io.args->undo; o.dev_n_keep = keep_dev;
        o.dev_tokens = io.tokens; o.dev_logits = io.logits; o.vocab_stride = io.vocab_stride; o.dev_ple_rows = ple_dev;
        // check G from the engine's own recording until the core's GraphCache prints its fingerprints
        o.graph_hash = std::getenv("TIERLM_GRAPH_HASH") && std::strcmp(std::getenv("TIERLM_GRAPH_HASH"), "0") != 0;
        std::string err;
        eng.reset(Engine::create(m, o, err));
        if (!eng) return Status::no(Code::NotSupported, err);
        model = m;
        return Status::good();
    }

    Status before_step(const StepInfo & s) override {
        if (s.seq != 0) return Status::no(Code::NotSupported, "one conversation at a time");
        if (s.n_tok < 1 || s.n_tok > kWidestWindow) return Status::no(Code::NotSupported, "window wider than 16");
        hist.resize((size_t) s.pos0);                    // (positions past pos0 were undone or never kept)
        hist.insert(hist.end(), s.tokens, s.tokens + s.n_tok);
        if (hp.ple_layer < 0) return Status::good();
        const int NH = hp.ng.heads(), D = model.ple_dim;
        float * out = (float *) ple_stage;
        std::vector<int32_t> rows((size_t) NH);
        for (int c = 0; c < s.n_tok; ++c) {
            hp.ng.rows(hist.data(), s.pos0 + c, rows.data());
            for (int k = 0; k < NH; ++k) {
                const uint8_t * row = ple_table + (size_t) rows[(size_t) k] * ple_row_bytes;
                const TypeInfo ti = qtype_info(ple_type);
                float * o = out + ((size_t) c * NH + k) * D;
                for (int j = 0; j < D; ++j) o[j] = deq(ple_type, row + (size_t) (j / ti.blk) * ti.bytes, j % ti.blk) * ple_scale;
            }
        }
        return c->gpu().copy(c->compute(), ple_dev, ple_stage, (size_t) s.n_tok * NH * D * 4);
    }

    Status record_decode(int width, StreamH s) override {
        (void) s;
        if (!eng) return Status::no(Code::NotSupported, "not bound");
        return eng->record(width, nullptr) == 0 ? Status::good() : Status::no(Code::DeviceError, eng->error());
    }

    void reset(int seq) override {
        if (seq != 0 || !c) return;
        hist.clear();
        for (int i = 0; i < model.n_layer; ++i) {
            const Layer & L = model.layers[(size_t) i];
            const int CD = 2 * hp.S * hp.Hk + hp.S * hp.Hv;
            if (L.ssm_state) (void) c->gpu().zero(c->compute(), L.ssm_state, (size_t) hp.Hv * hp.S * hp.S * 4);
            if (L.conv_state) (void) c->gpu().zero(c->compute(), L.conv_state, (size_t) CD * (hp.kc - 1) * 4);
            if (L.ple_state) (void) c->gpu().zero(c->compute(), L.ple_state, (size_t) (hp.ple_kernel - 1) * hp.ng.ngram * hp.HC * hp.E * 4);
        }
        (void) c->gpu().sync(c->compute());
    }

    void accept(int seq, int n_tok, int n_keep) override {
        if (seq != 0 || !eng) return;
        const int32_t k = n_keep;
        (void) c->gpu().copy(c->compute(), keep_dev, &k, 4);
        (void) eng->record_commit();
        (void) c->gpu().sync(c->compute());
        const int64_t start = (int64_t) hist.size() - n_tok;
        if (start >= 0) hist.resize((size_t) (start + n_keep));
    }

    Status accept_on_device(int width, StreamH s) override {
        (void) width;
        if (!eng) return Status::no(Code::NotSupported, "not bound");
        const StepIo & io = c->io();
        if (!io.keep) return Status::no(Code::NotSupported, "no keep report");
        Status st = c->gpu().copy(s, keep_dev, &io.keep->n_keep, 4);
        if (!st.ok()) return st;
        return eng->record_commit() == 0 ? Status::good() : Status::no(Code::DeviceError, eng->error());
        // (the host history follows in save_host / the next before_step: positions past the kept ones are cut there)
    }

    void save_host(int seq, std::vector<uint8_t> & out) const override {
        out.clear();
        if (seq != 0) return;
        out.resize(hist.size() * 4);
        if (!hist.empty()) std::memcpy(out.data(), hist.data(), out.size());
    }
    Status load_host(int seq, const std::vector<uint8_t> & in) override {
        if (seq != 0) return Status::no(Code::NotSupported, "one conversation at a time");
        hist.assign(in.size() / 4, 0);
        if (!hist.empty()) std::memcpy(hist.data(), in.data(), hist.size() * 4);
        return Status::good();
    }

    void trace_points(std::vector<TracePoint> & out) const override {
        out.clear();
        for (int i = 0; i < hp.n_layer; ++i) {
            out.push_back({"attn_out", i, hp.E});
            out.push_back({"ffn_out", i, hp.E});
        }
        out.push_back({"final", -1, hp.E});
    }
    Status record_decode_traced(int width, StreamH s, float * dst, const size_t * offsets) override {
        (void) s;
        if (!eng) return Status::no(Code::NotSupported, "not bound");
        const TraceDst td{dst, offsets};
        return eng->record(width, &td) == 0 ? Status::good() : Status::no(Code::DeviceError, eng->error());
    }

    const Model & bound_model() const { return model; }
    const float * staged_ple_rows() const { return (const float *) ple_stage; }

private:
    Hp hp;
    Core * c = nullptr;
    std::unique_ptr<Engine> eng;
    Model model;
    std::vector<int32_t> hist;
    const uint8_t * ple_table = nullptr;
    int ple_type = 0;
    size_t ple_row_bytes = 0;
    float ple_scale = 1.0f;
    void * ple_stage = nullptr;
    float * ple_dev = nullptr;
    int32_t * keep_dev = nullptr;

    Model probe_model() const {
        Model m;
        m.n_layer = hp.n_layer; m.n_embd = hp.E; m.hc = hp.HC; m.rms_eps = hp.eps; m.hc_prescaled = false;
        m.ssm_state = hp.S; m.ssm_k_heads = hp.Hk; m.ssm_v_heads = hp.Hv; m.ssm_conv = hp.kc; m.dn_sigmoid_gate = true;
        m.n_head = hp.nh; m.n_head_kv = hp.nkv; m.head_dim = hp.hd; m.n_rot = hp.n_rot; m.rope_base = hp.rope_base;
        m.qsa_heads = hp.qsa_heads; m.qsa_dim = hp.qsa_dim; m.qsa_budget = hp.qsa_budget;
        m.n_expert = hp.n_expert; m.n_expert_used = hp.n_used; m.n_ff_exp = hp.F; m.n_ff_shexp = hp.F2;
        m.expert_renorm = true; m.expert_scale = hp.expert_scale != 0.0f ? hp.expert_scale : 1.0f;
        m.ctx = (int) hp.ctx;
        if (hp.ple_layer >= 0) { m.ple_dim = hp.ple_dim; m.ple_heads = hp.ng.heads(); m.ple_kernel = hp.ple_kernel; m.ple_dil = hp.ng.ngram; }
        m.layers.resize((size_t) hp.n_layer);
        int slot = 0;
        for (int i = 0; i < hp.n_layer; ++i) {
            Layer & L = m.layers[(size_t) i];
            L.kind = hp.recurrent[(size_t) i] ? DELTANET : ATTENTION;
            if (!hp.recurrent[(size_t) i] && hp.ratio[(size_t) i]) { L.qsa_ratio = hp.ratio[(size_t) i]; L.qsa_slot = slot++; }
        }
        m.n_qsa = slot;
        m.hc_rank = hp.rank;         // (checked against the mixers' up tensors at bind)
        m.n_vocab = 1;
        return m;
    }
};

std::unique_ptr<Family> make_qwen4exp() { return std::unique_ptr<Family>(new Qwen4Family()); }

} // namespace

// Test hooks (emu_test's standalone-mode run): the Model a bound family made, the n-gram rows its last before_step staged
const Model * qwen4exp_bound_model(const Family * f) { auto * q = dynamic_cast<const Qwen4Family *>(f); return q ? &q->bound_model() : nullptr; }
const float * qwen4exp_staged_ple(const Family * f) { auto * q = dynamic_cast<const Qwen4Family *>(f); return q ? q->staged_ple_rows() : nullptr; }

// Registered when this object file is linked in (the integrator links it whole: CMAKE_CHANGES.md)
static FamilyEntry qwen4exp_entry("qwen4exp", &make_qwen4exp);
int qwen4exp_family_linked = 1;      // a symbol a test or the core can refer to so the linker keeps this file

} // namespace q4x
} // namespace tlm
