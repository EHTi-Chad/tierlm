// qwen35 family (tlm::Family) over the decode step (q35.h). Registered for GGUF architectures "qwen35" (Qwen3.5 / 3.6 /
// 3.8 dense), "qwen35moe" (Qwen3.5 / 3.6 MoE) and "qwen3next" (Qwen3-Next / Qwen3-Coder-Next: the same maths with the
// value heads grouped by key head and beta/alpha per key head).
//
// describe() reads the settings and asks for: DeltaNet memories and convolution inputs (Fixed, no undo copies: the
// window's inputs are the journal, see q35_engine.cu), keys/values (Rows, f16), one decode scratch for windows of up to
// 16. bind() makes the engine in family mode: it enqueues on the core's stream into the core's scratch, reads StepArgs
// and token ids from StepIo and writes logits there. No host work a step. Undo: windows marked undoable leave the
// conversation state alone; accept() / accept_on_device() advance it by the kept tokens.
//
// Not here yet (the old path keeps running such models): weights or experts outside VRAM (ExpertTable slots, the
// mailbox), RAM layers, more than one conversation, scaled rotary positions, image positions (M-RoPE sections: text
// positions rotate as plain NeoX, which is what M-RoPE gives when its three parts are equal), prompt chunks
// (record_prompt: prompts go through decode windows), older Qwen3-Next files with q/k/v/z in one interleaved tensor
// (ssm_in), the MTP draft block (drafter()). Plain C++: no GPU names, no ggml.
#include "q35.h"
#include "tlm/family.h"
#include "core/registry.h"
#include "quant.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace tlm {
namespace q35 {
namespace {

struct Hp {
    std::string arch;
    int n_layer = 0, n_nextn = 0, E = 0, S = 0, Hk = 0, Hv = 0, kc = 0, nh = 0, nkv = 0, hd = 0, n_rot = 0, ff = 0;
    int n_expert = 0, n_used = 0, F = 0, F2 = 0;
    bool renorm = true;
    float eps = 1e-6f, rope_base = 10000.0f, expert_scale = 0.0f;
    int64_t ctx = 0;
    std::vector<int> recurrent;
};

class Qwen35Family final : public Family {
public:
    explicit Qwen35Family(const char * arch) : arch_name(arch) {}
    const char * name() const override { return arch_name; }

    Status describe(const ModelInfo & info, FamilyNeeds & out) override {
        const std::string & a = info.arch();
        if (a != "qwen35" && a != "qwen35moe" && a != "qwen3next") return Status::no(Code::NotSupported, "not a Qwen3.5 / Qwen3-Next file");
        Hp & h = hp;
        h.arch = a;
        h.n_nextn = (int) info.num("nextn_predict_layers", 0);
        h.n_layer = (int) info.num("block_count", 0) - h.n_nextn;      // (the MTP blocks come after the real layers)
        h.E = (int) info.num("embedding_length", 0);
        h.S = (int) info.num("ssm.state_size", 0); h.Hk = (int) info.num("ssm.group_count", 0); h.Hv = (int) info.num("ssm.time_step_rank", 0);
        h.kc = (int) info.num("ssm.conv_kernel", 4);
        h.nh = (int) info.num("attention.head_count", 0); h.nkv = (int) info.num("attention.head_count_kv", 0);
        h.hd = (int) info.num("attention.key_length", 0); h.n_rot = (int) info.num("rope.dimension_count", h.hd);
        h.eps = (float) info.real("attention.layer_norm_rms_epsilon", 1e-6);
        h.rope_base = (float) info.real("rope.freq_base", 10000.0);
        h.ff = (int) info.num("feed_forward_length", 0);
        h.ctx = info.num("context_length", 0);
        if (a != "qwen35") {
            h.n_expert = (int) info.num("expert_count", 0); h.n_used = (int) info.num("expert_used_count", 0);
            h.F = (int) info.num("expert_feed_forward_length", 0); h.F2 = (int) info.num("expert_shared_feed_forward_length", 0);
            h.renorm = info.flag("expert_weights_norm", true);        // (src/model/load.cpp: on unless the file says otherwise)
            h.expert_scale = (float) info.real("expert_weights_scale", 0.0);
            if (h.n_expert <= 0 || h.n_used <= 0) return Status::no(Code::BadFile, "expert counts missing");
        }
        if (info.has("rope.scaling.type") || info.has("rope.scaling.factor")) return Status::no(Code::NotSupported, "scaled rotary positions");
        if (h.n_layer <= 0 || h.E <= 0 || h.ctx <= 0 || h.Hk <= 0 || h.Hv <= 0 || h.Hv % h.Hk) return Status::no(Code::BadFile, "Qwen3.5 settings missing");
        h.recurrent.assign((size_t) h.n_layer, 0);
        std::vector<int64_t> rl;
        if (info.gguf().get_ints(info.key("attention.recurrent_layers"), rl) && !rl.empty()) {
            for (int i = 0; i < h.n_layer && i < (int) rl.size(); ++i) h.recurrent[(size_t) i] = rl[(size_t) i] != 0;
        } else {
            int interval = (int) info.num("full_attention_interval", 4);
            if (interval <= 0) interval = 4;
            for (int i = 0; i < h.n_layer; ++i) h.recurrent[(size_t) i] = (i + 1) % interval != 0;
        }
        const int CD = 2 * h.S * h.Hk + h.S * h.Hv;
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
            }
        }
        out.max_window = kWidestWindow;
        // one scratch for every width (the engine's buffers have 16 columns): asked for at the widest. The DeltaNet inputs
        // of a check stay there until its accept: the core must not reuse decode scratch in between.
        const size_t sb = Engine::scratch_bytes(probe_model());
        for (int w = 1; w <= kWidestWindow; ++w) out.scratch_decode[w] = w == kWidestWindow ? sb : 256;
        out.n_vocab = 0;
        out.tap_width = h.E;            // StepIo::taps: each row's hidden state after the final norm (the MTP block's input)
        out.rewindable = true;
        if (h.n_expert > 0) { out.n_moe_layers = 0; out.n_used = 0; }   // (no routing feedback yet)
        return Status::good();
    }

    // Placement priority (what the core's check P lines print as the tensor's purpose): the core's name rules, with this
    // family's oddities: a DeltaNet layer's attn_qkv / attn_gate / attn_qkv_gate are the recurrent mixer's, not
    // attention's; the shared expert's gate row is the shared expert's, not the router's; and the MTP block (layers from
    // n_layer on, which keep ordinary names besides the nextn.* ones) is draft weights, placed after the real layers.
    Role role_of(const std::string & name) const override {
        int il = -1, off = 0;
        if (std::sscanf(name.c_str(), "blk.%d.%n", &il, &off) != 1 || off <= 0) return Role::Other;
        if (il >= hp.n_layer && hp.n_layer > 0) return Role::Draft;
        const std::string s = name.substr((size_t) off);
        if (il < (int) hp.recurrent.size() && hp.recurrent[(size_t) il] && s.compare(0, 5, "attn_") == 0 && s.find("norm") == std::string::npos)
            return Role::Recurrent;
        if (s.compare(0, 18, "ffn_gate_inp_shexp") == 0) return Role::SharedExpert;
        return Role::Other;                 // (the core's rules decide)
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
            if (t->layout != Layout::File && t->layout != Layout::Q8FromBf16 && t->layout != Layout::F16FromBf16) { if (why.empty()) why = n + ": a repacked layout"; return w; }
            w.data = t->dev; w.type = (int) t->type; w.ne0 = t->ne[0]; w.ne1 = t->ne[1]; w.ne2 = t->ne[2]; w.nb1 = t->nb[1]; w.nb2 = t->nb[2];
            if (w.ne1 == 1 && w.nb1 == 0) w.nb1 = (size_t) row_bytes(w.type, w.ne0);     // (1-D: one row)
            return w;
        };
        auto lmat = [&](int il, const char * s) { return mat("blk." + std::to_string(il) + "." + s); };
        auto f32 = [&](const std::string & n) -> const float * {
            const TensorDesc * t = T.find(n);
            if (!t) return nullptr;
            if (t->type != T_F32 || t->home != Home::Vram || !t->dev) { if (why.empty()) why = n + ": not F32 on the card"; return nullptr; }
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
        if (core.context().n_seq() != 1) return Status::no(Code::NotSupported, "one conversation at a time");
        m.ctx = 0;
        for (int i = 0; i < m.n_layer; ++i) {
            Layer & L = m.layers[(size_t) i];
            L.attn_norm = lf32(i, "attn_norm.weight");
            L.ffn_norm = T.layer(i, "post_attention_norm.weight") ? lf32(i, "post_attention_norm.weight") : lf32(i, "ffn_norm.weight");
            if (L.kind == DELTANET) {
                if (T.layer(i, "ssm_in.weight")) return Status::no(Code::NotSupported, "an older Qwen3-Next file (q, k, v and z interleaved in ssm_in)");
                L.qkvz = lmat(i, "attn_qkv_gate.weight"); L.qkv = lmat(i, "attn_qkv.weight"); L.z = lmat(i, "attn_gate.weight");
                L.ba = lmat(i, "ssm_beta_alpha.weight"); L.beta = lmat(i, "ssm_beta.weight"); L.alpha = lmat(i, "ssm_alpha.weight");
                L.ba_grouped = lmat(i, "ssm_ba.weight");
                L.ssm_out = lmat(i, "ssm_out.weight");
                L.conv_w = lf32(i, "ssm_conv1d.weight"); L.dt = lf32(i, "ssm_dt.bias"); L.a = lf32(i, "ssm_a"); L.ssm_norm = lf32(i, "ssm_norm.weight");
                L.ssm_state = (float *) cache(i, 0); L.conv_state = (float *) cache(i, 1);
                if (T.layer(i, "ssm_conv1d.bias")) return Status::no(Code::NotSupported, "a DeltaNet convolution with a bias");
            } else {
                L.wq = lmat(i, "attn_q.weight"); L.wk = lmat(i, "attn_k.weight"); L.wv = lmat(i, "attn_v.weight"); L.wo = lmat(i, "attn_output.weight");
                L.q_norm = lf32(i, "attn_q_norm.weight"); L.k_norm = lf32(i, "attn_k_norm.weight");
                L.k_cache = cache(i, 0); L.v_cache = cache(i, 1);
                L.k_row = L.v_row = (size_t) hp.nkv * hp.hd * 2;
                if (T.layer(i, "attn_q.bias") || T.layer(i, "attn_sinks.weight")) return Status::no(Code::NotSupported, "this attention variant");
            }
            if (hp.n_expert > 0) {
                L.router = lmat(i, "ffn_gate_inp.weight");
                L.gate_up_x = lmat(i, "ffn_gate_up_exps.weight"); L.gate_x = lmat(i, "ffn_gate_exps.weight"); L.up_x = lmat(i, "ffn_up_exps.weight");
                L.down_x = lmat(i, "ffn_down_exps.weight");
                L.gate_s = lmat(i, "ffn_gate_shexp.weight"); L.up_s = lmat(i, "ffn_up_shexp.weight"); L.down_s = lmat(i, "ffn_down_shexp.weight");
                L.gate_inp_s = lmat(i, "ffn_gate_inp_shexp.weight");
                for (const char * s : {"ffn_gate_up_exps.scale", "ffn_gate_exps.scale", "ffn_up_exps.scale", "ffn_down_exps.scale", "exp_probs_b.bias"})
                    if (T.layer(i, s)) return Status::no(Code::NotSupported, std::string("experts with ") + s);
            } else {
                L.gate = lmat(i, "ffn_gate.weight"); L.up = lmat(i, "ffn_up.weight"); L.down = lmat(i, "ffn_down.weight");
            }
        }
        m.out_norm = f32("output_norm.weight");
        m.head = mat("output.weight");
        if (!m.head.data) m.head = mat("token_embd.weight");      // (tied)
        m.tok_embd = mat("token_embd.weight");
        m.n_vocab = (int) m.head.ne1;
        if (!why.empty()) return Status::no(Code::NotSupported, why);
        if (m.ctx <= 0) m.ctx = (int) hp.ctx;
        Status st = core.gpu().alloc(MemKind::Device, 16, (void **) &keep_dev);
        if (!st.ok()) return st;
        const StepIo & io = core.io();
        Options o;
        o.stream = core.compute().p;
        o.scratch = core.scratch().decode(kWidestWindow);
        o.dev_n_tok = &io.args->n_tok; o.dev_pos0 = &io.args->pos0; o.dev_undo = &io.args->undo; o.dev_n_keep = keep_dev;
        o.dev_tokens = io.tokens; o.dev_logits = io.logits; o.vocab_stride = io.vocab_stride;
        o.want_hidden = io.taps != nullptr; o.dev_hidden = io.taps;
        o.graph_hash = std::getenv("TIERLM_GRAPH_HASH") && std::strcmp(std::getenv("TIERLM_GRAPH_HASH"), "0") != 0;
        if (const char * t = std::getenv("TIERLM_Q35_TIER_T")) o.tier_t_min = std::atoi(t);
        std::string err;
        eng.reset(Engine::create(m, o, err));
        if (!eng) return Status::no(Code::NotSupported, err);
        model = m;
        return Status::good();
    }

    Status before_step(const StepInfo & s) override {
        if (s.seq != 0) return Status::no(Code::NotSupported, "one conversation at a time");
        if (s.n_tok < 1 || s.n_tok > kWidestWindow) return Status::no(Code::NotSupported, "window wider than 16");
        if (s.pos0 + s.n_tok > model.ctx) return Status::no(Code::NotSupported, "past the context memory");
        return Status::good();
    }

    Status record_decode(int width, StreamH s) override {
        (void) s;
        if (!eng) return Status::no(Code::NotSupported, "not bound");
        return eng->record(width, nullptr) == 0 ? Status::good() : Status::no(Code::DeviceError, eng->error());
    }

    void reset(int seq) override {
        if (seq != 0 || !c) return;
        const int CD = 2 * hp.S * hp.Hk + hp.S * hp.Hv;
        for (const Layer & L : model.layers) {
            if (L.ssm_state) (void) c->gpu().zero(c->compute(), L.ssm_state, (size_t) hp.Hv * hp.S * hp.S * 4);
            if (L.conv_state) (void) c->gpu().zero(c->compute(), L.conv_state, (size_t) CD * (hp.kc - 1) * 4);
        }
        (void) c->gpu().sync(c->compute());
    }

    void accept(int seq, int n_tok, int n_keep) override {
        (void) n_tok;
        if (seq != 0 || !eng) return;
        const int32_t k = n_keep;
        (void) c->gpu().copy(c->compute(), keep_dev, &k, 4);
        (void) eng->record_commit();
        (void) c->gpu().sync(c->compute());
    }

    Status accept_on_device(int width, StreamH s) override {
        (void) width;
        if (!eng) return Status::no(Code::NotSupported, "not bound");
        const StepIo & io = c->io();
        if (!io.keep) return Status::no(Code::NotSupported, "no keep report");
        Status st = c->gpu().copy(s, keep_dev, &io.keep->n_keep, 4);
        if (!st.ok()) return st;
        return eng->record_commit() == 0 ? Status::good() : Status::no(Code::DeviceError, eng->error());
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

private:
    const char * arch_name;
    Hp hp;
    Core * c = nullptr;
    std::unique_ptr<Engine> eng;
    Model model;
    int32_t * keep_dev = nullptr;

    Model probe_model() const {
        Model m;
        m.n_layer = hp.n_layer; m.n_embd = hp.E; m.rms_eps = hp.eps;
        m.ssm_state = hp.S; m.ssm_k_heads = hp.Hk; m.ssm_v_heads = hp.Hv; m.ssm_conv = hp.kc;
        m.v_grouped = hp.arch == "qwen3next"; m.dn_sigmoid_gate = false;
        m.n_head = hp.nh; m.n_head_kv = hp.nkv; m.head_dim = hp.hd; m.n_rot = hp.n_rot; m.rope_base = hp.rope_base;
        m.n_ff = hp.ff;
        m.n_expert = hp.n_expert; m.n_expert_used = hp.n_used; m.n_ff_exp = hp.F; m.n_ff_shexp = hp.F2;
        m.expert_renorm = hp.renorm; m.expert_scale = hp.expert_scale != 0.0f ? hp.expert_scale : 1.0f;
        m.ctx = (int) hp.ctx;
        m.n_vocab = 1;
        m.layers.resize((size_t) hp.n_layer);
        for (int i = 0; i < hp.n_layer; ++i) m.layers[(size_t) i].kind = hp.recurrent[(size_t) i] ? DELTANET : ATTENTION;
        return m;
    }
};

std::unique_ptr<Family> make_qwen35() { return std::unique_ptr<Family>(new Qwen35Family("qwen35")); }
std::unique_ptr<Family> make_qwen35moe() { return std::unique_ptr<Family>(new Qwen35Family("qwen35moe")); }
std::unique_ptr<Family> make_qwen3next() { return std::unique_ptr<Family>(new Qwen35Family("qwen3next")); }

} // namespace

// Test hook: the Model a bound family made (emu_test's standalone-mode run)
const Model * qwen35_bound_model(const Family * f) { auto * q = dynamic_cast<const Qwen35Family *>(f); return q ? &q->bound_model() : nullptr; }

// Registered when this object file is linked in (the integrator links it whole: CMAKE_CHANGES.md)
static FamilyEntry qwen35_entry("qwen35", &make_qwen35);
static FamilyEntry qwen35moe_entry("qwen35moe", &make_qwen35moe);
static FamilyEntry qwen3next_entry("qwen3next", &make_qwen3next);
int qwen35_family_linked = 1;        // a symbol a test or the core can refer to so the linker keeps this file

} // namespace q35
} // namespace tlm
