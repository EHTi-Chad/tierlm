// gpt-oss family (tlm::Family) over the decode step (gpo.h). Registered for GGUF architecture "gpt-oss" (gpt-oss-20b,
// gpt-oss-120b, HyperNova-60B).
//
// describe() reads the settings (src/model/load.cpp's gpt-oss branch: the sliding-window pattern, YaRN without rounding)
// and asks for keys / values per layer: Rows (one a position) for full-attention layers, a Ring of n_swa + 2 x 16 rows
// for sliding ones, and one decode scratch for windows of up to 16. bind() makes the engine in family mode: it enqueues
// on the core's stream into the core's scratch, reads StepArgs and token ids from StepIo and writes logits there. No host
// work a step, and no conversation state but the caches, so accept() and accept_on_device() have nothing to do.
//
// Not here yet (the old path keeps running such files): weights or experts outside VRAM (ExpertTable slots, the
// mailbox: the CPU recipe would be CpuExpertRecipe::SwiGluOai with the three bias tables), RAM layers, more than one
// conversation, prompt chunks (record_prompt: prompts go through decode windows), NVFP4 per-expert scales.
// Plain C++: no GPU names, no ggml.
#include "gpo.h"
#include "tlm/family.h"
#include "core/registry.h"
#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace tlm {
namespace gpo {
namespace {

struct Hp {
    int n_layer = 0, E = 0, nh = 0, nkv = 0, hd = 0, n_rot = 0, n_expert = 0, n_used = 0, F = 0, n_swa = 0;
    float eps = 1e-5f, rope_base = 150000.0f, attn_factor = 1.0f;
    std::vector<float> rope_ff;
    int64_t ctx = 0;
    std::vector<int> swa;
    bool kv_q8 = false;
};

class GptOssFamily final : public Family {
public:
    const char * name() const override { return "gpt-oss"; }

    Status describe(const ModelInfo & info, FamilyNeeds & out) override {
        if (info.arch() != "gpt-oss") return Status::no(Code::NotSupported, "not a gpt-oss file");
        Hp & h = hp;
        h.n_layer = (int) info.num("block_count", 0);
        h.E = (int) info.num("embedding_length", 0);
        h.nh = (int) info.num("attention.head_count", 0); h.nkv = (int) info.num("attention.head_count_kv", h.nh);
        h.hd = (int) info.num("attention.key_length", 0);
        if (h.hd == 0 && h.nh > 0) h.hd = h.E / h.nh;
        h.n_rot = (int) info.num("rope.dimension_count", h.hd);
        if (h.n_rot == 0) h.n_rot = h.hd;
        h.eps = (float) info.real("attention.layer_norm_rms_epsilon", 1e-5);
        h.rope_base = (float) info.real("rope.freq_base", 10000.0);
        h.n_expert = (int) info.num("expert_count", 0); h.n_used = (int) info.num("expert_used_count", 0);
        h.F = (int) info.num("expert_feed_forward_length", info.num("feed_forward_length", 0));
        h.ctx = info.num("context_length", 4096);
        h.n_swa = (int) info.num("attention.sliding_window", 0);
        if (h.n_layer <= 0 || h.E <= 0 || h.nh <= 0 || h.hd <= 0 || h.n_expert <= 0 || h.n_used <= 0 || h.ctx <= 0)
            return Status::no(Code::BadFile, "gpt-oss settings missing");
        // sliding-window layers: the file's list, or every pattern-th layer full (default 2: the even layers slide)
        h.swa.assign((size_t) h.n_layer, 0);
        std::vector<int64_t> pat;
        if (info.gguf().type_of(info.key("attention.sliding_window_pattern")) == KvType::Arr &&
            info.gguf().get_ints(info.key("attention.sliding_window_pattern"), pat)) {
            for (int i = 0; i < h.n_layer && i < (int) pat.size(); ++i) h.swa[(size_t) i] = pat[(size_t) i] != 0;
        } else {
            const int p = (int) info.num("attention.sliding_window_pattern", 2);
            for (int i = 0; i < h.n_layer; ++i) h.swa[(size_t) i] = p <= 0 || i % p < p - 1;
        }
        if (h.n_swa <= 0) std::fill(h.swa.begin(), h.swa.end(), 0);
        // YaRN as Hugging Face computes it, without rounding the ramp's ends (src/model/load.cpp, "truncate": false)
        std::string type;
        info.gguf().get_str(info.key("rope.scaling.type"), type);
        const double factor = info.real("rope.scaling.factor", 1.0);
        h.rope_ff.clear(); h.attn_factor = 1.0f;
        if (type == "yarn" && factor > 1.0) {
            const double base = h.rope_base, orig = (double) info.num("rope.scaling.original_context_length", 0);
            const double bf = info.real("rope.scaling.yarn_beta_fast", 32.0), bs = info.real("rope.scaling.yarn_beta_slow", 1.0);
            const int dim = h.n_rot;
            if (orig > 0 && dim > 0) {
                auto corr = [&](double rot) { return dim * std::log(orig / (rot * 2 * 3.14159265358979323846)) / (2 * std::log(base)); };
                double lo = std::max(corr(bf), 0.0), hi = std::min(corr(bs), (double) dim - 1);
                if (lo == hi) hi += 0.001;
                h.rope_ff.resize((size_t) dim / 2);
                for (int i = 0; i < dim / 2; ++i) {
                    const double ramp = std::min(1.0, std::max(0.0, (i - lo) / (hi - lo))), e = 1.0 - ramp;
                    h.rope_ff[(size_t) i] = (float) (1.0 / ((1.0 - e) / factor + e));
                }
                h.attn_factor = (float) (0.1 * std::log(factor) + 1.0);
            }
        } else if (!type.empty() && type != "none" && factor > 1.0)
            return Status::no(Code::NotSupported, "rope scaling '" + type + "'");
        // context memory: f16, or q8_0 with TIERLM_GPO_KV=q8_0 (opt-in until the core passes the user's cache type)
        const char * kvs = std::getenv("TIERLM_GPO_KV");
        h.kv_q8 = kvs && std::strcmp(kvs, "q8_0") == 0 && h.hd % 32 == 0;
        // sliding layers in rings unless TIERLM_SWA_RING=0 (the ggml path's switch: one row a position instead)
        const char * rs = std::getenv("TIERLM_SWA_RING");
        const bool rings = !(rs && std::strcmp(rs, "0") == 0);
        out = FamilyNeeds{};
        for (int i = 0; i < h.n_layer; ++i) {
            CacheSpec k;
            k.layer = i; k.part = 0;
            k.row_bytes = h.kv_q8 ? (size_t) h.nkv * h.hd / 32 * 34 : (size_t) h.nkv * h.hd * 2; k.type = h.kv_q8 ? T_Q8_0 : T_F16;
            if (h.swa[(size_t) i] && rings && (int64_t) h.n_swa + 2 * kWidestWindow < h.ctx) { k.kind = CacheSpec::Ring; k.rows = h.n_swa + 2 * kWidestWindow; }
            else { k.kind = CacheSpec::Rows; k.rows = h.ctx; }
            CacheSpec v = k; v.part = 1;
            out.caches.push_back(k); out.caches.push_back(v);
        }
        out.max_window = kWidestWindow;
        const size_t sb = Engine::scratch_bytes(probe_model());
        for (int w = 1; w <= kWidestWindow; ++w) out.scratch_decode[w] = w == kWidestWindow ? sb : 256;
        out.n_vocab = 0;
        out.tap_width = h.E;            // StepIo::taps: each row's hidden state after the final norm (drafters' input)
        out.rewindable = true;
        out.n_moe_layers = 0; out.n_used = 0;     // (no routing feedback yet)
        return Status::good();
    }

    // Placement priority (check P's purpose): the core's name rules, with one oddity: the experts' bias tables
    // (ffn_{gate,up,down}_exps.bias, [n_expert][rows] F32, 0.4 MB a layer on gpt-oss-20b) go with the router, so they
    // stay on the card whatever happens to the expert weights (the experts kernels read them by expert id).
    Role role_of(const std::string & name) const override {
        int il = -1, off = 0;
        if (std::sscanf(name.c_str(), "blk.%d.%n", &il, &off) != 1 || off <= 0) return Role::Other;
        const std::string s = name.substr((size_t) off);
        if (s.find("_exps.bias") != std::string::npos) return Role::Router;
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
            if (w.ne1 == 1 && w.nb1 == 0) w.nb1 = (size_t) row_bytes(w.type, w.ne0);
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
        if (core.context().n_seq() != 1) return Status::no(Code::NotSupported, "one conversation at a time");
        m.ctx = 0;
        for (int i = 0; i < m.n_layer; ++i) {
            Layer & L = m.layers[(size_t) i];
            L.attn_norm = lf32(i, "attn_norm.weight");
            L.ffn_norm = lf32(i, "post_attention_norm.weight");
            L.wq = lmat(i, "attn_q.weight"); L.wk = lmat(i, "attn_k.weight"); L.wv = lmat(i, "attn_v.weight"); L.wo = lmat(i, "attn_output.weight");
            L.bq = lf32(i, "attn_q.bias"); L.bk = lf32(i, "attn_k.bias"); L.bv = lf32(i, "attn_v.bias"); L.bo = lf32(i, "attn_output.bias");
            L.sinks = lf32(i, "attn_sinks.weight");
            for (int part = 0; part < 2; ++part) {
                const int ci = core.context().find(i, 0, part);
                if (ci < 0) return Status::no(Code::NotSupported, "no context memory for layer " + std::to_string(i));
                const CacheView v = core.context().view(ci, 0);
                if (v.home == CacheHome::Ram || !v.base) return Status::no(Code::NotSupported, "context memory not on the card");
                (part ? L.v_cache : L.k_cache) = v.base;
                (part ? L.v_row : L.k_row) = v.row_bytes ? v.row_bytes : (size_t) out_row();
                if (L.swa && v.rows_reserved < hp.ctx) L.ring = (int) v.rows_reserved;        // (a Ring: cell = position mod rows)
                else if (m.ctx == 0 || v.rows_reserved < m.ctx) m.ctx = (int) v.rows_reserved;
            }
            L.router = lmat(i, "ffn_gate_inp.weight"); L.router_b = lf32(i, "ffn_gate_inp.bias");
            L.gate_up_x = lmat(i, "ffn_gate_up_exps.weight"); L.gate_x = lmat(i, "ffn_gate_exps.weight"); L.up_x = lmat(i, "ffn_up_exps.weight");
            L.down_x = lmat(i, "ffn_down_exps.weight");
            L.gate_b = lf32(i, "ffn_gate_exps.bias"); L.up_b = lf32(i, "ffn_up_exps.bias");
            L.down_b = lf32(i, "ffn_down_exps.bias");
            if (T.layer(i, "ffn_gate_up_exps.bias")) return Status::no(Code::NotSupported, "a joined gate_up bias (no converter writes one)");
            for (const char * s : {"ffn_gate_up_exps.scale", "ffn_gate_exps.scale", "ffn_up_exps.scale", "ffn_down_exps.scale"})
                if (T.layer(i, s)) return Status::no(Code::NotSupported, std::string("experts with ") + s);
        }
        m.out_norm = f32("output_norm.weight");
        m.head = mat("output.weight");
        if (!m.head.data) m.head = mat("token_embd.weight");      // (tied)
        m.tok_embd = mat("token_embd.weight");
        m.n_vocab = (int) m.head.ne1;
        if (!why.empty()) return Status::no(Code::NotSupported, why);
        if (m.ctx <= 0) m.ctx = (int) hp.ctx;
        const StepIo & io = core.io();
        Options o;
        o.stream = core.compute().p;
        o.scratch = core.scratch().decode(kWidestWindow);
        o.dev_n_tok = &io.args->n_tok; o.dev_pos0 = &io.args->pos0;
        o.dev_tokens = io.tokens; o.dev_logits = io.logits; o.vocab_stride = io.vocab_stride;
        o.want_hidden = io.taps != nullptr; o.dev_hidden = io.taps;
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
        if (s.pos0 + s.n_tok > model.ctx) return Status::no(Code::NotSupported, "past the context memory");
        return Status::good();
    }

    Status record_decode(int width, StreamH s) override {
        (void) s;
        if (!eng) return Status::no(Code::NotSupported, "not bound");
        return eng->record(width, nullptr) == 0 ? Status::good() : Status::no(Code::DeviceError, eng->error());
    }

    void reset(int seq) override { (void) seq; }          // (no forward-only state: keys and values are rows the core owns)

    // After a check: nothing to put back. The core has cut the KV rows; the rejected tokens' rows (and ring cells past the
    // kept ones) are overwritten by the next tokens before anyone reads them.
    void accept(int seq, int n_tok, int n_keep) override { (void) seq; (void) n_tok; (void) n_keep; }
    Status accept_on_device(int width, StreamH s) override {
        (void) width; (void) s;
        if (!eng) return Status::no(Code::NotSupported, "not bound");
        return Status::good();                             // (records nothing: an empty accept graph)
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
    Hp hp;
    Core * c = nullptr;
    std::unique_ptr<Engine> eng;
    Model model;

    size_t out_row() const { return hp.kv_q8 ? (size_t) hp.nkv * hp.hd / 32 * 34 : (size_t) hp.nkv * hp.hd * 2; }

    Model probe_model() const {
        Model m;
        m.n_layer = hp.n_layer; m.n_embd = hp.E; m.rms_eps = hp.eps;
        m.n_head = hp.nh; m.n_head_kv = hp.nkv; m.head_dim = hp.hd; m.n_rot = hp.n_rot; m.rope_base = hp.rope_base;
        m.rope_ff = hp.rope_ff; m.rope_attn_factor = hp.attn_factor;
        m.n_swa = hp.n_swa;
        m.n_expert = hp.n_expert; m.n_expert_used = hp.n_used; m.n_ff_exp = hp.F;
        m.kv_type = hp.kv_q8 ? KV_Q8_0 : KV_F16;
        m.ctx = (int) hp.ctx;
        m.n_vocab = 1;
        m.layers.resize((size_t) hp.n_layer);
        for (int i = 0; i < hp.n_layer; ++i) m.layers[(size_t) i].swa = hp.swa[(size_t) i] != 0;
        return m;
    }
};

std::unique_ptr<Family> make_gptoss() { return std::unique_ptr<Family>(new GptOssFamily()); }

} // namespace

// Test hook: the Model a bound family made (emu_test's standalone-mode run)
const Model * gptoss_bound_model(const Family * f) { auto * q = dynamic_cast<const GptOssFamily *>(f); return q ? &q->bound_model() : nullptr; }

// Registered when this object file is linked in (the integrator links it whole: CMAKE_CHANGES.md)
static FamilyEntry gptoss_entry("gpt-oss", &make_gptoss);
int gptoss_family_linked = 1;        // a symbol a test or the core can refer to so the linker keeps this file

} // namespace gpo
} // namespace tlm
