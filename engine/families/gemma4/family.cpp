// gemma4 family (tlm::Family) over the decode step (g4.h). Registered for GGUF architecture "gemma4" (Gemma 4 E2B / E4B
// with per-layer inputs and layers sharing earlier layers' caches, 26B-A4B with experts beside the MLP, 31B dense).
//
// describe() reads the settings and asks for: keys and values per layer that keeps its own cache (sliding layers: a Ring
// of n_swa + 16 cells when that is shorter than the context, else Rows; full layers: Rows), f16, no Fixed state; one
// decode scratch for windows of up to 16. bind() makes the engine in family mode: it enqueues on the core's stream into
// the core's scratch, reads StepArgs and token ids from StepIo and writes logits there. No host work a step.
// Undo: none needed. Nothing runs forward-only: a check's unkept cache rows are positions the next window writes again
// (rows by position; a ring holds the window plus a whole step, so no kept token's row is ever overwritten by a guess).
// accept() does nothing; accept_on_device() records nothing.
//
// Not here yet (the old path keeps running such models): weights or caches outside VRAM (the per-layer token table of
// E2B / E4B is 2.3 / 2.8 GB at Q4: placement may put it in RAM; see README), experts in RAM (ExpertTable slots, mailbox),
// more than one conversation, YaRN rotary scaling, prompt chunks (record_prompt: prompts go through decode windows),
// images (mmproj). Plain C++: no GPU names, no ggml.
#include "g4.h"
#include "tlm/family.h"
#include "core/registry.h"
#include "quant.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace tlm {
namespace g4 {
namespace {

struct Hp {
    int n_layer = 0, E = 0, nh = 0, n_swa = 0, kv_from = 0, P = 0;
    int n_expert = 0, n_used = 0, F = 0;
    float eps = 1e-6f, rope_base = 10000.0f, rope_base_swa = 10000.0f, rope_scale = 1.0f, softcap = 0.0f;
    int64_t ctx = 0;
    std::vector<int> swa, hd, kvh, rot, ff;
    int kv_src(int il) const {
        if (kv_from <= 0 || il < kv_from) return -1;
        for (int j = kv_from - 1; j >= 0; --j) if (swa[(size_t) j] == swa[(size_t) il]) return j;
        return -1;
    }
    int ring(int il) const {                       // cells of layer il's cache
        const int64_t r = (int64_t) n_swa + kWidestWindow;
        return swa[(size_t) il] && r < ctx ? (int) r : (int) ctx;
    }
};

class Gemma4Family final : public Family {
public:
    const char * name() const override { return "gemma4"; }

    Status describe(const ModelInfo & info, FamilyNeeds & out) override {
        if (info.arch() != "gemma4") return Status::no(Code::NotSupported, "not a Gemma 4 file");
        Hp & h = hp;
        h.n_layer = (int) info.num("block_count", 0);
        h.E = (int) info.num("embedding_length", 0);
        h.nh = (int) info.num("attention.head_count", 0);
        h.eps = (float) info.real("attention.layer_norm_rms_epsilon", 1e-6);
        h.rope_base = (float) info.real("rope.freq_base", 10000.0);
        h.rope_base_swa = (float) info.real("rope.freq_base_swa", 10000.0);
        h.n_swa = (int) info.num("attention.sliding_window", 0);
        h.ctx = info.num("context_length", 0);
        h.P = (int) info.num("embedding_length_per_layer_input", 0);
        h.softcap = (float) info.real("final_logit_softcapping", 0.0);
        if (info.has("rope.scaling.type")) {        // (src/model/load.cpp: linear scales the full layers; others aren't read there either)
            std::string t;
            info.gguf().get_str(info.key("rope.scaling.type"), t);
            const double f = info.real("rope.scaling.factor", 1.0);
            if (t == "linear" && f > 0) h.rope_scale = (float) (1.0 / f);
            else if (t != "none" && f != 1.0) return Status::no(Code::NotSupported, "rotary scaling " + t);
        }
        if (h.n_layer <= 0 || h.E <= 0 || h.ctx <= 0 || h.nh <= 0) return Status::no(Code::BadFile, "Gemma 4 settings missing");
        // per layer: sliding or not (the file's bool array, else Hugging Face's default), head size, key/value heads, rotated size
        h.swa.assign((size_t) h.n_layer, 0);
        bool have_pat = false;
        {
            std::vector<int64_t> b;                  // (an array of bools reads as numbers)
            if (info.gguf().type_of(info.key("attention.sliding_window_pattern")) == KvType::Arr &&
                info.gguf().get_ints(info.key("attention.sliding_window_pattern"), b) && (int) b.size() >= h.n_layer) {
                for (int i = 0; i < h.n_layer; ++i) h.swa[(size_t) i] = b[(size_t) i] ? 1 : 0;
                have_pat = true;
            }
        }
        if (!have_pat) for (int i = 0; i < h.n_layer; ++i) h.swa[(size_t) i] = (i + 1) % 6 != 0 && i != h.n_layer - 1;
        const int hd_full = (int) info.num("attention.key_length", 0);
        const int hd_swa = (int) info.num("attention.key_length_swa", hd_full);
        const int rot_full = (int) info.num("rope.dimension_count", hd_full);
        const int rot_swa = (int) info.num("rope.dimension_count_swa", hd_swa);
        if ((int) info.num("attention.value_length", hd_full) != hd_full || (int) info.num("attention.value_length_swa", hd_swa) != hd_swa)
            return Status::no(Code::NotSupported, "values of another width than the keys");
        const std::vector<int64_t> kvh = info.per_layer("attention.head_count_kv", h.n_layer, 0);
        // MLP widths from the tensors' shapes (E2B / E4B's layers past kv_from are twice as wide; the header has one number)
        std::vector<int64_t> ff = info.per_layer("feed_forward_length", h.n_layer, 0);
        for (const GgufTensorInfo & t : info.gguf().tensors()) {
            int il = -1, off = 0;
            if (std::sscanf(t.name.c_str(), "blk.%d.%n", &il, &off) == 1 && off > 0 && il >= 0 && il < h.n_layer &&
                t.name.compare((size_t) off, std::string::npos, "ffn_gate.weight") == 0)
                ff[(size_t) il] = t.ne[1];
        }
        h.hd.resize((size_t) h.n_layer); h.kvh.resize((size_t) h.n_layer); h.rot.resize((size_t) h.n_layer); h.ff.resize((size_t) h.n_layer);
        for (int i = 0; i < h.n_layer; ++i) {
            const bool s = h.swa[(size_t) i] != 0;
            h.hd[(size_t) i] = s ? hd_swa : hd_full;
            h.rot[(size_t) i] = s ? rot_swa : rot_full;
            h.kvh[(size_t) i] = (int) (kvh[(size_t) i] > 0 ? kvh[(size_t) i] : h.nh);
            h.ff[(size_t) i] = (int) ff[(size_t) i];
        }
        const int shared = (int) info.num("attention.shared_kv_layers", 0);
        h.kv_from = shared > 0 ? h.n_layer - shared : 0;
        if (shared > 0 && h.kv_from < 2) return Status::no(Code::BadFile, "too many layers share an earlier one's cache");
        for (int i = 0; i < h.n_layer; ++i) if (h.kv_from > 0 && i >= h.kv_from && h.kv_src(i) < 0) return Status::no(Code::BadFile, "a shared cache with no source");
        h.n_expert = (int) info.num("expert_count", 0);
        h.n_used = (int) info.num("expert_used_count", 0);
        h.F = (int) info.num("expert_feed_forward_length", 0);
        if (h.n_expert > 0 && (h.n_used <= 0 || h.F <= 0)) return Status::no(Code::BadFile, "expert counts missing");
        out = FamilyNeeds{};
        for (int i = 0; i < h.n_layer; ++i) {
            if (h.kv_src(i) >= 0) continue;          // (reads the source layer's cache)
            CacheSpec k;
            const int r = h.ring(i);
            k.kind = r < h.ctx ? CacheSpec::Ring : CacheSpec::Rows;
            k.layer = i; k.part = 0; k.row_bytes = (size_t) h.kvh[(size_t) i] * h.hd[(size_t) i] * 2; k.rows = r; k.type = T_F16;
            CacheSpec v = k; v.part = 1;
            out.caches.push_back(k); out.caches.push_back(v);
        }
        out.max_window = kWidestWindow;
        const size_t sb = Engine::scratch_bytes(probe_model());
        for (int w = 1; w <= kWidestWindow; ++w) out.scratch_decode[w] = w == kWidestWindow ? sb : 256;
        out.n_vocab = 0;
        out.tap_width = 0;                           // (no MTP block or DFlash drafter for these files)
        out.rewindable = true;
        return Status::good();
    }

    // Placement priority (check P's purpose column): the core's name rules, with this family's oddities. The per-layer
    // token table is read by row (side table, the core's rule); its projection is a whole product every token (dense);
    // its norm is a norm; each layer's inp_gate / proj are dense products; layer_output_scale and rope_freqs are small
    // tables read every token (norm-like); ffn_down_exps.scale is one number per expert read with the router's picks:
    // never split with the expert matrices (the Gemma 4 crash fixed in fc0c735).
    Role role_of(const std::string & nm) const override {
        if (nm == "per_layer_model_proj.weight") return Role::DenseFfn;
        if (nm == "per_layer_proj_norm.weight" || nm == "rope_freqs.weight") return Role::Norm;
        int il = -1, off = 0;
        if (std::sscanf(nm.c_str(), "blk.%d.%n", &il, &off) != 1 || off <= 0) return Role::Other;
        const std::string s = nm.substr((size_t) off);
        if (s == "inp_gate.weight" || s == "proj.weight") return Role::DenseFfn;
        if (s == "layer_output_scale.weight") return Role::Norm;
        if (s == "ffn_down_exps.scale") return Role::Router;
        return Role::Other;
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
        int ctx = 0;
        auto cache = [&](int il, int part, int & ring) -> void * {
            const int ci = core.context().find(il, 0, part);
            if (ci < 0) { if (why.empty()) why = "context memory missing"; return nullptr; }
            const CacheView v = core.context().view(ci, 0);
            if (v.home == CacheHome::Ram || !v.base) { if (why.empty()) why = "context memory not on the card"; return nullptr; }
            if (!hp.swa[(size_t) il] || hp.ring(il) >= hp.ctx) { if (ctx == 0 || v.rows_reserved < ctx) ctx = (int) v.rows_reserved; ring = (int) v.rows_reserved; }
            else ring = hp.ring(il);
            return v.base;
        };
        if (core.context().n_seq() != 1) return Status::no(Code::NotSupported, "one conversation at a time");
        for (int i = 0; i < m.n_layer; ++i) {
            Layer & L = m.layers[(size_t) i];
            L.attn_norm = lf32(i, "attn_norm.weight"); L.attn_post_norm = lf32(i, "post_attention_norm.weight");
            L.ffn_norm = lf32(i, "ffn_norm.weight"); L.ffn_post_norm = lf32(i, "post_ffw_norm.weight");
            L.wq = lmat(i, "attn_q.weight"); L.wo = lmat(i, "attn_output.weight"); L.q_norm = lf32(i, "attn_q_norm.weight");
            if (L.kv_src < 0) {
                L.wk = lmat(i, "attn_k.weight"); L.wv = lmat(i, "attn_v.weight"); L.k_norm = lf32(i, "attn_k_norm.weight");
                int r0 = 0, r1 = 0;
                L.k_cache = cache(i, 0, r0); L.v_cache = cache(i, 1, r1);
                L.ring = r0;
                L.k_row = L.v_row = (size_t) L.n_kv * L.hd * 2;
            }
            if (T.layer(i, "attn_q.bias") || T.layer(i, "attn_sinks.weight")) return Status::no(Code::NotSupported, "this attention variant");
            L.gate = lmat(i, "ffn_gate.weight"); L.up = lmat(i, "ffn_up.weight"); L.down = lmat(i, "ffn_down.weight");
            if (hp.n_expert > 0) {
                L.router = lmat(i, "ffn_gate_inp.weight"); L.router_scale = lf32(i, "ffn_gate_inp.scale");
                L.gate_up_x = lmat(i, "ffn_gate_up_exps.weight"); L.gate_x = lmat(i, "ffn_gate_exps.weight"); L.up_x = lmat(i, "ffn_up_exps.weight");
                L.down_x = lmat(i, "ffn_down_exps.weight");
                L.exp_scale = lf32(i, "ffn_down_exps.scale");
                L.pre_norm2 = lf32(i, "pre_ffw_norm_2.weight"); L.post_norm1 = lf32(i, "post_ffw_norm_1.weight"); L.post_norm2 = lf32(i, "post_ffw_norm_2.weight");
                for (const char * s : {"ffn_gate_up_exps.scale", "ffn_gate_exps.scale", "ffn_up_exps.scale", "exp_probs_b.bias", "ffn_gate_inp.bias"})
                    if (T.layer(i, s)) return Status::no(Code::NotSupported, std::string("experts with ") + s);
            }
            if (hp.P > 0) { L.ple_gate = lmat(i, "inp_gate.weight"); L.ple_proj = lmat(i, "proj.weight"); L.ple_post = lf32(i, "post_norm.weight"); }
            L.out_scale = lf32(i, "layer_output_scale.weight");
        }
        for (int i = 0; i < m.n_layer; ++i) {        // shared caches: the source layer's
            Layer & L = m.layers[(size_t) i];
            if (L.kv_src < 0) continue;
            const Layer & S = m.layers[(size_t) L.kv_src];
            L.k_cache = S.k_cache; L.v_cache = S.v_cache; L.k_row = S.k_row; L.v_row = S.v_row; L.ring = S.ring;
        }
        m.out_norm = f32("output_norm.weight");
        m.head = mat("output.weight");
        if (!m.head.data) m.head = mat("token_embd.weight");      // (tied)
        m.tok_embd = mat("token_embd.weight");
        m.rope_freqs = T.find("rope_freqs.weight") ? f32("rope_freqs.weight") : nullptr;
        if (hp.P > 0) {
            m.ple_tok = mat("per_layer_token_embd.weight"); m.ple_model_proj = mat("per_layer_model_proj.weight");
            m.ple_norm = f32("per_layer_proj_norm.weight");
        }
        m.n_vocab = (int) m.head.ne1;
        if (!why.empty()) return Status::no(Code::NotSupported, why);
        m.ctx = ctx > 0 ? ctx : (int) hp.ctx;
        const StepIo & io = core.io();
        Options o;
        o.stream = core.compute().p;
        o.scratch = core.scratch().decode(kWidestWindow);
        o.dev_n_tok = &io.args->n_tok; o.dev_pos0 = &io.args->pos0;
        o.dev_tokens = io.tokens; o.dev_logits = io.logits; o.vocab_stride = io.vocab_stride;
        o.want_hidden = false;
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

    void reset(int seq) override { (void) seq; }                     // (no forward-only state)
    void accept(int seq, int n_tok, int n_keep) override { (void) seq; (void) n_tok; (void) n_keep; }   // (nothing to put back)
    Status accept_on_device(int width, StreamH s) override { (void) width; (void) s; return eng ? Status::good() : Status::no(Code::NotSupported, "not bound"); }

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

    Model probe_model() const {
        Model m;
        m.n_layer = hp.n_layer; m.n_embd = hp.E; m.n_head = hp.nh; m.rms_eps = hp.eps; m.n_swa = hp.n_swa;
        m.rope_base = hp.rope_base; m.rope_base_swa = hp.rope_base_swa; m.rope_scale = hp.rope_scale;
        m.n_expert = hp.n_expert; m.n_expert_used = hp.n_used; m.n_ff_exp = hp.F; m.n_ple = hp.P; m.final_softcap = hp.softcap;
        m.ctx = (int) hp.ctx; m.n_vocab = 1; m.embd_scale = std::sqrt((float) hp.E);
        m.layers.resize((size_t) hp.n_layer);
        for (int i = 0; i < hp.n_layer; ++i) {
            Layer & L = m.layers[(size_t) i];
            L.swa = hp.swa[(size_t) i] != 0; L.hd = hp.hd[(size_t) i]; L.n_kv = hp.kvh[(size_t) i]; L.n_rot = hp.rot[(size_t) i];
            L.kv_src = hp.kv_src(i); L.ring = hp.ring(i);
            L.gate.ne1 = hp.ff[(size_t) i];
        }
        return m;
    }
};

std::unique_ptr<Family> make_gemma4() { return std::unique_ptr<Family>(new Gemma4Family()); }

} // namespace

// Test hook: the Model a bound family made (emu_test's standalone-mode run)
const Model * gemma4_bound_model(const Family * f) { auto * q = dynamic_cast<const Gemma4Family *>(f); return q ? &q->bound_model() : nullptr; }

// Registered when this object file is linked in (the integrator links it whole: CMAKE_CHANGES.md)
static FamilyEntry gemma4_entry("gemma4", &make_gemma4);
int gemma4_family_linked = 1;

} // namespace g4
} // namespace tlm
