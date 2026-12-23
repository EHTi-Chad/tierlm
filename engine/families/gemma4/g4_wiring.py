# Gemma 4's wiring into the new engine: the edits to existing files, prepared on Dec 23 and NOT applied, built or run yet. From the repo's root:
#   python engine/families/gemma4/g4_wiring.py --dry     checks that every edit still finds its place, changes nothing
#   python engine/families/gemma4/g4_wiring.py           makes them (then delete this file: git has the result)
# With them: g4_recipe.inc and g4_kernels.cuh (here, changed on Dec 23 for this). Off switch: TIERLM_G4=0.
class F:
    def __init__(s,p): s.p=p; b=open(p,'rb').read().decode('utf-8'); s.crlf='\r\n' in b; s.s=b.replace('\r\n','\n')
    def r(s,a,b,n=1):
        assert s.s.count(a)==n,(s.p,s.s.count(a),a[:110]); s.s=s.s.replace(a,b)
    def w(s): open(s.p,'wb').write((s.s.replace('\n','\r\n') if s.crlf else s.s).encode('utf-8'))
fs=[]
def f(p): x=F(p); fs.append(x); return x
h=f('engine/families/qwen4exp/q4x.h')
h.r("struct Layer {\n    int kind = DELTANET;\n","""// Gemma 4's layer (engine/families/gemma4): what Layer has no place for. mix_attn.norm and mix_ffn.norm are the norms before its attention and
// its dense part (gate_s, up_s, down_s; slot_of as for a plain dense model); the experts (26B) router, gate_up ... down with sc_down.
struct G4Layer {
    bool swa = false;
    int hd = 0, n_kv = 0, n_rot = 0, ring = 0;      // this layer's heads; rows of its context memory (cell = position mod ring)
    int kv_src = -1;                                // >= 0: reads that earlier layer's context memory (k_cache, v_cache are its) and writes none
    const float * attn_post = nullptr, * ffn_post = nullptr, * router_scale = nullptr, * pre2 = nullptr, * post1 = nullptr, * post2 = nullptr;
    const float * out_scale = nullptr, * ple_post = nullptr;
    Mat ple_gate, ple_out;                          // E2B / E4B's per-layer input
};

struct Layer {
    int kind = DELTANET;
    G4Layer g4;
""")
h.r("    float swiglu_alpha = 1.702f, swiglu_limit = 7.0f;\n","""    float swiglu_alpha = 1.702f, swiglu_limit = 7.0f;
    // Gemma 4 (g4, with plain; engine/families/gemma4). n_head_kv and head_dim: the widest layer's. E2B / E4B: g4_ple the per-layer inputs'
    // width, ple_heads ple_dim (= g4_ple n_layer) floats a token come with each step (the table stays with the caller)
    bool g4 = false;
    int g4_ple = 0;
    Mat g4_ple_proj;
    const float * g4_ple_norm = nullptr, * g4_rope_freqs = nullptr;
    float rope_base_swa = 10000.0f, final_softcap = 0.0f;
""")
e=f('engine/families/qwen4exp/q4x_engine.cu')
e.r('#include "../gptoss/gpo_kernels.cuh"\n','#include "../gptoss/gpo_kernels.cuh"\n#include "../gemma4/g4_kernels.cuh"\n')
e.r('#include "../gptoss/gpo_recipe.inc"\n','#include "../gptoss/gpo_recipe.inc"\n#include "../gemma4/g4_recipe.inc"\n')
e.r("        if (m.gpo) return gpo_layer(li, L, W, tr, tp);\n","        if (m.gpo) return gpo_layer(li, L, W, tr, tp);\n        if (m.g4) return g4_layer(li, L, W, tr, tp);\n")
e.r("        if (m.gpo && !gpo_begin()) return false;\n","        if (m.gpo && !gpo_begin()) return false;\n        if (m.g4 && !g4_begin(W)) return false;\n")
e.r('hq, E / 32, E, W, "output head")) return false;\n','hq, E / 32, E, W, "output head")) return false;\n        if (m.g4 && !no_head && !g4_softcap(lg, ls, W)) return false;\n')
e.r("        if (m.gpo) { xp_on = false;","        if (m.gpo || m.g4) { xp_on = false;")
e.r("m.gpo ? !gpo_shapes() : !check_shapes()","m.gpo ? !gpo_shapes() : m.g4 ? !g4_shapes() : !check_shapes()")
e.r("TAKE(part_m, float, Wn * nh * att_split); TAKE(part_l, float, Wn * nh * att_split);","const size_t halves = m.g4 ? 2 : 1;                // (512-wide heads: two halves)\n        TAKE(part_m, float, Wn * nh * att_split * halves); TAKE(part_l, float, Wn * nh * att_split * halves);")
e.r("        if (m.gpo) { TAKE(g_st,","""        if (m.g4) {
            const size_t P = (size_t) std::max(32, m.g4_ple), pl = m.g4_ple > 0 ? P * m.n_layer : 32;
            TAKE(g4_st, g4::Step, 1); TAKE(g4_sel, int, Wn * std::max(1, m.n_swa)); TAKE(g4_info, int, Wn * 2);
            TAKE(g4_y1, float, Wn * E); TAKE(g4_y2, float, Wn * E); TAKE(g4_rn, float, Wn * E); TAKE(g4_en, float, Wn * E); TAKE(g4_rq, A8g, Wn * E / 32); TAKE(g4_eq, A8g, Wn * E / 32);
            TAKE(g4_pq, A8g, Wn * P / 32); TAKE(g4_pg, float, Wn * P); TAKE(g4_pr, float, Wn * pl); TAKE(g4_pl, float, Wn * pl);
        }
        if (m.gpo) { TAKE(g_st,""")
g=f('src/model/hparams.h')
q=f('src/core/placement.cpp')
q.r('            if (t.skip || t.name == "token_embd.weight") continue;\n','            if (t.skip || (t.name == "token_embd.weight" && !tied) || t.name == "per_layer_token_embd.weight") continue;\n')
l=f('src/model/load.cpp')
l.r('mm.hp_.qwen35() || mm.hp_.gptoss())','mm.hp_.qwen35() || mm.hp_.gptoss() || mm.hp_.gemma4)')
l.r('(hp.gptoss() && !off("TIERLM_GPO")))','(hp.gptoss() && !off("TIERLM_GPO")) || (hp.gemma4 && hp.is_moe() && !off("TIERLM_G4")))')
l.r('m->hp_.qwen35() || m->hp_.gptoss());','m->hp_.qwen35() || m->hp_.gptoss() || m->hp_.gemma4);')
l.r('m->tlm_v2_ && hp.arch == "qwen35" && G == 1','m->tlm_v2_ && (hp.arch == "qwen35" || (hp.gemma4 && !hp.is_moe() && !off("TIERLM_G4"))) && G == 1')
i=f('src/model/engine.inc')
i.r("    std::string engine_gpo_model();","    std::string engine_gpo_model();\n    std::string engine_g4_model();\n    void engine_g4_rows(const int32_t* ids, int n, float* out);   // Gemma 4 E2B / E4B: the tokens' rows of the per-layer table")
m=f('src/model_engine.cpp')
m.r('"qwen35moe", "gpt-oss"};','"qwen35moe", "gpt-oss", "gemma4"};')
m.r("#endif\n\nbool Model::engine_make() {","""
// Gemma 4's weights, caches and settings as the new engine takes them, into nc_model (experts, or a dense model's feed-forward parts, in RAM into
// q4x_ramx). "": done; else why the engine can't run it.
std::string Model::engine_g4_model() {
    const Hparams& hp = hp_;
    tlm::q4x::Model& m = nc_model;
    m = tlm::q4x::Model{};
    m.plain = m.g4 = true;
    m.kv_type = q4x_kv_type;
    m.n_layer = hp.n_layer; m.n_embd = hp.n_embd; m.hc = 1; m.rms_eps = hp.rms_eps; m.n_head = hp.n_head;
    m.rope_base = hp.rope_base; m.rope_base_swa = hp.rope_base_swa; m.rope_scale = hp.rope_scale; m.n_swa = hp.n_swa;
    m.n_expert = hp.is_moe() ? hp.n_expert : 0; m.n_expert_used = m.n_expert ? hp.n_expert_used : 0;
    m.final_softcap = hp.final_softcap; m.n_vocab = hp.n_vocab;
    if (!hp.rope_ff.empty()) return "scaled rotary positions";
    if (dfl_ || mtp_) return "a drafter for Gemma 4";
    std::string bad;
    auto need = [&](const ggml_tensor* t, const char* what) { if (bad.empty() && (!t || !on_card(t))) bad = std::string(what) + (t ? " isn't on the card" : " is missing"); return t; };
    auto M = [&](const ggml_tensor* t, const char* what) { return q4t(need(t, what)); };
    auto V = [&](const ggml_tensor* t, const char* what) { const float* p = q4f(need(t, what)); if (bad.empty() && !p) bad = std::string(what) + " isn't 32-bit"; return p; };
    auto host = [](const ggml_tensor* t) { const ggml_backend_buffer_t b = t->buffer ? t->buffer : t->view_src ? t->view_src->buffer : nullptr; return b && ggml_backend_buffer_is_host(b); };
    auto em = [](const ggml_tensor* t) { tlm::cpu::ExpertMat x; if (t) { x.base = (const uint8_t*)t->data; x.type = (int)t->type; x.es = t->nb[2]; x.rs = t->nb[1]; } return x; };
    if (rope_freqs_) m.g4_rope_freqs = V(rope_freqs_, "rope_freqs");
    if (g4_ple_tok_) {
        m.g4_ple = hp.g4_ple; m.ple_heads = 1; m.ple_dim = hp.g4_ple * hp.n_layer;
        m.g4_ple_proj = M(g4_ple_proj_, "the per-layer projection"); m.g4_ple_norm = V(g4_ple_norm_, "the per-layer projection");
    }
    int ctx = 0;
    for (int i = 0; i < hp.n_layer; ++i) {
        const Layer& y = layers_[i];
        m.layers.emplace_back();
        tlm::q4x::Layer& L = m.layers.back();
        tlm::q4x::G4Layer& G = L.g4;
        L.kind = tlm::q4x::ATTENTION;
        if (y.bq || y.sinks || y.idx_k) return "this attention variant";
        G.swa = y.swa; G.hd = hp.hd_at(i); G.n_kv = hp.kvh_at(i); G.n_rot = hp.rot_at(i); G.kv_src = hp.kv_src(i);
        m.head_dim = std::max(m.head_dim, G.hd); m.n_head_kv = std::max(m.n_head_kv, G.n_kv);
        L.mix_attn.norm = V(y.attn_norm, "a norm"); L.mix_ffn.norm = V(y.ffn_norm, "a norm"); G.attn_post = V(y.attn_post_norm, "a norm"); G.ffn_post = V(y.ffn_post_norm, "a norm");
        L.wq = M(y.wq, "attention"); L.wo = M(y.wo, "attention"); L.q_norm = V(y.q_norm, "attention");
        if (G.kv_src < 0) { L.wk = M(y.wk, "attention"); if (y.wv) L.wv = M(y.wv, "attention"); L.k_norm = V(y.k_norm, "attention"); }
        need(y.k_cache, "the context memory"); need(y.v_cache, "the context memory");
        if (!bad.empty()) return bad;
        L.k_cache = y.k_cache->data; L.v_cache = y.v_cache->data; L.k_row = y.k_cache->nb[2]; L.v_row = y.v_cache->nb[2];
        G.ring = ringed(y) ? swa_R_ : (int)y.k_cache->ne[2];
        if (!ringed(y)) ctx = ctx ? std::min(ctx, G.ring) : G.ring;
        if (y.out_scale) G.out_scale = V(y.out_scale, "the layer's scale");
        if (m.g4_ple) { G.ple_gate = M(y.ple_gate, "a per-layer input"); G.ple_out = M(y.ple_proj, "a per-layer input"); G.ple_post = V(y.ple_post, "a per-layer input"); }
        if (!y.gate || !y.up || !y.down) return "this feed-forward part";
        m.n_ff_shexp = std::max(m.n_ff_shexp, (int)y.down->ne[0]);
        if (m.n_expert == 0 && !on_card(y.gate) && !on_card(y.up) && !on_card(y.down)) {   // a dense model's part in RAM (or on the drive): the CPU worker's
            if (env_off("TIERLM_Q4X_RAMX")) return "feed-forward parts in RAM";
            for (const ggml_tensor* t : {y.gate, y.up, y.down}) if (!host(t)) return "feed-forward parts not in host memory in the file's layout";
            Q4xRamx r;
            r.layer = i;
            r.slot_of.assign(1, -1); r.ram_index.assign(1, 0);
            r.cpu.xw = r.cpu.d = hp.n_embd; r.cpu.ff = (int)y.down->ne[0]; r.cpu.act = tlm::cpu::Act::GeGlu;
            r.cpu.gate = em(y.gate); r.cpu.up = em(y.up); r.cpu.down = em(y.down);
            if (place_.ssd_weights > 0) {
                r.file = std::make_shared<SsdPrefetch>();
                r.file->parts[0] = y.gate; r.file->parts[1] = y.up; r.file->parts[2] = y.down; r.file->n_expert = 1; r.file->layer = i;
                r.cpu.ahead = read_ahead; r.cpu.ahead_user = r.file.get();
            }
            q4x_ramx.push_back(std::move(r));
            continue;
        }
        L.gate_s = M(y.gate, "a feed-forward part"); L.up_s = M(y.up, "a feed-forward part"); L.down_s = M(y.down, "a feed-forward part");
        if (m.n_expert == 0) continue;
        if (!y.router || y.router_b || y.exp_probs_b || y.gate_s || y.x_scale_gu || y.x_scale_gate || y.x_scale_up) return "this kind of experts";
        L.router = M(y.router, "the router"); G.router_scale = V(y.router_scale, "the router");
        G.pre2 = V(y.ffn_pre_norm2, "a norm"); G.post1 = V(y.ffn_post_norm1, "a norm"); G.post2 = V(y.ffn_post_norm2, "a norm");
        const bool split = y.gate_xh || y.gate_up_xh;
        const ggml_tensor* vis[4] = {split ? y.gate_up_xh : y.gate_up_x, split ? y.gate_xh : y.gate_x, split ? y.up_xh : y.up_x, split ? y.down_xh : y.down_x};   // the card's part
        const ggml_tensor* ram[4] = {split ? y.gate_up_xc : y.gate_up_x, split ? y.gate_xc : y.gate_x, split ? y.up_xc : y.up_x, split ? y.down_xc : y.down_x};   // RAM's
        for (const ggml_tensor* const* s : {vis, ram}) if (!s[3] || (!s[0] && (!s[1] || !s[2]))) return "this split of the experts";
        m.n_ff_exp = (int)ram[3]->ne[0];
        const bool in_ram = split || !on_card(vis[3]);
        if (!in_ram || split) {
            if (vis[0]) L.gate_up = M(vis[0], "the experts"); else { L.gate = M(vis[1], "the experts"); L.up = M(vis[2], "the experts"); }
            L.down = M(vis[3], "the experts");
        }
        if (!in_ram) { if (y.exp_scale) L.sc_down = V(y.exp_scale, "the experts' scales"); continue; }
        if (env_off("TIERLM_Q4X_RAMX")) return "experts in RAM";
        for (const ggml_tensor* t : ram) if (t && !host(t)) return "experts in RAM not in host memory in the file's layout";
        Q4xRamx r;
        r.layer = i;
        const int NE = hp.n_expert;
        r.slot_of.assign((size_t)NE, -1); r.ram_index.assign((size_t)NE, -1);
        if (split) {
            if (!y.map_hot || !y.map_cold || !y.hot_mask) return "this split of the experts";
            for (size_t k = 0; k < live_.size(); ++k) if (live_[k].layer == i) r.live = (int)k;
            std::vector<int32_t> mh((size_t)NE), mc((size_t)NE);
            std::vector<float> mk((size_t)NE);
            ggml_backend_tensor_get(y.map_hot, mh.data(), 0, sizeof(int32_t) * NE);
            ggml_backend_tensor_get(y.map_cold, mc.data(), 0, sizeof(int32_t) * NE);
            ggml_backend_tensor_get(y.hot_mask, mk.data(), 0, sizeof(float) * NE);
            for (int e = 0; e < NE; ++e) { if (mk[e] > 0.0f) r.slot_of[e] = mh[e]; else r.ram_index[e] = mc[e]; }
        } else {                                  // the layer's experts all in RAM: types and strides, no slots
            L.gate_up = q4t(vis[0]); L.gate = q4t(vis[1]); L.up = q4t(vis[2]); L.down = q4t(vis[3]);
            L.gate_up.ne2 = L.gate.ne2 = L.up.ne2 = L.down.ne2 = 0;
            for (int e = 0; e < NE; ++e) r.ram_index[e] = e;
        }
        r.cpu.xw = r.cpu.d = hp.n_embd; r.cpu.ff = m.n_ff_exp; r.cpu.act = tlm::cpu::Act::GeGlu;
        r.cpu.gate_up = em(ram[0]); r.cpu.gate = em(ram[1]); r.cpu.up = em(ram[2]); r.cpu.down = em(ram[3]);
        if (pool_ && split && y.cold_mapped) {
            r.pool = std::make_shared<PoolJob>(PoolJob{pool_.get(), i});
            r.cpu.ahead = pool_ahead; r.cpu.ahead_user = r.pool.get();
            tlm::cpu::ExpertMat* const to[RamPool::kParts] = {&r.cpu.gate_up, &r.cpu.gate, &r.cpu.up, &r.cpu.down};
            for (int k = 0; k < RamPool::kParts; ++k) if (to[k]->base) to[k]->at = pool_->at(i, k);
        } else if (y.ssd) { r.cpu.ahead = read_ahead; r.cpu.ahead_user = &ssd_pf_[(size_t)i]; }
        if (!r.take_scales({nullptr, nullptr, nullptr, y.exp_scale}, NE)) return "expert scales of an unexpected shape";
        q4x_ramx.push_back(std::move(r));
    }
    m.out.norm = V(out_norm_, "the last norm");
    m.head = M(output_ ? output_ : tok_embd_, "the output head");
    m.ctx = ctx > 0 ? ctx : max_ctx_;
    return bad;
}
#endif

void Model::engine_g4_rows(const int32_t* ids, int n, float* out) {
    const int64_t w = g4_ple_tok_->ne[0];
    const size_t rb = g4_ple_tok_->nb[1];
    std::vector<uint8_t> raw(rb);
    const auto* tt = ggml_get_type_traits(g4_ple_tok_->type);
    for (int c = 0; c < n; ++c) {
        if (ids[c] < 0 || ids[c] >= g4_ple_tok_->ne[1]) throw std::runtime_error("token id out of range");
        ggml_backend_tensor_get(g4_ple_tok_, raw.data(), (size_t)ids[c] * rb, rb);
        float* o = out + (size_t)c * (size_t)w;
        if (g4_ple_tok_->type == GGML_TYPE_F32) std::memcpy(o, raw.data(), (size_t)w * 4);
        else if (tt && tt->to_float) tt->to_float(raw.data(), o, w);
        else throw std::runtime_error("the per-layer table's type can't be read");
    }
}

bool Model::engine_make() {""")
m.r("#else\n    const bool nc = false, q35 = false, gpo = false;\n#endif\n    const bool own = nc || gpo; ","    const bool g4 = tlm_v2_ && hp.gemma4 && !env_off(\"TIERLM_G4\");   // (Gemma 4; TIERLM_G4=0: ggml's graph)\n#else\n    const bool nc = false, q35 = false, gpo = false, g4 = false;\n#endif\n    const bool own = nc || gpo || g4; ")
m.r("engine_nc_model, engine_gpo_model)","engine_nc_model, engine_gpo_model, engine_g4_model)")
m.r("Qwen3.5 to 3.8 and gpt-oss so far","Qwen3.5 to 3.8, gpt-oss and Gemma 4 so far")
m.r("(swa_R_ && !gpo)","(swa_R_ && !gpo && !g4)")
m.r("    if (!gpo && (rope_freqs_","    if (!gpo && !g4 && (rope_freqs_")
m.r("nc ? engine_nc_model() : engine_gpo_model();","nc ? engine_nc_model() : g4 ? engine_g4_model() : engine_gpo_model();")
m.r("need(output_ || !gpo ? output_ : tok_embd_,","need(output_ || !(gpo || g4) ? output_ : tok_embd_,")
m.r('q35 || gpo ? hp.arch.c_str()','q35 || gpo || g4 ? hp.arch.c_str()')
m.r("|| hp_.gptoss()) && (live_.empty() || pool_)","|| hp_.gptoss() || hp_.gemma4) && (live_.empty() || pool_)")
m.r("    res.logits.resize((size_t)hp.n_vocab);\n    const auto t1 = clk::now();\n","    if (g4_ple_tok_) { tlm_ple_.resize((size_t)g4_ple_tok_->ne[0]); engine_g4_rows(ids, 1, tlm_ple_.data()); }\n    res.logits.resize((size_t)hp.n_vocab);\n    const auto t1 = clk::now();\n")
m.r("tlm_embd_.data(), hp.any_ple() ? tlm_ple_.data() : nullptr, pos","tlm_embd_.data(), hp.any_ple() || g4_ple_tok_ ? tlm_ple_.data() : nullptr, pos")
m.r("    const int nq = std::max(1, (int)qsa_.size() * hp.qsa_dim);\n    std::vector<float> idx(","    if (g4_ple_tok_) { ple.resize((size_t)n * (size_t)g4_ple_tok_->ne[0]); engine_g4_rows(ids, n, ple.data()); }\n    const int nq = std::max(1, (int)qsa_.size() * hp.qsa_dim);\n    std::vector<float> idx(")
m.r("embd.data(), hp.any_ple() ? ple.data() : nullptr,","embd.data(), !ple.empty() ? ple.data() : nullptr,",2)
import sys
if '--dry' not in sys.argv:
    for x in fs: x.w()
print('ok',len(fs),'files')
