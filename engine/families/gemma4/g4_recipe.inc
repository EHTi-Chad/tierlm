    // Gemma 4 (and Gemma 3: no norm on the values, its own attention scale) inside Qwen4's engine (q4x_engine.cu includes this in its Impl class; Model::g4 with Model::plain): one stream with a norm
    // before and after each part, sliding-window and full layers with their own head sizes, GeGLU, E2B / E4B's per-layer inputs, 26B's dense
    // part beside its experts. Experts (and a dense model's feed-forward parts) from VRAM or answered by the CPU worker. The kernels:
    // g4_kernels.cuh. No running state, so a check has nothing to undo.
    g4::Step * g4_st = nullptr;                     // the step's numbers as this family's kernels read them
    int * g4_sel = nullptr, * g4_info = nullptr;    // the sliding window's cells, a list a token
    int g4_ring = 1;
    bool g4_swa = false;
    float * g4_y1 = nullptr, * g4_y2 = nullptr, * g4_rn = nullptr, * g4_en = nullptr;       // block outputs; the router's and the experts' inputs
    A8g * g4_rq = nullptr, * g4_eq = nullptr, * g4_pq = nullptr;
    float * g4_pp = nullptr;                        // the per-layer gate's pieces
    float * g4_pr = nullptr, * g4_pl = nullptr, * g4_pg = nullptr;                         // per-layer inputs
    float * g4_gt = nullptr;                        // Muse Glimmer: the attention gate's product [c][n_head * hd]

    // TIERLM_G4_WIDE=0: a dense part on the card through the experts' kernels, as first written (few, long blocks); TIERLM_G4_FUSE=0: the norms
    // before a part in launches of their own
    const bool g4_wide = !(std::getenv("TIERLM_G4_WIDE") && std::getenv("TIERLM_G4_WIDE")[0] == '0');
    const bool g4_fuse = !(std::getenv("TIERLM_G4_FUSE") && std::getenv("TIERLM_G4_FUSE")[0] == '0');
    bool g4_normed = false;                         // the layer's first norm came with the launch before it
    struct G4Next { int n = 0; const float * w[3]; float s[3]; float * xn[3]; A8g * xq[3]; };
    G4Next g4_next1(const float * w) { G4Next x; x.n = 1; x.w[0] = w; x.s[0] = 1.0f; x.xn[0] = h; x.xq[0] = hq; return x; }
    G4Next g4_next3(const Layer & L) {              // 26B: the dense part's, the router's and the experts' inputs
        G4Next x;
        x.n = 3;
        x.w[0] = L.mix_ffn.norm; x.s[0] = 1.0f; x.xn[0] = nullptr; x.xq[0] = hq;
        x.w[1] = L.g4.router_scale; x.s[1] = 1.0f / std::sqrt((float) E); x.xn[1] = g4_rn; x.xq[1] = g4_rq;
        x.w[2] = L.g4.pre2; x.s[2] = 1.0f; x.xn[2] = g4_en; x.xq[2] = g4_eq;
        return x;
    }

    void g4_post(const float * a, const float * wa, const float * b, const float * wb, const float * w2, float * trace, const float * oscale, A8g * xo, int W,
                 const G4Next * nx = nullptr) {
        g4::PostArgs pa;
        std::memset(&pa, 0, sizeof pa);
        pa.a = a; pa.wa = wa; pa.a_stride = E; pa.b = b; pa.wb = wb; pa.b_stride = E; pa.w2 = w2; pa.y = trace; pa.y_stride = E;
        pa.X = X; pa.X_stride = E; pa.oscale = oscale; pa.xq = xo; pa.E = E; pa.eps = m.rms_eps; pa.eps_a = m.post_eps; pa.st = g4_st;
        if (nx) { pa.nn = nx->n; for (int k = 0; k < nx->n; ++k) { pa.nw[k] = nx->w[k]; pa.ns[k] = nx->s[k]; pa.nxn[k] = nx->xn[k]; pa.nxq[k] = nx->xq[k]; } }
        go("k_g4_post", g4::k_g4_post, dim3(W), dim3(1024), 0, pa);
    }
    // before the first layer: the step's numbers and, E2B / E4B, every layer's own input [c][layer][P]
    bool g4_begin(int W) {
        g4_normed = false;
        go("k_g4_begin", g4::k_g4_begin, dim3(g4::WMAX), dim3(128), 0, g4_st, (const int *) &cur->n, (const int *) cur->pos, g4_sel, g4_info, g4_swa ? m.n_swa : 0, g4_ring);
        const int P = m.g4_ple, NL = m.n_layer;
        if (P) {
            go("k_quant", k_quant, dim3(8), dim3(128), 0, (const float *) X, E, E, xq, E / 32, (const Step *) cur);
            if (!products({{m.g4_ple_proj, wseg(m.g4_ple_proj, WE_STORE, g4_pr, NL * P, 1.0f / std::sqrt((float) E))}}, xq, E / 32, E, W, "per-layer projection", 1, nullptr, X, E)) return false;
            g4::PleInArgs pa;
            std::memset(&pa, 0, sizeof pa);
            pa.pr = g4_pr; pa.w = m.g4_ple_norm; pa.pl = g4_pl; pa.P = P; pa.NL = NL; pa.eps = m.rms_eps;
            pa.sqrt_p = std::sqrt((float) P); pa.inv_sqrt2 = 1.0f / std::sqrt(2.0f); pa.st = g4_st; pa.rows = ple_in;   // (the table's rows, from the host)
            go("k_g4_ple_in", g4::k_g4_ple_in, dim3(NL, W), dim3(256), 0, pa);
        }
        return err.empty();
    }
    bool g4_attention(const Layer & L, int W) {
        const G4Layer & G = L.g4;
        const int hw = G.hd, kv = G.n_kv, qs = nh * hd, ks = nkv * hd;      // (nh, hd, nkv: the widest layer's, the buffers' strides)
        const bool own = G.kv_src < 0;
        std::vector<Prod> l = {{L.wq, wseg(L.wq, WE_STORE, qg, qs)}};
        if (own) { l.push_back({L.wk, wseg(L.wk, WE_STORE, kk, ks)}); if (L.wv.data) l.push_back({L.wv, wseg(L.wv, WE_STORE, vv, ks)}); }
        if (G.gate.data) l.push_back({G.gate, wseg(G.gate, WE_STORE, g4_gt, qs)});
        pmark(P_ATT_IN);
        if (!products(l, hq, E / 32, E, W, "attention in", 1, nullptr, h, E)) return false;
        pmark(P_ATT);
        g4::PrepArgs ap;
        std::memset(&ap, 0, sizeof ap);
        ap.q = qg; ap.q_stride = qs;
        if (own) { ap.k = kk; ap.k_stride = ks; ap.v = L.wv.data ? vv : kk; ap.v_stride = ks; }   // (no value matrix: the keys' product, before their norm)
        ap.q_norm = L.q_norm; ap.k_norm = L.k_norm; ap.ff = G.swa ? nullptr : m.g4_rope_freqs;
        ap.k_cache = (uint8_t *) L.k_cache; ap.v_cache = (uint8_t *) L.v_cache; ap.k_cell = (int64_t) L.k_row; ap.v_cell = (int64_t) L.v_row;
        ap.ring = G.ring; ap.kv_type = m.kv_type; ap.qbuf = qbuf; ap.qbuf_stride = qs; ap.n_head = nh; ap.n_kv = kv; ap.hd = hw; ap.n_rot = G.n_rot;
        ap.base = G.swa ? m.rope_base_swa : m.rope_base; ap.fscale = G.swa ? 1.0f : m.rope_scale; ap.eps = m.rms_eps; ap.pos = cur->pos; ap.n_dev = &cur->n; ap.v_raw = m.g4_v_raw ? 1 : 0; ap.pairs = m.muse ? 1 : 0;
        go("k_g4_attn_prep", g4::k_g4_attn_prep, dim3(nh + (own ? kv : 0), W), dim3(hw), 0, ap);
        AttArgs at;
        std::memset(&at, 0, sizeof at);
        at.q = qbuf; at.q_stride = qs; at.k_cache = ap.k_cache; at.v_cache = ap.v_cache; at.k_cell = ap.k_cell; at.v_cell = ap.v_cell;
        at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_kv = kv; at.scale = m.kq_scale > 0 ? m.kq_scale : 1.0f; at.R = 1; at.pos = cur->pos; at.n_dev = &cur->n;
        at.split = att_split; at.min_chunk = att_split != kAttSplit ? 64 : 0;
        if (G.swa) { at.sel = g4_sel; at.sel_stride = m.n_swa; at.info = g4_info; }
        switch (m.kv_type) {
#define X(KV, NM) case KV: if (hw == 512) go("k_g4_attn<512," NM ">", g4::k_g4_attn<512, KV>, dim3(kv, att_split, W), dim3(256), 0, at); \
                           else if (hw == 256) go("k_attn<256," NM ">", k_attn<256, KV>, dim3(kv, att_split, W), dim3(256), 0, at); \
                           else go("k_attn<128," NM ">", k_attn<128, KV>, dim3(kv, att_split, W), dim3(256), 0, at); break;
            KV_TYPES(X)
#undef X
            default: return fail("a context memory of a type the engine doesn't have");
        }
        AttCombArgs cp;
        std::memset(&cp, 0, sizeof cp);
        const int ch = hw > 256 ? 256 : hw, nch = nh * (hw / ch);           // (512-wide heads: two 256-wide halves each)
        cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.oq = oq; cp.oq_stride = nh * hw / 32; cp.n_head = nch; cp.hd = ch; cp.n_dev = &cur->n; cp.split = att_split;
        if (G.gate.data) { cp.qg = g4_gt; cp.qg_stride = qs; cp.qg_plain = 1; }     // (heads of 128: checked in g4_shapes)
        go("k_attn_comb", k_attn_comb, dim3(nch, W), dim3(ch), 0, cp);
        pmark(P_ATT_OUT);
        return products({{L.wo, wseg(L.wo, WE_STORE, g4_y1, E)}}, oq, nh * hw / 32, nh * hw, W, "attention out");
    }
    bool g4_gate_up(int t, const ExpGuArgs & ep, int F, unsigned slots) {
        switch (t) {
#define X(T) case T: go("k_g4_exp_gate_up<" #T ">", g4::k_g4_exp_gate_up<T>, dim3(F / 32, slots), dim3(256), wgemv_smem(T), ep); break;
            Q4_TYPES(X)
#undef X
            default: return fail(std::string("feed-forward weights of type ") + qtype_info(t).name);
        }
        return err.empty();
    }
    bool g4_down(int t, const ExpDownArgs & dp, unsigned slots) {
        switch (t) {
#define X(T) case T: go("k_exp_down<" #T ">", k_exp_down<T>, dim3(E / 32, slots), dim3(128), wgemv_smem(T), dp); break;
            Q4_TYPES(X)
#undef X
            default: return fail(std::string("feed-forward weights of type ") + qtype_info(t).name);
        }
        return err.empty();
    }
    // the dense part on hq (h in RAM's case): the experts' kernels with the shared slot alone, or the CPU worker; the output in y
    bool g4_mlp(int li, const Layer & L, float * y, int W) {
        const int fxi = m.n_expert == 0 && li < (int) ramx_of.size() ? ramx_of[(size_t) li] : -1;
        if (fxi >= 0) {
            const Ramx & rx = ramx[(size_t) fxi];
            MbxPostArgs pa; MbxCombArgs ca;
            std::memset(&pa, 0, sizeof pa); std::memset(&ca, 0, sizeof ca);
            pa.sel = r_sel0; pa.wsel = r_one; pa.topk = 1; pa.nmax = W; pa.n_expert = 1; pa.slot_of = rx.slot_of;
            pa.x = h; pa.x_stride = E; pa.x_dim = E; pa.sel_v = r_selv; pa.where = r_where; pa.st = rx.st; pa.n_dev = &cur->n;
            mbx_bind_arrays(*(const Mailbox *) rx.host, rx.dev, &pa, &ca);
            go("k_mbx_post", k_mbx_post<256>, dim3((unsigned) mbx_post_blocks(W, E)), dim3(256), 0, pa);
            ca.where = r_where; ca.st = pa.st; ca.timeout = r_timeout; ca.wsel = r_one; ca.yd = yd; ca.E = E; ca.topk = 1; ca.nmax = W; ca.n_dev = &cur->n;
            ca.y = y; ca.y_stride = E;
            go("k_mbx_combine", k_mbx_combine<128>, dim3((unsigned) (E / 32)), dim3(128), 0, ca);
            return err.empty();
        }
        const int F = (int) L.gate_s.ne1;
        if (g4_wide) {                                  // rows spread over the whole card
            if (!products({{L.gate_s, wseg(L.gate_s, WE_STORE, shg, F)}, {L.up_s, wseg(L.up_s, WE_STORE, shu, F)}}, hq, E / 32, E, W, "feed-forward")) return false;
            if (m.muse) go("k_g4_silu_mul_q", g4::k_g4_silu_mul_q, dim3((unsigned) std::max(8, std::min(2 * sms, W * F / 128))), dim3(128), 0, (const float *) shg, (const float *) shu, F, F, shq,
               (const g4::Step *) g4_st);
            else
            go("k_g4_gelu_mul_q", g4::k_g4_gelu_mul_q, dim3((unsigned) std::max(8, std::min(2 * sms, W * F / 128))), dim3(128), 0, (const float *) shg, (const float *) shu, F, F, shq,
               (const g4::Step *) g4_st);
            return products({{L.down_s, wseg(L.down_s, WE_STORE, y, E)}}, shq, F / 32, F, W, "feed-forward down");
        }
        if (m.muse) return fail("Muse Glimmer: TIERLM_G4_WIDE=0 isn't written for it");
        ExpGuArgs ep;
        std::memset(&ep, 0, sizeof ep);
        ep.shg = (const uint8_t *) L.gate_s.data; ep.shu = (const uint8_t *) L.up_s.data; ep.sh_row_bytes = (int64_t) L.gate_s.nb1; ep.sh_sc_g = ep.sh_sc_u = 1.0f;
        ep.F = F; ep.K = E; ep.topk = 0; ep.nmax = W; ep.sel = sel; ep.x = hq; ep.x_stride = E / 32; ep.act = actq; ep.n_dev = &cur->n;
        if (!g4_gate_up(L.gate_s.type, ep, F, 1)) return false;
        ExpDownArgs dp;
        std::memset(&dp, 0, sizeof dp);
        dp.shd = (const uint8_t *) L.down_s.data; dp.sh_row_bytes = (int64_t) L.down_s.nb1; dp.sh_sc = 1.0f;
        dp.E = E; dp.F = F; dp.topk = 0; dp.nmax = W; dp.sel = sel; dp.wsel = wsel; dp.act = actq; dp.yd = yd; dp.cnt = ecnt; dp.y = y; dp.y_stride = E; dp.n_dev = &cur->n;
        return g4_down(L.down_s.type, dp, 1);
    }
    // the 26B's experts: the router on g4_rn / g4_rq, the experts on g4_en / g4_eq, the output in y
    bool g4_experts(int li, const Layer & L, float * y, int W) {
        const int F = m.n_ff_exp, NU = m.n_expert_used;
        RouterArgs ra;
        std::memset(&ra, 0, sizeof ra);
        ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1; ra.h = g4_rn; ra.h_stride = E; ra.hq = g4_rq; ra.hq_stride = E / 32;
        ra.ne = m.n_expert; ra.k = E; ra.topk = NU; ra.mode = RT_SOFTMAX; ra.renorm = 1; ra.wscale = 1.0f;
        ra.logits = rlog; ra.cnt = rcnt; ra.sel = sel; ra.wsel = wsel; ra.n_dev = &cur->n;
        const int rxi = li < (int) ramx_of.size() ? ramx_of[(size_t) li] : -1;
        if (rxi < 0) ra.plan = eplan;
        if (router2_on() && L.router.type == T_F32 && router_x_ok(T_F32, ra)) go("k_router_x<T_F32>", k_router_x<T_F32>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra);
        else switch (L.router.type) {
#define X(T) case T: go("k_router<" #T ">", k_router<T>, dim3(sms), dim3(128), wgemv_smem(T), ra); break;
            Q4_TYPES(X) X(T_F32) X(T_F16) X(T_BF16)
#undef X
            default: return fail(std::string("router weights of type ") + qtype_info(L.router.type).name);
        }
        if (picks && li < m.n_layer) copy(picks + (size_t) li * WMAX * NU, sel, (size_t) W * NU * 4, D2D);
        pmark(P_EXPERTS);
        MbxPostArgs pa; MbxCombArgs ca;
        std::memset(&pa, 0, sizeof pa); std::memset(&ca, 0, sizeof ca);
        if (rxi >= 0) {                                 // the RAM picks to the CPU worker
            const Ramx & rx = ramx[(size_t) rxi];
            pa.sel = sel; pa.wsel = wsel; pa.topk = NU; pa.nmax = W; pa.n_expert = m.n_expert; pa.slot_of = rx.slot_of;
            pa.x = g4_en; pa.x_stride = E; pa.x_dim = E; pa.sel_v = r_selv; pa.where = r_where; pa.st = rx.st; pa.n_dev = &cur->n;
            mbx_bind_arrays(*(const Mailbox *) rx.host, rx.dev, &pa, &ca);
            go("k_mbx_post", k_mbx_post<256>, dim3((unsigned) mbx_post_blocks(W, E)), dim3(256), 0, pa);
        }
        if (rxi < 0 || ramx[(size_t) rxi].cap > 0) {
            const Mat & gm = L.gate_up.data ? L.gate_up : L.gate;
            ExpGuArgs ep;
            std::memset(&ep, 0, sizeof ep);
            ep.g = (const uint8_t *) gm.data; ep.g_row_bytes = (int64_t) gm.nb1; ep.g_exp_bytes = (int64_t) gm.nb2;
            if (L.gate_up.data) { ep.u = ep.g + (size_t) F * gm.nb1; ep.u_row_bytes = ep.g_row_bytes; ep.u_exp_bytes = ep.g_exp_bytes; }
            else { ep.u = (const uint8_t *) L.up.data; ep.u_row_bytes = (int64_t) L.up.nb1; ep.u_exp_bytes = (int64_t) L.up.nb2; }
            ep.F = F; ep.K = E; ep.topk = NU; ep.nmax = W; ep.sel = rxi >= 0 ? r_selv : sel; ep.plan = rxi < 0 ? eplan : nullptr; ep.x = g4_eq; ep.x_stride = E / 32; ep.act = actq; ep.n_dev = &cur->n;
            const unsigned slots = (unsigned) (W * NU + 1);
            if (!g4_gate_up(gm.type, ep, F, slots)) return false;
            ExpDownArgs dp;
            std::memset(&dp, 0, sizeof dp);
            dp.d = (const uint8_t *) L.down.data; dp.row_bytes = (int64_t) L.down.nb1; dp.exp_bytes = (int64_t) L.down.nb2; dp.sc = L.sc_down;   // (each expert's own scale)
            dp.E = E; dp.F = F; dp.topk = NU; dp.nmax = W; dp.sel = ep.sel; dp.plan = ep.plan; dp.wsel = wsel; dp.act = actq; dp.yd = yd; dp.cnt = ecnt; dp.n_dev = &cur->n;
            dp.y = rxi >= 0 ? r_ydummy : y; dp.y_stride = E; dp.no_combine = rxi >= 0 ? 1 : 0;
            if (!g4_down(L.down.type, dp, slots)) return false;
        }
        if (rxi >= 0) {
            ca.where = r_where; ca.st = pa.st; ca.timeout = r_timeout; ca.wsel = wsel; ca.yd = yd; ca.E = E; ca.topk = NU; ca.nmax = W; ca.n_dev = &cur->n;
            ca.y = y; ca.y_stride = E;
            go("k_mbx_combine", k_mbx_combine<128>, dim3((unsigned) (E / 32)), dim3(128), 0, ca);
        }
        return err.empty();
    }
    bool g4_layer(int li, const Layer & L, int W, const TraceDst * tr, int & tp) {
        const G4Layer & G = L.g4;
        const int P = m.g4_ple;
        pmark(P_MIXA);
        if (!g4_normed && !mixer(L.mix_attn, true, W, "attention norm")) return false;
        g4_normed = false;
        if (!g4_attention(L, W)) return false;
        pmark(P_MIXF);
        const G4Next n1 = L.router.data ? g4_next3(L) : g4_next1(L.mix_ffn.norm);
        const bool more = g4_fuse && li + 1 < m.n_layer;
        const G4Next n2 = g4_next1(more ? m.layers[(size_t) li + 1].mix_attn.norm : nullptr);
        g4_post(g4_y1, G.attn_post, nullptr, nullptr, nullptr, trace_ptr(tr, tp++), nullptr, nullptr, W, g4_fuse ? &n1 : nullptr);
        const float * osc = P ? nullptr : G.out_scale;
        A8g * xo = P ? xq : nullptr;                    // (the per-layer input's gate reads the stream itself)
        if (L.router.data) {
            if (!g4_fuse) {
            g4::Norm3Args na;
            std::memset(&na, 0, sizeof na);
            na.X = X; na.X_stride = E; na.E = E; na.eps = m.rms_eps; na.st = g4_st;
            na.w[0] = L.mix_ffn.norm; na.s[0] = 1.0f; na.xq[0] = hq;
            na.w[1] = G.router_scale; na.s[1] = 1.0f / std::sqrt((float) E); na.xn[1] = g4_rn; na.xq[1] = g4_rq;
            na.w[2] = G.pre2; na.s[2] = 1.0f; na.xn[2] = g4_en; na.xq[2] = g4_eq;
            go("k_g4_norm3", g4::k_g4_norm3, dim3(W), dim3(256), 0, na);
            }
            pmark(P_ROUTER);
            if (!g4_experts(li, L, g4_y2, W)) return false;
            pmark(P_SHARED);
            if (!g4_mlp(li, L, g4_y1, W)) return false;
            pmark(P_MIXA);
            g4_post(g4_y1, G.post1, g4_y2, G.post2, G.ffn_post, trace_ptr(tr, tp++), osc, xo, W, more && !P ? &n2 : nullptr);
        } else {
            if (!g4_fuse && !mixer(L.mix_ffn, true, W, "feed-forward norm")) return false;
            pmark(P_SHARED);
            if (!g4_mlp(li, L, g4_y1, W)) return false;
            pmark(P_MIXA);
            g4_post(g4_y1, G.ffn_post, nullptr, nullptr, nullptr, trace_ptr(tr, tp++), osc, xo, W, more && !P ? &n2 : nullptr);
        }
        if (P) {
            pmark(P_PLE);
            if (g4_wide && G.ple_gate.type == T_F32 && (int64_t) G.ple_gate.nb1 == (int64_t) E * 4 && E % (32 * g4::kGateParts) == 0) {
                go("k_g4_ple_gate", g4::k_g4_ple_gate, dim3(P / 32, g4::kGateParts, W), dim3(256), 0, (const float *) G.ple_gate.data, (const float *) X, E, E, P, g4_pp, (const g4::Step *) g4_st);
                go("k_g4_ple_act", g4::k_g4_ple_act, dim3(8), dim3(128), 0, (const float *) g4_pp, (const float *) (g4_pl + (size_t) li * P), m.n_layer * P, P, g4_pq, (const g4::Step *) g4_st);
            } else {
            if (!products({{G.ple_gate, wseg(G.ple_gate, WE_STORE, g4_pg, P)}}, xq, E / 32, E, W, "per-layer input gate", 1, nullptr, X, E)) return false;
            go("k_g4_gelu_mul_q", g4::k_g4_gelu_mul_q, dim3(8), dim3(128), 0, (const float *) g4_pg, (const float *) (g4_pl + (size_t) li * P), m.n_layer * P, P, g4_pq, (const g4::Step *) g4_st);
            }
            if (!products({{G.ple_out, wseg(G.ple_out, WE_STORE, g4_y1, E)}}, g4_pq, P / 32, P, W, "per-layer input projection")) return false;
            g4_post(g4_y1, G.ple_post, nullptr, nullptr, nullptr, nullptr, G.out_scale, nullptr, W, more ? &n2 : nullptr);
        }
        g4_normed = more;
        return err.empty();
    }
    // ---- a prompt read at once (q4x_engine.cu's record_prefill), Gemma 3 only so far (TIERLM_G3_PREFILL=0: 16 tokens at a time) ----
    // A sliding layer's memory is a ring with little more room than its window. So a piece of a prompt works on a straight copy: the window before
    // it, then its own cells; attention starts at the window's first cell; the last cells go back to the ring. One such buffer for all the layers.
    uint8_t * g4_wk = nullptr, * g4_wv = nullptr;
    bool g4_ringed(const Layer & L) const { return L.g4.swa && L.g4.ring < m.ctx; }
    size_t g4_wbytes(bool k) const {                // a cell of the widest sliding layer that has a ring (0: none has)
        size_t b = 0;
        for (const Layer & L : m.layers) if (g4_ringed(L)) b = std::max(b, (size_t) (k ? L.k_row : L.v_row));
        return b;
    }
    std::string g4_pf_refuse() const {
        static const bool on = !(std::getenv("TIERLM_G3_PREFILL") && std::getenv("TIERLM_G3_PREFILL")[0] == '0');
        static const bool muse_on = !(std::getenv("TIERLM_MUSE_PREFILL") && std::getenv("TIERLM_MUSE_PREFILL")[0] == '0');
        if (m.muse && !muse_on) return "TIERLM_MUSE_PREFILL=0";
        if (m.muse ? m.n_expert > 0 || m.g4_ple || m.g4_rope_freqs : !m.g4_v_raw || m.n_expert > 0 || m.g4_ple || m.g4_rope_freqs || m.final_softcap > 0.0f) return "Gemma 4's prompts are read 16 tokens at a time";
        if (!on) return "TIERLM_G3_PREFILL=0";
        if (m.n_seq > 1) return "several conversations";
        for (const Layer & L : m.layers) {
            const G4Layer & G = L.g4;
            if (G.hd != hd || G.n_kv != nkv || G.kv_src >= 0 || G.out_scale || !L.wv.data || (G.swa && G.ring < m.ctx && G.ring < m.n_swa)) return "layers of different shapes";
        }
        return "";
    }
    // [a, a + n) positions between the ring and the straight copy (whose cell 0 is position `base`)
    void g4_ring_copy(const Layer & L, int a, int n, int base, bool back) {
        const int R = L.g4.ring;
        for (int q = a; q < a + n;) {
            const int r = q % R, k = std::min(a + n - q, R - r);
            for (int v = 0; v < 2; ++v) {
                const size_t b = (size_t) (v ? L.v_row : L.k_row);
                uint8_t * const ring = (uint8_t *) (v ? L.v_cache : L.k_cache) + (size_t) r * b, * const flat = (v ? g4_wv : g4_wk) + (size_t) (q - base) * b;
                copy(back ? ring : flat, back ? flat : ring, (size_t) k * b, D2D);
            }
            q += k;
        }
    }
    // a block's output normed and added to the stream, and the next part's norm of the sum, in one launch
    void g4_pf_post(const float * y, const float * w, const float * next, int n) {
        g4::PostArgs pa;
        std::memset(&pa, 0, sizeof pa);
        pa.a = y; pa.wa = w; pa.a_stride = E; pa.X = Xp; pa.X_stride = E; pa.E = E; pa.eps = m.rms_eps; pa.eps_a = m.post_eps; pa.n = n;
        if (next) { pa.nn = 1; pa.nw[0] = next; pa.ns[0] = 1.0f; pa.nxn[0] = hp; pa.nxq[0] = hqp; }
        go("k_g4_post", g4::k_g4_post, dim3((unsigned) n), dim3(1024), 0, pa);
    }
    bool g4_softcap(float * lg, int stride, int W) {
        if (m.muse) go("k_g4_softcap_s", g4::k_g4_softcap_s, dim3(m.n_vocab / 256 + 1, W), dim3(256), 0, lg, stride, m.n_vocab, m.final_softcap, m.logit_scale, (const g4::Step *) g4_st, 0);
        else if (m.final_softcap > 0.0f)
            go("k_g4_softcap", g4::k_g4_softcap, dim3(m.n_vocab / 256 + 1, W), dim3(256), 0, lg, stride, m.n_vocab, m.final_softcap, (const g4::Step *) g4_st);
        return err.empty();
    }
    bool g4_shapes() {
        auto bad = [&](const std::string & w) { return fail("Gemma 4: " + w); };
        if (family) return bad("standalone mode only");
        if (E > g4::kPostMax * 1024) return bad("a wider model than its kernels take");
        if (HC != 1 || E <= 0 || E % 128) return bad("a width that isn't a multiple of 128");
        if (m.kv_type < KV_F16 || m.kv_type > KV_Q4_0) return bad("a context memory of a type the engine doesn't have");
        const bool moe = m.n_expert > 0;
        if (moe && (m.n_expert > kExpertsMax || m.n_expert_used < 1 || m.n_expert_used > kTopkMax || m.n_ff_exp <= 0 || m.n_ff_exp % 32)) return bad("unexpected expert sizes");
        auto ok = [&](const Mat & w, int64_t k, int64_t rows, const char * what, bool floats = true) {
            if (!w.data) return bad(std::string(what) + " is missing");
            if (!(m.muse ? ex_type_ok(w.type) : qtype_ok(w.type)) && !(floats && ftype_ok(w.type))) return bad(std::string(what) + ": weight type " + qtype_info(w.type).name + " isn't read by the engine");
            if (w.ne0 != k || w.ne1 < rows) return bad(std::string(what) + ": unexpected shape");
            if (!ftype_ok(w.type) && k % blk_of(w.type)) return bad(std::string(what) + ": width not whole blocks");
            return true;
        };
        const int P = m.g4_ple, NL = m.n_layer;
        if (!m.out.norm) return bad("the last norm is missing");
        if (!ok(m.head, E, m.n_vocab, "the output head")) return false;
        if (m.tok_embd.data && !(qtype_ok(m.tok_embd.type) || ftype_ok(m.tok_embd.type))) return bad("an embedding type the engine can't read");
        if (P && (P % 32 || K_ple != P * NL || !m.g4_ple_norm)) return bad("unexpected per-layer inputs");
        if (P && !ok(m.g4_ple_proj, E, (int64_t) P * NL, "the per-layer projection")) return false;
        for (const Layer & L : m.layers) {
            const G4Layer & G = L.g4;
            if (!L.mix_attn.norm || !L.mix_ffn.norm || !G.attn_post || !G.ffn_post || !L.q_norm || !L.k_cache || !L.v_cache) return bad("a norm or a context memory is missing");
            if ((G.hd != 128 && G.hd != 256 && G.hd != 512) || G.hd > hd || G.n_kv < 1 || G.n_kv > nkv || nh % G.n_kv || nh / G.n_kv > kAttGMax || (G.n_rot < 2 && !(m.muse && G.n_rot == 0)) || G.n_rot > G.hd || G.n_rot % 2) return bad("unexpected attention heads");
            if (m.muse && (G.hd != 128 || !ok(G.gate, E, (int64_t) nh * G.hd, "attn_gate"))) return err.empty() ? bad("Muse Glimmer: heads that aren't 128 wide") : false;
            if (!m.muse && G.gate.data) return bad("an attention gate");
            if (!ok(L.wq, E, (int64_t) nh * G.hd, "attn_q") || !ok(L.wo, (int64_t) nh * G.hd, E, "attn_output")) return false;
            if (G.kv_src < 0 && (!L.k_norm || !ok(L.wk, E, (int64_t) G.n_kv * G.hd, "attn_k") || (L.wv.data && !ok(L.wv, E, (int64_t) G.n_kv * G.hd, "attn_v")))) return err.empty() ? bad("a key norm is missing") : false;
            if ((int64_t) L.k_row < kv_row_bytes(m.kv_type, G.hd) * G.n_kv || (int64_t) L.v_row < kv_row_bytes(m.kv_type, G.hd) * G.n_kv) return bad("context memory rows narrower than the heads");
            if (G.swa) {
                if (m.n_swa < 1 || (G.ring < m.n_swa + WMAX - 1 && G.ring < m.ctx)) return bad("a sliding window's ring too small");
                if (g4_swa && G.ring != g4_ring) return bad("sliding layers with different rings");
                g4_swa = true; g4_ring = G.ring;
            }
            if (moe || !L.slot_of) {
                if (!ok(L.gate_s, E, 1, "the feed-forward gate", false) || !ok(L.up_s, E, L.gate_s.ne1, "the feed-forward up", false) || !ok(L.down_s, L.gate_s.ne1, E, "the feed-forward down", false)) return false;
                if ((!(m.muse && g4_wide) && (L.gate_s.type != L.up_s.type || L.gate_s.nb1 != L.up_s.nb1)) || L.gate_s.ne1 % 32 || L.gate_s.ne1 > m.n_ff_shexp) return bad("an unexpected feed-forward part");
            }
            if (P && (!G.ple_post || !ok(G.ple_gate, E, P, "a per-layer input") || !ok(G.ple_out, P, E, "a per-layer input"))) return err.empty() ? bad("a per-layer input's norm is missing") : false;
            if (!moe) continue;
            if (!G.router_scale || !G.pre2 || !G.post1 || !G.post2 || !ok(L.router, E, m.n_expert, "the router")) return err.empty() ? bad("the experts' norms are missing") : false;
            if (L.slot_of) {
                for (int e = 0; e < m.n_expert; ++e) if (L.slot_of[e] >= (int) L.down.ne2) return bad("a VRAM slot past the slot array");
                if (L.down.ne2 < 1) continue;
            }
            const Mat & gm = L.gate_up.data ? L.gate_up : L.gate;
            if (!ok(gm, E, L.gate_up.data ? 2 * m.n_ff_exp : m.n_ff_exp, "the experts' gate", false) || !ok(L.down, m.n_ff_exp, E, "the experts' down", false)) return false;
            if (!L.gate_up.data && (!ok(L.up, E, m.n_ff_exp, "the experts' up", false) || L.up.type != gm.type)) return err.empty() ? bad("gate and up of different types") : false;
        }
        return true;
    }
