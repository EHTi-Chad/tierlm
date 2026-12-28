    // gpt-oss inside Qwen4's engine (q4x_engine.cu includes this in its Impl class; Model::gpo with Model::plain): one stream, attention with
    // biases and a learned sink a head, YaRN, sliding-window layers, experts with biases and the clamped SwiGLU, from VRAM or answered by the
    // CPU worker. The kernels: gpo_kernels.cuh. No running state, so a check has nothing to undo.
    gpo::Step * g_st = nullptr;                     // the step's numbers as this family's kernels read them
    int * g_sel = nullptr, * g_info = nullptr;      // the sliding window's cells, a list a token
    float g_inv[gpo::kRotMax / 2] = {};
    int g_ring = 0;
    bool g_swa = false;

    bool gpo_begin() {                              // before the first layer
        go("k_gpo_begin", gpo::k_gpo_begin, dim3(gpo::WMAX), dim3(128), 0, g_st, (const int *) &cur->n, (const int *) cur->pos, g_sel, g_info, g_swa ? m.n_swa : 0, g_ring);
        return err.empty();
    }
    bool gpo_layer(int li, const Layer & L, int W, const TraceDst * tr, int & tp) {
        const GpoLayer & G = L.gpo;
        pmark(P_MIXA);
        if (!mixer(L.mix_attn, true, W, "attention norm")) return false;
        pmark(P_ATT_IN);
        const int qs = nh * hd, ks = nkv * hd;
        if (!products({{L.wq, wseg(L.wq, WE_STORE, qg, qs)}, {L.wk, wseg(L.wk, WE_STORE, kk, ks)}, {L.wv, wseg(L.wv, WE_STORE, vv, ks)}}, hq, E / 32, E, W, "attention in", 1, nullptr, h, E)) return false;
        pmark(P_ATT);
        gpo::PrepArgs pa;
        std::memset(&pa, 0, sizeof pa);
        pa.q = qg; pa.q_stride = qs; pa.k = kk; pa.v = vv; pa.kv_stride = ks; pa.bq = G.bq; pa.bk = G.bk; pa.bv = G.bv;
        pa.k_cache = (uint8_t *) L.k_cache; pa.v_cache = (uint8_t *) L.v_cache; pa.k_cell = (int64_t) L.k_row; pa.v_cell = (int64_t) L.v_row;
        pa.kv_type = m.kv_type; pa.ring = G.swa ? G.ring : 0; pa.qbuf = qbuf; pa.qbuf_stride = qs;
        pa.n_head = nh; pa.n_kv = nkv; pa.hd = hd; pa.n_rot = m.n_rot; pa.mscale = m.rope_attn_factor;
        std::memcpy(pa.inv, g_inv, sizeof g_inv);
        pa.st = g_st;
        go("k_gpo_prep", gpo::k_gpo_prep, dim3(nh + nkv, W), dim3(hd), 0, pa);
        AttArgs at;
        std::memset(&at, 0, sizeof at);
        at.q = qbuf; at.q_stride = qs; at.k_cache = pa.k_cache; at.v_cache = pa.v_cache; at.k_cell = pa.k_cell; at.v_cell = pa.v_cell;
        at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_kv = nkv;
        at.scale = m.kq_scale > 0 ? m.kq_scale : 1.0f / std::sqrt((float) hd); at.R = 1; at.pos = cur->pos; at.n_dev = &cur->n;
        at.split = att_split; at.min_chunk = att_split != kAttSplit ? 64 : 0;
        if (G.swa) { at.sel = g_sel; at.sel_stride = m.n_swa; at.info = g_info; }
        switch (m.kv_type) {
#define X(KV, NM) case KV: if (hd == 64) go("k_attn<64," NM ">", k_attn<64, KV>, dim3(nkv, att_split, W), dim3(256), 0, at); \
                           else if (hd == 128) go("k_attn<128," NM ">", k_attn<128, KV>, dim3(nkv, att_split, W), dim3(256), 0, at); \
                           else go("k_attn<256," NM ">", k_attn<256, KV>, dim3(nkv, att_split, W), dim3(256), 0, at); break;
            KV_TYPES(X)
#undef X
            default: return fail("a context memory of a type the engine doesn't have");
        }
        gpo::CombArgs cp;
        std::memset(&cp, 0, sizeof cp);
        cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.sinks = G.sinks; cp.oq = oq; cp.oq_stride = oq_cols();
        cp.n_head = nh; cp.hd = hd; cp.split = att_split; cp.st = g_st;
        go("k_gpo_comb", gpo::k_gpo_comb, dim3(nh, W), dim3(hd), 0, cp);
        pmark(P_ATT_OUT);
        float * y = tr ? trace_ptr(tr, tp) : yex;       // (stored, then + bias and added to the stream)
        ++tp;
        if (!products({{L.wo, wseg(L.wo, WE_STORE, y, E)}}, oq, oq_cols(), qs, W, "attention out")) return false;
        go("k_gpo_add", gpo::k_gpo_add, dim3((E + 255) / 256, W), dim3(256), 0, X, y, G.bo, E, (const gpo::Step *) g_st);
        pmark(P_MIXF);
        if (!mixer(L.mix_ffn, true, W, "feed-forward norm")) return false;
        return gpo_experts(li, L, W, tr, tp);
    }
    bool gpo_experts(int li, const Layer & L, int W, const TraceDst * tr, int & tp) {
        const GpoLayer & G = L.gpo;
        const int F = m.n_ff_exp, NU = m.n_expert_used;
        pmark(P_ROUTER);
        RouterArgs ra;
        std::memset(&ra, 0, sizeof ra);
        ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1; ra.h = h; ra.h_stride = E; ra.hq = hq; ra.hq_stride = E / 32;
        ra.ne = m.n_expert; ra.k = E; ra.topk = 0;      // (the product only: k_gpo_pick chooses)
        ra.mode = RT_SOFTMAX; ra.wscale = 1.0f; ra.logits = rlog; ra.cnt = rcnt; ra.sel = sel; ra.wsel = wsel; ra.n_dev = &cur->n;
        switch (L.router.type) {
#define X(T) case T: go("k_router<" #T ">", k_router<T>, dim3(sms), dim3(128), wgemv_smem(T), ra); break;
            Q4_TYPES(X) X(T_F32) X(T_F16) X(T_BF16)
#undef X
            default: return fail(std::string("router weights of type ") + qtype_info(L.router.type).name);
        }
        gpo::PickArgs pk;
        std::memset(&pk, 0, sizeof pk);
        pk.logits = rlog; pk.stride = m.n_expert + 1; pk.bias = G.router_b; pk.ne = m.n_expert; pk.topk = NU; pk.sel = sel; pk.wsel = wsel; pk.st = g_st;
        go("k_gpo_pick", gpo::k_gpo_pick, dim3(1), dim3(128), 0, pk);
        if (picks && li < m.n_layer) copy(picks + (size_t) li * WMAX * NU, sel, (size_t) W * NU * 4, D2D);
        pmark(P_EXPERTS);
        const int rxi = li < (int) ramx_of.size() ? ramx_of[(size_t) li] : -1;
        MbxPostArgs mp; MbxCombArgs ca;
        std::memset(&mp, 0, sizeof mp); std::memset(&ca, 0, sizeof ca);
        if (rxi >= 0) {                                 // the RAM picks to the CPU worker
            const Ramx & rx = ramx[(size_t) rxi];
            mp.sel = sel; mp.wsel = wsel; mp.topk = NU; mp.nmax = W; mp.n_expert = m.n_expert; mp.slot_of = rx.slot_of;
            mp.x = h; mp.x_stride = E; mp.x_dim = E; mp.sel_v = r_selv; mp.where = r_where; mp.st = rx.st; mp.n_dev = &cur->n;
            mbx_bind_arrays(*(const Mailbox *) rx.host, rx.dev, &mp, &ca);
            go("k_mbx_post", k_mbx_post<256>, dim3((unsigned) mbx_post_blocks(W, E)), dim3(256), 0, mp);
        }
        float * ty = tr ? trace_ptr(tr, tp) : nullptr;
        ++tp;
        if (rxi < 0 || ramx[(size_t) rxi].cap > 0) {
            const int32_t * eid = rxi >= 0 ? ramx[(size_t) rxi].exp_of : nullptr;
            const int * vs = rxi >= 0 ? r_selv : sel;
            gpo::GuArgs gq;
            std::memset(&gq, 0, sizeof gq);
            ExpGuArgs & ep = gq.a;
            const Mat & gm = L.gate_up.data ? L.gate_up : L.gate;
            ep.g = (const uint8_t *) gm.data; ep.g_row_bytes = (int64_t) gm.nb1; ep.g_exp_bytes = (int64_t) gm.nb2;
            if (L.gate_up.data) { ep.u = ep.g + (size_t) F * gm.nb1; ep.u_row_bytes = ep.g_row_bytes; ep.u_exp_bytes = ep.g_exp_bytes; }
            else { ep.u = (const uint8_t *) L.up.data; ep.u_row_bytes = (int64_t) L.up.nb1; ep.u_exp_bytes = (int64_t) L.up.nb2; }
            gq.bg = G.gate_b; gq.bu = G.up_b; gq.b_stride = F; gq.alpha = m.swiglu_alpha; gq.limit = m.swiglu_limit; gq.eid = eid;
            ep.F = F; ep.K = E; ep.topk = NU; ep.nmax = W; ep.sel = vs; ep.x = hq; ep.x_stride = E / 32; ep.act = actq; ep.n_dev = &cur->n;
            const unsigned slots = (unsigned) (W * NU);
            switch (gm.type) {
#define X(T) case T: go("k_gpo_gate_up<" #T ">", gpo::k_gpo_gate_up<T>, dim3(F / 32, slots), dim3(256), wgemv_smem(T), gq); break;
                Q4_TYPES(X)
#undef X
                default: return fail(std::string("expert weights of type ") + qtype_info(gm.type).name);
            }
            gpo::DownArgs dq;
            std::memset(&dq, 0, sizeof dq);
            ExpDownArgs & dp = dq.a;
            dp.d = (const uint8_t *) L.down.data; dp.row_bytes = (int64_t) L.down.nb1; dp.exp_bytes = (int64_t) L.down.nb2;
            dp.E = E; dp.F = F; dp.topk = NU; dp.nmax = W; dp.sel = vs; dp.wsel = wsel; dp.act = actq; dp.yd = yd; dp.cnt = ecnt; dp.n_dev = &cur->n;
            dq.bd = G.down_b; dq.b_stride = E; dq.eid = eid;
            if (rxi >= 0) { dp.y = r_ydummy; dp.y_stride = E; dp.no_combine = 1; }   // (split: k_mbx_combine sums the picks below)
            else if (ty) { dp.y = ty; dp.y_stride = E; }
            else { dp.X = X; dp.X_stride = E; dp.inj = injf; dp.inj_stride = 1; dp.HC = 1; }
            switch (L.down.type) {
#define X(T) case T: go("k_gpo_down<" #T ">", gpo::k_gpo_down<T>, dim3(E / 32, slots), dim3(128), wgemv_smem(T), dq); break;
                Q4_TYPES(X)
#undef X
                default: return fail(std::string("expert weights of type ") + qtype_info(L.down.type).name);
            }
        }
        if (rxi >= 0) {
            ca.where = r_where; ca.st = mp.st; ca.timeout = r_timeout; ca.wsel = wsel; ca.yd = yd; ca.E = E; ca.topk = NU; ca.nmax = W; ca.n_dev = &cur->n;
            if (ty) { ca.y = ty; ca.y_stride = E; }
            else { ca.X = X; ca.X_stride = E; ca.inj = injf; ca.inj_stride = 1; ca.HC = 1; }
            go("k_mbx_combine", k_mbx_combine<128>, dim3((unsigned) (E / 32)), dim3(128), 0, ca);
        }
        if (ty) go("k_gpo_add", gpo::k_gpo_add, dim3((E + 255) / 256, W), dim3(256), 0, X, ty, (const float *) nullptr, E, (const gpo::Step *) g_st);
        return err.empty();
    }

    bool gpo_shapes() {
        auto bad = [&](const std::string & w) { return fail("gpt-oss: " + w); };
        if (family) return bad("standalone mode only");
        if (HC != 1 || E <= 0 || E % 32) return bad("an unexpected width");
        if (hd != 64 && hd != 128 && hd != 256) return bad("attention heads other than 64, 128 or 256 wide");
        if (nkv < 1 || nh % nkv || nh / nkv > kAttGMax) return bad("more than 16 query heads a key/value head");
        if (m.n_rot < 2 || m.n_rot > hd || m.n_rot % 2 || m.n_rot > gpo::kRotMax) return bad("an unexpected rotation width");
        if (!m.rope_ff.empty() && (int) m.rope_ff.size() < m.n_rot / 2) return bad("rotation factors for fewer pairs than rotated");
        if (m.kv_type < KV_F16 || m.kv_type > KV_Q4_0) return bad("a context memory of a type the engine doesn't have");
        if (m.n_expert < 1 || m.n_expert > kExpertsMax || m.n_expert_used < 1 || m.n_expert_used > kTopkMax || m.n_ff_exp <= 0 || m.n_ff_exp % 32) return bad("unexpected expert sizes");
        auto ok = [&](const Mat & w, int64_t k, int64_t rows, const char * what, bool floats = true) {
            if (!w.data) return bad(std::string(what) + " is missing");
            if (!qtype_ok(w.type) && !(floats && ftype_ok(w.type))) return bad(std::string(what) + ": weight type " + qtype_info(w.type).name + " isn't read by the engine");
            if (w.ne0 != k || w.ne1 < rows) return bad(std::string(what) + ": unexpected shape");
            if (!ftype_ok(w.type) && k % blk_of(w.type)) return bad(std::string(what) + ": width not whole blocks");
            return true;
        };
        if (!m.out.norm || !ok(m.head, E, m.n_vocab, "the output head")) return err.empty() ? bad("the last norm is missing") : false;
        if (m.tok_embd.data && !(qtype_ok(m.tok_embd.type) || ftype_ok(m.tok_embd.type))) return bad("an embedding type the engine can't read");
        for (const Layer & L : m.layers) {
            const GpoLayer & G = L.gpo;
            if (!L.mix_attn.norm || !L.mix_ffn.norm || !L.k_cache || !L.v_cache) return bad("a norm or a context memory is missing");
            if (!ok(L.wq, E, nh * hd, "attn_q") || !ok(L.wk, E, nkv * hd, "attn_k") || !ok(L.wv, E, nkv * hd, "attn_v") || !ok(L.wo, nh * hd, E, "attn_output") || !ok(L.router, E, m.n_expert, "the router")) return false;
            if ((int64_t) L.k_row < kv_row_bytes(m.kv_type, hd) * nkv || (int64_t) L.v_row < kv_row_bytes(m.kv_type, hd) * nkv) return bad("context memory rows narrower than the heads");
            if (G.swa) {
                if (m.n_swa < 1 || (G.ring && G.ring < m.n_swa + WMAX - 1)) return bad("a sliding window's ring too small");
                if (g_swa && G.ring != g_ring) return bad("sliding layers with different rings");
                g_swa = true; g_ring = G.ring;
            }
            const Mat & gm = L.gate_up.data ? L.gate_up : L.gate;
            if (L.slot_of) {
                for (int e = 0; e < m.n_expert; ++e) if (L.slot_of[e] >= (int) L.down.ne2) return bad("a VRAM slot past the slot array");
                if (L.down.ne2 < 1) continue;           // (none of them in VRAM)
            }
            if (!ok(gm, E, L.gate_up.data ? 2 * m.n_ff_exp : m.n_ff_exp, "the experts' gate", false) || !ok(L.down, m.n_ff_exp, E, "the experts' down", false)) return false;
            if (!L.gate_up.data && (!ok(L.up, E, m.n_ff_exp, "the experts' up", false) || L.up.type != gm.type)) return err.empty() ? bad("gate and up of different types") : false;
        }
        for (int i = 0; i < gpo::kRotMax / 2; ++i) {    // base^(-2i / n_rot), divided by the pair's YaRN factor
            double f = i < m.n_rot / 2 ? std::pow((double) m.rope_base, -2.0 * i / (double) m.n_rot) : 0.0;
            if (i < (int) m.rope_ff.size() && m.rope_ff[(size_t) i] > 0) f /= (double) m.rope_ff[(size_t) i];
            g_inv[i] = (float) f;
        }
        return true;
    }
