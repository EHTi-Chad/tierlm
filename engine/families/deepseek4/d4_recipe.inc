    // DeepSeek V4 inside Qwen4's engine (q4x_engine.cu includes this in its Impl class; Model::d4). The streams, the attention and what a conversation
    // keeps are d4_kernels.cuh's; the experts are the shared step's (VRAM, RAM, lent memory), with the inputs of their SwiGLU held to a limit, scores
    // sqrt(softplus) and, in the first layers, experts from a table by the token.
    float * d4_part = nullptr, * d4_qa = nullptr, * d4_iqr = nullptr, * d4_raw[4] = {}, * d4_iw = nullptr, * d4_oa = nullptr;
    A8g * d4_qaq = nullptr, * d4_oaq = nullptr;
    d4::Rope d4_rope[2] = {};                       // the window-only layers' and the compressed layers'
    int d4_split() const { return std::min(att_split, 8); }

    static d4::Tab d4_tab(const Mat & w) { return {(const uint8_t *) w.data, (int64_t) w.nb1, w.type, qtype_info(w.type).blk, qtype_info(w.type).bytes}; }
    bool d4_mixer(const Mixer & mx, bool inject, int W) {
        d4::HcArgs a;
        std::memset(&a, 0, sizeof a);
        a.X = X; a.X_stride = (int64_t) HC * E; a.E = E; a.fn = d4_tab(mx.down); a.rows = inject ? d4::kRows : HC; a.base = mx.hc_base; a.scale = mx.hc_scale; a.norm = mx.norm;
        a.heps = m.d4_hc_eps; a.eps = m.rms_eps; a.iters = m.d4_hc_iters; a.part = d4_part; a.h = h; a.hq = hq; a.injf = injf; a.n_dev = &cur->n;
        const int S = HC * E / d4::kSlice;
        go("k_d4_hc_in", d4::k_d4_hc_in, dim3((unsigned) S), dim3(256), 0, a);
        go("k_d4_hc_mix", d4::k_d4_hc_mix, dim3((unsigned) W), dim3(256), 0, a, S);
        return err.empty();
    }
    bool d4_attention(const Layer & L, int W, const TraceDst * tr, int & tp) {
        const D4Layer & D = L.d4;
        const int ql = m.q_lora, R = D.ratio, wid = (R == 4 ? 2 : 1) * hd, IH = m.qsa_heads, ID = m.qsa_dim;
        const int * pos = cur->pos, * nd = &cur->n;
        const d4::Rope & rope = d4_rope[R ? 1 : 0];
        const bool ix = R == 4;
        std::vector<Prod> l = {{D.q_a, wseg(D.q_a, WE_STORE, d4_qa, ql)}, {D.kv, wseg(D.kv, WE_STORE, kk, hd)}};
        if (R) { l.push_back({D.c_kv, wseg(D.c_kv, WE_STORE, d4_raw[0], wid)}); l.push_back({D.c_gate, wseg(D.c_gate, WE_STORE, d4_raw[1], wid)}); }
        if (ix) { l.push_back({D.ic_kv, wseg(D.ic_kv, WE_STORE, d4_raw[2], 2 * ID)}); l.push_back({D.ic_gate, wseg(D.ic_gate, WE_STORE, d4_raw[3], 2 * ID)}); l.push_back({D.i_proj, wseg(D.i_proj, WE_STORE, d4_iw, IH)}); }
        pmark(P_ATT_IN);
        if (!products(l, hq, E / 32, E, W, "attention in")) return false;
        d4::PrepArgs a;
        std::memset(&a, 0, sizeof a);
        a.qa = d4_qa; a.qa_norm = D.q_a_norm; a.qaq = d4_qaq; a.ql = ql; a.kv = kk; a.kv_norm = D.kv_norm; a.win = D.win; a.ring = D.ring; a.rr = D.rr;
        for (int k = 0; k < (ix ? 4 : R ? 2 : 0); ++k) { a.raw[k] = d4_raw[k]; a.keep[k] = D.keep[k]; a.wid[k] = k < 2 ? wid : 2 * ID; }
        a.rope = rope; a.eps = m.rms_eps; a.pos = pos; a.n_dev = nd;
        go("k_d4_prep", d4::k_d4_prep, dim3(R ? 3 : 2, (unsigned) W), dim3(256), 0, a);
        l = {{L.wq, wseg(L.wq, WE_STORE, qg, nh * hd)}};
        if (ix) l.push_back({D.i_q_b, wseg(D.i_q_b, WE_STORE, d4_iqr, IH * ID)});
        if (!products(l, d4_qaq, ql / 32, ql, W, "attention q")) return false;
        pmark(P_ATT);
        d4::HeadArgs b;
        std::memset(&b, 0, sizeof b);
        b.q = qg; b.qo = qbuf; b.H = nh; b.iq = d4_iqr; b.iqo = iqbuf; b.IH = IH; b.rope = rope; b.eps = m.rms_eps; b.pos = pos; b.n_dev = nd;
        go("k_d4_heads", d4::k_d4_heads, dim3((unsigned) (nh + (ix ? IH / 16 : 0)), (unsigned) W), dim3(256), 0, b);
        const int f32 = m.kv_type == KV_F32 ? 1 : 0, etop = m.qsa_budget;
        if (R) {
            d4::EntryArgs e;
            std::memset(&e, 0, sizeof e);
            e.D[0] = hd; e.kv[0] = D.keep[0]; e.gate[0] = D.keep[1]; e.ape[0] = d4_tab(D.c_ape); e.norm[0] = D.c_norm; e.out[0] = D.ce;
            if (ix) { e.D[1] = ID; e.kv[1] = D.keep[2]; e.gate[1] = D.keep[3]; e.ape[1] = d4_tab(D.ic_ape); e.norm[1] = D.ic_norm; e.out[1] = D.ie; }
            e.ratio = R; e.rr = D.rr; e.f32 = f32; e.rope = rope; e.eps = m.rms_eps; e.pos = pos; e.n_dev = nd;
            go("k_d4_entries", d4::k_d4_entries, dim3((unsigned) (W / R + 1), ix ? 2 : 1), dim3(256), 0, e);
        }
        if (ix) {
            d4::ScoreArgs s;
            std::memset(&s, 0, sizeof s);
            s.ie = D.ie; s.f32 = f32; s.iq = iqbuf; s.iw = d4_iw; s.IH = IH; s.score = score; s.stride = ss; s.R = R; s.top = etop; s.pos = pos; s.n_dev = nd;
            go("k_d4_score", d4::k_d4_score, dim3((unsigned) std::max(16, 6 * sms / W), (unsigned) W), dim3(256), 0, s);
            QsaArgs qp;
            std::memset(&qp, 0, sizeof qp);
            qp.score = score; qp.score_stride = ss; qp.sel = qsel; qp.sel_stride = etop; qp.info = qinfo; qp.R = R; qp.top = etop; qp.pos = pos; qp.n_dev = nd;
            go("k_qsa_select", k_qsa_select, dim3((unsigned) W), dim3(1024), 0, qp);
        }
        d4::AttArgs t;
        std::memset(&t, 0, sizeof t);
        t.q = qbuf; t.H = nh; t.win = D.win; t.W = m.n_swa; t.ring = D.ring; t.ent = D.ce; t.f32 = f32; t.ratio = R; t.sel = ix ? qsel : nullptr; t.top = etop;
        t.part_o = part_o; t.part_m = part_m; t.part_l = part_l; t.split = d4_split(); t.sinks = D.sinks; t.oq = oq; t.oq_stride = oq_cols(); t.rope = rope; t.pos = pos; t.n_dev = nd;
        go("k_d4_attn", d4::k_d4_attn, dim3((unsigned) (nh / d4::kG), (unsigned) d4_split(), (unsigned) W), dim3(256), 0, t);
        go("k_d4_comb", d4::k_d4_comb, dim3((unsigned) nh, (unsigned) W), dim3(256), 0, t);
        pmark(P_ATT_OUT);
        const int og = m.d4_og, ol = m.d4_ol, per = nh * hd / og;
        const d4::GroupArgs ga{(const uint8_t *) D.o_a.data, (int64_t) D.o_a.nb1, og * ol, og, per, oq, oq_cols(), d4_oa, nd};
        const dim3 gg((unsigned) std::min(4 * sms, (og * ol + 15) / 16));
        switch (D.o_a.type) {
#define X(T) case T: go("k_d4_group<" #T ">", d4::k_d4_group<T>, gg, dim3(128), wgemv_smem(T), ga); break;
            Q4_TYPES(X)
#undef X
            default: return fail("attention output weights of a type the engine doesn't read");
        }
        go("k_quant", k_quant, dim3(qblocks(W, og * ol)), dim3(128), 0, (const float *) d4_oa, og * ol, og * ol, d4_oaq, og * ol / 32, (const Step *) cur);
        if (tr && !products({{L.wo, wseg(L.wo, WE_STORE, trace_ptr(tr, tp), E)}}, d4_oaq, og * ol / 32, og * ol, W, "trace")) return false;
        ++tp;
        return products({{L.wo, wseg(L.wo, WE_INJECT, nullptr, 0)}}, d4_oaq, og * ol / 32, og * ol, W, "attention out");
    }

    bool d4_shapes() {
        auto bad = [&](const std::string & w) { return fail("DeepSeek V4: " + w); };
        auto is = [&](const Mat & w, int64_t k, int64_t r) { return w.data && w.ne0 == k && w.ne1 >= r && (qtype_ok(w.type) || ftype_ok(w.type)) && (ftype_ok(w.type) || k % blk_of(w.type) == 0); };
        auto ex = [&](const Mat & w, int64_t k, int64_t r) { return w.data && w.ne0 == k && w.ne1 >= r && ex_type_ok(w.type) && k % blk_of(w.type) == 0; };   // (experts: IQ1 to IQ3 too)
        auto mix = [&](const Mixer & x, int rows) { return x.norm && x.down.data && x.down.ne0 == (int64_t) HC * E && x.down.ne1 >= rows && x.hc_base && x.hc_scale; };
        if (family) return bad("standalone mode only");
        if (HC != d4::kHC || E % 256 || E > 4096 || nkv != 1 || hd != d4::kHD || m.n_rot != d4::kRot || nh < d4::kG || nh % d4::kG) return bad("heads or streams of an unexpected size");
        if (m.q_lora < 32 || m.q_lora % 32 || m.d4_og < 1 || nh * hd % m.d4_og || nh * hd / m.d4_og % 32 || m.d4_ol < 32 || m.d4_ol % 32 || m.n_swa < 1) return bad("attention of an unexpected size");
        if (m.n_expert < 1 || m.n_expert > kExpertsMax || m.n_expert_used < 1 || m.n_expert_used > kTopkMax || m.n_ff_exp < 32 || m.n_ff_exp % 32 || m.n_ff_shexp < 32 || m.n_ff_shexp % 32) return bad("unexpected expert sizes");
        if (!mix(m.out, HC) || !is(m.head, E, m.n_vocab)) return bad("the last mixer or the output head is missing or of an unexpected shape");
        for (const Layer & L : m.layers) {
            const D4Layer & D = L.d4;
            const int R = D.ratio, wid = (R == 4 ? 2 : 1) * hd;
            if (!mix(L.mix_attn, d4::kRows) || !mix(L.mix_ffn, d4::kRows)) return bad("a stream mixer is missing or of an unexpected shape");
            if (!is(D.q_a, E, m.q_lora) || !D.q_a_norm || !is(L.wq, m.q_lora, (int64_t) nh * hd) || !is(D.kv, E, hd) || !D.kv_norm || !qtype_ok(D.o_a.type) || !is(D.o_a, nh * hd / m.d4_og, (int64_t) m.d4_og * m.d4_ol) ||
                !is(L.wo, (int64_t) m.d4_og * m.d4_ol, E) || !D.sinks || !D.win || D.ring < m.n_swa + WMAX) return bad("an attention tensor is missing or of an unexpected shape");
            if (R != 0 && R != 4 && R != 128) return bad("compressed entries of " + std::to_string(R) + " tokens");
            if (R && (!is(D.c_kv, E, wid) || !is(D.c_gate, E, wid) || !D.c_ape.data || !D.c_norm || !D.ce || !D.keep[0] || !D.keep[1] || D.rr < (R == 4 ? 8 : R) + WMAX)) return bad("a compressor's tensor is missing or of an unexpected shape");
            if (R == 4 && (m.qsa_heads < 16 || m.qsa_heads > d4::kIHeads || m.qsa_heads % 16 || m.qsa_dim != d4::kID || m.qsa_budget < 1 || !is(D.i_q_b, m.q_lora, (int64_t) m.qsa_heads * m.qsa_dim) ||
                !is(D.i_proj, E, m.qsa_heads) || !is(D.ic_kv, E, 2 * m.qsa_dim) || !is(D.ic_gate, E, 2 * m.qsa_dim) || !D.ic_ape.data || !D.ic_norm || !D.ie || !D.keep[2] || !D.keep[3])) return bad("the indexer is missing or of an unexpected shape");
            if (!is(L.router, E, m.n_expert) || !ftype_ok(L.router.type) || !is(L.gate_s, E, m.n_ff_shexp) || !is(L.up_s, E, m.n_ff_shexp) || !is(L.down_s, m.n_ff_shexp, E) || L.gate_s.type != L.up_s.type) return bad("the router or the shared expert is missing or of an unexpected shape");
            if (L.slot_of) {
                for (int e = 0; e < m.n_expert; ++e) if (L.slot_of[e] >= (int) L.down.ne2) return bad("a VRAM slot past the slot array");
                if (L.down.ne2 < 1) continue;               // (none of them in VRAM)
            }
            const Mat & gx = L.gate_up.data ? L.gate_up : L.gate;
            if (!ex(gx, E, L.gate_up.data ? 2 * m.n_ff_exp : m.n_ff_exp) || !ex(L.down, m.n_ff_exp, E) || (!L.gate_up.data && (!ex(L.up, E, m.n_ff_exp) || L.up.type != L.gate.type))) return bad("experts of an unexpected shape or type");
        }
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < d4::kRot / 2; ++i) {
                double f = std::pow((double) (k ? m.rope_base_swa : m.rope_base), -2.0 * i / d4::kRot);
                if (k && i < (int) m.rope_ff.size() && m.rope_ff[(size_t) i] > 0) f /= (double) m.rope_ff[(size_t) i];
                d4_rope[k].inv[i] = (float) f;
            }
        return true;
    }
