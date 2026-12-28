    // Inkling 2 inside Qwen4's engine (q4x_engine.cu includes this in its Impl class; Model::ink). The stream is a chain of buffers: a block of
    // layers (ink_block of them) starts its own, and the finished ones stay to be read by every later layer (attention over the depth), so nothing is
    // copied. Layers ink_lo .. ink_hi - 1 run ink_passes times, each pass from the same start with context memory and convolution inputs of its
    // own; what one pass found reaches the next as messages through gates. No state to undo: see kInkRing in ink_kernels.cuh.
    std::vector<float *> ink_b;                                 // the stream's buffers [W][E]
    float * ink_h[3] = {}, * ink_c[3] = {}, * ink_g[3] = {}, * ink_m[4] = {}, * ink_ci[3] = {}, * ink_mi[4] = {};
    A8g * ink_hq[3] = {};
    float * ink_raw = nullptr, * ink_bias = nullptr, * ink_d = nullptr, * ink_y = nullptr;
    // a prompt's piece (ink_prefill.inc): its columns (0: a reply's window), their positions, and a copy of the rings to read from
    int ink_n = 0;
    const int * ink_pos = nullptr;
    float * ink_rin = nullptr;
    const float * ink_ring_in(float * ring, int cols) {         // (cols: the channels a launch reads)
        if (!ink_n) return ring;
        copy(ink_rin, ring, ((size_t) (kInkRing - 1) * ink_ch() + cols) * 4, D2D);
        return ink_rin;
    }
    int ink_ch() const { return 2 * nkv * hd + 2 * E; }         // a visit's convolution inputs: k, v, attention out, experts out
    int ink_rs() const { return 2 * nh * hd + nh * m.ink_rd + nh + 2 * nkv * hd + 2 * nkv * m.ink_conv; }
    unsigned ink_nt() const { return E % 1024 == 0 ? 1024u : 768u; }
    int pick_rows() const { return m.n_layer + (m.ink ? (m.ink_passes - 1) * (m.ink_hi - m.ink_lo) : 0); }
    size_t ink_bufs() const { return (size_t) ((m.n_layer + (m.ink_hi - m.ink_lo)) / m.ink_block + 6); }

    struct InkOut { const float * y = nullptr, * conv = nullptr; float * ring = nullptr; };        // a part's output not yet in the stream
    struct InkMix { const float * q, * w; float * h; A8g * hq; float * inv; };
    bool ink_turn(const InkOut & o_, const float * x, float * out, const std::vector<const float *> & bl, const std::vector<InkMix> & mx, int W) {
        InkTurnArgs a;
        std::memset(&a, 0, sizeof a);
        if ((int) bl.size() + 1 > kInkVec || (int) mx.size() > kInkQ) return fail("Inkling 2: more blocks than the kernel mixes");
        a.y = o_.y; a.conv = o_.conv; a.ring = o_.ring; a.ring_stride = ink_ch(); a.K = m.ink_conv; a.x = x; a.out = out; a.nb = (int) bl.size(); a.nq = (int) mx.size();
        for (size_t i = 0; i < bl.size(); ++i) a.b[i] = bl[i];
        for (size_t i = 0; i < mx.size(); ++i) { a.q[i] = mx[i].q; a.w[i] = mx[i].w; a.h[i] = mx[i].h; a.hq[i] = mx[i].hq; a.inv[i] = mx[i].inv; }
        a.E = E; a.eps = m.rms_eps; a.pos = ink_n ? ink_pos : cur->pos; a.n_dev = &cur->n; a.n = ink_n;
        if (o_.y) a.ring_in = ink_ring_in(o_.ring, E);
        go("k_ink_turn", k_ink_turn, dim3((unsigned) W), dim3(ink_nt()), 0, a);
        return err.empty();
    }
    struct InkNorm { const float * x, * w; float * h; A8g * hq; };
    void ink_norm(const std::vector<InkNorm> & s, int W) {
        InkNormArgs a;
        std::memset(&a, 0, sizeof a);
        for (size_t i = 0; i < s.size(); ++i) { a.x[i] = s[i].x; a.w[i] = s[i].w; a.h[i] = s[i].h; a.hq[i] = s[i].hq; }
        a.E = E; a.eps = m.rms_eps; a.n_dev = &cur->n; a.n = ink_n;
        go("k_ink_norm", k_ink_norm, dim3((unsigned) s.size(), (unsigned) W), dim3(ink_nt()), 0, a);
    }
    // gates first .. first + n - 1 (q, k, v, experts) of a later pass: ink_c[one ? 0 : i] with the messages into ink_g[i]
    bool ink_gates(const InkLayer & I, int first, int n, bool one, int W) {
        InkGateArgs a;
        std::memset(&a, 0, sizeof a);
        for (int i = 0; i < n; ++i) {
            const int s = first + i, c = one ? 0 : i;
            a.down[i] = (const uint8_t *) I.down[s].data; a.gain[i] = (const uint8_t *) I.gain[s].data; a.forget[i] = (const uint8_t *) I.forget[s].data;
            a.cur[i] = ink_c[c]; a.ic[i] = ink_ci[c]; a.msg[i] = ink_m[s]; a.im[i] = ink_mi[s]; a.out[i] = ink_g[i];
        }
        a.d = ink_d; a.E = E; a.n_dev = &cur->n; a.n = ink_n;
        const dim3 g1((unsigned) n, kInkRank / 2, (unsigned) ((W + 15) / 16)), g2((unsigned) n, (unsigned) (E / 256), (unsigned) W);
        switch (I.down[0].type) {
#define X(T) case T: go("k_ink_down<" #T ">", k_ink_down<T>, g1, dim3(256), 0, a); go("k_ink_gate<" #T ">", k_ink_gate<T>, g2, dim3(256), 0, a); break;
            X(T_BF16) X(T_F16) X(T_F32)
#undef X
            default: return fail("Inkling 2: loop gates of an unexpected type");
        }
        return err.empty();
    }
    // apart: k and v have inputs of their own (ink_h[1], ink_h[2]); else all read ink_h[0]. Into ink_y, before attn_post_conv
    bool ink_attention(const Layer & L, int pass, bool apart, int W) {
        const InkLayer & I = L.ink;
        const int rs = ink_rs(), QS = nh * hd, KS = nkv * hd, K = m.ink_conv;
        float * const q = ink_raw, * const gt = q + QS, * const rel = gt + QS, * const sk = rel + nh * m.ink_rd, * const k = sk + nh, * const v = k + KS, * const dk = v + KS, * const dv = dk + nkv * K;
        pmark(P_ATT_IN);
        std::vector<Prod> a = {{L.wq, wseg(L.wq, WE_STORE, q, rs)}, {I.gate, wseg(I.gate, WE_STORE, gt, rs)}, {I.rel, wseg(I.rel, WE_STORE, rel, rs)}, {I.sink, wseg(I.sink, WE_STORE, sk, rs)}};
        std::vector<Prod> b = {{L.wk, wseg(L.wk, WE_STORE, k, rs)}}, c = {{L.wv, wseg(L.wv, WE_STORE, v, rs)}};
        if (I.full) { b.push_back({I.kcp, wseg(I.kcp, WE_STORE, dk, rs)}); c.push_back({I.vcp, wseg(I.vcp, WE_STORE, dv, rs)}); }
        if (!apart) { a.insert(a.end(), b.begin(), b.end()); a.insert(a.end(), c.begin(), c.end()); }
        if (!products(a, ink_hq[0], E / 32, E, W, "attention in", 1, nullptr, ink_h[0], E)) return false;
        if (apart && (!products(b, ink_hq[1], E / 32, E, W, "attention in", 1, nullptr, ink_h[1], E) || !products(c, ink_hq[2], E / 32, E, W, "attention in", 1, nullptr, ink_h[2], E))) return false;
        pmark(P_ATT);
        InkPrepArgs p;
        std::memset(&p, 0, sizeof p);
        p.q = q; p.rel = rel; p.k = k; p.v = v; p.dk = I.full ? dk : nullptr; p.dv = I.full ? dv : nullptr; p.stride = rs; p.qclip = I.qclip; p.relclip = I.relclip; p.table = I.relb;
        p.kconv = I.kconv; p.vconv = I.vconv; p.ring = I.st[(size_t) pass]; p.ring_in = p.ring; p.ring_stride = ink_ch(); p.K = K;
        p.k_cache = (uint8_t *) I.kc[(size_t) pass]; p.v_cache = (uint8_t *) I.vc[(size_t) pass]; p.k_cell = (int64_t) L.k_row; p.v_cell = (int64_t) L.v_row; p.kv_type = m.kv_type; p.kv_ring = I.ring;
        p.qbuf = qbuf; p.bias = ink_bias; p.n_head = nh; p.n_kv = nkv; p.hd = hd; p.rd = m.ink_rd; p.ext = I.full ? m.ink_ext : m.n_swa;
        p.qk_clip = m.ink_qk; p.rel_clip = m.ink_rclip; p.eps = m.rms_eps; p.pos = cur->pos; p.n_dev = &cur->n;
        go("k_ink_prep", k_ink_prep, dim3((unsigned) (nh + 2 * nkv), (unsigned) W), dim3(hd), 0, p);
        InkAttArgs t;
        std::memset(&t, 0, sizeof t);
        t.q = qbuf; t.bias = ink_bias; t.ext = p.ext; t.k_cache = p.k_cache; t.v_cache = p.v_cache; t.k_cell = p.k_cell; t.v_cell = p.v_cell; t.part_o = part_o; t.part_m = part_m; t.part_l = part_l;
        t.n_head = nh; t.n_kv = nkv; t.split = att_split; t.min_chunk = att_split != kAttSplit ? 64 : 0; t.window = I.full ? 0 : m.n_swa; t.kv_ring = I.ring;
        t.scale = 1.0f / std::sqrt((float) hd); t.floor_ = m.ink_floor; t.alpha = I.full ? m.ink_alpha : 0.0f; t.pos = cur->pos; t.n_dev = &cur->n;
        switch (m.kv_type) {
#define X(KV, NM) case KV: go("k_ink_attn<128," NM ">", k_ink_attn<128, KV>, dim3(nkv, att_split, W), dim3(256), 0, t); break;
            KV_TYPES(X)
#undef X
            default: return fail("a context memory of a type the engine doesn't have");
        }
        InkCombArgs cb;
        std::memset(&cb, 0, sizeof cb);
        cb.part_o = part_o; cb.part_m = part_m; cb.part_l = part_l; cb.sink = sk; cb.gate = gt; cb.stride = rs; cb.oq = oq; cb.oq_stride = oq_cols(); cb.n_head = nh; cb.hd = hd; cb.split = att_split; cb.n_dev = &cur->n;
        go("k_ink_comb", k_ink_comb, dim3(nh, W), dim3(hd), 0, cb);
        pmark(P_ATT_OUT);
        return products({{L.wo, wseg(L.wo, WE_STORE, ink_y, E)}}, oq, oq_cols(), QS, W, "attention out");
    }
    // the experts on h / hq into yex, before ffn_post_conv
    bool ink_experts(int li, int pass, const Layer & L, int W) {
        const int F = m.n_ff_exp, NU = m.n_expert_used;
        pmark(P_ROUTER);
        RouterArgs ra;
        std::memset(&ra, 0, sizeof ra);
        ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1; ra.h = h; ra.h_stride = E; ra.hq = hq; ra.hq_stride = E / 32; ra.ne = m.n_expert; ra.k = E; ra.topk = NU;
        ra.mode = RT_SIGMOID; ra.bias = L.router_bias; ra.renorm = 1; ra.wscale = m.expert_scale; ra.logits = rlog; ra.cnt = rcnt; ra.sel = sel; ra.wsel = wsel; ra.n_dev = &cur->n;
        const int rxi = li < (int) ramx_of.size() ? ramx_of[(size_t) li] : -1;
        if (rxi < 0) ra.plan = eplan;
        if (rxi >= 0 && hot_on()) {                     // (guesses by the model itself: Engine::hot_only)
            ra.slot_of = ramx[(size_t) rxi].slot_of; ra.hot = &cur->hot;
            go("k_router_x<T_F32,16,HOT>", k_router_x<T_F32, 16, false, kTopkMax, true>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra);
        } else
        go("k_router_x<T_F32,16>", k_router_x<T_F32, 16>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra);
        const int row = pass == 0 ? li : m.n_layer + (pass - 1) * (m.ink_hi - m.ink_lo) + li - m.ink_lo;
        if (picks) copy(picks + (size_t) row * WMAX * NU, sel, (size_t) W * NU * 4, D2D);
        pmark(P_EXPERTS);
        MbxPostArgs mp; MbxCombArgs ca;
        std::memset(&mp, 0, sizeof mp); std::memset(&ca, 0, sizeof ca);
        if (rxi >= 0) {                                 // (a layer of the loop posts once a pass: the mailbox counts its posts)
            const Ramx & rx = ramx[(size_t) rxi];
            mp.sel = sel; mp.wsel = wsel; mp.topk = NU; mp.nmax = W; mp.n_expert = m.n_expert; mp.slot_of = rx.slot_of;
            mp.x = h; mp.x_stride = E; mp.x_dim = E; mp.sel_v = r_selv; mp.where = r_where; mp.st = rx.st; mp.n_dev = &cur->n;
            mbx_bind_arrays(*(const Mailbox *) rx.host, rx.dev, &mp, &ca);
            go("k_mbx_post", k_mbx_post<256>, dim3((unsigned) mbx_post_blocks(W, E)), dim3(256), 0, mp);
        }
        if (rxi < 0 || ramx[(size_t) rxi].cap > 0) {
            ExpGuArgs ep;
            std::memset(&ep, 0, sizeof ep);
            const Mat & gm = L.gate_up.data ? L.gate_up : L.gate;
            ep.g = (const uint8_t *) gm.data; ep.g_row_bytes = (int64_t) gm.nb1; ep.g_exp_bytes = (int64_t) gm.nb2;
            if (L.gate_up.data) { ep.u = ep.g + (size_t) F * gm.nb1; ep.u_row_bytes = ep.g_row_bytes; ep.u_exp_bytes = ep.g_exp_bytes; ep.sc_g = ep.sc_u = L.sc_gu; }
            else { ep.u = (const uint8_t *) L.up.data; ep.u_row_bytes = (int64_t) L.up.nb1; ep.u_exp_bytes = (int64_t) L.up.nb2; ep.sc_g = L.sc_gate; ep.sc_u = L.sc_up; }
            ep.F = F; ep.K = E; ep.topk = NU; ep.nmax = W; ep.sel = rxi >= 0 ? r_selv : sel; ep.x = hq; ep.x_stride = E / 32; ep.act = actq; ep.n_dev = &cur->n; ep.plan = rxi >= 0 ? nullptr : eplan;
            ep.clamp = m.situ_b; ep.clamp_s = m.situ_lb;
            const unsigned slots = (unsigned) (W * NU);
            switch (gm.type) {
#define X(T) case T: go("k_ink_gate_up<" #T ">", k_ink_gate_up<T>, dim3((unsigned) (F / 32), slots), dim3(256), wgemv_smem(T), ep); break;
                Q4_TYPES(X) X(T_BF16)
#undef X
                default: return fail(std::string("expert weights of type ") + qtype_info(gm.type).name);
            }
            ExpDownArgs dp;
            std::memset(&dp, 0, sizeof dp);
            dp.d = (const uint8_t *) L.down.data; dp.row_bytes = (int64_t) L.down.nb1; dp.exp_bytes = (int64_t) L.down.nb2; dp.sc = L.sc_down;
            dp.E = E; dp.F = F; dp.topk = NU; dp.nmax = W; dp.sel = ep.sel; dp.wsel = wsel; dp.act = actq; dp.yd = yd; dp.cnt = ecnt; dp.n_dev = &cur->n; dp.plan = ep.plan;
            dp.y = yex; dp.y_stride = E; dp.no_combine = rxi >= 0 ? 1 : 0;
            switch (L.down.type) {
#define X(T) case T: go("k_exp_down<" #T ">", k_exp_down<T>, dim3((unsigned) (E / 32), slots), dim3(128), wgemv_smem(T), dp); break;
                Q4_TYPES(X) X(T_BF16)
#undef X
                default: return fail(std::string("expert weights of type ") + qtype_info(L.down.type).name);
            }
        }
        if (rxi >= 0) {
            ca.where = r_where; ca.st = mp.st; ca.timeout = r_timeout; ca.wsel = wsel; ca.yd = yd; ca.E = E; ca.topk = NU; ca.nmax = W; ca.n_dev = &cur->n; ca.y = yex; ca.y_stride = E;
            go("k_mbx_combine", k_mbx_combine<128>, dim3((unsigned) (E / 32)), dim3(128), 0, ca);
        }
        return err.empty();
    }
    // every layer, from the embedding in X to the last norm in h / hq
    bool ink_body(int W) {
        using Vecs = std::vector<const float *>;
        Vecs blocks, before, bank;                      // the stream's finished parts; those before the loop; the last pass's own
        const float * pre = nullptr, * last = nullptr;  // the loop's start; the last pass's end
        float * x = ink_b[0];
        InkOut y;
        auto fresh = [&]() -> float * {
            for (float * b : ink_b) {
                bool used = b == x || b == pre || b == last;
                for (const Vecs * v : {&blocks, &before, &bank}) for (const float * p : *v) used = used || p == b;
                if (!used) return b;
            }
            fail("Inkling 2: no stream buffer left");
            return ink_b[0];
        };
        auto visit = [&](int li, int pass) -> bool {
            const Layer & L = m.layers[(size_t) li];
            const InkLayer & I = L.ink;
            const bool later = pass > 0;
            pmark(P_MIXA);
            if (li == m.ink_lo && m.ink_passes > 1) {
                if (later) {                            // the pass before ends; this one starts where that one did
                    if (!ink_turn(y, x, x, {}, {}, W)) return false;
                    y = InkOut{};
                    bank.assign(blocks.begin() + (long) before.size() + 1, blocks.end());
                    last = x; x = const_cast<float *>(pre); blocks = before;
                } else { pre = x; before = blocks; }
            }
            const int nq = I.full ? 3 : 1;
            if (li == 0) {
                std::vector<InkNorm> s;
                for (int j = 0; j < nq; ++j) s.push_back({x, I.norm[j], ink_h[j], ink_hq[j]});
                ink_norm(s, W);
            } else {
                std::vector<InkMix> mx;
                for (int j = 0; j < nq; ++j) mx.push_back(later ? InkMix{I.ares + (size_t) j * E, nullptr, ink_c[j], nullptr, ink_ci[j]} : InkMix{I.ares + (size_t) j * E, I.norm[j], ink_h[j], ink_hq[j], nullptr});
                if (!ink_turn(y, x, x, blocks, mx, W)) return false;
            }
            y = InkOut{};
            if (later) {
                std::vector<InkMix> mx;
                for (int j = 0; j < 4; ++j) mx.push_back({I.msgq[j], nullptr, ink_m[j], nullptr, ink_mi[j]});
                if (!ink_turn(InkOut{}, last, nullptr, bank, mx, W) || !ink_gates(I, 0, 3, !I.full, W)) return false;
                ink_norm({{ink_g[0], I.norm[0], ink_h[0], ink_hq[0]}, {ink_g[1], I.norm[1], ink_h[1], ink_hq[1]}, {ink_g[2], I.norm[2], ink_h[2], ink_hq[2]}}, W);
            }
            if (!ink_attention(L, pass, later || I.full, W)) return false;
            pmark(P_MIXF);
            const float * add = x;
            if (li % m.ink_block == 0) { blocks.push_back(x); add = nullptr; x = fresh(); }
            float * const ring = I.st[(size_t) pass] + 2 * nkv * hd;
            const InkOut a{ink_y, I.aconv, ring};
            if (!ink_turn(a, add, x, blocks, {later ? InkMix{I.fres, nullptr, ink_c[0], nullptr, ink_ci[0]} : InkMix{I.fres, I.ffn_norm, h, hq, nullptr}}, W)) return false;
            if (later) {
                if (!ink_gates(I, 3, 1, true, W)) return false;
                ink_norm({{ink_g[0], I.ffn_norm, h, hq}}, W);
            }
            y = InkOut{yex, I.fconv, ring + E};
            return ink_experts(li, pass, L, W);
        };
        ink_norm({{X, m.ink_tok_norm, x, nullptr}}, W);
        for (int li = 0; li < m.ink_lo; ++li) if (!visit(li, 0)) return false;
        for (int p = 0; p < m.ink_passes; ++p) for (int li = m.ink_lo; li < m.ink_hi; ++li) if (!visit(li, p)) return false;
        bank.clear(); last = pre = nullptr; before.clear();
        for (int li = m.ink_hi; li < m.n_layer; ++li) if (!visit(li, 0)) return false;
        pmark(P_MIXO);
        std::vector<InkMix> end;
        if (!no_head) end.push_back({m.ink_out_q, m.out.norm, h, hq, nullptr});
        return ink_turn(y, x, x, blocks, end, W);
    }
    bool ink_shapes() {
        auto bad = [&](const std::string & w) { return fail("Inkling 2: " + w); };
        if (family || m.n_seq > 1) return bad("one conversation at a time only");
        if (HC != 1 || E <= 0 || E % 256 || E % (int) ink_nt() || E / (int) ink_nt() > kInkPer) return bad("an unexpected width");
        if (hd != 128 || nkv < 1 || nh % nkv || nh / nkv > kInkGMax || m.ink_rd < 1 || m.ink_rd > 32) return bad("unexpected attention heads");
        if (m.ink_conv < 1 || m.ink_conv + WMAX - 1 > kInkRing || m.ink_ext < 1 || m.n_swa < 1) return bad("a longer convolution than the engine keeps inputs for");
        if (m.ink_block < 1 || m.ink_passes < 1 || m.ink_lo < 0 || m.ink_hi < m.ink_lo || m.ink_hi > m.n_layer || (m.ink_passes > 1 && (m.ink_lo < 1 || m.ink_lo % m.ink_block))) return bad("an unexpected loop");
        if ((m.n_layer + m.ink_block - 1) / m.ink_block + 1 > kInkVec) return bad("more blocks of layers than the kernel mixes");
        if (m.n_expert < 1 || m.n_expert > kExpertsMax || m.n_expert_used < 1 || m.n_expert_used > kTopkMax || m.n_ff_exp <= 0 || m.n_ff_exp % 32) return bad("unexpected expert sizes");
        if (m.kv_type < KV_F16 || m.kv_type > KV_Q4_0) return bad("a context memory of a type the engine doesn't have");
        auto ok = [&](const Mat & w, int64_t k, int64_t rows, const char * what, bool any = true) {
            if (!w.data) return bad(std::string(what) + " is missing");
            if (!qtype_ok(w.type) && !(any ? ftype_ok(w.type) : w.type == T_BF16)) return bad(std::string(what) + ": weight type " + qtype_info(w.type).name + " isn't read by the engine");
            if (w.ne0 != k || w.ne1 < rows) return bad(std::string(what) + ": unexpected shape");
            if (!ftype_ok(w.type) && k % blk_of(w.type)) return bad(std::string(what) + ": width not whole blocks");
            return true;
        };
        if (!m.out.norm || !m.ink_tok_norm || !m.ink_out_q) return bad("a norm or the last query is missing");
        if (!ok(m.head, E, m.n_vocab, "the output head")) return false;
        if (m.tok_embd.data && !(qtype_ok(m.tok_embd.type) || ftype_ok(m.tok_embd.type))) return bad("an embedding type the engine can't read");
        for (int li = 0; li < m.n_layer; ++li) {
            const Layer & L = m.layers[(size_t) li];
            const InkLayer & I = L.ink;
            const int passes = li >= m.ink_lo && li < m.ink_hi ? m.ink_passes : 1;
            if ((int) I.kc.size() != passes || (int) I.vc.size() != passes || (int) I.st.size() != passes) return bad("a pass without its context memory");
            for (int p = 0; p < passes; ++p) if (!I.kc[(size_t) p] || !I.vc[(size_t) p] || !I.st[(size_t) p]) return bad("a pass without its context memory");
            if (!I.full && I.ring && I.ring < m.n_swa + WMAX - 1) return bad("a sliding window's ring too small");
            if ((int64_t) L.k_row < kv_row_bytes(m.kv_type, hd) * nkv || (int64_t) L.v_row < kv_row_bytes(m.kv_type, hd) * nkv) return bad("context memory rows narrower than the heads");
            if (!ok(L.wq, E, nh * hd, "attn_q") || !ok(L.wk, E, nkv * hd, "attn_k") || !ok(L.wv, E, nkv * hd, "attn_v") || !ok(L.wo, nh * hd, E, "attn_output") || !ok(I.gate, E, nh * hd, "attn_gate") ||
                !ok(I.rel, E, nh * m.ink_rd, "attn_rel") || !ok(I.sink, E, nh, "attn_sink_proj")) return false;
            if (I.full && (!ok(I.kcp, E, nkv * m.ink_conv, "attn_k_conv_proj") || !ok(I.vcp, E, nkv * m.ink_conv, "attn_v_conv_proj"))) return false;
            if (!I.qclip || !I.relclip || !I.relb || !I.kconv || !I.vconv || !I.aconv || !I.fconv || !I.fres || !I.ffn_norm || (li && !I.ares)) return bad("a small tensor is missing");
            for (int j = 0; j < 3; ++j) if (!I.norm[j]) return bad("a norm is missing");
            if (passes > 1) {
                if (!I.msgq[0] || !I.msgq[1] || !I.msgq[2] || !I.msgq[3]) return bad("the loop's queries are missing");
                for (int j = 0; j < 4; ++j) {
                    const int t = I.down[j].type;
                    if (t != I.down[0].type || I.gain[j].type != t || I.forget[j].type != t || !ftype_ok(t) || I.down[j].ne0 != 2 * E || I.down[j].ne1 != kInkRank || I.gain[j].ne0 != kInkRank ||
                        I.gain[j].ne1 != E || I.forget[j].ne0 != kInkRank || I.forget[j].ne1 != E) return bad("a loop gate of an unexpected shape or type");
                }
            }
            if (L.router.type != T_F32 || L.router.ne0 != E || L.router.ne1 != m.n_expert || !L.router_bias) return bad("the router isn't as expected");
            if (L.slot_of) {
                for (int e = 0; e < m.n_expert; ++e) if (L.slot_of[e] >= (int) L.down.ne2) return bad("a VRAM slot past the slot array");
                if (L.down.ne2 < 1) continue;           // (none of them in VRAM)
            }
            const Mat & gm = L.gate_up.data ? L.gate_up : L.gate;
            if (!ok(gm, E, L.gate_up.data ? 2 * m.n_ff_exp : m.n_ff_exp, "the experts' gate", false) || !ok(L.down, m.n_ff_exp, E, "the experts' down", false)) return false;
            if (!L.gate_up.data && (!ok(L.up, E, m.n_ff_exp, "the experts' up", false) || L.up.type != gm.type)) return err.empty() ? bad("gate and up of different types") : false;
        }
        return true;
    }
