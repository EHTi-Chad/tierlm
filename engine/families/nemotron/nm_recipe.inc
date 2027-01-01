    // Nemotron 3.5 inside Qwen4's engine (q4x_engine.cu includes this in its Impl class; Model::nm). One stream X [c][E]; every block is one thing behind one norm, added back:
    // a Mamba-2 mixer (nm_kernels.cuh), attention without positions, or NemoChonk's latent experts on the block's one norm. The norm of the next block is made as X is written.
    NmCommit * nm_tab = nullptr;
    NcNormJob nm_read(int li) { return nc_read(nc_one, li < m.n_layer ? m.layers[(size_t) li].nc.attn_norm : m.nc_out_norm, h, hq); }
    NmArgs nm_args(int li) {
        const int g = gdn_index[li];
        const Layer & L = m.layers[(size_t) li];
        NmArgs a;
        std::memset(&a, 0, sizeof a);
        a.state = L.ssm_state; a.raw = proj[g]; a.raw_stride = CD + S * Hv; a.z = proj[g] + CD; a.z_stride = a.raw_stride; a.dt = bab[g]; a.dt_stride = 2 * Hv;
        a.conv_w = L.conv_w; a.conv_b = L.nc.conv_b; a.conv_state = L.conv_state; a.conv_next = L.conv_state; a.cv = dcv[g]; a.cv_stride = CD; a.dt_b = L.dt; a.A = L.a; a.D = L.nc.ssm_d;
        a.w = L.ssm_norm; a.o = dno; a.o_stride = S * Hv; a.oq = oq; a.oq_stride = oq_cols(); a.cnt = dncnt; a.H = Hv; a.G = m.nm_groups; a.kc = m.ssm_conv; a.eps = m.rms_eps; a.n_dev = &cur->n;
        return a;
    }
    void nm_turn(int li, float * x, const float * a, const float * b, float * sum, float * ho, A8g * hqo, int W, const int * n_dev) {
        nm_turn(li + 1 < m.n_layer ? m.layers[(size_t) li + 1].nc.attn_norm : m.nc_out_norm, x, a, b, sum, ho, hqo, W, n_dev);
    }
    void nm_turn(const float * norm, float * x, const float * a, const float * b, float * sum, float * ho, A8g * hqo, int W, const int * n_dev) {
        const NmTurnArgs p{x, a, b, norm, sum, ho, hqo, E, m.rms_eps, n_dev};
        go("k_nm_turn", k_nm_turn, dim3((unsigned) W), dim3(1024), 0, p);
    }
    bool nm_mamba(int li, const Layer & L, int W, bool undo_mode) {
        const int g = gdn_index[li], DI = S * Hv, ps = CD + DI;
        const Mat & w = L.qkvz;                         // rows [z | x, B, C | dt]
        pmark(P_GDN_IN);
        if (!products({{w, wseg(w, WE_STORE, proj[g] + CD, ps, L.nc.in_scale, 0, DI)}, {w, wseg(w, WE_STORE, proj[g], ps, L.nc.in_scale, DI, CD)},
                       {w, wseg(w, WE_STORE, bab[g], 2 * Hv, L.nc.in_scale, DI + CD, Hv)}}, hq, E / 32, E, W, "Mamba in")) return false;
        pmark(P_GDN);
        const NmArgs a = nm_args(li);
        const dim3 gr((unsigned) Hv, (unsigned) (kNmHW / 32));
        if (Hv / m.nm_groups * kNmHW > 128 * kNmNorm) {        // (Ultra: groups of 2048)
            if (undo_mode) go("k_nm_mamba<0,16>", k_nm_mamba<false, 2 * kNmNorm>, gr, dim3(128), 0, a);
            else go("k_nm_mamba<1,16>", k_nm_mamba<true, 2 * kNmNorm>, gr, dim3(128), 0, a);
        } else if (undo_mode) go("k_nm_mamba<0>", k_nm_mamba<false>, gr, dim3(128), 0, a);
        else go("k_nm_mamba<1>", k_nm_mamba<true>, gr, dim3(128), 0, a);      // (the convolution's inputs too)
        pmark(P_GDN_OUT);
        return products({{L.ssm_out, wseg(L.ssm_out, WE_STORE, ya, E, L.nc.out_scale)}}, oq, oq_cols(), DI, W, "Mamba out");
    }
    // kv_only: the keys and values into the context memory, nothing more (the draft block catching up)
    bool nm_attention(const Layer & L, int W, bool kv_only = false) {
        pmark(P_ATT_IN);
        if (kv_only) { if (!products({{L.wk, wseg(L.wk, WE_STORE, kk, nkv * hd)}, {L.wv, wseg(L.wv, WE_STORE, vv, nkv * hd)}}, hq, E / 32, E, W, "attention in")) return false; }
        else if (!products({{L.wq, wseg(L.wq, WE_STORE, qg, nh * hd)}, {L.wk, wseg(L.wk, WE_STORE, kk, nkv * hd)}, {L.wv, wseg(L.wv, WE_STORE, vv, nkv * hd)}}, hq, E / 32, E, W, "attention in")) return false;
        pmark(P_ATT);
        AttnPrepArgs ap;                                // (only the rows into the context memory: the queries are used as they are)
        std::memset(&ap, 0, sizeof ap);
        ap.kk = kk; ap.kk_stride = nkv * hd; ap.vv = vv; ap.vv_stride = nkv * hd; ap.k_cache = (uint8_t *) L.k_cache; ap.v_cache = (uint8_t *) L.v_cache;
        ap.k_cell = (int64_t) L.k_row; ap.v_cell = (int64_t) L.v_row; ap.kv_type = m.kv_type; ap.n_kv = nkv; ap.hd = hd; ap.base = 10000.0f; ap.eps = m.rms_eps; ap.pos = cur->pos; ap.n_dev = &cur->n;
        go("k_attn_prep", k_attn_prep, dim3((unsigned) nkv, (unsigned) W), dim3(hd), 0, ap);
        if (kv_only) return err.empty();
        AttArgs at;
        std::memset(&at, 0, sizeof at);
        at.q = qg; at.q_stride = nh * hd; at.k_cache = ap.k_cache; at.v_cache = ap.v_cache; at.k_cell = ap.k_cell; at.v_cell = ap.v_cell; at.part_o = part_o; at.part_m = part_m; at.part_l = part_l;
        at.n_head = nh; at.n_kv = nkv; at.scale = 1.0f / std::sqrt((float) hd); at.R = 1; at.pos = cur->pos; at.n_dev = &cur->n; at.split = att_split; at.min_chunk = att_split != kAttSplit ? 64 : 0;
        switch (m.kv_type) {
#define X(KV, NM) case KV: if (nh / nkv > kAttGMax) go("k_attn<128," NM ",32>", k_attn<128, KV, 2 * kAttGMax>, dim3(nkv, att_split, W), dim3(256), 0, at); \
                           else go("k_attn<128," NM ">", k_attn<128, KV>, dim3(nkv, att_split, W), dim3(256), 0, at); break;
            KV_TYPES(X)
#undef X
            default: return fail("a context memory of a type the engine doesn't have");
        }
        AttCombArgs cp;
        std::memset(&cp, 0, sizeof cp);
        cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.oq = oq; cp.oq_stride = oq_cols(); cp.n_head = nh; cp.hd = hd; cp.n_dev = &cur->n; cp.split = att_split;
        go("k_attn_comb", k_attn_comb, dim3(nh, W), dim3(hd), 0, cp);
        pmark(P_ATT_OUT);
        return products({{L.wo, wseg(L.wo, WE_STORE, ya, E)}}, oq, oq_cols(), nh * hd, W, "attention out");
    }
    bool nm_layer(int li, const Layer & L, int W, const TraceDst * tr, int & tp, bool undo_mode) {
        NcNormJob j[1];
        pmark(P_MIXA);
        if (li == 0) { j[0] = nm_read(0); nc_norm(j, 1, E, m.rms_eps, false, W); }
        const bool ex = L.nc.ffn == 'E';
        if (ex ? !nc_experts(li, L, W) : L.kind == DELTANET ? !nm_mamba(li, L, W, undo_mode) : !nm_attention(L, W)) return false;
        pmark(P_MIXF);
        if (E == 4096) nm_turn(li, X, ya, ex ? yb : nullptr, trace_ptr(tr, tp), h, hq, W, &cur->n);
        else { j[0] = nm_read(li + 1); nc_write(ya, ex ? yb : nullptr, nc_one, nc_one, trace_ptr(tr, tp), j, 1, W); }
        tp += 2;
        return err.empty();
    }
    // Super's draft block over W columns (mtp_body in q4x_engine.cu): x = eh_proj [rms(embedding) enorm ; rms(h) hnorm], attention behind attn_norm added to it, the latent
    // and shared experts behind ffn_norm added to that, then a norm (which the next guess reads too) and the model's head. catchup: the context memory's rows only.
    bool nm_mtp_body(int W, float * pick, bool catchup) {
        const MtpBlock & B = m.mtp;
        const Layer & L = B.layer;
        MtpInP ip;
        std::memset(&ip, 0, sizeof ip);
        ip.e = m_e; ip.h = m_h; ip.enorm = B.enorm; ip.hnorm = B.hnorm; ip.enq = m_enq; ip.hnq = m_hnq; ip.E = E; ip.HC = 1; ip.eps = m.rms_eps; ip.st = cur;
        go("k_mtp_in", k_mtp_in, dim3(2, W), dim3(256), 0, ip);
        Mat left = B.eh_proj, right = B.eh_proj;
        left.ne0 = right.ne0 = E;
        right.data = (const uint8_t *) B.eh_proj.data + row_bytes(B.eh_proj.type, E);
        if (!products({{left, wseg(left, WE_STORE, m_a, E)}}, m_enq, E / 32, E, W, "MTP input") || !products({{right, wseg(right, WE_STORE, X, E)}}, m_hnq, E / 32, E, W, "MTP input")) return false;
        go("k_add_copies", k_add_copies, dim3((E + 255) / 256, W), dim3(256), 0, X, (const float *) m_a, E, 1, (const Step *) cur);
        NcNormJob j[1] = {nc_read(nc_one, L.nc.attn_norm, h, hq)};
        nc_norm(j, 1, E, m.rms_eps, false, W);
        if (!nm_attention(L, W, catchup)) return false;
        if (catchup) return err.empty();
        auto turn = [&](const float * b, const float * norm) {
            if (E == 4096) nm_turn(norm, X, ya, b, nullptr, h, hq, W, &cur->n);
            else { j[0] = nc_read(nc_one, norm, h, hq); nc_write(ya, b, nc_one, nc_one, nullptr, j, 1, W); }
        };
        turn(nullptr, L.nc.ffn_norm);
        if (!nc_experts(m.n_layer, L, W)) return false;
        turn(yb, B.head_norm);
        copy(m_hout, h, (size_t) W * E * 4, D2D);
        const Mat & hd_ = B.own_head.data ? B.own_head : m.head;
        if (!products({{hd_, wseg(hd_, WE_STORE, m_logits, vstride, 1.0f, 0, m.n_vocab)}}, hq, E / 32, E, W, "MTP head")) return false;
        go("k_pick_last", k_pick_last, dim3(1), dim3(1024), 0, (const float *) m_logits, vstride, m.n_vocab, (int32_t *) pick, pick + 1, (const Step *) cur);
        return err.empty();
    }
    bool nm_commits() {
        if (n_gdn > 0) go("k_nm_commit", k_nm_commit, dim3((unsigned) Hv, (unsigned) (kNmHW / 32 + 1), (unsigned) n_gdn), dim3(128), 0, (const NmCommit *) nm_tab);
        return err.empty();
    }
    // every Mamba block's row of the commit table (built once the arena and the states are known)
    bool nm_commit_table() {
        std::vector<NmCommit> tab;
        for (int li = 0; li < m.n_layer; ++li) {
            if (gdn_index[li] < 0) continue;
            cur = d_step;
            NmCommit T{};
            T.g = nm_args(li); T.g.n_dev = &d_step->n_keep; T.conv_state = m.layers[(size_t) li].conv_state; T.cd = CD;
            tab.push_back(T);
        }
        void * t = nullptr;
        if (!r_alloc(&t, tab.size() * sizeof(NmCommit))) return fail("not enough VRAM for the commit table");
        extra_dev.push_back({t, tab.size() * sizeof(NmCommit)});
        r_copy(t, tab.data(), tab.size() * sizeof(NmCommit), H2D, stream);
        std::string e3;
        if (!r_sync(stream, e3)) return fail(e3);
        nm_tab = (NmCommit *) t;
        return true;
    }

    bool nm_shapes() {
        auto bad = [&](const std::string & w) { return fail("Nemotron: " + w); };
        auto is = [&](const Mat & w, int64_t k, int64_t r) { return w.data && w.ne0 == k && w.ne1 == r && (qtype_ok(w.type) || nc_type_ok(w.type) || ftype_ok(w.type)) && (ftype_ok(w.type) || k % blk_of(w.type) == 0); };
        if (family) return bad("standalone mode only");
        if (HC != 1 || E % 256 || E / 256 > 2 * kNcNormPer || m.latent % 256 || m.latent <= 0 || m.n_seq > 1) return bad("unexpected widths, or several conversations");
        if (S != kNmHW || m.nm_state != kNmS || m.nm_groups < 1 || Hv < 1 || Hv % m.nm_groups || Hv / m.nm_groups * kNmHW > 256 * kNmNorm || m.ssm_conv < 2 || m.ssm_conv > 8) return bad("a Mamba mixer of an unexpected size");
        if (hd != 128 || nkv < 1 || nh % nkv || nh / nkv > 2 * kAttGMax) return bad("unexpected attention heads");
        if (E > 256 * kNcNormPer && m.n_expert_used <= kTopkMax) return bad("a wide model with few experts a token");   // (its router kernel isn't made)
        if (m.n_expert < 1 || m.n_expert > kExpertsMax || m.n_expert_used < 1 || m.n_expert_used > kTopkWide) return bad("more experts, or more a token, than the kernels take");
        if (!m.nc_out_norm || !m.head.data || m.head.ne0 != E || m.head.ne1 < m.n_vocab || !(qtype_ok(m.head.type) || ftype_ok(m.head.type))) return bad("the output norm or head isn't as expected");
        if (m.tok_embd.data && !(qtype_ok(m.tok_embd.type) || ftype_ok(m.tok_embd.type))) return bad("an embedding type the engine can't read");
        const int DI = S * Hv;
        if (m.mtp.on) {                                 // Super's draft block: all of it on the card
            const MtpBlock & B = m.mtp;
            const Layer & L = B.layer;
            const NcLayer & N = L.nc;
            if (!is(B.eh_proj, 2 * E, E) || !B.enorm || !B.hnorm || !B.head_norm || (B.own_head.data && !is(B.own_head, E, m.n_vocab)) || L.slot_of || !N.attn_norm || !N.ffn_norm || !is(L.wq, E, nh * hd) || !is(L.wk, E, nkv * hd) ||
                !is(L.wv, E, nkv * hd) || !is(L.wo, nh * hd, E) || !L.k_cache || !L.v_cache || !is(L.router, E, N.ne) || L.router.type != T_F32 || !is(N.lat_down, E, m.latent) || !is(N.lat_up, m.latent, E) || !is(L.up_s, E, L.up_s.ne1) ||
                !is(L.down_s, L.up_s.ne1, E) || L.up_s.ne1 % 32 || L.up_s.ne1 > m.n_ff_shexp || N.ne < 1 || N.ne > m.n_expert || N.ff < 32 || N.ff % 32 || N.ff > m.n_ff_exp || !nc_type_ok(L.up.type) || !nc_type_ok(L.down.type) ||
                N.ff % blk_of(L.down.type) || L.up.ne0 != m.latent || L.up.ne1 != N.ff || L.down.ne1 != m.latent || L.up.ne2 < N.ne || L.down.ne2 < N.ne) return bad("a draft block of an unexpected shape");
        }
        for (const Layer & L : m.layers) {
            const NcLayer & N = L.nc;
            if (!N.attn_norm) return bad("a norm is missing");
            if (N.ffn == 'E') {
                const int F = N.ff, NE = N.ne;
                if (F < 32 || F % 32 || F > m.n_ff_exp || NE < 1 || NE > m.n_expert) return bad("experts of an unexpected size");
                if (!is(L.router, E, NE) || L.router.type != T_F32 || !is(N.lat_down, E, m.latent) || !is(N.lat_up, m.latent, E) || !is(L.up_s, E, L.up_s.ne1) || !is(L.down_s, L.up_s.ne1, E) || L.up_s.ne1 % 32 || L.up_s.ne1 > m.n_ff_shexp)
                    return bad("the router, the way in or out, or the shared expert is missing or of an unexpected shape");
                if (!nc_type_ok(L.up.type) || !nc_type_ok(L.down.type) || F % blk_of(L.down.type)) return bad(std::string("expert weights of type ") + qtype_info(L.up.type).name + " / " + qtype_info(L.down.type).name + " aren't read by the engine");
                if (L.slot_of) for (int e = 0; e < NE; ++e) if (L.slot_of[e] >= (int) std::max<int64_t>(L.down.ne2, 0)) return bad("a VRAM slot past the slot array");
            } else if (L.kind == DELTANET) {
                if (!is(L.qkvz, E, 2 * DI + 2 * m.nm_groups * kNmS + Hv) || !is(L.ssm_out, DI, E) || !L.conv_w || !L.dt || !L.a || !N.ssm_d || !L.ssm_norm || !L.conv_state || !L.ssm_state) return bad("a Mamba tensor is missing or of an unexpected shape");
            } else if (!is(L.wq, E, nh * hd) || !is(L.wk, E, nkv * hd) || !is(L.wv, E, nkv * hd) || !is(L.wo, nh * hd, E) || !L.k_cache || !L.v_cache) return bad("an attention tensor is missing or of an unexpected shape");
        }
        return true;
    }
