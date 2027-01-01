    // NemoChonk's layers on this engine (included inside q4x_engine.cu's class Impl; kernels: nc_kernels.cuh). The residual
    // is HC streams with fixed weights, X [c][HC E]. A layer: a mixer (GDP or sparse MQA) on a normed read of the streams,
    // written back; then nothing, a dense part, or latent experts. The experts (and their router) read the streams as they
    // were at the layer's start, their shared expert as they are after the mixer.
    int nc_ps() const { return CD + m.gdp_vdim * Hv + Hv * m.gdp_updates + Hv; }     // a GDP layer's raw products a token
    float * ya = nullptr, * yb = nullptr, * h2 = nullptr, * ffu = nullptr, * lat = nullptr, * moe = nullptr, * iwt = nullptr;
    A8g * h2q = nullptr, * lnq = nullptr, * ffq = nullptr, * latq = nullptr, * moeq = nullptr;
    GdpCommitLayer * nc_tab = nullptr;
    float * nc_one = nullptr;                       // ones: the MTP block's stream weights (it has one stream)

    void nc_norm(const NcNormJob * j, int nj, int width, float eps, bool ln, int W) {
        NcNormArgs a;
        std::memset(&a, 0, sizeof a);
        for (int i = 0; i < nj; ++i) a.j[i] = j[i];
        a.E = width; a.ln = ln ? 1 : 0; a.eps = eps; a.n_dev = &cur->n;
        const dim3 g((unsigned) nj, (unsigned) W);
        if (width > 256 * kNcNormPer) {                 // (Nemotron 3 Ultra: 8192)
            if (width > 512 * kNcNormPer || j[0].ns != 1) { fail("a norm wider than the kernels take"); return; }
            go("k_nc_norm<1,32>", k_nc_norm<1, 2 * kNcNormPer>, g, dim3(256), 0, a);
            return;
        }
        switch (j[0].ns) {
#define X(N) case N: go("k_nc_norm<" #N ">", k_nc_norm<N>, g, dim3(256), 0, a); break;
            X(1) X(2) X(3) X(4)
#undef X
            default: fail("NemoChonk: more streams than the kernels take");
        }
    }
    NcNormJob nc_read(const float * r, const float * w, float * out, A8g * q) {
        NcNormJob j;
        std::memset(&j, 0, sizeof j);
        j.x = X; j.xs = (int64_t) HC * E; j.ns = HC; j.r = r; j.w = w; j.out = out; j.os = E; j.q = q; j.qs = E / 32;
        return j;
    }
    // what layer li reads of the streams first: its mixer's input (h) and its experts' (h2); past the last layer: the head's
    int nc_reads(int li, NcNormJob * j) {
        if (li >= m.n_layer) { j[0] = nc_read(m.nc_head_read, m.nc_out_norm, h, hq); return 1; }
        const NcLayer & N = m.layers[(size_t) li].nc;
        j[0] = nc_read(N.ra, N.attn_norm, h, hq);
        if (N.ffn != 'E') return 1;
        j[1] = nc_read(N.rm, N.exp_norm, h2, h2q);
        return 2;
    }
    void nc_write(const float * a, const float * b, const float * w, const float * mix, float * sum, const NcNormJob * j, int nj, int W) {
        NcWriteArgs p;
        std::memset(&p, 0, sizeof p);
        p.X = X; p.E = E; p.ya = a; p.yb = b; p.ys = E; p.w = w; p.m = mix; p.sum = sum; p.sums = E; p.nj = nj; p.eps = m.rms_eps; p.n_dev = &cur->n;
        for (int i = 0; i < nj; ++i) p.j[i] = j[i];
        if (E > 256 * kNcNormPer) {
            if (E > 512 * kNcNormPer || HC != 1) { fail("streams wider than the kernels take"); return; }
            go("k_nc_turn<1,32>", k_nc_turn<1, 2 * kNcNormPer>, dim3((unsigned) W), dim3(256), 0, p);
            return;
        }
        switch (HC) {
#define X(N) case N: go("k_nc_turn<" #N ">", k_nc_turn<N>, dim3((unsigned) W), dim3(256), 0, p); break;
            X(1) X(2) X(3) X(4)
#undef X
            default: fail("NemoChonk: more streams than the kernels take");
        }
    }
    // up, activation, down: a dense part, or the shared expert
    bool nc_ffn(const Mat & up, const Mat & down, const A8g * x, float * out, int W, const char * what) {
        const int F = (int) up.ne1;
        if (!products({{up, wseg(up, WE_STORE, ffu, F)}}, x, E / 32, E, W, what)) return false;
        go("k_nc_act", k_nc_act, dim3((unsigned) std::min(2 * sms, (W * F / 32 + 3) / 4)), dim3(128), 0, (const float *) ffu, F, F, ffq, F / 32, 1, m.relu2_clamp, (const int *) &cur->n);
        return products({{down, wseg(down, WE_STORE, out, E)}}, ffq, F / 32, F, W, what);
    }
    GdpArgs nc_gdp_args(int li) {
        const int g = gdn_index[li], raw = nc_ps(), Dv = m.gdp_vdim, U = m.gdp_updates;
        const Layer & L = m.layers[(size_t) li];
        GdpArgs a;
        std::memset(&a, 0, sizeof a);
        a.state = L.ssm_state; a.cv = dcv[g]; a.cv_stride = CD; a.z = proj[g] + CD; a.beta = a.z + Dv * Hv; a.alpha = a.beta + U * Hv; a.raw_stride = raw;
        a.dt = L.dt; a.A = L.a; a.w = L.ssm_norm; a.o = dno; a.o_stride = Dv * Hv; a.oq = oq; a.oq_stride = oq_cols(); a.cnt = dncnt;
        a.H = Hv; a.U = U; a.Dv = Dv; a.eps = m.rms_eps; a.n_dev = &cur->n;
        a.sh = shc; a.sh_stride = L.ssm_next;
        return a;
    }
    bool nc_commits() {
        go("k_nc_commit", k_nc_commit, dim3((unsigned) Hv, (unsigned) (m.gdp_vdim / 32 + 1), (unsigned) n_gdn), dim3(128), 0, (const GdpCommitLayer *) nc_tab);
        return err.empty();
    }

    // the window's keys, values and indexer keys into the layer's context memory
    NcKvArgs nc_kv(const Layer & L) {
        NcKvArgs kv;
        std::memset(&kv, 0, sizeof kv);
        kv.kk = kk; kv.vv = vv; kv.ik = ik; kv.hd = hd; kv.ID = m.qsa_dim; kv.w = L.nc.ikn; kv.b = L.nc.ikn_b; kv.eps = m.ln_eps;
        kv.k_cache = (uint8_t *) L.k_cache; kv.v_cache = (uint8_t *) L.v_cache; kv.k_cell = (int64_t) L.k_row; kv.v_cell = (int64_t) L.v_row;
        kv.pos = cur->pos; kv.n_dev = &cur->n; kv.kv_type = m.kv_type; kv.base_c = sh_base();
        return kv;
    }

    bool nc_mixer(int li, const Layer & L, int W, bool undo_mode) {
        const NcLayer & N = L.nc;
        if (L.kind == DELTANET) {
            const int g = gdn_index[li], ps = nc_ps(), Dv = m.gdp_vdim, U = m.gdp_updates;
            float * raw = proj[g];
            auto conv = [&](const Mat & w, int at) { WSeg s = wseg(w, WE_CONV, raw + at, ps); s.conv0 = at; return Prod{w, s}; };
            float * bz = raw + CD + Dv * Hv;
            const ConvCfg cc{L.conv_w, L.conv_state, dcv[g], L.conv_next};
            pmark(P_GDN_IN);
            if (!products({conv(L.wq, 0), conv(L.wk, S * Hv), conv(L.wv, S * Hv * (1 + U)), {L.z, wseg(L.z, WE_STORE, raw + CD, ps)},
                           {L.beta, wseg(L.beta, WE_STORE, bz, ps)}, {L.alpha, wseg(L.alpha, WE_STORE, bz + U * Hv, ps)}},
                          hq, E / 32, E, W, "GDP in", 1, &cc)) return false;
            pmark(P_GDN);
            const GdpArgs a = nc_gdp_args(li);
            const dim3 gr((unsigned) Hv, (unsigned) (Dv / 32));
            if (shc) {
                go("k_nc_gdp_sh", k_nc_gdp_sh, gr, dim3(128), 0, a);
                go("k_gdn_conv_commit_sh", k_gdn_conv_commit_sh, dim3((CD + 255) / 256), dim3(256), 0, L.conv_state, shc, L.conv_next, (const float *) raw, ps, CD, m.ssm_conv, (const int *) &cur->n);
            } else if (undo_mode) go("k_nc_gdp<1,0>", k_nc_gdp<true, false>, gr, dim3(128), 0, a);
            else {
                go("k_nc_gdp<1,1>", k_nc_gdp<true, true>, gr, dim3(128), 0, a);
                go("k_gdn_conv_commit", k_gdn_conv_commit, dim3((CD + 255) / 256), dim3(256), 0, L.conv_state, (const float *) raw, ps, CD, m.ssm_conv, (const int *) &cur->n);
            }
            pmark(P_GDN_OUT);
            return products({{L.ssm_out, wseg(L.ssm_out, WE_STORE, ya, E)}}, oq, oq_cols(), Dv * Hv, W, "GDP out");
        }
        const int ID = m.qsa_dim, IH = m.qsa_heads;
        pmark(P_ATT_IN);
        {
            NcNormJob j;
            std::memset(&j, 0, sizeof j);
            j.x = h; j.xs = E; j.ns = 1; j.w = N.iqn; j.b = N.iqn_b; j.q = lnq; j.qs = E / 32;
            nc_norm(&j, 1, E, m.ln_eps, true, W);
        }
        if (!products({{L.wq, wseg(L.wq, WE_STORE, qg, nh * hd)}, {L.wk, wseg(L.wk, WE_STORE, kk, hd)}, {L.wv, wseg(L.wv, WE_STORE, vv, hd)},
                       {L.idx_k, wseg(L.idx_k, WE_STORE, ik, ID)}, {N.iw, wseg(N.iw, WE_STORE, iwt, IH)}}, hq, E / 32, E, W, "attention in")) return false;
        if (!products({{L.idx_q, wseg(L.idx_q, WE_STORE, iq, IH * ID)}}, lnq, E / 32, E, W, "indexer query")) return false;
        pmark(P_ATT);
        const NcKvArgs kv = nc_kv(L);
        go("k_nc_kv", k_nc_kv, dim3((unsigned) W), dim3(256), 0, kv);
        NcScoreArgs sa;
        std::memset(&sa, 0, sizeof sa);
        sa.k_cache = kv.k_cache; sa.k_cell = kv.k_cell; sa.hd = hd; sa.ID = ID; sa.IH = IH; sa.iq = iq; sa.w = iwt;
        sa.scale = 1.0f / std::sqrt((float) ID * IH); sa.score = score; sa.score_stride = ss; sa.top = top; sa.pos = cur->pos; sa.n_dev = &cur->n; sa.base_c = sh_base();
        switch (m.kv_type) {
#define X(KV, NM) case KV: go("k_nc_score<" NM ">", k_nc_score<KV>, dim3((unsigned) (2 * sms), (unsigned) W), dim3(256), 0, sa); break;
            KV_TYPES(X)
#undef X
            default: return fail("a context memory of a type the engine doesn't have");
        }
        QsaArgs qp;
        std::memset(&qp, 0, sizeof qp);
        qp.score = score; qp.score_stride = ss; qp.sel = qsel; qp.sel_stride = top; qp.info = qinfo; qp.R = 1; qp.top = top; qp.pos = cur->pos; qp.n_dev = &cur->n;
        go("k_qsa_select", k_qsa_select, dim3((unsigned) W), dim3(1024), 0, qp);
        AttArgs at;
        std::memset(&at, 0, sizeof at);
        at.q = qg; at.q_stride = nh * hd; at.k_cache = kv.k_cache; at.v_cache = kv.v_cache; at.k_cell = kv.k_cell; at.v_cell = kv.v_cell;
        at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_kv = 1; at.scale = 1.0f / std::sqrt((float) hd);
        at.R = 1; at.pos = cur->pos; at.n_dev = &cur->n; at.split = att_split; at.min_chunk = att_split != kAttSplit ? 64 : 0;
        at.sel = qsel; at.sel_stride = top; at.info = qinfo; at.base_c = sh_base();
        switch (m.kv_type) {
#define X(KV, NM) case KV: if (hd == 256) go("k_attn<256," NM ">", k_attn<256, KV>, dim3(1, att_split, W), dim3(256), 0, at); \
                           else           go("k_attn<128," NM ">", k_attn<128, KV>, dim3(1, att_split, W), dim3(256), 0, at); break;
            KV_TYPES(X)
#undef X
        }
        AttCombArgs cp;
        std::memset(&cp, 0, sizeof cp);
        cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.oq = oq; cp.oq_stride = oq_cols(); cp.n_head = nh; cp.hd = hd; cp.n_dev = &cur->n; cp.split = att_split;
        go("k_attn_comb", k_attn_comb, dim3(nh, W), dim3(hd), 0, cp);
        pmark(P_ATT_OUT);
        return products({{L.wo, wseg(L.wo, WE_STORE, ya, E)}}, oq, oq_cols(), nh * hd, W, "attention out");
    }

    // the latent experts on h2 (the layer's start; Nemotron: on h too), the shared expert on h: ya (routed), yb (shared)
    bool nc_experts(int li, const Layer & L, int W) {
        const NcLayer & N = L.nc;
        const int F = N.ff > 0 ? N.ff : m.n_ff_exp, NE = N.ne > 0 ? N.ne : m.n_expert;   // (Nemotron: each block its own)
        const float * const rh = m.nm ? h : h2;
        const A8g * const rq = m.nm ? hq : h2q;
        const int NU = m.n_expert_used, LW = m.latent;
        pmark(P_ROUTER);
        RouterArgs ra;
        std::memset(&ra, 0, sizeof ra);
        ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1; ra.h = rh; ra.h_stride = E; ra.hq = rq; ra.hq_stride = E / 32;
        ra.ne = NE; ra.k = E; ra.topk = NU; ra.mode = RT_SIGMOID; ra.bias = N.bias; ra.renorm = m.expert_renorm ? 1 : 0;
        ra.wscale = m.expert_scale != 0.0f ? m.expert_scale : 1.0f; ra.logits = rlog; ra.cnt = rcnt; ra.sel = sel; ra.wsel = wsel; ra.n_dev = &cur->n;
        const int rxi = li < (int) ramx_of.size() ? ramx_of[(size_t) li] : -1;
        if (rxi < 0) ra.plan = eplan;
        if (NU > kTopkMax && E > 16 * kRxThreads) {     // (Ultra: 8192 numbers a row, 32 a thread)
            if (!router_x_ok<32>(T_F32, ra)) return fail("a router wider than the kernels take");
            go("k_router_x<T_F32,32,0,24>", k_router_x<T_F32, 32, false, kTopkWide>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra);
        }
        else if (NU > kTopkMax) go("k_router_x<T_F32,16,0,24>", k_router_x<T_F32, 16, false, kTopkWide>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra);   // (Nemotron Super; its shapes were checked)
        else if (L.router.type == T_F32 && router_x_ok<16>(T_F32, ra))      // (a block a row pair: the loads of a row together)
            go("k_router_x<T_F32,16>", k_router_x<T_F32, 16>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra);
        else switch (L.router.type) {
#define X(T) case T: go("k_router<" #T ">", k_router<T>, dim3(sms), dim3(128), wgemv_smem(T), ra); break;
            Q4_TYPES(X) X(T_F32) X(T_F16) X(T_BF16)
#undef X
            default: return fail(std::string("router weights of type ") + qtype_info(L.router.type).name);
        }
        if (picks && li < m.n_layer) copy(picks + (size_t) li * WMAX * NU, sel, (size_t) W * NU * 4, D2D);
        if (!products({{N.lat_down, wseg(N.lat_down, WE_STORE, lat, LW)}}, rq, E / 32, E, W, "latent in")) return false;
        go("k_nc_act", k_nc_act, dim3((unsigned) ((W * LW / 32 + 3) / 4)), dim3(128), 0, (const float *) lat, LW, LW, latq, LW / 32, 0, 0.0f, (const int *) &cur->n);
        pmark(P_EXPERTS);
        MbxPostArgs pa; MbxCombArgs ca;
        std::memset(&pa, 0, sizeof pa); std::memset(&ca, 0, sizeof ca);
        if (rxi >= 0) {
            const Ramx & rx = ramx[(size_t) rxi];
            pa.sel = sel; pa.wsel = wsel; pa.topk = NU; pa.nmax = W; pa.n_expert = NE; pa.slot_of = rx.slot_of;
            pa.x = lat; pa.x_stride = LW; pa.x_dim = LW; pa.sel_v = r_selv; pa.where = r_where; pa.st = rx.st; pa.n_dev = &cur->n;
            mbx_bind_arrays(*(const Mailbox *) rx.host, rx.dev, &pa, &ca);
            go("k_mbx_post", k_mbx_post<256>, dim3((unsigned) mbx_post_blocks(W, LW)), dim3(256), 0, pa);
        }
        const bool vram = rxi < 0 || ramx[(size_t) rxi].cap > 0;
        if (vram) {
            ExpGuArgs ep;
            std::memset(&ep, 0, sizeof ep);
            ep.u = (const uint8_t *) L.up.data; ep.u_row_bytes = (int64_t) L.up.nb1; ep.u_exp_bytes = (int64_t) L.up.nb2; ep.sc_u = L.sc_up;
            ep.F = F; ep.K = LW; ep.topk = NU; ep.nmax = W; ep.sel = rxi >= 0 ? r_selv : sel; ep.x = latq; ep.x_stride = LW / 32; ep.act = actq;
            ep.n_dev = &cur->n; ep.plan = rxi >= 0 ? nullptr : eplan;
            const dim3 gu((unsigned) (F / 32), (unsigned) (W * NU));
            switch (L.up.type) {
#define X(T) case T: go("k_nc_exp_up<" #T ">", k_nc_exp_up<T>, gu, dim3(256), wgemv_smem(T), ep, m.relu2_clamp); break;
                NC_TYPES(X)
#undef X
                default: return fail(std::string("expert weights of type ") + qtype_info(L.up.type).name);
            }
            ExpDownArgs dp;
            std::memset(&dp, 0, sizeof dp);
            dp.d = (const uint8_t *) L.down.data; dp.row_bytes = (int64_t) L.down.nb1; dp.exp_bytes = (int64_t) L.down.nb2; dp.sc = L.sc_down;
            dp.E = LW; dp.F = F; dp.topk = NU; dp.nmax = W; dp.sel = ep.sel; dp.wsel = wsel; dp.act = actq; dp.yd = yd; dp.cnt = ecnt; dp.n_dev = &cur->n; dp.plan = ep.plan;
            dp.y = moe; dp.y_stride = LW; dp.no_combine = rxi >= 0 ? 1 : 0;
            const dim3 gd((unsigned) (LW / 32), (unsigned) (W * NU));
            switch (L.down.type) {
#define X(T) case T: go("k_exp_down<" #T ">", k_exp_down<T>, gd, dim3(128), wgemv_smem(T), dp); break;
                NC_TYPES(X)
#undef X
                default: return fail(std::string("expert weights of type ") + qtype_info(L.down.type).name);
            }
        }
        pmark(P_SHARED);
        if (!nc_ffn(L.up_s, L.down_s, hq, yb, W, "shared expert")) return false;
        pmark(P_EXPERTS);
        if (rxi >= 0) {                                 // (the CPU worker answers while the shared expert runs)
            ca.where = r_where; ca.st = pa.st; ca.timeout = r_timeout; ca.wsel = wsel; ca.yd = yd; ca.E = LW; ca.topk = NU; ca.nmax = W; ca.n_dev = &cur->n;
            ca.y = moe; ca.y_stride = LW;
            go("k_mbx_combine", k_mbx_combine<128>, dim3((unsigned) (LW / 32)), dim3(128), 0, ca);
        }
        if (!N.routed_norm) {
            go("k_nc_act", k_nc_act, dim3((unsigned) ((W * LW / 32 + 3) / 4)), dim3(128), 0, (const float *) moe, LW, LW, moeq, LW / 32, 0, 0.0f, (const int *) &cur->n);
            return products({{N.lat_up, wseg(N.lat_up, WE_STORE, ya, E)}}, moeq, LW / 32, LW, W, "latent out");
        }
        NcNormJob j;
        std::memset(&j, 0, sizeof j);
        j.x = moe; j.xs = LW; j.ns = 1; j.w = N.routed_norm; j.q = moeq; j.qs = LW / 32;
        nc_norm(&j, 1, LW, m.rms_eps, false, W);
        return products({{N.lat_up, wseg(N.lat_up, WE_STORE, ya, E)}}, moeq, LW / 32, LW, W, "latent out");
    }

    bool nc_layer(int li, const Layer & L, int W, const TraceDst * tr, int & tp, bool undo_mode) {
        const NcLayer & N = L.nc;
        pmark(P_MIXA);
        NcNormJob j[2];
        if (li == 0) { const int nj = nc_reads(0, j); nc_norm(j, nj, E, m.rms_eps, false, W); }   // (later layers': made as the layer before is written)
        if (!nc_mixer(li, L, W, undo_mode)) return false;
        pmark(P_MIXF);
        const int nx = N.ffn ? 1 : nc_reads(li + 1, j);
        if (N.ffn) j[0] = nc_read(N.rf, N.ffn_norm, h, hq);
        nc_write(ya, nullptr, N.wa, N.ma, trace_ptr(tr, tp), j, nx, W);
        ++tp;
        if (N.ffn) {
            const bool moe_l = N.ffn == 'E';
            if (moe_l ? !nc_experts(li, L, W) : !nc_ffn(N.up_d, N.down_d, hq, ya, W, "dense part")) return false;
            pmark(P_MIXUP);
            const int nn = nc_reads(li + 1, j);
            nc_write(ya, moe_l ? yb : nullptr, N.wf, N.mf, trace_ptr(tr, tp), j, nn, W);
        }
        ++tp;
        return err.empty();
    }

    // The MTP block over W columns (q4x_engine.cu, mtp_body): x = eh_proj [rms(embedding) enorm ; rms(h) hnorm], a sparse MQA, then
    // the latent experts on x and the shared expert after the attention, a norm (which is also what the next guess reads) and the
    // head. catchup: only the cache's rows (keys, values, indexer keys), which need nothing past the first norm.
    bool nc_mtp_body(int W, float * pick, bool catchup) {
        struct One { int & hc; int was; ~One() { hc = was; } } one{HC, HC};
        HC = 1;                                         // (one stream: X is [c][E] here, its weights nc_one)
        const MtpBlock & B = m.mtp;
        const Layer & L = B.layer;
        const NcLayer & N = L.nc;
        MtpInP ip;
        std::memset(&ip, 0, sizeof ip);
        ip.e = m_e; ip.h = m_h; ip.enorm = B.enorm; ip.hnorm = B.hnorm; ip.enq = m_enq; ip.hnq = m_hnq; ip.E = E; ip.HC = 1; ip.eps = m.rms_eps; ip.st = cur;
        go("k_mtp_in", k_mtp_in, dim3(2, W), dim3(256), 0, ip);
        Mat left = B.eh_proj, right = B.eh_proj;        // eh_proj's two halves: the embedding's, the hidden state's
        left.ne0 = right.ne0 = E;
        right.data = (const uint8_t *) B.eh_proj.data + row_bytes(B.eh_proj.type, E);
        if (!products({{left, wseg(left, WE_STORE, m_a, E)}}, m_enq, E / 32, E, W, "MTP input")) return false;
        if (!products({{right, wseg(right, WE_STORE, X, E)}}, m_hnq, E / 32, E, W, "MTP input")) return false;
        go("k_add_copies", k_add_copies, dim3((E + 255) / 256, W), dim3(256), 0, X, (const float *) m_a, E, 1, (const Step *) cur);
        NcNormJob j[2];
        j[0] = nc_read(nc_one, N.attn_norm, h, hq);
        j[1] = nc_read(nc_one, N.exp_norm, h2, h2q);
        nc_norm(j, catchup ? 1 : 2, E, m.rms_eps, false, W);
        if (catchup) {
            if (!products({{L.wk, wseg(L.wk, WE_STORE, kk, hd)}, {L.wv, wseg(L.wv, WE_STORE, vv, hd)}, {L.idx_k, wseg(L.idx_k, WE_STORE, ik, m.qsa_dim)}},
                          hq, E / 32, E, W, "MTP context memory")) return false;
            go("k_nc_kv", k_nc_kv, dim3((unsigned) W), dim3(256), 0, nc_kv(L));
            return err.empty();
        }
        if (!nc_mixer(m.n_layer, L, W, false)) return false;
        j[0] = nc_read(nc_one, N.ffn_norm, h, hq);
        nc_write(ya, nullptr, nc_one, nc_one, nullptr, j, 1, W);
        if (!nc_experts(m.n_layer, L, W)) return false;
        j[0] = nc_read(nc_one, B.head_norm, h, hq);
        nc_write(ya, yb, nc_one, nc_one, nullptr, j, 1, W);
        copy(m_hout, h, (size_t) W * E * 4, D2D);
        const Mat & hd_ = B.own_head.data ? B.own_head : m.head;
        if (!products({{hd_, wseg(hd_, WE_STORE, m_logits, vstride, 1.0f, 0, m.n_vocab)}}, hq, E / 32, E, W, "MTP head")) return false;
        go("k_pick_last", k_pick_last, dim3(1), dim3(1024), 0, (const float *) m_logits, vstride, m.n_vocab, (int32_t *) pick, pick + 1, (const Step *) cur);
        return err.empty();
    }

    // every GDP layer's row of the commit table (built once the arena and the states are known)
    bool nc_commit_table() {
        std::vector<GdpCommitLayer> tab;
        for (int li = 0; li < m.n_layer; ++li) {
            if (gdn_index[li] < 0) continue;
            cur = d_step;
            GdpCommitLayer T{};
            T.g = nc_gdp_args(li);
            T.g.n_dev = &d_step->n_keep;
            T.conv_state = m.layers[(size_t) li].conv_state; T.raw = proj[gdn_index[li]]; T.cd = CD; T.kc = m.ssm_conv;
            tab.push_back(T);
        }
        void * t = nullptr;
        if (!r_alloc(&t, tab.size() * sizeof(GdpCommitLayer))) return fail("not enough VRAM for the commit table");
        extra_dev.push_back({t, tab.size() * sizeof(GdpCommitLayer)});
        r_copy(t, tab.data(), tab.size() * sizeof(GdpCommitLayer), H2D, stream);
        std::string e3;
        if (!r_sync(stream, e3)) return fail(e3);
        nc_tab = (GdpCommitLayer *) t;
        return true;
    }

    bool nc_shapes() {
        auto bad = [&](const std::string & w) { return fail("NemoChonk: " + w); };
        if (family) return bad("standalone mode only");
        if (HC < 1 || HC > kNcStreams || E % 256 || E / 256 > kNcNormPer || m.latent % 256 || m.latent <= 0) return bad("unexpected widths");
        if (S != kNcS || Hv <= 0 || Hv != Hk || m.gdp_updates < 1 || m.gdp_updates > kNcU || m.gdp_vdim % 32 || m.gdp_vdim < 32 || m.gdp_vdim > S) return bad("unexpected GDP heads");
        if (m.ssm_conv < 2 || m.ssm_conv > 8) return bad("an unexpected GDP convolution");
        if ((hd != 128 && hd != 256) || nkv != 1 || nh > kAttGMax) return bad("unexpected attention heads");
        if (m.qsa_dim % 32 || m.qsa_dim <= 0 || m.qsa_dim > 256 || m.qsa_heads < 1 || m.qsa_heads > 32 || m.qsa_heads * m.qsa_dim > kNcIdxMax || m.qsa_budget < 1) return bad("an unexpected indexer");
        if (m.n_expert > kExpertsMax || m.n_expert_used > kTopkMax || m.n_expert_used < 1 || m.n_ff_exp % 256 || m.n_ff_exp <= 0) return bad("unexpected expert sizes");
        if (m.n_vocab <= 0 || m.head.ne1 < m.n_vocab || !m.nc_head_read || !m.nc_out_norm) return bad("the output head isn't as expected");
        if (m.tok_embd.data && !(qtype_ok(m.tok_embd.type) || ftype_ok(m.tok_embd.type))) return bad("an embedding type the engine can't read");
        auto ok = [&](const Mat & w, int64_t k, int64_t rows, const char * what) {
            if (!w.data) return bad(std::string(what) + " is missing");
            if (!qtype_ok(w.type) && !ftype_ok(w.type)) return bad(std::string(what) + ": weight type " + qtype_info(w.type).name + " isn't read by the engine");
            if (w.ne0 != k || w.ne1 < rows) return bad(std::string(what) + ": unexpected shape");
            if (!ftype_ok(w.type) && k % blk_of(w.type)) return bad(std::string(what) + ": width not whole blocks");
            return true;
        };
        const int Dv = m.gdp_vdim, U = m.gdp_updates;
        for (const Layer & L : m.layers) {
            const NcLayer & N = L.nc;
            if (!N.ra || !N.wa || !N.ma || !N.attn_norm) return bad("a layer's stream weights are missing");
            if (L.kind == DELTANET) {
                if (!ok(L.wq, E, S * Hv, "GDP q") || !ok(L.wk, E, (int64_t) S * Hv * U, "GDP k") || !ok(L.wv, E, (int64_t) Dv * Hv * U, "GDP v") || !ok(L.z, E, Dv * Hv, "GDP gate") ||
                    !ok(L.beta, E, (int64_t) Hv * U, "GDP beta") || !ok(L.alpha, E, Hv, "GDP alpha") || !ok(L.ssm_out, Dv * Hv, E, "GDP out")) return false;
                if (!L.conv_w || !L.dt || !L.a || !L.ssm_norm || !L.conv_state || !L.ssm_state) return bad("a GDP tensor is missing");
            } else {
                if (!ok(L.wq, E, nh * hd, "attn_q") || !ok(L.wk, E, hd, "attn_k") || !ok(L.wv, E, hd, "attn_v") || !ok(L.wo, nh * hd, E, "attn_output") ||
                    !ok(L.idx_q, E, (int64_t) m.qsa_heads * m.qsa_dim, "indexer q") || !ok(L.idx_k, E, m.qsa_dim, "indexer k") || !ok(N.iw, E, m.qsa_heads, "indexer weights")) return false;
                if (!N.iqn || !N.iqn_b || !N.ikn || !N.ikn_b || !L.k_cache || !L.v_cache) return bad("an attention tensor is missing");
                if (hd % 32 || m.qsa_dim % 32 || (int64_t) L.k_row < kv_row_bytes(m.kv_type, hd + m.qsa_dim) || (int64_t) L.v_row < kv_row_bytes(m.kv_type, hd)) return bad("a context memory row of an unexpected size");
            }
            if (!N.ffn) continue;
            if (!N.rf || !N.wf || !N.mf || !N.ffn_norm) return bad("a layer's stream weights are missing");
            if (N.ffn == '-') { if (!ok(N.up_d, E, N.up_d.ne1, "dense up") || !ok(N.down_d, N.up_d.ne1, E, "dense down") || N.up_d.ne1 % 256) return err.empty() ? bad("a dense part of an unexpected width") : false; continue; }
            if (!N.rm || !N.exp_norm || !N.routed_norm) return bad("an expert layer's tensors are missing");
            if (!ok(L.router, E, m.n_expert, "router") || !ok(N.lat_down, E, m.latent, "latent down") || !ok(N.lat_up, m.latent, E, "latent up") ||
                !ok(L.up_s, E, L.up_s.ne1, "shared up") || !ok(L.down_s, L.up_s.ne1, E, "shared down")) return false;
            if (L.up_s.ne1 % 256 || L.up_s.ne1 > m.n_ff_shexp) return bad("a shared expert of an unexpected width");
            if (!nc_type_ok(L.up.type) || !nc_type_ok(L.down.type)) return bad(std::string("expert weights of type ") + qtype_info(L.up.type).name + " / " + qtype_info(L.down.type).name + " aren't read by the engine");
            if (L.slot_of) for (int e = 0; e < m.n_expert; ++e) if (L.slot_of[e] >= (int) std::max<int64_t>(L.down.ne2, 0)) return bad("a VRAM slot past the slot array");
        }
        if (m.mtp.on) {                                 // the draft block: one attention layer with latent experts, all on the card
            const MtpBlock & B = m.mtp;
            const Layer & L = B.layer;
            const NcLayer & N = L.nc;
            if (L.kind != ATTENTION || N.ffn != 'E' || L.slot_of || !B.enorm || !B.hnorm || !B.head_norm) return bad("an unexpected draft block");
            if (!ok(B.eh_proj, 2 * E, E, "MTP eh_proj") || !ok(L.wq, E, nh * hd, "MTP attn_q") || !ok(L.wk, E, hd, "MTP attn_k") || !ok(L.wv, E, hd, "MTP attn_v") ||
                !ok(L.wo, nh * hd, E, "MTP attn_output") || !ok(L.idx_q, E, (int64_t) m.qsa_heads * m.qsa_dim, "MTP indexer q") || !ok(L.idx_k, E, m.qsa_dim, "MTP indexer k") ||
                !ok(N.iw, E, m.qsa_heads, "MTP indexer weights") || !ok(L.router, E, m.n_expert, "MTP router") || !ok(N.lat_down, E, m.latent, "MTP latent down") ||
                !ok(N.lat_up, m.latent, E, "MTP latent up") || !ok(L.up_s, E, L.up_s.ne1, "MTP shared up") || !ok(L.down_s, L.up_s.ne1, E, "MTP shared down")) return false;
            if (!N.attn_norm || !N.ffn_norm || !N.exp_norm || !N.routed_norm || !N.iqn || !N.iqn_b || !N.ikn || !N.ikn_b || !L.k_cache || !L.v_cache) return bad("a tensor of the draft block is missing");
            if ((int64_t) L.k_row < kv_row_bytes(m.kv_type, hd + m.qsa_dim) || (int64_t) L.v_row < kv_row_bytes(m.kv_type, hd)) return bad("the draft block's context memory rows");
            if (L.up_s.ne1 % 256 || L.up_s.ne1 > m.n_ff_shexp || L.up.ne1 != m.n_ff_exp || L.down.ne2 < m.n_expert) return bad("the draft block's experts");
            if (!nc_type_ok(L.up.type) || !nc_type_ok(L.down.type)) return bad("the draft block's expert weights are of a type the engine doesn't read");
            if (B.own_head.data && !ok(B.own_head, E, m.n_vocab, "MTP head")) return false;
        }
        return ok(m.head, E, m.n_vocab, "output head");
    }
