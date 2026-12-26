    // Nemotron 3.5's prompts, up to 2,048 tokens at once (included inside q4x_engine.cu's class Impl, after nc_prefill.inc, whose memory, router, plan, experts and copy
    // queue it uses). TIERLM_NM_PREFILL=0: off, 16 tokens at a time. A block at a time over all n columns: the Mamba recurrence runs down the tokens in registers, every head
    // by itself (k_nm_pf_scan); attention, the products and the experts are the shared ones.
    static bool nm_pf_on() { static const bool on = !(std::getenv("TIERLM_NM_PREFILL") && std::getenv("TIERLM_NM_PREFILL")[0] == '0'); return on; }
    std::string nm_pf_refuse(int n, int n_logits) const {
        if (!nm_pf_on()) return "Nemotron's prompts are read 16 tokens at a time (TIERLM_NM_PREFILL=0)";
        if (rope_n) return "positions after a picture";
        if (n_logits > 16 || n_logits > n - (n - 1) / 16 * 16) return "logits of more tokens than the last 16 wanted";
        if (pf_none) return "no room for the prompt reader's memory";
        for (size_t li = 0; li < m.layers.size(); ++li)
            if (ramx_of.size() > li && ramx_of[li] >= 0) {
                if (!o.ram_expert && !o.ram_fetch) return "experts in RAM the engine can't copy itself";
                if (m.layers[li].sc_up || m.layers[li].sc_down) return "experts in RAM with scales";
            }
        return "";
    }
    // every column's scores for a block's experts, float weights against the float input, into rlogp: as many columns at a time as gp has room for
    bool nm_pf_router(const Layer & L, int NE, int n) {
        const int rk = E / kPfRtK, most = (int) ((size_t) pf_max * E / ((size_t) rk * NE)) / 32 * 32;
        if (L.router.type != T_F32 || E % kPfRtK || most < 32) return false;
        for (int c0 = 0; c0 < n; c0 += most) {
            const int w = std::min(most, n - c0);
            go("k_pf_router<F32>", k_pf_router<T_F32>, dim3((unsigned) ((w + 31) / 32), (unsigned) ((NE + 63) / 64), (unsigned) rk), dim3(256), 0, (const uint8_t *) L.router.data, (int64_t) L.router.nb1, (const float *) hp + (size_t) c0 * E, E, NE, w, gp);
            go("k_pf_router_sum", k_pf_router_sum, dim3((unsigned) ((NE + 255) / 256), (unsigned) w), dim3(256), 0, (const float *) gp, rk, NE, w, rlogp + (size_t) c0 * (NE + 1), NE + 1);
        }
        return err.empty();
    }
    bool nm_pf_mamba(int li, const Layer & L, int n) {
        const int DI = S * Hv, ps = CD + DI + Hv;           // projp's rows: [x, B, C | z | dt]
        struct One { float & s; ~One() { s = 1.0f; } } one{gemm_scale};
        gemm_scale = L.nc.in_scale;
        if (!gemm_go(L.qkvz, hqp, E / 32, E, projp + CD, ps, n, "Mamba in", nullptr, nullptr, false, 0, 0, DI) || !gemm_go(L.qkvz, hqp, E / 32, E, projp, ps, n, "Mamba in", nullptr, nullptr, false, 0, DI, CD) ||
            !gemm_go(L.qkvz, hqp, E / 32, E, projp + CD + DI, ps, n, "Mamba in", nullptr, nullptr, false, 0, DI + CD, Hv)) return false;
        pf_mark("Mamba in");
        NmArgs a = nm_args(li);
        a.raw = projp; a.raw_stride = ps; a.z = projp + CD; a.z_stride = ps; a.dt = projp + CD + DI; a.dt_stride = ps; a.cv = cvp; a.cv_stride = CD; a.o = op; a.o_stride = DI; a.oq = oqp; a.oq_stride = DI / 32;
        a.cnt = nullptr; a.n_dev = nullptr;
        go("k_nm_pf_conv", k_nm_pf_conv, dim3((unsigned) ((CD + 255) / 256), (unsigned) ((n + 63) / 64)), dim3(256), 0, a, n, CD);
        go("k_pf_gdn_conv_state", k_pf_gdn_conv_state, dim3((unsigned) ((CD + 255) / 256)), dim3(256), 0, L.conv_state, (const float *) projp, (int64_t) ps, n, CD, m.ssm_conv);
        pf_fine("Mamba conv");
        go("k_nm_pf_scan", k_nm_pf_scan, dim3((unsigned) Hv, (unsigned) (kNmHW / 32)), dim3(128), 0, a, n);
        pf_fine("Mamba scan");
        go("k_nm_pf_norm", k_nm_pf_norm, dim3((unsigned) ((n * m.nm_groups + 3) / 4)), dim3(128), 0, a, n);
        pf_mark("Mamba");
        gemm_scale = L.nc.out_scale;
        if (!gemm_go(L.ssm_out, oqp, DI / 32, DI, yp, E, n, "Mamba out")) return false;
        pf_mark("Mamba out");
        return err.empty();
    }
    bool nm_pf_attention(const Layer & L, int n) {
        const int aw = nh * hd;
        if (!gemm_go(L.wq, hqp, E / 32, E, qgp, aw, n, "attention q") || !gemm_go(L.wk, hqp, E / 32, E, kkp, nkv * hd, n, "attention k") || !gemm_go(L.wv, hqp, E / 32, E, vvp, nkv * hd, n, "attention v")) return false;
        pf_mark("attention in");
        AttnPrepArgs ap;                                    // (the rows into the context memory; the queries are used as they are)
        std::memset(&ap, 0, sizeof ap);
        ap.kk = kkp; ap.kk_stride = nkv * hd; ap.vv = vvp; ap.vv_stride = nkv * hd; ap.k_cache = (uint8_t *) L.k_cache; ap.v_cache = (uint8_t *) L.v_cache; ap.k_cell = (int64_t) L.k_row; ap.v_cell = (int64_t) L.v_row;
        ap.kv_type = m.kv_type; ap.n_kv = nkv; ap.hd = hd; ap.base = 10000.0f; ap.eps = m.rms_eps; ap.pos = posp;
        go("k_pf_attn_prep", k_pf_attn_prep, dim3((unsigned) nkv, (unsigned) n), dim3(hd), 0, ap);
        PfAttArgs pa;
        std::memset(&pa, 0, sizeof pa);
        pa.q = qgp; pa.q_stride = aw; pa.k_cache = ap.k_cache; pa.v_cache = ap.v_cache; pa.k_cell = ap.k_cell; pa.v_cell = ap.v_cell; pa.oq = oqp; pa.oq_stride = aw / 32;
        pa.n_head = nh; pa.n_kv = nkv; pa.N = n; pa.scale = 1.0f / std::sqrt((float) hd); pa.pos = posp;
        const int QT = kPfAttRows / (nh / nkv);
        const dim3 ag((unsigned) ((n + QT - 1) / QT), (unsigned) nkv);
#if defined(TLM_HAS_ATTN_R)
        if (pf_att_r && (m.kv_type == KV_F16 || m.kv_type == KV_Q8_0) &&
            (m.kv_type != KV_F16 || ((uintptr_t) pa.k_cache % 16 == 0 && (uintptr_t) pa.v_cache % 16 == 0 && pa.k_cell % 16 == 0 && pa.v_cell % 16 == 0))) {
            if (m.kv_type == KV_F16) go("k_attn_r<128,f16>", k_attn_r<128, KV_F16>, ag, dim3(kAttRThreads), attn_r_smem(128), pa);
            else go("k_attn_r<128,q8_0>", k_attn_r<128, KV_Q8_0>, ag, dim3(kAttRThreads), attn_r_smem(128), pa);
        } else
#endif
        switch (m.kv_type) {
#define X(KV, NM) case KV: go("k_pf_attn<128," NM ">", k_pf_attn<128, KV>, ag, dim3(256), pf_attn_smem(128), pa); break;
            KV_TYPES(X)
#undef X
            default: return fail("a context memory of a type the engine doesn't have");
        }
        pf_mark("attention");
        return gemm_go(L.wo, oqp, aw / 32, aw, yp, E, n, "attention out");
    }
    bool nm_record_prefill(int n, int pos0, int n_logits) {
        const int NU = m.n_expert_used, nch = (n + 15) / 16;
        pf_save();
        pf_sent = 0;
        pf_inputs(n, pos0);
        ncp_picks.assign((size_t) m.n_layer * n * NU, -1);
        NcNormJob j[1];
        auto next = [&](int li) { j[0] = nc_pf_job(nm_read(li), hp, hqp, Xp); };
        next(0);
        nc_pf_norm(j, 1, E, m.rms_eps, false, n);
        pf_mark("embedding");
        std::vector<PfBatch> bs;
        for (int li = 0; li < m.n_layer; ++li) {
            const Layer & L = m.layers[(size_t) li];
            const bool ex = L.nc.ffn == 'E';
            if (ex) {
                const int bn = n * NU / L.nc.ne >= 48 ? 64 : 32, first = ncp_turn;
                size_t sent = 0;
                if (!nc_pf_route(L, n) || !nc_pf_plan(li, L, n, bn, bs)) return false;
                std::memcpy(&ncp_picks[(size_t) li * n * NU], h_nsel, (size_t) n * NU * 4);
                for (const PfBatch & b : bs)
                    if (!b.ex.empty() && sent < (size_t) kNcPfRing) { if (!nc_pf_send(li, b, (int) ((first + sent) % kNcPfRing))) return false; ++sent; }
                pf_mark("router, plan");
                if (!nc_pf_experts(li, L, n, bn, bs, sent, first)) return false;
            } else if (L.kind == DELTANET ? !nm_pf_mamba(li, L, n) : !nm_pf_attention(L, n)) return false;
            if (E == 4096) nm_turn(li, Xp, yp, ex ? ybp : nullptr, nullptr, hp, hqp, n, nullptr);
            else { next(li + 1); nc_pf_write(yp, ex ? ybp : nullptr, nc_one, nc_one, j, 1, n); }
            pf_mark("stream");
            if (!err.empty()) return false;
        }
        const int kl = nch - 1, wl = n - 16 * kl;
        cur = pfst + kl;
        if (!products({{m.head, wseg(m.head, WE_STORE, logits, vstride, 1.0f, 0, m.n_vocab)}}, hqp + (size_t) kl * 16 * (E / 32), E / 32, E, wl, "output head")) return false;
        pf_base();
        copy(h_logits, logits + (size_t) (wl - n_logits) * vstride, (size_t) n_logits * vstride * 4, D2H);
        return err.empty();
    }
