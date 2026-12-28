    // DeepSeek V2 / V3, Kimi K2, Moonlight, GLM-4.7-Flash: latent attention (engine/kernels/mla.cuh) in the plain step (included inside
    // q4x_engine.cu's class Impl). Everything else of these models is the plain step's: dense first layers, experts, a shared expert without a gate.
    float * mla_qa = nullptr, * mla_o = nullptr, * mla_ff = nullptr; A8g * mla_qaq = nullptr;         // a step's
    float * mla_qap = nullptr, * mla_op = nullptr; A8g * mla_qaqp = nullptr;                          // a prompt's
    bool mla_r = false;                                 // TIERLM_Q4X_PREFILL_ATT=0: prompts by the reply's kernels (NVIDIA sm_80+: the tensor cores)
    int ff_w() const { return std::max(m.n_ff_shexp, m.n_ff_lead); }                                  // the widest feed-forward part that isn't a routed expert
    int mla_qw() const { return m.nope + m.n_rot; }                                                   // a head's query
    int mla_split() const { return std::min(att_split, std::max(4, 512 / nh)); }                      // parts of the span (many heads: enough blocks already)
    int mla_sub(int N) const { return std::min(N, std::max(16, 32768 / nh / 16 * 16)); }              // a prompt's tokens attended to at a time: 32,768 rows
    MlaPrepArgs mla_prep(const Layer & L, uint8_t * cache, const float * qa, A8g * qaq, const float * kv, const int * pos, const int * n_dev, int N) const {
        MlaPrepArgs a;
        std::memset(&a, 0, sizeof a);
        a.qa = qa; a.qa_stride = m.q_lora; a.ql = m.q_lora; a.qa_norm = L.mla.q_a_norm; a.qaq = qaq; a.qaq_stride = m.q_lora / 32;
        a.kv = kv; a.kv_stride = hd; a.kv_norm = L.mla.kv_a_norm; a.cache = cache; a.cell = (int64_t) L.k_row; a.kv_type = m.kv_type;
        a.pos = pos; a.ff = mla_ff; a.base = m.rope_base; a.fscale = m.rope_scale; a.eps = m.rms_eps; a.n_dev = n_dev; a.N = N;
        return a;
    }
    // K_b (with the rotated part) or, back, V_b
    void mla_heads(const Layer & L, bool back, const float * x, float * y, A8g * out, const int * pos, const int * n_dev, int N) {
        MlaHeadsArgs a;
        std::memset(&a, 0, sizeof a);
        const Mat & w = back ? L.mla.vb : L.mla.kb;
        a.w = (const uint8_t *) w.data; a.K = back ? kMlaR : m.nope; a.M = back ? m.v_dim : kMlaR;
        a.x = x; a.x_head = back ? kMlaR : mla_qw(); a.x_stride = (int64_t) nh * a.x_head;
        a.y = y; a.y_head = hd; a.y_stride = (int64_t) nh * hd; a.oq = out; a.oq_stride = n_dev ? oq_cols() : nh * m.v_dim / 32;
        a.rot = back ? 0 : 1; a.pos = pos; a.ff = mla_ff; a.base = m.rope_base; a.fscale = m.rope_scale; a.n_dev = n_dev; a.N = N;
        const dim3 g((unsigned) nh, (unsigned) (a.M / 64 + a.rot), (unsigned) (n_dev ? 1 : (N + kWinMax - 1) / kWinMax));
        if (w.type == T_F32) go("k_mla_heads<F32>", k_mla_heads<T_F32>, g, dim3(256), 0, a);
        else go("k_mla_heads<F16>", k_mla_heads<T_F16>, g, dim3(256), 0, a);
    }
    bool mla_attend(const Layer & L, const uint8_t * cache, const float * q, float * out, const int * pos, const int * n_dev, int N) {
        MlaAttArgs a;
        std::memset(&a, 0, sizeof a);
        a.q = q; a.q_stride = (int64_t) nh * hd; a.cache = cache; a.cell = (int64_t) L.k_row;
        a.part_o = part_o; a.part_m = part_m; a.part_l = part_l; a.o = out; a.o_stride = (int64_t) nh * kMlaR;
        a.n_head = nh; a.split = mla_split(); a.min_chunk = 64; a.scale = m.kq_scale; a.pos = pos; a.n_dev = n_dev; a.N = N;
        const dim3 g((unsigned) ((nh + kMlaG - 1) / kMlaG), (unsigned) a.split, (unsigned) N);
        switch (m.kv_type) {
#define X(KV, NM) case KV: go("k_mla_attn<" NM ">", k_mla_attn<KV>, g, dim3(256), 0, a); break;
            KV_TYPES(X)
#undef X
            default: return fail("a context memory of a type the engine doesn't have");
        }
        go("k_mla_comb", k_mla_comb, dim3((unsigned) nh, (unsigned) N), dim3(256), 0, a);
        return err.empty();
    }
    // a step's attention: W tokens
    bool mla_layer(const Layer & L, int W, const TraceDst * tr, int & tp) {
        const int ql = m.q_lora, qs = nh * mla_qw(), vo = nh * m.v_dim;
        const int * pos = cur->pos, * nd = &cur->n;
        std::vector<Prod> l;
        if (ql) l.push_back({L.mla.wq_a, wseg(L.mla.wq_a, WE_STORE, mla_qa, ql)});
        else l.push_back({L.wq, wseg(L.wq, WE_STORE, qg, qs)});
        l.push_back({L.mla.wkv_a, wseg(L.mla.wkv_a, WE_STORE, kk, hd)});
        pmark(P_ATT_IN);
        if (!products(l, hq, E / 32, E, W, "attention in", 1, nullptr, h, E)) return false;
        go("k_mla_prep", k_mla_prep, dim3(2, (unsigned) W), dim3(256), 0, mla_prep(L, (uint8_t *) L.k_cache, mla_qa, mla_qaq, kk, pos, nd, 0));
        if (ql && !products({{L.wq, wseg(L.wq, WE_STORE, qg, qs)}}, mla_qaq, ql / 32, ql, W, "attention q")) return false;
        pmark(P_ATT);
        mla_heads(L, false, qg, qbuf, nullptr, pos, nd, W);
        if (!mla_attend(L, (const uint8_t *) L.k_cache, qbuf, mla_o, pos, nd, W)) return false;
        mla_heads(L, true, mla_o, nullptr, oq, pos, nd, W);
        pmark(P_ATT_OUT);
        if (tr && !products({{L.wo, wseg(L.wo, WE_STORE, trace_ptr(tr, tp), E)}}, oq, oq_cols(), vo, W, "trace")) return false;
        ++tp;
        return products({{L.wo, wseg(L.wo, WE_INJECT, nullptr, 0)}}, oq, oq_cols(), vo, W, "attention out");
    }
    // a prompt's: n tokens, to yp. Every token's row is in the context memory before any looks back
    bool mla_pf(const Layer & L, int n, int pos0) {
        const int ql = m.q_lora, qs = nh * mla_qw(), vo = nh * m.v_dim;
        if (ql ? !gemm_cut(L.mla.wq_a, hqp, E / 32, E, mla_qap, ql, n, "attention q, first") : !gemm_cut(L.wq, hqp, E / 32, E, qgp, qs, n, "attention q")) return false;
        if (!gemm_cut(L.mla.wkv_a, hqp, E / 32, E, kkp, hd, n, "attention k and v")) return false;
        const bool away = L.kv_host && kvx_k;               // (in RAM: the rows so far copied over, the new ones back)
        uint8_t * const kc = away ? kvx_k : (uint8_t *) L.k_cache;
        if (away && pos0 > 0) copy(kvx_k, L.k_cache, (size_t) pos0 * L.k_row, H2D);
        go("k_mla_prep", k_mla_prep, dim3(2, (unsigned) n), dim3(256), 0, mla_prep(L, kc, mla_qap, mla_qaqp, kkp, posp, nullptr, n));
        if (ql && !gemm_cut(L.wq, mla_qaqp, ql / 32, ql, qgp, qs, n, "attention q")) return false;
        if (away) copy((uint8_t *) L.k_cache + (size_t) pos0 * L.k_row, kvx_k + (size_t) pos0 * L.k_row, (size_t) n * L.k_row, D2H);
        pf_mark("attention in");
        const int sub = mla_sub(pf_cap());
        for (int c0 = 0; c0 < n; c0 += sub) {
            const int k = std::min(sub, n - c0);
            const int * pos = posp + c0;
            mla_heads(L, false, qgp + (size_t) c0 * qs, qbufp, nullptr, pos, nullptr, k);
            pf_fine("heads in");
#if defined(TLM_HAS_MLA_R)
            if (mla_r && m.kv_type != KV_F32 && (m.kv_type != KV_F16 || ((uintptr_t) kc % 16 == 0 && L.k_row % 16 == 0))) {
                MlaAttArgs a;
                std::memset(&a, 0, sizeof a);
                a.q = qbufp; a.q_stride = (int64_t) nh * hd; a.cache = kc; a.cell = (int64_t) L.k_row; a.o = mla_op; a.o_stride = (int64_t) nh * kMlaR;
                a.n_head = nh; a.scale = m.kq_scale; a.pos = pos; a.N = k;
                const int QT = mla_r_tokens(nh);
                const dim3 g((unsigned) ((k + QT - 1) / QT), (unsigned) ((nh + kPfAttRows - 1) / kPfAttRows));
                switch (m.kv_type) {
                    case KV_F16:  go("k_mla_attn_r<f16>", k_mla_attn_r<KV_F16>, g, dim3(256), mla_r_smem(), a); break;
                    case KV_Q8_0: go("k_mla_attn_r<q8_0>", k_mla_attn_r<KV_Q8_0>, g, dim3(256), mla_r_smem(), a); break;
                    case KV_Q5_0: go("k_mla_attn_r<q5_0>", k_mla_attn_r<KV_Q5_0>, g, dim3(256), mla_r_smem(), a); break;
                    default:      go("k_mla_attn_r<q4_0>", k_mla_attn_r<KV_Q4_0>, g, dim3(256), mla_r_smem(), a); break;
                }
            } else
#endif
            for (int j = 0; j < k; j += WMAX)
                if (!mla_attend(L, kc, qbufp + (size_t) j * nh * hd, mla_op + (size_t) j * nh * kMlaR, pos + j, nullptr, std::min(WMAX, k - j))) return false;
            pf_fine("attention itself");
            mla_heads(L, true, mla_op, nullptr, oqp + (size_t) c0 * vo / 32, pos, nullptr, k);
            pf_fine("heads out");
        }
        pf_mark("attention");
        return gemm_cut(L.wo, oqp, vo / 32, vo, yp, E, n, "attention out");
    }
    bool mla_shapes() {
        auto bad = [&](const std::string & w) { return fail(w); };
        auto is = [&](const Mat & w, int64_t k, int64_t r) { return w.data && w.ne0 == k && w.ne1 == r && (qtype_ok(w.type) || ftype_ok(w.type)); };
        if (hd != kMlaHD || m.n_rot != kMlaRot || nkv != 1) return bad("latent attention of other sizes than 512 + 64");
        if (m.nope <= 0 || m.nope % 32 || m.nope > 512 || m.v_dim <= 0 || m.v_dim % 64 || mla_qw() > hd || m.v_dim > hd || m.q_lora % 32 || m.kq_scale <= 0) return bad("latent attention of an unexpected size");
        for (const Layer & L : m.layers) {
            const MlaLayer & A = L.mla;
            if (L.kind != ATTENTION || (m.q_lora ? !is(A.wq_a, E, m.q_lora) || !A.q_a_norm : false) || !is(L.wq, m.q_lora ? m.q_lora : E, (int64_t) nh * mla_qw()) || !is(A.wkv_a, E, hd) ||
                !A.kv_a_norm || !is(L.wo, (int64_t) nh * m.v_dim, E) || !L.k_cache) return bad("a latent attention tensor is missing or of an unexpected shape");
            for (const Mat * w : {&A.kb, &A.vb}) if (!w->data || (w->type != T_F16 && w->type != T_F32)) return bad("latent attention matrices that aren't 16-bit or 32-bit");
            if (L.router.data && m.router_sigmoid && !L.router_bias) std::fprintf(stderr, "engine: a sigmoid router without its bias\n");
        }
        return true;
    }
