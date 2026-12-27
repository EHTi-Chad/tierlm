    // Inkling 2's prompts, up to 2,048 tokens at once (included inside q4x_engine.cu's class Impl). TIERLM_INK_PREFILL=0: off, 16 tokens at a time.
    // A layer's visit has two halves. The first (the mixing over the depth, the gates, attention, the convolutions) runs in pieces of ink_ps tokens, in
    // order: what a token sees is worked out from its position, and the pieces before it have left their keys, values and last inputs behind, as a
    // reply's windows do. The experts then take all the tokens together (pf_experts_ram): that is where copying from RAM costs, and the loop's layers
    // are visited three times. TIERLM_INK_PIECE=n: tokens a piece.
    static bool ink_pf_on() { static const bool on = !(std::getenv("TIERLM_INK_PREFILL") && std::getenv("TIERLM_INK_PREFILL")[0] == '0'); return on; }
    std::vector<float *> inkp_b;                        // the stream's buffers [N][E]; the first is Xp
    float * inkp_h[3] = {}, * inkp_c[3] = {}, * inkp_g[3] = {}, * inkp_m[4] = {}, * inkp_ci[3] = {}, * inkp_mi[4] = {};     // a piece's
    A8g * inkp_hq[3] = {}, * inkp_oq = nullptr;
    float * inkp_raw = nullptr, * inkp_bias = nullptr, * inkp_d = nullptr, * inkp_y = nullptr, * inkp_q = nullptr, * inkp_rel = nullptr;
    int ink_ps = 0;
    const int32_t * prefill_later_picks() const override { return ink_later.empty() ? nullptr : ink_later.data(); }

    // which buffer holds what as the layers go by (ink_body's bookkeeping, by number)
    struct InkChain {
        std::vector<int> blocks, before, bank;
        int x = 0, pre = -1, last = -1, most = 1;
        int fresh() {
            for (int i = 0;; ++i) {
                bool used = i == x || i == pre || i == last;
                for (const auto * v : {&blocks, &before, &bank}) for (int b : *v) used = used || b == i;
                if (!used) { most = std::max(most, i + 1); return i; }
            }
        }
        void loop_in(bool later) {
            if (!later) { pre = x; before = blocks; return; }
            bank.assign(blocks.begin() + (long) before.size() + 1, blocks.end());
            last = x; x = pre; blocks = before;
        }
        void loop_out() { bank.clear(); before.clear(); last = pre = -1; }
        void start() { blocks.push_back(x); x = fresh(); }
    };
    template <class V> bool ink_visits(V && v) {        // every visit in order: v(layer, pass, the loop is over)
        for (int li = 0; li < m.ink_lo; ++li) if (!v(li, 0, false)) return false;
        for (int p = 0; p < m.ink_passes; ++p) for (int li = m.ink_lo; li < m.ink_hi; ++li) if (!v(li, p, false)) return false;
        for (int li = m.ink_hi; li < m.n_layer; ++li) if (!v(li, 0, li == m.ink_hi)) return false;
        return true;
    }
    int ink_pf_bufs() {
        InkChain c;
        ink_visits([&](int li, int pass, bool out) {
            if (out) c.loop_out();
            if (li == m.ink_lo && m.ink_passes > 1) c.loop_in(pass > 0);
            if (li % m.ink_block == 0) c.start();
            return true;
        });
        return c.most;
    }
    template <class T> void ink_pf_list(int N, T && take) {
        const char * e = std::getenv("TIERLM_INK_PIECE");
        const size_t S = (size_t) (ink_ps = std::min(N, std::max(32, (e ? std::atoi(e) : 512) / 16 * 16))), f = sizeof(float), q = sizeof(A8g);
        inkp_b.assign((size_t) ink_pf_bufs(), nullptr);
        for (size_t i = 1; i < inkp_b.size(); ++i) take((void **) &inkp_b[i], (size_t) N * E * f);
        for (int j = 0; j < 3; ++j) {
            take((void **) &inkp_h[j], S * E * f); take((void **) &inkp_hq[j], S * E / 32 * q); take((void **) &inkp_c[j], S * E * f); take((void **) &inkp_g[j], S * E * f);
            take((void **) &inkp_ci[j], S * f);
        }
        for (int j = 0; j < 4; ++j) { take((void **) &inkp_m[j], S * E * f); take((void **) &inkp_mi[j], S * f); }
        take((void **) &inkp_raw, S * ink_rs() * f); take((void **) &inkp_bias, S * nh * std::max(m.ink_ext, m.n_swa) * f); take((void **) &inkp_d, S * 3 * kInkRank * f);
        take((void **) &inkp_y, S * E * f); take((void **) &inkp_q, S * nh * hd * f); take((void **) &inkp_rel, S * nh * m.ink_rd * f); take((void **) &inkp_oq, S * nh * hd / 32 * q); take((void **) &ink_rin, (size_t) kInkRing * ink_ch() * f);
    }
    std::string ink_pf_refuse(int n, int n_logits) const {
        if (!ink_pf_on()) return "Inkling 2's prompts are read 16 tokens at a time (TIERLM_INK_PREFILL=0)";
        if (!ramx.empty() && (!pf_ram_on() || (!o.ram_expert && !o.ram_fetch))) return "experts in RAM the engine can't copy itself";
        if (pf_none || !pf_mem) return "no room on the card for the prompt reader's memory";
        if (rope_n) return "positions after a picture";
        if (pfs.size() > 1 || m.n_seq > 1) return "several conversations";
        if (n_logits > 16 || n_logits > n - (n - 1) / 16 * 16) return "logits of more tokens than the last 16 wanted";
        for (const Layer & L : m.layers) if (!L.ink.full && L.ink.ring && L.ink.ring < m.n_swa + n) return "a sliding window's ring too small for a prompt's piece";
        return "";
    }
    void ink_pf_act(const float * gu, int F, int rows, A8g * act, uint16_t * act16) {
        go("k_ink_pf_act", k_ink_pf_act, dim3((unsigned) ((F + 255) / 256), (unsigned) rows), dim3(256), 0, gu, F, m.situ_b, m.situ_lb, act, act16);
    }
    // ink_gates for a piece. TIERLM_INK_GATES=0: a reply's kernels
    bool ink_pf_gates(const InkLayer & I, int first, int cnt, bool one, int w) {
        static const bool on = !(std::getenv("TIERLM_INK_GATES") && std::getenv("TIERLM_INK_GATES")[0] == '0');
        const int rk = E / kPfRtK;
        if (!on || E % kPfRtK || (size_t) 2 * rk * w * kInkRank > (size_t) pf_max * E) return ink_gates(I, first, cnt, one, w);
        for (int i = 0; i < cnt; ++i) {
            const int s = first + i, c = one ? 0 : i, T = I.down[s].type;
            const size_t wb = T == T_F32 ? 4 : 2;
            const uint8_t * dw = (const uint8_t *) I.down[s].data, * gw = (const uint8_t *) I.gain[s].data, * fw = (const uint8_t *) I.forget[s].data;
            float * const pb = gp + (size_t) rk * w * kInkRank;
            const dim3 rg((unsigned) ((w + 31) / 32), 1, (unsigned) rk), gg((unsigned) (E / 256), (unsigned) ((w + 15) / 16));
            const int64_t rb = (int64_t) (2 * E * wb);
            switch (T) {
#define X(T) case T: go("k_pf_router<" #T ">", k_pf_router<T>, rg, dim3(256), 0, dw, rb, (const float *) ink_c[c], E, kInkRank, w, gp); \
                     go("k_pf_router<" #T ">", k_pf_router<T>, rg, dim3(256), 0, dw + E * wb, rb, (const float *) ink_m[s], E, kInkRank, w, pb); \
                     go("k_ink_pf_down_sum", k_ink_pf_down_sum, dim3(1, (unsigned) w), dim3(kInkRank), 0, (const float *) gp, (const float *) pb, rk, w, (const float *) ink_ci[c], (const float *) ink_mi[s], ink_d); \
                     go("k_ink_pf_gate<" #T ">", k_ink_pf_gate<T>, gg, dim3(256), 0, gw, fw, (const float *) ink_d, (const float *) ink_c[c], (const float *) ink_m[s], ink_g[i], E, w); break;
                X(T_BF16) X(T_F16) X(T_F32)
#undef X
                default: return fail("Inkling 2: loop gates of an unexpected type");
            }
        }
        return err.empty();
    }
    // ink_attention for a piece of w tokens
    bool ink_pf_attention(const Layer & L, int pass, bool apart, int w) {
        const InkLayer & I = L.ink;
        const int rs = ink_rs(), QS = nh * hd, KS = nkv * hd, K = m.ink_conv;
        float * const q = ink_raw, * const gt = q + QS, * const rel = gt + QS, * const sk = rel + nh * m.ink_rd, * const k = sk + nh, * const v = k + KS, * const dk = v + KS, * const dv = dk + nkv * K;
        const int rk = E / kPfRtK;
        // (a float matrix of few rows: in pieces of K over the whole card, as many columns at a time as gp has room for; else a handful of blocks would do all of it)
        auto mul = [&](const Mat & M, int in, float * y) {
            const int r = (int) M.ne1, most = std::min(w, (int) ((size_t) pf_max * E / ((size_t) rk * r)) / 32 * 32);
            if (ftype_ok(M.type) && r <= 1024 && E % kPfRtK == 0 && most >= 32) {
                const uint8_t * const d = (const uint8_t *) M.data;
                for (int c0 = 0; c0 < w; c0 += most) {
                    const int n = std::min(most, w - c0);
                    const dim3 g((unsigned) ((n + 31) / 32), (unsigned) ((r + 63) / 64), (unsigned) rk);
                    const float * const x = ink_h[apart ? in : 0] + (size_t) c0 * E;
                    if (M.type == T_F32) go("k_pf_router<F32>", k_pf_router<T_F32>, g, dim3(256), 0, d, (int64_t) M.nb1, x, E, r, n, gp);
                    else if (M.type == T_F16) go("k_pf_router<F16>", k_pf_router<T_F16>, g, dim3(256), 0, d, (int64_t) M.nb1, x, E, r, n, gp);
                    else go("k_pf_router<BF16>", k_pf_router<T_BF16>, g, dim3(256), 0, d, (int64_t) M.nb1, x, E, r, n, gp);
                    go("k_pf_router_sum", k_pf_router_sum, dim3((unsigned) ((r + 255) / 256), (unsigned) n), dim3(256), 0, (const float *) gp, rk, r, n, y + (size_t) c0 * rs, rs);
                }
                return err.empty();
            }
            return gemm_go(M, ink_hq[apart ? in : 0], E / 32, E, y, rs, w, "attention in");
        };
        if (!mul(L.wq, 0, q) || !mul(I.gate, 0, gt)) return false;
        pf_fine("in: q, gate");
        if (!mul(I.rel, 0, rel) || !mul(I.sink, 0, sk)) return false;
        pf_fine("in: rel, sink");
        if (!mul(L.wk, 1, k) || !mul(L.wv, 2, v)) return false;
        if (I.full && (!mul(I.kcp, 1, dk) || !mul(I.vcp, 2, dv))) return false;
        pf_mark("attention in");
        InkPrepArgs p;
        std::memset(&p, 0, sizeof p);
        p.q = q; p.rel = rel; p.k = k; p.v = v; p.dk = I.full ? dk : nullptr; p.dv = I.full ? dv : nullptr; p.stride = rs; p.qclip = I.qclip; p.relclip = I.relclip; p.table = I.relb;
        p.kconv = I.kconv; p.vconv = I.vconv; p.ring = I.st[(size_t) pass]; p.ring_in = ink_ring_in(p.ring, 2 * KS); p.ring_stride = ink_ch(); p.K = K; p.n = ink_n;
        p.k_cache = (uint8_t *) I.kc[(size_t) pass]; p.v_cache = (uint8_t *) I.vc[(size_t) pass]; p.k_cell = (int64_t) L.k_row; p.v_cell = (int64_t) L.v_row; p.kv_type = m.kv_type; p.kv_ring = I.ring;
        p.qbuf = inkp_q; p.bias = ink_bias; p.n_head = nh; p.n_kv = nkv; p.hd = hd; p.rd = m.ink_rd; p.ext = I.full ? m.ink_ext : m.n_swa;
        p.qk_clip = m.ink_qk; p.rel_clip = m.ink_rclip; p.eps = m.rms_eps; p.pos = ink_pos; p.n_dev = &cur->n;
        static const bool wide = !(std::getenv("TIERLM_INK_BIAS") && std::getenv("TIERLM_INK_BIAS")[0] == '0');    // (=0: a reply's way, a head at a time)
        if (wide && nh <= kInkBiasH && m.ink_rd <= kInkBiasR) p.rel_out = inkp_rel;
        go("k_ink_prep", k_ink_prep, dim3((unsigned) (nh + 2 * nkv), (unsigned) w), dim3(hd), 0, p);
        if (p.rel_out) go("k_ink_pf_bias", k_ink_pf_bias, dim3((unsigned) ((p.ext + 255) / 256), (unsigned) w), dim3(256), 0, (const float *) inkp_rel, I.relb, ink_bias, nh, m.ink_rd, p.ext, ink_pos);
        pf_fine("attention prep");
        InkPfAttArgs t;
        std::memset(&t, 0, sizeof t);
        t.q = inkp_q; t.bias = ink_bias; t.ext = p.ext; t.k_cache = p.k_cache; t.v_cache = p.v_cache; t.k_cell = p.k_cell; t.v_cell = p.v_cell; t.sink = sk; t.gate = gt; t.stride = rs;
        t.oq = inkp_oq; t.oq_stride = QS / 32; t.n_head = nh; t.n_kv = nkv; t.n = w; t.window = I.full ? 0 : m.n_swa; t.kv_ring = I.ring;
        t.scale = 1.0f / std::sqrt((float) hd); t.floor_ = m.ink_floor; t.alpha = I.full ? m.ink_alpha : 0.0f; t.pos = ink_pos;
        const int QT = kPfAttRows / (nh / nkv);
        const dim3 ag((unsigned) ((w + QT - 1) / QT), (unsigned) nkv);
        switch (m.kv_type) {
#define X(KV, NM) case KV: go("k_ink_pf_attn<128," NM ">", k_ink_pf_attn<128, KV>, ag, dim3(256), pf_attn_smem(128), t); break;
            KV_TYPES(X)
#undef X
            default: return fail("a context memory of a type the engine doesn't have");
        }
        pf_mark(I.full ? "attention, whole chat" : "attention, window");
        return gemm_go(L.wo, inkp_oq, QS / 32, QS, ink_y, E, w, "attention out");
    }
    // the experts on every column of hp / hqp into yp, before their convolution
    bool ink_pf_experts(int li, int pass, const Layer & L, int n) {
        const int NU = m.n_expert_used, NE = m.n_expert, F = m.n_ff_exp;
        if (!nm_pf_router(L, NE, n)) return err.empty() ? fail("Inkling 2: the router isn't as expected") : false;
        RouterArgs ra;
        std::memset(&ra, 0, sizeof ra);
        ra.ne = NE; ra.k = E; ra.topk = NU; ra.mode = RT_SIGMOID; ra.bias = L.router_bias; ra.renorm = 1; ra.wscale = m.expert_scale; ra.logits = rlogp; ra.sel = selp; ra.wsel = wselp;
        go("k_pf_pick", k_pf_pick, dim3((unsigned) ((n + 7) / 8)), dim3(256), 0, ra, n);
        pf_mark("router");
        const Mat & gm = L.gate_up.nb1 > 0 ? L.gate_up : L.gate;
        const bool fp4 = pf_fp4 && gm.type == T_NVFP4 && L.down.type == T_NVFP4 && (L.gate_up.nb1 > 0 || L.up.type == T_NVFP4) && E % 128 == 0 && F % 128 == 0;
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
        if (fp4 && (nv4 & NV_DOWN)) return fail("Inkling 2's experts don't take native 4-bit inputs (TIERLM_Q4X_PREFILL_NV4)");
#endif
        struct Again { int & b; ~Again() { b = -1; } } again{ink_again};
        if (pass > 0) ink_again = (pass - 1) * (m.ink_hi - m.ink_lo) + li - m.ink_lo;
        if (!pf_experts_ram(li, L, n, !fp4 && n * NU / NE >= 48 ? 64 : 32, fp4)) return false;
        pf_mark(fp4 ? "experts" : "experts, plain product");
        MoeCombArgs cb;
        std::memset(&cb, 0, sizeof cb);
        cb.yd = ydp; cb.yd_stride = E; cb.inv = minv; cb.wsel = wselp; cb.y = yp; cb.y_stride = E; cb.E = E; cb.topk = NU;
        go("k_moe_combine", k_moe_combine, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, cb);
        return err.empty();
    }
    bool ink_record_prefill(int n, int pos0, int n_logits) {
        pf_save();
        // the recipe's buffers, a piece's size, while the prompt is read
        struct Bufs { float * h[3], * c[3], * g[3], * m[4], * ci[3], * mi[4], * raw, * bias, * d, * y; A8g * hq[3]; };
        auto swap_in = [&](Bufs & b) {
            for (int j = 0; j < 3; ++j) { std::swap(ink_h[j], b.h[j]); std::swap(ink_c[j], b.c[j]); std::swap(ink_g[j], b.g[j]); std::swap(ink_ci[j], b.ci[j]); std::swap(ink_hq[j], b.hq[j]); }
            for (int j = 0; j < 4; ++j) { std::swap(ink_m[j], b.m[j]); std::swap(ink_mi[j], b.mi[j]); }
            std::swap(ink_raw, b.raw); std::swap(ink_bias, b.bias); std::swap(ink_d, b.d); std::swap(ink_y, b.y);
        };
        Bufs bf;
        for (int j = 0; j < 3; ++j) { bf.h[j] = inkp_h[j]; bf.c[j] = inkp_c[j]; bf.g[j] = inkp_g[j]; bf.ci[j] = inkp_ci[j]; bf.hq[j] = inkp_hq[j]; }
        for (int j = 0; j < 4; ++j) { bf.m[j] = inkp_m[j]; bf.mi[j] = inkp_mi[j]; }
        bf.raw = inkp_raw; bf.bias = inkp_bias; bf.d = inkp_d; bf.y = inkp_y;
        swap_in(bf);
        struct Back { std::function<void()> f; ~Back() { f(); } } back{[&] { swap_in(bf); ink_n = 0; ink_pos = nullptr; pf_base(); }};
        pf_sent = 0;
        pf_cpu_ms = pf_cpu_wait = pf_cpu_bytes = 0;
        ncp_picks.assign((size_t) m.n_layer * n * m.n_expert_used, -1);
        ink_later.assign((size_t) std::max(0, m.ink_passes - 1) * (m.ink_hi - m.ink_lo) * n * m.n_expert_used, -1);
        inkp_b[0] = Xp;
        pf_inputs(n, pos0);
        InkChain ch;
        InkOut y;                                       // the last experts' output, every column's, not yet in the stream
        // f(first column, columns) for every piece, in order
        auto pieces = [&](auto && f) {
            for (int c0 = 0; c0 < n; c0 += ink_ps) {
                ink_n = std::min(ink_ps, n - c0);
                ink_pos = posp + c0;
                if (!f((size_t) c0, ink_n)) return false;
            }
            return true;
        };
        auto at = [&](int b, size_t c0) { return inkp_b[(size_t) b] + c0 * E; };
        auto rows = [&](const std::vector<int> & v, size_t c0) { std::vector<const float *> r; for (int b : v) r.push_back(at(b, c0)); return r; };
        auto owed = [&](size_t c0) { InkOut r = y; if (r.y) r.y += c0 * E; return r; };
        if (!pieces([&](size_t c0, int w) { ink_norm({{at(0, c0), m.ink_tok_norm, at(0, c0), nullptr}}, w); return err.empty(); })) return false;
        pf_mark("embedding");
        const bool ok = ink_visits([&](int li, int pass, bool out) -> bool {
            const Layer & L = m.layers[(size_t) li];
            const InkLayer & I = L.ink;
            const bool later = pass > 0;
            if (out) ch.loop_out();
            if (li == m.ink_lo && m.ink_passes > 1) {
                if (later) {                            // the pass before ends
                    if (!pieces([&](size_t c0, int w) { return ink_turn(owed(c0), at(ch.x, c0), at(ch.x, c0), {}, {}, w); })) return false;
                    y = InkOut{};
                }
                ch.loop_in(later);
            }
            const int nq = I.full ? 3 : 1, x0 = ch.x;
            const std::vector<int> bl = ch.blocks;
            const bool start = li % m.ink_block == 0;
            if (start) ch.start();
            float * const ring = I.st[(size_t) pass] + 2 * nkv * hd;
            if (!pieces([&](size_t c0, int w) -> bool {
                if (li == 0) {
                    std::vector<InkNorm> s;
                    for (int j = 0; j < nq; ++j) s.push_back({at(x0, c0), I.norm[j], ink_h[j], ink_hq[j]});
                    ink_norm(s, w);
                } else {
                    std::vector<InkMix> mx;
                    for (int j = 0; j < nq; ++j) mx.push_back(later ? InkMix{I.ares + (size_t) j * E, nullptr, ink_c[j], nullptr, ink_ci[j]} : InkMix{I.ares + (size_t) j * E, I.norm[j], ink_h[j], ink_hq[j], nullptr});
                    if (!ink_turn(owed(c0), at(x0, c0), at(x0, c0), rows(bl, c0), mx, w)) return false;
                }
                pf_fine("mix 1");
                if (later) {
                    std::vector<InkMix> mx;
                    for (int j = 0; j < 4; ++j) mx.push_back({I.msgq + (size_t) j * E, nullptr, ink_m[j], nullptr, ink_mi[j]});
                    if (!ink_turn(InkOut{}, at(ch.last, c0), nullptr, rows(ch.bank, c0), mx, w)) return false;
                    pf_fine("messages");
                    if (!ink_pf_gates(I, 0, 3, !I.full, w)) return false;
                    pf_fine("gates");
                    ink_norm({{ink_g[0], I.norm[0], ink_h[0], ink_hq[0]}, {ink_g[1], I.norm[1], ink_h[1], ink_hq[1]}, {ink_g[2], I.norm[2], ink_h[2], ink_hq[2]}}, w);
                }
                pf_mark("mixing before attention");
                if (!ink_pf_attention(L, pass, later || I.full, w)) return false;
                pf_mark("attention out");
                float * const hw = hp + c0 * E;
                A8g * const hqw = hqp + c0 * E / 32;
                if (!ink_turn(InkOut{ink_y, I.aconv, ring}, start ? nullptr : at(x0, c0), at(ch.x, c0), rows(ch.blocks, c0),
                              {later ? InkMix{I.fres, nullptr, ink_c[0], nullptr, ink_ci[0]} : InkMix{I.fres, I.ffn_norm, hw, hqw, nullptr}}, w)) return false;
                if (later) {
                    pf_fine("mix 2");
                    if (!ink_pf_gates(I, 3, 1, true, w)) return false;
                    pf_fine("gate 4");
                    ink_norm({{ink_g[0], I.ffn_norm, hw, hqw}}, w);
                }
                pf_mark("mixing before experts");
                return err.empty();
            })) return false;
            y = InkOut{yp, I.fconv, ring + E};
            return ink_pf_experts(li, pass, L, n);
        });
        if (!ok) return false;
        if (m.ink_hi >= m.n_layer) ch.loop_out();
        if (!pieces([&](size_t c0, int w) { return ink_turn(owed(c0), at(ch.x, c0), at(ch.x, c0), rows(ch.blocks, c0), {{m.ink_out_q, m.out.norm, hp + c0 * E, hqp + c0 * E / 32, nullptr}}, w); })) return false;
        const int kl = (n + 15) / 16 - 1, wl = n - 16 * kl;
        cur = pfst + kl;
        if (!products({{m.head, wseg(m.head, WE_STORE, logits, vstride, 1.0f, 0, m.n_vocab)}}, hqp + (size_t) kl * 16 * (E / 32), E / 32, E, wl, "output head")) return false;
        if (m.final_softcap > 0.0f) go("k_ink_cap", k_ink_cap, dim3((unsigned) (m.n_vocab / 256 + 1), (unsigned) wl), dim3(256), 0, logits, vstride, m.n_vocab, m.final_softcap, (const int *) &cur->n);
        copy(h_logits, logits + (size_t) (wl - n_logits) * vstride, (size_t) n_logits * vstride * 4, D2H);
        return err.empty();
    }
