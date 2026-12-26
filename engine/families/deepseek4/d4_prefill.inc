    // DeepSeek V4's prompts, up to 2,048 tokens at once (included inside q4x_engine.cu's class Impl). TIERLM_D4_PREFILL=1: on (off by default).
    // Inside a layer the streams, the attention and the router are the reply step's own kernels, 16 columns at a time, in order: what a token may see is
    // worked out from its position, and the window's rows and the entries of the columns before it are there by then. The experts are taken once for
    // all columns (pf_experts_ram: from VRAM, RAM or the drive), which is where a prompt's time goes when they don't fit on the card.
    static bool d4_pf_on() { static const bool on = std::getenv("TIERLM_D4_PREFILL") && std::getenv("TIERLM_D4_PREFILL")[0] == '1'; return on; }
    int32_t * h_d4tok = nullptr;                        // pinned: the prompt's tokens (its first layers' experts go by them)

    std::string d4_pf_refuse(int n, int n_logits) const {
        if (!d4_pf_on()) return "DeepSeek V4's prompts are read 16 tokens at a time (TIERLM_D4_PREFILL=1: at once)";
        if (!ramx.empty() && (!pf_ram_on() || (!o.ram_expert && !o.ram_fetch))) return "experts in RAM the engine can't copy itself";
        if (pf_none || !pf_mem) return "no room on the card for the prompt reader's memory";
        if (rope_n) return "positions after a picture";
        if (pfs.size() > 1 || m.n_seq > 1) return "several conversations";
        if (n_logits > 16 || n_logits > n - (n - 1) / 16 * 16) return "logits of more tokens than the last 16 wanted";
        return "";
    }
    // silu(gate) x up, the two held to V4's limit
    void d4_swiglu(const float * gu, int F, A8g * act, int rows, float lim) {
        go("k_d4_pf_swiglu", d4::k_d4_pf_swiglu, dim3((unsigned) ((F / 32 + 7) / 8), (unsigned) rows), dim3(256), 0, gu, (int64_t) 2 * F, F, act, (int64_t) F / 32, lim);
    }
    // the experts of a layer that lies whole in VRAM, into ydp at packed positions (minv)
    bool d4_pf_vram(const Layer & L, int n, int bn) {
        const int NU = m.n_expert_used, NE = m.n_expert, F = m.n_ff_exp, P = n * NU;
        const MoePlan mp{mcnt, mpos, minv, mte, mtp0, mtn, mnt};
        go("k_moe_count", k_moe_count, dim3((unsigned) NE), dim3(256), 0, (const int *) selp, P, mcnt);
        if (bn == 32) go("k_moe_fill<32>", k_moe_fill<32>, dim3((unsigned) NE), dim3(256), 0, (const int *) selp, P, NU, NE, mp);
        else          go("k_moe_fill<64>", k_moe_fill<64>, dim3((unsigned) NE), dim3(256), 0, (const int *) selp, P, NU, NE, mp);
        if (L.gate_up.data) { if (!gemm_go(L.gate_up, hqp, E / 32, E, gup, 2 * F, P, "experts gate/up", L.sc_gu, mpos, true, bn)) return false; }
        else if (!gemm_go(L.gate, hqp, E / 32, E, gup, 2 * F, P, "experts gate", L.sc_gate, mpos, true, bn) ||
                 !gemm_go(L.up, hqp, E / 32, E, gup + F, 2 * F, P, "experts up", L.sc_up, mpos, true, bn)) return false;
        d4_swiglu(gup, F, actp, P, L.d4.clamp);
        return gemm_go(L.down, actp, F / 32, F, ydp, E, P, "experts down", L.sc_down, nullptr, true, bn) && pf_shared(L, n);
    }
    bool d4_record_prefill(int n, int pos0, int n_logits) {
        const int NU = m.n_expert_used, NE = m.n_expert, nch = (n + 15) / 16, bn = n * NU / std::max(1, NE) >= 48 ? 64 : 32;
        const bool in_ram = !ramx.empty();
        pf_save();
        struct Back { Impl & e; ~Back() { e.pf_base(); } } back{*this};
        pf_owed = nullptr;
        pf_sent = 0;
        pf_cpu_ms = pf_cpu_wait = pf_cpu_bytes = 0;
        if (in_ram) ncp_picks.assign((size_t) m.n_layer * n * NU, -1); else ncp_picks.clear();
        pf_inputs(n, pos0);
        copy(ptok, h_d4tok, (size_t) n * 4, H2D);
        pf_mark("embedding");
        int tp = 0;
        for (int li = 0; li < m.n_layer; ++li) {
            const Layer & L = m.layers[(size_t) li];
            for (int k = 0; k < nch; ++k) {
                pf_chunk(k);
                if (!mixer(L.mix_attn, true, 16, "attention mixer") || !d4_attention(L, 16, nullptr, tp)) return false;
            }
            pf_mark("attention");
            for (int k = 0; k < nch; ++k) {
                pf_chunk(k);
                if (!mixer(L.mix_ffn, true, 16, "feed-forward mixer")) return false;
                RouterArgs ra;
                std::memset(&ra, 0, sizeof ra);
                ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1; ra.h = h; ra.h_stride = E; ra.hq = hq; ra.hq_stride = E / 32;
                ra.ne = NE; ra.k = E; ra.topk = NU; ra.mode = RT_SQRT_SOFTPLUS; ra.bias = L.router_bias; ra.renorm = m.expert_renorm ? 1 : 0; ra.wscale = m.expert_scale != 0.0f ? m.expert_scale : 1.0f;
                ra.table = L.d4.table; ra.tok = ptok + (size_t) k * 16;
                ra.logits = rlog; ra.cnt = rcnt; ra.sel = sel; ra.wsel = wsel; ra.n_dev = &cur->n;
                const dim3 g((unsigned) router_x_blocks(ra));
                if (L.router.type == T_F32) go("k_router_x<T_F32,16,V4>", k_router_x<T_F32, 16, true>, g, dim3(kRxThreads), 0, ra);
                else if (L.router.type == T_F16) go("k_router_x<T_F16,16,V4>", k_router_x<T_F16, 16, true>, g, dim3(kRxThreads), 0, ra);
                else go("k_router_x<T_BF16,16,V4>", k_router_x<T_BF16, 16, true>, g, dim3(kRxThreads), 0, ra);
            }
            pf_base();
            pf_mark("mixer and router");
            if (in_ram ? !pf_experts_ram(li, L, n, bn, false) : !d4_pf_vram(L, n, bn)) return false;
            pf_mark("experts");
            MoeCombArgs cb;
            std::memset(&cb, 0, sizeof cb);
            cb.yd = ydp; cb.yd_stride = E; cb.inv = minv; cb.wsel = wselp; cb.ysh = yshp; cb.ysh_stride = E; cb.y = yp; cb.y_stride = E; cb.E = E; cb.topk = NU;
            go("k_moe_combine", k_moe_combine, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, cb);
            pf_owed = yp;
            pf_settle(n);                               // (into the streams, by the shares the mixer gave)
            pf_mark("sum");
            if (!err.empty()) return false;
        }
        const int kl = nch - 1, wl = n - 16 * kl;
        pf_chunk(kl);
        if (!mixer(m.out, false, wl, "last mixer") ||
            !products({{m.head, wseg(m.head, WE_STORE, logits, vstride, 1.0f, 0, m.n_vocab)}}, hq, E / 32, E, wl, "output head")) return false;
        pf_base();
        copy(h_logits, logits + (size_t) (wl - n_logits) * vstride, (size_t) n_logits * vstride * 4, D2H);
        return err.empty();
    }
