    // Qwen4's prompt reader with experts in RAM (included inside q4x_engine.cu's class Impl, after nc_prefill.inc, whose plan, buffers and copy queue
    // it uses). Its router reads the streams after the attention mixer, so the picks are known only just before the experts: the first copies run
    // beside the shared expert and the experts in VRAM, later ones beside the batch before. A joined gate/up or the two apart, NVFP4's scales too.
    // TIERLM_Q4X_PREFILL_RAM=0: such prompts are refused, as before (ggml's graph reads them).
    static bool pf_ram_on() { static const bool on = !(std::getenv("TIERLM_Q4X_PREFILL_RAM") && std::getenv("TIERLM_Q4X_PREFILL_RAM")[0] == '0'); return on; }
    int pf_pairs = 0;                                   // most (token, pick) pairs the expert products take at once
    bool pf_none = false;                               // no room for the reader's memory when the engine was made: ggml reads the prompts
    float * xscp = nullptr, * h_xsc = nullptr;          // [4][n_expert]: the scales of a layer's RAM experts, in the plan's order (gate_up, gate, up, down)

    // the shared expert over all n columns, into yshp
    bool pf_shared(const Layer & L, int n) {
        const int F2 = m.n_ff_shexp;
        if (!L.down_s.data) return true;
        if (!gemm_go(L.gate_s, hqp, E / 32, E, shgup, 2 * F2, n, "shared gate") || !gemm_go(L.up_s, hqp, E / 32, E, shgup + F2, 2 * F2, n, "shared up")) return false;
        go("k_moe_swiglu", k_moe_swiglu, dim3((unsigned) ((F2 / 32 + 7) / 8), (unsigned) n), dim3(256), 0, (const float *) shgup, (int64_t) 2 * F2, F2, shactp, (int64_t) F2 / 32);
        return gemm_go(L.down_s, shactp, F2 / 32, F2, yshp, E, n, "shared down");
    }
    // the experts of layer li into ydp at packed positions (minv: where each pair is), and the shared expert. bn: columns a tile; fp4: NVFP4 on the
    // f16 tensor cores. The picks are in selp
    bool pf_experts_ram(int li, const Layer & L, int n, int bn, bool fp4) {
        const int NU = m.n_expert_used, NE = m.n_expert, F = m.n_ff_exp, rxi = ramx_of[(size_t) li];
        copy(h_nsel, selp, (size_t) n * NU * 4, D2H);
        std::string e2;
        if (!err.empty()) return false;
        if (!r_sync(stream, e2)) return fail(e2);       // (so every earlier copy from h_nplan and h_xsc is done too)
        std::memcpy(&ncp_picks[(size_t) li * n * NU], h_nsel, (size_t) n * NU * 4);
        std::vector<PfBatch> bs;
        if (!nc_pf_plan(li, L, n, bn, bs)) return false;
        std::vector<int> ram, x0(bs.size(), 0);         // the RAM batches; each one's first expert in xscp's order
        int nx = 0;
        const Ramx * const rx = rxi >= 0 ? &ramx[(size_t) rxi] : nullptr;
        for (size_t k = 0; k < bs.size(); ++k) {
            if (bs[k].ex.empty()) continue;
            ram.push_back((int) k);
            x0[k] = nx;
            for (const auto & x : bs[k].ex) {
                for (int q = 0; q < 4; ++q) h_xsc[(size_t) q * NE + nx] = rx->sc_id[q].empty() ? 1.0f : rx->sc_id[q][(size_t) x.first];
                ++nx;
            }
        }
        if (nx > 0) for (int q = 0; q < 4; ++q) if (!rx->sc_id[q].empty()) copy(xscp + (size_t) q * NE, h_xsc + (size_t) q * NE, (size_t) nx * 4, H2D);
        const int first = ncp_turn;
        auto ring = [&](size_t i) { return (int) ((first + i) % kNcPfRing); };
        for (size_t i = 0; i < ram.size() && i < (size_t) kNcPfRing; ++i) if (!nc_pf_send(li, bs[(size_t) ram[i]], ring(i))) return false;
        pf_mark("expert plan");
        if (!pf_shared(L, n)) return false;             // (while the first copies are on their way)
        pf_mark("shared expert");
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
        if (fp4) go("k_pf_f16", k_pf_f16, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, (const float *) hp, E, h16p);
#endif
        size_t ri = 0;                                  // RAM batches so far
        for (size_t k = 0; k < bs.size(); ++k) {
            const PfBatch & b = bs[k];
            const bool in_ram = !b.ex.empty();
            const int r = in_ram ? ring(ri) : 0;
            const Mat * const w[4] = {&L.gate_up, &L.gate, &L.up, &L.down};
            const float * const cs[4] = {L.sc_gu, L.sc_gate, L.sc_up, L.sc_down};
            const uint8_t * at[4];
            const float * sc[4];
            for (int q = 0; q < 4; ++q) {
                at[q] = in_ram ? pf_ring_at(r, q) : (const uint8_t *) w[q]->data;
                sc[q] = in_ram ? (rx->sc_id[q].empty() ? nullptr : xscp + (size_t) q * NE + x0[k]) : cs[q];
            }
#if !defined(TLM_HOST_EMU)
            if (in_ram && cudaStreamWaitEvent(stream, ncp_in[r], 0) != cudaSuccess) return fail("the experts' copy queue failed");
#endif
            const int * const idx = mpos + b.p0;
            float * const yd = ydp + (size_t) b.p0 * E;
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
            if (fp4) {
                // part q (and q2 beside it) of this batch's experts
                auto prod = [&](int q, const uint16_t * x, int K, float * y, int64_t ys, const int * in, int q2, float * y2) {
                    GemmArgs p;
                    std::memset(&p, 0, sizeof p);
                    p.w = at[q]; p.row_bytes = (int64_t) w[q]->nb1; p.exp_bytes = (int64_t) w[q]->nb2; p.M = (int) w[q]->ne1; p.K = K; p.in_idx = in; p.y = y; p.y_stride = ys;
                    p.scale = 1.0f; p.exp_scale = sc[q]; p.N = b.np; p.t_exp = mte + b.t0; p.t_p0 = mtp0 + b.t0; p.t_n = mtn + b.t0; p.ntiles = mnt + k;
                    if (!gemm_fp4_ok(p)) return fail("NVFP4 experts of an unexpected layout (TIERLM_Q4X_PREFILL_FP4=0)");
                    go("k_gemm_fp4", k_gemm_fp4, dim3((unsigned) b.nt, (unsigned) ((p.M + kGf4M - 1) / kGf4M), q2 >= 0 ? 2u : 1u), dim3(kGf4Threads), gemm_fp4_smem(), p, x, K,
                       q2 >= 0 ? at[q2] : (const uint8_t *) nullptr, q2 >= 0 ? sc[q2] : (const float *) nullptr, y2);
                    return err.empty();
                };
                const bool both = L.up.nb1 == L.gate.nb1 && L.up.nb2 == L.gate.nb2 && L.up.ne1 == L.gate.ne1 && (uintptr_t) at[2] % 8 == 0;
                if (both ? !prod(1, h16p, E, gup, 2 * F, idx, 2, gup + F)
                         : !prod(1, h16p, E, gup, 2 * F, idx, -1, nullptr) || !prod(2, h16p, E, gup + F, 2 * F, idx, -1, nullptr)) return false;
                go("k_pf_swiglu_f16", k_pf_swiglu_f16, dim3((unsigned) ((F + 255) / 256), (unsigned) b.np), dim3(256), 0, (const float *) gup, (int64_t) 2 * F, F, act16p);
                if (!prod(3, act16p, F, yd, E, nullptr, -1, nullptr)) return false;
            } else
#endif
            {
                PfGrp g{nullptr, b.t0, b.nt, (int) k};
                struct Off { Impl * e; ~Off() { e->pf_grp = nullptr; } } off{this};
                pf_grp = &g;
                if (L.gate_up.nb1 > 0) {
                    g.w = at[0];
                    if (!gemm_go(L.gate_up, hqp, E / 32, E, gup, 2 * F, b.np, "experts gate/up", sc[0], idx, true, bn)) return false;
                } else {
                    g.w = at[1];
                    if (!gemm_go(L.gate, hqp, E / 32, E, gup, 2 * F, b.np, "experts gate", sc[1], idx, true, bn)) return false;
                    g.w = at[2];
                    if (!gemm_go(L.up, hqp, E / 32, E, gup + F, 2 * F, b.np, "experts up", sc[2], idx, true, bn)) return false;
                }
                go("k_moe_swiglu", k_moe_swiglu, dim3((unsigned) ((F / 32 + 7) / 8), (unsigned) b.np), dim3(256), 0, (const float *) gup, (int64_t) 2 * F, F, actp, (int64_t) F / 32);
                g.w = at[3];
                if (!gemm_go(L.down, actp, F / 32, F, yd, E, b.np, "experts down", sc[3], nullptr, true, bn)) return false;
            }
            if (in_ram) {
#if !defined(TLM_HOST_EMU)
                if (cudaEventRecord(ncp_done[r], stream) != cudaSuccess) return fail("the experts' copy queue failed");
#endif
                // the batch that takes this buffer next: its copy can be queued now
                if (ri + kNcPfRing < ram.size() && !nc_pf_send(li, bs[(size_t) ram[ri + kNcPfRing]], r)) return false;
                ++ri;
            }
        }
        ncp_turn = ring(ri);
        (void) fp4;
        return err.empty();
    }
