    // Qwen4's prompt reader with experts in RAM (included inside q4x_engine.cu's class Impl, after nc_prefill.inc, whose plan, buffers and copy queue
    // it uses). Its router reads the streams after the attention mixer, so the picks are known only just before the experts: the first copies run
    // beside the shared expert and the experts in VRAM, later ones beside the batch before. A joined gate/up or the two apart, NVFP4's scales too.
    // TIERLM_Q4X_PREFILL_RAM=0: such prompts are refused, and read 16 tokens at a time.
    static bool pf_ram_on() { static const bool on = !(std::getenv("TIERLM_Q4X_PREFILL_RAM") && std::getenv("TIERLM_Q4X_PREFILL_RAM")[0] == '0'); return on; }
    std::vector<int32_t> ink_later;
    int ink_again = -1;                                 // (Inkling 2: a later pass over the same layer: its row in ink_later)
    int pf_pairs = 0;                                   // most (token, pick) pairs the expert products take at once
    bool pf_none = false;                               // no room for the reader's memory when the engine was made: prompts are read 16 tokens at a time
    float * xscp = nullptr, * h_xsc = nullptr;          // [4][n_expert]: the scales of a layer's RAM experts, in the plan's order (gate_up, gate, up, down)

    // Experts in RAM that few tokens picked are worked out on the processor, beside the card's work: copying a whole expert over for one token takes
    // longer than reading it where it lies. Each layer's are shared out so both sides should end together, the most picked ones to the card first.
    // Off by default, never run yet. TIERLM_Q4X_PREFILL_CPU=n: on, the processor takes only those of at most n tokens. TIERLM_Q4X_PREFILL_BUS: GB/s of a copy
    static constexpr int kPfCpuPairs = 4096;            // most pairs a layer
    float * h_cx = nullptr, * h_cy = nullptr;           // pinned: the experts' inputs [n][E], the processor's results [kPfCpuPairs][E]
    double pf_cpu_rate = 40e6, pf_cpu_ms = 0, pf_cpu_wait = 0, pf_cpu_bytes = 0;   // bytes a ms, learned; the last prompt's sums
    std::vector<int32_t> pfc_e, pfc_t;                  // the pairs, in the plan's order
    static int pf_cpu_most() { static const int v = std::getenv("TIERLM_Q4X_PREFILL_CPU") ? std::atoi(std::getenv("TIERLM_Q4X_PREFILL_CPU")) : 0; return v; }
    bool pf_cpu_on() const { return h_cx && o.ram_pairs && (o.ram_expert || (o.ram_fetch && o.ram_here && o.ram_used)) && pf_cpu_most() > 0; }
    static double pf_cpu_work(double bytes, int cnt) { return bytes * (1.0 + 0.25 * (cnt - 1)); }     // (a token more of an expert already read costs less)
    // which of layer li's picked experts go to the processor (pf_on_cpu); their pairs
    int pf_cpu_share(int li, const Layer & L, int n, double & work) {
        static const double bus = 1e6 * (std::getenv("TIERLM_Q4X_PREFILL_BUS") ? std::max(1.0, std::atof(std::getenv("TIERLM_Q4X_PREFILL_BUS"))) : 14.0);
        const int NE = m.n_expert, P = n * m.n_expert_used;
        pf_on_cpu.assign((size_t) NE, 0);
        work = 0;
        const int32_t * so = ramx[(size_t) ramx_of[(size_t) li]].so_host.data();
        std::vector<int> cnt((size_t) NE, 0), ex;
        for (int i = 0; i < P; ++i) if (h_nsel[i] >= 0 && h_nsel[i] < NE) ++cnt[(size_t) h_nsel[i]];
        const double bytes = (double) L.gate_up.nb2 * (L.gate_up.nb1 > 0) + (double) L.gate.nb2 * (L.gate_up.nb1 == 0) + (double) L.up.nb2 * (L.gate_up.nb1 == 0) + (double) L.down.nb2;
        int pairs = 0;
        double card = 0;                                // ms of copying (an expert on the drive always goes to the card)
        for (int e = 0; e < NE; ++e) if (cnt[(size_t) e] && so[e] < 0) {
            if (o.ram_fetch && !o.ram_here(o.ram_expert_user, li, e)) { card += bytes / bus; continue; }
            ex.push_back(e); pairs += cnt[(size_t) e]; work += pf_cpu_work(bytes, cnt[(size_t) e]); }
        std::stable_sort(ex.begin(), ex.end(), [&](int a, int b) { return cnt[(size_t) a] > cnt[(size_t) b]; });
        size_t k = 0;
        for (; k < ex.size(); ++k) {
            const int c = cnt[(size_t) ex[k]];
            const double left = work - pf_cpu_work(bytes, c);
            card += bytes / bus;
            if (c <= pf_cpu_most() && pairs <= kPfCpuPairs && std::max(card, left / pf_cpu_rate) >= work / pf_cpu_rate) break;
            work = left; pairs -= c;
        }
        if (o.ram_fetch && k < ex.size()) o.ram_used(o.ram_expert_user, li, ex.data() + k, (int) (ex.size() - k));
        for (; k < ex.size(); ++k) { pf_on_cpu[(size_t) ex[k]] = 1; pf_cpu_bytes += bytes; }
        return pairs;
    }
    // the shared expert over all n columns, into yshp
    bool pf_shared(const Layer & L, int n) {
        const int F2 = m.mla && L.down_s.data ? (int) L.down_s.ne0 : m.n_ff_shexp;      // (a dense first layer's own width)
        if (!L.down_s.data) return true;
        if (!gemm_cut(L.gate_s, hqp, E / 32, E, shgup, 2 * F2, n, "shared gate") || !gemm_cut(L.up_s, hqp, E / 32, E, shgup + F2, 2 * F2, n, "shared up")) return false;
        if (m.g4 && !m.muse) go("k_pf_geglu", g4::k_pf_geglu, dim3((unsigned) ((F2 / 32 + 7) / 8), (unsigned) n), dim3(256), 0, (const float *) shgup, (int64_t) 2 * F2, F2, shactp, (int64_t) F2 / 32);
        else if (m.d4) d4_swiglu(shgup, F2, shactp, n, L.d4.clamp_s);
        else go("k_moe_swiglu", k_moe_swiglu, dim3((unsigned) ((F2 / 32 + 7) / 8), (unsigned) n), dim3(256), 0, (const float *) shgup, (int64_t) 2 * F2, F2, shactp, (int64_t) F2 / 32);
        return gemm_cut(L.down_s, shactp, F2 / 32, F2, yshp, E, n, "shared down");
    }
    // the experts of layer li into ydp at packed positions (minv: where each pair is), and the shared expert. bn: columns a tile; fp4: NVFP4 on the
    // f16 tensor cores. The picks are in selp
    bool pf_experts_ram(int li, const Layer & L, int n, int bn, bool fp4) {
        const int NU = m.n_expert_used, NE = m.n_expert, F = m.n_ff_exp, rxi = ramx_of[(size_t) li];
        const bool cpu = rxi >= 0 && pf_cpu_on();
        copy(h_nsel, selp, (size_t) n * NU * 4, D2H);
        if (cpu) copy(h_cx, hp, (size_t) n * E * 4, D2H);
        std::string e2;
        if (!err.empty()) return false;
        if (!r_sync(stream, e2)) return fail(e2);       // (so every earlier copy from h_nplan and h_xsc is done too)
        std::memcpy(ink_again >= 0 ? &ink_later[(size_t) ink_again * n * NU] : &ncp_picks[(size_t) li * n * NU], h_nsel, (size_t) n * NU * 4);
        std::vector<PfBatch> bs;
        double work = 0;
        const bool ah = pfa_use(li);                    // (this layer's experts in RAM went ahead of the picks, into the ring's places: q4x_prefill_ahead.inc)
        const int cpairs = cpu ? pf_cpu_share(li, L, n, work) : 0, cp0 = n * NU - cpairs;
        struct CpuJob { Impl & e; size_t no = 0; ~CpuJob() { if (no) e.pf_cpu.wait(no); e.pf_on_cpu.clear(); } } job{*this};      // (never left running)
        if (!nc_pf_plan(li, L, n, bn, bs)) return false;
        if (cpairs > 0) {
            const int * const pos = h_nplan, * const inv = pos + n * NU;
            pfc_e.resize((size_t) cpairs); pfc_t.resize((size_t) cpairs);
            for (int i = 0; i < n * NU; ++i) if (inv[i] >= cp0) { pfc_e[(size_t) (inv[i] - cp0)] = h_nsel[i]; pfc_t[(size_t) (inv[i] - cp0)] = i / NU; }
            job.no = pf_cpu.push([this, li, n, cpairs, work]() -> std::string {
                const double t0 = now_ms();
                if (!o.ram_pairs(o.ram_expert_user, li, n, h_cx, cpairs, pfc_e.data(), pfc_t.data(), h_cy)) return "the processor couldn't work out a prompt's experts";
                const double t = now_ms() - t0;
                pf_cpu_ms += t;
                if (t > 0) pf_cpu_rate = std::min(400e6, std::max(4e6, 0.9 * pf_cpu_rate + 0.1 * work / t));
                return "";
            });
        }
        std::vector<int> ram, x0(bs.size(), 0);         // the RAM batches; each one's first expert in xscp's order
        int nx = 0, nl = 0;
        std::vector<int> l0(bs.size(), 0);              // (sent after the picks: the batch's first scale in the second half of h_xsc)
        if (ah && pfa_poison()) std::fill(h_xsc, h_xsc + (size_t) 4 * NE, std::nanf(""));     // (test: a scale nobody set)
        const Ramx * const rx = rxi >= 0 ? &ramx[(size_t) rxi] : nullptr;
        for (size_t k = 0; k < bs.size(); ++k) {
            if (bs[k].ex.empty()) continue;
            ram.push_back((int) k);
            x0[k] = nx;
            for (const auto & x : bs[k].ex) {
                // (sent ahead: the scales by the ring's place, as the tiles index them. Sent after the picks: a place may be one an earlier batch of
                // this layer still reads its scale from, so those go to the card in the stream's order, just before the batch's launches)
                const size_t to = bs[k].ahead == 2 ? (size_t) 4 * NE + nl : (size_t) (ah ? x.second : nx);
                for (int q = 0; q < 4; ++q) h_xsc[(size_t) q * NE + to] = rx->sc_id[q].empty() ? 1.0f : rx->sc_id[q][(size_t) x.first];
                ++nx;
                if (bs[k].ahead == 2) ++nl;
            }
            if (ah) x0[k] = 0;
            if (bs[k].ahead == 2) l0[k] = nl - (int) bs[k].ex.size();
        }
        if (nx > 0) for (int q = 0; q < 4; ++q) if (!rx->sc_id[q].empty()) copy(xscp + (size_t) q * NE, h_xsc + (size_t) q * NE, (size_t) (ah ? pfa_S : nx) * 4, H2D);
        const int first = ncp_turn;
        auto ring = [&](size_t i) { return (int) ((first + i) % kNcPfRing); };
        for (size_t i = 0; !ah && i < ram.size() && i < (size_t) kNcPfRing; ++i) if (!nc_pf_send(li, bs[(size_t) ram[i]], ring(i))) return false;
#if !defined(TLM_HOST_EMU)
        if (ah) {
            const Mat * const w4[4] = {&L.gate_up, &L.gate, &L.up, &L.down};
            for (const PfBatch & b : bs) if (b.ahead == 1) for (int q = 0; q < 4; ++q) pfa_used_b += (double) b.ex.size() * (double) w4[q]->nb2;
            if (!pfa_ev(pfa_done, bs.size()) || !pfa_pump(li, bs, -1)) return false;      // (late ones into places nobody of this layer reads: now)
        }
#endif
        pf_mark("expert plan");
        if (!pf_shared(L, n)) return false;             // (while the first copies are on their way)
        pf_mark("shared expert");
#if !defined(TLM_HOST_EMU)
        if (ah && pf_prof && pfa_ncopy > 0) {           // (the timer: how long the card would wait for what was sent ahead; counted in "experts")
            int last = -1;
            for (const PfBatch & b : bs) if (b.ahead == 1) last = std::max(last, b.cp);
            const double t0 = now_ms();
            if (last >= 0 && cudaEventSynchronize(pfa_in[(size_t) last]) != cudaSuccess) return fail("the experts' copy queue failed");
            pfa_wait_ms += now_ms() - t0;
        }
#endif
#if !defined(TLM_HIP) && !defined(TLM_HOST_EMU)
        if (fp4) fp4_in((const float *) hp, E, n, h16p);
#endif
        size_t ri = 0;                                  // RAM batches so far
        for (size_t k = 0; k < bs.size(); ++k) {
            const PfBatch & b = bs[k];
            const bool in_ram = !b.ex.empty() && !b.ahead, in_ring = b.ahead != 0;     // (in_ring: in the ring's places, sent ahead or late)
            const int r = in_ram ? ring(ri) : 0;
            const Mat * const w[4] = {&L.gate_up, &L.gate, &L.up, &L.down};
            const float * const cs[4] = {L.sc_gu, L.sc_gate, L.sc_up, L.sc_down};
            const uint8_t * at[4];
            const float * sc[4];
            for (int q = 0; q < 4; ++q) {
                at[q] = in_ring ? pfa_at(q) : in_ram ? pf_ring_at(r, q) : (const uint8_t *) w[q]->data;
                sc[q] = in_ram || in_ring ? (rx->sc_id[q].empty() ? nullptr : xscp + (size_t) q * NE + x0[k]) : cs[q];
            }
#if !defined(TLM_HOST_EMU)
            if (in_ring && (b.cp < 0 || cudaStreamWaitEvent(stream, pfa_in[(size_t) b.cp], 0) != cudaSuccess)) return fail("the experts' copy queue failed");
            if (b.ahead == 2)                           // (its scales, now that every earlier batch's launches are queued)
                for (int q = 0; q < 4; ++q) {
                    if (rx->sc_id[q].empty()) continue;
                    for (size_t i = 0, j; i < b.ex.size(); i = j) {
                        for (j = i + 1; j < b.ex.size() && b.ex[j].second == b.ex[j - 1].second + 1; ++j) {}
                        copy(xscp + (size_t) q * NE + b.ex[i].second, h_xsc + (size_t) (4 + q) * NE + l0[k] + i, (j - i) * 4, H2D);
                    }
                }
            if (in_ram && !pf_sent_to(r)) return false;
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
                    fp4_go(bn, b.nt, p, x, K, q2 >= 0 ? at[q2] : (const uint8_t *) nullptr, q2 >= 0 ? sc[q2] : (const float *) nullptr, y2, q == 3);
                    return err.empty();
                };
                const bool both = L.up.nb1 == L.gate.nb1 && L.up.nb2 == L.gate.nb2 && L.up.ne1 == L.gate.ne1 && (uintptr_t) at[2] % 8 == 0;
                const bool fuse = pf_fuse && both && !(L.gate_up.nb1 > 0) && L.gate.ne1 == F;      // (gate, up and SwiGLU at once, straight to down's input)
                if (fuse) { if (!prod(1, h16p, E, (float *) act16p, F, idx, 2, nullptr)) return false; }
                else if (L.gate_up.nb1 > 0) { if (!prod(0, h16p, E, gup, 2 * F, idx, -1, nullptr)) return false; }
                else if (both ? !prod(1, h16p, E, gup, 2 * F, idx, 2, gup + F)
                         : !prod(1, h16p, E, gup, 2 * F, idx, -1, nullptr) || !prod(2, h16p, E, gup + F, 2 * F, idx, -1, nullptr)) return false;
                if (m.ink) ink_pf_act(gup, F, b.np, nullptr, act16p); else if (!fuse) fp4_mid((const float *) gup, F, b.np, act16p);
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
                if (m.ink) ink_pf_act(gup, F, b.np, actp, nullptr);
                else if (m.d4) d4_swiglu(gup, F, actp, b.np, L.d4.clamp);
                else go("k_moe_swiglu", k_moe_swiglu, dim3((unsigned) ((F / 32 + 7) / 8), (unsigned) b.np), dim3(256), 0, (const float *) gup, (int64_t) 2 * F, F, actp, (int64_t) F / 32);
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
#if !defined(TLM_HOST_EMU)
            if (in_ring) {
                if (pfa_poison()) {                     // (test: nothing of this batch stays readable)
                    std::vector<int> sl;
                    for (const auto & x : b.ex) sl.push_back(x.second);
                    std::sort(sl.begin(), sl.end());
                    if (!pfa_fill(L, sl)) return false;
                }
                if (cudaEventRecord(pfa_done[k], stream) != cudaSuccess) return fail("the experts' copy queue failed");
                if (!pfa_pump(li, bs, (int) k)) return false;      // (late ones that take this batch's places)
            }
#endif
        }
        ncp_turn = ring(ri);
#if !defined(TLM_HOST_EMU)
        if (ah && pfa_poison() && !pfa_fill_rest(L, (int) bs.size())) return false;
#endif
        if (job.no) {                                   // the processor's results, after the card's work is queued
            const double t0 = now_ms();
            const std::string e = pf_cpu.wait(job.no);
            pf_cpu_wait += now_ms() - t0;
            if (!e.empty()) { pf_cpu.clear(); return fail(e); }
            copy(ydp + (size_t) cp0 * E, h_cy, (size_t) cpairs * E * 4, H2D);
        }
        (void) fp4;
        return err.empty() && pfa_after(li, ah);        // (the next layer's experts in RAM: on their way from now)
    }
