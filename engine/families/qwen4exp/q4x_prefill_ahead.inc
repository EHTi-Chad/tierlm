    // ---- TIERLM_Q4X_PREFILL_AHEAD (on for Qwen4 NVFP4, =0: off; =1: on for the others too): a layer's experts in RAM go to the card ahead of its picks (included inside q4x_engine.cu's class Impl) ----
    // The old way (q4x_prefill_ram.inc) copies the picked experts once the layer's picks are known: the bus is idle through the mixers, DeltaNet and
    // attention, and the card then waits for it. Here, in pieces of TIERLM_Q4X_PREFILL_AHEAD_MIN tokens and more (2,048), every expert of the next
    // layer that lies in page-locked RAM is queued for the card as soon as this layer's expert launches are queued, a few large copies each, without
    // waiting for anybody's picks.
    //
    // Where they go: the copy buffers' own memory (ncp_ring), seen as one ring of pfa_S expert places instead of three buffers. No card memory is
    // added, and the ring is lent or given back with the rest of the reader's memory. A layer takes the places that follow the last layer's, so its
    // first copies land in free places while the layer before is still being worked out, and the later ones follow that layer's launches place by
    // place (each copy waits for the launch that last read its places, an event a batch). TIERLM_Q4X_PREFILL_AHEAD_PLAIN=1: the plain version for
    // timing against, one place for a layer: every layer from place 0, its copies after the last layer's last launch.
    //
    // What is not sent ahead goes after the picks, into places of the same ring ("late"): the experts of a layer that has more in RAM than the ring
    // has places, and with TIERLM_Q4X_PREFILL_AHEAD_GUESS=1 those the last piece didn't pick at this layer (then only what the last piece picked is
    // sent ahead: fewer bytes for nobody, a wait for the few that are new).
    // Layers whose RAM isn't page-locked, a RAM pool and the drive keep the old way; pfa_setup says so.
    // TIERLM_Q4X_PREFILL_AHEAD_POISON=1 (test): every place is filled with 0xFF once its reader is done (and at once when nobody picked its expert), so
    // an expert read from a place that wasn't written for this layer gives other numbers. TIERLM_Q4X_PREFILL_AHEAD_SKIP=1 (test of that test): one
    // copy a layer is left out. TIERLM_Q4X_PREFILL_AHEAD_MB: the bytes of one copy job (all of an expert's matrices; default 48).
    static int pfa_env(const char * name, int dflt) { const char * v = std::getenv(name); return v && *v ? std::atoi(v) : dflt; }
    // on by itself for Qwen4 with every expert in NVFP4 only: prompts 7 to 21% faster (RTX 5080, 60,000 tokens); Qwen3.6 Q6_K and Qwen4 UD-Q4_K_M
    // got 4 to 12% slower with it (rebuild/results/5080-2026-12-29-ahead-check)
    bool pfa_dflt() const {
        if (m.plain || m.nc || m.nm || m.d4 || m.ink || m.sn || m.g4 || m.layers.empty()) return false;
        for (const Layer & L : m.layers) if (L.gate_up.nb1 > 0 || L.gate.type != T_NVFP4 || L.up.type != T_NVFP4 || L.down.type != T_NVFP4) return false;
        return true;
    }
    bool pfa_want() const {
#if defined(TLM_HOST_EMU)
        return false;
#else
        static const int v = pfa_env("TIERLM_Q4X_PREFILL_AHEAD", -1);
        return v >= 0 ? v > 0 : pfa_dflt();
#endif
    }
    static int pfa_min() { static const int v = std::max(17, pfa_env("TIERLM_Q4X_PREFILL_AHEAD_MIN", 2048)); return v; }
    static bool pfa_plain() { static const bool v = pfa_env("TIERLM_Q4X_PREFILL_AHEAD_PLAIN", 0) > 0; return v; }
    static bool pfa_guess() { static const bool v = pfa_env("TIERLM_Q4X_PREFILL_AHEAD_GUESS", 0) > 0; return v; }
    static bool pfa_poison() { static const bool v = pfa_env("TIERLM_Q4X_PREFILL_AHEAD_POISON", 0) > 0; return v; }
    static bool pfa_skip() { static const bool v = pfa_env("TIERLM_Q4X_PREFILL_AHEAD_SKIP", 0) > 0; return v; }
    int pfa_S = 0;                                      // the ring's places (0: not used)
    int pfa_head = 0;                                   // the next place to give out
    int pfa_layer = -1;                                 // the layer whose experts were sent ahead last (pfa_slot, pfa_cp are its)
    int pfa_ncopy = 0;                                  // copy jobs queued for pfa_layer so far (their events: pfa_in)
    bool pfa_piece = false;                             // this piece is read with it
    std::vector<char> pfa_ok;                           // [layer]: its experts in RAM lie still in page-locked RAM
    std::vector<int> pfa_slot, pfa_cp;                  // [expert]: its place in the ring (-1: not sent ahead), the copy job that brings it
    std::vector<int> pfa_hold;                          // [place]: the batch of the layer being queued that reads it (-1: nobody)
    size_t pfa_hold_es[4] = {0, 0, 0, 0};               // the bytes of an expert's matrices in that layer: where its places lie
    std::vector<std::vector<char>> pfa_seen;            // [layer][expert]: picked by the last long piece (empty: not known)
    double pfa_ahead_b = 0, pfa_late_b = 0, pfa_used_b = 0, pfa_wait_ms = 0;     // a piece's sums
    long pfa_copies = 0;
    int pfa_n_ahead = 0, pfa_n_old = 0;                 // layers of the piece that went ahead, and RAM layers that went the old way
    double pfa_all_ahead = 0, pfa_all_late = 0; long pfa_all_pieces = 0;          // since the engine was made
#if !defined(TLM_HOST_EMU)
    std::vector<cudaEvent_t> pfa_in, pfa_done;          // a copy job has arrived; a batch's launches are done
    bool pfa_ev(std::vector<cudaEvent_t> & v, size_t i) {
        while (v.size() <= i) {
            cudaEvent_t e = nullptr;
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) return fail("couldn't make a GPU event");
            v.push_back(e);
        }
        return true;
    }
#endif
    const uint8_t * pfa_at(int k) const { return ncp_ring + (size_t) pfa_S * ncp_po[k]; }       // matrix k of place 0 (place i: + i times its bytes)
    bool pfa_use(int li) const { return pfa_piece && pfa_layer == li; }
    int pfa_late_cap() const { return std::max(1, std::min(ncp_room, pfa_S)); }
    // (pf_alloc, once the copy queue is made) is it used, and for which layers
    bool pfa_setup() {
        pfa_S = 0;
        if (!pfa_want()) return true;
        const char * why = nullptr;
        int ram_layers = 0, ok_layers = 0;
        pfa_ok.assign(m.layers.size(), 0);
        if (m.ink || m.d4) why = "this model's prompt reader has its own way with experts";
        else if (ramx.empty() || ncp_room <= 0) why = "no experts in RAM";
        else if (o.ram_fetch) why = "the experts outside VRAM are in a RAM pool or on the drive, where they move or must be read first; they are copied over as picked, as before";
        else if (!o.ram_expert || !o.ram_locked) why = "the engine isn't told where the experts in RAM lie, or whether that RAM is page-locked";
        else if (pf_cpu_most() > 0) why = "TIERLM_Q4X_PREFILL_CPU is on";
        else {
            for (size_t li = 0; li < m.layers.size(); ++li) {
                if (li >= ramx_of.size() || ramx_of[li] < 0) continue;
                ++ram_layers;
                pfa_ok[li] = o.ram_locked(o.ram_expert_user, (int) li, 0) ? 1 : 0;
                ok_layers += pfa_ok[li];
            }
            if (!ok_layers) why = "the experts in RAM are not in page-locked RAM (TIERLM_PIN_PARTS=1 locks them a layer at a time); they are copied over as picked, as before";
        }
        if (why) {
            std::fprintf(stderr, "engine: long prompts: experts are not sent ahead of the picks (TIERLM_Q4X_PREFILL_AHEAD): %s\n", why);
            return true;
        }
        pfa_S = std::min(kNcPfRing * ncp_room, m.n_expert);            // (the scales' buffer has a row an expert)
        pfa_slot.assign((size_t) m.n_expert, -1); pfa_cp.assign((size_t) m.n_expert, -1); pfa_hold.assign((size_t) pfa_S, -1);
        pfa_seen.assign(m.layers.size(), {});
        char rest[160] = "";
        if (ok_layers < ram_layers) std::snprintf(rest, sizeof rest, "; the other %d layers' experts are not page-locked and are copied over as picked, as before", ram_layers - ok_layers);
        std::fprintf(stderr, "engine: long prompts: a layer's experts in RAM are sent to the card ahead of its picks (TIERLM_Q4X_PREFILL_AHEAD) in pieces of %d tokens and more: %d of %d layers%s; %d places in the copy buffers' own %d MB, no more card memory%s%s\n",
                     pfa_min(), ok_layers, ram_layers, rest, pfa_S, (int) ((size_t) kNcPfRing * ncp_room * ncp_xb >> 20),
                     pfa_plain() ? "; the plain version, one place for a layer" : "", pfa_guess() ? "; only what the last piece picked" : "");
        if (pfa_poison()) std::fprintf(stderr, "engine: long prompts: test: every place is filled with 0xFF after its reader (TIERLM_Q4X_PREFILL_AHEAD_POISON)\n");
        if (pfa_skip()) std::fprintf(stderr, "engine: long prompts: test: one copy a layer is left out (TIERLM_Q4X_PREFILL_AHEAD_SKIP): the output must be wrong\n");
        return true;
    }
    void pfa_free() {
        if (pfa_all_pieces > 0) std::fprintf(stderr, "engine: long prompts: %ld pieces were read with experts sent ahead of the picks (%.2f GB ahead, %.2f GB after the picks)\n", pfa_all_pieces, pfa_all_ahead / 1e9, pfa_all_late / 1e9);
        pfa_all_pieces = 0;
#if !defined(TLM_HOST_EMU)
        for (auto * v : {&pfa_in, &pfa_done}) { for (cudaEvent_t e : *v) if (e) cudaEventDestroy(e); v->clear(); }
#endif
        pfa_S = 0; pfa_piece = false;
    }
    // layer li's experts in RAM, queued for the card now. Every launch of the layers before it is queued (their batches' events stand in pfa_done,
    // pfa_hold says which one read each place)
    bool pfa_send(int li) {
#if !defined(TLM_HOST_EMU)
        if (!pfa_piece || li < 0 || li >= (int) m.layers.size() || !pfa_ok[(size_t) li]) return true;
        const Layer & L = m.layers[(size_t) li];
        const Ramx & rx = ramx[(size_t) ramx_of[(size_t) li]];
        const int NE = L.nc.ne > 0 ? L.nc.ne : m.n_expert, S = pfa_S;
        const size_t es[4] = {(size_t) L.gate_up.nb2, (size_t) L.gate.nb2, (size_t) L.up.nb2, (size_t) L.down.nb2};
        struct X { const uint8_t * pt[4]; const uint8_t * key; int e; };
        std::vector<X> xs;
        const std::vector<char> * const seen = pfa_guess() && !pfa_seen[(size_t) li].empty() ? &pfa_seen[(size_t) li] : nullptr;
        for (int e = 0; e < NE; ++e) {
            if (rx.so_host[(size_t) e] >= 0 || (seen && !(*seen)[(size_t) e])) continue;
            X x{};
            if (!o.ram_expert(o.ram_expert_user, li, e, x.pt) || !x.pt[3]) continue;            // (if it is picked, the plan says what is wrong)
            x.key = x.pt[0] ? x.pt[0] : x.pt[1] ? x.pt[1] : x.pt[2];
            bool fits = x.key != nullptr;
            for (int k = 0; k < 4; ++k) fits = fits && (!x.pt[k] || (es[k] > 0 && es[k] <= (k < 3 ? ncp_po[k + 1] : ncp_xb) - ncp_po[k]));
            if (!fits) continue;
            x.e = e;
            xs.push_back(x);
        }
        std::stable_sort(xs.begin(), xs.end(), [](const X & a, const X & b) { return a.key < b.key; });        // (the plan's order: as they lie in RAM)
        if ((int) xs.size() > S) xs.resize((size_t) S);                // (the rest: after the picks)
        std::fill(pfa_slot.begin(), pfa_slot.end(), -1);
        std::fill(pfa_cp.begin(), pfa_cp.end(), -1);
        pfa_layer = li; pfa_ncopy = 0;
        const cudaStream_t cs = ncp_copy;
        // (a layer read the old way before this one: its launches read the same memory as three buffers)
        for (int r = 0; r < kNcPfRing; ++r) if (cudaStreamWaitEvent(cs, ncp_done[r], 0) != cudaSuccess) return fail("the experts' copy queue failed");
        int last = -1;                                              // the last batch that read any place
        for (int h : pfa_hold) last = std::max(last, h);
        if (pfa_plain()) {
            pfa_head = 0;
            if (last >= 0 && cudaStreamWaitEvent(cs, pfa_done[(size_t) last], 0) != cudaSuccess) return fail("the experts' copy queue failed");
        }
        const size_t job = (size_t) std::max(1, pfa_env("TIERLM_Q4X_PREFILL_AHEAD_MB", 48)) << 20;
        const int most = std::max(1, (int) (job / std::max<size_t>(1, es[0] + es[1] + es[2] + es[3])));
        for (size_t i = 0, j; i < xs.size(); i = j) {
            const int s0 = pfa_head;
            for (j = i + 1; j < xs.size() && (int) (j - i) < most && s0 + (int) (j - i) < S; ++j) {
                bool next = true;
                for (int k = 0; k < 4; ++k) next = next && (!xs[j].pt[k] == !xs[i].pt[k]) && (!xs[j].pt[k] || xs[j].pt[k] == xs[j - 1].pt[k] + es[k]);
                if (!next) break;
            }
            const int len = (int) (j - i), c = pfa_ncopy++;
            // the last launch that read any of these bytes. A place lies at its number times the layer's own expert size, so in a file whose layers
            // differ in type (UD-Q4_K_M) the same number is other bytes than in the layer before: compared matrix by matrix, in bytes
            int w = -1;
            for (int k = 0; k < 4; ++k) {
                const size_t was = pfa_hold_es[k];
                if (!xs[i].pt[k] || !was) continue;
                const size_t a = (size_t) s0 * es[k] / was, b = std::min(((size_t) (s0 + len) * es[k] + was - 1) / was, (size_t) S);
                for (size_t s = a; s < b; ++s) w = std::max(w, pfa_hold[s]);
            }
            if (!pfa_ev(pfa_in, (size_t) c)) return false;
            if (!pfa_plain() && w >= 0 && cudaStreamWaitEvent(cs, pfa_done[(size_t) w], 0) != cudaSuccess) return fail("the experts' copy queue failed");
            const bool leave_out = pfa_skip() && c == 1;
            for (int k = 0; k < 4; ++k) {
                if (!xs[i].pt[k]) continue;
                if (!leave_out) r_copy(const_cast<uint8_t *>(pfa_at(k)) + (size_t) s0 * es[k], xs[i].pt[k], (size_t) len * es[k], H2D, cs);
                pfa_ahead_b += (double) len * es[k];
                pf_sent += (double) len * es[k]; pf_locked_b += (uint64_t) len * es[k];
                ++pfa_copies;
            }
            if (cudaEventRecord(pfa_in[(size_t) c], cs) != cudaSuccess) return fail("the experts' copy queue failed");
            for (int q = 0; q < len; ++q) { pfa_slot[(size_t) xs[i + q].e] = s0 + q; pfa_cp[(size_t) xs[i + q].e] = c; }
            pfa_head = (s0 + len) % S;
        }
        std::fill(pfa_hold.begin(), pfa_hold.end(), -1);            // (from here on: this layer's batches, in this layer's places)
        std::copy(es, es + 4, pfa_hold_es);
        r_kick(cs);
        ++pfa_n_ahead;
#else
        (void) li;
#endif
        return true;
    }
    // (the plan) expert e of the layer sent ahead is picked, in batch bi: its place. late: it wasn't sent, a place is given now and the batch
    // learns which earlier batch must be done before its copy may be queued
    int pfa_place(int e, bool late, int bi, int & cp, int & wait) {
        int s = 0;
        if (!late) { s = pfa_slot[(size_t) e]; cp = std::max(cp, pfa_cp[(size_t) e]); }
        else { s = pfa_head; pfa_head = (pfa_head + 1) % pfa_S; wait = std::max(wait, pfa_hold[(size_t) s]); }
        pfa_hold[(size_t) s] = bi;
        return s;
    }
    // a piece starts: is it read this way? Then the first layer's experts go now, beside the embedding and the first mixers
    bool pfa_begin(int n) {
        pfa_piece = false;
        pfa_ahead_b = pfa_late_b = pfa_used_b = pfa_wait_ms = 0; pfa_copies = 0; pfa_n_ahead = pfa_n_old = 0;
        if (pfa_S <= 0 || !ncp_ring) return true;
        if (n < pfa_min()) { for (auto & v : pfa_seen) v.clear(); return true; }     // (a short piece: the old way, and its picks are no guide)
        pfa_piece = true; pfa_layer = -1; pfa_head = 0;
        std::fill(pfa_hold.begin(), pfa_hold.end(), -1);
        return pfa_send(0);
    }
    // the piece is over, or has failed: nothing may be on its way into the ring, which is lent memory (the caller gives it back)
    bool pfa_end(bool ok) {
        if (!pfa_piece) return true;
        pfa_piece = false; pfa_layer = -1;
        if (ok) { ++pfa_all_pieces; pfa_all_ahead += pfa_ahead_b; pfa_all_late += pfa_late_b; }
        else for (auto & v : pfa_seen) v.clear();
#if !defined(TLM_HOST_EMU)
        std::string e2;
        if (!r_sync(ncp_copy, e2)) return ok ? fail(e2) : false;
#endif
        return true;
    }
#if !defined(TLM_HOST_EMU)
    // a late batch's experts into their places, once batch b.wait's launches are done there (they are queued: its event stands)
    bool pfa_late_send(int li, PfBatch & b) {
        const Layer & L = m.layers[(size_t) li];
        const size_t es[4] = {(size_t) L.gate_up.nb2, (size_t) L.gate.nb2, (size_t) L.up.nb2, (size_t) L.down.nb2};
        const cudaStream_t cs = ncp_copy;
        const int c = pfa_ncopy++;
        if (!pfa_ev(pfa_in, (size_t) c)) return false;
        if (b.wait >= 0 && cudaStreamWaitEvent(cs, pfa_done[(size_t) b.wait], 0) != cudaSuccess) return fail("the experts' copy queue failed");
        std::vector<const uint8_t *> pt(b.ex.size() * 4, nullptr);
        for (size_t i = 0; i < b.ex.size(); ++i)
            if (!o.ram_expert(o.ram_expert_user, li, b.ex[i].first, &pt[i * 4]) || !pt[i * 4 + 3]) return fail("an expert in RAM isn't where it should be");
        for (int k = 0; k < 4; ++k) {
            if (!pt[k]) continue;
            for (size_t i = 0, j; i < b.ex.size(); i = j) {         // (neighbours in RAM and in the ring: one copy)
                if (!pt[i * 4 + k] || es[k] == 0) return fail("an expert in RAM isn't where it should be");
                for (j = i + 1; j < b.ex.size() && pt[j * 4 + k] == pt[(j - 1) * 4 + k] + es[k] && b.ex[j].second == b.ex[j - 1].second + 1; ++j) {}
                r_copy(const_cast<uint8_t *>(pfa_at(k)) + (size_t) b.ex[i].second * es[k], pt[i * 4 + k], (j - i) * es[k], H2D, cs);
                pfa_late_b += (double) ((j - i) * es[k]);
                pf_sent += (double) ((j - i) * es[k]); pf_locked_b += (j - i) * es[k];
            }
        }
        if (cudaEventRecord(pfa_in[(size_t) c], cs) != cudaSuccess) return fail("the experts' copy queue failed");
        b.cp = c;
        return true;
    }
    // every late batch whose copy may be queued now that batch `done` is queued (-1: before the first)
    bool pfa_pump(int li, std::vector<PfBatch> & bs, int done) {
        for (PfBatch & b : bs) if (b.ahead == 2 && b.cp < 0 && b.wait <= done && !pfa_late_send(li, b)) return false;
        return true;
    }
    // (test) a batch's places filled with 0xFF, after its launches
    bool pfa_fill(const Layer & L, const std::vector<int> & slots) {
        const size_t es[4] = {(size_t) L.gate_up.nb2, (size_t) L.gate.nb2, (size_t) L.up.nb2, (size_t) L.down.nb2};
        for (int k = 0; k < 4; ++k) {
            if (!es[k] || es[k] > (k < 3 ? ncp_po[k + 1] : ncp_xb) - ncp_po[k]) continue;
            for (size_t i = 0, j; i < slots.size(); i = j) {
                for (j = i + 1; j < slots.size() && slots[j] == slots[j - 1] + 1; ++j) {}
                if (cudaMemsetAsync(const_cast<uint8_t *>(pfa_at(k)) + (size_t) slots[i] * es[k], 0xFF, (j - i) * es[k], stream) != cudaSuccess) return fail("the poison fill failed");
            }
        }
        return true;
    }
    // (test) after the layer's last batch (nb batches): the places nobody of this layer reads are filled too, once this layer's copies have arrived
    bool pfa_fill_rest(const Layer & L, int nb) {
        std::vector<int> free_s;
        for (int s = 0; s < pfa_S; ++s) if (pfa_hold[(size_t) s] < 0) free_s.push_back(s);
        if (free_s.empty()) return true;
        if (pfa_ncopy > 0 && cudaStreamWaitEvent(stream, pfa_in[(size_t) pfa_ncopy - 1], 0) != cudaSuccess) return fail("the experts' copy queue failed");
        if (!pfa_fill(L, free_s) || !pfa_ev(pfa_done, (size_t) nb)) return false;
        if (cudaEventRecord(pfa_done[(size_t) nb], stream) != cudaSuccess) return fail("the experts' copy queue failed");
        for (int s : free_s) pfa_hold[(size_t) s] = nb;
        return true;
    }
#endif
    // layer li's expert launches are queued: the next layer's experts go now (ahead: li itself went this way)
    bool pfa_after(int li, bool ahead) {
        if (!pfa_piece) return true;
        if (!ahead && li < (int) ramx_of.size() && ramx_of[(size_t) li] >= 0) ++pfa_n_old;
        return li + 1 < m.n_layer ? pfa_send(li + 1) : true;
    }
    void pfa_report() {
        if (pfa_S <= 0 || !pf_prof) return;
        if (pfa_n_ahead == 0 && pfa_n_old == 0) { std::fprintf(stderr, "[prefill] experts ahead of the picks: not for this piece (under %d tokens)\n", pfa_min()); return; }
        std::fprintf(stderr, "[prefill] %.2f GB of experts sent ahead of the picks in %ld copies (%d layers; %.0f%% of it for experts no token picked), %.2f GB after the picks, %d layers the old way; waited %.1f ms for the ones sent ahead\n",
                     pfa_ahead_b / 1e9, pfa_copies, pfa_n_ahead, pfa_ahead_b > 0 ? 100.0 * (1.0 - pfa_used_b / pfa_ahead_b) : 0.0, pfa_late_b / 1e9, pfa_n_old, pfa_wait_ms);
    }
