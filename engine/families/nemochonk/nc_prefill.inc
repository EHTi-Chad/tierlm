    // NemoChonk's prompt reader (included inside q4x_engine.cu's class Impl, after Qwen4's): n columns, up to pf_max, layer by layer. The layers are
    // nc_recipe.inc's. Two things are done in another order, with the same results:
    //   - a layer's router reads the streams as they were at the layer's start, so the picks are made before the mixer. The host then knows which
    //     experts the piece needs, and their copies from RAM start while the card is busy with the mixer.
    //   - experts in RAM go to the card a batch at a time, only the picked ones, into a few small buffers taken in turn on a second queue. No room is
    //     kept for a whole layer's experts, and the experts in VRAM stay where they are.
    // Attention: all columns at once while they see at most `top` positions; past that the decode kernels (indexer, top-k, sparse attention), 16
    // columns at a time.
    static constexpr int kNcPfRing = 3;
    struct PfBatch { int t0, nt, p0, np; std::vector<std::pair<int, int>> ex;       // tiles, packed pairs; ex: (expert, place in the buffer), empty: VRAM's
                     int ahead = 0, wait = -1, cp = -1; };          // (q4x_prefill_ahead.inc) 1: its experts were sent ahead, ex's places are the ring's; 2: sent after
                                                                    // the picks, once batch `wait` is done; cp: the copy job its launches wait for
    int ncp_pairs = 0, ncp_room = 0, ncp_turn = 0;                  // most pairs and experts a batch, the ring's next buffer
    // (the buffers and the plan are Qwen4's too: q4x_prefill_ram.inc)
    size_t ncp_po[4] = {}, ncp_xb = 0;                              // where part k (gate_up, gate, up, down) starts, and the bytes, an expert
    uint8_t * ncp_ring = nullptr;                                   // [kNcPfRing][ncp_room ncp_xb]: part k of place i at room po[k] + i (its bytes)
    float * h2p = nullptr, * iwp = nullptr, * latp = nullptr, * moep = nullptr, * ybp = nullptr, * ffp = nullptr;
    A8g * h2qp = nullptr, * lnqp = nullptr, * latqp = nullptr, * moeqp = nullptr, * ffqp = nullptr;
    int * h_nsel = nullptr, * h_nplan = nullptr;                    // pinned: the picks; [pos P][inv P][t_exp][t_p0][t_n][ntiles]
    int ncp_tiles = 0, ncp_ords = 0;
    std::vector<int32_t> ncp_picks;                                 // [layer][n][topk] of the last piece
    const int32_t * prefill_picks() const override { return ncp_picks.empty() ? nullptr : ncp_picks.data(); }
#if !defined(TLM_HOST_EMU)
    cudaStream_t ncp_copy = nullptr;
    cudaEvent_t ncp_in[kNcPfRing] = {}, ncp_done[kNcPfRing] = {}, ncp_hot[4] = {};
#endif
    std::string nc_pf_refuse(int n, int pos0, int n_logits) const {
        (void) pos0;
        if (rope_n) return "positions after a picture";
        if (n_logits > 16 || n_logits > n - (n - 1) / 16 * 16) return "logits of more tokens than the last 16 wanted";
        if (nh > 64 || 64 % nh) return "query heads that don't divide 64";
        if (E % 256 || E % 128 || m.latent % 128) return "unexpected widths";
        for (size_t li = 0; li < m.layers.size(); ++li) {
            const Layer & L = m.layers[li];
            if (L.nc.ffn != 'E') continue;
            if (iq_type(L.up.type) || iq_type(L.down.type)) return "IQ1 to IQ3 or Q2_0 experts";
            if (ramx_of.size() > li && ramx_of[li] >= 0) {
                if (pf_none) return "no room for the prompt reader's memory";
                if (!o.ram_expert && !o.ram_fetch) return "experts in RAM the engine can't copy itself";
                if (L.sc_up || L.sc_down) return "experts in RAM with scales";
            }
        }
        return "";
    }
    // the buffers' shape: an expert's parts one after another, and how many experts each buffer holds (0: nothing in RAM)
    void pf_ring_size() {
        size_t part[4] = {};
        for (const Layer & L : m.layers) {
            const Mat * const w[4] = {&L.gate_up, &L.gate, &L.up, &L.down};
            for (int k = 0; k < 4; ++k) if (w[k]->type >= 0 && w[k]->nb1 > 0 && w[k]->ne1 > 0) part[k] = std::max(part[k], std::max((size_t) w[k]->nb1 * (size_t) w[k]->ne1, (size_t) w[k]->nb2));
        }
        ncp_xb = 0;
        for (int k = 0; k < 4; ++k) { ncp_po[k] = ncp_xb; ncp_xb += (part[k] + 255) & ~(size_t) 255; }
        // TIERLM_Q4X_PREFILL_RING=MB: the buffers' size together (default 384)
        const char * re = std::getenv("TIERLM_Q4X_PREFILL_RING");
        const size_t ring = (size_t) std::max(16, re ? std::atoi(re) : 384) << 20;
        ncp_room = ramx.empty() || ncp_xb == 0 ? 0 : std::max(1, (int) (ring / kNcPfRing / ncp_xb));
    }
    // Experts that move in RAM or lie on a drive (Options::ram_fetch): a helper thread copies each batch into pinned memory, one buffer beside
    // each of the card's, and queues it for the card, while this thread goes on giving the card work. One job at a time, in order; after a
    // failure the rest are left out.
    struct Sends {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::function<std::string()>> jobs;
        size_t put = 0, done = 0;
        bool stop = false;
        std::string err;
        size_t push(std::function<std::string()> f) {
            std::lock_guard<std::mutex> g(mu);
            if (!th.joinable()) th = std::thread([this] { run(); });
            jobs.push_back(std::move(f));
            cv.notify_all();
            return ++put;
        }
        void run() {
            std::unique_lock<std::mutex> g(mu);
            for (;;) {
                cv.wait(g, [&] { return stop || !jobs.empty(); });
                if (jobs.empty()) return;
                auto f = std::move(jobs.front());
                jobs.pop_front();
                if (err.empty()) { g.unlock(); std::string e = f(); g.lock(); err = std::move(e); }
                ++done;
                cv.notify_all();
            }
        }
        std::string wait(size_t upto) { std::unique_lock<std::mutex> g(mu); cv.wait(g, [&] { return done >= upto; }); return err; }
        void clear() { std::lock_guard<std::mutex> g(mu); err.clear(); }
        void end() { { std::lock_guard<std::mutex> g(mu); stop = true; cv.notify_all(); } if (th.joinable()) th.join(); stop = false; }
        ~Sends() { end(); }
    } sends, pf_cpu;                                                // (pf_cpu: a prompt's experts on the processor, q4x_prefill_ram.inc)
    std::vector<char> pf_on_cpu;                                    // [n_expert]: this layer's experts the processor works out; empty: none
    size_t send_no[kNcPfRing] = {};                                 // the job that fills buffer r
    uint8_t * h_fetch = nullptr, * h_ring = nullptr;                // pinned: [kNcPfRing][ncp_room][ram_fetch_bytes], h_ring at a page's start
    static constexpr int kHot = 4;                                  // small buffers for experts in RAM: [kHot][hot_n][ram_fetch_bytes]
    uint8_t * h_hot = nullptr;
    int hot_n = 0, hot_turn = 0;                                    // experts each (TIERLM_Q4X_PREFILL_HOT=MB each, default 16; 0: none), the next one
    bool pf_sent_to(int r) {                                        // buffer r's copy is on the queue (its event stands for it)
        if (!o.ram_fetch && !pf_stage.n) return true;
        const std::string e = sends.wait(send_no[r]);
        return e.empty() ? true : fail(e);
    }
    bool pf_sends_done() {                                          // no job left; a failure is said once
        if (!o.ram_fetch && !pf_stage.n) return true;
        const std::string e = sends.wait(sends.put);
        sends.clear();
        return e.empty() ? true : fail(e);
    }
    // (the helper thread) one batch: fetched, then copied to the card once the last batch in this buffer is done there.
    // (skip: pf_stage_send has sent these places of the batch already, and waited for the buffer if waited0 says so)
    std::string pf_fetch_send(int li, const std::vector<int> & ex, int r, const std::vector<char> * skip = nullptr, bool waited0 = false) {
        const Layer & L = m.layers[(size_t) li];
        const size_t es[4] = {(size_t) L.gate_up.nb2, (size_t) L.gate.nb2, (size_t) L.up.nb2, (size_t) L.down.nb2};
#if !defined(TLM_HOST_EMU)
        if (!skip && (cudaSetDevice(o.device) != cudaSuccess || cudaEventSynchronize(ncp_in[r]) != cudaSuccess)) return "the experts' copy queue failed";   // (this buffer's last copy has left it)
        const cudaStream_t cs = ncp_copy;
#else
        const rstream_t cs = stream;
#endif
        // those in RAM first, a few at a time through small buffers taken in turn, which stay in the processor's cache: copied into pinned memory
        // a whole batch at a time, every byte crosses the RAM three times. Those on the drive together, the drive's best way
        std::vector<int> hot, cold;
        for (size_t i = 0; i < ex.size(); ++i) {
            if (skip && (*skip)[i]) continue;
            (hot_n > 0 && o.ram_here(o.ram_expert_user, li, ex[i]) ? hot : cold).push_back((int) i);
        }
        bool waited = waited0;
        auto send = [&](const std::vector<int> & at, size_t a, size_t b, uint8_t * dst) -> std::string {
            std::vector<const uint8_t *> pt((b - a) * 4, nullptr);
            std::vector<int> e;
            for (size_t i = a; i < b; ++i) e.push_back(ex[(size_t) at[i]]);
            if (!o.ram_fetch(o.ram_expert_user, li, e.data(), (int) e.size(), dst, (const uint8_t * (*)[4]) pt.data())) return "experts couldn't be read from RAM or the drive";
#if !defined(TLM_HOST_EMU)
            if (!waited && cudaStreamWaitEvent(cs, ncp_done[r], 0) != cudaSuccess) return "the experts' copy queue failed";
#endif
            waited = true;
            for (int k = 0; k < 4; ++k)
                for (size_t i = a; i < b; ++i) {
                    const uint8_t * const p = pt[(i - a) * 4 + k];
                    if (!p != !pt[k] || (p && es[k] == 0) || (k == 3 && !p)) return "an expert in RAM isn't where it should be";
                    if (!p) continue;
                    r_copy(const_cast<uint8_t *>(pf_ring_at(r, k)) + (size_t) at[i] * es[k], p, es[k], H2D, cs);
                    pf_sent += (double) es[k];
                }
            return "";
        };
        for (size_t i = 0; i < hot.size(); i += (size_t) hot_n) {
            const int b = hot_turn++ % kHot;
#if !defined(TLM_HOST_EMU)
            if (cudaEventSynchronize(ncp_hot[b]) != cudaSuccess) return "the experts' copy queue failed";
#endif
            const std::string e = send(hot, i, std::min(hot.size(), i + (size_t) hot_n), h_hot + (size_t) b * hot_n * o.ram_fetch_bytes);
            if (!e.empty()) return e;
#if !defined(TLM_HOST_EMU)
            if (cudaEventRecord(ncp_hot[b], cs) != cudaSuccess) return "the experts' copy queue failed";
#endif
        }
        if (!cold.empty()) { const std::string e = send(cold, 0, cold.size(), h_ring + (size_t) r * ncp_room * o.ram_fetch_bytes); if (!e.empty()) return e; }
#if !defined(TLM_HOST_EMU)
        if (cudaEventRecord(ncp_in[r], cs) != cudaSuccess) return "the experts' copy queue failed";
#endif
        return "";
    }
    // ---- TIERLM_Q4X_PREFILL_STAGE=n ----
    // Experts in RAM that isn't page-locked reach the card through page-locked buffers of 16 MB, filled by n helper threads ahead of the launches
    // and copied to the card from there, so this thread never waits in a copy from ordinary RAM (which the driver makes wait, at about 18 GB/s
    // on the 5080 PC; these buffers: about 25, the RAM's own limit, each byte crossing it three times). Experts that are page-locked
    // (TIERLM_PIN_PARTS: some layers' RAM parts, some of a RAM pool's places) go from where they lie, as when all are. 0: off.
    // TIERLM_Q4X_PREFILL_STAGE_MB: the buffers' size together (default 128).
    struct PfStage {
        struct Seg { const uint8_t * src; size_t n; };
        struct Chunk { uint8_t * dst; size_t bytes, s0, s1; };      // segs [s0, s1), one after another, at dst on the card
        int n = 0, nb = 0, device = 0;
        size_t sb = 0;
        uint8_t * mem = nullptr;                                    // pinned: [nb][sb]
#if !defined(TLM_HOST_EMU)
        std::vector<cudaEvent_t> ev;                                // buffer b's last copy to the card
        cudaStream_t cs = nullptr;
#endif
        std::vector<std::thread> th;
        std::mutex mu;
        std::condition_variable cv, cv_done, cv_buf;
        std::deque<int> free_b;                                     // the buffer used longest ago first
        std::vector<Seg> segs;                                      // the job: set by add, run by go
        std::vector<Chunk> chunks;
        size_t next = 0;
        int busy = 0;
        bool stop = false, bad = false, armed = false;
        void add(uint8_t * dst, const uint8_t * src, size_t len) {  // (between two go: no thread is at work)
            while (len) {
                if (chunks.empty() || chunks.back().dst + chunks.back().bytes != dst || chunks.back().bytes == sb) chunks.push_back({dst, 0, segs.size(), segs.size()});
                Chunk & c = chunks.back();
                const size_t take = std::min(len, sb - c.bytes);
                segs.push_back({src, take});
                c.bytes += take; ++c.s1;
                dst += take; src += take; len -= take;
            }
        }
        void run() {
#if !defined(TLM_HOST_EMU)
            const bool dev_ok = cudaSetDevice(device) == cudaSuccess;
            std::unique_lock<std::mutex> g(mu);
            for (;;) {
                cv.wait(g, [&] { return stop || (armed && next < chunks.size()); });
                if (stop) return;
                const Chunk c = chunks[next++];
                ++busy;
                cv_buf.wait(g, [&] { return !free_b.empty(); });
                const int b = free_b.front();
                free_b.pop_front();
                g.unlock();
                bool ok = dev_ok && cudaEventSynchronize(ev[(size_t) b]) == cudaSuccess;      // (its last copy has left it)
                uint8_t * to = mem + (size_t) b * sb;
                // (in small steps: a large memcpy may write around the cache; 6 threads 27 against 25 GB/s, ramx_stage)
                constexpr size_t kStep = 16384;
                for (size_t s = c.s0; s < c.s1 && ok; ++s) {
                    for (size_t q = 0; q < segs[s].n; q += kStep) std::memcpy(to + q, segs[s].src + q, std::min(kStep, segs[s].n - q));
                    to += segs[s].n;
                }
                ok = ok && cudaMemcpyAsync(c.dst, mem + (size_t) b * sb, c.bytes, cudaMemcpyHostToDevice, cs) == cudaSuccess && cudaEventRecord(ev[(size_t) b], cs) == cudaSuccess;
                g.lock();
                free_b.push_back(b);
                cv_buf.notify_one();
                if (!ok) bad = true;
                if (--busy == 0 && next >= chunks.size()) cv_done.notify_all();
            }
#endif
        }
        bool go() {                                                 // every chunk copied into a buffer and queued for the card
            std::unique_lock<std::mutex> g(mu);
            if (chunks.empty()) return true;
            while ((int) th.size() < n) th.emplace_back([this] { run(); });
            next = 0; bad = false; armed = true;
            cv.notify_all();
            cv_done.wait(g, [&] { return busy == 0 && next >= chunks.size(); });
            armed = false;
            chunks.clear(); segs.clear();
            return !bad;
        }
        void end() {
            { std::lock_guard<std::mutex> g(mu); stop = true; }
            cv.notify_all();
            for (auto & t : th) t.join();
            th.clear();
            stop = false;
        }
        ~PfStage() { end(); }
    } pf_stage;
    static int pf_stage_want() {
#if defined(TLM_HOST_EMU)
        return 0;
#else
        static const int v = std::getenv("TIERLM_Q4X_PREFILL_STAGE") ? std::min(16, std::max(0, std::atoi(std::getenv("TIERLM_Q4X_PREFILL_STAGE")))) : pf_pin_parts() ? 4 : 0;   // (on with the page-locking by parts; 0 turns it off)
        return v;
#endif
    }
    // a RAM pool takes the staged path only when a switch asks for it (not checked with a pool yet)
    static bool pf_pool_asked() { static const bool on = (std::getenv("TIERLM_PIN_PARTS") && std::getenv("TIERLM_PIN_PARTS")[0] == '1') || (std::getenv("TIERLM_Q4X_PREFILL_STAGE") && std::atoi(std::getenv("TIERLM_Q4X_PREFILL_STAGE")) > 0); return on; }
    static bool pf_pin_parts() { static const bool on = !(std::getenv("TIERLM_PIN_PARTS") && std::getenv("TIERLM_PIN_PARTS")[0] == '0'); return on; }   // (on unless 0)
    std::atomic<uint64_t> pf_locked_b{0}, pf_staged_b{0};            // a prompt's bytes from page-locked RAM where it lies, and through the stage's buffers
    double pf_stage_ms = 0;                                         // (the helper thread's) time in PfStage::go
    // does a batch go to pf_stage_send? One with something for the stage's threads, or a RAM pool's when some of the pool may be page-locked
    bool pf_stage_job(int li, const PfBatch & b) const {
#if defined(TLM_HOST_EMU)
        (void) li; (void) b;
        return false;
#else
        if (b.ex.empty() || !o.ram_locked) return false;
        if (o.ram_fetch) return o.ram_at && pf_pool_asked() && (pf_stage.n > 0 || pf_pin_parts());
        if (!pf_stage.n) return false;
        for (const auto & x : b.ex) if (!o.ram_locked(o.ram_expert_user, li, x.first)) return true;
        return false;
#endif
    }
    // (the helper thread) one batch with TIERLM_Q4X_PREFILL_STAGE or TIERLM_PIN_PARTS: its page-locked experts are queued for the card from where they
    // lie, the others in RAM go through the stage's buffers; what is left (a RAM pool's experts on the drive; those in ordinary RAM with the stage off)
    // goes as before
    std::string pf_stage_send(int li, const std::vector<int> & ex, int r) {
#if defined(TLM_HOST_EMU)
        return pf_fetch_send(li, ex, r);
#else
        const Layer & L = m.layers[(size_t) li];
        const size_t es[4] = {(size_t) L.gate_up.nb2, (size_t) L.gate.nb2, (size_t) L.up.nb2, (size_t) L.down.nb2};
        if (cudaSetDevice(o.device) != cudaSuccess || (o.ram_fetch && cudaEventSynchronize(ncp_in[r]) != cudaSuccess)) return "the experts' copy queue failed";
        const cudaStream_t cs = ncp_copy;
        pf_stage.chunks.clear(); pf_stage.segs.clear();            // (a job that failed may have left some)
        std::vector<char> skip(ex.size(), 0), lock(ex.size(), 0);
        std::vector<const uint8_t *> pt(ex.size() * 4, nullptr);
        std::vector<int> taken;
        size_t rest = 0;
        for (size_t i = 0; i < ex.size(); ++i) {
            const bool here = o.ram_fetch ? o.ram_at(o.ram_expert_user, li, ex[i], &pt[i * 4]) : o.ram_expert(o.ram_expert_user, li, ex[i], &pt[i * 4]);
            if (!here && !o.ram_fetch) return "an expert in RAM isn't where it should be";
            lock[i] = here && o.ram_locked(o.ram_expert_user, li, ex[i]);
            if (here && (lock[i] || pf_stage.n > 0)) { skip[i] = 1; taken.push_back(ex[i]); } else ++rest;
        }
        if (!taken.empty()) {
            if (o.ram_fetch && o.ram_used) o.ram_used(o.ram_expert_user, li, taken.data(), (int) taken.size());      // (a pool's: used now, and they stay where they are)
            if (cudaStreamWaitEvent(cs, ncp_done[r], 0) != cudaSuccess) return "the experts' copy queue failed";
            uint64_t direct = 0, staged = 0;
            for (int k = 0; k < 4; ++k) {
                uint8_t * const base = const_cast<uint8_t *>(pf_ring_at(r, k));
                size_t have = 0;
                for (size_t i = 0; i < ex.size(); ++i) have += skip[i] && pt[i * 4 + k];
                if (have != (k == 3 ? taken.size() : have ? taken.size() : 0) || (have && es[k] == 0)) return "an expert in RAM isn't where it should be";
                if (!have) continue;
                for (size_t i = 0, j; i < ex.size(); i = j) {
                    j = i + 1;
                    if (!skip[i]) continue;
                    const uint8_t * const p = pt[i * 4 + k];
                    if (!lock[i]) { pf_stage.add(base + i * es[k], p, es[k]); staged += es[k]; continue; }
                    for (; j < ex.size() && skip[j] && lock[j] && pt[j * 4 + k] == pt[(j - 1) * 4 + k] + es[k]; ++j) {}      // (neighbours in one copy)
                    r_copy(base + i * es[k], p, (j - i) * es[k], H2D, cs);
                    direct += (j - i) * es[k];
                }
            }
            if (staged) {
                const double t0 = now_ms();
                if (!pf_stage.go()) return "the experts' copy queue failed";
                pf_stage_ms += now_ms() - t0;
            }
            pf_locked_b += direct; pf_staged_b += staged;
            pf_sent += (double) (direct + staged);
        }
        if (rest) return pf_fetch_send(li, ex, r, &skip, !taken.empty());
        if (cudaEventRecord(ncp_in[r], cs) != cudaSuccess) return "the experts' copy queue failed";
        return "";
#endif
    }
    bool pf_stage_alloc() {                                         // (after the copy queue is made) the stage's buffers; without them it stays off
        pf_stage.n = 0;
#if !defined(TLM_HOST_EMU)
        const int want = pf_stage_want();
        if (want <= 0 || ncp_room <= 0 || !o.ram_locked || (o.ram_fetch && !pf_pool_asked()) || !(o.ram_fetch ? o.ram_at != nullptr : o.ram_expert != nullptr)) return true;
        const char * me = std::getenv("TIERLM_Q4X_PREFILL_STAGE_MB");
        pf_stage.sb = (size_t) 16 << 20;
        pf_stage.nb = std::max(want, (int) (((size_t) std::max(16, me ? std::atoi(me) : 128) << 20) / pf_stage.sb));
        if (!r_alloc_host((void **) &pf_stage.mem, (size_t) pf_stage.nb * pf_stage.sb)) {
            std::fprintf(stderr, "engine: long prompts: no page-locked RAM for the experts' staging buffers (%d MB): they are copied as before\n", (int) ((size_t) pf_stage.nb * pf_stage.sb >> 20));
            pf_stage.mem = nullptr;
            return true;
        }
        pf_stage.ev.assign((size_t) pf_stage.nb, nullptr);
        for (auto & e : pf_stage.ev) if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) return fail("couldn't make a GPU event");
        pf_stage.free_b.clear();
        for (int i = 0; i < pf_stage.nb; ++i) pf_stage.free_b.push_back(i);
        pf_stage.cs = ncp_copy; pf_stage.device = o.device; pf_stage.n = want;
        std::fprintf(stderr, "engine: long prompts: experts in RAM that isn't page-locked go to the card through %d page-locked buffers of %d MB filled by %d threads (TIERLM_Q4X_PREFILL_STAGE)\n",
                     pf_stage.nb, (int) (pf_stage.sb >> 20), pf_stage.n);
#endif
        return true;
    }
    void pf_stage_free() {
        pf_stage.end();
#if !defined(TLM_HOST_EMU)
        for (auto & e : pf_stage.ev) if (e) cudaEventDestroy(e);
        pf_stage.ev.clear();
#endif
        if (pf_stage.mem) r_free_host(pf_stage.mem);
        pf_stage.mem = nullptr; pf_stage.n = 0;
    }
    bool pf_ring_queue() {                                          // the copy queue and its events
        if (ncp_room > 0 && o.ram_fetch) {
            const char * he = std::getenv("TIERLM_Q4X_PREFILL_HOT");
            const size_t hb = (size_t) std::max(0, he ? std::atoi(he) : 16) << 20;
            hot_n = !o.ram_here || hb == 0 ? 0 : std::max(1, (int) (hb / o.ram_fetch_bytes));
            if (!r_alloc_host((void **) &h_fetch, (size_t) kNcPfRing * ncp_room * o.ram_fetch_bytes + (size_t) kHot * hot_n * o.ram_fetch_bytes + 4096)) return fail("couldn't pin host memory for experts on their way");
            h_ring = (uint8_t *) (((uintptr_t) h_fetch + 4095) & ~(uintptr_t) 4095);
            h_hot = h_ring + (size_t) kNcPfRing * ncp_room * o.ram_fetch_bytes;
        }
#if !defined(TLM_HOST_EMU)
        if (ncp_room > 0) {
            if (cudaStreamCreateWithFlags(&ncp_copy, cudaStreamNonBlocking) != cudaSuccess) return fail("couldn't make a GPU stream");
            for (int i = 0; i < kNcPfRing; ++i)
                if (cudaEventCreateWithFlags(&ncp_in[i], cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&ncp_done[i], cudaEventDisableTiming) != cudaSuccess) return fail("couldn't make a GPU event");
            for (auto & ev : ncp_hot) if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return fail("couldn't make a GPU event");
        }
#endif
        return pf_stage_alloc();
    }
    const uint8_t * pf_ring_at(int r, int k) const { return ncp_ring + (size_t) r * ncp_room * ncp_xb + (size_t) ncp_room * ncp_po[k]; }
    bool nc_pf_alloc() {
        if (pf_mem) return true;
        const int N = pf_cap(), NU = m.n_expert_used, F = m.n_ff_exp, LW = m.latent, ps = m.nm ? CD + S * Hv + Hv : nc_ps(), QD = m.qsa_heads * m.qsa_dim, ow = m.nm ? S * Hv : m.gdp_vdim * Hv;
        int fw = m.n_ff_shexp;                                      // the widest dense part or shared expert
        for (const Layer & L : m.layers) if (L.nc.ffn == '-') fw = std::max(fw, (int) L.nc.up_d.ne1);
        const int P = N * NU;
        ncp_pairs = std::max(N, 8192);
        ncp_tiles = P / 32 + 2 * m.n_expert + 16; ncp_ords = m.n_expert + P / ncp_pairs + 4;
        pf_ring_size();
        size_t off = 0;
        std::vector<std::pair<void **, size_t>> list;
        // (Nemotron: a block is a mixer or experts, never both, so the two's own buffers, from mix_at and from ex_at on, share one place)
        size_t mix_at = 0, ex_at = 0, end_at = 0;
#define PT(ptr, T, n) list.push_back({(void **) &ptr, (size_t) (n) * sizeof(T)})
        if (m.nm) {
            PT(Xp, float, (size_t) N * E); PT(hp, float, (size_t) N * E); PT(hqp, A8g, (size_t) N * E / 32); PT(embp, float, (size_t) N * E); PT(yp, float, (size_t) N * E);
            PT(posp, int, N); PT(ptok, int32_t, N); PT(pfst, Step, N / 16 + 1);
            mix_at = list.size();
            PT(projp, float, (size_t) N * ps); PT(cvp, float, (size_t) N * CD); PT(op, float, (size_t) N * ow); PT(oqp, A8g, (size_t) N * std::max(ow, nh * hd) / 32);
            PT(qgp, float, (size_t) N * nh * hd); PT(kkp, float, (size_t) N * nkv * hd); PT(vvp, float, (size_t) N * nkv * hd);
            ex_at = list.size();
            PT(gp, float, (size_t) N * E); PT(ybp, float, (size_t) N * E); PT(ffp, float, (size_t) N * fw); PT(ffqp, A8g, (size_t) N * fw / 32);
        } else {
        PT(Xp, float, (size_t) N * HC * E); PT(hp, float, (size_t) N * E); PT(hqp, A8g, (size_t) N * E / 32); PT(h2p, float, (size_t) N * E); PT(h2qp, A8g, (size_t) N * E / 32);
        PT(embp, float, (size_t) N * E); PT(yp, float, (size_t) N * E); PT(ybp, float, (size_t) N * E); PT(projp, float, (size_t) N * ps); PT(cvp, float, (size_t) N * CD);
        PT(op, float, (size_t) N * ow); PT(oqp, A8g, (size_t) N * std::max(m.gdp_vdim * Hv, nh * hd) / 32);
        PT(qgp, float, (size_t) N * nh * hd); PT(kkp, float, (size_t) N * hd); PT(vvp, float, (size_t) N * hd); PT(iqp, float, (size_t) N * QD); PT(ikp, float, (size_t) N * m.qsa_dim);
        PT(iwp, float, (size_t) N * m.qsa_heads); PT(lnqp, A8g, (size_t) N * E / 32); PT(ffp, float, (size_t) N * fw); PT(ffqp, A8g, (size_t) N * fw / 32);
        PT(posp, int, N); PT(ptok, int32_t, N); PT(pfst, Step, N / 16 + 1);
        }
        PT(latp, float, (size_t) N * LW); PT(latqp, A8g, (size_t) N * LW / 32); PT(moep, float, (size_t) N * LW); PT(moeqp, A8g, (size_t) N * LW / 32);
        PT(selp, int, P); PT(wselp, float, P);
        PT(mpos, int, P); PT(minv, int, P); PT(mte, int, ncp_tiles); PT(mtp0, int, ncp_tiles); PT(mtn, int, ncp_tiles); PT(mnt, int, ncp_ords);
        PT(gup, float, (size_t) ncp_pairs * F); PT(actp, A8g, (size_t) ncp_pairs * F / 32); PT(ydp, float, (size_t) P * LW);
        PT(rlogp, float, (size_t) N * (m.n_expert + 1));
        end_at = list.size();
        if (ncp_room > 0) list.push_back({(void **) &ncp_ring, (size_t) kNcPfRing * ncp_room * ncp_xb});
#undef PT
        auto place = [&](bool set) {
            size_t at = 0, mix_end = 0, share = 0;
            for (size_t i = 0; i < list.size(); ++i) {
                if (m.nm && i == mix_at) share = at;
                if (m.nm && i == ex_at) { mix_end = at; at = share; }
                if (m.nm && i == end_at) at = std::max(at, mix_end);
                if (set) *list[i].first = (char *) pf_mem + at;
                at += (list[i].second + 255) & ~(size_t) 255;
            }
            return std::max(at, mix_end);
        };
        off = place(false);
        if (!r_alloc(&pf_mem, off)) return fail("not enough VRAM for reading prompts at once (TIERLM_Q4X_PREFILL_MAX smaller?)");
        place(true);
        if (!r_alloc_host((void **) &h_pfst, sizeof(Step) * (N / 16 + 1)) || !r_alloc_host((void **) &h_pos, (size_t) N * 4) || !r_alloc_host((void **) &h_pf, (size_t) N * E * 4) ||
            !r_alloc_host((void **) &h_nsel, (size_t) P * 4) || !r_alloc_host((void **) &h_nplan, ((size_t) 2 * P + 3 * ncp_tiles + ncp_ords) * 4)) return fail("couldn't pin host memory for prompts");
        if (!pf_ring_queue()) return false;
        std::fprintf(stderr, "engine: long prompts: read by the new engine, %d tokens at once, %.2f GB of working memory%s\n", N, off / 1e9, ncp_room > 0 ? " (experts in RAM copied over as picked)" : "");
        pf_max = N;
        return true;
    }
    void nc_pf_free() {
        sends.end();
        pf_stage_free();
        pfa_free();
#if !defined(TLM_HOST_EMU)
        for (int i = 0; i < kNcPfRing; ++i) { if (ncp_in[i]) cudaEventDestroy(ncp_in[i]); if (ncp_done[i]) cudaEventDestroy(ncp_done[i]); ncp_in[i] = ncp_done[i] = nullptr; }
        for (auto & ev : ncp_hot) { if (ev) cudaEventDestroy(ev); ev = nullptr; }
        if (ncp_copy) cudaStreamDestroy(ncp_copy);
        ncp_copy = nullptr;
#endif
        for (int ** p : {&h_nsel, &h_nplan}) { if (*p) r_free_host(*p); *p = nullptr; }
        if (h_fetch) r_free_host(h_fetch);
        h_fetch = h_ring = h_hot = nullptr;
    }

    // ---- launches over all n columns ----
    static NcNormJob nc_pf_job(NcNormJob j, float * out, A8g * q, const float * x) { j.x = x; if (j.out) j.out = out; j.q = q; return j; }
    int nc_pf_reads(int li, NcNormJob * j) {                        // nc_reads on the prompt's columns
        const int k = nc_reads(li, j);
        j[0] = nc_pf_job(j[0], hp, hqp, Xp);
        if (k > 1) j[1] = nc_pf_job(j[1], h2p, h2qp, Xp);
        return k;
    }
    void nc_pf_norm(const NcNormJob * j, int nj, int width, float eps, bool ln, int n) {
        NcNormArgs a;
        std::memset(&a, 0, sizeof a);
        for (int i = 0; i < nj; ++i) a.j[i] = j[i];
        a.E = width; a.ln = ln ? 1 : 0; a.eps = eps;
        const dim3 g((unsigned) nj, (unsigned) n);
        if (width > 256 * kNcNormPer) {                 // (as nc_norm)
            if (width > 512 * kNcNormPer || j[0].ns != 1) { fail("a norm wider than the kernels take"); return; }
            go("k_nc_norm<1,32>", k_nc_norm<1, 2 * kNcNormPer>, g, dim3(256), 0, a);
            return;
        }
        switch (j[0].ns) {
#define X(NS) case NS: go("k_nc_norm<" #NS ">", k_nc_norm<NS>, g, dim3(256), 0, a); break;
            X(1) X(2) X(3) X(4)
#undef X
            default: fail("NemoChonk: more streams than the kernels take");
        }
    }
    void nc_pf_write(const float * a, const float * b, const float * w, const float * mix, const NcNormJob * j, int nj, int n) {
        NcWriteArgs p;
        std::memset(&p, 0, sizeof p);
        p.X = Xp; p.E = E; p.ya = a; p.yb = b; p.ys = E; p.w = w; p.m = mix; p.nj = nj; p.eps = m.rms_eps;
        for (int i = 0; i < nj; ++i) p.j[i] = j[i];
        if (E > 256 * kNcNormPer) {
            if (E > 512 * kNcNormPer || HC != 1) { fail("streams wider than the kernels take"); return; }
            go("k_nc_turn<1,32>", k_nc_turn<1, 2 * kNcNormPer>, dim3((unsigned) n), dim3(256), 0, p);
            return;
        }
        switch (HC) {
#define X(NS) case NS: go("k_nc_turn<" #NS ">", k_nc_turn<NS>, dim3((unsigned) n), dim3(256), 0, p); break;
            X(1) X(2) X(3) X(4)
#undef X
            default: fail("NemoChonk: more streams than the kernels take");
        }
    }
    void nc_pf_quant(const float * x, int K, int n, A8g * out) { go("k_pf_quant", k_pf_quant, dim3((unsigned) (((size_t) n * (K / 32) + 7) / 8)), dim3(256), 0, x, K, n, out); }
    bool nc_pf_ffn(const Mat & up, const Mat & down, const A8g * x, float * out, int n, const char * what) {
        const int F = (int) up.ne1;
        if (!gemm_go(up, x, E / 32, E, ffp, F, n, what)) return false;
        go("k_pf_nc_act", k_pf_nc_act, dim3((unsigned) (((size_t) n * (F / 32) + 7) / 8)), dim3(256), 0, (const float *) ffp, F, n, ffqp, m.relu2_clamp);
        return gemm_go(down, ffqp, F / 32, F, out, E, n, what);
    }

    bool nc_pf_mixer(int li, const Layer & L, int n, int pos0) {
        const NcLayer & N = L.nc;
        if (L.kind == DELTANET) {
            const int ps = nc_ps(), Dv = m.gdp_vdim, U = m.gdp_updates;
            float * bz = projp + CD + Dv * Hv;
            if (!gemm_go(L.wq, hqp, E / 32, E, projp, ps, n, "GDP q") || !gemm_go(L.wk, hqp, E / 32, E, projp + S * Hv, ps, n, "GDP k") ||
                !gemm_go(L.wv, hqp, E / 32, E, projp + S * Hv * (1 + U), ps, n, "GDP v") || !gemm_go(L.z, hqp, E / 32, E, projp + CD, ps, n, "GDP gate") ||
                !gemm_go(L.beta, hqp, E / 32, E, bz, ps, n, "GDP beta") || !gemm_go(L.alpha, hqp, E / 32, E, bz + U * Hv, ps, n, "GDP alpha")) return false;
            pf_mark("GDP in");
            pf_conv(li, ps);
            GdpArgs a = nc_gdp_args(li);
            a.cv = cvp; a.z = projp + CD; a.beta = bz; a.alpha = bz + U * Hv; a.o = op; a.oq = oqp; a.oq_stride = Dv * Hv / 32; a.cnt = nullptr; a.n_dev = nullptr;
            for (const PfSegAt & g : pfs) {
                const SegLayer on(*this, li, g.seq);
                GdpArgs s = a;
                s.state = L.ssm_state; s.cv += (size_t) g.c0 * CD; s.beta += (size_t) g.c0 * ps; s.alpha += (size_t) g.c0 * ps; s.o += (size_t) g.c0 * a.o_stride;
                go("k_pf_nc_gdp", k_pf_nc_gdp, dim3((unsigned) Hv, (unsigned) (Dv / 32)), dim3(128), 0, s, g.n);
            }
            go("k_pf_nc_gdp_out", k_pf_nc_gdp_out, dim3((unsigned) ((n * Hv + 3) / 4)), dim3(128), 0, a, n);
            pf_mark("GDP");
            return gemm_go(L.ssm_out, oqp, Dv * Hv / 32, Dv * Hv, yp, E, n, "GDP out");
        }
        const int ID = m.qsa_dim, IH = m.qsa_heads, aw = nh * hd;
        const bool sparse = pos0 + n > top;
        if (!gemm_go(L.wq, hqp, E / 32, E, qgp, aw, n, "attention q") || !gemm_go(L.wk, hqp, E / 32, E, kkp, hd, n, "attention k") || !gemm_go(L.wv, hqp, E / 32, E, vvp, hd, n, "attention v") ||
            !gemm_go(L.idx_k, hqp, E / 32, E, ikp, ID, n, "indexer k")) return false;
        if (sparse) {
            NcNormJob j;
            std::memset(&j, 0, sizeof j);
            j.x = hp; j.xs = E; j.ns = 1; j.w = N.iqn; j.b = N.iqn_b; j.q = lnqp; j.qs = E / 32;
            nc_pf_norm(&j, 1, E, m.ln_eps, true, n);
            if (!gemm_go(N.iw, hqp, E / 32, E, iwp, IH, n, "indexer weights") || !gemm_go(L.idx_q, lnqp, E / 32, E, iqp, IH * ID, n, "indexer query")) return false;
        }
        pf_mark("attention in");
        for (const PfSegAt & g : pfs) {                             // each conversation's own context memory (several: never sparse)
        const SegLayer on(*this, li, g.seq);
        const int n = g.n;
        const size_t c0 = (size_t) g.c0;
        NcKvArgs kv = nc_kv(L);
        kv.kk = kkp + c0 * hd; kv.vv = vvp + c0 * hd; kv.ik = ikp + c0 * ID; kv.pos = posp + c0; kv.n_dev = nullptr;
        go("k_nc_kv", k_nc_kv, dim3((unsigned) n), dim3(256), 0, kv);
        if (!sparse) {
            PfAttArgs pa;
            std::memset(&pa, 0, sizeof pa);
            pa.q = qgp + c0 * aw; pa.q_stride = aw; pa.k_cache = kv.k_cache; pa.v_cache = kv.v_cache; pa.k_cell = kv.k_cell; pa.v_cell = kv.v_cell; pa.oq = oqp + c0 * (aw / 32); pa.oq_stride = aw / 32;
            pa.n_head = nh; pa.n_kv = 1; pa.N = n; pa.scale = 1.0f / std::sqrt((float) hd); pa.pos = posp + c0;
            const int QT = kPfAttRows / nh;
            const dim3 ag((unsigned) ((n + QT - 1) / QT), 1);
#if defined(TLM_HAS_ATTN_R)
            if (pf_att_r && (m.kv_type == KV_F16 || m.kv_type == KV_Q8_0) &&
                (m.kv_type != KV_F16 || ((uintptr_t) pa.k_cache % 16 == 0 && (uintptr_t) pa.v_cache % 16 == 0 && pa.k_cell % 16 == 0 && pa.v_cell % 16 == 0))) {
                if (hd == 256 && m.kv_type == KV_F16) go("k_attn_r<256,f16>", k_attn_r<256, KV_F16>, ag, dim3(kAttRThreads), attn_r_smem(256), pa);
                else if (hd == 256) go("k_attn_r<256,q8_0>", k_attn_r<256, KV_Q8_0>, ag, dim3(kAttRThreads), attn_r_smem(256), pa);
                else if (m.kv_type == KV_F16) go("k_attn_r<128,f16>", k_attn_r<128, KV_F16>, ag, dim3(kAttRThreads), attn_r_smem(128), pa);
                else go("k_attn_r<128,q8_0>", k_attn_r<128, KV_Q8_0>, ag, dim3(kAttRThreads), attn_r_smem(128), pa);
            } else
#endif
            switch (m.kv_type) {
#define X(KV, NM) case KV: if (hd == 256) go("k_pf_attn<256," NM ">", k_pf_attn<256, KV>, ag, dim3(256), pf_attn_smem(256), pa); \
                           else           go("k_pf_attn<128," NM ">", k_pf_attn<128, KV>, ag, dim3(256), pf_attn_smem(128), pa); break;
                KV_TYPES(X)
#undef X
                default: return fail("a context memory of a type the engine doesn't have");
            }
        } else
        for (int k = 0; k * 16 < n; ++k) {
            const Step * sk = pfst + k;
            const int W = std::min(16, n - 16 * k);
            const size_t at0 = (size_t) k * 16;
            NcScoreArgs sa;
            std::memset(&sa, 0, sizeof sa);
            sa.k_cache = kv.k_cache; sa.k_cell = kv.k_cell; sa.hd = hd; sa.ID = ID; sa.IH = IH; sa.iq = iqp + at0 * IH * ID; sa.w = iwp + at0 * IH;
            sa.scale = 1.0f / std::sqrt((float) ID * IH); sa.score = score; sa.score_stride = ss; sa.top = top; sa.pos = sk->pos; sa.n_dev = &sk->n;
            switch (m.kv_type) {
#define X(KV, NM) case KV: go("k_nc_score<" NM ">", k_nc_score<KV>, dim3((unsigned) (2 * sms), (unsigned) W), dim3(256), 0, sa); break;
                KV_TYPES(X)
#undef X
                default: return fail("a context memory of a type the engine doesn't have");
            }
            QsaArgs qp;
            std::memset(&qp, 0, sizeof qp);
            qp.score = score; qp.score_stride = ss; qp.sel = qsel; qp.sel_stride = top; qp.info = qinfo; qp.R = 1; qp.top = top; qp.pos = sk->pos; qp.n_dev = &sk->n;
            go("k_qsa_select", k_qsa_select, dim3((unsigned) W), dim3(1024), 0, qp);
            AttArgs at;
            std::memset(&at, 0, sizeof at);
            at.q = qgp + at0 * aw; at.q_stride = aw; at.k_cache = kv.k_cache; at.v_cache = kv.v_cache; at.k_cell = kv.k_cell; at.v_cell = kv.v_cell;
            at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_kv = 1; at.scale = 1.0f / std::sqrt((float) hd);
            at.R = 1; at.pos = sk->pos; at.n_dev = &sk->n; at.split = att_split; at.min_chunk = att_split != kAttSplit ? 64 : 0;
            at.sel = qsel; at.sel_stride = top; at.info = qinfo;
            switch (m.kv_type) {
#define X(KV, NM) case KV: if (hd == 256) go("k_attn<256," NM ">", k_attn<256, KV>, dim3(1, att_split, W), dim3(256), 0, at); \
                           else           go("k_attn<128," NM ">", k_attn<128, KV>, dim3(1, att_split, W), dim3(256), 0, at); break;
                KV_TYPES(X)
#undef X
            }
            AttCombArgs cp;
            std::memset(&cp, 0, sizeof cp);
            cp.part_o = part_o; cp.part_m = part_m; cp.part_l = part_l; cp.oq = oqp + at0 * (aw / 32); cp.oq_stride = aw / 32; cp.n_head = nh; cp.hd = hd; cp.n_dev = &sk->n; cp.split = att_split;
            go("k_attn_comb", k_attn_comb, dim3(nh, W), dim3(hd), 0, cp);
        }
        }
        pf_mark("attention");
        return gemm_go(L.wo, oqp, aw / 32, aw, yp, E, n, "attention out");
    }

    // ---- the experts ----
    // the picks of all n columns on the card and, the stream waited for, on the host (h_nsel)
    bool nc_pf_route(const Layer & L, int n) {
        const int NU = m.n_expert_used, NE = L.nc.ne > 0 ? L.nc.ne : m.n_expert;
        const float * const rh = m.nm ? hp : h2p;                   // (Nemotron: the block's one norm)
        const A8g * const rq = m.nm ? hqp : h2qp;
        // Nemotron: every column's scores in one launch, in pieces of a row over the whole card, then the picks (TIERLM_NM_ROUTER_ALL=0: decode's, as below)
        static const bool all = !(std::getenv("TIERLM_NM_ROUTER_ALL") && std::getenv("TIERLM_NM_ROUTER_ALL")[0] == '0');
        const bool once = m.nm && (all || NU > kTopkMax) && nm_pf_router(L, NE, n);
        if (m.nm && !once && NU > kTopkMax) return fail("Nemotron: a router the prompt kernels don't read");
        if (once) {
            RouterArgs ra;
            std::memset(&ra, 0, sizeof ra);
            ra.ne = NE; ra.k = E; ra.topk = NU; ra.mode = RT_SIGMOID; ra.bias = L.nc.bias; ra.renorm = m.expert_renorm ? 1 : 0;
            ra.wscale = m.expert_scale != 0.0f ? m.expert_scale : 1.0f; ra.logits = rlogp; ra.sel = selp; ra.wsel = wselp;
            const dim3 g((unsigned) ((n + 7) / 8));
            if (NU > kTopkMax) go("k_pf_pick_wide", k_pf_pick_wide, g, dim3(256), 0, ra, n);
            else go("k_pf_pick", k_pf_pick, g, dim3(256), 0, ra, n);
        }
        for (int k = 0; k * 16 < n && !once; ++k) {                 // (decode's router, 16 columns at a time: the same numbers, picks included)
            const size_t at0 = (size_t) k * 16;
            RouterArgs ra;
            std::memset(&ra, 0, sizeof ra);
            ra.w = (const uint8_t *) L.router.data; ra.row_bytes = (int64_t) L.router.nb1; ra.h = rh + at0 * E; ra.h_stride = E; ra.hq = rq + at0 * (E / 32); ra.hq_stride = E / 32;
            ra.ne = NE; ra.k = E; ra.topk = NU; ra.mode = RT_SIGMOID; ra.bias = L.nc.bias; ra.renorm = m.expert_renorm ? 1 : 0;
            ra.wscale = m.expert_scale != 0.0f ? m.expert_scale : 1.0f; ra.logits = rlogp + at0 * (NE + 1); ra.cnt = rcnt; ra.sel = selp + at0 * NU; ra.wsel = wselp + at0 * NU; ra.n_dev = &pfst[k].n;
            if (L.router.type == T_F32 && router_x_ok<16>(T_F32, ra)) {
                go("k_router_x<T_F32,16>", k_router_x<T_F32, 16>, dim3((unsigned) router_x_blocks(ra)), dim3(kRxThreads), 0, ra);
                continue;
            }
            switch (L.router.type) {
#define X(T) case T: go("k_router<" #T ">", k_router<T>, dim3(sms), dim3(128), wgemv_smem(T), ra); break;
                Q4_TYPES(X) X(T_F32) X(T_F16) X(T_BF16)
#undef X
                default: return fail(std::string("router weights of type ") + qtype_info(L.router.type).name);
            }
        }
        copy(h_nsel, selp, (size_t) n * NU * 4, D2H);
        std::string e2;
        if (!err.empty()) return false;
        return r_sync(stream, e2) ? true : fail(e2);
    }
    // the plan: pairs packed by expert, VRAM's first, then RAM's in the order they lie there (neighbours copied together); batches of whole tiles.
    // (h_nplan is free again: the stream was waited for after this layer's picks, so every earlier copy from it is done)
    bool nc_pf_plan(int li, const Layer & L, int n, int bn, std::vector<PfBatch> & bs) {
        const int NU = m.n_expert_used, NE = L.nc.ne > 0 ? L.nc.ne : m.n_expert, P = n * NU, rxi = ramx_of.empty() ? -1 : ramx_of[(size_t) li];
        std::vector<int> cnt((size_t) NE, 0), off((size_t) NE, 0), order;
        for (int i = 0; i < P; ++i) {
            if (h_nsel[i] < 0 || h_nsel[i] >= NE) return fail("a prompt's expert pick out of range");
            ++cnt[(size_t) h_nsel[i]];
        }
        const int32_t * so = rxi >= 0 ? ramx[(size_t) rxi].so_host.data() : nullptr;
        const bool ah = pfa_use(li);                                // (its experts in RAM went ahead of the picks: q4x_prefill_ahead.inc)
        std::vector<char> late;                                     // [expert]: picked, in RAM, and not sent ahead
        if (ah) { late.assign((size_t) NE, 0); pfa_seen[(size_t) li].assign((size_t) NE, 0); }
        std::vector<const uint8_t *> up((size_t) NE, nullptr);
        static const uint8_t moves = 0;                             // (experts of a pool: by number, the order they lie in the file)
        for (int e = 0; e < NE; ++e) {
            if (!cnt[(size_t) e]) continue;
            order.push_back(e);
            if (so && so[e] < 0 && o.ram_fetch) up[(size_t) e] = &moves;
            else if (so && so[e] < 0) {
                const uint8_t * pt[4] = {};
                if (!o.ram_expert(o.ram_expert_user, li, e, pt) || !pt[3]) return fail("an expert in RAM isn't where it should be");
                up[(size_t) e] = pt[0] ? pt[0] : pt[1] ? pt[1] : pt[2];         // (its first part: the order they lie in)
                if (!up[(size_t) e]) return fail("an expert in RAM isn't where it should be");
                if (ah) { late[(size_t) e] = pfa_slot[(size_t) e] < 0; pfa_seen[(size_t) li][(size_t) e] = 1; }
            }
        }
        auto on_cpu = [&](int e) { return !pf_on_cpu.empty() && pf_on_cpu[(size_t) e] != 0; };
        if (ah)                                                     // (VRAM's, those sent ahead as they lie in RAM, then the late ones)
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return late[(size_t) a] != late[(size_t) b] ? late[(size_t) b] != 0 : up[(size_t) a] < up[(size_t) b]; });
        else
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return on_cpu(a) != on_cpu(b) ? on_cpu(b) : up[(size_t) a] < up[(size_t) b]; });      // (null, VRAM's, first; the processor's last)
        int * pos = h_nplan, * inv = pos + P, * te = inv + P, * tp = te + ncp_tiles, * tn = tp + ncp_tiles, * nt = tn + ncp_tiles;
        int at = 0, t = 0;
        bs.clear();
        for (int e : order) {
            const bool ram = up[(size_t) e] != nullptr;
            off[(size_t) e] = at;
            if (on_cpu(e)) { at += cnt[(size_t) e]; continue; }
            // (a RAM expert's tiles all in one batch; VRAM's anywhere)
            const int kind = !ram || !ah ? 0 : late[(size_t) e] ? 2 : 1;
            if (kind) {                                             // (cut by the pairs only; a late batch also by what one copy job brings)
                if (bs.empty() || bs.back().ahead != kind || bs.back().np + cnt[(size_t) e] > ncp_pairs || (kind == 2 && (int) bs.back().ex.size() >= pfa_late_cap())) {
                    bs.push_back({t, 0, at, 0, {}});
                    bs.back().ahead = kind;
                }
                PfBatch & b = bs.back();
                const int place = pfa_place(e, kind == 2, (int) bs.size() - 1, b.cp, b.wait);
                b.ex.push_back({e, place});
            } else {
            if (ram && (bs.empty() || bs.back().ex.empty() || (int) bs.back().ex.size() >= ncp_room || bs.back().np + cnt[(size_t) e] > ncp_pairs)) bs.push_back({t, 0, at, 0, {}});
            if (ram) bs.back().ex.push_back({e, (int) bs.back().ex.size()});
            }
            const int idx = ram ? bs.back().ex.back().second : so ? so[e] : e;
            for (int c = 0; c < cnt[(size_t) e]; c += bn) {
                const int w = std::min(bn, cnt[(size_t) e] - c);
                if (!ram && (bs.empty() || bs.back().np + w > ncp_pairs)) bs.push_back({t, 0, at + c, 0, {}});
                if (t >= ncp_tiles) return fail("a prompt's experts make more tiles than there is room for");
                te[t] = idx; tp[t] = at + c - bs.back().p0; tn[t] = w; ++t;
                bs.back().nt++; bs.back().np += w;
            }
            at += cnt[(size_t) e];
        }
        if ((int) bs.size() > ncp_ords) return fail("a prompt's experts make more batches than there is room for");
        for (size_t b = 0; b < bs.size(); ++b) nt[b] = bs[b].nt;
        for (int i = 0; i < P; ++i) { const int q = off[(size_t) h_nsel[i]]++; pos[q] = i / NU; inv[i] = q; }
        copy(mpos, pos, (size_t) P * 4, H2D); copy(minv, inv, (size_t) P * 4, H2D);
        if (t == 0) return err.empty();                             // (all of it the processor's)
        copy(mte, te, (size_t) t * 4, H2D); copy(mtp0, tp, (size_t) t * 4, H2D); copy(mtn, tn, (size_t) t * 4, H2D);
        copy(mnt, nt, bs.size() * 4, H2D);
        return err.empty();
    }
    // a batch's experts into ring buffer r, on the copy queue, once the last batch that used it is done
    bool nc_pf_send(int li, const PfBatch & b, int r) {
        const bool staged = pf_stage_job(li, b);                    // (TIERLM_Q4X_PREFILL_STAGE, TIERLM_PIN_PARTS: see pf_stage_send)
        if (o.ram_fetch || staged) {
            std::vector<int> ex;
            for (const auto & x : b.ex) ex.push_back(x.first);
#if !defined(TLM_HOST_EMU)
            if (staged) send_no[r] = sends.push([this, li, ex, r] { return pf_stage_send(li, ex, r); });
            else
            send_no[r] = sends.push([this, li, ex, r] { return pf_fetch_send(li, ex, r); });
#else
            const std::string e = pf_fetch_send(li, ex, r);
            if (!e.empty()) return fail(e);
#endif
            return true;
        }
        const Layer & L = m.layers[(size_t) li];
        const size_t es[4] = {(size_t) L.gate_up.nb2, (size_t) L.gate.nb2, (size_t) L.up.nb2, (size_t) L.down.nb2};
#if !defined(TLM_HOST_EMU)
        if (cudaStreamWaitEvent(ncp_copy, ncp_done[r], 0) != cudaSuccess) return fail("the experts' copy queue failed");
        const cudaStream_t cs = ncp_copy;
#else
        const rstream_t cs = stream;
#endif
        std::vector<const uint8_t *> s[4];
        for (size_t i = 0; i < b.ex.size(); ++i) {
            const uint8_t * pt[4] = {};
            if (!o.ram_expert(o.ram_expert_user, li, b.ex[i].first, pt)) return fail("an expert in RAM isn't where it should be");
            for (int k = 0; k < 4; ++k) if (pt[k]) s[k].push_back(pt[k]);
        }
        for (int k = 0; k < 4; ++k) {
            if (s[k].empty()) continue;
            if (s[k].size() != b.ex.size() || es[k] == 0) return fail("an expert in RAM isn't where it should be");
            uint8_t * const base = const_cast<uint8_t *>(pf_ring_at(r, k));
            for (size_t i = 0, j; i < s[k].size(); i = j) {         // (neighbours in one copy)
                for (j = i + 1; j < s[k].size() && s[k][j] == s[k][j - 1] + es[k]; ++j) {}
                r_copy(base + i * es[k], s[k][i], (j - i) * es[k], H2D, cs);
                pf_sent += (double) ((j - i) * es[k]);
                if (o.ram_locked && o.ram_locked(o.ram_expert_user, li, b.ex[i].first)) pf_locked_b += (j - i) * es[k];
            }
        }
#if !defined(TLM_HOST_EMU)
        if (cudaEventRecord(ncp_in[r], ncp_copy) != cudaSuccess) return fail("the experts' copy queue failed");
#endif
        return true;
    }
    double pf_sent = 0;
    bool nc_pf_experts(int li, const Layer & L, int n, int bn, const std::vector<PfBatch> & bs, size_t sent, int first) {
        const NcLayer & N = L.nc;
        const int NU = m.n_expert_used, F = N.ff > 0 ? N.ff : m.n_ff_exp, LW = m.latent;
        // (Nemotron: nothing else for the card while the first experts are on their way)
        if (m.nm && !nc_pf_ffn(L.up_s, L.down_s, hqp, ybp, n, "shared expert")) return false;
        if (!gemm_go(N.lat_down, m.nm ? hqp : h2qp, E / 32, E, latp, LW, n, "latent in")) return false;
        nc_pf_quant(latp, LW, n, latqp);
        size_t ri = 0;                                              // RAM batches so far
        for (size_t k = 0; k < bs.size(); ++k) {
            const PfBatch & b = bs[k];
            const bool ram = !b.ex.empty();
            const int r = ram ? (int) ((first + ri) % kNcPfRing) : 0;
            const uint8_t * wu = (const uint8_t *) L.up.data, * wd = (const uint8_t *) L.down.data;
            if (ram) {
                if (ri >= sent) { if (!nc_pf_send(li, b, r)) return false; }
                wu = pf_ring_at(r, 2); wd = pf_ring_at(r, 3);
#if !defined(TLM_HOST_EMU)
                if (!pf_sent_to(r)) return false;
                if (cudaStreamWaitEvent(stream, ncp_in[r], 0) != cudaSuccess) return fail("the experts' copy queue failed");
#endif
            }
            PfGrp g{wu, b.t0, b.nt, (int) k};
            pf_grp = &g;
            const bool a = gemm_go(L.up, latqp, LW / 32, LW, gup, F, b.np, "experts up", ram ? nullptr : L.sc_up, mpos + b.p0, true, bn);
            if (a) go("k_pf_nc_act", k_pf_nc_act, dim3((unsigned) (((size_t) b.np * (F / 32) + 7) / 8)), dim3(256), 0, (const float *) gup, F, b.np, actp, m.relu2_clamp);
            g.w = wd;
            const bool c = a && gemm_go(L.down, actp, F / 32, F, ydp + (size_t) b.p0 * LW, LW, b.np, "experts down", ram ? nullptr : L.sc_down, nullptr, true, bn);
            pf_grp = nullptr;
            if (!c) return false;
            if (ram) {
#if !defined(TLM_HOST_EMU)
                if (cudaEventRecord(ncp_done[r], stream) != cudaSuccess) return fail("the experts' copy queue failed");
#endif
                ++ri;
                // the batch that uses this buffer next: its copy can be queued now
                size_t q = 0;
                for (const PfBatch & x : bs) { if (x.ex.empty()) continue; if (q++ == ri - 1 + kNcPfRing) { if (sent == q - 1) { if (!nc_pf_send(li, x, r)) return false; ++sent; } break; } }
            }
        }
        ncp_turn = (int) ((first + ri) % kNcPfRing);
        pf_mark("experts");
        MoeCombArgs cb;
        std::memset(&cb, 0, sizeof cb);
        cb.yd = ydp; cb.yd_stride = LW; cb.inv = minv; cb.wsel = wselp; cb.y = moep; cb.y_stride = LW; cb.E = LW; cb.topk = NU;
        go("k_moe_combine", k_moe_combine, dim3((unsigned) ((LW + 255) / 256), (unsigned) n), dim3(256), 0, cb);
        if (m.nm) {
            nc_pf_quant(moep, LW, n, moeqp);
            if (!gemm_go(N.lat_up, moeqp, LW / 32, LW, yp, E, n, "latent out")) return false;
            pf_mark("sum, latent out");
            return err.empty();
        }
        NcNormJob j;
        std::memset(&j, 0, sizeof j);
        j.x = moep; j.xs = LW; j.ns = 1; j.w = N.routed_norm; j.q = moeqp; j.qs = LW / 32;
        nc_pf_norm(&j, 1, LW, m.rms_eps, false, n);
        if (!gemm_go(N.lat_up, moeqp, LW / 32, LW, yp, E, n, "latent out")) return false;
        if (!nc_pf_ffn(L.up_s, L.down_s, hqp, ybp, n, "shared expert")) return false;
        pf_mark("shared expert, sum");
        return err.empty();
    }

    bool nc_record_prefill(int n, int pos0, int n_logits) {
        const int NU = m.n_expert_used, nch = (n + 15) / 16;
        pf_save();
        pf_sent = 0;
        pf_inputs(n, pos0);
        ncp_picks.assign((size_t) m.n_layer * n * NU, -1);
        NcNormJob j[2];
        { const int nj = nc_pf_reads(0, j); nc_pf_norm(j, nj, E, m.rms_eps, false, n); }
        pf_mark("embedding");
        std::vector<PfBatch> bs;
        for (int li = 0; li < m.n_layer; ++li) {
            const Layer & L = m.layers[(size_t) li];
            const NcLayer & N = L.nc;
            const bool moe_l = N.ffn == 'E';
            const int bn = n * NU / m.n_expert >= 48 ? 64 : 32;
            size_t sent = 0;
            const int first = ncp_turn;
            if (moe_l) {
                if (!nc_pf_route(L, n) || !nc_pf_plan(li, L, n, bn, bs)) return false;
                std::memcpy(&ncp_picks[(size_t) li * n * NU], h_nsel, (size_t) n * NU * 4);
                for (const PfBatch & b : bs)                        // the first copies start before the mixer
                    if (!b.ex.empty() && sent < (size_t) kNcPfRing) { if (!nc_pf_send(li, b, (int) ((first + sent) % kNcPfRing))) return false; ++sent; }
                pf_mark("router, plan");
            }
            if (!nc_pf_mixer(li, L, n, pos0)) return false;
            pf_mark("products out");
            const int nx = N.ffn ? 1 : nc_pf_reads(li + 1, j);
            if (N.ffn) j[0] = nc_pf_job(nc_read(N.rf, N.ffn_norm, h, hq), hp, hqp, Xp);
            nc_pf_write(yp, nullptr, N.wa, N.ma, j, nx, n);
            pf_mark("streams");
            if (N.ffn) {
                if (moe_l ? !nc_pf_experts(li, L, n, bn, bs, sent, first) : !nc_pf_ffn(N.up_d, N.down_d, hqp, yp, n, "dense part")) return false;
                if (!moe_l) pf_mark("dense part");
                const int nn = nc_pf_reads(li + 1, j);
                nc_pf_write(yp, moe_l ? ybp : nullptr, N.wf, N.mf, j, nn, n);
                pf_mark("streams");
            }
            if (!err.empty()) return false;
        }
        // the head for the last columns (the last read and norm came with the last layer's write)
        const bool many = pfs.size() > 1;                           // (each conversation's last column, brought to the front)
        if (many) for (size_t i = 0; i < pfs.size(); ++i) pf_front(hqp, (size_t) E / 32, i);
        const int kl = many ? 0 : nch - 1, wl = many ? (int) pfs.size() : n - 16 * kl;
        if (many) n_logits = wl;
        cur = pfst + kl;
        if (!products({{m.head, wseg(m.head, WE_STORE, logits, vstride, 1.0f, 0, m.n_vocab)}}, hqp + (size_t) kl * 16 * (E / 32), E / 32, E, wl, "output head")) return false;
        pf_base();
        copy(h_logits, logits + (size_t) (wl - n_logits) * vstride, (size_t) n_logits * vstride * 4, D2H);
        return err.empty();
    }
