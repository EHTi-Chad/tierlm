    // A dense model's prompt with feed-forward parts in RAM or on the drive (included inside q4x_engine.cu's class Impl): their weights stream
    // through a few buffers on the card, the next layer's copied while this one's attention and products run, so a piece of a prompt costs about
    // the longer of the two, not the sum. Page-locked RAM is copied from where it lies. Other memory (a mapped file, RAM that couldn't be pinned)
    // goes through page-locked buffers: a helper thread asks the drive for the whole part at once, then a few threads fill the buffer in blocks,
    // each on its way to the card as soon as the ones before it are there. The replies still work these layers out on the processor.
    // Between prompts the reader's memory isn't idle: it holds as many of these parts as fit (those on the drive first), so replies run them on the
    // card. A prompt writes over them, and the first step after it has them copied back (dn_back). TIERLM_Q4X_PREFILL_LEND=0: not done
    // TIERLM_Q4X_PREFILL_RAM=0: off, such prompts are read 16 tokens at a time. TIERLM_Q4X_PREFILL_DENSE_RING=n: buffers (2 to 4, default 2)
    static constexpr int kDnMost = 4;
    struct DnPart { int li = 0; Mat w[3]; size_t n[3] = {}, at[3] = {}; bool pinned = false; };   // gate, up, down: bytes, and where in a buffer
    std::vector<DnPart> dn;                             // in the layers' order
    int dn_n = 0, dn_k = 0;                             // buffers; the next of dn to be used in this piece
    size_t dn_bytes = 0;                                // of a buffer
    uint8_t * dn_ring = nullptr, * h_dn = nullptr;      // [dn_n][dn_bytes]: the card's, and page-locked (null: every part is pinned)
    int dn_has[kDnMost] = {-1, -1, -1, -1};             // which of dn a buffer holds
    size_t dn_job[kDnMost] = {};
    double dn_sent = 0;
    Sends dn_jobs;
    std::vector<std::pair<int, uint8_t *>> dn_guest;    // (of dn, where it lies in the reader's memory between prompts)
    void * dn_pad = nullptr;                            // (see dn_even)
    bool dn_gone = false;                               // a prompt wrote over them
#if !defined(TLM_HOST_EMU)
    cudaStream_t dn_copy = nullptr;
    cudaEvent_t dn_in[kDnMost] = {}, dn_done[kDnMost] = {};
#endif
    bool dn_model() const { return m.plain && m.n_expert == 0 && !ramx.empty(); }
    static int dn_want() { static const int v = std::getenv("TIERLM_Q4X_PREFILL_DENSE_RING") ? std::atoi(std::getenv("TIERLM_Q4X_PREFILL_DENSE_RING")) : 2; return std::clamp(v, 2, kDnMost); }
    // the parts and the buffers' size (before pf_alloc's list). false: a layer without its host addresses
    bool dn_plan() {
        dn.clear(); dn_bytes = 0;
        for (const Ramx & rx : ramx) {
            const Layer & L = m.layers[(size_t) rx.layer];
            DnPart d;
            d.li = rx.layer; d.pinned = L.ram_pinned;
            const Mat * const w[3] = {&L.ram_gate, &L.ram_up, &L.ram_down};
            size_t at = 0;
            for (int k = 0; k < 3; ++k) {
                if (!w[k]->data || w[k]->ne1 != (k < 2 ? m.n_ff_shexp : E)) return false;
                d.w[k] = *w[k]; d.n[k] = w[k]->nb1 * (size_t) w[k]->ne1; d.at[k] = at;
                at += (d.n[k] + 255) & ~(size_t) 255;
            }
            dn_bytes = std::max(dn_bytes, at);
            dn.push_back(d);
        }
        std::sort(dn.begin(), dn.end(), [](const DnPart & a, const DnPart & b) { return a.li < b.li; });
        dn_n = dn_want();                               // (also with one part: a load's measured size must not depend on their number)
        return !dn.empty();
    }
    bool dn_open() {                                    // the page-locked side and the copy queue (after pf_alloc's memory)
        bool host = false;
        for (const DnPart & d : dn) host = host || !d.pinned;
        if (host && !r_alloc_host((void **) &h_dn, (size_t) dn_n * dn_bytes)) return fail("couldn't pin host memory for a prompt's layers");
#if !defined(TLM_HOST_EMU)
        if (cudaStreamCreateWithFlags(&dn_copy, cudaStreamNonBlocking) != cudaSuccess) return fail("couldn't make a GPU stream");
        for (int i = 0; i < dn_n; ++i)
            if (cudaEventCreateWithFlags(&dn_in[i], cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&dn_done[i], cudaEventDisableTiming) != cudaSuccess) return fail("couldn't make a GPU event");
#endif
        for (int & h : dn_has) h = -1;
        return true;
    }
    void dn_free() {
        dn_jobs.end();
#if !defined(TLM_HOST_EMU)
        if (dn_copy) { (void) cudaStreamSynchronize(dn_copy); cudaStreamDestroy(dn_copy); }
        dn_copy = nullptr;
        for (int i = 0; i < kDnMost; ++i) { if (dn_in[i]) cudaEventDestroy(dn_in[i]); if (dn_done[i]) cudaEventDestroy(dn_done[i]); dn_in[i] = dn_done[i] = nullptr; }
#endif
        if (h_dn) r_free_host(h_dn);
        h_dn = nullptr;
    }
    // What to add to the `room` bytes dn_lend gets, so that it holds whole parts: 7.6 of them hold 7, and what the 0.6 takes is a part less in
    // VRAM (Qwen3.8-9B with MTP: 28 of 32 on the card, 29 without the reader). Made whole, the parts on the card are as many as fit beside the rest of the
    // engine. Whatever the number of parts, as in dn_plan. TIERLM_Q4X_PREFILL_LEND_EVEN=0: not done
    size_t dn_even(size_t room) const {
        const char * e = std::getenv("TIERLM_Q4X_PREFILL_LEND"), * v = std::getenv("TIERLM_Q4X_PREFILL_LEND_EVEN");
        if ((e && e[0] == '0') || (v && v[0] == '0') || !dn_bytes || room % dn_bytes == 0) return 0;
        return dn_bytes - room % dn_bytes;
    }
    // the parts replies run on the card from [from, from + room) of the reader's memory. Before any step is recorded: their layers are then the card's
    void dn_lend(uint8_t * from, size_t room) {
        dn_guest.clear();
        const char * e = std::getenv("TIERLM_Q4X_PREFILL_LEND");
        if (e && e[0] == '0') return;
        std::vector<int> order;
        for (int pass = 0; pass < 2; ++pass) for (int k = 0; k < (int) dn.size(); ++k) if (dn[(size_t) k].pinned == (pass == 1)) order.push_back(k);
        // (SenseNova-Loop: a layer a word runs twice is here twice, with the same weights. It goes first, and is copied once)
        auto runs = [&](int k) { int c = 0; for (const DnPart & x : dn) c += x.w[0].data == dn[(size_t) k].w[0].data; return c; };
        if (m.sn) std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return runs(a) > runs(b); });
        size_t at = 0;
        for (int k : order) {
            const DnPart & d = dn[(size_t) k];
            const size_t need = d.at[2] + ((d.n[2] + 255) & ~(size_t) 255);
            const uint8_t * there = nullptr;
            for (const auto & g : dn_guest) if (dn[(size_t) g.first].w[0].data == d.w[0].data) there = g.second;
            if (!there && at + need > room) continue;
            Layer & L = m.layers[(size_t) d.li];
            Mat * const w[3] = {&L.gate_s, &L.up_s, &L.down_s};
            for (int q = 0; q < 3; ++q) { *w[q] = d.w[q]; w[q]->data = (there ? there : from + at) + d.at[q]; }
            ramx_of[(size_t) d.li] = -1;                // (its mailbox stays, never written to)
            if (there) continue;
            dn_guest.push_back({k, from + at});
            at += need;
        }
        dn_gone = !dn_guest.empty();                    // (the first step brings them)
    }
    int ram_lent() const override { return (int) dn_guest.size(); }
    // ahead of a step: the parts a prompt wrote over are on their way back, and the step's kernels wait for them
    bool dn_back() {
        if (!dn_gone) return true;
        for (int & h : dn_has) h = -1;                  // (they lie over the ring too)
        int r = 0;
        for (auto & g : dn_guest) {
            const DnPart & d = dn[(size_t) g.first];
            if (d.pinned) { for (int q = 0; q < 3; ++q) r_copy(g.second + d.at[q], d.w[q].data, d.n[q], H2D, stream); continue; }
            const std::string e = dn_stage(g.first, r, g.second);
            if (!e.empty()) return fail(e);
#if !defined(TLM_HOST_EMU)
            if (cudaStreamWaitEvent(stream, dn_in[r], 0) != cudaSuccess) return fail("a prompt's copy queue failed");
#endif
            r = (r + 1) % dn_n;
        }
        r_kick(stream);
        dn_gone = false;
        return true;
    }
    // (the helper thread, or dn_back) part k through buffer r's page-locked half, to `to` on the card
    std::string dn_stage(int k, int r, uint8_t * to) {
        const DnPart & d = dn[(size_t) k];
#if !defined(TLM_HOST_EMU)
        if (cudaSetDevice(o.device) != cudaSuccess || cudaEventSynchronize(dn_in[r]) != cudaSuccess) return "a prompt's copy queue failed";   // (its last copy has left it)
        if (cudaStreamWaitEvent(dn_copy, dn_done[r], 0) != cudaSuccess) return "a prompt's copy queue failed";
        const rstream_t cs = dn_copy;
#else
        const rstream_t cs = stream;
#endif
        if (o.ram_dense_ahead) o.ram_dense_ahead(o.ram_dense_user, d.li);
        struct Block { uint8_t * to; const uint8_t * from; size_t n; };
        std::vector<Block> b;
        constexpr size_t kBlock = (size_t) 2 << 20;
        uint8_t * const h = h_dn + (size_t) r * dn_bytes, * const c = to;
        for (int q = 0; q < 3; ++q)
            for (size_t x = 0; x < d.n[q]; x += kBlock) b.push_back({h + d.at[q] + x, (const uint8_t *) d.w[q].data + x, std::min(kBlock, d.n[q] - x)});
        std::vector<std::atomic<char>> ready(b.size());
        for (auto & x : ready) x.store(0, std::memory_order_relaxed);
        std::atomic<size_t> next{0};
        auto fill = [&](bool one) {
            for (size_t i; (i = next.fetch_add(1)) < b.size();) { std::memcpy(b[i].to, b[i].from, b[i].n); ready[i].store(1, std::memory_order_release); if (one) return; }
        };
        std::vector<std::thread> th;
        const int nt = std::clamp((int) std::thread::hardware_concurrency() / 4, 1, 6);
        try { for (int i = 0; i < nt; ++i) th.emplace_back([&] { fill(false); }); } catch (const std::system_error &) {}     // (fewer, then)
        for (size_t i = 0; i < b.size();) {             // in order, those that are there together
            size_t e = i;
            while (e < b.size() && ready[e].load(std::memory_order_acquire)) ++e;
            if (e == i) { fill(true); if (!ready[i].load(std::memory_order_acquire)) std::this_thread::yield(); continue; }
            for (; i < e; ++i) r_copy(c + (b[i].to - h), b[i].to, b[i].n, H2D, cs);
            r_kick(cs);
        }
        for (auto & t : th) t.join();
#if !defined(TLM_HOST_EMU)
        if (cudaEventRecord(dn_in[r], cs) != cudaSuccess) return "a prompt's copy queue failed";
        r_kick(cs);
#endif
        return "";
    }
    bool dn_send(int k) {                               // part k on its way to its buffer
        const int r = k % dn_n;
        if (dn_has[r] == k) return true;                // (still there from the piece before: as many buffers as parts)
        dn_has[r] = k;
        const DnPart & d = dn[(size_t) k];
        for (size_t x : d.n) dn_sent += (double) x;
        if (!d.pinned) { dn_job[r] = dn_jobs.push([this, k, r] { return dn_stage(k, r, dn_ring + (size_t) r * dn_bytes); }); return true; }
        dn_job[r] = 0;
#if !defined(TLM_HOST_EMU)
        if (cudaStreamWaitEvent(dn_copy, dn_done[r], 0) != cudaSuccess) return fail("a prompt's copy queue failed");
        const rstream_t cs = dn_copy;
#else
        const rstream_t cs = stream;
#endif
        for (int q = 0; q < 3; ++q) r_copy(dn_ring + (size_t) r * dn_bytes + d.at[q], d.w[q].data, d.n[q], H2D, cs);
#if !defined(TLM_HOST_EMU)
        if (cudaEventRecord(dn_in[r], cs) != cudaSuccess) return fail("a prompt's copy queue failed");
        r_kick(cs);
#endif
        return true;
    }
    bool dn_begin() {
        dn_k = 0; dn_sent = 0; dn_gone = !dn_guest.empty();
        for (int i = 0; i < dn_n && i < (int) dn.size(); ++i) if (!dn_send(i)) return false;
        return true;
    }
    // layer li's feed-forward part over all n columns, into yshp, its weights from the buffer they were sent to
    bool dn_run(int li, int n) {
        const int k = dn_k++, r = k % dn_n;
        if (k >= (int) dn.size() || dn[(size_t) k].li != li) return fail("a prompt's layers in RAM are out of order");
        const DnPart & d = dn[(size_t) k];
        if (dn_job[r]) { const std::string e = dn_jobs.wait(dn_job[r]); if (!e.empty()) return fail(e); }
#if !defined(TLM_HOST_EMU)
        if (cudaStreamWaitEvent(stream, dn_in[r], 0) != cudaSuccess) return fail("a prompt's copy queue failed");
#endif
        Layer L;
        Mat * const w[3] = {&L.gate_s, &L.up_s, &L.down_s};
        for (int q = 0; q < 3; ++q) { *w[q] = d.w[q]; w[q]->data = dn_ring + (size_t) r * dn_bytes + d.at[q]; }
        if (!pf_shared(L, n)) return false;
#if !defined(TLM_HOST_EMU)
        if (cudaEventRecord(dn_done[r], stream) != cudaSuccess) return fail("a prompt's copy queue failed");
        r_kick(stream);
#endif
        return k + dn_n < (int) dn.size() ? dn_send(k + dn_n) : true;
    }
    bool dn_finish(bool ok) {                           // no job left; after a failure nothing in the buffers is trusted
        const std::string e = dn_jobs.wait(dn_jobs.put);
        dn_jobs.clear();
        if (!ok || !e.empty()) for (int & h : dn_has) h = -1;
        return e.empty() ? ok : fail(e);
    }
