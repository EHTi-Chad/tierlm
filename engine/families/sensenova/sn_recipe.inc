    // SenseNova-Loop (included inside q4x_engine.cu's class Impl; kernels: sn_kernels.cuh). A dense Qwen3.5 (Model::plain) whose layers come one a visit;
    // those with Layer::sn work on 2 streams. The step: while such a layer is recorded, X, injf and HC are the streams' (SnStreams), so every kernel that
    // adds a block's output adds it to both. Prompts keep them apart (X2p, injf2p): there the output is taken in by the next router's own launch.
    float * X2 = nullptr, * injf2 = nullptr, * sn_part = nullptr, * X2p = nullptr, * injf2p = nullptr;
    float * sn_one = nullptr;                           // the one stream, while X is the two
    struct SnStreams {
        Impl & e; const bool on; float * x, * inj; int hc;
        SnStreams(Impl & e_, bool on_) : e(e_), on(on_), x(e_.X), inj(e_.injf), hc(e_.HC) { if (on) { e.sn_one = x; e.X = e.X2; e.injf = e.injf2; e.HC = sn::kMS; } }
        ~SnStreams() { if (on) { e.X = x; e.injf = inj; e.HC = hc; } }
        SnStreams(const SnStreams &) = delete;
        SnStreams & operator=(const SnStreams &) = delete;
    };
    sn::MixArgs sn_args(const Layer & L, bool ffn) const {
        sn::MixArgs a;
        std::memset(&a, 0, sizeof a);
        a.E = E; a.w = ffn ? L.sn.fw : L.sn.aw; a.b = ffn ? L.sn.fb : L.sn.ab; a.rows = m.sn_fixed ? 2 * sn::kMS : sn::kRows; a.norm = ffn ? L.mix_ffn.norm : L.mix_attn.norm;
        a.pre_scale = m.sn_pre; a.eps = m.rms_eps; a.iters = m.sn_iters;
        return a;
    }
    // the router before a block, in place of its RMS norm: h, hq and the shares (injf2), the streams mixed
    bool sn_mixer(const Layer & L, bool ffn, int W) {
        sn::MixArgs a = sn_args(L, ffn);
        const bool in = L.sn.enter && !ffn;
        a.x = in ? sn_one : X2; a.x_stride = in ? E : 2 * E; a.two = in ? 0 : E; a.X2 = X2; a.part = sn_part; a.h = h; a.hq = hq; a.post = injf2; a.n_dev = &cur->n;
        const int S = 2 * E / sn::kSlice;
        go("k_sn_in", sn::k_sn_in, dim3((unsigned) S), dim3(256), 0, a);
        go("k_sn_mix", sn::k_sn_mix, dim3((unsigned) W), dim3(256), 0, a, S);
        return err.empty();
    }
    void sn_leave(int W) { go("k_sn_leave", sn::k_sn_leave, dim3((unsigned) ((E + 255) / 256), (unsigned) W), dim3(256), 0, X, (const float *) X2, (const float *) nullptr, (const float *) nullptr, E, (const int *) &cur->n); }
    // the same over a prompt's n columns
    bool sn_pf_mixer(const Layer & L, bool ffn, int n) {
        sn::MixArgs a = sn_args(L, ffn);
        const bool in = L.sn.enter && !ffn;
        a.x = in ? Xp : X2p; a.x_stride = in ? E : 2 * E; a.two = in ? 0 : E; a.X2 = X2p; a.h = hp; a.hq = hqp; a.post = injf2p; a.N = n;
        a.add = pf_owed; a.add_inj = injf2p; a.add_one = in ? 1 : 0;
        go("k_sn_pf", sn::k_sn_pf, dim3((unsigned) ((n + sn::kPfTok - 1) / sn::kPfTok)), dim3(256), 0, a);
        pf_owed = nullptr;
        return err.empty();
    }
    void sn_pf_leave(int n) {
        go("k_sn_leave", sn::k_sn_leave, dim3((unsigned) ((E + 255) / 256), (unsigned) n), dim3(256), 0, Xp, (const float *) X2p, pf_owed, (const float *) injf2p, E, (const int *) nullptr);
        pf_owed = nullptr;
    }
    bool sn_shapes() {
        if (!m.sn) return true;
        if (!m.plain || m.n_expert > 0 || m.v_grouped) return fail("two streams in a model of another kind");
        if (E % sn::kSlice || E > 256 * sn::kPer || m.sn_iters < 1) return fail("two streams of an unexpected width");
        bool in = false;                                // (entered and left in turn, every layer between with its routers)
        for (const Layer & L : m.layers) {
            const bool two = L.sn.aw != nullptr;
            if (two && (!L.sn.ab || !L.sn.fw || !L.sn.fb)) return fail("a stream router is missing");
            if (L.sn.enter ? in || !two : in != two) return fail("streams that aren't entered and left in turn");
            in = two && !L.sn.leave;
        }
        return !in || fail("streams that are never left");
    }
