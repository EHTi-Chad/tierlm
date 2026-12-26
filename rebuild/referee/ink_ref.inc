// Inkling 2 (inkling2, inkling2_loop), the whole sequence at once, in the order Hugging Face's Inkling2LoopForCausalLM has it (tests/tiny_inkling2.py and src/model/ink.cpp in b5e8b85 were checked against that).
// Included by plain_ref.cpp. ids -> the last depth mixer's output [N][E], before the output norm. Every value from its definition: no caches, no packed weights, no scales folded into others.
// BREAK=name: one part done wrongly (sink, rel, tau, clip, conv, dyn, gate, res, loop, situ), to see that a text notices it.
static V ink_hidden(const std::vector<int> & ids) {
    const std::string A = arch + "."; auto kv = [&](const std::string & k, double d) { return K.count(A + k) ? K[A + k] : d; };
    const char * br = std::getenv("BREAK"); auto broken = [&](const char * s) { return br && !std::strcmp(br, s); };
    const bool old = K.count(A + "num_loops") > 0;                              // the earlier layout: block_count counts the visits, the gates have other names
    const int P = (int) (old ? kv("num_loops", 1) : kv("loop.count", 1)), lo = (int) (old ? kv("loop.core_start", 0) : kv("loop.start", 0)), hi = (int) (old ? kv("loop.core_end", 0) : kv("loop.end", 0));
    const int L = (int) kv("block_count", 0) - (old ? (P - 1) * (hi - lo) : 0), E = (int) kv("embedding_length", 0), B = (int) kv("attn_res.block_size", 0), KC = (int) kv("shortconv.l_cache", 0), DR = (int) kv("attention.relative_length", 0);
    const int SW = (int) kv("attention.sliding_window", 0), EX = (int) kv("attention.relative_extent", 0); const double cq = kv("attention.qk_clip", 0), cr = kv("attention.relative_clip", 0), fl = kv("attention.log_scale_floor", 1), al = kv("attention.log_scale_alpha", 0);
    const double gb = kv("activation.situ_beta", 0), ub = kv("activation.situ_linear_beta", 0), ws = kv("expert_weights_scale", 1); const int NE = (int) kv("expert_count", 0), NU = (int) kv("expert_used_count", 0);
    auto sig = [](double z) { return 1 / (1 + std::exp(-z)); };
    // Attention over the depth: the blocks' outputs and cur, each normed without a weight, mixed by a learned query. queries: rows of the tensor; which: the row
    auto mix = [&](const std::vector<V> & bl, const V & cur, const V & q) { std::vector<const V *> all; for (const V & b : bl) all.push_back(&b); all.push_back(&cur); V o((size_t) N * E);
        par(N, [&](int64_t c) { const int n = (int) all.size(); std::vector<double> s(n), f(n); double m = -1e300, t = 0; for (int b = 0; b < n; ++b) { const float * p = &(*all[b])[(size_t) c * E]; double a = 0, z = 0; for (int i = 0; i < E; ++i) a += (double) p[i] * p[i]; f[b] = 1 / std::sqrt(a / E + 1e-6); for (int i = 0; i < E; ++i) z += p[i] * f[b] * q[i]; s[b] = z / std::sqrt((double) E); m = std::max(m, s[b]); }
            for (double & z : s) t += z = std::exp(z - m); for (int b = 0; b < n; ++b) { const float * p = &(*all[b])[(size_t) c * E]; for (int i = 0; i < E; ++i) o[(size_t) c * E + i] += (float) (s[b] / t * f[b] * p[i]); } }); return o; };
    auto qrow = [&](const std::string & n, int r) { V q(E); row(TT.at(n), r, q.data()); return q; };
    auto clip = [&](V & x, int w, double thr) { if (broken("clip")) return; for (size_t r = 0; r < x.size(); r += w) { double s = 0; for (int i = 0; i < w; ++i) s += (double) x[r + i] * x[r + i]; const double f = std::min(1.0, thr / (std::sqrt(s) + 1e-6)); for (int i = 0; i < w; ++i) x[r + i] = (float) (x[r + i] * f); } };
    // (x + a causal convolution of each channel [+ taps of the token's own, one set per key head]) / sqrt(taps + 1)
    auto conv = [&](const V & x, const std::string & n, const V * dyn, int heads) { const int C = (int) (x.size() / N); V w((size_t) C * KC), o(x.size()); for (int i = 0; i < C; ++i) row(TT.at(n), i, &w[(size_t) i * KC]); const double f = 1 / std::sqrt((dyn ? 2.0 : 1.0) * KC + 1);
        par(N, [&](int64_t c) { for (int i = 0; i < C; ++i) { double t = x[(size_t) c * C + i]; for (int lag = 0; lag < KC && lag <= c && !broken("conv"); ++lag) { const double v = x[(size_t) (c - lag) * C + i]; t += v * w[(size_t) i * KC + KC - 1 - lag]; if (dyn && !broken("dyn")) t += v * (*dyn)[((size_t) c * heads + i / (C / heads)) * KC + lag]; } o[(size_t) c * C + i] = (float) (t * f); } }); return o; };
    static const char * site[4] = {"loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_", "loop_ffn_ctrl_"}, * site0[4] = {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"};
    auto gate = [&](const std::string & b, int k, const V & cur, const V & msg) { V a = cur, m = msg, in((size_t) N * 2 * E); rms(a, E, nullptr); rms(m, E, nullptr); for (int c = 0; c < N; ++c) { std::copy_n(&a[(size_t) c * E], E, &in[(size_t) c * 2 * E]); std::copy_n(&m[(size_t) c * E], E, &in[((size_t) c * 2 + 1) * E]); }
        const std::string p = b + (old ? site0 : site)[k]; const V d = mul(p + "down.weight", in), g = mul(p + "gain.weight", d), f = mul(p + "forget.weight", d); V o(cur.size()); for (size_t i = 0; i < o.size(); ++i) o[i] = (float) (cur[i] - std::tanh((double) f[i]) * cur[i] + std::tanh((double) g[i]) * msg[i]); return o; };
    V x((size_t) N * E); for (int c = 0; c < N; ++c) row(TT.at("token_embd.weight"), ids[c], &x[(size_t) c * E]); { const V n = vec("token_embd_norm.weight"); rms(x, E, &n); }
    std::vector<V> blocks;
    auto layer = [&](int l, const std::vector<V> * msg) {
        const std::string b = "blk." + std::to_string(l) + "."; const bool full = has(b + "attn_q_inp_norm.weight"); V in[3];
        for (int j = 0; j < 3; ++j) { in[j] = l == 0 ? x : j && !full ? in[0] : mix(blocks, x, qrow(b + "attn_res_query.weight", full ? j : 0)); }
        if (msg) for (int j = 0; j < 3; ++j) in[j] = gate(b, j, in[j], (*msg)[j]);
        static const char * nn[3] = {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"}; for (int j = 0; j < 3; ++j) { const V n = vec(b + (full ? nn[j] : "attn_norm.weight")); rms(in[j], E, &n); }
        const T & tc = TT.at(b + "attn_q_clip.weight"); const int D = (int) tc.d[0], H = (int) tc.d[1], G = (int) (TT.at(b + "attn_k.weight").d[1] / D), X = full ? EX : SW;
        V q = mul(b + "attn_q.weight", in[0]), r = mul(b + "attn_rel.weight", in[0]); V qs((size_t) H * D), rs((size_t) H * DR), tab((size_t) X * DR); for (int h = 0; h < H; ++h) { row(tc, h, &qs[(size_t) h * D]); row(TT.at(b + "attn_rel_clip.weight"), h, &rs[(size_t) h * DR]); } for (int d = 0; d < X; ++d) row(TT.at(b + "attn_rel_bias.weight"), d, &tab[(size_t) d * DR]);
        for (size_t i = 0; i < q.size(); ++i) q[i] *= qs[i % qs.size()]; for (size_t i = 0; i < r.size(); ++i) r[i] *= rs[i % rs.size()]; clip(q, D, cq); clip(r, DR, cr);
        V dk, dv; if (full) { dk = mul(b + "attn_k_conv_proj.weight", in[1]); dv = mul(b + "attn_v_conv_proj.weight", in[2]); }
        V k = conv(mul(b + "attn_k.weight", in[1]), b + "attn_k_conv.weight", full ? &dk : nullptr, G), v = conv(mul(b + "attn_v.weight", in[2]), b + "attn_v_conv.weight", full ? &dv : nullptr, G); clip(k, D, cq); rms(v, D, nullptr);
        const V sk = mul(b + "attn_sink_proj.weight", in[0]), og = mul(b + "attn_gate.weight", in[0]); V o((size_t) N * H * D);
        par(N, [&](int64_t c) { const double tau = full && !broken("tau") ? 1 + al * std::log(std::max(1.0, (c + 1) / fl)) : 1; const int64_t j0 = full ? 0 : std::max<int64_t>(0, c - SW + 1); std::vector<double> s(c + 1), y(D);
            for (int h = 0; h < H; ++h) { const int g = h * G / H; const float * p = &q[((size_t) c * H + h) * D], * u = &r[((size_t) c * H + h) * DR]; const double z0 = broken("sink") ? -1e300 : (double) sk[(size_t) c * H + h]; double m = z0, t = 0;
                for (int64_t j = j0; j <= c; ++j) { double z = 0, w = 0; const float * a = &k[((size_t) j * G + g) * D]; for (int i = 0; i < D; ++i) z += (double) p[i] * a[i]; if (c - j < X && !broken("rel")) for (int i = 0; i < DR; ++i) w += (double) u[i] * tab[(size_t) (c - j) * DR + i]; s[j] = tau * (z / std::sqrt((double) D) + w); m = std::max(m, s[j]); }
                t = std::exp(z0 - m); for (int64_t j = j0; j <= c; ++j) t += s[j] = std::exp(s[j] - m); std::fill(y.begin(), y.end(), 0.0); for (int64_t j = j0; j <= c; ++j) { const float * a = &v[((size_t) j * G + g) * D]; for (int i = 0; i < D; ++i) y[i] += s[j] / t * a[i]; }
                for (int i = 0; i < D; ++i) o[((size_t) c * H + h) * D + i] = (float) (y[i] * (broken("gate") ? 1 : sig(og[((size_t) c * H + h) * D + i]))); } });
        V a = conv(mul(b + "attn_output.weight", o), b + "attn_post_conv.weight", nullptr, 1);
        if (l % B == 0 && !broken("res")) blocks.push_back(x); else for (size_t i = 0; i < a.size(); ++i) a[i] += x[i];       // a block of layers starts a residual of its own
        V f = mix(blocks, a, vec(b + "ffn_res_query.weight")); if (msg) f = gate(b, 3, f, (*msg)[3]); { const V n = vec(b + "ffn_norm.weight"); rms(f, E, &n); }
        const V lg = mul(b + "ffn_gate_inp.weight", f), eb = has(b + "exp_probs_b.bias") ? vec(b + "exp_probs_b.bias") : V(NE, 0.f); std::vector<std::vector<std::pair<int, float>>> who(NE); const bool gu = has(b + "ffn_gate_up_exps.weight"); if (TT.at(b + "ffn_down_exps.weight").t == 40) rq(f);
        for (int c = 0; c < N; ++c) { std::vector<double> p(NE); std::vector<int> ix(NE); for (int e = 0; e < NE; ++e) { p[e] = sig(lg[(size_t) c * NE + e]); ix[e] = e; } std::partial_sort(ix.begin(), ix.begin() + NU, ix.end(), [&](int i, int j) { return p[i] + eb[i] > p[j] + eb[j]; }); double t = 0; for (int i = 0; i < NU; ++i) t += p[ix[i]]; for (int i = 0; i < NU; ++i) who[ix[i]].push_back({c, (float) (p[ix[i]] / t * ws)}); }
        V y((size_t) N * E); for (int e = 0; e < NE; ++e) { if (who[e].empty()) continue; V s; for (auto & w : who[e]) s.insert(s.end(), &f[(size_t) w.first * E], &f[(size_t) w.first * E] + E); V g, u; const size_t n = who[e].size();
            if (gu) { const V z = mul(b + "ffn_gate_up_exps.weight", s, e); const size_t W = z.size() / n / 2; for (size_t j = 0; j < n; ++j) { g.insert(g.end(), &z[2 * j * W], &z[2 * j * W] + W); u.insert(u.end(), &z[(2 * j + 1) * W], &z[(2 * j + 1) * W] + W); } } else { g = mul(b + "ffn_gate_exps.weight", s, e); u = mul(b + "ffn_up_exps.weight", s, e); }
            for (size_t i = 0; i < g.size(); ++i) g[i] = broken("situ") ? (float) (g[i] * sig(g[i]) * u[i]) : (float) (gb * std::tanh(g[i] / gb) * sig(g[i]) * ub * std::tanh(u[i] / ub)); if (TT.at(b + "ffn_down_exps.weight").t == 40) rq(g);
            const V d = mul(b + "ffn_down_exps.weight", g, e); for (size_t j = 0; j < n; ++j) for (int i = 0; i < E; ++i) y[(size_t) who[e][j].first * E + i] += who[e][j].second * d[j * E + i]; }
        y = conv(y, b + "ffn_post_conv.weight", nullptr, 1); for (size_t i = 0; i < x.size(); ++i) x[i] = a[i] + y[i];
        std::printf("."); std::fflush(stdout); };
    for (int l = 0; l < (P > 1 ? lo : L); ++l) layer(l, nullptr);
    if (P > 1) { const V pre = x; const std::vector<V> pb = blocks; for (int p = 0; p < (broken("loop") ? 1 : P); ++p) { std::vector<V> bank; V last; if (p) { bank.assign(blocks.begin() + pb.size() + 1, blocks.end()); last = x; x = pre; blocks = pb; }   // each pass starts over; what the last one found comes in as messages
            for (int l = lo; l < hi; ++l) { std::vector<V> m; const std::string b = "blk." + std::to_string(l) + "."; if (p) for (int j = 0; j < 4; ++j) m.push_back(mix(bank, last, !old ? qrow(b + "loop_msg_query.weight", j) : j == 0 || j == 3 ? qrow("loop_res_query.weight", 2 * (l - lo) + (j == 3)) : qrow("loop_kv_res_query.weight", 2 * (l - lo) + j - 1))); layer(l, p ? &m : nullptr); } }
        for (int l = hi; l < L; ++l) layer(l, nullptr); }
    std::printf(" %d layers, %d to %d run %d times\n", L, lo, hi - 1, P);
    return mix(blocks, x, vec("output_res_query.weight"));
}
