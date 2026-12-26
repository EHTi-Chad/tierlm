// Nemotron 3.5 (nemotron_h_moe), the whole sequence at once, as tests/tiny_nemotron.py works it out. Included by plain_ref.cpp. ids -> the last block's output [N][E], before the
// output norm. Every block is one thing behind one norm: a Mamba-2 mixer, attention without positions, or latent experts beside a shared one. Written as the papers have it, not as the engine does it.
static V nm_hidden(const std::vector<int> & ids) {
    const std::string A = "nemotron_h_moe."; auto kv = [&](const char * k, double d) { return K.count(A + k) ? K[A + k] : d; };
    const int L = (int) (kv("block_count", 0) - kv("nextn_predict_layers", 0)), E = (int) kv("embedding_length", 0), H = (int) kv("attention.head_count", 0), D = (int) kv("attention.key_length", 0);
    const int DI = (int) kv("ssm.inner_size", 0), MH = (int) kv("ssm.time_step_rank", 0), DS = (int) kv("ssm.state_size", 0), MG = (int) kv("ssm.group_count", 0), KC = (int) kv("ssm.conv_kernel", 0), HW = DI / MH, CC = DI + 2 * MG * DS;
    const double ws = kv("expert_weights_scale", 1); const bool renorm = kv("expert_weights_norm", 0) != 0; auto q8 = [&](V x) { rq(x); return x; }; auto relu2 = [](V & x) { for (float & v : x) v = v > 0 ? v * v : 0.f; };
    V x((size_t) N * E); for (int c = 0; c < N; ++c) row(TT.at("token_embd.weight"), ids[c], &x[(size_t) c * E]);
    for (int l = 0; l < L; ++l) { const std::string B = "blk." + std::to_string(l) + "."; V h = x, y; { const V n = vec(B + "attn_norm.weight"); rms(h, E, &n); } const V hq = q8(h);
        if (has(B + "ssm_in.weight")) {                                          // Mamba-2: rows [z | x, B, C | dt]; x, B, C through a causal convolution and SiLU
            const V p = mul(B + "ssm_in.weight", hq); const int W = 2 * DI + 2 * MG * DS + MH; V cv((size_t) N * CC), w((size_t) CC * KC), o((size_t) N * DI); for (int i = 0; i < CC; ++i) row(TT.at(B + "ssm_conv1d.weight"), i, &w[(size_t) i * KC]);
            const V cb = vec(B + "ssm_conv1d.bias"), db = vec(B + "ssm_dt.bias"), gn = [&] { V g(DI); for (int i = 0; i < MG; ++i) row(TT.at(B + "ssm_norm.weight"), i, &g[(size_t) i * (DI / MG)]); return g; }(); V a(MH), d(MH); for (int i = 0; i < MH; ++i) { row(TT.at(B + "ssm_a"), i, &a[i]); row(TT.at(B + "ssm_d"), i, &d[i]); }
            par(N, [&](int64_t c) { for (int i = 0; i < CC; ++i) { double t = cb[i]; for (int j = 0; j < KC; ++j) if (c - (KC - 1) + j >= 0) t += (double) w[(size_t) i * KC + j] * p[(size_t) (c - (KC - 1) + j) * W + DI + i]; cv[(size_t) c * CC + i] = (float) (t / (1 + std::exp(-t))); } });
            par(MH, [&](int64_t m) { const int g = (int) (m / (MH / MG)); std::vector<double> S((size_t) HW * DS); for (int c = 0; c < N; ++c) { const float * f = &cv[(size_t) c * CC], * b = f + DI + g * DS, * r = f + DI + MG * DS + g * DS; const double z = (double) p[(size_t) c * W + W - MH + m] + db[m], dt = std::log1p(std::exp(-std::fabs(z))) + std::max(z, 0.0), k = std::exp(dt * a[m]);
                for (int i = 0; i < HW; ++i) { const double u = f[m * HW + i]; double t = d[m] * u; double * s = &S[(size_t) i * DS]; for (int j = 0; j < DS; ++j) { s[j] = s[j] * k + dt * u * b[j]; t += s[j] * r[j]; } const double q = p[(size_t) c * W + m * HW + i]; o[(size_t) c * DI + m * HW + i] = (float) (t * (q / (1 + std::exp(-q)))); } } });
            rms(o, DI / MG, nullptr); for (size_t i = 0; i < o.size(); ++i) o[i] *= gn[i % DI]; rq(o); y = mul(B + "ssm_out.weight", o);
        } else if (has(B + "attn_q.weight")) {                                   // no rotation: the Mamba blocks carry the order
            const V q = mul(B + "attn_q.weight", hq), k = mul(B + "attn_k.weight", hq), v = mul(B + "attn_v.weight", hq); const int G = (int) (k.size() / N / D); V o((size_t) N * H * D);
            par(N, [&](int64_t c) { std::vector<double> s(c + 1); for (int a = 0; a < H; ++a) { const int g = a * G / H; double m = -1e300, t = 0; const float * p = &q[((size_t) c * H + a) * D]; for (int64_t j = 0; j <= c; ++j) { double z = 0; for (int i = 0; i < D; ++i) z += (double) p[i] * k[((size_t) j * G + g) * D + i]; s[j] = z / std::sqrt((double) D); m = std::max(m, s[j]); }
                for (double & z : s) t += z = std::exp(z - m); std::vector<double> r(D); for (int64_t j = 0; j <= c; ++j) for (int i = 0; i < D; ++i) r[i] += s[j] / t * v[((size_t) j * G + g) * D + i]; for (int i = 0; i < D; ++i) o[((size_t) c * H + a) * D + i] = (float) r[i]; } });
            rq(o); y = mul(B + "attn_output.weight", o);
        } else {                                                                 // the router reads the full width; the experts the latent one
            const int NE = (int) TT.at(B + "ffn_gate_inp.weight").d[1], NU = KA.count(A + "expert_used_count") ? (int) KA[A + "expert_used_count"].at(l) : (int) kv("expert_used_count", 0); const V lg = mul(B + "ffn_gate_inp.weight", h), eb = has(B + "exp_probs_b.bias") ? vec(B + "exp_probs_b.bias") : V(NE, 0.f);
            const V in = q8(mul(B + "ffn_latent_down.weight", hq)); const int W = (int) (in.size() / N); V s((size_t) N * W); std::vector<std::vector<std::pair<int, float>>> who(NE);
            for (int c = 0; c < N; ++c) { std::vector<double> p(NE); std::vector<int> ix(NE); for (int e = 0; e < NE; ++e) { p[e] = 1 / (1 + std::exp(-(double) lg[(size_t) c * NE + e])); ix[e] = e; } std::partial_sort(ix.begin(), ix.begin() + NU, ix.end(), [&](int i, int j) { return p[i] + eb[i] > p[j] + eb[j]; });
                double t = 0; for (int i = 0; i < NU; ++i) t += p[ix[i]]; for (int i = 0; i < NU; ++i) who[ix[i]].push_back({c, (float) (p[ix[i]] / (renorm ? std::max(t, 6.103515625e-5) : 1) * ws)}); }
            for (int e = 0; e < NE; ++e) { if (who[e].empty()) continue; V u; for (auto & r : who[e]) u.insert(u.end(), &in[(size_t) r.first * W], &in[(size_t) r.first * W] + W); u = mul(B + "ffn_up_exps.weight", u, e); relu2(u); rq(u); u = mul(B + "ffn_down_exps.weight", u, e); for (size_t j = 0; j < who[e].size(); ++j) for (int i = 0; i < W; ++i) s[(size_t) who[e][j].first * W + i] += who[e][j].second * u[j * W + i]; }
            rq(s); y = mul(B + "ffn_latent_up.weight", s); V u = mul(B + "ffn_up_shexp.weight", hq); relu2(u); rq(u); u = mul(B + "ffn_down_shexp.weight", u); for (size_t i = 0; i < y.size(); ++i) y[i] += u[i];
        }
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i]; }
    return x;
}
