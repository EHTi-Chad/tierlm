// Muse Glimmer 1.5 (muse-glimmer), the whole sequence at once in plain maths. Included by plain_ref.cpp. ids -> the last block's output [N][E], before the output norm.
// The formula is the one Keyhole's docs/muse-glimmer.md writes down (sections 3 and 5), not yet held against the makers' own code:
//   x = RMS(embedding row)                                   (no weights)
//   a = RMS(x) w1;  x += RMS(attention(a), 1e-8) w2          (attn_norm, post_attention_norm)
//   f = RMS(x) w3;  x += RMS(down(silu(gate f) up f), 1e-8) w4   (ffn_norm, post_ffw_norm)
//   attention: q [32 heads], k and v [2 heads], a gate of its own matrix; q and k normed a head; rotated (base rope.freq_base) only in the blocks with a window, which see the
//   last attention.sliding_window positions; the others see all of them, without positions. Scores / sqrt(128). The output: O(sigmoid(gate) * sum).
// A head's numbers are rotated as pairs (2i, 2i+1): perplexity 43 over 96 tokens against 1,894 with (i, i + D/2), which MUSE_ROT=halves gives. MUSE_POST_EPS: the after-part norms' epsilon (1e-8). MUSE_BREAK (does the test see it?): 1 no window, 2 positions
// in every block, 3 no gate, 4 no norm of the embedding, 5 no after-part norms.
static V muse_hidden(const std::vector<int> & ids) {
    const std::string A = "muse-glimmer."; auto kv = [&](const char * k, double d) { return K.count(A + k) ? K[A + k] : d; };
    const int L = (int) kv("block_count", 0), E = (int) kv("embedding_length", 0), H = (int) kv("attention.head_count", 0), G = (int) kv("attention.head_count_kv", 0), D = (int) kv("attention.key_length", 0), SW = (int) kv("attention.sliding_window", 0);
    const double rb = kv("rope.freq_base", 10000); const int brk = std::getenv("MUSE_BREAK") ? std::atoi(std::getenv("MUSE_BREAK")) : 0; const bool pairs = !(std::getenv("MUSE_ROT") && !std::strcmp(std::getenv("MUSE_ROT"), "halves"));
    const float pe = std::getenv("MUSE_POST_EPS") ? (float) std::atof(std::getenv("MUSE_POST_EPS")) : 1e-8f; const std::vector<double> & pat = KA[A + "attention.sliding_window_pattern"];
    if ((int) pat.size() != L) { std::printf("muse: the window pattern has %d entries for %d blocks\n", (int) pat.size(), L); std::exit(1); }
    auto sig = [](double z) { return 1 / (1 + std::exp(-z)); }; auto q8 = [&](V x) { rq(x); return x; };
    auto normed = [&](V x, const std::string & n, float e) { const V w = vec(n); const float keep = eps; eps = e; rms(x, E, &w); eps = keep; return x; };
    auto rot = [&](V & x) { par(N, [&](int64_t c) { const size_t W = x.size() / N; for (size_t h = 0; h < W / D; ++h) { float * p = &x[(size_t) c * W + h * D]; for (int i = 0; i < D / 2; ++i) { const double t = c * std::pow(rb, -2.0 * i / D), cs = std::cos(t), sn = std::sin(t);
        float & a = pairs ? p[2 * i] : p[i], & b = pairs ? p[2 * i + 1] : p[i + D / 2]; const double u = a, v = b; a = (float) (u * cs - v * sn); b = (float) (u * sn + v * cs); } } }); };
    V x((size_t) N * E); for (int c = 0; c < N; ++c) row(TT.at("token_embd.weight"), ids[c], &x[(size_t) c * E]); if (brk != 4) rms(x, E, nullptr);
    for (int l = 0; l < L; ++l) { const std::string B = "blk." + std::to_string(l) + "."; const bool win = pat[l] != 0 && brk != 1, turn = pat[l] != 0 || brk == 2;
        const V h = q8(normed(x, B + "attn_norm.weight", eps)); V q = mul(B + "attn_q.weight", h), k = mul(B + "attn_k.weight", h); const V v = mul(B + "attn_v.weight", h), g = mul(B + "attn_gate.weight", h);
        const V qn = vec(B + "attn_q_norm.weight"), kn = vec(B + "attn_k_norm.weight"); rms(q, D, &qn); rms(k, D, &kn); if (turn) { rot(q); rot(k); } V o(q.size());
        par(N, [&](int64_t c) { const int64_t j0 = win ? std::max<int64_t>(0, c - SW + 1) : 0; std::vector<double> s(c + 1), y(D); for (int a = 0; a < H; ++a) { const float * p = &q[((size_t) c * H + a) * D]; const int z = a * G / H; double m = -1e300, t = 0;
            for (int64_t j = j0; j <= c; ++j) { double d = 0; for (int i = 0; i < D; ++i) d += (double) p[i] * k[((size_t) j * G + z) * D + i]; s[j] = d / std::sqrt((double) D); m = std::max(m, s[j]); }
            for (int64_t j = j0; j <= c; ++j) { s[j] = std::exp(s[j] - m); t += s[j]; } std::fill(y.begin(), y.end(), 0.0); for (int64_t j = j0; j <= c; ++j) for (int i = 0; i < D; ++i) y[i] += s[j] / t * v[((size_t) j * G + z) * D + i];
            for (int i = 0; i < D; ++i) o[((size_t) c * H + a) * D + i] = (float) (y[i] * (brk == 3 ? 1 : sig(g[((size_t) c * H + a) * D + i]))); } });
        V y = mul(B + "attn_output.weight", q8(o)); if (brk != 5) y = normed(y, B + "post_attention_norm.weight", pe); for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        const V f = q8(normed(x, B + "ffn_norm.weight", eps)); V u = mul(B + "ffn_gate.weight", f); { const V w = mul(B + "ffn_up.weight", f); for (size_t i = 0; i < u.size(); ++i) u[i] = (float) (u[i] * sig(u[i]) * w[i]); }
        y = mul(B + "ffn_down.weight", q8(u)); if (brk != 5) y = normed(y, B + "post_ffw_norm.weight", pe); for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        std::fprintf(stderr, "\rblock %d of %d", l + 1, L); }
    std::fprintf(stderr, "\n"); return x;
}
