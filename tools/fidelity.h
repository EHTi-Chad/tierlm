// The fidelity check: does a setting that changes the math (today: an 8-, 5- or 4-bit context memory) still give the
// model's own answers? The same text is read twice, word by word, once with the reference setting (a 16-bit context
// memory, the rest as loaded) and once with the setting in use, and every position's prediction is compared:
//   top word   how often both pick the same most likely next word
//   KL         how far the whole probability spread moved (Kullback-Leibler divergence, in nats: 0 is identical;
//              under 0.01 is practically the same, 0.1 starts to change answers)
// The reference's 64 likeliest words per position are kept, and the rest is counted as one lump, so the KL is a
// close lower bound of the true one without keeping a whole vocabulary per position.
// The noise floor (0.9.12): the reference is read a second time and compared with the first. A GPU's sums needn't
// come out the same to the last bit (the order work is split in can differ), and in a mixture-of-experts model a
// near-tie could then pick another expert; that part of a difference wouldn't be the setting's, so it's reported
// beside it. (On the 5090 with Qwen4 the two reads match exactly, and a 16-bit context memory matches a 32-bit one
// exactly: the difference of an 8-bit one is its own, part of it from CUDA's attention rounding the queries to 8
// bits for a quantized cache, which is why 8, 5 and 4 bits are closer together there than on the CPU. On the 5080,
// with experts split between the GPU and the CPU and VRAM experts following the conversation, two 16-bit reads
// differed on 5% of words: the same expert worked out on the GPU one time and the CPU the next.)
// Used by the server (/api/fidelity) and by tierlm-logits --fidelity (the tests).
#pragma once
#include "model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace tierlm {

struct FidelityResult {
    int tokens = 0;              // positions compared
    double top_match = 1.0;      // share of positions whose most likely word is the same
    double kl_mean = 0.0;        // average KL (nats)
    double kl_p99 = 0.0;         // the 99th percentile: the worst 1% of positions
    double kl_max = 0.0;
    double seconds = 0.0;
    std::string reference, tested;   // the two context memory types
    // the reference against itself (two reads): the noise floor; -1 if not measured
    double floor_top_match = -1.0, floor_kl_mean = -1.0, floor_kl_p99 = -1.0;
};

namespace fidelity_detail {
constexpr int kTop = 64;
struct Ref { std::vector<int32_t> id; std::vector<float> lp; };   // the reference's likeliest words, log probabilities

// Log-sum-exp of a row (the first n values).
inline double lse(const float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::exp((double)x[i] - mx);
    return mx + std::log(s);
}

// The text's predictions, chunk by chunk from an empty cache: row(i, logits) for every position i.
inline void read_text(Model& m, const std::vector<int32_t>& ids, int threads,
                      const std::function<void(int, const float*, int)>& row, const std::function<void()>& tick) {
    m.reset();
    const int chunk = std::max(1, std::min(m.batch(), 64));
    for (int off = 0; off < (int)ids.size(); off += chunk) {
        const int k = std::min(chunk, (int)ids.size() - off);
        Model::EvalOut r = m.eval_ex(ids.data() + off, k, threads, k, false, 1);
        const int width = k ? (int)(r.logits.size() / k) : 0;
        for (int j = 0; j < k; ++j) row(off + j, r.logits.data() + (size_t)j * width, width);
        if (tick) tick();
    }
}
}  // namespace fidelity_detail

// Reads `ids` with a `reference` context memory, then with `tested`, and compares them; the context memory is then
// made again as `restore_type` at `restore_ctx` tokens (empty: the caller forgets its cached conversations).
// `tick` is called after each chunk (progress, or stopping by throwing).
inline FidelityResult fidelity_check(Model& m, const std::vector<int32_t>& ids, int threads, const std::string& reference,
                                     const std::string& tested, const std::string& restore_type, int restore_ctx,
                                     const std::function<void()>& tick = {}) {
    using namespace fidelity_detail;
    const auto t0 = std::chrono::steady_clock::now();
    FidelityResult out;
    out.reference = reference;
    out.tested = tested;
    const int n = (int)ids.size();
    const int ctx = std::max(256, ((n + 64 + 255) / 256) * 256);
    const int vreal = m.hparams().n_vocab_real;
    auto restore = [&] { m.remake_kv(restore_ctx, restore_type); };
    try {
        std::vector<Ref> ref(n);
        m.remake_kv(ctx, reference);
        read_text(m, ids, threads, [&](int i, const float* x, int w) {
            const int v = vreal > 0 ? std::min(vreal, w) : w;
            const double z = lse(x, v);
            const int k = std::min(kTop, v);
            std::vector<int32_t> idx(v);
            for (int t = 0; t < v; ++t) idx[t] = t;
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return x[a] > x[b]; });
            ref[i].id.assign(idx.begin(), idx.begin() + k);
            ref[i].lp.resize(k);
            for (int t = 0; t < k; ++t) ref[i].lp[t] = (float)(x[idx[t]] - z);
        }, tick);
        // One read compared with the reference: top-word share, mean, 99th percentile and largest KL
        struct Cmp { double top, mean, p99, max; };
        auto compare = [&](const std::string& type) {
            std::vector<double> kl(n, 0.0);
            int same = 0;
            m.remake_kv(ctx, type);
            read_text(m, ids, threads, [&](int i, const float* x, int w) {
                const int v = vreal > 0 ? std::min(vreal, w) : w;
                const double z = lse(x, v);
                int best = 0;
                for (int t = 1; t < v; ++t) if (x[t] > x[best]) best = t;
                if (best == ref[i].id[0]) ++same;
                double d = 0.0, P = 0.0, Q = 0.0;
                for (size_t t = 0; t < ref[i].id.size(); ++t) {
                    const double lp = ref[i].lp[t], lq = x[ref[i].id[t]] - z, p = std::exp(lp);
                    d += p * (lp - lq);
                    P += p;
                    Q += std::exp(lq);
                }
                const double rp = 1.0 - P, rq = 1.0 - Q;               // the rest of the vocabulary, as one lump
                if (rp > 1e-9 && rq > 1e-9) d += rp * std::log(rp / rq);
                kl[i] = std::max(0.0, d);
            }, tick);
            Cmp c{ n ? (double)same / n : 1.0, 0.0, 0.0, 0.0 };
            double sum = 0.0;
            for (double x : kl) sum += x;
            c.mean = n ? sum / n : 0.0;
            std::sort(kl.begin(), kl.end());
            c.max = kl.empty() ? 0.0 : kl.back();
            c.p99 = kl.empty() ? 0.0 : kl[std::min(kl.size() - 1, (size_t)std::floor(0.99 * (kl.size() - 1) + 0.5))];
            return c;
        };
        const Cmp fl = compare(reference);                          // the noise floor
        out.floor_top_match = fl.top; out.floor_kl_mean = fl.mean; out.floor_kl_p99 = fl.p99;
        const Cmp c = compare(tested);
        restore();
        out.tokens = n;
        out.top_match = c.top; out.kl_mean = c.mean; out.kl_p99 = c.p99; out.kl_max = c.max;
    } catch (...) {
        try { restore(); } catch (...) {}
        throw;
    }
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

// The fixed text the app reads: a mix of the kinds of writing people ask models for (prose, code, data, another
// language, numbers, a contract clause), written for tierlm. About 1,300 tokens with the Qwen tokenizers.
inline const char* fidelity_text() {
    return R"FT(The harbour town woke slowly. Fishing boats came in before the sun cleared the hills, and by seven the market
stalls were stacked with crates of mackerel, crab and a few silver hake that the older buyers argued over. Mira ran
the small bakery on the corner. She had learned, over twelve winters, that the first loaves sold to the dock workers,
the second batch to the school, and whatever was left at noon went to the shelter on Quay Street. On the morning the
storm warning came, she baked double and gave most of it away before the rain started.

Why do some towns recover quickly after a disaster while others struggle for years? Researchers point to three
things: dense local networks of people who know each other, institutions that are trusted before the crisis, and
the ability to make decisions close to the problem. None of these can be built in a week.

def moving_average(values, window):
    """Return the simple moving average of a list, one value per full window."""
    if window <= 0:
        raise ValueError("window must be positive")
    total = sum(values[:window])
    out = [total / window]
    for i in range(window, len(values)):
        total += values[i] - values[i - window]
        out.append(total / window)
    return out

print(moving_average([3, 5, 7, 9, 11, 13], 3))   # [5.0, 7.0, 9.0, 11.0]

function debounce(fn, ms) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

{"order_id": 48213, "customer": "Northline Supply", "items": [{"sku": "BRK-220", "qty": 12, "price": 4.75},
 {"sku": "HNG-031", "qty": 3, "price": 18.20}], "currency": "CAD", "ship_by": "2027-01-15", "paid": false}

SELECT region, COUNT(*) AS orders, ROUND(AVG(total), 2) AS avg_total
FROM orders
WHERE created_at >= '2026-01-01'
GROUP BY region
ORDER BY orders DESC;

| Month | Revenue | Costs | Margin |
|-------|---------|-------|--------|
| Jan   | 84,200  | 61,900 | 26.5% |
| Feb   | 79,650  | 60,120 | 24.5% |
| Mar   | 91,300  | 64,480 | 29.4% |

To solve 3x + 7 = 25, subtract 7 from both sides to get 3x = 18, then divide by 3: x = 6. The area of a circle with
radius 4 cm is pi times 16, about 50.27 square centimetres. If a loan of $12,000 carries 6% interest compounded
yearly, after three years the balance is 12,000 x 1.06^3, which is $14,292.19.

Le marché ouvre à huit heures. Les pêcheurs arrivent plus tôt, mais les acheteurs attendent toujours que la cloche
sonne avant de commencer à négocier. En hiver, quand la mer est mauvaise, il n'y a parfois que trois bateaux.

El tren salió con veinte minutos de retraso. Nadie se quejó: afuera nevaba y, dentro del vagón, una niña contaba
en voz alta los postes de luz que pasaban por la ventana.

7. Limitation of Liability. Except for breaches of Section 5 (Confidentiality), neither party shall be liable to the
other for any indirect, incidental, special or consequential damages, including lost profits, arising out of or in
connection with this Agreement, even if advised of the possibility of such damages. Each party's total liability
under this Agreement shall not exceed the fees paid or payable in the twelve (12) months before the claim arose.

Steps to replace a bicycle inner tube: 1. Shift to the smallest rear cog and open the brake. 2. Remove the wheel.
3. Use tyre levers to unseat one side of the tyre. 4. Pull out the old tube and run your fingers inside the tyre to
find anything sharp. 5. Put a little air in the new tube, tuck it in, and seat the tyre bead by hand. 6. Inflate to
the pressure printed on the sidewall, refit the wheel, and close the brake.

Photosynthesis turns light, water and carbon dioxide into sugar and oxygen. The light reactions happen in the
thylakoid membranes and make ATP and NADPH; the Calvin cycle in the stroma uses them to fix carbon. A leaf in full
sun can be limited by carbon dioxide, while one in shade is limited by light.

Q: What is the capital of Australia? A: Canberra. Q: Which planet has the shortest year? A: Mercury, at about 88
Earth days. Q: Who wrote the first version of the periodic table that left gaps for undiscovered elements?
A: Dmitri Mendeleev, in 1869.

In the evening the wind dropped. Mira swept the floor, counted the till, and wrote tomorrow's list on the back of a
flour sack: rye, oats, two dozen eggs, and a note to fix the oven door before the inspector came on Thursday.)FT";
}

}  // namespace tierlm
