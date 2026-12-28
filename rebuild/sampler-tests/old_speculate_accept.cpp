// Verbatim copy of Speculator::step part 3 (src/speculate.cpp lines 354-384 at c9dff09) and Speculator::draw /
// prob_of, wrapped in a function with the members it reads passed in, for the equivalence test.
#include <cstdint>
#include <functional>
#include <random>
#include <utility>
#include <vector>
namespace old_spec {
using W = std::vector<std::pair<int32_t, float>>;
struct Ctx {
    std::function<W(const float*, const std::vector<int32_t>&)> dist_;
    std::mt19937* rng_ = nullptr;
    int32_t draw(const W& w) {
        double total = 0.0;
        for (const auto& e : w) total += e.second;
        std::uniform_real_distribution<double> u(0.0, total);
        double r = u(*rng_);
        for (const auto& e : w) { r -= e.second; if (r <= 0.0) return e.first; }
        return w.back().first;
    }
    static float prob_of(const W& w, int32_t t) {
        for (const auto& e : w) if (e.first == t) return e.second;
        return 0.0f;
    }
};
void part3(Ctx& self, const float* logits, size_t V, int32_t x, const std::vector<int32_t>& drafts, const std::vector<W>& qs,
           const std::function<int32_t(const float*, const std::vector<int32_t>&)>& sample,
           const std::function<bool(int32_t)>& stop, std::vector<int32_t>& produced_out, std::vector<int32_t>& accepted_out) {
    auto& dist_ = self.dist_;
    auto& rng_ = self.rng_;
    auto draw = [&](const W& w) { return self.draw(w); };
    auto prob_of = [](const W& w, int32_t t) { return Ctx::prob_of(w, t); };
    const int k = (int)drafts.size();
    struct Rows { const float* p; const float* data() const { return p; } };
    struct { Rows logits; } out{{logits}};               // (stands in for Model::EvalOut)
    std::vector<int32_t> produced, accepted;
    for (int i = 0; i <= k; ++i) {
        const float* row = out.logits.data() + (size_t)i * V;
        if (dist_) {
            std::vector<int32_t> ctx(1, x);
            ctx.insert(ctx.end(), accepted.begin(), accepted.end());
            const std::vector<std::pair<int32_t, float>> p = dist_(row, ctx);
            if (i == k) { produced.push_back(draw(p)); break; }
            const int32_t d = drafts[i];
            const float pd = prob_of(p, d), qd = prob_of(qs[i], d);
            std::uniform_real_distribution<float> u(0.0f, 1.0f);
            if (qd > 0.0f && u(*rng_) * qd < pd) {    // kept with probability min(1, p(d) / q(d))
                produced.push_back(d);
                if (stop(d)) break;
                accepted.push_back(d);
                continue;
            }
            // not kept: draw from what p has over q, max(0, p - q), normalised (p itself if nothing is left)
            std::vector<std::pair<int32_t, float>> r;
            for (const auto& [t, pt] : p) {
                const float v = pt - prob_of(qs[i], t);
                if (v > 0.0f) r.push_back({t, v});
            }
            produced.push_back(draw(r.empty() ? p : r));
            break;
        }
        const int32_t t = sample(row, accepted);
        produced.push_back(t);
        if (i < k && t == drafts[i] && !stop(t)) { accepted.push_back(t); continue; }
        break;
    }
    produced_out = produced;
    accepted_out = accepted;
}
} // namespace old_spec
