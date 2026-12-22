// The device sampler (engine/kernels/sampler.cuh) in host emulation against the host sampler (src/sampler.*), token
// for token and generator state for generator state.
//
//     sampler_emu [cases]          (build and run: tests/sampler_check.sh emu)
//
// Cases as in rebuild/sampler-tests/sampler_equiv.cpp (the same generator, shapes and setting grids: 15 vocabularies
// from 1 to 151,936 plus Qwen4's 248,320; ties, -inf masks, one-hot rows, all-negative rows; temperature / top-k /
// top-p / min-p / penalties / repeat_last_n), plus bans (the server's -inf tokens). Per case:
//   pick     16 seeded draws, one row a launch: token, Picked.p and the Kept list (distribution()) bit for bit, the
//            generator state after every draw
//   rows     1..16 rows in one launch against sample() on each row in order
//   match    accept_by_match as the server calls it (pick adds the anchor and the kept guesses in front of the recent
//            list, without end/control tokens: recent_with) against the device accept step: produced tokens, kept
//            count, stop, the next anchor, pos0, the report's serial, the generator state
//   ratio    accept_by_ratio the same way (temperature > 0), with the draft's candidate lists
// A case the device refuses (top_k > 1024 on a larger vocabulary) must be refused by smp_prepare; it is counted.
// Exit 0 = all equal.
//
// The same file is the GPU test: tests/sampler_gpu.cu includes it with SMP_ON_GPU, and each job then runs on the card
// (inputs copied over, the generator state there and back) instead of in emulation.
#if !defined(SMP_ON_GPU)
#define TLM_HOST_EMU 1
#endif
#include "../sampler.cuh"
#include "sampler.h"            // src/sampler.h (tierlm::)
#include "tlm/sampler.h"        // engine/include/tlm/sampler.h (the contract)

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <vector>

// ---- the mirrors have the contract's layouts ----
#define SAME(A, B) static_assert(sizeof(A) == sizeof(B) && alignof(A) == alignof(B), #A " vs " #B)
SAME(tlm::SmpRules, tlm::PickRules);
SAME(tlm::SmpMt, tlm::Mt19937State);
SAME(tlm::SmpPicked, tlm::Picked);
SAME(tlm::SmpKept, tlm::Kept);
SAME(tlm::SmpDraftCand, tlm::DraftCand);
SAME(tlm::SmpKeepReport, tlm::KeepReport);
static_assert(offsetof(tlm::SmpRules, top_k) == offsetof(tlm::PickRules, top_k) &&
              offsetof(tlm::SmpRules, repeat_last_n) == offsetof(tlm::PickRules, repeat_last_n) &&
              offsetof(tlm::SmpRules, frequency_penalty) == offsetof(tlm::PickRules, frequency_penalty), "PickRules");
static_assert(offsetof(tlm::SmpMt, next) == offsetof(tlm::Mt19937State, next), "Mt19937State");
static_assert(offsetof(tlm::SmpKept, p) == offsetof(tlm::Kept, p), "Kept");
static_assert(offsetof(tlm::SmpDraftCand, q) == offsetof(tlm::DraftCand, q), "DraftCand");
static_assert(offsetof(tlm::SmpKeepReport, serial) == offsetof(tlm::KeepReport, serial) &&
              offsetof(tlm::SmpKeepReport, tokens) == offsetof(tlm::KeepReport, tokens), "KeepReport");
static_assert(tlm::kSmpKeep == tlm::kMaxKeep && tlm::kSmpRows == tlm::kWidestWindow, "sizes");

using tlm::SmpJob;

static long g_checks = 0, g_fail = 0;
static void expect(bool ok, const char * what, long cs) {
    ++g_checks;
    if (!ok && ++g_fail <= 30) std::fprintf(stderr, "MISMATCH %s (case %ld)\n", what, cs);
}

// std::mt19937 <-> the contract's state (libstdc++ writes the 624 words, then the index)
static tlm::SmpMt to_state(const std::mt19937 & g) {
    std::stringstream ss;
    ss << g;
    tlm::SmpMt m;
    for (int i = 0; i < 624; ++i) ss >> m.word[i];
    ss >> m.next;
    return m;
}
static std::mt19937 from_state(const tlm::SmpMt & m) {
    std::stringstream ss;
    for (int i = 0; i < 624; ++i) ss << m.word[i] << ' ';
    ss << m.next;
    std::mt19937 g;
    ss >> g;
    return g;
}

static tlm::SmpRules rules(const tierlm::Sampling & s) {
    return {s.temperature, s.top_p, s.min_p, s.repeat_penalty, s.presence_penalty, s.frequency_penalty, s.top_k, s.repeat_last_n};
}

// A row of logits of one of several shapes (sampler_equiv.cpp's make_row).
static void make_row(std::vector<float> & lg, size_t nv, int shape, std::mt19937 & g) {
    lg.resize(nv);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float scale = (shape % 3 == 0) ? 3.0f : (shape % 3 == 1) ? 12.0f : 0.5f;
    for (auto & v : lg) v = nd(g) * scale;
    switch (shape % 6) {
    case 1: for (auto & v : lg) v = std::round(v); break;
    case 2: for (auto & v : lg) v = std::round(v * 0.25f); break;
    case 3: for (size_t i = 0; i < nv; i += 3) lg[i] = -INFINITY; break;
    case 4: { std::fill(lg.begin(), lg.end(), -INFINITY); lg[g() % nv] = 0.0f; } break;
    case 5: for (auto & v : lg) v = -std::fabs(v); break;
    default: break;
    }
}

// Host memory the emulated kernels use as device memory.
struct Scratch {
    std::vector<uint8_t> buf;
    uint64_t * cand; tlm::SmpRow * row; tlm::SmpMt * rng;
    Scratch(int rows, int vocab) {
        size_t a, b;
        buf.resize(tlm::smp_scratch_bytes(rows, vocab, &a, &b));
        cand = (uint64_t *) buf.data(); row = (tlm::SmpRow *) (buf.data() + a); rng = (tlm::SmpMt *) (buf.data() + b);
    }
};

#if !defined(SMP_ON_GPU)
static void run_job(const SmpJob & j) { tlm::smp_run_emu(j); }
#else
// The job's host arrays copied to the card, the kernels run there, the outputs and the generator state copied back.
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(3); } } while (0)
struct DevBufs {
    std::vector<void *> all;
    template <typename T> T * up(const T * h, size_t n) {
        if (!h || n == 0) return nullptr;
        void * d = nullptr;
        CK(cudaMalloc(&d, n * sizeof(T)));
        CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice));
        all.push_back(d);
        return (T *) d;
    }
    template <typename T> void down(T * h, const T * d, size_t n) { if (h && d) CK(cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost)); }
    ~DevBufs() { for (void * p : all) cudaFree(p); }
};
static void run_job(const SmpJob & h) {
    DevBufs b;
    SmpJob d = h;
    const bool acc = h.mode != tlm::kSmpPick;
    const int rows_used = acc ? *h.n_guess + 1 : h.rows;
    d.logits = b.up(h.logits, (size_t) rows_used * h.stride);
    if (!h.dyn) d.recent = b.up(h.recent, (size_t) h.n_recent + (size_t) (h.rows - 1) * h.recent_stride);
    if (!h.dyn) d.banned = b.up(h.banned, h.n_banned);
    d.end = b.up(h.end, h.n_end);
    if (!h.dyn) d.skip = b.up(h.skip, h.n_skip);
    if (acc) {
        d.tokens = b.up(h.tokens, (size_t) rows_used);
        d.n_guess = b.up(h.n_guess, 1);
        d.pos0 = b.up(h.pos0, 1);
        d.q = b.up(h.q, (size_t) (*h.n_guess > 0 ? *h.n_guess : 1));
        d.report = b.up(h.report, 1);
    }
    if (acc) {
        d.dyn = b.up(h.dyn, 3); d.tflag = b.up(h.tflag, (size_t) rows_used);
        const size_t g = (size_t) (*h.n_guess > 0 ? *h.n_guess : 1);
        d.qn = b.up(h.qn, g);
        if (h.qid) { d.qid = b.up(h.qid, g * h.q_stride); d.qp = (const float *) d.qid + (h.qp - (const float *) h.qid); }
        d.draws = b.up(h.draws, (size_t) h.n_draws); d.n_drawn = b.up(h.n_drawn, 1);
    }
    if (h.dyn) { d.recent = b.up(h.recent, (size_t) h.dyn[0]); d.banned = b.up(h.banned, (size_t) h.dyn[1]); d.skip = b.up(h.skip, (size_t) h.dyn[2]); }
    d.picked = b.up(h.picked, acc ? 0 : (size_t) h.rows);
    d.kept = b.up(h.kept, acc ? 0 : (size_t) h.rows);
    std::vector<uint8_t> zero(tlm::smp_scratch_bytes(h.rows, h.vocab));
    size_t a, c;
    tlm::smp_scratch_bytes(h.rows, h.vocab, &a, &c);
    uint8_t * sc = b.up(zero.data(), zero.size());
    d.cand = (uint64_t *) sc; d.row = (tlm::SmpRow *) (sc + a); d.rng = (tlm::SmpMt *) (sc + c);
    if (h.rng) CK(cudaMemcpy(d.rng, h.rng, sizeof(tlm::SmpMt), cudaMemcpyHostToDevice));
    if (!tlm::smp_launch(d, 0)) { std::printf("launch failed\n"); std::exit(3); }
    CK(cudaDeviceSynchronize());
    if (h.rng) CK(cudaMemcpy(h.rng, d.rng, sizeof(tlm::SmpMt), cudaMemcpyDeviceToHost));
    b.down(h.n_drawn, d.n_drawn, 1);
    b.down(h.picked, d.picked, acc ? 0 : (size_t) h.rows);
    b.down(h.kept, d.kept, acc ? 0 : (size_t) h.rows);
    if (acc) {
        b.down(h.tokens, d.tokens, 1);
        b.down(h.pos0, d.pos0, 1);
        b.down(h.report, d.report, 1);
    }
}
#endif

static SmpJob base_job(const tierlm::Sampling & s, const float * lg, int rows, int nv, int64_t stride, Scratch & sc) {
    SmpJob j{};
    j.logits = lg; j.stride = stride; j.vocab = nv; j.rows = rows; j.r = rules(s);
    j.cand = sc.cand; j.row = sc.row; j.rng = sc.rng;
    return j;
}

// the server's unend(): a copy of the row with the banned tokens at -inf
static std::vector<float> unend(const float * row, size_t nv, const std::vector<int32_t> & banned) {
    std::vector<float> r(row, row + nv);
    for (int32_t t : banned) if ((size_t) t < nv) r[t] = -INFINITY;
    return r;
}

static bool same_kept(const tlm::SmpKept & k, const std::vector<std::pair<int32_t, float>> & d) {
    if ((size_t) k.n != d.size()) return false;
    for (int i = 0; i < k.n; ++i) if (k.id[i] != d[i].first || std::memcmp(&k.p[i], &d[i].second, 4)) return false;
    return true;
}

int main(int argc, char ** argv) {
    const long n_cases = argc > 1 ? std::atol(argv[1]) : 4000;
    std::mt19937 g(20261219);
    const size_t vocabs[] = {1, 2, 5, 7, 8, 9, 15, 16, 17, 64, 100, 1000, 4097, 32000, 151936, 248320};
    const float temps[] = {0.0f, -1.0f, 0.05f, 0.3f, 0.7f, 1.0f, 1.5f, 5.0f};
    const int topks[] = {0, 1, 2, 5, 40, 100, 2000};
    const float topps[] = {0.01f, 0.3f, 0.9f, 0.95f, 1.0f};
    const float minps[] = {0.0f, 0.05f, 0.2f, 0.9f};
    const float reps[] = {1.0f, 1.1f, 1.3f, 0.5f, 0.1f, 10.0f, 0.0f};
    const float pres[] = {0.0f, 1.5f, -2.0f, 0.3f};
    const float freqs[] = {0.0f, 0.5f, -1.0f};
    const int lastns[] = {0, 1, 8, 64, 4096, -5};
    long draws = 0, rowsets = 0, accepts_m = 0, accepts_r = 0, refused = 0, kept_m = 0, kept_r = 0, graphs = 0;
    std::vector<float> lg;
    for (long cs = 0; cs < n_cases; ++cs) {
        const size_t nv = vocabs[g() % (sizeof vocabs / sizeof *vocabs)];
        if (nv > 40000 && (cs % 8)) continue;
        tierlm::Sampling s;
        s.temperature = temps[g() % 8]; s.top_k = topks[g() % 7]; s.top_p = topps[g() % 5]; s.min_p = minps[g() % 4];
        s.repeat_penalty = reps[g() % 7]; s.presence_penalty = pres[g() % 4]; s.frequency_penalty = freqs[g() % 3];
        s.repeat_last_n = lastns[g() % 6];
        if (cs % 5 == 0) s = tierlm::Sampling();
        make_row(lg, nv, (int) (g() % 6), g);
        std::vector<int32_t> recent(g() % 100);
        for (auto & t : recent) t = (g() % 10 == 0) ? (int32_t) (g() % (nv + 50)) - 20 : (int32_t) (g() % std::min<size_t>(nv, 30));
        if (!recent.empty() && g() % 3 == 0) recent.assign(recent.size(), recent[0]);
        std::vector<int32_t> banned;
        if (g() % 4 == 0) { banned.resize(1 + g() % 6); for (auto & t : banned) t = (int32_t) (g() % nv); }

        Scratch sc(tlm::kSmpRows, (int) nv);
        // ---- pick: 16 seeded draws, one row a launch ----
        {
            const uint32_t seed = g();
            std::mt19937 rh(seed);
            *sc.rng = to_state(rh);
            for (int k = 0; k < 16; ++k) {
                tlm::SmpPicked pk{};
                tlm::SmpKept kp{};
                SmpJob j = base_job(s, lg.data(), 1, (int) nv, (int64_t) nv, sc);
                j.recent = recent.data(); j.n_recent = (int) recent.size();
                j.banned = banned.data(); j.n_banned = (int) banned.size();
                j.mode = tlm::kSmpPick; j.picked = &pk; j.kept = &kp;
                const std::vector<float> row = unend(lg.data(), nv, banned);
                if (!tlm::smp_prepare(j)) {
                    expect(s.top_k > 1024 && nv > 1024, "refusal only for top_k > 1024", cs);
                    ++refused;
                    break;
                }
                run_job(j);
                const auto dist = tierlm::distribution(row.data(), nv, s, recent);
                const int32_t want = tierlm::sample(row.data(), nv, s, recent, rh);
                expect(pk.token == want, "pick token", cs);
                expect(same_kept(kp, dist), "pick kept list", cs);
                float wp = s.temperature <= 0 ? 1.0f : -1.0f;
                for (auto & e : dist) if (e.first == want) { wp = e.second; break; }
                expect(std::memcmp(&pk.p, &wp, 4) == 0, "pick p", cs);
                expect(from_state(*sc.rng) == rh, "rng after pick", cs);
                ++draws;
                if (k % 4 == 3) make_row(lg, nv, (int) (g() % 6), g);
            }
        }
        if (nv > 5000) continue;
        // ---- rows: several rows in one launch ----
        {
            const int R = 1 + (int) (g() % tlm::kSmpRows);
            std::vector<float> rows((size_t) R * nv), unended((size_t) R * nv);
            for (int r = 0; r < R; ++r) {
                make_row(lg, nv, (int) (g() % 6), g);
                std::copy(lg.begin(), lg.end(), rows.begin() + (size_t) r * nv);
            }
            std::vector<tlm::SmpPicked> pk(R);
            SmpJob j = base_job(s, rows.data(), R, (int) nv, (int64_t) nv, sc);
            j.recent = recent.data(); j.n_recent = (int) recent.size();
            j.banned = banned.data(); j.n_banned = (int) banned.size();
            j.mode = tlm::kSmpPick; j.picked = pk.data();
            if (tlm::smp_prepare(j)) {
                const uint32_t seed = g();
                std::mt19937 rh(seed);
                *sc.rng = to_state(rh);
                run_job(j);
                bool ok = true;
                for (int r = 0; r < R; ++r) {
                    const std::vector<float> row = unend(rows.data() + (size_t) r * nv, nv, banned);
                    ok = ok && pk[r].token == tierlm::sample(row.data(), nv, s, recent, rh);
                }
                expect(ok, "rows tokens", cs);
                expect(from_state(*sc.rng) == rh, "rng after rows", cs);
                ++rowsets;
            }
        }
        // ---- the accept step: k guesses after the anchor x ----
        const int k = (int) (g() % tlm::kSmpRows);
        std::vector<float> rows((size_t) (k + 1) * nv);
        std::vector<int32_t> guesses(k);
        std::vector<tierlm::Weights> qs(k);
        for (int i = 0; i <= k; ++i) {
            make_row(lg, nv, (int) (g() % 6), g);
            std::copy(lg.begin(), lg.end(), rows.begin() + (size_t) i * nv);
            if (i == k) break;
            std::vector<float> q = lg;
            std::normal_distribution<float> nd(0.0f, 0.7f);
            for (auto & v : q) if (std::isfinite(v)) v += nd(g);
            tierlm::Sampling sq = s; sq.temperature = s.temperature > 0 ? s.temperature : 0.7f;
            if (sq.top_k > 1024) sq.top_k = 1024;
            qs[i] = tierlm::distribution(q.data(), nv, sq, {});
            const int how = (int) (g() % 4);
            guesses[i] = how == 0 ? (int32_t) (g() % nv) : how == 3 && g() % 2 ? 0 : qs[i][g() % qs[i].size()].first;
            if (g() % 7 == 0) qs[i] = {{guesses[i], 1.0f}};
            if (g() % 11 == 0) qs[i].clear();                                // (a guess the draft gave no list for)
        }
        const int32_t x = (int32_t) (g() % nv);
        // end tokens: 0 (and sometimes a second one); control tokens: those and 1 more; skip = end + control
        std::vector<int32_t> ends = {0};
        if (nv > 3 && g() % 2) ends.push_back(3);
        std::vector<int32_t> skip = ends;
        if (nv > 2) skip.push_back(2);
        auto is_end = [&](int32_t t) { return std::find(ends.begin(), ends.end(), t) != ends.end(); };
        auto is_skip = [&](int32_t t) { return std::find(skip.begin(), skip.end(), t) != skip.end(); };
        // the cache's recent tokens as the server keeps them for the penalties: newest first, without skip tokens
        std::vector<int32_t> cached;
        for (int32_t t : recent) if (t >= 0 && (size_t) t < nv && !is_skip(t)) cached.push_back(t);
        auto recent_with = [&](const std::vector<int32_t> & extra) {
            std::vector<int32_t> rc;
            for (size_t q = extra.size(); q > 0 && (int) rc.size() < s.repeat_last_n; --q) if (!is_skip(extra[q - 1])) rc.push_back(extra[q - 1]);
            for (size_t q = 0; q < cached.size() && (int) rc.size() < s.repeat_last_n; ++q) rc.push_back(cached[q]);
            return rc;
        };
        std::vector<int32_t> tokens(1 + k);
        tokens[0] = x;
        std::copy(guesses.begin(), guesses.end(), tokens.begin() + 1);
        std::vector<tlm::SmpDraftCand> qd(std::max(k, 1));
        for (int i = 0; i < k; ++i) {
            qd[i].n = (int32_t) qs[i].size();
            for (size_t z = 0; z < qs[i].size(); ++z) { qd[i].id[z] = qs[i][z].first; qd[i].q[z] = qs[i][z].second; }
        }
        for (int mode = tlm::kSmpMatch; mode <= tlm::kSmpRatio; ++mode) {
            if (mode == tlm::kSmpRatio && !(s.temperature > 0)) continue;
            const uint32_t seed = g();
            std::mt19937 rh(seed);
            tierlm::AcceptOut o;
            if (mode == tlm::kSmpMatch)
                o = tierlm::accept_by_match(rows.data(), nv, guesses, [&](const float * row, const std::vector<int32_t> & acc) {
                        std::vector<int32_t> extra(1, x);
                        extra.insert(extra.end(), acc.begin(), acc.end());
                        const std::vector<float> u = unend(row, nv, banned);
                        return tierlm::sample(u.data(), nv, s, recent_with(extra), rh);
                    }, is_end);
            else
                o = tierlm::accept_by_ratio(rows.data(), nv, x, guesses, qs, [&](const float * row, const std::vector<int32_t> & ctx) {
                        const std::vector<float> u = unend(row, nv, banned);
                        return tierlm::distribution(u.data(), nv, s, recent_with(ctx));
                    }, rh, is_end);
            std::vector<int32_t> toks = tokens;
            int32_t n_guess = k;
            int64_t pos0 = 1000;
            tlm::SmpKeepReport rep{};
            rep.serial = 41;
            SmpJob j = base_job(s, rows.data(), tlm::kSmpRows, (int) nv, (int64_t) nv, sc);
            j.recent = cached.data(); j.n_recent = (int) cached.size();
            j.banned = banned.data(); j.n_banned = (int) banned.size();
            j.end = ends.data(); j.n_end = (int) ends.size();
            j.skip = skip.data(); j.n_skip = (int) skip.size();
            j.mode = mode; j.tokens = toks.data(); j.n_guess = &n_guess; j.pos0 = &pos0; j.q = qd.data(); j.report = &rep;
            if (!tlm::smp_prepare(j)) { ++refused; continue; }
            std::mt19937 rd(seed);
            *sc.rng = to_state(rd);
            run_job(j);
            const std::vector<int32_t> got(rep.tokens, rep.tokens + rep.n_out);
            const bool ok = got == o.produced && rep.n_keep == (int) o.accepted.size() && rep.n_out == rep.n_keep + 1 &&
                            rep.stop == (is_end(o.produced.back()) ? 1 : 0) && rep.serial == 42 && toks[0] == o.produced.back() &&
                            pos0 == 1000 + (int64_t) o.accepted.size() + 1;
            expect(ok, mode == tlm::kSmpMatch ? "accept_by_match" : "accept_by_ratio", cs);
            expect(from_state(*sc.rng) == rh, mode == tlm::kSmpMatch ? "rng after match" : "rng after ratio", cs);
            // the same step as a captured graph runs it (Engine::check): the guesses' flags in place of the skip and end
            // lists, packed candidate lists, the generator's outputs made on the host and only their count coming back;
            // and once more with the list sizes read from device memory (SmpJob::dyn)
            for (int form = 0; form < 2; ++form) {
                std::vector<int32_t> toks2 = tokens, flag(tokens.size()), qn((size_t) std::max(k, 1));
                std::vector<int32_t> packed((size_t) std::max(k, 1) * 2 * tlm::kSmpKeep);
                for (size_t c = 0; c < tokens.size(); ++c) flag[c] = (is_skip(tokens[c]) ? 1 : 0) | (is_end(tokens[c]) ? 2 : 0);
                for (int i = 0; i < k; ++i) {
                    qn[i] = qd[i].n;
                    std::memcpy(&packed[(size_t) i * 2 * tlm::kSmpKeep], qd[i].id, (size_t) qd[i].n * 4);
                    std::memcpy(&packed[((size_t) i * 2 + 1) * tlm::kSmpKeep], qd[i].q, (size_t) qd[i].n * 4);
                }
                std::mt19937 rn(seed), rs(seed);
                uint32_t outs[tlm::kSmpDraws];
                { std::mt19937 t = rn; for (uint32_t & u : outs) u = (uint32_t) t(); }
                int32_t drawn = -1;
                tlm::SmpKeepReport r2{};
                SmpJob j2 = j;
                j2.tokens = toks2.data(); j2.report = &r2; j2.pos0 = nullptr;
                const int32_t dyn[3] = {(int32_t) cached.size(), (int32_t) banned.size(), (int32_t) skip.size()};
                if (form == 0) {
                    j2.tflag = flag.data(); j2.end = j2.skip = nullptr; j2.n_end = j2.n_skip = 0;
                    j2.q = nullptr; j2.qn = qn.data(); j2.qid = packed.data(); j2.qp = (const float *) packed.data() + tlm::kSmpKeep; j2.q_stride = 2 * tlm::kSmpKeep;
                    j2.rng = nullptr; j2.draws = outs; j2.n_draws = tlm::kSmpDraws; j2.n_drawn = &drawn;
                } else { j2.dyn = dyn; j2.n_recent = j2.n_banned = j2.n_skip = 1 << 20; *sc.rng = to_state(rs); }
                run_job(j2);
                bool same = std::vector<int32_t>(r2.tokens, r2.tokens + r2.n_out) == o.produced && r2.n_keep == (int) o.accepted.size();
                if (form == 0) {
                    const size_t kk = o.accepted.size();
                    same = same && drawn >= 0 && r2.stop == (kk < guesses.size() && o.produced.back() == guesses[kk] && is_end(guesses[kk]) ? 1 : 0);
                    rn.discard((unsigned long long) std::max(drawn, 0));
                } else rn = from_state(*sc.rng);
                expect(same, form == 0 ? "accept, graph's inputs" : "accept, sizes on the device", cs);
                expect(rn == rh, form == 0 ? "rng after it, graph's inputs" : "rng after it, sizes on the device", cs);
                if (form == 0) ++graphs;
            }
            if (mode == tlm::kSmpMatch) { ++accepts_m; kept_m += (long) o.accepted.size(); }
            else { ++accepts_r; kept_r += (long) o.accepted.size(); }
        }
    }
    // ---- the chat page's settings on Qwen4's vocabulary, checks of 1 to 8 rows with a captured graph's inputs, one job
    // and one generator all along (as a reply): no guesses, prompt lookup's (certain) and a drafter's (its 20 candidates) ----
    const size_t VQ = 248320;
    const long big = n_cases / 4;
    long big_kept = 0, big_guessed = 0, big_ends = 0, big_rows = 0;
    {
        Scratch sc(tlm::kSmpRows, (int) VQ);
        std::vector<float> rows(8 * VQ);
        std::mt19937 rh(99), rn(99);
        std::vector<int32_t> cached;
        const float T[] = {1.0f, 0.7f, 1.0f, 0.7f, 0.7f, 1.0f, 0.0f}, P[] = {0.95f, 0.9f}, M[] = {0.0f, 0.05f}, RP[] = {1.0f, 1.1f};
        for (long cs = 0; cs < big; ++cs) {
            tierlm::Sampling s;
            s.temperature = T[g() % 7]; s.top_k = g() % 2 ? 20 : 40; s.top_p = P[g() % 2]; s.min_p = M[g() % 2]; s.repeat_penalty = RP[g() % 2];
            s.presence_penalty = g() % 4 ? 0.0f : 1.5f; s.frequency_penalty = g() % 4 ? 0.0f : 0.5f; s.repeat_last_n = 64;
            const int src = (int) (g() % 4), k = src == 0 ? 0 : 1 + (int) (g() % 7);
            const bool ratio = s.temperature > 0.0f;
            auto is_end = [](int32_t t) { return t % 32 == 1; };
            auto is_skip = [](int32_t t) { return t % 32 <= 2; };
            auto recent_with = [&](const std::vector<int32_t> & extra) {
                std::vector<int32_t> rc;
                for (size_t q = extra.size(); q > 0 && (int) rc.size() < s.repeat_last_n; --q) if (!is_skip(extra[q - 1])) rc.push_back(extra[q - 1]);
                for (size_t q = cached.size(); q > 0 && (int) rc.size() < s.repeat_last_n; --q) if (!is_skip(cached[q - 1])) rc.push_back(cached[q - 1]);
                return rc;
            };
            // (a row of a language model: a wide floor and a few dozen tokens that stand out, some used lately)
            std::vector<int32_t> tokens(1, (int32_t) (g() % VQ));
            std::vector<tierlm::Weights> qs;
            uint32_t z = g();
            for (int i = 0; i <= k; ++i) {
                float * r = rows.data() + (size_t) i * VQ;
                for (size_t t = 0; t < VQ; ++t) { z = z * 1664525u + 1013904223u; r[t] = -2.0f + 6.0f * (float) (z >> 8) / 16777216.0f; }
                for (int t = 0; t < 48; ++t) r[t % 4 == 0 && !cached.empty() ? cached[g() % cached.size()] : (int32_t) (g() % VQ)] = 8.0f + (float) (g() % 1000) / 60.0f;
                if (i == k) break;
                tierlm::Sampling sq = s;
                if (!ratio) sq.temperature = 0.7f;
                sq.top_k = 20; sq.top_p = 1.0f; sq.min_p = 0.0f;
                tierlm::Weights l = tierlm::distribution(r, VQ, sq, recent_with(tokens));
                const int32_t d = src == 1 || !ratio ? l[g() % 3 ? 0 : g() % l.size()].first : tierlm::draw_weighted(l, g);
                if (src == 1) l = {{d, 1.0f}};
                else for (auto & e : l) e.second *= 0.6f + (float) (g() % 1000) / 1250.0f;
                qs.push_back(l);
                tokens.push_back(d);
            }
            const std::vector<int32_t> guesses(tokens.begin() + 1, tokens.end());
            const tierlm::AcceptOut o = ratio
                ? tierlm::accept_by_ratio(rows.data(), VQ, tokens[0], guesses, qs, [&](const float * row, const std::vector<int32_t> & ctx) {
                      return tierlm::distribution(row, VQ, s, recent_with(ctx)); }, rh, is_end)
                : tierlm::accept_by_match(rows.data(), VQ, guesses, [&](const float * row, const std::vector<int32_t> & acc) {
                      std::vector<int32_t> extra(1, tokens[0]);
                      extra.insert(extra.end(), acc.begin(), acc.end());
                      return tierlm::sample(row, VQ, s, recent_with(extra), rh); }, is_end);
            std::vector<int32_t> toks = tokens, flag, qn(8), packed(8 * 128);
            for (int32_t t : tokens) flag.push_back((is_skip(t) ? 1 : 0) | (is_end(t) ? 2 : 0));
            for (int i = 0; i < k; ++i) {
                qn[i] = (int32_t) qs[i].size();
                for (size_t e = 0; e < qs[i].size(); ++e) { packed[(size_t) i * 128 + e] = qs[i][e].first; std::memcpy(&packed[(size_t) i * 128 + 64 + e], &qs[i][e].second, 4); }
            }
            const std::vector<int32_t> rec = recent_with({});
            uint32_t outs[tlm::kSmpDraws];
            { std::mt19937 t = rn; for (uint32_t & u : outs) u = (uint32_t) t(); }
            int32_t drawn = 0, n_guess = k;
            tlm::SmpKeepReport rp{};
            SmpJob j = base_job(s, rows.data(), k + 1, (int) VQ, (int64_t) VQ, sc);
            j.recent = rec.data(); j.n_recent = (int) rec.size(); j.mode = ratio ? tlm::kSmpRatio : tlm::kSmpMatch;
            j.tokens = toks.data(); j.tflag = flag.data(); j.n_guess = &n_guess; j.report = &rp;
            j.qn = qn.data(); j.qid = packed.data(); j.qp = (const float *) packed.data() + 64; j.q_stride = 128;
            j.rng = nullptr; j.draws = outs; j.n_draws = tlm::kSmpDraws; j.n_drawn = &drawn;
            expect(tlm::smp_prepare(j), "chat settings taken", cs);
            run_job(j);
            rn.discard((unsigned long long) drawn);
            expect(std::vector<int32_t>(rp.tokens, rp.tokens + rp.n_out) == o.produced && rp.n_keep == (int) o.accepted.size(), "chat settings, tokens", cs);
            expect(rn == rh, "chat settings, rng", cs);
            cached.insert(cached.end(), tokens.begin(), tokens.begin() + 1 + (long) o.accepted.size());
            big_kept += (long) o.accepted.size(); big_guessed += k; big_rows += k + 1; big_ends += is_end(o.produced.back());
        }
    }
    std::printf("the chat page's settings, vocabulary %zu: %ld checks, %ld rows, %ld of %ld guesses kept, %ld ended by an end token\n", VQ, big, big_rows, big_kept, big_guessed, big_ends);
    std::printf("%ld checks, %ld failed: %ld seeded draws, %ld multi-row picks, %ld match-accept steps (%ld guesses kept), "
                "%ld ratio-accept steps (%ld kept), %ld of them again with a captured graph's inputs, %ld refused (host fallback)\n",
                g_checks, g_fail, draws, rowsets, accepts_m, kept_m, accepts_r, kept_r, graphs, refused);
    return g_fail ? 1 : 0;
}
