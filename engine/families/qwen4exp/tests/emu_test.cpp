// The qwen4exp family on the host emulator: a fake core (host memory for "VRAM", work run at once) loads the tiny
// GGUF with the engine's own reader, asks the registry for "qwen4exp", and runs make_tiny.py's scenario through the
// Family calls the real core will make (describe, bind, before_step, record_decode[_traced], accept). Checks:
//   1. per-layer parity: every trace point (attn_out-L, ffn_out-L, final) and the logits of every token, widths 1-16,
//      against the numpy references (engine-shaped: tight; model: loose)
//   5. (DIR/tiny_q8x.gguf, make_tiny.py --q8x) experts in RAM: standalone engines with every layer's experts split
//      between VRAM slots (permuted) and RAM (the CPU worker, engine/cpu, through the mailboxes) against all on the card:
//      logits bit-identical (exact expert weights), checks and accepts included
//   6. (DIR/tiny_pf.gguf, make_tiny.py --pf) a prompt read at once (Engine::prefill: gemm.cuh, prefill_*.cuh) against
//      the same prompt in windows of 16: the last token's logits and the next steps' within the 8-bit roundings' spread
//   2. widths don't change numbers: the kept tokens of every window, recomputed one token at a time, give bit-identical
//      logits (and the conversation state after a check's accept is the one-at-a-time state)
// usage: emu_test DIR  (DIR from make_tiny.py)
#include "../q4x.h"
#include "tlm/family.h"
#include "core/registry.h"
#include "core/gguf.h"
#include "core/tensor_table.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <map>
#include <random>
#include "sampler.h"
#include "cpu/cpu.h"
#include "cpu/worker.h"
#include "tlm/mailbox.h"
#include <sstream>
#include <string>
#include <vector>

namespace tlm { namespace q4x {
extern int qwen4exp_family_linked;
extern const float * emu_check_logits;
const Model * qwen4exp_bound_model(const Family * f);
const float * qwen4exp_staged_ple(const Family * f);
} }

using namespace tlm;

namespace {

class HostBackend : public Backend {
public:
    DeviceInfo di;
    HostBackend() { di.name = "host emulator"; di.vendor = Vendor::Host; }
    const DeviceInfo & info() const override { return di; }
    Status alloc(MemKind, size_t b, void ** o) override { *o = std::calloc(1, b ? b : 1); return *o ? Status::good() : Status::no(Code::OutOfMemory, "calloc"); }
    void free(MemKind, void * p) override { std::free(p); }
    void * device_alias(void * p) override { return p; }
    Status reserve(size_t b, Region & r) override { r.base = std::calloc(1, b); r.reserved = r.mapped = b; r.granule = 1; return Status::good(); }
    Status map(Region &, size_t) override { return Status::good(); }
    Status unmap(Region &, size_t) override { return Status::good(); }
    void release(Region & r) override { std::free(r.base); r = Region{}; }
    Status stream(StreamH & o, bool) override { o.p = nullptr; return Status::good(); }
    void destroy(StreamH) override {}
    Status copy(StreamH, void * d, const void * s, size_t n) override { std::memcpy(d, s, n); return Status::good(); }
    Status zero(StreamH, void * d, size_t n) override { std::memset(d, 0, n); return Status::good(); }
    Status event(EventH & o) override { o.p = nullptr; return Status::good(); }
    Status record(EventH, StreamH) override { return Status::good(); }
    Status wait(StreamH, EventH) override { return Status::good(); }
    Status sync(StreamH) override { return Status::good(); }
    bool done(EventH) override { return true; }
    Status capture(StreamH, const std::function<Status()> & f, GraphH &) override { return f(); }
    Status replay(GraphH, StreamH) override { return Status::good(); }
    void destroy(GraphH) override {}
};

class Pool : public ContextPool {
public:
    std::vector<CacheSpec> specs;
    std::vector<void *> mem;
    int find(int layer, int pass, int part) const override {
        for (size_t i = 0; i < specs.size(); ++i) if (specs[i].layer == layer && specs[i].pass == pass && specs[i].part == part) return (int) i;
        return -1;
    }
    CacheView view(int c, int) const override {
        CacheView v;
        v.base = mem[(size_t) c]; v.row_bytes = specs[(size_t) c].row_bytes; v.rows_reserved = v.rows_mapped = specs[(size_t) c].rows;
        return v;
    }
    int n_seq() const override { return 1; }
};
class Scr : public Scratch {
public:
    void * m[kWidestWindow + 1] = {};
    void * decode(int w) override { return m[w]; }
    void * prompt() override { return nullptr; }
};
class GC : public GraphCache {
public:
    Status run(int, int, StreamH, const std::function<Status()> & f, bool) override { return f(); }
    void drop_all() override {}
};
class Exps : public ExpertTable {
public:
    int n_layers() const override { return 0; }
    const ExpertBank * layer(int) const override { return nullptr; }
    void set_cpu_recipe(int, const CpuExpertRecipe &) override {}
};
class Cpu : public CpuWork {
public:
    std::vector<LayerHome> h;
    const std::vector<LayerHome> & homes() const override { return h; }
    RelayBox * layers_box(int, int *) override { return nullptr; }
    RelayBox * attn_box(int, int) override { return nullptr; }
    Status set_attn_recipe(const CpuAttnRecipe &) override { return Status::good(); }
    Status set_layers(CpuLayers *) override { return Status::good(); }
    int threads() const override { return 1; }
};

class Fake : public Core {
public:
    std::unique_ptr<GgufFile> g;
    std::unique_ptr<ModelInfo> mi;
    PlacedTensorTable tt;
    HostBackend be; Pool pool; Scr scr; GC gc; Exps ex; Cpu cpu_;
    StepIo sio;
    const ModelInfo & info() const override { return *mi; }
    const TensorTable & tensors() const override { return tt; }
    Backend & gpu() override { return be; }
    StreamH compute() override { return StreamH{}; }
    ContextPool & context() override { return pool; }
    ExpertTable & experts() override { return ex; }
    CpuWork & cpu() override { return cpu_; }
    Scratch & scratch() override { return scr; }
    const StepIo & io() override { return sio; }
    GraphCache & graphs() override { return gc; }
    Status upload(const void * h, size_t b, void ** d) override { *d = std::malloc(b); std::memcpy(*d, h, b); return Status::good(); }
};

struct StepDef { int pos0, undo, keep; std::vector<int32_t> toks; };

std::vector<float> read_f32(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}

double rel(const float * a, const float * b, int n) {
    double mx = 0, mw = 0;
    for (int i = 0; i < n; ++i) { mx = std::fmax(mx, std::fabs((double) a[i] - b[i])); mw = std::fmax(mw, std::fabs((double) b[i])); }
    return mw > 0 ? mx / mw : mx;
}

struct Run {
    Fake core;
    std::unique_ptr<Family> fam;
    int n_vocab = 0;
    bool open(const std::string & path) {
        GgufOpenOptions oo;
        Status st = open_gguf_file(path, core.g, oo);
        if (!st.ok()) { std::fprintf(stderr, "open: %s\n", st.why.c_str()); return false; }
        core.mi.reset(new ModelInfo(*core.g));
        fam = make_family(core.mi->arch());
        if (!fam) { std::fprintf(stderr, "no family for %s\n", core.mi->arch().c_str()); return false; }
        FamilyNeeds nd;
        st = fam->describe(*core.mi, nd);
        if (!st.ok()) { std::fprintf(stderr, "describe: %s\n", st.why.c_str()); return false; }
        // "placement": every tensor on the card (the file's mapping), the n-gram table in RAM
        const auto & ts = core.g->tensors();
        for (size_t i = 0; i < ts.size(); ++i) {
            TensorDesc d;
            d.name = ts[i].name; d.n_dims = ts[i].n_dims;
            for (int k = 0; k < 4; ++k) d.ne[k] = ts[i].ne[k];
            d.file_type = d.type = (Type) ts[i].type;
            const TypeInfo ti = qtype_info(ts[i].type);
            d.nb[0] = (size_t) ti.bytes; d.nb[1] = (size_t) row_bytes(ts[i].type, d.ne[0]); d.nb[2] = d.nb[1] * d.ne[1]; d.nb[3] = d.nb[2] * d.ne[2];
            d.bytes = ts[i].bytes;
            void * p = (void *) core.g->tensor_data(i);
            if (d.name == "per_layer_token_embd.weight") { d.home = Home::Ram; d.host = p; }
            else { d.home = Home::Vram; d.device = 0; d.dev = p; }
            if (d.name == "output.weight") n_vocab = (int) d.ne[1];
            (void) core.tt.add(d);
        }
        core.pool.specs = nd.caches;
        for (auto & c : nd.caches) core.pool.mem.push_back(std::calloc(1, c.row_bytes * (size_t) c.rows));
        for (int w = 1; w <= kWidestWindow; ++w) core.scr.m[w] = std::calloc(1, nd.scratch_decode[w]);
        core.sio.args = new StepArgs();
        core.sio.tokens = new int32_t[kWidestWindow]();
        core.sio.vocab_stride = n_vocab;
        core.sio.logit_rows = kWidestWindow;
        core.sio.logits = new float[(size_t) n_vocab * kWidestWindow]();
        st = fam->bind(core);
        if (!st.ok()) { std::fprintf(stderr, "bind: %s\n", st.why.c_str()); return false; }
        return true;
    }
    // one window; traced: dst gets the trace points; logits in core.sio.logits
    bool window(int pos0, const std::vector<int32_t> & toks, bool undo, std::vector<float> * trace, const std::vector<size_t> * offs) {
        const int n = (int) toks.size();
        core.sio.args->n_tok = n; core.sio.args->pos0 = pos0; core.sio.args->undo = undo ? 1 : 0;
        std::memcpy(core.sio.tokens, toks.data(), (size_t) n * 4);
        StepInfo si; si.seq = 0; si.pos0 = pos0; si.n_tok = n; si.tokens = toks.data(); si.undoable = undo;
        Status st = fam->before_step(si);
        if (st.ok()) st = trace ? fam->record_decode_traced(n, StreamH{}, trace->data(), offs->data()) : fam->record_decode(n, StreamH{});
        if (!st.ok()) { std::fprintf(stderr, "step at %d: %s\n", pos0, st.why.c_str()); return false; }
        return true;
    }
};

} // namespace

// A prompt of N tokens: windows of 16 (step) against one read (prefill), then a few steps after it from each
static bool prefill_test(const std::string & path) {
    Run R;
    if (!R.open(path)) return false;
    q4x::Model m = *q4x::qwen4exp_bound_model(R.fam.get());
    const int V = R.n_vocab, E = m.n_embd, NP = m.ple_heads * m.ple_dim;
    std::mt19937 rng(9);
    bool all_ok = true;
    for (int N : {40, 100, 70}) {
        std::vector<int32_t> toks((size_t) N + 4);
        for (auto & t : toks) t = 2 + (int32_t) (rng() % (uint32_t) (V - 2));
        // the n-gram rows of every token (the family makes them a window at a time) and the embedding rows
        std::vector<float> ple, emb((size_t) (N + 4) * E);
        for (int c0 = 0; c0 < N + 4; c0 += 16) {
            const int n = std::min(16, N + 4 - c0);
            StepInfo si; si.seq = 0; si.pos0 = c0; si.n_tok = n; si.tokens = toks.data() + c0; si.undoable = false;
            if (!R.fam->before_step(si).ok()) return false;
            const float * pr = q4x::qwen4exp_staged_ple(R.fam.get());
            ple.insert(ple.end(), pr, pr + (size_t) n * NP);
        }
        const TypeInfo ti = qtype_info(m.tok_embd.type);
        for (int c = 0; c < N + 4; ++c)
            for (int i = 0; i < E; ++i)
                emb[(size_t) c * E + i] = deq(m.tok_embd.type, (const uint8_t *) m.tok_embd.data + (size_t) toks[(size_t) c] * m.tok_embd.nb1 + (size_t) (i / ti.blk) * ti.bytes, i % ti.blk) * m.embd_scale;
        std::vector<std::vector<float>> out(3);
        for (int side = 0; side < 3; ++side) {
            Run Q;                                       // (fresh caches and states)
            if (!Q.open(path)) return false;
            q4x::Model mq = *q4x::qwen4exp_bound_model(Q.fam.get());
            mq.tok_embd = q4x::Mat{};                    // (rows from the host on both sides)
            q4x::Options o;
            std::string why;
            std::unique_ptr<q4x::Engine> eng(q4x::Engine::create(mq, o, why));
            if (!eng) { std::printf("prompt read at once: create: %s\n", why.c_str()); return false; }
            std::vector<float> lg((size_t) kWidestWindow * V);
            if (side == 0) {
                for (int c0 = 0; c0 < N; c0 += 16) {
                    const int n = std::min(16, N - c0);
                    if (eng->step(n, c0, emb.data() + (size_t) c0 * E, nullptr, ple.data() + (size_t) c0 * NP, false, lg.data(), nullptr)) {
                        std::printf("prompt read at once: step: %s\n", eng->error().c_str()); return false;
                    }
                    if (c0 + n == N) out[0].insert(out[0].end(), lg.begin() + (size_t) (n - 1) * V, lg.begin() + (size_t) n * V);
                }
            } else {                                     // side 1: one read; side 2: two pieces (the second goes on from the first)
                const int a = side == 1 ? N : q4x::prefill_piece(N, 48);
                if ((a < N && eng->prefill(a, 0, emb.data(), ple.data(), 1, lg.data(), nullptr, nullptr, nullptr)) ||
                    eng->prefill(N - (a < N ? a : 0), a < N ? a : 0, emb.data() + (size_t) (a < N ? a : 0) * E, ple.data() + (size_t) (a < N ? a : 0) * NP, 1, lg.data(), nullptr, nullptr, nullptr)) {
                    std::printf("prompt read at once: prefill: %s\n", eng->error().c_str()); return false;
                }
                out[(size_t) side].insert(out[(size_t) side].end(), lg.begin(), lg.begin() + V);
            }
            for (int c = N; c < N + 4; ++c) {            // then plain steps
                if (eng->step(1, c, emb.data() + (size_t) c * E, nullptr, ple.data() + (size_t) c * NP, false, lg.data(), nullptr)) {
                    std::printf("prompt read at once: step: %s\n", eng->error().c_str()); return false;
                }
                out[(size_t) side].insert(out[(size_t) side].end(), lg.begin(), lg.begin() + V);
            }
        }
        double worst = 0, last = 0, wp = 0;
        int top_same = 0;
        for (int r = 0; r < 5; ++r) wp = std::fmax(wp, rel(out[2].data() + (size_t) r * V, out[1].data() + (size_t) r * V, V));
        for (int r = 0; r < 5; ++r) {
            const float * a = out[0].data() + (size_t) r * V, * b = out[1].data() + (size_t) r * V;
            const double d = rel(b, a, V);
            worst = std::fmax(worst, d);
            if (r == 0) last = d;
            top_same += std::max_element(a, a + V) - a == std::max_element(b, b + V) - b;
        }
        const bool good = worst < 5e-2 && top_same == 5 && wp < 5e-2;
        all_ok &= good;
        std::printf("prompt of %d tokens read at once vs in windows of 16: last token's logits %.1e apart, the next 4 steps' worst %.1e, "
                    "top token the same %d/5; in two pieces vs one, worst %.1e (bar 5e-2: the 8-bit roundings' spread) -> %s\n", N, last, worst, top_same, wp, good ? "ok" : "FAIL");
    }
    return all_ok;
}

// One placement of the experts: per layer, which experts sit in VRAM and in which slot order (the rest in RAM)
static bool ram_experts_test(const std::string & path, const std::vector<StepDef> & steps, bool verbose) {
    struct Case { const char * name; int mode; };   // 0: all in VRAM, slots reversed; 1: the even experts in VRAM; 2: none in VRAM on odd layers
    std::vector<float> want;
    bool all_ok = true;
    // make_tiny --q8x's experts (one nonzero number a row, power-of-two scales): each product is one rounding of the same
    // real number on both sides whatever their sum order, so split == all on the card bit for bit, at the CPU's scalar
    // level and at its best (the last case). (The inputs' and activations' 8-bit codes are rounded by two formulas,
    // x / d on the card and x * (1 / d) on the CPU: equal but for a value within an ulp of a .5 boundary.)
    cpu::set_cpu_level(cpu::L_SCALAR);
    for (int ci = -1; ci < 4; ++ci) {
        Run R;
        if (!R.open(path)) return false;
        q4x::Model m = *q4x::qwen4exp_bound_model(R.fam.get());
        const int NE = m.n_expert, V = R.n_vocab;
        std::vector<std::vector<uint8_t>> hot;           // (kept alive: the slot arrays)
        std::vector<std::vector<int32_t>> slot_of((size_t) m.n_layer);
        std::unique_ptr<cpu::Worker> wk;
        long long ram_picks_layers = 0;
        if (ci == 3) cpu::set_cpu_level(-1);
        if (ci >= 0) {
            cpu::Worker::Options wo; wo.threads = 2;
            wk.reset(new cpu::Worker(wo));
            for (int li = 0; li < m.n_layer; ++li) {
                q4x::Layer & L = m.layers[(size_t) li];
                std::vector<int> vram;
                if (ci == 0) for (int e = NE - 1; e >= 0; --e) vram.push_back(e);
                else if (ci == 1 || ci == 3) for (int e = NE - 2; e >= 0; e -= 2) vram.push_back(e);
                else if (li % 2 == 0) for (int e = 0; e < NE; e += 3) vram.push_back(e);
                slot_of[(size_t) li].assign((size_t) NE, -1);
                for (size_t sl = 0; sl < vram.size(); ++sl) slot_of[(size_t) li][(size_t) vram[sl]] = (int32_t) sl;
                for (q4x::Mat * w : {&L.gate_up, &L.gate, &L.up, &L.down}) {
                    if (!w->data) continue;
                    const size_t slots = vram.empty() ? 1 : vram.size();
                    hot.emplace_back(slots * w->nb2, 0);
                    for (size_t sl = 0; sl < vram.size(); ++sl) std::memcpy(hot.back().data() + sl * w->nb2, (const uint8_t *) w->data + (size_t) vram[sl] * w->nb2, w->nb2);
                    w->data = hot.back().data(); w->ne2 = (int64_t) slots;
                }
                L.slot_of = slot_of[(size_t) li].data();
            }
        }
        q4x::Model whole = *q4x::qwen4exp_bound_model(R.fam.get());     // (the RAM copies: every expert, file layout)
        q4x::Options o;
        if (wk) {
            o.ram_user = wk.get();
            o.ram_begin = [](void * u) { ((cpu::Worker *) u)->begin(); };
            o.ram_end = [](void * u, bool abort) { return ((cpu::Worker *) u)->end(abort); };
        }
        std::string why;
        std::unique_ptr<q4x::Engine> eng(q4x::Engine::create(m, o, why));
        if (!eng) { std::printf("experts in RAM: create: %s\n", why.c_str()); return false; }
        if (wk)
            for (int li = 0; li < m.n_layer; ++li) {
                const q4x::Layer & W = whole.layers[(size_t) li];
                cpu::ExpertLayerCpu c;
                c.xw = m.n_embd; c.ff = m.n_ff_exp; c.d = m.n_embd;
                auto em = [](const q4x::Mat & w) { cpu::ExpertMat x; x.base = (const uint8_t *) w.data; x.type = w.type; x.es = w.nb2; x.rs = w.nb1; return x; };
                if (W.gate_up.data) c.gate_up = em(W.gate_up); else { c.gate = em(W.gate); c.up = em(W.up); }
                c.down = em(W.down);
                if (wk->add_experts((Mailbox *) eng->ram_mailbox(li), c, nullptr, NE, true) < 0) { std::printf("experts in RAM: the worker refused layer %d\n", li); return false; }
            }
        std::vector<float> lg((size_t) kWidestWindow * V), got;
        for (const StepDef & s : steps) {
            const int n = (int) s.toks.size();
            StepInfo si; si.seq = 0; si.pos0 = s.pos0; si.n_tok = n; si.tokens = s.toks.data(); si.undoable = s.undo != 0;
            if (!R.fam->before_step(si).ok()) return false;
            if (eng->step(n, s.pos0, nullptr, s.toks.data(), q4x::qwen4exp_staged_ple(R.fam.get()), s.undo != 0, lg.data(), nullptr)) {
                std::printf("experts in RAM: step: %s\n", eng->error().c_str()); return false;
            }
            got.insert(got.end(), lg.begin(), lg.begin() + (size_t) n * V);
            if (s.undo && eng->accept(s.keep)) { std::printf("experts in RAM: accept: %s\n", eng->error().c_str()); return false; }
        }
        if (ci < 0) { want = got; continue; }
        for (int li = 0; li < m.n_layer; ++li) ram_picks_layers += ((const Mailbox *) eng->ram_mailbox(li))->posted;
        size_t eq = 0, rows = got.size() / (size_t) V;
        double worst = 0;
        for (size_t r = 0; r < rows; ++r) {
            const bool same = std::memcmp(got.data() + r * V, want.data() + r * V, (size_t) V * 4) == 0;
            eq += same;
            if (!same) worst = std::fmax(worst, rel(got.data() + r * V, want.data() + r * V, V));
        }
        const char * names[4] = {"every expert in VRAM, slots reversed", "even experts in VRAM, odd ones in RAM",
                                 "a third in VRAM on even layers, all in RAM on odd", "even experts in VRAM, the CPU's best level"};
        const bool good = eq == rows && (ci == 0 ? ram_picks_layers == 0 : ram_picks_layers > 0);
        all_ok &= good;
        std::printf("experts in RAM (%s): %zu/%zu logits rows bit-identical to all on the card, %lld windows posted to the worker%s -> %s\n",
                    names[ci], eq, rows, ram_picks_layers, eq == rows ? "" : (" (worst " + std::to_string(worst) + ")").c_str(), good ? "ok" : "FAIL");
        (void) verbose;
    }
    return all_ok;
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: emu_test DIR\n"); return 2; }
    (void) tlm::q4x::qwen4exp_family_linked;
    const std::string dir = argv[1];
    std::vector<StepDef> steps;
    const int max_steps = std::getenv("Q4X_STEPS") ? std::atoi(std::getenv("Q4X_STEPS")) : 1 << 30;
    const bool verbose = std::getenv("Q4X_VERBOSE") != nullptr;
    {
        std::ifstream f(dir + "/scenario.txt");
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            StepDef s; ss >> s.pos0 >> s.undo >> s.keep;
            int t; while (ss >> t) s.toks.push_back(t);
            if (!s.toks.empty() && (int) steps.size() < max_steps) steps.push_back(s);
        }
    }
    const std::vector<float> ex_eng = read_f32(dir + "/expect_engine.bin"), ex_mod = read_f32(dir + "/expect_model.bin");

    if (std::getenv("Q4X_ONLY_B")) {                       // (check G: untraced recordings only, every width once)
        Run B;
        if (!B.open(dir + "/tiny.gguf")) return 1;
        for (const StepDef & s : steps) {
            if (!B.window(s.pos0, s.toks, s.undo != 0, nullptr, nullptr)) return 1;
            if (s.undo) B.fam->accept(0, (int) s.toks.size(), s.keep);
        }
        std::printf("emu_test: run B only (%zu steps)\n", steps.size());
        return 0;
    }
    Run A;
    if (!A.open(dir + "/tiny.gguf")) return 1;
    std::vector<TracePoint> tp;
    A.fam->trace_points(tp);
    bool has_final = false;
    for (auto & t : tp) has_final |= t.name == "final";
    const int E = tp[0].width, V = A.n_vocab, NP = (int) tp.size();
    const size_t row = (size_t) NP * E + V;
    std::vector<size_t> offs(tp.size());
    for (size_t i = 0; i < tp.size(); ++i) offs[i] = i * (size_t) kWidestWindow * E * 4;
    std::vector<float> trace((size_t) NP * kWidestWindow * E);
    std::printf("family %s: %d trace points (final listed: %s), vocab %d, %zu steps\n", A.fam->name(), NP, has_final ? "yes" : "NO", V, steps.size());

    // ---- 1. parity against the references, every token of every window ----
    std::map<std::string, double> worst_eng, worst_mod;
    std::map<int, double> worst_w;                         // logits by window width
    std::vector<std::vector<float>> kept_logits;           // (for 2.) the kept tokens' logits, in order
    std::vector<float> A_logits;                           // (for 3.) every token's logits, in order
    size_t r = 0;
    std::FILE * dump = std::getenv("Q4X_DUMP") ? std::fopen(std::getenv("Q4X_DUMP"), "wb") : nullptr;
    std::FILE * sdump = std::getenv("Q4X_DUMP_STATE") ? std::fopen(std::getenv("Q4X_DUMP_STATE"), "wb") : nullptr;
    for (const StepDef & s : steps) {
        const int n = (int) s.toks.size();
        if (sdump)                                          // the conversation state before the step, caches in describe() order
            for (size_t ci = 0; ci < A.core.pool.specs.size(); ++ci)
                std::fwrite(A.core.pool.mem[ci], 1, A.core.pool.specs[ci].row_bytes * (size_t) A.core.pool.specs[ci].rows, sdump);
        if (!A.window(s.pos0, s.toks, s.undo != 0, &trace, &offs)) return 1;
        for (int c = 0; c < n; ++c, ++r) {
            if ((r + 1) * row > ex_eng.size()) { std::fprintf(stderr, "expectations too short\n"); return 1; }
            const float * we = ex_eng.data() + r * row, * wm = ex_mod.data() + r * row;
            for (int p = 0; p < NP; ++p) {
                const float * got = trace.data() + (size_t) p * kWidestWindow * E + (size_t) c * E;
                std::string kind = tp[(size_t) p].name;
                worst_eng[kind] = std::fmax(worst_eng[kind], rel(got, we + (size_t) p * E, E));
                worst_mod[kind] = std::fmax(worst_mod[kind], rel(got, wm + (size_t) p * E, E));
                if (verbose && rel(got, we + (size_t) p * E, E) > 2e-3)
                    std::printf("  token %zu (pos %d, width %d) %s-%d: %.2e  got %.5g %.5g want %.5g %.5g\n", r, s.pos0 + c, n, kind.c_str(), tp[(size_t) p].layer,
                                rel(got, we + (size_t) p * E, E), got[0], got[1], we[(size_t) p * E], we[(size_t) p * E + 1]);
            }
            const float * lg = A.core.sio.logits + (size_t) c * V;
            if (dump) {
                for (int p = 0; p < NP; ++p) std::fwrite(trace.data() + (size_t) p * kWidestWindow * E + (size_t) c * E, 4, (size_t) E, dump);
                std::fwrite(lg, 4, (size_t) V, dump);
            }
            const double de = rel(lg, we + (size_t) NP * E, V);
            worst_eng["logits"] = std::fmax(worst_eng["logits"], de);
            worst_mod["logits"] = std::fmax(worst_mod["logits"], rel(lg, wm + (size_t) NP * E, V));
            worst_w[n] = std::fmax(worst_w[n], de);
            if (c < s.keep) kept_logits.emplace_back(lg, lg + V);
            A_logits.insert(A_logits.end(), lg, lg + V);
        }
        if (s.undo) A.fam->accept(0, n, s.keep);
    }
    if (dump) std::fclose(dump);
    if (sdump) std::fclose(sdump);
    bool ok = has_final;
    // Free running, an 8-bit rounding flip (a value within float rounding of a .5 boundary, which every token has
    // somewhere) compounds through the stream and the recurrent state, so only the logits are held to a bar here; the
    // tight per-point check is make_tiny.py --forced on Q4X_DUMP / Q4X_DUMP_STATE (the Makefile's test target).
    const double tol_eng = 1e-1, tol_mod = 1e-1;     // (a QSA near-tie after a flip can move a token by ~8e-2: see README)
    std::printf("free-running parity, worst relative difference (max |got - want| / max |want|) over %zu tokens:\n", r);
    std::printf("  %-10s %-14s %-14s\n", "point", "engine-shaped", "model");
    for (auto & kv : worst_eng) {
        const bool gated = kv.first == "logits";
        const bool good = !gated || (kv.second < tol_eng && worst_mod[kv.first] < tol_mod);
        ok &= good;
        std::printf("  %-10s %-14.2e %-14.2e %s\n", kv.first.c_str(), kv.second, worst_mod[kv.first], gated ? (good ? "ok" : "FAIL") : "(reported)");
    }
    std::printf("  logits by window width (engine-shaped):");
    for (auto & kv : worst_w) std::printf(" w%d %.1e", kv.first, kv.second);
    std::printf("\n  limits (logits): engine-shaped %.0e, model %.0e\n", tol_eng, tol_mod);

    // ---- 2. widths don't change numbers: the kept tokens one at a time, untraced ----
    if (std::getenv("Q4X_SKIP_B") && std::getenv("Q4X_SKIP_C") && std::getenv("Q4X_SKIP_D") && std::getenv("Q4X_SKIP_E") && std::getenv("Q4X_SKIP_F")) { std::printf("%s\n", ok ? "emu_test: all ok (run B skipped)" : "emu_test: FAILED"); return ok ? 0 : 1; }
    if (!std::getenv("Q4X_SKIP_B")) {
    Run B;
    if (!B.open(dir + "/tiny.gguf")) return 1;
    size_t k = 0, same = 0, total = 0;
    double worst_b = 0;
    for (const StepDef & s : steps) {
        for (int c = 0; c < s.keep; ++c) {
            if (!B.window(s.pos0 + c, {s.toks[(size_t) c]}, false, nullptr, nullptr)) return 1;
            const float * lg = B.core.sio.logits;
            const bool eq = std::memcmp(lg, kept_logits[k].data(), (size_t) V * 4) == 0;
            same += eq; ++total;
            if (!eq) worst_b = std::fmax(worst_b, rel(lg, kept_logits[k].data(), V));
            if (!eq && verbose) std::printf("  width test: pos %d (step width %zu, undo %d, column %d) differs by %.2e\n", s.pos0 + c, s.toks.size(), s.undo, c, rel(lg, kept_logits[k].data(), V));
            ++k;
        }
    }
    const bool bit = same == total;
    ok &= bit;
    std::printf("widths 2-16 against one token at a time (kept tokens, state carried through checks and accepts): %zu/%zu "
                "bit-identical%s -> %s\n", same, total, bit ? "" : (" (worst " + std::to_string(worst_b) + ")").c_str(), bit ? "ok" : "FAIL");
    }
    // ---- 3. standalone mode (what TIERLM_ENGINE=2 uses): its own working memory, inputs copied from pinned host
    // memory, logits copied back, step() / accept(): the same logits bit for bit as the family run ----
    if (!std::getenv("Q4X_SKIP_C")) {
        Run C;
        if (!C.open(dir + "/tiny.gguf")) return 1;
        q4x::Model m = *q4x::qwen4exp_bound_model(C.fam.get());
        q4x::Options o;
        std::string why;
        std::unique_ptr<q4x::Engine> eng(q4x::Engine::create(m, o, why));
        if (!eng) { std::printf("standalone create: %s\n", why.c_str()); return 1; }
        std::vector<float> lg((size_t) kWidestWindow * V);
        size_t rr = 0, eq = 0, all = 0;
        for (const StepDef & s : steps) {
            const int n = (int) s.toks.size();
            StepInfo si; si.seq = 0; si.pos0 = s.pos0; si.n_tok = n; si.tokens = s.toks.data(); si.undoable = s.undo != 0;
            if (!C.fam->before_step(si).ok()) return 1;     // (only to make the n-gram rows)
            if (eng->step(n, s.pos0, nullptr, s.toks.data(), q4x::qwen4exp_staged_ple(C.fam.get()), s.undo != 0, lg.data(), nullptr)) {
                std::printf("standalone step: %s\n", eng->error().c_str()); return 1;
            }
            for (int c = 0; c < n; ++c, ++rr) {
                ++all;
                const float * want = A_logits.data() + rr * (size_t) V;
                eq += std::memcmp(lg.data() + (size_t) c * V, want, (size_t) V * 4) == 0;
            }
            if (s.undo && eng->accept(s.keep)) { std::printf("standalone accept: %s\n", eng->error().c_str()); return 1; }
        }
        const bool sb = eq == all;
        ok &= sb;
        std::printf("standalone mode (step/accept, own memory) against the family run: %zu/%zu logits rows bit-identical -> %s\n", eq, all, sb ? "ok" : "FAIL");
    }
    // ---- 4. the accept step on the card (Engine::check: window + engine/kernels/sampler.cuh + the state's advance)
    // against src/sampler.cpp's accept_by_match / accept_by_ratio on the same window's logits, with the same generator:
    // the chat page's settings, changed at every check on one engine (the graph's inputs, never recorded again), no
    // guesses, prompt lookup's (certain), a drafter's (short lists) and an MTP block's (long lists), with stops.
    // Q4X_CHECKS checks (default 4000) with made-up rows of logits in place of the window's (the emulator takes about a
    // second a token of a window: everything else in check() is as always), then Q4X_WINDOW_CHECKS (default 24) whole ----
    if (!std::getenv("Q4X_SKIP_D")) {
        struct Set { const char * name; tierlm::Sampling s; };
        auto mk = [](float T, int k, float p, float mp, float rep, float pres = 0.0f, float freq = 0.0f, int last = 64) {
            tierlm::Sampling s; s.temperature = T; s.top_k = k; s.top_p = p; s.min_p = mp; s.repeat_penalty = rep;
            s.presence_penalty = pres; s.frequency_penalty = freq; s.repeat_last_n = last; return s; };
        const Set sets[] = {{"T1 k20 p.95", mk(1.0f, 20, 0.95f, 0.0f, 1.0f)}, {"T.7 k40 p.9 m.05 r1.1", mk(0.7f, 40, 0.9f, 0.05f, 1.1f)},
                            {"T1 k40 p.95 m.05", mk(1.0f, 40, 0.95f, 0.05f, 1.0f)}, {"T.7 k20 p.95 m.05 r1.1 pres1.5", mk(0.7f, 20, 0.95f, 0.05f, 1.1f, 1.5f)},
                            {"T1 k0 p1 r1.1 pres.3 freq.5 last8", mk(1.0f, 0, 1.0f, 0.0f, 1.1f, 0.3f, 0.5f, 8)}, {"greedy", mk(0.0f, 40, 0.9f, 0.05f, 1.0f)},
                            {"greedy r1.1", mk(0.0f, 20, 0.95f, 0.0f, 1.1f)}};
        const char * const srcs[] = {"no guesses", "lookup", "drafter", "wide lists", "matched (no ratio)"};
        const int made_n = std::getenv("Q4X_CHECKS") ? std::atoi(std::getenv("Q4X_CHECKS")) : 4000;
        const int want_n = made_n + (std::getenv("Q4X_WINDOW_CHECKS") ? std::atoi(std::getenv("Q4X_WINDOW_CHECKS")) : 24);
        std::mt19937 gen(4242), host_rng(77);
        std::vector<float> lg((size_t) kWidestWindow * V);
        // (many ends and skipped tokens, so the tiny vocabulary meets them)
        auto stop = [&](int32_t t) { return t % 16 == 1; };
        auto skipped = [&](int32_t t) { return stop(t) || t % 16 == 2; };
        int cases = 0, same = 0, stops = 0, all_kept = 0, banned_n = 0;
        long kept = 0, guessed = 0;
        std::map<std::string, std::pair<int, int>> by;
        std::unique_ptr<Run> D;
        std::unique_ptr<q4x::Engine> eng;
        q4x::Model m;
        std::vector<int32_t> cached;                    // the conversation, for the penalties
        int pos = 1 << 20;
        while (cases < want_n) {
            const bool made = cases < made_n;
            if (pos + 18 > 250 || cases == made_n) {    // a new conversation
                eng.reset(); D.reset(new Run);
                if (!D->open(dir + "/tiny.gguf")) return 1;
                m = *q4x::qwen4exp_bound_model(D->fam.get());
                std::string why;
                eng.reset(q4x::Engine::create(m, q4x::Options(), why));
                if (!eng) { std::printf("accept test create: %s\n", why.c_str()); return 1; }
                pos = 0; cached.clear();
            }
            const Set & st = sets[gen() % 7];
            const tierlm::Sampling & sp = st.s;
            int src = (int) (gen() % 5);
            if (sp.temperature <= 0.0f && src >= 2) src = 4;
            const bool ratio = sp.temperature > 0.0f && src != 4;
            const int n = src == 0 ? 1 : 2 + (int) (gen() % (made ? gen() % 4 ? 7 : 15 : 4));
            std::vector<int32_t> banned;
            if (gen() % 8 == 0) for (int b = 0; b < 3; ++b) banned.push_back((int32_t) (gen() % (uint32_t) V));
            auto unend = [&](const float * row) { std::vector<float> r(row, row + V); for (int32_t t : banned) r[(size_t) t] = -INFINITY; return r; };
            auto recent_with = [&](const std::vector<int32_t> & extra) {    // (tools/server.cpp's)
                std::vector<int32_t> rc;
                for (size_t j = extra.size(); j > 0 && (int) rc.size() < sp.repeat_last_n; --j) if (!skipped(extra[j - 1])) rc.push_back(extra[j - 1]);
                for (size_t j = cached.size(); j > 0 && (int) rc.size() < sp.repeat_last_n; --j) if (!skipped(cached[j - 1])) rc.push_back(cached[j - 1]);
                return rc; };
            std::vector<int32_t> toks(1, 2 + (int32_t) (gen() % (uint32_t) (V - 2)));
            std::vector<tierlm::Weights> qs;
            std::vector<float> ple;
            // the window's logits (undoable, nothing kept: the state stays), its guesses made one after the other from them
            for (;;) {
                const int w = (int) toks.size();
                StepInfo si; si.seq = 0; si.pos0 = pos; si.n_tok = w; si.tokens = toks.data(); si.undoable = true;
                if (!D->fam->before_step(si).ok()) return 1;
                const float * sg = q4x::qwen4exp_staged_ple(D->fam.get());
                ple.assign(sg, sg + (size_t) w * m.ple_heads * m.ple_dim);
                if (made) {                             // (flat enough that many tokens are in play; ties now and then)
                    std::normal_distribution<float> nd(0.0f, 1.5f + (float) (gen() % 4));
                    for (int32_t t = 0; t < V; ++t) lg[(size_t) (w - 1) * V + (size_t) t] = gen() % 40 ? nd(gen) : (float) ((int) (gen() % 5) - 2);
                } else if (eng->step(w, pos, nullptr, toks.data(), ple.data(), true, lg.data(), nullptr) || eng->accept(0)) { std::printf("accept test step: %s\n", eng->error().c_str()); return 1; }
                if (w == n) break;
                std::vector<float> row(lg.begin() + (size_t) (w - 1) * V, lg.begin() + (size_t) w * V);
                tierlm::Sampling sq = sp;
                sq.temperature = sp.temperature > 0.0f ? sp.temperature : 0.7f; sq.top_p = 1.0f; sq.min_p = 0.0f; sq.top_k = src == 3 ? 100 : 20;
                tierlm::Weights l = tierlm::distribution(unend(row.data()).data(), (size_t) V, sq, recent_with(toks));
                int32_t d = tierlm::draw_weighted(l, gen);
                if (src == 1 || src == 4) d = gen() % 4 ? l[0].first : (int32_t) (gen() % (uint32_t) V);
                if (gen() % 12 == 0) d = (int32_t) (gen() % (uint32_t) V) / 16 * 16 + 1;       // (a guess that ends the reply)
                if (d >= V) d = 1;
                if (src == 1) l = {{d, 1.0f}};
                else for (auto & e : l) e.second *= 0.5f + (float) (gen() % 1000) / 1000.0f;   // (a drafter that is a little off)
                qs.push_back(l);
                toks.push_back(d);
            }
            const std::vector<int32_t> guesses(toks.begin() + 1, toks.end());
            std::mt19937 hr = host_rng, dr = host_rng;
            const tierlm::AcceptOut want = ratio
                ? tierlm::accept_by_ratio(lg.data(), (size_t) V, toks[0], guesses, qs, [&](const float * row, const std::vector<int32_t> & ctx) {
                      return tierlm::distribution(unend(row).data(), (size_t) V, sp, recent_with(ctx)); }, hr, stop)
                : tierlm::accept_by_match(lg.data(), (size_t) V, guesses, [&](const float * row, const std::vector<int32_t> & acc) {
                      std::vector<int32_t> extra(1, toks[0]);
                      extra.insert(extra.end(), acc.begin(), acc.end());
                      return tierlm::sample(unend(row).data(), (size_t) V, sp, recent_with(extra), hr); }, stop);
            q4x::CheckRules cr;
            cr.temperature = sp.temperature; cr.top_p = sp.top_p; cr.min_p = sp.min_p; cr.top_k = sp.top_k;
            cr.repeat_penalty = sp.repeat_penalty; cr.presence_penalty = sp.presence_penalty; cr.frequency_penalty = sp.frequency_penalty;
            cr.repeat_last_n = sp.repeat_last_n; cr.ratio = ratio; cr.banned = banned; cr.recent = recent_with({});
            for (int32_t t : toks) cr.flags.push_back((skipped(t) ? 1 : 0) | (stop(t) ? 2 : 0));
            cr.q = &qs; cr.rng = &dr;
            q4x::CheckReport rep;
            q4x::emu_check_logits = made ? lg.data() : nullptr;
            if (eng->check(n, pos, toks.data(), nullptr, ple.data(), cr, rep, nullptr, nullptr, nullptr)) { std::printf("accept test check: %s\n", eng->error().c_str()); return 1; }
            const std::vector<int32_t> got(rep.tokens, rep.tokens + rep.n_out);
            const bool g_stop = want.accepted.size() < guesses.size() && want.produced.back() == guesses[want.accepted.size()] && stop(want.produced.back());
            const bool eq = got == want.produced && rep.n_keep == (int) want.accepted.size() && hr == dr && rep.stop == g_stop;
            for (const std::string & k : {std::string(st.name), std::string(srcs[src])}) { by[k].first += eq; by[k].second += 1; }
            same += eq; ++cases; stops += g_stop; all_kept += n > 1 && rep.n_keep == n - 1; banned_n += !banned.empty();
            kept += (long) want.accepted.size(); guessed += n - 1;
            if (!eq && verbose) std::printf("  accept case %d (%s, %s, n %d): device keep %d out %d, host keep %zu out %zu\n", cases, st.name, srcs[src], n, rep.n_keep, rep.n_out, want.accepted.size(), want.produced.size());
            host_rng = hr;
            // the engine kept the anchor and n_keep guesses: the family's n-gram history and the position follow
            StepInfo s2; s2.seq = 0; s2.pos0 = pos; s2.n_tok = rep.n_keep + 1; s2.tokens = toks.data(); s2.undoable = true;
            (void) D->fam->before_step(s2);
            cached.insert(cached.end(), toks.begin(), toks.begin() + rep.n_keep + 1);
            pos += rep.n_keep + 1;
        }
        const bool ab = same == cases && cases > 0;
        ok &= ab;
        q4x::emu_check_logits = nullptr;
        std::printf("accept on the card vs src/sampler.cpp (same logits, same generator), %d checks (%d with the whole window):", cases, cases - made_n);
        for (auto & kv : by) std::printf(" %s %d/%d,", kv.first.c_str(), kv.second.first, kv.second.second);
        std::printf(" %ld of %ld guesses kept, %d checks kept all, %d ended by a guess, %d with banned tokens; tokens, kept count and generator state identical -> %s\n",
                    kept, guessed, all_kept, stops, banned_n, ab ? "ok" : "FAIL");
    }
    // ---- 6. a prompt read at once ----
    if (!std::getenv("Q4X_SKIP_F")) {
        std::ifstream probe(dir + "/tiny_pf.gguf");
        if (!probe) std::printf("prompt read at once: skipped (no %s/tiny_pf.gguf: make_tiny.py --pf)\n", dir.c_str());
        else if (!prefill_test(dir + "/tiny_pf.gguf")) ok = false;
    }
    // ---- 5. experts in RAM ----
    if (!std::getenv("Q4X_SKIP_E")) {
        std::ifstream probe(dir + "/tiny_q8x.gguf");
        if (!probe) { std::printf("experts in RAM: skipped (no %s/tiny_q8x.gguf: make_tiny.py --q8x)\n", dir.c_str()); }
        else if (!ram_experts_test(dir + "/tiny_q8x.gguf", steps, verbose)) ok = false;
    }
    std::printf("%s\n", ok ? "emu_test: all ok" : "emu_test: FAILED");
    return ok ? 0 : 1;
}
