// Host-only smoke test of the contracts: a fake core on CPU memory, a toy family (embedding row -> tied output head),
// a greedy host sampler, and the call order the real core will use (describe, place, bind, before_step, capture and
// replay per width, accept, reset); v2 adds the device-side check loop (guess_into -> window -> keep_on_device ->
// accept_on_device, only the KeepReport read back), the trace hook, and the relay protocol with a CPU worker thread
// running a family's CpuLayers. It proves the headers are usable together; it computes nothing real.
// Build: see ../check.sh (g++ -std=c++17, no GPU, no ggml).
#include "tlm/core.h"
#include "tlm/draft.h"
#include "tlm/family.h"
#include "tlm/sampler.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <map>
#include <thread>

namespace tlm {

// ---- a GGUF header in memory ----
class FakeGguf : public GgufIndex {
public:
    std::map<std::string, int64_t> ints;
    std::map<std::string, std::string> strs;
    std::vector<GgufTensorInfo> ts;
    std::vector<std::string> ps{"toy.gguf"};
    KvType type_of(const std::string& k) const override { return ints.count(k) ? KvType::I64 : strs.count(k) ? KvType::Str : KvType::None; }
    bool get_int(const std::string& k, int64_t& o) const override { auto i = ints.find(k); if (i == ints.end()) return false; o = i->second; return true; }
    bool get_float(const std::string& k, double& o) const override { int64_t v; if (!get_int(k, v)) return false; o = (double)v; return true; }
    bool get_bool(const std::string&, bool&) const override { return false; }
    bool get_str(const std::string& k, std::string& o) const override { auto i = strs.find(k); if (i == strs.end()) return false; o = i->second; return true; }
    bool get_ints(const std::string&, std::vector<int64_t>&) const override { return false; }
    bool get_floats(const std::string&, std::vector<float>&) const override { return false; }
    bool get_strs(const std::string&, std::vector<std::string>&) const override { return false; }
    std::vector<std::string> keys() const override { return {}; }
    const std::vector<GgufTensorInfo>& tensors() const override { return ts; }
    const std::vector<std::string>& parts() const override { return ps; }
};

class FakeTable : public TensorTable {
public:
    std::vector<TensorDesc> v;
    const TensorDesc* find(const std::string& n) const override { for (auto& t : v) if (t.name == n) return &t; return nullptr; }
    size_t count() const override { return v.size(); }
    const TensorDesc& at(size_t i) const override { return v[i]; }
};

// ---- a "GPU" that is host memory; streams run work at once; a graph is the recorded function ----
class HostBackend : public Backend {
public:
    DeviceInfo di;
    HostBackend() { di.name = "host stand-in"; di.vendor = Vendor::Host; }
    const DeviceInfo& info() const override { return di; }
    Status alloc(MemKind, size_t b, void** o) override { *o = std::calloc(1, b ? b : 1); return *o ? Status::good() : Status::no(Code::OutOfMemory, "calloc"); }
    void free(MemKind, void* p) override { std::free(p); }
    void* device_alias(void* p) override { return p; }
    Status reserve(size_t b, Region& r) override { r.base = std::calloc(1, b); r.reserved = r.mapped = b; r.granule = 1; return Status::good(); }
    Status map(Region& r, size_t upto) override { return upto <= r.reserved ? Status::good() : Status::no(Code::OutOfMemory, "region"); }
    Status unmap(Region&, size_t) override { return Status::good(); }
    void release(Region& r) override { std::free(r.base); r = Region(); }
    Status stream(StreamH& s, bool) override { s.p = this; return Status::good(); }
    void destroy(StreamH) override {}
    Status copy(StreamH, void* d, const void* s, size_t b) override { std::memcpy(d, s, b); return Status::good(); }
    Status zero(StreamH, void* d, size_t b) override { std::memset(d, 0, b); return Status::good(); }
    Status event(EventH& e) override { e.p = this; return Status::good(); }
    Status record(EventH, StreamH) override { return Status::good(); }
    Status wait(StreamH, EventH) override { return Status::good(); }
    Status sync(StreamH) override { return Status::good(); }
    bool done(EventH) override { return true; }
    std::vector<std::function<Status()>> graphs;
    Status capture(StreamH, const std::function<Status()>& f, GraphH& g) override {
        graphs.push_back(f); g.p = (void*)(intptr_t)graphs.size(); return Status::good();
    }
    Status replay(GraphH g, StreamH) override { return graphs[(size_t)(intptr_t)g.p - 1](); }
    void destroy(GraphH) override {}
};

class FakeGraphs : public GraphCache {
public:
    HostBackend& b; std::map<std::pair<int, int>, GraphH> g; int captures = 0;
    explicit FakeGraphs(HostBackend& be) : b(be) {}
    Status run(int kind, int width, StreamH s, const std::function<Status()>& f, bool cap) override {
        if (!cap) return f();
        auto it = g.find({kind, width});
        if (it == g.end()) { GraphH h; Status st = b.capture(s, f, h); if (!st.ok()) return st; ++captures; it = g.emplace(std::make_pair(kind, width), h).first; }
        return b.replay(it->second, s);
    }
    void drop_all() override { g.clear(); }
};

class FakePool : public ContextPool {
public:
    std::vector<CacheSpec> specs; std::vector<std::vector<uint8_t>> mem;   // one conversation
    int find(int l, int p, int part) const override { for (size_t i = 0; i < specs.size(); ++i) if (specs[i].layer == l && specs[i].pass == p && specs[i].part == part) return (int)i; return -1; }
    CacheView view(int c, int) const override {
        CacheView v; v.base = (void*)mem[(size_t)c].data(); v.row_bytes = specs[(size_t)c].row_bytes;
        v.rows_reserved = v.rows_mapped = specs[(size_t)c].rows; return v;
    }
    int n_seq() const override { return 1; }
};

class NoExperts : public ExpertTable {
public:
    int n_layers() const override { return 0; }
    const ExpertBank* layer(int) const override { return nullptr; }
    void set_cpu_recipe(int, const CpuExpertRecipe&) override {}
};

// every layer on the card except what a test sets
class FakeCpu : public CpuWork {
public:
    std::vector<LayerHome> h{LayerHome::Gpu};
    CpuLayers* layers = nullptr;
    const std::vector<LayerHome>& homes() const override { return h; }
    RelayBox* layers_box(int, int*) override { return nullptr; }
    RelayBox* attn_box(int, int) override { return nullptr; }
    Status set_attn_recipe(const CpuAttnRecipe&) override { return Status::good(); }
    Status set_layers(CpuLayers* l) override { layers = l; return Status::good(); }
    int threads() const override { return 1; }
};

class FakeScratch : public Scratch {
public:
    std::vector<uint8_t> d, p;
    void* decode(int) override { return d.data(); }
    void* prompt() override { return p.data(); }
};

class FakeCore : public Core {
public:
    FakeGguf g; FakeTable t; HostBackend be; FakeGraphs gr{be}; FakePool pool; NoExperts ex; FakeScratch sc; FakeCpu cw;
    KeepReport keep;
    StepArgs args; std::vector<int32_t> toks; std::vector<float> logits; StepIo sio;
    std::unique_ptr<ModelInfo> mi;
    const ModelInfo& info() const override { return *mi; }
    const TensorTable& tensors() const override { return t; }
    Backend& gpu() override { return be; }
    StreamH compute() override { return StreamH{&be}; }
    ContextPool& context() override { return pool; }
    ExpertTable& experts() override { return ex; }
    CpuWork& cpu() override { return cw; }
    Scratch& scratch() override { return sc; }
    const StepIo& io() override { return sio; }
    GraphCache& graphs() override { return gr; }
    Status upload(const void* h, size_t b, void** d) override { Status s = be.alloc(MemKind::Device, b, d); if (s.ok()) std::memcpy(*d, h, b); return s; }
};

// ---- the toy family: logits[v] = dot(embd[token], embd[v]) for each row; a "cache" row records each token ----
class Toy : public Family {
public:
    int E = 0, V = 0; const float* embd = nullptr; const StepIo* io = nullptr; CacheView kv; int resets = 0;
    const char* name() const override { return "toy"; }
    Status describe(const ModelInfo& m, FamilyNeeds& n) override {
        E = (int)m.num("embedding_length", 0); V = (int)m.num("vocab_size", 0);
        if (E <= 0 || V <= 0) return Status::no(Code::BadFile, "toy: sizes");
        CacheSpec c; c.kind = CacheSpec::Rows; c.layer = 0; c.row_bytes = sizeof(int32_t); c.rows = 64; c.type = T_F32;
        n.caches.push_back(c); n.max_window = 4; n.n_vocab = V;
        for (int w = 1; w <= n.max_window; ++w) n.scratch_decode[w] = (size_t)w * E * sizeof(float);
        return Status::good();
    }
    Role role_of(const std::string& nm) const override { return nm == "token_embd.weight" ? Role::Embedding : Role::Other; }
    Status bind(Core& c) override {
        const TensorDesc* t = c.tensors().find("token_embd.weight");
        if (!t || t->type != T_F32) return Status::no(Code::NotSupported, "toy: F32 embedding only");
        embd = (const float*)t->dev; io = &c.io(); kv = c.context().view(c.context().find(0, 0, 0), 0);
        return Status::good();
    }
    // "kernels": they read StepArgs at run time, never values baked in at record time, so the replay stays right
    Status record_decode(int width, StreamH) override {
        const StepIo* p = io; const float* e = embd; int EE = E, VV = V; CacheView k = kv;
        (void)width;
        // the recorded work reads n_tok and pos0 from StepArgs when it runs
        return run_rows(p, e, EE, VV, k);
    }
    static Status run_rows(const StepIo* p, const float* e, int EE, int VV, CacheView k) {
        for (int r = 0; r < p->args->n_tok; ++r) {
            const int32_t t = p->tokens[r];
            ((int32_t*)k.base)[p->args->pos0 + r] = t;
            for (int v = 0; v < VV; ++v) {
                float s = 0; for (int i = 0; i < EE; ++i) s += e[(size_t)t * EE + i] * e[(size_t)v * EE + i];
                p->logits[(size_t)r * p->vocab_stride + v] = s;
            }
        }
        return Status::good();
    }
    void reset(int) override { ++resets; }
    void accept(int, int, int) override {}
    int dev_accepts = 0;
    Status accept_on_device(int, StreamH) override { dev_accepts += io->keep->n_keep >= 0; return Status::good(); }
    void trace_points(std::vector<TracePoint>& out) const override { out = {{"result_output", -1, V}}; }
    Status record_decode_traced(int width, StreamH s, float* dst, const size_t* off) override {
        Status st = record_decode(width, s);
        if (st.ok()) std::memcpy((char*)dst + off[0], io->logits, sizeof(float) * (size_t)V * io->args->n_tok);
        return st;
    }
};

// a "device" drafter: guesses anchor+1, anchor+2, ... (mod V), written straight into StepIo, as an MTP block would
class ToyDrafter : public Drafter {
public:
    int V = 0;
    int max_guess() const override { return 3; }
    Status guess(int, int32_t, int64_t, int, Mt19937State*, DraftOut&) override { return Status::no(Code::NotSupported, "device only"); }
    bool on_device() const override { return true; }
    Status guess_into(const StepIo& io, int max_n, StreamH) override {
        for (int i = 1; i <= max_n; ++i) { io.tokens[i] = (io.tokens[0] + i) % V; io.draft_p[i - 1] = 0.5f; }
        io.args->n_guess = max_n; io.args->n_tok = max_n + 1;
        return Status::good();
    }
    void forget(int, int64_t) override {}
};

// a family's CPU layers: doubles the hidden state (stands in for engine/cpu blocks)
class ToyCpuLayers : public CpuLayers {
public:
    bool can_run(int) const override { return true; }
    int width() const override { return 4; }
    Status bind_host(const TensorTable&, const ContextPool&, const std::vector<LayerHome>&) override { return Status::good(); }
    Status run(int lo, int hi, int, int64_t, int n_tok, float* x, int, int) override {
        for (int l = lo; l < hi; ++l) for (int i = 0; i < width() * n_tok; ++i) x[i] *= 2.0f;
        return Status::good();
    }
    void accept(int, int, int) override {}
    void reset(int) override {}
};

class GreedyHost : public Sampler {
public:
    Status seed(StreamH, uint32_t) override { return Status::good(); }
    Status rng_from_host(StreamH, const Mt19937State&) override { return Status::good(); }
    Status rng_to_host(StreamH, Mt19937State&) override { return Status::good(); }
    Status pick(StreamH, const float* lg, int rows, int vocab, int stride, const PickRules& p, const PickInput&, Picked* out, Kept*) override {
        if (p.temperature > 0) return Status::no(Code::NotSupported, "greedy only here");
        for (int r = 0; r < rows; ++r) {
            int best = 0; for (int v = 1; v < vocab; ++v) if (lg[(size_t)r * stride + v] > lg[(size_t)r * stride + best]) best = v;
            out[r].token = best; out[r].p = 1.0f;
        }
        return Status::good();
    }
    // host stand-in of the accept step on the card: greedy picks, compare with the guesses, the report, the next anchor
    Status keep_on_device(StreamH, const StepIo& io, int, const PickRules& p, const PickInput&) override {
        if (p.temperature > 0) return Status::no(Code::NotSupported, "greedy only here");
        const int ng = io.args->n_guess;
        KeepReport& k = *io.keep;
        int keep = 0;
        for (int r = 0; r <= ng; ++r) {
            int best = 0; const float* lg = io.logits + (size_t)r * io.vocab_stride;
            for (int v = 1; v < io.vocab_stride; ++v) if (lg[v] > lg[best]) best = v;
            k.tokens[r] = best;
            if (r == ng || io.tokens[r + 1] != best) { keep = r; break; }
        }
        k.n_keep = keep; k.n_out = keep + 1; k.stop = 0; ++k.serial;
        io.tokens[0] = k.tokens[keep];
        io.args->pos0 += k.n_out;
        return Status::good();
    }
};

// the relay protocol on the host: a "GPU" thread posts, a CPU worker answers (std::atomic stands in for the fences)
static bool relay_roundtrip(CpuLayers& cl) {
    const int W = cl.width(), T = 2;
    std::vector<uint8_t> mem(rl_size(W, W, T));
    RelayBox* b = new (mem.data()) RelayBox();
    b->kind = RELAY_LAYERS; b->layer_lo = 1; b->layer_hi = 3; b->in_width = b->out_width = W; b->max_tok = T;
    float* in = (float*)(mem.data() + rl_in_off());
    float* out = (float*)(mem.data() + rl_out_off(W, T));
    std::atomic<bool> stop{false};
    std::thread worker([&] {
        while (!stop.load()) {
            const uint32_t p = b->posted;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (p == b->done) { std::this_thread::yield(); continue; }
            std::memcpy(out, in, sizeof(float) * W * b->n_tok);
            cl.run(b->layer_lo, b->layer_hi, b->seq, b->pos0, b->n_tok, out, 0, 1);
            std::atomic_thread_fence(std::memory_order_release);
            b->done = p;
        }
    });
    bool good = true;
    for (int step = 1; step <= 3; ++step) {
        for (int i = 0; i < W * T; ++i) in[i] = (float)(i + step);
        b->n_tok = T; b->pos0 = step;
        std::atomic_thread_fence(std::memory_order_release);
        b->posted = (uint32_t)step;
        long spins = 0;
        while (b->done != (uint32_t)step && ++spins < 2000000000L) std::this_thread::yield();
        if (b->done != (uint32_t)step) { b->failed = 1; good = false; break; }
        std::atomic_thread_fence(std::memory_order_acquire);
        for (int i = 0; i < W * T; ++i) good = good && out[i] == 4.0f * (float)(i + step);   // two layers, each x2
    }
    stop = true;
    worker.join();
    return good;
}

static std::map<std::string, FamilyMaker>& reg() { static std::map<std::string, FamilyMaker> r; return r; }
void register_family(const char* a, FamilyMaker m) { reg()[a] = m; }
std::unique_ptr<Family> make_family(const std::string& a) { auto i = reg().find(a); return i == reg().end() ? nullptr : i->second(); }

} // namespace tlm

int main() {
    using namespace tlm;
    register_family("toy", [] { return std::unique_ptr<Family>(new Toy); });

    FakeCore core;
    const int E = 4, V = 5;
    core.g.strs["general.architecture"] = "toy";
    core.g.ints["toy.embedding_length"] = E;
    core.g.ints["toy.vocab_size"] = V;
    core.mi.reset(new ModelInfo(core.g));

    std::unique_ptr<Family> fam = make_family(core.info().arch());
    assert(fam);
    FamilyNeeds needs;
    Status st = fam->describe(core.info(), needs);
    assert(st.ok());

    // "placement": the embedding in VRAM (host stand-in); one-hot-ish rows so token t predicts itself
    static float table[V * E];
    for (int v = 0; v < V; ++v) for (int i = 0; i < E; ++i) table[v * E + i] = (v % E == i) ? 1.0f + v : 0.0f;
    TensorDesc td; td.name = "token_embd.weight"; td.ne[0] = E; td.ne[1] = V; td.n_dims = 2; td.type = td.file_type = T_F32;
    td.nb[1] = E * sizeof(float); td.bytes = sizeof table; td.home = Home::Vram; td.device = 0; td.dev = table;
    td.role = fam->role_of(td.name);
    core.t.v.push_back(td);
    for (const CacheSpec& c : needs.caches) { core.pool.specs.push_back(c); core.pool.mem.emplace_back(c.row_bytes * (size_t)c.rows); }
    core.sc.d.resize(needs.scratch_decode[needs.max_window]);
    core.toks.resize(kWidestWindow); core.logits.resize((size_t)V * needs.max_window);
    core.sio.args = &core.args; core.sio.tokens = core.toks.data(); core.sio.logits = core.logits.data();
    core.sio.vocab_stride = V; core.sio.logit_rows = needs.max_window;

    st = fam->bind(core);
    assert(st.ok());

    GreedyHost sampler;
    PickRules sp; sp.temperature = 0;
    const PickInput pin;
    // three single-token steps and one window of 3: the width-1 graph is captured once and replayed
    const int32_t prompt[] = {1, 2, 3};
    for (int i = 0; i < 3; ++i) {
        core.args.n_tok = 1; core.args.pos0 = i; core.toks[0] = prompt[i];
        StepInfo si; si.n_tok = 1; si.pos0 = i; si.tokens = &prompt[i];
        assert(fam->before_step(si).ok());
        assert(core.gr.run(0, 1, core.compute(), [&] { return fam->record_decode(1, core.compute()); }, fam->capturable(1)).ok());
        Picked d; assert(sampler.pick(core.compute(), core.logits.data(), 1, V, V, sp, pin, &d, nullptr).ok());
        assert(d.token == prompt[i]);
    }
    core.args.n_tok = 3; core.args.pos0 = 3; core.args.undo = 1; core.toks[0] = 4; core.toks[1] = 0; core.toks[2] = 2;
    assert(core.gr.run(0, 3, core.compute(), [&] { return fam->record_decode(3, core.compute()); }, fam->capturable(3)).ok());
    Picked d3[3]; assert(sampler.pick(core.compute(), core.logits.data(), 3, V, V, sp, pin, d3, nullptr).ok());
    fam->accept(0, 3, 2);
    fam->reset(0);
    // ---- v2: the check loop on the "device": draft -> window -> accept step -> family accept; host reads the report ----
    Toy* toy = static_cast<Toy*>(fam.get());
    ToyDrafter dr; dr.V = V;
    std::vector<float> dp(kWidestWindow);
    core.sio.draft_p = dp.data(); core.sio.keep = &core.keep; core.sio.keep_host = &core.keep;
    core.args.pos0 = 6; core.args.undo = 1; core.toks[0] = 1;
    int emitted = 0;
    for (int check = 0; check < 2; ++check) {
        const int64_t pos_before = core.args.pos0;
        assert(dr.guess_into(core.sio, 3, core.compute()).ok());
        const int w = core.args.n_tok;
        assert(core.gr.run(1, w, core.compute(), [&, w] { return fam->record_decode(w, core.compute()); }, fam->capturable(w)).ok());
        assert(sampler.keep_on_device(core.compute(), core.sio, w, sp, pin).ok());
        assert(fam->accept_on_device(w, core.compute()).ok());
        const KeepReport& k = *core.sio.keep_host;      // the only thing the host reads
        // toy logits: token t predicts itself, so guesses t+1.. are refused: keep 0, emit the anchor's own pick
        assert(k.n_keep == 0 && k.n_out == 1 && k.tokens[0] == core.toks[0] && core.args.pos0 == pos_before + 1);
        emitted += k.n_out;
    }
    // ---- v2: the trace hook (never captured) ----
    std::vector<TracePoint> pts; fam->trace_points(pts);
    std::vector<float> tbuf((size_t)V * kWidestWindow); size_t off0 = 0;
    core.args.n_tok = 1; core.toks[0] = 3;
    const int caps_before = core.gr.captures;
    assert(fam->record_decode_traced(1, core.compute(), tbuf.data(), &off0).ok());
    assert(pts.size() == 1 && core.gr.captures == caps_before && tbuf[3] == core.logits[3]);
    // ---- v2: whole layers on the CPU through a relay box ----
    ToyCpuLayers cl;
    assert(core.cw.set_layers(&cl).ok());
    const bool relay_ok = relay_roundtrip(cl);
    // ---- check P / G line formats (CHECK_LINES.md) ----
    {
        TensorDesc t; t.name = "blk.3.ffn_up_exps.weight"; t.home = Home::Split; t.device = 0; t.file_type = T_Q4_K;
        t.type = T_Q4_K; t.bytes = 150994944;
        assert(placement_line(t) == "home tensor blk.3.ffn_up_exps.weight split device 0 pinned 0 layout file file_type 12 type 12 bytes 150994944");
        assert(placement_experts_line(t, 0, 95, Home::Vram) == "home experts blk.3.ffn_up_exps.weight 0-95 vram");
        assert(std::string(graph_kind_name(kGraphDecode)) == "decode");
    }
    std::printf("contract smoke: ok (captures %d, picks %d %d %d, resets %d, device checks emitted %d, device accepts %d, "
                "trace points %zu, relay %s)\n", core.gr.captures, d3[0].token, d3[1].token, d3[2].token, toy->resets, emitted,
                toy->dev_accepts, pts.size(), relay_ok ? "ok" : "FAILED");
    return core.gr.captures == 3 && relay_ok && toy->dev_accepts == 2 ? 0 : 1;
}
