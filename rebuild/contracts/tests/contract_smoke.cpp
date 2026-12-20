// Host-only smoke test of the contracts: a fake core on CPU memory, a toy family (embedding row -> tied output head),
// a greedy host sampler, and the call order the real core will use (describe, place, bind, before_step, capture and
// replay per width, accept, reset). It proves the headers are usable together; it computes nothing real.
// Build: see ../check.sh (g++ -std=c++17, no GPU, no ggml).
#include "tlm/core.h"
#include "tlm/draft.h"
#include "tlm/family.h"
#include "tlm/sampler.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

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

class FakeScratch : public Scratch {
public:
    std::vector<uint8_t> d, p;
    void* decode(int) override { return d.data(); }
    void* prompt() override { return p.data(); }
};

class FakeCore : public Core {
public:
    FakeGguf g; FakeTable t; HostBackend be; FakeGraphs gr{be}; FakePool pool; NoExperts ex; FakeScratch sc;
    StepArgs args; std::vector<int32_t> toks; std::vector<float> logits; StepIo sio;
    std::unique_ptr<ModelInfo> mi;
    const ModelInfo& info() const override { return *mi; }
    const TensorTable& tensors() const override { return t; }
    Backend& gpu() override { return be; }
    StreamH compute() override { return StreamH{&be}; }
    ContextPool& context() override { return pool; }
    ExpertTable& experts() override { return ex; }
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
};

class GreedyHost : public Sampler {
public:
    Status draw(StreamH, const float* lg, int rows, int vocab, int stride, const SamplerParams& p, const int32_t*, int, Draw* out, Candidates*) override {
        if (p.temperature > 0) return Status::no(Code::NotSupported, "greedy only here");
        for (int r = 0; r < rows; ++r) {
            int best = 0; for (int v = 1; v < vocab; ++v) if (lg[(size_t)r * stride + v] > lg[(size_t)r * stride + best]) best = v;
            out[r].token = best; out[r].p = 1.0f;
        }
        return Status::good();
    }
};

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
    SamplerParams sp; sp.temperature = 0;
    // three single-token steps and one window of 3: the width-1 graph is captured once and replayed
    const int32_t prompt[] = {1, 2, 3};
    for (int i = 0; i < 3; ++i) {
        core.args.n_tok = 1; core.args.pos0 = i; core.toks[0] = prompt[i];
        StepInfo si; si.n_tok = 1; si.pos0 = i; si.tokens = &prompt[i];
        assert(fam->before_step(si).ok());
        assert(core.gr.run(0, 1, core.compute(), [&] { return fam->record_decode(1, core.compute()); }, fam->capturable(1)).ok());
        Draw d; assert(sampler.draw(core.compute(), core.logits.data(), 1, V, V, sp, nullptr, 0, &d, nullptr).ok());
        assert(d.token == prompt[i]);
    }
    core.args.n_tok = 3; core.args.pos0 = 3; core.args.undo = 1; core.toks[0] = 4; core.toks[1] = 0; core.toks[2] = 2;
    assert(core.gr.run(0, 3, core.compute(), [&] { return fam->record_decode(3, core.compute()); }, fam->capturable(3)).ok());
    Draw d3[3]; assert(sampler.draw(core.compute(), core.logits.data(), 3, V, V, sp, nullptr, 0, d3, nullptr).ok());
    fam->accept(0, 3, 2);
    fam->reset(0);
    std::printf("contract smoke: ok (captures %d, picks %d %d %d, resets %d)\n", core.gr.captures, d3[0].token, d3[1].token,
                d3[2].token, static_cast<Toy*>(fam.get())->resets);
    return core.gr.captures == 2 ? 0 : 1;
}
