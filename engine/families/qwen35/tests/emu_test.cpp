// The qwen35 family on the host emulator: a fake core (host memory for "VRAM", work run at once) loads a tiny GGUF
// with the engine's own reader, asks the registry for the file's architecture, and runs make_tiny.py's scenario through
// the Family calls the real core makes (describe, bind, before_step, record_decode[_traced], accept). Checks:
//   1. free-running parity: every trace point and the logits of every token, widths 1-16, against the numpy references
//      (engine-shaped and model); the tight per-point check is make_tiny.py --forced on Q35_DUMP / Q35_DUMP_STATE
//   2. widths don't change numbers: the kept tokens of every window, recomputed one token at a time, give bit-identical
//      logits (the conversation state carried through checks and accepts)
//   3. standalone mode (what TIERLM_ENGINE=2 would use): own working memory, step() / accept(): the same logits bit for
//      bit as the family run
// usage: emu_test DIR  (DIR from make_tiny.py: tiny.gguf, scenario.txt, expect_*.bin)
#include "../q35.h"
#include "tlm/family.h"
#include "core/registry.h"
#include "core/gguf.h"
#include "core/tensor_table.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace tlm { namespace q35 {
extern int qwen35_family_linked;
const Model * qwen35_bound_model(const Family * f);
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
    if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * 4);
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
        // "placement": every tensor on the card (the file's mapping)
        const auto & ts = core.g->tensors();
        for (size_t i = 0; i < ts.size(); ++i) {
            TensorDesc d;
            d.name = ts[i].name; d.n_dims = ts[i].n_dims;
            for (int k = 0; k < 4; ++k) d.ne[k] = ts[i].ne[k];
            d.file_type = d.type = (Type) ts[i].type;
            const TypeInfo ti = qtype_info(ts[i].type);
            d.nb[0] = (size_t) ti.bytes; d.nb[1] = (size_t) row_bytes(ts[i].type, d.ne[0]); d.nb[2] = d.nb[1] * d.ne[1]; d.nb[3] = d.nb[2] * d.ne[2];
            d.bytes = ts[i].bytes;
            d.home = Home::Vram; d.device = 0; d.dev = (void *) core.g->tensor_data(i);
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

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: emu_test DIR\n"); return 2; }
    (void) tlm::q35::qwen35_family_linked;
    const std::string dir = argv[1];
    const bool verbose = std::getenv("Q35_VERBOSE") != nullptr;
    std::vector<StepDef> steps;
    {
        std::ifstream f(dir + "/scenario.txt");
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            StepDef s; ss >> s.pos0 >> s.undo >> s.keep;
            int t; while (ss >> t) s.toks.push_back(t);
            if (!s.toks.empty()) steps.push_back(s);
        }
    }
    const std::vector<float> ex_eng = read_f32(dir + "/expect_engine.bin"), ex_mod = read_f32(dir + "/expect_model.bin");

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
    bool ok_roles = false;
    std::printf("family %s (%s): %d trace points (final listed: %s), vocab %d, %zu steps\n", A.fam->name(), A.core.mi->arch().c_str(), NP,
                has_final ? "yes" : "NO", V, steps.size());

    // ---- 0. placement roles (the family's oddities over the core's name rules; make_tiny's layers: 0-2 DeltaNet, 3 attention, 4 MTP) ----
    {
        struct { const char * name; Role want; } cases[] = {
            {"blk.0.attn_qkv.weight", Role::Recurrent}, {"blk.1.attn_qkv_gate.weight", Role::Recurrent}, {"blk.0.attn_norm.weight", Role::Other},
            {"blk.3.attn_q.weight", Role::Other}, {"blk.4.attn_q.weight", Role::Draft}, {"blk.4.nextn.eh_proj.weight", Role::Draft},
            {"blk.2.ffn_gate_inp_shexp.weight", Role::SharedExpert}, {"token_embd.weight", Role::Other}};
        int good = 0, all = 0;
        for (auto & c : cases) { ++all; good += A.fam->role_of(c.name) == c.want; }
        ok_roles = good == all;
        std::printf("placement roles (role_of over the core's name rules): %d/%d as expected -> %s\n", good, all, ok_roles ? "ok" : "FAIL");
    }

    // ---- 1. free-running parity against the references, every token of every window ----
    std::map<std::string, double> worst_eng, worst_mod;
    std::map<int, double> worst_w;
    std::vector<std::vector<float>> kept_logits;
    std::vector<float> A_logits, A_final;
    size_t r = 0;
    std::FILE * dump = std::getenv("Q35_DUMP") ? std::fopen(std::getenv("Q35_DUMP"), "wb") : nullptr;
    std::FILE * sdump = std::getenv("Q35_DUMP_STATE") ? std::fopen(std::getenv("Q35_DUMP_STATE"), "wb") : nullptr;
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
                const std::string kind = tp[(size_t) p].name;
                worst_eng[kind] = std::fmax(worst_eng[kind], rel(got, we + (size_t) p * E, E));
                worst_mod[kind] = std::fmax(worst_mod[kind], rel(got, wm + (size_t) p * E, E));
                if (verbose && rel(got, we + (size_t) p * E, E) > 2e-3)
                    std::printf("  token %zu (pos %d, width %d) %s-%d: %.2e\n", r, s.pos0 + c, n, kind.c_str(), tp[(size_t) p].layer, rel(got, we + (size_t) p * E, E));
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
            const float * fin = trace.data() + (size_t) (NP - 1) * kWidestWindow * E + (size_t) c * E;
            A_final.insert(A_final.end(), fin, fin + E);
            A_logits.insert(A_logits.end(), lg, lg + V);
        }
        if (s.undo) A.fam->accept(0, n, s.keep);
    }
    if (dump) std::fclose(dump);
    if (sdump) std::fclose(sdump);
    bool ok = has_final && ok_roles;
    // Free running, an 8-bit rounding flip (some value of every token sits within float rounding of a .5 boundary)
    // compounds through the stream and the recurrent state, and can swap a near-tied expert pick; so only a loose bar
    // here, and only against the engine-shaped reference: the model reference (exact activations) drifts further and on
    // the MoE models picks other experts after a few tokens (reported, not gated). The tight per-point check is
    // make_tiny.py --forced (the Makefile's test target).
    const double tol = 1e-1;
    std::printf("free-running parity, worst relative difference (max |got - want| / max |want|) over %zu tokens:\n", r);
    std::printf("  %-10s %-14s %-14s\n", "point", "engine-shaped", "model (reported)");
    for (auto & kv : worst_eng) {
        const bool gated = kv.first == "logits";
        const bool good = !gated || kv.second < tol;
        ok &= good;
        std::printf("  %-10s %-14.2e %-14.2e %s\n", kv.first.c_str(), kv.second, worst_mod[kv.first], gated ? (good ? "ok" : "FAIL") : "(reported)");
    }
    std::printf("  logits by window width (engine-shaped):");
    for (auto & kv : worst_w) std::printf(" w%d %.1e", kv.first, kv.second);
    std::printf("\n");

    // ---- 2. widths don't change numbers: the kept tokens one at a time, untraced ----
    {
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
        std::printf("widths 2-16 against one token at a time (kept tokens, state carried through checks and accepts): %zu/%zu bit-identical", same, total);
        if (!bit) std::printf(" (worst %.2e)", worst_b);
        std::printf(" -> %s\n", bit ? "ok" : "FAIL");
    }
    // ---- 3. standalone mode: own working memory, step() / accept(): the same logits as the family run ----
    {
        Run C;
        if (!C.open(dir + "/tiny.gguf")) return 1;
        q35::Model m = *q35::qwen35_bound_model(C.fam.get());
        q35::Options o;
        o.want_hidden = true;                           // (the MTP block's input: must be the "final" trace point)
        std::string why;
        std::unique_ptr<q35::Engine> eng(q35::Engine::create(m, o, why));
        if (!eng) { std::printf("standalone create: %s\n", why.c_str()); return 1; }
        std::vector<float> lg((size_t) kWidestWindow * V), hid((size_t) kWidestWindow * E);
        size_t rr = 0, eq = 0, all = 0, heq = 0;
        for (const StepDef & s : steps) {
            const int n = (int) s.toks.size();
            if (eng->step(n, s.pos0, s.toks.data(), nullptr, s.undo != 0, lg.data(), hid.data())) { std::printf("standalone step: %s\n", eng->error().c_str()); return 1; }
            for (int c = 0; c < n; ++c, ++rr) {
                ++all;
                eq += std::memcmp(lg.data() + (size_t) c * V, A_logits.data() + rr * (size_t) V, (size_t) V * 4) == 0;
                heq += std::memcmp(hid.data() + (size_t) c * E, A_final.data() + rr * (size_t) E, (size_t) E * 4) == 0;
            }
            if (s.undo && eng->accept(s.keep)) { std::printf("standalone accept: %s\n", eng->error().c_str()); return 1; }
        }
        const bool sb = eq == all && heq == all;
        ok &= sb;
        std::printf("standalone mode (step/accept, own memory) against the family run: %zu/%zu logits rows, %zu/%zu hidden rows (= final) "
                    "bit-identical -> %s\n", eq, all, heq, all, sb ? "ok" : "FAIL");
        if (std::getenv("TIERLM_GRAPH_HASH")) for (auto & g : eng->graph_lines()) std::printf("%s\n", q35::graph_line_text(g).c_str());
    }
    std::printf("%s\n", ok ? "emu_test: all ok" : "emu_test: FAILED");
    return ok ? 0 : 1;
}
