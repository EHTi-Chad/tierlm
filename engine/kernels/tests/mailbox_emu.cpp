// The RAM-expert mailbox end to end in host emulation: a fake MoE layer (16 experts, 4 picks, a gated shared expert,
// 2 hyper-connection copies) whose experts live partly "in RAM", served by the real CPU worker thread (engine/cpu)
// while the emulated card runs k_mbx_post, experts.cuh's VRAM picks and k_mbx_combine (mailbox.cuh), with the homes
// kept by engine/core/expert_home (slot_of, slot scales, mailbox, live moves) on a host-memory Backend.
//
//   exact   weights, inputs and scales chosen so every expert's output is exact in float on both sides (powers of two,
//           integer dots under 2^24, gate products >= 32 so silu(g) == g): split == all-on-card (experts.cuh alone)
//           == float reference, bit for bit, for windows 1..16, placements none/some/all in RAM, CPU levels best and
//           scalar, hot-only (RAM picks dropped), and again after live moves between replies
//   random  Q8_0 gate/up, Q4_0 down, random scales: no RAM pick -> the combine == experts.cuh's own (bit for bit);
//           split vs all-on-card and vs a float reference within the 8-bit roundings; repeat runs bit-identical; a
//           token's numbers the same in every window width 1..16 (and with nmax 16)
//   protocol  windows with no RAM pick post nothing; a worker that never answers -> the combine times out, sets
//           `failed`, end() false, the next step fine; cancel() -> the combine returns at once; plan()/apply() refusals
//
//   mailbox_emu [--quick]
#define TLM_HOST_EMU 1
#include "../experts.cuh"
#include "../mailbox.cuh"
#include "../../core/expert_home.h"
#include "../../cpu/cpu.h"
#include "../../cpu/worker.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace tlm;
using clk = std::chrono::steady_clock;

static int g_fail = 0, g_pass = 0;
static bool g_quick = false;
static void check(const char* what, bool ok, const char* fmt = "", double v = 0) {
    ok ? ++g_pass : ++g_fail;
    printf("  %-72s %s", what, ok ? "ok" : "FAIL");
    if (*fmt) { printf("  "); printf(fmt, v); }
    printf("\n");
    fflush(stdout);
}
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
static_assert(MBX_ST_INTS == kMbxStateInts, "expert_home's state size matches the kernels'");

// ---- a Backend on host memory (the emulated card reads host memory) ------------------------------------------------
class HostBackend : public Backend {
public:
    DeviceInfo di;
    HostBackend() { di.vendor = Vendor::Host; di.host_mapped_poll = true; }
    const DeviceInfo& info() const override { return di; }
    Status alloc(MemKind, size_t bytes, void** out) override {
        *out = aligned_alloc(256, (bytes + 255) & ~(size_t) 255);
        if (!*out) return Status::no(Code::OutOfMemory, "host");
        std::memset(*out, 0xcd, bytes);                                // garbage, as fresh device memory
        return Status::good();
    }
    void free(MemKind, void* p) override { ::free(p); }
    void* device_alias(void* p) override { return p; }
    Status reserve(size_t, Region&) override { return Status::no(Code::NotSupported, "-"); }
    Status map(Region&, size_t) override { return Status::good(); }
    Status unmap(Region&, size_t) override { return Status::good(); }
    void release(Region&) override {}
    Status stream(StreamH&, bool) override { return Status::good(); }
    void destroy(StreamH) override {}
    Status copy(StreamH, void* d, const void* s, size_t n) override { std::memcpy(d, s, n); ++copies; bytes += n; return Status::good(); }
    Status zero(StreamH, void* d, size_t n) override { std::memset(d, 0, n); return Status::good(); }
    Status event(EventH&) override { return Status::good(); }
    Status record(EventH, StreamH) override { return Status::good(); }
    Status wait(StreamH, EventH) override { return Status::good(); }
    Status sync(StreamH) override { return Status::good(); }
    bool done(EventH) override { return true; }
    Status capture(StreamH, const std::function<Status()>& f, GraphH&) override { return f(); }
    Status replay(GraphH, StreamH) override { return Status::good(); }
    void destroy(GraphH) override {}
    int64_t copies = 0, bytes = 0;
};

// ---- the fake layer ---------------------------------------------------------------------------------------------------
constexpr int E = 128, F = 64, NE = 16, TOPK = 4, HC = 2, NMAX = kWinMax;

struct Model {
    int tg = T_Q8_0, td = T_Q8_0;              // gate/up type, down type
    size_t g_rb = 0, g_eb = 0, d_rb = 0, d_eb = 0;
    std::vector<uint8_t> gate, up, down;       // every expert, file layout (the RAM copy)
    std::vector<uint8_t> shg, shu, shd;        // the shared expert
    std::vector<float> sc_g, sc_u, sc_d;       // per expert
    void size() {
        g_rb = (size_t) row_bytes(tg, E); g_eb = g_rb * F;
        d_rb = (size_t) row_bytes(td, F); d_eb = d_rb * E;
        gate.assign(g_eb * NE, 0); up.assign(g_eb * NE, 0); down.assign(d_eb * NE, 0);
        shg.assign(g_eb, 0); shu.assign(g_eb, 0); shd.assign(d_eb, 0);
        sc_g.assign(NE, 1.0f); sc_u.assign(NE, 1.0f); sc_d.assign(NE, 1.0f);
    }
    float wq(int t, const uint8_t* row, int i) const { return deq(t, row + (size_t) (i / 32) * qtype_info(t).bytes, i % 32); }
};

static void put_q8(uint8_t* blk, float d, const int8_t* q) {
    const uint16_t h = cpu::f32_to_f16(d);
    blk[0] = (uint8_t) h; blk[1] = (uint8_t) (h >> 8);
    std::memcpy(blk + 2, q, 32);
}
static void put_q4(uint8_t* blk, float d, const int* q) {               // q in 0..15
    const uint16_t h = cpu::f32_to_f16(d);
    blk[0] = (uint8_t) h; blk[1] = (uint8_t) (h >> 8);
    for (int i = 0; i < 16; ++i) blk[2 + i] = (uint8_t) (q[i] | (q[i + 16] << 4));
}

// Exact model (see the top): x has a marker 127 at 0 and a_t (1 or 2) at p_t in 1..31, zero elsewhere.
//   gate rows: G_e (32 or 64) at 1..31 -> g = G_e a_t;  up rows: c_r,p (|c| <= 127, 127 in every 32-row block of every
//   column) -> u = a_t c;  act = G a^2 sg su c (block scale a power of two, codes c);  down: codes in -7..7, d = 1/4.
static Model exact_model(std::mt19937& rng) {
    Model m; m.size();
    std::uniform_int_distribution<int> c127(-126, 126), c7(-7, 7), coin(0, 1), pick3(0, 2);
    auto gate_mat = [&](uint8_t* w, int G) {
        for (int r = 0; r < F; ++r)
            for (int b = 0; b < E / 32; ++b) {
                int8_t q[32] = {};
                if (b == 0) for (int i = 1; i < 32; ++i) q[i] = (int8_t) G;
                put_q8(w + r * m.g_rb + b * 34, 1.0f, q);
            }
    };
    auto up_mat = [&](uint8_t* w) {
        std::vector<int8_t> c((size_t) F * 32, 0);
        for (int r = 0; r < F; ++r) for (int i = 1; i < 32; ++i) c[r * 32 + i] = (int8_t) c127(rng);
        for (int rb = 0; rb < F / 32; ++rb)
            for (int i = 1; i < 32; ++i) { const int r = rb * 32 + (int) (rng() % 32); c[r * 32 + i] = (int8_t) (coin(rng) ? 127 : -127); }
        for (int r = 0; r < F; ++r)
            for (int b = 0; b < E / 32; ++b) {
                int8_t q[32] = {};
                if (b == 0) std::memcpy(q, &c[r * 32], 32);
                put_q8(w + r * m.g_rb + b * 34, 1.0f, q);
            }
    };
    auto down_mat = [&](uint8_t* w) {
        for (int r = 0; r < E; ++r)
            for (int b = 0; b < F / 32; ++b) {
                int8_t q[32];
                for (int i = 0; i < 32; ++i) q[i] = (int8_t) c7(rng);
                put_q8(w + r * m.d_rb + b * 34, 0.25f, q);
            }
    };
    const float pw[3] = {0.5f, 1.0f, 2.0f};
    for (int e = 0; e < NE; ++e) {
        gate_mat(m.gate.data() + e * m.g_eb, coin(rng) ? 32 : 64);
        up_mat(m.up.data() + e * m.g_eb);
        down_mat(m.down.data() + e * m.d_eb);
        m.sc_g[e] = coin(rng) ? 1.0f : 2.0f; m.sc_u[e] = pw[pick3(rng)]; m.sc_d[e] = pw[pick3(rng)];
    }
    gate_mat(m.shg.data(), 32); up_mat(m.shu.data()); down_mat(m.shd.data());
    return m;
}

static Model random_model(std::mt19937& rng) {
    Model m; m.td = T_Q4_0; m.size();
    std::uniform_int_distribution<int> c127(-127, 127), c15(0, 15);
    std::uniform_real_distribution<float> ud(0.004f, 0.02f), us(0.5f, 2.0f);
    auto q8m = [&](uint8_t* w, int rows, int n) {
        for (int r = 0; r < rows; ++r) for (int b = 0; b < n / 32; ++b) {
            int8_t q[32]; for (int i = 0; i < 32; ++i) q[i] = (int8_t) c127(rng);
            put_q8(w + (size_t) r * row_bytes(T_Q8_0, n) + b * 34, ud(rng), q);
        }
    };
    auto q4m = [&](uint8_t* w, int rows, int n) {
        for (int r = 0; r < rows; ++r) for (int b = 0; b < n / 32; ++b) {
            int q[32]; for (int i = 0; i < 32; ++i) q[i] = c15(rng);
            put_q4(w + (size_t) r * row_bytes(T_Q4_0, n) + b * 18, 4 * ud(rng), q);
        }
    };
    for (int e = 0; e < NE; ++e) {
        q8m(m.gate.data() + e * m.g_eb, F, E); q8m(m.up.data() + e * m.g_eb, F, E); q4m(m.down.data() + e * m.d_eb, E, F);
        m.sc_g[e] = us(rng); m.sc_u[e] = us(rng); m.sc_d[e] = us(rng);
    }
    q8m(m.shg.data(), F, E); q8m(m.shu.data(), F, E); q4m(m.shd.data(), E, F);
    return m;
}

// ---- a window of tokens --------------------------------------------------------------------------------------------------
struct Win {
    int n = 1;
    std::vector<int> sel;                  // [NMAX][TOPK]
    std::vector<float> wsel, sg, h, inj, X0;
};
static Win make_win(std::mt19937& rng, int n, bool exact) {
    Win w; w.n = n;
    w.sel.assign(NMAX * TOPK, 0); w.wsel.assign(NMAX * TOPK, 0); w.sg.assign(NMAX, 0);
    w.h.assign((size_t) NMAX * E, 0); w.inj.assign(NMAX * HC, 0); w.X0.assign((size_t) NMAX * HC * E, 0);
    std::normal_distribution<float> nd(0, 1);
    const float pw[4] = {0.5f, 0.25f, 0.125f, 0.0625f};
    for (int c = 0; c < NMAX; ++c) {
        std::vector<int> ex(NE); for (int e = 0; e < NE; ++e) ex[e] = e;
        std::shuffle(ex.begin(), ex.end(), rng);
        std::vector<int> perm = {0, 1, 2, 3}; std::shuffle(perm.begin(), perm.end(), rng);
        float sum = 0;
        for (int j = 0; j < TOPK; ++j) {
            w.sel[c * TOPK + j] = ex[j];
            w.wsel[c * TOPK + j] = exact ? pw[perm[j]] : std::exp(nd(rng));
            sum += w.wsel[c * TOPK + j];
        }
        if (!exact) for (int j = 0; j < TOPK; ++j) w.wsel[c * TOPK + j] /= sum;
        w.sg[c] = nd(rng);
        if (exact) { w.h[(size_t) c * E] = 127.0f; w.h[(size_t) c * E + 1 + rng() % 31] = (float) (1 + rng() % 2); }
        else for (int i = 0; i < E; ++i) w.h[(size_t) c * E + i] = nd(rng);
        for (int k = 0; k < HC; ++k) w.inj[c * HC + k] = 0.5f + 0.5f * std::abs(nd(rng));
        for (int i = 0; i < HC * E; ++i) w.X0[(size_t) c * HC * E + i] = nd(rng);
    }
    return w;
}
// the same tokens in a narrower window (token c of the copy = token c of the original)
static Win narrow(const Win& w, int n) { Win v = w; v.n = n; return v; }

// the experts' 8-bit input, as the family's mixer writes it (a8_put: one warp a block of 32 numbers)
static void k_test_quant(const float* x, int x_stride, int k, const int* n_dev, A8g* out, int out_stride) {
    const int n = win_n(n_dev), lane = tlm_lane(), warp = (int) threadIdx.x / 32, warps = (int) blockDim.x / 32;
    for (int i = warp; i < n * (k / 32); i += warps) {
        const int c = i / (k / 32), b = i % (k / 32);
        a8_put(out + (size_t) c * out_stride + b, x[(size_t) c * x_stride + 32 * b + lane]);
    }
}

// ---- the card's buffers -------------------------------------------------------------------------------------------------
struct Card {
    std::vector<A8g> hq, act;
    std::vector<float> yd, ydummy;
    std::vector<int> cnt;
    int n = 1;
    Card() : hq(NMAX * E / 32), act(NMAX * (TOPK + 1) * F / 32), yd((size_t) NMAX * (TOPK + 1) * E), ydummy((size_t) NMAX * E), cnt(E / 32, 0) {}
    void quant(const Win& w) {
        n = w.n;
        ::tlm_emu::launch(::tlm_emu::dim(1), ::tlm_emu::dim(128), 0, [&] { k_test_quant(w.h.data(), E, E, &n, hq.data(), E / 32); });
    }
};

// All experts on the card: experts.cuh alone, adding into X (the reference the split path must equal).
static std::vector<float> run_all_card(const Model& m, const Win& w, int nmax, Card& cd) {
    std::vector<float> X = w.X0;
    cd.quant(w);
    ExpGuArgs ep; std::memset(&ep, 0, sizeof ep);
    ep.g = m.gate.data(); ep.g_row_bytes = (int64_t) m.g_rb; ep.g_exp_bytes = (int64_t) m.g_eb;
    ep.u = m.up.data(); ep.u_row_bytes = (int64_t) m.g_rb; ep.u_exp_bytes = (int64_t) m.g_eb;
    ep.sc_g = m.sc_g.data(); ep.sc_u = m.sc_u.data();
    ep.shg = m.shg.data(); ep.shu = m.shu.data(); ep.sh_row_bytes = (int64_t) m.g_rb; ep.sh_sc_g = ep.sh_sc_u = 1.0f;
    ep.F = F; ep.K = E; ep.topk = TOPK; ep.nmax = nmax; ep.sel = w.sel.data(); ep.x = cd.hq.data(); ep.x_stride = E / 32;
    ep.act = cd.act.data(); ep.n_dev = &cd.n;
    exp_gate_up_emu(m.tg, ep);
    ExpDownArgs dp; std::memset(&dp, 0, sizeof dp);
    dp.d = m.down.data(); dp.row_bytes = (int64_t) m.d_rb; dp.exp_bytes = (int64_t) m.d_eb; dp.sc = m.sc_d.data();
    dp.shd = m.shd.data(); dp.sh_row_bytes = (int64_t) m.d_rb; dp.sh_sc = 1.0f; dp.sg = w.sg.data();
    dp.E = E; dp.F = F; dp.topk = TOPK; dp.nmax = nmax; dp.sel = w.sel.data(); dp.wsel = w.wsel.data(); dp.act = cd.act.data();
    dp.yd = cd.yd.data(); dp.cnt = cd.cnt.data(); dp.X = X.data(); dp.X_stride = HC * E; dp.inj = w.inj.data(); dp.inj_stride = HC;
    dp.HC = HC; dp.n_dev = &cd.n;
    exp_down_emu(m.td, dp);
    return X;
}

// The split layer: experts in VRAM slots per the ExpertHome, the rest answered by the worker.
struct Split {
    HostBackend be;
    StreamH s;
    ExpertHome home;
    std::vector<uint8_t> vg, vu, vd;           // the VRAM slot arrays
    std::unique_ptr<cpu::Worker> worker;
    const Model* m = nullptr;
    int il = 3;                                // the layer's number in the model
    int32_t hot = 0;

    Status setup(const Model& md, const std::vector<int>& vram, int slots_own) {
        m = &md;
        vg.assign(md.g_eb * NE, 0); vu.assign(md.g_eb * NE, 0); vd.assign(md.d_eb * NE, 0);
        for (size_t sl = 0; sl < vram.size(); ++sl) {          // what placement copies at load
            std::memcpy(vg.data() + sl * md.g_eb, md.gate.data() + vram[sl] * md.g_eb, md.g_eb);
            std::memcpy(vu.data() + sl * md.g_eb, md.up.data() + vram[sl] * md.g_eb, md.g_eb);
            std::memcpy(vd.data() + sl * md.d_eb, md.down.data() + vram[sl] * md.d_eb, md.d_eb);
        }
        ExpertHomeLayer d;
        d.layer = il; d.n_expert = NE; d.n_used = TOPK; d.x_dim = E; d.ff = F; d.out_dim = E;
        auto part = [&](ExpertPart& p, std::vector<uint8_t>& v, const std::vector<uint8_t>& ram, int t, int n_in, int rows,
                        size_t rb, size_t eb, const std::vector<float>& sc) {
            p.vram.data = v.data(); p.vram.type = (Type) t; p.vram.ne0 = n_in; p.vram.ne1 = rows; p.vram.ne2 = NE;
            p.vram.nb1 = rb; p.vram.nb2 = eb;
            p.ram = ram.data(); p.ram_stride = eb; p.ram_type = (Type) t;
            p.scale = sc.data(); p.scale_host = sc.data();
        };
        part(d.gate, vg, md.gate, md.tg, E, F, md.g_rb, md.g_eb, md.sc_g);
        part(d.up, vu, md.up, md.tg, E, F, md.g_rb, md.g_eb, md.sc_u);
        part(d.down, vd, md.down, md.td, F, E, md.d_rb, md.d_eb, md.sc_d);
        d.slots_own = slots_own; d.slots_cap = NE;
        d.vram_experts = vram;
        Status st = home.init(be, s, 8, {d});
        if (!st.ok()) return st;
        cpu::Worker::Options o; o.threads = 1;
        worker.reset(new cpu::Worker(o));
        return home.attach(*worker);
    }

    struct Out { std::vector<float> X; bool end_ok = true; bool posted = false; double ms = 0; };
    Out run(const Win& w, int nmax, Card& cd, bool arm = true, double timeout_ms = 5000.0, bool cancel_first = false) {
        Out o;
        o.X = w.X0;
        const ExpertBank* b = home.layer(il);
        cd.quant(w);
        const long long p0 = home.posted(il);
        if (arm) worker->begin();
        if (cancel_first) home.cancel();
        MbxPostArgs pa; std::memset(&pa, 0, sizeof pa);
        pa.sel = w.sel.data(); pa.wsel = w.wsel.data(); pa.topk = TOPK; pa.nmax = nmax; pa.n_expert = NE;
        pa.slot_of = b->slot_of; pa.hot_only = &hot; pa.x = w.h.data(); pa.x_stride = E; pa.x_dim = E;
        pa.sel_v = home.sel_v(); pa.where = home.where(); pa.st = home.mbx_state(il); pa.n_dev = &cd.n;
        MbxCombArgs ca; std::memset(&ca, 0, sizeof ca);
        mbx_bind_arrays(*b->mailbox, b->mailbox_dev, &pa, &ca);
        const auto t0 = clk::now();
        mbx_post_emu(pa, mbx_post_blocks(nmax, E));
        ExpGuArgs ep; std::memset(&ep, 0, sizeof ep);
        ep.g = (const uint8_t*) b->gate.vram.data; ep.g_row_bytes = (int64_t) b->gate.vram.nb1; ep.g_exp_bytes = (int64_t) b->gate.vram.nb2;
        ep.u = (const uint8_t*) b->up.vram.data; ep.u_row_bytes = (int64_t) b->up.vram.nb1; ep.u_exp_bytes = (int64_t) b->up.vram.nb2;
        ep.sc_g = b->gate.scale; ep.sc_u = b->up.scale;                // slot order (ExpertHome)
        ep.shg = m->shg.data(); ep.shu = m->shu.data(); ep.sh_row_bytes = (int64_t) m->g_rb; ep.sh_sc_g = ep.sh_sc_u = 1.0f;
        ep.F = F; ep.K = E; ep.topk = TOPK; ep.nmax = nmax; ep.sel = home.sel_v(); ep.x = cd.hq.data(); ep.x_stride = E / 32;
        ep.act = cd.act.data(); ep.n_dev = &cd.n;
        exp_gate_up_emu(m->tg, ep);
        ExpDownArgs dp; std::memset(&dp, 0, sizeof dp);
        dp.d = (const uint8_t*) b->down.vram.data; dp.row_bytes = (int64_t) b->down.vram.nb1; dp.exp_bytes = (int64_t) b->down.vram.nb2;
        dp.sc = b->down.scale;
        dp.shd = m->shd.data(); dp.sh_row_bytes = (int64_t) m->d_rb; dp.sh_sc = 1.0f; dp.sg = w.sg.data();
        dp.E = E; dp.F = F; dp.topk = TOPK; dp.nmax = nmax; dp.sel = home.sel_v(); dp.wsel = w.wsel.data(); dp.act = cd.act.data();
        dp.yd = cd.yd.data(); dp.cnt = cd.cnt.data(); dp.y = cd.ydummy.data(); dp.y_stride = E; dp.n_dev = &cd.n;
        exp_down_emu(m->td, dp);
        ca.where = home.where(); ca.st = home.mbx_state(il); ca.timeout = mbx_ticks(timeout_ms);
        ca.wsel = w.wsel.data(); ca.has_shared = 1; ca.sg = w.sg.data(); ca.yd = cd.yd.data();
        ca.E = E; ca.topk = TOPK; ca.nmax = nmax; ca.X = o.X.data(); ca.X_stride = HC * E; ca.inj = w.inj.data(); ca.inj_stride = HC; ca.HC = HC;
        ca.n_dev = &cd.n;
        mbx_combine_emu(ca);
        o.ms = ms_since(t0);
        o.posted = home.posted(il) != p0;
        o.end_ok = arm ? worker->end(false) : worker->end(true);
        return o;
    }
};

// float reference: each pick's expert from the dequantized weights (double sums), then the combine's order in float
static std::vector<float> reference(const Model& m, const Win& w, const std::vector<char>* drop = nullptr) {
    std::vector<float> X = w.X0;
    auto expert = [&](const uint8_t* g, const uint8_t* u, const uint8_t* dn, float sg, float su, float sd, const float* x, float* y) {
        std::vector<float> a(F);
        for (int f = 0; f < F; ++f) {
            double gs = 0, us = 0;
            for (int i = 0; i < E; ++i) { gs += (double) m.wq(m.tg, g + f * m.g_rb, i) * x[i]; us += (double) m.wq(m.tg, u + f * m.g_rb, i) * x[i]; }
            const float gv = (float) gs * sg, uv = (float) us * su;
            a[f] = gv / (1.0f + std::exp(-gv)) * uv;
        }
        for (int r = 0; r < E; ++r) {
            double s = 0;
            for (int f = 0; f < F; ++f) s += (double) m.wq(m.td, dn + r * m.d_rb, f) * a[f];
            y[r] = (float) s * sd;
        }
    };
    std::vector<float> y((size_t) (TOPK + 1) * E);
    for (int c = 0; c < w.n; ++c) {
        const float* x = &w.h[(size_t) c * E];
        for (int j = 0; j < TOPK; ++j) {
            const int e = w.sel[c * TOPK + j];
            expert(m.gate.data() + e * m.g_eb, m.up.data() + e * m.g_eb, m.down.data() + e * m.d_eb, m.sc_g[e], m.sc_u[e], m.sc_d[e], x, &y[j * E]);
        }
        expert(m.shg.data(), m.shu.data(), m.shd.data(), 1, 1, 1, x, &y[TOPK * E]);
        for (int r = 0; r < E; ++r) {
            float s = 0.0f;
            for (int j = 0; j < TOPK; ++j) if (!drop || !(*drop)[c * TOPK + j]) s = std::fma(w.wsel[c * TOPK + j], y[j * E + r], s);
            const float g = 1.0f / (1.0f + std::exp(-w.sg[c]));
            s = std::fma(g, y[TOPK * E + r], s);
            for (int k = 0; k < HC; ++k) X[(size_t) c * HC * E + k * E + r] += s * w.inj[c * HC + k];
        }
    }
    return X;
}

static bool same(const std::vector<float>& a, const std::vector<float>& b, int n) {
    return std::memcmp(a.data(), b.data(), sizeof(float) * (size_t) n * HC * E) == 0;
}
// biggest difference of the MoE part, relative to the biggest MoE part
static double rel(const std::vector<float>& a, const std::vector<float>& b, const Win& w) {
    double md = 0, mx = 0;
    for (size_t i = 0; i < (size_t) w.n * HC * E; ++i) { md = std::max(md, (double) std::fabs(a[i] - b[i])); mx = std::max(mx, (double) std::fabs(b[i] - w.X0[i])); }
    return mx > 0 ? md / mx : md;
}
static int count_ram(const Split& sp, const Win& w) {
    int k = 0;
    for (int i = 0; i < w.n * TOPK; ++i) k += sp.home.slot(sp.il, w.sel[i]) < 0;
    return k;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], "--quick")) g_quick = true;
    std::mt19937 rng(20261220);
    Card cd;
    printf("cpu level: %s\n", cpu::level_name(cpu::cpu_level()));

    // ---------------- exact model ----------------
    printf("exact model (every expert output exact in float on both sides):\n");
    {
        const Model m = exact_model(rng);
        struct Pl { const char* name; std::vector<int> vram; };
        std::vector<Pl> pls = {{"none in RAM", {}}, {"8 of 16 in RAM", {0, 2, 4, 6, 8, 10, 12, 14}}, {"all in RAM", {}}, {"13 of 16 in RAM", {5, 9, 11}}};
        for (int e = 0; e < NE; ++e) pls[0].vram.push_back(e);
        const int levels[2] = {cpu::cpu_best_level(), cpu::L_SCALAR};
        for (int li = 0; li < 2; ++li) {
            cpu::set_cpu_level(levels[li]);
            for (auto& pl : pls) {
                if (pl.vram.size() == (size_t) NE) {           // a layer with every expert on the card has no mailbox
                    if (li) continue;
                    Split sp;
                    Status st = sp.setup(m, pl.vram, NE);
                    check("all experts in VRAM: no mailbox, all_vram", st.ok() && sp.home.layer(sp.il)->all_vram && !sp.home.layer(sp.il)->mailbox);
                    continue;
                }
                Split sp;
                Status st = sp.setup(m, pl.vram, (int) std::max<size_t>(pl.vram.size(), 1));
                if (!st.ok()) { check(st.why.c_str(), false); continue; }
                bool all_ok = true, ref_ok = true, end_ok = true;
                int ram_picks = 0;
                for (int n = 1; n <= NMAX; ++n) {
                    if (g_quick && n % 4 != 1 && n != NMAX) continue;
                    const Win w = make_win(rng, n, true);
                    const auto ref = reference(m, w);
                    const auto Xc = run_all_card(m, w, n, cd);
                    const auto o = sp.run(w, n, cd);
                    all_ok &= same(o.X, Xc, n);
                    ref_ok &= same(o.X, ref, n) && same(Xc, ref, n);
                    end_ok &= o.end_ok;
                    ram_picks += count_ram(sp, w);
                }
                char what[160];
                snprintf(what, sizeof what, "%s, %s: split == all on card, windows 1-16", pl.name, cpu::level_name(levels[li]));
                check(what, all_ok && end_ok, "(%.0f RAM picks)", ram_picks);
                snprintf(what, sizeof what, "%s, %s: == float reference (bit for bit)", pl.name, cpu::level_name(levels[li]));
                check(what, ref_ok);
            }
        }
        cpu::set_cpu_level(cpu::cpu_best_level());
        // window inside a wider graph (nmax 16, n < 16) and hot-only
        {
            Split sp;
            check("setup 8 in RAM", sp.setup(m, {1, 3, 5, 7, 9, 11, 13, 15}, 8).ok());
            bool ok = true;
            for (int n : {1, 3, 7, 16}) {
                const Win w = make_win(rng, n, true);
                ok &= same(sp.run(w, NMAX, cd).X, run_all_card(m, w, NMAX, cd), n);
            }
            check("nmax 16, n = 1, 3, 7, 16: split == all on card", ok);
            sp.hot = 1;
            bool hok = true, nopost = true;
            for (int n : {1, 5, 16}) {
                const Win w = make_win(rng, n, true);
                std::vector<char> drop(NMAX * TOPK, 0);
                for (int i = 0; i < n * TOPK; ++i) drop[i] = sp.home.slot(sp.il, w.sel[i]) < 0;
                const auto o = sp.run(w, n, cd);
                hok &= same(o.X, reference(m, w, &drop), n);
                nopost &= !o.posted;
            }
            check("hot-only: RAM picks dropped == reference without them, nothing posted", hok && nopost);
            sp.hot = 0;
        }
        // live moves between replies
        {
            Split sp;
            check("setup 12 in RAM", sp.setup(m, {0, 1, 2, 3}, 4).ok());
            for (int c = 0; c < 4; ++c) {
                const Win w = make_win(rng, 16, true);
                (void) sp.run(w, 16, cd);
                std::vector<int16_t> picks(16 * TOPK);
                for (int i = 0; i < 16 * TOPK; ++i) picks[i] = (int16_t) w.sel[i];
                sp.home.count_picks(picks.data(), 16, 1, TOPK);
            }
            const std::vector<int> hot = sp.home.hottest(sp.il, 4);
            std::vector<ExpertHome::Move> mv;
            Status st = sp.home.plan(sp.il, hot, mv);
            int already = 0; for (int e : hot) already += sp.home.slot(sp.il, e) >= 0;
            check("plan: one move per hot expert not yet in VRAM", st.ok() && (int) mv.size() == 4 - already, "(%.0f moves)", (double) mv.size());
            st = sp.home.apply(mv);
            bool homes = st.ok();
            for (int e : hot) homes &= sp.home.slot(sp.il, e) >= 0;
            bool bytes = true;
            for (int s = 0; s < 4; ++s) {
                const int e = sp.home.expert_in_slot(sp.il, s);
                bytes &= !std::memcmp(sp.vg.data() + s * m.g_eb, m.gate.data() + e * m.g_eb, m.g_eb) &&
                         !std::memcmp(sp.vu.data() + s * m.g_eb, m.up.data() + e * m.g_eb, m.g_eb) &&
                         !std::memcmp(sp.vd.data() + s * m.d_eb, m.down.data() + e * m.d_eb, m.d_eb);
                std::vector<int32_t> so(NE);
                std::memcpy(so.data(), sp.home.layer(sp.il)->slot_of, sizeof(int32_t) * NE);
                bytes &= so[e] == s && sp.home.slot_scale(sp.il, ExpertHome::P_DOWN)[s] == m.sc_d[e];
            }
            check("apply: hot experts in VRAM; slot bytes, slot_of and slot scales follow", homes && bytes);
            bool ok = true;
            for (int r = 0; r < 3; ++r) {                          // a few replies, a different set each time
                for (int n : {1, 6, 16}) { const Win w = make_win(rng, n, true); ok &= same(sp.run(w, n, cd).X, run_all_card(m, w, n, cd), n); }
                std::vector<int> want; for (int e = 0; e < NE; ++e) if ((e * 7 + r * 5) % NE < 4) want.push_back(e);
                ok &= sp.home.plan(sp.il, want, mv).ok() && sp.home.apply(mv).ok();
            }
            check("after live moves: split == all on card (3 replies, sets changed)", ok);
            const auto runs = sp.home.runs(sp.il);
            check("runs() covers every expert", !runs.empty() && runs.front().rfind("0-", 0) == 0);
            // refusals
            check("plan refuses more experts than slots", !sp.home.plan(sp.il, {0, 1, 2, 3, 4}, mv).ok());
            check("plan refuses a repeated expert", !sp.home.plan(sp.il, {2, 2}, mv).ok());
            ExpertHome::Move bad; bad.layer = sp.il; bad.slot = 0; bad.expert_in = sp.home.expert_in_slot(sp.il, 1); bad.expert_out = sp.home.expert_in_slot(sp.il, 0);
            const int keep0 = sp.home.expert_in_slot(sp.il, 0);
            check("apply refuses an expert that already has a slot (nothing changes)", !sp.home.apply({bad}).ok() && sp.home.expert_in_slot(sp.il, 0) == keep0);
        }
    }

    // ---------------- random model ----------------
    printf("random model (Q8_0 gate/up, Q4_0 down, random scales):\n");
    {
        const Model m = random_model(rng);
        Split sp;
        std::vector<int> vram = {0, 3, 4, 7, 8, 11, 12, 15};
        check("setup 8 in RAM", sp.setup(m, vram, 8).ok());
        // the combine is experts.cuh's own when nothing is in RAM
        {
            Split all;
            std::vector<int> v; for (int e = 0; e < NE; ++e) v.push_back(e);
            check("setup 0 in RAM (15 slots own + mailbox: one expert kept out)", all.setup(m, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, 15).ok());
            bool ok = true, nopost = true;
            for (int n = 1; n <= NMAX; n += g_quick ? 5 : 1) {
                Win w = make_win(rng, n, false);
                for (int c = 0; c < NMAX; ++c) {                // keep picks distinct and away from 15
                    std::vector<int> ex; for (int e = 0; e < 15; ++e) ex.push_back(e);
                    std::shuffle(ex.begin(), ex.end(), rng);
                    for (int j = 0; j < TOPK; ++j) w.sel[c * TOPK + j] = ex[j];
                }
                const auto o = all.run(w, n, cd);
                ok &= same(o.X, run_all_card(m, w, n, cd), n);
                nopost &= !o.posted;
            }
            check("no RAM pick: combine == experts.cuh's own combine (bit for bit), widths 1-16", ok);
            check("windows with no RAM pick post nothing", nopost);
        }
        double worst_card = 0, worst_ref = 0, worst_card_ref = 0;
        bool rep = true, wid = true, end_ok = true;
        const Win w16 = make_win(rng, 16, false);
        const auto x16 = sp.run(w16, 16, cd).X;
        for (int n = 1; n <= NMAX; ++n) {
            if (g_quick && n % 4 != 1 && n != NMAX) continue;
            const Win w = make_win(rng, n, false);
            const auto o = sp.run(w, n, cd);
            const auto o2 = sp.run(w, n, cd);
            const auto Xc = run_all_card(m, w, n, cd);
            const auto ref = reference(m, w);
            worst_card = std::max(worst_card, rel(o.X, Xc, w));
            worst_ref = std::max(worst_ref, rel(o.X, ref, w));
            worst_card_ref = std::max(worst_card_ref, rel(Xc, ref, w));
            rep &= same(o.X, o2.X, n);
            end_ok &= o.end_ok && o2.end_ok;
            // the same tokens in a window of n (and in a graph of 16): token c's numbers as in the 16-wide window
            const Win wn = narrow(w16, n);
            const auto on = sp.run(wn, n, cd).X;
            const auto onm = sp.run(wn, NMAX, cd).X;
            wid &= same(on, x16, n) && same(onm, x16, n);
        }
        check("split vs all on card (8-bit roundings only)", worst_card < 2e-2, "(rel %.2e)", worst_card);
        check("split vs float reference", worst_ref < 3e-2, "(rel %.2e)", worst_ref);
        check("  (all on card vs float reference, for scale)", worst_card_ref < 3e-2, "(rel %.2e)", worst_card_ref);
        check("repeat runs bit-identical", rep && end_ok);
        check("a token's numbers the same in windows 1-16 and with nmax 16", wid);
        {   // diagnosis: which side depends on the width
            bool card = true, sc = true;
            const auto c16 = run_all_card(m, w16, 16, cd);
            cpu::set_cpu_level(cpu::L_SCALAR);
            const auto s16 = sp.run(w16, 16, cd).X;
            for (int n = 1; n < NMAX; n += 3) {
                const Win wn = narrow(w16, n);
                card &= same(run_all_card(m, wn, n, cd), c16, n);
                sc &= same(sp.run(wn, n, cd).X, s16, n);
            }
            cpu::set_cpu_level(cpu::cpu_best_level());
            printf("    width-invariant: all on card %d, split at scalar level %d\n", (int) card, (int) sc);
        }
    }

    // ---------------- protocol ----------------
    printf("protocol:\n");
    {
        const Model m = exact_model(rng);
        Split sp;
        check("setup 8 in RAM", sp.setup(m, {0, 2, 4, 6, 8, 10, 12, 14}, 8).ok());
        Win w = make_win(rng, 4, true);
        w.sel[0] = 1;                                           // at least one RAM pick
        for (int j = 1; j < TOPK; ++j) if (w.sel[j] == 1) w.sel[j] = 3;
        // the worker never armed: the wait times out
        auto o = sp.run(w, 4, cd, false, 30.0);
        const Mailbox* mb = sp.home.layer(sp.il)->mailbox;
        int stv[MBX_ST_INTS]; std::memcpy(stv, sp.home.mbx_state(sp.il), sizeof stv);
        check("unanswered post: combine stops after the timeout", o.ms >= 30.0 && o.ms < 2000.0, "(%.1f ms)", o.ms);
        check("  `failed` set in the mailbox and the device state", mb->failed == 1 && stv[MBX_ST_FAILED] == 1);
        std::vector<char> drop(NMAX * TOPK, 0);
        for (int i = 0; i < 4 * TOPK; ++i) drop[i] = sp.home.slot(sp.il, w.sel[i]) < 0;
        check("  the RAM picks added nothing (no stale numbers)", same(o.X, reference(m, w, &drop), 4));
        auto o2 = sp.run(w, 4, cd);
        check("next step (begin clears failed): answered, == all on card", o2.end_ok && same(o2.X, run_all_card(m, w, 4, cd), 4) && mb->failed == 0);
        // cancel before the combine
        auto o3 = sp.run(w, 4, cd, true, 5000.0, true);
        check("cancel(): combine returns at once, end() false", o3.ms < 1000.0 && !o3.end_ok, "(%.1f ms)", o3.ms);
        auto o4 = sp.run(w, 4, cd);
        check("next step after a cancel: answered, == all on card", o4.end_ok && same(o4.X, run_all_card(m, w, 4, cd), 4));
        cpu::WorkerStats ws = sp.worker->take_stats();
        printf("  worker: %lld jobs, busy %.1f ms, waiting %.1f ms\n", (long long) ws.jobs, ws.busy_ms, ws.wait_ms);
        // init refusals
        ExpertHome h2; HostBackend be2; StreamH s2;
        ExpertHomeLayer d; d.layer = 0; d.n_expert = 4; d.n_used = 2; d.x_dim = E; d.ff = F; d.out_dim = E; d.slots_own = 2; d.slots_cap = 4;
        d.vram_experts = {0, 1};
        d.down.vram.data = sp.vd.data(); d.down.vram.type = T_Q8_0; d.down.vram.ne0 = F; d.down.vram.ne1 = E; d.down.vram.nb1 = m.d_rb; d.down.vram.nb2 = m.d_eb;
        check("init refuses a split layer without RAM copies", !h2.init(be2, s2, 2, {d}).ok());
        d.vram_experts = {0, 0};
        check("init refuses a repeated VRAM expert", !h2.init(be2, s2, 2, {d}).ok());
        d.n_expert = 2; d.n_used = 1; d.vram_experts = {1, 0};
        check("init refuses an all-VRAM layer whose slots aren't the expert ids", !h2.init(be2, s2, 2, {d}).ok());
    }

    printf("%s: %d passed, %d failed\n", g_fail ? "MAILBOX FAIL" : "MAILBOX PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
