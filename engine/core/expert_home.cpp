// tierlm engine core: expert homes (expert_home.h).
#include "expert_home.h"
#include "../cpu/cpu.h"
#include "../cpu/worker.h"
#include "tlm/mailbox.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace tlm {

namespace {
Status bad(const std::string& w) { return Status::no(Code::NotSupported, "expert homes: " + w); }
const ExpertPart& part_of(const ExpertHomeLayer& d, int p) {
    return p == ExpertHome::P_GATE_UP ? d.gate_up : p == ExpertHome::P_GATE ? d.gate : p == ExpertHome::P_UP ? d.up : d.down;
}
size_t mbx_bytes(int nu, int mt, int xd, int od) { return mb_size(nu, mt, xd, nu * od); }   // = mailbox.cuh mbx_size
}

ExpertHome::~ExpertHome() { clear(); }

void ExpertHome::clear() {
    if (gpu_) {
        for (auto& l : layers_) {
            for (int p = 0; p < P_COUNT; ++p) if (l->slot_scale_d[p]) gpu_->free(MemKind::Device, l->slot_scale_d[p]);
            if (l->bank.slot_of) gpu_->free(MemKind::Device, l->bank.slot_of);
            if (l->st) gpu_->free(MemKind::Device, l->st);
            if (l->mb_host) gpu_->free(MemKind::Mapped, l->mb_host);
        }
        if (sel_v_) gpu_->free(MemKind::Device, sel_v_);
        if (where_) gpu_->free(MemKind::Device, where_);
    }
    layers_.clear();
    index_.clear();
    sel_v_ = where_ = nullptr;
    gpu_ = nullptr;
}

Status ExpertHome::init(Backend& gpu, StreamH s, int n_layers, const std::vector<ExpertHomeLayer>& layers, int max_tok_mailbox) {
    clear();
    gpu_ = &gpu;
    s_ = s;
    max_tok_ = std::max(1, max_tok_mailbox);
    index_.assign((size_t) std::max(0, n_layers), -1);
    int max_nu = 1, moe = 0;
    std::vector<const ExpertHomeLayer*> order;
    for (const auto& d : layers) order.push_back(&d);
    std::sort(order.begin(), order.end(), [](const ExpertHomeLayer* a, const ExpertHomeLayer* b) { return a->layer < b->layer; });
    for (const ExpertHomeLayer* dp : order) {
        const ExpertHomeLayer& d = *dp;
        if (d.layer < 0 || d.layer >= n_layers || index_[d.layer] >= 0) return bad("layer " + std::to_string(d.layer) + " out of range or listed twice");
        if (d.n_expert <= 0 || d.n_used <= 0 || d.n_used > d.n_expert || d.x_dim <= 0 || d.ff <= 0 || d.out_dim <= 0)
            return bad("layer " + std::to_string(d.layer) + ": inconsistent sizes");
        if (d.slots_own < 0 || d.slots_cap < d.slots_own || (int) d.vram_experts.size() > d.slots_own)
            return bad("layer " + std::to_string(d.layer) + ": slots");
        auto l = std::make_unique<L>();
        l->d = d;
        l->moe_index = moe++;
        l->slot_of_h.assign((size_t) d.n_expert, -1);
        l->in_slot_h.assign((size_t) std::max(1, d.slots_cap), -1);
        for (size_t sl = 0; sl < d.vram_experts.size(); ++sl) {
            const int e = d.vram_experts[sl];
            if (e < 0 || e >= d.n_expert || l->slot_of_h[e] >= 0) return bad("layer " + std::to_string(d.layer) + ": bad or repeated VRAM expert");
            l->slot_of_h[e] = (int32_t) sl;
            l->in_slot_h[sl] = e;
        }
        const bool split = (int) d.vram_experts.size() < d.n_expert;
        if (!split)                                     // no remap pass on such a layer: the router's ids are the slots
            for (int e = 0; e < d.n_expert; ++e)
                if (d.vram_experts[e] != e) return bad("layer " + std::to_string(d.layer) + ": with every expert in VRAM, expert e must sit in slot e");
        const bool relu2 = d.recipe.act == CpuExpertRecipe::Relu2;
        // parts the layer uses, and the checks a split layer needs (a RAM copy the CPU kernels read)
        for (int p = 0; p < P_COUNT; ++p) {
            const ExpertPart& e = part_of(d, p);
            const bool used = p == P_DOWN || (p == P_GATE_UP ? d.gate_up.vram.valid() || d.gate_up.ram : !d.gate_up.vram.valid() && !d.gate_up.ram && (p == P_UP || !relu2));
            if (!used) continue;
            if (split && (!e.ram || e.ram_layout != Layout::File || !cpu::type_ok((int) e.ram_type)))
                return bad("layer " + std::to_string(d.layer) + ": a split layer needs a RAM copy in the file's layout of a type the CPU kernels read");
            if (e.scale) {                              // host copy of the per-expert scales, by expert id
                l->scale_h[p].resize((size_t) d.n_expert);
                if (e.scale_host) std::memcpy(l->scale_h[p].data(), e.scale_host, sizeof(float) * d.n_expert);
                else {
                    Status st = gpu.copy(s, l->scale_h[p].data(), e.scale, sizeof(float) * d.n_expert);
                    if (st.ok()) st = gpu.sync(s);
                    if (!st.ok()) return st;
                }
            }
        }
        ExpertBank& b = l->bank;
        b.layer = d.layer; b.n_expert = d.n_expert; b.n_used = d.n_used;
        b.x_dim = d.x_dim; b.ff = d.ff; b.out_dim = d.out_dim;
        b.gate_up = d.gate_up; b.gate = d.gate; b.up = d.up; b.down = d.down;
        b.slots_own = d.slots_own; b.slots_cap = d.slots_cap;
        b.all_vram = !split;
        b.max_tok_mailbox = split ? max_tok_ : 0;
        Status st = gpu.alloc(MemKind::Device, sizeof(int32_t) * d.n_expert, (void**) &b.slot_of);
        if (!st.ok()) return st;
        for (int p = 0; p < P_COUNT; ++p)
            if (!l->scale_h[p].empty()) {
                st = gpu.alloc(MemKind::Device, sizeof(float) * std::max(1, d.slots_cap), (void**) &l->slot_scale_d[p]);
                if (!st.ok()) return st;
                // the bank's device scales in slot order (what experts.cuh indexes with sel_v); the host copy stays by id
                ExpertPart& bp = p == P_GATE_UP ? b.gate_up : p == P_GATE ? b.gate : p == P_UP ? b.up : b.down;
                bp.scale = l->slot_scale_d[p];
                bp.scale_host = nullptr;
            }
        if (split) {
            const size_t mbb = mbx_bytes(d.n_used, max_tok_, d.x_dim, d.out_dim);
            st = gpu.alloc(MemKind::Mapped, mbb, &l->mb_host);
            if (!st.ok()) return st;
            std::memset(l->mb_host, 0, mbb);
            Mailbox* mb = (Mailbox*) l->mb_host;
            mb->n_used = d.n_used; mb->x_dim = d.x_dim; mb->out_dim = d.out_dim; mb->max_tok = max_tok_;
            b.mailbox = mb;
            b.mailbox_dev = (Mailbox*) gpu.device_alias(l->mb_host);
            st = gpu.alloc(MemKind::Device, sizeof(int) * kMbxStateInts, (void**) &l->st);
            if (st.ok()) st = gpu.zero(s, l->st, sizeof(int) * kMbxStateInts);
            if (!st.ok()) return st;
        }
        l->hits.assign((size_t) d.n_expert, 0.0);
        max_nu = std::max(max_nu, d.n_used);
        index_[d.layer] = (int) layers_.size();
        layers_.push_back(std::move(l));
    }
    Status st = gpu.alloc(MemKind::Device, sizeof(int) * max_tok_ * max_nu, (void**) &sel_v_);
    if (st.ok()) st = gpu.alloc(MemKind::Device, sizeof(int) * max_tok_ * max_nu, (void**) &where_);
    if (!st.ok()) return st;
    for (auto& l : layers_) if (!(st = upload(*l)).ok()) return st;
    return gpu.sync(s);
}

Status ExpertHome::upload(L& l) {
    // slot_of and, per part with scales, the scale of the expert in each slot (1 for an empty slot); the host buffers
    // live in the layer until the next upload, and every caller syncs the stream before that
    Status st = gpu_->copy(s_, l.bank.slot_of, l.slot_of_h.data(), sizeof(int32_t) * l.d.n_expert);
    for (int p = 0; p < P_COUNT && st.ok(); ++p) {
        if (!l.slot_scale_d[p]) continue;
        std::vector<float>& buf = l.slot_scale_tmp[p];
        buf.assign((size_t) std::max(1, l.d.slots_cap), 1.0f);
        for (int s = 0; s < l.d.slots_cap; ++s) if (l.in_slot_h[s] >= 0) buf[s] = l.scale_h[p][l.in_slot_h[s]];
        st = gpu_->copy(s_, l.slot_scale_d[p], buf.data(), sizeof(float) * buf.size());
    }
    return st;
}

const ExpertBank* ExpertHome::layer(int il) const { const L* l = get(il); return l ? &l->bank : nullptr; }

void ExpertHome::set_cpu_recipe(int il, const CpuExpertRecipe& r) { if (L* l = get(il)) l->d.recipe = r; }

bool ExpertHome::split(int il) const { const L* l = get(il); return l && l->mb_host; }
int ExpertHome::slot(int il, int e) const { const L* l = get(il); return l && e >= 0 && e < l->d.n_expert ? l->slot_of_h[e] : -1; }
int ExpertHome::expert_in_slot(int il, int s) const { const L* l = get(il); return l && s >= 0 && s < l->d.slots_cap ? l->in_slot_h[s] : -1; }
int* ExpertHome::mbx_state(int il) const { const L* l = get(il); return l ? l->st : nullptr; }
const float* ExpertHome::slot_scale(int il, int part) const { const L* l = get(il); return l && part >= 0 && part < P_COUNT ? l->slot_scale_d[part] : nullptr; }
long long ExpertHome::posted(int il) const { const L* l = get(il); return l && l->mb_host ? (long long) ((Mailbox*) l->mb_host)->posted : -1; }
long long ExpertHome::done(int il) const { const L* l = get(il); return l && l->mb_host ? (long long) ((Mailbox*) l->mb_host)->done : -1; }

void ExpertHome::cancel() {
    for (auto& l : layers_) if (l->mb_host) ((Mailbox*) l->mb_host)->failed = 1;
}

cpu::ExpertLayerCpu ExpertHome::cpu_layer(int il) const {
    cpu::ExpertLayerCpu c;
    const L* l = get(il);
    if (!l) return c;
    const ExpertHomeLayer& d = l->d;
    c.xw = d.x_dim; c.ff = d.ff; c.d = d.out_dim;
    auto mat = [&](int p, int n_in) {
        const ExpertPart& e = part_of(d, p);
        cpu::ExpertMat m;
        m.base = (const uint8_t*) e.ram;
        m.type = (int) e.ram_type;
        m.es = e.ram_stride;
        m.rs = (size_t) row_bytes((int) e.ram_type, n_in);
        m.scale = l->scale_h[p].empty() ? nullptr : l->scale_h[p].data();
        return m;
    };
    if (d.gate_up.ram) c.gate_up = mat(P_GATE_UP, d.x_dim);
    else {
        if (d.gate.ram) c.gate = mat(P_GATE, d.x_dim);
        if (d.up.ram) c.up = mat(P_UP, d.x_dim);
    }
    c.down = mat(P_DOWN, d.ff);
    const CpuExpertRecipe& r = d.recipe;
    c.act = (cpu::Act) r.act;
    c.clamp = r.clamp; c.alpha = r.alpha; c.beta = r.beta;
    if (r.bias_gate) { c.gate.bias = r.bias_gate; c.gate.bias_es = (size_t) d.ff; }
    if (r.bias_up) { c.up.bias = r.bias_up; c.up.bias_es = (size_t) d.ff; }
    if (r.bias_down) { c.down.bias = r.bias_down; c.down.bias_es = (size_t) d.out_dim; }
    return c;
}

Status ExpertHome::attach(cpu::Worker& w) {
    for (auto& l : layers_) {
        if (!l->mb_host) continue;
        if (w.add_experts((Mailbox*) l->mb_host, cpu_layer(l->d.layer), nullptr, l->d.n_expert, true) < 0)
            return bad("layer " + std::to_string(l->d.layer) + ": the CPU worker refused the expert job");
    }
    return Status::good();
}

Status ExpertHome::plan(int il, const std::vector<int>& want, std::vector<Move>& out) const {
    out.clear();
    const L* l = get(il);
    if (!l) return bad("layer " + std::to_string(il) + " is not a MoE layer");
    const ExpertHomeLayer& d = l->d;
    if (!l->mb_host) return bad("layer " + std::to_string(il) + " has every expert in VRAM (no mailbox recorded): nothing to move");
    if ((int) want.size() > d.slots_own) return bad("more experts wanted in VRAM than the layer has slots");
    std::vector<char> wanted((size_t) d.n_expert, 0);
    for (int e : want) {
        if (e < 0 || e >= d.n_expert || wanted[e]) return bad("bad or repeated expert in the wanted list");
        wanted[e] = 1;
    }
    for (int p = 0; p < P_COUNT; ++p) {
        const ExpertPart& e = part_of(d, p);
        if (!e.vram.valid()) continue;
        if (e.ram_type != e.vram.type || e.ram_layout != e.vram.layout || e.ram_stride < (size_t) e.vram.ne1 * e.vram.nb1)
            return bad("a part's RAM copy is not in its VRAM type and layout: moves need the file's bytes");
    }
    std::vector<int> free_slots;
    for (int s = 0; s < d.slots_own; ++s) {
        const int e = l->in_slot_h[s];
        if (e < 0 || !wanted[e]) free_slots.push_back(s);
    }
    size_t k = 0;
    for (int e : want) {
        if (l->slot_of_h[e] >= 0) continue;
        if (k >= free_slots.size()) return bad("no slot left (internal)");
        Move m;
        m.layer = il; m.slot = free_slots[k++]; m.expert_in = e; m.expert_out = l->in_slot_h[m.slot];
        out.push_back(m);
    }
    return Status::good();
}

Status ExpertHome::apply(const std::vector<Move>& moves) {
    if (!gpu_) return bad("not initialised");
    // check the whole list against the host mirror first (nothing changes if any move is bad)
    struct Sim { int il; std::vector<int32_t> slot_of, in_slot; };
    std::vector<Sim> sims;
    auto sim_of = [&](int il) -> Sim* {
        for (auto& s : sims) if (s.il == il) return &s;
        const L* l = get(il);
        if (!l) return nullptr;
        sims.push_back({il, l->slot_of_h, l->in_slot_h});
        return &sims.back();
    };
    for (const Move& m : moves) {
        const L* l = get(m.layer);
        Sim* sm = sim_of(m.layer);
        if (!l || !sm || !l->mb_host) return bad("move on a layer without a mailbox");
        if (m.slot < 0 || m.slot >= l->d.slots_own || m.expert_in < 0 || m.expert_in >= l->d.n_expert) return bad("move out of range");
        if (sm->slot_of[m.expert_in] >= 0) return bad("expert " + std::to_string(m.expert_in) + " already has a slot");
        if (sm->in_slot[m.slot] != m.expert_out) return bad("the slot does not hold the expert the move expects");
        if (m.expert_out >= 0) sm->slot_of[m.expert_out] = -1;
        sm->slot_of[m.expert_in] = m.slot;
        sm->in_slot[m.slot] = m.expert_in;
    }
    for (const Move& m : moves) {
        L* l = get(m.layer);
        for (int p = 0; p < P_COUNT; ++p) {
            const ExpertPart& e = part_of(l->d, p);
            if (!e.vram.valid()) continue;
            if (e.ram_type != e.vram.type || e.ram_layout != e.vram.layout || !e.ram) return bad("a part's RAM copy can't be copied into its slot");
            const size_t bytes = (size_t) e.vram.ne1 * e.vram.nb1;
            Status st = gpu_->copy(s_, (char*) e.vram.data + (size_t) m.slot * e.vram.nb2,
                                   (const char*) e.ram + (size_t) m.expert_in * e.ram_stride, bytes);
            if (!st.ok()) return st;
        }
    }
    for (auto& sm : sims) {
        L* l = get(sm.il);
        l->slot_of_h = sm.slot_of;
        l->in_slot_h = sm.in_slot;
        Status st = upload(*l);
        if (!st.ok()) return st;
    }
    return gpu_->sync(s_);
}

void ExpertHome::count_picks(const int16_t* picks, int n_tok, int n_moe_layers, int n_used) {
    const double decay = std::pow(0.5, 1.0 / std::max(1, half_life));
    for (int t = 0; t < n_tok; ++t) {
        for (auto& l : layers_) {
            for (double& h : l->hits) h *= decay;
            if (l->moe_index >= n_moe_layers) continue;
            const int16_t* p = picks + ((size_t) t * n_moe_layers + l->moe_index) * n_used;
            for (int k = 0; k < std::min(n_used, l->d.n_used); ++k)
                if (p[k] >= 0 && p[k] < l->d.n_expert) l->hits[p[k]] += 1.0;
        }
        ++steps_;
    }
}

std::vector<int> ExpertHome::hottest(int il, int k) const {
    std::vector<int> v;
    const L* l = get(il);
    if (!l) return v;
    for (int e = 0; e < l->d.n_expert; ++e) v.push_back(e);
    std::stable_sort(v.begin(), v.end(), [&](int a, int b) { return l->hits[a] > l->hits[b]; });
    v.resize((size_t) std::max(0, std::min(k, (int) v.size())));
    return v;
}

std::vector<std::string> ExpertHome::runs(int il) const {
    std::vector<std::string> r;
    const L* l = get(il);
    if (!l) return r;
    int a = 0;
    for (int e = 1; e <= l->d.n_expert; ++e)
        if (e == l->d.n_expert || (l->slot_of_h[e] >= 0) != (l->slot_of_h[a] >= 0)) {
            r.push_back(std::to_string(a) + "-" + std::to_string(e - 1) + (l->slot_of_h[a] >= 0 ? " vram" : " ram"));
            a = e;
        }
    return r;
}

} // namespace tlm
