#include "tmem.h"
#include "encoder.h"
#include "backends.h"
#include "gguf_read.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <thread>
#if defined(TIERLM_Q4X_ENGINE)
#include "cpu/cpu.h"
#include "tlm/embed.h"
#else
namespace tlm { class Embedder {}; }
#endif

namespace tierlm {

bool is_encoder_arch(const std::string& arch) { return arch == "bert" || arch == "nomic-bert"; }

Encoder::Encoder() = default;
Encoder::~Encoder() { if (gguf_) gg::close(gguf_); }

std::unique_ptr<Encoder> Encoder::load(const std::string& path, const std::string& device) {
    std::unique_ptr<Encoder> e(new Encoder());
    std::string why;
    e->gguf_ = gg::open(path, &why);
    if (!e->gguf_) throw std::runtime_error("failed to read GGUF: " + why);
    gg::File* g = e->gguf_;
    // TIERLM_EMBED_EXACT=1 (developers): every matrix as 32-bit floats, on the processor: what the others are measured against
    const bool exact = std::getenv("TIERLM_EMBED_EXACT") != nullptr;
    if (exact) {
        e->wt_.room((size_t)gg::n_tensors(g));
        for (int64_t i = 0; i < gg::n_tensors(g); ++i) e->wt_.add(gg::tensor_name(g, i), NT_F32, gg::tensor_dims(g, i), gg::tensor_ne(g, i));
    } else e->wt_.add_all(g);
    auto sval = [&](const std::string& k) -> std::string {
        int64_t id = gg::find_key(g, k.c_str());
        return id >= 0 && gg::kv_type(g, id) == gg::Str ? gg::val_str(g, id) : "";
    };
    auto num = [&](const std::string& k, double def) -> double {
        int64_t id = gg::find_key(g, k.c_str());
        if (id < 0) return def;
        switch (gg::kv_type(g, id)) {
            case gg::U32: return gg::val_u32(g, id);
            case gg::I32: return gg::val_i32(g, id);
            case gg::U64: return (double)gg::val_u64(g, id);
            case gg::I64: return (double)gg::val_i64(g, id);
            case gg::F32: return gg::val_f32(g, id);
            case gg::U16: return gg::val_u16(g, id);
            case gg::U8: return gg::val_u8(g, id);
            default: return def;
        }
    };
    auto inum = [&](const std::string& k, double def) -> int {     // (clamped: a made-up value can't overflow the conversion)
        const double v = num(k, def);
        return std::isfinite(v) ? (int)std::max(-1e9, std::min(1e9, v)) : -1;
    };
    e->arch_ = sval("general.architecture");
    if (!is_encoder_arch(e->arch_)) throw std::runtime_error("'" + e->arch_ + "' is not a supported embedding model");
    const std::string a = e->arch_ + ".";
    e->n_embd_ = inum(a + "embedding_length", 0);
    e->n_head_ = inum(a + "attention.head_count", 0);
    e->n_layer_ = inum(a + "block_count", 0);
    e->n_ctx_ = inum(a + "context_length", 512);
    e->eps_ = (float)num(a + "attention.layer_norm_epsilon", 1e-12);
    e->rope_base_ = (float)num(a + "rope.freq_base", 10000.0);
    const int pool = inum(a + "pooling_type", 1);
    e->pooling_ = pool == 2 ? Pooling::Cls : pool == 3 ? Pooling::Last : Pooling::Mean;   // none/rank: mean
    if (e->n_embd_ <= 0 || e->n_head_ <= 0 || e->n_layer_ <= 0 || e->n_embd_ % e->n_head_ ||
        e->n_embd_ > (1 << 16) || e->n_layer_ > 1024 || e->n_ctx_ < 0 || e->n_ctx_ > (1 << 24))
        throw std::runtime_error("embedding model with incomplete settings");

    auto T = [&](const std::string& name, bool need) -> Tensor* {
        Tensor* t = e->wt_.find(name.c_str());
        if (!t && need) throw std::runtime_error("embedding model is missing " + name);
        return t;
    };
    e->tok_embd_ = T("token_embd.weight", true);
    e->type_embd_ = T("token_types.weight", false);
    e->pos_embd_ = T("position_embd.weight", false);
    e->embd_norm_ = T("token_embd_norm.weight", true);
    e->embd_norm_b_ = T("token_embd_norm.bias", false);
    e->rope_ = e->arch_ == "nomic-bert";
    if (!e->rope_ && !e->pos_embd_) throw std::runtime_error("BERT model without position embeddings");
    for (int il = 0; il < e->n_layer_; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        Layer L;
        L.qkv = T(b + "attn_qkv.weight", false);   L.qkv_b = T(b + "attn_qkv.bias", false);
        if (!L.qkv) {
            L.q = T(b + "attn_q.weight", true); L.q_b = T(b + "attn_q.bias", false);
            L.k = T(b + "attn_k.weight", true); L.k_b = T(b + "attn_k.bias", false);
            L.v = T(b + "attn_v.weight", true); L.v_b = T(b + "attn_v.bias", false);
        }
        L.o = T(b + "attn_output.weight", true);   L.o_b = T(b + "attn_output.bias", false);
        L.attn_norm = T(b + "attn_output_norm.weight", true); L.attn_norm_b = T(b + "attn_output_norm.bias", false);
        L.up = T(b + "ffn_up.weight", true);       L.up_b = T(b + "ffn_up.bias", false);
        L.gate = T(b + "ffn_gate.weight", false);
        L.down = T(b + "ffn_down.weight", true);   L.down_b = T(b + "ffn_down.bias", false);
        L.out_norm = T(b + "layer_output_norm.weight", true); L.out_norm_b = T(b + "layer_output_norm.bias", false);
        e->layers_.push_back(L);
    }
    for (Tensor* t : e->wt_) e->weight_bytes_ += tmem::bytes(t);

    // ---- the device: a GPU when the whole model fits with plenty to spare (a chat model may be using most of
    // the VRAM), else the CPU ----
    load_backends();
    Device* dev = nullptr;
    // "auto:<device>": the chat model's GPU (as "CUDA0"); the embedding model goes there when it has room, else on
    // the CPU, never on another, slower chip (such as a laptop's built-in graphics next to its real GPU).
    std::string mode = device;
    Device* pref = nullptr;
    if (device.rfind("auto:", 0) == 0) { pref = tmem::dev_by_name(device.substr(5).c_str()); mode = "auto"; }
    const size_t need = e->weight_bytes_ + e->weight_bytes_ / 2 + ((size_t)768 << 20);   // weights + working memory
    auto room = [&](Device* d) { size_t free = 0, total = 0; tmem::dev_memory(d, &free, &total); return free; };
    if (mode == "auto" || mode == "gpu") {
        if (pref) dev = room(pref) >= need ? pref : nullptr;
        else {
            bool any_discrete = false;
            for (size_t i = 0; i < tmem::dev_count(); ++i) any_discrete |= tmem::dev_type(tmem::dev_get(i)) == DevType::Gpu;
            size_t best = 0;
            for (size_t i = 0; i < tmem::dev_count(); ++i) {
                Device* d = tmem::dev_get(i);
                const auto t = tmem::dev_type(d);
                if (t != DevType::Gpu && !(t == DevType::Igpu && !any_discrete)) continue;
                const size_t f = room(d);
                if (f >= need && f > best) { dev = d; best = f; }
            }
        }
    } else if (mode != "cpu") {
        dev = tmem::dev_by_name(mode.c_str());
        if (!dev) throw std::runtime_error("unknown device '" + mode + "'");
        if (tmem::dev_type(dev) == DevType::Cpu) dev = nullptr;
    }
    if (dev && !exact && e->own_open(dev->index, path)) {
        e->device_name_ = std::string(tmem::dev_name(dev)) + " (" + tmem::dev_about(dev) + ")";
        return e;
    }
    if (!e->own_open_cpu(path, exact)) throw std::runtime_error("this embedding model's sizes or number types aren't supported yet");
    e->device_name_ = "CPU";
    return e;
}

// The blocks on the card as 16-bit floats (whatever the file holds), the token table in RAM as it is.
bool Encoder::own_open(int card, const std::string& path) {
#if defined(TIERLM_Q4X_ENGINE)
    const int64_t E = n_embd_, F = layers_[0].up->ne[1];
    auto mat = [](const Tensor* t, int64_t k, int64_t m) { return t && t->ne[0] == k && t->ne[1] == m && tmem::count(t) == k * m; };
    auto vec = [](const Tensor* t, int64_t n) { return !t || tmem::count(t) == n; };
    tlm::EmbModel m;
    m.E = (int)E; m.H = n_head_; m.FF = (int)F; m.eps = eps_; m.rope_base = rope_ ? rope_base_ : 0.0f;
    bool ok = tok_embd_->ne[0] == E && vec(embd_norm_, E) && vec(embd_norm_b_, E) && (!pos_embd_ || (pos_embd_->ne[0] == E && pos_embd_->ne[1] >= n_ctx_)) && (!type_embd_ || type_embd_->ne[0] == E);
    for (const Layer& L : layers_)
        ok = ok && (L.qkv ? mat(L.qkv, E, 3 * E) && vec(L.qkv_b, 3 * E) : mat(L.q, E, E) && mat(L.k, E, E) && mat(L.v, E, E) && vec(L.q_b, E) && vec(L.k_b, E) && vec(L.v_b, E)) && mat(L.o, E, E) &&
             vec(L.o_b, E) && vec(L.attn_norm, E) && vec(L.attn_norm_b, E) && mat(L.up, E, F) && vec(L.up_b, F) && (!L.gate || mat(L.gate, E, F)) && mat(L.down, F, E) && vec(L.down_b, E) &&
             vec(L.out_norm, E) && vec(L.out_norm_b, E);
    if (!ok) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint8_t> raw;
    auto bytes_of = [&](const Tensor* t) {
        const int64_t i = gg::find_tensor(gguf_, t->name);            // (wt_ was made from this file: it is there)
        raw.resize(tmem::bytes(t));
        f.seekg((std::streamoff)(gg::data_offset(gguf_) + gg::tensor_offset(gguf_, i)));
        if (!f.read((char*)raw.data(), (std::streamsize)raw.size())) throw std::runtime_error("embedding model file is cut short");
    };
    auto floats = [&](const Tensor* t, int64_t n) {                      // its first n numbers
        bytes_of(t);
        std::vector<float> v((size_t)n);
        if (!tmem::unpack(t->type, raw.data(), v.data(), n)) throw std::runtime_error(std::string("can't read ") + t->name);
        return v;
    };
    std::vector<std::vector<uint16_t>> hs;                                    // (the inner arrays stay put when the outer one grows)
    std::vector<std::vector<float>> fs;
    auto H = [&](std::initializer_list<const Tensor*> ts) -> const uint16_t* {
        std::vector<uint16_t> all;
        for (const Tensor* t : ts) {
            if (!t) return nullptr;
            const size_t n = (size_t)tmem::count(t), at = all.size();
            all.resize(at + n);
            if (t->type == NT_F16) { bytes_of(t); std::memcpy(all.data() + at, raw.data(), n * 2); }
            else { const std::vector<float> v = floats(t, (int64_t)n); for (size_t i = 0; i < n; ++i) all[at + i] = tlm::cpu::f32_to_f16(v[i]); }
        }
        hs.push_back(std::move(all));
        return hs.back().data();
    };
    auto V = [&](std::initializer_list<const Tensor*> ts) -> const float* {
        std::vector<float> all;
        for (const Tensor* t : ts) {
            if (!t) return nullptr;
            const std::vector<float> v = floats(t, tmem::count(t));
            all.insert(all.end(), v.begin(), v.end());
        }
        fs.push_back(std::move(all));
        return fs.back().data();
    };
    m.ln = V({embd_norm_}); m.ln_b = V({embd_norm_b_});
    for (const Layer& L : layers_) {
        tlm::EmbBlock b = {};
        if (L.qkv) { b.qkv = H({L.qkv}); b.qkv_b = V({L.qkv_b}); }
        else { b.qkv = H({L.q, L.k, L.v}); b.qkv_b = V({L.q_b, L.k_b, L.v_b}); }
        b.out = H({L.o}); b.out_b = V({L.o_b});
        b.up = H({L.up}); b.up_b = V({L.up_b}); b.gate = H({L.gate}); b.down = H({L.down}); b.down_b = V({L.down_b});
        b.ln1 = V({L.attn_norm}); b.ln1_b = V({L.attn_norm_b}); b.ln2 = V({L.out_norm}); b.ln2_b = V({L.out_norm_b});
        m.blocks.push_back(b);
    }
    tlm::Status s;
    {
        std::lock_guard<std::recursive_mutex> lk(device_mutex());
        s = tlm::embed_open(card, m, n_ctx_, own_);
    }
    if (!s.ok()) { std::fprintf(stderr, "embeddings: our own kernels can't take this model (%s)\n", s.why.c_str()); return false; }
    if (type_embd_) type_row_ = floats(type_embd_, E);                        // every token is sentence A (type 0)
    if (pos_embd_) pos_rows_ = floats(pos_embd_, E * n_ctx_);
    bytes_of(tok_embd_);
    rows_raw_ = std::move(raw);
    std::fprintf(stderr, "embeddings: read on the card by our own code, %.0f MB there\n", (double)tlm::embed_need(m, n_ctx_) / 1048576.0);
    return true;
#else
    (void)card; (void)path;
    return false;
#endif
}

// The blocks in RAM, in the file's own types where our products read them, else as floats.
bool Encoder::own_open_cpu(const std::string& path, bool exact) {
#if defined(TIERLM_Q4X_ENGINE)
    const int64_t E = n_embd_, F = layers_[0].up->ne[1];
    auto mat = [](const Tensor* t, int64_t k, int64_t m) { return t && t->ne[0] == k && t->ne[1] == m && tmem::count(t) == k * m; };
    auto vec = [](const Tensor* t, int64_t n) { return !t || tmem::count(t) == n; };
    bool ok = tok_embd_->ne[0] == E && vec(embd_norm_, E) && vec(embd_norm_b_, E) && (!pos_embd_ || (pos_embd_->ne[0] == E && pos_embd_->ne[1] >= n_ctx_)) && (!type_embd_ || type_embd_->ne[0] == E);
    for (const Layer& L : layers_)
        ok = ok && (L.qkv ? mat(L.qkv, E, 3 * E) && vec(L.qkv_b, 3 * E) : mat(L.q, E, E) && mat(L.k, E, E) && mat(L.v, E, E) && vec(L.q_b, E) && vec(L.k_b, E) && vec(L.v_b, E)) && mat(L.o, E, E) &&
             vec(L.o_b, E) && vec(L.attn_norm, E) && vec(L.attn_norm_b, E) && mat(L.up, E, F) && vec(L.up_b, F) && (!L.gate || mat(L.gate, E, F)) && mat(L.down, F, E) && vec(L.down_b, E) &&
             vec(L.out_norm, E) && vec(L.out_norm_b, E);
    if (!ok) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    auto bytes_of = [&](const Tensor* t, int& type) {                    // as the file has it (wt_ says floats when exact)
        const int64_t i = gg::find_tensor(gguf_, t->name);
        type = (int)gg::tensor_type(gguf_, i);
        std::vector<uint8_t> raw(tmem::row_bytes((NumType)type, tmem::count(t)));
        f.seekg((std::streamoff)(gg::data_offset(gguf_) + gg::tensor_offset(gguf_, i)));
        if (!f.read((char*)raw.data(), (std::streamsize)raw.size())) throw std::runtime_error("embedding model file is cut short");
        return raw;
    };
    auto floats = [&](const Tensor* t, int64_t n) {                      // its first n numbers
        std::vector<float> v;
        if (!t) return v;
        int type = 0;
        const std::vector<uint8_t> raw = bytes_of(t, type);
        v.resize((size_t)n);
        if (!tmem::unpack((NumType)type, raw.data(), v.data(), n)) throw std::runtime_error(std::string("can't read ") + t->name);
        return v;
    };
    auto M = [&](const Tensor* t, const Tensor* b) {
        tlm::EmbCpuMat w;
        if (!t) return w;
        const int64_t n = t->ne[0];
        w.rows = (int)t->ne[1];
        w.data = bytes_of(t, w.type);
        if (exact || !tlm::embed_cpu_type(w.type, (int)n)) {
            std::vector<uint8_t> v((size_t)(n * w.rows) * 4);
            if (!tmem::unpack((NumType)w.type, w.data.data(), (float*)v.data(), n * w.rows)) throw std::runtime_error(std::string("can't read ") + t->name);
            w.data = std::move(v); w.type = 0; w.rs = (size_t)n * 4;
        } else w.rs = tmem::row_bytes((NumType)w.type, n);
        if (b) w.bias = floats(b, tmem::count(b));
        return w;
    };
    tlm::EmbCpuModel m;
    m.E = (int)E; m.H = n_head_; m.FF = (int)F; m.eps = eps_; m.rope_base = rope_ ? rope_base_ : 0.0f;
    m.ln = floats(embd_norm_, E); m.ln_b = floats(embd_norm_b_, E);
    for (const Layer& L : layers_) {
        tlm::EmbCpuBlock b;
        if (L.qkv) b.qkv.push_back(M(L.qkv, L.qkv_b));
        else { b.qkv.push_back(M(L.q, L.q_b)); b.qkv.push_back(M(L.k, L.k_b)); b.qkv.push_back(M(L.v, L.v_b)); }
        b.out = M(L.o, L.o_b); b.up = M(L.up, L.up_b); b.gate = M(L.gate, nullptr); b.down = M(L.down, L.down_b);
        b.ln1 = floats(L.attn_norm, E); b.ln1_b = floats(L.attn_norm_b, E); b.ln2 = floats(L.out_norm, E); b.ln2_b = floats(L.out_norm_b, E);
        m.blocks.push_back(std::move(b));
    }
    const tlm::Status s = tlm::embed_open_cpu(std::move(m), own_);
    if (!s.ok()) { std::fprintf(stderr, "embeddings: our own processor code can't take this model (%s)\n", s.why.c_str()); return false; }
    if (type_embd_) type_row_ = floats(type_embd_, E);
    if (pos_embd_) pos_rows_ = floats(pos_embd_, E * n_ctx_);
    rows_raw_ = bytes_of(tok_embd_, rows_type_);
    own_cpu_ = true;
    std::fprintf(stderr, "embeddings: read on the processor by our own code%s\n", exact ? ", every matrix as floats" : "");
    return true;
#else
    (void)path; (void)exact;
    return false;
#endif
}

std::vector<float> Encoder::embed(const std::vector<int32_t>& ids_in, int n_threads) {
    if (ids_in.empty()) throw std::runtime_error("nothing to embed");
    std::vector<int32_t> ids(ids_in.begin(), ids_in.begin() + std::min<size_t>(ids_in.size(), (size_t)n_ctx_));
    const int n = (int)ids.size(), E = n_embd_;
#if defined(TIERLM_Q4X_ENGINE)
    if (own_) {
        std::vector<float> x((size_t)E * n), out((size_t)E * n);
        const NumType tt = own_cpu_ ? (NumType)rows_type_ : tok_embd_->type;
        const size_t rb = tmem::row_bytes(tt, E);
        for (int i = 0; i < n; ++i) {
            if (ids[(size_t)i] < 0 || ids[(size_t)i] >= tok_embd_->ne[1]) throw std::runtime_error("token id out of range");
            float* o = x.data() + (size_t)i * E;
            tmem::unpack(tt, rows_raw_.data() + (size_t)ids[(size_t)i] * rb, o, E);
            if (!type_row_.empty()) for (int k = 0; k < E; ++k) o[k] += type_row_[(size_t)k];
            if (!pos_rows_.empty()) for (int k = 0; k < E; ++k) o[k] += pos_rows_[(size_t)i * E + k];
        }
        std::lock_guard<std::recursive_mutex> lk(device_mutex());
        own_->threads(n_threads);
        const tlm::Status s = own_->run(x.data(), n, out.data());
        if (!s.ok()) throw std::runtime_error("embedding failed: " + s.why);
        return pooled(out, n);
    }
#endif
    throw std::runtime_error("this build has no engine for embedding models");
}

std::vector<float> Encoder::pooled(const std::vector<float>& hid, int n) const {
    const int E = n_embd_;
    std::vector<float> out(E, 0.0f);
    if (pooling_ == Pooling::Cls) std::copy(hid.begin(), hid.begin() + E, out.begin());
    else if (pooling_ == Pooling::Last) std::copy(hid.end() - E, hid.end(), out.begin());
    else {
        for (int t = 0; t < n; ++t) for (int i = 0; i < E; ++i) out[i] += hid[(size_t)t * E + i];
        for (float& v : out) v /= (float)n;
    }
    return out;
}

}
