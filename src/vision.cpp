#include "tmem.h"
#include "bf16_q8.h"
#include "vision.h"
#include "backends.h"
#include "gguf_read.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>
#if defined(TIERLM_Q4X_ENGINE)
#include "tlm/backend.h"
#include "tlm/vision.h"
#endif

namespace tierlm {

namespace {

struct Keys {
    gg::File* g;
    std::string str(const std::string& k) const {
        int64_t id = gg::find_key(g, k.c_str());
        return id >= 0 && gg::kv_type(g, id) == gg::Str ? gg::val_str(g, id) : "";
    }
    double num(const std::string& k, double def) const {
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
            case gg::Bool: return gg::val_bool(g, id) ? 1 : 0;
            default: return def;
        }
    }
    // A count or size: whole, and clamped so a made-up value can't overflow the conversion (the checks below refuse it).
    int inum(const std::string& k, int def) const {
        const double v = num(k, def);
        return std::isfinite(v) ? (int)std::max(-1e9, std::min(1e9, v)) : -1;
    }
    bool floats(const std::string& k, float* out, int n) const {
        int64_t id = gg::find_key(g, k.c_str());
        if (id < 0 || gg::kv_type(g, id) != gg::Arr || gg::arr_type(g, id) != gg::F32 ||
            (int)gg::arr_len(g, id) != n) return false;
        std::memcpy(out, gg::arr_data(g, id), sizeof(float) * n);
        return true;
    }
};

std::string projector_of(const Keys& k) {
    std::string p = k.str("clip.vision.projector_type");
    return p.empty() ? k.str("clip.projector_type") : p;
}

// Bicubic resize of float RGB (interleaved), separable, with the filter widened when shrinking so every source
// pixel counts (as PIL's and torchvision's antialiased bicubic do; a = -0.5).
std::vector<float> resize_bicubic(const std::vector<float>& src, int sw, int sh, int dw, int dh) {
    auto cubic = [](double x) {
        const double a = -0.5;
        x = std::fabs(x);
        if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
        if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
        return 0.0;
    };
    struct Tap { int first = 0; std::vector<float> w; };
    auto taps = [&](int in, int out) {
        std::vector<Tap> t(out);
        const double scale = (double)in / out, support = 2.0 * std::max(1.0, scale), fs = std::max(1.0, scale);
        for (int i = 0; i < out; ++i) {
            const double center = (i + 0.5) * scale;
            int lo = (int)std::floor(center - support + 0.5), hi = (int)std::floor(center + support + 0.5);
            lo = std::max(lo, 0); hi = std::min(hi, in);
            double sum = 0;
            std::vector<double> w;
            for (int j = lo; j < hi; ++j) { w.push_back(cubic((j - center + 0.5) / fs)); sum += w.back(); }
            t[i].first = lo;
            for (double v : w) t[i].w.push_back((float)(sum != 0 ? v / sum : 0));
        }
        return t;
    };
    const auto tx = taps(sw, dw), ty = taps(sh, dh);
    std::vector<float> mid((size_t)dw * sh * 3), out((size_t)dw * dh * 3);
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < dw; ++x) {
            float acc[3] = {0, 0, 0};
            const Tap& t = tx[x];
            for (size_t k = 0; k < t.w.size(); ++k) {
                const float* p = &src[((size_t)y * sw + t.first + k) * 3];
                for (int c = 0; c < 3; ++c) acc[c] += t.w[k] * p[c];
            }
            for (int c = 0; c < 3; ++c) mid[((size_t)y * dw + x) * 3 + c] = acc[c];
        }
    for (int y = 0; y < dh; ++y) {
        const Tap& t = ty[y];
        for (int x = 0; x < dw; ++x) {
            float acc[3] = {0, 0, 0};
            for (size_t k = 0; k < t.w.size(); ++k) {
                const float* p = &mid[((size_t)(t.first + k) * dw + x) * 3];
                for (int c = 0; c < 3; ++c) acc[c] += t.w[k] * p[c];
            }
            for (int c = 0; c < 3; ++c) out[((size_t)y * dw + x) * 3 + c] = std::min(255.0f, std::max(0.0f, acc[c]));
        }
    }
    return out;
}

// One tensor of the file as floats (F32, F16 or BF16).
std::vector<float> read_floats(std::ifstream& f, gg::File* g, const char* name, Tensor* t) {
    const int64_t i = gg::find_tensor(g, name);
    if (i < 0 || !t) throw std::runtime_error(std::string("vision file is missing ") + name);
    std::vector<char> raw(tmem::bytes(t));
    f.seekg((std::streamoff)(gg::data_offset(g) + gg::tensor_offset(g, i)));
    if (!f.read(raw.data(), (std::streamsize)raw.size())) throw std::runtime_error("vision file is cut short");
    const int64_t n = tmem::count(t);
    if (raw.size() < (size_t)n * tmem::type_bytes(t->type)) throw std::runtime_error(std::string("vision file: the wrong size for ") + name);
    std::vector<float> out(n);
    if (t->type == NT_F32) std::memcpy(out.data(), raw.data(), sizeof(float) * n);
    else if (t->type == NT_F16) for (int64_t k = 0; k < n; ++k) out[k] = float_of_half(((const uint16_t*)raw.data())[k]);
    else if (t->type == NT_BF16) for (int64_t k = 0; k < n; ++k) out[k] = float_of_bf16(((const uint16_t*)raw.data())[k]);
    else throw std::runtime_error(std::string("vision file: unexpected type for ") + name);
    return out;
}

// Many floats to half floats, on several threads (a vision file has 440 million).
void many_halves(const float* x, uint16_t* o, int64_t n) {
    const int64_t k = std::max(1u, std::min(8u, std::thread::hardware_concurrency())), step = n / k + 1;
    std::vector<std::thread> ts;
    for (int64_t a = step; a < n; a += step) ts.emplace_back([=] { halves_of(x + a, o + a, std::min(step, n - a)); });
    halves_of(x, o, std::min(step, n));
    for (auto& t : ts) t.join();
}

}   // namespace

bool is_vision_file(const std::string& path, std::string* why) {
    gg::File* g = gg::open(path);
    if (!g) { if (why) *why = "not a GGUF file"; return false; }
    Keys k{g};
    const bool clip = k.str("general.architecture") == "clip";
    const std::string p = projector_of(k);
    gg::close(g);
    if (!clip) { if (why) *why = "not a vision (mmproj) file"; return false; }
    if (p != "qwen3vl_merger") { if (why) *why = "vision file of type '" + p + "', not supported yet"; return false; }
    return true;
}

Vision::~Vision() {
    tmem::place_free(wbuf_);
    if (gguf_) gg::close(gguf_);
}

std::unique_ptr<Vision> Vision::load(const std::string& path, const std::string& device) {
    std::unique_ptr<Vision> v(new Vision());
    std::string why;
    v->gguf_ = gg::open(path, &why);
    if (!v->gguf_) throw std::runtime_error("failed to read GGUF: " + why);
    v->wt_.add_all(v->gguf_);
    gg::File* g = v->gguf_;
    Keys k{g};
    if (k.str("general.architecture") != "clip") throw std::runtime_error("not a vision (mmproj) file");
    const std::string proj = projector_of(k);
    if (proj != "qwen3vl_merger") throw std::runtime_error("vision file of type '" + proj + "' is not supported yet");
    if (k.num("clip.has_vision_encoder", 1) == 0) throw std::runtime_error("the file has no vision encoder");
    v->n_embd_ = k.inum("clip.vision.embedding_length", 0);
    v->n_head_ = k.inum("clip.vision.attention.head_count", 0);
    v->n_ff_ = k.inum("clip.vision.feed_forward_length", 0);
    v->patch_ = k.inum("clip.vision.patch_size", 16);
    v->merge_ = k.inum("clip.vision.spatial_merge_size", 2);
    v->out_dim_ = k.inum("clip.vision.projection_dim", 0);
    v->eps_ = (float)k.num("clip.vision.attention.layer_norm_epsilon", 1e-6);
    const int n_block = k.inum("clip.vision.block_count", 0);
    if (v->patch_ < 1 || v->patch_ > 1024 || n_block > 1024 || v->n_embd_ > (1 << 16) || v->n_ff_ < 0 || v->n_ff_ > (1 << 20) ||
        v->out_dim_ > (1 << 20) || !std::isfinite(v->eps_))
        throw std::runtime_error("vision file with incomplete or unexpected settings");
    k.floats("clip.vision.image_mean", v->mean_, 3);
    k.floats("clip.vision.image_std", v->std_, 3);
    const int unit = v->patch_ * v->merge_;                      // pixels per image word, per side
    const double minp = std::min(k.num("clip.vision.image_min_pixels", 0), 1e12), maxp = std::min(k.num("clip.vision.image_max_pixels", 0), 1e12);
    if (minp > 0) v->min_tokens_ = std::max(1, (int)(minp / (unit * unit)));
    if (maxp > 0) v->max_tokens_ = std::max(v->min_tokens_, (int)(maxp / (unit * unit)));
    if (v->n_embd_ <= 0 || v->n_head_ <= 0 || n_block <= 0 || v->n_embd_ % v->n_head_ || v->out_dim_ <= 0 || v->merge_ != 2)
        throw std::runtime_error("vision file with incomplete or unexpected settings");
    if (k.num("clip.vision.is_deepstack_layers", 0) != 0) {
        const int64_t id = gg::find_key(g, "clip.vision.is_deepstack_layers");
        if (id >= 0 && gg::kv_type(g, id) == gg::Arr && gg::arr_type(g, id) == gg::Bool) {
            const bool* d = (const bool*)gg::arr_data(g, id);
            for (size_t i = 0; i < gg::arr_len(g, id); ++i)
                if (d[i]) throw std::runtime_error("Qwen3-VL DeepStack vision files are not supported yet");
        }
    }

    auto T = [&](const std::string& name, bool need) -> Tensor* {
        Tensor* t = v->wt_.find(name.c_str());
        if (!t && need) throw std::runtime_error("vision file is missing " + name);
        return t;
    };
    Tensor* pw0 = T("v.patch_embd.weight", true);
    Tensor* pw1 = T("v.patch_embd.weight.1", false);
    v->patch_b_ = T("v.patch_embd.bias", false);
    v->pos_ = T("v.position_embd.weight", true);
    v->pos_side_ = (int)std::lround(std::sqrt((double)v->pos_->ne[1]));
    if (v->pos_side_ * v->pos_side_ != v->pos_->ne[1] || v->pos_->ne[0] != v->n_embd_)
        throw std::runtime_error("vision file: unexpected position table");
    v->post_ln_ = T("v.post_ln.weight", true); v->post_ln_b_ = T("v.post_ln.bias", false);
    v->mm0_ = T("mm.0.weight", true); v->mm0_b_ = T("mm.0.bias", false);
    v->mm2_ = T("mm.2.weight", true); v->mm2_b_ = T("mm.2.bias", false);
    for (int il = 0; il < n_block; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        Block B;
        B.ln1 = T(b + "ln1.weight", true);       B.ln1_b = T(b + "ln1.bias", false);
        B.qkv = T(b + "attn_qkv.weight", true);  B.qkv_b = T(b + "attn_qkv.bias", false);
        B.out = T(b + "attn_out.weight", true);  B.out_b = T(b + "attn_out.bias", false);
        B.ln2 = T(b + "ln2.weight", true);       B.ln2_b = T(b + "ln2.bias", false);
        B.up = T(b + "ffn_up.weight", true);     B.up_b = T(b + "ffn_up.bias", false);
        B.down = T(b + "ffn_down.weight", true); B.down_b = T(b + "ffn_down.bias", false);
        v->blocks_.push_back(B);
    }
    for (Tensor* t : v->wt_) v->weight_bytes_ += tmem::bytes(t);

    // ---- the card: the chat model's, else the best one ----
    load_backends();
    std::string name = device;
    if (name.rfind("auto:", 0) == 0) name = name.substr(5);
    Device* d = name == "auto" || name == "gpu" || name == "cpu" ? nullptr : tmem::dev_by_name(name.c_str());
    if (!d || !d->card) {
        size_t most = 0;
        for (const DevType want : {DevType::Gpu, DevType::Igpu})
            for (size_t i = 0; i < tmem::dev_count() && (!d || !d->card || d->type == want); ++i) {
                Device* c = tmem::dev_get(i);
                size_t free = 0, total = 0;
                if (c->type != want) continue;
                tmem::dev_memory(c, &free, &total);
                if (!d || !d->card || free > most) { d = c; most = free; }
            }
    }
    if (!d || !d->card) throw std::runtime_error("reading pictures needs an NVIDIA or AMD graphics card");
    if (!v->own_shapes()) throw std::runtime_error("this vision file's sizes or number types aren't supported yet");
    v->card_ = d;
    v->weight_bytes_ = 0;
    for (Tensor* t : v->matrices()) tmem::shape(*t, NT_F16, 4, std::vector<int64_t>(t->ne, t->ne + 4).data());
    for (Tensor* t : v->wt_) v->weight_bytes_ += tmem::bytes(t);
    v->device_name_ = std::string(tmem::dev_name(d)) + " (" + tmem::dev_about(d) + "), the weights in RAM";

    // ---- the weights. The patch layer is a 3D convolution over two copies of the image (Qwen treats a
    // image as a 2-frame video); with both frames the same, that is one 2D convolution with the two halves of
    // the kernel added, kept here as a plain matrix [3*16*16, n_embd]. ----
    {
        std::lock_guard<std::recursive_mutex> lk(device_mutex());
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        std::vector<float> pw = read_floats(f, g, "v.patch_embd.weight", pw0);
        if (pw1) {
            const std::vector<float> b = read_floats(f, g, "v.patch_embd.weight.1", pw1);
            if (b.size() != pw.size()) throw std::runtime_error("vision file: patch weights don't match");
            for (size_t i = 0; i < pw.size(); ++i) pw[i] += b[i];
        }
        const int pin = 3 * v->patch_ * v->patch_;
        if ((int64_t)pw.size() != (int64_t)pin * v->n_embd_) throw std::runtime_error("vision file: unexpected patch weights");
        v->patch_h_.resize(pw.size());
        many_halves(pw.data(), v->patch_h_.data(), (int64_t)pw.size());

        // everything else straight from the file (the two patch halves too: small, and not used)
        v->wbuf_ = tmem::place_all(tmem::dev_host_kind(d), v->wt_.data(), (int)v->wt_.size());
        if (!v->wbuf_) throw std::runtime_error("not enough memory for the vision model");
        const size_t data0 = gg::data_offset(g);
        std::vector<char> buf;
        for (int64_t i = 0; i < gg::n_tensors(g); ++i) {
            Tensor* t = v->wt_.find(gg::tensor_name(g, i));
            if (!t) continue;
            if (t->type == NT_F16) {           // (the file's own type may be another)
                const NumType ft = (NumType)gg::tensor_type(g, i);
                Tensor as = *t;
                tmem::shape(as, ft, 4, t->ne);   // (all four steps: with the last two set equal, an F16 file's patch weights, the one 4-part tensor, were read past their end)
                const std::vector<float> x = read_floats(f, g, gg::tensor_name(g, i), &as);
                many_halves(x.data(), (uint16_t*)t->data, (int64_t)x.size());
                continue;
            }
            buf.resize(tmem::bytes(t));
            f.seekg((std::streamoff)(data0 + gg::tensor_offset(g, i)));
            if (!f.read(buf.data(), (std::streamsize)buf.size())) throw std::runtime_error("vision file is cut short");
            tmem::write(t, buf.data(), 0, buf.size());
        }
    }
    return v;
}

// The matrices our own code multiplies with.
std::vector<Tensor*> Vision::matrices() const {
    std::vector<Tensor*> m = { mm0_, mm2_ };
    for (const Block& b : blocks_) m.insert(m.end(), { b.qkv, b.out, b.up, b.down });
    return m;
}

#if defined(TIERLM_Q4X_ENGINE)
static tlm::VisModel vis_model(int E, int H, int F, int in, int out, int merge) {
    tlm::VisModel m;
    m.E = E; m.H = H; m.FF = F; m.in = in; m.out = out; m.merge = merge;
    m.blocks.resize(1);
    return m;
}
#endif

bool Vision::own_shapes() const {
#if defined(TIERLM_Q4X_ENGINE)
    if (!tlm::vision_fits(vis_model(n_embd_, n_head_, n_ff_, 3 * patch_ * patch_, out_dim_, merge_))) return false;
    const int64_t E = n_embd_, F = n_ff_, EM = E * merge_ * merge_;
    auto mat = [](const Tensor* t, int64_t k, int64_t m) {
        return (t->type == NT_F32 || t->type == NT_F16 || t->type == NT_BF16) && t->ne[0] == k && t->ne[1] == m && tmem::count(t) == k * m;
    };
    auto vec = [](const Tensor* t, int64_t n) { return !t || (t->type == NT_F32 && tmem::count(t) == n); };
    bool ok = pos_->type == NT_F32 && vec(patch_b_, E) && vec(post_ln_, E) && vec(post_ln_b_, E) && mat(mm0_, EM, EM) && vec(mm0_b_, EM) &&
              mat(mm2_, EM, out_dim_) && vec(mm2_b_, out_dim_);
    for (const Block& b : blocks_)
        ok = ok && vec(b.ln1, E) && vec(b.ln1_b, E) && mat(b.qkv, E, 3 * E) && vec(b.qkv_b, 3 * E) && mat(b.out, E, E) && vec(b.out_b, E) && vec(b.ln2, E) && vec(b.ln2_b, E) &&
             mat(b.up, E, F) && vec(b.up_b, F) && mat(b.down, F, E) && vec(b.down_b, E);
    return ok;
#else
    return false;
#endif
}

// The picture on the card. Throws when the card has no room for it now, or it failed.
void Vision::encode_own(const Prepared& p, const int32_t* rows, const int32_t* cols, const int32_t* idx, const float* tap, float* out) {
#if defined(TIERLM_Q4X_ENGINE)
    tlm::VisModel m = vis_model(n_embd_, n_head_, n_ff_, 3 * patch_ * patch_, out_dim_, merge_);
    auto H = [](const Tensor* t) { return (const uint16_t*)t->data; };
    auto F = [](const Tensor* t) { return t ? (const float*)t->data : nullptr; };
    m.positions = pos_side_ * pos_side_; m.eps = eps_; m.rope_base = rope_base_;
    m.patch = patch_h_.data(); m.patch_b = F(patch_b_); m.pos = F(pos_);
    m.post = F(post_ln_); m.post_b = F(post_ln_b_);
    m.mm0 = H(mm0_); m.mm0_b = F(mm0_b_); m.mm2 = H(mm2_); m.mm2_b = F(mm2_b_);
    m.blocks.clear();
    for (const Block& b : blocks_)
        m.blocks.push_back({ H(b.qkv), H(b.out), H(b.up), H(b.down), F(b.ln1), F(b.ln1_b), F(b.qkv_b), F(b.out_b), F(b.ln2), F(b.ln2_b), F(b.up_b), F(b.down_b) });
    tlm::VisPicture q;
    q.N = p.gh * p.gw; q.patches = p.patches.data(); q.rows = rows; q.cols = cols; q.tap_idx = idx; q.tap_w = tap;
    const size_t need = tlm::vision_need(m, q.N);
    size_t free = 0, total = 0;
    tmem::dev_memory(card_, &free, &total);
    if (free < need + ((size_t)32 << 20))                                 // (Windows would move other memory of the card out to RAM for it)
        throw std::runtime_error("this image needs " + std::to_string(need >> 20) + " MB of the graphics card's memory, and " + std::to_string(free >> 20) + " MB is free");
    const tlm::Status s = tlm::vision_read(card_->index, m, q, out);
    if (!s.ok()) throw std::runtime_error("reading the image failed: " + s.why);
#else
    (void)p; (void)rows; (void)cols; (void)idx; (void)tap; (void)out;
#endif
}

void Vision::resized(int width, int height, int max_tokens, int& rw, int& rh) const {
    const int unit = patch_ * merge_;
    const double maxp = (double)(max_tokens > 0 ? std::min(max_tokens, max_tokens_) : max_tokens_) * unit * unit;
    const double minp = (double)min_tokens_ * unit * unit;
    // Qwen's smart resize: the nearest multiples of 32, then scaled down (or up) to the pixel limits.
    const double h = height, w = width;
    rh = std::max(unit, (int)std::lround(h / unit) * unit); rw = std::max(unit, (int)std::lround(w / unit) * unit);
    if ((double)rh * rw > maxp) {
        const double beta = std::sqrt(h * w / maxp);
        rh = std::max(unit, (int)std::floor(h / beta / unit) * unit);
        rw = std::max(unit, (int)std::floor(w / beta / unit) * unit);
    } else if ((double)rh * rw < minp) {
        const double beta = std::sqrt(minp / (h * w));
        rh = (int)std::ceil(h * beta / unit) * unit;
        rw = (int)std::ceil(w * beta / unit) * unit;
    }
}

int Vision::tokens_for(int width, int height, int max_tokens) const {
    if (width <= 0 || height <= 0) return 0;
    int rw = 0, rh = 0;
    resized(width, height, max_tokens, rw, rh);
    return (rw / (patch_ * merge_)) * (rh / (patch_ * merge_));
}

Vision::Prepared Vision::prepare(const Image& img, int max_tokens) const {
    if (img.width <= 0 || img.height <= 0 || img.rgb.size() != (size_t)img.width * img.height * 3)
        throw std::runtime_error("empty image");
    if (std::max(img.width, img.height) > 200 * std::min(img.width, img.height))
        throw std::runtime_error("image is too long and thin (more than 200:1)");
    int rw = 0, rh = 0;
    resized(img.width, img.height, max_tokens, rw, rh);
    std::vector<float> src(img.rgb.begin(), img.rgb.end());
    const std::vector<float> px = (rh == img.height && rw == img.width) ? src : resize_bicubic(src, img.width, img.height, rw, rh);
    Prepared p;
    p.width = rw; p.height = rh; p.gh = rh / patch_; p.gw = rw / patch_;
    const int P = patch_, M = merge_, per = 3 * P * P;
    p.patches.resize((size_t)p.gh * p.gw * per);
    // Order: merge blocks row by row; inside a block its 2x2 patches row by row; inside a patch channel, row,
    // column (the layout of the patch layer's weights).
    size_t n = 0;
    for (int by = 0; by < p.gh / M; ++by)
        for (int bx = 0; bx < p.gw / M; ++bx)
            for (int iy = 0; iy < M; ++iy)
                for (int ix = 0; ix < M; ++ix) {
                    float* out = &p.patches[n++ * per];
                    const int y0 = (by * M + iy) * P, x0 = (bx * M + ix) * P;
                    for (int c = 0; c < 3; ++c)
                        for (int y = 0; y < P; ++y)
                            for (int x = 0; x < P; ++x)
                                out[(c * P + y) * P + x] = (px[((size_t)(y0 + y) * rw + x0 + x) * 3 + c] / 255.0f - mean_[c]) / std_[c];
                }
    return p;
}

std::vector<float> Vision::encode(const Prepared& p) {
    const int N = p.gh * p.gw, M = merge_, per = 3 * patch_ * patch_;
    if (N <= 0 || (int)p.patches.size() != N * per) throw std::runtime_error("image not prepared");
    // Where each patch is (row, column), in the order of the patches.
    std::vector<int32_t> rows(N), cols(N);
    {
        int n = 0;
        for (int by = 0; by < p.gh / M; ++by)
            for (int bx = 0; bx < p.gw / M; ++bx)
                for (int iy = 0; iy < M; ++iy)
                    for (int ix = 0; ix < M; ++ix) { rows[n] = by * M + iy; cols[n] = bx * M + ix; ++n; }
    }
    // The learned 48x48 position table, resampled to this grid (bilinear, corners aligned): 4 rows and weights
    // per patch.
    std::vector<int32_t> pidx(4 * (size_t)N);
    std::vector<float> pw(4 * (size_t)N);
    {
        const int S = pos_side_;
        auto axis = [&](int i, int size, int& a, int& b, float& wa, float& wb) {
            const double src = size > 1 ? (double)i * (S - 1) / (size - 1) : 0.0;
            const int f = (int)std::floor(src);
            const double d = src - f;
            a = std::min(f, S - 1); b = std::min(f + 1, S - 1);
            wa = (float)(1 - d); wb = (float)d;
        };
        for (int n = 0; n < N; ++n) {
            int r0, r1, c0, c1; float wr0, wr1, wc0, wc1;
            axis(rows[n], p.gh, r0, r1, wr0, wr1);
            axis(cols[n], p.gw, c0, c1, wc0, wc1);
            const int32_t id[4] = { r0 * S + c0, r0 * S + c1, r1 * S + c0, r1 * S + c1 };
            const float w[4] = { wr0 * wc0, wr0 * wc1, wr1 * wc0, wr1 * wc1 };
            for (int k = 0; k < 4; ++k) { pidx[(size_t)k * N + n] = id[k]; pw[(size_t)k * N + n] = w[k]; }
        }
    }
    std::vector<float> words((size_t)out_dim_ * (N / (M * M)));
    std::lock_guard<std::recursive_mutex> lk(device_mutex());
    encode_own(p, rows.data(), cols.data(), pidx.data(), pw.data(), words.data());
    return words;
}

}
