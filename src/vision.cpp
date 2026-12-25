#include "bf16_q8.h"
#include "card_mem.h"
#include "vision.h"
#include "backends.h"
#include "ggml.h"
#include "ggml-backend.h"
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
std::vector<float> read_floats(std::ifstream& f, gg::File* g, const char* name, ggml_tensor* t) {
    const int64_t i = gg::find_tensor(g, name);
    if (i < 0 || !t) throw std::runtime_error(std::string("vision file is missing ") + name);
    std::vector<char> raw(ggml_nbytes(t));
    f.seekg((std::streamoff)(gg::data_offset(g) + gg::tensor_offset(g, i)));
    if (!f.read(raw.data(), (std::streamsize)raw.size())) throw std::runtime_error("vision file is cut short");
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) std::memcpy(out.data(), raw.data(), sizeof(float) * n);
    else if (t->type == GGML_TYPE_F16) for (int64_t k = 0; k < n; ++k) out[k] = float_of_half(((const uint16_t*)raw.data())[k]);
    else if (t->type == GGML_TYPE_BF16) for (int64_t k = 0; k < n; ++k) out[k] = float_of_bf16(((const uint16_t*)raw.data())[k]);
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

// The card's number if our own code reads pictures there (engine/core/vision_gpu.cu), else -1. TIERLM_OWN_PICS=0: ggml's graphs; =1: ours on AMD
// too (never run there, so off by default).
int own_card(ggml_backend_dev_t dev) {
#if defined(TIERLM_Q4X_ENGINE)
    const char* e = std::getenv("TIERLM_OWN_PICS");
    if (!dev || (e && !std::strcmp(e, "0")) || std::getenv("TIERLM_VISION_EXACT") || std::getenv("TIERLM_VISION_NO_HELP")) return -1;
    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || std::getenv("GGML_CUDA_DEVICES")) return -1;
    const char* dn = ggml_backend_dev_name(dev);
    if ((std::strncmp(dn, "CUDA", 4) && std::strncmp(dn, "ROCm", 4)) || dn[4] < '0' || dn[4] > '9') return -1;
    const int n = std::atoi(dn + 4);
    tlm::Backend* b = nullptr;
    if (!tlm::open_backend(n, &b).ok() || (!e && b->info().vendor != tlm::Vendor::Nvidia)) return -1;
    return n;
#else
    (void)dev;
    return -1;
#endif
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
    if (sched_) ggml_backend_sched_free(sched_);
    if (sched_help_) ggml_backend_sched_free(sched_help_);
    if (help_) ggml_backend_free(help_);
    if (wbuf_) ggml_backend_buffer_free(wbuf_);
    if (xbuf_) ggml_backend_buffer_free(xbuf_);
    if (main_ && main_ != cpu_) ggml_backend_free(main_);
    if (cpu_) { forget_cpu_backend(cpu_); ggml_backend_free(cpu_); }
    if (gguf_) gg::close(gguf_);
}

std::unique_ptr<Vision> Vision::load(const std::string& path, const std::string& device, size_t keep) {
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

    auto T = [&](const std::string& name, bool need) -> ggml_tensor* {
        ggml_tensor* t = v->wt_.find(name.c_str());
        if (!t && need) throw std::runtime_error("vision file is missing " + name);
        return t;
    };
    ggml_tensor* pw0 = T("v.patch_embd.weight", true);
    ggml_tensor* pw1 = T("v.patch_embd.weight.1", false);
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
    for (ggml_tensor* t : v->wt_) v->weight_bytes_ += ggml_nbytes(t);

    // ---- the device: a GPU with room to spare, else the CPU ----
    load_backends();
    v->cpu_ = cpu_backend_init();
    if (!v->cpu_) throw std::runtime_error("failed to start the CPU backend");
    v->main_ = v->cpu_;
    ggml_backend_dev_t dev = nullptr;
    static const bool force_ram = std::getenv("TIERLM_VISION_RAM") != nullptr;   // tests: as if no GPU had room for it
    // "auto:<device>": the chat model's GPU (as "CUDA0"): the image reader goes on it when there's room, else stays in
    // RAM with that GPU helping. Never another, slower chip (a laptop's built-in graphics would be chosen otherwise:
    // it has shared memory to spare, but reads an image slower than the CPU with the real GPU helping).
    ggml_backend_dev_t pref = nullptr;
    std::string mode = device;
    if (device.rfind("auto:", 0) == 0) {
        pref = ggml_backend_dev_by_name(device.substr(5).c_str());
        mode = "auto";
    }
    const size_t need = v->weight_bytes_ + ((size_t)1536 << 20);              // weights + working memory for a page
    auto room = [&](ggml_backend_dev_t d) { size_t free = 0, total = 0; card_room(d, &free, &total); return free; };
    // Without a chat-model GPU: the best discrete GPU; built-in graphics only when there is no discrete one.
    auto best_gpu = [&](bool need_room) -> ggml_backend_dev_t {
        bool any_discrete = false;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) any_discrete |= ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
        ggml_backend_dev_t best = nullptr;
        size_t most = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const auto t = ggml_backend_dev_type(d);
            if (t != GGML_BACKEND_DEVICE_TYPE_GPU && !(t == GGML_BACKEND_DEVICE_TYPE_IGPU && !any_discrete)) continue;
            const size_t f = room(d);
            if ((!need_room || f >= need) && f > most) { best = d; most = f; }
        }
        return best;
    };
    if (mode == "auto" || mode == "gpu") {
        if (!force_ram) dev = pref ? (room(pref) >= need + keep ? pref : nullptr) : best_gpu(true);
    } else if (mode != "cpu") {
        dev = ggml_backend_dev_by_name(mode.c_str());
        if (!dev) throw std::runtime_error("unknown device '" + mode + "'");
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) dev = nullptr;
    }
    // Our own code: the weights in page-locked RAM as half floats, copied to the card block by block while a picture is read. No VRAM is held between pictures.
    ggml_backend_dev_t odev = mode == "cpu" ? nullptr : dev ? dev : pref ? pref : best_gpu(false);
    if (v->own_shapes()) v->own_dev_ = own_card(odev);
    if (v->own_dev_ >= 0) {
        v->own_card_ = odev;
        v->weight_bytes_ = 0;
        for (ggml_tensor* t : v->matrices()) {
            t->type = GGML_TYPE_F16;
            t->nb[0] = 2; t->nb[1] = 2 * t->ne[0]; t->nb[2] = t->nb[3] = t->nb[1] * t->ne[1];
        }
        for (ggml_tensor* t : v->wt_) v->weight_bytes_ += ggml_nbytes(t);
        v->device_name_ = std::string(ggml_backend_dev_name(odev)) + " (" + ggml_backend_dev_description(odev) + "), our own code, the weights in RAM";
    } else if (dev) {
        v->main_ = ggml_backend_dev_init(dev, nullptr);
        if (!v->main_) throw std::runtime_error(std::string("failed to start ") + ggml_backend_dev_name(dev));
        v->device_name_ = std::string(ggml_backend_dev_name(dev)) + " (" + ggml_backend_dev_description(dev) + ")";
    } else v->device_name_ = "CPU";
    // No room for the weights on a GPU (the chat model fills it): they stay in RAM, but a GPU with a little room
    // still does the heavy work, the weights copied over op by op (ggml's offload of big batches). An image is
    // thousands of patches, so that is far faster than the CPU (seconds instead of a minute). Without room even for
    // that, the CPU does it all (encode() falls back by itself).
    if (v->own_dev_ < 0 && !dev && mode == "auto" && !std::getenv("TIERLM_VISION_NO_HELP")) {
        ggml_backend_dev_t h = pref ? pref : best_gpu(false);
        ggml_backend_t probe = h ? ggml_backend_dev_init(h, nullptr) : nullptr;
        if (probe) {
            ggml_backend_free(probe);
            v->help_dev_ = h;
            v->device_name_ = std::string("CPU + ") + ggml_backend_dev_name(h) + " (" + ggml_backend_dev_description(h) + ")";
        }
    }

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
        v->xt_.room(4);
        v->patch_w_ = v->xt_.add("v.patch_embd.sum", GGML_TYPE_F32, pin, v->n_embd_);
        v->xbuf_ = card_alloc_n(ggml_backend_get_default_buffer_type(v->main_), v->xt_.data(), (int)v->xt_.size(), one_gpu());
        if (!v->xbuf_) throw std::runtime_error("not enough memory for the vision model");
        ggml_backend_buffer_set_usage(v->xbuf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);   // (so a helping GPU may take it)
        ggml_backend_tensor_set(v->patch_w_, pw.data(), 0, sizeof(float) * pw.size());
        if (v->own_dev_ >= 0) { v->patch_h_.resize(pw.size()); many_halves(pw.data(), v->patch_h_.data(), (int64_t)pw.size()); }

        // everything else straight from the file (the two patch halves too: small, and not used)
        ggml_backend_buffer_type_t wt = v->own_dev_ >= 0 ? ggml_backend_dev_host_buffer_type(v->own_card_) : nullptr;
        if (wt) v->wbuf_ = card_alloc_n(wt, v->wt_.data(), (int)v->wt_.size(), one_gpu());
        if (!v->wbuf_) v->wbuf_ = card_alloc_n(ggml_backend_get_default_buffer_type(v->main_), v->wt_.data(), (int)v->wt_.size(), one_gpu());
        if (!v->wbuf_) throw std::runtime_error("not enough memory for the vision model");
        ggml_backend_buffer_set_usage(v->wbuf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const size_t data0 = gg::data_offset(g);
        std::vector<char> buf;
        for (int64_t i = 0; i < gg::n_tensors(g); ++i) {
            ggml_tensor* t = v->wt_.find(gg::tensor_name(g, i));
            if (!t) continue;
            if (v->own_dev_ >= 0 && t->type == GGML_TYPE_F16) {           // (the file's own type may be another)
                const ggml_type ft = (ggml_type)gg::tensor_type(g, i);
                ggml_tensor as = *t;
                as.type = ft; as.nb[0] = ggml_type_size(ft); as.nb[1] = as.nb[0] * as.ne[0]; as.nb[2] = as.nb[3] = as.nb[1] * as.ne[1];
                const std::vector<float> x = read_floats(f, g, gg::tensor_name(g, i), &as);
                many_halves(x.data(), (uint16_t*)t->data, (int64_t)x.size());
                continue;
            }
            buf.resize(ggml_nbytes(t));
            f.seekg((std::streamoff)(data0 + gg::tensor_offset(g, i)));
            if (!f.read(buf.data(), (std::streamsize)buf.size())) throw std::runtime_error("vision file is cut short");
            ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
        }
    }
    if (v->own_dev_ >= 0) return v;                                       // (the processor's scheduler: only if the card ever has no room)
    std::vector<ggml_backend_t> backends;
    if (v->main_ != v->cpu_) backends.push_back(v->main_);
    backends.push_back(v->cpu_);
    v->sched_ = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), 16384, false, true);
    if (!v->sched_) throw std::runtime_error("failed to create the scheduler");
    return v;
}

// The matrices our own code multiplies with.
std::vector<ggml_tensor*> Vision::matrices() const {
    std::vector<ggml_tensor*> m = { mm0_, mm2_ };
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
    auto mat = [](const ggml_tensor* t, int64_t k, int64_t m) {
        return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) && t->ne[0] == k && t->ne[1] == m && ggml_nelements(t) == k * m;
    };
    auto vec = [](const ggml_tensor* t, int64_t n) { return !t || (t->type == GGML_TYPE_F32 && ggml_nelements(t) == n); };
    bool ok = pos_->type == GGML_TYPE_F32 && vec(patch_b_, E) && vec(post_ln_, E) && vec(post_ln_b_, E) && mat(mm0_, EM, EM) && vec(mm0_b_, EM) &&
              mat(mm2_, EM, out_dim_) && vec(mm2_b_, out_dim_);
    for (const Block& b : blocks_)
        ok = ok && vec(b.ln1, E) && vec(b.ln1_b, E) && mat(b.qkv, E, 3 * E) && vec(b.qkv_b, 3 * E) && mat(b.out, E, E) && vec(b.out_b, E) && vec(b.ln2, E) && vec(b.ln2_b, E) &&
             mat(b.up, E, F) && vec(b.up_b, F) && mat(b.down, F, E) && vec(b.down_b, E);
    return ok;
#else
    return false;
#endif
}

// The picture on the card by our own code; false: the card has no room for it now, or it failed (said in the log).
bool Vision::encode_own(const Prepared& p, const int32_t* rows, const int32_t* cols, const int32_t* idx, const float* tap, float* out) {
#if defined(TIERLM_Q4X_ENGINE)
    tlm::VisModel m = vis_model(n_embd_, n_head_, n_ff_, 3 * patch_ * patch_, out_dim_, merge_);
    auto H = [](const ggml_tensor* t) { return (const uint16_t*)t->data; };
    auto F = [](const ggml_tensor* t) { return t ? (const float*)t->data : nullptr; };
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
    card_room(own_card_, &free, &total);
    if (free < need + ((size_t)32 << 20)) {                                // (Windows would move other memory of the card out to RAM for it)
        std::fprintf(stderr, "vision: this image needs %zu MB on the card, %zu MB is free: the processor reads it\n", need >> 20, free >> 20);
        return false;
    }
    const tlm::Status s = tlm::vision_read(own_dev_, m, q, out);
    if (!s.ok()) std::fprintf(stderr, "vision: the card couldn't read this image (%s): the processor reads it\n", s.why.c_str());
    return s.ok();
#else
    (void)p; (void)rows; (void)cols; (void)idx; (void)tap; (void)out;
    return false;
#endif
}

void Vision::release_gpu() {
    std::lock_guard<std::recursive_mutex> lk(device_mutex());
    if (sched_help_) { ggml_backend_sched_free(sched_help_); sched_help_ = nullptr; }
    if (help_) { ggml_backend_free(help_); help_ = nullptr; }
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

std::vector<float> Vision::encode(const Prepared& p, int n_threads) {
    const int N = p.gh * p.gw, E = n_embd_, H = n_head_, hd = E / H, M = merge_, per = 3 * patch_ * patch_;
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
    if (own_dev_ >= 0) {
        std::vector<float> words((size_t)out_dim_ * (N / (M * M)));
        std::lock_guard<std::recursive_mutex> lk(device_mutex());
        last_helped_ = encode_own(p, rows.data(), cols.data(), pidx.data(), pw.data(), words.data());
        if (last_helped_) return words;
    }
    // 2D rotary positions: [rows][columns][0][0], as ggml's vision rope reads them.
    std::vector<int32_t> rpos(4 * (size_t)N, 0);
    for (int n = 0; n < N; ++n) { rpos[n] = rows[n]; rpos[N + n] = cols[n]; }

    const size_t GS = 16384;
    ggml_init_params ip{ ggml_tensor_overhead() * GS + ggml_graph_overhead_custom(GS, false), nullptr, true };
    ggml_context* c = ggml_init(ip);
    ggml_tensor* inp = ggml_new_tensor_2d(c, GGML_TYPE_F32, per, N); ggml_set_input(inp);
    ggml_tensor* pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * N); ggml_set_input(pos);
    ggml_tensor* tap_idx[4]; ggml_tensor* tap_w[4];
    for (int k = 0; k < 4; ++k) {
        tap_idx[k] = ggml_new_tensor_1d(c, GGML_TYPE_I32, N); ggml_set_input(tap_idx[k]);
        tap_w[k] = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, N); ggml_set_input(tap_w[k]);
    }
    auto norm = [&](ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) {
        x = ggml_mul(c, ggml_norm(c, x, eps_), w);
        return b ? ggml_add(c, x, b) : x;
    };
    auto lin = [&](ggml_tensor* w, ggml_tensor* b, ggml_tensor* x) {
        ggml_tensor* y = ggml_mul_mat(c, w, x);
        return b ? ggml_add(c, y, b) : y;
    };
    // GELU in its tanh form, written out: ggml_gelu reads a 16-bit table on the CPU, close but not exact.
    auto gelu_tanh = [&](ggml_tensor* x) {
        ggml_tensor* inner = ggml_scale(c, ggml_add(c, x, ggml_scale(c, ggml_mul(c, ggml_sqr(c, x), x), 0.044715f)), 0.7978845608028654f);
        return ggml_mul(c, ggml_scale(c, x, 0.5f), ggml_scale_bias(c, ggml_tanh(c, inner), 1.0f, 1.0f));
    };
    ggml_tensor* x = lin(patch_w_, patch_b_, inp);                                 // [E, N]
    for (int k = 0; k < 4; ++k) x = ggml_add(c, x, ggml_mul(c, ggml_get_rows(c, pos_, tap_idx[k]), tap_w[k]));
    const float scale = 1.0f / std::sqrt((float)hd);
    static const bool exact = std::getenv("TIERLM_VISION_EXACT") != nullptr;   // tests: the plain attention always
    const bool use_fa = !exact && N > 1024;
    int sections[GGML_MROPE_SECTIONS] = { hd / 4, hd / 4, 0, 0 };
    for (const Block& B : blocks_) {
        ggml_tensor* h = norm(x, B.ln1, B.ln1_b);
        ggml_tensor* qkv = lin(B.qkv, B.qkv_b, h);                                 // [3E, N]: q, k, v
        ggml_tensor* q = ggml_view_3d(c, qkv, hd, H, N, (size_t)hd * ggml_element_size(qkv), qkv->nb[1], 0);
        ggml_tensor* k = ggml_view_3d(c, qkv, hd, H, N, (size_t)hd * ggml_element_size(qkv), qkv->nb[1], (size_t)E * ggml_element_size(qkv));
        ggml_tensor* v = ggml_view_3d(c, qkv, hd, H, N, (size_t)hd * ggml_element_size(qkv), qkv->nb[1], (size_t)2 * E * ggml_element_size(qkv));
        q = ggml_rope_multi(c, ggml_cont(c, q), pos, nullptr, hd / 2, sections, GGML_ROPE_TYPE_VISION, 32768, rope_base_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_multi(c, ggml_cont(c, k), pos, nullptr, hd / 2, sections, GGML_ROPE_TYPE_VISION, 32768, rope_base_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        // Attention over the whole image (no mask). Flash attention keeps memory small for big images (a
        // full page is ~16,000 patches: the plain way would need N*N scores per head); the plain way is exact,
        // for small images and tests.
        ggml_tensor* qp = ggml_permute(c, q, 0, 2, 1, 3);                          // [hd, N, H]
        ggml_tensor* att;
        if (use_fa) {
            ggml_tensor* kp = ggml_cast(c, ggml_permute(c, k, 0, 2, 1, 3), GGML_TYPE_F16);
            ggml_tensor* vp = ggml_cast(c, ggml_permute(c, ggml_cont(c, v), 0, 2, 1, 3), GGML_TYPE_F16);
            att = ggml_flash_attn_ext(c, qp, kp, vp, nullptr, scale, 0.0f, 0.0f);  // [hd, H, N]
            ggml_prec_set_acc(att, GGML_PREC_F32);
            att = ggml_reshape_2d(c, att, E, N);
        } else {
            ggml_tensor* kp = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
            ggml_tensor* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, kp, qp), nullptr, scale, 0.0f);   // [N_k, N_q, H]
            ggml_tensor* vp = ggml_cont(c, ggml_permute(c, ggml_cont(c, v), 1, 2, 0, 3));   // [N, hd, H]
            att = ggml_mul_mat(c, vp, kq);                                          // [hd, N_q, H]
            att = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, att, 0, 2, 1, 3)), E, N);
        }
        x = ggml_add(c, x, lin(B.out, B.out_b, att));
        h = norm(x, B.ln2, B.ln2_b);
        h = lin(B.down, B.down_b, gelu_tanh(lin(B.up, B.up_b, h)));             // GELU (tanh form)
        x = ggml_add(c, x, h);
    }
    // Merge: LayerNorm, each 2x2 block (4 consecutive patches) into one vector, then the MLP (exact GELU).
    x = norm(x, post_ln_, post_ln_b_);
    x = ggml_reshape_2d(c, ggml_cont(c, x), E * M * M, N / (M * M));
    x = lin(mm2_, mm2_b_, ggml_gelu_erf(c, lin(mm0_, mm0_b_, x)));               // [out_dim, N/4]
    ggml_set_output(x);
    ggml_cgraph* gf = ggml_new_graph_custom(c, GS, false);
    ggml_build_forward_expand(gf, x);

    std::vector<float> out((size_t)out_dim_ * (N / (M * M)));
    {
        std::lock_guard<std::recursive_mutex> lk(device_mutex());
        // With a helping GPU: its working memory may not fit next to the chat model; then the CPU alone.
        ggml_backend_sched_t sched = nullptr;
        // The GPU's working memory is given back once the image is read (the schedulers' buffers: GBs for a big
        // image): kept, they sit next to a chat model that was planned to fill the GPU, and Windows then moves GPU
        // memory out to RAM and everything slows down. The helper's backend stays (starting one costs seconds) until a
        // long prompt needs its memory (release_gpu).
        struct Release {
            Vision& v;
            ~Release() {
                if (v.sched_help_) { ggml_backend_sched_free(v.sched_help_); v.sched_help_ = nullptr; }
                if (v.main_ != v.cpu_ && v.sched_) { ggml_backend_sched_free(v.sched_); v.sched_ = nullptr; }
            }
        } release{*this};
        if (help_dev_ && !help_) help_ = ggml_backend_dev_init(help_dev_, nullptr);
        if (help_) {
            ggml_backend_t hb[2] = { help_, cpu_ };
            sched_help_ = ggml_backend_sched_new(hb, nullptr, 2, 16384, false, true);   // op_offload: big ops to the GPU
        }
        if (!sched_) {
            std::vector<ggml_backend_t> backends;
            if (main_ != cpu_) backends.push_back(main_);
            backends.push_back(cpu_);
            sched_ = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), 16384, false, true);
            if (!sched_) { ggml_free(c); throw std::runtime_error("failed to create the scheduler"); }
        }
        if (sched_help_) {
            ggml_backend_sched_reset(sched_help_);
            if (ggml_backend_sched_alloc_graph(sched_help_, gf)) sched = sched_help_;
            else {
                std::fprintf(stderr, "vision: no room on the GPU to help with this image: the CPU reads it\n");
                ggml_backend_sched_reset(sched_help_);
            }
        }
        if (!sched) {
            sched = sched_;
            ggml_backend_sched_reset(sched);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) { ggml_free(c); throw std::runtime_error("not enough memory to read this image"); }
        }
        last_helped_ = sched == sched_help_;
        ggml_backend_tensor_set(inp, p.patches.data(), 0, sizeof(float) * p.patches.size());
        ggml_backend_tensor_set(pos, rpos.data(), 0, sizeof(int32_t) * rpos.size());
        for (int k = 0; k < 4; ++k) {
            ggml_backend_tensor_set(tap_idx[k], pidx.data() + (size_t)k * N, 0, sizeof(int32_t) * N);
            ggml_backend_tensor_set(tap_w[k], pw.data() + (size_t)k * N, 0, sizeof(float) * N);
        }
        set_n_threads(cpu_, n_threads);
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { ggml_free(c); throw std::runtime_error("reading the image failed"); }
        ggml_backend_tensor_get(x, out.data(), 0, sizeof(float) * out.size());
    }
    ggml_free(c);
    return out;
}

}
