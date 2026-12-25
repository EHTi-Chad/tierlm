// tierlm-cpu-check GGML_CPU_DLL [threads] [only]: every operation on our processor engine and on ggml's, with the same
// numbers: the largest difference (against the size of the results) and the time of each. No model needed.
#include "cpu_engine.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <thread>
#include <string>
#include <vector>

using T = ggml_tensor;
struct Case { std::string name; std::function<T*(ggml_context*)> make; double tol; int reps; };
static bool g_exact = false;                            // the weights unpacked to plain floats: the answer both are judged by
static std::map<std::string, std::vector<uint8_t>> g_made;   // weights made once, for both engines and every number of inputs
static std::map<std::string, ggml_type> g_as;           // exact run: the type a tensor stands for

static void fill_new(T* t, unsigned seed, std::vector<uint8_t>& b);
static void fill(T* t, unsigned seed) {
    const std::string key = std::string(t->name) + ggml_type_name(t->type) + (g_exact ? ggml_type_name(g_as[t->name]) : "") + std::to_string(seed) + "/" +
                            std::to_string(t->ne[0]) + "/" + std::to_string(t->ne[1]) + "/" + std::to_string(t->ne[2]) + "/" + std::to_string(t->ne[3]);
    std::vector<uint8_t>& b = g_made[key];
    if (b.empty()) fill_new(t, seed, b);
    ggml_backend_tensor_set(t, b.data(), 0, b.size());
}
static void make_rows(ggml_type ty, const std::vector<float>& x, std::vector<uint8_t>& b, int64_t n0) {
    const int64_t nr = (int64_t) x.size() / n0, nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<float> im(n0, 1.0f);
    ggml_quantize_init(ty);
    std::vector<std::thread> th;
    for (int64_t k = 0; k < nt; ++k) th.emplace_back([&, k] {
        const int64_t a = nr * k / nt, e = nr * (k + 1) / nt;
        if (a < e) ggml_quantize_chunk(ty, x.data(), b.data(), a * n0, e - a, n0, im.data());
    });
    for (auto& t : th) t.join();
}
static void fill_new(T* t, unsigned seed, std::vector<uint8_t>& b) {
    std::mt19937 r(seed);
    std::normal_distribution<float> nd(0, 1);
    const int64_t n = ggml_nelements(t);
    const std::string nm = t->name;
    b.resize(ggml_nbytes(t));
    if (t->type == GGML_TYPE_I32) {
        if (nm == "holes" || nm == "none") {                            // picks worked out elsewhere: -1
            for (int64_t i = 0; i < n; ++i) ((int32_t*) b.data())[i] = nm == "none" || i % 3 != 1 ? -1 : (int32_t) (i * 37 % 64);
            return;
        }
        int lim = 1000; sscanf(nm.c_str(), "id%d", &lim);
        for (int64_t i = 0; i < n; ++i) ((int32_t*) b.data())[i] = (int32_t) (nm[0] == 'p' ? i % 997 : r() % lim);
        if (nm.rfind("id", 0) == 0 && t->ne[1] > 1) for (int64_t j = 0; j < t->ne[1]; ++j) for (int64_t i = 0; i < t->ne[0]; ++i) ((int32_t*) b.data())[j * t->ne[0] + i] = (int32_t) ((j * 7 + i * 3) % lim);
    } else {
        std::vector<float> x(n);
        for (auto& v : x) v = nd(r);
        if (nm == "pos+") for (auto& v : x) v = std::fabs(v) + 0.01f;
        if (nm == "small") for (auto& v : x) v *= 0.1f;
        if (nm == "neg") for (auto& v : x) v = -std::fabs(v) * 0.1f;
        if (nm == "mask") for (int64_t i = 0; i < n; ++i) if ((i % t->ne[0]) > t->ne[0] / 2 + (i / t->ne[0]) % t->ne[1]) x[i] = -INFINITY; else x[i] = 0;
        if (t->type == GGML_TYPE_F32) memcpy(b.data(), x.data(), b.size());
        else make_rows(t->type, x, b, t->ne[0]);
        const ggml_type as = g_exact ? g_as[nm] : GGML_TYPE_F32;
        if (as != GGML_TYPE_F32) {
            std::vector<uint8_t> q(ggml_row_size(as, t->ne[0]) * (n / t->ne[0]));
            make_rows(as, x, q, t->ne[0]);
            ggml_get_type_traits(as)->to_float(q.data(), (float*) b.data(), n);
        }
    }
}
static std::vector<float> run(ggml_backend_t be, const Case& c, double& ms, bool& ok) {
    ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 256 + ggml_graph_overhead() * 2, nullptr, true});
    T* out = c.make(ctx);
    ggml_cgraph* g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    unsigned seed = 100;
    for (T* t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) if (t->op == GGML_OP_NONE && !t->view_src && t->name[0]) fill(t, seed++);
    ok = true;
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) ok &= ggml_backend_supports_op(be, ggml_graph_node(g, i));
    std::vector<float> r;
    ms = 1e9;
    if (ok) {
        for (int i = 0; i < c.reps + 1 && ok; ++i) {
            const int64_t t0 = ggml_time_us();
            ok = ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS;
            ms = std::min(ms, (ggml_time_us() - t0) / 1000.0);
        }
        std::vector<uint8_t> b(ggml_nbytes(out));
        ggml_backend_tensor_get(out, b.data(), 0, b.size());
        const int64_t n = ggml_nelements(out);
        r.resize(n);
        if (out->type == GGML_TYPE_I32) for (int64_t i = 0; i < n; ++i) r[i] = (float) ((int32_t*) b.data())[i];
        else if (out->type == GGML_TYPE_F32) memcpy(r.data(), b.data(), n * 4);
        else ggml_get_type_traits(out->type)->to_float(b.data(), r.data(), n);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}
static T* in(ggml_context* c, const char* nm, ggml_type t, int64_t a, int64_t b = 1, int64_t d = 1, int64_t e = 1) {
    const bool swap = g_exact && t != GGML_TYPE_I32 && strcmp(nm, "mask") != 0;
    if (swap) g_as[nm] = t;
    T* x = ggml_new_tensor_4d(c, swap ? GGML_TYPE_F32 : t, a, b, d, e);
    ggml_set_name(x, nm);
    return x;
}
#define F GGML_TYPE_F32
#define C(name, tol, reps, ...) v.push_back({name, [=](ggml_context* c) -> T* { __VA_ARGS__ }, tol, reps})

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "tierlm-cpu-check GGML_CPU_DLL [threads] [only]\n"); return 2; }
    const int nth = argc > 2 ? atoi(argv[2]) : 8;
    const std::string only = argc > 3 ? argv[3] : "";
    ggml_time_init();
    ggml_backend_reg_t ro = ggml_backend_load(argv[1]), rm = tierlm_cpu_reg();
    if (!ro) { fprintf(stderr, "can't load %s\n", argv[1]); return 2; }
    ggml_backend_t be[2];
    for (int k = 0; k < 2; ++k) {
        ggml_backend_reg_t r = k ? rm : ro;
        be[k] = ggml_backend_dev_init(ggml_backend_reg_dev_get(r, 0), nullptr);
        ((ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(r, "ggml_backend_set_n_threads"))(be[k], nth);
        printf("%s:", k ? "ours" : "ggml");
        for (auto* f = ((ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(r, "ggml_backend_get_features"))(r); f->name; ++f) printf(" %s", f->name);
        printf("\n");
    }
    std::vector<Case> v;
    struct U { const char* n; T* (*f)(ggml_context*, T*); };
    for (U u : {U{"silu", ggml_silu}, U{"sigmoid", ggml_sigmoid}, U{"tanh", ggml_tanh}, U{"relu", ggml_relu}, U{"gelu", ggml_gelu}, U{"gelu_erf", ggml_gelu_erf}, U{"softplus", ggml_softplus},
                U{"step", ggml_step}, U{"sgn", ggml_sgn}, U{"abs", ggml_abs}, U{"neg", ggml_neg}, U{"exp", ggml_exp}, U{"sqr", ggml_sqr}})
        C(u.n, 4e-3, 5, return u.f(c, in(c, "x", F, 1003, 700)););
    C("sqrt", 1e-6, 5, return ggml_sqrt(c, in(c, "pos+", F, 1003, 700)););
    C("log", 1e-6, 5, return ggml_log(c, in(c, "pos+", F, 1003, 700)););
    C("add", 1e-6, 5, return ggml_add(c, in(c, "x", F, 1003, 700), in(c, "y", F, 1003, 700)););
    C("sub_row", 1e-6, 5, return ggml_sub(c, in(c, "x", F, 1003, 70, 3), in(c, "y", F, 1003)););
    C("mul_one", 1e-6, 5, return ggml_mul(c, in(c, "x", F, 1003, 700), in(c, "y", F, 1, 700)););
    C("div_scalar", 1e-6, 5, return ggml_div(c, in(c, "x", F, 1003, 700), in(c, "pos+", F, 1)););
    C("add_tiled", 1e-6, 5, return ggml_add(c, in(c, "x", F, 1024, 70), in(c, "y", F, 256, 7)););
    C("add_id", 1e-6, 5, return ggml_add_id(c, in(c, "x", F, 256, 4, 50), in(c, "y", F, 256, 60), in(c, "id60", GGML_TYPE_I32, 4, 50)););
    C("scale", 1e-6, 5, return ggml_scale_bias(c, in(c, "x", F, 1003, 700), 1.7f, 0.3f););
    C("clamp", 1e-6, 5, return ggml_clamp(c, in(c, "x", F, 1003, 700), -0.5f, 0.7f););
    C("swiglu", 2e-3, 5, return ggml_swiglu(c, in(c, "x", F, 2048, 700)););
    C("swiglu_split", 2e-3, 5, return ggml_swiglu_split(c, in(c, "x", F, 1003, 700), in(c, "y", F, 1003, 700)););
    C("swiglu_oai", 1e-5, 5, return ggml_swiglu_oai(c, in(c, "x", F, 1003, 700), in(c, "y", F, 1003, 700), 1.0f, 0.8f););
    C("geglu_split", 1e-2, 5, return ggml_geglu_split(c, in(c, "x", F, 1003, 700), in(c, "y", F, 1003, 700)););
    C("norm", 1e-5, 5, return ggml_norm(c, in(c, "x", F, 1003, 700), 1e-6f););
    C("rms_norm", 1e-5, 5, return ggml_rms_norm(c, in(c, "x", F, 1003, 700), 1e-6f););
    C("l2_norm", 1e-5, 5, return ggml_l2_norm(c, in(c, "x", F, 1003, 700), 1e-6f););
    C("soft_max", 1e-5, 5, return ggml_soft_max(c, in(c, "x", F, 1003, 700)););
    C("soft_max_ext", 1e-5, 5, return ggml_soft_max_ext(c, in(c, "x", F, 512, 100, 8), in(c, "mask", F, 512, 100), 0.7f, 0););
    C("soft_max_sinks", 1e-5, 5, T* s = ggml_soft_max_ext(c, in(c, "x", F, 512, 100, 8), in(c, "mask", GGML_TYPE_F16, 512, 100), 0.7f, 0); ggml_soft_max_add_sinks(s, in(c, "s", F, 8)); return s;);
    C("sum_rows", 1e-4, 5, return ggml_sum_rows(c, in(c, "x", F, 1003, 700)););
    C("mean", 1e-4, 5, return ggml_mean(c, in(c, "x", F, 1003, 700)););
    C("argmax", 0, 5, return ggml_argmax(c, in(c, "x", F, 1003, 700)););
    C("argsort", 0, 5, return ggml_argsort(c, in(c, "x", F, 256, 700), GGML_SORT_ORDER_DESC););
    C("argsort_asc", 1e9 /* equal numbers may swap places */, 5, return ggml_argsort(c, in(c, "x", F, 256, 700), GGML_SORT_ORDER_ASC););
    C("top_k", 1e9, 5, return ggml_top_k(c, in(c, "x", F, 256, 700), 8););
    C("cont_permute", 0, 5, return ggml_cont(c, ggml_permute(c, in(c, "x", F, 64, 32, 300), 0, 2, 1, 3)););
    C("cont_transpose", 0, 5, return ggml_cont(c, ggml_transpose(c, in(c, "x", F, 700, 1003))););
    C("cont_reshape", 0, 5, return ggml_cont_2d(c, ggml_permute(c, in(c, "x", F, 64, 32, 300), 0, 2, 1, 3), 64 * 300, 32););
    C("cast_f16", 0, 5, return ggml_cast(c, in(c, "x", F, 1003, 700), GGML_TYPE_F16););
    C("cast_from_f16", 0, 5, return ggml_cast(c, in(c, "x", GGML_TYPE_F16, 1003, 700), F););
    C("cast_q8_0", 3e-2, 5, return ggml_cast(c, in(c, "x", F, 1024, 700), GGML_TYPE_Q8_0););
    C("cast_from_q8_0", 0, 5, return ggml_cast(c, in(c, "x", GGML_TYPE_Q8_0, 1024, 700), F););
    C("cpy_view", 0, 5, T* d = in(c, "d", GGML_TYPE_F16, 256, 40, 9); return ggml_cpy(c, in(c, "x", F, 256, 9, 20), ggml_view_3d(c, d, 256, 9, 20, d->nb[2], d->nb[1], d->nb[1] * 3)););
    C("repeat", 0, 5, return ggml_repeat_4d(c, in(c, "x", F, 64, 1, 30), 256, 20, 30, 2););
    C("concat0", 0, 5, return ggml_concat(c, in(c, "x", F, 100, 70, 3), in(c, "y", F, 57, 70, 3), 0););
    C("concat1", 0, 5, return ggml_concat(c, in(c, "x", F, 100, 70, 3), in(c, "y", F, 100, 7, 3), 1););
    C("concat2", 0, 5, return ggml_concat(c, in(c, "x", F, 100, 70, 3), in(c, "y", F, 100, 70, 5), 2););
    C("pad", 0, 5, return ggml_pad_ext(c, in(c, "x", F, 100, 70, 3), 3, 5, 2, 1, 1, 0, 0, 0););
    C("fill", 0, 5, return ggml_fill(c, in(c, "x", F, 100, 70), 2.5f););
    C("arange", 0, 5, return ggml_arange(c, 1, 300, 1.5f););
    C("diag_mask", 0, 5, return ggml_diag_mask_inf(c, in(c, "x", F, 100, 70, 3), 5););
    C("get_rows", 0, 5, return ggml_get_rows(c, in(c, "x", GGML_TYPE_Q4_K, 1024, 500), in(c, "id500", GGML_TYPE_I32, 300)););
    C("get_rows_f16", 0, 5, return ggml_get_rows(c, in(c, "x", GGML_TYPE_F16, 1024, 500), in(c, "id500", GGML_TYPE_I32, 300)););
    C("set_rows", 0, 5, return ggml_set_rows(c, in(c, "x", GGML_TYPE_F16, 1024, 500), in(c, "y", F, 1024, 1), in(c, "id500", GGML_TYPE_I32, 1)););
    for (int mode : {0, 2}) for (int off : {0, 8})
        C("rope_" + std::to_string(mode) + "_off" + std::to_string(off), 2e-3, 5, T* r = ggml_rope_ext(c, in(c, "x", F, 128, 32, 300), in(c, "p", GGML_TYPE_I32, 300), nullptr, off ? 64 : 128, mode, 0, 1e6f, 1, 0, 1, 32, 1); return ggml_rope_set_offset(r, off););
    C("rope_yarn", 2e-3, 5, return ggml_rope_ext(c, in(c, "x", F, 128, 32, 300), in(c, "p", GGML_TYPE_I32, 300), in(c, "pos+", F, 64), 128, 2, 4096, 1e4f, 0.25f, 1, 1.1f, 32, 1););
    for (int m : {(int) GGML_ROPE_TYPE_MROPE, (int) GGML_ROPE_TYPE_IMROPE, (int) GGML_ROPE_TYPE_VISION})
        C("rope_multi" + std::to_string(m), 2e-3, 5, int s[4] = {24, 20, 20, 0}; int z[4] = {16, 16, 0, 0}; const bool vis = m == GGML_ROPE_TYPE_VISION;
          return ggml_rope_multi(c, in(c, "x", F, vis ? 64 : 128, 16, 300), in(c, "p", GGML_TYPE_I32, 1200), nullptr, vis ? 32 : 128, vis ? z : s, m, 32768, 1e4f, 1, 0, 1, 32, 1););
    for (ggml_type kt : {GGML_TYPE_F16, F, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) for (int nq : {1, 60})
        C(std::string("attn_") + ggml_type_name(kt) + "_" + std::to_string(nq), 2e-2, 5,
          T* a = ggml_flash_attn_ext(c, in(c, "small", F, 128, nq, 32), ggml_permute(c, in(c, "x", kt, 128, 8, 4096), 0, 2, 1, 3), ggml_permute(c, in(c, "y", kt, 128, 8, 4096), 0, 2, 1, 3), in(c, "mask", GGML_TYPE_F16, 4096, nq), 0.09f, 0, 0);
          return a;);
    C("attn_nomask", 2e-3, 5, return ggml_flash_attn_ext(c, in(c, "x", F, 72, 1024, 16), in(c, "y", F, 72, 1024, 16), in(c, "z", F, 72, 1024, 16), nullptr, 0.11f, 0, 0););
    C("attn_sinks_cap", 2e-2, 5, T* a = ggml_flash_attn_ext(c, in(c, "small", F, 64, 9, 16), in(c, "x", GGML_TYPE_F16, 64, 700, 16), in(c, "y", GGML_TYPE_F16, 64, 700, 16), in(c, "mask", GGML_TYPE_F16, 700, 9), 0.125f, 0, 5.0f); ggml_flash_attn_ext_add_sinks(a, in(c, "s", F, 16)); return a;);
    C("ssm_conv", 1e-5, 5, return ggml_ssm_conv(c, in(c, "x", F, 103, 512, 2), in(c, "w", F, 4, 512)););
    for (int K : {1, 4})
        C("ssm_scan2_" + std::to_string(K), 1e-4, 5, return ggml_ssm_scan(c, in(c, "s", F, 128, 64, 16, 1), in(c, "x", F, 64, 16, 50, 1), in(c, "small", F, 16, 50, 1), in(c, "neg", F, 1, 16), in(c, "b", F, 128, 1, 50, 1), in(c, "e", F, 128, 1, 50, 1), in(c, "id1", GGML_TYPE_I32, 1), K););
    C("ssm_scan1", 1e-4, 5, return ggml_ssm_scan(c, in(c, "s", F, 16, 1, 512, 1), in(c, "x", F, 1, 512, 50, 1), in(c, "small", F, 512, 50, 1), in(c, "neg", F, 16, 512), in(c, "b", F, 16, 1, 50, 1), in(c, "e", F, 16, 1, 50, 1), in(c, "id1", GGML_TYPE_I32, 1), 1););
    for (int K : {1, 3}) for (int gs : {1, 128})
        C("delta_net_" + std::to_string(K) + "_" + std::to_string(gs), 1e-3, 5, T* q = ggml_l2_norm(c, in(c, "q", F, 128, 16, 60), 1e-6f); T* k = ggml_l2_norm(c, in(c, "k", F, 128, 16, 60), 1e-6f);
          return ggml_gated_delta_net(c, q, k, in(c, "v", F, 128, 16, 60), in(c, "neg", F, gs, 16, 60), ggml_sigmoid(c, in(c, "b", F, 1, 16, 60)), in(c, "s", F, 128, 128, 16, 1), K););
    for (int hc : {2, 4}) {
        C("hc_comb_" + std::to_string(hc), 1e-5, 5, return ggml_dsv4_hc_comb(c, in(c, "x", F, (2 + hc) * hc, 300), in(c, "s", F, 3), in(c, "b", F, (2 + hc) * hc), 1e-6f, 5););
        C("hc_post_" + std::to_string(hc), 1e-5, 5, return ggml_dsv4_hc_post(c, in(c, "x", F, 1024, 60), in(c, "r", F, 1024, hc, 60), in(c, "p+", F, hc, 60), in(c, "m", F, hc, hc, 60)););
        C("hc_post_id" + std::to_string(hc), 1e-5, 5, return ggml_dsv4_hc_post(c, in(c, "x", F, 1024, 60), in(c, "r", F, 1024, hc, 60), in(c, "p+", F, hc, 60), nullptr););
        C("hc_pre_" + std::to_string(hc), 1e-5, 5, return ggml_dsv4_hc_pre(c, in(c, "x", F, 1024, hc, 60), in(c, "w", F, hc, 60)););
        C("hc_gated_" + std::to_string(hc), 1e-5, 5, return ggml_dsv4_hc_pre_gated(c, in(c, "x", F, 1024, hc, 60), in(c, "w", F, 1024, hc, 60), 0.5f););
    }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const ggml_type ty = (ggml_type) t;
        if (!ggml_type_name(ty) || ggml_type_size(ty) == 0 || t == GGML_TYPE_Q8_1 || t == GGML_TYPE_Q8_K || (t >= GGML_TYPE_I8 && t <= GGML_TYPE_F64)) continue;
        for (int nt : {1, 2, 4, 8, 32, 256})
            C(std::string("mul_mat_") + ggml_type_name(ty) + "_" + std::to_string(nt), 3e-2, nt > 32 ? 3 : 10, return ggml_mul_mat(c, in(c, "w", ty, 2048, 2048), in(c, "x", F, 2048, nt)););
    }
    // far bigger than the caches, as a model's own matrices are: the memory's speed counts here
    for (ggml_type ty : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16}) for (int nt : {1, 2, 4})
        C(std::string("big_mul_mat_") + ggml_type_name(ty) + "_" + std::to_string(nt), 5e-2, 8, return ggml_mul_mat(c, in(c, "w", ty, 8192, 32768), in(c, "x", F, 8192, nt)););
    for (ggml_type ty : {F, GGML_TYPE_F16, GGML_TYPE_Q8_0}) C(std::string("mul_mat_batch_") + ggml_type_name(ty), 1e-2, 5, return ggml_mul_mat(c, in(c, "w", ty, 64, 300, 1, 2), in(c, "x", F, 64, 40, 8, 2)););
    C("mul_mat_f16_f16", 1e-3, 5, return ggml_mul_mat(c, in(c, "w", GGML_TYPE_F16, 1152, 333), in(c, "x", GGML_TYPE_F16, 1152, 65)););
    for (ggml_type ty : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_F16}) for (int nt : {1, 4, 64})
        C(std::string("mul_mat_id_") + ggml_type_name(ty) + "_" + std::to_string(nt), 3e-2, 5, return ggml_mul_mat_id(c, in(c, "w", ty, 2048, 512, 64), in(c, "x", F, 2048, 1, nt), in(c, "id64", GGML_TYPE_I32, 8, nt)););
    for (const char* nm : {"holes", "none"})
        C(std::string("mul_mat_id_") + nm, 3e-2, 5, return ggml_mul_mat_id(c, in(c, "w", GGML_TYPE_Q4_K, 2048, 512, 64), in(c, "x", F, 2048, 1, 16), in(c, nm, GGML_TYPE_I32, 8, 16)););
    int bad = 0, slow = 0, n = 0;
    printf("%-26s %10s %10s %8s  %s\n", "operation", "ggml ms", "ours ms", "faster", "largest difference");
    for (const Case& k : v) {
        if (!only.empty() && k.name.find(only) == std::string::npos) continue;
        double m[2]; bool ok[2];
        const auto a = run(be[0], k, m[0], ok[0]), b = run(be[1], k, m[1], ok[1]);
        double worst = 0, size = 0;
        bool inf = false;
        // products and attention: each engine's average error against the exact answer (plain floats)
        const bool judged = ok[1] && (k.name.rfind("mul_mat", 0) == 0 || k.name.rfind("attn", 0) == 0);
        double err[2] = {0, 0};
        if (judged) {
            Case once = k; once.reps = 0;
            double t; bool o;
            g_exact = true;
            const auto x = run(be[1], once, t, o);
            g_exact = false;
            double s = 0;
            for (size_t i = 0; i < x.size(); ++i) { s += (double) x[i] * x[i]; if (ok[0]) err[0] += std::pow((double) a[i] - x[i], 2); err[1] += std::pow((double) b[i] - x[i], 2); }
            for (double& q : err) q = std::sqrt(q / std::max(s, 1e-30));     // (an answer of all zeros: any error is far off)
        }
        if (ok[0] && ok[1]) for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { inf |= !(a[i] == b[i]); continue; }
            size += (double) a[i] * a[i]; worst = std::max(worst, (double) std::fabs(a[i] - b[i]));
        }
        worst /= std::max(1e-9, std::sqrt(size / std::max<size_t>(1, a.size())));
        const bool fail = judged ? inf || !(err[1] < 0.02) || (ok[0] && err[1] > err[0] * 1.1 + 1e-5) : !ok[1] || (ok[0] && (worst > k.tol || inf || a.size() != b.size()));
        ++n; bad += fail; slow += ok[0] && ok[1] && m[1] > m[0] * 1.05 && m[1] > 0.02;
        if (judged) printf("%-26s %10.3f %10.3f %7.2fx  error: ggml %.1e ours %.1e%s%s\n", k.name.c_str(), ok[0] ? m[0] : 0, m[1], ok[0] ? m[0] / m[1] : 0, err[0], err[1], fail ? "  WRONG" : "", !ok[0] ? "  (ggml can't)" : "");
        else printf("%-26s %10.3f %10.3f %7.2fx  %.2e%s%s%s\n", k.name.c_str(), ok[0] ? m[0] : 0, ok[1] ? m[1] : 0, ok[0] && ok[1] ? m[0] / m[1] : 0, worst, fail ? "  WRONG" : "", !ok[0] ? "  (ggml can't)" : "", inf ? "  inf/nan" : "");
        fflush(stdout);
    }
    printf("%d operations, %d wrong, %d slower than ggml\n", n, bad, slow);
    for (auto b : be) ggml_backend_free(b);
    return bad ? 1 : 0;
}
