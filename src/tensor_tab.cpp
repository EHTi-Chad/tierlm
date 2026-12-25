// See tensor_tab.h.
#include "tensor_tab.h"
#include "quant.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace tierlm {
namespace {

int mode() { static const int m = [] { const char* e = std::getenv("TIERLM_OWN_TABLE"); return e ? std::atoi(e) : 1; }(); return m; }

// numbers a block and bytes a block of the file format's type t
bool type_of(int t, int64_t& blk, size_t& bytes) {
    const tlm::TypeInfo i = tlm::qtype_info(t);
    blk = i.blk; bytes = (size_t)i.bytes;
    if (blk > 0) return true;
    switch (t) {                                                         // (whole numbers and 64-bit ones: tables and masks, never a matrix)
        case GGML_TYPE_I8:  blk = 1; bytes = 1; return true;
        case GGML_TYPE_I16: blk = 1; bytes = 2; return true;
        case GGML_TYPE_I32: blk = 1; bytes = 4; return true;
        case GGML_TYPE_I64: case GGML_TYPE_F64: blk = 1; bytes = 8; return true;
        default: return false;
    }
}

} // namespace

TensorTab::~TensorTab() { if (ctx_) ggml_free(ctx_); }

void TensorTab::room(size_t n) {
    room_ = n;
    by_name_.reserve(n);
}

ggml_tensor* TensorTab::add(const std::string& name, ggml_type type, int n_dims, const int64_t* ne) {
    auto bad = [&](const char* what) { throw std::runtime_error("tensor " + name.substr(0, 80) + ": " + what); };
    if (name.size() >= GGML_MAX_NAME) bad("its name is too long");
    int64_t blk = 0;
    size_t bytes = 0;
    if ((int)type < 0 || type >= GGML_TYPE_COUNT || !type_of((int)type, blk, bytes)) bad("its number type isn't supported");
    if (n_dims < 1 || n_dims > 4) bad("it has the wrong number of dimensions");
    int64_t n = 1;
    for (int d = 0; d < n_dims; ++d) {
        if (ne[d] < 0 || (ne[d] > 1 && n > INT64_MAX / 16 / ne[d])) bad("its size makes no sense");
        n *= ne[d] > 0 ? ne[d] : 1;
    }
    if (ne[0] % blk) bad("its rows aren't whole blocks");
    if (mode() != 1 && !ctx_) {
        ctx_ = ggml_init({ (room_ + 1) * ggml_tensor_overhead(), nullptr, /*no_alloc=*/true });
        if (!ctx_) throw std::runtime_error("no memory for the tensor list");
    }
    if (mode() != 1 && all_.size() >= room_) throw std::runtime_error("the tensor list is longer than it was said to be");
    ggml_tensor* t = nullptr;
    if (mode() == 0) t = ggml_new_tensor(ctx_, type, n_dims, ne);
    else {
        own_.emplace_back();                                             // (all zero: no operation, no memory, not a view)
        t = &own_.back();
        t->type = type;
        for (int d = 0; d < 4; ++d) t->ne[d] = d < n_dims ? ne[d] : 1;
        t->nb[0] = bytes;
        t->nb[1] = bytes * (size_t)(t->ne[0] / blk);
        for (int d = 2; d < 4; ++d) t->nb[d] = t->nb[d - 1] * (size_t)t->ne[d - 1];
    }
    std::memcpy(t->name, name.c_str(), name.size() + 1);
    if (mode() == 2) {
        static long n_same = 0, n_diff = 0;
        ggml_tensor* g = ggml_new_tensor(ctx_, type, n_dims, ne);
        ggml_set_name(g, name.c_str());
        const bool same = !std::memcmp(g->ne, t->ne, sizeof t->ne) && !std::memcmp(g->nb, t->nb, sizeof t->nb) && ggml_nbytes(g) == ggml_nbytes(t) && g->op == t->op &&
                          g->flags == t->flags && !std::strcmp(g->name, t->name) && !t->data && !t->buffer && !t->view_src && !t->extra;
        (same ? n_same : n_diff)++;
        if (!same || (n_same + n_diff) % 256 == 0) std::fprintf(stderr, "tensor list: %ld as ggml makes them, %ld not%s%s\n", n_same, n_diff, same ? "" : ": ", same ? "" : name.c_str());
    }
    all_.push_back(t);
    by_name_.emplace(name, t);
    return t;
}

ggml_tensor* TensorTab::add_file(const gg::File* f, int64_t i) {
    return add(gg::tensor_name(f, i), (ggml_type)gg::tensor_type(f, i), gg::tensor_dims(f, i), gg::tensor_ne(f, i));
}
void TensorTab::add_all(const gg::File* f) {
    room((size_t)gg::n_tensors(f));
    for (int64_t i = 0; i < gg::n_tensors(f); ++i) add_file(f, i);
}

void TensorTab::rename(ggml_tensor* t, const std::string& name) {
    auto it = by_name_.find(t->name);
    if (it != by_name_.end() && it->second == t) by_name_.erase(it);
    ggml_set_name(t, name.c_str());
    by_name_[t->name] = t;                                               // (a name still held by a tensor renamed next: this one has it from now on)
}

ggml_tensor* TensorTab::find(const std::string& name) const {
    if (mode() == 0) return ctx_ ? ggml_get_tensor(ctx_, name.c_str()) : nullptr;
    const auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : it->second;
}

} // namespace tierlm
