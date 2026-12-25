// See tensor_tab.h.
#include "tensor_tab.h"
#include <cstring>
#include <stdexcept>

namespace tierlm {

Tensor* TensorTab::add(const std::string& name, NumType type, int n_dims, const int64_t* ne) {
    auto bad = [&](const char* what) { throw std::runtime_error("tensor " + name.substr(0, 80) + ": " + what); };
    if (name.size() >= kMaxTensorName) bad("its name is too long");
    if ((int)type < 0 || type >= NT_COUNT || tmem::type_block(type) < 1) bad("its number type isn't supported");
    if (n_dims < 1 || n_dims > 4) bad("it has the wrong number of dimensions");
    int64_t n = 1;
    for (int d = 0; d < n_dims; ++d) {
        if (ne[d] < 0 || (ne[d] > 1 && n > INT64_MAX / 16 / ne[d])) bad("its size makes no sense");
        n *= ne[d] > 0 ? ne[d] : 1;
    }
    if (ne[0] % tmem::type_block(type)) bad("its rows aren't whole blocks");
    own_.emplace_back();
    Tensor* t = &own_.back();
    tmem::shape(*t, type, n_dims, ne);
    std::memcpy(t->name, name.c_str(), name.size() + 1);
    all_.push_back(t);
    by_name_.emplace(name, t);
    return t;
}

Tensor* TensorTab::add_file(const gg::File* f, int64_t i) {
    return add(gg::tensor_name(f, i), (NumType)gg::tensor_type(f, i), gg::tensor_dims(f, i), gg::tensor_ne(f, i));
}
void TensorTab::add_all(const gg::File* f) {
    room((size_t)gg::n_tensors(f));
    for (int64_t i = 0; i < gg::n_tensors(f); ++i) add_file(f, i);
}

void TensorTab::rename(Tensor* t, const std::string& name) {
    if (name.size() >= kMaxTensorName) throw std::runtime_error("tensor " + name.substr(0, 80) + ": its name is too long");
    auto it = by_name_.find(t->name);
    if (it != by_name_.end() && it->second == t) by_name_.erase(it);
    std::memcpy(t->name, name.c_str(), name.size() + 1);
    by_name_[t->name] = t;                                               // (a name still held by a tensor renamed next: this one has it from now on)
}

Tensor* TensorTab::find(const std::string& name) const {
    const auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : it->second;
}

} // namespace tierlm
