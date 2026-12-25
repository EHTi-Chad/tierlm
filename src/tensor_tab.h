// The list of a model's tensors: name, type, shape, where each one's bytes are.
#pragma once
#include "tmem.h"
#include "gguf_read.h"
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace tierlm {

class TensorTab {
public:
    TensorTab() = default;
    TensorTab(const TensorTab&) = delete;
    TensorTab& operator=(const TensorTab&) = delete;

    void room(size_t n) { by_name_.reserve(n); }                         // (a hint: about how many will be added)
    // An entry with no memory yet. Its address never changes. Throws on a type, shape or name that can't be right.
    Tensor* add(const std::string& name, NumType type, int n_dims, const int64_t* ne);
    Tensor* add(const std::string& name, NumType type, int64_t a, int64_t b) { const int64_t ne[4] = {a, b, 1, 1}; return add(name, type, 2, ne); }
    Tensor* add(const std::string& name, NumType type, int64_t a, int64_t b, int64_t c) { const int64_t ne[4] = {a, b, c, 1}; return add(name, type, 3, ne); }
    Tensor* add_file(const gg::File* f, int64_t i);                      // tensor i of a file
    void add_all(const gg::File* f);                                     // every one of them, in the file's order
    void rename(Tensor* t, const std::string& name);                     // (never write an entry's name: the lookup wouldn't know)

    Tensor* find(const std::string& name) const;                         // null: not there. Two of one name: the first
    size_t size() const { return all_.size(); }
    Tensor** data() { return all_.data(); }
    std::vector<Tensor*>::const_iterator begin() const { return all_.begin(); }   // in the order added
    std::vector<Tensor*>::const_iterator end() const { return all_.end(); }

private:
    std::deque<Tensor> own_;
    std::vector<Tensor*> all_;
    std::unordered_map<std::string, Tensor*> by_name_;
};

} // namespace tierlm
