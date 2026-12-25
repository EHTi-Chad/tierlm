// The list of a model's tensors: name, type, shape, where each one's bytes are. Ours: made, named and looked up here, without a ggml context.
// An entry is still a ggml_tensor, because the graphs of the models not moved yet read it; that goes with them.
// TIERLM_OWN_TABLE=0: entries made and looked up by ggml, as before. =2: ours, each one compared with ggml's (says how many differ).
#pragma once
#include "ggml.h"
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
    ~TensorTab();

    void room(size_t n);                                                 // before the first add: at most n entries (ggml's needs it, ours only reads it as a hint)
    // An entry with no memory yet. Its address never changes. Throws on a type, shape or name that can't be right.
    ggml_tensor* add(const std::string& name, ggml_type type, int n_dims, const int64_t* ne);
    ggml_tensor* add(const std::string& name, ggml_type type, int64_t a, int64_t b) { const int64_t ne[4] = {a, b, 1, 1}; return add(name, type, 2, ne); }
    ggml_tensor* add(const std::string& name, ggml_type type, int64_t a, int64_t b, int64_t c) { const int64_t ne[4] = {a, b, c, 1}; return add(name, type, 3, ne); }
    ggml_tensor* add_file(const gg::File* f, int64_t i);                 // tensor i of a file
    void add_all(const gg::File* f);                                     // every one of them, in the file's order
    void rename(ggml_tensor* t, const std::string& name);                // (never ggml_set_name on an entry: the lookup wouldn't know)

    ggml_tensor* find(const std::string& name) const;                    // null: not there. Two of one name: the first
    size_t size() const { return all_.size(); }
    ggml_tensor** data() { return all_.data(); }
    std::vector<ggml_tensor*>::const_iterator begin() const { return all_.begin(); }   // in the order added
    std::vector<ggml_tensor*>::const_iterator end() const { return all_.end(); }

private:
    ggml_context* ctx_ = nullptr;                                        // (ggml's way, or the entries compared with)
    size_t room_ = 0;
    std::deque<ggml_tensor> own_;
    std::vector<ggml_tensor*> all_;
    std::unordered_map<std::string, ggml_tensor*> by_name_;
};

} // namespace tierlm
