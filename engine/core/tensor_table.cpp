#include "tensor_table.h"


namespace tlm {

int layer_of_name(const std::string& name) {
    if (name.compare(0, 4, "blk.") != 0) return -1;
    size_t i = 4;
    long v = 0;
    const size_t start = i;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9' && i - start < 9) v = v * 10 + (name[i++] - '0');
    if (i == start || i >= name.size() || name[i] != '.') return -1;
    return (int)v;
}

static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

Role role_of_name(const std::string& name) {
    // the part after "blk.<n>." (or the whole name), so a layer number can't match a pattern
    std::string s = name;
    if (layer_of_name(name) >= 0) s = name.substr(name.find('.', 4) + 1);
    if (s.compare(0, 10, "token_embd") == 0 && !has(s, "norm")) return Role::Embedding;
    if (s.compare(0, 6, "output") == 0 && !has(s, "norm")) return Role::Output;
    if (has(s, "nextn") || has(s, "mtp")) return Role::Draft;
    if (has(s, "per_layer") || has(s, "ngram")) return Role::SideTable;
    if (s.compare(0, 3, "hc_") == 0 || has(s, ".hc_")) return Role::StreamMixer;
    if (has(s, "norm")) return Role::Norm;
    if (has(s, "ffn_gate_inp") || has(s, "exp_probs")) return Role::Router;
    if (has(s, "_exps")) return Role::Expert;
    if (has(s, "_shexp")) return Role::SharedExpert;
    if (s.compare(0, 4, "ssm_") == 0) return Role::Recurrent;
    if (s.compare(0, 5, "attn_") == 0) return Role::Attention;
    if (s.compare(0, 4, "ffn_") == 0) return Role::DenseFfn;
    return Role::Other;
}

Status PlacedTensorTable::add(TensorDesc d) {
    if (d.name.empty()) return Status::no(Code::BadFile, "tensor without a name");
    if (by_name_.count(d.name)) return Status::no(Code::BadFile, "tensor " + d.name + " added twice");
    if (d.layer < 0) d.layer = layer_of_name(d.name);
    if (d.role == Role::Other) d.role = role_of_name(d.name);
    by_name_.emplace(d.name, all_.size());
    all_.push_back(std::move(d));
    return Status::good();
}

void PlacedTensorTable::clear() {
    all_.clear();
    by_name_.clear();
}

const TensorDesc* PlacedTensorTable::find(const std::string& name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &all_[it->second];
}

std::vector<std::string> PlacedTensorTable::placement_lines() const {
    std::vector<std::string> out;
    out.reserve(all_.size());
    for (const TensorDesc& t : all_) out.push_back(placement_line(t));
    return out;
}

} // namespace tlm
