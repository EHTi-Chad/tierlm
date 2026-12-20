// TensorTable over today's placed tensors (N0, SPLIT_PLAN.md Track N). Until the ggml-free loader (N6) places weights
// itself, a new-engine family reads the weights today's loader placed: the src/ side walks its tensors and adds one
// TensorDesc each, in file order; this table indexes them by name. Plain data only: no ggml here, and nothing kept
// past the load it was built for (the caller rebuilds it after a reload or a resize, SPLIT_PLAN.md risk 5).
#pragma once
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "tlm/status.h"
#include "tlm/tensor.h"

namespace tlm {

// The layer a GGUF name belongs to ("blk.<n>.": n), or -1.
int layer_of_name(const std::string& name);
// What a tensor is for, from its GGUF name alone (placement priority; a family may override with role_of).
Role role_of_name(const std::string& name);

class PlacedTensorTable final : public TensorTable {
public:
    // Adds one tensor (file order). Fills layer and role from the name when they are left at -1 / Role::Other.
    // A name already in the table is refused (the first stays).
    Status add(TensorDesc d);
    void clear();

    const TensorDesc* find(const std::string& name) const override;
    size_t count() const override { return all_.size(); }
    const TensorDesc& at(size_t i) const override { return all_[i]; }

    // Check P lines (CHECK_LINES.md) for every tensor, in the order added. Split tensors get their placement_line only:
    // the expert runs come from the ExpertTable, which this adapter doesn't have.
    std::vector<std::string> placement_lines() const;

private:
    std::vector<TensorDesc> all_;
    std::unordered_map<std::string, size_t> by_name_;
};

} // namespace tlm
