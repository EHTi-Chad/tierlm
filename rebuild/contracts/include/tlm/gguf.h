// tierlm engine contracts: reading a GGUF file without ggml (replaces gguf_init_from_file / gguf_get_* / gguf_split).
//
// Owner: compartment 2 (loader). Families read metadata only through ModelInfo (core.h), which wraps this.
// A split model ("-00001-of-00003.gguf") is one GgufIndex over all its parts.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "status.h"

namespace tlm {

enum class KvType : uint8_t { U8, I8, U16, I16, U32, I32, F32, Bool, Str, Arr, U64, I64, F64, None };

struct GgufTensorInfo {
    std::string name;
    int n_dims = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    int type = 0;                   // GGUF type number (tlm::Type); an unknown number is refused at open (as ggml change 5)
    int part = 0;                   // which file of a split model
    uint64_t offset = 0;            // absolute, in that file (data section start + tensor offset)
    uint64_t bytes = 0;
};

class GgufIndex {
public:
    virtual ~GgufIndex() = default;
    // Header values. Missing key: KvType::None. Numbers convert between integer widths and to float as gguf_read.h does.
    virtual KvType type_of(const std::string& key) const = 0;
    virtual bool get_int(const std::string& key, int64_t& out) const = 0;
    virtual bool get_float(const std::string& key, double& out) const = 0;
    virtual bool get_bool(const std::string& key, bool& out) const = 0;
    virtual bool get_str(const std::string& key, std::string& out) const = 0;
    virtual bool get_ints(const std::string& key, std::vector<int64_t>& out) const = 0;    // array of numbers or bools
    virtual bool get_floats(const std::string& key, std::vector<float>& out) const = 0;
    virtual bool get_strs(const std::string& key, std::vector<std::string>& out) const = 0;  // tokenizer vocab, merges
    virtual std::vector<std::string> keys() const = 0;
    // Tensors of every part, in file order.
    virtual const std::vector<GgufTensorInfo>& tensors() const = 0;
    virtual const std::vector<std::string>& parts() const = 0;   // file paths, part 0 first
};

// Opens part 1 (or the only file) and finds the other parts beside it. Header only: no tensor data is read.
Status open_gguf(const std::string& path, std::unique_ptr<GgufIndex>& out);

} // namespace tlm
