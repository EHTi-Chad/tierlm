// tierlm engine core: our own GGUF reader (S10). Implements the contract tlm::GgufIndex
// (rebuild/contracts/include/tlm/gguf.h) and adds what the loader (N6) and gguf_diff need on top: every value as
// stored (all 13 value types, arrays of arrays), each part's own settings, the data section of each part, and the
// tensor bytes through a read-only file mapping (no copy; the OS reads pages when touched).
//
// Every length, count and offset in the file is checked against the file's size before it is used; a damaged or
// hostile file gives Code::BadFile with the file, the byte position and what was wrong, never a crash.
//
// Plain C++17, no GPU headers. OS calls only through src/platform/file_map.h.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "tlm/gguf.h"   // the contract: KvType, GgufTensorInfo, GgufIndex, open_gguf, Status
#include "platform/file_map.h"   // src/platform (OS code lives only there)

namespace tlm {

// Size in bytes of one value of a number type (U8 ... F64, Bool); 0 for Str, Arr, None.
size_t kv_type_size(KvType t);
// "u8", "i8", ... "f64", "bool", "str", "arr" (gguf_diff's spelling).
const char* kv_type_name(KvType t);

// One setting's value exactly as the file holds it.
struct GgufValue {
    KvType type = KvType::None;
    // Number or Bool: the file's little-endian bytes, zero-extended into 8 bytes.
    uint64_t bits = 0;
    // Str
    std::string str;
    // Arr: element type and count; the elements sit in exactly one of the three vectors.
    KvType elem = KvType::None;
    uint64_t count = 0;
    std::vector<uint8_t> raw;              // number / Bool elements, count * kv_type_size(elem) bytes
    std::vector<std::string> strs;         // Str elements
    std::vector<GgufValue> arrs;           // Arr elements (each its own array)

    bool is_whole() const;                 // a whole-number scalar (U8 ... I64, Bool)
    bool is_number() const;                // whole or F32 / F64
    // Scalar conversions (false: wrong type, or a U64 above INT64_MAX).
    bool as_int(int64_t& out) const;
    bool as_double(double& out) const;
    // Element i of a number / Bool array (false: not such an array, i out of range, U64 above INT64_MAX).
    bool elem_int(size_t i, int64_t& out) const;
    bool elem_double(size_t i, double& out) const;
};

struct GgufKv {
    std::string key;
    GgufValue val;
};

// One file of a (possibly split) model.
struct GgufPart {
    std::string path;
    uint32_t version = 0;
    uint32_t alignment = 32;
    uint64_t file_size = 0;
    uint64_t data_offset = 0;              // start of the tensor data section (aligned)
    size_t first_tensor = 0;               // index into GgufFile::tensors()
    size_t n_tensors = 0;
    std::vector<GgufKv> kv;                // this part's settings, in file order
    os::FileMap map;                       // the whole file, read-only (empty when opened without mapping)
};

struct GgufOpenOptions {
    bool follow_split = true;   // open every part of a "-0000k-of-0000N.gguf" model (given any part, start at 1)
    bool keep_map = true;       // keep each file mapped after the header is read (tensor_data() works)
};

class GgufFile final : public GgufIndex {
public:
    // ---- the contract (settings are part 0's, as llama.cpp reads a split model) ----
    KvType type_of(const std::string& key) const override;
    bool get_int(const std::string& key, int64_t& out) const override;      // whole numbers and Bool
    bool get_float(const std::string& key, double& out) const override;     // any number
    bool get_bool(const std::string& key, bool& out) const override;        // Bool or a whole number (!= 0)
    bool get_str(const std::string& key, std::string& out) const override;
    bool get_ints(const std::string& key, std::vector<int64_t>& out) const override;  // array of whole numbers / Bool
    bool get_floats(const std::string& key, std::vector<float>& out) const override;  // array of any numbers
    bool get_strs(const std::string& key, std::vector<std::string>& out) const override;
    std::vector<std::string> keys() const override;                          // file order
    const std::vector<GgufTensorInfo>& tensors() const override { return tensors_; }
    const std::vector<std::string>& parts() const override { return paths_; }

    // ---- beyond the contract ----
    const GgufValue* find(const std::string& key) const;                     // part 0; null if missing
    const GgufPart& part(int i) const { return *parts_[(size_t)i]; }
    int part_count() const { return (int)parts_.size(); }
    const GgufTensorInfo* tensor(const std::string& name) const;             // null if missing
    // The tensor's bytes in the mapped file (null when opened with keep_map = false or the tensor is empty).
    const uint8_t* tensor_data(size_t i) const;

private:
    friend Status open_gguf_file(const std::string&, std::unique_ptr<GgufFile>&, const GgufOpenOptions&);
    std::vector<std::unique_ptr<GgufPart>> parts_;
    std::vector<std::string> paths_;
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> kv_index_;      // part 0
    std::unordered_map<std::string, size_t> tensor_index_;
};

// Opens a GGUF model (all parts of a split model). Header only: no tensor data is read.
Status open_gguf_file(const std::string& path, std::unique_ptr<GgufFile>& out, const GgufOpenOptions& opt = {});

// Reads one file only (no split handling): what open_gguf_file does per part. Tensor records go to `tensors`
// (part = `part_index`, offsets absolute in this file). cut_ok: the file may end before its weights do (only its start
// was fetched); its header must still be whole.
Status read_gguf_part(const std::string& path, GgufPart& out, std::vector<GgufTensorInfo>& tensors,
                      int part_index = 0, bool keep_map = true, bool cut_ok = false);

// Parses a header already in memory (`size` bytes at `data`; `name` only labels errors). No file is opened and
// out.map stays empty. For fuzzing and the corruption tests.
Status parse_gguf_memory(const uint8_t* data, uint64_t size, const std::string& name, GgufPart& out,
                         std::vector<GgufTensorInfo>& tensors, int part_index = 0);

} // namespace tlm
