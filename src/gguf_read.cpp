#include "gguf_read.h"
#include "../engine/core/gguf.h"
#include "../engine/core/gguf_types.h"
#include <cstring>
#include <vector>

namespace tierlm::gg {

class File {
public:
    tlm::GgufPart part;
    std::vector<tlm::GgufTensorInfo> tensors;
};

namespace {
const tlm::GgufKv& at(const File* f, int64_t id) {
    if (id < 0 || (size_t)id >= f->part.kv.size()) throw std::runtime_error("a model file's setting number " + std::to_string(id) + " doesn't exist");
    return f->part.kv[(size_t)id];
}
const tlm::GgufTensorInfo& tensor_at(const File* f, int64_t i) {
    if (i < 0 || (size_t)i >= f->tensors.size()) throw std::runtime_error("a model file's tensor number " + std::to_string(i) + " doesn't exist");
    return f->tensors[(size_t)i];
}
template <class T> T val(const File* f, int64_t id, KvType want) {
    const tlm::GgufKv& kv = at(f, id);
    if ((int)kv.val.type != (int)want) throw std::runtime_error("setting " + kv.key + " is " + tlm::kv_type_name(kv.val.type) + ", not " + type_name(want));
    T v;
    std::memcpy(&v, &kv.val.bits, sizeof(T));
    return v;
}
const tlm::GgufKv& list_at(const File* f, int64_t id) {
    const tlm::GgufKv& kv = at(f, id);
    if (kv.val.type != tlm::KvType::Arr) throw std::runtime_error("setting " + kv.key + " should be a list");
    return kv;
}
}  // namespace

File* open(const std::string& path, std::string* why, bool cut_ok) {
    auto f = std::make_unique<File>();
    const tlm::Status s = tlm::read_gguf_part(path, f->part, f->tensors, 0, /*keep_map=*/false, cut_ok);
    if (!s.ok()) { if (why) *why = s.why; return nullptr; }
    return f.release();
}
void close(File* f) { delete f; }

int64_t n_kv(const File* f) { return (int64_t)f->part.kv.size(); }
const char* key(const File* f, int64_t id) { return at(f, id).key.c_str(); }
int64_t find_key(const File* f, const char* key) {
    for (size_t i = 0; i < f->part.kv.size(); ++i) if (f->part.kv[i].key == key) return (int64_t)i;
    return -1;
}
KvType kv_type(const File* f, int64_t id) { return (KvType)(int)at(f, id).val.type; }
const char* type_name(KvType t) { return tlm::kv_type_name((tlm::KvType)(int)t); }
const char* val_str(const File* f, int64_t id) {
    const tlm::GgufKv& kv = at(f, id);
    if (kv.val.type != tlm::KvType::Str) throw std::runtime_error("setting " + kv.key + " should be text");
    return kv.val.str.c_str();
}
uint8_t val_u8(const File* f, int64_t id) { return val<uint8_t>(f, id, U8); }
uint16_t val_u16(const File* f, int64_t id) { return val<uint16_t>(f, id, U16); }
uint32_t val_u32(const File* f, int64_t id) { return val<uint32_t>(f, id, U32); }
int32_t val_i32(const File* f, int64_t id) { return val<int32_t>(f, id, I32); }
uint64_t val_u64(const File* f, int64_t id) { return val<uint64_t>(f, id, U64); }
int64_t val_i64(const File* f, int64_t id) { return val<int64_t>(f, id, I64); }
float val_f32(const File* f, int64_t id) { return val<float>(f, id, F32); }
double val_f64(const File* f, int64_t id) { return val<double>(f, id, F64); }
bool val_bool(const File* f, int64_t id) { return val<uint8_t>(f, id, Bool) != 0; }
const void* val_data(const File* f, int64_t id) {
    const tlm::GgufKv& kv = at(f, id);
    if (!kv.val.is_number()) throw std::runtime_error("setting " + kv.key + " should be a number");
    return &kv.val.bits;
}
KvType arr_type(const File* f, int64_t id) { return (KvType)(int)list_at(f, id).val.elem; }
size_t arr_len(const File* f, int64_t id) { return (size_t)list_at(f, id).val.count; }
const void* arr_data(const File* f, int64_t id) {
    const tlm::GgufKv& kv = list_at(f, id);
    if (kv.val.elem == tlm::KvType::Str || kv.val.elem == tlm::KvType::Arr) throw std::runtime_error("setting " + kv.key + " should be a list of numbers");
    return kv.val.raw.data();
}
const char* arr_text(const File* f, int64_t id, size_t i) {
    const tlm::GgufKv& kv = list_at(f, id);
    if (i >= kv.val.strs.size()) throw std::runtime_error("setting " + kv.key + " is too short, or not a list of text");
    return kv.val.strs[i].c_str();
}

int64_t n_tensors(const File* f) { return (int64_t)f->tensors.size(); }
int64_t find_tensor(const File* f, const char* name) {
    for (size_t i = 0; i < f->tensors.size(); ++i) if (f->tensors[i].name == name) return (int64_t)i;
    return -1;
}
const char* tensor_name(const File* f, int64_t i) { return tensor_at(f, i).name.c_str(); }
int tensor_type(const File* f, int64_t i) { return tensor_at(f, i).type; }
const char* tensor_type_name(const File* f, int64_t i) { return tlm::gguf_type(tensor_at(f, i).type)->name; }   // (the reader refuses unknown types)
int tensor_dims(const File* f, int64_t i) { return tensor_at(f, i).n_dims; }
const int64_t* tensor_ne(const File* f, int64_t i) { return tensor_at(f, i).ne; }
size_t tensor_size(const File* f, int64_t i) { return (size_t)tensor_at(f, i).bytes; }
size_t tensor_offset(const File* f, int64_t i) { return (size_t)(tensor_at(f, i).offset - f->part.data_offset); }
size_t data_offset(const File* f) { return (size_t)f->part.data_offset; }

}  // namespace tierlm::gg
