// Reading a GGUF file's settings and tensor list, with tierlm's own reader (engine/core/gguf.h). A damaged or hostile
// model file must be refused with an error, never read past its end or stop the program: every getter checks the type
// it is asked for and throws std::runtime_error naming the key. int_val, num_val, arr_int ... take any number type
// that can hold the value; val_u32, val_f32 ... want exactly theirs.
#pragma once
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace tierlm::gg {

// The file format's own numbers for a setting's type.
enum KvType : int { U8, I8, U16, I16, U32, I32, F32, Bool, Str, Arr, U64, I64, F64 };

// One file (one part of a split model), its header only; the file isn't kept open.
class File;
// Null: it can't be read (why: the reason). cut_ok: the file may end before its weights do (only its start was fetched).
File* open(const std::string& path, std::string* why = nullptr, bool cut_ok = false);
void close(File* f);                                                // (null: nothing)

int64_t n_kv(const File* f);
const char* key(const File* f, int64_t id);
int64_t find_key(const File* f, const char* key);                   // -1: not there
KvType kv_type(const File* f, int64_t id);
const char* type_name(KvType t);
const char* val_str(const File* f, int64_t id);
uint8_t val_u8(const File* f, int64_t id);
uint16_t val_u16(const File* f, int64_t id);
uint32_t val_u32(const File* f, int64_t id);
int32_t val_i32(const File* f, int64_t id);
uint64_t val_u64(const File* f, int64_t id);
int64_t val_i64(const File* f, int64_t id);
float val_f32(const File* f, int64_t id);
double val_f64(const File* f, int64_t id);
bool val_bool(const File* f, int64_t id);
const void* val_data(const File* f, int64_t id);                    // a number's bytes
KvType arr_type(const File* f, int64_t id);
size_t arr_len(const File* f, int64_t id);
const void* arr_data(const File* f, int64_t id);                    // a list of numbers, one after another
const char* arr_text(const File* f, int64_t id, size_t i);          // element i of a list of text

int64_t n_tensors(const File* f);
int64_t find_tensor(const File* f, const char* name);               // -1: not there
const char* tensor_name(const File* f, int64_t i);
const char* tensor_type_name(const File* f, int64_t i);              // Q4_K, IQ3_XXS ...
int tensor_type(const File* f, int64_t i);                          // the file format's type number (engine/core/gguf_types.h)
int tensor_dims(const File* f, int64_t i);
const int64_t* tensor_ne(const File* f, int64_t i);                 // 4 numbers
size_t tensor_size(const File* f, int64_t i);
size_t tensor_offset(const File* f, int64_t i);                     // from data_offset
size_t data_offset(const File* f);

inline std::string key_name(const File* g, int64_t id) { return key(g, id); }

inline bool whole_type(KvType t) {
    switch (t) {
        case U8: case I8: case U16: case I16:
        case U32: case I32: case U64: case I64: case Bool:
            return true;
        default: return false;
    }
}
inline bool number_type(KvType t) { return whole_type(t) || t == F32 || t == F64; }
inline bool is_array(const File* g, int64_t id) { return kv_type(g, id) == Arr; }

// Element i of raw data of type t (t a number type; the caller checked i against the length).
inline double element(KvType t, const void* d, size_t i) {
    switch (t) {
        case U8:   return ((const uint8_t*)d)[i];
        case I8:    return ((const int8_t*)d)[i];
        case Bool:    return ((const uint8_t*)d)[i] != 0;
        case U16:  return ((const uint16_t*)d)[i];
        case I16:   return ((const int16_t*)d)[i];
        case U32:  return ((const uint32_t*)d)[i];
        case I32:   return ((const int32_t*)d)[i];
        case U64:  return (double)((const uint64_t*)d)[i];
        case I64:   return (double)((const int64_t*)d)[i];
        case F32: return ((const float*)d)[i];
        case F64: return ((const double*)d)[i];
        default: return 0;
    }
}
// A whole number that fits in int64 (the 64-bit types read exactly, not through a double).
inline int64_t element_int(KvType t, const void* d, size_t i) {
    if (t == U64) { const uint64_t v = ((const uint64_t*)d)[i]; return v > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)v; }
    if (t == I64) return ((const int64_t*)d)[i];
    return (int64_t)element(t, d, i);
}

// One value (not a list).
inline int64_t int_val(const File* g, int64_t id) {
    const KvType t = kv_type(g, id);
    if (!whole_type(t)) throw std::runtime_error("setting " + key_name(g, id) + " should be a whole number");
    return element_int(t, val_data(g, id), 0);
}
inline double num_val(const File* g, int64_t id) {
    const KvType t = kv_type(g, id);
    if (!number_type(t)) throw std::runtime_error("setting " + key_name(g, id) + " should be a number");
    return element(t, val_data(g, id), 0);
}
inline bool bool_val(const File* g, int64_t id) { return int_val(g, id) != 0; }
inline std::string str_val(const File* g, int64_t id) {
    if (kv_type(g, id) != Str) throw std::runtime_error("setting " + key_name(g, id) + " should be text");
    return val_str(g, id);
}

// Lists. arr_n is 0 for a key that isn't a list.
inline size_t arr_n(const File* g, int64_t id) { return is_array(g, id) ? arr_len(g, id) : 0; }
inline bool num_array(const File* g, int64_t id) { return is_array(g, id) && number_type(arr_type(g, id)); }
inline bool str_array(const File* g, int64_t id) { return is_array(g, id) && arr_type(g, id) == Str; }
inline void need_num_array(const File* g, int64_t id) {
    if (!num_array(g, id)) throw std::runtime_error("setting " + key_name(g, id) + " should be a list of numbers");
}
inline int64_t arr_int(const File* g, int64_t id, size_t i) {
    need_num_array(g, id);
    if (i >= arr_len(g, id)) throw std::runtime_error("setting " + key_name(g, id) + " is too short");
    const KvType t = arr_type(g, id);
    if (t == F32 || t == F64) throw std::runtime_error("setting " + key_name(g, id) + " should be whole numbers");
    return element_int(t, arr_data(g, id), i);
}
inline double arr_num(const File* g, int64_t id, size_t i) {
    need_num_array(g, id);
    if (i >= arr_len(g, id)) throw std::runtime_error("setting " + key_name(g, id) + " is too short");
    return element(arr_type(g, id), arr_data(g, id), i);
}
inline std::string arr_str(const File* g, int64_t id, size_t i) {
    if (!str_array(g, id)) throw std::runtime_error("setting " + key_name(g, id) + " should be a list of text");
    if (i >= arr_len(g, id)) throw std::runtime_error("setting " + key_name(g, id) + " is too short");
    return arr_text(g, id, i);
}

// Clamped to int (settings are sizes and counts; a value past INT_MAX is refused by the caller's range checks).
inline int clamp_int(int64_t v) { return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : (int)v; }

}  // namespace tierlm::gg
