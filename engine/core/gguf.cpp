// tierlm engine core: our own GGUF reader. See gguf.h.
//
// GGUF layout (little-endian throughout):
//   "GGUF", u32 version (2 or 3; 1 used 32-bit counts and is refused), u64 tensor count, u64 setting count,
//   settings: { string key, u32 value type, value },
//   tensor records: { string name, u32 dims, u64 ne[dims], u32 tensor type, u64 offset into the data section },
//   padding up to general.alignment (default 32), the data section.
//   A string is u64 length + bytes (no terminator). An array value is u32 element type, u64 count, the elements.
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "gguf_types.h"

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the GGUF reader assumes a little-endian host");
#endif

namespace tlm {

namespace {

constexpr int kMaxDims = 4;
constexpr int kMaxNesting = 8;              // arrays of arrays deeper than this are refused
// Limits far above any real model, so a hostile header can't make the reader allocate many times the file's size
// (an element of a text array costs a std::string even when the file spends only 8 bytes on it).
constexpr uint64_t kMaxArrayItems = 1ull << 24;   // largest real vocabularies / merge lists are ~1M
constexpr uint64_t kMaxKv = 1ull << 20;
constexpr uint64_t kMaxTensors = 1ull << 22;
constexpr uint64_t kMinKvBytes = 8 + 4 + 1; // empty key, type, smallest value
constexpr uint64_t kMinTensorBytes = 8 + 4 + 4 + 8;

struct BadFile : std::runtime_error {
    explicit BadFile(const std::string& w) : std::runtime_error(w) {}
};

std::string num(uint64_t v) { return std::to_string(v); }

// Reads the mapped header with every access checked against the file's end.
class Cursor {
public:
    Cursor(const uint8_t* p, uint64_t n) : p_(p), n_(n) {}
    uint64_t pos() const { return pos_; }
    uint64_t left() const { return n_ - pos_; }

    [[noreturn]] void fail(const std::string& what) const { fail_at(pos_, what); }
    [[noreturn]] void fail_at(uint64_t at, const std::string& what) const {
        throw BadFile("byte " + num(at) + ": " + what);
    }

    void need(uint64_t bytes, const char* what) const {
        if (bytes > left())
            fail("the file ends inside " + std::string(what) + " (needs " + num(bytes) + " bytes, " + num(left()) +
                 " left)");
    }
    void bytes(void* dst, uint64_t n, const char* what) {
        need(n, what);
        if (n) std::memcpy(dst, p_ + pos_, (size_t)n);
        pos_ += n;
    }
    uint32_t u32(const char* what) { uint32_t v; bytes(&v, 4, what); return v; }
    uint64_t u64(const char* what) { uint64_t v; bytes(&v, 8, what); return v; }
    std::string str(const char* what) {
        const uint64_t at = pos_;
        const uint64_t len = u64(what);
        if (len > left())
            fail_at(at, std::string(what) + " says it is " + num(len) + " bytes long, but only " + num(left()) +
                            " bytes of the file are left");
        std::string s((const char*)p_ + pos_, (size_t)len);
        pos_ += len;
        return s;
    }

private:
    const uint8_t* p_;
    uint64_t n_;
    uint64_t pos_ = 0;
};

bool known_kv_type(uint32_t t) { return t <= (uint32_t)KvType::F64; }

// Smallest number of bytes one element of type t takes in the file (for the count-vs-file-size check).
uint64_t min_elem_bytes(KvType t) {
    if (t == KvType::Str) return 8;
    if (t == KvType::Arr) return 12;
    return kv_type_size(t);
}

void read_value(Cursor& c, KvType t, GgufValue& v, int depth, const std::string& key) {
    v.type = t;
    switch (t) {
        case KvType::Str:
            v.str = c.str(("the text of setting " + key).c_str());
            return;
        case KvType::Arr: {
            if (depth >= kMaxNesting) c.fail("setting " + key + ": arrays nested more than " + num(kMaxNesting) + " deep");
            const uint64_t at = c.pos();
            const uint32_t et = c.u32("an array's element type");
            if (!known_kv_type(et)) c.fail_at(at, "setting " + key + ": unknown array element type " + num(et));
            v.elem = (KvType)et;
            v.count = c.u64("an array's length");
            const uint64_t min = min_elem_bytes(v.elem);
            if (v.count > c.left() / min)
                c.fail_at(at + 4, "setting " + key + ": an array of " + num(v.count) + " " + kv_type_name(v.elem) +
                                      " can't fit in the " + num(c.left()) + " bytes left");
            if (v.elem == KvType::Str || v.elem == KvType::Arr) {
                if (v.count > kMaxArrayItems)
                    c.fail_at(at + 4, "setting " + key + ": an array of " + num(v.count) + " items (at most " +
                                          num(kMaxArrayItems) + " are read)");
                // grown as read, so memory follows what the file really holds
                for (uint64_t k = 0; k < v.count; ++k) {
                    if (v.elem == KvType::Str) v.strs.push_back(c.str(("an element of setting " + key).c_str()));
                    else { v.arrs.emplace_back(); read_value(c, KvType::Arr, v.arrs.back(), depth + 1, key); }
                }
            } else {
                v.raw.resize((size_t)(v.count * min));
                c.bytes(v.raw.data(), v.raw.size(), ("the elements of setting " + key).c_str());
            }
            return;
        }
        case KvType::None:
            c.fail("setting " + key + ": no value type");
        default: {
            const size_t n = kv_type_size(t);
            c.bytes(&v.bits, n, ("the value of setting " + key).c_str());
            return;
        }
    }
}

// a * b without overflow
bool mul_ok(uint64_t a, uint64_t b, uint64_t& out) {
    if (a && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

// Parses one file's header from its mapping.
void parse(const uint8_t* data, uint64_t size, GgufPart& p, std::vector<GgufTensorInfo>& tensors, int part_index, bool cut_ok = false) {
    Cursor c(data, size);
    char magic[4];
    c.bytes(magic, 4, "the magic number");
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        if (std::memcmp(magic, "FUGG", 4) == 0) c.fail_at(0, "a big-endian GGUF (not supported)");
        c.fail_at(0, "not a GGUF file (it doesn't start with \"GGUF\")");
    }
    p.version = c.u32("the version");
    if (p.version == 1) c.fail_at(4, "GGUF version 1 is too old (versions 2 and 3 are read)");
    if (p.version != 2 && p.version != 3) {
        if ((p.version & 0xffff) == 0) c.fail_at(4, "a big-endian GGUF (not supported)");
        c.fail_at(4, "unknown GGUF version " + num(p.version) + " (versions 2 and 3 are read)");
    }
    const uint64_t n_tensors = c.u64("the tensor count");
    const uint64_t n_kv = c.u64("the setting count");
    if (n_kv > kMaxKv) c.fail_at(16, "the header says " + num(n_kv) + " settings (at most " + num(kMaxKv) + " are read)");
    if (n_tensors > kMaxTensors)
        c.fail_at(8, "the header says " + num(n_tensors) + " tensors (at most " + num(kMaxTensors) + " are read)");
    if (n_kv > c.left() / kMinKvBytes)
        c.fail_at(16, "the header says " + num(n_kv) + " settings, more than the file can hold");
    if (n_tensors > c.left() / kMinTensorBytes)
        c.fail_at(8, "the header says " + num(n_tensors) + " tensors, more than the file can hold");

    std::unordered_map<std::string, size_t> seen;
    p.kv.clear();
    for (uint64_t i = 0; i < n_kv; ++i) {
        p.kv.emplace_back();
        GgufKv& kv = p.kv.back();
        const uint64_t at = c.pos();
        kv.key = c.str("a setting's name");
        if (!seen.emplace(kv.key, (size_t)i).second) c.fail_at(at, "setting " + kv.key + " appears twice");
        const uint64_t tat = c.pos();
        const uint32_t t = c.u32("a setting's type");
        if (!known_kv_type(t)) c.fail_at(tat, "setting " + kv.key + " has unknown value type " + num(t));
        read_value(c, (KvType)t, kv.val, 0, kv.key);
    }

    p.alignment = 32;
    auto al = seen.find("general.alignment");
    if (al != seen.end()) {
        const GgufValue& v = p.kv[al->second].val;
        if (v.type != KvType::U32) c.fail_at(0, "general.alignment should be a u32, not " + std::string(kv_type_name(v.type)));
        const uint32_t a = (uint32_t)v.bits;
        if (a == 0 || (a & (a - 1)) != 0) c.fail_at(0, "general.alignment " + num(a) + " is not a power of two");
        p.alignment = a;
    }

    p.first_tensor = tensors.size();
    p.n_tensors = (size_t)n_tensors;
    std::vector<uint64_t> rel((size_t)n_tensors);
    std::vector<uint64_t> at_info((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo ti;
        at_info[(size_t)i] = c.pos();
        ti.name = c.str("a tensor's name");
        const uint64_t dat = c.pos();
        const uint32_t nd = c.u32("a tensor's dimension count");
        if (nd > (uint32_t)kMaxDims)
            c.fail_at(dat, "tensor " + ti.name + " has " + num(nd) + " dimensions (at most " + num(kMaxDims) + ")");
        ti.n_dims = (int)nd;
        for (uint32_t d = 0; d < nd; ++d) {
            const uint64_t e = c.u64("a tensor's shape");
            if (e > (uint64_t)INT64_MAX) c.fail("tensor " + ti.name + ": dimension " + num(d) + " is too large");
            ti.ne[d] = (int64_t)e;
        }
        const uint64_t tat = c.pos();
        const uint32_t ty = c.u32("a tensor's type");
        if (!gguf_type(ty)) c.fail_at(tat, "tensor " + ti.name + " has unknown or retired type number " + num(ty));
        ti.type = (int)ty;
        rel[(size_t)i] = c.u64("a tensor's offset");
        ti.part = part_index;
        tensors.push_back(std::move(ti));
    }

    const uint64_t end = c.pos();
    const uint64_t pad = (p.alignment - end % p.alignment) % p.alignment;
    p.data_offset = end + pad;   // may pass the file's end when there are no tensors (or only empty ones)
    p.file_size = size;

    for (size_t i = 0; i < (size_t)n_tensors; ++i) {
        GgufTensorInfo& ti = tensors[p.first_tensor + i];
        const GgufTypeRow* tr = gguf_type(ti.type);
        uint64_t elems = 1;
        for (int d = 0; d < kMaxDims; ++d)
            if (!mul_ok(elems, (uint64_t)ti.ne[d], elems))
                c.fail_at(at_info[i], "tensor " + ti.name + ": its element count overflows");
        uint64_t row = 0;
        if (!gguf_row_bytes(ti.type, (uint64_t)ti.ne[0], row))
            c.fail_at(at_info[i], "tensor " + ti.name + ": a row of " + num((uint64_t)ti.ne[0]) +
                                      " numbers is not a whole number of " + tr->name + " blocks (" + num(tr->blk) + ")");
        uint64_t bytes = row;
        for (int d = 1; d < kMaxDims; ++d)
            if (!mul_ok(bytes, (uint64_t)ti.ne[d], bytes))
                c.fail_at(at_info[i], "tensor " + ti.name + ": its size overflows");
        ti.bytes = bytes;
        if (rel[i] % p.alignment)
            c.fail_at(at_info[i], "tensor " + ti.name + ": offset " + num(rel[i]) + " is not a multiple of the alignment " +
                                      num(p.alignment));
        if (rel[i] > UINT64_MAX - p.data_offset || p.data_offset + rel[i] > size || bytes > size - (p.data_offset + rel[i])) {
            if (cut_ok && rel[i] <= UINT64_MAX - p.data_offset) { ti.offset = p.data_offset + rel[i]; continue; }   // (only the start of the file was fetched)
            c.fail_at(at_info[i], "tensor " + ti.name + ": its data (" + num(bytes) + " bytes at " + num(rel[i]) +
                                      " into the data section) runs past the end of the file (" + num(size) + " bytes)");
        }
        ti.offset = p.data_offset + rel[i];
    }

    // No two tensors may share bytes (a file that says so is damaged).
    std::vector<size_t> order(p.n_tensors);
    for (size_t i = 0; i < order.size(); ++i) order[i] = p.first_tensor + i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return tensors[a].offset < tensors[b].offset; });
    for (size_t k = 1; k < order.size(); ++k) {
        const GgufTensorInfo& a = tensors[order[k - 1]];
        const GgufTensorInfo& b = tensors[order[k]];
        if (a.bytes && b.bytes && a.offset + a.bytes > b.offset)
            c.fail_at(0, "tensors " + a.name + " and " + b.name + " overlap in the data section");
    }
}

// "<stem>-00002-of-00005.gguf" -> stem, 2, 5. False if the name doesn't end that way.
bool split_name(const std::string& path, std::string& stem, int& no, int& of) {
    static const char kTail[] = "-00000-of-00000.gguf";
    const size_t tl = sizeof(kTail) - 1;
    if (path.size() < tl) return false;
    const std::string t = path.substr(path.size() - tl);
    for (size_t i = 0; i < tl; ++i) {
        const bool digit = kTail[i] == '0';
        if (digit ? !(t[i] >= '0' && t[i] <= '9') : t[i] != kTail[i]) return false;
    }
    no = std::stoi(t.substr(1, 5));
    of = std::stoi(t.substr(10, 5));
    stem = path.substr(0, path.size() - tl);
    return true;
}

std::string part_path(const std::string& stem, int no, int of) {
    char tail[40];
    std::snprintf(tail, sizeof(tail), "-%05d-of-%05d.gguf", no, of);
    return stem + tail;
}

const GgufValue* find_kv(const GgufPart& p, const char* key) {
    for (const GgufKv& kv : p.kv)
        if (kv.key == key) return &kv.val;
    return nullptr;
}

Status bad(const std::string& path, const std::string& why) { return Status::no(Code::BadFile, path + ": " + why); }

} // namespace

// ---------------------------------------------------------------- values

size_t kv_type_size(KvType t) {
    switch (t) {
        case KvType::U8: case KvType::I8: case KvType::Bool: return 1;
        case KvType::U16: case KvType::I16: return 2;
        case KvType::U32: case KvType::I32: case KvType::F32: return 4;
        case KvType::U64: case KvType::I64: case KvType::F64: return 8;
        default: return 0;
    }
}

const char* kv_type_name(KvType t) {
    switch (t) {
        case KvType::U8: return "u8";     case KvType::I8: return "i8";
        case KvType::U16: return "u16";   case KvType::I16: return "i16";
        case KvType::U32: return "u32";   case KvType::I32: return "i32";
        case KvType::F32: return "f32";   case KvType::Bool: return "bool";
        case KvType::Str: return "str";   case KvType::Arr: return "arr";
        case KvType::U64: return "u64";   case KvType::I64: return "i64";
        case KvType::F64: return "f64";   default: return "none";
    }
}

static bool whole(KvType t) {
    switch (t) {
        case KvType::U8: case KvType::I8: case KvType::U16: case KvType::I16: case KvType::U32: case KvType::I32:
        case KvType::U64: case KvType::I64: case KvType::Bool: return true;
        default: return false;
    }
}

// The value of `bits` (n = kv_type_size(t) low bytes) as int64 / double.
static bool bits_int(KvType t, uint64_t bits, int64_t& out) {
    switch (t) {
        case KvType::U8:  out = (uint8_t)bits; return true;
        case KvType::I8:  out = (int8_t)(uint8_t)bits; return true;
        case KvType::Bool: out = (uint8_t)bits != 0; return true;
        case KvType::U16: out = (uint16_t)bits; return true;
        case KvType::I16: out = (int16_t)(uint16_t)bits; return true;
        case KvType::U32: out = (uint32_t)bits; return true;
        case KvType::I32: out = (int32_t)(uint32_t)bits; return true;
        case KvType::U64: if (bits > (uint64_t)INT64_MAX) return false; out = (int64_t)bits; return true;
        case KvType::I64: out = (int64_t)bits; return true;
        default: return false;
    }
}
static bool bits_double(KvType t, uint64_t bits, double& out) {
    if (t == KvType::F32) { uint32_t b = (uint32_t)bits; float f; std::memcpy(&f, &b, 4); out = f; return true; }
    if (t == KvType::F64) { std::memcpy(&out, &bits, 8); return true; }
    if (t == KvType::U64) { out = (double)bits; return true; }
    int64_t i;
    if (!bits_int(t, bits, i)) return false;
    out = (double)i;
    return true;
}
static uint64_t elem_bits(const GgufValue& v, size_t i) {
    const size_t n = kv_type_size(v.elem);
    uint64_t b = 0;
    std::memcpy(&b, v.raw.data() + i * n, n);
    return b;
}

bool GgufValue::is_whole() const { return whole(type); }
bool GgufValue::is_number() const { return whole(type) || type == KvType::F32 || type == KvType::F64; }
bool GgufValue::as_int(int64_t& out) const { return bits_int(type, bits, out); }
bool GgufValue::as_double(double& out) const { return bits_double(type, bits, out); }
bool GgufValue::elem_int(size_t i, int64_t& out) const {
    if (type != KvType::Arr || !whole(elem) || i >= count) return false;
    return bits_int(elem, elem_bits(*this, i), out);
}
bool GgufValue::elem_double(size_t i, double& out) const {
    if (type != KvType::Arr || kv_type_size(elem) == 0 || i >= count) return false;
    return bits_double(elem, elem_bits(*this, i), out);
}

// ---------------------------------------------------------------- the model

const GgufValue* GgufFile::find(const std::string& key) const {
    auto it = kv_index_.find(key);
    return it == kv_index_.end() ? nullptr : &parts_[0]->kv[it->second].val;
}

KvType GgufFile::type_of(const std::string& key) const {
    const GgufValue* v = find(key);
    return v ? v->type : KvType::None;
}

bool GgufFile::get_int(const std::string& key, int64_t& out) const {
    const GgufValue* v = find(key);
    return v && v->as_int(out);
}

bool GgufFile::get_float(const std::string& key, double& out) const {
    const GgufValue* v = find(key);
    return v && v->as_double(out);
}

bool GgufFile::get_bool(const std::string& key, bool& out) const {
    int64_t i;
    if (!get_int(key, i)) return false;
    out = i != 0;
    return true;
}

bool GgufFile::get_str(const std::string& key, std::string& out) const {
    const GgufValue* v = find(key);
    if (!v || v->type != KvType::Str) return false;
    out = v->str;
    return true;
}

bool GgufFile::get_ints(const std::string& key, std::vector<int64_t>& out) const {
    const GgufValue* v = find(key);
    if (!v || v->type != KvType::Arr || !whole(v->elem)) return false;
    std::vector<int64_t> r((size_t)v->count);
    for (size_t i = 0; i < r.size(); ++i)
        if (!v->elem_int(i, r[i])) return false;
    out.swap(r);
    return true;
}

bool GgufFile::get_floats(const std::string& key, std::vector<float>& out) const {
    const GgufValue* v = find(key);
    if (!v || v->type != KvType::Arr || kv_type_size(v->elem) == 0) return false;
    std::vector<float> r((size_t)v->count);
    for (size_t i = 0; i < r.size(); ++i) {
        double d;
        if (!v->elem_double(i, d)) return false;
        r[i] = (float)d;
    }
    out.swap(r);
    return true;
}

bool GgufFile::get_strs(const std::string& key, std::vector<std::string>& out) const {
    const GgufValue* v = find(key);
    if (!v || v->type != KvType::Arr || v->elem != KvType::Str) return false;
    out = v->strs;
    return true;
}

std::vector<std::string> GgufFile::keys() const {
    std::vector<std::string> k;
    k.reserve(parts_[0]->kv.size());
    for (const GgufKv& kv : parts_[0]->kv) k.push_back(kv.key);
    return k;
}

const GgufTensorInfo* GgufFile::tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const uint8_t* GgufFile::tensor_data(size_t i) const {
    if (i >= tensors_.size()) return nullptr;
    const GgufTensorInfo& t = tensors_[i];
    const GgufPart& p = *parts_[(size_t)t.part];
    if (!p.map.data() || t.bytes == 0) return nullptr;
    return p.map.data() + t.offset;   // checked at open: offset + bytes <= file size
}

// ---------------------------------------------------------------- opening

Status read_gguf_part(const std::string& path, GgufPart& p, std::vector<GgufTensorInfo>& tensors, int part_index,
                      bool keep_map, bool cut_ok) {
    p.path = path;
    std::string why;
    if (!p.map.open(path, why)) return bad(path, why);
    const size_t before = tensors.size();
    try {
        parse(p.map.data(), p.map.size(), p, tensors, part_index, cut_ok);
    } catch (const BadFile& e) {
        tensors.resize(before);
        p.map.close();
        return bad(path, e.what());
    } catch (const std::bad_alloc&) {
        tensors.resize(before);
        p.map.close();
        return Status::no(Code::OutOfMemory, path + ": out of memory reading the header");
    }
    if (!keep_map) p.map.close();
    return Status::good();
}

Status parse_gguf_memory(const uint8_t* data, uint64_t size, const std::string& name, GgufPart& p,
                         std::vector<GgufTensorInfo>& tensors, int part_index) {
    p.path = name;
    const size_t before = tensors.size();
    try {
        parse(data, size, p, tensors, part_index);
    } catch (const BadFile& e) {
        tensors.resize(before);
        return bad(name, e.what());
    } catch (const std::bad_alloc&) {
        tensors.resize(before);
        return Status::no(Code::OutOfMemory, name + ": out of memory reading the header");
    }
    return Status::good();
}

Status open_gguf_file(const std::string& path_in, std::unique_ptr<GgufFile>& out, const GgufOpenOptions& opt) {
    auto m = std::unique_ptr<GgufFile>(new GgufFile());
    std::string path = path_in;
    std::string stem;
    int no = 0, of = 0;
    const bool named = split_name(path, stem, no, of);
    if (opt.follow_split && named && no != 1 && of > 1) path = part_path(stem, 1, of);   // start at part 1

    auto first = std::make_unique<GgufPart>();
    Status s = read_gguf_part(path, *first, m->tensors_, 0, opt.keep_map);
    if (!s.ok()) return s;

    int count = 1;
    if (const GgufValue* sc = find_kv(*first, "split.count")) {
        int64_t v;
        if (!sc->as_int(v) || v < 1 || v > 99999) return bad(path, "split.count is not a part count");
        count = (int)v;
    }
    m->parts_.push_back(std::move(first));
    m->paths_.push_back(path);

    if (count > 1 && opt.follow_split) {
        if (!named)
            return bad(path, "it is part of a " + num(count) + "-part model, but its name doesn't end in "
                             "-00001-of-" + part_path("", 1, count).substr(10, 5) + ".gguf");
        if (of != count)
            return bad(path, "the name says " + num(of) + " parts but split.count says " + num(count));
        for (int k = 2; k <= count; ++k) {
            const std::string pp = part_path(stem, k, count);
            auto part = std::make_unique<GgufPart>();
            s = read_gguf_part(pp, *part, m->tensors_, k - 1, opt.keep_map);
            if (!s.ok()) return s;
            int64_t pc = 0, pn = 0;
            const GgufValue* c = find_kv(*part, "split.count");
            if (!c || !c->as_int(pc) || pc != count)
                return bad(pp, "its split.count doesn't say " + num(count) + " like part 1's");
            const GgufValue* n = find_kv(*part, "split.no");
            if (n && (!n->as_int(pn) || pn != k - 1))
                return bad(pp, "its split.no should be " + num(k - 1));
            m->parts_.push_back(std::move(part));
            m->paths_.push_back(pp);
        }
        if (const GgufValue* tc = find_kv(*m->parts_[0], "split.tensors.count")) {
            int64_t v;
            if (!tc->as_int(v) || v != (int64_t)m->tensors_.size())
                return bad(path, "split.tensors.count says a different number of tensors than the " + num(count) +
                                 " parts hold (" + num(m->tensors_.size()) + ")");
        }
    }

    for (size_t i = 0; i < m->parts_[0]->kv.size(); ++i) m->kv_index_.emplace(m->parts_[0]->kv[i].key, i);
    for (size_t i = 0; i < m->tensors_.size(); ++i)
        if (!m->tensor_index_.emplace(m->tensors_[i].name, i).second)
            return bad(m->paths_[(size_t)m->tensors_[i].part], "tensor " + m->tensors_[i].name + " appears twice");
    out = std::move(m);
    return Status::good();
}

Status open_gguf(const std::string& path, std::unique_ptr<GgufIndex>& out) {
    std::unique_ptr<GgufFile> f;
    Status s = open_gguf_file(path, f, GgufOpenOptions{});
    if (s.ok()) out = std::move(f);
    return s;
}

} // namespace tlm
