// gguf_diff: prints a GGUF model's settings and tensor table in one plain text format, so two readers' views can be
// compared with `diff`. The default reader is the engine's own (engine/core/gguf.*). The same format comes
// from engine/core/tests/gguf_py_dump.py (gguf-py).
//
// usage: gguf_diff [--one] [--hash-arrays N] [--types] model.gguf
//   --one            only the file named (no split handling)
//   --hash-arrays N  arrays longer than N print as a count and a hash of their elements (default: all elements)
//   --types          print the tensor type table and stop
// exit: 0 printed, 2 the file was refused (the reason on stderr), 1 usage
//
// Format (one record a line; strings in double quotes, bytes outside printable ASCII and " \ as \xHH):
//   model parts=<n> tensors=<n>
//   part <p> file="<base name>" version=<v> alignment=<a> kv=<n> tensors=<n> data=<data section offset> size=<bytes>
//   kv <p> "<key>" <value>
//   tensor <p> "<name>" <TYPE> ne=[<ne0>,<ne1>,...] offset=<absolute> rel=<in data section> bytes=<n>
// value: <type>:<scalar> | arr<<elem>>[<n>]{<v>,<v>,...} | arr<<elem>>[<n>]#<fnv1a-64 hex>
//   a scalar inside an array has no type prefix; f32 prints %.9g, f64 %.17g, a non-finite float as nan/inf/-inf with
//   its bits (nan:0x...); bool as true/false (any non-zero byte is true).
#include "../engine/core/gguf.h"
#include "../engine/core/gguf_types.h"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>


namespace {

using tlm::KvType;

std::string quote(const std::string& s) {
    std::string o = "\"";
    for (unsigned char ch : s) {
        if (ch >= 0x20 && ch < 0x7f && ch != '"' && ch != '\\') o += (char)ch;
        else { char b[8]; std::snprintf(b, sizeof b, "\\x%02x", ch); o += b; }
    }
    return o + "\"";
}

std::string base_name(const std::string& p) {
    const size_t k = p.find_last_of("/\\");
    return k == std::string::npos ? p : p.substr(k + 1);
}

// One number of type t from its little-endian bytes.
std::string scalar_text(KvType t, const uint8_t* b) {
    char buf[64];
    switch (t) {
        case KvType::U8:  std::snprintf(buf, sizeof buf, "%u", (unsigned)b[0]); break;
        case KvType::I8:  std::snprintf(buf, sizeof buf, "%d", (int)(int8_t)b[0]); break;
        case KvType::Bool: return b[0] ? "true" : "false";
        case KvType::U16: { uint16_t v; std::memcpy(&v, b, 2); std::snprintf(buf, sizeof buf, "%u", (unsigned)v); break; }
        case KvType::I16: { int16_t v; std::memcpy(&v, b, 2); std::snprintf(buf, sizeof buf, "%d", (int)v); break; }
        case KvType::U32: { uint32_t v; std::memcpy(&v, b, 4); std::snprintf(buf, sizeof buf, "%" PRIu32, v); break; }
        case KvType::I32: { int32_t v; std::memcpy(&v, b, 4); std::snprintf(buf, sizeof buf, "%" PRId32, v); break; }
        case KvType::U64: { uint64_t v; std::memcpy(&v, b, 8); std::snprintf(buf, sizeof buf, "%" PRIu64, v); break; }
        case KvType::I64: { int64_t v; std::memcpy(&v, b, 8); std::snprintf(buf, sizeof buf, "%" PRId64, v); break; }
        case KvType::F32: {
            float v; uint32_t bits; std::memcpy(&v, b, 4); std::memcpy(&bits, b, 4);
            if (std::isnan(v)) std::snprintf(buf, sizeof buf, "nan:0x%08" PRIx32, bits);
            else if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
            else std::snprintf(buf, sizeof buf, "%.9g", (double)v);
            break;
        }
        case KvType::F64: {
            double v; uint64_t bits; std::memcpy(&v, b, 8); std::memcpy(&bits, b, 8);
            if (std::isnan(v)) std::snprintf(buf, sizeof buf, "nan:0x%016" PRIx64, bits);
            else if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
            else std::snprintf(buf, sizeof buf, "%.17g", v);
            break;
        }
        default: return "?";
    }
    return buf;
}

uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

// Array printing shared by both readers: elements already turned into text.
std::string array_text(KvType elem, const std::vector<std::string>& items, long hash_over) {
    std::string head = std::string("arr<") + tlm::kv_type_name(elem) + ">[" + std::to_string(items.size()) + "]";
    std::string body;
    for (size_t i = 0; i < items.size(); ++i) { if (i) body += ","; body += items[i]; }
    if (hash_over >= 0 && (long)items.size() > hash_over) {
        char b[24]; std::snprintf(b, sizeof b, "#%016" PRIx64, fnv1a(body));
        return head + b;
    }
    return head + "{" + body + "}";
}

std::string value_text(const tlm::GgufValue& v, bool prefix, long hash_over) {
    if (v.type == KvType::Str) return (prefix ? "str:" : "") + quote(v.str);
    if (v.type != KvType::Arr) {
        uint8_t b[8]; std::memcpy(b, &v.bits, 8);
        return (prefix ? std::string(tlm::kv_type_name(v.type)) + ":" : "") + scalar_text(v.type, b);
    }
    std::vector<std::string> items;
    items.reserve((size_t)v.count);
    if (v.elem == KvType::Str) for (const auto& s : v.strs) items.push_back(quote(s));
    else if (v.elem == KvType::Arr) for (const auto& a : v.arrs) items.push_back(value_text(a, false, hash_over));
    else {
        const size_t n = tlm::kv_type_size(v.elem);
        for (uint64_t i = 0; i < v.count; ++i) items.push_back(scalar_text(v.elem, v.raw.data() + i * n));
    }
    return array_text(v.elem, items, hash_over);
}

std::string type_name(int t) {
    const tlm::GgufTypeRow* r = tlm::gguf_type(t);
    return r ? r->name : "TYPE" + std::to_string(t);
}

std::string tensor_line(int part, const std::string& name, int type, int n_dims, const int64_t* ne, uint64_t off,
                        uint64_t rel, uint64_t bytes) {
    std::string s = "tensor " + std::to_string(part) + " " + quote(name) + " " + type_name(type) + " ne=[";
    for (int d = 0; d < n_dims; ++d) { if (d) s += ","; s += std::to_string(ne[d]); }
    s += "] offset=" + std::to_string(off) + " rel=" + std::to_string(rel) + " bytes=" + std::to_string(bytes);
    return s;
}

int dump_tlm(const std::string& path, bool one, long hash_over) {
    std::vector<std::unique_ptr<tlm::GgufPart>> parts;
    std::vector<tlm::GgufTensorInfo> tensors;
    std::unique_ptr<tlm::GgufFile> f;
    if (one) {
        parts.push_back(std::make_unique<tlm::GgufPart>());
        tlm::Status s = tlm::read_gguf_part(path, *parts[0], tensors, 0, true);
        if (!s.ok()) { std::fprintf(stderr, "error: %s\n", s.why.c_str()); return 2; }
    } else {
        tlm::Status s = tlm::open_gguf_file(path, f);
        if (!s.ok()) { std::fprintf(stderr, "error: %s\n", s.why.c_str()); return 2; }
        tensors = f->tensors();
    }
    const int np = one ? 1 : f->part_count();
    std::printf("model parts=%d tensors=%zu\n", np, tensors.size());
    for (int p = 0; p < np; ++p) {
        const tlm::GgufPart& P = one ? *parts[0] : f->part(p);
        std::printf("part %d file=%s version=%u alignment=%u kv=%zu tensors=%zu data=%" PRIu64 " size=%" PRIu64 "\n",
                    p, quote(base_name(P.path)).c_str(), P.version, P.alignment, P.kv.size(), P.n_tensors,
                    P.data_offset, P.file_size);
        for (const tlm::GgufKv& kv : P.kv)
            std::printf("kv %d %s %s\n", p, quote(kv.key).c_str(), value_text(kv.val, true, hash_over).c_str());
        for (size_t i = P.first_tensor; i < P.first_tensor + P.n_tensors; ++i) {
            const tlm::GgufTensorInfo& t = tensors[i];
            std::printf("%s\n", tensor_line(p, t.name, t.type, t.n_dims, t.ne, t.offset, t.offset - P.data_offset,
                                            t.bytes).c_str());
        }
    }
    // Touch the first and last byte of each tensor through the mapping (catches a mapping that is shorter than the
    // checks believed; cheap: two pages a tensor).
    if (f) {
        unsigned sum = 0;
        for (size_t i = 0; i < tensors.size(); ++i)
            if (const uint8_t* d = f->tensor_data(i)) sum += d[0] + d[tensors[i].bytes - 1];
        std::fprintf(stderr, "data check: %zu tensors mapped (sum %u)\n", tensors.size(), sum);
    }
    return 0;
}


int usage() {
    std::fprintf(stderr, "usage: gguf_diff [--one] [--hash-arrays N] [--types] model.gguf\n");
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    bool one = false, types = false;
    long hash_over = -1;
    std::string path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--one") one = true;
        else if (a == "--types") types = true;
        else if (a == "--hash-arrays" && i + 1 < argc) hash_over = std::strtol(argv[++i], nullptr, 10);
        else if (!a.empty() && a[0] == '-') return usage();
        else path = a;
    }
    if (types) {
        int n = 0;
        const tlm::GgufTypeRow* t = tlm::gguf_types(n);
        for (int i = 0; i < n; ++i)
            std::printf("type %d %s blk=%d bytes=%d quant=%d quant_h=%d\n", t[i].id, t[i].name, t[i].blk, t[i].bytes,
                        (int)t[i].quant, (int)t[i].in_quant_h);
        return 0;
    }
    if (path.empty()) return usage();
    return dump_tlm(path, one, hash_over);
}
