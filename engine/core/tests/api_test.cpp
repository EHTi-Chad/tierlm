// Checks the GgufIndex contract's getters and the mapped tensor bytes on the files make_edge_cases.py writes.
// usage: gguf_api_test <edge case dir>
#include "../gguf.h"
#include "../gguf_types.h"

#include <cmath>
#include <cstdio>
#include <cstring>

static int g_fail = 0, g_pass = 0;
#define CHECK(c) do { if (c) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: gguf_api_test <dir>\n"); return 1; }
    const std::string dir = argv[1];
    using namespace tlm;

    {   // settings
        std::unique_ptr<GgufIndex> m;
        Status s = open_gguf(dir + "/edge_all_kv.gguf", m);
        CHECK(s.ok());
        if (!s.ok()) { std::printf("%s\n", s.why.c_str()); return 1; }
        int64_t i = 0; double d = 0; bool b = false; std::string str;
        CHECK(m->type_of("t.u8") == KvType::U8);
        CHECK(m->type_of("missing") == KvType::None);
        CHECK(m->get_int("t.u8", i) && i == 255);
        CHECK(m->get_int("t.i8", i) && i == -128);
        CHECK(m->get_int("t.u16", i) && i == 65535);
        CHECK(m->get_int("t.i16", i) && i == -32768);
        CHECK(m->get_int("t.u32", i) && i == 4294967295LL);
        CHECK(m->get_int("t.i32", i) && i == -2147483648LL);
        CHECK(!m->get_int("t.u64.max", i));                 // above INT64_MAX: refused, not clamped
        CHECK(m->get_float("t.u64.max", d) && d == 18446744073709551615.0);
        CHECK(m->get_int("t.u64.small", i) && i == 7);
        CHECK(m->get_int("t.i64.min", i) && i == INT64_MIN);
        CHECK(m->get_int("t.bool.true", i) && i == 1);
        CHECK(!m->get_int("t.f32", i));                     // a float is not a whole number
        CHECK(!m->get_int("t.str.empty", i));
        CHECK(m->get_float("t.f32", d) && (float)d == 0.1f);
        CHECK(m->get_float("t.f64", d) && d == 1.0 / 3.0);
        CHECK(m->get_float("t.i32", d) && d == -2147483648.0);
        CHECK(m->get_float("t.f32.nan", d) && std::isnan(d));
        CHECK(m->get_bool("t.bool.true", b) && b);
        CHECK(m->get_bool("t.bool.false", b) && !b);
        CHECK(m->get_bool("t.u8", b) && b);
        CHECK(!m->get_bool("t.str.empty", b));
        CHECK(m->get_str("t.str.empty", str) && str.empty());
        CHECK(m->get_str("t.str.nul", str) && str.size() == 11 && str[3] == '\0');
        CHECK(!m->get_str("t.u8", str));
        std::vector<int64_t> iv; std::vector<float> fv; std::vector<std::string> sv;
        CHECK(m->get_ints("t.arr.i8", iv) && iv == std::vector<int64_t>({-1, 2, -128}));
        CHECK(m->get_ints("t.arr.u32", iv) && iv.size() == 3 && iv[2] == 4294967295LL);
        CHECK(m->get_ints("t.arr.bool", iv) && iv == std::vector<int64_t>({1, 0, 1}));
        CHECK(!m->get_ints("t.arr.u64", iv));               // holds UINT64_MAX
        CHECK(m->get_ints("t.arr.i64", iv) && iv[0] == INT64_MIN);
        CHECK(!m->get_ints("t.arr.f32", iv));
        CHECK(!m->get_ints("t.arr.str", iv));
        CHECK(!m->get_ints("t.arr.nested.i32", iv));
        CHECK(m->get_ints("t.arr.empty.i32", iv) && iv.empty());
        CHECK(m->get_floats("t.arr.f32", fv) && fv.size() == 3 && fv[1] == -1.25f);
        CHECK(m->get_floats("t.arr.i16", fv) && fv[0] == -32768.f);
        CHECK(!m->get_floats("t.arr.str", fv));
        CHECK(m->get_strs("t.arr.str", sv) && sv.size() == 4 && sv[1].empty() && sv[3] == "x\"y");
        CHECK(m->get_strs("t.arr.empty.str", sv) && sv.empty());
        CHECK(!m->get_strs("t.arr.u8", sv));
        CHECK(m->keys().size() == 41 && m->keys()[0] == "general.architecture");
        auto* f = static_cast<GgufFile*>(m.get());
        const GgufValue* n = f->find("t.arr.nested3");
        CHECK(n && n->type == KvType::Arr && n->elem == KvType::Arr && n->count == 2);
        CHECK(n && n->arrs[0].elem == KvType::Arr && n->arrs[0].arrs[1].count == 2);
        int64_t e = 0;
        CHECK(n && n->arrs[0].arrs[1].elem_int(1, e) && e == 3);
        const GgufValue* ne = f->find("t.arr.nested.i32");
        CHECK(ne && ne->arrs[2].count == 0);
        CHECK(m->tensors().size() == 1 && m->parts().size() == 1);
        const float* w = (const float*)f->tensor_data(0);
        CHECK(w && w[0] == 0.f && w[11] == 11.f);
    }

    {   // every tensor type, mapped bytes
        std::unique_ptr<GgufFile> f;
        Status s = open_gguf_file(dir + "/edge_all_types.gguf", f);
        CHECK(s.ok());
        if (!s.ok()) { std::printf("%s\n", s.why.c_str()); return 1; }
        CHECK(f->tensors().size() > 100);
        bool bytes_ok = true, sizes_ok = true;
        for (size_t k = 0; k < f->tensors().size(); ++k) {
            const GgufTensorInfo& t = f->tensors()[k];
            const GgufTypeRow* r = gguf_type(t.type);
            uint64_t n = (uint64_t)(t.ne[0] / r->blk) * r->bytes * t.ne[1] * t.ne[2] * t.ne[3];
            if (n != t.bytes) sizes_ok = false;
            const uint8_t* d = f->tensor_data(k);
            for (uint64_t j = 0; d && j < t.bytes; ++j)
                if (d[j] != (uint8_t)((k * 31 + j) % 251)) { bytes_ok = false; break; }
            if (!d) bytes_ok = false;
            if (t.offset % 32) sizes_ok = false;
        }
        CHECK(sizes_ok);
        CHECK(bytes_ok);
        CHECK(f->tensor("t0.F32.1d") != nullptr && f->tensor("nope") == nullptr);
    }

    {   // split: open any part, get all three
        std::unique_ptr<GgufFile> f;
        Status s = open_gguf_file(dir + "/edge_split-00002-of-00003.gguf", f);
        CHECK(s.ok());
        if (s.ok()) {
            CHECK(f->part_count() == 3 && f->tensors().size() == 5);
            CHECK(f->parts()[0].find("-00001-of-00003.gguf") != std::string::npos);
            CHECK(f->tensors()[4].part == 2 && f->tensors()[4].name == "s4");
            const uint16_t* h = (const uint16_t*)f->tensor_data(4);
            CHECK(h && h[0] == 0x4400);                      // 4.0 in f16
            std::string name;
            CHECK(f->get_str("general.name", name) && name == "split test");
        } else std::printf("%s\n", s.why.c_str());
        GgufOpenOptions one; one.follow_split = false;
        s = open_gguf_file(dir + "/edge_split-00001-of-00003.gguf", f, one);
        CHECK(s.ok() && f->part_count() == 1 && f->tensors().size() == 2);
    }

    {   // the type table agrees with itself
        int n = 0;
        const GgufTypeRow* t = gguf_types(n);
        CHECK(n == 36);
        for (const char* name : {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "TQ1_0", "TQ2_0",
                                 "Q1_0", "Q2_0"}) {
            bool found = false;
            for (int i = 0; i < n; ++i) found |= std::strcmp(t[i].name, name) == 0;
            CHECK(found);
        }
        CHECK(!gguf_type(4) && !gguf_type(31) && !gguf_type(36) && !gguf_type(44) && !gguf_type(-1));
        uint64_t rb = 0;
        CHECK(gguf_row_bytes(42, 128, rb) && rb == 36);
        CHECK(!gguf_row_bytes(2, 33, rb));
    }

    {   // errors come back as Status, not crashes
        std::unique_ptr<GgufIndex> m;
        Status s = open_gguf(dir + "/does-not-exist.gguf", m);
        CHECK(!s.ok() && s.code == Code::BadFile && s.why.find("can't open") != std::string::npos);
    }

    std::printf("api_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
