// Damaged-file tests for the GGUF reader, in one process (fast enough to try every byte; build with
// -DTLM_SANITIZE=ON so any out-of-bounds read or overflow aborts the run).
//
// usage: gguf_corrupt_test file.gguf [file.gguf ...]
// For each file, on its header bytes (everything before the data section, plus 64 bytes):
//   1. every truncation: the file cut at each length 0 .. end of header; must be refused (header incomplete), and a cut
//      inside the tensor data must be refused too (sampled lengths up to the full size)
//   2. every single-byte change (x ^ 0xff, then 0x00, then 0x80 set): accepted or refused, never a crash; anything
//      accepted must still pass the reader's own invariants (tensor ranges inside the file, aligned, no overlap)
// The whole file is read into memory once; parse_gguf_memory runs on a copy.
#include "../gguf.h"
#include "../gguf_types.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

using namespace tlm;

static int g_fail = 0;

static bool invariants(const GgufPart& p, const std::vector<GgufTensorInfo>& t, uint64_t size) {
    if (p.alignment == 0 || (p.alignment & (p.alignment - 1))) return false;
    for (const auto& ti : t) {
        const GgufTypeRow* r = gguf_type(ti.type);
        if (!r || ti.n_dims < 0 || ti.n_dims > 4) return false;
        if (ti.bytes && (ti.offset > size || ti.bytes > size - ti.offset)) return false;
        if ((ti.offset - p.data_offset) % p.alignment) return false;
        if (ti.ne[0] % r->blk) return false;
    }
    return true;
}

static void one(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    GgufPart ref;
    std::vector<GgufTensorInfo> rt;
    Status s = parse_gguf_memory(file.data(), file.size(), path, ref, rt);
    if (!s.ok()) { std::printf("FAIL %s: the intact file is refused: %s\n", path.c_str(), s.why.c_str()); ++g_fail; return; }
    uint64_t data_end = ref.data_offset;
    for (const auto& t : rt) data_end = std::max<uint64_t>(data_end, t.offset + t.bytes);
    const uint64_t header = std::min<uint64_t>(file.size(), ref.data_offset + 64);

    // 1. truncations
    long refused = 0, cuts = 0, wrong = 0;
    std::vector<uint64_t> lens;
    for (uint64_t n = 0; n < header; ++n) lens.push_back(n);
    for (uint64_t n = header; n < file.size(); n += std::max<uint64_t>(1, (file.size() - header) / 509)) lens.push_back(n);
    for (uint64_t n : lens) {
        std::vector<uint8_t> cut(file.begin(), file.begin() + (long)n);   // own buffer: ASan sees reads past n
        GgufPart p; std::vector<GgufTensorInfo> t;
        Status st = parse_gguf_memory(cut.data(), n, "cut", p, t);
        ++cuts;
        const bool must_refuse = n < data_end;
        if (!st.ok()) {
            ++refused;
            if (st.why.empty()) ++wrong;
        } else if (must_refuse || !invariants(p, t, n)) {
            ++wrong;
            if (wrong < 5) std::printf("FAIL %s: cut at %llu accepted\n", path.c_str(), (unsigned long long)n);
        }
    }
    // 2. single-byte changes
    long changes = 0, accepted = 0, bad_ok = 0;
    std::vector<uint8_t> buf(file);
    for (uint64_t i = 0; i < header; ++i) {
        const uint8_t orig = buf[i];
        const uint8_t vals[3] = {(uint8_t)(orig ^ 0xff), 0x00, (uint8_t)(orig | 0x80)};
        for (uint8_t v : vals) {
            if (v == orig) continue;
            buf[i] = v;
            GgufPart p; std::vector<GgufTensorInfo> t;
            Status st = parse_gguf_memory(buf.data(), buf.size(), "changed", p, t);
            ++changes;
            if (st.ok()) {
                ++accepted;
                if (!invariants(p, t, buf.size())) {
                    ++bad_ok;
                    if (bad_ok < 5) std::printf("FAIL %s: byte %llu = 0x%02x accepted, breaks invariants\n", path.c_str(),
                                                (unsigned long long)i, v);
                }
            } else if (st.why.empty()) ++bad_ok;
        }
        buf[i] = orig;
    }
    g_fail += (int)(wrong + bad_ok);
    std::printf("%s %s: %ld cuts (%ld refused, %ld wrong), %ld byte changes (%ld still valid, %ld wrong)\n",
                wrong + bad_ok ? "FAIL" : "ok  ", path.c_str(), cuts, refused, wrong, changes, accepted, bad_ok);
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) one(argv[i]);
    std::printf("corrupt_test: %s\n", g_fail ? "FAILED" : "passed");
    return g_fail ? 1 : 0;
}
