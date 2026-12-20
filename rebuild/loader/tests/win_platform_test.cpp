// Windows test of src/platform/*_win.cpp (wave 6 merge). Build: x86_64-w64-mingw32-g++ -std=c++17 -Isrc rebuild/loader/tests/win_platform_test.cpp
//   src/platform/file_map_win.cpp src/platform/mapped_file_win.cpp -static -o t.exe   (MSVC: cl /std:c++17 /EHsc /utf-8 /Isrc ... ). Run: t.exe
#include "platform/file_map.h"
#include "platform/mapped_file.h"
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <string>
static int bad = 0;
#define CHECK(c, ...) do { if (!(c)) { ++bad; std::printf("FAIL %s: ", #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
static std::wstring W(const std::string& s) { int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0); std::wstring w(n, 0); MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n); w.pop_back(); return w; }
static void write_w(const std::string& u8, const std::string& bytes) {
    HANDLE h = CreateFileW(W(u8).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    DWORD w = 0; if (!bytes.empty()) WriteFile(h, bytes.data(), (DWORD)bytes.size(), &w, nullptr); CloseHandle(h);
}
int main() {
    wchar_t tmp[MAX_PATH + 1] = L""; GetTempPathW(MAX_PATH, tmp);
    char tmp8[4 * MAX_PATH] = ""; WideCharToMultiByte(CP_UTF8, 0, tmp, -1, tmp8, (int)sizeof(tmp8), nullptr, nullptr);
    const std::string dir = std::string(tmp8) + "w6-\xc3\xa9\xe6\xa8\xa1\xe5\x9e\x8b";   // %TEMP%\w6-é模型
    CreateDirectoryW(W(dir).c_str(), nullptr);
    const std::string f1 = dir + "\\mod\xc3\xa8le-\xf0\x9f\xa6\x99.gguf";     // "modèle-🦙.gguf" (a surrogate pair)
    std::string content(100000, 'x'); content[0] = 'G'; content[99999] = 'Z';
    write_w(f1, content);
    { tlm::os::FileMap m; std::string why;
      CHECK(m.open(f1, why), "%s", why.c_str());
      CHECK(m.size() == 100000 && m.data() && m.data()[0] == 'G' && m.data()[99999] == 'Z', "size %llu", (unsigned long long)m.size());
      tlm::os::FileMap m2(std::move(m)); CHECK(m2.size() == 100000 && m.size() == 0, "move"); }
    { const std::string e = dir + "\\empty.gguf"; write_w(e, ""); tlm::os::FileMap m; std::string why;
      CHECK(m.open(e, why) && m.size() == 0 && !m.data(), "empty: %s", why.c_str()); }
    { tlm::os::FileMap m; std::string why; CHECK(!m.open(dir + "\\missing.gguf", why) && why.find("error 2") != std::string::npos, "missing: %s", why.c_str());
      std::printf("missing file says: %s\n", why.c_str()); }
    { tlm::os::FileMap m; std::string why; CHECK(!m.open("C:\\bad\xe8name.gguf", why) && why == "the path is not valid UTF-8", "invalid utf8: %s", why.c_str()); }
    { MappedFile mf; mf.open(f1); CHECK(mf.size() == 100000 && mf.data()[99999] == 'Z', "MappedFile size %zu", mf.size());
      MappedFile::prefetch(mf.data(), mf.size()); MappedFile::prefetch_many({{mf.data(), 4096}, {mf.data() + 8192, 4096}}); }
    { bool threw = false; try { MappedFile mf; mf.open(dir + "\\missing.gguf"); } catch (const std::exception& e) { threw = true; std::printf("MappedFile missing says: %s\n", e.what()); }
      CHECK(threw, "MappedFile missing"); }
    { bool threw = false; try { MappedFile mf; mf.open("C:\\bad\xe8name.gguf"); } catch (const std::exception&) { threw = true; } CHECK(threw, "MappedFile bad utf8"); }
    CHECK(flush_to_disk(f1), "flush");
    unsigned long long fr = 0, tot = 0; CHECK(drive_space(dir, fr, tot) && tot > 0, "drive_space");
    unsigned long long a = 0, b = 0; CHECK(ram_now(a, b) && a > 0, "ram_now"); CHECK(commit_now(a, b) && a > 0, "commit_now");
    unsigned long long rt = 0, rr = 0; CHECK(ram_room(rt, rr, 0, true) && rt > 0, "ram_room");
    auto d = list_drives(); std::printf("drives: %zu", d.size()); for (auto& x : d) std::printf(" [%s]", x.path.c_str()); std::printf("\n");
    size_t k = keep_in_ram({{content.data(), content.size()}}); release_kept_ram(k);
    std::printf(bad ? "FAILED %d\n" : "ALL PASS\n", bad);
    return bad != 0;
}
