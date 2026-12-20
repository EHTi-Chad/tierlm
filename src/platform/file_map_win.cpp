// src/platform/file_map_win.cpp: the Windows half of platform/file_map.h (S9: was engine/core/os_map.cpp's _WIN32
// branch, unchanged). NOT COMPILED IN THE AGENT SANDBOX (no Windows toolchain there): build it on the 5090 PC before
// relying on it.
#ifdef _WIN32
#include "platform/file_map.h"

#include <cstring>
#include <utility>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace tlm::os {

static std::string last_error_text() {
    const DWORD e = GetLastError();
    char buf[256] = {0};
    FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, e, 0, buf, sizeof(buf), nullptr);
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s + " (error " + std::to_string((unsigned long)e) + ")";
}

bool FileMap::open(const std::string& path, std::string& why) {
    close();
    const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 0) { why = "the path is not valid UTF-8"; return false; }
    std::wstring wpath((size_t)wn, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wn);
    HANDLE f = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) { why = "can't open: " + last_error_text(); return false; }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz)) { why = "can't read the size: " + last_error_text(); CloseHandle(f); return false; }
    file_ = f;
    size_ = (uint64_t)sz.QuadPart;
    if (size_ == 0) return true;
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { why = "can't map: " + last_error_text(); close(); return false; }
    mapping_ = m;
    const void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) { why = "can't map: " + last_error_text(); close(); return false; }
    data_ = (const uint8_t*)p;
    return true;
}

void FileMap::close() {
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle((HANDLE)mapping_);
    if (file_) CloseHandle((HANDLE)file_);
    data_ = nullptr; mapping_ = nullptr; file_ = nullptr; size_ = 0;
}

} // namespace tlm::os

#endif
