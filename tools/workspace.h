// The workspace: one folder on the computer running tierlm that the model can work in, from tierlm's own chat page.
//
// The model gets five tools (tool calling, see agent.h): list_files, read_file and search_files run straight away;
// write_file and edit_file only propose a change, which the page shows as a diff and makes only when the user clicks
// Apply (with a fingerprint of the file as the user saw it, so a file changed since isn't overwritten). Nothing
// outside the folder can be read or written, and no commands are run. The server only offers this to the page on
// the computer running tierlm (see the checks in server.cpp).
#pragma once

#include <cctype>
#include <cstdlib>
#include "agent.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <thread>
#include <cwctype>
#include <atomic>
#include <mutex>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sddl.h>
#include <aclapi.h>
#else
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace workspace {

using json = nlohmann::json;
namespace fs = std::filesystem;

struct Error : std::runtime_error { using std::runtime_error::runtime_error; };

// The tools the model is given (OpenAI format). vision: the loaded model reads images, so it may look at the
// workspace's pictures too (view_image, 0.9.9).
inline std::string find_browser();
inline bool screenshots_on();
inline agent::ojson tools(bool vision = false, bool commands = false, bool shots = false) {
    using oj = agent::ojson;
    auto fn = [](const char* name, const char* desc, oj props, oj required) {
        oj params = oj::object();
        params["type"] = "object";
        params["properties"] = props;
        params["required"] = required;
        oj f = oj::object();
        f["name"] = name; f["description"] = desc; f["parameters"] = params;
        oj t = oj::object();
        t["type"] = "function"; t["function"] = f;
        return t;
    };
    auto prop = [](const char* type, const char* desc) { oj p = oj::object(); p["type"] = type; p["description"] = desc; return p; };
    auto props = [](std::initializer_list<std::pair<const char*, oj>> l) { oj o = oj::object(); for (auto& [k, v] : l) o[k] = v; return o; };
    oj t = oj::array();
    t.push_back(fn("list_files", "List the files and folders in a folder of the workspace. Folders end with /.",
                   props({{"path", prop("string", "Folder, relative to the workspace; empty for the workspace itself")},
                          {"recursive", prop("boolean", "Also list what's in the subfolders (a few levels deep)")}}), oj::array()));
    t.push_back(fn("read_file", "Read a text file in the workspace.",
                   props({{"path", prop("string", "File path, relative to the workspace")},
                          {"start_line", prop("integer", "First line to read (1-based); optional")},
                          {"end_line", prop("integer", "Last line to read; optional")}}), oj::array({"path"})));
    t.push_back(fn("search_files", "Find the lines that contain some text (not case sensitive) in the workspace's files.",
                   props({{"query", prop("string", "The text to look for")},
                          {"path", prop("string", "Folder or file to search, relative to the workspace; optional")}}), oj::array({"query"})));
    t.push_back(fn("write_file", "Create a file, or replace a file's whole content. The user sees the change and approves it before it is made.",
                   props({{"path", prop("string", "File path, relative to the workspace")},
                          {"content", prop("string", "The complete new content of the file")}}), oj::array({"path", "content"})));
    t.push_back(fn("edit_file", "Replace one piece of text in a file. old_text must appear exactly once in the file, copied exactly, "
                                "including indentation. The user sees the change and approves it before it is made.",
                   props({{"path", prop("string", "File path, relative to the workspace")},
                          {"old_text", prop("string", "The exact text to replace")},
                          {"new_text", prop("string", "The text to put in its place")}}), oj::array({"path", "old_text", "new_text"})));
    if (commands)
        t.push_back(fn("run_command", "Run a command in the workspace folder (cmd.exe on Windows, sh elsewhere): tests, a build, a script. "
                                      "The user sees the command and decides whether it runs. You get its exit code and output (stdout "
                                      "and stderr together). It is stopped after timeout_seconds (default 300, at most 1800). It can't "
                                      "be typed into: use commands that don't wait for input. Normally it is sandboxed: it can write only inside the "
                                      "workspace, and installs land there (pip installs as a user package, npm -g, caches and temp files "
                                      "go in the workspace's .tierlm folder), so install what you need without --global system changes.",
                       props({{"command", prop("string", "The command line")},
                              {"timeout_seconds", prop("integer", "Stop it after this many seconds (default 300, at most 1800)")}}),
                       oj::array({"command"})));
    if (vision && shots && screenshots_on() && !find_browser().empty())
        t.push_back(fn("screenshot_page", "Open a web page (an .html file in the workspace) in a hidden browser, let it run for a moment, "
                                          "and look at a screenshot of it, with anything it wrote to the console (errors included). "
                                          "Use it to check how a page you made looks, and fix what's wrong.",
                       props({{"path", prop("string", "The .html file, relative to the workspace")},
                              {"width", prop("integer", "Window width in pixels (default 1280)")},
                              {"height", prop("integer", "Window height in pixels (default 800)")},
                              {"wait_ms", prop("integer", "How long the page runs before the picture, in ms (default 2000, at most 15000)")}}),
                       oj::array({"path"})));
    if (vision)
        t.push_back(fn("view_image", "Look at an image file in the workspace (PNG, JPEG, GIF, WebP or BMP): the picture itself is "
                                     "shown to you, as if the user had attached it.",
                       props({{"path", prop("string", "Image file path, relative to the workspace")}}), oj::array({"path"})));
    return t;
}

// What the model is told about the workspace (added to the system prompt).
inline std::string instructions(const std::string& folder, bool vision = false, bool commands = false, bool shots = false) {
    return "You are working with the files in the workspace folder " + folder + " on the user's computer. Use the tools to look "
           "at files before you answer questions about them or change them; paths are relative to the workspace. write_file and "
           "edit_file only propose a change: the user sees it and decides whether to make it. Prefer edit_file for small changes "
           "to existing files. " + std::string(vision ? "To see a picture in the workspace (a reference image, a screenshot, a mock-up), "
           "use view_image. " : "") + (vision && shots && screenshots_on() && !find_browser().empty() ?
           "After making or changing a web page, use screenshot_page to see how it looks and fix what's wrong. " : "") + (commands ? "You can run commands in the folder with run_command (the user approves "
           "each one): use it to run tests, builds or scripts and check your work." : "You can't run commands.");
}

inline bool changes_files(const std::string& tool) { return tool == "write_file" || tool == "edit_file"; }

// A path from the model, as a file inside the workspace. Anything that leads outside it (.., an absolute path
// elsewhere, a link pointing out) is refused.
inline fs::path inside(const fs::path& root, const std::string& rel) {
    std::error_code ec;
    const fs::path base = fs::weakly_canonical(root, ec);
    if (ec || !fs::is_directory(base, ec)) throw Error("the workspace folder doesn't exist any more: choose it again in tierlm's settings");
    std::string r = agent::trim(rel);
    while (!r.empty() && (r == "." || r == "./" || r == ".\\")) r.clear();
    // A path with a drive, a root or a network share (\\server\share) is refused by its spelling, before the file
    // system is asked anything (looking a share up would contact that server), unless it spells out a place inside
    // the workspace.
    {
        const fs::path rp = fs::u8path(r);
        if (rp.has_root_name() || rp.has_root_directory()) {
            const fs::path in = rp.lexically_normal().lexically_relative(base);
            if (in.empty() || *in.begin() == "..")
                throw Error(rel + " is outside the workspace; only files inside it can be used (give paths relative to the workspace)");
        }
    }
    const fs::path full = fs::weakly_canonical(r.empty() ? base : base / fs::u8path(r), ec);
    if (ec) throw Error("can't use the path " + rel);
    const fs::path inner = full.lexically_relative(base);
    if (inner.empty() || *inner.begin() == "..") throw Error(rel + " is outside the workspace; only files inside it can be used");
    return full;
}

inline std::string shown(const fs::path& root, const fs::path& p) {
    std::error_code ec;
    const fs::path r = p.lexically_relative(fs::weakly_canonical(root, ec));
    return r.empty() || r == "." ? std::string(".") : r.generic_u8string();
}

inline std::string slurp(const fs::path& p, size_t cap) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw Error("can't open " + p.filename().u8string());
    std::string s(cap, '\0');
    f.read(&s[0], (std::streamsize)cap);
    s.resize((size_t)f.gcount());
    return s;
}

inline bool binary(const std::string& s) { const size_t z = s.find('\0'); return z != std::string::npos && z < 8192; }

inline bool skip_dir(const std::string& name) {
    static const char* skip[] = {".git", "node_modules", "__pycache__", ".venv", "venv", ".vs", ".idea", ".svn", ".hg", ".tierlm"};
    for (const char* s : skip) if (name == s) return true;
    return false;
}

inline std::vector<std::string> lines_of(const std::string& s) {
    std::vector<std::string> v;
    size_t a = 0;
    while (a < s.size()) {
        size_t b = s.find('\n', a);
        if (b == std::string::npos) b = s.size();
        std::string line = s.substr(a, b - a);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        v.push_back(line);
        a = b + 1;
    }
    return v;
}

inline std::string size_text(uintmax_t sz) {
    return sz < 1024 ? std::to_string(sz) + " B" : sz < 1048576 ? std::to_string(sz / 1024) + " KB" : std::to_string(sz / 1048576) + " MB";
}

// Tool arguments as models send them. Small models often quote booleans and numbers ("recursive": "true",
// "start_line": "12"); read those as meant rather than fail.
inline std::string arg_str(const json& a, const char* k) {
    if (!a.is_object() || !a.contains(k) || a[k].is_null()) return std::string();
    return a[k].is_string() ? a[k].get<std::string>() : a[k].dump();
}
inline bool arg_bool(const json& a, const char* k, bool def) {
    if (!a.is_object() || !a.contains(k)) return def;
    const json& v = a[k];
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number()) return v.get<double>() != 0;
    if (v.is_string()) {
        std::string t = v.get<std::string>();
        for (char& ch : t) ch = (char)std::tolower((unsigned char)ch);
        if (t == "true" || t == "yes" || t == "1" || t == "on") return true;
        if (t == "false" || t == "no" || t == "0" || t == "off" || t.empty()) return false;
    }
    return def;
}
inline bool arg_int(const json& a, const char* k, int& out) {
    if (!a.is_object() || !a.contains(k)) return false;
    const json& v = a[k];
    if (v.is_number()) { out = (int)v.get<double>(); return true; }
    if (v.is_string()) {
        const std::string t = v.get<std::string>();
        char* end = nullptr;
        const long n = std::strtol(t.c_str(), &end, 10);
        if (end && end != t.c_str()) { out = (int)n; return true; }
    }
    return false;
}

inline std::string list_files(const fs::path& root, const json& a) {
    const std::string rel = arg_str(a, "path");
    const fs::path dir = inside(root, rel);
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) throw Error((rel.empty() ? "the workspace" : rel) + " is not a folder");
    const bool rec = arg_bool(a, "recursive", false);
    std::string out;
    int count = 0;
    const int cap = 400;
    std::function<void(const fs::path&, int)> walk = [&](const fs::path& d, int depth) {
        std::vector<fs::directory_entry> es;
        std::error_code e1;
        for (fs::directory_iterator it(d, fs::directory_options::skip_permission_denied, e1), end; !e1 && it != end; it.increment(e1)) es.push_back(*it);
        std::sort(es.begin(), es.end(), [](const fs::directory_entry& x, const fs::directory_entry& y) {
            std::error_code e;
            const bool dx = x.is_directory(e), dy = y.is_directory(e);
            return dx != dy ? dx : x.path().filename() < y.path().filename();
        });
        for (const auto& e : es) {
            if (count >= cap) return;
            std::error_code e2;
            const std::string name = e.path().filename().u8string();
            if (e.is_directory(e2)) {
                out += shown(root, e.path()) + "/\n";
                ++count;
                if (rec && depth < 4 && !skip_dir(name) && !e.is_symlink(e2)) walk(e.path(), depth + 1);
            } else {
                out += shown(root, e.path()) + "  (" + size_text(e.file_size(e2)) + ")\n";
                ++count;
            }
        }
    };
    walk(dir, 0);
    if (out.empty()) out = "(empty folder)\n";
    if (count >= cap) out += "(stopped after " + std::to_string(cap) + " entries)\n";
    return out;
}

// An image's type from its first bytes ("" if it isn't one view_image shows).
inline std::string image_type(const std::string& b) {
    auto at = [&](size_t i, const char* sig) { return b.compare(i, std::strlen(sig), sig) == 0; };
    if (at(0, "\x89PNG\r\n\x1a\n")) return "png";
    if (b.size() > 3 && (unsigned char)b[0] == 0xFF && (unsigned char)b[1] == 0xD8 && (unsigned char)b[2] == 0xFF) return "jpeg";
    if (at(0, "GIF87a") || at(0, "GIF89a")) return "gif";
    if (at(0, "RIFF") && at(8, "WEBP")) return "webp";
    if (at(0, "BM")) return "bmp";
    return "";
}

inline std::string read_text(const fs::path& f, const std::string& name) {
    std::error_code ec;
    if (!fs::is_regular_file(f, ec)) throw Error(name + " doesn't exist or is not a file");
    if (fs::file_size(f, ec) > 8u * 1048576) throw Error(name + " is larger than 8 MB; only smaller text files can be read");
    std::string s = slurp(f, 8u * 1048576);
    if (!image_type(s).empty()) throw Error(name + " is an image, not a text file: use view_image to look at it (if you don't have that tool, "
                                            "the model loaded can't read images)");
    if (binary(s)) throw Error(name + " is not a text file");
    return s;
}

inline std::string data_url(const std::string& b, const std::string& type);
// view_image: the picture as a data: URL, for the page to send back with the tool's result (as an attached image is).
inline json view_image(const fs::path& root, const json& a) {
    const std::string name = arg_str(a, "path");
    const fs::path f = inside(root, name);
    std::error_code ec;
    if (!fs::is_regular_file(f, ec)) throw Error(name + " doesn't exist or is not a file");
    if (fs::file_size(f, ec) > 20u * 1048576) throw Error(name + " is larger than 20 MB");
    const std::string b = slurp(f, 20u * 1048576);
    const std::string type = image_type(b);
    if (type.empty()) throw Error(name + " is not a PNG, JPEG, GIF, WebP or BMP image");
    return {{"result", "The image " + name + " (" + size_text(b.size()) + ") is attached to this result."}, {"image", data_url(b, type)}};
}
inline std::string data_url(const std::string& b, const std::string& type) {
    static const char* k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out = "data:image/" + type + ";base64,";
    out.reserve(out.size() + (b.size() + 2) / 3 * 4);
    for (size_t i = 0; i < b.size(); i += 3) {
        const uint32_t v = (uint32_t)(unsigned char)b[i] << 16 | (i + 1 < b.size() ? (uint32_t)(unsigned char)b[i + 1] << 8 : 0) |
                           (i + 2 < b.size() ? (uint32_t)(unsigned char)b[i + 2] : 0);
        out += k[v >> 18 & 63]; out += k[v >> 12 & 63];
        out += i + 1 < b.size() ? k[v >> 6 & 63] : '=';
        out += i + 2 < b.size() ? k[v & 63] : '=';
    }
    return out;
}

inline std::string read_file(const fs::path& root, const json& a) {
    const std::string name = arg_str(a, "path");
    const std::string s = read_text(inside(root, name), name);
    const auto lines = lines_of(s);
    const int total = (int)lines.size();
    if (total == 0) return "(" + name + " is empty)\n";
    const bool ranged = a.contains("start_line") || a.contains("end_line");
    int from = 1; arg_int(a, "start_line", from);
    int to = total; arg_int(a, "end_line", to);
    from = std::max(1, std::min(from, total));
    to = std::max(from, std::min(total, to));
    std::string out;
    size_t bytes = 0;
    int last = from - 1;
    for (int i = from; i <= to && i - from < 2000 && bytes <= 200000; ++i) {
        out += lines[i - 1] + "\n";
        bytes += lines[i - 1].size() + 1;
        last = i;
    }
    if (ranged || last < total)
        out = "[" + name + ": lines " + std::to_string(from) + "-" + std::to_string(last) + " of " + std::to_string(total) + "]\n" + out +
              (last < total ? "[" + std::to_string(total - last) + " more lines: read again with start_line=" + std::to_string(last + 1) + "]\n" : "");
    return out;
}

// run_command: the command in the workspace folder, its output (stdout and stderr together) and exit code, stopped
// (with everything it started) after the time limit. The output kept is the first 8 KB and the last 24 KB.
inline std::string clip_output(const std::string& o) {
    if (o.size() <= 32768) return o;
    return o.substr(0, 8192) + "\n[... " + std::to_string(o.size() - 32768) + " bytes left out ...]\n" + o.substr(o.size() - 24576);
}
// Bytes that aren't UTF-8 (a program writing in the console's old code page) become '?', so the result is valid JSON.
inline std::string valid_utf8(const std::string& s) {
    std::string o; o.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        const int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        bool ok = n > 0 && i + n <= s.size();
        for (int k = 1; ok && k < n; ++k) ok = ((unsigned char)s[i + k] >> 6) == 2;
        if (ok) { o.append(s, i, n); i += n; } else { o += '?'; ++i; }
    }
    return o;
}
// The command sandbox (0.9.9, on unless turned off): what a command writes stays in the workspace.
//   - Windows: the command runs at low integrity, the level Edge and Chrome give their tabs, and the workspace folder
//     is marked writable at that level; Windows itself then refuses its writes anywhere else (your profile, Program
//     Files, other folders, most of the registry). It can still read other files, and use the network.
//   - everywhere: the places programs install into and keep caches in point into the workspace's .tierlm folder, so
//     "pip install x" (as a user package there), "npm install -g x", temp files and caches land in the workspace.
// Elsewhere than Windows only the second part applies (not enforced).
inline std::vector<std::pair<std::string, std::string>> contained_env(const fs::path& root) {
    std::error_code ec;
    const fs::path t = root / ".tierlm";
    auto dir = [&](const fs::path& d) { fs::create_directories(d, ec); return d.u8string(); };
    std::vector<std::pair<std::string, std::string>> v = {
        {"TEMP", dir(t / "tmp")}, {"TMP", dir(t / "tmp")}, {"TMPDIR", dir(t / "tmp")},
        {"HOME", dir(t / "home")},
        {"XDG_CACHE_HOME", dir(t / "home" / ".cache")}, {"XDG_CONFIG_HOME", dir(t / "home" / ".config")},
        {"XDG_DATA_HOME", dir(t / "home" / ".local" / "share")},
        {"PIP_CACHE_DIR", dir(t / "pip-cache")}, {"PYTHONUSERBASE", dir(t / "python")},
        {"npm_config_cache", dir(t / "npm-cache")}, {"npm_config_prefix", dir(t / "npm-global")},
        {"YARN_CACHE_FOLDER", dir(t / "yarn-cache")}, {"CARGO_HOME", dir(t / "cargo")}, {"GOPATH", dir(t / "go")},
        {"PYTHONDONTWRITEBYTECODE", "1"},
    };
#ifdef _WIN32
    v.push_back({"APPDATA", dir(t / "appdata" / "Roaming")});
    v.push_back({"LOCALAPPDATA", dir(t / "appdata" / "Local")});
#endif
    // what's installed there can be run by name: npm's global commands, pip's user scripts, cargo's
    std::string extra;
    const char sep =
#ifdef _WIN32
        ';';
    extra += (t / "npm-global").u8string() + sep;
    // (python\Python312\Scripts: named after the Python version, so the likely ones are there before the first install)
    for (const char* v : { "Python310", "Python311", "Python312", "Python313", "Python314", "Python315" })
        extra += (t / "python" / v / "Scripts").u8string() + sep;
#else
        ':';
    extra += (t / "npm-global" / "bin").u8string() + sep + (t / "python" / "bin").u8string() + sep;
#endif
    extra += (t / "cargo" / "bin").u8string() + sep;
    const char* path = std::getenv("PATH");
    v.push_back({"PATH", extra + (path ? path : "")});
    return v;
}
inline bool sandbox_on() {
    static const bool on = !(std::getenv("TIERLM_COMMAND_SANDBOX") && std::string(std::getenv("TIERLM_COMMAND_SANDBOX")) == "0");
    return on;
}
#ifdef _WIN32
// The workspace marked writable at low integrity (its files and folders too, now and later). Done once a folder:
// .tierlm\low-integrity marks it (moving files in from elsewhere can bring ones without it: "Access is denied").
inline void label_low(const fs::path& root) {
    std::error_code ec;
    const fs::path mark = root / ".tierlm" / "low-integrity";
    if (fs::exists(mark, ec)) return;
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"S:(ML;OICI;NW;;;LW)", SDDL_REVISION_1, &sd, nullptr))
        throw Error("couldn't prepare the workspace for sandboxed commands");
    PACL sacl = nullptr; BOOL present = FALSE, defaulted = FALSE;
    GetSecurityDescriptorSacl(sd, &present, &sacl, &defaulted);
    std::wstring w = root.wstring();
    DWORD r = SetNamedSecurityInfoW(w.data(), SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, sacl);
    if (r == ERROR_ACCESS_DENIED) {
        // Marking a folder needs "take ownership" on it, which a folder you own doesn't always give you (a second
        // drive's folders often grant only Modify). As its owner you may change its permissions: you get full
        // control of it (and what's in it) explicitly, then it is marked.
        HANDLE tok = nullptr;
        if (OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) {
            DWORD n = 0; GetTokenInformation(tok, TokenUser, nullptr, 0, &n);
            std::vector<unsigned char> buf(n);
            if (n && GetTokenInformation(tok, TokenUser, buf.data(), n, &n)) {
                PSID me = reinterpret_cast<TOKEN_USER*>(buf.data())->User.Sid;
                PACL old = nullptr; PSECURITY_DESCRIPTOR osd = nullptr;
                if (GetNamedSecurityInfoW(w.data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &old, nullptr, &osd) == ERROR_SUCCESS) {
                    EXPLICIT_ACCESSW ea{};
                    ea.grfAccessPermissions = GENERIC_ALL; ea.grfAccessMode = GRANT_ACCESS;
                    ea.grfInheritance = SUB_CONTAINERS_AND_OBJECTS_INHERIT;
                    ea.Trustee.TrusteeForm = TRUSTEE_IS_SID; ea.Trustee.TrusteeType = TRUSTEE_IS_USER; ea.Trustee.ptstrName = (LPWSTR)me;
                    PACL nacl = nullptr;
                    if (SetEntriesInAclW(1, &ea, old, &nacl) == ERROR_SUCCESS) {
                        SetNamedSecurityInfoW(w.data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, nacl, nullptr);
                        LocalFree(nacl);
                    }
                    LocalFree(osd);
                }
            }
            CloseHandle(tok);
        }
        r = SetNamedSecurityInfoW(w.data(), SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, sacl);
    }
    LocalFree(sd);
    if (r != ERROR_SUCCESS)
        throw Error("couldn't let sandboxed commands write in the workspace (Windows error " + std::to_string(r) +
                    "); turn off 'Keep commands in the workspace' to run it unsandboxed");
    fs::create_directories(mark.parent_path(), ec);
    std::ofstream(mark) << "The workspace was marked writable for tierlm's sandboxed commands (low integrity).\n";
}
// This process's own token, at low integrity, for the command.
inline HANDLE low_token() {
    HANDLE tok = nullptr, low = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_DUPLICATE | TOKEN_ADJUST_DEFAULT | TOKEN_QUERY | TOKEN_ASSIGN_PRIMARY, &tok)) return nullptr;
    const BOOL dup = DuplicateTokenEx(tok, 0, nullptr, SecurityImpersonation, TokenPrimary, &low);
    CloseHandle(tok);
    if (!dup) return nullptr;
    PSID sid = nullptr;
    if (!ConvertStringSidToSidW(L"S-1-16-4096", &sid)) { CloseHandle(low); return nullptr; }   // (Low Mandatory Level)
    TOKEN_MANDATORY_LABEL tml{};
    tml.Label.Attributes = SE_GROUP_INTEGRITY; tml.Label.Sid = sid;
    const BOOL ok = SetTokenInformation(low, TokenIntegrityLevel, &tml, sizeof(tml) + GetLengthSid(sid));
    LocalFree(sid);
    if (!ok) { CloseHandle(low); return nullptr; }
    return low;
}
#endif

// Set by the page's Stop (POST /api/workspace/cancel): the commands running now are stopped, as at the time limit.
inline std::atomic<long long>& cancel_epoch() { static std::atomic<long long> e{0}; return e; }

// The command running now, for the page to show while it waits (GET /api/workspace/running): what it is, how long it
// has run against its time limit, and the last few KB of its output so far.
struct LiveCommand {
    std::mutex m;
    bool on = false;
    std::string cmd, tail;
    int limit = 0;
    std::chrono::steady_clock::time_point t0;
    void start(const std::string& c, int lim) { std::lock_guard<std::mutex> lk(m); on = true; cmd = c; tail.clear(); limit = lim; t0 = std::chrono::steady_clock::now(); }
    void add(const char* p, size_t n) {
        std::lock_guard<std::mutex> lk(m);
        tail.append(p, n);
        if (tail.size() > 6144) tail.erase(0, tail.size() - 4096);
    }
    void stop() { std::lock_guard<std::mutex> lk(m); on = false; }
};
inline LiveCommand& live_command() { static LiveCommand l; return l; }

// A command line run in `cwd` through the shell (cmd.exe /c on Windows, sh -c elsewhere), no input, output (stdout and
// stderr together) collected, stopped with everything it started after `limit` seconds.
struct ProcResult { std::string out; int code = -1; bool timed_out = false, cancelled = false; double secs = 0; };
inline ProcResult run_process(const fs::path& root, const std::string& cmd, int limit, bool contain = false) {
    std::string out;
    int code = -1;
    bool timed_out = false;
    const auto t0 = std::chrono::steady_clock::now();
    const long long epoch = cancel_epoch().load();
    bool cancelled = false;
    live_command().start(cmd, limit);
    struct LiveEnd { ~LiveEnd() { live_command().stop(); } } live_end;
    auto over = [&] {
        if (cancel_epoch().load() != epoch) { cancelled = true; return true; }
        return std::chrono::steady_clock::now() - t0 > std::chrono::seconds(limit);
    };
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) throw Error("couldn't start the command (no pipe)");
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    STARTUPINFOW si{}; si.cb = sizeof(si); si.dwFlags = STARTF_USESTDHANDLES; si.hStdInput = nul; si.hStdOutput = wr; si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    // (UTF-8 output: the console's code page set for this command only)
    const std::string line = "cmd.exe /d /s /c \"chcp 65001 >nul & " + cmd + "\"";
    auto wide = [](const std::string& u) { int n = MultiByteToWideChar(CP_UTF8, 0, u.c_str(), -1, nullptr, 0);
                                           std::wstring w(n, L'\0'); MultiByteToWideChar(CP_UTF8, 0, u.c_str(), -1, w.data(), n); w.resize(n ? n - 1 : 0); return w; };
    std::wstring wl = wide(line), wd = root.wstring();
    // (Python writes UTF-8 into a pipe too, not the old code page, which turns most non-English text into '?')
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1"); SetEnvironmentVariableW(L"PYTHONIOENCODING", L"utf-8");
    // (and prints as it goes, not in 8 KB lumps at the end, so the page can show a long run's progress)
    SetEnvironmentVariableW(L"PYTHONUNBUFFERED", L"1");
    // The sandbox: its own environment (contained_env over this one's) and a low-integrity token
    std::wstring envblock;
    HANDLE low = nullptr;
    if (contain) {
        label_low(root);
        low = low_token();
        if (!low) throw Error("couldn't make the sandbox for the command; turn off 'Keep commands in the workspace' to run it unsandboxed");
        std::vector<std::pair<std::wstring, std::wstring>> env;
        auto upper = [](std::wstring x) { for (auto& c : x) c = (wchar_t)towupper(c); return x; };
        if (wchar_t* e = GetEnvironmentStringsW()) {
            for (const wchar_t* q = e; *q; q += wcslen(q) + 1) {
                const std::wstring kv = q;
                const size_t eq = kv.find(L'=', 1);                         // (entries like "=C:=C:\" start with '=')
                if (eq == std::wstring::npos) continue;
                env.push_back({kv.substr(0, eq), kv.substr(eq + 1)});
            }
            FreeEnvironmentStringsW(e);
        }
        for (const auto& [k, v] : contained_env(root)) {
            const std::wstring wk = wide(k), wv = wide(v);
            bool found = false;
            for (auto& [ek, ev] : env) if (upper(ek) == upper(wk)) { ev = wv; found = true; }
            if (!found) env.push_back({wk, wv});
        }
        std::sort(env.begin(), env.end(), [&](const auto& x, const auto& y) { return upper(x.first) < upper(y.first); });
        for (const auto& [k, v] : env) { envblock += k; envblock += L'='; envblock += v; envblock += L'\0'; }
        envblock += L'\0';
    }
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{}; li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (job) SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li));
    const BOOL ok = low ? CreateProcessAsUserW(low, nullptr, wl.data(), nullptr, nullptr, TRUE,
                                               CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT, envblock.data(), wd.c_str(), &si, &pi)
                        : CreateProcessW(nullptr, wl.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, wd.c_str(), &si, &pi);
    if (low) CloseHandle(low);
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) { CloseHandle(rd); if (job) CloseHandle(job); throw Error("couldn't start the command"); }
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    char buf[4096];
    for (;;) {
        DWORD avail = 0;
        while (PeekNamedPipe(rd, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            DWORD got = 0;
            if (!ReadFile(rd, buf, std::min<DWORD>(avail, sizeof(buf)), &got, nullptr) || got == 0) break;
            if (out.size() < 64u * 1048576) out.append(buf, got);
            live_command().add(buf, got);
        }
        if (WaitForSingleObject(pi.hProcess, 50) == WAIT_OBJECT_0) {
            DWORD got = 0;                                            // what's left in the pipe
            while (PeekNamedPipe(rd, nullptr, 0, nullptr, &avail, nullptr) && avail > 0 && ReadFile(rd, buf, sizeof(buf), &got, nullptr) && got) out.append(buf, got);
            DWORD ec = 0; GetExitCodeProcess(pi.hProcess, &ec); code = (int)ec;
            break;
        }
        if (over()) {
            timed_out = !cancelled;
            if (job) TerminateJobObject(job, 1); else TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 5000);
            break;
        }
    }
    CloseHandle(rd); CloseHandle(pi.hThread); CloseHandle(pi.hProcess); if (job) CloseHandle(job);
#else
    setenv("PYTHONUNBUFFERED", "1", 1);                           // (prints as it goes: see the Windows side)
    // (the environment made before the fork: nothing in the child but system calls)
    std::vector<std::string> envs;
    std::vector<char*> envp;
    if (contain) {
        const auto over = contained_env(root);
        for (char** e = environ; e && *e; ++e) {
            const std::string kv = *e;
            const std::string k = kv.substr(0, kv.find('='));
            bool replaced = false;
            for (const auto& o : over) replaced |= o.first == k;
            if (!replaced) envs.push_back(kv);
        }
        for (const auto& [k, v] : over) envs.push_back(k + "=" + v);
        for (auto& e : envs) envp.push_back(e.data());
        envp.push_back(nullptr);
    }
    int fd[2];
    if (pipe(fd) != 0) throw Error("couldn't start the command (no pipe)");
    const pid_t pid = fork();
    if (pid < 0) { close(fd[0]); close(fd[1]); throw Error("couldn't start the command"); }
    if (pid == 0) {
        setpgid(0, 0);
        const int nul = open("/dev/null", O_RDONLY);
        dup2(nul, 0); dup2(fd[1], 1); dup2(fd[1], 2); close(fd[0]); close(fd[1]);
        if (chdir(root.c_str()) != 0) _exit(127);

        if (contain) execle("/bin/sh", "sh", "-c", cmd.c_str(), (char*)nullptr, envp.data());
        else execl("/bin/sh", "sh", "-c", cmd.c_str(), (char*)nullptr);
        _exit(127);
    }
    setpgid(pid, pid);
    close(fd[1]);
    fcntl(fd[0], F_SETFL, fcntl(fd[0], F_GETFL) | O_NONBLOCK);
    char buf[4096];
    bool eof = false;
    int status = 0;
    for (;;) {
        pollfd p{ fd[0], POLLIN, 0 };
        if (!eof && poll(&p, 1, 50) > 0) {
            const ssize_t n = read(fd[0], buf, sizeof(buf));
            if (n > 0) { if (out.size() < 64u * 1048576) out.append(buf, (size_t)n); live_command().add(buf, (size_t)n); }
            else if (n == 0) eof = true;
        } else if (eof) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            ssize_t n;
            while ((n = read(fd[0], buf, sizeof(buf))) > 0) out.append(buf, (size_t)n);
            code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
            break;
        }
        if (over()) {
            timed_out = !cancelled;
            kill(-pid, SIGKILL);
            waitpid(pid, &status, 0);
            break;
        }
    }
    close(fd[0]);
#endif
    ProcResult pr; pr.out = std::move(out); pr.code = code; pr.timed_out = timed_out; pr.cancelled = cancelled;
    pr.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return pr;
}

inline json run_command(const fs::path& root, const json& a, bool contain) {
    const std::string cmd = arg_str(a, "command");
    if (agent::trim(cmd).empty()) throw Error("run_command needs a command");
    // (5 minutes unless the model asks otherwise: a build or a test run can take a while, and the person may have
    // stepped away; at most 30)
    int limit = 300; if (a.contains("timeout_seconds") && a["timeout_seconds"].is_number()) limit = a["timeout_seconds"].get<int>();
    limit = std::max(1, std::min(1800, limit));
    const ProcResult pr = run_process(root, cmd, limit, contain);
    const std::string& out = pr.out;
    const int code = pr.code; const bool timed_out = pr.timed_out; const double secs = pr.secs;
    char head[160];
    if (pr.cancelled) std::snprintf(head, sizeof(head), "Stopped by the user after %.1f s; it hadn't finished.\n", secs);
    else if (timed_out) std::snprintf(head, sizeof(head), "Stopped after %d seconds (the time limit); it hadn't finished.\n", limit);
    else std::snprintf(head, sizeof(head), "Exit code %d (%.1f s)%s\n", code, secs,
#ifdef _WIN32
                       contain ? ", sandboxed: it can write only inside the workspace" : "");
#else
                       contain ? ", installs and caches kept in the workspace" : "");
#endif
    std::string text;                                             // (Windows' line ends as plain ones)
    text.reserve(out.size());
    for (size_t i = 0; i < out.size(); ++i) if (!(out[i] == '\r' && i + 1 < out.size() && out[i + 1] == '\n')) text += out[i];
    const std::string body = valid_utf8(clip_output(text));
    return {{"result", std::string(head) + (body.empty() ? "(no output)\n" : body)}, {"exit_code", timed_out || pr.cancelled ? json() : json(code)}};
}

// screenshot_page (0.9.9): a page in the workspace opened in a hidden Edge or Chrome (Edge comes with Windows), a
// picture of it after it has run for a moment, and what it wrote to the console, so a model that reads images can see
// what it built and fix it. TIERLM_BROWSER: the browser to use. "" when none is found.
inline std::string find_browser() {
    if (const char* e = std::getenv("TIERLM_BROWSER")) return e;
    std::error_code ec;
#ifdef _WIN32
    std::vector<std::string> c;
    for (const char* v : { "ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA" })
        if (const char* b = std::getenv(v)) {
            c.push_back(std::string(b) + "\\Microsoft\\Edge\\Application\\msedge.exe");
            c.push_back(std::string(b) + "\\Google\\Chrome\\Application\\chrome.exe");
        }
    for (const auto& x : c) if (fs::is_regular_file(fs::u8path(x), ec)) return x;
#else
    const char* path = std::getenv("PATH");
    std::string ps = path ? path : "/usr/bin:/usr/local/bin";
    for (const char* name : { "microsoft-edge", "google-chrome", "chromium", "chromium-browser", "google-chrome-stable" }) {
        size_t a = 0;
        while (a <= ps.size()) {
            const size_t b = ps.find(':', a);
            const std::string d = ps.substr(a, b == std::string::npos ? std::string::npos : b - a);
            if (!d.empty() && fs::is_regular_file(fs::path(d) / name, ec)) return (fs::path(d) / name).string();
            if (b == std::string::npos) break;
            a = b + 1;
        }
    }
#endif
    return "";
}
inline bool screenshots_on() {
    static const bool on = !(std::getenv("TIERLM_SCREENSHOTS") && std::string(std::getenv("TIERLM_SCREENSHOTS")) == "0");
    return on;
}
inline std::string shell_quote(const std::string& x) {
#ifdef _WIN32
    return "\"" + x + "\"";
#else
    std::string o = "'";
    for (char ch : x) { if (ch == '\'') o += "'\\''"; else o += ch; }
    return o + "'";
#endif
}
inline json screenshot_page(const fs::path& root, const json& a) {
    const std::string name = arg_str(a, "path");
    const fs::path f = inside(root, name);
    std::error_code ec;
    if (!fs::is_regular_file(f, ec)) throw Error(name + " doesn't exist (a page you wrote is only there once the user has applied it)");
    const std::string browser = find_browser();
    if (browser.empty()) throw Error("no Edge or Chrome was found on this computer to take the screenshot");
    int w = 1280, h = 800, wait = 2000;
    arg_int(a, "width", w); arg_int(a, "height", h); arg_int(a, "wait_ms", wait);
    w = std::max(200, std::min(3840, w)); h = std::max(200, std::min(2160, h)); wait = std::max(0, std::min(15000, wait));
    // its own throwaway profile, so it shares nothing with the person's browser
    const fs::path tmp = fs::temp_directory_path(ec) / ("tierlm-shot-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(tmp, ec);
    const fs::path png = tmp / "shot.png";
    std::string url = "file:///" + fs::absolute(f, ec).generic_u8string();
    if (url.compare(0, 9, "file:////") == 0) url.erase(7, 1);                 // (a Linux path starts with / already)
    std::string cmd = shell_quote(browser) + " --headless=new --hide-scrollbars --no-first-run --no-default-browser-check "
                      "--disable-extensions --mute-audio --enable-logging=stderr --v=0"
                      " --window-size=" + std::to_string(w) + "," + std::to_string(h) +
                      " --virtual-time-budget=" + std::to_string(wait) +
                      " --user-data-dir=" + shell_quote(tmp.u8string() + "/profile") +
                      " --screenshot=" + shell_quote(png.u8string()) + " " + shell_quote(url);
#ifndef _WIN32
    if (geteuid() == 0) cmd += " --no-sandbox";                               // (Chrome won't start as root otherwise)
#endif
    ProcResult pr = run_process(root, cmd, 60);
    std::string bytes;
    if (fs::is_regular_file(png, ec)) bytes = slurp(png, 30u * 1048576);
    // (where a browser can't write its log to a pipe, Windows' Edge among them, it goes in the profile's file)
    if (pr.out.find(":CONSOLE") == std::string::npos && fs::is_regular_file(tmp / "profile" / "chrome_debug.log", ec))
        pr.out += slurp(tmp / "profile" / "chrome_debug.log", 4u * 1048576);
    fs::remove_all(tmp, ec);
    if (bytes.empty()) throw Error(pr.timed_out ? "the browser didn't finish within a minute" : "the browser made no screenshot");
    // what the page wrote to the console: Chrome's log lines  ...:CONSOLE:<n>] "<message>", source: <url> (<line>)
    std::string console;
    int kept = 0;
    size_t at = 0;
    while ((at = pr.out.find(":CONSOLE", at)) != std::string::npos && kept < 30) {
        const size_t q = pr.out.find("] \"", at), e = pr.out.find('\n', at);
        at = e == std::string::npos ? pr.out.size() : e;
        if (q == std::string::npos || q > at) continue;
        std::string line = pr.out.substr(q + 3, at - q - 3);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find("GL Driver Message") != std::string::npos) continue;
        // (Edge's own notes about its tracking prevention, for every library a page loads: noise, not the page's)
        if (line.find("Tracking Prevention blocked") != std::string::npos) continue;
        const size_t src = line.rfind("\", source: ");
        std::string msg = src == std::string::npos ? line : line.substr(0, src);
        if (src != std::string::npos) {                                       // " (12)": the line
            const size_t lp = line.rfind(" (");
            if (lp != std::string::npos && lp > src) msg = "line " + line.substr(lp + 2, line.size() - lp - 3) + ": " + msg;
        }
        console += msg + "\n"; ++kept;
    }
    // (The browser draws with the graphics card, but in this mode only a few frames for each second of the page's
    // time: an FPS counter in the picture reads near 0, and that's this browser, not the page. Qwen4 spent a turn on it.)
    std::string res = "Screenshot of " + name + " (" + std::to_string(w) + "x" + std::to_string(h) + " window, after " +
                      std::to_string(wait) + " ms) attached to this result. (The screenshot browser draws with the graphics card "
                      "but only a few frames per second of page time, so an FPS counter reads near 0 there: that's normal "
                      "and not a bug in the page.)";
    res += console.empty() ? " Nothing was written to the console.\n" : " The console:\n" + valid_utf8(console);
    return {{"result", res}, {"image", data_url(bytes, "png")}};
}

inline std::string lower(std::string s) { for (auto& c : s) c = (char)std::tolower((unsigned char)c); return s; }

inline std::string search_files(const fs::path& root, const json& a) {
    const std::string q = lower(arg_str(a, "query"));
    if (q.empty()) throw Error("search_files needs some text to look for");
    const fs::path where = inside(root, arg_str(a, "path"));
    std::string out;
    int hits = 0, files = 0;
    auto look = [&](const fs::path& f) {
        std::error_code e;
        if (++files > 5000 || fs::file_size(f, e) > 2u * 1048576) return;
        std::string s;
        try { s = slurp(f, 2u * 1048576); } catch (...) { return; }
        if (binary(s)) return;
        const auto lines = lines_of(s);
        for (size_t i = 0; i < lines.size() && hits < 100; ++i)
            if (lower(lines[i]).find(q) != std::string::npos) {
                std::string l = agent::trim(lines[i]);
                if (l.size() > 200) l = l.substr(0, 200) + "...";
                out += shown(root, f) + ":" + std::to_string(i + 1) + ": " + l + "\n";
                ++hits;
            }
    };
    std::error_code ec;
    if (fs::is_regular_file(where, ec)) look(where);
    else {
        fs::recursive_directory_iterator it(where, fs::directory_options::skip_permission_denied, ec), end;
        for (; !ec && it != end && hits < 100; it.increment(ec)) {
            std::error_code e2;
            // (links and junctions aren't followed: one pointing outside the workspace would be read through)
            if (it->is_symlink(e2)) { it.disable_recursion_pending(); continue; }
            if (it->is_directory(e2)) {
                if (skip_dir(it->path().filename().u8string())) { it.disable_recursion_pending(); continue; }
                try { inside(root, shown(root, it->path())); } catch (...) { it.disable_recursion_pending(); }
                continue;
            }
            if (it->is_regular_file(e2)) look(it->path());
        }
    }
    if (hits == 0) return "no lines contain \"" + arg_str(a, "query") + "\"\n";
    if (hits >= 100) out += "(stopped after 100 matches)\n";
    return out;
}

// A unified diff (3 lines of context) between two versions of a file.
inline std::string unified_diff(const std::string& before, const std::string& after, const std::string& name, bool created) {
    const auto A = lines_of(before), B = lines_of(after);
    size_t pre = 0;
    while (pre < A.size() && pre < B.size() && A[pre] == B[pre]) ++pre;
    size_t suf = 0;
    while (suf < A.size() - pre && suf < B.size() - pre && A[A.size() - 1 - suf] == B[B.size() - 1 - suf]) ++suf;
    const size_t n = A.size() - pre - suf, m = B.size() - pre - suf;
    std::vector<std::pair<char, const std::string*>> ops;
    for (size_t i = 0; i < pre; ++i) ops.push_back({' ', &A[i]});
    if (n * m <= 4000000) {                                  // longest common subsequence of the changed middle
        std::vector<std::vector<int>> L(n + 1, std::vector<int>(m + 1, 0));
        for (size_t i = n; i-- > 0;)
            for (size_t j = m; j-- > 0;)
                L[i][j] = A[pre + i] == B[pre + j] ? L[i + 1][j + 1] + 1 : std::max(L[i + 1][j], L[i][j + 1]);
        size_t i = 0, j = 0;
        while (i < n || j < m) {
            if (i < n && j < m && A[pre + i] == B[pre + j]) { ops.push_back({' ', &A[pre + i]}); ++i; ++j; }
            else if (i < n && (j == m || L[i + 1][j] >= L[i][j + 1])) { ops.push_back({'-', &A[pre + i]}); ++i; }   // removed lines first
            else { ops.push_back({'+', &B[pre + j]}); ++j; }
        }
    } else {
        for (size_t i = 0; i < n; ++i) ops.push_back({'-', &A[pre + i]});
        for (size_t j = 0; j < m; ++j) ops.push_back({'+', &B[pre + j]});
    }
    for (size_t i = A.size() - suf; i < A.size(); ++i) ops.push_back({' ', &A[i]});

    std::string out = "--- " + (created ? std::string("/dev/null") : "a/" + name) + "\n+++ b/" + name + "\n";
    const size_t ctx = 3;
    size_t k = 0;
    while (k < ops.size()) {
        while (k < ops.size() && ops[k].first == ' ') ++k;
        if (k == ops.size()) break;
        const size_t start = k >= ctx ? k - ctx : 0;
        size_t end = k;
        for (;;) {                                           // join changes closer than 2*ctx unchanged lines
            while (end < ops.size() && ops[end].first != ' ') ++end;
            size_t gap = end;
            while (gap < ops.size() && ops[gap].first == ' ' && gap - end < 2 * ctx + 1) ++gap;
            if (gap < ops.size() && ops[gap].first != ' ') { end = gap; continue; }
            break;
        }
        const size_t stop = std::min(ops.size(), end + ctx);
        size_t a0 = 1, b0 = 1, na = 0, nb = 0;
        for (size_t i = 0; i < start; ++i) { if (ops[i].first != '+') ++a0; if (ops[i].first != '-') ++b0; }
        for (size_t i = start; i < stop; ++i) { if (ops[i].first != '+') ++na; if (ops[i].first != '-') ++nb; }
        out += "@@ -" + std::to_string(na ? a0 : a0 - 1) + "," + std::to_string(na) + " +" + std::to_string(nb ? b0 : b0 - 1) + "," +
               std::to_string(nb) + " @@\n";
        for (size_t i = start; i < stop; ++i) out += std::string(1, ops[i].first) + *ops[i].second + "\n";
        k = stop;
    }
    return out;
}

// A change the model asks for: the file, and its content before and after.
struct Change { fs::path file; std::string name, before, after; bool exists = false; };

inline std::string crlf(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) { if (s[i] == '\n' && (i == 0 || s[i - 1] != '\r')) o += '\r'; o += s[i]; }
    return o;
}

inline Change plan(const fs::path& root, const std::string& tool, const json& a) {
    Change c;
    c.name = arg_str(a, "path");
    if (agent::trim(c.name).empty()) throw Error(tool + " needs a path");
    c.file = inside(root, c.name);
    c.name = shown(root, c.file);                            // relative to the workspace, however the model wrote it
    std::error_code ec;
    if (fs::is_directory(c.file, ec)) throw Error(c.name + " is a folder");
    c.exists = fs::exists(c.file, ec);
    if (c.exists) c.before = read_text(c.file, c.name);
    const bool windows_lines = c.before.find("\r\n") != std::string::npos;   // keep the file's line endings
    if (tool == "write_file") {
        if (!a.contains("content") || !a["content"].is_string()) throw Error("write_file needs the file's content");
        c.after = a["content"].get<std::string>();
        if (windows_lines) c.after = crlf(c.after);
    } else if (tool == "edit_file") {
        if (!c.exists) throw Error(c.name + " doesn't exist; use write_file to create it");
        std::string from = arg_str(a, "old_text"), to = arg_str(a, "new_text");
        if (from.empty()) throw Error("edit_file needs old_text: the exact text to replace");
        if (windows_lines) { from = crlf(from); to = crlf(to); }
        const size_t at = c.before.find(from);
        size_t n = 0;
        for (size_t p = at; p != std::string::npos; p = c.before.find(from, p + 1)) ++n;
        if (n == 0) throw Error("old_text was not found in " + c.name + ": read the file again and copy the text exactly");
        if (n > 1) throw Error("old_text appears " + std::to_string(n) + " times in " + c.name + ": include more of the surrounding lines so it appears once");
        c.after = c.before.substr(0, at) + to + c.before.substr(at + from.size());
    } else throw Error("unknown change " + tool);
    return c;
}

// A short fingerprint of a file's content, so a change is only made to the file the user saw the diff of.
inline std::string fingerprint(bool exists, const std::string& s) {
    uint64_t h = 1469598103934665603ull;                     // FNV-1a
    for (unsigned char ch : s) { h ^= ch; h *= 1099511628211ull; }
    char buf[24];
    std::snprintf(buf, sizeof buf, "%c%016llx", exists ? 'f' : 'n', (unsigned long long)h);
    return buf;
}

inline void apply(const Change& c) {
    std::error_code ec;
    if (c.file.has_parent_path()) fs::create_directories(c.file.parent_path(), ec);
    std::ofstream f(c.file, std::ios::binary | std::ios::trunc);
    if (!f) throw Error("can't write " + c.name);
    f.write(c.after.data(), (std::streamsize)c.after.size());
    if (!f) throw Error("writing " + c.name + " failed");
}

// Runs one tool call. apply = false for a change: returns its diff and fingerprint (nothing is written); apply = true:
// makes it, if the file still has that fingerprint. Returns {"result"} for the model, plus {"diff", "hash"} for changes.
inline json run(const fs::path& root, const std::string& tool, const json& args, bool do_apply, const std::string& hash, bool sandbox = true) {
    if (tool == "list_files") return {{"result", list_files(root, args)}};
    if (tool == "read_file") return {{"result", read_file(root, args)}};
    if (tool == "search_files") return {{"result", search_files(root, args)}};
    if (tool == "view_image") return view_image(root, args);
    if (tool == "screenshot_page") {
        if (!screenshots_on()) throw Error("screenshots are turned off on this computer (TIERLM_SCREENSHOTS=0)");
        return screenshot_page(root, args);
    }
    if (tool == "run_command") {                                  // (the page asks first: it is only run when told to)
        if (std::getenv("TIERLM_RUN_COMMANDS") && std::string(std::getenv("TIERLM_RUN_COMMANDS")) == "0")
            throw Error("running commands is turned off on this computer (TIERLM_RUN_COMMANDS=0)");
        if (!do_apply) return {{"confirm", true}, {"command", arg_str(args, "command")}};
        return run_command(root, args, sandbox && sandbox_on());
    }
    if (!changes_files(tool)) throw Error("there is no tool called " + tool);
    const Change c = plan(root, tool, args);
    const std::string fp = fingerprint(c.exists, c.before);
    json r = {{"diff", unified_diff(c.before, c.after, c.name, !c.exists)}, {"hash", fp}, {"path", c.name}, {"created", !c.exists}};
    if (!do_apply) {
        // The whole file before and after, for the page's side-by-side view (not for very big files).
        if (c.before.size() + c.after.size() <= 4u * 1048576) { r["before"] = c.before; r["after"] = c.after; }
        return r;
    }
    if (hash != fp) throw Error(c.name + " changed since the change was shown; it was not made");
    apply(c);
    r["result"] = (c.exists ? "Changed " : "Created ") + c.name + ".";
    return r;
}

}  // namespace workspace
