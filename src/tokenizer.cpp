#include "tokenizer.h"
#include "unicode_tables.h"
#include "gguf.h"
#include "gguf_read.h"
#include <memory>
#include <algorithm>
#include <iterator>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace tierlm {
namespace {

template <size_t N>
bool in(const uni::Range (&t)[N], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < t[mid].lo) hi = mid;
        else if (cp > t[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}
bool is_letter(uint32_t c) { return in(uni::kLetter, c); }
bool is_number(uint32_t c) { return in(uni::kNumber, c); }
bool is_space(uint32_t c)  { return in(uni::kSpace, c); }
bool is_mark(uint32_t c)   { return in(uni::kMark, c); }
bool is_punct(uint32_t c)  { return in(uni::kPunct, c); }
bool is_ctrl_char(uint32_t c) { return in(uni::kControl, c); }
bool is_zspace(uint32_t c) { return in(uni::kZSpace, c); }
bool is_other(uint32_t c)  { return !is_letter(c) && !is_number(c) && !is_space(c); }

struct Cp { uint32_t cp; size_t off, len; };   // code point + its byte span in the input

std::vector<Cp> utf8_decode(const std::string& s) {
    std::vector<Cp> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = s[i];
        uint32_t cp; size_t n;
        if (c < 0x80)                                   { cp = c;        n = 1; }
        else if ((c >> 5) == 0x6  && i + 1 < s.size())  { cp = c & 0x1F; n = 2; }
        else if ((c >> 4) == 0xE  && i + 2 < s.size())  { cp = c & 0x0F; n = 3; }
        else if ((c >> 3) == 0x1E && i + 3 < s.size())  { cp = c & 0x07; n = 4; }
        else                                            { cp = 0xFFFD;   n = 1; }  // invalid byte: keep it as-is
        for (size_t k = 1; k < n; ++k) cp = (cp << 6) | (s[i + k] & 0x3F);
        out.push_back({cp, i, n});
        i += n;
    }
    return out;
}

std::string utf8_encode(uint32_t cp) {
    std::string s;
    if (cp < 0x80)         { s += char(cp); }
    else if (cp < 0x800)   { s += char(0xC0 | (cp >> 6));  s += char(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { s += char(0xE0 | (cp >> 12)); s += char(0x80 | ((cp >> 6) & 0x3F)); s += char(0x80 | (cp & 0x3F)); }
    else                   { s += char(0xF0 | (cp >> 18)); s += char(0x80 | ((cp >> 12) & 0x3F));
                             s += char(0x80 | ((cp >> 6) & 0x3F)); s += char(0x80 | (cp & 0x3F)); }
    return s;
}

// GPT-2 split pattern, hand-compiled:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<std::pair<size_t, size_t>> pretokenize_gpt2(const std::string& s) {
    const auto cps = utf8_decode(s);
    const size_t n = cps.size();
    std::vector<std::pair<size_t, size_t>> out;
    auto C = [&](size_t k) { return cps[k].cp; };
    auto emit = [&](size_t a, size_t b) {           // code points [a, b) -> byte span
        size_t off = cps[a].off, end = cps[b - 1].off + cps[b - 1].len;
        out.push_back({off, end - off});
    };

    size_t i = 0;
    while (i < n) {
        if (C(i) == '\'' && i + 1 < n) {             // contractions
            uint32_t a = C(i + 1), b = i + 2 < n ? C(i + 2) : 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd')                                { emit(i, i + 2); i += 2; continue; }
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))  { emit(i, i + 3); i += 3; continue; }
        }
        size_t j = (C(i) == ' ' && i + 1 < n) ? i + 1 : i;   // optional single leading space
        uint32_t h = C(j);
        bool (*cls)(uint32_t) = is_letter(h) ? is_letter : is_number(h) ? is_number : is_other(h) ? is_other : nullptr;
        if (cls) {
            size_t k = j + 1;
            while (k < n && cls(C(k))) ++k;
            emit(i, k); i = k; continue;
        }
        size_t k = i;                                // whitespace run
        while (k < n && is_space(C(k))) ++k;
        if (k == n || k - i == 1) { emit(i, k); i = k; }           // \s+ to end, or a lone space char
        else                      { emit(i, k - 1); i = k - 1; }   // leave the last one to prefix the next word
    }
    return out;
}

// Llama 3 split pattern (Qwen2 is the same with single digits instead of groups of up to three), hand-compiled:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Qwen3.5 (marks = true) also counts combining marks \p{M} as part of words:
//   ...|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|...
std::vector<std::pair<size_t, size_t>> pretokenize_llama3(const std::string& s, int max_digits, bool marks = false) {
    const auto cps = utf8_decode(s);
    const size_t n = cps.size();
    std::vector<std::pair<size_t, size_t>> out;
    auto C = [&](size_t k) { return cps[k].cp; };
    auto lower = [](uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
    auto nl = [](uint32_t c) { return c == '\r' || c == '\n'; };
    auto word = [&](uint32_t c) { return is_letter(c) || (marks && is_mark(c)); };
    auto other = [&](uint32_t c) { return is_other(c) && !(marks && is_mark(c)); };
    auto emit = [&](size_t a, size_t b) {
        size_t off = cps[a].off, end = cps[b - 1].off + cps[b - 1].len;
        out.push_back({off, end - off});
    };
    size_t i = 0;
    while (i < n) {
        // 1. contractions, any case
        if (C(i) == '\'' && i + 1 < n) {
            uint32_t a = lower(C(i + 1)), b = i + 2 < n ? lower(C(i + 2)) : 0;
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) { emit(i, i + 3); i += 3; continue; }
            if (a == 's' || a == 't' || a == 'm' || a == 'd')                                { emit(i, i + 2); i += 2; continue; }
        }
        // 2. letters, with at most one leading non-letter, non-digit, non-newline character
        {
            size_t j = i;
            if (!is_letter(C(i)) && !is_number(C(i)) && !nl(C(i)) && i + 1 < n && word(C(i + 1))) j = i + 1;
            if (word(C(j))) {
                size_t k = j + 1;
                while (k < n && word(C(k))) ++k;
                emit(i, k); i = k; continue;
            }
        }
        // 3. digits, up to max_digits at a time
        if (is_number(C(i))) {
            size_t k = i + 1;
            while (k < n && k - i < (size_t)max_digits && is_number(C(k))) ++k;
            emit(i, k); i = k; continue;
        }
        // 4. optional space, a run of punctuation/symbols, then any newlines
        {
            size_t j = (C(i) == ' ' && i + 1 < n && other(C(i + 1))) ? i + 1 : i;
            if (other(C(j))) {
                size_t k = j + 1;
                while (k < n && other(C(k))) ++k;
                while (k < n && nl(C(k))) ++k;
                emit(i, k); i = k; continue;
            }
        }
        // 5-7. whitespace
        size_t k = i;
        while (k < n && is_space(C(k))) ++k;
        size_t last_nl = n;
        for (size_t m = i; m < k; ++m) if (nl(C(m))) last_nl = m;
        if (last_nl != n)          { emit(i, last_nl + 1); i = last_nl + 1; }   // \s*[\r\n]+
        else if (k == n)           { emit(i, k); i = k; }                       // \s+ at the end
        else if (k - i >= 2)       { emit(i, k - 1); i = k - 1; }               // \s+(?!\S): leave one for the next word
        else                       { emit(i, k); i = k; }                       // \s+
    }
    return out;
}

// OpenAI's o200k split pattern (gpt-oss, GPT-4o; "gpt-4o" in GGUF files), hand-compiled:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//  |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Words split where lower case turns to upper case ("HelloWorld" -> "Hello", "World"), and a word may carry its
// contraction. "U" below is the first class (upper case, plus letters without case, plus marks), "L" the second
// (lower case, plus the same caseless letters and marks).
// kimi: Kimi K2's variant (tiktoken): runs of Chinese characters (the Han script) are pieces of their own and are
// not letters for the word rules, and a punctuation run takes newlines after it but not slashes.
// tekken: Mistral's Tekken (also NVIDIA's Nemotron 3.5; "tekken" or "pixtral" in GGUF files): the same words
// without the contractions, and every digit on its own (newer tekken.json, "tekken-num3": a number in right-aligned
// groups of 3, \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})), so 12345 is 12 345):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//  |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//  |\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::pair<size_t, size_t>> pretokenize_o200k(const std::string& s, bool kimi = false, bool tekken = false, bool num3 = false) {
    const auto cps = utf8_decode(s);
    const size_t n = cps.size();
    std::vector<std::pair<size_t, size_t>> out;
    auto C = [&](size_t k) { return cps[k].cp; };
    auto lowerc = [](uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
    auto nl = [](uint32_t c) { return c == '\r' || c == '\n'; };
    auto han = [&](uint32_t c) { return kimi && in(uni::kHan, c); };
    auto up = [&](uint32_t c) { return ((is_letter(c) && !in(uni::kLower, c)) || is_mark(c)) && !han(c); };      // Lu Lt Lm Lo M
    auto lo = [&](uint32_t c) { return ((is_letter(c) && !in(uni::kUpper, c)) || is_mark(c)) && !han(c); };      // Ll Lm Lo M
    auto prefix_ok = [&](uint32_t c) { return !nl(c) && !is_letter(c) && !is_number(c); };          // [^\r\n\p{L}\p{N}]
    auto emit = [&](size_t a, size_t b) {
        size_t off = cps[a].off, end = cps[b - 1].off + cps[b - 1].len;
        out.push_back({off, end - off});
    };
    auto contraction = [&](size_t k) -> size_t {           // length of (?i:'s|'t|'re|'ve|'m|'ll|'d) at k, or 0
        if (k >= n || C(k) != '\'' || k + 1 >= n) return 0;
        const uint32_t a = lowerc(C(k + 1)), b = k + 2 < n ? lowerc(C(k + 2)) : 0;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        return 0;
    };
    // U*L+ from j (with the regex's backtracking): the end of the match, or 0 if none.
    auto first_branch = [&](size_t j) -> size_t {
        size_t a = j;
        while (a < n && up(C(a))) ++a;                     // U* greedy
        if (a < n && lo(C(a))) {                            // L+ right after
            size_t e = a + 1;
            while (e < n && lo(C(e))) ++e;
            return e;
        }
        for (size_t t = a; t > j; --t)                      // give back U chars until one of them can start L+
            if (lo(C(t - 1))) return t;                     // (it's the last such; the ones after it aren't L)
        return 0;
    };
    // U+L* from j: the end of the match, or 0.
    auto second_branch = [&](size_t j) -> size_t {
        if (j >= n || !up(C(j))) return 0;
        size_t a = j + 1;
        while (a < n && up(C(a))) ++a;
        while (a < n && lo(C(a))) ++a;
        return a;
    };
    size_t i = 0;
    while (i < n) {
        if (han(C(i))) {                                    // Kimi: \p{Han}+
            size_t k = i + 1;
            while (k < n && han(C(k))) ++k;
            emit(i, k); i = k; continue;
        }
        // 1 and 2: words, each with an optional leading character, tried with it first (the ? is greedy)
        size_t e = 0;
        for (int br = 0; br < 2 && !e; ++br)
            for (int pre = 1; pre >= 0 && !e; --pre) {
                if (pre && !(prefix_ok(C(i)) && i + 1 < n)) continue;
                e = br == 0 ? first_branch(i + pre) : second_branch(i + pre);
            }
        if (e) { if (!tekken) e += contraction(e); emit(i, e); i = e; continue; }
        // 3. digits, up to three (Tekken: one; Tekken num3: what leaves a multiple of 3 in the run)
        if (is_number(C(i))) {
            size_t k = i + 1;
            if (tekken && num3) {
                size_t e = i;
                while (e < n && is_number(C(e))) ++e;
                const size_t len = e - i, first = len % 3 ? len % 3 : 3;
                k = i + first;
            } else while (!tekken && k < n && k - i < 3 && is_number(C(k))) ++k;
            emit(i, k); i = k; continue;
        }
        // 4. optional space, a run of punctuation/symbols, then any newlines or slashes
        {
            auto other = [&](uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); };
            size_t j = (C(i) == ' ' && i + 1 < n && other(C(i + 1))) ? i + 1 : i;
            if (other(C(j))) {
                size_t k = j + 1;
                while (k < n && other(C(k))) ++k;
                while (k < n && (nl(C(k)) || (C(k) == '/' && !kimi))) ++k;
                emit(i, k); i = k; continue;
            }
        }
        // 5-7. whitespace
        size_t k = i;
        while (k < n && is_space(C(k))) ++k;
        size_t last_nl = n;
        for (size_t m = i; m < k; ++m) if (nl(C(m))) last_nl = m;
        if (last_nl != n)          { emit(i, last_nl + 1); i = last_nl + 1; }   // \s*[\r\n]+
        else if (k == n)           { emit(i, k); i = k; }                       // \s+ at the end
        else if (k - i >= 2)       { emit(i, k - 1); i = k - 1; }               // \s+(?!\S): leave one for the next word
        else                       { emit(i, k); i = k; }                       // \s+
    }
    return out;
}

// DeepSeek V3 (and R1, V3.1, V3.2): Hugging Face's sequence of three splits, each keeping both the matches and the
// text between them as pieces:
//   1. \p{N}{1,3}                         digits, at most three together
//   2. [一-龥぀-ゟ゠-ヿ]+                    runs of CJK ideographs and kana
//   3. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ |
//       ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::pair<size_t, size_t>> pretokenize_deepseek_v3(const std::string& s) {
    const auto cps = utf8_decode(s);
    const size_t n = cps.size();
    std::vector<std::pair<size_t, size_t>> out;
    auto C = [&](size_t k) { return cps[k].cp; };
    auto emit = [&](size_t a, size_t b) { if (b > a) out.push_back({cps[a].off, cps[b - 1].off + cps[b - 1].len - cps[a].off}); };
    auto nl = [](uint32_t c) { return c == '\r' || c == '\n'; };
    auto cjk = [](uint32_t c) { return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF); };
    auto P = [&](uint32_t c) { return in(uni::kPunctP, c); };
    auto S = [&](uint32_t c) { return in(uni::kSymbol, c); };
    auto LM = [&](uint32_t c) { return is_letter(c) || is_mark(c); };
    auto ascii_punct = [](uint32_t c) { return c < 128 && std::strchr("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", (int)c) && c != 0; };
    auto ascii_alpha = [](uint32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); };
    // split 3 within [a, b): matches and the gaps between them
    auto third = [&](size_t a, size_t b) {
        size_t i = a, gap = a;
        while (i < b) {
            size_t e = 0;
            if (ascii_punct(C(i)) && i + 1 < b && ascii_alpha(C(i + 1))) {            // punctuation + ASCII word
                e = i + 1; while (e < b && ascii_alpha(C(e))) ++e;
            }
            if (!e) {                                                                     // [^\r\n L P S]? [L M]+
                const uint32_t c = C(i);
                if (!nl(c) && !is_letter(c) && !P(c) && !S(c) && i + 1 < b && LM(C(i + 1))) { e = i + 2; while (e < b && LM(C(e))) ++e; }
                else if (LM(c)) { e = i + 1; while (e < b && LM(C(e))) ++e; }
            }
            if (!e) {                                                                     // " ?[P S]+[\r\n]*"
                const size_t j = C(i) == ' ' && i + 1 < b && (P(C(i + 1)) || S(C(i + 1))) ? i + 1 : i;
                if (P(C(j)) || S(C(j))) { e = j + 1; while (e < b && (P(C(e)) || S(C(e)))) ++e; while (e < b && nl(C(e))) ++e; }
            }
            if (!e && is_space(C(i))) {                                                   // the whitespace rules
                size_t k = i; while (k < b && is_space(C(k))) ++k;
                size_t last_nl = b;
                for (size_t m = i; m < k; ++m) if (nl(C(m))) last_nl = m;
                if (last_nl != b) e = last_nl + 1;
                else if (k == b) e = k;
                else if (k - i >= 2) e = k - 1;
                else e = k;
            }
            if (!e) { ++i; continue; }                                                    // not matched: part of a gap
            emit(gap, i);
            emit(i, e);
            i = gap = e;
        }
        emit(gap, b);
    };
    auto second = [&](size_t a, size_t b) {                                               // CJK runs, then split 3
        size_t i = a, gap = a;
        while (i < b) {
            if (!cjk(C(i))) { ++i; continue; }
            size_t e = i + 1; while (e < b && cjk(C(e))) ++e;
            if (i > gap) third(gap, i);
            third(i, e);
            i = gap = e;
        }
        if (b > gap) third(gap, b);
    };
    size_t i = 0, gap = 0;                                                                // digits, at most three together
    while (i < n) {
        if (!is_number(C(i))) { ++i; continue; }
        size_t e = i + 1; while (e < n && e - i < 3 && is_number(C(e))) ++e;
        if (i > gap) second(gap, i);
        second(i, e);
        i = gap = e;
    }
    if (n > gap) second(gap, n);
    return out;
}

}  // namespace

Tokenizer Tokenizer::from_gguf(const std::string& path) {
    gguf_init_params p{ /*no_alloc=*/true, /*ctx=*/nullptr };
    gguf_context* g = gguf_init_from_file(path.c_str(), p);
    if (!g) throw std::runtime_error("failed to read GGUF: " + path);
    const std::unique_ptr<gguf_context, void (*)(gguf_context*)> g_owner(g, gguf_free);   // (freed however this ends)

    auto sval = [&](const char* k) -> std::string {
        int64_t id = gguf_find_key(g, k);
        return id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING ? gguf_get_val_str(g, id) : "";
    };
    auto bval = [&](const char* k, bool def) -> bool {
        int64_t id = gguf_find_key(g, k);
        return id >= 0 && gg::whole_type(gguf_get_kv_type(g, id)) ? gg::bool_val(g, id) : def;
    };
    const std::string model = sval("tokenizer.ggml.model");
    Tokenizer t;
    if (model == "gpt2") {
        t.kind_ = Kind::Bpe;
        const std::string pre = sval("tokenizer.ggml.pre");
        if (pre == "llama-bpe" || pre == "llama3" || pre == "smaug-bpe" || pre == "dbrx" || pre == "glm4") t.pre_ = Pre::Llama3;   // (GLM-4: the same pattern)
        else if (pre == "qwen2" || pre == "deepseek-r1-qwen" || pre == "megrez") t.pre_ = Pre::Qwen2;
        else if (pre == "qwen35") t.pre_ = Pre::Qwen35;
        // Qwen4 (Qwen4-35B-A3B): Qwen3.5's vocabulary and split, read the way tiktoken does (its reference tokenizer):
        // a piece that is a token is that token, whatever the merges would make of it
        else if (pre == "qwen4") { t.pre_ = Pre::Qwen35; t.whole_first_ = true; }
        else if (pre == "gpt-4o" || pre == "o200k" || pre == "inkling2") t.pre_ = Pre::O200k;   // (Inkling 2: the same split)
        else if (pre == "kimi-k2") t.pre_ = Pre::Kimi;
        else if (pre == "tekken" || pre == "pixtral") t.pre_ = Pre::Tekken;
        else if (pre == "tekken-num3") { t.pre_ = Pre::Tekken; t.num3_ = true; }   // (Mistral 5: NemoChonk)
        else if (pre == "deepseek-v3" || pre == "joyai-llm") t.pre_ = Pre::DeepseekV3;
        else if (pre.empty() || pre == "default" || pre == "gpt-2" || pre == "olmo" || pre == "gpt2") t.pre_ = Pre::Gpt2;
        else {
            // Unknown splitter: most recent BPE models use the Llama 3 pattern or something close to it.
            std::fprintf(stderr, "warning: tokenizer pre-splitter '%s' is not known yet; using the Llama 3 one\n", pre.c_str());
            t.pre_ = Pre::Llama3;
        }
    } else if (model == "bert") {
        t.kind_ = Kind::Wpm;                          // WordPiece (BERT-style embedding models)
    } else if (model == "llama" || model == "gemma4") {
        // SentencePiece (Llama 2, Mistral 7B, Mixtral, Gemma 3, ...). Gemma 4's ("gemma4") is the same in Hugging
        // Face's terms: spaces made "▁", pieces merged in the order of the file's merges list, bytes for the rest.
        t.kind_ = Kind::Spm;
        t.add_space_prefix_ = bval("tokenizer.ggml.add_space_prefix", true);
    } else
        throw std::runtime_error("the '" + model + "' tokenizer is not supported yet");
    int64_t tk = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (tk < 0) throw std::runtime_error("GGUF has no tokenizer vocabulary");
    if (!gg::str_array(g, tk) || gguf_get_arr_n(g, tk) == 0 || gguf_get_arr_n(g, tk) > (size_t)INT32_MAX)
        throw std::runtime_error("this file's tokenizer vocabulary isn't a list of words");
    const size_t nt = gguf_get_arr_n(g, tk);
    t.id_to_token_.resize(nt);
    for (size_t i = 0; i < nt; ++i) {
        t.id_to_token_[i] = gguf_get_arr_str(g, tk, i);
        t.token_to_id_.emplace(t.id_to_token_[i], (int32_t)i);
    }
    // Kimi's tokenizer (Moonlight, Kimi K2) in files converted before it had a name of its own: they say "gpt-2"
    // (Moonlight-16B-A3B Q4_K_M from mmnga), and GPT-2's splitting cuts Chinese text where Kimi's keeps it whole,
    // so the model saw unfamiliar pieces (its Chinese replies went round in a loop). Its own tokens give it away.
    if (t.kind_ == Kind::Bpe && t.pre_ == Pre::Gpt2 && t.token_to_id_.count("<|im_middle|>") && t.token_to_id_.count("<|im_assistant|>")) {
        std::fprintf(stderr, "tokenizer: Kimi's (the file says GPT-2's, from before Kimi's had a name)\n");
        t.pre_ = Pre::Kimi;
    }
    int64_t yk = gguf_find_key(g, "tokenizer.ggml.token_type");
    t.token_type_.assign(nt, 1);
    if (yk >= 0 && gg::is_array(g, yk) && gguf_get_arr_type(g, yk) == GGUF_TYPE_INT32 && gguf_get_arr_n(g, yk) == nt) {
        const int32_t* ty = (const int32_t*)gguf_get_arr_data(g, yk);
        t.token_type_.assign(ty, ty + nt);
        // Qwen4-35B-A3B's files mark the thinking and tool-call marks as control tokens. They are text the model writes
        // in a reply (its reasoning ends with </think>, a tool call is inside <tool_call>): as control tokens, the
        // first one ended the reply, so the answer after the thinking was never written.
        for (const char* w : {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"}) {
            const auto it = t.token_to_id_.find(w);
            if (it != t.token_to_id_.end() && t.token_type_[it->second] == 3) t.token_type_[it->second] = 4;
        }
    }
    for (size_t i = 0; i < nt; ++i)
        if ((t.token_type_[i] == 3 || t.token_type_[i] == 4) && !t.id_to_token_[i].empty())
            t.added_.push_back({t.id_to_token_[i], (int32_t)i});
    std::stable_sort(t.added_.begin(), t.added_.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    for (const auto& [s, id] : t.added_) { t.added_first_[(unsigned char)s[0]] = true; t.added_max_ = std::max(t.added_max_, s.size()); }

    int64_t sk = gguf_find_key(g, "tokenizer.ggml.scores");
    if (sk >= 0 && gg::is_array(g, sk) && gguf_get_arr_type(g, sk) == GGUF_TYPE_FLOAT32 && gguf_get_arr_n(g, sk) == nt) {
        const float* sc = (const float*)gguf_get_arr_data(g, sk);
        t.score_.assign(sc, sc + nt);
    }

    int64_t rk = gguf_find_key(g, "tokenizer.ggml.merges");          // optional: a byte-only vocab has none
    if (rk >= 0 && !gg::str_array(g, rk)) throw std::runtime_error("this file's tokenizer merges aren't a list of text");
    const size_t nm = rk < 0 ? 0 : gguf_get_arr_n(g, rk);
    for (size_t i = 0; i < nm; ++i) t.merge_rank_.emplace(gguf_get_arr_str(g, rk, i), (int32_t)i);
    if (t.kind_ == Kind::Spm && t.score_.empty() && t.merge_rank_.empty())
        throw std::runtime_error("SentencePiece vocabulary has neither scores nor merges");

    auto u32 = [&](const char* k) -> int32_t {
        int64_t id = gguf_find_key(g, k);
        if (id < 0) return -1;
        const int64_t v = gg::int_val(g, id);
        return v >= 0 && v < (int64_t)nt ? (int32_t)v : -1;              // (an id outside the vocabulary: none)
    };
    t.bos_ = u32("tokenizer.ggml.bos_token_id");
    t.eos_ = u32("tokenizer.ggml.eos_token_id");
    t.eot_ = u32("tokenizer.ggml.eot_token_id");
    t.unk_ = u32("tokenizer.ggml.unknown_token_id");
    t.add_bos_ = bval("tokenizer.ggml.add_bos_token", t.kind_ == Kind::Spm) && t.bos_ >= 0;
    if (t.kind_ == Kind::Wpm) {
        t.cls_ = u32("tokenizer.ggml.cls_token_id");
        t.sep_ = u32("tokenizer.ggml.seperator_token_id");              // (the key is spelled this way in GGUF)
        if (t.cls_ < 0) t.cls_ = t.find("[CLS]");
        if (t.sep_ < 0) t.sep_ = t.find("[SEP]");
        if (t.unk_ < 0) t.unk_ = t.find("[UNK]");
        // An uncased vocabulary (bert-base-uncased, bge, MiniLM, nomic) has no capital letters in its words; a cased
        // one does, and then text keeps its case and accents.
        t.lowercase_ = true;
        for (size_t i = 0; i < nt && t.lowercase_; ++i) {
            if (t.token_type_[i] == 3) continue;
            for (const auto& c : utf8_decode(t.id_to_token_[i])) if (in(uni::kUpper, c.cp)) { t.lowercase_ = false; break; }
        }
    }
    t.chat_template_ = sval("tokenizer.chat_template");

    int extra = 0;                                   // GPT-2 bytes_to_unicode()
    for (int b = 0; b < 256; ++b) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        t.byte_to_uni_[b] = utf8_encode(direct ? (uint32_t)b : 256u + extra++);
        t.uni_to_byte_[t.byte_to_uni_[b]] = (uint8_t)b;
    }
    return t;
}

void Tokenizer::bpe(const std::string& chunk, std::vector<int32_t>& out) const {
    std::vector<std::string> sym;
    for (unsigned char c : chunk) sym.push_back(byte_to_uni_[c]);
    if ((pre_ == Pre::Tekken || whole_first_) && sym.size() > 1) {   // Tekken, Qwen4: a piece that is a token is that token, merges or not
        std::string whole;
        for (const auto& x : sym) whole += x;
        auto it = token_to_id_.find(whole);
        if (it != token_to_id_.end()) { out.push_back(it->second); return; }
    }

    while (sym.size() > 1) {
        int best = INT_MAX; size_t at = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            auto it = merge_rank_.find(sym[i] + " " + sym[i + 1]);
            if (it != merge_rank_.end() && it->second < best) { best = it->second; at = i; }
        }
        if (best == INT_MAX) break;
        const std::string a = sym[at], b = sym[at + 1];   // merge every occurrence of the winning pair
        std::vector<std::string> next;
        next.reserve(sym.size());
        for (size_t i = 0; i < sym.size();) {
            if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) { next.push_back(a + b); i += 2; }
            else { next.push_back(sym[i]); i += 1; }
        }
        sym.swap(next);
    }
    for (const auto& s : sym) {
        auto it = token_to_id_.find(s);
        if (it == token_to_id_.end()) throw std::runtime_error("BPE produced a token not in the vocab");
        out.push_back(it->second);
    }
}

void Tokenizer::encode_plain(const std::string& text, std::vector<int32_t>& out, bool first) const {
    // kLiteral (\x1f) is the mark tierlm puts inside a special token's text where a message only quotes it
    // (literal_specials, tools/messages.h): it kept the token from being matched, and isn't part of the text.
    if (text.find(kLiteral) != std::string::npos) {
        std::string t;
        t.reserve(text.size());
        for (char ch : text) if (ch != kLiteral) t += ch;
        if (!t.empty()) encode_plain(t, out, first);
        return;
    }
    if (kind_ == Kind::Spm) { spm(text, out, first); return; }
    if (kind_ == Kind::Wpm) { wpm(text, out); return; }
    const auto parts = pre_ == Pre::Gpt2 ? pretokenize_gpt2(text)
                     : pre_ == Pre::O200k ? pretokenize_o200k(text)
                     : pre_ == Pre::Kimi ? pretokenize_o200k(text, true)
                     : pre_ == Pre::Tekken ? pretokenize_o200k(text, false, true, num3_)
                     : pre_ == Pre::DeepseekV3 ? pretokenize_deepseek_v3(text)
                     : pretokenize_llama3(text, pre_ == Pre::Llama3 ? 3 : 1, pre_ == Pre::Qwen35);
    for (const auto& [off, len] : parts) bpe(text.substr(off, len), out);
}

// SentencePiece BPE: spaces become U+2581 ("▁"), then adjacent pieces are merged, highest-scoring merge
// first, as long as the merged piece is in the vocabulary. Pieces not in the vocabulary fall back to bytes.
void Tokenizer::spm(const std::string& raw, std::vector<int32_t>& out, bool prefix) const {
    std::string text = (prefix && add_space_prefix_) ? " " + raw : raw;
    std::string s;
    for (char ch : text) { if (ch == ' ') s += "\xE2\x96\x81"; else s += ch; }
    std::vector<std::string> sym;
    for (const auto& c : utf8_decode(s)) sym.push_back(s.substr(c.off, c.len));
    // Merge priority: if the file has a merges list (Hugging Face conversions), its order decides, like
    // Hugging Face's tokenizer; otherwise the score of the merged piece does, like SentencePiece. Some files
    // store all scores as 0 and rely on the merges list.
    // The pieces as a list (next/prev), the pairs that can merge in a queue, best first: the highest score, and on
    // equal scores the leftmost (pieces keep their first place in the text, so the lower place is further left).
    // A pair is in the queue once for each time its two pieces were put side by side; when either piece has merged
    // since, it's left out as it comes up (ver). Picking the best pair by looking at every pair after every merge,
    // as before 0.9.6, is the same order of merges but took the square of a message's length: 108 s for a 290 KB
    // agent conversation with Gemma 4's vocabulary.
    const int n = (int)sym.size();
    std::vector<int> next(n), prev(n), ver(n, 0);
    for (int i = 0; i < n; ++i) { next[i] = i + 1 < n ? i + 1 : -1; prev[i] = i - 1; }
    struct Pair { float score; int left, right, vl, vr; };
    auto worse = [](const Pair& a, const Pair& b) { return a.score < b.score || (a.score == b.score && a.left > b.left); };
    std::vector<Pair> q;
    auto score_of = [&](int l, int r) -> float {
        if (!merge_rank_.empty()) {
            auto m = merge_rank_.find(sym[l] + " " + sym[r]);
            return m == merge_rank_.end() ? -INFINITY : -(float)m->second;
        }
        auto it = token_to_id_.find(sym[l] + sym[r]);
        return it == token_to_id_.end() ? -INFINITY : score_[it->second];
    };
    auto offer = [&](int l) {                                   // the pair starting at piece l, if it can merge
        const int r = next[l];
        if (l < 0 || r < 0) return;
        const float sc = score_of(l, r);
        if (sc == -INFINITY) return;
        q.push_back({sc, l, r, ver[l], ver[r]});
        std::push_heap(q.begin(), q.end(), worse);
    };
    for (int i = 0; i + 1 < n; ++i) offer(i);
    while (!q.empty()) {
        std::pop_heap(q.begin(), q.end(), worse);
        const Pair p = q.back();
        q.pop_back();
        if (next[p.left] != p.right || ver[p.left] != p.vl || ver[p.right] != p.vr) continue;   // (out of date)
        sym[p.left] += sym[p.right];
        sym[p.right].clear();
        ++ver[p.left]; ++ver[p.right];
        next[p.left] = next[p.right];
        if (next[p.right] >= 0) prev[next[p.right]] = p.left;
        next[p.right] = -2;                                     // (merged away)
        offer(p.left);
        if (prev[p.left] >= 0) offer(prev[p.left]);
    }
    std::vector<std::string> kept;
    for (int i = n > 0 ? 0 : -1; i >= 0; i = next[i]) kept.push_back(std::move(sym[i]));
    sym.swap(kept);
    for (const auto& p : sym) {
        auto it = token_to_id_.find(p);
        if (it != token_to_id_.end()) { out.push_back(it->second); continue; }
        for (unsigned char b : p) {                           // byte fallback: <0xAB>
            char name[8];
            std::snprintf(name, sizeof(name), "<0x%02X>", b);
            auto bt = token_to_id_.find(name);
            if (bt != token_to_id_.end()) out.push_back(bt->second);
            else if (unk_ >= 0) out.push_back(unk_);
        }
    }
}

// Added tokens are split out first (leftmost-longest), like Hugging Face does;
// only the text between them goes through the pre-tokenizer and BPE.
// WordPiece, as BERT's tokenizer does it. First the text is cleaned: control characters dropped, every kind of space
// made a plain space, CJK ideographs given spaces around them, and (uncased models) each character folded to lower
// case without accents. Then it is split at spaces, and every punctuation character becomes a word of its own. Each
// word is cut into the longest pieces in the vocabulary from the left; a word that can't be cut that way (or is
// longer than 100 characters) becomes [UNK]. In GGUF, a piece that starts a word is stored with a leading "▁";
// a piece that continues one (BERT's "##ing") is stored bare.
void Tokenizer::wpm(const std::string& text, std::vector<int32_t>& out) const {
    static const std::string kStart = "\xE2\x96\x81";
    auto is_cjk = [](uint32_t c) {
        return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) ||
               (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF) ||
               (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
    };
    auto fold = [&](uint32_t c, std::string& s) {                  // lower case, accents dropped (NFD minus marks)
        if (c >= 0xAC00 && c <= 0xD7A3) {                           // Hangul syllable: its jamo
            const uint32_t S = c - 0xAC00;
            s += utf8_encode(0x1100 + S / 588); s += utf8_encode(0x1161 + (S % 588) / 28);
            if (S % 28) s += utf8_encode(0x11A7 + S % 28);
            return;
        }
        size_t lo = 0, hi = std::size(uni::kFold);
        while (lo < hi) { const size_t m = (lo + hi) / 2; if (uni::kFold[m].cp < c) lo = m + 1; else hi = m; }
        if (lo < std::size(uni::kFold) && uni::kFold[lo].cp == c) s += uni::kFold[lo].to; else s += utf8_encode(c);
    };
    // 1. clean and split into words (each a list of code points as UTF-8 pieces)
    std::vector<std::string> words;
    std::string cur;
    auto flush = [&] { if (!cur.empty()) { words.push_back(cur); cur.clear(); } };
    for (const auto& ch : utf8_decode(text)) {
        const uint32_t c = ch.cp;
        if (c == 0 || c == 0xFFFD || is_ctrl_char(c)) continue;
        if (is_zspace(c)) { flush(); continue; }
        if (is_cjk(c)) { flush(); words.push_back(utf8_encode(c)); continue; }
        std::string f;
        if (lowercase_) fold(c, f); else f = utf8_encode(c);
        for (const auto& fc : utf8_decode(f)) {                     // (a fold can give several characters)
            if (is_punct(fc.cp)) { flush(); words.push_back(f.substr(fc.off, fc.len)); }
            else cur += f.substr(fc.off, fc.len);
        }
    }
    flush();
    // 2. WordPiece each word
    for (const std::string& w : words) {
        const auto cps = utf8_decode(w);
        if (cps.size() > 100) { if (unk_ >= 0) out.push_back(unk_); continue; }
        std::vector<int32_t> pieces;
        size_t start = 0;
        bool bad = false;
        while (start < cps.size()) {
            int32_t hit = -1;
            size_t end = cps.size();
            for (; end > start; --end) {
                const size_t b = cps[start].off, e = cps[end - 1].off + cps[end - 1].len;
                auto it = token_to_id_.find(start == 0 ? kStart + w.substr(b, e - b) : w.substr(b, e - b));
                if (it != token_to_id_.end() && token_type_[it->second] != 3) { hit = it->second; break; }
            }
            if (hit < 0) { bad = true; break; }
            pieces.push_back(hit);
            start = end;
        }
        if (bad) { if (unk_ >= 0) out.push_back(unk_); }
        else out.insert(out.end(), pieces.begin(), pieces.end());
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    return encode_from(text, parse_special, 0, nullptr);
}

std::vector<int32_t> Tokenizer::encode_from(const std::string& text, bool parse_special, size_t from,
                                            std::vector<std::pair<size_t, size_t>>* marks) const {
    std::vector<int32_t> ids;
    size_t start = std::min(from, text.size()), i = start;
    bool prev_special = start > 0;                                // (from: just after an added token)
    while (i < text.size()) {
        // (only where an added token could start: comparing every added token at every byte was most of the time
        // a long conversation took to encode)
        if (!added_first_[(unsigned char)text[i]]) { ++i; continue; }
        int32_t hit = -1; size_t hit_len = 0;
        for (const auto& [s, id] : added_) {
            if (!parse_special && token_type_[id] == 3) continue;
            if (text.compare(i, s.size(), s) == 0) { hit = id; hit_len = s.size(); break; }
        }
        if (hit < 0) { ++i; continue; }
        if (i > start) encode_plain(text.substr(start, i - start), ids, start == 0 || prev_special);
        ids.push_back(hit);
        prev_special = true;
        i += hit_len;
        start = i;
        if (marks) marks->push_back({i, ids.size()});
    }
    if (start < text.size()) encode_plain(text.substr(start), ids, start == 0 || prev_special);
    return ids;
}

void Tokenizer::decode_append(std::string& out, int32_t id) const {
    if (id < 0 || (size_t)id >= id_to_token_.size()) return;
    const std::string& tok = id_to_token_[id];
    if (token_type_[id] == 3 || token_type_[id] == 4) { out += tok; return; }   // added tokens are raw text
    if (kind_ == Kind::Wpm) {                                   // "▁word" starts a word, "ing" continues one
        if (tok.compare(0, 3, "\xE2\x96\x81") == 0) { if (!out.empty()) out += ' '; out += tok.substr(3); }
        else out += tok;
        return;
    }
    if (kind_ == Kind::Spm) {
        if (token_type_[id] == 6 && tok.size() == 6 && tok.compare(0, 3, "<0x") == 0) {   // byte token <0xAB>
            out += (char)std::strtol(tok.substr(3, 2).c_str(), nullptr, 16);
            return;
        }
        for (size_t k = 0; k < tok.size();) {
            if (tok.compare(k, 3, "\xE2\x96\x81") == 0) { out += ' '; k += 3; } else out += tok[k++];
        }
        return;
    }
    for (const auto& c : utf8_decode(tok)) {
        std::string ch = tok.substr(c.off, c.len);
        auto it = uni_to_byte_.find(ch);
        out += it != uni_to_byte_.end() ? std::string(1, (char)it->second) : ch;
    }
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool strip_prefix) const {
    std::string out;
    for (int32_t id : ids) decode_append(out, id);
    // SentencePiece adds a space before the text; take it back off, like Hugging Face's decoder does.
    if (strip_prefix) out.erase(0, strip_len(out));
    return out;
}

}  // namespace tierlm
