// What apps send as a conversation (OpenAI's chat messages), made plain for tierlm's chat formats. For tierlm-server
// and the chat-format tests.
#pragma once

#include "agent.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tierlm_msgs {

using json = nlohmann::json;

// Images in a conversation. A message may carry "images" (data: URLs or plain base64 of PNG / JPEG / ...); in its
// text, each image's place is kPictureMark (the page puts them before the text; the API where they were sent).
// For Qwen3.5 / 3.6 the mark is what their chat template writes for an image; its <|image_pad|> token is replaced by
// the image's words just before the model reads the prompt.
inline const char* const kPictureMark = "<|vision_start|><|image_pad|><|vision_end|>";

// A message's text is text. A special token's spelling in it (source code that writes "<|im_start|>", a document
// about chat formats) was read as the token itself: the model saw a turn end in the middle of a message, and, quoting
// it back, wrote the token, which ended its reply (Qwen4-35B-A3B on a 142,000-token paste of tierlm's own source,
// 0.9.8). Qwen's own tokenizer never reads a message's text as special tokens, nor do safe templating rules in general.
// So in the text of user, system and tool messages, each special token's spelling gets Tokenizer::kLiteral after its
// first byte: the tokenizer then reads it as plain text and drops the mark. Assistant messages are left as they are
// (their <think> and tool-call tags are read back by the chat formats). An image's place (kPictureMark) is tierlm's own
// and stays. `specials`: the tokenizer's control tokens, and its user-defined ones that look like markup (<...> or
// [...]); a user-defined token that is plain text (a run of spaces, a word) is read the same either way.
inline void literal_specials(json& messages, const std::vector<std::string>& specials, char mark) {
    if (specials.empty() || !messages.is_array()) return;
    // (by their first two bytes: a model may have thousands of added tokens, a message hundreds of thousands of bytes)
    std::unordered_map<uint16_t, std::vector<const std::string*>> by2;
    for (const auto& sp : specials)
        if (sp.size() > 1) by2[(uint16_t)((unsigned char)sp[0] << 8 | (unsigned char)sp[1])].push_back(&sp);
    for (auto& [k, v] : by2)                                      // longest first, as the tokenizer matches
        std::stable_sort(v.begin(), v.end(), [](const std::string* x, const std::string* y) { return x->size() > y->size(); });
    const std::string pic = kPictureMark;
    for (auto& m : messages) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_string()) continue;
        const std::string role = m.value("role", std::string());
        if (role != "user" && role != "system" && role != "developer" && role != "tool") continue;
        const std::string& t = m["content"].get_ref<const std::string&>();
        std::string out;
        bool changed = false;
        for (size_t i = 0; i < t.size();) {
            if (t.compare(i, pic.size(), pic) == 0) { out += pic; i += pic.size(); continue; }
            size_t hit = 0;
            if (i + 1 < t.size()) {
                const auto it = by2.find((uint16_t)((unsigned char)t[i] << 8 | (unsigned char)t[i + 1]));
                if (it != by2.end())
                    for (const std::string* sp : it->second)
                        if (t.compare(i, sp->size(), *sp) == 0) { hit = sp->size(); break; }
            }
            if (hit) { out += t[i]; out += mark; out.append(t, i + 1, hit - 1); i += hit; changed = true; }
            else out += t[i++];
        }
        if (changed) m["content"] = out;
    }
}

// OpenAI messages to plain {role, content} ones. Content may be a string, a list of parts
// ([{"type": "text", "text": ...}], images are skipped: no vision yet) or null. "developer" is OpenAI's newer
// name for "system". Tool calls ({"function": {"name", "arguments": "<json>"}}) are kept as {"name", "arguments": {...}},
// and tool results as role "tool".
inline json normalize_messages(const json& in) {
    json out = json::array();
    for (const auto& m : in) {
        if (!m.is_object()) continue;
        std::string role = m.value("role", std::string("user")), text;
        const json c = m.contains("content") ? m["content"] : json();
        json images = json::array();
        if (c.is_string()) text = c.get<std::string>();
        else if (c.is_array())
            for (const auto& part : c) {
                if (part.is_string()) { text += part.get<std::string>(); continue; }
                if (!part.is_object()) continue;
                const std::string type = part.value("type", std::string());
                if (type == "text" || type == "input_text") text += part.value("text", std::string());
                else if (type == "image_url" || type == "input_image" || type == "image") {
                    // {"image_url": {"url": "data:..."}} (OpenAI chat), {"image_url": "data:..."} (OpenAI responses),
                    // {"source": {"data": "...", "media_type": ...}} (Anthropic-style)
                    std::string url;
                    const json iu = part.contains("image_url") ? part["image_url"] : json();
                    if (iu.is_object()) url = iu.value("url", std::string());
                    else if (iu.is_string()) url = iu.get<std::string>();
                    else if (part.contains("source") && part["source"].is_object()) url = part["source"].value("data", std::string());
                    else if (part.contains("data") && part["data"].is_string()) url = part["data"].get<std::string>();
                    if (url.empty()) continue;
                    images.push_back(url);
                    text += kPictureMark;                          // where the image goes
                }
            }
        if (role == "developer") role = "system";
        if (role == "function") role = "tool";
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") role = "user";
        // Thinking sent back separately (reasoning_content) goes back where the model wrote it.
        if (role == "assistant" && m.contains("reasoning_content") && m["reasoning_content"].is_string() &&
            !m["reasoning_content"].get<std::string>().empty() && text.find("<think>") == std::string::npos)
            text = "<think>\n" + m["reasoning_content"].get<std::string>() + "\n</think>\n\n" + text;
        json o = {{"role", role}, {"content", text}};
        if (!images.empty()) o["images"] = images;
        if (role == "tool" && m.contains("tool_call_id") && m["tool_call_id"].is_string()) o["tool_call_id"] = m["tool_call_id"];
        if (role == "assistant" && m.contains("tool_calls") && m["tool_calls"].is_array()) {
            json calls = json::array();
            for (const auto& tc : m["tool_calls"]) {
                const json f = agent::tool_function(tc);
                if (!f.is_object()) continue;
                json args = f.contains("arguments") ? f["arguments"] : json::object();
                json call = {{"name", f.value("name", std::string())}};
                if (tc.is_object() && tc.contains("id") && tc["id"].is_string()) call["id"] = tc["id"];   // (Qwen4 orders results by it)
                if (args.is_string()) {                            // as sent: keeps the order the model wrote them in
                    call["arguments_json"] = args;
                    json p = json::parse(args.get<std::string>(), nullptr, false);
                    args = p.is_object() ? p : json::object();
                }
                call["arguments"] = args.is_object() ? args : json::object();
                calls.push_back(call);
            }
            if (!calls.empty()) o["tool_calls"] = calls;
        }
        out.push_back(o);
    }
    return out;
}

}  // namespace tierlm_msgs
