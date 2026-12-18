// Mistral 5's chat format (NemoChonk; Mistral's tokenizer v15), for tierlm-server.
//
// One string, no turn headers: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT] for a system message; before the first user message
// the tools ([AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS], each as {"type": "function", "function": {name, description,
// parameters}}) and the model's settings ([MODEL_SETTINGS]{"reasoning_effort": "low" | "high" | "max"}[/MODEL_SETTINGS]);
// a run of user messages as [INST]...[/INST], their texts joined by a blank line; an assistant's reasoning as
// [THINK]...[/THINK], then its text, then its tool calls ([TOOL_CALLS]name[ARGS]{arguments} each) and </s>; the results
// of a turn's calls as [TOOL_RESULTS]...[/TOOL_RESULTS] each, in the order of the calls. The reply starts right after
// [/INST] (or a result): the model opens its own [THINK].
//
// The prompt follows the file's own chat template ("Mirrors mistral_common (tokenizer v15) InstructTokenizerV15 +
// InstructRequestNormalizerV15"); tests/mistral5_chat_test.py checks it against the template run through Jinja. For
// the chat page and the API a reply is shown with its thinking as <think>...</think> and its tool calls as
// <tool_call>{"name": ..., "arguments": ...}</tool_call>, which agent.h reads.
#pragma once
#include <string>
#include <vector>
#include "agent.h"

namespace mistral5 {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

inline const std::string kThink = "[THINK]", kThinkEnd = "[/THINK]", kCalls = "[TOOL_CALLS]", kArgs = "[ARGS]";

// The file's template is this one: Mistral's v15 layout (its settings block and [THINK] are what set it apart from the
// [INST] format of earlier Mistral models)
inline bool is_v15(const std::string& ct) {
    return ct.find("[MODEL_SETTINGS]") != std::string::npos && ct.find("[THINK]") != std::string::npos &&
           ct.find("[TOOL_CALLS]") != std::string::npos;
}

inline std::string text_of(const json& m) {
    if (!m.contains("content")) return "";
    const json& c = m["content"];
    if (c.is_string()) return c.get<std::string>();
    std::string s;
    if (c.is_array())                                         // (text parts, joined as the template joins them: directly)
        for (const auto& p : c)
            if (p.is_object() && p.value("type", std::string()) == "text" && p.contains("text") && p["text"].is_string()) s += p["text"].get<std::string>();
    return s;
}

// An assistant message's reasoning and text, as the template reads them: "reasoning_content" (or "reasoning") if sent,
// else what tierlm shows as <think>...</think> at the start of the text; the text without any tool calls tierlm shows
// in it (the calls come from "tool_calls").
inline void split_reply(const json& m, std::string& reasoning, std::string& text) {
    text = text_of(m);
    reasoning.clear();
    for (const char* k : {"reasoning_content", "reasoning"})
        if (reasoning.empty() && m.contains(k) && m[k].is_string()) reasoning = m[k].get<std::string>();
    const size_t open = text.find("<think>"), close = text.find("</think>");
    if (close != std::string::npos && (open == std::string::npos || open < close)) {
        const size_t from = open == std::string::npos ? 0 : open + 7;
        std::string r = text.substr(from, close - from);
        text = text.substr(close + 8);
        // (reasoning_content sent apart is put back as "<think>\n" + it + "\n</think>\n\n" + the text: messages.h)
        if (r.size() >= 2 && r.front() == '\n' && r.back() == '\n' && text.compare(0, 2, "\n\n") == 0) {
            r = r.substr(1, r.size() - 2);
            text = text.substr(2);
        }
        if (reasoning.empty()) reasoning = r;
    }
    const size_t tc = agent::find_tool_open(text);
    if (tc != std::string::npos && m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty()) text.resize(tc);
}

inline std::string rstrip_spaces(std::string s) { while (!s.empty() && s.back() == ' ') s.pop_back(); return s; }

// One tool call as the template writes it: name, then the arguments as sent (text) or as JSON (an object)
inline std::string call_text(const json& c0) {
    json c = c0.contains("function") && c0["function"].is_object() ? c0["function"] : c0;
    std::string s = kCalls + c.value("name", std::string()) + kArgs;
    if (c.contains("arguments_json") && c["arguments_json"].is_string()) s += c["arguments_json"].get<std::string>();   // (as sent: its keys' order)
    else if (c.contains("arguments") && c["arguments"].is_string()) s += c["arguments"].get<std::string>();
    else if (c.contains("arguments") && !c["arguments"].is_null()) s += agent::pyjson(ojson(c["arguments"]));
    else s += "{}";
    return s;
}

// The prompt. messages: role and text (an assistant's "tool_calls", a result's "tool_call_id"); effort: "low", "high"
// or "max" (anything else: high, the template's default); schema: a JSON schema the reply must follow, or null.
inline std::string prompt(const json& messages, const ojson& tools, const std::string& effort_in, const std::string& bos,
                          const std::string& eos, const ojson& schema = ojson()) {
    const std::string effort = effort_in == "low" || effort_in == "max" ? effort_in : "high";
    std::string s = bos;
    bool first_user = true, text = false;                     // text: a separator goes before the next text
    std::vector<json> calls, results;
    int strip_idx = -1;
    const int n = (int)messages.size();
    auto role_at = [&](int i) { return messages[i].value("role", std::string("user")); };
    auto content = [&](const std::string& c, bool& txt, bool strip) {   // (the template's content macro, for text)
        if (c.empty()) return std::string();
        std::string out = (txt ? "\n\n" : "") + (strip ? rstrip_spaces(c) : c);
        txt = true;
        return out;
    };
    for (int i = 0; i < n; ++i) {
        const json& m = messages[i];
        std::string role = role_at(i);
        if (role == "developer") role = "system";
        const bool first = i == 0 || role_at(i - 1) != role, last = i == n - 1 || role_at(i + 1) != role;
        if (first || role == "system") text = false;
        if (first && (role == "user" || role == "assistant")) {   // the run of messages with this role
            bool think = false;
            int strip = -1;
            for (int k = i; k < n && role_at(k) == role; ++k) {
                std::string r, t;
                if (role == "assistant") split_reply(messages[k], r, t); else t = text_of(messages[k]);
                if (!r.empty()) think = true;
                if (!t.empty()) strip = k;
            }
            strip_idx = role == "assistant" && !think ? strip : -1;
        }
        if (role == "system") {
            s += "[SYSTEM_PROMPT]" + content(text_of(m), text, false) + "[/SYSTEM_PROMPT]";
        } else if (role == "user") {
            if (first_user) {
                first_user = false;
                if (tools.is_array() && !tools.empty()) {
                    s += "[AVAILABLE_TOOLS][";
                    for (size_t k = 0; k < tools.size(); ++k) {
                        const ojson fn = agent::tool_function(tools[k]);
                        ojson spec = ojson::object();
                        spec["name"] = fn.value("name", std::string());
                        spec["description"] = fn.contains("description") && fn["description"].is_string() ? fn["description"] : ojson("");
                        spec["parameters"] = fn.contains("parameters") && !fn["parameters"].is_null() && !fn["parameters"].empty() ? fn["parameters"] : ojson::object();
                        ojson w = ojson::object();
                        w["type"] = "function";
                        w["function"] = spec;
                        s += agent::pyjson(w) + (k + 1 < tools.size() ? ", " : "");
                    }
                    s += "][/AVAILABLE_TOOLS]";
                }
                ojson settings = ojson::object();
                if (!schema.is_null()) settings["json_schema"] = schema;
                settings["reasoning_effort"] = effort;
                s += "[MODEL_SETTINGS]" + agent::pyjson(settings) + "[/MODEL_SETTINGS]";
            }
            if (first) s += "[INST]";
            s += content(text_of(m), text, false);
            if (last) s += "[/INST]";
        } else if (role == "assistant") {
            std::string reasoning, t;
            split_reply(m, reasoning, t);
            if (!reasoning.empty()) { s += kThink + reasoning + kThinkEnd; text = false; }
            s += content(t, text, i == strip_idx);
            if (first) calls.clear();
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) for (const auto& c : m["tool_calls"]) calls.push_back(c);
            if (last) {
                for (const auto& c : calls) s += call_text(c);
                if (!m.value("prefix", false)) s += eos;
            }
        } else if (role == "tool") {
            results.push_back(m);
            if (last) {
                std::vector<std::string> ids;
                for (const auto& c : calls) ids.push_back(c.contains("id") && c["id"].is_string() ? c["id"].get<std::string>() : std::string());
                auto id_of = [](const json& r) { return r.contains("tool_call_id") && r["tool_call_id"].is_string() ? r["tool_call_id"].get<std::string>() : std::string(); };
                auto one = [&](const json& r) { bool t2 = false; return "[TOOL_RESULTS]" + content(text_of(r), t2, false) + "[/TOOL_RESULTS]"; };
                for (const auto& id : ids)
                    if (!id.empty()) for (const auto& r : results) if (id_of(r) == id) s += one(r);
                for (const auto& r : results) {
                    const std::string id = id_of(r);
                    if (id.empty() || std::find(ids.begin(), ids.end(), id) == ids.end()) s += one(r);
                }
                results.clear();
                calls.clear();
            }
        }
    }
    return s;
}

// The reply as tierlm shows it: [THINK]...[/THINK] as <think>...</think>, each [TOOL_CALLS]name[ARGS]{...} as
// <tool_call>\n{"name": "name", "arguments": {...}}\n</tool_call> (closed once its arguments are whole JSON). Grows only
// at the end as the reply does (a marker not yet whole is held back: the markers are single tokens, so never).
inline std::string display(const std::string& raw) {
    std::string out;
    size_t i = 0;
    const size_t first_call = raw.find(kCalls);
    const std::string head = raw.substr(0, first_call);
    for (size_t k = 0; k < head.size();) {                    // the thinking and the text
        if (head.compare(k, kThink.size(), kThink) == 0) { out += "<think>"; k += kThink.size(); }
        else if (head.compare(k, kThinkEnd.size(), kThinkEnd) == 0) { out += "</think>"; k += kThinkEnd.size(); }
        else out += head[k++];
    }
    if (first_call == std::string::npos) return out;
    i = first_call;
    while (i < raw.size()) {                                  // the calls
        size_t next = raw.find(kCalls, i + kCalls.size());
        const std::string one = raw.substr(i + kCalls.size(), next == std::string::npos ? std::string::npos : next - i - kCalls.size());
        const size_t a = one.find(kArgs);
        if (a == std::string::npos) break;                    // (its name not yet whole: held back)
        const std::string name = one.substr(0, a), args = one.substr(a + kArgs.size());
        out += std::string(out.empty() || out.back() == '\n' ? "" : "\n") + "<tool_call>\n{\"name\": " + agent::pyjson(ojson(name)) + ", \"arguments\": " + args;
        const ojson parsed = ojson::parse(args, nullptr, false);
        if (!parsed.is_discarded() && (next != std::string::npos || parsed.is_object())) out += "}\n</tool_call>";
        else break;
        if (next == std::string::npos) break;
        i = next;
    }
    return out;
}

}  // namespace mistral5
