// Muse Glimmer 1.5's chat format, for tierlm-server.
//
// A conversation is a list of messages "<|start|>ROLE<|message|>TEXT<|eot|>". The first is a system message tierlm
// builds as the model's chat template does: who the model is, its knowledge cutoff, today's date, the app's system
// message, the tools, "Reasoning strength: N." (8, 32, 256 or 512 for low, medium, high, xhigh) and the recipients.
// The model's reply is one or more messages "<|start|>assistant to=RECIPIENT<|message|>TEXT", each ended by <|eom|>
// (more follows) or <|eot|> (the turn is over): to=self is its reasoning, to=commentary a note for the user before
// tool calls, to=user the answer, and to=NAME a call of the tool NAME, written as
//   <atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="K">V</atem:parameter>\n</atem:invoke>\n</atem:function_calls>
// A tool's result comes back as "<|start|>tool NAME<|message|><tool_output name="NAME">\nTEXT\n</tool_output><|eot|>".
// The generation prompt is "<|start|>assistant": the model writes " to=...<|message|>" itself.
//
// From the chat template in the model's GGUF file (written here in C++, not run). Not covered: tool namespaces,
// deferred tools, a response_format schema, timestamps, pictures' placeholders (pictures aren't read yet).
// Shown as <think>reasoning</think>answer.
#pragma once

#include <algorithm>
#include <ctime>
#include <string>
#include <vector>

#include "agent.h"
#include "json.hpp"

namespace muse {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

inline const std::string kStart = "<|start|>", kMsg = "<|message|>", kEot = "<|eot|>", kEom = "<|eom|>", kBos = "<|begin_of_text|>";
inline const std::string kAsst = "<|start|>assistant";

inline bool is_muse(const std::string& chat_template) {
    return chat_template.find("<|eom|>") != std::string::npos && chat_template.find("to=self") != std::string::npos &&
           chat_template.find("Reasoning strength") != std::string::npos;
}

inline void replace_all(std::string& s, const std::string& a, const std::string& b) {
    for (size_t p = 0; (p = s.find(a, p)) != std::string::npos; p += b.size()) s.replace(p, a.size(), b);
}
// Text from outside can't spell a special token or a picture's placeholder (the template's esc)
inline std::string esc(std::string s) {
    replace_all(s, "<|", "< |"); replace_all(s, "<image>", "< image>"); replace_all(s, "<video>", "< video>");
    return s;
}
inline std::string esc_header(std::string s) {
    s = esc(std::move(s));
    replace_all(s, "\r", " "); replace_all(s, "\n", " ");
    return s;
}
inline std::string esc_attr(std::string s) {
    s = esc_header(std::move(s));
    replace_all(s, "&", "&amp;"); replace_all(s, "\"", "&quot;"); replace_all(s, "'", "&#39;"); replace_all(s, "<", "&lt;"); replace_all(s, ">", "&gt;");
    return s;
}
inline std::string unesc_attr(std::string s) {
    replace_all(s, "&quot;", "\""); replace_all(s, "&#39;", "'"); replace_all(s, "&lt;", "<"); replace_all(s, "&gt;", ">"); replace_all(s, "&amp;", "&");
    return s;
}

// JSON as Jinja's tojson writes it: ", " and ": " between things, keys as given, text not escaped to ASCII
inline std::string tojson(const ojson& j) {
    if (j.is_object()) {
        std::string s = "{";
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) { s += (first ? "" : ", ") + ojson(it.key()).dump(-1, ' ', false, ojson::error_handler_t::replace) + ": " + tojson(it.value()); first = false; }
        return s + "}";
    }
    if (j.is_array()) {
        std::string s = "[";
        for (size_t i = 0; i < j.size(); ++i) s += (i ? ", " : "") + tojson(j[i]);
        return s + "]";
    }
    return j.dump(-1, ' ', false, ojson::error_handler_t::replace);
}

// A message's text: a string, or a list of parts (their text; a picture's part is its placeholder)
inline std::string content_of(const json& m) {
    if (!m.contains("content")) return "";
    const json& c = m["content"];
    if (c.is_string()) return esc(c.get<std::string>());
    std::string s;
    if (c.is_array())
        for (const auto& p : c) {
            const std::string t = p.is_object() ? p.value("type", std::string()) : "";
            if (t == "text" || t == "input_text" || t == "output_text") s += esc(p.value("text", std::string()));
        }
    return s;
}

// A message's reasoning and answer, from tierlm's "<think>...</think>answer" form (or reasoning_content)
inline void split_message(const json& m, std::string& thinking, std::string& content) {
    content = m.contains("content") && m["content"].is_string() ? m["content"].get<std::string>() : content_of(m);
    thinking = m.contains("reasoning_content") && m["reasoning_content"].is_string() ? m["reasoning_content"].get<std::string>()
             : m.contains("reasoning") && m["reasoning"].is_string() ? m["reasoning"].get<std::string>() : "";
    const size_t a = content.find("<think>");
    if (a != std::string::npos) {
        const size_t b = content.find("</think>", a);
        const std::string inner = content.substr(a + 7, b == std::string::npos ? std::string::npos : b - a - 7);
        if (thinking.empty()) thinking = agent::trim(inner);
        content = b == std::string::npos ? "" : agent::trim(content.substr(b + 8));
    }
}

inline ojson fn_of(const ojson& tool) { return tool.is_object() && tool.contains("function") && tool["function"].is_object() ? tool["function"] : tool; }

// The tools' part of the system message (the template's render_tool_defs, trimmed)
inline std::string tool_defs(const ojson& tools) {
    std::string s =
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n";
    std::string fns;
    for (const auto& t : tools) {
        const ojson f = fn_of(t);
        const std::string name = f.value("name", std::string());
        const std::string desc = f.contains("description") && f["description"].is_string() ? f["description"].get<std::string>() : "";
        std::string p;
        if (!f.contains("parameters") || !f["parameters"].is_object() || f["parameters"].empty())
            p = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
        else if (!f["parameters"].contains("additionalProperties")) { p = tojson(f["parameters"]); p.pop_back(); p += ", \"additionalProperties\": false}"; }
        else p = tojson(f["parameters"]);
        fns += "\n{\"name\": " + esc(tojson(ojson(name))) + ", \"description\": " + esc(tojson(ojson(desc))) + ", \"parameters\": " + esc(p) + "}";
    }
    s += "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas" + fns + "\n\n";
    s +=
        "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return s;
}

// The recipients' part (render_valid_recipients, trimmed)
inline std::string recipients(const ojson& tools, bool use_tools) {
    std::string s = "Use the appropriate recipient for each message:\n\n"
                    "- \"self\": private reasoning and tool planning.\n"
                    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    std::string list = "\"self\", \"commentary\"";
    if (use_tools) {
        list += ", \"" + esc_header("[func_name] (e.g., " + fn_of(tools[0]).value("name", std::string()) + ")") + "\"";
        s += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    s += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    return s + "\n# Valid recipients: " + list + ", \"user\".";
}

inline std::string today() {
    const std::time_t t = std::time(nullptr);
    char b[16];
    std::strftime(b, sizeof b, "%Y-%m-%d", std::localtime(&t));
    return b;
}

// One tool call's text (render_atem)
inline std::string atem(const std::string& name, const ojson& args) {
    std::string s = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(name) + "\">\n";
    if (args.is_object())
        for (auto it = args.begin(); it != args.end(); ++it) {
            const ojson& v = it.value();
            s += "<atem:parameter name=\"" + esc_attr(it.key()) + "\">" +
                 (v.is_boolean() ? std::string(v.get<bool>() ? "true" : "false") : v.is_null() ? std::string("null")
                  : v.is_string() ? esc(v.get<std::string>()) : esc(tojson(v))) + "</atem:parameter>\n";
        }
    return s + "</atem:invoke>\n</atem:function_calls>";
}

// The prompt for a conversation. effort: low, medium, high or xhigh (the template's default). date: "" for today's.
inline std::string prompt(const json& messages, const ojson& tools, const std::string& effort, const std::string& date = "") {
    const bool use_tools = tools.is_array() && !tools.empty();
    size_t first = 0;
    std::string instructions;
    if (messages.is_array() && !messages.empty()) {
        const std::string r0 = messages[0].value("role", std::string());
        if (r0 == "system" || r0 == "developer") {
            instructions = content_of(messages[0]);
            replace_all(instructions, "Reasoning effort", "Reasoning strength"); replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
            replace_all(instructions, "reasoning effort", "reasoning strength"); replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
            first = 1;
        }
    }
    std::vector<std::string> parts = {"You are an open source large language model trained by Meta Superintelligence Labs", "Knowledge cutoff: 2026-02-28.",
                                      "Current date: " + (date.empty() ? today() : date) + "."};
    if (!instructions.empty()) parts.push_back(instructions);
    if (use_tools) parts.push_back(tool_defs(tools));
    std::string low = instructions;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    if (low.find("reasoning strength:") == std::string::npos)
        parts.push_back(std::string("Reasoning strength: ") + (effort == "low" ? "8" : effort == "medium" ? "32" : effort == "high" ? "256" : "512") + ".");
    parts.push_back(recipients(tools, use_tools));
    std::string s = kBos + kStart + "system" + kMsg;
    for (size_t i = 0; i < parts.size(); ++i) s += (i ? "\n\n" : "") + parts[i];
    s += kEot;

    std::vector<std::string> pending;                    // the tool calls whose results come next (for their names)
    const size_t n = messages.is_array() ? messages.size() : 0;
    for (size_t i = first; i < n; ++i) {
        const json& m = messages[i];
        const std::string role = m.value("role", std::string("user"));
        const bool same_next = i + 1 < n && messages[i + 1].value("role", std::string("user")) == role;
        if (role == "system" || role == "developer" || role == "user") s += kStart + role + kMsg + content_of(m) + kEot;
        else if (role == "tool") {
            std::string name = m.contains("name") && m["name"].is_string() ? m["name"].get<std::string>() : "";
            const std::string id = m.contains("tool_call_id") && m["tool_call_id"].is_string() ? m["tool_call_id"].get<std::string>() : "";
            if (name.empty() && !id.empty())
                for (const auto& p : messages)
                    if (p.contains("tool_calls") && p["tool_calls"].is_array())
                        for (const auto& tc : p["tool_calls"])
                            if (tc.is_object() && tc.value("id", std::string()) == id) name = agent::tool_function(tc).value("name", name);
            if (name.empty() && !pending.empty()) name = pending.front();
            if (!pending.empty()) pending.erase(pending.begin());
            if (name.empty()) name = id.empty() ? "tool" : id;
            s += kStart + "tool " + esc_header(name) + kMsg + "<tool_output name=\"" + esc_attr(name) + "\">\n" +
                 (m.contains("content") && !m["content"].is_string() && !m["content"].is_array() ? esc(tojson(ojson::parse(m["content"].dump()))) : content_of(m)) +
                 "\n</tool_output>" + kEot;
        } else if (role == "assistant") {
            std::string thinking, body;
            split_message(m, thinking, body);
            body = esc(body);
            const bool calls = m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty();
            if (!thinking.empty()) s += kAsst + " to=self" + kMsg + esc(thinking) + kEom;
            pending.clear();
            if (calls) {
                if (!body.empty()) s += kAsst + " to=commentary" + kMsg + body + kEom;
                const size_t nc = m["tool_calls"].size();
                for (size_t k = 0; k < nc; ++k) {
                    const json f = agent::tool_function(m["tool_calls"][k]);
                    const std::string name = f.value("name", std::string());
                    ojson args = ojson::object();
                    if (f.contains("arguments_json") && f["arguments_json"].is_string()) args = ojson::parse(f["arguments_json"].get<std::string>(), nullptr, false);
                    else if (f.contains("arguments") && f["arguments"].is_string()) args = ojson::parse(f["arguments"].get<std::string>(), nullptr, false);
                    else if (f.contains("arguments")) args = ojson::parse(f["arguments"].dump(), nullptr, false);
                    if (args.is_discarded() || !args.is_object()) args = ojson::object();
                    s += kAsst + " to=" + esc_header(name) + kMsg + atem(name, args) + (k + 1 == nc ? (same_next ? kEom : kEot) : kEom);
                    pending.push_back(name);
                }
            } else if (!body.empty() || thinking.empty()) s += kAsst + " to=user" + kMsg + body + kEot;
        }
    }
    return s + kAsst;
}

// One message of a reply: who it is for ("" while its header is still coming), its text, and whether it has ended
struct Block { std::string to, text; bool closed = false; };

// raw: the reply as the model wrote it, from just after the prompt's "<|start|>assistant"
inline std::vector<Block> blocks_of(const std::string& raw) {
    std::vector<Block> out;
    size_t p = 0;
    while (p <= raw.size()) {
        const size_t m = raw.find(kMsg, p);
        if (m == std::string::npos) {                    // (the header isn't finished; text with no header at all is the answer)
            const std::string rest = raw.substr(p);
            if (out.empty() && agent::trim(rest).compare(0, 3, "to=") != 0 && rest.find("<|") == std::string::npos && rest.size() > 24) out.push_back({"user", rest, false});
            break;
        }
        Block b;
        std::string head = raw.substr(p, m - p);
        const size_t t = head.find("to=");
        b.to = t == std::string::npos ? "user" : agent::trim(head.substr(t + 3));
        const size_t from = m + kMsg.size();
        const size_t e1 = raw.find(kEom, from), e2 = raw.find(kEot, from), e = std::min(e1, e2);
        b.text = raw.substr(from, e == std::string::npos ? std::string::npos : e - from);
        b.closed = e != std::string::npos;
        out.push_back(b);
        if (!b.closed) break;
        const size_t nx = raw.find(kAsst, e);
        if (e == e2 && e2 != std::string::npos && nx == std::string::npos) break;       // (<|eot|>: the turn is over)
        if (nx == std::string::npos) break;
        p = nx + kAsst.size();
    }
    return out;
}

inline bool is_text(const Block& b) { return b.to == "user" || b.to == "commentary"; }

// The reply as tierlm shows it: "<think>{reasoning}</think>\n\n{answer}". Grows only at the end as the raw reply does.
// Tool calls aren't shown (they're returned separately).
inline std::string display(const std::string& raw) {
    std::string s;
    bool text_before = false, think_open = false;
    for (const Block& b : blocks_of(raw)) {
        if (b.to == "self") {
            s += (think_open ? "\n\n" : "<think>") + b.text; think_open = true;          // (several in a row: one thinking block)
        } else if (is_text(b)) {
            if (think_open) { s += "</think>\n\n"; think_open = false; }
            s += (text_before ? "\n\n" : "") + b.text; text_before = true;
        } else if (think_open) { s += "</think>\n\n"; think_open = false; }
    }
    return s;
}

// The tool calls in a reply, like agent::parse_tool_calls. A value is text as written when the tool's schema says
// string (or says nothing); otherwise it is read as JSON when it is JSON.
inline agent::Parsed parse(const std::string& raw, const ojson& tools) {
    agent::Parsed r;
    r.content = display(raw);
    for (const Block& b : blocks_of(raw)) {
        if (b.to == "self" || is_text(b) || b.to.empty()) continue;
        const std::string inv = "<atem:invoke name=\"";
        const size_t i = b.text.find(inv);
        std::string name = b.to;
        if (i != std::string::npos) {
            const size_t q = b.text.find('"', i + inv.size());
            if (q != std::string::npos) name = unesc_attr(b.text.substr(i + inv.size(), q - i - inv.size()));
        }
        ojson props = ojson::object();
        if (tools.is_array())
            for (const auto& t : tools) {
                const ojson f = fn_of(t);
                if (f.value("name", std::string()) == name && f.contains("parameters") && f["parameters"].is_object() && f["parameters"].contains("properties")) props = f["parameters"]["properties"];
            }
        ojson args = ojson::object();
        const std::string po = "<atem:parameter name=\"", pc = "</atem:parameter>";
        for (size_t p = 0; (p = b.text.find(po, p)) != std::string::npos;) {
            const size_t q = b.text.find("\">", p + po.size());
            if (q == std::string::npos) break;
            const std::string key = unesc_attr(b.text.substr(p + po.size(), q - p - po.size()));
            const size_t e = b.text.find(pc, q + 2);
            const std::string val = b.text.substr(q + 2, e == std::string::npos ? std::string::npos : e - q - 2);
            const std::string type = props.is_object() && props.contains(key) && props[key].is_object() && props[key].contains("type") && props[key]["type"].is_string()
                                   ? props[key]["type"].get<std::string>() : "";
            ojson v = val;
            if (type != "string") {
                const ojson j = ojson::parse(val, nullptr, false);
                if (!j.is_discarded() && (!type.empty() || j.is_object() || j.is_array() || j.is_boolean() || j.is_number() || j.is_null())) v = j;
            }
            args[key] = v;
            if (e == std::string::npos) break;
            p = e + pc.size();
        }
        if (name.empty()) continue;
        r.calls.push_back({{"name", name}, {"arguments", json::parse(args.dump(-1, ' ', false, ojson::error_handler_t::replace))},
                           {"arguments_json", args.dump(-1, ' ', false, ojson::error_handler_t::replace)}});
    }
    return r;
}

}  // namespace muse
