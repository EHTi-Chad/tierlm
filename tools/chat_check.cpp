// Test helper for the chat formats (tests/harmony_test.py): reads JSON from stdin and prints what tierlm-server would
// build or parse.
//   tierlm-chat-check prompt   [{"messages": [...], "tools": [...]}, ...]  -> each harmony prompt, followed by \x01
//   tierlm-chat-check reply    ["<raw reply>", ...]                        -> each {"display": ..., "calls": [...]}, one per line
//   tierlm-chat-check gemma4-prompt  [{"messages", "tools", "think": 0|1, "empty_thought": bool}, ...]  (tests/gemma4_chat_test.py)
//   tierlm-chat-check gemma4-reply   [{"raw": "...", "tools": [...]}, ...]
//   tierlm-chat-check inkling-prompt [{"messages", "tools", "think": 0|1}, ...]  (tests/inkling_chat_test.py)
//   tierlm-chat-check inkling-reply  ["<raw reply>", ...]
//   tierlm-chat-check glm-prompt     [{"messages", "tools", "think": 0|1, "layout": "46"|"47"}, ...]  (tests/glm_chat_test.py)
//   tierlm-chat-check glm-reply      [{"raw": "...", "tools": [...]}, ...]
//   tierlm-chat-check tool-reply     [{"raw": "...", "tools": [...]}, ...]  -> also "bad": why a call couldn't be read (tests/tool_repair_test.py)
//   tierlm-chat-check qwen-prompt    [{"messages" (as an app sends them), "tools", "think": 0|1, "effort", "effort_lines": bool}, ...]  (tests/qwen_chat_test.py)
//   tierlm-chat-check kept-thinking  [{"turns": [{"messages", "raw": "<the reply as the model wrote it>"}, ...], "tools",
//                                      "messages": the next request}, ...]  -> each {"put_back": n, "prompt": Qwen4's}, one per
//                                     line: the thinking tierlm kept from the turns' replies, put back (tests/think_memo_test.py)
#include "harmony.h"
#include "gemma4.h"
#include "inkling.h"
#include "muse.h"
#include "glm.h"
#include "messages.h"
#include "qwen.h"
#include "mistral5.h"
#include "think_memo.h"
#include <cstdio>
#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    std::stringstream ss;
    ss << std::cin.rdbuf();
    const auto in = nlohmann::ordered_json::parse(ss.str(), nullptr, false);
    if (in.is_discarded() || !in.is_array()) { std::fprintf(stderr, "expected a JSON array on stdin\n"); return 1; }
    if (mode == "prompt") {
        for (const auto& c : in)
            std::cout << harmony::prompt(nlohmann::json(c["messages"]), c.value("tools", nlohmann::ordered_json::array()),
                                         harmony::identity_of(c.value("template", std::string()))) << '\x01';
    } else if (mode == "reply") {
        for (const auto& r : in) {
            const auto p = harmony::parse(r.get<std::string>(), nlohmann::ordered_json::array());
            std::cout << nlohmann::json({{"display", p.content}, {"calls", p.calls}}).dump() << "\n";
        }
    } else if (mode == "gemma4-prompt") {
        for (const auto& c : in) {
            const auto tools = c.value("tools", nlohmann::ordered_json::array());
            std::cout << gemma4::prompt(agent::with_tools(nlohmann::json(c["messages"]), tools, agent::ToolFmt::Gemma4),
                                        c.value("think", 0), c.value("empty_thought", false), true) << '\x01';
        }
    } else if (mode == "gemma4-reply") {
        for (const auto& r : in) {
            const auto p = agent::parse_tool_calls(gemma4::display(r.value("raw", std::string())), r.value("tools", nlohmann::ordered_json::array()));
            std::cout << nlohmann::json({{"display", p.content}, {"calls", p.calls}}).dump() << "\n";
        }
    } else if (mode == "muse-prompt") {                  // [{"messages", "tools", "effort", "date"}, ...]  (tests/muse_chat_test.py)
        for (const auto& c : in)
            std::cout << muse::prompt(nlohmann::json(c["messages"]), c.value("tools", nlohmann::ordered_json::array()), c.value("effort", std::string("xhigh")), c.value("date", std::string())) << '\x01';
    } else if (mode == "muse-reply") {                   // [{"raw", "tools"}, ...]
        for (const auto& c : in) {
            const auto p = muse::parse(c["raw"].get<std::string>(), c.value("tools", nlohmann::ordered_json::array()));
            std::cout << nlohmann::json({{"content", p.content}, {"calls", p.calls}}).dump() << '\x01';
        }
    } else if (mode == "inkling-prompt") {
        for (const auto& c : in)
            std::cout << inkling::prompt(nlohmann::json(c["messages"]), c.value("tools", nlohmann::ordered_json::array()), c.value("think", 0)) << '\x01';
    } else if (mode == "inkling-reply") {
        for (const auto& r : in) {
            const auto p = inkling::parse(r.get<std::string>(), nlohmann::ordered_json::array());
            std::cout << nlohmann::json({{"display", p.content}, {"calls", p.calls}}).dump() << "\n";
        }
    } else if (mode == "glm-prompt") {
        for (const auto& c : in)
            std::cout << glm::prompt(nlohmann::json(c["messages"]), c.value("tools", nlohmann::ordered_json::array()), c.value("think", 0),
                                     c.value("layout", std::string("47")) == "46" ? glm::Layout::v46 : glm::Layout::v47) << '\x01';
    } else if (mode == "glm-reply") {
        for (const auto& r : in) {
            const auto p = agent::parse_tool_calls(r.value("raw", std::string()), r.value("tools", nlohmann::ordered_json::array()));
            std::cout << nlohmann::json({{"display", p.content}, {"calls", p.calls}}).dump() << "\n";
        }
    } else if (mode == "tool-reply") {                // [{"raw", "tools"}, ...] -> {"display", "calls", "bad"} (tests/tool_repair_test.py)
        for (const auto& r : in) {
            const auto p = agent::parse_tool_calls(r.value("raw", std::string()), r.value("tools", nlohmann::ordered_json::array()));
            std::cout << nlohmann::json({{"display", p.content}, {"calls", p.calls}, {"bad", p.bad}}).dump() << "\n";
        }
    } else if (mode == "qwen-prompt") {
        for (const auto& c : in)
            std::cout << qwen::prompt(tierlm_msgs::normalize_messages(nlohmann::json(c["messages"])), c.value("tools", nlohmann::ordered_json::array()),
                                      c.value("think", 0), c.value("effort", std::string()), c.value("effort_lines", false)) << '\x01';
    } else if (mode == "mistral5-prompt") {          // [{"messages", "tools", "effort"}] -> prompts, each ended by \x01
        for (const auto& c : in)
            std::cout << mistral5::prompt(tierlm_msgs::normalize_messages(nlohmann::json(c["messages"])), c.value("tools", nlohmann::ordered_json::array()),
                                          c.value("effort", std::string("high")), "<s>", "</s>") << '\x01';
    } else if (mode == "mistral5-display") {         // ["raw reply", ...] -> what tierlm shows, each ended by \x01
        for (const auto& t : in) std::cout << mistral5::display(t.get<std::string>()) << '\x01';
    } else if (mode == "qwen4-detect") {             // ["template", ...] -> "1" or "0" each: taken for Qwen4's template
        for (const auto& t : in) std::cout << (qwen::is_qwen4(t.get<std::string>()) ? "1" : "0");
    } else if (mode == "qwen4-prompt") {
        for (const auto& c : in)
            std::cout << qwen::prompt4(tierlm_msgs::normalize_messages(nlohmann::json(c["messages"])), c.value("tools", nlohmann::ordered_json::array()),
                                       c.value("effort", std::string())) << '\x01';
    } else if (mode == "kept-thinking") {
        for (const auto& c : in) {
            think_memo::Memo memo;
            const auto tools = c.value("tools", nlohmann::ordered_json::array());
            for (const auto& t : c["turns"]) {                       // as tierlm-server's generate() does for each reply
                nlohmann::json msgs = tierlm_msgs::normalize_messages(nlohmann::json(t["messages"]));
                const nlohmann::json last = msgs.empty() ? nlohmann::json() : msgs.back();
                think_memo::recall(msgs, memo);
                const std::string raw = t.value("raw", std::string());
                agent::Parsed pc;
                if (!tools.empty()) pc = agent::parse_tool_calls(raw, tools);
                const auto [reasoning, answer] = agent::split_thinking(pc.calls.empty() ? raw : pc.content);
                if (!reasoning.empty() && (!think_memo::strip(answer).empty() || !pc.calls.empty()))
                    memo.put(think_memo::key(&last, answer, pc.calls), think_memo::strip(reasoning));
            }
            nlohmann::json msgs = tierlm_msgs::normalize_messages(nlohmann::json(c["messages"]));
            const int n = think_memo::recall(msgs, memo);
            std::cout << nlohmann::json({{"put_back", n}, {"prompt", qwen::prompt4(msgs, tools, c.value("effort", std::string("high")))}}).dump() << "\n";
        }
    } else { std::fprintf(stderr, "usage: tierlm-chat-check prompt|reply|gemma4-prompt|gemma4-reply|inkling-prompt|inkling-reply|glm-prompt|glm-reply|qwen-prompt|qwen4-prompt|kept-thinking < input.json\n"); return 1; }
    return 0;
}
