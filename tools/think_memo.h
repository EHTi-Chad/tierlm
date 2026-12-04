// tierlm - the model's thinking, kept for apps that send its replies back without it.
//
// A thinking model's reply is its reasoning, then the answer. tierlm sends the two apart ("reasoning_content" and
// "content"), and most apps send only the answer back with the next request. The model then reads its own earlier
// replies with the reasoning gone, which is not what it wrote: Qwen3.8 and Qwen4 were trained with it there
// (their templates write every earlier reply's reasoning by default). And the last reply no longer matches the
// cache, which holds it as the model wrote it, so each request reads that reply again before the new message.
//
// So tierlm remembers the reasoning of the replies it wrote, and puts it back into a reply that comes back without
// any: the model reads exactly what it wrote, and the cache carries on from the end of the last reply. A reply is
// recognised by the message before it, its text and its tool calls, all of which must match; one that the app
// changed is left as the app sent it. In memory only (nothing is written to the drive), the latest replies, a
// few MB at most.
//
// What it costs: the reasoning stays in the conversation and takes its room in the context, so a long session
// fills it sooner and writes a little slower for it. That is why it is a choice ("api_keep_thinking" in the
// settings, the API panel's checkbox), off unless turned on: without it tierlm does what 0.9.7 did.
#pragma once

#include "json.hpp"

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>

namespace think_memo {

using json = nlohmann::json;

inline std::string strip(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

// What a reply is recognised by, as 32 hex digits (two 64-bit FNV-1a sums over: the message before it, its text,
// its tool calls' names and arguments). Text is compared without the whitespace at its ends, arguments as JSON
// values (key order and spacing don't count), since apps trim the one and rewrite the other.
inline std::string key(const json* before, const std::string& text, const json& calls) {
    uint64_t h1 = 1469598103934665603ull, h2 = 0x9e3779b97f4a7c15ull;
    auto add = [&](const std::string& s) {
        for (unsigned char c : s) { h1 = (h1 ^ c) * 1099511628211ull; h2 = (h2 ^ c) * 0x100000001b3ull + 0x632be59bd9b4e019ull; }
        h1 = (h1 ^ 0xff) * 1099511628211ull; h2 = (h2 ^ 0xfe) * 0x100000001b3ull + 1;      // (a separator no text holds)
    };
    if (before && before->is_object()) {
        add(before->value("role", std::string()));
        add(strip(before->contains("content") && (*before)["content"].is_string() ? (*before)["content"].get<std::string>() : std::string()));
    }
    add(strip(text));
    if (calls.is_array())
        for (const auto& c : calls) {
            if (!c.is_object()) continue;
            add(c.value("name", std::string()));
            // (through text and back: the same value prints the same way whichever kind of JSON object held it)
            const json args = c.contains("arguments") && c["arguments"].is_object() ? json::parse(c["arguments"].dump(), nullptr, false) : json::object();
            add(args.is_object() ? args.dump() : std::string("{}"));
        }
    char b[40];
    std::snprintf(b, sizeof b, "%016llx%016llx", (unsigned long long)h1, (unsigned long long)h2);
    return b;
}

class Memo {
public:
    void put(const std::string& k, const std::string& reasoning) {
        if (reasoning.empty() || reasoning.size() > kMaxOne) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(k);
        if (it != map_.end()) { bytes_ -= it->second.size(); it->second = reasoning; bytes_ += reasoning.size(); return; }
        map_.emplace(k, reasoning);
        order_.push_back(k);
        bytes_ += reasoning.size();
        while (order_.size() > kMaxReplies || bytes_ > kMaxBytes) {          // the oldest replies go first
            auto old = map_.find(order_.front());
            if (old != map_.end()) { bytes_ -= old->second.size(); map_.erase(old); }
            order_.pop_front();
        }
    }
    bool get(const std::string& k, std::string& reasoning) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(k);
        if (it == map_.end()) return false;
        reasoning = it->second;
        return true;
    }
    void clear() { std::lock_guard<std::mutex> lk(mu_); map_.clear(); order_.clear(); bytes_ = 0; }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return map_.size(); }

private:
    static constexpr size_t kMaxReplies = 2048, kMaxBytes = 16u << 20, kMaxOne = 1u << 20;
    mutable std::mutex mu_;
    std::unordered_map<std::string, std::string> map_;
    std::deque<std::string> order_;
    size_t bytes_ = 0;
};

// Puts the remembered reasoning back into the assistant messages that came without any (messages as tierlm-server
// normalizes them: reasoning an app did send is already in the text as <think>...</think>). Returns how many.
inline int recall(json& messages, const Memo& memo) {
    int n = 0;
    if (!messages.is_array()) return 0;
    for (size_t i = messages.size(); i-- > 1; ) {                // (last first: the message before is as the app sent it)
        json& m = messages[i];
        if (!m.is_object() || m.value("role", std::string()) != "assistant") continue;
        const std::string text = m.contains("content") && m["content"].is_string() ? m["content"].get<std::string>() : std::string();
        if (text.find("<think>") != std::string::npos || text.find("</think>") != std::string::npos) continue;
        std::string reasoning;
        if (!memo.get(key(&messages[i - 1], text, m.contains("tool_calls") ? m["tool_calls"] : json::array()), reasoning)) continue;
        m["content"] = "<think>\n" + reasoning + "\n</think>\n\n" + text;
        ++n;
    }
    return n;
}

}  // namespace think_memo
