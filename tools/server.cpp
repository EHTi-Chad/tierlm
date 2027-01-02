// tierlm-server: runs the engine behind a local web page with a live dashboard.
//
//   tierlm-server [model.gguf] [--port 8080] [--host 127.0.0.1] [-d auto|cpu|gpu|<device>] [-t threads] [-c context]
//                 [--web dir] [--models dir]
//   Without a model, the page opens a setup screen to choose the hardware and model.
//
// Endpoints
//   GET  /             the web page (web/index.html, re-read on every load so it can be edited live)
//   GET  /vendor/katex.min.js  the maths renderer the page uses (KaTeX, MIT licence, web/vendor)
//   GET  /api/info     model, device and memory details ({"loaded": false} before a model is loaded)
//   GET  /api/devices  GPUs and CPU the engine can use, with memory
//   GET  /api/models   .gguf files in the models folder (and its subfolders), and whether each is supported
//   POST /api/folder   {"folder": "D:\\models", "recursive": true}  sets the models folder (saved)
//   POST /api/pick-folder  opens a folder picker on this computer (Windows; local requests only)
//   POST /api/load     {"model": "sub/file.gguf", "device": "auto|cpu|<device>", "ctx": 4096, "threads": 4,
//                       "flash_attn": true, "kv_type": "f16|q8_0|q5_0|q4_0|f32", "batch": 256, "experts_used": 0, "seed": -1,
//                       "vram_limit_mb": 0, "split_mode": "auto|layers|experts"}
//   POST /api/unload   frees the model
//   POST /api/chat    {"messages":[{"role":"user","content":"..."}], "temperature":0.7, "top_p":0.9, "top_k":40,
//                     "min_p":0.05, "repeat_penalty":1.1, "repeat_last_n":64, "presence_penalty":0,
//                     "frequency_penalty":0, "max_tokens":-1}
//                     streams Server-Sent Events: one "prompt" event, a "token" event per token
//                     (with the experts picked in every layer), then "done"
//   POST /api/reset   clears the KV cache
//   GET  /api/activity the replies being written and just written, from every app and page (this computer only)
//   GET  /api/network  API and network settings, and the addresses other apps should use
//   POST /api/network  {"allow_network": true, "api_key": "..."}  (this computer only; saved)
//
// OpenAI-compatible API, for apps such as Open WebUI, Continue or anything built on the OpenAI SDK
// (base URL http://<this computer>:<port>/v1; see docs/API.md):
//   GET  /v1/models            the loaded model and every supported model in the models folder
//   POST /v1/chat/completions  chat, streamed or not, with tool calling; naming another model loads it first
//   POST /v1/messages          Anthropic's Messages API (Claude Code): the same chat, in its format (api_compat.h)
//   POST /v1/responses         OpenAI's Responses API (Codex): the same chat, in its format
//   POST /v1/embeddings        embeddings from the embedding model loaded next to the chat model (/api/embed)
#include "tmem.h"
#include "model.h"
#include "speculate.h"
#include "prompt_times.h"
#include "par_for.h"
#include "sampler.h"
#include "gguf_split.h"
#include "tokenizer.h"
#include "encoder.h"
#include "vision.h"
#include "gguf_read.h"
#include <list>
#include <map>
#include <set>
#include "httplib.h"
#include "json.hpp"
#include "agent.h"
#include "harmony.h"
#include "inkling.h"
#include "muse.h"
#include "measure_text.h"
#include "glm.h"
#include "qwen.h"
#include "mistral5.h"
#include "messages.h"
#include "fidelity.h"
#include "think_memo.h"
#include "gemma4.h"
#include "workspace.h"
#include "chats.h"
#include "prompt_cache.h"
#include "api_compat.h"
#include "download.h"
#include "linktest.h"

#include <climits>
#include <algorithm>
#include <functional>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "backends.h"
#include "card_mem.h"
#include <deque>
#include <csignal>
#include <exception>
#include <condition_variable>
#include <shared_mutex>
#ifdef _WIN32
#include <windows.h>
#include <shobjidl.h>
#include <shellapi.h>
#include <io.h>
#include <fcntl.h>
#else
#include <unistd.h>
#include <dlfcn.h>
#endif

#ifndef TIERLM_VERSION
#define TIERLM_VERSION "dev"
#endif

using namespace tierlm;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

namespace {

struct Args {
    std::string model, host = "127.0.0.1", device = "auto", web = "web", models = "models", settings = "tierlm-settings.json";
    std::string api_key;
    bool models_given = false, host_given = false, api_key_given = false;
    int port = 8080, threads = std::max(1, (int)std::thread::hardware_concurrency() / 2), ctx = 4096;
    // Console use: the model's load settings given as flags (the same names /api/load takes), whether to start
    // from the settings saved for this model, and whether to leave the page out (the API only).
    nlohmann::json load = nlohmann::json::object();
    bool saved = false, no_web = false, threads_given = false, ctx_given = false, device_given = false;
    int idle_eject = 0; bool idle_given = false;            // --idle-eject: minutes (0: never)
    bool detailed = false; std::string log_file;            // --detailed-log, --log-file
};

const char* kUsage =
    "usage: %s [model] [options]\n"
    "\n"
    "Without a model, open the page and choose one there. With a model (a .gguf file, or its name in the models\n"
    "folder as the page lists it), tierlm loads it at once with the options below and serves the API, so it can run\n"
    "from a console or a script with any front end connected to http://<host>:<port>/v1.\n"
    "\n"
    "Server\n"
    "  --port N              port to listen on (8080)\n"
    "  --host ADDRESS        address to listen on (127.0.0.1; 0.0.0.0: every device on your network)\n"
    "  --api-key KEY         other devices must send this key\n"
    "  --no-web              don't serve the chat page: the API only\n"
    "  --models DIR          the models folder        --settings FILE   the settings file\n"
    "  --web DIR             the folder with index.html\n"
    "  --idle-eject MIN      put the model away after MIN minutes with nothing to do, freeing its memory; the next\n"
    "                        request loads it again with the same settings (0: never, the default)\n"
    "\n"
    "Tracking down a problem\n"
    "  --detailed-log        more detail in the window: the engines' own lines, each request to tierlm, this PC\n"
    "  --log-file FILE       also save the window's text to FILE, as it comes (auto: a new file in the logs\n"
    "                        folder, named for the date and time)\n"
    "\n"
    "Model (with a model given)\n"
    "  --saved               start from the settings saved for this model (what the page last used, or what Find\n"
    "                        the fastest settings found); flags given here still win\n"
    "  -c, --ctx N           context length in tokens, per connection (4096)\n"
    "  -t, --threads N       CPU threads\n"
    "  -d, --device NAME     auto, cpu, gpu, or a device from tierlm-devices (CUDA0, ROCm0)\n"
    "  --experts MODE        where a MoE model's experts go when it doesn't fit in VRAM:\n"
    "                          auto      tierlm decides\n"
    "                          layers    whole layers in VRAM, the rest in RAM\n"
    "                          ram       experts in RAM, everything else in VRAM\n"
    "                          busiest   experts in RAM, the busiest ones in VRAM\n"
    "                          follow    experts in RAM, the VRAM ones following the conversation\n"
    "  --guesses N           speculative decoding: N guesses ahead (0: off), with the model's draft block, or\n"
    "                        for a MoE model without one and part of its experts in RAM, its VRAM experts\n"
    "  --lookup N            guess from the conversation's own text: N tokens (0: off, -1: automatic)\n"
    "  --kv BITS             context memory precision: 32, 16, 8, 5 or 4 (16)\n"
    "  --batch N             prompt tokens read at once\n"
    "  --connections N       replies written at once (1); each has its own context\n"
    "  --vram-limit MIB      use at most this much VRAM\n"
    "  --no-ssd              keep everything in RAM even when an SSD folder is set\n"
    "  --no-flash-attn       plain attention\n"
    "  --one-gpu             don't spread the model over several GPUs\n"
    "  --experts-used N      experts per token (the model's own number unless given)\n"
    "  --no-thinking         thinking off for models that can switch it off\n"
    "  --effort LEVEL        gpt-oss reasoning effort: low, medium or high\n";

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string gguf_string(const std::string& path, const char* key) {
    tierlm::gg::File* g = tierlm::gg::open(path);
    if (!g) return {};
    int64_t id = tierlm::gg::find_key(g, key);
    std::string v = id >= 0 && tierlm::gg::kv_type(g, id) == tierlm::gg::Str ? tierlm::gg::val_str(g, id) : "";
    tierlm::gg::close(g);
    return v;
}

// The name to show for a model: the file's own name for it, unless that's empty or a packing tool's stand-in
// (NVIDIA's Nemotron 3.5 Bolt GGUF says "Hf Packed 6226"; ukisai's Swift-Qwen4-35B-A3B says "Src", the name of the
// folder it was converted from), then the file name without .gguf or the split part.
std::string model_display_name(const std::string& name, const std::string& path) {
    static const std::regex stand_in(R"(^\s*(hf[ _-]*packed\b.*|hf|model|models|unnamed|untitled|src|source|out|output|merged|tmp|temp|checkpoint|final|export)\s*$)", std::regex::icase);
    if (!name.empty() && !std::regex_match(name, stand_in)) return name;
    std::string f = std::filesystem::u8path(path).filename().u8string();
    static const std::regex tail(R"((-\d{5}-of-\d{5})?\.gguf$)", std::regex::icase);
    f = std::regex_replace(f, tail, "");
    return f.empty() ? name : f;
}

// Chat formats. Each model family wraps a conversation in its own markers; the GGUF's chat template (and
// failing that, its vocabulary) says which one. Control tokens are matched when encoding with parse_special.
enum class ChatFmt { Tulu, ChatML, Llama3, Mistral, Mistral5, Harmony, DeepSeek, Kimi, Gemma, Gemma4, Inkling, Glm, Muse, Plain };

const char* chat_fmt_name(ChatFmt f) {
    switch (f) {
        case ChatFmt::Tulu: return "tulu"; case ChatFmt::ChatML: return "chatml";
        case ChatFmt::Llama3: return "llama3"; case ChatFmt::Mistral: return "mistral"; case ChatFmt::Mistral5: return "mistral5"; case ChatFmt::Harmony: return "harmony";
        case ChatFmt::DeepSeek: return "deepseek"; case ChatFmt::Kimi: return "kimi"; case ChatFmt::Gemma: return "gemma"; case ChatFmt::Gemma4: return "gemma4"; case ChatFmt::Inkling: return "inkling"; case ChatFmt::Glm: return "glm"; case ChatFmt::Muse: return "muse";
        default: return "plain";
    }
}

ChatFmt detect_chat(const Tokenizer& tok) {
    const std::string& t = tok.chat_template();
    auto has = [&](const char* s) { return t.find(s) != std::string::npos; };
    if (muse::is_muse(t)) return ChatFmt::Muse;                      // Muse Glimmer 1.5 (muse.h)
    if (has("<|channel|>")) return ChatFmt::Harmony;                 // gpt-oss (OpenAI's harmony format)
    if (has("<|message_user|>")) return ChatFmt::Inkling;            // Inkling 2 (inkling.h)
    if (glm::is_glm(t)) return ChatFmt::Glm;                         // GLM-4.5 to 4.7 (glm.h)
    if (has("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") || tok.find("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") >= 0) return ChatFmt::DeepSeek;   // <｜Assistant｜>
    if (has("<|im_middle|>") || tok.find("<|im_middle|>") >= 0) return ChatFmt::Kimi;
    if (has("<|turn>")) return ChatFmt::Gemma4;
    if (has("<start_of_turn>")) return ChatFmt::Gemma;
    if (has("<|im_start|>")) return ChatFmt::ChatML;
    if (has("<|start_header_id|>")) return ChatFmt::Llama3;
    if (has("<|user|>")) return ChatFmt::Tulu;
    if (mistral5::is_v15(t)) return ChatFmt::Mistral5;              // Mistral 5 (NemoChonk; mistral5.h)
    if (has("[INST]")) return ChatFmt::Mistral;
    if (tok.find("<|channel|>") >= 0 && tok.find("<|return|>") >= 0) return ChatFmt::Harmony;
    if (tok.find("<|message_user|>") >= 0 && tok.find("<|message_model|>") >= 0) return ChatFmt::Inkling;
    if (tok.find("[gMASK]") >= 0 && tok.find("<|observation|>") >= 0) return ChatFmt::Glm;
    if (tok.find("<|im_start|>") >= 0) return ChatFmt::ChatML;
    if (tok.find("<|turn>") >= 0 && tok.find("<turn|>") >= 0) return ChatFmt::Gemma4;
    if (tok.find("<start_of_turn>") >= 0) return ChatFmt::Gemma;
    if (tok.find("<|start_header_id|>") >= 0) return ChatFmt::Llama3;
    if (tok.find("<|user|>") >= 0) return ChatFmt::Tulu;
    if (tok.find("[INST]") >= 0 || tok.spm()) return ChatFmt::Mistral;
    return ChatFmt::Plain;
}

// think: what the assistant turn starts with in models that can think (Qwen3 and later, as their chat templates
// do): 1 "<think>\n" (the model reasons first; only for templates that start it), 0 "<think>\n\n</think>\n\n" (thinking
// off: the answer straight away), -1 nothing (the model decides, or can't think).
std::string format_chat(const json& messages, ChatFmt f, const Tokenizer& tok, int think = -1) {
    std::string s;
    switch (f) {
    case ChatFmt::Tulu: {                                 // OLMoE-Instruct / Tulu, and Zephyr (TinyLlama)
        const bool zephyr = tok.find("<|endoftext|>") < 0;      // Zephyr ends every turn with </s>
        const std::string end = zephyr ? "</s>" : "<|endoftext|>";
        s = zephyr ? (tok.bos() >= 0 ? "<s>" : "") : "<|endoftext|>";
        for (const auto& m : messages) {
            const std::string role = m.value("role", ""), c = m.value("content", "");
            if (role == "system")         s += "<|system|>\n" + c + (zephyr ? end : "") + "\n";
            else if (role == "user")      s += "<|user|>\n" + c + (zephyr ? end : "") + "\n";
            else if (role == "assistant") s += "<|assistant|>\n" + c + end + "\n";
        }
        return s + "<|assistant|>\n";
    }
    case ChatFmt::ChatML: {                               // Qwen, and many others
        // NVIDIA's Nemotron 3.5 writes ChatML with a few differences of its own: there is always a system turn (empty
        // when there's no system message), earlier replies start with an empty thinking block "<think></think>" (no
        // newlines), and thinking is on unless switched off, which is "<think></think>" too.
        const std::string& ct = tok.chat_template();
        const bool nemo = ct.find("truncate_history_thinking") != std::string::npos && ct.find("{reasoning effort") != std::string::npos;
        if (nemo) {
            if (messages.empty() || messages[0].value("role", std::string()) != "system") s += "<|im_start|>system\n<|im_end|>\n";
            for (const auto& m : messages) {
                const std::string role = m.value("role", std::string("user"));
                std::string c = m.value("content", std::string());
                if (role == "assistant") {
                    if (c.compare(0, 7, "<think>") != 0) c = "<think></think>" + agent::trim(c);
                    else c = agent::trim(c);
                }
                s += "<|im_start|>" + role + "\n" + c + "<|im_end|>\n";
            }
            return s + "<|im_start|>assistant\n" + (think == 0 ? "<think></think>" : "<think>\n");
        }
        for (const auto& m : messages) {
            const std::string role = m.value("role", std::string("user")), c = m.value("content", std::string());
            // With thinking off, earlier replies were written after an empty thinking block: show them the same way,
            // so the conversation reads exactly as the model saw it and the cache carries on through the last reply.
            const bool empty_think = think == 0 && role == "assistant" && c.compare(0, 7, "<think>") != 0;
            s += "<|im_start|>" + role + "\n" + (empty_think ? "<think>\n\n</think>\n\n" : "") + c + "<|im_end|>\n";
        }
        return s + "<|im_start|>assistant\n" + (think == 0 ? "<think>\n\n</think>\n\n" : think == 1 ? "<think>\n" : "");
    }
    case ChatFmt::DeepSeek: {                             // DeepSeek V3 / R1 / V3.1: <｜User｜>... <｜Assistant｜>...
        const std::string U = "<\xEF\xBD\x9CUser\xEF\xBD\x9C>", A = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
        const std::string bos = "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
        const std::string eos = "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
        const std::string& ct = tok.chat_template();
        const bool sw = ct.find("</think>") != std::string::npos && ct.find("thinking") != std::string::npos;   // V3.1, V4
        if (tok.find(bos) >= 0) s = bos;
        std::string sys;                                  // system prompts come first, joined
        for (const auto& m : messages) if (m.value("role", "") == "system") sys += (sys.empty() ? "" : "\n\n") + m.value("content", std::string());
        s += sys;
        for (const auto& m : messages) {
            const std::string role = m.value("role", "");
            std::string c = m.value("content", std::string());
            if (role == "user") s += U + c;
            else if (role == "assistant") {               // earlier answers without their reasoning, as the template does
                const size_t e = c.rfind("</think>");
                if (e != std::string::npos) c = c.substr(e + 8);
                s += A + (sw ? "</think>" : "") + c + eos;   // (V3.1 and V4: earlier answers after an empty thought)
            }
        }
        s += A;
        if (ct.find("<think>\\n") != std::string::npos && ct.find("thinking") == std::string::npos) return s + "<think>\n";   // R1: always thinks
        if (sw)                                                                                                          // V3.1, V4: a switch
            return s + (think == 1 ? "<think>" : "</think>");
        return s;
    }
    case ChatFmt::Kimi: {                                 // Kimi K2: <|im_user|>user<|im_middle|>...<|im_end|>
        const std::string& ct = tok.chat_template();
        const char* kimi_sys = "You are Kimi, an AI assistant created by Moonshot AI.";
        bool have_sys = false;
        for (const auto& m : messages) have_sys |= m.value("role", "") == "system";
        if (!have_sys && ct.find(kimi_sys) != std::string::npos) s += std::string("<|im_system|>system<|im_middle|>") + kimi_sys + "<|im_end|>";
        for (const auto& m : messages) {
            const std::string role = m.value("role", std::string("user")), c = m.value("content", std::string());
            if (role == "system") s += "<|im_system|>system<|im_middle|>" + c + "<|im_end|>";
            else if (role == "assistant") s += "<|im_assistant|>assistant<|im_middle|>" + c + "<|im_end|>";
            else s += "<|im_user|>user<|im_middle|>" + c + "<|im_end|>";
        }
        return s + "<|im_assistant|>assistant<|im_middle|>";
    }
    case ChatFmt::Gemma: {                                // Gemma 2 / 3: <start_of_turn>user ... <end_of_turn>; the reply's role is "model"
        // No system role: as Gemma's template, the system message goes at the start of the first user turn
        s = tok.bos() >= 0 ? "<bos>" : "";
        std::string sys;
        for (const auto& m : messages) {
            const std::string role = m.value("role", std::string("user")), c = m.value("content", std::string());
            if (role == "system") { sys += (sys.empty() ? "" : "\n\n") + c; continue; }
            const bool model = role == "assistant";
            s += std::string("<start_of_turn>") + (model ? "model" : "user") + "\n" + (!model && !sys.empty() ? sys + "\n\n" : "") + agent::trim(c) + "<end_of_turn>\n";
            if (!model) sys.clear();
        }
        if (!sys.empty()) s += "<start_of_turn>user\n" + sys + "<end_of_turn>\n";
        return s + "<start_of_turn>model\n";
    }
    case ChatFmt::Gemma4: {                               // Gemma 4 (gemma4.h)
        const bool empty_thought = tok.chat_template().empty() ||
                                   tok.chat_template().find("<|channel>thought\\n<channel|>") != std::string::npos;
        return gemma4::prompt(messages, think, empty_thought, tok.bos() >= 0);
    }
    case ChatFmt::Llama3:
        s = "<|begin_of_text|>";
        for (const auto& m : messages)
            s += "<|start_header_id|>" + m.value("role", std::string("user")) + "<|end_header_id|>\n\n" + m.value("content", std::string()) + "<|eot_id|>";
        return s + "<|start_header_id|>assistant<|end_header_id|>\n\n";
    case ChatFmt::Mistral: {                              // Llama 2 / Mistral: [INST] ... [/INST]
        const std::string bos = tok.bos() >= 0 ? "<s>" : "", eos = "</s>";
        std::string sys;
        s = bos;
        for (const auto& m : messages) {
            const std::string role = m.value("role", ""), c = m.value("content", "");
            if (role == "system") sys += c + "\n\n";
            else if (role == "user") { s += "[INST] " + sys + c + " [/INST]"; sys.clear(); }
            else if (role == "assistant") s += " " + c + eos;
        }
        return s;
    }
    default:
        for (const auto& m : messages) {
            const std::string role = m.value("role", "");
            s += (role == "assistant" ? "Assistant: " : role == "system" ? "System: " : "User: ") + m.value("content", std::string()) + "\n";
        }
        return s + "Assistant:";
    }
}

// A reply stuck in a loop: its last tokens are one block of p tokens (1 to 1,024) over and over, word for word, for
// at least 1,024 tokens and five rounds. Thinking and code repeat lines and numbers on purpose, but not like that; a
// model in this state (GLM-4.7-Flash with penalties it isn't made for) never comes out of it, and with no length
// limit it went on until stopped by hand.
static bool stuck_repeating(const std::vector<int32_t>& t) {
    const size_t n = t.size();
    for (size_t p = 1; p <= 1024; ++p) {
        const size_t need = std::max<size_t>(5 * p, 1024);     // (grows with p)
        if (need > n) break;
        size_t k = 0;
        while (k < need - p && t[n - 1 - k] == t[n - 1 - k - p]) ++k;
        if (k >= need - p) return true;
    }
    return false;
}

// The sampler (Sampling, sample(), distribution()) is in src/sampler.h.

// Length of the longest prefix of s that does not end inside a multi-byte UTF-8 character.
size_t utf8_complete(const std::string& s) {
    size_t i = s.size();
    for (int back = 0; i > 0 && back < 4; --i, ++back) {
        unsigned char c = (unsigned char)s[i - 1];
        if ((c & 0xC0) == 0x80) continue;                        // continuation byte: keep looking for the lead
        size_t need = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        return s.size() - (i - 1) >= need ? s.size() : i - 1;
    }
    return s.size();
}

std::string dump(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

namespace fs = std::filesystem;

// Settings kept between runs (models folder, per-model load settings), in a small JSON file.
json read_settings(const std::string& path) {
    json j = json::parse(read_file(path), nullptr, false);
    return j.is_object() ? j : json::object();
}
void write_settings(const std::string& path, const json& j) {
    static std::mutex one;                               // one save at a time (they share the temporary file)
    std::lock_guard<std::mutex> lk(one);
    const std::string tmp = path + ".tmp";
    { std::ofstream f(fs::u8path(tmp), std::ios::binary); if (!f) return; f << j.dump(2); }
    std::error_code ec;
    fs::rename(fs::u8path(tmp), fs::u8path(path), ec);
    if (ec) { fs::remove(fs::u8path(path), ec); fs::rename(fs::u8path(tmp), fs::u8path(path), ec); }
}

// The setup screen's settings are about to replace the ones saved for this model. It doesn't send the choices made in the chat's
// settings panel (/api/thinking), so those are carried over from what was saved, unless the new settings say otherwise.
void keep_chat_choices(json& saved, const json& settings, const std::string& id) {
    if (!settings.contains("models") || !settings["models"].contains(id) || !settings["models"][id].is_object()) return;
    const json& old = settings["models"][id];
    for (const char* k : {"thinking", "effort"})
        if (!saved.contains(k) && old.contains(k)) saved[k] = old[k];
}

std::string env(const char* k) { const char* v = std::getenv(k); return v ? v : ""; }

// How often each expert of a model has been picked (n_layer x n_expert counts), kept between runs in
// tierlm-usage/<hash of the model's path>.bin next to the settings file. Loading a mixture-of-experts model that
// doesn't fit in VRAM uses it to keep the busiest experts in VRAM ("hot experts"), so tierlm learns each model's
// habits from use. Nothing but the counts is stored.
std::string usage_file(const std::string& settings_path, const std::string& model_path) {
    std::error_code ec;
    const std::string key = fs::weakly_canonical(fs::u8path(model_path), ec).generic_u8string();
    uint64_t hsh = 1469598103934665603ull;                      // FNV-1a
    for (unsigned char ch : key) { hsh ^= ch; hsh *= 1099511628211ull; }
    char name[32];
    std::snprintf(name, sizeof name, "%016llx.bin", (unsigned long long)hsh);
    return (fs::u8path(settings_path).parent_path() / "tierlm-usage" / name).u8string();
}
bool read_usage(const std::string& path, int L, int E, std::vector<float>& out) {
    std::ifstream f(fs::u8path(path), std::ios::binary);
    char magic[4]; int32_t l = 0, e = 0;
    if (!f.read(magic, 4) || std::memcmp(magic, "TLMU", 4) != 0 || !f.read((char*)&l, 4) || !f.read((char*)&e, 4) || l != L || e != E) return false;
    out.assign((size_t)L * E, 0.0f);
    return (bool)f.read((char*)out.data(), (std::streamsize)(out.size() * sizeof(float)));
}
void write_usage(const std::string& path, int L, int E, const std::vector<float>& u) {
    std::error_code ec;
    fs::create_directories(fs::u8path(path).parent_path(), ec);
    std::ofstream f(fs::u8path(path), std::ios::binary);
    if (!f) return;
    const int32_t l = L, e = E;
    f.write("TLMU", 4); f.write((const char*)&l, 4); f.write((const char*)&e, 4);
    f.write((const char*)u.data(), (std::streamsize)(u.size() * sizeof(float)));
}

// Folders where other apps keep GGUF models, offered as one-click choices if they exist.
std::vector<std::string> known_model_folders() {
    std::vector<std::string> out;
#ifdef _WIN32
    const std::string home = env("USERPROFILE");
#else
    const std::string home = env("HOME");
#endif
    if (home.empty()) return out;
    for (const char* sub : { ".lmstudio/models", ".cache/lm-studio/models" }) {
        std::error_code ec;
        fs::path p = fs::u8path(home) / fs::u8path(sub);
        if (fs::is_directory(p, ec)) out.push_back(p.make_preferred().u8string());
    }
    return out;
}

// Problems worth telling the user about before they wonder why their GPU is missing.
json hardware_warnings(bool have_gpu) {
    json w = json::array();
    for (const auto& g : skipped_cuda_gpus())
        w.push_back({{"code", "cuda_skip"}, {"gpu", g.name}, {"cc", std::to_string(g.major) + "." + std::to_string(g.minor)},
                     {"message", g.name + " is a generation (compute capability " + std::to_string(g.major) + "." + std::to_string(g.minor) +
                                 ") that this tierlm's CUDA engine doesn't cover (it covers " + cuda_built_for() +
                                 " and newer), so it isn't used."}});
    if (!have_gpu)
        w.push_back({{"code", "no_gpu"}, {"message", "No graphics card was found that this version of tierlm can use. If this computer has one, update its driver; "
                                                     "tierlm-devices.exe shows more detail."}});
    return w;
}

#ifdef _WIN32
// Opens the Windows folder picker on this computer. Runs on its own thread with its own COM apartment.
std::string pick_folder_windows(const std::string& start, bool& cancelled) {
    std::string result;
    cancelled = true;
    std::thread t([&] {
        if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE))) return;
        // A tiny always-on-top owner window, so the picker opens in front of the browser.
        HWND owner = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW, L"STATIC", L"tierlm", WS_POPUP, 0, 0, 0, 0,
                                     nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
        if (owner) { ShowWindow(owner, SW_SHOW); SetForegroundWindow(owner); }
        IFileOpenDialog* dlg = nullptr;
        if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dlg)))) {
            DWORD flags = 0;
            dlg->GetOptions(&flags);
            dlg->SetOptions(flags | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
            dlg->SetTitle(L"Choose the folder that holds your GGUF models");
            if (!start.empty()) {
                std::wstring w = fs::u8path(start).wstring();
                IShellItem* item = nullptr;
                if (SUCCEEDED(SHCreateItemFromParsingName(w.c_str(), nullptr, IID_PPV_ARGS(&item)))) { dlg->SetFolder(item); item->Release(); }
            }
            if (SUCCEEDED(dlg->Show(owner))) {
                IShellItem* item = nullptr;
                if (SUCCEEDED(dlg->GetResult(&item))) {
                    PWSTR p = nullptr;
                    if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &p))) {
                        result = fs::path(p).u8string();
                        cancelled = false;
                        CoTaskMemFree(p);
                    }
                    item->Release();
                }
            }
            dlg->Release();
        }
        if (owner) DestroyWindow(owner);
        CoUninitialize();
    });
    t.join();
    return result;
}
#endif


// The loaded model and everything that belongs to it.
// ---- several replies at once (Connections > 1) ----
// Each reply runs on its own thread, as with one, but asks the batcher for its steps: the batcher waits a moment for
// every running reply to ask, then computes all of them in one model step (Model::eval_seqs), so the weights are read
// once for all of them. A long prompt is fed in pieces of 256 tokens, so it doesn't hold up the others' words.
struct Batcher {
    std::mutex m;
    std::condition_variable cv, done_cv;
    struct Req { int seq; std::vector<int32_t> ids; bool want_routing; std::vector<float> logits; std::vector<int32_t> routing; bool done = false; std::string err; bool first = false; };   // first: a prompt's start
    std::vector<Req*> pending;
    std::vector<std::vector<float>> spare;   // word scores the replies are done with, for the next steps'
    void give(std::vector<float>&& v) { std::lock_guard<std::mutex> lk(m); if (spare.size() < 64) spare.push_back(std::move(v)); }
    int active = 0;                      // replies running now (each asks for one step at a time)
    int coming = 0;                      // requests whose prompt is being made: they ask soon
    // While nobody is writing yet, a prompt waits this many ms for others sent with it, and up to 30 for one already being made, so they are read in
    // one step (the first would start alone and the second wait for it). TIERLM_GATHER_MS=5: on (off by default: barely tested)
    const int gather_ms = env("TIERLM_GATHER_MS").empty() ? 0 : std::max(0, std::atoi(env("TIERLM_GATHER_MS").c_str()));
    struct Coming {
        Batcher* b = nullptr;
        explicit Coming(Batcher* b_) : b(b_) { if (b) { std::lock_guard<std::mutex> lk(b->m); ++b->coming; } }
        void here() { if (b) { --b->coming; b = nullptr; } }          // (with b->m held)
        ~Coming() { if (!b) return; { std::lock_guard<std::mutex> lk(b->m); --b->coming; } b->cv.notify_all(); }
    };
    // Held around every model step the batcher runs, and by a reply that has the model to itself and guesses
    // ahead (its steps call the model directly, on conversation 0, and must not interleave with shared steps)
    std::mutex run;
    bool stop = false;
    Model* model = nullptr;
    const int* threads = nullptr;        // (the engine's setting, which Find the fastest settings changes)
    std::thread th;
    const bool log = !env("TIERLM_BATCH_LOG").empty();
    int st_steps = 0, st_reqs = 0;
    double st_ms = 0;
    std::chrono::steady_clock::time_point st_t0 = std::chrono::steady_clock::now();
    void start(Model* m_, const int* threads_) {
        model = m_; threads = threads_; stop = false; active = 0; pending.clear();
        th = std::thread([this] { loop(); });
    }
    void finish() {
        { std::lock_guard<std::mutex> lk(m); stop = true; }
        cv.notify_all();
        if (th.joinable()) th.join();
        model = nullptr;
    }
    ~Batcher() { finish(); }
    std::vector<float> eval(int seq, const std::vector<int32_t>& ids, std::vector<int32_t>* routing) {
        if (routing) routing->clear();
        std::vector<float> lg;
        for (size_t at = 0; at < ids.size();) {
            const size_t n = std::min<size_t>(256, ids.size() - at);
            Req r{seq, std::vector<int32_t>(ids.begin() + at, ids.begin() + at + n), routing != nullptr};
            r.first = at == 0 && ids.size() > 1;
            {
                std::unique_lock<std::mutex> lk(m);
                pending.push_back(&r);
                cv.notify_all();
                done_cv.wait(lk, [&] { return r.done; });
            }
            if (!r.err.empty()) throw std::runtime_error(r.err);
            if (routing) routing->insert(routing->end(), r.routing.begin(), r.routing.end());
            lg.swap(r.logits);
            at += n;
        }
        return lg;
    }
    void loop() {
        for (;;) {
            std::vector<Req*> batch;
            std::vector<std::vector<float>> old;
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return stop || !pending.empty(); });
                if (stop) {
                    for (Req* r : pending) { r->err = "the model was unloaded"; r->done = true; }
                    pending.clear();
                    done_cv.notify_all();
                    return;
                }
                // Wait for the other running replies to ask too: between steps they only pick their next word and
                // send it, well under a millisecond. Going without them made the replies take turns (one step each,
                // one after the other) instead of sharing steps, so 2 at once were no faster than 1. The time limit is
                // only for a reply held up by something else (a slow connection), so it can't stall the others long.
                const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(30);
                while ((int)pending.size() < active && !stop)
                    if (cv.wait_until(lk, until) == std::cv_status::timeout) break;
                auto starting = [&] { return !stop && (int)pending.size() >= active && std::all_of(pending.begin(), pending.end(), [](const Req* r) { return r->first; }); };
                if (gather_ms > 0 && starting()) {
                    const auto t0 = std::chrono::steady_clock::now(), soon = t0 + std::chrono::milliseconds(gather_ms), late = t0 + std::chrono::milliseconds(30);
                    while (!stop && std::chrono::steady_clock::now() < (coming > 0 || (int)pending.size() < active ? late : soon))
                        cv.wait_until(lk, coming > 0 || (int)pending.size() < active ? late : soon);
                }
                batch.swap(pending);
                old.swap(spare);
            }
            // Always in conversation order: a step then looks the same as the last one when the same replies are
            // running, so the GPU can replay it (CUDA graphs need identical steps; with the order flipping between
            // steps they never kick in, and 2 replies ran at 123 tok/s in all where the engine does 262).
            std::sort(batch.begin(), batch.end(), [](const Req* x, const Req* y) { return x->seq < y->seq; });
            std::vector<Model::SeqInput> in;
            int n_tok = 0;
            for (Req* r : batch) { in.push_back({r->seq, r->ids}); n_tok += (int)r->ids.size(); }
            std::string err;
            std::vector<std::vector<float>> out;
            std::vector<int32_t> routing;
            // As with a single reply, skip gathering every layer's expert picks when nobody needs them.
            const bool routes = n_tok <= model->batch() &&
                std::any_of(batch.begin(), batch.end(), [](const Req* r) { return r->want_routing; });
            const auto c0 = std::chrono::steady_clock::now();
            try { std::lock_guard<std::mutex> rl(run); out = model->eval_seqs(in, *threads, routes ? &routing : nullptr, &old); }
            catch (const std::exception& e) { err = e.what(); }
            if (log) {                           // TIERLM_BATCH_LOG=1: how well the steps are shared, every 2 s
                const auto now = std::chrono::steady_clock::now();
                st_steps++; st_reqs += (int)batch.size(); st_ms += std::chrono::duration<double, std::milli>(now - c0).count();
                if (now - st_t0 > std::chrono::seconds(2)) {
                    const double wall = std::chrono::duration<double, std::milli>(now - st_t0).count();
                    std::fprintf(stderr, "batcher: %d steps, %.2f replies each, %.1f ms computing per step, %.0f%% of the time computing\n",
                                 st_steps, (double)st_reqs / st_steps, st_ms / st_steps, 100.0 * st_ms / wall);
                    st_steps = st_reqs = 0; st_ms = 0; st_t0 = now;
                }
            }
            {
                std::lock_guard<std::mutex> lk(m);
                const auto& hp = model->hparams();
                const size_t per = hp.is_moe() ? (size_t)hp.n_layer * hp.n_expert_used : 0;
                size_t t0 = 0;
                for (size_t i = 0; i < batch.size(); ++i) {
                    Req* r = batch[i];
                    if (!err.empty()) r->err = err;
                    else {
                        r->logits = std::move(out[i]);
                        if (routes && r->want_routing && per) r->routing.assign(routing.begin() + t0 * per, routing.begin() + (t0 + r->ids.size()) * per);
                    }
                    t0 += r->ids.size();
                    r->done = true;
                }
            }
            done_cv.notify_all();
        }
    }
};

// FNV-1a: a quick 64-bit fingerprint (images: the same image sent again is recognised).
uint64_t fnv1a(const std::string& s, uint64_t h = 1469598103934665603ULL) {
    for (unsigned char ch : s) { h ^= ch; h *= 1099511628211ULL; }
    return h;
}

// What a reply holds while it runs: the engine lock (shared when several replies run at once, so they don't block
// each other but a model load waits for all of them) and, then, one of the connections. Released when it ends.
// When the engine was last used (a reply or a load started or ended), in steady-clock seconds: a model with nothing
// to do for the minutes set is put away (see "Put away when idle").
std::atomic<long long> g_last_use{0};
void touch_use() { g_last_use = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Hold {
    std::shared_timed_mutex* m = nullptr;
    bool shared = false;
    std::atomic<int>* free = nullptr;
    void release() {
        if (m) { if (shared) m->unlock_shared(); else m->unlock(); m = nullptr; touch_use(); }
        if (free) { ++*free; free = nullptr; }
    }
    ~Hold() { release(); }
};

struct Engine {
    // Several replies at once: one slot per connection (a conversation of the model, Model::eval_seqs), with the
    // tokens in its part of the cache. Empty: one reply at a time, as before.
    struct Slot { std::vector<int32_t> cached; bool busy = false; std::mt19937 rng{std::random_device{}()}; };
    std::vector<Slot> slots;
    std::mutex slots_mu;
    std::atomic<int> free_slots{0};
    int ctx_per = 0;                    // context of each connection (the cache holds ctx_per x connections)
    Batcher batch;
    std::mutex usage_mu;                // expert usage is learned from every reply, which may run at once
    std::unique_ptr<Speculator> spec;   // speculative decoding with the model's MTP draft block, when turned on
    int draft_max = 0;                  // most tokens the draft block guesses per check (0: 2 for MoE models, 3 for dense)
    float draft_p_min = 0.0f;           // stop guessing once the draft block is less sure than this (0: always guess draft_max)
    // The engine writes the replies (always); are guesses checked on the card?
    bool v2 = false, dev_accept = false;
    bool draft_cost = true;              // guesses a check picked by what each costs (Speculator::set_cost_mode)
    // Prompt lookup (guesses copied from earlier in the conversation): most tokens guessed per check; -1 chooses
    // for the model and how it's placed, 0 turns it off. `look` does it alone when the draft block is off.
    int lookup = -1;
    std::unique_ptr<Speculator> look;
    // The last prompt encoded, its tokens and where its added tokens end (Tokenizer::encode_from). An app sends the
    // whole conversation each turn and it grows at the end, so the next prompt's tokens are these up to the last
    // added token well before the first change, and only the rest is encoded (a 100K-token conversation took about
    // 0.1 s a turn to encode on a 2.1 GHz Xeon). Cleared when a model loads.
    struct PromptToks { std::mutex mu; std::string text; std::vector<int32_t> ids; std::vector<std::pair<size_t, size_t>> marks; } prompt_toks;
    std::vector<int32_t> encode_prompt(const Tokenizer& tk, const std::string& text) {
        std::lock_guard<std::mutex> lk(prompt_toks.mu);
        PromptToks& c = prompt_toks;
        size_t same = 0;                                          // bytes the two prompts start with alike
        const size_t most = std::min(c.text.size(), text.size());
        while (same < most && c.text[same] == text[same]) ++same;
        // the last mark whose added token can't reach a changed byte: a match starting before it reads at most
        // added_max_len() bytes, so those are the same; after it, encoding starts afresh just as encode() would
        size_t m = c.marks.size();
        while (m > 0 && c.marks[m - 1].first + tk.added_max_len() > same) --m;
        const size_t from = m ? c.marks[m - 1].first : 0, keep = m ? c.marks[m - 1].second : 0;
        std::vector<std::pair<size_t, size_t>> more;
        std::vector<int32_t> rest = tk.encode_from(text, true, from, &more);
        c.ids.resize(keep);
        c.ids.insert(c.ids.end(), rest.begin(), rest.end());
        c.marks.resize(m);
        for (const auto& [at, n] : more) c.marks.push_back({at, keep + n});
        c.text = text;
        return c.ids;
    }
    std::unique_ptr<Model> model;
    // The loaded model's recommended sampling (describe_model's "sampling": only what its file gives), for apps that
    // don't send their own values.
    json rec_sampling = json::object();
    std::unique_ptr<Vision> vision;     // the model's eyes (Qwen3.5 / 3.6 with an mmproj file next to it)
    std::string vision_file;
    // Most image words per image (bigger images are scaled down; reading time grows faster than this). The page's
    // "Image detail" sends 512, 1024 or 2048 with each request; 0 (automatic): 2048.
    int image_tokens_for(int asked) const {
        if (asked > 0) return std::max(64, std::min(asked, 16384));
        return 2048;
    }
    // The image words of an image: (find or encode, then register with the model) its first id and size.
    struct Pic { int32_t first = 0; int n = 0; };
    Pic image(const std::string& bytes, int, int asked_tokens) {
        const int image_tokens = image_tokens_for(asked_tokens);
        if (!vision) throw std::runtime_error("this model can't read images: load Qwen3.5 / 3.6 with its mmproj (vision) file in the same folder (or a shared one: see the FAQ)");
        const uint64_t key = fnv1a(bytes, (uint64_t)image_tokens * 1000003ULL);
        int w = 0, h = 0;
        if (!image_size((const uint8_t*)bytes.data(), bytes.size(), &w, &h)) throw std::runtime_error("an image isn't in a format tierlm reads (PNG, JPEG, BMP, GIF)");
        const int n = vision->tokens_for(w, h, image_tokens);
        if (const int32_t f = model->find_image(key); f >= 0) return {f, n};
        const auto t0 = std::chrono::steady_clock::now();
        const Vision::Prepared p = vision->prepare(decode_image((const uint8_t*)bytes.data(), bytes.size()), image_tokens);
        std::vector<float> words = vision->encode(p);
        const int32_t first = model->add_image(key, std::move(words), p.gh / vision->merge(), p.gw / vision->merge());
        std::fprintf(stderr, "image: %dx%d -> %dx%d, %d image words, read in %.2f s\n", w, h, p.width, p.height, p.tokens(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return {first, p.tokens()};
    }
    Tokenizer tok;
    ChatFmt chat = ChatFmt::Plain;
    agent::ToolFmt tool_fmt = agent::ToolFmt::Hermes;   // how this model writes tool calls
    // Thinking (reasoning before the answer). think_switch: the model's chat template can turn it off (Qwen3 and
    // later: "enable_thinking"); think_starts: its template opens the <think> block itself, so the model's reply
    // begins inside it. thinking: on or off for this model (saved with its settings; a request can choose too).
    // gpt-oss always reasons; effort sets how much ("low", "medium", "high").
    bool think_switch = false, think_starts = false, thinking = true;
    // Qwen3.5 / 3.6 / 3.8: the conversation as their templates write it (qwen.h); qwen_effort: with Qwen3.8's effort lines
    bool qwen_family = false, qwen_effort = false;
    // Qwen4 (Qwen4-35B-A3B): its own layout (qwen.h, prompt4), with a reasoning effort of off, low, high or xhigh
    bool qwen4 = false;
    std::vector<std::string> specials;   // special tokens read as plain text in a message (literal_specials)
    glm::Layout glm_layout = glm::Layout::v47;         // (GLM: which of its two layouts the template writes)
    std::string effort = "medium";
    std::string identity;                                // harmony models: the model identity line of their template
    std::vector<int32_t> cached;      // the tokens currently in the KV cache
    // Other conversations, saved to RAM when a request for a different one needed the cache, so they come back
    // without being read again. A coding agent's side requests (opencode titling a session, say) would otherwise
    // throw away its long instructions each time. Most recently used first.
    struct SavedConv {
        std::vector<int32_t> tokens;
        Model::Snapshot snap;
        bool has_spec = false;
        Speculator::State spec;
    };
    std::list<SavedConv> saved;
    // Openings saved on the drive (see prompt_cache.h): the folder, its size limit (0: off), the shortest opening
    // worth saving, and the line that says which model and settings a saved state belongs to (made at load).
    std::filesystem::path pc_dir;
    uint64_t pc_limit = 0;
    size_t pc_min = 1024;
    std::string pc_identity;
    std::shared_ptr<std::atomic<bool>> pc_writing = std::make_shared<std::atomic<bool>>(false);
    size_t saved_bytes() const { size_t n = 0; for (const auto& c : saved) n += c.snap.bytes; return n; }
    // Room for saved conversations: up to 4 GB, and never more than a quarter of the RAM that is free now.
    size_t saved_budget() const {
        size_t budget = (size_t)4 << 30;
        if (Device* cpu = tmem::dev_by_type(DevType::Cpu)) {
            size_t free = 0, total = 0;
            tmem::dev_memory(cpu, &free, &total);
            if (free > 0) budget = std::min(budget, free / 4 + saved_bytes());
        }
        return budget;
    }
    // Saves the conversation in the cache (when it's long enough to be worth it), replacing saved ones it extends.
    void save_current() {
        if (!model || cached.size() < 256 || model->n_past() != (int)cached.size()) return;
        for (auto it = saved.begin(); it != saved.end();) {
            const bool prefix = it->tokens.size() <= cached.size() && std::equal(it->tokens.begin(), it->tokens.end(), cached.begin());
            it = prefix ? saved.erase(it) : std::next(it);
        }
        SavedConv c;
        c.tokens = cached;
        c.snap = model->save();
        if (spec) { c.has_spec = true; c.spec = spec->state(); }
        saved.push_front(std::move(c));
        const size_t budget = saved_budget();
        while (saved.size() > 8 || (saved.size() > 1 && saved_bytes() > budget)) saved.pop_back();
        if (saved.size() == 1 && saved_bytes() > budget) saved.clear();
        std::fprintf(stderr, "cache: saved a %zu-token conversation to RAM (%.0f MB; %zu kept)\n", cached.size(),
                     saved.empty() ? 0.0 : saved.front().snap.bytes / 1048576.0, saved.size());
    }

    // How many tokens prompt lookup guesses at most. Checking guesses costs memory for the undo copies (hybrid
    // models keep one copy of their running memory per guess) and, with experts in RAM, reading more experts:
    // each guessed token picks its own. So shorter there, longer when everything is in VRAM.
    int lookup_len() const {
        if (!model || lookup == 0) return 0;
        if (lookup > 0) return std::min(lookup, 16);
        if (model->hparams().is_moe() && model->placement().split()) return 4;
        if (model->hparams().hybrid) return 6;
        return 8;
    }
    // The speculator replies use: the draft block's (which also does prompt lookup), or prompt lookup alone.
    Speculator* active_spec() { return spec ? spec.get() : look.get(); }
    // Guessing d tokens per check: with the draft block when the model has one loaded, else with the model itself
    // cut down to its experts in VRAM (experts split between VRAM and RAM, no draft block). Null: neither.
    std::unique_ptr<Speculator> make_spec(int d) {
        if (!model || d <= 0) return nullptr;
        auto sp = std::make_unique<Speculator>(*model, d, draft_p_min);
        sp->set_device_accept(dev_accept);   // (the new engine's "check guesses on the card"; off: the host's accept, as before)
        sp->set_cost_mode(draft_cost);
        // With a draft block: d guesses a check, or up to 8 when the block is sure of that many and they pay for what
        // they add to the check (Speculator::set_adaptive). TIERLM_DRAFT_ADAPT=N: up to N (0: always d). Measured on
        // an RTX 5090 (0.9.5), Qwen3.8 Flash-Next UD-IQ3_XXS at 256K, 500-token code replies, 4 a load: always 3
        // guesses 105.6 tok/s, up to 8 116.2 (three loads: 120.6, 107.9 as it took a few replies to go to 8, 120.2);
        // Qwen3.8-27B Q6_K 78.6 and 79.6. (Before 0.9.4 it gained nothing: a check of a few more tokens cost about
        // what those tokens cost anyway.)
        // A DFlash drafter (0.9.11): the same, up to its block's guesses (7 for Qwen4's).
        if (model->has_mtp() || model->has_dflash()) {
            const char* e = std::getenv("TIERLM_DRAFT_ADAPT");
            const int most = e ? std::atoi(e) : 8;
            sp->set_adaptive(most >= 1, most >= 2 ? most : 8);
            return sp;
        }
        sp->set_self_draft(true);
        return sp->self_draft_ok() ? std::move(sp) : nullptr;
    }
    bool can_guess() const {
        if (!model) return false;
        if (model->has_mtp() || model->has_dflash()) return true;
        Speculator sp(*model, 1);
        return sp.self_draft_ok();
    }
    // Call after `spec` or `lookup` changes.
    void spec_changed() {
        const int L = lookup_len();
        if (spec) spec->set_lookup(L);
        look.reset();
        if (!spec && L > 0 && model) { look = std::make_unique<Speculator>(*model, 0); look->set_lookup(L); look->set_device_accept(dev_accept); }
        // Guessing with the model cut down to its VRAM experts (no draft block; experts split between VRAM and RAM).
        // TIERLM_SELF_DRAFT=N: N guesses per check (experimental).
        if (!spec && model) {
            const char* e = std::getenv("TIERLM_SELF_DRAFT");
            const int n = e ? std::atoi(e) : 0;
            if (n > 0) {
                auto sd = std::make_unique<Speculator>(*model, n);
                sd->set_self_draft(true);
                if (sd->self_draft_ok()) { sd->set_lookup(L); sd->set_device_accept(dev_accept); look = std::move(sd); }
            }
        }
    }
    std::string path, name;
    int threads = 1, seed = -1;
    double load_s = 0;
    std::mt19937 rng{std::random_device{}()};
    // Expert usage of the loaded model (n_layer x n_expert pick counts), learned from every prompt and reply.
    std::vector<float> usage;
    double hot_share = 0;                // share of the learned expert use that the VRAM experts cover
    std::string usage_path;
    bool usage_dirty = false;
    Clock::time_point usage_saved;
    int hot_E = 0, hot_L = 0;
    std::vector<uint8_t> in_vram;        // [layer * E + expert]: in VRAM (hot experts or a whole layer), for the share below
    long long picks = 0, picks_vram = 0; // the router's picks since the last reply line, and how many VRAM served
    // The last reply's data movement, for Model info (0.9.7): experts moved into VRAM, bytes both ways, time, and the
    // share of the expert work VRAM did (-1: not known)
    long long last_moves = 0; double last_move_bytes = 0, last_move_ms = 0; int last_vram_pct = -1;
    // Off while Find the fastest settings measures: its test questions must not teach the busiest-experts set, or
    // that set fits the test unusually well and wins against settings that serve real chats better.
    bool learn = true;
    void add_usage(const std::vector<int32_t>& routing, int K) {
        std::lock_guard<std::mutex> lk(usage_mu);
        if (usage.empty() || K <= 0) return;
        for (size_t i = 0; i < routing.size(); ++i) {
            const size_t l = (i / K) % hot_L;
            if (routing[i] >= 0 && routing[i] < hot_E) {
                if (learn) usage[l * hot_E + routing[i]] += 1.0f;
                if (!in_vram.empty()) { ++picks; picks_vram += in_vram[l * hot_E + routing[i]]; }
            }
        }
        // the loop layers' later passes (Inkling 2), which the routing above doesn't hold (see Model::extra_picks_)
        if (model) {
            const std::vector<float> extra = model->take_extra_counts();
            if (extra.size() == usage.size())
                for (size_t i = 0; i < extra.size(); ++i) {
                    if (extra[i] <= 0) continue;
                    if (learn) usage[i] += extra[i];
                    if (!in_vram.empty()) { picks += (long long)extra[i]; picks_vram += in_vram[i] ? (long long)extra[i] : 0; }
                }
        }
        if (learn) usage_dirty = true;
    }
    void save_usage(bool force = false) {
        std::lock_guard<std::mutex> lk(usage_mu);
        if (!usage_dirty || usage_path.empty() || (!force && since(usage_saved) < 10.0)) return;
        // Older habits fade: once the counts get large, halve them, so recent use weighs more.
        double tot = 0; for (float v : usage) tot += v;
        if (tot > 4e6) for (float& v : usage) v *= 0.5f;
        write_usage(usage_path, hot_L, hot_E, usage);
        usage_dirty = false;
        usage_saved = Clock::now();
    }
};

static std::string threads_text(int n) { return std::to_string(n) + (n == 1 ? " CPU thread" : " CPU threads"); }

// Header-only look at a GGUF file: what it is, how big, and whether tierlm can run it. header_only: the file is just
// the first megabytes of a model's first file (Get models), so its other parts aren't looked for.
// A model file's quantization as people name it: from the file name when it says (it's the more exact name:
// "UD-Q4_K_XL", "Q4_K_M", "MXFP4"), else from the GGUF's general.file_type ("Q4_K_M"); empty when neither says.
std::string model_quant(const std::string& path) {
    const std::string file = fs::u8path(path).stem().u8string();
    static const std::regex q(R"((?:^|[-_.])((?:UD-)?(?:I?Q[1-8](?:_[0-9A-Z]+)*|MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32)))", std::regex::icase);
    std::string best;
    for (auto it = std::sregex_iterator(file.begin(), file.end(), q); it != std::sregex_iterator(); ++it) best = (*it)[1];   // the last one
    if (!best.empty()) { for (char& c : best) c = (char)std::toupper((unsigned char)c); return best; }
    tierlm::gg::File* g = tierlm::gg::open(path, nullptr, /*cut_ok=*/true);
    if (!g) return "";
    std::string out;
    const int64_t id = tierlm::gg::find_key(g, "general.file_type");
    if (id >= 0 && tierlm::gg::kv_type(g, id) == tierlm::gg::U32) {
        // llama.cpp's file type numbers, which GGUF writers use for this key
        static const std::map<uint32_t, const char*> names = {
            {0, "F32"}, {1, "F16"}, {2, "Q4_0"}, {3, "Q4_1"}, {7, "Q8_0"}, {8, "Q5_0"}, {9, "Q5_1"}, {10, "Q2_K"},
            {11, "Q3_K_S"}, {12, "Q3_K_M"}, {13, "Q3_K_L"}, {14, "Q4_K_S"}, {15, "Q4_K_M"}, {16, "Q5_K_S"}, {17, "Q5_K_M"},
            {18, "Q6_K"}, {19, "IQ2_XXS"}, {20, "IQ2_XS"}, {21, "Q2_K_S"}, {22, "IQ3_XS"}, {23, "IQ3_XXS"}, {24, "IQ1_S"},
            {25, "IQ4_NL"}, {26, "IQ3_S"}, {27, "IQ3_M"}, {28, "IQ2_S"}, {29, "IQ2_M"}, {30, "IQ4_XS"}, {31, "IQ1_M"},
            {32, "BF16"}, {36, "TQ1_0"}, {37, "TQ2_0"}, {38, "MXFP4"}};
        const auto f = names.find(tierlm::gg::val_u32(g, id));
        if (f != names.end()) out = f->second;
    }
    tierlm::gg::close(g);
    return out;
}

json describe_model(const std::string& path, bool header_only = false) {
    json j = {{"file", std::filesystem::u8path(path).filename().u8string()}, {"supported", false}};
    std::error_code ec;
    j["bytes"] = (uint64_t)std::filesystem::file_size(std::filesystem::u8path(path), ec);
    // A model split over several files: count every part's size, and make sure they're all there.
    SplitInfo split;
    if (!header_only) try { split = gguf_split_info(path); } catch (const std::exception& e) { j["reason"] = e.what(); return j; }
    if (split.count > 1) {
        uint64_t total = 0;
        for (const auto& p : split.paths) { std::error_code e2; auto n = std::filesystem::file_size(std::filesystem::u8path(p), e2); if (!e2) total += n; }
        j["bytes"] = total;
        j["parts"] = split.count;
        if (!split.missing.empty()) {
            j["reason"] = "part of the model is missing: " + split.missing + " should be in the same folder";
            return j;
        }
    }
    tierlm::gg::File* g = tierlm::gg::open(path, nullptr, /*cut_ok=*/header_only);
    if (!g) { j["reason"] = "not a readable GGUF file"; return j; }
    auto str = [&](const std::string& k) -> std::string {
        int64_t id = tierlm::gg::find_key(g, k.c_str());
        return id >= 0 && tierlm::gg::kv_type(g, id) == tierlm::gg::Str ? tierlm::gg::val_str(g, id) : "";
    };
    // (a key that holds a number per layer, as Nemotron's do: the largest; nonzero: how many layers have one)
    auto u32 = [&](const std::string& k, int64_t* nonzero = nullptr) -> int64_t {
        int64_t id = tierlm::gg::find_key(g, k.c_str());
        if (id >= 0 && tierlm::gg::kv_type(g, id) == tierlm::gg::Arr &&
            (tierlm::gg::arr_type(g, id) == tierlm::gg::I32 || tierlm::gg::arr_type(g, id) == tierlm::gg::U32)) {
            int64_t mx = 0, nz = 0;
            const int32_t* d = (const int32_t*)tierlm::gg::arr_data(g, id);
            for (size_t i = 0; i < tierlm::gg::arr_len(g, id); ++i) { mx = std::max<int64_t>(mx, d[i]); nz += d[i] != 0; }
            if (nonzero) *nonzero = nz;
            return mx;
        }
        return id >= 0 && tierlm::gg::kv_type(g, id) == tierlm::gg::U32 ? (int64_t)tierlm::gg::val_u32(g, id) : 0;
    };
    const std::string arch = str("general.architecture");
    j["arch"] = arch;
    j["name"] = model_display_name(str("general.name"), path);
    const int64_t layers = u32(arch + ".block_count") - u32(arch + ".nextn_predict_layers"), embd = u32(arch + ".embedding_length");
    const int64_t heads = u32(arch + ".attention.head_count"), kv_heads = u32(arch + ".attention.head_count_kv");
    j["layers"] = layers;
    j["embd"] = embd;                                    // (the width: which vision file fits it, vision_file_for)
    // (Inkling 2's earlier layout counts a loop layer once for every pass over it; the model has fewer, and the learned
    // expert usage is kept per real layer: with the visits' count it never matched, so the busiest experts were never
    // put in VRAM. The context estimates below go by visits, as each pass keeps its own cache.)
    if (const int64_t passes = u32(arch + ".num_loops"); arch == "inkling2" && passes > 1)
        j["layers"] = layers - (passes - 1) * (u32(arch + ".loop.core_end") - u32(arch + ".loop.core_start"));
    if (const int64_t passes = u32(arch + ".loop.count"); arch == "sensenova_loop" && passes > 1)   // (the same layout)
        j["layers"] = layers - (passes - 1) * (u32(arch + ".loop.end") - u32(arch + ".loop.start"));
    // A looped model (some layers run several times a token): it can guess ahead with one pass of its loop
    if (std::max(u32(arch + ".num_loops"), u32(arch + ".loop.count")) > 1) j["looped"] = true;
    j["experts"] = u32(arch + ".expert_count");
    if (!Model::takes_connections(arch)) j["one_at_a_time"] = true;      // (Connections above 1: loaded with one, other requests wait their turn)
    j["experts_used"] = u32(arch + ".expert_used_count");
    j["ctx_train"] = u32(arch + ".context_length");
    // The sampling its makers recommend, when the file has it (general.sampling.*, as llama.cpp's converter writes
    // from the model's generation_config.json): the chat's settings start from these. Only the values the file gives.
    {
        json rec = json::object();
        auto num = [&](const char* k, const char* name) {
            const int64_t id = tierlm::gg::find_key(g, k);
            if (id < 0) return;
            const auto t = tierlm::gg::kv_type(g, id);
            double v = t == tierlm::gg::F32 ? tierlm::gg::val_f32(g, id) : t == tierlm::gg::F64 ? tierlm::gg::val_f64(g, id)
                     : t == tierlm::gg::I32 ? tierlm::gg::val_i32(g, id) : t == tierlm::gg::U32 ? tierlm::gg::val_u32(g, id) : NAN;
            if (std::isfinite(v)) rec[name] = std::round(v * 1000.0) / 1000.0;
        };
        num("general.sampling.temp", "temperature");
        num("general.sampling.top_p", "top_p");
        num("general.sampling.top_k", "top_k");
        num("general.sampling.min_p", "min_p");
        num("general.sampling.penalty_repeat", "repeat_penalty");
        if (rec.contains("top_k")) rec["top_k"] = (int)rec["top_k"].get<double>();
        if (!rec.empty()) j["sampling"] = rec;
    }
    // KV cache cost per token of context, at f16: K and V for every layer.
    const int64_t head_dim = u32(arch + ".attention.key_length") ? u32(arch + ".attention.key_length") : (heads ? embd / heads : 0);
    // Only attention layers keep a KV cache; in hybrid models (qwen35, qwen35moe) that's one layer in every few.
    int64_t kv_layers = layers;
    // A multi-token-prediction (MTP) draft block, in the file or in a separate "mtp-" file next to it, makes
    // speculative decoding possible. A file that holds only a draft block is an add-on, not a model.
    const bool mtp_arch = arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next" || arch == "qwen4exp" || arch == "sensenova_loop" ||
                          arch == "nemochonk";
    bool has_layer0 = false;                             // any layer-0 tensor (Flash-Next's layers have no attn_norm)
    for (int64_t k = 0; k < tierlm::gg::n_tensors(g) && !has_layer0; ++k) has_layer0 = std::strncmp(tierlm::gg::tensor_name(g, k), "blk.0.", 6) == 0;
    const bool draft_only = u32(arch + ".nextn_predict_layers") > 0 && !has_layer0;
    if (draft_only) {
        j["kind"] = "draft";
        j["reason"] = "Draft add-on (MTP) that speeds up its model with speculative decoding; not a model on its own";
        tierlm::gg::close(g);
        return j;
    }
    if (mtp_arch) {                                       // (a separate file is used over a built-in block: Model::load)
        static const bool mtp_file_on = !(std::getenv("TIERLM_MTP_FILE") && !std::strcmp(std::getenv("TIERLM_MTP_FILE"), "0"));
        const bool built_in = u32(arch + ".nextn_predict_layers") > 0;
        if (built_in) j["mtp"] = true;
        if (!built_in || mtp_file_on) {
            const std::string comp = mtp_companion(path);
            if (!comp.empty()) { j["mtp"] = true; j["mtp_file"] = fs::u8path(comp).filename().u8string(); }
        }
    }
    {   // A DFlash 2 drafter beside the model (0.9.11): the setup screen offers it in place of the draft layer.
        const std::string d = dflash_companion(path);
        if (!d.empty()) j["dflash"] = fs::u8path(d).filename().u8string();
    }
    if (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next" || arch == "qwen4exp" || arch == "sensenova_loop") {
        const int64_t interval = u32(arch + ".full_attention_interval") ? u32(arch + ".full_attention_interval") : 4;
        kv_layers = layers / interval;
        j["hybrid"] = true;
    }
    if (arch == "nemotron_h_moe" || arch == "nemochonk") {   // only its few attention blocks keep keys and values
        int64_t nz = 0;
        u32(arch + ".attention.head_count_kv", &nz);
        kv_layers = nz;
        j["hybrid"] = true;
    }
    if (layers && embd && heads) j["kv_bytes_per_token"] = 2 * kv_layers * (kv_heads ? kv_heads : heads) * head_dim * 2;
    if (kv_layers > 0) j["kv_layers"] = kv_layers;           // (the page: one layer's share, for the split's staging area)
    // Sliding-window models (gpt-oss, Gemma 3 and 4, Flint): layer by layer, as the model reads them. Their sliding
    // layers keep a ring of the window plus 5,120 tokens per connection (see Model::swa_R_), not the whole context:
    // kv_swa_bytes_per_token for those, kv_bytes_per_token for the rest.
    if (const int64_t n_swa = u32(arch + ".attention.sliding_window");
        n_swa > 0 && layers > 0 && layers <= 4096 && (arch == "gpt-oss" || arch == "gemma3" || arch == "gemma4" || arch == "flint" ||
                       arch == "inkling2" || arch == "inkling2_loop")) {
        auto per_layer = [&](const std::string& k, int64_t dflt) {
            std::vector<int64_t> v((size_t)layers, dflt);
            const int64_t id = tierlm::gg::find_key(g, k.c_str());
            if (id >= 0 && tierlm::gg::kv_type(g, id) == tierlm::gg::Arr &&
                (tierlm::gg::arr_type(g, id) == tierlm::gg::I32 || tierlm::gg::arr_type(g, id) == tierlm::gg::U32)) {
                const int32_t* d = (const int32_t*)tierlm::gg::arr_data(g, id);
                for (size_t i = 0; i < v.size() && i < tierlm::gg::arr_len(g, id); ++i) v[i] = d[i] > 0 ? d[i] : dflt;
            } else if (id >= 0 && tierlm::gg::kv_type(g, id) == tierlm::gg::U32) v.assign(v.size(), (int64_t)tierlm::gg::val_u32(g, id));
            return v;
        };
        std::vector<bool> swa((size_t)layers, false);
        const int64_t pid = tierlm::gg::find_key(g, (arch + ".attention.sliding_window_pattern").c_str());
        if (pid >= 0 && tierlm::gg::kv_type(g, pid) == tierlm::gg::Arr && tierlm::gg::arr_type(g, pid) == tierlm::gg::Bool) {
            const bool* d = (const bool*)tierlm::gg::arr_data(g, pid);
            for (size_t i = 0; i < swa.size() && i < tierlm::gg::arr_len(g, pid); ++i) swa[i] = d[i];
        } else {
            const int64_t pat = pid >= 0 ? u32(arch + ".attention.sliding_window_pattern") : (arch == "gpt-oss" ? 2 : 6);
            for (int64_t i = 0; i < layers; ++i)
                swa[i] = arch == "flint" ? !(i < 2 || i % 4 == 1 || i == layers - 1)
                       : arch == "gemma4" ? (i + 1) % 6 != 0 && i != layers - 1
                       : arch == "gemma3" ? pat > 0 && (i + 1) % pat != 0
                       : pat <= 0 || i % pat < pat - 1;
        }
        const int64_t hd_full = head_dim, hd_swa = u32(arch + ".attention.key_length_swa") ? u32(arch + ".attention.key_length_swa") : hd_full;
        const std::vector<int64_t> kvh = per_layer(arch + ".attention.head_count_kv", kv_heads ? kv_heads : heads);
        const int64_t shared = arch == "gemma4" ? u32(arch + ".attention.shared_kv_layers") : 0;
        int64_t full = 0, slide = 0;
        // (Inkling 2's loop: the loop layers keep a cache for each pass)
        const int64_t lo = arch == "inkling2_loop" ? u32(arch + ".loop.start") : 0, hi = arch == "inkling2_loop" ? u32(arch + ".loop.end") : 0;
        const int64_t passes = arch == "inkling2_loop" ? std::max<int64_t>(1, u32(arch + ".loop.count")) : 1;
        for (int64_t i = 0; i < layers - shared; ++i)
            (swa[i] ? slide : full) += 2 * kvh[i] * (swa[i] ? hd_swa : hd_full) * 2 * (i >= lo && i < hi ? passes : 1);
        j["kv_bytes_per_token"] = full;
        j["kv_swa_bytes_per_token"] = slide;
        j["swa_ring"] = n_swa + 4096 + 1024;
    }
    if (arch == "deepseek2" && layers)                    // latent attention: one compressed vector per token per layer
        j["kv_bytes_per_token"] = kv_layers * (u32(arch + ".attention.kv_lora_rank") + u32(arch + ".rope.dimension_count")) * 2;
    if (arch == "deepseek4") {                            // compressed: a 512-wide entry per 4 or 128 tokens per layer
        const int64_t id = tierlm::gg::find_key(g, "deepseek4.attention.compress_ratios");
        const int64_t hd = head_dim ? head_dim : 512, ik = u32(arch + ".attention.indexer.key_length");
        double per = 0;
        if (id >= 0 && tierlm::gg::kv_type(g, id) == tierlm::gg::Arr && tierlm::gg::arr_type(g, id) == tierlm::gg::I32)
            for (size_t i = 0; i < tierlm::gg::arr_len(g, id) && (int64_t)i < layers; ++i) {
                const int r = ((const int32_t*)tierlm::gg::arr_data(g, id))[i];
                if (r > 0) per += 2.0 * (hd + (r == 4 ? ik : 0)) / r;
            }
        j["kv_bytes_per_token"] = (int64_t)std::ceil(per);
    }
    // What has to be on the card beside the context memory: everything but the experts (a dense model: its feed-forward parts), the word table
    // and a draft block. The setup screen: which context settings can't fit this card (the engine checks for itself at the load).
    if (!header_only && layers > 0) {
        const bool moe = j.value("experts", (int64_t)0) > 0;
        uint64_t must = 0, table = 0;
        bool head = false;
        auto count = [&](const tierlm::gg::File* f) {
            for (int64_t k = 0; k < tierlm::gg::n_tensors(f); ++k) {
                const std::string n = tierlm::gg::tensor_name(f, k);
                uint64_t b = tierlm::gg::tensor_size(f, k);
                if (!std::strcmp(tierlm::gg::tensor_type_name(f, k), "BF16")) b /= 2;       // (made 8-bit at the load)
                if (n == "token_embd.weight") { table = b; continue; }
                if (n == "output.weight") head = true;
                if (n == "per_layer_token_embd.weight" || n.find("_exps.") != std::string::npos) continue;
                if (n.compare(0, 4, "blk.") == 0) {
                    if (std::atoll(n.c_str() + 4) >= layers) continue;
                    if (!moe && (n.find(".ffn_gate.") != std::string::npos || n.find(".ffn_up.") != std::string::npos || n.find(".ffn_down.") != std::string::npos)) continue;
                }
                must += b;
            }
        };
        count(g);
        for (size_t i = 1; i < split.paths.size(); ++i)
            if (tierlm::gg::File* f = tierlm::gg::open(split.paths[i], nullptr)) { count(f); tierlm::gg::close(f); }
        j["card_bytes"] = must + (head ? 0 : table);
    }
    const std::string tk = str("tokenizer.ggml.model");
    if (is_encoder_arch(arch)) {
        // An embedding model: it turns text into vectors for search and comparison, alongside a chat model.
        j["kind"] = "embedding";
        j["dims"] = embd;
        if (tk == "bert") { j["embedding"] = true; j["reason"] = "Embedding model: load it next to a chat model (side menu, Model info, Embedding model)"; }
        else j["reason"] = "embedding model with the " + (tk.empty() ? std::string("unknown") : tk) + " tokenizer, not supported yet";
        tierlm::gg::close(g);
        return j;
    }
    // PrismML's Bonsai 2 (ternary weights): an architecture and weight types tierlm knows, but the weights are stored
    // rotated (a Hadamard transform, declared under prism.hadamard.*), and running them without the matching
    // transform gives gibberish. Refused until tierlm applies it.
    bool rotated = false;
    for (int64_t i = 0; i < tierlm::gg::n_kv(g) && !rotated; ++i) rotated = std::strncmp(tierlm::gg::key(g, i), "prism.hadamard", 14) == 0;
    if (rotated) j["reason"] = "Bonsai 2 (ternary weights stored in a rotated form) is not supported yet";
    else if (arch_supported(arch) && (tk == "gpt2" || tk == "llama" || tk == "gemma4")) j["supported"] = true;
    else if (arch_supported(arch)) j["reason"] = "the " + (tk.empty() ? std::string("unknown") : tk) + " tokenizer is not supported yet";
    else if (arch == "clip") {
        // A vision projector (mmproj file): the "eyes" of a vision model, not a model that runs on its own.
        j["kind"] = "mmproj";
        j["reason"] = "Vision file (mmproj): lets the model next to it read images. It loads with that model.";
    }
    else j["reason"] = "the " + (arch.empty() ? std::string("unknown") : arch) + " architecture is not supported yet";
    // Guessing ahead with the model itself, cut down to its experts in VRAM, for MoE models without a draft layer
    // (whether it can be used depends on the load: experts split between VRAM and RAM; see Speculator::self_draft).
    if (j.value("experts", 0) > 0 && !j.value("mtp", false) && arch != "nemotron_h_moe" && arch != "qwen4exp") j["self_draft"] = true;
    if (j.value("looped", false) && !j.value("mtp", false)) j["self_draft"] = true;   // (or with one pass of its loop)
    tierlm::gg::close(g);
    return j;
}

// The vision (mmproj) file for a model: a GGUF with "mmproj" in its name that this engine reads and whose output width
// matches the model's (LM Studio and Hugging Face downloads keep them side by side, e.g. Qwen3.5-9B-Q4_K_M.gguf and
// mmproj-Qwen3.5-9B-F16.gguf). With several, the name closest to the model's wins, then F16 / BF16 over smaller ones
// (the vision part is small, and suffers most from rounding).
// Where it is looked for (0.9.9), nearest first, so one copy can serve several models when space is short:
//   1. the model's own folder (as before)
//   2. a subfolder of it, or of any folder above it up to the models folder, with "vision" or "mmproj" in its name
//      (e.g. Models\vision\ holding the eyes of every model), and those folders above it themselves (e.g.
//      Qwen3.6-35B-A3B\mmproj-F16.gguf beside Qwen3.6-35B-A3B\Q4_K_M\ and Qwen3.6-35B-A3B\Q8_0\)
// Away from the model's own folder, a file whose name says which model it is for (mmproj-Qwen3.6-35B-A3B-F16) must
// share its start with the model's name; a file named only for its precision (mmproj-F16, unsloth's names) is taken
// only from the folder just above the model's, where it can only be that model's.
fs::path vision_file_for(const std::string& model_path, int n_embd, const std::string& models_root) {
    std::error_code ec;
    const fs::path mp = fs::u8path(model_path), dir = mp.parent_path();
    auto lower = [](std::string x) { for (char& ch : x) ch = (char)std::tolower((unsigned char)ch); return x; };
    const std::string stem = lower(mp.stem().u8string());
    // the best in one folder; close_by: the model's own folder or the one above it (names that say nothing are fine
    // there). (Not "near": Windows' headers define near and far as nothing.)
    auto best_in = [&](const fs::path& d, bool own, bool close_by) -> fs::path {
        fs::path best;
        int best_score = -1;
        for (const auto& f : fs::directory_iterator(d, ec)) {
            if (!f.is_regular_file(ec) || f.path().extension() != ".gguf") continue;
            const std::string name = lower(f.path().stem().u8string());
            if (name.find("mmproj") == std::string::npos) continue;
            std::string bare = name;
            for (const char* cut : { "mmproj-", "mmproj_", "-mmproj", "_mmproj", "mmproj" })
                if (const size_t at = bare.find(cut); at != std::string::npos) { bare.erase(at, std::strlen(cut)); break; }
            size_t common = 0;
            while (common < bare.size() && common < stem.size() && bare[common] == stem[common]) ++common;
            if (!own) {
                std::string what = bare;                                  // the name without its precision
                for (const char* p : { "bf16", "f16", "f32", "q8_0", "q8", "q6_k", "q4_k_m", "q4_0" })
                    if (const size_t at = what.find(p); at != std::string::npos) what.erase(at, std::strlen(p));
                what.erase(std::remove_if(what.begin(), what.end(), [](char ch) { return ch == '-' || ch == '_' || ch == '.'; }), what.end());
                if (what.empty() ? !close_by : common < 6) continue;         // another model's, or can't tell
            }
            if (!is_vision_file(f.path().u8string())) continue;
            if (tierlm::gg::File* g = tierlm::gg::open(f.path().u8string())) {
                const int64_t id = tierlm::gg::find_key(g, "clip.vision.projection_dim");
                const int64_t dim = id >= 0 && tierlm::gg::kv_type(g, id) == tierlm::gg::U32 ? (int64_t)tierlm::gg::val_u32(g, id) : 0;
                tierlm::gg::close(g);
                if (n_embd > 0 && dim > 0 && dim != n_embd) continue;      // another model's eyes
            }
            const int prec = name.find("f16") != std::string::npos ? 3 : name.find("f32") != std::string::npos ? 2 : name.find("q8") != std::string::npos ? 1 : 0;
            const int score = (int)common * 4 + prec;
            if (score > best_score) { best_score = score; best = f.path(); }
        }
        return best;
    };
    if (fs::path b = best_in(dir, true, true); !b.empty()) return b;
    static const bool shared = !(std::getenv("TIERLM_VISION_SHARED") && std::string(std::getenv("TIERLM_VISION_SHARED")) == "0");
    if (!shared) return {};
    // the folders from the model's up to the models folder (at most 4 up when the model is outside it)
    std::vector<fs::path> chain;
    const fs::path root = models_root.empty() ? fs::path() : fs::weakly_canonical(fs::u8path(models_root), ec);
    fs::path d = fs::weakly_canonical(dir, ec);
    bool inside = false;
    for (fs::path x = d; !x.empty(); x = x.parent_path()) {
        if (!root.empty() && x == root) { inside = true; break; }
        if (x == x.parent_path()) break;
    }
    for (int up = 0; up <= (inside ? 64 : 4) && !d.empty(); ++up) {
        chain.push_back(d);
        if ((inside && d == root) || d == d.parent_path()) break;
        d = d.parent_path();
    }
    for (size_t i = 0; i < chain.size(); ++i) {
        if (i > 0) if (fs::path b = best_in(chain[i], false, i == 1); !b.empty()) return b;
        for (const auto& sub : fs::directory_iterator(chain[i], ec)) {
            if (!sub.is_directory(ec)) continue;
            const std::string n = lower(sub.path().filename().u8string());
            if (n.find("vision") == std::string::npos && n.find("mmproj") == std::string::npos) continue;
            // (a vision/mmproj folder in the model's own folder or the one above it is that model's: a file named
            // only for its precision, unsloth's mmproj-F16.gguf, is fine there, as in models\unsloth\Qwen4\mmproj\)
            if (fs::path b = best_in(sub.path(), false, i <= 1); !b.empty()) return b;
        }
    }
    return {};
}

// ---- OpenAI-compatible API helpers ----

// (kPictureMark, an image's place in a message's text, and normalize_messages: messages.h)
using tierlm_msgs::kPictureMark;
using tierlm_msgs::normalize_messages;

// Base64 (standard or URL-safe; whitespace and padding ignored) to bytes. Empty if it isn't base64.
std::string base64_decode(const std::string& in) {
    auto val = [](unsigned char ch) -> int {
        if (ch >= 'A' && ch <= 'Z') return ch - 'A';
        if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
        if (ch >= '0' && ch <= '9') return ch - '0' + 52;
        if (ch == '+' || ch == '-') return 62;
        if (ch == '/' || ch == '_') return 63;
        return -1;
    };
    std::string out;
    out.reserve(in.size() * 3 / 4);
    uint32_t acc = 0; int bits = 0;
    for (unsigned char ch : in) {
        if (ch == '=' || ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        const int v = val(ch);
        if (v < 0) return std::string();
        acc = acc << 6 | (uint32_t)v; bits += 6;
        if (bits >= 8) { bits -= 8; out += (char)(acc >> bits & 0xFF); }
    }
    return out;
}

// An image as sent ("data:image/png;base64,...." or plain base64) to its bytes. Throws with a message for the user.
std::string picture_bytes(const std::string& url) {
    std::string b64 = url;
    if (url.rfind("data:", 0) == 0) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
            throw std::runtime_error("images must be sent as base64 data URLs (data:image/png;base64,...)");
        b64 = url.substr(comma + 1);
    } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
        throw std::runtime_error("tierlm doesn't fetch images from the web: send them as data URLs (data:image/png;base64,...)");
    }
    std::string bytes = base64_decode(b64);
    if (bytes.empty()) throw std::runtime_error("an image isn't valid base64");
    return bytes;
}

// The images of a conversation, in order, with each message's marks in place (a message whose text has fewer
// marks than images gets the missing ones first, as the page sends them). The "images" fields are removed.
std::vector<std::string> take_pictures(json& messages) {
    std::vector<std::string> pics;
    for (auto& m : messages) {
        if (!m.is_object() || !m.contains("images")) continue;
        const json imgs = m["images"];
        m.erase("images");
        if (!imgs.is_array() || imgs.empty()) continue;
        std::string text = m.contains("content") && m["content"].is_string() ? m["content"].get<std::string>() : std::string();
        size_t marks = 0;
        for (size_t at = text.find(kPictureMark); at != std::string::npos; at = text.find(kPictureMark, at + 1)) ++marks;
        std::string lead;
        for (size_t i = marks; i < imgs.size(); ++i) lead += kPictureMark;
        if (!lead.empty()) text = lead + (text.empty() ? "" : "\n") + text;
        m["content"] = text;
        for (const auto& u : imgs) if (u.is_string()) pics.push_back(picture_bytes(u.get<std::string>()));
    }
    return pics;
}



// Standard base64 (for embeddings sent as "encoding_format": "base64": little-endian float32s).
std::string base64_encode(const unsigned char* p, size_t n) {
    static const char* k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = (uint32_t)p[i] << 16 | (i + 1 < n ? (uint32_t)p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        out += k[v >> 18 & 63]; out += k[v >> 12 & 63];
        out += i + 1 < n ? k[v >> 6 & 63] : '=';
        out += i + 2 < n ? k[v & 63] : '=';
    }
    return out;
}

void oai_error(httplib::Response& res, int status, const std::string& msg, const char* type = "invalid_request_error",
               const char* code = nullptr) {
    res.status = status;
    json e = {{"message", msg}, {"type", type}, {"param", nullptr}, {"code", code ? json(code) : json(nullptr)}};
    res.set_content(json({{"error", e}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json; charset=utf-8");
}

// A request from this computer: a loopback address, and not passed on by a tunnel or proxy (Cloudflare Tunnel,
// ngrok and friends connect from localhost but add one of these headers), so it can't be someone outside.
// What another device may not do (see the pre-routing handler): anything but reading under /api/, except
// writing a reply (/api/chat) and starting a new chat (/api/reset); and a few reads that are about the computer
// rather than the model (the console, the replies of every app, the hardware, the models folder's files).
bool remote_refused(const httplib::Request& req) {
    const std::string& p = req.path;
    if (p.compare(0, 5, "/api/") != 0 || p.compare(0, 8, "/api/v0/") == 0) return false;   // the page, /v1, LM Studio's API
    if (req.method == "GET" || req.method == "HEAD")
        return p == "/api/log" || p == "/api/activity" || p == "/api/devices" || p == "/api/models";
    return !(p == "/api/chat" || p == "/api/reset" || p == "/api/reload");   // (/api/reload: only the model that was loaded)
}

bool is_local(const httplib::Request& req) {
    const std::string& a = req.remote_addr;
    const bool loop = a == "127.0.0.1" || a == "::1" || a == "::ffff:127.0.0.1";
    return loop && !req.has_header("X-Forwarded-For") && !req.has_header("Forwarded") &&
           !req.has_header("Cf-Connecting-Ip") && !req.has_header("X-Real-Ip");
}

// ---- Activity: the replies being written and just written, whichever app asked for them ----
// The page's Speed card follows a reply another app (or another browser) is getting, and its Activity view lists
// them. A route names the request's source (source()); generate() takes it up when it starts the reply (start()),
// and updates the record as it reads the prompt and writes. Kept in memory: the last 60 replies and running totals.
struct Activity {
    struct Rec {
        long long id = 0; std::string app, from, tab, route;
        int state = 0;                                            // 0 reading the prompt, 1 writing, 2 done, 3 stopped (an error)
        long long t0 = 0, t_end = 0;                               // (ms since 1970)
        size_t n_prompt = 0, reused = 0, n_gen = 0, checks = 0, accepted = 0; double prompt_s = 0, gen_s = 0; int n_past = 0;
        std::string stop;
    };
    std::mutex mu;
    std::deque<Rec> recs, pending;                                 // pending: named by a route, not started yet
    long long next = 1, n_done = 0, tok_gen = 0, tok_read = 0; double s_gen = 0, s_read = 0;
    static long long now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    }
    long long source(std::string app, std::string from, std::string tab, std::string route) {
        std::lock_guard<std::mutex> lk(mu);
        Rec r; r.id = next++; r.app = std::move(app); r.from = std::move(from); r.tab = std::move(tab); r.route = std::move(route);
        pending.push_back(std::move(r));
        while (pending.size() > 64) pending.pop_front();          // (named, but the request ended before a reply)
        return pending.back().id;
    }
    long long start(long long src) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = pending.begin(); it != pending.end(); ++it)
            if (it->id == src) {
                Rec r = std::move(*it); pending.erase(it);
                r.id = next++; r.t0 = now_ms();                    // (a new id: one request can write more than one reply)
                recs.push_back(std::move(r));
                while (recs.size() > 60) recs.pop_front();
                return recs.back().id;
            }
        return 0;
    }
    // A record by id (the caller holds mu)
    Rec* find(long long id) { for (auto it = recs.rbegin(); it != recs.rend(); ++it) if (it->id == id) return &*it; return nullptr; }
    void read(long long id, size_t n_prompt, size_t reused, double s, int past) {
        if (!id) return;
        std::lock_guard<std::mutex> lk(mu);
        if (Rec* r = find(id)) { r->n_prompt = n_prompt; r->reused = reused; r->prompt_s = s; r->n_past = past; r->state = 1; }
    }
    void wrote(long long id, size_t n, double s, int past) {
        if (!id) return;
        std::lock_guard<std::mutex> lk(mu);
        if (Rec* r = find(id)) { r->n_gen = n; r->gen_s = s; r->n_past = past; }
    }
    void finish(long long id, bool ok, const std::string& stop, size_t n, double s, size_t checks, size_t accepted, int past) {
        if (!id) return;
        std::lock_guard<std::mutex> lk(mu);
        Rec* r = find(id);
        if (!r || r->state >= 2) return;
        if (ok) { r->n_gen = n; r->gen_s = s; r->checks = checks; r->accepted = accepted; if (past > 0) r->n_past = past; }
        r->state = ok ? 2 : 3; r->stop = ok ? stop : "error"; r->t_end = now_ms();
        ++n_done; tok_gen += (long long)r->n_gen; s_gen += r->gen_s; tok_read += (long long)(r->n_prompt - std::min(r->n_prompt, r->reused)); s_read += r->prompt_s;
    }
    json snapshot() {
        std::lock_guard<std::mutex> lk(mu);
        json list = json::array();
        for (const Rec& r : recs)
            list.push_back({{"id", r.id}, {"app", r.app}, {"from", r.from}, {"tab", r.tab}, {"route", r.route}, {"state", r.state},
                            {"t0", r.t0}, {"t_end", r.t_end}, {"n_prompt", r.n_prompt}, {"reused", r.reused}, {"prompt_s", r.prompt_s},
                            {"n_gen", r.n_gen}, {"gen_s", r.gen_s}, {"n_past", r.n_past}, {"checks", r.checks}, {"accepted", r.accepted},
                            {"stop", r.stop}});
        return {{"now", now_ms()}, {"recs", list},
                {"totals", {{"replies", n_done}, {"tokens", tok_gen}, {"gen_s", s_gen}, {"read", tok_read}, {"read_s", s_read}}}};
    }
};

// Which app sent a request, as well as its headers tell: the name an app gives itself (X-Title, as OpenRouter asks
// apps to send), a coding tool's name in its User-Agent, or the library it uses.
std::string app_of(const httplib::Request& req) {
    std::string t = req.get_header_value("X-Title");
    if (!t.empty() && t.size() <= 48) return t;
    const std::string ua = req.get_header_value("User-Agent");
    std::string low = ua;
    for (char& c : low) c = (char)std::tolower((unsigned char)c);
    static const std::pair<const char*, const char*> known[] = {
        {"opencode", "opencode"}, {"kilo", "Kilo Code"}, {"roo", "Roo Code"}, {"cline", "Cline"}, {"continue", "Continue"},
        {"aider", "aider"}, {"cursor", "Cursor"}, {"zed", "Zed"}, {"hermes", "Hermes"}, {"goose", "Goose"}, {"crush", "Crush"},
        {"openwebui", "Open WebUI"}, {"open-webui", "Open WebUI"}, {"anythingllm", "AnythingLLM"}, {"librechat", "LibreChat"},
        {"claude-code", "Claude Code"}, {"claude-cli", "Claude Code"}, {"codex", "Codex"}, {"pi-coding-agent", "pi"}, {"n8n", "n8n"},
        {"openai/js", "an app (OpenAI's JS library)"}, {"openai/python", "an app (OpenAI's Python library)"},
        {"anthropic", "an app (Anthropic's library)"}, {"ai-sdk", "an app (AI SDK)"}, {"langchain", "LangChain"},
        {"python-requests", "a Python script"}, {"python-httpx", "a Python script"}, {"aiohttp", "a Python script"},
        {"curl", "curl"}, {"powershell", "PowerShell"}, {"node", "a Node.js app"}, {"mozilla", "a browser"}};
    for (const auto& [k, name] : known) if (low.find(k) != std::string::npos) return name;
    if (ua.empty()) return "an app";
    std::string first = ua.substr(0, ua.find_first_of(" /("));
    return first.empty() || first.size() > 32 ? "an app" : first;
}

// Same length and content, without returning early (so timing doesn't reveal how much of a key matched).
bool same_secret(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    unsigned char d = 0;
    for (size_t i = 0; i < a.size(); ++i) d |= (unsigned char)(a[i] ^ b[i]);
    return d == 0;
}

std::string random_key() {
    std::random_device rd;
    static const char* hex = "0123456789abcdef";
    std::string k = "tlm-";
    for (int i = 0; i < 40; ++i) k += hex[rd() % 16];
    return k;
}

// This computer's address on the local network, for showing other devices where to connect. Connecting a UDP
// socket sends nothing; it only asks the system which interface it would use.
std::string lan_address() {
    std::string ip;
#ifdef _WIN32
    WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    socket_t s = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (s == INVALID_SOCKET) return ip;
    sockaddr_in dst{}; dst.sin_family = AF_INET; dst.sin_port = htons(53);
    inet_pton(AF_INET, "10.255.255.255", &dst.sin_addr);
    if (::connect(s, (sockaddr*)&dst, sizeof(dst)) == 0) {
        sockaddr_in me{}; socklen_t n = sizeof(me);
        if (::getsockname(s, (sockaddr*)&me, &n) == 0) {
            char buf[INET_ADDRSTRLEN] = {};
            if (inet_ntop(AF_INET, &me.sin_addr, buf, sizeof(buf)) && std::string(buf) != "0.0.0.0") ip = buf;
        }
    }
#ifdef _WIN32
    closesocket(s);
#else
    close(s);
#endif
    return ip;
}

// Everything tierlm prints (the black window's text) is also kept for the page's console: stderr is
// redirected into a pipe, and a thread copies each line to the real stderr and into a ring of recent lines.
// Every line gets the local time it was printed (HH:MM:SS), in the black window and on the page.
std::string clock_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char b[16];
    std::strftime(b, sizeof b, "%H:%M:%S", &tm);
    return b;
}
struct LogRing {
    struct Line { long long n; std::string time, text; };
    std::mutex mu;
    std::deque<Line> lines;
    long long next = 0;
    void add(std::string time, std::string t) {
        while (!t.empty() && (t.back() == '\r' || t.back() == '\n')) t.pop_back();
        std::lock_guard<std::mutex> lk(mu);
        lines.push_back({next++, std::move(time), std::move(t)});
        while (lines.size() > 3000) lines.pop_front();
    }
};
LogRing g_log;

// The log file (start-tierlm-with-log.bat, --log-file): everything the black window shows, with the times, written
// as it comes so it holds the last lines even when tierlm stops suddenly. g_err is the real stderr (the window).
std::mutex g_logf_mu;
FILE* g_logf = nullptr;
std::string g_logf_path;
int g_err = 2;
void log_file_write(const char* b, size_t n) {
    std::lock_guard<std::mutex> lk(g_logf_mu);
    if (!g_logf) return;
    std::fwrite(b, 1, n, g_logf);
    std::fflush(g_logf);
}
// "auto": logs\tierlm-<date>-<time>.txt next to the program's folder (the one start-tierlm.bat runs in)
bool open_log_file(std::string path) {
    if (path == "auto") {
        const std::time_t t = std::time(nullptr);
        std::tm tm{};
#ifdef _WIN32
        localtime_s(&tm, &t);
#else
        localtime_r(&t, &tm);
#endif
        char b[64];
        std::strftime(b, sizeof b, "tierlm-%Y-%m-%d-%H%M%S.txt", &tm);
        std::error_code ec;
        std::filesystem::create_directories("logs", ec);
        path = (std::filesystem::path("logs") / b).u8string();
    }
#ifdef _WIN32
    FILE* f = _wfopen(std::filesystem::u8path(path).wstring().c_str(), L"ab");
#else
    FILE* f = std::fopen(path.c_str(), "ab");
#endif
    if (!f) return false;
    std::error_code ec;
    const auto abs = std::filesystem::absolute(std::filesystem::u8path(path), ec);
    g_logf_path = ec ? path : abs.u8string();
    g_logf = f;
    return true;
}
// A last line when tierlm stops on an error, in the window and the log file, after what was still on its way
// to them (the copying thread gets a moment to catch up first).
void last_words(const std::string& why) {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    std::string t = "\n" + clock_now() + "  tierlm stopped: " + why + "\n";
    if (!g_logf_path.empty()) t += clock_now() + "  The log is saved in " + g_logf_path + "\n";
#ifdef _WIN32
    _write(g_err, t.data(), (unsigned)t.size());
#else
    (void)!write(g_err, t.data(), t.size());
#endif
    log_file_write(t.data(), t.size());
}

void capture_stderr() {
    int fds[2];
    std::fflush(stderr);
#ifdef _WIN32
    if (_pipe(fds, 1 << 16, _O_BINARY) != 0) return;
    const int orig = _dup(2);
    if (orig < 0 || _dup2(fds[1], 2) != 0) return;
    // Libraries loaded later (each with its own C runtime) pick up the pipe as their stderr too.
    SetStdHandle(STD_ERROR_HANDLE, (HANDLE)_get_osfhandle(fds[1]));
    auto rd = [](int fd, char* b, unsigned n) { return _read(fd, b, n); };
    auto wr = [](int fd, const char* b, unsigned n) { return _write(fd, b, n); };
#else
    if (pipe(fds) != 0) return;
    const int orig = dup(2);
    if (orig < 0 || dup2(fds[1], 2) < 0) return;
    auto rd = [](int fd, char* b, unsigned n) { return (int)read(fd, b, n); };
    auto wr = [](int fd, const char* b, unsigned n) { return (int)write(fd, b, n); };
#endif
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    g_err = orig;
    // (TIERLM_NO_TIMES=1: the black window without the times, as before 0.8.5)
    const bool times = !std::getenv("TIERLM_NO_TIMES");
    std::thread([fd = fds[0], orig, rd, wr, times] {
        std::string part, part_time;
        bool line_start = true;                          // the next byte begins a line in the black window
        char buf[4096];
        for (;;) {
            const int n = rd(fd, buf, sizeof buf);
            if (n <= 0) break;
            const std::string now = clock_now();
            if (g_logf) {                                // (the file always has the times)
                std::string out;
                bool ls = line_start;
                for (int i = 0; i < n; ++i) {
                    if (ls && buf[i] != '\r' && buf[i] != '\n') { out += now; out += "  "; ls = false; }
                    out += buf[i];
                    if (buf[i] == '\n') ls = true;
                }
                log_file_write(out.data(), out.size());
                if (!times) line_start = ls;
            }
            if (times) {
                // the time in front of each line, written as the line starts (text without a newline yet, such
                // as a progress line, still shows at once)
                std::string out;
                out.reserve((size_t)n + 32);
                for (int i = 0; i < n; ++i) {
                    if (line_start && buf[i] != '\r' && buf[i] != '\n') { out += now; out += "  "; line_start = false; }
                    out += buf[i];
                    if (buf[i] == '\n') line_start = true;
                }
                wr(orig, out.data(), (unsigned)out.size());
            } else {
                wr(orig, buf, (unsigned)n);
            }
            if (part.empty()) part_time = now;
            part.append(buf, (size_t)n);
            size_t p;
            while ((p = part.find('\n')) != std::string::npos) {
                g_log.add(part_time, part.substr(0, p));
                part.erase(0, p + 1);
                part_time = now;
            }
        }
    }).detach();
}

// Lines from the GPU drivers, shown in the console's Verbose view only.
bool verbose_line(const std::string& t) {
    static const char* pre[] = {"  Device", "found ", "Device "};
    for (const char* p : pre) if (t.compare(0, std::strlen(p), p) == 0) return true;
    return false;
}

}  // namespace

// The PC Find the fastest settings measured on, as saved with its results: the graphics cards and RAM. The page
// compares it with this PC's, to say when the saved settings may no longer be the fastest.
static std::string this_pc() {
    std::string pc;
    for (size_t d = 0; d < tmem::dev_count(); ++d) {
        Device* dv = tmem::dev_get(d);
        if (tmem::dev_type(dv) != DevType::Gpu) continue;
        const std::string nm = tmem::dev_about(dv);
        if (pc.find(nm) != std::string::npos) continue;
        if (!pc.empty()) pc += " + ";
        pc += nm;
    }
    size_t fr = 0, tot = 0;
    if (Device* cd = tmem::dev_by_type(DevType::Cpu)) tmem::dev_memory(cd, &fr, &tot);
    if (!pc.empty()) pc += ", ";
    pc += std::to_string((tot + (512ull << 20)) >> 30) + " GB RAM";
    return pc;
}

// Events to a streaming page, written by a thread of their own (0.9.11): push() never waits for the page, and what
// piled up goes out in one write. A failed write ends it: push() then says false, as sink.write did.
// The graphics stack, for the summary line (0.9.11): "CUDA 12.9, driver 591.44" (the toolkit tierlm's CUDA engine
// was built with, and NVIDIA's driver, read through NVML, which comes with it). Empty parts are left out; nothing is loaded that isn't there already.
static std::string nvidia_driver_version() {
#ifdef _WIN32
    HMODULE h = LoadLibraryA("nvml.dll");
    auto sym = [&](const char* n) { return h ? (void*)GetProcAddress(h, n) : nullptr; };
#else
    void* h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    auto sym = [&](const char* n) { return h ? dlsym(h, n) : nullptr; };
#endif
    std::string out;
    if (!h) return out;
    auto init = (int (*)())sym("nvmlInit_v2");
    auto ver = (int (*)(char*, unsigned))sym("nvmlSystemGetDriverVersion");
    auto shut = (int (*)())sym("nvmlShutdown");
    char b[96] = {};
    if (init && ver && init() == 0) { if (ver(b, sizeof(b)) == 0) out = b; if (shut) shut(); }
    return out;
}
static std::string gpu_api_text(const std::string& backend) {
    if (backend == "CUDA") {
        static const std::string t = [] {
            std::string s = "CUDA";
#ifdef TIERLM_CUDA_TOOLKIT
            s += std::string(" ") + TIERLM_CUDA_TOOLKIT;
#endif
            const std::string d = nvidia_driver_version();
            if (!d.empty()) s += ", driver " + d;
            return s;
        }();
        return t;
    }
    return backend;
}

// The model families the engine runs (src/model_api.h).
std::vector<std::string> engine_families() {
#if defined(TIERLM_ENGINE_SETTING)
    static const std::vector<std::string> f = new_engine_families();
    return f;
#else
    return {};
#endif
}

struct AsyncSink {
    httplib::DataSink& sink;
    std::mutex m;
    std::condition_variable cv;
    std::string q;
    bool closing = false, finished = false;
    std::atomic<bool> alive{true};
    std::thread th;
    bool direct = false;                              // (written right here instead, as before 0.9.11: for A/B checks)
    // (0.9.14) Merged events, for a client that asks for them ("merge_tokens": true; the page does): what arrives
    // between two writes goes out as one event instead of one per token. merge(add) folds one token into the caller's
    // pending state; pend_out turns that state into the event's text and empties it. Both run under this sink's lock,
    // and the state is the caller's (kept alive by pend_out's captures). slice_ms: at most one write per this many ms
    // (the page draws once a screen frame, so 8 ms loses nothing it shows). Without merge() nothing here changes.
    std::function<std::string()> pend_out;
    bool pend = false;
    int slice_ms = 0;
    explicit AsyncSink(httplib::DataSink& s, bool direct_ = false) : sink(s), direct(direct_) { if (!direct) th = std::thread([this] { run(); }); }
    void run() {
        auto last = std::chrono::steady_clock::time_point{};
        for (;;) {
            std::string batch;
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [&] { return closing || !q.empty() || pend; });
                if (q.empty() && !pend && closing) return;
                if (slice_ms > 0 && !closing) {           // (merging: wait out the rest of the slice; more tokens fold in)
                    const auto due = last + std::chrono::milliseconds(slice_ms);
                    cv.wait_until(l, due, [&] { return closing; });
                }
                batch.swap(q);
                if (pend) { batch += pend_out(); pend = false; }
            }
            last = std::chrono::steady_clock::now();
            if (alive && !sink.write(batch.data(), batch.size())) alive = false;
        }
    }
    bool push(const std::string& s) {
        if (!alive) return false;
        if (direct) { if (!sink.write(s.data(), s.size())) alive = false; return alive.load(); }
        {
            std::lock_guard<std::mutex> l(m);
            if (pend) { q += pend_out(); pend = false; }  // (merged tokens first: events keep their order)
            q += s;
        }
        cv.notify_one();
        return true;
    }
    template <class F> bool merge(F&& add) {
        if (!alive) return false;
        if (direct) {
            std::string s;
            { std::lock_guard<std::mutex> l(m); add(); s = pend_out(); }
            if (!sink.write(s.data(), s.size())) alive = false;
            return alive.load();
        }
        { std::lock_guard<std::mutex> l(m); add(); pend = true; }
        cv.notify_one();
        return true;
    }
    void finish() {                                   // everything pushed is written (or the page is gone)
        if (finished) return;
        finished = true;
        { std::lock_guard<std::mutex> l(m); closing = true; }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
    ~AsyncSink() { finish(); }
};

// (0.9.14) The page's token events merged (AsyncSink::merge): one "tokens" event per write, with each token's text,
// position and how long before the newest one it came (so speeds drawn from arrival times stay right), and every
// token's picks packed as base64 of 16-bit numbers (token by token, layer by layer; 0xFFFF: none): reading 320
// numbers a token as JSON was the page's biggest cost at a few hundred tokens a second.
struct TokenBatch {
    json texts = json::array();
    std::vector<int> pasts;
    std::vector<double> at;                           // (seconds, steady clock)
    std::string picks;                                // (2 bytes a pick, little-endian)
    int layers = 0;
    double tps = 0;
    int n_past = 0;
    void add(const std::string& text, double t, int past, const std::vector<int32_t>& r, int L, int K) {
        texts.push_back(text); pasts.push_back(past); tps = t; n_past = past;
        at.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count());
        if (K <= 0 || L <= 0) return;
        layers = L;
        const bool have = r.size() >= (size_t)L * K;
        for (size_t i = 0; i < (size_t)L * K; ++i) {
            const int32_t e = have ? r[i] : -1;
            const uint16_t v = e < 0 || e > 0xFFFE ? 0xFFFF : (uint16_t)e;
            picks += (char)(v & 0xFF); picks += (char)(v >> 8);
        }
    }
    static std::string b64(const std::string& in) {
        static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string o;
        o.reserve((in.size() + 2) / 3 * 4);
        size_t i = 0;
        for (; i + 2 < in.size(); i += 3) {
            const uint32_t v = (uint8_t)in[i] << 16 | (uint8_t)in[i + 1] << 8 | (uint8_t)in[i + 2];
            o += T[v >> 18]; o += T[v >> 12 & 63]; o += T[v >> 6 & 63]; o += T[v & 63];
        }
        if (i + 1 == in.size()) { const uint32_t v = (uint8_t)in[i] << 16; o += T[v >> 18]; o += T[v >> 12 & 63]; o += "=="; }
        else if (i + 2 == in.size()) { const uint32_t v = (uint8_t)in[i] << 16 | (uint8_t)in[i + 1] << 8; o += T[v >> 18]; o += T[v >> 12 & 63]; o += T[v >> 6 & 63]; o += '='; }
        return o;
    }
    std::string take() {
        json ago = json::array();
        for (double x : at) ago.push_back(std::round((at.back() - x) * 1e4) / 10);   // (ms, 0.1 ms steps)
        json j = {{"type", "tokens"}, {"n", (int)pasts.size()}, {"texts", std::move(texts)}, {"tps", tps}, {"n_past", n_past},
                  {"pasts", pasts}, {"ago", std::move(ago)}, {"layers", layers}, {"picks", b64(picks)}};
        texts = json::array(); pasts.clear(); at.clear(); picks.clear();
        return "data: " + dump(j) + "\n\n";
    }
};

int main(int argc, char** argv) {
    Args a;                              // (read before the window's lines are captured, so --help and mistakes show)
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (k == "--port") a.port = std::atoi(next().c_str());
        else if (k == "--host") { a.host = next(); a.host_given = true; }
        else if (k == "--api-key") { a.api_key = next(); a.api_key_given = true; }
        else if (k == "-d" || k == "--device") { a.device = next(); a.device_given = true; }
        else if (k == "-t" || k == "--threads") { a.threads = std::atoi(next().c_str()); a.threads_given = true; }
        else if (k == "-c" || k == "--ctx") { a.ctx = std::atoi(next().c_str()); a.ctx_given = true; }
        else if (k == "--web") a.web = next();
        else if (k == "--models") { a.models = next(); a.models_given = true; }
        else if (k == "--settings") a.settings = next();
        else if (k == "--no-web") a.no_web = true;
        else if (k == "--detailed-log" || k == "--verbose") a.detailed = true;
        else if (k == "--log-file") { a.log_file = next(); if (a.log_file.empty()) a.log_file = "auto"; }
        else if (k == "--saved") a.saved = true;
        else if (k == "--idle-eject") {
            const std::string v = next();
            if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos) { std::fprintf(stderr, "error: --idle-eject is a number of minutes (0: never)\n"); return 1; }
            a.idle_eject = std::atoi(v.c_str()); a.idle_given = true;
        }
        else if (k == "--experts") {
            const std::string v = next();
            if (v != "auto" && v != "layers" && v != "ram" && v != "busiest" && v != "follow") {
                std::fprintf(stderr, "error: --experts is auto, layers, ram, busiest or follow\n"); return 1;
            }
            a.load["split_mode"] = v == "auto" || v == "layers" ? v : "experts";
            a.load["hot_experts"] = v == "busiest" || v == "follow";
            a.load["live_experts"] = v == "follow";
        }
        else if (k == "--guesses") { const int n = std::atoi(next().c_str()); a.load["speculative"] = n > 0; a.load["draft_max"] = n; }
        else if (k == "--lookup") a.load["lookup"] = std::atoi(next().c_str());
        else if (k == "--kv") {
            const std::string v = next();
            const char* t = v == "32" ? "f32" : v == "16" ? "f16" : v == "8" ? "q8_0" : v == "5" ? "q5_0" : v == "4" ? "q4_0" : nullptr;
            if (!t) { std::fprintf(stderr, "error: --kv is 32, 16, 8, 5 or 4\n"); return 1; }
            a.load["kv_type"] = t;
        }
        else if (k == "--batch") a.load["batch"] = std::atoi(next().c_str());
        else if (k == "--connections") a.load["connections"] = std::atoi(next().c_str());
        else if (k == "--vram-limit") a.load["vram_limit_mb"] = std::atoi(next().c_str());
        else if (k == "--no-ssd") a.load["ssd"] = false;
        else if (k == "--no-flash-attn") a.load["flash_attn"] = false;
        else if (k == "--one-gpu") a.load["multi_gpu"] = false;
        else if (k == "--experts-used") a.load["experts_used"] = std::atoi(next().c_str());
        else if (k == "--no-thinking") a.load["thinking"] = false;
        else if (k == "--effort") {
            const std::string v = next();
            if (v != "low" && v != "medium" && v != "high") { std::fprintf(stderr, "error: --effort is low, medium or high\n"); return 1; }
            a.load["effort"] = v;
        }
        else if (k == "-h" || k == "--help") { std::fprintf(stderr, kUsage, argv[0]); return 0; }
        else if (!k.empty() && k[0] == '-') { std::fprintf(stderr, "error: unknown option %s (--help lists them)\n", k.c_str()); return 1; }
        else if (a.model.empty()) a.model = k;
        else { std::fprintf(stderr, "error: one model at a time (got %s and %s)\n", a.model.c_str(), k.c_str()); return 1; }
    }
    if (a.model.empty() && (!a.load.empty() || a.saved))
        std::fprintf(stderr, "note: the model options are only used with a model on the command line; choose one on the page\n");

    if (!a.log_file.empty() && !open_log_file(a.log_file))
        std::fprintf(stderr, "note: could not create the log file %s; going on without it\n", a.log_file.c_str());
    set_detailed_log(a.detailed);
    capture_stderr();
    if (g_logf) {
        std::string cmd;
        for (int i = 1; i < argc; ++i) {                     // (never the API key)
            const bool key = i > 1 && !std::strcmp(argv[i - 1], "--api-key");
            cmd += std::string(" ") + (key ? "(key)" : argv[i]);
        }
        std::fprintf(stderr, "saving this window's text to %s\nstarted as: tierlm-server%s\n", g_logf_path.c_str(), cmd.c_str());
    }
    // When tierlm stops on an error, say so last, in the window and the log file (the engines' checks, a C++
    // error nobody caught, a crash).
    std::set_terminate([] {
        std::string why = "an error nobody caught";
        if (auto ep = std::current_exception()) {
            try { std::rethrow_exception(ep); } catch (const std::exception& e) { why += ": " + std::string(e.what()); } catch (...) {}
        }
        last_words(why);
        std::abort();
    });
#ifdef _WIN32
    SetUnhandledExceptionFilter([](EXCEPTION_POINTERS* ep) -> LONG {
        char b[96];
        std::snprintf(b, sizeof b, "a crash (Windows exception 0x%08lX at %p)",
                      ep && ep->ExceptionRecord ? (unsigned long)ep->ExceptionRecord->ExceptionCode : 0ul,
                      ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionAddress : nullptr);
        last_words(b);
        return EXCEPTION_CONTINUE_SEARCH;
    });
#else
    for (int sig : {SIGSEGV, SIGBUS, SIGFPE, SIGILL})
        std::signal(sig, [](int sg) { last_words("a crash (signal " + std::to_string(sg) + ")"); std::signal(sg, SIG_DFL); std::raise(sg); });
#endif
    load_backends();
    Engine eng;
    eng.threads = a.threads;
    std::shared_timed_mutex mu;                 // one load or generation at a time
    // Requests for a reply or a load wait their turn in line, first come first served (a mutex alone lets any
    // waiter in next, so a request could wait forever behind newer ones). Only replies and loads queue; Find the
    // fastest settings, the benchmark and setting changes still answer "busy" at once.
    struct Line {
        std::mutex m;
        std::condition_variable cv;
        std::deque<uint64_t> q;
        uint64_t next = 0;
        size_t waiting() { std::lock_guard<std::mutex> l(m); return q.size(); }
        // Waits until this request is first in line and the engine is free, then holds `mu` (the caller adopts
        // it). on_wait(ahead) is called whenever the number of requests ahead changes (0: only the one running).
        // Gives up (false) when gone() says the client left, or after max_wait.
        bool enter(std::shared_timed_mutex& mu, const std::function<bool()>& gone, const std::function<void(int)>& on_wait = nullptr,
                   std::chrono::seconds max_wait = std::chrono::seconds(1800)) {
            std::unique_lock<std::mutex> l(m);
            const uint64_t me = next++;
            q.push_back(me);
            const auto until = std::chrono::steady_clock::now() + max_wait;
            int shown = -1;
            for (;;) {
                if (q.front() == me && mu.try_lock()) { q.pop_front(); cv.notify_all(); touch_use(); return true; }
                const int ahead = (int)(std::find(q.begin(), q.end(), me) - q.begin());
                if (on_wait && ahead != shown) { shown = ahead; l.unlock(); on_wait(ahead); l.lock(); }
                if ((gone && gone()) || std::chrono::steady_clock::now() > until) {
                    q.erase(std::find(q.begin(), q.end(), me));
                    cv.notify_all();
                    return false;
                }
                cv.wait_for(l, std::chrono::milliseconds(50));   // also polls: mu is freed without telling the line
            }
        }
        // For a reply: like enter, but with several connections (slots() gives their free count, or null with one)
        // it takes the lock shared and one free connection, so up to that many replies run at once.
        bool enter_reply(std::shared_timed_mutex& mu, Hold& hold, const std::function<std::atomic<int>*()>& slots,
                         const std::function<bool()>& gone, const std::function<void(int)>& on_wait = nullptr,
                         std::chrono::seconds max_wait = std::chrono::seconds(1800)) {
            std::unique_lock<std::mutex> l(m);
            const uint64_t me = next++;
            q.push_back(me);
            const auto until = std::chrono::steady_clock::now() + max_wait;
            int shown = -1;
            for (;;) {
                if (q.front() == me) {
                    std::atomic<int>* free = slots ? slots() : nullptr;
                    if (!free) {
                        if (mu.try_lock()) { hold.m = &mu; hold.shared = false; q.pop_front(); cv.notify_all(); touch_use(); return true; }
                    } else if (mu.try_lock_shared()) {
                        int f = free->load();
                        while (f > 0 && !free->compare_exchange_weak(f, f - 1)) {}
                        if (f > 0) { hold.m = &mu; hold.shared = true; hold.free = free; q.pop_front(); cv.notify_all(); touch_use(); return true; }
                        mu.unlock_shared();
                    }
                }
                const int ahead = (int)(std::find(q.begin(), q.end(), me) - q.begin());
                if (on_wait && ahead != shown) { shown = ahead; l.unlock(); on_wait(ahead); l.lock(); }
                if ((gone && gone()) || std::chrono::steady_clock::now() > until) {
                    q.erase(std::find(q.begin(), q.end(), me));
                    cv.notify_all();
                    return false;
                }
                cv.wait_for(l, std::chrono::milliseconds(20));
            }
        }
    } line;
    auto reply_slots = [&]() -> std::atomic<int>* { return eng.slots.empty() ? nullptr : &eng.free_slots; };
    std::atomic<bool> loading{false};    // a model is being loaded (for the page's progress bar)
    std::function<bool()> load_abort;    // set while Find the fastest settings runs: true once it was cancelled, which
                                         // stops a load part-way (the load throws "cancelled")
    std::atomic<float> load_progress{0.0f};
    // Signs of life for the page while it waits (Find the fastest settings): words written since the start, and the
    // length of the prompt being read now (0: none). Counted where the work is done, so they stand still if it does.
    std::atomic<long long> work_words{0}, work_reading{0};

    // tierlm's own models folder: "models" next to it (or --models). Downloads always go there, and its models are
    // always listed (ids "@tierlm/<path>"), whichever folder is chosen for browsing (LM Studio's, say).
    std::error_code own_ec;
    const fs::path own_models = fs::absolute(fs::u8path(a.models_given ? a.models : std::string("models")), own_ec).lexically_normal();
    // The models folder: --models if given, else the one saved last time, else "models".
    json settings = read_settings(a.settings);
    // The settings are read and changed from several request threads (a load, the tuner, the network and workspace
    // choices): every change and every read after startup takes this lock (two at once corrupted the map, and two
    // saves at once could leave a file that didn't parse, losing the API key and the tuned settings).
    std::recursive_mutex settings_mu;
    auto sget = [&](const char* k) { std::lock_guard<std::recursive_mutex> sl(settings_mu); return settings.value(k, std::string()); };
    auto sflag = [&](const char* k) { std::lock_guard<std::recursive_mutex> sl(settings_mu); return settings.value(k, false); };
    // Apps' conversations longer than the context are made to fit unless switched off (on by default since 0.8.8)
    auto api_fit = [&] { std::lock_guard<std::recursive_mutex> sl(settings_mu); return settings.value("api_trim_oldest", true); };
    // The model's thinking, kept for apps that send its replies back without it (think_memo.h). Off unless
    // "api_keep_thinking" is true (the API panel): the reasoning then stays in the conversation, which is what Qwen's
    // templates do by default, and takes its room in the context (five puzzle questions to Qwen4-35B-A3B with thinking
    // on: 3,548 tokens in the fifth prompt against 1,280), where 0.9.7 and most apps leave it out.
    think_memo::Memo think_kept;
    std::atomic<bool> think_kept_told{false};
    auto api_keep = [&] { std::lock_guard<std::recursive_mutex> sl(settings_mu); return settings.value("api_keep_thinking", false); };
    // Openings saved on the drive (prompt_cache.h): tierlm-cache next to the settings file, up to prompt_cache_gb
    // (settings; default 8, 0 turns it off). TIERLM_PROMPT_CACHE_GB / TIERLM_PROMPT_CACHE_MIN (tokens) override.
    {
        eng.pc_dir = fs::absolute(fs::u8path(a.settings)).parent_path() / "tierlm-cache";
        double gb = 8;
        { std::lock_guard<std::recursive_mutex> sl(settings_mu); if (settings.contains("prompt_cache_gb") && settings["prompt_cache_gb"].is_number()) gb = settings["prompt_cache_gb"].get<double>(); }
        if (const char* e = std::getenv("TIERLM_PROMPT_CACHE_GB")) gb = std::atof(e);
        eng.pc_limit = gb > 0 ? (uint64_t)(gb * 1073741824.0) : 0;
        if (const char* e = std::getenv("TIERLM_PROMPT_CACHE_MIN")) eng.pc_min = (size_t)std::max(16, std::atoi(e));
        pcache::tidy(eng.pc_dir);                                    // (leftovers of a write that was cut short)
    }
    auto smodels = [&] { std::lock_guard<std::recursive_mutex> sl(settings_mu); return settings.value("models", json::object()); };
    std::atomic<bool> recursive{settings.value("recursive", true)};   // (read by the model list without the lock)
    if (!a.models_given && settings.contains("models_folder") && settings["models_folder"].is_string()) {
        std::error_code ec;
        const std::string saved = settings["models_folder"];
        if (fs::is_directory(fs::u8path(saved), ec)) a.models = saved;
    }
    std::fprintf(stderr, "tierlm %s\nmodels folder: %s\n", TIERLM_VERSION, a.models.c_str());
    if (a.detailed || g_logf) {                                     // this PC, for whoever reads the log
        const SystemSpecs sp = system_specs();
        std::fprintf(stderr, "this PC: %s | %s | CPU engine: %s | NVIDIA driver %s, CUDA %s (tierlm's: %s)\n",
                     sp.os.c_str(), sp.cpu.c_str(), cpu_features().c_str(), sp.nvidia_driver.empty() ? "-" : sp.nvidia_driver.c_str(),
                     sp.cuda_driver.empty() ? "-" : sp.cuda_driver.c_str(), sp.cuda_runtime.empty() ? "-" : sp.cuda_runtime.c_str());
        for (size_t i = 0; i < tmem::dev_count(); ++i) {
            Device* d = tmem::dev_get(i);
            size_t fr = 0, tot = 0;
            tmem::dev_memory(d, &fr, &tot);
            std::fprintf(stderr, "  device %s (%s): %.1f GB, %.1f GB free\n", tmem::dev_name(d), tmem::dev_about(d), tot / 1e9, fr / 1e9);
        }
    }
    // A model file's id: its path inside the chosen folder, or "@tierlm/" + its path inside tierlm's own folder.
    auto model_key = [&](const std::string& p) -> std::string {
        std::error_code ec;
        const fs::path file = fs::weakly_canonical(fs::u8path(p), ec);
        auto inside = [&](const fs::path& root, std::string& out) {
            std::error_code e2;
            const std::string r = file.lexically_relative(fs::weakly_canonical(root, e2)).generic_u8string();
            if (e2 || r.empty() || r.compare(0, 2, "..") == 0) return false;
            out = r; return true;
        };
        std::string r;
        if (inside(fs::u8path(a.models), r)) return r;
        if (inside(own_models, r)) return "@tierlm/" + r;
        return fs::u8path(p).filename().u8string();
    };

    // Put away when idle: after the minutes set ("idle_eject_min" in the settings; 0, the default: never;
    // --idle-eject wins) with no reply and no load, the model is ejected to give its VRAM and RAM back to the PC's
    // other programs, and the next request (the page or an app, from any device) loads it again with the settings it
    // had. last_load says how; idle_out that it was put away (a manual Eject stays ejected).
    struct LastLoad {
        std::string path; LoadOptions o; int threads = 0, seed = -1; bool hot = false;
        int draft_max = 0, lookup = -1; bool spec_on = false, thinking = false; std::string effort;
    };
    LastLoad last_load;                  // (under mu)
    bool idle_out = false;               // (under mu)
    auto idle_minutes = [&]() -> int {
        if (a.idle_given) return a.idle_eject;
        std::lock_guard<std::recursive_mutex> sl(settings_mu);
        return settings.contains("idle_eject_min") && settings["idle_eject_min"].is_number_integer() ? std::max(0, settings["idle_eject_min"].get<int>()) : 0;
    };
    auto idle_name = [&] { return fs::u8path(last_load.path).filename().u8string(); };
    touch_use();

    // hot: keep the model's busiest experts in VRAM, from what tierlm learned about it before (MoE models, experts in RAM).
    auto load = [&](const std::string& path, const LoadOptions& opt, int threads, int seed, bool hot = true) {
        json info = describe_model(path);
        if (!info.value("supported", false)) throw std::runtime_error(info.value("reason", std::string("unsupported model")));
        idle_out = false;
        eng.save_usage(true);            // what the previous model learned
        eng.batch.finish();              // no replies run during a load (it holds the lock), so nothing is waiting
        eng.slots.clear(); eng.free_slots = 0;
        eng.spec.reset();
        eng.look.reset();
        eng.vision.reset(); eng.vision_file.clear();
        eng.path.clear();                // (until this load succeeds, no model is loaded: a failed load used to leave the old name)
        eng.model.reset();               // free the old model (and its GPU memory) first
        eng.cached.clear();
        eng.saved.clear();
        auto t0 = Clock::now();
        eng.tok = Tokenizer::from_gguf(path);
        { std::lock_guard<std::mutex> lk(eng.prompt_toks.mu); eng.prompt_toks.text.clear(); eng.prompt_toks.ids.clear(); eng.prompt_toks.marks.clear(); }
        eng.rec_sampling = info.value("sampling", json::object());
        LoadOptions o = opt;
        const int uL = info.value("layers", 0), uE = info.value("experts", 0);
        eng.usage.clear(); eng.usage_path.clear(); eng.usage_dirty = false; eng.hot_L = uL; eng.hot_E = uE;
        if (uE > 0 && uL > 0) {
            eng.usage_path = usage_file(a.settings, path);
            if (!read_usage(eng.usage_path, uL, uE, eng.usage)) eng.usage.assign((size_t)uL * uE, 0.0f);
            double tot = 0; for (float v : eng.usage) tot += v;
            if ((hot || o.live_hot) && tot > 0) o.expert_usage = eng.usage;
            else if (o.live_hot) {       // nothing learned yet: an even start (each layer the same share), the conversation does the rest
                o.expert_usage.assign((size_t)uL * uE, 0.0f);
                for (int l = 0; l < uL; ++l) for (int e = 0; e < uE; ++e) o.expert_usage[(size_t)l * uE + e] = 1.0f - 1e-4f * e;
            }
            eng.usage_saved = Clock::now();
        }
        // the VRAM this model needs beyond its weights, measured at the first load (see LoadOptions::vram_reserve_mb)
        if (o.vram_note.empty()) o.vram_note = usage_file(a.settings, path) + ".vram";
        o.progress = [&](float f) { load_progress = f; if (load_abort && load_abort()) throw std::runtime_error("cancelled"); };
        load_progress = 0.0f;
        loading = true;
        struct Done { std::atomic<bool>& b; ~Done() { b = false; } } done{loading};
        if (o.parallel > 1 && info.value("one_at_a_time", false)) {
            std::fprintf(stderr, "connections: this kind of model writes one reply at a time: loaded with 1 instead of %d, other requests wait their turn\n", o.parallel);
            if (o.max_ctx > 0) o.max_ctx /= o.parallel;
            o.parallel = 1;
        }
        eng.model = Model::load(path, o);
        eng.ctx_per = eng.model->max_ctx();
        if (o.parallel > 1) {            // several connections: each gets its share of the cache
            eng.slots.resize(o.parallel);
            eng.free_slots = o.parallel;
            eng.ctx_per = eng.model->seq_ctx();
            eng.batch.start(eng.model.get(), &eng.threads);
            std::fprintf(stderr, "connections: %d at once, %d tokens of context each\n", o.parallel, eng.ctx_per);
        }
        // Each guess an MoE model checks pulls in its own experts, so shorter guesses pay off there
        // (Qwen3.6-35B-A3B, RTX 3070 laptop: 35 tok/s with 1 or 2, 28 with 3); dense models do best with 3.
        if (eng.draft_max <= 0) eng.draft_max = eng.model->hparams().is_moe() ? 2 : 3;
        if (opt.mtp) eng.spec = eng.make_spec(eng.draft_max);      // (no draft layer: guesses from the VRAM experts, if split)
        // (said plainly: a DFlash drafter beside the model guesses nothing when this load has speculative decoding off,
        //  e.g. a saved "Find the fastest settings" result that measured guessing slower; replies then show only prompt lookup)
        if (!opt.mtp && opt.dflash && !dflash_companion(path).empty())
            std::fprintf(stderr, "speculative decoding: OFF for this load, so the DFlash drafter in %s isn't used (turn on Speculative "
                                 "in the model's settings; a saved Find the fastest settings result may have turned it off)\n",
                         dflash_companion(path).c_str());
        if (eng.spec && !eng.model->has_mtp() && !eng.model->has_dflash())
            std::fprintf(stderr, "speculative decoding: guesses from the experts in VRAM, %d per check\n", eng.draft_max);
        eng.spec_changed();
        // Its eyes: an mmproj (vision) file in the same folder, for models that read images (Qwen3.5 / 3.6 and
        // Flash-Next, whose n-grams read an image's places as its image token; tests/tiny_flashnext_vision.py).
        if (eng.model->has_positions3()) {
            const fs::path vf = vision_file_for(path, eng.model->hparams().n_embd, a.models);
            if (!vf.empty()) {
                try {
                    // with the chat model's own GPU (on it, or helping), never another chip
                    const auto& gp = eng.model->placement().gpus;
                    const std::string where = gp.empty() ? std::string("auto") : "auto:" + gp[0].name;
                    eng.vision = Vision::load(vf.u8string(), where);
                    eng.vision_file = vf.filename().u8string();
                    std::fprintf(stderr, "vision: %s on %s (%.0f MB)\n", eng.vision_file.c_str(), eng.vision->device_name().c_str(),
                                 eng.vision->weight_bytes() / 1048576.0);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "vision: %s could not be loaded: %s\n", vf.filename().u8string().c_str(), e.what());
                }
            }
        }
        eng.chat = detect_chat(eng.tok);
        think_kept.clear(); think_kept_told = false;             // (another model: its replies' thinking is its own)
        eng.tool_fmt = agent::detect_tool_fmt(eng.tok.chat_template());
        eng.identity = harmony::identity_of(eng.tok.chat_template());
        {
            const std::string& ct = eng.tok.chat_template();
            eng.think_switch = eng.chat == ChatFmt::ChatML && ct.find("enable_thinking") != std::string::npos;
            eng.qwen_family = eng.chat == ChatFmt::ChatML && qwen::is_family(ct);
            eng.qwen_effort = eng.qwen_family && qwen::has_effort(ct);
            eng.qwen4 = eng.chat == ChatFmt::ChatML && qwen::is_qwen4(ct);
            // (special tokens a message's text may spell out, read there as plain text: messages.h, literal_specials)
            eng.specials.clear();
            for (const auto& [sp, id] : eng.tok.added_tokens()) {
                const int ty = eng.tok.token_type(id);
                const bool markup = sp.size() >= 3 && ((sp.front() == '<' && sp.back() == '>') || (sp.front() == '[' && sp.back() == ']'));
                if (ty == 3 || (ty == 4 && markup)) eng.specials.push_back(sp);
            }
            // (its generation prompt ends with '<think>\\n' }}, as Qwen3.5 and later do, and Nemotron 3.5's
            // '<|im_start|>assistant\\n<think>\\n' }})
            eng.think_starts = eng.think_switch &&
                std::regex_search(ct, std::regex(R"(<think>(\\n|\n)'\s*\}\})"));
            if (eng.chat == ChatFmt::Muse) eng.think_switch = true;   // (its reasoning strength; off is the lowest, 8)
            if (eng.chat == ChatFmt::Gemma4 || eng.chat == ChatFmt::Inkling) eng.think_switch = true;   // (<|think|> in the system turn; Inkling: its effort)
            if (eng.qwen4) eng.think_switch = eng.think_starts = true;   // (its reply turn opens "<think>", and closes it when off)
            if (eng.chat == ChatFmt::Glm) {               // GLM: enable_thinking; GLM-4.7's reply turn opens the thinking itself
                eng.glm_layout = glm::layout_of(ct);
                eng.think_switch = true;
                eng.think_starts = eng.glm_layout == glm::Layout::v47;
            }
            if (eng.chat == ChatFmt::DeepSeek) {          // V3.1 has a thinking switch; R1 always starts by thinking
                eng.think_switch = ct.find("</think>") != std::string::npos && ct.find("thinking") != std::string::npos;
                eng.think_starts = eng.think_switch || ct.find("<think>\\n") != std::string::npos;
            }
            const json ms = smodels();
            std::error_code ec;
            const std::string rel = model_key(path);
            const json saved = ms.contains(rel) && ms[rel].is_object() ? ms[rel] : json::object();
            eng.thinking = saved.value("thinking", false);   // off unless turned on (quicker replies; apps can still ask)
            eng.effort = saved.value("effort", std::string("medium"));
        }
        eng.path = path;
        eng.name = model_display_name(gguf_string(path, "general.name"), path);
        {   // which saved openings fit this load: the file (name, size, date), and what changes the numbers kept
            std::error_code ec;
            const fs::path mp = fs::u8path(path);
            const auto sz = fs::file_size(mp, ec);
            const auto mt = fs::last_write_time(mp, ec).time_since_epoch().count();
            eng.pc_identity = "1|" + mp.filename().u8string() + "|" + std::to_string((unsigned long long)sz) + "|" + std::to_string((long long)mt) +
                              "|" + eng.model->arch() + "|kv " + eng.model->kv_type() + "|used " + std::to_string(eng.model->hparams().n_expert_used) +
                              "|mtp " + (eng.model->has_mtp() ? "1" : "0") + (eng.model->has_dflash() ? "|dflash 1" : "");
        }
        eng.threads = threads > 0 ? threads : a.threads;
        eng.seed = seed;
        if (seed >= 0) eng.rng.seed((uint32_t)seed);
        eng.load_s = since(t0);
        const Placement& pl = eng.model->placement();
        std::string where;                      // how much is in RAM: it decides the speed, and it can change with the context
        if (pl.all_on_gpu()) where = ", all on the GPU";
        else if (eng.model->on_gpu() && pl.cpu_weights + pl.pool_bytes > 0) {
            char b[160];
            std::snprintf(b, sizeof b, ", %.1f GB in RAM (%d of %d layers' attention and %d of %d %s in VRAM)", (pl.cpu_weights + pl.pool_bytes) / 1e9,
                          pl.attn_gpu, pl.layers, pl.ffn_gpu + pl.ffn_lent, pl.layers, eng.model->hparams().is_moe() ? "layers' experts" : "feed-forwards");
            where = b;
        }
        std::fprintf(stderr, "loaded %s (%s, %s chat format) on %s%s in %.1fs\n", path.c_str(), eng.model->arch().c_str(),
                     chat_fmt_name(eng.chat), eng.model->device_name().c_str(), where.c_str(), eng.load_s);
        if (pl.ram_short())
            std::fprintf(stderr, "RAM: this model keeps %.1f GB in RAM but only %.1f GB was free, so the system will move memory to disk and "
                         "replies will be slow. Close other programs (or restart the PC) and load it again.\n", pl.ram_need / 1e9, pl.ram_free / 1e9);
        // Where each expert is, for the share of each reply's expert work done in VRAM: the hot experts, or whole
        // expert layers. Nothing (and no share) for a model all in VRAM or all in RAM. Reset at every load, so a
        // load without hot experts doesn't keep the last one's.
        eng.in_vram.clear(); eng.hot_share = 0;
        eng.picks = eng.picks_vram = 0;
        const bool some_vram = pl.hot_experts > 0 || pl.ffn_gpu > 0;
        if (uL > 0 && uE > 0 && some_vram && pl.ffn_gpu < pl.layers && eng.usage.size() == (size_t)uL * uE) {
            eng.in_vram.assign((size_t)uL * uE, 0);
            for (int l = 0; l < uL; ++l) {
                if (l < (int)pl.ffn_vram.size() && pl.ffn_vram[l]) for (int e = 0; e < uE; ++e) eng.in_vram[(size_t)l * uE + e] = 1;
                else if (l < (int)pl.hot.size()) for (int e : pl.hot[l]) if (e >= 0 && e < uE) eng.in_vram[(size_t)l * uE + e] = 1;
            }
        }
        if (pl.hot_experts > 0) {
            int split = 0; for (size_t l = 0; l < pl.hot.size(); ++l) split += !pl.hot[l].empty() && !pl.ffn_vram[l];
            // How much of the past expert work the VRAM experts would have done: what the CPU is spared.
            double all = 0, in_vram = 0;
            for (int l = 0; l < uL && (size_t)l < pl.hot.size(); ++l) {
                for (int e = 0; e < uE; ++e) all += eng.usage[(size_t)l * uE + e];
                if (l < (int)pl.ffn_vram.size() && pl.ffn_vram[l])
                    for (int e = 0; e < uE; ++e) in_vram += eng.usage[(size_t)l * uE + e];
                else
                    for (int e : pl.hot[l]) in_vram += eng.usage[(size_t)l * uE + e];
            }
            eng.hot_share = all > 0 ? in_vram / all : 0;
            std::fprintf(stderr, "hot experts: %d of %d experts in VRAM, chosen from earlier use (%d layers split between VRAM and RAM); "
                         "they did %.0f%% of the expert work so far\n", pl.hot_experts, uL * uE, split, 100 * eng.hot_share);
        }
        last_load = LastLoad{};
        last_load.path = path; last_load.o = opt; last_load.threads = threads; last_load.seed = seed; last_load.hot = hot;
        touch_use();
    };
    // Load settings from a /api/load body (or the settings saved for a model).
    auto load_options = [&](const json& body) {
        LoadOptions o;
        // (0.9.11) fast cores first, for the CPU engine's threads: "fast" or "all" (the default); see fast_cpus()
        {
            static const bool env_fast = std::getenv("TIERLM_CPU_CORES") && !std::strcmp(std::getenv("TIERLM_CPU_CORES"), "fast");
            const std::string cc = body.value("cpu_cores", std::string());
            set_fast_cores(cc == "fast" || (cc.empty() && env_fast));
            std::string what;
            if (fast_cores_on() && !fast_cpus(&what).empty()) std::fprintf(stderr, "CPU threads: on the fast cores first (%s)\n", what.c_str());
        }
        o.device = body.value("device", std::string("auto"));
        o.max_ctx = body.value("ctx", a.ctx);
        if (body.contains("flash_attn")) o.flash_attn = body.value("flash_attn", true) ? 1 : 0;
        if (body.contains("kv_type")) o.kv_type = body.value("kv_type", std::string("f16"));   // f16, f32, q8_0, q5_0, q4_0
        o.batch = body.value("batch", 0);
        o.experts_used = body.value("experts_used", 0);
        o.vram_budget_mb = body.value("vram_limit_mb", 0);
        o.ram_keep_mb = body.value("ram_keep_mb", 0);
        o.split_mode = body.value("split_mode", std::string("auto"));
        o.mtp = body.value("speculative", false);      // load the MTP draft block for speculative decoding
        o.dflash = body.value("dflash", true);         // ...or a DFlash 2 drafter beside the model, when there is one (0.9.11)
        o.live_hot = body.value("live_experts", false);  // VRAM experts follow the conversation (see LoadOptions::live_hot)
        o.lend_vram = body.value("lend_vram", true);     // (0.9.13) VRAM lent to experts (see LoadOptions::lend_vram)
        o.bf16_q8 = body.value("bf16_q8", true);         // (engine) BF16 product weights read as Q8_0 (see LoadOptions::bf16_q8)
        // The engine writes every reply: no setting. ("engine", "engine_v2" and
        // "engine_v2_drafter" of older pages, scripts and saved settings are ignored.) "engine_v2_accept" (default false):
        // see TIERLM_Q4X_CARD_SAMPLING.
        eng.v2 = !engine_families().empty();
        eng.dev_accept = eng.v2 && body.value("engine_v2_accept", false);
        // How many guesses a check has: by what each costs on this PC (the default), or the older rule where Find the
        // fastest settings measured that one faster for this model (saved with its settings). TIERLM_DRAFT_COST wins.
        eng.draft_cost = body.value("draft_cost", true);
        // the page's "Split context memory" setting (every model), then what Find the fastest settings measured for this one
        {
            const std::string cs = body.value("context_split", std::string());
            o.kv_split = sget("kv_split") == "off" ? 0 : cs == "on" ? 1 : cs == "off" ? 2 : -1;
        }
        // The SSD tier: the folder chosen in the setup screen (for every model), and whether to use it ("ssd": false
        // keeps everything in RAM, as before 0.8.2).
        o.ssd_dir = sget("ssd_dir");
        if (body.contains("ssd")) o.ssd = body.value("ssd", true) ? -1 : 0;
        // Connections: replies written at once. The context length is per connection, so the cache holds that many.
        o.parallel = std::max(1, std::min(64, body.value("connections", 1)));
        if (o.parallel > 1 && o.max_ctx > 0) o.max_ctx = (int)std::min<long long>((long long)o.max_ctx * o.parallel, INT_MAX);
        return o;
    };
    httplib::Server svr;
    Activity activity;                                              // (the Activity view: replies from every app)
    if (a.detailed)                                                 // each request (not the page's own polling)
        svr.set_logger([](const httplib::Request& req, const httplib::Response& res) {
            if (req.method == "GET" && (req.path.rfind("/api/", 0) != 0 || req.path == "/api/progress" || req.path == "/api/log" || req.path == "/api/activity" || req.path == "/api/info")) return;
            std::fprintf(stderr, "request: %s %s -> %d\n", req.method.c_str(), req.path.c_str(), res.status);
        });
    // (files are never taken for scripts or styles by a browser, and another site's page can't embed tierlm's replies)
    svr.set_default_headers({{"X-Content-Type-Options", "nosniff"}, {"Cross-Origin-Resource-Policy", "same-origin"}});
    // Requests waiting in line each hold a thread, so the pool is bigger than httplib's default (the CPU count):
    // with 8 apps waiting, the page and status requests must still get through.
    svr.new_task_queue = [] { return new httplib::ThreadPool(32, 256); };
    // The largest request body taken (a long conversation with images is a few tens of MB): without a limit, one
    // request from the network could fill the computer's memory.
    svr.set_payload_max_length((size_t)256 << 20);

    svr.Get("/", [&](const httplib::Request&, httplib::Response& res) {
        if (a.no_web) {                                                    // --no-web: the API only, so its status page
            res.set_redirect("/v1");
            return;
        }
        std::string page = read_file(a.web + "/index.html");
        if (page.empty()) {
            res.status = 404;
            res.set_content("web/index.html not found. Run the server from the tierlm folder, or pass --web <folder>.", "text/plain");
            return;
        }
        res.set_content(page, "text/html; charset=utf-8");
    });
    // The one script the page loads besides itself (bundled, so maths shows without the internet). A fixed name:
    // nothing else in the folder is served.
    // The benchmark page (its own tab): speed and a fixed set of questions, with the runs kept on this PC.
    for (const char* f : {"/bench", "/bench-data.js"}) {
        const std::string name = f;
        svr.Get(f, [&, name](const httplib::Request&, httplib::Response& res) {
            if (a.no_web) { res.set_redirect("/v1"); return; }
            const bool page = name == "/bench";
            const std::string body = read_file(a.web + (page ? "/bench.html" : "/bench-data.js"));
            if (body.empty()) { res.status = 404; res.set_content("not found in the web folder", "text/plain"); return; }
            res.set_content(body, page ? "text/html; charset=utf-8" : "application/javascript; charset=utf-8");
        });
    }
    // The page's fonts (Inter Tight and JetBrains Mono, SIL Open Font License, web/fonts): fixed names, nothing else
    for (const char* f : {"inter-tight-latin-400-normal", "inter-tight-latin-500-normal", "inter-tight-latin-600-normal",
                          "inter-tight-latin-700-normal", "jetbrains-mono-latin-400-normal", "jetbrains-mono-latin-500-normal",
                          "jetbrains-mono-latin-700-normal"}) {
        const std::string name = f;
        svr.Get("/fonts/" + name + ".woff2", [&, name](const httplib::Request&, httplib::Response& res) {
            const std::string body = read_file(a.web + "/fonts/" + name + ".woff2");
            if (body.empty()) { res.status = 404; res.set_content("not found in the web folder", "text/plain"); return; }
            res.set_header("Cache-Control", "max-age=86400");
            res.set_content(body, "font/woff2");
        });
    }
    // Saved benchmark runs: tierlm-bench.json next to the settings. Any device can read them; only this computer
    // adds or removes (like the settings).
    static std::mutex bench_mu;
    const std::string bench_file = [&] { std::error_code ec; return (fs::absolute(fs::u8path(a.settings), ec).parent_path() / "tierlm-bench.json").u8string(); }();
    svr.Get("/api/benchruns", [&, bench_file](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lk(bench_mu);
        json j = json::parse(read_file(bench_file), nullptr, false);
        res.set_content(dump(j.is_array() ? j : json::array()), "application/json; charset=utf-8");
    });
    svr.Post("/api/benchruns", [&, bench_file](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) { res.status = 403; res.set_content("{\"error\":\"only this computer saves benchmark runs\"}", "application/json; charset=utf-8"); return; }
        json body = json::parse(req.body, nullptr, false);
        if (!body.is_object()) { res.status = 400; res.set_content("{\"error\":\"bad request\"}", "application/json; charset=utf-8"); return; }
        std::lock_guard<std::mutex> lk(bench_mu);
        json runs = json::parse(read_file(bench_file), nullptr, false);
        if (!runs.is_array()) runs = json::array();
        if (body.contains("delete")) {                      // {"delete": id}
            const std::string id = body.value("delete", std::string());
            json kept = json::array();
            for (auto& r : runs) if (r.value("id", std::string()) != id) kept.push_back(r);
            runs = kept;
        } else if (body.contains("run") && body["run"].is_object()) {
            runs.push_back(body["run"]);
            while (runs.size() > 200) runs.erase(runs.begin());        // the newest 200
        }
        write_settings(bench_file, runs);
        res.set_content(dump({{"ok", true}, {"count", runs.size()}}), "application/json; charset=utf-8");
    });
    svr.Get("/vendor/katex.min.js", [&](const httplib::Request&, httplib::Response& res) {
        std::string js = read_file(a.web + "/vendor/katex.min.js");
        if (js.empty()) { res.status = 404; return; }
        res.set_header("Cache-Control", "max-age=86400");
        res.set_content(js, "text/javascript; charset=utf-8");
    });

    json last_info = {{"loaded", false}, {"version", TIERLM_VERSION}};
    std::mutex info_mu;                  // guards last_info: read while a reply runs, by requests that didn't get the model's lock
    auto info_copy = [&] { std::lock_guard<std::mutex> g(info_mu); return last_info; };
    auto info_set = [&](const json& j) { std::lock_guard<std::mutex> g(info_mu); last_info = j; };
    svr.Get("/api/info", [&](const httplib::Request&, httplib::Response& res) {
        // While a reply is streaming or a model is loading, answer from the last snapshot instead of waiting.
        std::unique_lock<std::shared_timed_mutex> lk(mu, std::try_to_lock);
        if (!lk.owns_lock()) {
            json j = info_copy(); j["busy"] = true; j["waiting"] = line.waiting();
            // replies running now: readable while replies hold the lock shared, not while a load or unload holds it
            std::shared_lock<std::shared_timed_mutex> sl(mu, std::try_to_lock);
            if (sl.owns_lock() && !eng.slots.empty()) j["active"] = (int)eng.slots.size() - eng.free_slots.load();
            res.set_content(dump(j), "application/json; charset=utf-8"); return;
        }
        if (!eng.model) {
            json none = {{"loaded", false}, {"version", TIERLM_VERSION}, {"idle_eject_min", idle_minutes()}, {"idle_fixed", a.idle_given}};
            none["kv_split"] = sget("kv_split") == "off" ? "off" : "auto";
            if (idle_out) none["idle_out"] = idle_name();                // put away for being idle: the next request loads it again
            info_set(none); res.set_content(dump(none), "application/json; charset=utf-8"); return;
        }
        const auto& hp = eng.model->hparams();
        size_t free = 0, total = 0;
        eng.model->device_memory(free, total);
        json j = {
            {"loaded", true}, {"path", eng.path},
            {"name", eng.name.empty() ? fs::u8path(eng.path).stem().u8string() : eng.name}, {"arch", eng.model->arch()},
            {"chat_format", chat_fmt_name(eng.chat)}, {"moe", hp.is_moe()}, {"sampling", eng.rec_sampling},
            {"layers", hp.n_layer}, {"experts", hp.n_expert}, {"experts_used", hp.n_expert_used},
            {"vocab", hp.n_vocab}, {"ctx", eng.slots.empty() ? eng.model->max_ctx() : eng.ctx_per}, {"n_past", eng.model->n_past()},
            {"connections", std::max<int>(1, (int)eng.slots.size())},
            {"device", eng.model->device_name()}, {"on_gpu", eng.model->on_gpu()}, {"threads", eng.threads},
            {"device_type", eng.model->integrated_gpu() ? "igpu" : eng.model->on_gpu() ? "gpu" : "cpu"},
            {"weights_bytes", eng.model->weights_bytes()}, {"kv_bytes", eng.model->kv_bytes()},
            {"device_free", free}, {"device_total", total}, {"vram_limit", (long long)eng.model->vram_limit_mb() << 20},   // (0: no limit)
            // everything on the first card, by who has it (see Model::vram_now)
            {"vram", [&]() -> json {
                 const auto v = eng.model->vram_now();
                 if (v.total <= 0) return nullptr;
                 return json{{"total", v.total}, {"free", v.free}, {"known", v.mine >= 0}, {"weights", v.weights}, {"lent", v.lent}, {"lent_experts", v.lent_n},
                             {"kv", v.kv}, {"kv_full", v.kv_full}, {"work", v.work}};
             }()},
            // everything this program uses now, every kind together: the cards in use, RAM, and what is read from the drive (the page's one line)
            {"mem", [&]() -> json {
                 const auto c = eng.model->cards_now();
                 const auto& pl = eng.model->placement();
                 return json{{"vram", c.used}, {"vram_total", c.total}, {"vram_exact", c.exact}, {"ram", process_ram_bytes()}, {"ssd", pl.ssd_weights + pl.file_rest}};
             }()},
            {"kv_type", eng.model->kv_type()}, {"flash_attn", eng.model->flash_attn()}, {"flash_attn_writing", eng.model->flash_attn()}, {"load_s", eng.load_s},
            {"batch", eng.model->batch()}, {"experts_default", eng.model->experts_default()}, {"seed", eng.seed},
            {"vram_weights", eng.model->placement().gpu_weights}, {"ram_weights", eng.model->placement().cpu_weights + eng.model->placement().pool_bytes}, {"ram_table", eng.model->ram_table_bytes()},
            {"expert_layers", eng.model->placement().expert_layers}, {"kv_on_gpu", eng.model->placement().kv_on_gpu}, {"all_on_gpu", eng.model->placement().all_on_gpu()}, {"attn_gpu", eng.model->placement().attn_gpu},
            {"ffn_gpu", eng.model->placement().ffn_gpu + eng.model->placement().ffn_lent}, {"kv_gpu_layers", eng.model->placement().kv_gpu_layers},
            {"kv_stream", eng.model->kv_stream()}, {"kv_streamed_bytes", eng.model->kv_streamed_bytes()},
            {"kv_staging_bytes", eng.model->kv_staging_bytes()},
            {"split_mode", eng.model->placement().mode},
            // A model split by whole layers with a 16- or 32-bit cache: would an 8-bit one make room for the layers
            // in RAM? (0.9.7; an 8-bit cache is 8.5 bits a number, practically the same quality.) Estimated: a layer
            // as the weights over the layers (the word table and head counted in: on the safe side), the cache freed
            // on the GPU's layers against the RAM layers' weights and 8-bit caches, with a tenth to spare.
            {"kv_hint", [&]() -> json {
                 const auto& pl = eng.model->placement();
                 const std::string kt = eng.model->kv_type();
                 const int L = hp.n_layer, in_ram = L - pl.ffn_gpu;
                 if (pl.mode != "layers" || (kt != "f16" && kt != "f32") || in_ram <= 0 || L <= 0 || pl.gpu_weights == 0) return nullptr;
                 const double bits = kt == "f32" ? 32.0 : 16.0, keep = 8.5 / bits;
                 const double kv_l = (double)eng.model->kv_bytes() / L, w_l = (double)eng.model->weights_bytes() / L;
                 const double freed = pl.kv_gpu_layers * kv_l * (1.0 - keep), per = (w_l + kv_l * keep) * 1.1;
                 const int fits = std::min(in_ram, (int)(freed / per));
                 if (fits <= 0) return nullptr;
                 return json{{"to", "q8_0"}, {"layers_in_ram", in_ram}, {"would_fit", fits}, {"freed_bytes", (uint64_t)freed}};
             }()},
            {"gpus", [&] {
                 json g = json::array();
                 for (const auto& x : eng.model->placement().gpus) g.push_back({{"name", x.name}, {"weights", x.weights}, {"kv", x.kv}, {"layers", x.layers}});
                 return g;
             }()},
            {"vision", eng.vision != nullptr}, {"vision_file", eng.vision_file},
            {"think_switch", eng.think_switch}, {"thinking", eng.thinking}, {"reasoning_effort", eng.chat == ChatFmt::Harmony ? eng.effort : std::string()},
            // (Qwen4: thinking off, or on at one of its efforts)
            {"think_level", !eng.qwen4 ? std::string() : !eng.thinking ? std::string("off") : eng.effort == "low" ? std::string("low") : eng.effort == "xhigh" ? std::string("xhigh") : std::string("high")},
            {"vision_device", eng.vision ? eng.vision->device_name() : std::string()}, {"image_tokens", eng.image_tokens_for(0)},
            {"speculative", eng.spec != nullptr}, {"draft_max", eng.draft_max}, {"lookup", eng.lookup_len()}, {"lookup_setting", eng.lookup}, {"has_draft_block", hp.n_nextn > 0},
            {"draft_cost", eng.spec && (eng.model->has_mtp() || eng.model->has_dflash()) && eng.spec->cost_mode()},   // (the guess rule)
            {"draft_adapt", eng.spec && eng.spec->adaptive() ? (eng.model->has_dflash() ? std::min(eng.spec->adaptive_most(), eng.model->dflash_config()->block - 1) : eng.spec->adaptive_most()) : 0},   // (guesses a check go up to this when they pay)
            {"fast_cores", [&] { std::string w; return fast_cores_on() && !fast_cpus(&w).empty() && eng.threads <= (int)fast_cpus().size() ? w : std::string(); }()}, {"mtp_loaded", eng.model->has_mtp()}, {"dflash", eng.model->dflash_path()}, {"self_draft", !eng.model->has_mtp() && !eng.model->has_dflash() && eng.can_guess()}, {"looped", eng.model->hparams().looped()}, {"ffn_vram", eng.model->placement().ffn_vram},
            {"hot_experts", eng.model->placement().hot_experts}, {"hot_share", eng.hot_share}, {"hot", eng.model->placement().hot},
            {"live_experts", eng.model->live_hot()},
            {"ssd_weights", eng.model->placement().ssd_weights + eng.model->placement().file_rest}, {"ssd_experts", eng.model->placement().file_rest_experts}, {"ssd_layers", eng.model->placement().ssd_layers}, {"ssd_ngram", eng.model->placement().ssd_ngram},
            {"ssd_file", eng.model->placement().ssd_file},
            {"live", [&] { const auto& s = eng.model->live_stats();
                           return json{{"picks", s.picks}, {"hits", s.hits}, {"swaps", s.swaps}, {"swap_ms", std::round(s.swap_ms)}}; }()},
            // Data movement between RAM and the GPU (0.9.7): see Model::Movement
            {"movement", [&] { const auto& m = eng.model->movement(); const auto& pl = eng.model->placement();
                               return json{{"moves", m.moves}, {"move_bytes", m.move_bytes}, {"move_ms", std::round(m.move_ms)},
                                           {"stream_steps", m.stream_steps}, {"stream_bytes", m.stream_bytes}, {"stream_ms", std::round(m.stream_ms)},
                                           // (the word table left out: it's always in RAM, and a word reads one row)
                                           {"ram_weights", pl.pool_bytes + pl.cpu_weights - std::min<uint64_t>(pl.cpu_weights, eng.model->ram_table_bytes())},
                                           {"ram_pinned", pl.pinned_weights - std::min<uint64_t>(pl.pinned_weights, eng.model->ram_table_bytes())},
                                           {"last", {{"moves", eng.last_moves}, {"bytes", eng.last_move_bytes}, {"ms", std::round(eng.last_move_ms)},
                                                     {"vram_pct", eng.last_vram_pct}}}}; }()},
            {"learned_tokens", [&] { double t = 0; for (float v : eng.usage) t += v; const int xl = eng.model->placement().expert_layers > 0 ? eng.model->placement().expert_layers : hp.n_layer;
                                   return xl * hp.n_expert_used > 0 ? (long long)(t / (xl * hp.n_expert_used)) : 0LL; }()},
            {"version", TIERLM_VERSION},
            // For "slower than expected" hints: system RAM now, and what Find the fastest settings measured here.
            {"ram_need_at_load", eng.model->placement().ram_need}, {"ram_free_at_load", eng.model->placement().ram_free},
            {"ram_short", eng.model->placement().ram_short()},
            {"prompt_cache", [&] { const pcache::Usage u = pcache::tidy(eng.pc_dir);
                                   return json{{"files", u.files}, {"bytes", u.bytes}, {"limit_bytes", eng.pc_limit}, {"min_tokens", eng.pc_min}}; }()},
            {"ram_free", [&] { size_t f = 0, t = 0; if (auto d = tmem::dev_by_type(DevType::Cpu)) tmem::dev_memory(d, &f, &t); return f; }()},
            {"tuned_tps", [&] {
                std::error_code ec;
                const std::string id = model_key(eng.path);
                const json ms = smodels();
                if (!ms.contains(id) || !ms[id].contains("tuned") || ms[id]["tuned"].value("approx", false)) return 0.0;   // (approximate: no reply is held against it)
                return ms[id]["tuned"].value("tps", 0.0);
            }()},
            {"tuned_real", [&] {                                     // (0.9.7: measured after a long prompt, see measure_real)
                const json ms = smodels();
                const std::string id = model_key(eng.path);
                return ms.contains(id) && ms[id].contains("tuned") && ms[id]["tuned"].value("real_use", false);
            }()},
            {"tuned_profile", [&] {                                  // (0.9.8: by kind of reply and length of chat, see measure_profile)
                const json ms = smodels();
                const std::string id = model_key(eng.path);
                return ms.contains(id) && ms[id].contains("tuned") && ms[id]["tuned"].contains("profile") ? ms[id]["tuned"]["profile"] : json();
            }()},
            {"fidelity", [&] {                                       // (0.9.12: the last fidelity check of this context memory type)
                const json ms = smodels();
                const std::string id = model_key(eng.path);
                if (!ms.contains(id) || !ms[id].contains("fidelity") || !ms[id]["fidelity"].is_object()) return json();
                const json f = ms[id]["fidelity"];
                return f.value("kv_type", std::string()) == eng.model->kv_type() ? f : json();
            }()},
            {"fidelity_on", !(std::getenv("TIERLM_FIDELITY") && std::getenv("TIERLM_FIDELITY")[0] == '0')},
            {"ssd_keep", [&] {                                       // (0.9.12: the SSD tier's keep set, ssd_keep.h)
                const SsdKeep::Stats k = eng.model->ssd_keep_stats();
                if (!k.budget) return json();
                return json{{"kept_bytes", k.kept_bytes}, {"budget", k.budget}, {"kept", k.kept}, {"experts", k.experts},
                            {"picks", k.picks}, {"hits", k.hits}};
            }()},
        };
        j["idle_eject_min"] = idle_minutes(); j["idle_fixed"] = a.idle_given; j["kv_split"] = sget("kv_split") == "off" ? "off" : "auto";
        if (!eng.model->kv_split_why().empty()) j["kv_split_why"] = eng.model->kv_split_why();
        // The sampling saved for this model (the page's sliders when it was loaded), for a page opened while it's loaded
        {
            const json ms = smodels(), m = ms.value(model_key(eng.path), json::object());
            json sv = json::object();
            if (m.is_object())
                for (const char* k : {"temperature", "top_k", "top_p", "min_p", "repeat_penalty", "presence_penalty", "sampling_from"})
                    if (m.contains(k)) sv[k] = m[k];
            j["saved_sampling"] = sv;
        }
        // (0.9.14) The engine settings and which engine writes replies, in builds with the new engine (others: unchanged)
        if (!engine_families().empty()) {
            j["new_engine_families"] = engine_families();
            j["engine_v2"] = eng.v2; j["engine_v2_accept"] = eng.dev_accept;
#if defined(TIERLM_ENGINE_SETTING)
            j["engine_running"] = eng.model->engine_running();
#endif
        }
        info_set(j);
        res.set_content(dump(j), "application/json; charset=utf-8");
    });

    // Hardware the engine can use, with memory, for the setup screen.
    svr.Get("/api/devices", [&](const httplib::Request&, httplib::Response& res) {
        json list = json::array();
        bool have_gpu = false;
        for (size_t i = 0; i < tmem::dev_count(); ++i) {
            Device* d = tmem::dev_get(i);
            size_t free = 0, total = 0;
            tmem::dev_memory(d, &free, &total);
            const char* type = "other";
            switch (tmem::dev_type(d)) {
                case DevType::Cpu:  type = "cpu"; break;
                case DevType::Gpu:  type = "gpu"; break;
                case DevType::Igpu: type = "igpu"; break;
                default: break;
            }
            if (std::strcmp(type, "gpu") == 0 || std::strcmp(type, "igpu") == 0) have_gpu = true;
            list.push_back({{"id", tmem::dev_name(d)}, {"description", tmem::dev_about(d)},
                            {"type", type}, {"backend", std::string(tmem::dev_maker(d))},
                            {"free", free}, {"total", total}});
        }
        json j = {{"devices", list}, {"threads", a.threads}, {"hw_threads", (int)std::thread::hardware_concurrency()},
                  {"cpu_features", cpu_features()}, {"fast_cores", [] { std::string w; fast_cpus(&w); return w; }()},
                  {"warnings", hardware_warnings(have_gpu)}, {"version", TIERLM_VERSION}};
        res.set_content(dump(j), "application/json; charset=utf-8");
    });

    // Everything Copy specs needs beyond /api/info: this computer (OS, CPU, RAM, every GPU with its VRAM, NVIDIA
    // driver and CUDA versions) and the model file (size on the drive, quantization). Answers while a reply runs.
    svr.Get("/api/specs", [&](const httplib::Request&, httplib::Response& res) {
        const SystemSpecs s = system_specs();
        json gpus = json::array();
        size_t ram_total = 0;
        for (size_t i = 0; i < tmem::dev_count(); ++i) {
            Device* d = tmem::dev_get(i);
            size_t free = 0, total = 0;
            tmem::dev_memory(d, &free, &total);
            const auto t = tmem::dev_type(d);
            if (t == DevType::Cpu) { ram_total = total; continue; }
            if (t != DevType::Gpu && t != DevType::Igpu) continue;
            const std::string backend = std::string(tmem::dev_maker(d)), desc = tmem::dev_about(d);
            bool dup = false;
            for (auto& g : gpus)
                if (g["name"] == desc) { dup = true; if (backend == "CUDA" || backend == "ROCm") { g["id"] = tmem::dev_name(d); g["backend"] = backend; g["api"] = gpu_api_text(backend); } }
            if (!dup) gpus.push_back({{"id", tmem::dev_name(d)}, {"name", desc}, {"backend", backend}, {"api", gpu_api_text(backend)},
                                      {"vram", total}, {"integrated", t == DevType::Igpu}});
        }
        json j = {{"version", TIERLM_VERSION}, {"os", s.os}, {"cpu", s.cpu}, {"hw_threads", (int)std::thread::hardware_concurrency()},
                  {"cpu_features", cpu_features()}, {"ram_total", ram_total}, {"gpus", gpus},
                  {"nvidia_driver", s.nvidia_driver}, {"cuda_driver", s.cuda_driver}, {"cuda_runtime", s.cuda_runtime}};
        // The loaded model's file, from the last /api/info snapshot (no lock: a reply may be running).
        const json last = info_copy();
        const std::string path = last.value("path", std::string());
        if (last.value("loaded", false) && !path.empty()) {
            const json m = describe_model(path);
            j["model_file"] = m.value("file", std::string());
            j["model_bytes"] = m.value("bytes", (uint64_t)0);
            if (m.contains("parts")) j["model_parts"] = m["parts"];
            j["quant"] = model_quant(path);
        }
        res.set_content(dump(j), "application/json; charset=utf-8");
    });

    // Models in the models folder (and, if enabled, its subfolders, as LM Studio stores them), read from
    // their headers only (fast: no weights are loaded). "id" is the path relative to the folder.
    // Every .gguf in the models folder (subfolders too if enabled), described from its header.
    // For the setup screen's tree view (0.9.12): the quant as people name it, and whether a vision file goes with it
    auto tree_facts = [](json& m, const fs::path& p, const std::string& root) {
        if (!m.value("supported", false)) return;
        const std::string q = model_quant(p.u8string());
        if (!q.empty()) m["quant"] = q;
        if (m.value("embd", 0) > 0 && !vision_file_for(p.u8string(), m.value("embd", 0), root).empty()) m["vision"] = true;
    };
    auto scan_models = [&](bool& exists) {
        json list = json::array();
        std::error_code ec;
        const fs::path base = fs::u8path(a.models);
        std::error_code eo;
        const bool base_is_own = fs::equivalent(own_models, base, eo);   // (the chosen folder is tierlm's own)
        auto add = [&](const fs::path& p) {
            json m = describe_model(p.u8string());
            m["id"] = p.lexically_relative(base).generic_u8string();
            if (base_is_own) m["own"] = true;
            std::string sub = p.parent_path().lexically_relative(base).generic_u8string();
            m["folder"] = sub == "." ? "" : sub;
            tree_facts(m, p, a.models);
            list.push_back(m);
        };
        exists = fs::is_directory(base, ec);
        if (exists && recursive) {
            auto it = fs::recursive_directory_iterator(base, fs::directory_options::skip_permission_denied, ec);
            for (; !ec && it != fs::recursive_directory_iterator() && list.size() < 500; it.increment(ec)) {
                if (it.depth() > 4) { it.disable_recursion_pending(); continue; }
                std::error_code e2;
                if (it->is_regular_file(e2) && it->path().extension() == ".gguf" && !gguf_is_later_part(it->path().filename().u8string())) add(it->path());
            }
        } else if (exists) {
            for (const auto& f : fs::directory_iterator(base, ec))
                if (f.is_regular_file() && f.path().extension() == ".gguf" && !gguf_is_later_part(f.path().filename().u8string())) add(f.path());
        }
        // tierlm's own folder (where Get models puts downloads), when it's another folder: always listed, subfolders too
        std::set<std::string> seen;
        for (const auto& m : list) { std::error_code e2; seen.insert(fs::weakly_canonical(fs::u8path(a.models) / fs::u8path(m.value("id", std::string())), e2).u8string()); }
        std::error_code e3;
        if (!fs::equivalent(own_models, base, e3) && fs::is_directory(own_models, e3)) {
            auto it = fs::recursive_directory_iterator(own_models, fs::directory_options::skip_permission_denied, e3);
            for (; !e3 && it != fs::recursive_directory_iterator() && list.size() < 800; it.increment(e3)) {
                if (it.depth() > 4) { it.disable_recursion_pending(); continue; }
                std::error_code e2;
                if (!it->is_regular_file(e2) || it->path().extension() != ".gguf" || gguf_is_later_part(it->path().filename().u8string())) continue;
                if (!seen.insert(fs::weakly_canonical(it->path(), e2).u8string()).second) continue;   // (the chosen folder is inside it)
                json m = describe_model(it->path().u8string());
                m["id"] = "@tierlm/" + it->path().lexically_relative(own_models).generic_u8string();
                const std::string sub = it->path().parent_path().lexically_relative(own_models).generic_u8string();
                m["folder"] = "tierlm models" + (sub == "." ? std::string() : "/" + sub);
                m["own"] = true;
                tree_facts(m, it->path(), own_models.u8string());
                list.push_back(m);
            }
        }
        return list;
    };
    svr.Get("/api/models", [&](const httplib::Request&, httplib::Response& res) {
        bool exists = false;
        json list = scan_models(exists);
        std::error_code ec;
        const fs::path base = fs::u8path(a.models);
        json suggest = json::array();
        for (const auto& f : known_model_folders()) {
            std::error_code e2;
            if (!fs::equivalent(fs::u8path(f), base, e2)) suggest.push_back({{"name", "LM Studio models"}, {"folder", f}});
        }
        json per_model = smodels();
        std::string current;                  // (the model's path; while a load or unload holds the lock, the last snapshot's)
        {
            std::shared_lock<std::shared_timed_mutex> sl(mu, std::try_to_lock);
            current = sl.owns_lock() ? eng.path : info_copy().value("path", std::string());
        }
        json j = {{"folder", fs::absolute(base, ec).make_preferred().u8string()}, {"exists", exists}, {"recursive", recursive.load()},
                  {"models", list}, {"default_ctx", a.ctx}, {"current", current}, {"suggestions", suggest},
                  {"saved", per_model}, {"last_model", sget("last_model")}, {"pc", this_pc()}, {"version", TIERLM_VERSION}, {"bundled", json::array()},
#ifdef _WIN32
                  {"can_pick", true},
#else
                  {"can_pick", false},
#endif
        };
        if (!engine_families().empty()) j["new_engine_families"] = engine_families();   // (0.9.14: the page's "Engine" setting)
        res.set_content(dump(j), "application/json; charset=utf-8");
    });

    // Change the models folder. Saved for next time.
    // Where downloads go (0.9.12): the models folder chosen on the setup screen, or tierlm's own when there's none.
    auto dl_root = [&]() -> fs::path {
        std::string m;
        { std::lock_guard<std::recursive_mutex> sl(settings_mu); m = a.models; }
        std::error_code ec;
        const fs::path p = fs::u8path(m);
        if (!m.empty() && fs::is_directory(p, ec)) return fs::absolute(p, ec).lexically_normal();
        return own_models;
    };

    svr.Post("/api/folder", [&](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded()) { res.status = 400; res.set_content(dump({{"error", "bad request"}}), "application/json; charset=utf-8"); return; }
        std::lock_guard<std::shared_timed_mutex> lk(mu);
        if (body.contains("recursive")) recursive = body.value("recursive", true);
        if (body.contains("folder")) {
            std::string f = body.value("folder", std::string());
            while (f.size() > 1 && (f.back() == ' ' || f.back() == '"')) f.pop_back();
            while (!f.empty() && (f.front() == ' ' || f.front() == '"')) f.erase(0, 1);
            std::error_code ec;
            if (f.empty() || !fs::is_directory(fs::u8path(f), ec)) {
                res.status = 400;
                res.set_content(dump({{"error", "folder not found: " + f}}), "application/json; charset=utf-8");
                return;
            }
            std::lock_guard<std::recursive_mutex> sl(settings_mu);  // (downloads read it under this lock: dl_root)
            a.models = fs::absolute(fs::u8path(f), ec).make_preferred().u8string();
            settings["models_folder"] = a.models;
        }
        std::lock_guard<std::recursive_mutex> sl(settings_mu);
        settings["recursive"] = recursive.load();
        write_settings(a.settings, settings);
        res.set_content(dump({{"ok", true}, {"folder", a.models}, {"recursive", recursive.load()}}), "application/json; charset=utf-8");
    });

    // Native folder picker. It opens on the computer running tierlm, so only answer local requests.
    svr.Post("/api/pick-folder", [&](const httplib::Request& req, httplib::Response& res) {
#ifdef _WIN32
        if (req.remote_addr != "127.0.0.1" && req.remote_addr != "::1") {
            res.status = 403;
            res.set_content(dump({{"error", "the folder picker only works from the computer running tierlm"}}), "application/json; charset=utf-8");
            return;
        }
        bool cancelled = true;
        std::string f = pick_folder_windows(a.models, cancelled);
        res.set_content(dump({{"cancelled", cancelled}, {"folder", f}}), "application/json; charset=utf-8");
#else
        (void)req;
        res.status = 501;
        res.set_content(dump({{"error", "type the folder path instead (the picker is Windows only)"}}), "application/json; charset=utf-8");
#endif
    });

    // A model id from the page or the API, as a file inside the models folder (empty if it isn't one: only files
    // inside the models folder can be loaded).
    auto model_file = [&](const std::string& id_in) -> std::filesystem::path {
        std::error_code ec;
        const bool own = id_in.rfind("@tierlm/", 0) == 0;                 // in tierlm's own folder
        const std::string id = own ? id_in.substr(8) : id_in;
        const fs::path root = own ? own_models : std::filesystem::u8path(a.models);
        const auto base = std::filesystem::weakly_canonical(root, ec);
        const auto file = std::filesystem::weakly_canonical(root / std::filesystem::u8path(id), ec);
        auto rel = file.lexically_relative(base);
        if (ec || rel.empty() || rel.begin()->string() == ".." || !std::filesystem::is_regular_file(file, ec)) return {};
        return file;
    };

    // A model on the command line: loaded now, with the flags as its settings (the names /api/load takes). --saved
    // starts from what is saved for this model, so a setup found on the page can be started from a console.
    if (!a.model.empty()) {
        std::error_code ec;
        fs::path file = fs::u8path(a.model);
        std::string id;                                                    // its name in the models folder, when it has one
        if (!fs::is_regular_file(file, ec)) { id = a.model; file = model_file(id); }
        else id = model_key(file.u8string());
        // (the window's lines go through a thread: give it a moment to write the message before leaving)
        auto fail = [](const std::string& why) { std::fprintf(stderr, "error: %s\n", why.c_str()); std::this_thread::sleep_for(std::chrono::milliseconds(300)); return 1; };
        if (file.empty()) return fail(a.model + " is not a file, and not a model in the models folder (" + a.models + ")");
        json body = json::object();
        if (a.saved) {
            std::lock_guard<std::recursive_mutex> sl(settings_mu);
            if (settings.contains("models") && settings["models"].contains(id) && settings["models"][id].is_object()) body = settings["models"][id];
            else std::fprintf(stderr, "note: no settings are saved for %s yet; using the defaults and the flags given\n", id.c_str());
        }
        for (auto it = a.load.begin(); it != a.load.end(); ++it) body[it.key()] = it.value();
        if (a.ctx_given || !body.contains("ctx")) body["ctx"] = a.ctx;
        if (a.device_given || !body.contains("device")) body["device"] = a.device;
        const int threads = a.threads_given || !body.contains("threads") ? a.threads : body.value("threads", a.threads);
        try {
            const LoadOptions o = load_options(body);
            eng.draft_max = std::min(8, std::max(0, body.value("draft_max", 0)));
            eng.lookup = std::max(-1, std::min(16, body.value("lookup", -1)));
            load(file.u8string(), o, threads, body.value("seed", -1), body.value("hot_experts", false));
            if (body.contains("thinking") && body["thinking"].is_boolean()) eng.thinking = body["thinking"].get<bool>();
            if (body.contains("effort") && body["effort"].is_string()) eng.effort = body["effort"].get<std::string>();
        } catch (const std::exception& e) { return fail(e.what()); }
    }

    svr.Post("/api/load", [&](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.contains("model")) {
            res.status = 400;
            res.set_content("{\"error\":\"expected {\\\"model\\\": \\\"...\\\"}\"}", "application/json; charset=utf-8");
            return;
        }
        if (!line.enter(mu, req.is_connection_closed)) {             // waits for replies already in line
            res.status = 503;
            res.set_content("{\"error\":\"busy: waited too long for earlier replies to finish\"}", "application/json; charset=utf-8");
            return;
        }
        std::lock_guard<std::shared_timed_mutex> lk(mu, std::adopt_lock);
        const auto file = model_file(body.value("model", std::string()));
        if (file.empty()) {
            res.status = 400;
            res.set_content(dump({{"error", "model not found in the models folder"}}), "application/json; charset=utf-8");
            return;
        }
        try {
            const LoadOptions o = load_options(body);
            eng.draft_max = std::min(8, std::max(0, body.value("draft_max", 0)));
            eng.lookup = std::max(-1, std::min(16, body.value("lookup", -1)));
            const int threads = body.value("threads", a.threads), seed = body.value("seed", -1);
            load(file.u8string(), o, threads, seed, body.value("hot_experts", false));
            // Remember these settings for this model, like LM Studio does.
            const std::string id = body.value("model", std::string());
            json saved = body;
            saved.erase("model");
            std::lock_guard<std::recursive_mutex> sl(settings_mu);
            keep_chat_choices(saved, settings, id);
            settings["models"][id] = saved;
            settings["last_model"] = id;
            write_settings(a.settings, settings);
            res.set_content(dump({{"ok", true}, {"device", eng.model->device_name()}, {"load_s", eng.load_s}}), "application/json; charset=utf-8");
        } catch (const std::exception& e) {
            eng.spec.reset();
            eng.look.reset();
            eng.vision.reset();
            eng.model.reset();
            eng.path.clear();
            res.status = 500;
            res.set_content(dump({{"error", e.what()}}), "application/json; charset=utf-8");
        }
    });

    // The loaded model again with another cache type, its other settings as saved (0.9.7: Model info offers an 8-bit
    // cache when that would make room for layers left in RAM, see kv_hint). {"kv_type": "q8_0"}. From this computer.
    // The fidelity check (fidelity.h): does the loaded context memory type (8, 5 or 4 bits) still give the model's own
    // answers? tierlm's fixed text is read with a 16-bit context memory and with the loaded one, and the predictions are
    // compared word by word. The current chat is saved first (eng.save_current), then the cache is emptied: the next
    // reply reads its conversation again. The result is kept with the model's settings ("fidelity") for the page.
    // A 16- or 32-bit context memory is the reference itself: {"exact": true}. TIERLM_FIDELITY=0: turned off.
    svr.Post("/api/fidelity", [&](const httplib::Request& req, httplib::Response& res) {
        if (const char* e = std::getenv("TIERLM_FIDELITY"); e && e[0] == '0') return oai_error(res, 403, "the fidelity check is turned off (TIERLM_FIDELITY=0)");
        if (!is_local(req)) return oai_error(res, 403, "only on the computer running tierlm", "permission_error");
        if (!line.enter(mu, req.is_connection_closed)) return oai_error(res, 503, "busy: waited too long for earlier replies to finish");
        std::lock_guard<std::shared_timed_mutex> lk(mu, std::adopt_lock);
        if (!eng.model) return oai_error(res, 400, "no model is loaded");
        const std::string kt = eng.model->kv_type();
        // {"reference": "f32"} (tests): compare with a 32-bit context memory instead of the usual 16-bit one
        std::string refk = "f16";
        if (!req.body.empty()) { try { const json b = json::parse(req.body); refk = b.value("reference", refk); } catch (...) {} }
        if (refk != "f16" && refk != "f32") return oai_error(res, 400, "reference must be f16 or f32");
        if (kt == refk || (refk == "f16" && kt == "f32")) {
            res.set_content(dump({{"exact", true}, {"kv_type", kt}}), "application/json; charset=utf-8");
            return;
        }
        const std::vector<int32_t> ids = eng.tok.encode(fidelity_text());
        eng.save_current();
        FidelityResult f;
        try {
            std::fprintf(stderr, "fidelity check: %d tokens with a %s context memory, then %s\n", (int)ids.size(), refk.c_str(), kt.c_str());
            f = fidelity_check(*eng.model, ids, eng.threads, refk, kt, kt, eng.model->max_ctx());
        } catch (const std::exception& e) {
            eng.cached.clear();
            for (auto& sl : eng.slots) sl.cached.clear();
            res.status = 500;
            res.set_content(dump({{"error", std::string("the fidelity check stopped: ") + e.what()}}), "application/json; charset=utf-8");
            return;
        }
        eng.model->reset();
        eng.cached.clear();
        for (int sq = 0; sq < (int)eng.slots.size(); ++sq) { eng.model->seq_reset(sq); eng.slots[sq].cached.clear(); }
        std::fprintf(stderr, "fidelity check: %s matches 16-bit on %.1f%% of words, KL %.4f (worst 1%%: %.3f); two 16-bit reads match on %.1f%%, "
                     "KL %.4f (the noise floor); %.1f s\n", kt.c_str(), 100.0 * f.top_match, f.kl_mean, f.kl_p99,
                     100.0 * f.floor_top_match, f.floor_kl_mean, f.seconds);
        const json r = {{"kv_type", kt}, {"reference", f.reference}, {"tokens", f.tokens}, {"top_match", f.top_match},
                        {"kl_mean", f.kl_mean}, {"kl_p99", f.kl_p99}, {"kl_max", f.kl_max}, {"seconds", f.seconds},
                        {"floor_top_match", f.floor_top_match}, {"floor_kl_mean", f.floor_kl_mean}, {"floor_kl_p99", f.floor_kl_p99},
                        {"version", TIERLM_VERSION}};
        if (refk == "f16") {                                   // (a test against 32 bits isn't kept for the page)
            std::lock_guard<std::recursive_mutex> sl(settings_mu);
            const std::string id = model_key(eng.path);
            if (settings.contains("models") && settings["models"].contains(id) && settings["models"][id].is_object()) {
                settings["models"][id]["fidelity"] = r;
                write_settings(a.settings, settings);
            }
        }
        res.set_content(dump(r), "application/json; charset=utf-8");
    });

    svr.Post("/api/kvtype", [&](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        const std::string t = body.is_object() ? body.value("kv_type", std::string()) : std::string();
        if (t != "f16" && t != "q8_0" && t != "q5_0" && t != "q4_0" && t != "f32") return oai_error(res, 400, "expected {\"kv_type\": \"q8_0\"} (f16, q8_0, q5_0, q4_0 or f32)");
        if (!line.enter(mu, req.is_connection_closed)) return oai_error(res, 503, "busy: waited too long for earlier replies to finish");
        std::lock_guard<std::shared_timed_mutex> lk(mu, std::adopt_lock);
        if (!eng.model) return oai_error(res, 400, "no model is loaded");
        const std::string id = model_key(eng.path), path = eng.path;
        json saved;
        { std::lock_guard<std::recursive_mutex> sl(settings_mu);
          if (settings.contains("models") && settings["models"].contains(id)) saved = settings["models"][id]; }
        if (!saved.is_object()) return oai_error(res, 400, "this model's settings weren't saved: load it from the setup screen");
        saved["kv_type"] = t;
        const LastLoad before = last_load;
        try {
            std::fprintf(stderr, "loading %s again with a %s cache\n", fs::u8path(path).filename().u8string().c_str(), t.c_str());
            const LoadOptions o = load_options(saved);
            eng.draft_max = std::min(8, std::max(0, saved.value("draft_max", 0)));
            eng.lookup = std::max(-1, std::min(16, saved.value("lookup", -1)));
            load(path, o, saved.value("threads", a.threads), saved.value("seed", -1), saved.value("hot_experts", false));
            if (saved.contains("thinking") && saved["thinking"].is_boolean()) eng.thinking = saved["thinking"].get<bool>();
            if (saved.contains("effort") && saved["effort"].is_string()) eng.effort = saved["effort"].get<std::string>();
            std::lock_guard<std::recursive_mutex> sl(settings_mu);
            settings["models"][id] = saved;
            write_settings(a.settings, settings);
            res.set_content(dump({{"ok", true}, {"kv_type", t}, {"load_s", eng.load_s}}), "application/json; charset=utf-8");
        } catch (const std::exception& e) {
            eng.spec.reset(); eng.look.reset(); eng.vision.reset(); eng.model.reset(); eng.path.clear();
            res.status = 500;
            res.set_content(dump({{"error", e.what()}}), "application/json; charset=utf-8");
        }
    });

    // Thinking for the loaded model, as the page's Settings set it: {"thinking": false} (models that can switch it
    // off), {"effort": "low"} (gpt-oss). Applies to the page and to apps (unless a request says otherwise), and is
    // saved with the model's settings.
    auto qwen4_effort_saved = [&]() { return std::string(eng.effort == "low" ? "low" : eng.effort == "xhigh" ? "xhigh" : "high"); };
    svr.Post("/api/thinking", [&](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object()) return oai_error(res, 400, "expected {\"thinking\": true|false} or {\"effort\": \"low\"|\"medium\"|\"high\"}");
        std::lock_guard<std::shared_timed_mutex> lk(mu);
        if (!eng.model) return oai_error(res, 400, "no model is loaded");
        std::error_code ec;
        const std::string id = model_key(eng.path);
        std::lock_guard<std::recursive_mutex> sl(settings_mu);
        if (body.contains("thinking") && body["thinking"].is_boolean()) {
            eng.thinking = body["thinking"].get<bool>();
            if (settings.contains("models") && settings["models"].contains(id)) settings["models"][id]["thinking"] = eng.thinking;
        }
        if (body.contains("effort") && body["effort"].is_string()) {
            const std::string e = body["effort"].get<std::string>();
            if (e != "low" && e != "medium" && e != "high" && !((eng.qwen4 || eng.chat == ChatFmt::Muse) && e == "xhigh") &&
                !(eng.chat == ChatFmt::Mistral5 && e == "max")) return oai_error(res, 400, "effort is low, medium or high");
            eng.effort = e;
            if (settings.contains("models") && settings["models"].contains(id)) settings["models"][id]["effort"] = e;
        }
        write_settings(a.settings, settings);
        std::fprintf(stderr, "thinking: %s\n", eng.chat == ChatFmt::Harmony ? ("reasoning effort " + eng.effort).c_str()
                                               : eng.qwen4 && eng.thinking ? ("on, reasoning effort " + qwen4_effort_saved()).c_str() : eng.thinking ? "on" : "off");
        res.set_content(dump({{"ok", true}, {"thinking", eng.thinking}, {"effort", eng.effort}}), "application/json; charset=utf-8");
    });

    // ---- live context length: the cache made again at another size, without loading the model again ----
    // GET /api/context?ctx=N: what N tokens per connection would take and whether it fits where the cache is now
    // (VRAM and RAM, with room to spare), or needs a reload (more VRAM than is free: part of the model would move).
    // POST /api/context {"ctx": N}: does it, and saves N as this model's context for next time.
    auto context_plan = [&](int want) {
        const int conns = std::max<int>(1, (int)eng.slots.size());
        const int cur = eng.slots.empty() ? eng.model->max_ctx() : eng.ctx_per;
        size_t vram_tok = 0;
        const size_t all_tok = eng.model->kv_bytes_per_token(&vram_tok), ram_tok = all_tok - vram_tok;
        const long long d = ((long long)want - cur) * conns;          // positions added (or dropped), all connections
        size_t vfree = 0, vtotal = 0, rfree = 0, rtotal = 0;
        eng.model->device_memory(vfree, vtotal);
        if (auto c = tmem::dev_by_type(DevType::Cpu)) tmem::dev_memory(c, &rfree, &rtotal);
        const long long dv = d * (long long)vram_tok, dr = d * (long long)ram_tok;
        const long long spare_v = 512ll << 20, spare_r = 2048ll << 20; // (room the GPU driver and Windows keep using)
        // A VRAM limit holds here as at the load: what's left under it, not under the card. Lent experts give their memory back when it's
        // needed; context memory not mapped yet is spoken for. TIERLM_LIMIT_LIVE=0: the card's free memory alone, as before.
        static const bool limit_live = !(std::getenv("TIERLM_LIMIT_LIVE") && !std::strcmp(std::getenv("TIERLM_LIMIT_LIVE"), "0"));
        long long room = (long long)vfree;
        bool by_limit = false;
        if (const long long lim = (long long)eng.model->vram_limit_mb() << 20; limit_live && lim > 0 && eng.model->on_gpu()) {
            const auto v = eng.model->vram_now();
            const long long left = std::max(0LL, lim - v.weights - v.kv_full - v.work);
            if (left < room) { room = left; by_limit = true; }
        }
        const bool fits_v = dv <= 0 || !eng.model->on_gpu() || dv + spare_v <= room;
        const bool fits_r = dr <= 0 || dr + spare_r <= (long long)rfree;
        // (a card's model with part of its context in RAM: a longer one is for the load to judge, whether it could fit the card at all)
        const bool judge = dr > 0 && eng.model->on_gpu();
        const int trained = eng.model->hparams().n_ctx;
        json j = {{"ctx", want}, {"current", cur}, {"connections", conns}, {"trained", trained},
                  {"vram_bytes", (long long)vram_tok * want * conns}, {"ram_bytes", (long long)ram_tok * want * conns},
                  {"vram_change", dv}, {"ram_change", dr}, {"vram_free", vfree}, {"vram_room", room}, {"by_limit", by_limit}, {"ram_free", rfree},
                  {"bytes_per_token", all_tok}};
        std::string why;
        if (want < 256) why = "the context must be at least 256 tokens";
        else if (trained > 0 && want > trained) why = "longer than this model was trained for (" + std::to_string(trained) + " tokens)";
        else if ((long long)eng.model->ctx_in_use() > (long long)want * conns) why = "the conversations in the cache are longer: start a new chat first";
        j["live"] = why.empty() && fits_v && fits_r && !judge;
        j["reload"] = why.empty() && (!fits_v || !fits_r || judge);
        if (!why.empty()) j["why"] = why;
        else if (!fits_v && by_limit) j["why"] = "the bigger cache doesn't fit under your VRAM limit: loading again may move part of the model to RAM";
        else if (!fits_v) j["why"] = "not enough free VRAM for the bigger cache: loading again would move part of the model to RAM";
        else if (!fits_r) j["why"] = "not enough free RAM for the bigger cache";
        else if (judge) j["why"] = "part of this context memory is in RAM: the model has to load again to see whether a longer one fits";
        return j;
    };
    svr.Get("/api/context", [&](const httplib::Request& req, httplib::Response& res) {
        // (0.9.12) While a reply is being written (or a model loaded) this answers at once that it's busy: it waited
        // for the reply to end, and the page's "Change length..." button did nothing at all until then.
        std::shared_lock<std::shared_timed_mutex> lk(mu, std::try_to_lock);
        if (!lk.owns_lock()) return oai_error(res, 503, "The model is busy (writing a reply, or loading). Change the length when it's done.");
        if (!eng.model) return oai_error(res, 400, "no model is loaded");
        const int want = req.has_param("ctx") ? std::atoi(req.get_param_value("ctx").c_str()) : 0;
        res.set_content(dump(context_plan(want > 0 ? want : (eng.slots.empty() ? eng.model->max_ctx() : eng.ctx_per))), "application/json; charset=utf-8");
    });
    // ---- the SSD tier's drive ----
    // GET: the drives it can use with their free space, and the folder chosen ("" = each model's own drive, where the
    // file is read in place). POST {"dir": "D:\\"}: choose one (a drive's root gets a tierlm-ssd folder); used from
    // the next load. Only on the computer running tierlm (remote_refused covers POST).
    svr.Get("/api/drives", [&](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) return oai_error(res, 403, "only on the computer running tierlm");
        json list = json::array();
        for (const DriveInfo& d : list_drives())
            list.push_back({{"path", d.path}, {"label", d.label}, {"free", d.free_bytes}, {"total", d.total_bytes}});
        std::string dir = sget("ssd_dir");
        unsigned long long fr = 0, tot = 0;
        const bool known = !dir.empty() && drive_space(fs::u8path(dir).root_path().u8string(), fr, tot);
        res.set_content(dump(json{{"drives", list}, {"ssd_dir", dir}, {"ssd_free", known ? fr : 0ull}}), "application/json; charset=utf-8");
    });
    svr.Post("/api/ssd", [&](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object()) return oai_error(res, 400, "expected {\"dir\": ...}");
        std::string dir = body.value("dir", std::string());
        if (!dir.empty()) {
            fs::path p = fs::u8path(dir);
            if (p == p.root_path()) p /= "tierlm-ssd";             // a whole drive: our own folder on it
            std::error_code ec;
            fs::create_directories(p, ec);
            if (!fs::is_directory(p, ec)) return oai_error(res, 400, "can't use " + p.u8string() + ": " + (ec ? ec.message() : "not a folder"));
            dir = p.u8string();
        }
        std::lock_guard<std::recursive_mutex> sl(settings_mu);
        settings["ssd_dir"] = dir;
        write_settings(a.settings, settings);
        std::fprintf(stderr, "SSD tier: %s (from the next load)\n", dir.empty() ? "each model's own drive" : dir.c_str());
        res.set_content(dump(json{{"ok", true}, {"ssd_dir", dir}}), "application/json; charset=utf-8");
    });

    svr.Post("/api/context", [&](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        const int want = body.is_object() ? body.value("ctx", 0) : 0;
        if (!line.enter(mu, req.is_connection_closed)) return oai_error(res, 503, "busy: waited too long for earlier replies to finish");
        std::lock_guard<std::shared_timed_mutex> lk(mu, std::adopt_lock);
        if (!eng.model) return oai_error(res, 400, "no model is loaded");
        const json plan = context_plan(want);
        if (!plan.value("live", false)) return oai_error(res, 409, plan.value("why", std::string("can't change the context now")));
        const int conns = std::max<int>(1, (int)eng.slots.size());
        const auto t0 = std::chrono::steady_clock::now();
        try { eng.model->resize_ctx(want * conns); }
        catch (const std::exception& e) { return oai_error(res, 409, e.what()); }
        if (!eng.slots.empty()) eng.ctx_per = std::min(want, eng.model->seq_ctx());
        // (kept for next time with the other load settings of this model)
        std::error_code ec;
        const std::string id = model_key(eng.path);                  // (as loaded_id below)
        std::lock_guard<std::recursive_mutex> sl(settings_mu);
        if (settings.contains("models") && settings["models"].contains(id) && settings["models"][id].is_object()) {
            settings["models"][id]["ctx"] = want;
            write_settings(a.settings, settings);
        }
        const double s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "context: %d tokens%s, changed in %.2f s without loading again\n", want,
                     conns > 1 ? (" per connection (" + std::to_string(conns) + " connections)").c_str() : "", s_);
        res.set_content(dump({{"ok", true}, {"ctx", want}, {"seconds", s_}}), "application/json; charset=utf-8");
    });

    // The embedding model's slot (see "The embedding model" below).
    struct EmbedSlot {
        std::mutex mu;                       // guards the slot; held while embedding
        std::unique_ptr<Encoder> enc;
        Tokenizer tok;
        std::string id, path, name;
        double load_s = 0;
    } emb;
    // Eject: frees the model and everything that belongs to it (its vision file, draft block, the replies'
    // caches), giving its VRAM and RAM back; {"embedding": true} frees the embedding model too (it stays the
    // saved choice, for the next start). Waits for running replies to finish.
    // (the caller holds mu)
    auto eject = [&](bool with_embed, bool& emb_freed) {
        const bool had = eng.model != nullptr;
        eng.save_usage(true);
        eng.batch.finish();
        eng.slots.clear(); eng.free_slots = 0;
        eng.spec.reset();
        eng.look.reset();
        eng.vision.reset(); eng.vision_file.clear();
        eng.model.reset();
        eng.cached.clear();
        eng.saved.clear();                                             // (the conversations kept in RAM were this model's)
        eng.path.clear();
        emb_freed = false;
        if (with_embed) { std::lock_guard<std::mutex> le(emb.mu); emb_freed = emb.enc != nullptr; emb.enc.reset(); emb.id.clear(); emb.path.clear(); emb.name.clear(); }
        return had;
    };
    // Test the link (0.9.7): how fast data goes between RAM and the model's GPU, measured the way tierlm moves it, to
    // set beside the speeds in Data movement. Waits for replies in progress; nothing runs on the card meanwhile.
    json link_last = nullptr;
    std::mutex link_mu;
    svr.Get("/api/linktest", [&](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lk(link_mu);
        res.set_content(json{{"last", link_last}}.dump(), "application/json; charset=utf-8");
    });
    svr.Post("/api/linktest", [&](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::shared_timed_mutex> lk(mu);
        const std::string dev = eng.model ? eng.model->device_name() : std::string();
        const LinkTest r = link_test(dev);
        json j = r.ok ? json{{"ok", true}, {"device", r.device}, {"bytes", r.big}, {"pinned", r.pinned},
                              {"to_card", r.to_card}, {"to_ram", r.to_ram}, {"to_card_plain", r.to_card_plain},
                              {"pieces_each", r.pieces_each}, {"pieces_queued", r.pieces_queued}, {"seconds", r.seconds},
                              {"when", (long long)std::time(nullptr)}}
                      : json{{"ok", false}, {"error", r.error}};
        if (r.ok)
            std::fprintf(stderr, "link test, %s: RAM to card %.1f GB/s (pinned), %.1f GB/s (ordinary memory); card to RAM %.1f GB/s; "
                                 "2 MB pieces %.1f GB/s queued, %.1f each waited for\n", r.device.c_str(), r.to_card, r.to_card_plain,
                         r.to_ram, r.pieces_queued, r.pieces_each);
        else
            std::fprintf(stderr, "link test: %s\n", r.error.c_str());
        { std::lock_guard<std::mutex> l2(link_mu); if (r.ok) link_last = j; }
        res.set_content(j.dump(), "application/json; charset=utf-8");
    });
    svr.Post("/api/unload", [&](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body.empty() ? "{}" : req.body, nullptr, false);
        const bool with_embed = body.is_object() && body.value("embedding", false);
        std::lock_guard<std::shared_timed_mutex> lk(mu);
        idle_out = false;                                                // (ejected on purpose: not loaded again by the next request)
        bool emb_freed = false;
        const bool had = eject(with_embed, emb_freed);
        if (had || emb_freed)
            std::fprintf(stderr, "ejected: %s%s; %s memory is free again\n", had ? "the model" : "",
                         emb_freed ? (had ? " and the embedding model" : "the embedding model") : "", had && emb_freed ? "their" : "its");
        res.set_content("{\"ok\":true}", "application/json; charset=utf-8");
    });
    // A model put away for being idle, loaded again with the settings it had (the caller holds mu alone). False, with
    // why in err, when that fails.
    auto bring_back = [&](std::string& err, bool quiet = false) -> bool {
        if (eng.model || !idle_out) return true;
        const LastLoad l = last_load;
        const int im = idle_minutes();
        if (!quiet) std::fprintf(stderr, "loading %s again (it was put away after %d minute%s with nothing to do)\n", idle_name().c_str(), im, im == 1 ? "" : "s");
        try {
            eng.draft_max = l.draft_max; eng.lookup = l.lookup;
            load(l.path, l.o, l.threads, l.seed, l.hot);
            if (!l.spec_on && eng.spec) { eng.spec.reset(); eng.spec_changed(); }
            eng.thinking = l.thinking; eng.effort = l.effort;
            last_load = l;
            return true;
        } catch (const std::exception& e) {
            eng.spec.reset(); eng.look.reset(); eng.vision.reset(); eng.model.reset(); eng.path.clear();
            last_load = l; idle_out = true;                                // (tried again by the next request)
            err = "could not load " + fs::u8path(l.path).filename().u8string() + " again: " + e.what();
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
    };
    // Load it again now (the page does this when it's opened, as that's someone about to use it).
    svr.Post("/api/reload", [&](const httplib::Request& req, httplib::Response& res) {
        if (!line.enter(mu, req.is_connection_closed)) return oai_error(res, 503, "busy: waited too long for earlier replies to finish");
        std::lock_guard<std::shared_timed_mutex> lk(mu, std::adopt_lock);
        std::string err;
        if (!bring_back(err)) return oai_error(res, 500, err, "server_error");
        res.set_content(dump({{"ok", true}, {"loaded", eng.model != nullptr}}), "application/json; charset=utf-8");
    });

    // Split context memory, for every model: {"kv_split": "auto"|"off"}. Takes effect at the next load. From this computer.
    svr.Post("/api/kv-split", [&](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) return oai_error(res, 403, "this can only be changed on the computer running tierlm", "permission_error");
        const json body = json::parse(req.body, nullptr, false);
        const std::string v = body.is_object() ? body.value("kv_split", std::string()) : std::string();
        if (v != "auto" && v != "off") return oai_error(res, 400, "expected {\"kv_split\": \"auto\" or \"off\"}");
        { std::lock_guard<std::recursive_mutex> sl(settings_mu); settings["kv_split"] = v; write_settings(a.settings, settings); }
        std::fprintf(stderr, "split context memory: %s (from the next load)\n", v == "off" ? "off" : "automatic");
        res.set_content(dump({{"ok", true}, {"kv_split", v}}), "application/json; charset=utf-8");
    });
    // How long the model may have nothing to do before it is put away: {"minutes": N} (0: never). From this computer.
    svr.Post("/api/idle", [&](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) return oai_error(res, 403, "this can only be changed on the computer running tierlm", "permission_error");
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("minutes") || !body["minutes"].is_number_integer() || body["minutes"].get<int>() < 0)
            return oai_error(res, 400, "expected {\"minutes\": N} (0: never)");
        const int m = std::min(7 * 24 * 60, body["minutes"].get<int>());
        { std::lock_guard<std::recursive_mutex> sl(settings_mu); settings["idle_eject_min"] = m; write_settings(a.settings, settings); }
        touch_use();
        if (a.idle_given) std::fprintf(stderr, "note: --idle-eject %d on the command line wins over the page's setting\n", a.idle_eject);
        else std::fprintf(stderr, "idle: %s\n", m > 0 ? ("the model is put away after " + std::to_string(m) + (m == 1 ? " minute" : " minutes") + " with nothing to do").c_str() : "the model stays loaded");
        res.set_content(dump({{"ok", true}, {"minutes", idle_minutes()}, {"fixed", a.idle_given}}), "application/json; charset=utf-8");
    });

    svr.Post("/api/reset", [&](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::shared_timed_mutex> lk(mu);
        eng.save_current();                                      // a new chat: the old one may be opened again
        if (eng.model) eng.model->reset();
        eng.cached.clear();
        res.set_content("{\"ok\":true}", "application/json; charset=utf-8");
    });

    // One reply, shared by the web page and the OpenAI-compatible API. The caller holds `mu`.
    //   on_prompt  once, after the conversation has been read
    //   on_token   for each piece of new text (with the experts each layer picked); return false to stop
    // `stops` are strings that end the reply (OpenAI's "stop"); text that might be the start of one is held back.
    struct Gen { size_t n_prompt = 0, reused = 0, n_gen = 0, drafted = 0, accepted = 0, checks = 0, looked = 0, look_ok = 0; double prompt_s = 0, gen_s = 0, guess_ms = 0, check_ms = 0, catch_ms = 0;
                 int vram_pct = -1; long long moved = 0; size_t from_drive = 0;   // (the page's details line)
                 std::string stop = "length", text, full; };
    // The tool calls in a reply, in the model's own format.
    auto parse_calls = [&](const std::string& full, const agent::ojson& tools) {
        return eng.chat == ChatFmt::Harmony ? harmony::parse(full, tools) : eng.chat == ChatFmt::Inkling ? inkling::parse(full, tools)
                                            : eng.chat == ChatFmt::Muse ? muse::parse(full, tools) : agent::parse_tool_calls(full, tools);
    };
    // With `tools`, the model is told about them, and a tool call it writes is kept out of the streamed text (it is
    // in `full`, the whole reply as the model wrote it, for agent::parse_tool_calls).
    // The cache length of the reply being written on this thread (several connections: each has its own).
    static thread_local int tl_past = 0;
    static thread_local int tl_gen = 0;               // tokens of that reply written so far (Find the fastest settings times spans of it)
    static thread_local int tl_image_tokens = 0;      // this request's image detail (0: automatic)
    static thread_local int tl_think = -1;            // this request's thinking: 1 on, 0 off, -1 the model's setting
    static thread_local bool tl_ignore_eos = false;   // this request writes max_tokens whatever (the benchmark page)
    // The longest a reply may think, in tokens (0: no limit; the page's "Max thinking", a request's "thinking_budget").
    // At the limit, the thinking is closed at the end of the line it's on (or 512 tokens later): "</think>" is the
    // only token that can be picked, and the model writes its answer from what it has thought so far (0.9.10).
    static thread_local int tl_think_budget = 0;
    // The request's source for the Activity view (activity.source): set by the routes that answer apps and the page,
    // taken by generate(). Every request starts with none (the pre-routing handler), so a benchmark isn't listed.
    static thread_local long long tl_src = 0;
    auto name_source = [&](const httplib::Request& req, bool page) {
        // (a browser on the tierlm page: which page sent it, so each page can tell its own replies from others')
        tl_src = activity.source(page ? std::string("tierlm's page") : app_of(req), is_local(req) ? std::string("this PC") : req.remote_addr,
                                 req.get_header_value("X-Tierlm-Tab").substr(0, 32), req.path);
    };
    // gpt-oss: this request's reasoning effort, 1 low, 2 medium, 3 high, 0 the model's setting (a number: a thread-local
    // std::string used from the route lambdas isn't set up on their threads with GCC)
    static thread_local int tl_effort = 0;
    // How the assistant turn starts (format_chat's `think`), for the loaded model and this request.
    auto think_mode = [&]() -> int {
        if (!eng.think_switch) return eng.think_starts ? 1 : -1;  // (DeepSeek R1: always thinks, its template opens the block)
        const bool on = tl_think >= 0 ? tl_think == 1 : eng.thinking;
        return on ? (eng.think_starts ? 1 : -1) : 0;
    };
    auto effort_now = [&]() { return tl_effort == 1 ? std::string("low") : tl_effort == 2 ? std::string("medium") : tl_effort >= 3 ? std::string("high") : eng.effort; };
    // Qwen4's reasoning effort for this request (think: think_mode's): off, low, high (its default; "medium" counts
    // as it) or xhigh
    auto qwen4_effort_now = [&](int think) {
        if (think == 0) return std::string("off");
        if (tl_effort) return std::string(tl_effort == 1 ? "low" : tl_effort == 4 ? "xhigh" : "high");
        return std::string(eng.effort == "low" ? "low" : eng.effort == "xhigh" ? "xhigh" : "high");
    };
    // Muse Glimmer's reasoning strength for this request: low, medium, high or xhigh (8, 32, 256, 512). It has no "off": thinking off is low.
    auto muse_effort_now = [&](int think) {
        if (think == 0) return std::string("low");
        if (tl_effort) return std::string(tl_effort == 1 ? "low" : tl_effort == 2 ? "medium" : tl_effort == 4 ? "xhigh" : "high");
        return eng.effort == "low" || eng.effort == "medium" || eng.effort == "xhigh" ? eng.effort : std::string("high");
    };
    // Mistral 5's reasoning effort for this request: low, high (its template's default) or max
    auto m5_effort_now = [&]() {
        if (tl_effort) return std::string(tl_effort == 1 ? "low" : tl_effort == 4 ? "max" : "high");
        return std::string(eng.effort == "low" ? "low" : eng.effort == "max" || eng.effort == "xhigh" ? "max" : "high");
    };
    auto m5_marks = [&](std::string& bos, std::string& eos) {
        bos = eng.tok.bos() >= 0 ? eng.tok.decode({eng.tok.bos()}, false) : "";
        eos = eng.tok.eos() >= 0 ? eng.tok.decode({eng.tok.eos()}, false) : "</s>";
    };
    // Qwen3.8's reasoning effort for this request: low, medium, or its template's default (xhigh; "high" counts as it)
    auto qwen_effort_now = [&]() { return tl_effort == 1 ? std::string("low") : tl_effort == 2 ? std::string("medium") : std::string("xhigh"); };
    // A request's own choice, in the forms apps send it: {"chat_template_kwargs": {"enable_thinking": false}} (vLLM,
    // llama.cpp), "enable_thinking", "think" (Ollama), "thinking" (tierlm's page); "reasoning_effort" for gpt-oss
    // ("none" or "minimal" turn thinking off for the others).
    auto take_think = [&](const json& body) {
        tl_think = -1; tl_effort = 0;
        if (!body.is_object()) return;
        auto flag = [&](const json& j, const char* k) { if (j.is_object() && j.contains(k) && j[k].is_boolean()) tl_think = j[k].get<bool>() ? 1 : 0; };
        flag(body, "thinking"); flag(body, "think"); flag(body, "enable_thinking");
        if (body.contains("chat_template_kwargs")) flag(body["chat_template_kwargs"], "enable_thinking");
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
            const std::string e = body["reasoning_effort"].get<std::string>();
            tl_effort = e == "low" ? 1 : e == "medium" ? 2 : e == "high" ? 3 : e == "xhigh" || e == "max" ? 4 : 0;
            if (e == "none" || e == "minimal" || e == "off") tl_think = 0; else if (tl_think < 0 && !e.empty()) tl_think = 1;
        }
    };
    auto generate = [&](const json& messages, const Sampling& sp_in, int max_tokens, const std::vector<std::string>& stops_in,
                        const std::function<void(const json&)>& on_prompt,
                        const std::function<bool(const std::string&, double, const std::vector<int32_t>&)>& on_token,
                        const agent::ojson& tools = agent::ojson()) {
        Gen r;
        // (the Activity view: this reply's record, stopped if the reply ends with an error)
        const long long act = tl_src ? activity.start(tl_src) : 0;
        tl_src = 0;
        struct ActEnd { Activity& a; long long id; ~ActEnd() { a.finish(id, false, "", 0, 0, 0, 0, 0); } } act_end{activity, act};
        // Sampling values as an app sent them, kept within what makes sense (a huge repeat_last_n walked the whole
        // cache for every token; a negative top_k or temperature isn't a setting).
        Sampling sp = sp_in;
        auto within = [](float v, float lo, float hi) { return std::isfinite(v) ? std::min(hi, std::max(lo, v)) : lo; };
        sp.temperature = within(sp.temperature, 0.0f, 5.0f);
        sp.top_p = std::isfinite(sp.top_p) ? std::min(1.0f, std::max(0.01f, sp.top_p)) : 1.0f;
        sp.min_p = within(sp.min_p, 0.0f, 1.0f);
        sp.top_k = std::max(0, sp.top_k);
        sp.repeat_last_n = std::min(4096, std::max(0, sp.repeat_last_n));
        sp.repeat_penalty = within(sp.repeat_penalty, 0.1f, 10.0f);
        sp.presence_penalty = within(sp.presence_penalty, -2.0f, 2.0f);
        sp.frequency_penalty = within(sp.frequency_penalty, -2.0f, 2.0f);
        // harmony (gpt-oss): a reply is several messages (reasoning, then the answer or a tool call) separated by
        // special tokens; it ends only at <|return|> or <|call|>, and is shown as <think>reasoning</think>answer.
        const bool harm = eng.chat == ChatFmt::Harmony, ink = eng.chat == ChatFmt::Inkling;
        const bool mu = eng.chat == ChatFmt::Muse;
        const bool native = harm || ink || mu;                      // (the reply's own blocks: shown and parsed by its format)
        const bool use_tools = tools.is_array() && !tools.empty();
        std::vector<std::string> stops = stops_in;
        if (use_tools && !native) stops.push_back("<tool_response>");     // the model must not write the tool's answer itself
        if (max_tokens <= 0) max_tokens = INT_MAX;    // no limit: until the model finishes or the context is full
        auto& model = eng.model; auto& tok = eng.tok;
        const auto& hp = model->hparams();
        const int L = hp.n_layer, E = hp.n_expert, K = hp.n_expert_used;

        json msgs = messages;
        const std::vector<std::string> pics = take_pictures(msgs);
        Batcher::Coming coming(eng.slots.empty() || !pics.empty() ? nullptr : &eng.batch);    // (a picture takes long to read: not waited for)
        if (!pics.empty() && harm) throw std::runtime_error("this model can't read images");
        tierlm_msgs::literal_specials(msgs, eng.specials, Tokenizer::kLiteral);   // (a message's text is text)
        // (the message a reply to this request will follow: what it is recognised by when it comes back)
        const json last_msg = msgs.is_array() && !msgs.empty() ? msgs.back() : json();
        const bool keep_thinking = api_keep();
        if (keep_thinking && think_memo::recall(msgs, think_kept) > 0 && !think_kept_told.exchange(true))
            std::fprintf(stderr, "thinking: an app sent the model's earlier replies back without their thinking; tierlm put back what "
                                 "the model wrote, so it reads its own words and the cache carries on (the API panel's setting)\n");
        const int think = think_mode();
        // (the template opened the <think> block: the reply is shown, split and saved with it, as the model wrote it)
        std::string pre = think == 1 ? "<think>\n" : "";
        if (ink || mu) pre.clear();                                  // (Inkling, Muse Glimmer: the model opens its own blocks)
        const bool glmf = eng.chat == ChatFmt::Glm;
        if (glmf) pre = glm::reply_prefix(think, eng.glm_layout);   // (GLM-4.7: "<think>" with no newline)
        if (eng.qwen4) pre = think == 0 ? "" : "<think>";            // (Qwen4: the same)
        const bool m5 = eng.chat == ChatFmt::Mistral5;
        if (m5) pre.clear();                                         // (Mistral 5: the model opens its own [THINK])
        std::string m5_bos, m5_eos;
        if (m5) m5_marks(m5_bos, m5_eos);
        const std::string prompt_text = harm ? harmony::prompt(msgs, tools, eng.identity, effort_now())
                                      : m5 ? mistral5::prompt(msgs, tools, m5_effort_now(), m5_bos, m5_eos)
                                      : ink ? inkling::prompt(msgs, tools, think)
                                      : mu ? muse::prompt(msgs, tools, muse_effort_now(think))
                                      : glmf ? glm::prompt(msgs, tools, think, eng.glm_layout)
                                      : eng.qwen4 ? qwen::prompt4(msgs, tools, qwen4_effort_now(think))
                                      : eng.qwen_family ? qwen::prompt(msgs, tools, think, qwen_effort_now(), eng.qwen_effort)
                                             : format_chat(agent::with_tools(msgs, tools, eng.tool_fmt), eng.chat, tok, think);
        // (Gemma 4 thinking after its tools' results: its template opened the thought channel, as for <think> above)
        if (eng.chat == ChatFmt::Gemma4 && prompt_text.size() >= gemma4::kThoughtOpen.size() &&
            prompt_text.compare(prompt_text.size() - gemma4::kThoughtOpen.size(), std::string::npos, gemma4::kThoughtOpen) == 0)
            pre = gemma4::kThoughtOpen;
        // (TIERLM_SHOW_PROMPT=1: the prompt as the model reads it, in the window, between two lines of ====)
        static const bool show_prompt = std::getenv("TIERLM_SHOW_PROMPT") != nullptr;
        if (show_prompt) std::fprintf(stderr, "==== prompt\n%s\n==== end of prompt\n", prompt_text.c_str());
        // (TIERLM_PROMPT_DIR=folder: each prompt, exactly, in a file of its own there: 1.txt, 2.txt, ... For the tests.)
        static const char* const prompt_dir = std::getenv("TIERLM_PROMPT_DIR");
        if (prompt_dir) {
            static std::atomic<int> n{0};
            std::ofstream(fs::u8path(prompt_dir) / (std::to_string(++n) + ".txt"), std::ios::binary) << prompt_text;
        }
        std::vector<int32_t> toks = eng.encode_prompt(tok, prompt_text);   // (= tok.encode(prompt_text, true))
        if (!pics.empty()) {                                      // each image's <|image_pad|> becomes its words
            const int32_t pad = tok.find("<|image_pad|>");
            std::vector<int32_t> with;
            size_t k = 0;
            for (int32_t t : toks) {
                if (t != pad || pad < 0) { with.push_back(t); continue; }
                if (k >= pics.size()) throw std::runtime_error("the conversation has more image places than images");
                const Engine::Pic p = eng.image(pics[k++], eng.threads, tl_image_tokens);
                for (int i = 0; i < p.n; ++i) with.push_back(p.first + i);
            }
            if (k != pics.size()) throw std::runtime_error("this model's chat format has no place for images");
            toks.swap(with);
        }
        const bool has_pics = !pics.empty() || std::any_of(toks.begin(), toks.end(), Model::is_image_id);
        // Several connections: this reply gets a slot (a conversation of the model), the free one whose cache
        // already holds the longest start of this conversation. Its steps go through the batcher.
        const bool par = !eng.slots.empty();
        int seq = -1;
        struct SlotGuard {
            Engine& e; int s;
            ~SlotGuard() {
                if (s < 0) return;
                { std::lock_guard<std::mutex> lk(e.batch.m); --e.batch.active; }
                e.batch.cv.notify_all();
                { std::lock_guard<std::mutex> lk(e.slots_mu); e.slots[s].busy = false; }
            }
        } slot_guard{eng, -1};
        bool solo = false;                                         // alone with several connections: guess ahead
        if (par) {
            std::lock_guard<std::mutex> lk(eng.slots_mu);
            size_t best_n = 0;
            // Nobody else writing and guessing ahead available: take conversation 0, the one the speculator works
            // on, so this reply guesses ahead as with one connection. (Someone else starting meanwhile: shared steps.)
            {
                std::lock_guard<std::mutex> lb(eng.batch.m);
                solo = eng.batch.active == 0 && eng.active_spec() && !eng.slots[0].busy;
            }
            if (solo) seq = 0;
            else for (int s = 0; s < (int)eng.slots.size(); ++s) {
                if (eng.slots[s].busy) continue;
                const auto& c = eng.slots[s].cached;
                size_t n = 0;
                while (n < c.size() && n < toks.size() && c[n] == toks[n]) ++n;
                if (hp.hybrid && n < c.size()) n = 0;                    // (hybrid models can't rewind)
                if (seq < 0 || n > best_n) { seq = s; best_n = n; }
            }
            if (seq < 0) throw std::runtime_error("no free connection");   // (the queue lets a reply in only when one is free)
            eng.slots[seq].busy = true;
            slot_guard.s = seq;
            std::lock_guard<std::mutex> lb(eng.batch.m);
            ++eng.batch.active;
            coming.here();
        }
        auto& cached = par ? eng.slots[seq].cached : eng.cached;
        auto& rng = par ? eng.slots[seq].rng : eng.rng;
        if (eng.seed >= 0) rng.seed((uint32_t)eng.seed);    // same seed, same reply
        const int ctx_lim = par ? eng.ctx_per : model->max_ctx();
        auto npast = [&] { return par ? model->seq_past(seq) : model->n_past(); };
        auto evalm = [&](const std::vector<int32_t>& ids, std::vector<int32_t>* rt) {
            return par ? eng.batch.eval(seq, ids, rt) : model->eval(ids, eng.threads, rt);
        };
        // Reading the prompt with another number of CPU threads than writing: TIERLM_PROMPT_THREADS=n (unset or 0:
        // the same). With experts in RAM, a prompt batch has the CPU read most of them once, which memory bandwidth
        // limits, while writing reads a few per token and was tuned on its own (8 of 16 cores on a Ryzen 9 9950X3D):
        // for measuring whether reading gains from more (one connection).
        static const int prompt_threads_env = [] { const char* e = std::getenv("TIERLM_PROMPT_THREADS"); return e ? std::atoi(e) : 0; }();
        const int pth = prompt_threads_env > 0 ? prompt_threads_env : eng.threads;
        auto evalp = [&](const std::vector<int32_t>& ids, std::vector<int32_t>* rt) {
            return par ? eng.batch.eval(seq, ids, rt) : model->eval(ids, pth, rt);
        };
        if ((int)toks.size() + 1 >= ctx_lim) throw std::runtime_error("the prompt is " + std::to_string(toks.size()) + " tokens and the context length is " + std::to_string(ctx_lim) +
                                     ": load the model with a longer context, or send less (the app's system prompt and the tools it "
                                     "offers the model count too, also in a new chat)");

        // Reuse whatever part of the KV cache still matches this conversation.
        auto prefix = [&](const std::vector<int32_t>& a) {
            size_t n = 0;
            while (n < a.size() && n < toks.size() && a[n] == toks[n]) ++n;
            return n;
        };
        size_t common = prefix(cached);
        // The last reply comes back as text, and text can split into tokens differently from how the model wrote
        // it. When the conversation's text still continues everything in the cache, keep the model's own tokens
        // (it's the same text) so nothing has to be read again; hybrid models couldn't go back that far at all.
        if (!par && !has_pics && common < cached.size() && cached.size() < toks.size()) {
            try {
                const std::string a = tok.decode(std::vector<int32_t>(cached.begin() + common, cached.end()), false);
                const std::string b = tok.decode(std::vector<int32_t>(toks.begin() + common, toks.end()), false);
                if (!a.empty() && b.size() > a.size() && b.compare(0, a.size(), a) == 0) {
                    std::vector<int32_t> joined(cached.begin(), cached.end());
                    const std::vector<int32_t> rest = tok.encode(b.substr(a.size()), true);
                    joined.insert(joined.end(), rest.begin(), rest.end());
                    if (tok.decode(joined, false) == tok.decode(toks, false)) { toks.swap(joined); common = cached.size(); }
                }
                if (std::getenv("TIERLM_TRACE_CACHE")) {
                    size_t d = 0;
                    while (d < a.size() && d < b.size() && a[d] == b[d]) ++d;
                    std::fprintf(stderr, "cache trace: tokens differ at %zu of %zu cached; text %s; first difference at char %zu:\n  cache: [%s]\n  now:   [%s]\n",
                                 prefix(cached), cached.size(), common == cached.size() ? "continues the cache" : "differs",
                                 d, a.substr(d > 20 ? d - 20 : 0, 60).c_str(), b.substr(d > 20 ? d - 20 : 0, 60).c_str());
                }
            } catch (const std::exception&) {}
        }
        if (std::getenv("TIERLM_TRACE_CACHE"))
            std::fprintf(stderr, "cache trace: reuse %zu, cached %zu, n_past %d, checkpoint %d\n", common, cached.size(), npast(), model->checkpoint_pos());
        bool kept_now = false;                                    // the cache's conversation was just saved to RAM
        if (!par) {
            // A saved conversation that this request continues further than the cache does: swap it in (saving the
            // cache's own conversation first). Hybrid models can't rewind, so for them it must continue all of it.
            auto best = eng.saved.end();
            size_t best_n = common;
            for (auto it = eng.saved.begin(); it != eng.saved.end(); ++it) {
                size_t n = prefix(it->tokens);
                if (hp.hybrid && n < it->tokens.size()) n = 0;
                if (n > best_n + 64) { best = it; best_n = n; }
            }
            if (best != eng.saved.end()) {
                auto c = std::move(*best);
                eng.saved.erase(best);
                eng.save_current();
                kept_now = true;
                const auto t0 = Clock::now();
                model->restore(c.snap);
                if (eng.spec) eng.spec->set_state(c.has_spec ? c.spec : Speculator::State{});
                cached = c.tokens;
                common = prefix(cached);
                std::fprintf(stderr, "cache: brought back a saved %zu-token conversation in %.2f s\n", cached.size(), since(t0));
                eng.saved.push_front(std::move(c));                    // (kept: the conversation may branch here again)
            } else if (cached.size() >= common + 256 &&
                       !(hp.hybrid && model->checkpoint_before((int)common) >= 0)) {
                eng.save_current();                                      // about to be overwritten: keep it
                kept_now = true;
                                                                         // (not when a hybrid model just goes back to its checkpoint)
            }
        }
        // The opening (the system message: an agent's instructions and tool descriptions) from the drive, when this
        // conversation starts with one that was saved there and the cache doesn't already hold it (prompt_cache.h).
        // `opening`: where it ends in this conversation, 0 if it has none worth saving.
        size_t opening = 0;
        bool save_opening = false;
        if (!par && !has_pics && eng.pc_limit > 0 && !eng.pc_identity.empty()) {
            static const char* const marks[] = {"<|im_start|>", "<start_of_turn>", "<|start_header_id|>", "<|start|>"};
            int32_t mark = -1;
            for (const char* m : marks) if ((mark = tok.find(m)) >= 0) break;
            size_t first = toks.size(), second = toks.size();
            if (mark >= 0)
                for (size_t i = 0; i < toks.size(); ++i)
                    if (toks[i] == mark) { if (first == toks.size()) first = i; else { second = i; break; } }
            if (second < toks.size() && second >= eng.pc_min) {
                std::string role;                                       // the first turn must be the system's
                try { role = tok.decode(std::vector<int32_t>(toks.begin() + first, toks.begin() + std::min(first + 6, second)), false); } catch (...) {}
                if (role.find("system") != std::string::npos || role.find("developer") != std::string::npos) opening = second;
            }
        }
        // (how much of the cache this conversation can really keep: a hybrid model can't rewind, so unless the
        // conversation continues all of the cache or goes back to the model's one checkpoint, it starts over)
        size_t reach = common;
        if (hp.hybrid && common < cached.size()) reach = (size_t)std::max(0, model->checkpoint_before((int)common));
        if (opening > reach) {
            const fs::path file = eng.pc_dir / pcache::file_name(eng.pc_identity, toks.data(), opening);
            std::error_code fec;
            if (fs::is_regular_file(file, fec)) {
                const auto t0 = Clock::now();
                pcache::Entry e;
                bool ok = pcache::read(file, eng.pc_identity, toks.data(), opening, e);
                if (ok) {
                    if (!kept_now && cached.size() >= common + 256) eng.save_current();   // (what the cache holds now: kept in RAM)
                    try {
                        model->restore(e.snap);
                        if (eng.spec) eng.spec->set_state(e.has_spec ? e.spec : Speculator::State{});
                        cached = e.tokens;
                        common = prefix(cached);
                        pcache::touch(file);
                        r.from_drive = opening;
                        std::fprintf(stderr, "cache: loaded a saved %zu-token opening from the drive in %.2f s (%.0f MB)\n", opening, since(t0),
                                     e.snap.bytes / 1048576.0);
                    } catch (const std::exception& ex) {                 // (it doesn't fit this load after all: read it as text)
                        ok = false;
                        model->reset();
                        if (eng.spec) eng.spec->set_state(Speculator::State{});
                        cached.clear(); common = 0;
                        std::fprintf(stderr, "cache: a saved opening couldn't be used (%s); reading it again\n", ex.what());
                    }
                }
                if (!ok) { fs::remove(file, fec); save_opening = true; }
            } else save_opening = true;
        }
        if (common == toks.size()) common = toks.size() - 1;      // must evaluate at least one token
        if (par) model->seq_truncate(seq, (int)common); else model->truncate((int)common);
        common = (size_t)npast();             // hybrid models start over rather than rewind
        cached.resize(common);
        // Conversation 0 with several connections is also written in shared steps, without the speculators: what
        // they hold past the part kept here isn't this conversation's
        if (par && seq == 0) for (Speculator* s : {eng.spec.get(), eng.look.get()}) if (s) s->forget_after((int)common);

        std::vector<int32_t> suffix(toks.begin() + common, toks.end()), routing;
        prompt_times::sums = {};
        auto p0 = Clock::now();
        std::vector<float> lg;
        // (speculation: one conversation at a time, on conversation 0. With several connections, while this reply
        // has the model to itself: `solo`. Images too: the draft block reads their words as the model does.)
        Speculator* const spx = par && !solo ? nullptr : eng.active_spec();
        // its steps call the model directly: never between the batcher's shared steps
        std::unique_lock<std::mutex> spec_run(eng.batch.run, std::defer_lock);
        auto run_lock = [&] { if (par) spec_run.lock(); };
        auto run_unlock = [&] { if (par && spec_run.owns_lock()) spec_run.unlock(); };
        // An opening not on the drive yet: read up to its end, and save what the model holds there (written by another
        // thread; this request goes on reading). `opened`: tokens read here that count as read, not reused, below.
        size_t opened = 0;
        if (save_opening && opening > common && !eng.pc_writing->load()) {
            const std::vector<int32_t> head(toks.begin(), toks.begin() + opening);
            if (spx) { run_lock(); spx->prompt(head, pth, &routing); run_unlock(); }
            else evalp(std::vector<int32_t>(head.begin() + common, head.end()), &routing);
            opened = opening - common;
            common = opening;
            cached = head;
            suffix.assign(toks.begin() + common, toks.end());
            size_t free_ram = 0, total_ram = 0;
            if (Device* cpu = tmem::dev_by_type(DevType::Cpu)) tmem::dev_memory(cpu, &free_ram, &total_ram);
            const size_t need = (size_t)(model->kv_bytes_per_token() * opening) + ((size_t)256 << 20);   // about what the copy takes
            unsigned long long dfree = 0, dtot = 0;
            std::error_code dec;
            fs::create_directories(eng.pc_dir, dec);
            const bool room = !drive_space(eng.pc_dir.u8string(), dfree, dtot) || dfree > need + ((unsigned long long)10 << 30);
            if (need > eng.pc_limit) std::fprintf(stderr, "cache: this %zu-token opening is larger than the limit for saved openings; not saved\n", opening);
            else if (!room) std::fprintf(stderr, "cache: not saving the opening: the drive has less than 10 GB to spare\n");
            else if (free_ram && free_ram < 2 * need + ((size_t)4 << 30)) std::fprintf(stderr, "cache: not saving the opening: too little RAM free for the copy\n");
            else {
                auto e = std::make_shared<pcache::Entry>();
                e->tokens = head;
                e->snap = model->save();
                if (eng.spec) { e->has_spec = true; e->spec = eng.spec->state(); }
                eng.pc_writing->store(true);
                std::thread([e, dir = eng.pc_dir, id = eng.pc_identity, limit = eng.pc_limit, flag = eng.pc_writing] {
                    const auto t0 = Clock::now();
                    pcache::tidy(dir, limit, pcache::bytes_of(*e));
                    const bool ok = pcache::write(dir / pcache::file_name(id, e->tokens.data(), e->tokens.size()), id, *e);
                    std::fprintf(stderr, ok ? "cache: saved a %zu-token opening to the drive (%.0f MB, %.1f s); the next conversation that starts with it loads it instead of reading it\n"
                                            : "cache: couldn't write a %zu-token opening to the drive (%.0f MB, %.1f s)\n",
                                 e->tokens.size(), e->snap.bytes / 1048576.0, since(t0));
                    flag->store(false);
                }).detach();
            }
        }
        // (a hybrid model's point to go back to: the opening's end, as when the whole prompt is read in one go below;
        // a later turn in this prompt moves it there)
        if (!par && hp.hybrid && opening && common == opening) { model->checkpoint(); if (spx) spx->mark(); }
        // Hybrid models can't rewind, so they keep one point to go back to: the start of this reply's own turn. The
        // next message repeats everything before it word for word (the turn itself is written differently in the
        // history: no empty thinking block), so it carries on from there instead of reading the conversation again.
        // More such points (anchors) on the way there, at turns' starts at least 1,024 tokens apart (TIERLM_ANCHOR_EVERY):
        // a coding agent rewrites earlier turns (it trims old tool results), and the conversation then carries on
        // from the last anchor before the change instead of from the start.
        size_t split = 0;
        std::vector<size_t> stops_at;                             // where to stop and keep a checkpoint, in order
        if (!par && hp.hybrid) {
            static const char* const marks[] = {"<|im_start|>", "<start_of_turn>", "<|start_header_id|>", "<|start|>"};
            static const size_t every = [] { const char* e = std::getenv("TIERLM_ANCHOR_EVERY"); return (size_t)std::max(64, e ? std::atoi(e) : 1024); }();
            int32_t mark = -1;
            for (const char* m : marks) if ((mark = tok.find(m)) >= 0) break;
            if (mark >= 0) for (size_t i = toks.size(); i-- > common + 1;) if (toks[i] == mark) { split = i; break; }
            if (split > common) {
                size_t last = std::max(common, (size_t)std::max(0, model->checkpoint_pos()));
                for (size_t i = common + 1; i < split; ++i)
                    if (toks[i] == mark && i >= last + every && split >= i + every) { stops_at.push_back(i); last = i; }
                stops_at.push_back(split);
            }
        }
        struct Reading { std::atomic<long long>& n; ~Reading() { n = 0; } };
        auto reading = std::make_unique<Reading>(Reading{work_reading});
        work_reading = (long long)(toks.size() - common);
        auto take = [&](std::vector<int32_t>& part) {             // (the first part's memory as it is; the prompt's calls empty what they are given)
            prompt_times::Scope pt(prompt_times::PICKS);
            if (host_fast() && routing.empty()) routing.swap(part);
            else routing.insert(routing.end(), part.begin(), part.end());
        };
        if (split > common) {
            std::vector<int32_t> part;
            size_t at = common;
            for (size_t stop : stops_at) {
                const std::vector<int32_t> head(toks.begin(), toks.begin() + stop);
                if (spx) spx->prompt(head, pth, &part);
                else evalp(std::vector<int32_t>(head.begin() + at, head.end()), &part);
                take(part);
                model->checkpoint();
                if (spx) spx->mark();
                at = stop;
            }
            if (spx) { lg = spx->prompt(toks, pth, &part); spx->reset_stats(); }
            else lg = evalp(std::vector<int32_t>(toks.begin() + split, toks.end()), &part);   // (split: one connection only)
            take(part);
        } else {
            std::vector<int32_t> part;
            if (spx) { run_lock(); lg = spx->prompt(toks, pth, &part); run_unlock(); spx->reset_stats(); }   // also feeds the draft block
            else lg = evalp(suffix, &part);
            take(part);
            if (!par && hp.hybrid && common == 0) { model->checkpoint(); if (spx) spx->mark(); }
        }
        r.prompt_s = since(p0);
        reading.reset();
        common -= opened;                                         // (the opening read above was read, not reused)
        std::fprintf(stderr, "chat: %zu prompt tokens, %zu reused from the cache, %zu read at %.0f tok/s\n", toks.size(), (size_t)common,
                     toks.size() - common, (toks.size() - common) / std::max(r.prompt_s, 1e-9));
        if (prompt_times::on()) {
            namespace pt = prompt_times;
            const pt::Sums& t = pt::sums;
            double rest = r.prompt_s * 1000.0;
            for (double ms : t.ms) rest -= ms;
            std::fprintf(stderr, "prompt times: %zu tokens in %.1f ms: rows to the drafter %.1f (%d), checkpoints %.1f (%d), n-gram rows %.1f (%d), "
                                 "the prompt reader %.1f (%d), steps of up to 16 tokens %.1f (%d), preparing steps %.1f, sparse attention's keys %.1f, its blocks %.1f, "
                                 "experts' picks %.1f, room checks %.1f, everything else %.1f\n",
                         toks.size() - common, r.prompt_s * 1000.0, t.ms[pt::DRAFTER], t.n[pt::DRAFTER], t.ms[pt::CHECKPOINTS], t.n[pt::CHECKPOINTS],
                         t.ms[pt::NGRAM], t.n[pt::NGRAM], t.ms[pt::READER], t.n[pt::READER], t.ms[pt::SHORT_STEPS], t.n[pt::SHORT_STEPS],
                         t.ms[pt::PREPARE], t.ms[pt::KEYS], t.ms[pt::BLOCKS], t.ms[pt::PICKS], t.ms[pt::ROOM], rest);
        }
        r.n_prompt = toks.size();
        r.reused = common;
        cached = toks;
        activity.read(act, toks.size(), common, r.prompt_s, npast());

        std::vector<int> counts((size_t)L * E, 0);                // experts used while reading the prompt
        if (K > 0) for (size_t i = 0; i < routing.size(); ++i) if (routing[i] >= 0) counts[((i / K) % L) * E + routing[i]]++;   // (-1: a layer without experts)
        eng.add_usage(routing, K);
        if (on_prompt)
            on_prompt({{"n_prompt", toks.size()}, {"n_new", toks.size() - common}, {"reused", common}, {"prompt_s", r.prompt_s},
                       {"prompt_tps", (toks.size() - common) / std::max(r.prompt_s, 1e-9)}, {"counts", counts}, {"n_past", npast()}});

        std::vector<int32_t> out;
        size_t shown = 0;
        auto g0 = Clock::now();
        int quiet = 0;                                            // tokens in a row that showed nothing
        auto emit = [&](const std::string& visible, size_t upto) {
            tl_gen = (int)out.size();
            ++work_words;
            // Nothing new to show: every 8th such token the listener is still asked (with no text), so Stop and a
            // closed connection end a reply that writes only what isn't shown (it went on for minutes otherwise)
            tl_past = npast();                                    // (also while nothing shows: thinking, a tool call. The
                                                                  // page's context meter reads it, and an old value said 0)
            if (upto <= shown) return !on_token || ++quiet % 8 != 0 || on_token(std::string(), out.size() / std::max(since(g0), 1e-9), routing);
            quiet = 0;
            const std::string delta = visible.substr(shown, upto - shown);
            shown = upto;
            activity.wrote(act, out.size(), since(g0), npast());
            r.text += delta;
            tl_past = npast();
            return on_token ? on_token(delta, out.size() / std::max(since(g0), 1e-9), routing) : true;
        };
        std::string visible, raw;                                 // raw: the reply as the model wrote it (harmony: before display)
        const int32_t h_return = tok.find("<|return|>"), h_call = tok.find("<|call|>"), h_end = tok.find("<|end|>"), h_eot = tok.find("<|endoftext|>");
        const bool g4 = eng.chat == ChatFmt::Gemma4;
        const int32_t g4_open = tok.find("<|channel>"), g4_close = tok.find("<channel|>"), g4_think = tok.find("<|think|>");
        const int32_t g4_tool_resp = g4 ? tok.find("<|tool_response>") : -1;   // (after its tool calls: their results are the app's)
        const int32_t ink_stop = ink ? tok.find(inkling::kStop) : -1;
        const bool m5r = eng.chat == ChatFmt::Mistral5;              // (Mistral 5: its thinking and tool-call marks go on)
        const int32_t m5_marks_ids[4] = {m5r ? tok.find(mistral5::kThink) : -1, m5r ? tok.find(mistral5::kThinkEnd) : -1,
                                         m5r ? tok.find(mistral5::kCalls) : -1, m5r ? tok.find(mistral5::kArgs) : -1};
        auto ink_block_tok = [&](int32_t t) {
            for (const std::string* k : {&inkling::kModel, &inkling::kEnd, &inkling::kText, &inkling::kThink, &inkling::kTool})
                if (t == tok.find(*k)) return true;
            return false;
        };
        // GLM: its thinking and tool-call tags are special tokens too; a reply ends at the next turn's token (the user's,
        // or a tool result's after its calls) or at the end of text
        const int32_t glm_user = glmf ? tok.find("<|user|>") : -1, glm_obs = glmf ? tok.find("<|observation|>") : -1,
                      glm_eot = glmf ? tok.find("<|endoftext|>") : -1;
        auto is_end = [&](int32_t t) {
            if (glmf) return t == glm_user || t == glm_obs || t == glm_eot || t == tok.eos() || t == tok.eot();
            if (harm) return t == h_return || t == h_call || t == h_eot || (t == tok.eos() && t != h_end);
            if (mu) return t == tok.eot() || t == tok.eos();        // (<|eom|>, <|start|>, <|message|>: the reply's next message)
            if (ink) return t == ink_stop || ((t == tok.eos() || t == tok.eot()) && !ink_block_tok(t));   // (its blocks' tokens go on)
            if (g4 && t == g4_tool_resp) return true;
            if (g4 && (t == g4_open || t == g4_close || t == g4_think)) return false;   // (Gemma 4's thinking goes on)
            if (m5r) for (int32_t k : m5_marks_ids) if (k >= 0 && t == k) return false;
            return t == tok.eos() || t == tok.eot() || tok.is_control(t);
        };
        // Tokens that are never picked (their scores set to -inf in a copy of each row). "ignore_eos": the reply goes
        // on to max_tokens (to time long replies), so the end-of-reply tokens.
        std::vector<int32_t> no_end;
        std::vector<float> unended;
        const bool ignore_eos = tl_ignore_eos;
        tl_ignore_eos = false;                                    // (one request's: the thread serves others later)
        const int think_budget = tl_think_budget;
        tl_think_budget = 0;
        const int32_t think_open_id = tok.find("<think>"), think_close_id = tok.find("</think>");
        const bool budgeted = think_budget > 0 && think_close_id >= 0 && !harm && !ink && !g4;
        // (the state of the written reply: add() keeps it; a step's picks look past it through the tokens not yet
        // added, as speculative decoding picks a whole check's tokens before they're added)
        bool in_think = budgeted && pre.find("<think>") != std::string::npos;
        int think_n = 0;
        bool think_nl = false;
        bool force_close = false, budget_told = false;
        // (is the closing token due after `ahead`? every: or after some of its first tokens, one or more)
        auto budget_due = [&](const std::vector<int32_t>& ahead, bool every) {
            if (!budgeted) return false;
            bool inth = in_think, nl = think_nl;
            int n = think_n;
            auto due = [&] { return inth && n >= think_budget && (nl || n >= think_budget + 512); };
            for (int32_t t : ahead) {
                if (t == think_open_id) inth = true;
                else if (t == think_close_id) inth = false;
                else if (inth) { ++n; const std::string piece = tok.decode({t}); if (!piece.empty()) nl = piece.back() == '\n'; }
                if (every && due()) return true;
            }
            return due();
        };
        auto budget_force = [&](const std::vector<int32_t>& ahead) {
            const bool f = budget_due(ahead, false);
            if (f && !budget_told) {
                budget_told = true;
                std::fprintf(stderr, "chat: the thinking reached its limit (%d tokens), so it was closed and the answer begins\n", think_budget);
            }
            return f;
        };
        if (ignore_eos && max_tokens > 0)
            for (int32_t t = 0; t < (int32_t)tok.vocab_size(); ++t) if (is_end(t)) no_end.push_back(t);
        // Inkling 2 with thinking off: the prompt says "Thinking effort level: 0", as its template does, and the model
        // opens thinking blocks all the same (Mini, on an RTX 5090: a few lines before most replies, and all of a
        // 500-token limit before a program). Off is off: the thinking block's token is never picked either, so a
        // reply's blocks are its text and its tool calls.
        if (ink && think == 0)
            if (const int32_t t = tok.find(inkling::kThink); t >= 0) no_end.push_back(t);
        auto unend = [&](const float* row, size_t n) -> const float* {
            if (force_close && (size_t)think_close_id < n) {               // (the thinking budget is spent)
                unended.assign(n, -INFINITY);
                unended[think_close_id] = 0.0f;
                return unended.data();
            }
            if (no_end.empty()) return row;
            unended.assign(row, row + n);
            for (int32_t t : no_end) if ((size_t)t < n) unended[t] = -INFINITY;
            return unended.data();
        };
        // Recent tokens for the repetition penalty (the cache, then `extra`), leaving out control tokens such as the
        // end-of-reply marker: penalising those would stop the model from finishing.
        auto recent_with = [&](const std::vector<int32_t>& extra) {
            std::vector<int32_t> rc;
            auto skip = [&](int32_t t) { return is_end(t) || tok.is_control(t); };
            for (size_t j = extra.size(); j > 0 && (int)rc.size() < sp.repeat_last_n; --j) if (!skip(extra[j - 1])) rc.push_back(extra[j - 1]);
            for (size_t j = cached.size(); j > 0 && (int)rc.size() < sp.repeat_last_n; --j) if (!skip(cached[j - 1])) rc.push_back(cached[j - 1]);
            return rc;
        };
        // Adds a chosen token to the reply and streams its text. False when the reply must end here.
        // (decoded: the reply's tokens decoded so far, each added once; decoding all of them again for every token
        // was 5 s of a 9,572-token reply on a 2.1 GHz Xeon, growing with the square of the length)
        std::string decoded;
        auto add = [&](int32_t id) {
            out.push_back(id);
            tok.decode_append(decoded, id);
            if (budgeted) {                                       // (closed at the end of a line, or 512 tokens past the limit)
                if (id == think_open_id) in_think = true;
                else if (id == think_close_id) in_think = false;
                else if (in_think) { ++think_n; if (!decoded.empty()) think_nl = decoded.back() == '\n'; }
            }
            const size_t from = tok.strip_len(decoded), upto = utf8_complete(decoded);   // (as tok.decode(out), then whole characters)
            raw = pre;
            if (upto > from) raw.append(decoded, from, upto - from);
            visible = harm ? harmony::display(raw) : ink ? inkling::display(raw) : mu ? muse::display(raw) : g4 ? gemma4::display(raw) : m5r ? mistral5::display(raw) : raw;
            // A stop string: end the reply just before it.
            size_t cut = std::string::npos;
            for (const auto& st : stops)
                if (!st.empty()) { size_t p = visible.find(st, shown > st.size() ? shown - st.size() : 0); if (p < cut) cut = p; }
            if (cut != std::string::npos) {
                r.full = native ? raw : visible.substr(0, cut);
                const size_t tc = use_tools && !native ? agent::tool_call_pos(r.full) : std::string::npos;
                emit(visible, std::max(std::min(cut, tc), shown));
                r.stop = "stop";
                return false;
            }
            // Hold back text that could be the start of a stop string.
            size_t hold = 0;
            for (const auto& st : stops)
                for (size_t k = st.empty() ? 0 : std::min(st.size() - 1, visible.size()); k > hold; --k)
                    if (visible.compare(visible.size() - k, k, st, 0, k) == 0) { hold = k; break; }
            size_t limit = visible.size() - hold;
            if (use_tools && !native) {                            // a tool call isn't shown as text
                const size_t tc = agent::tool_call_pos(visible);
                if (tc != std::string::npos) limit = std::min(limit, tc);
                else if (agent::answer_start(visible) != std::string::npos) {
                    const std::string mk = agent::kToolOpen;
                    for (size_t k = std::min(mk.size() - 1, visible.size()); k > 0; --k)
                        if (visible.compare(visible.size() - k, k, mk, 0, k) == 0) { limit = std::min(limit, visible.size() - k); break; }
                }
            }
            if (!emit(visible, limit)) { r.stop = "abort"; return false; }
            if (!tl_ignore_eos && out.size() % 32 == 0 && stuck_repeating(out)) {   // (not the benchmark page: it writes on whatever comes)
                std::fprintf(stderr, "chat: the reply was repeating itself word for word, so it was ended after %zu tokens\n", out.size());
                r.stop = "loop";
                return false;
            }
            return true;
        };
        // Which experts each written word used: for the page's expert map, the learned use, and the VRAM experts that
        // follow the conversation. The engine writes them where the router does and sends them back in one copy a check
        // (20 KB for Qwen4-35B-A3B). With every expert on the card: where the engine sends them (Qwen4 on an RTX 50, or
        // TIERLM_Q4X_PICKS=1; elsewhere the map stays empty, as from 0.9.8.3 on). TIERLM_ROUTING_ALWAYS=1: asked for in any case.
        static const bool rt_always = [] { const char* e = std::getenv("TIERLM_ROUTING_ALWAYS"); return e && std::strcmp(e, "0"); }();
        const bool rt_picks = model->picks_back();
        const bool rt_write = rt_always || rt_picks || !model->placement().all_on_gpu();
        std::vector<int32_t>* const rtw = rt_write ? &routing : nullptr;
        if (!rt_write) routing.clear();
        auto plain = [&] {                                                // one word per step
            for (;;) {
                if ((int)out.size() >= max_tokens) { r.stop = "length"; break; }
                force_close = budget_force({});
                const int32_t id = sample(unend(lg.data(), lg.size()), lg.size(), sp, recent_with({}), rng);
                if (is_end(id)) { r.stop = "end"; break; }
                if (npast() + 1 >= ctx_lim) { r.stop = "context"; break; }
                if (par) eng.batch.give(std::move(lg));
                lg = evalm({id}, rtw);                                    // also tells us which experts it used
                if (rtw) eng.add_usage(routing, K);
                cached.push_back(id);
                if (!add(id)) break;
            }
        };
        // Several connections: someone else has started writing too
        auto others = [&] { std::lock_guard<std::mutex> lb(eng.batch.m); return eng.batch.active > 1; };
        if (!spx) plain();
        else {
            // Speculative decoding: each check yields one or more tokens, all chosen by the model itself.
            std::vector<int32_t> kept;                                    // experts picked for x and the accepted guesses
            const size_t per_tok = (size_t)L * std::max(K, 0);
            auto routing_of = [&](size_t j) {                             // the dashboard shows one token's picks at a time
                if (per_tok == 0 || kept.size() < (j + 1) * per_tok) routing.clear();
                else routing.assign(kept.begin() + j * per_tok, kept.begin() + (j + 1) * per_tok);
            };
            int32_t cur = -1;                                             // the token being checked
            auto pick = [&](const float* row, const std::vector<int32_t>& acc) {
                std::vector<int32_t> extra;
                if (cur >= 0) extra.push_back(cur);
                extra.insert(extra.end(), acc.begin(), acc.end());
                force_close = budget_force(extra);
                return sample(unend(row, (size_t)hp.n_vocab), (size_t)hp.n_vocab, sp, recent_with(extra), rng);
            };
            // Sampling: speculative sampling (guesses drawn from the draft block's own probabilities, kept by the
            // ratio of the model's to the draft block's); the reply follows the model's distribution exactly either
            // way, but more guesses are kept (Flash-Next IQ3_XXS, 5090, a story at 0.7: 63 tok/s against 46-52).
            // TIERLM_SPEC_SAMPLING=0: guess the best, keep it if the model's draw agrees.
            static const bool spec_sampling = !(std::getenv("TIERLM_SPEC_SAMPLING") && !std::strcmp(std::getenv("TIERLM_SPEC_SAMPLING"), "0"));
            struct ClearSampling { Speculator* s; ~ClearSampling() { s->clear_sampling(); } } clear_sampling{spx};
            // The new engine picks and accepts on the card with this reply's settings, so no row of logits comes back
            // (set_card_sampling: the same tokens as pick and the distribution below from the same generator). Default
            // on wherever that engine runs; TIERLM_Q4X_CARD_SAMPLING=0: only a plain greedy pick is made there, and
            // only with the "engine_v2_accept" setting, as before. Picked on the host still: a reply with banned
            // tokens, top_k above 1024, penalties over more than 1024 tokens, and every check in which the thinking
            // budget may force its closing token (from there on until it is closed; the answer is the card's again).
            static const bool card_sampling = !(std::getenv("TIERLM_Q4X_CARD_SAMPLING") && !std::strcmp(std::getenv("TIERLM_Q4X_CARD_SAMPLING"), "0"));
            const bool penalised = (sp.repeat_penalty > 0.0f && sp.repeat_penalty != 1.0f) || sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f;
            if (card_sampling && no_end.empty() && (sp.temperature <= 0.0f || sp.top_k <= 1024) && (!penalised || sp.repeat_last_n <= 1024))
                spx->set_card_sampling([&, penalised](int32_t x0, const std::vector<int32_t>& guesses, Speculator::CardRules& cr) {
                    std::vector<int32_t> toks(1, x0);
                    toks.insert(toks.end(), guesses.begin(), guesses.end());
                    if (budgeted && think_n + (int)toks.size() >= think_budget && budget_due(toks, true)) return false;
                    cr.s = sp;
                    if (penalised) {
                        cr.recent = recent_with({});
                        for (int32_t t : toks) cr.skip.push_back(is_end(t) || tok.is_control(t));
                    } else cr.skip.assign(toks.size(), 1);
                    return true;
                }, &rng);
            spx->set_device_accept(eng.dev_accept && sp.temperature <= 0.0f && sp.repeat_penalty == 1.0f && sp.presence_penalty == 0.0f &&
                                   sp.frequency_penalty == 0.0f && no_end.empty() && !budgeted);
            if (sp.temperature > 0.0f && spec_sampling && no_end.empty())
                spx->set_sampling([&](const float* row, const std::vector<int32_t>& ctx) {
                    force_close = budget_force(ctx);                // (ctx: the tokens before this row not yet added)
                    return distribution(unend(row, (size_t)hp.n_vocab), (size_t)hp.n_vocab, sp, recent_with(ctx));
                }, &rng);
            int32_t x = pick(lg.data(), {});
            int32_t handed = -1;                                          // x, when the reply goes on in shared steps
            for (;;) {
                if ((int)out.size() >= max_tokens) { r.stop = "length"; break; }
                if (is_end(x)) { r.stop = "end"; break; }
                if (npast() + 1 >= ctx_lim) { r.stop = "context"; break; }
                if (par && others()) { handed = x; break; }               // share the steps from here on
                cur = x;
                run_lock();
                const std::vector<int32_t> prod = spx->step(x, eng.threads, pick, is_end, K > 0 && rt_write ? &kept : nullptr);
                run_unlock();
                if (rt_write) eng.add_usage(kept, K);
                cur = -1;
                cached.push_back(x);                                      // x and the accepted guesses are now cached
                cached.insert(cached.end(), prod.begin(), prod.end() - 1);
                routing_of(0);
                bool go = add(x);
                for (size_t j = 0; go && j + 1 < prod.size(); ++j) {
                    if ((int)out.size() >= max_tokens) { r.stop = "length"; go = false; break; }
                    routing_of(j + 1);
                    go = add(prod[j]);
                }
                if (!go) break;
                x = prod.back();
            }
            if (handed >= 0) {                                            // x is chosen, not yet in the cache
                std::fprintf(stderr, "chat: another reply started: this one goes on in shared steps, without guessing ahead\n");
                spx->forget_after(npast());
                lg = evalm({handed}, rtw);
                if (rtw) eng.add_usage(routing, K);
                cached.push_back(handed);
                if (add(handed)) plain();
            }
            const SpecStats& st = spx->stats();
            r.drafted = st.drafted; r.accepted = st.accepted; r.checks = st.steps; r.looked = st.looked; r.look_ok = st.look_ok;
            r.guess_ms = st.guess_s * 1e3; r.check_ms = st.check_s * 1e3; r.catch_ms = st.catch_s * 1e3;
            if (st.carded > 0) std::fprintf(stderr, "reply: %d of %d checks picked on the graphics card\n", st.carded, st.steps);
        }
        if (r.stop != "stop") r.full = native ? raw : visible;
        if (r.stop != "stop" && r.stop != "abort") {                                  // release held-back text
            const size_t tc = use_tools && !native ? agent::tool_call_pos(visible) : std::string::npos;
            emit(visible, tc == std::string::npos ? visible.size() : tc);
        }
        r.n_gen = out.size();
        r.gen_s = since(g0);
        eng.save_usage();
        std::string vram_note;                                   // how much of this reply's expert work VRAM did
        {
            std::lock_guard<std::mutex> lk(eng.usage_mu);
            if (eng.picks > 0) {
                r.vram_pct = (int)std::lround(100.0 * eng.picks_vram / eng.picks);
                vram_note = "; VRAM experts did " + std::to_string(r.vram_pct) + "% of this reply's expert work";
            }
            eng.last_vram_pct = r.vram_pct;
            eng.last_moves = 0; eng.last_move_bytes = eng.last_move_ms = 0;
            eng.picks = eng.picks_vram = 0;
        }
        if (model->live_hot()) {                                 // the VRAM set moves: count where each pick really was
            const Model::LiveStats ls = model->live_stats();
            if (ls.picks > 0) {
                char b[240];
                if (ls.swaps > 0 && ls.swap_ms > 0)
                    std::snprintf(b, sizeof b, "; VRAM experts did %d%% of this reply's expert work (%lld moved into VRAM, %.0f ms: %.0f MB both ways, %.1f GB/s)",
                                  (int)std::lround(100.0 * ls.hits / ls.picks), ls.swaps, ls.swap_ms, ls.swap_bytes / 1048576.0,
                                  ls.swap_bytes / 1e9 / (ls.swap_ms / 1000.0));
                else
                    std::snprintf(b, sizeof b, "; VRAM experts did %d%% of this reply's expert work (none moved into VRAM)",
                                  (int)std::lround(100.0 * ls.hits / ls.picks));
                vram_note = b;
                r.vram_pct = (int)std::lround(100.0 * ls.hits / ls.picks); r.moved = ls.swaps;
                eng.last_vram_pct = r.vram_pct;
                eng.last_moves = ls.swaps; eng.last_move_bytes = ls.swap_bytes; eng.last_move_ms = ls.swap_ms;
            }
            model->reset_live_stats();
        }
        if (r.checks > 0 && r.drafted > 0)
            std::fprintf(stderr, "reply: %zu tokens at %.1f tok/s (%s); speculative: %.1f tokens per check, %zu of %zu guesses kept"
                         " (prompt lookup: %zu of %zu); per check: guessing %.1f ms, checking %.1f ms, draft block catching up %.1f ms\n",
                         r.n_gen, r.n_gen / std::max(r.gen_s, 1e-9), r.stop.c_str(),
                         (double)r.n_gen / r.checks, r.accepted, r.drafted, r.look_ok, r.looked,
                         r.guess_ms / r.checks, r.check_ms / r.checks, r.catch_ms / r.checks);
        else
            std::fprintf(stderr, "reply: %zu tokens at %.1f tok/s (%s)\n", r.n_gen, r.n_gen / std::max(r.gen_s, 1e-9), r.stop.c_str());
        if (!vram_note.empty()) std::fprintf(stderr, "reply: %s\n", vram_note.c_str() + 2);
        if (RamPool::Stats ps; eng.model->pool_stats(ps) && ps.picks > 0 && r.n_gen > 0)      // (the prompt's reads with the reply's)
            std::fprintf(stderr, "reply: RAM pool: %.1f experts a word from RAM, %.1f from the drive (%.1f ms a word)\n", (double)(ps.picks - ps.reads) / r.n_gen,
                         (double)ps.reads / r.n_gen, ps.read_ms / r.n_gen);
        activity.finish(act, true, r.stop, r.n_gen, r.gen_s, r.checks, r.accepted, npast());
        // This reply's thinking, for when an app sends the reply back without it (split as the API routes send it).
        if (keep_thinking && last_msg.is_object()) {
            try {
                agent::Parsed pc;
                if (use_tools) pc = parse_calls(r.full, tools);
                const auto [reasoning, answer] = agent::split_thinking(pc.calls.empty() ? r.text : pc.content);
                if (!reasoning.empty() && (!think_memo::strip(answer).empty() || !pc.calls.empty()))
                    think_kept.put(think_memo::key(&last_msg, answer, pc.calls), think_memo::strip(reasoning));
            } catch (...) {}
        }
        return r;
    };

    // ---- long conversations: fitting the context, the archive and looking back at it ----
    // Saved chats live in a "chats" folder next to the settings file (see chats.h).
    const fs::path chats_dir = [&] { std::error_code ec; return fs::absolute(fs::u8path(a.settings), ec).parent_path() / "chats"; }();
    // Set once the embedding slot exists (further down): text -> unit vector, or empty when no embedding model is loaded.
    std::function<std::vector<float>(const std::string&, bool)> embed_for_recall;
    // How many tokens a conversation's prompt is, exactly as generate() will build it.
    auto prompt_tokens = [&](const json& messages, const agent::ojson& tools) {
        const bool harm = eng.chat == ChatFmt::Harmony;
        json msgs = messages;
        std::vector<std::string> pics;
        try { pics = take_pictures(msgs); } catch (...) {}
        tierlm_msgs::literal_specials(msgs, eng.specials, Tokenizer::kLiteral);   // (as generate() does)
        if (api_keep()) think_memo::recall(msgs, think_kept);        // (as generate() will)
        std::string m5_bos, m5_eos;
        if (eng.chat == ChatFmt::Mistral5) m5_marks(m5_bos, m5_eos);
        int n = (int)eng.tok.encode(harm ? harmony::prompt(msgs, tools, eng.identity, effort_now())
                                    : eng.chat == ChatFmt::Mistral5 ? mistral5::prompt(msgs, tools, m5_effort_now(), m5_bos, m5_eos)
                                    : eng.chat == ChatFmt::Inkling ? inkling::prompt(msgs, tools, think_mode())
                                    : eng.chat == ChatFmt::Muse ? muse::prompt(msgs, tools, muse_effort_now(think_mode()))
                                    : eng.chat == ChatFmt::Glm ? glm::prompt(msgs, tools, think_mode(), eng.glm_layout)
                                    : eng.qwen4 ? qwen::prompt4(msgs, tools, qwen4_effort_now(think_mode()))
                                    : eng.qwen_family ? qwen::prompt(msgs, tools, think_mode(), qwen_effort_now(), eng.qwen_effort)
                                         : format_chat(agent::with_tools(msgs, tools, eng.tool_fmt), eng.chat, eng.tok, think_mode()), true).size();
        for (const std::string& b : pics) {                        // each image: its words instead of one pad token
            int w = 0, h = 0;
            if (eng.vision && image_size((const uint8_t*)b.data(), b.size(), &w, &h)) n += eng.vision->tokens_for(w, h, eng.image_tokens_for(tl_image_tokens)) - 1;
        }
        return n;
    };
    // Drops the oldest messages (never the system message or the last one) until the prompt is at most `budget`
    // tokens, and so that what's left starts with a message from the user. Returns how many were dropped.
    // keep_from (0.9.12): a message that stays, with all after it, even when the first one left isn't the user's
    // (the reply Keep going continues): a short note from the user goes before it then, as chat formats expect.
    auto drop_oldest = [&](json& messages, const agent::ojson& tools, int budget, size_t keep_from = SIZE_MAX) {
        const size_t first = !messages.empty() && messages[0].value("role", std::string()) == "system" ? 1 : 0;
        if (messages.size() <= first + 1 || prompt_tokens(messages, tools) <= budget) return 0;
        keep_from = std::min(keep_from, messages.size() - 1);
        auto without = [&](size_t k) {                          // the first k messages after the system one left out
            json m = json::array();
            for (size_t i = 0; i < messages.size(); ++i) if (i < first || i >= first + k) m.push_back(messages[i]);
            return m;
        };
        if (keep_from <= first) return 0;
        size_t lo = 1, hi = keep_from - first;                  // binary search for the fewest that's enough
        while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            if (prompt_tokens(without(mid), tools) <= budget) hi = mid; else lo = mid + 1;
        }
        size_t k = lo;
        while (first + k < keep_from && messages[first + k].value("role", std::string()) != "user") ++k;
        messages = without(k);
        if (messages.size() > first && messages[first].value("role", std::string()) != "user")
            messages.insert(messages.begin() + (std::ptrdiff_t)first,
                            json{{"role", "user"}, {"content", "(Earlier messages of this conversation were archived.)"}});
        return (int)k;
    };

    // Makes an app's conversation fit the context, for apps that send more than fits (Open WebUI's built-in tools
    // write a whole file into a tool call, then read and show it again, all in one turn). First the long parts of
    // earlier messages are shortened, keeping their start and end: tool results, the text in the model's tool calls,
    // earlier replies; the system message and the last message stay whole. Then, if still needed, the oldest
    // messages are dropped. Returns what was done, for the log ("" when it already fit or nothing helped).
    // shorten_long: the first half of that, on its own: true once it fits. end_heavy (0.9.12): a message that keeps
    // mostly its end (the reply Keep going continues: the model needs to see where it stopped).
    auto shorten_long = [&](json& messages, const agent::ojson& tools, int budget, int& shortened, size_t end_heavy = SIZE_MAX) -> bool {
        if (prompt_tokens(messages, tools) <= budget) return true;
        auto cut = [](std::string& t, size_t keep, bool end) {           // keep the start and the end, mark the middle
            if (t.size() <= keep + 64) return false;
            size_t a = end ? keep / 6 : keep * 2 / 3, b = t.size() - (keep - a);
            while (a > 0 && (t[a] & 0xC0) == 0x80) --a;                   // (not inside a UTF-8 character)
            while (b < t.size() && (t[b] & 0xC0) == 0x80) ++b;
            t = t.substr(0, a) + "\n[... " + std::to_string(b - a) + " characters left out to fit the context ...]\n" + t.substr(b);
            return true;
        };
        for (size_t keep : {6000u, 2000u, 600u}) {
            bool any = false;
            for (size_t i = 0; i + 1 < messages.size(); ++i) {
                json& m = messages[i];
                const std::string role = m.value("role", std::string());
                if (role == "system") continue;
                if (m.contains("content") && m["content"].is_string()) {
                    std::string t = m["content"].get<std::string>();
                    // (the reply being continued keeps more, most of it its end: up to 12,000 characters, about a
                    // quarter of what fits)
                    const size_t more = std::min<size_t>(12000, (size_t)std::max(budget, 0));
                    if (cut(t, i == end_heavy ? std::max(keep, more) : keep, i == end_heavy)) { m["content"] = t; any = true; ++shortened; }
                }
                if (role == "assistant" && m.contains("tool_calls") && m["tool_calls"].is_array())
                    for (auto& c : m["tool_calls"]) {
                        if (!c.contains("function") || !c["function"].contains("arguments") || !c["function"]["arguments"].is_string()) continue;
                        json args = json::parse(c["function"]["arguments"].get<std::string>(), nullptr, false);
                        if (!args.is_object()) continue;
                        bool changed = false;
                        for (auto it = args.begin(); it != args.end(); ++it)   // (the arguments stay valid JSON)
                            if (it.value().is_string()) {
                                std::string t = it.value().get<std::string>();
                                if (cut(t, keep, false)) { it.value() = t; changed = true; }
                            }
                        if (changed) { c["function"]["arguments"] = args.dump(); any = true; ++shortened; }
                    }
            }
            if (any && prompt_tokens(messages, tools) <= budget) return true;
        }
        return false;
    };
    auto fit_messages = [&](json& messages, const agent::ojson& tools, int budget) -> std::string {
        if (prompt_tokens(messages, tools) <= budget) return "";
        int shortened = 0;
        if (shorten_long(messages, tools, budget, shortened))
            return "shortened " + std::to_string(shortened) + " long parts of earlier messages";
        const int n = drop_oldest(messages, tools, budget);
        std::string what = shortened ? "shortened " + std::to_string(shortened) + " long parts of earlier messages" : "";
        if (n > 0) what += (what.empty() ? "" : " and ") + std::string("left out the ") + std::to_string(n) + " oldest messages";
        return what;
    };

    // How much of the context an app's instructions and tool descriptions take before the conversation starts.
    // Open WebUI's built-in tools alone are about 16,500 tokens: with a 24K context that leaves 8K for the work, and
    // making the conversation fit can't shorten those. When they take more than a quarter of the context, the window
    // says so (once per size), and the person using the app is told in a reply (once an hour per device and size;
    // "api_tools_notice": false turns that off). Returns the note for the reply, or "".
    struct Told { std::mutex m; std::map<std::string, std::chrono::steady_clock::time_point> at; };
    auto told = std::make_shared<Told>();
    // (key: set to what to pass to told_note once the note has gone out in a reply)
    auto overhead_note = [&, told](const json& messages, const agent::ojson& tools, const std::string& client, std::string& key) -> std::string {
        key.clear();
        if (tools.empty() || !eng.model) return "";
        json head = json::array();
        if (!messages.empty() && messages[0].value("role", std::string()) == "system") head.push_back(messages[0]);
        head.push_back({{"role", "user"}, {"content", ""}});
        const int ctx = eng.slots.empty() ? eng.model->max_ctx() : eng.ctx_per;
        const int n = prompt_tokens(head, tools);
        if (n * 4 <= ctx) return "";
        static std::mutex m;
        static std::set<int> logged;
        const auto now = std::chrono::steady_clock::now();
        bool tell;
        const std::string k = client + "/" + std::to_string(n / 500);
        {
            std::lock_guard<std::mutex> lk(m);
            if (logged.insert(n / 500).second)
                std::fprintf(stderr, "api: the app's instructions and its %zu tools take %d of the %d-token context (%d%%) before the "
                                     "conversation starts. In Open WebUI, Function Calling: Legacy (the chat's controls, or the model's "
                                     "Advanced Params) or the model's Builtin Tools switch leaves its built-in tools out\n",
                             tools.size(), n, ctx, n * 100 / ctx);
        }
        {
            std::lock_guard<std::mutex> lk(told->m);
            auto it = told->at.find(k);
            tell = it == told->at.end() || now - it->second > std::chrono::hours(1);
        }
        {
            std::lock_guard<std::recursive_mutex> sl(settings_mu);
            if (!settings.value("api_tools_notice", true)) return "";
        }
        if (!tell) return "";
        key = k;
        auto num = [](int v) { std::string t = std::to_string(v); for (int i = (int)t.size() - 3; i > 0; i -= 3) t.insert((size_t)i, ","); return t; };
        return "\n\n---\n**tierlm:** this app's instructions and its " + std::to_string(tools.size()) + " tools take " + num(n) + " of the model's " +
               num(ctx) + "-token context (" + std::to_string(n * 100 / ctx) + "%) before your conversation starts, leaving about " +
               num(std::max(0, ctx - n)) + " for your work. Turn off the tools you don't need to give it more room. In Open WebUI: "
               "the sliders icon next to the model name \u2192 Advanced Params \u2192 Function Calling \u2192 Legacy (this chat), or the "
               "model's Builtin Tools switch (every chat).";
    };
    auto told_note = [told](const std::string& key) {
        if (key.empty()) return;
        std::lock_guard<std::mutex> lk(told->m);
        told->at[key] = std::chrono::steady_clock::now();
    };

    svr.Post("/api/chat", [&](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.contains("messages") || !body["messages"].is_array()) {
            res.status = 400;
            res.set_content("{\"error\":\"expected {\\\"messages\\\": [...]}\"}", "application/json; charset=utf-8");
            return;
        }
        name_source(req, true);
        auto lock = std::make_shared<Hold>();                              // held until the stream ends
        res.set_header("Cache-Control", "no-cache");
        const bool local = is_local(req);                                   // saved chats are read only for this computer

        res.set_chunked_content_provider("text/event-stream", [&, body, lock, local](size_t, httplib::DataSink& sink) {
            // (0.9.11) The page's events go out from a thread of their own, so writing never waits for the page to
            // take them: a page busy drawing a long reply (or a 3D preview) read them late, and every token waited.
            AsyncSink out(sink, body.value("direct_write", false));
            auto send = [&](const json& j) { return out.push("data: " + dump(j) + "\n\n"); };
            // (0.9.14) "merge_tokens": true (the page): one "tokens" event per write instead of a "token" event per token
            const bool merge = body.value("merge_tokens", false);
            auto batch = std::make_shared<TokenBatch>();
            if (merge) { out.pend_out = [batch] { return batch->take(); }; out.slice_ms = 8; }
            // Wait in line, telling the page how many requests are ahead ("queue" events), so it can say so.
            bool gone = false;
            if (!line.enter_reply(mu, *lock, reply_slots, [&] { return gone || !sink.is_writable(); },
                                  [&](int ahead) { if (!send({{"type", "queue"}, {"ahead", ahead}})) gone = true; })) {
                if (!gone) send({{"type", "error"}, {"message", "waited too long for earlier replies to finish"}});
                out.finish(); sink.done();
                return true;
            }
            if (!eng.model && idle_out) {                                  // put away for being idle: back first
                send({{"type", "reloading"}, {"name", idle_name()}, {"minutes", idle_minutes()}});
                std::string err;
                if (!bring_back(err)) { send({{"type", "error"}, {"message", err}}); out.finish(); sink.done(); return true; }
            }
            if (!eng.model) {
                send({{"type", "error"}, {"message", "no model loaded: choose one on the setup screen"}});
                out.finish(); sink.done();
                return true;
            }
            try {
                Sampling sp;
                sp.temperature = body.value("temperature", sp.temperature);
                sp.top_p = body.value("top_p", sp.top_p);
                sp.top_k = body.value("top_k", sp.top_k);
                sp.min_p = body.value("min_p", sp.min_p);
                sp.repeat_penalty = body.value("repeat_penalty", sp.repeat_penalty);
                sp.presence_penalty = body.value("presence_penalty", sp.presence_penalty);
                sp.frequency_penalty = body.value("frequency_penalty", sp.frequency_penalty);
                sp.repeat_last_n = body.value("repeat_last_n", sp.repeat_last_n);
                // Longest reply in tokens; 0 or less (the default) means no limit: the reply ends when the model
                // finishes or the context window is full. Thinking models (Qwen3.x) need thousands of tokens.
                const int max_tokens = body.value("max_tokens", -1);
                tl_image_tokens = body.value("image_tokens", 0);      // image detail (0: automatic)
                take_think(body);
                const int L = eng.model->hparams().n_layer, K = eng.model->hparams().n_expert_used;
                // The workspace (tierlm's own page): the model gets the folder's tools and is told about them. The
                // tools only describe; running them is /api/workspace/tool, which only this computer's page can use.
                json messages = body["messages"];
                agent::ojson tools = agent::ojson::array();
                const std::string ws = sget("workspace_folder");
                if (local && body.value("workspace", false) && !ws.empty()) {      // (another device isn't told the folder)
                    const bool sees = eng.vision != nullptr;             // (a model with its vision file: view_image too)
                    // run_command when the page's "Let the model run commands" is on (the person approves each one)
                    static const bool cmds_ok = !(std::getenv("TIERLM_RUN_COMMANDS") && std::string(std::getenv("TIERLM_RUN_COMMANDS")) == "0");
                    const bool cmds = cmds_ok && body.value("commands", false);
                    const bool shots = body.value("screenshots", false);   // (the page's "Let the model screenshot its pages")
                    tools = workspace::tools(sees, cmds, shots);
                    const std::string note = workspace::instructions(ws, sees, cmds, shots);
                    if (!messages.empty() && messages[0].value("role", std::string()) == "system")
                        messages[0]["content"] = messages[0].value("content", std::string()) + "\n\n" + note;
                    else messages.insert(messages.begin(), json{{"role", "system"}, {"content", note}});
                }
                // A saved chat with an archive: its summary goes in the system message (it rarely changes, so the
                // cache keeps it), and the archived passages that best match the new message go just before it.
                const std::string chat_id = local ? body.value("chat_id", std::string()) : std::string();
                if (!chat_id.empty() && !messages.empty() && messages.back().value("role", std::string()) == "user" &&
                    messages.back()["content"].is_string()) {
                    json c;
                    try { c = chats::load(chats_dir, chat_id); } catch (...) {}
                    if (c.is_object()) {
                        const std::string summary = c.value("summary", std::string());
                        bool any_archived = false;
                        for (const auto& m : c.value("messages", json::array())) if (m.value("archived", false)) { any_archived = true; break; }
                        if (any_archived) {
                            const std::string note = "Earlier parts of this conversation were archived to save memory: you no longer see them, "
                                "but relevant passages from them are shown to you with a new message when there are any." +
                                (summary.empty() ? std::string() : "\n\nSummary of the archived part: " + summary);
                            if (messages[0].value("role", std::string()) == "system")
                                messages[0]["content"] = messages[0].value("content", std::string()) + "\n\n" + note;
                            else messages.insert(messages.begin(), json{{"role", "system"}, {"content", note}});
                            const std::string q = messages.back()["content"].get<std::string>();
                            std::vector<chats::Passage> ps;
                            try { ps = chats::recall(c, q, 6000, 4, embed_for_recall); } catch (...) {}
                            if (!ps.empty()) {
                                std::string ctxt = "[From the archived part of this conversation, possibly relevant:]\n";
                                json items = json::array();
                                for (const auto& p : ps) {
                                    const std::string who = p.role == "user" ? "the user" : p.role == "assistant" ? "you" : "a tool";
                                    ctxt += "\n--- earlier, from " + who + (p.time ? " at " + chats::local_time(p.time, "%Y-%m-%d %H:%M") : "") + ":\n" + p.text + "\n";
                                    items.push_back({{"msg", p.msg}, {"role", p.role}, {"time", p.time}, {"text", p.text.substr(0, 300)}});
                                }
                                ctxt += "\n[End of the archived passages. The new message:]\n\n";
                                messages.back()["content"] = ctxt + messages.back()["content"].get<std::string>();
                                send({{"type", "recall"}, {"items", items}});
                            }
                        }
                    }
                }
                // Too long for the context: with "overflow": "archive", the oldest messages are left out (down to
                // about 60% of the context, so it isn't needed again at once, which would re-read the prompt every
                // time) and the page is told how many, to archive them; otherwise the page offers what to do.
                {
                    // (a conversation the page sends after archiving up to a reply it kept starts with that reply:
                    // chat formats expect the user first)
                    const size_t f0 = !messages.empty() && messages[0].value("role", std::string()) == "system" ? 1 : 0;
                    if (messages.size() > f0 + 1 && messages[f0].value("role", std::string()) == "assistant")
                        messages.insert(messages.begin() + (std::ptrdiff_t)f0,
                                        json{{"role", "user"}, {"content", "(Earlier messages of this conversation were archived.)"}});
                    const int ctx = eng.slots.empty() ? eng.model->max_ctx() : eng.ctx_per;
                    const int reserve = max_tokens > 0 ? std::min(max_tokens, ctx / 2) : std::max(256, ctx / 8);
                    const int need = prompt_tokens(messages, tools);
                    if (body.value("overflow", std::string()) == "archive" && need > ctx - reserve) {
                        // (0.9.12) Long earlier messages are shortened first, keeping their start and end, and only
                        // then are the oldest left out. Keep going (a reply, then the user's "continue") keeps the
                        // reply, mostly its end: it used to be left out with everything before it, so the model was
                        // asked to continue a reply it couldn't see, and the context meter fell to almost nothing.
                        const int budget = std::min(ctx * 6 / 10, ctx - reserve);
                        const size_t last = messages.empty() ? 0 : messages.size() - 1;
                        const bool cont = messages.size() >= 2 && messages[last].value("role", std::string()) == "user" &&
                                          messages[last - 1].value("role", std::string()) == "assistant";
                        int shortened = 0;
                        int n = 0;
                        if (!shorten_long(messages, tools, budget, shortened, cont ? last - 1 : SIZE_MAX))
                            n = drop_oldest(messages, tools, budget, cont ? last - 1 : SIZE_MAX);
                        if (shortened) std::fprintf(stderr, "context: shortened %d long parts of earlier messages to fit\n", shortened);
                        if (n > 0) send({{"type", "archived"}, {"count", n}});
                    } else if (need + 1 >= ctx) {
                        send({{"type", "error"}, {"code", "context_full"}, {"tokens", need}, {"ctx", ctx},
                              {"message", "the conversation is longer than the context window"}});
                        out.finish(); sink.done();
                        return true;
                    }
                }
                tl_ignore_eos = body.value("ignore_eos", false);
                tl_think_budget = std::max(0, body.value("thinking_budget", 0));
                int together = 1;                           // the most replies written at once while this one was (connections)
                Gen g = generate(messages, sp, max_tokens, {},
                    [&](const json& p) { json j = p; j["type"] = "prompt"; send(j); },
                    [&](const std::string& delta, double tps, const std::vector<int32_t>& routing) {
                        if (!eng.slots.empty()) together = std::max(together, (int)eng.slots.size() - eng.free_slots.load());
                        if (merge) { const int past = tl_past; return out.merge([&] { batch->add(delta, tps, past, routing, L, K); }); }
                        json picks = json::array();
                        if (K > 0 && routing.size() >= (size_t)L * K)
                            for (int l = 0; l < L; ++l)
                                picks.push_back(std::vector<int32_t>(routing.begin() + (size_t)l * K, routing.begin() + (size_t)(l + 1) * K));
                        return send({{"type", "token"}, {"text", delta}, {"tps", tps}, {"n_past", tl_past}, {"routing", picks}});
                    }, tools);
                json done = {{"type", "done"}, {"n_gen", g.n_gen}, {"gen_s", g.gen_s},
                             {"gen_tps", g.n_gen / std::max(g.gen_s, 1e-9)}, {"stop", g.stop}, {"n_past", tl_past},
                             // (for the details under the reply)
                             {"n_prompt", g.n_prompt}, {"reused", g.reused}, {"prompt_s", g.prompt_s}, {"from_drive", g.from_drive}};
                if (g.vram_pct >= 0) { done["vram_pct"] = g.vram_pct; done["moved"] = g.moved; }
                if (together > 1) done["together"] = together;
                if (!tools.empty()) {                          // the reply as written (the next request sends it back) and its calls
                    const agent::Parsed pc = parse_calls(g.full, tools);
                    done["raw"] = g.full;
                    done["text"] = pc.content;
                    if (!pc.calls.empty()) done["tool_calls"] = pc.calls;
                    else if (!pc.bad.empty() && agent::tool_repair_on()) done["tool_error"] = pc.bad;   // (0.9.9: the page asks the model once to write it again)
                }
                if (g.checks > 0) done["spec"] = {{"checks", g.checks}, {"drafted", g.drafted}, {"accepted", g.accepted},
                                                  {"looked", g.looked}, {"look_ok", g.look_ok}};
                send(done);
            } catch (const std::exception& e) {
                send({{"type", "error"}, {"message", e.what()}});
            }
            out.finish(); sink.done();
            return true;
        });
    });

    // ---------------- Speed measurement (auto-tune and benchmark) ----------------
    // Text for measuring prompt reading, and for learning expert usage when nothing has been learned yet.
    const std::string text =
        "Explain, step by step, how a computer's memory hierarchy works: registers, caches, main memory and "
        "storage. For each level, describe how fast and how big it typically is, why the trade-off exists, "
        "and give an everyday analogy. Then explain why programs that reuse nearby data run faster.";
    auto is_end = [&](int32_t t) { return t == eng.tok.eos() || t == eng.tok.eot() || eng.tok.is_control(t); };
    auto best_token = [&](const float* row) {
        int32_t b = -1;
        for (int32_t i = 0; i < eng.model->hparams().n_vocab; ++i)
            if (!is_end(i) && (b < 0 || row[i] > row[b])) b = i;
        return b;
    };
    // Generation speed (tokens/second) the way a chat really runs: the same generate() a chat uses (chat format,
    // sampling with these settings, the experts recorded for the dashboard and for learning, speculative decoding
    // with `draft` guesses per check or none, and prompt lookup as set), over three different questions, n tokens each. A fixed seed makes every
    // setting answer the same way, so the settings are compared fairly. Only the reply is timed, not reading the
    // question. This is what the chat shows, minus the browser drawing it.
    Sampling meas_sp;                                                   // set by /api/autotune and /api/bench
    // floor > 0: stop after the first timed question if it ran below that (tok/s), and return what it did; a setting that
    // slow can't win, and the rest of its questions took minutes (Qwen3.8-27B on an RTX 5080, feed-forward layers split:
    // 5 tok/s against 98, three settings x four questions = 20 minutes).
    size_t meas_gen = 0, meas_checks = 0;               // the timed answers' tokens and checks (the benchmark's tokens a check)
    auto measure = [&](int n, int draft, double floor = 0) -> double {
        static const char* questions[] = {
            "Explain step by step how a refrigerator keeps food cold, for someone with no science background.",
            "Write a Python function that finds the longest palindrome in a string, with comments, then explain how it works.",
            // A short worked answer: reasoning that repeats the question's numbers is where prompt lookup guesses
            // most often, so its cost (or gain) shows here as it does in a chat.
            "What is 17 x 23? Explain briefly.",
        };
        std::unique_ptr<Speculator> saved = std::move(eng.spec);
        const int saved_seed = eng.seed;
        if (draft > 0) eng.spec = eng.make_spec(draft);
        eng.spec_changed();
        eng.seed = 4242;
        eng.learn = false;
        double toks = 0, secs = 0;
        try {
            {   // a short untimed answer first: right after a load the experts are still coming off the drive into RAM
                eng.model->reset();
                eng.cached.clear();
                generate(json::array({json{{"role", "user"}, {"content", questions[0]}}}), meas_sp, std::max(4, n / 2), {}, nullptr, nullptr);
            }
            for (const char* q : questions) {
                const json msgs = json::array({json{{"role", "user"}, {"content", q}}});
                // VRAM experts that follow the conversation: they move in during a topic's first reply, so a chat's
                // later replies run faster than its first, and a first reply alone measured them low (Flash-Next
                // Q4_K_M, RTX 5090, 64K, 2 guesses: 54 tok/s the first reply, 81 the next; Find the fastest
                // settings said 64). So the question is answered once untimed first, and the second answer timed.
                if (eng.model->live_hot() && !eng.model->live_frozen()) {
                    eng.model->reset();
                    eng.cached.clear();
                    generate(msgs, meas_sp, std::max(4, n), {}, nullptr, nullptr);
                }
                eng.model->reset();
                eng.cached.clear();
                const Gen g = generate(msgs, meas_sp, std::max(4, n), {}, nullptr, nullptr);
                toks += (double)g.n_gen;
                secs += g.gen_s;
                meas_gen += g.n_gen; meas_checks += g.checks > 0 ? g.checks : g.n_gen;
                if (floor > 0 && toks / std::max(secs, 1e-9) < floor) break;
            }
        } catch (...) { eng.spec = std::move(saved); eng.spec_changed(); eng.seed = saved_seed; eng.learn = true; throw; }
        eng.learn = true;
        eng.spec = std::move(saved);
        eng.spec_changed();
        eng.seed = saved_seed;
        eng.model->reset();
        eng.cached.clear();
        return toks / std::max(secs, 1e-9);
    };
    // Speed by kind of reply and by how long the conversation is (0.9.8): what Find the fastest settings measures
    // and reports. One number can't be right for every reply: with speculative decoding code is written faster than
    // plain text (more guesses are right), and every model writes slower the more conversation its attention reads
    // (a model whose context memory is partly in RAM most of all: Qwen3.8-27B on an RTX 5080 at 256K, 93 tok/s for a
    // short reply and 64 for an 8,000-token one, where one test said 72.6). So settings are measured where replies
    // are really written, about 2,000 tokens into a chat: a conversation of `deep_tokens` tokens (code to keep in
    // mind, an answer), then a request for code, and the same again with a request for plain text, each timed for
    // about 4 s. The winner is measured once more for what's shown (`full`), over longer spans and two requests of
    // each kind: guesses land more often the further a reply gets (a 27B model on an RTX 5090: 125 tok/s over a
    // reply's first 384 tokens, 131 over 600, 137 over 2,500), and differently for every reply (text replies with
    // the same settings: 77 to 88 tok/s), so short single spans rank settings fairly but read low or off. It is also timed at the
    // start of a chat and, where prompts are read fast enough, four times as far in, so the result says how the
    // speed changes over a chat from what was measured, not from a guess. A reply in the chat then has a speed of its own kind and place to be held against. Timed as the chat
    // times a reply (generate, the chat's sampling, each word packed as the page gets it), without each span's first
    // 8 tokens, which a real reply's hundreds outweigh.
    struct Prof {
        double code_ms = 0, text_ms = 0, start_ms = 0, far_ms = 0;   // ms per token: code and text (2,000 tokens in), code at the start, code far in
        double code_at = 0, text_at = 0, start_at = 0, far_at = 0;   // the conversation's length where each was timed, tokens
        bool cut = false;                                            // under the floor after the first span: the rest not run
        // both kinds, their time shared (what settings are compared by, and the one number shown)
        double tps() const { return code_ms > 0 ? 1000.0 / (text_ms > 0 ? (code_ms + text_ms) / 2 : code_ms) : 0; }
    };
    // (ends false: with `full`, the two ends of a chat are left out: settings compared over both requests of each kind)
    // (warm false: no untimed answers first. The quick tuner's: every setting then starts from the same state, the one the setting before left)
    auto measure_profile = [&](int n, int draft, double floor, int deep_tokens, bool full, bool far_too = false, bool ends = true, bool warm = true) -> Prof {
        static const char* code_q = "Write a complete C++ program for a small library system: classes for books, members and loans, "
                                    "functions to add, search, lend and return books, and a text menu in main. Comment the code.";
        static const char* text_q = "Explain in detail how a web page gets to your screen after you type its address: finding the server, "
                                    "making the connection, routing, encryption, and how the browser draws the page. Write it as a long, "
                                    "clear article for a general reader.";
        // (a second request of each kind, for the winner: how often guesses land depends on the words, and one reply
        // alone read up to 13% off the next one of its kind)
        static const char* code_q2 = "Write a Python program that reads a CSV file of sales, totals them by month and by region, and prints "
                                     "a formatted report. Use functions, handle a missing or malformed file, and comment the code.";
        static const char* text_q2 = "Explain in detail how vaccines teach the immune system to fight a disease, from the injection to "
                                     "lasting protection. Write it as a long, clear article for a general reader.";
        std::unique_ptr<Speculator> saved = std::move(eng.spec);
        const int saved_seed = eng.seed;
        if (draft > 0) eng.spec = eng.make_spec(draft);
        eng.spec_changed();
        eng.seed = 4242;
        eng.learn = false;
        Prof p;
        n = std::max(32, n);
        auto fresh = [&] {                                            // a new chat (on every connection, with several)
            eng.model->reset(); eng.cached.clear();
            for (int sq = 0; sq < (int)eng.slots.size(); ++sq) { eng.model->seq_reset(sq); eng.slots[sq].cached.clear(); }
        };
        // A request after a conversation of about `before` tokens (0: a new chat): code to keep in mind
        // (measure_text.h, repeated to length), an answer, then the request. Cut to what the context has room for.
        auto chat_of = [&](int before, const char* q) {
            const int room = (eng.slots.empty() ? eng.model->max_ctx() : eng.ctx_per) - n - 768;
            before = std::min(before, room);
            if (before < 600) return json::array({json{{"role", "user"}, {"content", q}}});
            // (real code throughout, never the same text twice: first the code to review, then the chat page's own
            // script. A repeated file, or made-up lines of a few words, send prompt lookup's guesses wrong, and the
            // far span read 9 to 12% slow on an RTX 5090. Without the page (--no-web): made-up lines.)
            std::string doc = tierlm_measure::review_code;
            std::vector<int32_t> t = eng.tok.encode(doc);
            if ((int)t.size() < before) {
                const size_t per_tok = std::max<size_t>(2, doc.size() / std::max<size_t>(1, t.size()));   // (characters a token, about)
                const size_t want = (size_t)before * per_tok * 12 / 10;
                const std::string page = read_file(a.web + "/index.html");
                const size_t js = page.rfind("<script>");
                doc += "\n// ---- another file ----\n";
                if (js != std::string::npos && page.size() - js > 20000) doc += page.substr(js + 8, want - std::min(want, doc.size()));
                static const char* names[] = {"count", "total", "index", "buffer", "result", "offset", "limit", "value", "node", "queue", "cache", "frame"};
                uint32_t rs = 7;
                auto rnd = [&](uint32_t m) { rs = rs * 1103515245u + 12345u; return (rs >> 8) % m; };
                while (doc.size() < want) {
                    const std::string x = names[rnd(12)], y = names[rnd(12)], k = std::to_string(2 + rnd(90));
                    switch (rnd(5)) {
                        case 0: doc += "int " + x + "_" + k + " = " + y + " * " + k + " + " + std::to_string(rnd(500)) + ";\n"; break;
                        case 1: doc += "if (" + x + " > " + k + ") { " + y + " -= " + x + " / " + k + "; }\n"; break;
                        case 2: doc += "for (int i = 0; i < " + k + "; ++i) " + x + " += " + y + "[i] % " + k + ";\n"; break;
                        case 3: doc += "// update " + x + " from " + y + " when the " + names[rnd(12)] + " changes\n"; break;
                        default: doc += "void set_" + x + "_" + k + "(int " + y + ") { this->" + x + " = " + y + " + " + k + "; }\n"; break;
                    }
                }
                t = eng.tok.encode(doc);
            }
            if ((int)t.size() > before) { t.resize((size_t)before); doc = eng.tok.decode(t); }
            return json::array({
                json{{"role", "user"}, {"content", "Here is code from a project I'm working on. Read it; I'll ask for something next.\n\n" + doc}},
                json{{"role", "assistant"}, {"content", "I've read it. What would you like me to do?"}},
                json{{"role", "user"}, {"content", q}}});
        };
        auto plain = [&](const json& msgs, int n_tok) {                // untimed
            fresh();
            tl_ignore_eos = true;
            generate(msgs, meas_sp, n_tok, {}, nullptr, nullptr);
        };
        auto span = [&](const json& msgs, double& ms, double& at) {
            fresh();
            tl_past = 0;
            const int L = eng.model->hparams().n_layer, K = eng.model->hparams().n_expert_used;
            std::vector<std::pair<int, double>> pts;                  // (tokens written, seconds)
            pts.reserve((size_t)n + 8);
            size_t packed = 0;
            const auto t0 = Clock::now();
            tl_ignore_eos = true;                                     // (every setting writes the same n tokens)
            const Gen g = generate(msgs, meas_sp, n, {}, nullptr,
                [&](const std::string& delta, double t, const std::vector<int32_t>& routing) {
                    json picks = json::array();
                    if (K > 0 && routing.size() >= (size_t)L * K)
                        for (int l = 0; l < L; ++l)
                            picks.push_back(std::vector<int32_t>(routing.begin() + (size_t)l * K, routing.begin() + (size_t)(l + 1) * K));
                    packed += dump(json({{"type", "token"}, {"text", delta}, {"tps", t}, {"n_past", tl_past}, {"routing", picks}})).size();
                    pts.push_back({tl_gen, since(t0)});
                    return true;
                });
            (void)packed;
            const double end_past = tl_past > 0 ? (double)tl_past : (double)eng.model->n_past();
            ms = 0; at = end_past;
            if (g.n_gen < 8) return;
            size_t i0 = 0;
            while (i0 < pts.size() && pts[i0].first < 8) ++i0;
            if (i0 < pts.size() && pts.back().first - pts[i0].first >= std::max(16, (int)g.n_gen / 2)) {
                ms = 1000.0 * (pts.back().second - pts[i0].second) / (pts.back().first - pts[i0].first);
                at = end_past - (double)g.n_gen + (pts[i0].first + pts.back().first) / 2.0;
            } else {                                                  // (hardly anything shown: the whole reply's time)
                ms = 1000.0 * g.gen_s / (double)g.n_gen;
                at = end_past - (double)g.n_gen / 2;
            }
        };
        try {
            // The conversation before the request is 300 tokens short of the length asked for, so the timed span's
            // middle is about there. VRAM experts that follow the conversation move in during a topic's first
            // reply, so a chat's later replies run faster than its first: each kind is answered once untimed first
            // (as measure does). Else a short untimed answer: right after a load the experts are still coming off
            // the drive into RAM.
            const bool live = eng.model->live_hot() && !eng.model->live_frozen();
            const int before = std::max(0, deep_tokens - 300);
            const json code_msgs = chat_of(before, code_q), text_msgs = chat_of(before, text_q);
            if (warm) plain(code_msgs, live ? n : std::max(8, n / 4));
            span(code_msgs, p.code_ms, p.code_at);
            if (floor > 0 && p.code_ms > 0 && 1000.0 / p.code_ms < floor) p.cut = true;
            if (!p.cut) {
                if (live && warm) plain(text_msgs, n);
                span(text_msgs, p.text_ms, p.text_at);
                if (full) {                                          // (the second request of each kind, shared with the first)
                    double ms = 0, at = 0;
                    span(chat_of(before, code_q2), ms, at);
                    if (ms > 0) { p.code_ms = (p.code_ms + ms) / 2; p.code_at = (p.code_at + at) / 2; }
                    if (live) plain(chat_of(before, text_q2), n);
                    span(chat_of(before, text_q2), ms, at);
                    if (ms > 0 && p.text_ms > 0) { p.text_ms = (p.text_ms + ms) / 2; p.text_at = (p.text_at + at) / 2; }
                }
                if (full && ends && p.code_at > 900) {
                    n = std::max(48, n * 2 / 3);                     // (the two ends of a chat: shorter)
                    span(chat_of(0, code_q), p.start_ms, p.start_at);
                    // far in: four times the length, where reading it takes a few seconds and the context has room
                    const json far_msgs = chat_of(deep_tokens * 4 - 300, code_q);
                    if (far_too && far_msgs.size() == 3) {
                        double ms = 0, at = 0;
                        span(far_msgs, ms, at);
                        if (at > p.code_at * 2) { p.far_ms = ms; p.far_at = at; }
                    }
                }
            }
        } catch (...) { tl_ignore_eos = false; eng.spec = std::move(saved); eng.spec_changed(); eng.seed = saved_seed; eng.learn = true; throw; }
        tl_ignore_eos = false;
        eng.learn = true;
        eng.spec = std::move(saved);
        eng.spec_changed();
        eng.seed = saved_seed;
        fresh();
        return p;
    };
    // The API's starting values for a reply: tierlm's, without the repetition penalty (it harms code), then the
    // loaded model's recommended ones from its file.
    auto model_sampling = [&]() {
        Sampling sp;
        sp.repeat_penalty = 1.0f;
        const json& r = eng.rec_sampling;
        sp.temperature = r.value("temperature", sp.temperature);
        sp.top_p = r.value("top_p", sp.top_p);
        sp.top_k = r.value("top_k", sp.top_k);
        sp.min_p = r.value("min_p", sp.min_p);
        sp.repeat_penalty = r.value("repeat_penalty", sp.repeat_penalty);
        return sp;
    };
    auto sampling_of = [&](const json& b) {
        Sampling sp;
        sp.temperature = b.value("temperature", sp.temperature);
        sp.top_p = b.value("top_p", sp.top_p);
        sp.top_k = b.value("top_k", sp.top_k);
        sp.min_p = b.value("min_p", sp.min_p);
        sp.repeat_penalty = b.value("repeat_penalty", sp.repeat_penalty);
        sp.presence_penalty = b.value("presence_penalty", sp.presence_penalty);
        sp.frequency_penalty = b.value("frequency_penalty", sp.frequency_penalty);
        return sp;
    };
    // Prompt reading speed (tokens/second): about n tokens of text read in one go, as a long prompt would be.
    auto measure_prompt = [&](int n) -> double {
        eng.model->reset();
        eng.cached.clear();
        std::vector<int32_t> toks;
        const std::vector<int32_t> one = eng.tok.encode(text + " ");
        n = std::min(n, eng.model->max_ctx() - 8);
        while ((int)toks.size() < n) toks.insert(toks.end(), one.begin(), one.end());
        toks.resize(n);
        const auto t = Clock::now();
        work_reading = n;
        struct Reading { std::atomic<long long>& n; ~Reading() { n = 0; } } reading{work_reading};
        eng.model->eval(toks, eng.threads);
        const double tps = n / std::max(since(t), 1e-9);
        eng.model->reset();
        return tps;
    };

    // ---------------- Auto-tune ----------------
    // Finds the fastest settings for a model on this PC by measuring them: how to split it when it doesn't fit in
    // VRAM, how many CPU threads to use, and whether (and how far ahead) to guess with speculative decoding. The
    // settings that change the answers (context, context memory precision, sampling) are left as the body gives
    // them. Streams {"type":"status"|"result"|"done"|"error"} events; the winner is saved for the model and stays
    // loaded.
    //
    // Each measurement answers three questions the way a chat does, with the chat's sampling settings and a fixed seed
    // (see measure), and times only the replies. Searched one setting at a time, in the order that matters most:
    // split mode (a reload each), then threads, then guesses per check.
    //
    // Quick since 0.9.13 (Chad, Dec 27: 25 minutes on an RTX 3070 laptop was far too long; 3 to 5 at most). Three quarters of a setting's
    // time went on reading the same 800-token conversation again. Quick: short requests in a new chat, about 3 s a reply, one layout loaded
    // (the likeliest winner), three guess counts, two other thread counts, the guess rule left as it was, no more optional settings once
    // 2 minutes were measured; then the winner once more, longer. Its speeds are called approximate everywhere. The whole old way: "thorough":
    // true in the request, or TIERLM_TUNE_FULL=1.
    svr.Post("/api/autotune", [&](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.contains("model")) {
            res.status = 400;
            res.set_content("{\"error\":\"expected {\\\"model\\\": \\\"...\\\"}\"}", "application/json; charset=utf-8");
            return;
        }
        const auto file = model_file(body.value("model", std::string()));
        if (file.empty()) {
            res.status = 400;
            res.set_content(dump({{"error", "model not found in the models folder"}}), "application/json; charset=utf-8");
            return;
        }
        if (!mu.try_lock_for(std::chrono::seconds(3))) {
            res.status = 409;
            res.set_content("{\"error\":\"busy: wait for the current reply or load to finish\"}", "application/json; charset=utf-8");
            return;
        }
        auto lock = std::make_shared<std::unique_lock<std::shared_timed_mutex>>(mu, std::adopt_lock);
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&, body, file, lock](size_t, httplib::DataSink& sink) {
            bool alive = true;
            auto send = [&](const json& j) {
                std::string s = "data: " + dump(j) + "\n\n";
                if (alive && !sink.write(s.data(), s.size())) alive = false;
                return alive;
            };
            auto status = [&](const std::string& t) { std::fprintf(stderr, "autotune: %s\n", t.c_str()); return send({{"type", "status"}, {"text", t}}); };
            // Cancelled (the page's Cancel button drops the request): a load under way stops too.
            load_abort = [&] { return !alive || !sink.is_writable(); };
            struct NoAbort { std::function<bool()>& f; ~NoAbort() { f = nullptr; } } no_abort{load_abort};
            try {
                const json info = describe_model(file.u8string());
                if (!info.value("supported", false)) throw std::runtime_error(info.value("reason", std::string("unsupported model")));
                const bool has_mtp = info.value("mtp", false);
                const int hw = std::max(1, (int)std::thread::hardware_concurrency());
                const int t0 = std::max(1, body.value("threads", a.threads));
                const int seed = body.value("seed", -1);
                LoadOptions base = load_options(body);
                // Connections are measured last: everything before is measured for one reply at a time.
                if (base.parallel > 1 && info.value("one_at_a_time", false)) { if (base.max_ctx > 0) base.max_ctx /= base.parallel; base.parallel = 1; }
                const int want_conn = base.parallel;
                const double floor_tps = std::max(0.5, body.value("min_tps", 5.0));
                if (want_conn > 1) { if (base.max_ctx > 0) base.max_ctx /= want_conn; base.parallel = 1; }
                meas_sp = sampling_of(body);                 // measured with the chat's own sampling settings
                base.mtp = has_mtp;                          // the draft layer stays loaded so guesses can be tried
                const char* fe = std::getenv("TIERLM_TUNE_FULL");
                const bool quick = !(fe && !std::strcmp(fe, "1")) && !body.value("thorough", false);
                Clock::time_point meas_t0 = Clock::now();    // (quick: when measuring began, the load over)
                auto late = [&] { return quick && since(meas_t0) > 120.0; };
                eng.draft_cost = quick ? body.value("draft_cost", true) : true;                       // (guess counts are compared with the guess rule on; it is timed on and off in 3b)

                json results = json::array();
                auto record = [&](const std::string& label, json setting, double tps) {
                    setting["label"] = label;
                    setting["tps"] = std::round(tps * 10) / 10;
                    results.push_back(setting);
                    std::fprintf(stderr, "autotune: %s: %.1f tok/s\n", label.c_str(), tps);
                    return send({{"type", "result"}, {"label", label}, {"tps", setting["tps"]}});
                };
                int n_gen = 48;                               // tokens per timed span, set from the first measurement
                // per span: about 4 s each, so a setting that pays a cost early (VRAM experts that follow the
                // conversation move in during the first words) is measured over a reply long enough to show what it earns
                auto size_runs = [&](double tps) { n_gen = quick ? std::max(48, std::min(256, (int)std::lround(tps * 3))) : std::max(48, std::min(384, (int)std::lround(tps * 4))); };
                // A first, short reply to size the others by (after a few words to settle on).
                auto quick_tps = [&]() -> double {
                    const json q = json::array({json{{"role", "user"}, {"content", "Write a short C++ function that reverses a string, with comments."}}});
                    eng.model->reset(); eng.cached.clear();
                    generate(q, meas_sp, 8, {}, nullptr, nullptr);
                    eng.model->reset(); eng.cached.clear();
                    const Gen g = generate(q, meas_sp, 24, {}, nullptr, nullptr);
                    eng.model->reset(); eng.cached.clear();
                    return g.n_gen / std::max(g.gen_s, 1e-9);
                };
                // Every setting's speed (see measure_profile): measured, shown and compared about 2,000 tokens into a
                // chat, code and text sharing the time. `deep`: that length, 1,000 where prompts are read so slowly
                // that reading 2,000 twice a setting would take longer than the measuring (set once the first load is
                // measured). The winner's far point (four times as far in) only where prompts are read fast.
                int deep = 0;
                double prompt_tps = 0;
                auto std_tps = [&](const Prof& pf) { return pf.tps(); };
                auto size_deep = [&] {
                    meas_t0 = Clock::now();
                    if (quick) return;                        // (a new chat each time: nothing long to read)
                    prompt_tps = measure_prompt(512);
                    deep = prompt_tps >= 300 ? 2000 : 1000;
                    std::fprintf(stderr, "autotune: prompts read at %.0f tok/s: settings are measured %d tokens into a chat\n", prompt_tps, deep);
                };

                // ---- 1. split mode (when the model doesn't fit in VRAM) ----
                std::string mode = "auto";
                std::string loaded_mode;
                // Split modes: "layers", "experts" (whole expert layers in VRAM), "hot" (experts in RAM, with the
                // busiest experts in VRAM, from what tierlm has learned about this model), "live" (as hot, then the
                // VRAM experts follow the conversation).
                // A mode ending in "@1" uses only the first GPU (several GPUs: hot experts work with one GPU, and
                // a much slower second card can cost more than its VRAM brings, so both are measured).
                bool stream_tried = false;                    // split context memory measured against whole layers
                auto load_mode = [&](const std::string& mm) {
                    LoadOptions o = base;
                    const bool one = mm.size() > 2 && mm.compare(mm.size() - 2, 2, "@1") == 0;
                    const std::string m = one ? mm.substr(0, mm.size() - 2) : mm;
                    const bool hot = m == "hot" || m == "live";
                    o.split_mode = "auto";                    // (the engine has one split for each kind of model; "stream" and "layers" differ in kv_split)
                    o.live_hot = m == "live";
                    // split context memory: "stream" loads with it, and "layers" without it once both are measured
                    if (o.kv_split != 0) o.kv_split = m == "stream" ? 1 : m == "layers" && stream_tried ? 2 : -1;
                    (void)one;
                    eng.draft_max = 0;
                    load(file.u8string(), o, t0, seed, hot);
                    loaded_mode = mm;
                };
                auto learned = [&] { double t = 0; for (float v : eng.usage) t += v; return t; };
                // Learns which experts this model uses from a mix of everyday text, code and maths, when nothing has
                // been learned yet (afterwards, every chat keeps teaching it).
                auto calibrate = [&] {
                    static const char* texts[] = {
                        "Write a friendly email to a colleague asking to move tomorrow's meeting to Thursday afternoon.",
                        "def merge_sort(items):\n    \"\"\"Sort a list with merge sort and explain each step.\"\"\"\n",
                        "Explain why the sky is blue, then work out 17 * 23 and 144 / 12, showing each step.",
                        "Summarize the main causes of the First World War in a short paragraph for a history class.",
                        "Translate into French and Spanish: The library opens at nine and closes at six on weekdays."};
                    const int L_ = eng.model->hparams().n_layer, K_ = eng.model->hparams().n_expert_used;
                    for (const char* t : texts) {
                        eng.model->reset();
                        std::vector<int32_t> routing;
                        std::vector<float> lg = eng.model->eval(eng.tok.encode(t), eng.threads, &routing);
                        eng.add_usage(routing, K_);
                        for (int i = 0; i < 48 && eng.model->n_past() + 2 < eng.model->max_ctx(); ++i) {
                            const int32_t x = best_token(lg.data());
                            lg = eng.model->eval({x}, eng.threads, &routing);
                            ++work_words;
                            eng.add_usage(routing, K_);
                        }
                    }
                    (void)L_;
                    eng.model->reset();
                    eng.cached.clear();
                    eng.save_usage(true);
                };
                // Each result is listed with every setting it was measured with (GPU and CPU both work in a split;
                // "6 CPU threads" alone read as if the GPU weren't used).
                const char* mode_label[] = {"GPU + RAM, attention in VRAM, feed-forward layers split", "GPU + RAM, experts in RAM",
                                            "GPU + RAM, experts in RAM, busiest experts in VRAM",
                                            "GPU + RAM, experts in RAM, VRAM experts following the conversation"};
                std::string mode_text;                        // the split chosen so far, for the later rows
                if (!status("Loading the model")) throw std::runtime_error("cancelled");
                // (the first load is the first split measured: experts in RAM for a mixture-of-experts model, whole
                // layers otherwise)
                // (a dense model loads with the split context memory first, where it may apply: it's the likelier winner,
                // and the load shows whether it applies at all)
                const bool try_stream = info.value("experts", 0) <= 0 && base.kv_split != 0;
                // (quick: a mixture-of-experts file bigger than the card's free memory loads the way it will most likely run, its VRAM
                // experts following the conversation, and that is the only layout measured)
                bool big = false;
                if (quick && info.value("experts", 0) > 0) {
                    size_t most = 0; int cards = 0;
                    eng.spec.reset(); eng.look.reset(); eng.vision.reset(); eng.batch.finish(); eng.save_usage(true); eng.model.reset(); eng.cached.clear(); eng.path.clear();   // (its memory counts as free)
                    for (size_t i = 0; i < tmem::dev_count(); ++i) {
                        Device* d = tmem::dev_get(i);
                        size_t fr = 0, tot = 0;
                        if (d->type != DevType::Gpu) continue;
                        tmem::dev_memory(d, &fr, &tot);
                        most = std::max(most, fr); ++cards;
                    }
                    if (base.vram_budget_mb > 0) most = std::min(most, (size_t)base.vram_budget_mb << 20);
                    big = cards == 1 && (double)info.value("bytes", (uint64_t)0) > 0.9 * (double)most;
                }
                load_mode(info.value("experts", 0) > 0 ? (big ? "live" : "experts") : try_stream ? "stream" : "layers");
                // (it fits after all, or no VRAM was left for experts: the same as experts in RAM. All on the card: loaded again the plain way)
                if (big && eng.model->on_gpu() && !eng.model->placement().split() && !eng.model->kv_layers_out()) load_mode("experts");
                else if (big && eng.model->placement().hot_experts == 0) loaded_mode = "experts";
                else if (big && !eng.model->live_hot()) loaded_mode = "hot";   // (not enough RAM to spare for following)
                if (loaded_mode == "stream" && !eng.model->kv_layers_out()) loaded_mode = "layers";   // doesn't apply: the same layout
                stream_tried = loaded_mode == "stream";
                // (split context memory: every layer is on the card and only context memory waits in RAM; the CPU has
                // no layers' work, so CPU threads aren't measured)
                const std::string streamed_label = "GPU + RAM, part of the context memory in RAM, read from there by the GPU";
                const Placement& pl = eng.model->placement();
                const bool split = eng.model->on_gpu() && (pl.split() || eng.model->kv_layers_out());   // (context memory in RAM is a split too)
                const bool cpu_work = split && pl.ffn_gpu < pl.layers;
                const bool try_guess = has_mtp && (eng.model->has_mtp() || eng.model->has_dflash());
                double best = 0;
                double plain_code = 0;                        // (no split: the code half's speed without guessing)
                int guess_d = 0;                              // the fastest guess count measured with the layout that won, chosen or not (3b)
                double guess_tps = 0;
                int draft = 0;
                if (split) {
                    // (hot experts: MoE models)
                    const auto& hp_ = eng.model->hparams();
                    const bool moe = hp_.is_moe();
                    const bool can_hot = moe;
                    const size_t n_gpus = eng.model->placement().gpus.size();
                    std::string gpu0 = n_gpus ? eng.model->placement().gpus[0].name : std::string();   // "CUDA0"...
                    if (Device* d = n_gpus ? tmem::dev_by_name(gpu0.c_str()) : nullptr)
                        gpu0 = tmem::dev_about(d);                                        // ...as people know it
                    // Each split is loaded once (a big model takes a minute or more to load) and measured without
                    // guessing and with it, since guessing changes which split wins: a check of several guessed words
                    // costs about one read per distinct expert, cheap with most experts in VRAM and not with them in
                    // RAM (Flash-Next IQ3_XXS, RTX 5090: experts in RAM 41 tok/s without guessing and 60 with it;
                    // VRAM experts 41 and 74). Whole layers isn't tried for a mixture-of-experts model: it has lost
                    // every time (17 against 41 tok/s there), and costs a load. The VRAM experts that follow the
                    // conversation go last, so the likeliest winner is the one left loaded.
                    struct M { std::string mode; int label; };
                    std::vector<M> modes;
                    if (stream_tried) modes.push_back({"stream", 4});
                    if (moe) modes.push_back({"experts", 1}); else modes.push_back({"layers", 0});
                    if (can_hot && n_gpus <= 1) { modes.push_back({"hot", 2}); modes.push_back({"live", 3}); }   // (hot experts: one GPU)
                    if (n_gpus > 1) {                                // the same on the first GPU alone
                        modes.push_back({"experts@1", 1});
                        if (can_hot) { modes.push_back({"hot@1", 2}); modes.push_back({"live@1", 3}); }
                    }
                    if (quick && n_gpus <= 1) {                      // (the one that is loaded; a model that spills, loaded as "experts": following too)
                        const std::string lm = loaded_mode;
                        const bool more = lm == "experts" && can_hot && !big;
                        modes.clear();
                        if (more) modes.push_back({"live", 3});
                        else modes.push_back({lm, lm == "stream" ? 4 : lm == "layers" ? 0 : lm == "hot" ? 2 : lm == "live" ? 3 : 1});
                    }
                    {
                        size_deep();
                        size_runs(quick_tps());              // a first, short run to size the others
                        // (the VRAM experts move in during a reply's first words: at least 160 tokens a span, and
                        // every split measured at the same length so they compare like for like)
                        if (can_hot && !quick) n_gen = std::max(n_gen, 160);
                    }
                    struct Cand { std::string mode, label; int draft; double tps, code_tps; };   // (code_tps: the code half alone)
                    std::vector<Cand> cands;
                    bool no_hot = false;                             // hot experts had no VRAM left: skip live
                    for (const M& md : modes) {
                        const std::string& m = md.mode;
                        const bool one = m.size() > 2 && m.compare(m.size() - 2, 2, "@1") == 0;
                        const std::string base_m = one ? m.substr(0, m.size() - 2) : m;
                        const std::string label = (md.label == 4 ? streamed_label : std::string(mode_label[md.label])) + (one ? ", only the " + gpu0 : "");
                        if (base_m == "experts" && one) no_hot = false;
                        if ((base_m == "hot" || base_m == "live") && no_hot) continue;
                        if (base_m == "hot" && learned() <= 0 && !quick) {
                            if (!status("Learning which experts this model uses")) throw std::runtime_error("cancelled");
                            calibrate();
                        }
                        // The fixed VRAM experts are measured on a load that can follow the conversation, with
                        // following held off, so the following set is measured next without loading again (a big model
                        // takes minutes to load). Not enough RAM to spare for following: that load is plain hot.
                        const std::string sfx = one ? "@1" : "";
                        static const bool separate = std::getenv("TIERLM_TUNE_SEPARATE") != nullptr;   // (0.8.9's way, to compare)
                        const std::string want = base_m == "hot" && !separate && !quick ? "live" + sfx : m;
                        if (loaded_mode != want) {
                            if (!status("Loading with " + label)) throw std::runtime_error("cancelled");
                            load_mode(want);
                        }
                        eng.model->set_live_frozen(base_m == "hot" && !separate);
                        if (base_m == "live" && !eng.model->live_hot() && !quick) continue;   // not enough RAM to spare: loaded as hot
                        if ((base_m == "hot" || base_m == "live") && eng.model->placement().hot_experts == 0 && !quick) {
                            no_hot = true;                           // nothing to gain: no VRAM left (or several GPUs)
                            continue;
                        }
                        if (!status("Measuring " + label)) throw std::runtime_error("cancelled");
                        double top = 0;                          // the best so far: a split under half of it is dropped
                        for (const Cand& c : cands) top = std::max(top, c.tps);
                        if (quick) meas_t0 = Clock::now();            // (a load just before isn't measuring)
                        const Prof pf = measure_profile(n_gen, 0, top * 0.5, deep, false);
                        const double t = std_tps(pf);
                        if (!record(label + ", " + threads_text(eng.threads) + ", no speculative decoding", {{"split_mode", m}}, t))
                            throw std::runtime_error("cancelled");
                        cands.push_back({m, label, 0, t, pf.code_ms > 0 ? 1000.0 / pf.code_ms : 0});
                        if (top > 0 && t < top * 0.5) {
                            std::fprintf(stderr, "autotune: %s is under half the best so far: its other settings are skipped\n", label.c_str());
                            continue;
                        }
                        if (eng.can_guess()) {
                            // With the draft layer: 2 and 3 guesses, and 4 when 3 beat 2. Without one (guesses from the
                            // VRAM experts, which are right more often but cost a step on the GPU each): 3 and 4, and 6
                            // when 4 beat 3 (gpt-oss-120b, RTX 5090, busiest experts in VRAM: 84.7 tok/s without,
                            // 94.5 with 3, 91 with 4, 100.4 with 6, 77.7 with 8).
                            const bool self = !eng.model->has_mtp();
                            const int ds[3] = {self ? 3 : 2, self ? 4 : 3, self ? 6 : 4};
                            double t2 = 0, t3 = 0;
                            for (int k = 0; k < (quick ? 2 : 3); ++k) {
                                // (quick: the middle count, then more where it helped (a DFlash drafter: 3, it checks its own block), fewer where not)
                                const int d = !quick ? ds[k] : k == 0 ? ds[1] : t2 > t * 1.03 && !eng.model->has_dflash() ? ds[2] : ds[0];
                                if (quick ? k > 0 && late() : k == 2 && t3 <= t2) break;
                                if (!status("Measuring " + label + ", speculative decoding " + std::to_string(d) + " guesses"))
                                    throw std::runtime_error("cancelled");
                                double top_g = 0;
                                for (const Cand& c : cands) top_g = std::max(top_g, c.tps);
                                const Prof pg = measure_profile(n_gen, d, top_g * 0.5, deep, false, false, true, !quick);
                                const double tg = std_tps(pg);
                                if (!record(label + ", " + threads_text(eng.threads) + ", speculative decoding " + std::to_string(d) + " guesses",
                                            {{"split_mode", m}, {"draft_max", d}}, tg))
                                    throw std::runtime_error("cancelled");
                                cands.push_back({m, label, d, tg, pg.code_ms > 0 ? 1000.0 / pg.code_ms : 0});
                                if (k == 0) t2 = tg; else if (k == 1) t3 = tg;
                            }
                        }
                    }
                    if (cands.empty()) throw std::runtime_error("nothing could be measured");
                    // The winner. Guessing has to earn at least 3% over the best without it. And between the two
                    // VRAM-expert splits, the one that follows the conversation wins a near tie (within 5%): the
                    // test's questions are close to what the fixed set was learned from, and a chat that turns to
                    // another subject isn't (Flash-Next on code: the fixed set did 57-69% of the expert work and ran
                    // at 54-65 tok/s, the following set 73-76).
                    const Cand* win = &cands[0];
                    const Cand* plain_win = nullptr;
                    for (const Cand& c : cands) {
                        if (c.tps > win->tps) win = &c;
                        if (c.draft == 0 && (!plain_win || c.tps > plain_win->tps)) plain_win = &c;
                    }
                    // (0.9.12) Guessing is adaptive: on prose, where few guesses land, it backs off by itself, so
                    // the code half of the measurement decides it. Judged on the mix, a laptop whose speed moves a few
                    // percent from minute to minute dropped guessing on noise (an RTX 3070 Laptop, Qwen4: then 1 word a
                    // check on code instead of 3, 23 tok/s instead of 30). It's only dropped when it's slower on code.
                    if (win->draft > 0 && plain_win && win->tps < plain_win->tps * 1.03 && win->code_tps < plain_win->code_tps * 1.03) win = plain_win;
                    if (win->draft == 0) {                         // a guessing candidate that's clearly faster on code wins
                        const Cand* g = nullptr;
                        for (const Cand& c : cands)
                            if (c.draft > 0 && c.mode == win->mode && c.code_tps > win->code_tps * 1.05 && c.tps > win->tps * 0.93 && (!g || c.tps > g->tps)) g = &c;
                        if (g) win = g;
                    }
                    {
                        const auto base_of = [](const std::string& m) {
                            return m.size() > 2 && m.compare(m.size() - 2, 2, "@1") == 0 ? m.substr(0, m.size() - 2) : m;
                        };
                        if (base_of(win->mode) == "hot") {
                            const std::string live_m = "live" + win->mode.substr(3);
                            const Cand* lv = nullptr;
                            for (const Cand& c : cands)
                                if (c.mode == live_m && (win->draft > 0) == (c.draft > 0) && (!lv || c.tps > lv->tps)) lv = &c;
                            if (lv && lv->tps >= win->tps * 0.95) win = lv;
                        }
                    }
                    mode = win->mode; mode_text = win->label; draft = win->draft; best = win->tps;
                    for (const Cand& c : cands) if (c.mode == mode && c.draft > 0 && c.tps > guess_tps) { guess_tps = c.tps; guess_d = c.draft; }
                    eng.model->set_live_frozen(false);
                    if (quick && mode == "live" && !eng.model->live_hot()) mode = loaded_mode = eng.model->placement().hot_experts > 0 ? "hot" : "experts";
                    if (loaded_mode != mode) {
                        if (!status("Loading the faster split again")) throw std::runtime_error("cancelled");
                        load_mode(mode);
                    }
                } else {
                    if (!status("Measuring")) throw std::runtime_error("cancelled");
                    size_deep();
                    size_runs(quick_tps());                  // a first, short run to size the others
                    const Prof p0 = measure_profile(n_gen, 0, 0, deep, false);
                    best = std_tps(p0);
                    plain_code = p0.code_ms > 0 ? 1000.0 / p0.code_ms : 0;
                    mode_text = eng.model->on_gpu() ? "All on the GPU" : "CPU only";
                    record(mode_text + (cpu_work ? ", " + threads_text(t0) : "") + ", no speculative decoding", json::object(), best);
                    mode = "auto";
                }

                // ---- 2. CPU threads (when the CPU does part of the work) ----
                int threads = t0;
                // (CPU work in the layout that won: none when every layer is on the card)
                const bool cpu_now = eng.model->placement().split() && eng.model->placement().ffn_gpu < eng.model->placement().layers;
                if (cpu_now) {
                    // (half too: with most of a big model's experts in RAM, fewer threads can be faster, they fight less over RAM:
                    // Flash-Next on a 9950X3D ran best at 8-18 of its 32)
                    std::vector<int> cands = {std::max(1, t0 / 2), t0, std::max(1, t0 * 3 / 4), std::min(hw, (t0 * 3 + 1) / 2)};
                    if (quick) cands = {std::max(1, t0 * 3 / 4), std::min(hw, (t0 * 3 + 1) / 2)};
                    std::sort(cands.begin(), cands.end());
                    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
                    for (int c : cands) {
                        if (c == t0) continue;               // measured above
                        if (late()) break;
                        eng.threads = c;
                        if (!status("Measuring " + threads_text(c))) throw std::runtime_error("cancelled");
                        const Prof pt = measure_profile(n_gen, draft, best * 0.5, deep, false, false, true, !quick);
                        const double t = std_tps(pt);
                        if (!record(mode_text + ", " + threads_text(c) + (draft > 0 ? ", speculative decoding " + std::to_string(draft) + " guesses" : ", no speculative decoding"),
                                    {{"threads", c}}, t)) throw std::runtime_error("cancelled");
                        // A clear win only, measured twice (0.9.12): the default is a safe choice, and on a laptop one
                        // short measurement 2% ahead was noise (4 threads chosen over 8 on an RTX 3070 Laptop: each check
                        // then took 162 ms instead of about 95 in a real reply).
                        if (t > best * 1.05) {
                            if (!status("Checking " + threads_text(c) + " again")) throw std::runtime_error("cancelled");
                            const double t_again = std_tps(measure_profile(n_gen, draft, 0, deep, false, false, true, !quick));
                            eng.threads = threads;
                            const double base_again = std_tps(measure_profile(n_gen, draft, 0, deep, false, false, true, !quick));
                            eng.threads = c;
                            if (t_again > base_again * 1.05) { best = std::max(t, t_again); threads = c; }
                            else std::fprintf(stderr, "autotune: %s again: %.1f against %.1f with %s: not a clear win, kept\n",
                                              threads_text(c).c_str(), t_again, base_again, threads_text(threads).c_str());
                        }
                        if (t < best * 0.5) {                     // far off: something else is wrong, and the rest won't win
                            std::fprintf(stderr, "autotune: %s is under half the best: the other thread counts are skipped\n", threads_text(c).c_str());
                            break;
                        }
                    }
                    eng.threads = threads;
                }

                // ---- 3. speculative decoding (a model that isn't split; a split one was measured per split above) ----
                if (!split && try_guess) {
                    const double plain = best;
                    double best_code = plain_code;
                    for (int d = 1; d <= 4; ++d) {
                        if (!status("Measuring speculative decoding, " + std::to_string(d) + (d == 1 ? " guess" : " guesses") + " per check"))
                            throw std::runtime_error("cancelled");
                        const Prof pd = measure_profile(n_gen, d, 0, deep, false);
                        const double t = std_tps(pd);
                        if (!record(mode_text + (cpu_work ? ", " + threads_text(eng.threads) : "") + ", speculative decoding " +
                                    std::to_string(d) + (d == 1 ? " guess" : " guesses"), {{"draft_max", d}}, t))
                            throw std::runtime_error("cancelled");
                        if (t > guess_tps) { guess_tps = t; guess_d = d; }
                        if (t > best) { best = t; draft = d; best_code = pd.code_ms > 0 ? 1000.0 / pd.code_ms : 0; }
                        else if (draft == 0 && pd.code_ms > 0 && 1000.0 / pd.code_ms > plain_code * 1.05 && t > plain * 0.93) {
                            draft = d; best = t; best_code = 1000.0 / pd.code_ms;   // clearly faster on code: guessing earns it there
                        }
                    }
                    if (draft > 0 && best < plain * 1.03 && best_code < plain_code * 1.03) draft = 0;    // not worth it for a sliver (code decides, as above)
                    if (draft == 0) best = plain;
                }

                // ---- 3b. the guess rule: a check's number of guesses by what each costs, or the older rule (Chad, Dec 24: on,
                // timed on and off, on code and on text, the faster one saved for this model on this PC) ----
                // In turns, on, off, off, on, two requests of each kind and longer replies than above: speeds move by 10%
                // from reply to reply, and the rule starts each run knowing nothing of this card's times. Also when guessing
                // lost with the rule on: it may win with it off, and then all three are timed the same way.
                bool cost_timed = false, cost_on = true;
                json cost_note;
                const int cost_d = draft > 0 ? draft : guess_d;
                if (!quick && cost_d > 0 && (eng.model->has_mtp() || eng.model->has_dflash()) && Speculator::cost_forced() < 0) {
                    const int n_rule = std::max(96, std::min(768, (int)std::lround(std::max(best, guess_tps) * 6)));
                    double code[2] = {0, 0}, prose[2] = {0, 0};      // ms per token, both runs added ([1]: the rule on)
                    int runs[2] = {0, 0};
                    for (const int on : {1, 0, 0, 1}) {
                        if (!status(std::string("Measuring the guess rule ") + (on ? "on" : "off") + ", code and text"))
                            throw std::runtime_error("cancelled");
                        eng.draft_cost = on == 1;
                        const Prof pr = measure_profile(n_rule, cost_d, 0, deep, true, false, false);
                        if (pr.code_ms <= 0 || pr.text_ms <= 0) continue;
                        std::fprintf(stderr, "autotune: guess rule %s: code %.1f, text %.1f tok/s\n", on ? "on" : "off", 1000.0 / pr.code_ms, 1000.0 / pr.text_ms);
                        code[on] += pr.code_ms; prose[on] += pr.text_ms; ++runs[on];
                    }
                    eng.draft_cost = true;
                    if (runs[0] > 0 && runs[1] > 0) {
                        cost_timed = true;
                        double both[2], code_tps[2];
                        for (const int on : {1, 0}) {
                            const double c = code[on] / runs[on], t = prose[on] / runs[on];
                            both[on] = 2000.0 / (c + t); code_tps[on] = 1000.0 / c;
                            const std::string head = mode_text + (cpu_now ? ", " + threads_text(eng.threads) : "") + ", speculative decoding " +
                                                     std::to_string(cost_d) + (cost_d == 1 ? " guess" : " guesses");
                            char tail[128];
                            std::snprintf(tail, sizeof tail, ", guess rule %s (code %.1f, text %.1f), timed twice", on ? "on" : "off", 1000.0 / c, 1000.0 / t);
                            cost_note[on ? "on" : "off"] = {{"code_tps", std::round(10000.0 / c) / 10}, {"text_tps", std::round(10000.0 / t) / 10}};
                            if (!record(head + tail, {{"draft_max", cost_d}, {"draft_cost", on == 1}}, both[on])) throw std::runtime_error("cancelled");
                        }
                        // (a tie keeps it on: an RTX 5080, Qwen4 UD-Q4_K_M: 147.7 on, 148.1 off, while two runs of the same
                        // setting were up to 4% apart)
                        cost_on = both[0] <= both[1] * 1.02;
                        const int w = cost_on ? 1 : 0;
                        if (draft > 0) best = both[w];
                        else if (!cost_on) {                          // (rule off, guessing may earn its place after all: by the same bars)
                            if (!status("Measuring without guessing again")) throw std::runtime_error("cancelled");
                            const Prof p0 = measure_profile(n_rule, 0, 0, deep, true, false, false);
                            const double t0_ = std_tps(p0), c0 = p0.code_ms > 0 ? 1000.0 / p0.code_ms : 0;
                            if (t0_ > 0 && (both[0] >= t0_ * 1.03 || (code_tps[0] > c0 * 1.05 && both[0] > t0_ * 0.93))) { draft = cost_d; best = both[0]; }
                        }
                        eng.draft_cost = cost_on;
                        std::fprintf(stderr, "autotune: guess rule: %s (%.1f tok/s, %.1f the other way; off only when over 2%% faster)\n", cost_on ? "on" : "off", both[w], both[1 - w]);
                    }
                }

                // ---- 4. connections (asked for more than one): how fast each reply is with 1, 2, 4... at once ----
                // The most at once that keeps every reply at or above the floor (5 tok/s unless set) is recommended
                // and saved; the setup screen shows the numbers and the person can choose otherwise.
                int conns = 1;
                if (want_conn > 1) {
                    const bool streamed_one = eng.model && eng.model->kv_layers_out();   // (the layout that won, one connection)
                    if (!status("Loading for " + std::to_string(want_conn) + " connections")) throw std::runtime_error("cancelled");
                    base.parallel = want_conn;
                    if (base.max_ctx > 0) base.max_ctx *= want_conn;
                    bool loaded_par = true;
                    try { load_mode(mode); }
                    catch (const std::exception& e) {          // (usually: not enough memory for that many contexts)
                        record("Connections: " + std::to_string(want_conn) + " didn't fit (" + e.what() + ")", {{"connections", want_conn}}, 0);
                        base.parallel = 1; if (base.max_ctx > 0) base.max_ctx /= want_conn;
                        load_mode(mode);
                        loaded_par = false;
                    }
                    // With every connection's context, the split context memory may no longer fit beside the model (its
                    // copy space on the card grows with context x connections): then this load is a different layout,
                    // much slower, and the result has to say so (an RTX 5090, Qwen3.8-27B Q8, 4 x 256K: 9.4 tok/s alone
                    // against 105 with one connection, and the person saw only "1 connection" chosen).
                    const bool lost_split = loaded_par && streamed_one && eng.model && !eng.model->kv_layers_out();
                    if (loaded_par) {
                        static const char* qs[] = {
                            "Explain step by step how a refrigerator keeps food cold, for someone with no science background.",
                            "Write a Python function that finds the longest palindrome in a string, with comments, then explain how it works.",
                            "Describe the water cycle and why it matters for farming." };
                        std::vector<int> ks;
                        for (int k = 1; k < want_conn; k *= 2) ks.push_back(k);
                        ks.push_back(want_conn);
                        const int saved_seed = eng.seed;
                        eng.seed = 4242;
                        // More at once must also add speed in all (10% over the best with fewer), not just stay above
                        // the floor: on a fast GPU, small batched steps can cost more than they share, and then one
                        // at a time (the others waiting in line) serves everyone sooner.
                        double best_total = 0;
                        bool floor_ok_more = false;
                        for (int k : ks) {
                            if (!status("Measuring " + std::to_string(k) + (k == 1 ? " reply" : " replies at once"))) throw std::runtime_error("cancelled");
                            // Measured twice, the better run kept: a run is only a second or two on a fast GPU, so
                            // one hiccup (Windows, the browser, a late start) could make it read 25% low.
                            double each = 0, total = 0;
                            for (int rep = 0; rep < 2; ++rep) {
                                for (int sq = 0; sq < (int)eng.slots.size(); ++sq) { eng.model->seq_reset(sq); eng.slots[sq].cached.clear(); }
                                std::vector<Gen> gs(k);
                                std::vector<std::thread> th;
                                std::string err;
                                std::mutex em;
                                for (int i = 0; i < k; ++i)
                                    th.emplace_back([&, i] {
                                        try { gs[i] = generate(json::array({json{{"role", "user"}, {"content", qs[i % 3]}}}), meas_sp, std::max(32, n_gen / 2), {}, nullptr, nullptr); }
                                        catch (const std::exception& e) { std::lock_guard<std::mutex> lk(em); err = e.what(); }
                                    });
                                for (auto& t : th) t.join();
                                if (!err.empty()) throw std::runtime_error(err);
                                double e1 = 1e9, t1 = 0;
                                for (const Gen& g : gs) { const double t = g.n_gen / std::max(g.gen_s, 1e-9); e1 = std::min(e1, t); t1 += t; }
                                if (t1 > total) { total = t1; each = e1; }
                            }
                            if (!record("Connections: " + std::to_string(k) + " at once, " + std::to_string((int)std::lround(total)) + " tok/s in all, slowest",
                                        {{"connections", k}, {"total_tps", std::round(total * 10) / 10}}, each)) throw std::runtime_error("cancelled");
                            if (each >= floor_tps && (k == 1 || total >= best_total * 1.10)) { conns = k; best_total = total; }
                            else if (each >= floor_tps) floor_ok_more = true;
                            if (k == 1) best_total = total;
                        }
                        if (conns < want_conn && !floor_ok_more)
                            record("Using " + std::to_string(conns) + (conns == 1 ? " connection" : " connections") + ", not the " +
                                   std::to_string(want_conn) + " asked for: with more at once, replies ran under the slowest speed set (" +
                                   std::to_string((int)std::lround(floor_tps)) + " tok/s)" +
                                   (lost_split ? std::string(". With ") + std::to_string(want_conn) + " connections' context the model no longer fits on the "
                                                 "card with every layer, so whole layers ran on the CPU: a shorter context for each connection keeps them on "
                                                 "the card" : std::string()) + "; with " + std::to_string(conns) + (conns == 1 ? " connection" : " connections"),
                                   json::object(), conns == 1 ? best : best_total);
                        if (floor_ok_more && conns < want_conn)
                            record("Recommended: " + std::to_string(conns) + (conns == 1 ? " connection" : " connections") +
                                   " (more at once didn't add speed on this PC), in all", json::object(), best_total);
                        eng.seed = saved_seed;
                        for (int sq = 0; sq < (int)eng.slots.size(); ++sq) { eng.model->seq_reset(sq); eng.slots[sq].cached.clear(); }
                        if (conns != want_conn) {
                            if (!status("Loading with " + std::to_string(conns) + (conns == 1 ? " connection" : " connections"))) throw std::runtime_error("cancelled");
                            if (base.max_ctx > 0) base.max_ctx = base.max_ctx / want_conn * conns;
                            base.parallel = conns;
                            load_mode(mode);
                        }
                    }
                }

                // ---- the winner's speeds, as it is loaded now (see measure_profile) ----
                // What's saved and shown: measured once more, in full (two requests of each kind, the start of a chat and
                // far into one as well) and over longer replies (about 6 s each, up to 768 tokens), on the load a chat
                // will use (the faster split brought back, the connections chosen).
                if (!status(quick ? std::string("Checking the fastest settings once more, with longer replies") : "Measuring the fastest settings across a chat: at its start, " + std::to_string(deep) + " tokens in" +
                            (deep >= 2000 && prompt_tps >= 1300 ? " and " + std::to_string(deep * 4) + " tokens in" : "")))
                    throw std::runtime_error("cancelled");
                const bool far_too = deep >= 2000 && prompt_tps >= 1300;   // (not `far`: a macro in windows.h)
                const int n_fin = quick ? std::max(64, std::min(512, (int)std::lround(best * 5))) : std::max(96, std::min(768, (int)std::lround(best * 6)));
                const Prof fin = measure_profile(n_fin, draft, 0, deep, !quick, far_too);
                const double real = fin.tps();
                auto r1 = [](double v) { return std::round(v * 10) / 10; };
                json profile = json::object();
                if (real > 0 && quick) {
                    char line[200];
                    std::snprintf(line, sizeof line, "Approximate speed at the start of a chat: code %.1f tok/s, text %.1f tok/s; both", 1000.0 / fin.code_ms,
                                  1000.0 / (fin.text_ms > 0 ? fin.text_ms : fin.code_ms));
                    if (!record(line, json::object(), real)) throw std::runtime_error("cancelled");
                    std::fprintf(stderr, "autotune: measured in %.0f s, loading not counted\n", since(meas_t0));
                } else if (real > 0) {
                    const int at = std::max(100, (int)std::lround(fin.code_at / 500.0) * 500);
                    profile = {{"at", at}, {"code_tps", r1(1000.0 / fin.code_ms)}, {"text_tps", r1(1000.0 / (fin.text_ms > 0 ? fin.text_ms : fin.code_ms))},
                               {"code_ms", fin.code_ms}, {"text_ms", fin.text_ms > 0 ? fin.text_ms : fin.code_ms}, {"code_at", fin.code_at},
                               {"prompt_tps", std::round(prompt_tps)}};
                    if (fin.start_ms > 0) { profile["start_tps"] = r1(1000.0 / fin.start_ms); profile["start_ms"] = fin.start_ms; profile["start_at"] = fin.start_at; }
                    if (fin.far_ms > 0) { profile["far_at"] = (int)std::lround(fin.far_at / 1000.0) * 1000; profile["far_tps"] = r1(1000.0 / fin.far_ms);
                                          profile["far_ms"] = fin.far_ms; profile["far_at_exact"] = fin.far_at; }
                    char line[256];
                    std::snprintf(line, sizeof line, "In real use, %d tokens into a chat: code %.1f tok/s, text %.1f tok/s; both",
                                  at, 1000.0 / fin.code_ms, 1000.0 / (fin.text_ms > 0 ? fin.text_ms : fin.code_ms));
                    if (!record(line, json::object(), real)) throw std::runtime_error("cancelled");
                }

                // ---- the winner: keep it loaded and remember it ----
                eng.draft_max = draft > 0 ? draft : 0;
                eng.spec.reset();
                if (draft > 0) eng.spec = eng.make_spec(draft);
                else eng.draft_max = eng.model->hparams().is_moe() ? 2 : 3;
                eng.spec_changed();
                eng.model->reset();
                eng.cached.clear();
                const std::string id = body.value("model", std::string());
                json saved = body;
                saved.erase("model"); saved.erase("thorough");
                const bool one_gpu = mode.size() > 2 && mode.compare(mode.size() - 2, 2, "@1") == 0;
                const std::string mode0 = one_gpu ? mode.substr(0, mode.size() - 2) : mode;
                saved["split_mode"] = "auto";
                if (stream_tried) saved["context_split"] = mode0 == "stream" ? "on" : "off";   // what won, measured both ways
                else saved.erase("context_split");
                saved["hot_experts"] = mode0 == "hot" || mode0 == "live";      // on only where it measured fastest
                saved["live_experts"] = mode0 == "live";
                saved["multi_gpu"] = !one_gpu;                                 // several GPUs: whether using them all won
                saved["threads"] = threads;
                saved["speculative"] = draft > 0;
                if (draft > 0) saved["draft_max"] = draft;
                if (cost_timed) saved["draft_cost"] = cost_on;                 // (not timed, e.g. TIERLM_DRAFT_COST set: on, or as saved before)
                saved["settings_v"] = 2;
                if (want_conn > 1) { saved["connections"] = conns; saved["min_tps"] = floor_tps; }
                // when, with which tierlm and on what hardware: shown with the results next time this model is picked
                const std::string pc = this_pc();
                const std::time_t now = std::time(nullptr);
                char when[32] = {0};
                std::strftime(when, sizeof(when), "%Y-%m-%d %H:%M", std::localtime(&now));
                const double shown = real > 0 ? real : best;                   // (real use, else the short questions')
                saved["tuned"] = {{"tps", std::round(shown * 10) / 10}, {"quick_tps", std::round(best * 10) / 10},
                                  {"real_use", real > 0 && !quick}, {"approx", quick}, {"results", results}, {"when", when},
                                  {"version", TIERLM_VERSION}, {"pc", pc}};
                if (!profile.empty()) saved["tuned"]["profile"] = profile;
                if (cost_timed) saved["tuned"]["guess_rule"] = cost_note;
                std::lock_guard<std::recursive_mutex> sl(settings_mu);
                keep_chat_choices(saved, settings, id);
                settings["models"][id] = saved;
                settings["last_model"] = id;
                write_settings(a.settings, settings);
                send({{"type", "done"}, {"tps", std::round(shown * 10) / 10}, {"quick_tps", std::round(best * 10) / 10},
                      {"real_use", real > 0 && !quick}, {"approx", quick}, {"settings", saved}, {"results", results}, {"profile", profile},
                      {"all_on_gpu", eng.model && eng.model->placement().all_on_gpu()}});
            } catch (const std::exception& e) {
                // Failed part-way: whatever split is loaded stays loaded (it works), with the threads asked for rather
                // than the last ones tried. Cancelled: nothing stays loaded (a split that was only being tried isn't
                // what the user chose; Load and start chatting loads the model with the saved settings).
                eng.threads = std::max(1, body.value("threads", a.threads));
                eng.draft_cost = body.value("draft_cost", true);
                if (std::string(e.what()) == "cancelled" || !sink.is_writable()) {
                    eng.save_usage(true);
                    eng.batch.finish();
                    eng.slots.clear(); eng.free_slots = 0;
                    eng.spec.reset(); eng.look.reset();
                    eng.vision.reset(); eng.vision_file.clear();
                    eng.model.reset();
                    eng.cached.clear(); eng.saved.clear(); eng.path.clear();
                    std::fprintf(stderr, "autotune: cancelled; nothing was saved and no model is loaded now\n");
                }
                send({{"type", "error"}, {"message", e.what()}});
            }
            sink.done();
            return true;
        });
    });


    // ---------------- Benchmark: the loaded model's speed with its current settings ----------------
    svr.Post("/api/bench", [&](const httplib::Request& req, httplib::Response& res) {
        if (!mu.try_lock_for(std::chrono::seconds(3))) {
            res.status = 409;
            res.set_content("{\"error\":\"busy: wait for the current reply or load to finish\"}", "application/json; charset=utf-8");
            return;
        }
        std::lock_guard<std::shared_timed_mutex> lk(mu, std::adopt_lock);
        if (!eng.model) { res.status = 409; res.set_content("{\"error\":\"no model loaded\"}", "application/json; charset=utf-8"); return; }
        try {
            std::fprintf(stderr, "benchmark: reading 512 tokens, then answering three questions like a chat\n");
            const json bb = json::parse(req.body.empty() ? std::string("{}") : req.body, nullptr, false);
            meas_sp = sampling_of(bb.is_object() ? bb : json::object());
            const double p = measure_prompt(512);
            const int draft = eng.spec ? eng.draft_max : 0;
            measure(4, draft);                                  // warm-up
            meas_gen = meas_checks = 0;
            const double g = measure(160, draft);
            const double per_check = meas_checks > 0 ? (double)meas_gen / (double)meas_checks : 0;
            eng.model->reset();
            eng.cached.clear();
            std::fprintf(stderr, "benchmark: prompt %.1f tok/s, generation %.1f tok/s\n", p, g);
            res.set_content(dump({{"prompt_tps", std::round(p * 10) / 10}, {"gen_tps", std::round(g * 10) / 10},
                                  {"speculative", draft > 0}, {"draft_max", draft}, {"threads", eng.threads},
                                  {"per_check", std::round(per_check * 10) / 10},
                                  // (what the numbers come from, for Copy specs)
                                  {"prompt_tokens", 512}, {"gen_tokens", 160}, {"questions", 3}}), "application/json; charset=utf-8");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(dump({{"error", e.what()}}), "application/json; charset=utf-8");
        }
    });

    // ---------------- Several at once (the benchmark page): n replies started together inside tierlm ----------------
    // The page used to send each reply as its own streaming request, but a browser opens at most 6 connections to one
    // site, so with 8 at once the last 2 waited for the first 6 and the total read low. Here the replies start on
    // tierlm's own threads at the same moment, each from its own prompt with nothing cached, and the times are
    // tierlm's: when each started writing and when it ended (seconds from the start).
    svr.Post("/api/bench/conc", [&](const httplib::Request& req, httplib::Response& res) {
        const json bb = json::parse(req.body.empty() ? std::string("{}") : req.body, nullptr, false);
        if (!bb.is_object() || !bb.contains("prompts") || !bb["prompts"].is_array() || bb["prompts"].empty()) {
            res.status = 400; res.set_content("{\"error\":\"prompts: a list of prompts, one per reply\"}", "application/json; charset=utf-8"); return;
        }
        if (!mu.try_lock_for(std::chrono::seconds(3))) {
            res.status = 409;
            res.set_content("{\"error\":\"busy: wait for the current reply or load to finish\"}", "application/json; charset=utf-8");
            return;
        }
        std::lock_guard<std::shared_timed_mutex> lk(mu, std::adopt_lock);
        if (!eng.model) { res.status = 409; res.set_content("{\"error\":\"no model loaded\"}", "application/json; charset=utf-8"); return; }
        const int n = (int)bb["prompts"].size();
        const int conns = std::max(1, (int)eng.slots.size());
        if (n > conns) {
            res.status = 400;
            res.set_content(dump({{"error", "more replies than connections (" + std::to_string(conns) + "): set Connections in Change setup"}}), "application/json; charset=utf-8");
            return;
        }
        std::vector<std::string> prompts;
        for (const auto& p : bb["prompts"]) {
            if (!p.is_string() || p.get<std::string>().empty() || p.get<std::string>().size() > 20000) {
                res.status = 400; res.set_content("{\"error\":\"each prompt: some text (up to 20,000 characters)\"}", "application/json; charset=utf-8"); return;
            }
            prompts.push_back(p.get<std::string>());
        }
        const int max_tokens = std::max(16, std::min(bb.value("max_tokens", 512), 8192));
        try {
            Sampling sp = sampling_of(json{{"temperature", 0.0}, {"top_k", 1}, {"top_p", 1.0}, {"min_p", 0.0}, {"repeat_penalty", 1.0}});
            // nothing cached: every reply reads its whole prompt
            if (eng.slots.empty()) { eng.model->reset(); eng.cached.clear(); }
            else for (int sq = 0; sq < (int)eng.slots.size(); ++sq) { eng.model->seq_reset(sq); eng.slots[sq].cached.clear(); }
            std::fprintf(stderr, "benchmark: %d %s at once, %d tokens each\n", n, n == 1 ? "reply" : "replies", max_tokens);
            std::vector<Gen> gs(n);
            std::vector<double> ends(n, 0.0);
            std::vector<std::string> errs(n);
            std::atomic<bool> stop{false};
            std::atomic<int> done{0};
            const auto t0 = std::chrono::steady_clock::now();
            const auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
            std::vector<std::thread> th;
            for (int i = 0; i < n; ++i)
                th.emplace_back([&, i] {
                    try {
                        tl_ignore_eos = true;                       // (the thread's own: generate takes it and clears it)
                        tl_think = 0; tl_effort = 0;
                        gs[i] = generate(json::array({json{{"role", "user"}, {"content", prompts[i]}}}), sp, max_tokens, {}, nullptr,
                                         [&](const std::string&, double, const std::vector<int32_t>&) { return !stop.load(); });
                    } catch (const std::exception& e) { errs[i] = e.what(); }
                    ends[i] = secs();
                    ++done;
                });
            // The page's Stop (or the page closed) ends the replies early
            while (done.load() < n) {
                if (req.is_connection_closed()) stop = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            for (auto& t : th) t.join();
            if (eng.slots.empty()) { eng.model->reset(); eng.cached.clear(); }
            else for (int sq = 0; sq < (int)eng.slots.size(); ++sq) { eng.model->seq_reset(sq); eng.slots[sq].cached.clear(); }
            for (const auto& e : errs) if (!e.empty()) throw std::runtime_error(e);
            if (stop) { res.status = 499; res.set_content("{\"error\":\"stopped\"}", "application/json; charset=utf-8"); return; }
            json out = json::array();
            for (int i = 0; i < n; ++i) {
                const double start = std::max(0.0, ends[i] - gs[i].gen_s);   // when it started writing
                out.push_back({{"n_prompt", gs[i].n_prompt}, {"n_gen", gs[i].n_gen}, {"gen_s", gs[i].gen_s}, {"prompt_s", gs[i].prompt_s},
                               {"gen_tps", gs[i].n_gen / std::max(gs[i].gen_s, 1e-9)}, {"start_s", start}, {"end_s", ends[i]},
                               {"ttft", start}});                     // (the first word comes as writing starts)
            }
            res.set_content(dump({{"replies", out}, {"connections", conns}}), "application/json; charset=utf-8");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(dump({{"error", e.what()}}), "application/json; charset=utf-8");
        }
    });

    // ---------------- Speculative decoding on/off without reloading (when the draft layer is loaded) ----------------
    svr.Post("/api/spec", [&](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded()) { res.status = 400; res.set_content("{\"error\":\"bad request\"}", "application/json; charset=utf-8"); return; }
        // A quick change: waits in line behind a running reply instead of answering "busy".
        if (!line.enter(mu, req.is_connection_closed)) { res.status = 503; res.set_content("{\"error\":\"busy\"}", "application/json; charset=utf-8"); return; }
        std::lock_guard<std::shared_timed_mutex> lk(mu, std::adopt_lock);
        if (!eng.model) { res.status = 409; res.set_content("{\"error\":\"no model loaded\"}", "application/json; charset=utf-8"); return; }
        // Prompt lookup alone changes nothing in the model's cache: no need to start over.
        if (body.contains("lookup") && body["lookup"].is_number_integer()) eng.lookup = std::max(-1, std::min(16, body["lookup"].get<int>()));
        if (!body.contains("speculative") && !body.contains("draft_max")) {
            eng.spec_changed();                                 // the next reply brings lookup up to date with the cache
            std::fprintf(stderr, "prompt lookup: %s\n", eng.lookup_len() > 0 ? ("up to " + std::to_string(eng.lookup_len()) + " tokens per check").c_str() : "off");
            res.set_content(dump({{"ok", true}, {"speculative", eng.spec != nullptr}, {"draft_max", eng.draft_max}, {"lookup", eng.lookup_len()}}), "application/json; charset=utf-8");
            return;
        }
        if (body.contains("draft_p_min") && body["draft_p_min"].is_number()) eng.draft_p_min = std::max(0.0f, std::min(1.0f, body["draft_p_min"].get<float>()));
        const bool on = body.value("speculative", eng.spec != nullptr);
        const int d = std::min(8, std::max(1, body.value("draft_max", eng.draft_max > 0 ? eng.draft_max : 2)));
        if (on && !eng.can_guess()) {
            res.status = 409;
            res.set_content(dump({{"error", eng.model->hparams().n_nextn > 0
                ? "this model was loaded without its draft layer: turn on Speculative decoding on the setup screen and load it again"
                : "this model has no draft layer, and guessing with its experts in VRAM needs them split between VRAM and RAM (or a looped model)"}}), "application/json; charset=utf-8");
            return;
        }
        eng.draft_max = d;
        eng.spec.reset();
        if (on) eng.spec = eng.make_spec(d);
        eng.spec_changed();
        eng.cached.clear();                                     // the draft block's cache starts over with the next reply
        eng.model->reset();
        std::fprintf(stderr, "speculative decoding %s%s\n", on ? "on, " : "off", on ? (std::to_string(d) + (d == 1 ? " guess per check" : " guesses per check")).c_str() : "");
        if (eng.lookup_len() > 0) std::fprintf(stderr, "prompt lookup: up to %d tokens per check\n", eng.lookup_len());
        res.set_content(dump({{"ok", true}, {"speculative", on}, {"draft_max", d}, {"lookup", eng.lookup_len()}}), "application/json; charset=utf-8");
    });

    // ---------------- Forget what was learned about the loaded model's experts ----------------
    svr.Post("/api/usage/reset", [&](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::shared_timed_mutex> lk(mu);
        std::fill(eng.usage.begin(), eng.usage.end(), 0.0f);
        std::error_code ec;
        if (!eng.usage_path.empty()) fs::remove(fs::u8path(eng.usage_path), ec);
        eng.usage_dirty = false;
        std::fprintf(stderr, "expert usage for this model forgotten; the next load places whole expert layers again\n");
        res.set_content("{\"ok\":true}", "application/json; charset=utf-8");
    });

    // ---------------- Loading progress and the console (no lock: they answer while a model loads) ----------------
    svr.Get("/api/progress", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(dump({{"loading", loading.load()}, {"progress", load_progress.load()},
                              {"words", work_words.load()}, {"read", g_tokens_read.load()}, {"reading", work_reading.load()}}), "application/json; charset=utf-8");
    });
    // The replies being written and just written, from every app and page (the page's Speed card and Activity view)
    svr.Get("/api/activity", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(dump(activity.snapshot()), "application/json; charset=utf-8");
    });
    svr.Get("/api/log", [&](const httplib::Request& req, httplib::Response& res) {
        long long after = -1;
        if (req.has_param("after")) after = std::atoll(req.get_param_value("after").c_str());
        json lines = json::array();
        long long next = 0;
        {
            std::lock_guard<std::mutex> lk(g_log.mu);
            next = g_log.next;
            for (const auto& l : g_log.lines)
                if (l.n > after) lines.push_back({{"n", l.n}, {"time", l.time}, {"text", l.text}, {"v", verbose_line(l.text)}});
        }
        res.set_content(dump({{"lines", lines}, {"next", next}}), "application/json; charset=utf-8");
    });

    // ---------------- The embedding model (a second model, next to the chat model) ----------------
    // Embedding models are small and run on their own: requests for embeddings don't wait for a chat reply to
    // finish. The two models take turns on the GPU between steps (device_mutex), so neither stalls for long.
    // (the slot itself, `emb`, is declared before the model routes: Eject frees it too)
    // For looking back at a chat's archive by meaning (chats::recall): one text to a unit vector with the embedding
    // model, if one is loaded. Nomic's models are trained with "search_query: " / "search_document: " in front.
    embed_for_recall = [&](const std::string& text, bool query) -> std::vector<float> {
        std::lock_guard<std::mutex> lk(emb.mu);
        if (!emb.enc) return {};
        const bool nomic = emb.enc->arch() == "nomic-bert";
        std::vector<int32_t> ids, body_ids = emb.tok.encode((nomic ? (query ? "search_query: " : "search_document: ") : "") + text);
        const int room = emb.enc->max_tokens() - (emb.tok.cls() >= 0) - (emb.tok.sep() >= 0);
        if ((int)body_ids.size() > room) body_ids.resize(std::max(0, room));
        if (emb.tok.cls() >= 0) ids.push_back(emb.tok.cls());
        ids.insert(ids.end(), body_ids.begin(), body_ids.end());
        if (emb.tok.sep() >= 0) ids.push_back(emb.tok.sep());
        std::vector<float> v = emb.enc->embed(ids, eng.threads);
        double norm = 0;
        for (float x : v) norm += (double)x * x;
        norm = std::sqrt(norm);
        if (norm > 0) for (float& x : v) x = (float)(x / norm);
        return v;
    };
    auto embed_info = [&]() -> json {        // (emb.mu held)
        if (!emb.enc) return {{"loaded", false}};
        return {{"loaded", true}, {"id", emb.id}, {"name", emb.name}, {"arch", emb.enc->arch()}, {"dims", emb.enc->n_embd()},
                {"max_tokens", emb.enc->max_tokens()}, {"device", emb.enc->device_name()}, {"on_gpu", emb.enc->on_gpu()},
                {"bytes", emb.enc->weight_bytes()}, {"load_s", emb.load_s},
                {"pooling", emb.enc->pooling() == Encoder::Pooling::Cls ? "cls" : emb.enc->pooling() == Encoder::Pooling::Last ? "last" : "mean"}};
    };
    auto embed_load = [&](const fs::path& file, const std::string& id) {      // (emb.mu held)
        const auto t0 = Clock::now();
        emb.enc.reset();
        // next to the chat model on its own GPU when there's room, else the CPU (never another, slower chip)
        std::string where = "auto";
        if (eng.model && eng.model->on_gpu() && !eng.model->placement().gpus.empty()) where = "auto:" + eng.model->placement().gpus[0].name;
        auto enc = Encoder::load(file.u8string(), where);
        emb.tok = Tokenizer::from_gguf(file.u8string());
        if (!emb.tok.wordpiece()) throw std::runtime_error("this embedding model's tokenizer is not supported yet");
        emb.enc = std::move(enc);
        emb.id = id; emb.path = file.u8string();
        const json d = describe_model(emb.path);
        emb.name = d.value("name", std::string()).empty() ? file.stem().u8string() : d.value("name", std::string());
        emb.load_s = since(t0);
        std::fprintf(stderr, "embedding model: %s (%s, %d numbers per text, up to %d tokens) on %s, loaded in %.1f s\n", emb.name.c_str(),
                     emb.enc->arch().c_str(), emb.enc->n_embd(), emb.enc->max_tokens(), emb.enc->device_name().c_str(), emb.load_s);
    };

    // ---------------- OpenAI-compatible API ----------------
    const long long started = (long long)std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    // The loaded model's id: its path inside the models folder, as /v1/models lists it.
    auto loaded_id = [&]() -> std::string {
        if (eng.path.empty()) return {};
        std::error_code ec;
        return model_key(eng.path);
    };

    // The models loaded now: what an app can use. (Apps on this computer can still load another one by naming it;
    // the models folder's list is at /api/v0/models, LM Studio's API, which says which are loaded.)
    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        json data = json::array();
        std::string cur;
        bool put_away = false;
        {
            std::unique_lock<std::shared_timed_mutex> lk(mu, std::try_to_lock);
            cur = lk.owns_lock() ? loaded_id() : info_copy().value("path", std::string());
            if (!lk.owns_lock() && !cur.empty()) cur = fs::u8path(cur).filename().u8string();
            if (lk.owns_lock() && cur.empty() && idle_out) { cur = model_key(last_load.path); put_away = true; }   // (loaded again when asked)
        }
        if (!cur.empty()) {
            json m = {{"id", cur}, {"object", "model"}, {"created", started}, {"owned_by", "tierlm"}, {"loaded", !put_away}, {"type", "llm"}};
            std::shared_lock<std::shared_timed_mutex> lk(mu, std::try_to_lock);
            if (lk.owns_lock() && eng.vision) { m["type"] = "vlm"; m["capabilities"] = json::array({"vision"}); }   // (as LM Studio says it)
            data.push_back(m);
        }
        {
            std::lock_guard<std::mutex> lk(emb.mu);
            if (emb.enc) data.push_back({{"id", emb.id}, {"object", "model"}, {"created", started}, {"owned_by", "tierlm"}, {"loaded", true}, {"type", "embeddings"}});
        }
        res.set_content(dump({{"object", "list"}, {"data", data}}), "application/json; charset=utf-8");
    });

    // LM Studio's own REST API (/api/v0): apps written for LM Studio list the models here, with what each one is
    // ("llm", "vlm" for one that reads images, "embeddings") and whether it is loaded, and some send their requests
    // to /api/v0/chat/completions and /api/v0/embeddings (the same as /v1). The fields are LM Studio's.
    auto v0_model = [&](const std::string& id, const std::string& type, bool loaded, const std::string& arch, int64_t ctx_max, int64_t ctx_loaded) {
        const auto slash = id.find('/');
        std::string quant;                                    // from the file name, as LM Studio shows it: Q4_K_M, Q8_0, MXFP4...
        static const std::regex qre(R"((?:^|[-_.])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|MXFP4|NVFP4|BF16|F16|F32|\d(?:\.\d)?bpw))(?:[-_.]|$))", std::regex::icase);
        std::smatch mq;
        const std::string stem = fs::u8path(id).stem().u8string();
        if (std::regex_search(stem, mq, qre)) quant = mq[1].str();
        json m = {{"id", id}, {"object", "model"}, {"type", type}, {"publisher", slash == std::string::npos ? std::string("local") : id.substr(0, slash)},
                  {"arch", arch}, {"compatibility_type", "gguf"}, {"quantization", quant}, {"state", loaded ? "loaded" : "not-loaded"},
                  {"max_context_length", ctx_max}};
        if (loaded && ctx_loaded > 0) m["loaded_context_length"] = ctx_loaded;
        if (type == "vlm") m["capabilities"] = json::array({"vision"});
        return m;
    };
    auto v0_models = [&](bool local) {                    // (local: also the models that aren't loaded, see /v1/models)
        json data = json::array();
        std::string cur;
        json cur_m;
        {
            std::shared_lock<std::shared_timed_mutex> lk(mu, std::try_to_lock);
            if (lk.owns_lock() && eng.model) {
                cur = loaded_id();
                cur_m = v0_model(cur, eng.vision ? "vlm" : "llm", true, eng.model->arch(), 0,
                                 eng.slots.empty() ? eng.model->max_ctx() : eng.ctx_per);
            } else if (!lk.owns_lock()) {                     // (busy writing a reply: what was loaded last)
                const json li = info_copy();
                cur = li.value("path", std::string());
                if (!cur.empty()) {
                    cur = fs::u8path(cur).filename().u8string();
                    cur_m = v0_model(cur, li.value("vision", false) ? "vlm" : "llm", true, li.value("arch", std::string()),
                                     0, li.value("ctx", 0));
                }
            }
        }
        if (!cur_m.is_null()) data.push_back(cur_m);
        std::string emb_id;
        {
            std::lock_guard<std::mutex> lk(emb.mu);
            if (emb.enc) { emb_id = emb.id; data.push_back(v0_model(emb.id, "embeddings", true, emb.enc->arch(), 0, 0)); }
        }
        bool exists = false;
        for (const auto& m : scan_models(exists)) {
            const std::string id = m.value("id", std::string());
            for (auto& d : data)                              // the loaded ones: the context the model was trained for
                if (d["id"] == id) d["max_context_length"] = m.value("ctx_train", 0);
            if (id == cur || id == emb_id || !local) continue;
            const bool embedding = m.value("kind", std::string()) == "embedding" && m.value("embedding", false);
            if (!embedding && !m.value("supported", false)) continue;
            std::string type = embedding ? "embeddings" : "llm";
            if (!embedding && m.value("arch", std::string()) != "qwen4exp")      // a vision file for it: it reads images once loaded
                if (!vision_file_for(model_file(id).u8string(), (int)m.value("embd", 0), a.models).empty()) type = "vlm";
            data.push_back(v0_model(id, type, false, m.value("arch", std::string()), m.value("ctx_train", 0), 0));
        }
        return data;
    };
    svr.Get("/api/v0/models", [&](const httplib::Request& req, httplib::Response& res) {
        res.set_content(dump({{"object", "list"}, {"data", v0_models(is_local(req))}}), "application/json; charset=utf-8");
    });
    svr.Get(R"(/api/v0/models/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
        const std::string want = req.matches[1].str();
        for (const auto& m : v0_models(is_local(req)))
            if (m["id"] == want) return res.set_content(dump(m), "application/json; charset=utf-8");
        oai_error(res, 404, "no model \"" + want + "\" in the models folder", "invalid_request_error", "model_not_found");
    });

    svr.Post(R"(/(?:v1|api/v0)/chat/completions)", [&](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.contains("messages") || !body["messages"].is_array())
            return oai_error(res, 400, "expected a JSON body with a \"messages\" array");
        if (body.value("n", 1) != 1) return oai_error(res, 400, "only n = 1 is supported");
        name_source(req, false);
        // Wait in line for replies already asked for (from the web page or other apps): one at a time, or as many
        // at once as there are connections. Loading a different model needs the engine to itself.
        const std::string want = body.value("model", std::string());
        // (another model only if it is one in the models folder: many apps send a fixed name such as "gpt-4o"; and
        // only for apps on this computer: an app elsewhere uses the loaded model, as switching models is a setting)
        const bool other_model = !want.empty() && want != loaded_id() && is_local(req) && [&] {
            std::error_code ec;
            const auto file = model_file(want);
            return !file.empty() && file.extension() == ".gguf";
        }();
        auto lock = std::make_shared<Hold>();
        if (!line.enter_reply(mu, *lock, other_model ? std::function<std::atomic<int>*()>() : std::function<std::atomic<int>*()>(reply_slots),
                              req.is_connection_closed))
            return oai_error(res, 503, "busy: waited too long for earlier replies to finish");
        // Put away for being idle: loaded again first with the settings it had (unless another model is asked for).
        if (!eng.model && idle_out && (!other_model || want == model_key(last_load.path))) {
            std::string err;
            if (!bring_back(err)) return oai_error(res, 500, err, "server_error");
        }
        // The model asked for: the loaded one if the name matches it, or is unknown (many apps send a fixed
        // name such as "gpt-4o"); a different model in the models folder is loaded first, with its saved settings.
        if (other_model && want != loaded_id()) {
            const auto file = model_file(want);
            const bool in_folder = !file.empty() && file.extension() == ".gguf";
            if (in_folder) {
                try {
                    json saved = smodels().value(model_key(file.u8string()), json::object());
                    eng.draft_max = std::min(8, std::max(0, saved.value("draft_max", 0)));
                    load(file.u8string(), load_options(saved), saved.value("threads", a.threads), saved.value("seed", -1), saved.value("hot_experts", false));
                    std::lock_guard<std::recursive_mutex> sl(settings_mu);
                    settings["last_model"] = model_key(file.u8string());
                    write_settings(a.settings, settings);
                } catch (const std::exception& e) {
                    eng.spec.reset(); eng.look.reset(); eng.vision.reset(); eng.model.reset(); eng.path.clear();
                    return oai_error(res, 500, std::string("could not load ") + want + ": " + e.what(), "server_error");
                }
            }
        }
        if (!eng.model)
            return oai_error(res, 400, "no model is loaded: load one in tierlm, or name one from /v1/models", "invalid_request_error", "model_not_found");

        Sampling sp = model_sampling();               // (what the app doesn't send: the model's recommended values)
        sp.temperature = body.value("temperature", sp.temperature);
        sp.top_p = body.value("top_p", sp.top_p);
        sp.top_k = body.value("top_k", sp.top_k);
        sp.min_p = body.value("min_p", sp.min_p);
        sp.repeat_penalty = body.value("repeat_penalty", sp.repeat_penalty);   // (1.0 unless the model asks: it harms code, where repeats are normal)
        sp.presence_penalty = body.value("presence_penalty", sp.presence_penalty);
        sp.frequency_penalty = body.value("frequency_penalty", sp.frequency_penalty);
        sp.repeat_last_n = body.value("repeat_last_n", sp.repeat_last_n);
        int max_tokens = -1;
        if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number()) max_tokens = body["max_completion_tokens"].get<int>();
        else if (body.contains("max_tokens") && body["max_tokens"].is_number()) max_tokens = body["max_tokens"].get<int>();
        std::vector<std::string> stops;
        if (body.contains("stop")) {
            if (body["stop"].is_string()) stops.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array()) for (const auto& x : body["stop"]) if (x.is_string()) stops.push_back(x.get<std::string>());
        }
        if (body.contains("seed") && body["seed"].is_number_integer()) eng.rng.seed((uint32_t)body["seed"].get<long long>());
        json messages = normalize_messages(body["messages"]);
        // Tools (coding agents such as opencode, Cline or Cursor): the model may answer with tool calls, which the
        // app runs and sends back as "tool" messages. tool_choice "none" leaves them out.
        agent::ojson tools = agent::ojson::array();                 // in the order the app wrote them
        {
            const agent::ojson ob = agent::ojson::parse(req.body, nullptr, false);
            if (ob.is_object() && ob.contains("tools") && ob["tools"].is_array())
                for (const auto& t : ob["tools"])
                    if (agent::tool_function(t).is_object() && agent::tool_function(t).contains("name")) tools.push_back(t);
        }
        if (body.contains("tool_choice") && body["tool_choice"].is_string() && body["tool_choice"].get<std::string>() == "none") tools = agent::ojson::array();
        const bool stream = body.value("stream", false);
        const bool usage_in_stream = body.contains("stream_options") && body["stream_options"].is_object() &&
                                     body["stream_options"].value("include_usage", false);
        const std::string model_id = loaded_id();
        const long long created = (long long)std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        static std::atomic<unsigned> counter{0};
        const std::string id = "chatcmpl-tierlm-" + std::to_string(created) + "-" + std::to_string(++counter);
        auto finish = [](const std::string& stop) { return stop == "length" || stop == "context" ? "length" : "stop"; };
        // The reply's tool calls in OpenAI's form: arguments as a JSON string, each with an id.
        auto openai_calls = [id](const json& calls) {
            json out = json::array();
            for (size_t i = 0; i < calls.size(); ++i)
                out.push_back({{"id", "call_" + id.substr(id.size() > 8 ? id.size() - 8 : 0) + "_" + std::to_string(i)}, {"type", "function"},
                               {"function", {{"name", calls[i]["name"]}, {"arguments", calls[i].value("arguments_json", dump(calls[i]["arguments"]))}}}});
            return out;
        };

        // Too long for the context: made to fit (fit_messages) unless the app asked for the error ("Make long
        // conversations fit" off in the API panel, "api_trim_oldest": false), as some coding agents prefer, to compact
        // the conversation themselves.
        std::string note_key;
        const std::string note = overhead_note(messages, tools, req.remote_addr, note_key);
        if (api_fit() && eng.model) {
            const int ctx = eng.slots.empty() ? eng.model->max_ctx() : eng.ctx_per;
            const int reserve = max_tokens > 0 ? std::min(max_tokens, ctx / 2) : std::max(256, ctx / 8);
            if (prompt_tokens(messages, tools) > ctx - reserve) {
                const std::string what = fit_messages(messages, tools, std::min(ctx * 6 / 10, ctx - reserve));
                if (!what.empty()) std::fprintf(stderr, "api: the conversation was longer than the context: %s\n", what.c_str());
            }
        }

        if (!stream) {
            try {
                tl_image_tokens = body.value("image_tokens", 0);   // image detail (0: automatic)
                take_think(body);
                Gen g = generate(messages, sp, max_tokens, stops, nullptr, nullptr, tools);
                json msg = {{"role", "assistant"}, {"content", g.text}};
                std::string fin = finish(g.stop);
                // The model's thinking goes in reasoning_content, the answer in content, as LM Studio and OpenAI's
                // reasoning models send them: apps that show `content` show just the answer (even when the reply was
                // cut off while still thinking: then content is empty).
                {
                    const auto [reasoning, answer] = agent::split_thinking(g.text);
                    msg["content"] = answer;
                    if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
                }
                if (!tools.empty()) {
                    const agent::Parsed pc = parse_calls(g.full, tools);
                    const auto [reasoning, answer] = agent::split_thinking(pc.calls.empty() ? g.text : pc.content);
                    msg["content"] = answer;
                    if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
                    if (!pc.calls.empty()) {
                        if (answer.empty()) msg["content"] = nullptr;
                        msg["tool_calls"] = openai_calls(pc.calls);
                        fin = "tool_calls";
                    }
                }
                if (!note.empty() && fin != "tool_calls" && msg["content"].is_string()) {   // (a reply the person reads)
                    msg["content"] = msg["content"].get<std::string>() + note;
                    told_note(note_key);
                }
                res.set_content(dump({{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", model_id},
                    {"choices", json::array({{{"index", 0}, {"message", msg},
                                              {"logprobs", nullptr}, {"finish_reason", fin}}})},
                    {"usage", {{"prompt_tokens", g.n_prompt}, {"completion_tokens", g.n_gen}, {"total_tokens", g.n_prompt + g.n_gen}}}}),
                    "application/json; charset=utf-8");
            } catch (const std::exception& e) {
                oai_error(res, 500, e.what(), "server_error");
            }
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&, body, messages, tools, openai_calls, sp, max_tokens, stops, usage_in_stream, model_id, created, id, lock, note, note_key]
                                                              (size_t, httplib::DataSink& sink) {
            AsyncSink out(sink);                                         // (written from a thread of its own: see AsyncSink)
            auto send = [&](const json& j) { return out.push("data: " + dump(j) + "\n\n"); };
            auto chunk = [&](const json& delta, const json& fin) {
                return send({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id},
                             {"choices", json::array({{{"index", 0}, {"delta", delta}, {"logprobs", nullptr}, {"finish_reason", fin}}})}});
            };
            try {
                chunk({{"role", "assistant"}, {"content", ""}}, nullptr);
                agent::ThinkSplit split;                            // thinking goes out as reasoning_content (as above)
                auto send_parts = [&](const std::pair<std::string, std::string>& p) {
                    bool ok = true;
                    if (!p.first.empty()) ok = chunk({{"reasoning_content", p.first}}, nullptr);
                    if (ok && !p.second.empty()) ok = chunk({{"content", p.second}}, nullptr);
                    return ok;
                };
                tl_image_tokens = body.value("image_tokens", 0);   // image detail (0: automatic)
                take_think(body);
                // (0.9.14, tierlm's own field) "merge_tokens": true: the words written between two writes go out as one
                // chunk (one per run of thinking or answer) instead of a chunk per token. Without it: as before.
                auto runs = std::make_shared<std::vector<std::pair<int, std::string>>>();
                if (body.value("merge_tokens", false)) {
                    out.slice_ms = 8;
                    out.pend_out = [runs, id, created, model_id] {
                        std::string s;
                        for (const auto& r : *runs)
                            s += "data: " + dump(json{{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id},
                                                      {"choices", json::array({{{"index", 0}, {"delta", {{r.first ? "content" : "reasoning_content", r.second}}},
                                                                                {"logprobs", nullptr}, {"finish_reason", nullptr}}})}}) + "\n\n";
                        runs->clear();
                        return s;
                    };
                }
                auto merge_parts = [&](const std::pair<std::string, std::string>& p) {
                    if (p.first.empty() && p.second.empty()) return true;
                    return out.merge([&] {
                        for (int k = 0; k < 2; ++k) {
                            const std::string& t = k ? p.second : p.first;
                            if (t.empty()) continue;
                            if (!runs->empty() && runs->back().first == k) runs->back().second += t;
                            else runs->push_back({k, t});
                        }
                    });
                };
                Gen g = generate(messages, sp, max_tokens, stops, nullptr,
                                 [&](const std::string& delta, double, const std::vector<int32_t>&) {
                                     if (delta.empty()) return true;
                                     return out.pend_out ? merge_parts(split.feed(delta)) : send_parts(split.feed(delta));
                                 }, tools);
                if (g.stop != "abort") send_parts(split.feed("", true));
                if (g.stop != "abort") {
                    std::string fin = finish(g.stop);
                    if (!tools.empty()) {
                        const agent::Parsed pc = parse_calls(g.full, tools);
                        if (!pc.calls.empty()) {
                            json calls = openai_calls(pc.calls);
                            for (size_t i = 0; i < calls.size(); ++i) calls[i]["index"] = (int)i;
                            chunk({{"tool_calls", calls}}, nullptr);
                            fin = "tool_calls";
                        }
                    }
                    if (!note.empty() && fin != "tool_calls" && chunk({{"content", note}}, nullptr)) told_note(note_key);
                    chunk(json::object(), fin);
                    if (usage_in_stream)
                        send({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id},
                              {"choices", json::array()},
                              {"usage", {{"prompt_tokens", g.n_prompt}, {"completion_tokens", g.n_gen}, {"total_tokens", g.n_prompt + g.n_gen}}}});
                }
            } catch (const std::exception& e) {
                send({{"error", {{"message", e.what()}, {"type", "server_error"}}}});
            }
            out.push("data: [DONE]\n\n");
            out.finish();
            sink.done();
            return true;
        });
    });

    // ---------------- Anthropic's Messages API and OpenAI's Responses API ----------------
    // The same chat as /v1/chat/completions, asked for and answered in two other formats (see api_compat.h), so
    // Claude Code and Codex-style agents can use the loaded model. The model named in the request is ignored (these
    // apps send names such as "claude-sonnet-4-5"): the loaded model answers.
    auto compat_chat = [&](const httplib::Request& req, httplib::Response& res, bool anthropic) {
        auto fail = [&, anthropic](int status, const std::string& msg, const char* type) {
            if (!anthropic) return oai_error(res, status, msg, type);
            res.status = status;
            res.set_content(dump({{"type", "error"}, {"error", {{"type", type}, {"message", msg}}}}), "application/json; charset=utf-8");
        };
        compat::Request rq = anthropic ? compat::from_anthropic(req.body) : compat::from_responses(req.body);
        if (!rq.error.empty()) return fail(400, rq.error, "invalid_request_error");
        name_source(req, false);
        auto lock = std::make_shared<Hold>();
        if (!line.enter_reply(mu, *lock, std::function<std::atomic<int>*()>(reply_slots), req.is_connection_closed))
            return fail(503, "busy: waited too long for earlier replies to finish", anthropic ? "overloaded_error" : "server_error");
        if (!eng.model && idle_out) { std::string err; if (!bring_back(err)) return fail(500, err, anthropic ? "api_error" : "server_error"); }
        if (!eng.model) return fail(400, "no model is loaded: load one in tierlm first", "invalid_request_error");
        const json body = json::parse(req.body, nullptr, false);
        Sampling sp = model_sampling();                               // (as for /v1/chat/completions)
        sp.temperature = body.value("temperature", sp.temperature);
        sp.top_p = body.value("top_p", sp.top_p);
        sp.top_k = body.value("top_k", sp.top_k);
        json messages = normalize_messages(rq.messages);
        const agent::ojson tools = rq.tools;
        const std::string model_id = loaded_id();
        const long long created = (long long)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        static std::atomic<unsigned> counter{0};
        const std::string uid = std::to_string(created) + std::to_string(++counter);
        {
            std::string unused;                                           // (the window's note; these apps aren't told in replies)
            overhead_note(messages, tools, req.remote_addr, unused);
        }
        if (api_fit() && eng.model) {                                 // (as for /v1/chat/completions)
            const int ctx = eng.slots.empty() ? eng.model->max_ctx() : eng.ctx_per;
            const int reserve = rq.max_tokens > 0 ? std::min(rq.max_tokens, ctx / 2) : std::max(256, ctx / 8);
            if (prompt_tokens(messages, tools) > ctx - reserve) {
                const std::string what = fit_messages(messages, tools, std::min(ctx * 6 / 10, ctx - reserve));
                if (!what.empty()) std::fprintf(stderr, "api: the conversation was longer than the context: %s\n", what.c_str());
            }
        }
        // The finished reply in the parts both formats are made of.
        struct Parts { std::string thinking, text; json calls = json::array(); bool cut = false; size_t n_in = 0, n_out = 0; };
        auto parts_of = [&, tools](const Gen& g) {
            Parts p;
            const agent::Parsed pc = tools.empty() ? agent::Parsed{g.text, json::array()} : parse_calls(g.full, tools);
            const auto [reasoning, answer] = agent::split_thinking(pc.calls.empty() ? g.text : pc.content);
            p.thinking = reasoning; p.text = answer; p.calls = pc.calls;
            p.cut = g.stop == "length" || g.stop == "context";
            p.n_in = g.n_prompt; p.n_out = g.n_gen;
            return p;
        };
        auto call_args = [](const json& c) { return c.value("arguments_json", dump(c["arguments"])); };

        // ---- Anthropic: a message made of content blocks ----
        auto a_message = [=](const Parts& p) {
            json content = json::array();
            if (!p.thinking.empty()) content.push_back({{"type", "thinking"}, {"thinking", p.thinking}, {"signature", ""}});
            if (!p.text.empty() || p.calls.empty()) content.push_back({{"type", "text"}, {"text", p.text}});
            for (size_t i = 0; i < p.calls.size(); ++i)
                content.push_back({{"type", "tool_use"}, {"id", "toolu_" + uid + "_" + std::to_string(i)}, {"name", p.calls[i]["name"]}, {"input", p.calls[i]["arguments"]}});
            return json{{"id", "msg_" + uid}, {"type", "message"}, {"role", "assistant"}, {"model", model_id}, {"content", content},
                        {"stop_reason", !p.calls.empty() ? "tool_use" : p.cut ? "max_tokens" : "end_turn"}, {"stop_sequence", nullptr},
                        {"usage", {{"input_tokens", p.n_in}, {"output_tokens", p.n_out}}}};
        };
        // ---- Responses: a response made of output items ----
        auto r_items = [=](const Parts& p) {
            json out = json::array();
            if (!p.thinking.empty())
                out.push_back({{"id", "rs_" + uid}, {"type", "reasoning"}, {"summary", json::array()},
                               {"content", json::array({{{"type", "reasoning_text"}, {"text", p.thinking}}})}});
            if (!p.text.empty() || p.calls.empty())
                out.push_back({{"id", "msg_" + uid}, {"type", "message"}, {"status", "completed"}, {"role", "assistant"},
                               {"content", json::array({{{"type", "output_text"}, {"text", p.text}, {"annotations", json::array()}}})}});
            for (size_t i = 0; i < p.calls.size(); ++i)
                out.push_back({{"id", "fc_" + uid + "_" + std::to_string(i)}, {"type", "function_call"}, {"status", "completed"},
                               {"call_id", "call_" + uid + "_" + std::to_string(i)}, {"name", p.calls[i]["name"]}, {"arguments", p.calls[i].value("arguments_json", dump(p.calls[i]["arguments"]))}});
            return out;
        };
        auto r_response = [=](const char* status, const json& output, const Parts* p) {
            json r = {{"id", "resp_" + uid}, {"object", "response"}, {"created_at", created}, {"status", status}, {"model", model_id},
                      {"output", output}, {"error", nullptr}, {"incomplete_details", nullptr}, {"parallel_tool_calls", true}, {"store", false},
                      {"instructions", body.contains("instructions") ? body["instructions"] : json(nullptr)},
                      {"tools", body.contains("tools") ? body["tools"] : json::array()},
                      {"tool_choice", body.contains("tool_choice") ? body["tool_choice"] : json("auto")},
                      {"temperature", sp.temperature}, {"top_p", sp.top_p}, {"usage", nullptr}};
            if (p) {
                r["usage"] = {{"input_tokens", p->n_in}, {"output_tokens", p->n_out}, {"total_tokens", p->n_in + p->n_out}};
                r["output_text"] = p->text;
                if (p->cut) r["incomplete_details"] = {{"reason", "max_output_tokens"}};
            }
            return r;
        };

        if (!rq.stream) {
            try {
                tl_image_tokens = 0;
                take_think(rq.think);
                const Parts p = parts_of(generate(messages, sp, rq.max_tokens, rq.stops, nullptr, nullptr, tools));
                res.set_content(dump(anthropic ? a_message(p) : r_response(p.cut ? "incomplete" : "completed", r_items(p), &p)), "application/json; charset=utf-8");
            } catch (const std::exception& e) { fail(500, e.what(), anthropic ? "api_error" : "server_error"); }
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&, anthropic, rq, messages, tools, sp, uid, model_id, parts_of, call_args, a_message, r_items, r_response, lock]
                                                              (size_t, httplib::DataSink& sink) {
            int seq = 0;
            AsyncSink out(sink);                                         // (written from a thread of its own: see AsyncSink)
            auto send = [&](const char* event, json j) {                 // "event: name" then the data, as both APIs stream
                if (anthropic) j["type"] = event; else { j["type"] = event; j["sequence_number"] = seq++; }
                return out.push(std::string("event: ") + event + "\ndata: " + dump(j) + "\n\n");
            };
            // The block (Anthropic) or item (Responses) being streamed: "" none, "thinking" or "text".
            std::string open, open_text;
            int index = -1;
            auto close = [&] {
                if (open.empty()) return true;
                bool ok;
                if (anthropic) ok = send("content_block_stop", {{"index", index}});
                else if (open == "thinking") {
                    const std::string id = "rs_" + uid;
                    ok = send("response.reasoning_text.done", {{"item_id", id}, {"output_index", index}, {"content_index", 0}, {"text", open_text}}) &&
                         send("response.content_part.done", {{"item_id", id}, {"output_index", index}, {"content_index", 0}, {"part", {{"type", "reasoning_text"}, {"text", open_text}}}}) &&
                         send("response.output_item.done", {{"output_index", index}, {"item", {{"id", id}, {"type", "reasoning"}, {"summary", json::array()},
                                                            {"content", json::array({{{"type", "reasoning_text"}, {"text", open_text}}})}}}});
                } else {
                    const std::string id = "msg_" + uid;
                    const json part = {{"type", "output_text"}, {"text", open_text}, {"annotations", json::array()}};
                    ok = send("response.output_text.done", {{"item_id", id}, {"output_index", index}, {"content_index", 0}, {"text", open_text}}) &&
                         send("response.content_part.done", {{"item_id", id}, {"output_index", index}, {"content_index", 0}, {"part", part}}) &&
                         send("response.output_item.done", {{"output_index", index}, {"item", {{"id", id}, {"type", "message"}, {"status", "completed"},
                                                            {"role", "assistant"}, {"content", json::array({part})}}}});
                }
                open.clear(); open_text.clear();
                return ok;
            };
            auto piece = [&](const std::string& kind, const std::string& delta, bool even_empty = false) {
                if (delta.empty() && !even_empty) return true;
                if (open != kind) {
                    if (!close()) return false;
                    open = kind; ++index;
                    bool ok;
                    if (anthropic)
                        ok = send("content_block_start", {{"index", index}, {"content_block", kind == "thinking" ? json{{"type", "thinking"}, {"thinking", ""}}
                                                                                                                  : json{{"type", "text"}, {"text", ""}}}});
                    else if (kind == "thinking")
                        ok = send("response.output_item.added", {{"output_index", index}, {"item", {{"id", "rs_" + uid}, {"type", "reasoning"}, {"summary", json::array()}, {"content", json::array()}}}}) &&
                             send("response.content_part.added", {{"item_id", "rs_" + uid}, {"output_index", index}, {"content_index", 0}, {"part", {{"type", "reasoning_text"}, {"text", ""}}}});
                    else
                        ok = send("response.output_item.added", {{"output_index", index}, {"item", {{"id", "msg_" + uid}, {"type", "message"}, {"status", "in_progress"},
                                                                 {"role", "assistant"}, {"content", json::array()}}}}) &&
                             send("response.content_part.added", {{"item_id", "msg_" + uid}, {"output_index", index}, {"content_index", 0},
                                                                  {"part", {{"type", "output_text"}, {"text", ""}, {"annotations", json::array()}}}});
                    if (!ok) return false;
                }
                if (delta.empty()) return true;
                open_text += delta;
                if (anthropic)
                    return send("content_block_delta", {{"index", index}, {"delta", kind == "thinking" ? json{{"type", "thinking_delta"}, {"thinking", delta}}
                                                                                                        : json{{"type", "text_delta"}, {"text", delta}}}});
                return send(kind == "thinking" ? "response.reasoning_text.delta" : "response.output_text.delta",
                            {{"item_id", (kind == "thinking" ? "rs_" : "msg_") + uid}, {"output_index", index}, {"content_index", 0}, {"delta", delta}});
            };
            try {
                if (anthropic)
                    send("message_start", {{"message", {{"id", "msg_" + uid}, {"type", "message"}, {"role", "assistant"}, {"model", model_id}, {"content", json::array()},
                                                         {"stop_reason", nullptr}, {"stop_sequence", nullptr}, {"usage", {{"input_tokens", 0}, {"output_tokens", 0}}}}}});
                else {
                    send("response.created", {{"response", r_response("in_progress", json::array(), nullptr)}});
                    send("response.in_progress", {{"response", r_response("in_progress", json::array(), nullptr)}});
                }
                agent::ThinkSplit split;
                auto feed = [&](const std::pair<std::string, std::string>& p) { return piece("thinking", p.first) && piece("text", p.second); };
                tl_image_tokens = 0;
                take_think(rq.think);
                const Gen g = generate(messages, sp, rq.max_tokens, rq.stops, nullptr,
                                       [&](const std::string& delta, double, const std::vector<int32_t>&) { return delta.empty() ? true : feed(split.feed(delta)); }, tools);
                if (g.stop != "abort") {
                    feed(split.feed("", true));
                    const Parts p = parts_of(g);
                    if (index < 0 && p.calls.empty()) piece("text", "", true);   // (nothing was written: an empty text, as in the whole reply)
                    close();
                    for (size_t i = 0; i < p.calls.size(); ++i) {       // the tool calls, whole, after the text
                        ++index;
                        const std::string args = call_args(p.calls[i]);
                        if (anthropic) {
                            send("content_block_start", {{"index", index}, {"content_block", {{"type", "tool_use"}, {"id", "toolu_" + uid + "_" + std::to_string(i)},
                                                                                             {"name", p.calls[i]["name"]}, {"input", json::object()}}}});
                            send("content_block_delta", {{"index", index}, {"delta", {{"type", "input_json_delta"}, {"partial_json", args}}}});
                            send("content_block_stop", {{"index", index}});
                        } else {
                            const std::string id = "fc_" + uid + "_" + std::to_string(i);
                            json item = {{"id", id}, {"type", "function_call"}, {"status", "in_progress"}, {"call_id", "call_" + uid + "_" + std::to_string(i)},
                                         {"name", p.calls[i]["name"]}, {"arguments", ""}};
                            send("response.output_item.added", {{"output_index", index}, {"item", item}});
                            send("response.function_call_arguments.delta", {{"item_id", id}, {"output_index", index}, {"delta", args}});
                            send("response.function_call_arguments.done", {{"item_id", id}, {"output_index", index}, {"arguments", args}});
                            item["status"] = "completed"; item["arguments"] = args;
                            send("response.output_item.done", {{"output_index", index}, {"item", item}});
                        }
                    }
                    if (anthropic) {
                        send("message_delta", {{"delta", {{"stop_reason", !p.calls.empty() ? "tool_use" : p.cut ? "max_tokens" : "end_turn"}, {"stop_sequence", nullptr}}},
                                               {"usage", {{"input_tokens", p.n_in}, {"output_tokens", p.n_out}}}});
                        send("message_stop", json::object());
                    } else send(p.cut ? "response.incomplete" : "response.completed", {{"response", r_response(p.cut ? "incomplete" : "completed", r_items(p), &p)}});
                }
            } catch (const std::exception& e) {
                if (anthropic) send("error", {{"error", {{"type", "api_error"}, {"message", e.what()}}}});
                else send("error", {{"code", nullptr}, {"message", e.what()}, {"param", nullptr}});
            }
            out.finish();
            sink.done();
            return true;
        });
    };
    svr.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) { compat_chat(req, res, true); });
    svr.Post("/v1/responses", [&](const httplib::Request& req, httplib::Response& res) { compat_chat(req, res, false); });
    // Anthropic's token count for a request ({"input_tokens": n}): what the prompt would be, with its tools.
    svr.Post("/v1/messages/count_tokens", [&](const httplib::Request& req, httplib::Response& res) {
        const compat::Request rq = compat::from_anthropic(req.body);
        if (!rq.error.empty()) { res.status = 400; return res.set_content(dump({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", rq.error}}}}), "application/json; charset=utf-8"); }
        std::shared_lock<std::shared_timed_mutex> lk(mu, std::try_to_lock);
        int n = 0;
        if (lk.owns_lock() && eng.model) n = prompt_tokens(normalize_messages(rq.messages), rq.tools);
        else n = (int)(req.body.size() / 4);                             // (busy with a reply: an estimate, 4 bytes a token)
        res.set_content(dump({{"input_tokens", n}}), "application/json; charset=utf-8");
    });

    // ---------------- network access and API key ----------------
    // By default tierlm only answers this computer. "Allow other devices" (saved in the settings) listens on the
    // network too, for phones, other PCs, or Open WebUI in Docker. An API key, if set, is then required by
    // everything that isn't plainly this computer, and by every /v1 request, so a tunnel (needed by Cursor)
    // can't open tierlm to the internet. --host and --api-key on the command line override the saved values.
    std::atomic<bool> allow_network{sflag("allow_network")};
    std::string api_key = a.api_key_given ? a.api_key : sget("api_key");
    std::mutex net_mu;                   // guards api_key
    std::atomic<bool> relisten{false};
    auto bind_host = [&]() { return a.host_given ? a.host : (allow_network ? std::string("0.0.0.0") : std::string("127.0.0.1")); };

    // The page asks /api/info what it may show: from another device it says so ("remote"), and the model's
    // location on the disk is left out (its file name is enough there).
    svr.set_post_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
        if (req.path != "/api/info" || is_local(req) || res.status != 200) return;
        json j = json::parse(res.body, nullptr, false);
        if (!j.is_object()) return;
        j["remote"] = true;
        for (const char* k : {"path", "vision_file", "ssd_file"})
            if (j.contains(k) && j[k].is_string()) j[k] = fs::u8path(j[k].get<std::string>()).filename().u8string();
        res.set_content(dump(j), "application/json; charset=utf-8");
    });

    svr.set_pre_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
        tl_src = 0;                                                   // (no reply source until a route names one)
        const bool local = is_local(req);
        if (!local && !allow_network && !a.host_given) {
            oai_error(res, 403, "tierlm only accepts connections from this computer: turn on \"Allow other devices\" in tierlm's settings",
                      "permission_error");
            return httplib::Server::HandlerResponse::Handled;
        }
        // Other devices use the model (chat, the API) but don't run the computer: loading or unloading models,
        // settings, the tuner and the benchmark, the models folder, the embedding model and the console are for
        // the computer running tierlm only (the workspace, saved chats and network settings check this themselves).
        // Refused here, so a script can't do what the page doesn't offer either.
        if (!local && remote_refused(req)) {
            oai_error(res, 403, "settings can only be changed on the computer running tierlm", "permission_error");
            return httplib::Server::HandlerResponse::Handled;
        }
        // A web page open in a browser on this computer can send requests here too, and the browser counts as this
        // computer. So for everything under /api and /v1:
        //  - a request a browser marks as coming from another site is refused (Sec-Fetch-Site, sent by current
        //    browsers on every request, and Origin, sent on every cross-site POST): tierlm's own page is the only
        //    web page that may call it. Programs (curl, Python, apps) send neither header. Browser extensions that
        //    talk to local models (their Origin isn't http) may use the model's API (/v1, /api/v0), not the rest.
        //  - tierlm's own API (/api, the settings) answers this computer only under this computer's names, so a
        //    site that points its own name at 127.0.0.1 (DNS rebinding) isn't taken for tierlm's page.
        {
            const bool v1 = req.path.compare(0, 4, "/v1/") == 0 || req.path.compare(0, 8, "/api/v0/") == 0;
            const bool own = req.path.compare(0, 5, "/api/") == 0 && !v1;
            if (v1 || own) {
                const std::string host = req.get_header_value("Host"), port = std::to_string(a.port);
                auto loop_name = [&](const std::string& h) {
                    for (const char* n : {"127.0.0.1", "localhost", "[::1]"})
                        if (h == std::string(n) + ":" + port || (a.port == 80 && h == n)) return true;
                    return false;
                };
                std::string why;
                if (req.get_header_value("Sec-Fetch-Site") == "cross-site") why = "another website";
                if (why.empty() && req.has_header("Origin")) {
                    const std::string o = req.get_header_value("Origin");
                    const bool web = o.compare(0, 7, "http://") == 0 || o.compare(0, 8, "https://") == 0 || o == "null";
                    if (web ? o != "http://" + host : own) why = "another page (" + o + ")";
                }
                if (why.empty() && own && local && !loop_name(host)) why = "a name that isn't this computer's (" + host + ")";
                if (!why.empty()) {
                    oai_error(res, 403, "refused: this request came from " + why + ", not from tierlm's own page", "permission_error");
                    return httplib::Server::HandlerResponse::Handled;
                }
            }
        }
        std::string key;
        { std::lock_guard<std::mutex> lk(net_mu); key = api_key; }
        const bool is_api = req.path.compare(0, 4, "/v1/") == 0 || req.path.compare(0, 5, "/api/") == 0;
        // (/v1 itself only says that tierlm is running: no key needed, nothing about the model)
        const bool status = req.path == "/v1" || req.path == "/v1/";
        const bool needs_key = !key.empty() && is_api && !status && (!local || req.path.compare(0, 4, "/v1/") == 0 || req.path.compare(0, 8, "/api/v0/") == 0);
        if (needs_key) {
            std::string auth = req.get_header_value("Authorization");
            std::string given = auth.compare(0, 7, "Bearer ") == 0 ? auth.substr(7) : req.get_header_value("X-Api-Key");
            if (!same_secret(given, key)) {
                res.set_header("WWW-Authenticate", "Bearer");
                oai_error(res, 401, "missing or wrong API key (send it as \"Authorization: Bearer <key>\")",
                          "authentication_error", "invalid_api_key");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    // The API's own address, opened in a browser (to check a front end's setting, or that another device can reach
    // tierlm): a page saying tierlm is running and what to put in the app. Programs get the same as JSON. Nothing
    // about the model or the computer: with an API key set, this is the one thing that answers without it.
    auto api_status = [&](const httplib::Request& req, httplib::Response& res) {
        bool key_set;
        { std::lock_guard<std::mutex> lk(net_mu); key_set = !api_key.empty(); }
        std::string host = req.get_header_value("Host");
        if (host.empty() || host.find_first_of("<>\"'& ") != std::string::npos) host = "127.0.0.1:" + std::to_string(a.port);
        const std::string base = "http://" + host + "/v1";
        if (req.get_header_value("Accept").find("text/html") == std::string::npos) {
            res.set_content(dump({{"object", "status"}, {"running", true}, {"name", "tierlm"}, {"version", TIERLM_VERSION},
                                  {"api_key_required", key_set}, {"base_url", base}}), "application/json; charset=utf-8");
            return;
        }
        const std::string page = std::string(
            "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<title>tierlm is running</title><style>"
            "body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0d1117;color:#e6edf3;font:16px/1.5 system-ui,sans-serif}"
            "main{max-width:34rem;padding:2rem 1.25rem}h1{font-size:1.6rem;margin:0 0 .5rem}h1 span{color:#2bb39a}"
            "code{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:.15rem .4rem;font-size:.95em}"
            "p{color:#9da7b3}ul{color:#9da7b3;padding-left:1.2rem}</style></head><body><main>"
            "<h1><span>&#9679;</span> tierlm is running</h1>"
            "<p>This is its OpenAI-compatible API. In your app (Open WebUI, SillyTavern, a coding agent...) set the base URL to</p>"
            "<p><code>") + base + "</code></p>" +
            (key_set ? "<p>An API key is set: the app has to send it too.</p>" : "<p>No API key is needed.</p>") +
            (a.no_web ? "<p>There's no chat page here: tierlm was started with <code>--no-web</code>.</p>" : "") +
            "<ul><li><code>/v1/chat/completions</code> OpenAI chat</li><li><code>/v1/messages</code> Anthropic Messages</li>"
            "<li><code>/v1/responses</code> OpenAI Responses</li><li><code>/v1/models</code> the loaded model</li></ul>"
            "<p>tierlm " TIERLM_VERSION "</p></main></body></html>";
        res.set_content(page, "text/html; charset=utf-8");
    };
    svr.Get("/v1", api_status);
    svr.Get("/v1/", api_status);

    auto network_info = [&](bool show_key) {
        std::string key;
        { std::lock_guard<std::mutex> lk(net_mu); key = api_key; }
        const std::string lan = lan_address();
        json urls = json::array();
        urls.push_back({{"label", "This computer"}, {"url", "http://127.0.0.1:" + std::to_string(a.port) + "/v1"}});
        if (!lan.empty()) urls.push_back({{"label", "Other devices on your network"}, {"url", "http://" + lan + ":" + std::to_string(a.port) + "/v1"}});
        json j = {{"allow_network", (bool)allow_network}, {"listening_on", bind_host()}, {"port", a.port}, {"lan_address", lan},
                  {"api_key_set", !key.empty()}, {"urls", urls}, {"fixed_by_command_line", a.host_given || a.api_key_given},
                  {"api_trim_oldest", api_fit()}, {"api_keep_thinking", api_keep()},
                  {"api_tools_notice", [&] { std::lock_guard<std::recursive_mutex> sl(settings_mu); return settings.value("api_tools_notice", true); }()}};
        if (show_key) j["api_key"] = key;
        return j;
    };
    svr.Get("/api/network", [&](const httplib::Request& req, httplib::Response& res) {
        res.set_content(dump(network_info(is_local(req))), "application/json; charset=utf-8");   // the key itself only to this computer
    });
    // Change network access or the API key. Only from this computer: someone on the network mustn't be able to
    // open it wider or change the key.
    svr.Post("/api/network", [&](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) { oai_error(res, 403, "network settings can only be changed on the computer running tierlm", "permission_error"); return; }
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded()) { oai_error(res, 400, "bad request"); return; }
        const std::string before = bind_host();
        std::lock_guard<std::recursive_mutex> sl(settings_mu);
        if (body.contains("allow_network")) { allow_network = body.value("allow_network", false); settings["allow_network"] = (bool)allow_network; }
        if (body.contains("api_trim_oldest")) settings["api_trim_oldest"] = body.value("api_trim_oldest", true);
        if (body.contains("api_keep_thinking")) settings["api_keep_thinking"] = body.value("api_keep_thinking", false);
            if (body.contains("api_tools_notice")) settings["api_tools_notice"] = body.value("api_tools_notice", true);
        if (body.contains("api_key") && !a.api_key_given) {
            std::string k = body["api_key"].is_string() ? body["api_key"].get<std::string>() : std::string();
            if (k == "generate") k = random_key();
            { std::lock_guard<std::mutex> lk(net_mu); api_key = k; }
            settings["api_key"] = k;
        }
        write_settings(a.settings, settings);
        // Listen on the new address: stop the listener a moment after this reply is sent; main() starts it again.
        if (bind_host() != before) {
            relisten = true;
            // (0.9.11: not while a model loads or a reply is written: the restart closed their connections, and a
            // load that finished as the switch changed left the page on the setup screen. It waits for them.)
            std::thread([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                std::unique_lock<std::shared_timed_mutex> lk(mu, std::defer_lock);
                for (int i = 0; i < 3600 * 5 && !lk.try_lock_for(std::chrono::milliseconds(200)); ++i) {}
                svr.stop();
            }).detach();
        }
        res.set_content(dump(network_info(true)), "application/json; charset=utf-8");
    });

    // ---------------- the workspace (tierlm's own chat page only) ----------------
    // A folder the model can read and, with the user's approval of each change, write. Only for the page on the
    // computer running tierlm: the request must come from this computer (not through a tunnel), be addressed to
    // 127.0.0.1 / localhost (so another website that points its own name at 127.0.0.1 can't use it), come from
    // tierlm's own page if a browser says where from (Origin), and carry a header other websites can't send
    // without asking first (X-Tierlm-Workspace).
    auto ws_check = [&](const httplib::Request& req, bool need_header) -> std::string {
        if (!is_local(req)) return "the workspace can only be used on the computer running tierlm";
        const std::string port = std::to_string(a.port), host = req.get_header_value("Host");
        if (host != "127.0.0.1:" + port && host != "localhost:" + port && host != "[::1]:" + port)
            return "the workspace can only be used from http://127.0.0.1:" + port;
        if (req.has_header("Origin")) {
            const std::string o = req.get_header_value("Origin");
            if (o != "http://127.0.0.1:" + port && o != "http://localhost:" + port && o != "http://[::1]:" + port)
                return "the workspace can only be used from tierlm's own page";
        }
        if (need_header && req.get_header_value("X-Tierlm-Workspace") != "1") return "missing X-Tierlm-Workspace header";
        return "";
    };
    auto ws_info = [&](const httplib::Request& req) {
        const std::string folder = sget("workspace_folder");
        std::error_code ec;
        const bool here = ws_check(req, false).empty();         // (another device isn't told which folder, or whether it exists)
        return json{{"available", here}, {"folder", here ? folder : std::string()},
                    {"exists", here && !folder.empty() && fs::is_directory(fs::u8path(folder), ec)},
                    {"picker", (bool)
#ifdef _WIN32
                                true
#else
                                false
#endif
                    }};
    };
    svr.Get("/api/workspace", [&](const httplib::Request& req, httplib::Response& res) {
        res.set_content(dump(ws_info(req)), "application/json; charset=utf-8");
    });
    svr.Post("/api/workspace", [&](const httplib::Request& req, httplib::Response& res) {    // {"folder": "C:\\code\\project"}
        if (const std::string why = ws_check(req, true); !why.empty()) return oai_error(res, 403, why, "permission_error");
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded()) return oai_error(res, 400, "bad request");
        std::string folder = agent::trim(body.value("folder", std::string()));
        std::error_code ec;
        if (!folder.empty()) {
            const fs::path p = fs::weakly_canonical(fs::u8path(folder), ec);
            if (ec || !fs::is_directory(p, ec)) return oai_error(res, 400, "not a folder: " + folder);
            folder = p.u8string();
        }
        std::lock_guard<std::recursive_mutex> sl(settings_mu);
        settings["workspace_folder"] = folder;
        write_settings(a.settings, settings);
        std::fprintf(stderr, "workspace: %s\n", folder.empty() ? "none" : folder.c_str());
        res.set_content(dump(ws_info(req)), "application/json; charset=utf-8");
    });
    svr.Post("/api/workspace/pick", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, true); !why.empty()) return oai_error(res, 403, why, "permission_error");
#ifdef _WIN32
        bool cancelled = true;
        const std::string f = pick_folder_windows(sget("workspace_folder"), cancelled);
        res.set_content(dump({{"cancelled", cancelled}, {"folder", f}}), "application/json; charset=utf-8");
#else
        oai_error(res, 501, "type the folder path instead (the picker is Windows only)");
#endif
    });
    // Runs a tool the model asked for: {"name", "arguments": {...}, "apply": false, "hash": ""}. A change (write_file,
    // edit_file) comes back as a diff unless apply is true. Failures come back as {"error"}: the page passes them to
    // the model, which can try again.
    // The page's Stop while a command runs: it is stopped (with everything it started), as at its time limit.
    svr.Post("/api/workspace/cancel", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, true); !why.empty()) return oai_error(res, 403, why, "permission_error");
        ++workspace::cancel_epoch();
        res.set_content("{\"ok\":true}", "application/json; charset=utf-8");
    });
    // The command running now, for the page while it waits: what it is, its time so far against its limit, and the
    // end of its output so far.
    svr.Get("/api/workspace/running", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, false); !why.empty()) return oai_error(res, 403, why, "permission_error");
        auto& l = workspace::live_command();
        json j;
        {
            std::lock_guard<std::mutex> lk(l.m);
            j = {{"running", l.on}};
            if (l.on) {
                std::string t;                                    // (Windows' line ends as plain ones)
                for (size_t i = 0; i < l.tail.size(); ++i) if (!(l.tail[i] == '\r' && i + 1 < l.tail.size() && l.tail[i + 1] == '\n')) t += l.tail[i];
                j["command"] = l.cmd; j["limit"] = l.limit; j["tail"] = t;
                j["secs"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - l.t0).count();
            }
        }
        res.set_content(dump(j), "application/json; charset=utf-8");
    });
    svr.Post("/api/workspace/tool", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, true); !why.empty()) return oai_error(res, 403, why, "permission_error");
        json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded()) return oai_error(res, 400, "bad request");
        const std::string folder = sget("workspace_folder");
        try {
            if (folder.empty()) throw workspace::Error("no workspace folder is chosen");
            json args = body.contains("arguments") ? body["arguments"] : json::object();
            if (args.is_string()) args = json::parse(args.get<std::string>(), nullptr, false);
            if (!args.is_object()) throw workspace::Error("the tool's arguments are not a JSON object");
            const std::string name = body.value("name", std::string());
            json r = workspace::run(fs::u8path(folder), name, args, body.value("apply", false), body.value("hash", std::string()),
                                    body.value("sandbox", true));                // (the page's "Keep commands in the workspace")
            if (r.contains("result") && (body.value("apply", false) || !workspace::changes_files(name)))
                std::fprintf(stderr, "workspace: %s %s\n", name.c_str(), workspace::arg_str(args, "path").c_str());
            res.set_content(dump(r), "application/json; charset=utf-8");
        } catch (const std::exception& e) {
            res.set_content(dump({{"error", e.what()}}), "application/json; charset=utf-8");
        }
    });

    // ---------------- Embeddings ----------------
    // GET /api/embed: the loaded embedding model. POST /api/embed/load {"model": id}, POST /api/embed/unload.
    // The choice is saved, and the model loads again when tierlm starts.
    auto save_embed_choice = [&](const std::string& id) {
        std::lock_guard<std::recursive_mutex> sl(settings_mu);
        if (id.empty()) settings.erase("embed_model"); else settings["embed_model"] = id;
        write_settings(a.settings, settings);
    };
    // A workspace file as it is, for the page's preview: text, or an image. ?path=src/main.cpp
    svr.Get("/api/workspace/file", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, false); !why.empty()) return oai_error(res, 403, why, "permission_error");
        const std::string folder = sget("workspace_folder"), rel = req.get_param_value("path");
        try {
            if (folder.empty()) throw workspace::Error("no workspace folder is chosen");
            const fs::path p = workspace::inside(fs::u8path(folder), rel);
            std::string ext = p.extension().u8string();
            for (auto& ch : ext) ch = (char)std::tolower((unsigned char)ch);
            static const std::map<std::string, std::string> images = {{".png", "image/png"}, {".jpg", "image/jpeg"}, {".jpeg", "image/jpeg"},
                {".gif", "image/gif"}, {".webp", "image/webp"}, {".bmp", "image/bmp"}, {".svg", "image/svg+xml"}};
            if (auto it = images.find(ext); it != images.end()) {
                std::error_code ec;
                if (!fs::is_regular_file(p, ec) || fs::file_size(p, ec) > 32u * 1048576) throw workspace::Error(rel + " is missing or larger than 32 MB");
                res.set_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'");   // (an SVG can hold scripts)
                return res.set_content(workspace::slurp(p, 32u * 1048576), it->second);
            }
            res.set_content(workspace::read_text(p, rel), "text/plain; charset=utf-8");
        } catch (const std::exception& e) { oai_error(res, 404, e.what()); }
    });

    // ---------------- saved chats, as files (tierlm's own page on this computer only) ----------------
    // Same checks as the workspace: these are your conversations. From another device the page keeps its chats in
    // that browser instead.
    svr.Get("/api/chats", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, false); !why.empty()) return oai_error(res, 403, why, "permission_error");
        res.set_content(dump({{"folder", chats_dir.u8string()}, {"chats", chats::list(chats_dir)}}), "application/json; charset=utf-8");
    });
    svr.Get(R"(/api/chats/([A-Za-z0-9]+))", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, false); !why.empty()) return oai_error(res, 403, why, "permission_error");
        try { res.set_content(dump(chats::load(chats_dir, req.matches[1])), "application/json; charset=utf-8"); }
        catch (const std::exception& e) { oai_error(res, 404, e.what()); }
    });
    svr.Post(R"(/api/chats/([A-Za-z0-9]+))", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, true); !why.empty()) return oai_error(res, 403, why, "permission_error");
        json c = json::parse(req.body, nullptr, false);
        if (!c.is_object()) return oai_error(res, 400, "expected a chat object");
        try {
            // (links to workspace files: the chat's own folder, else the one chosen now)
            const std::string wsf = c.is_object() && c.contains("workspace") && c["workspace"].is_string() ? c["workspace"].get<std::string>()
                                                                                                            : sget("workspace_folder");
            const fs::path f = chats::save(chats_dir, req.matches[1], c, wsf);
            res.set_content(dump({{"ok", true}, {"folder", f.filename().u8string()}}), "application/json; charset=utf-8");
        } catch (const std::exception& e) { oai_error(res, 500, e.what()); }
    });
    svr.Delete(R"(/api/chats/([A-Za-z0-9]+))", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, true); !why.empty()) return oai_error(res, 403, why, "permission_error");
        try { chats::remove(chats_dir, req.matches[1]); res.set_content("{\"ok\":true}", "application/json; charset=utf-8"); }
        catch (const std::exception& e) { oai_error(res, 500, e.what()); }
    });
    // An attached file, kept with the chat (so its link in chat.md works): {"name": "notes.txt", "text": "..."}.
    svr.Post(R"(/api/chats/([A-Za-z0-9]+)/files)", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, true); !why.empty()) return oai_error(res, 403, why, "permission_error");
        json b = json::parse(req.body, nullptr, false);
        if (!b.is_object() || !b.contains("name") || !b["text"].is_string()) return oai_error(res, 400, "expected {\"name\", \"text\"}");
        try { chats::put_file(chats_dir, req.matches[1], b.value("name", std::string()), b["text"].get<std::string>()); res.set_content("{\"ok\":true}", "application/json; charset=utf-8"); }
        catch (const std::exception& e) { oai_error(res, 500, e.what()); }
    });
    svr.Get(R"(/api/chats/([A-Za-z0-9]+)/files/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, false); !why.empty()) return oai_error(res, 403, why, "permission_error");
        bool found = false;
        const std::string data = chats::get_file(chats_dir, req.matches[1], std::string(req.matches[2]), found);
        if (!found) return oai_error(res, 404, "no such file");
        res.set_header("Content-Disposition", "inline");
        res.set_content(data, "text/plain; charset=utf-8");
    });
    // Opens the chats folder (or one chat's folder) in Explorer, on this computer.
    svr.Post("/api/chats-folder", [&](const httplib::Request& req, httplib::Response& res) {
        if (const std::string why = ws_check(req, true); !why.empty()) return oai_error(res, 403, why, "permission_error");
        json b = json::parse(req.body.empty() ? "{}" : req.body, nullptr, false);
        fs::path p = chats_dir;
        if (b.is_object() && b.contains("id")) { const fs::path f = chats::folder_of(chats_dir, b.value("id", std::string())); if (!f.empty()) p = f; }
        std::error_code ec;
        fs::create_directories(p, ec);
#ifdef _WIN32
        ShellExecuteW(nullptr, L"open", p.wstring().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        res.set_content(dump({{"opened", true}, {"folder", p.u8string()}}), "application/json; charset=utf-8");
#else
        res.set_content(dump({{"opened", false}, {"folder", p.u8string()}}), "application/json; charset=utf-8");
#endif
    });

    svr.Get("/api/embed", [&](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lk(emb.mu);
        res.set_content(dump(embed_info()), "application/json; charset=utf-8");
    });
    svr.Post("/api/embed/load", [&](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        const std::string id = body.is_object() ? body.value("model", std::string()) : std::string();
        auto file = model_file(id);
        if (file.empty()) { res.status = 400; res.set_content(dump({{"error", "model not found in the models folder"}}), "application/json; charset=utf-8"); return; }
        const json d = describe_model(file.u8string());
        if (!d.value("embedding", false)) {
            res.status = 400;
            res.set_content(dump({{"error", d.value("kind", std::string()) == "embedding" ? d.value("reason", std::string()) : "that is not an embedding model"}}), "application/json; charset=utf-8");
            return;
        }
        json info;
        try {
            std::lock_guard<std::mutex> lk(emb.mu);
            embed_load(file, id);
            info = embed_info();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "embedding model: %s\n", e.what());
            res.status = 500; res.set_content(dump({{"error", e.what()}}), "application/json; charset=utf-8"); return;
        }
        save_embed_choice(id);
        res.set_content(dump(info), "application/json; charset=utf-8");
    });
    // One click for an embedding model: nomic-embed-text v1.5 (Apache 2.0, about 140 MB), downloaded from Nomic's own
    // Hugging Face page into the models folder and checked (size and SHA-256, as Hugging Face states them), then
    // the page loads it. POST starts it (this computer only); GET says how it's going.
    static download::Status dl;
    static std::mutex dl_mu;
    static fs::path dl_dir;                                              // (under dl_mu) where it's going
    static const char* kNomicUrl = "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q8_0.gguf";
    static const char* kNomicFile = "nomic-embed-text-v1.5.Q8_0.gguf";
    svr.Get("/api/embed/download", [&](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lk(dl_mu);
        long long bytes = dl.bytes;
        if (dl.state == "downloading") {
            std::error_code ec;
            const auto n = fs::file_size(dl_dir / (std::string(kNomicFile) + ".part"), ec);
            if (!ec) bytes = (long long)n;
        }
        res.set_content(dump({{"state", dl.state}, {"bytes", bytes}, {"total", (long long)dl.total}, {"error", dl.error},
                              {"file", dl.file}, {"size_hint", 146 * 1000 * 1000}}), "application/json; charset=utf-8");
    });
    svr.Post("/api/embed/download", [&](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) { res.status = 403; res.set_content(dump({{"error", "only the computer running tierlm can download models"}}), "application/json; charset=utf-8"); return; }
        {
            std::lock_guard<std::mutex> lk(dl_mu);
            if (dl.running) { res.set_content(dump({{"state", dl.state}}), "application/json; charset=utf-8"); return; }
            dl.running = true; dl.state = "downloading"; dl.error.clear(); dl.file.clear(); dl.bytes = 0; dl.total = 0;
        }
        const fs::path dir = dl_root();                                  // downloads: the models folder chosen (0.9.12)
        { std::lock_guard<std::mutex> lk(dl_mu); dl_dir = dir; }
        // Already in tierlm's own models folder or the one chosen: use that one.
        {
            bool exists = false;
            std::string found;
            for (const auto& m : scan_models(exists)) {
                std::string f = m.value("file", std::string()), low = f;
                for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
                if (low.rfind("nomic-embed-text-v1.5", 0) == 0 && m.value("embedding", false)) { found = m.value("id", std::string()); break; }
            }
            if (!found.empty()) {
                std::lock_guard<std::mutex> lk(dl_mu);
                dl.running = false; dl.state = "done"; dl.file = found; dl.bytes = dl.total = 0;
                std::fprintf(stderr, "download: nomic-embed-text v1.5 is already here (%s); not downloading another copy\n", found.c_str());
                res.set_content(dump({{"state", "done"}, {"file", found}}), "application/json; charset=utf-8");
                return;
            }
        }
        const std::string url = std::getenv("TIERLM_NOMIC_URL") ? std::getenv("TIERLM_NOMIC_URL") : kNomicUrl;   // (tests)
        const std::string nomic_id = model_key((dir / kNomicFile).u8string());   // its id once saved
        std::thread([dir, url, nomic_id] {
            auto fail = [](const std::string& why) {
                std::lock_guard<std::mutex> lk(dl_mu);
                dl.state = "error"; dl.error = why; dl.running = false;
                std::fprintf(stderr, "download: %s\n", why.c_str());
            };
            std::error_code ec;
            fs::create_directories(dir, ec);
            const fs::path dest = dir / kNomicFile, part = dir / (std::string(kNomicFile) + ".part"), hdr = dir / (std::string(kNomicFile) + ".headers");
            const std::string curl = download::curl_exe();
            // 1. what the file should be: Hugging Face's first answer has its SHA-256 and size
            if (download::run({curl, "-sS", "-I", "--max-time", "30", "-o", hdr.u8string(), url}) != 0) {
                fs::remove(hdr, ec);
                return fail("couldn't reach huggingface.co (is this PC online? curl is needed: Windows 10 and 11 have it)");
            }
            std::string headers;
            { std::ifstream f(hdr, std::ios::binary); headers.assign(std::istreambuf_iterator<char>(f), {}); }
            fs::remove(hdr, ec);
            std::string sha = download::header(headers, "x-linked-etag");
            const long long size = std::atoll(download::header(headers, "x-linked-size").c_str());
            for (char& ch : sha) ch = (char)std::tolower((unsigned char)ch);
            if (sha.size() != 64 || size <= 0) return fail("Hugging Face didn't say the file's checksum; try again later");
            { std::lock_guard<std::mutex> lk(dl_mu); dl.total = size; }
            // Already here and intact: nothing to download.
            if (fs::exists(dest, ec) && (long long)fs::file_size(dest, ec) == size && download::sha256_file(dest) == sha) {
                std::lock_guard<std::mutex> lk(dl_mu);
                dl.state = "done"; dl.file = nomic_id; dl.bytes = size; dl.running = false;
                return;
            }
            // 2. the file, to a .part name
            std::fprintf(stderr, "download: %s (%.0f MB)\n", url.c_str(), size / 1e6);
            if (download::run({curl, "-sS", "-f", "-L", "--retry", "3", "-o", part.u8string(), url}) != 0) {
                fs::remove(part, ec);
                return fail("the download failed (connection lost?); try again");
            }
            // 3. checked, then given its name
            { std::lock_guard<std::mutex> lk(dl_mu); dl.state = "checking"; dl.bytes = size; }
            if ((long long)fs::file_size(part, ec) != size || download::sha256_file(part) != sha) {
                fs::remove(part, ec);
                return fail("the downloaded file didn't match Hugging Face's checksum, so it was deleted; try again");
            }
            fs::rename(part, dest, ec);
            if (ec) { fs::remove(part, ec); return fail("couldn't save " + dest.u8string() + ": " + ec.message()); }
            std::lock_guard<std::mutex> lk(dl_mu);
            dl.state = "done"; dl.file = nomic_id; dl.running = false;
            std::fprintf(stderr, "download: %s saved and checked (SHA-256 %s)\n", dest.u8string().c_str(), sha.c_str());
        }).detach();
        res.set_content(dump({{"state", "downloading"}}), "application/json; charset=utf-8");
    });
    // ---- Get models: search Hugging Face for GGUF models and download them ----
    // Everything goes through curl (as the embedding model's download), to Hugging Face's public API: no account is
    // needed for public models. Search lists GGUF repos; a repo's files are grouped into the model's quants (split
    // files together), vision files (mmproj) and draft files (mtp-); the first model file's header is read (just
    // its first megabytes) to say what it is and whether this tierlm runs it. A download goes into the models folder,
    // in <owner>/<repo>/, each file to a .part name that resumes after an interruption, checked against Hugging
    // Face's SHA-256 and size, then given its name. One download at a time. Only on the computer running tierlm.
    // TIERLM_HF_BASE (tests): another address in place of https://huggingface.co.
    static const std::string hf_base = std::getenv("TIERLM_HF_BASE") ? std::getenv("TIERLM_HF_BASE") : "https://huggingface.co";
    auto url_enc = [](const std::string& v) {
        std::string o; char b[4];
        for (unsigned char ch : v) {
            if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.' || ch == '~') o += (char)ch;
            else { std::snprintf(b, sizeof b, "%%%02X", ch); o += b; }
        }
        return o;
    };
    auto path_enc = [url_enc](const std::string& p) {             // a repo file's path, its slashes kept
        std::string o; size_t at = 0;
        while (at <= p.size()) { size_t e = p.find('/', at); if (e == std::string::npos) e = p.size(); o += (o.empty() && at == 0 ? "" : "/") + url_enc(p.substr(at, e - at)); at = e + 1; }
        return o;
    };
    auto valid_repo = [](const std::string& id) {                // owner/name, nothing that could leave the API
        if (id.empty() || id.size() > 200 || std::count(id.begin(), id.end(), '/') != 1 || id.find("..") != std::string::npos) return false;
        for (unsigned char ch : id) if (!(std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.' || ch == '/')) return false;
        return true;
    };
    // curl to a temporary file; the body (or "" with *code set on failure)
    auto hf_get = [](const std::string& url, int* code, const std::string& range = std::string()) {
        std::error_code ec;
        static std::atomic<int> seq{0};
        const fs::path tmp = fs::temp_directory_path(ec) / ("tierlm-hf-" + std::to_string(++seq) + ".tmp");
        std::vector<std::string> args = {download::curl_exe(), "-sS", "-f", "-L", "--max-time", "60", "-o", tmp.u8string()};
        if (!range.empty()) { args.push_back("-r"); args.push_back(range); }
        args.push_back(url);
        const int rc = download::run(args);
        std::string body;
        { std::ifstream f(tmp, std::ios::binary); body.assign(std::istreambuf_iterator<char>(f), {}); }
        fs::remove(tmp, ec);
        if (code) *code = rc;
        return body;
    };
    svr.Get("/api/hf/search", [&](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) return oai_error(res, 403, "only on the computer running tierlm");
        const std::string q = req.get_param_value("q");
        std::string sort = req.get_param_value("sort");
        if (sort != "likes" && sort != "lastModified" && sort != "trendingScore") sort = "downloads";
        int rc = 0;
        const std::string body = hf_get(hf_base + "/api/models?filter=gguf&limit=60&sort=" + sort + "&direction=-1" +
                                        (q.empty() ? std::string() : "&search=" + url_enc(q)), &rc);
        const json j = json::parse(body, nullptr, false);
        if (rc != 0 || !j.is_array()) return oai_error(res, 502, rc != 0 ? "couldn't reach huggingface.co (is this PC online?)" : "Hugging Face's answer wasn't understood");
        json out = json::array();
        for (const auto& m : j) {
            if (!m.is_object()) continue;
            out.push_back({{"id", m.value("id", std::string())}, {"downloads", m.value("downloads", 0LL)}, {"likes", m.value("likes", 0LL)},
                           {"updated", m.value("lastModified", m.value("createdAt", std::string()))}});
        }
        res.set_content(dump(json{{"models", out}}), "application/json; charset=utf-8");
    });
    // The quant's name in a file name: UD-Q4_K_XL, Q4_K_M, IQ4_XS, Q8_0, BF16, MXFP4...
    auto quant_of = [](const std::string& name) {
        static const std::regex re(R"(((?:UD-)?(?:I?Q\d_[A-Z0-9_]+|Q\d_\d|BF16|F16|F32|MXFP4[A-Z0-9_]*|NVFP4|TQ\d_\d)))", std::regex::icase);
        std::smatch m;
        return std::regex_search(name, m, re) ? m.str(1) : fs::u8path(name).stem().u8string();
    };
    svr.Get("/api/hf/repo", [&](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) return oai_error(res, 403, "only on the computer running tierlm");
        const std::string id = req.get_param_value("id");
        if (!valid_repo(id)) return oai_error(res, 400, "not a Hugging Face model name (owner/name)");
        int rc = 0;
        const json j = json::parse(hf_get(hf_base + "/api/models/" + id + "?blobs=true", &rc), nullptr, false);
        if (rc != 0 || !j.is_object() || !j.contains("siblings")) return oai_error(res, 502, rc != 0 ? "couldn't reach huggingface.co" : "Hugging Face didn't list that model's files");
        // group the GGUF files
        static const std::regex part_re(R"((.*)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
        std::map<std::string, json> groups;                      // key -> {kind, label, files, size}
        for (const auto& f : j["siblings"]) {
            const std::string path = f.value("rfilename", std::string());
            if (path.size() < 5 || path.compare(path.size() - 5, 5, ".gguf") != 0) continue;
            const std::string name = fs::u8path(path).filename().u8string();
            std::string lower = name; for (char& ch : lower) ch = (char)std::tolower((unsigned char)ch);
            // (an importance matrix, imatrix*.gguf, is calibration data for making quants, not a model: left out; it
            // was once listed first, as the smallest file, and its header, with no architecture, greyed the repo out)
            if (lower.rfind("imatrix", 0) == 0) continue;
            const std::string kind = lower.rfind("mmproj", 0) == 0 ? "vision" : lower.rfind("mtp-", 0) == 0 ? "draft" : "model";
            std::smatch m;
            const std::string key = std::regex_match(path, m, part_re) ? m.str(1) : path.substr(0, path.size() - 5);
            const long long size = f.contains("lfs") && f["lfs"].is_object() ? f["lfs"].value("size", f.value("size", 0LL)) : f.value("size", 0LL);
            const std::string sha = f.contains("lfs") && f["lfs"].is_object() ? f["lfs"].value("sha256", std::string()) : std::string();
            json& g = groups[kind + "\n" + key];
            if (g.is_null()) g = {{"kind", kind}, {"label", quant_of(name)}, {"files", json::array()}, {"size", 0LL}};
            g["files"].push_back({{"path", path}, {"size", size}, {"sha256", sha}});
            g["size"] = g["size"].get<long long>() + size;
        }
        json quants = json::array(), vision = json::array(), draft = json::array();
        for (auto& [k, g] : groups) {
            auto& fl = g["files"];
            std::sort(fl.begin(), fl.end(), [](const json& a, const json& b) { return a["path"].get<std::string>() < b["path"].get<std::string>(); });
            (g["kind"] == "vision" ? vision : g["kind"] == "draft" ? draft : quants).push_back(g);
        }
        std::sort(quants.begin(), quants.end(), [](const json& a, const json& b) { return a["size"].get<long long>() < b["size"].get<long long>(); });
        json out = {{"id", id}, {"quants", quants}, {"vision", vision}, {"draft", draft},
                    {"gated", j.contains("gated") && !(j["gated"].is_boolean() && !j["gated"].get<bool>())},
                    {"downloads", j.value("downloads", 0LL)}, {"likes", j.value("likes", 0LL)}};
        if (j.contains("gguf") && j["gguf"].is_object()) {
            out["arch"] = j["gguf"].value("architecture", std::string());
            out["ctx_train"] = j["gguf"].value("context_length", 0LL);
        }
        // what it is, from the first model file's header (its first megabytes). A repo can also hold another engine's
        // draft models (DFlash's, unsloth/Inkling-2-Mini-GGUF's dspark-*.gguf, the smallest files there): one of
        // those, read first, marked the whole repo "the dflash architecture is not supported yet". They are left out
        // of the list (tierlm can't use them) and the next file is read instead, up to three.
        static const std::set<std::string> draft_only = {"dflash", "eagle", "eagle3"};
        for (int tries = 0; tries < 3 && !quants.empty(); ++tries) {
            const std::string first = quants[0]["files"][0]["path"];
            std::error_code ec;
            const fs::path tmp = fs::temp_directory_path(ec) / "tierlm-hf-header.gguf";
            bool draft_file = false;
            for (const char* range : {"0-8388607", "0-67108863"}) {
                int rc2 = 0;
                const std::string head = hf_get(hf_base + "/" + id + "/resolve/main/" + path_enc(first), &rc2, range);
                if (rc2 != 0 || head.size() < 16 || head.compare(0, 4, "GGUF") != 0) break;
                { std::ofstream o(tmp, std::ios::binary); o.write(head.data(), (std::streamsize)head.size()); }
                tierlm::gg::File* g = tierlm::gg::open(tmp.u8string(), nullptr, /*cut_ok=*/true);
                if (!g) continue;                                 // the header is longer: read more
                tierlm::gg::close(g);
                json d = describe_model(tmp.u8string(), true);
                // a header with no architecture says nothing either way: the repo isn't marked as unsupported for it
                if (d.value("arch", std::string()).empty()) break;
                if (draft_only.count(d.value("arch", std::string()))) { draft_file = true; break; }
                for (const char* k : {"arch", "supported", "reason", "kind", "kv_bytes_per_token", "kv_swa_bytes_per_token", "swa_ring", "layers", "experts", "experts_used", "ctx_train", "hybrid", "name"})
                    if (d.contains(k)) out[k] = d[k];
                break;
            }
            fs::remove(tmp, ec);
            if (!draft_file) break;
            quants.erase(quants.begin());
            out["quants"] = quants;
        }
        if (!out.contains("supported") && out.contains("arch")) out["supported"] = arch_supported(out["arch"].get<std::string>());
        res.set_content(dump(out), "application/json; charset=utf-8");
    });
    struct HfFile { std::string path, sha; long long size = 0; std::string state = "waiting"; };
    struct HfJob {
        std::atomic<bool> running{false}, cancel{false}, pause{false};   // (pause: stop, keeping the .part files to resume)
        std::string state = "idle", error, id, folder;              // (under hf_mu)
        std::vector<HfFile> files;
        int cur = -1;
    };
    static HfJob hf;
    static std::mutex hf_mu;
    svr.Get("/api/hf/download", [&](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) return oai_error(res, 403, "only on the computer running tierlm");
        std::lock_guard<std::mutex> lk(hf_mu);
        json files = json::array();
        long long done = 0, total = 0;
        for (size_t i = 0; i < hf.files.size(); ++i) {
            const HfFile& f = hf.files[i];
            long long have = f.state == "done" ? f.size : 0;
            if (f.state == "downloading") {
                std::error_code ec;
                const auto n = fs::file_size(fs::u8path(hf.folder) / fs::u8path(f.path + ".part"), ec);
                if (!ec) have = (long long)n;
            }
            if (f.state == "checking") have = f.size;
            done += have; total += f.size;
            files.push_back({{"path", f.path}, {"size", f.size}, {"done", have}, {"state", f.state}});
        }
        res.set_content(dump(json{{"state", hf.state}, {"id", hf.id}, {"error", hf.error}, {"files", files}, {"done", done}, {"total", total},
                                  {"folder", hf.folder}}), "application/json; charset=utf-8");
    });
    // Pause: the download stops and keeps what it has; downloading the same files again (Resume) continues from there.
    // Cancel: it stops and its unfinished .part files are deleted (and a paused download's too).
    svr.Post("/api/hf/pause", [&](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) return oai_error(res, 403, "only on the computer running tierlm");
        hf.pause = true; hf.cancel = true;
        res.set_content(dump(json{{"ok", true}}), "application/json; charset=utf-8");
    });
    svr.Post("/api/hf/cancel", [&](const httplib::Request& req, httplib::Response& res) {
        if (!is_local(req)) return oai_error(res, 403, "only on the computer running tierlm");
        hf.pause = false; hf.cancel = true;
        if (!hf.running) {                                           // a paused download: its .part files go
            std::lock_guard<std::mutex> lk(hf_mu);
            if (hf.state == "paused") {
                std::error_code ec;
                for (HfFile& f : hf.files) {
                    if (f.state != "done") fs::remove(fs::u8path(hf.folder) / fs::u8path(f.path + ".part"), ec);
                    if (f.state != "done") f.state = "cancelled";
                }
                hf.state = "cancelled"; hf.error = "cancelled; the unfinished files were deleted";
                std::fprintf(stderr, "get models: cancelled a paused download of %s; its unfinished files were deleted\n", hf.id.c_str());
            }
        }
        res.set_content(dump(json{{"ok", true}}), "application/json; charset=utf-8");
    });
    svr.Post("/api/hf/download", [&](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("files") || !body["files"].is_array()) return oai_error(res, 400, "expected {\"id\": \"owner/name\", \"files\": [paths]}");
        const std::string id = body.value("id", std::string());
        if (!valid_repo(id)) return oai_error(res, 400, "not a Hugging Face model name (owner/name)");
        for (const auto& p : body["files"])                          // (names checked before huggingface.co is asked)
            if (!p.is_string() || !download::safe_relative_path(p.get<std::string>())) return oai_error(res, 400, "bad file name");
        // (claimed here, before Hugging Face is asked for the file list: two requests at once could both pass a
        // plain check and start two downloads into the same files)
        if (hf.running.exchange(true)) return oai_error(res, 409, "a download is already running; wait for it or cancel it");
        struct Claim { std::atomic<bool>& r; bool keep = false; ~Claim() { if (!keep) r = false; } } claim{hf.running};
        // the files, as Hugging Face lists them (sizes and checksums from there, not from the request)
        int rc = 0;
        const json j = json::parse(hf_get(hf_base + "/api/models/" + id + "?blobs=true", &rc), nullptr, false);
        if (rc != 0 || !j.is_object() || !j.contains("siblings")) return oai_error(res, 502, "couldn't reach huggingface.co");
        std::vector<HfFile> want;
        for (const auto& p : body["files"]) {
            if (!p.is_string()) continue;
            const std::string path = p.get<std::string>();
            for (const auto& f : j["siblings"])
                if (f.value("rfilename", std::string()) == path) {
                    HfFile hfile; hfile.path = path;
                    hfile.size = f.contains("lfs") && f["lfs"].is_object() ? f["lfs"].value("size", f.value("size", 0LL)) : f.value("size", 0LL);
                    hfile.sha = f.contains("lfs") && f["lfs"].is_object() ? f["lfs"].value("sha256", std::string()) : std::string();
                    want.push_back(hfile);
                }
        }
        if (want.empty()) return oai_error(res, 400, "none of those files are in " + id);
        // Laid out as models\<publisher>\<model>\ (0.9.10): the repo's name without "-GGUF", its quants as the repo
        // has them, its vision files in mmproj\ and its draft files in MTP\ (where tierlm looks for them). A folder
        // an earlier version made (with -GGUF) is kept using, so a paused download continues.
        // (0.9.12) Into the models folder chosen on the setup screen (G:\Models, say), so everything is in one place;
        // tierlm's own folder only when none is chosen or it's gone. A download paused in tierlm's own folder by an
        // earlier version continues there.
        fs::path folder;
        {
            std::string nm = id.substr(id.find('/') + 1);
            for (const char* suf : { "-GGUF", "_GGUF", "-gguf", "_gguf", ".GGUF", ".gguf" })
                if (nm.size() > std::strlen(suf) + 1 && nm.compare(nm.size() - std::strlen(suf), std::string::npos, suf) == 0) { nm.resize(nm.size() - std::strlen(suf)); break; }
            auto place = [&](const fs::path& root) {
                std::error_code ec0;
                const fs::path old_style = root / fs::u8path(id);
                return fs::exists(old_style, ec0) ? old_style : root / fs::u8path(id.substr(0, id.find('/'))) / fs::u8path(nm);
            };
            const fs::path root = dl_root();
            folder = place(root);
            std::error_code ec0;
            if (!fs::equivalent(root, own_models, ec0) && !fs::exists(folder, ec0)) {
                const fs::path own = place(own_models);
                bool paused = false;
                for (const auto& de : fs::recursive_directory_iterator(own, fs::directory_options::skip_permission_denied, ec0))
                    if (de.path().extension() == ".part") { paused = true; break; }
                if (paused) folder = own;
            }
        }
        // (0.9.11) "beside": a model this download is for, such as a DFlash 2 drafter (config.json and
        // model.safetensors) for Qwen4: into a DFlash2 folder next to the model's own folder (next to its quant's
        // folder, when the model is in one), where tierlm looks for it.
        if (body.contains("beside") && body["beside"].is_string()) {
            const fs::path mf = model_file(body["beside"].get<std::string>());
            if (mf.empty()) return oai_error(res, 400, "that model isn't in the models folder");
            fs::path d = mf.parent_path();
            static const std::regex quant_dir(R"(^(UD-)?(I?Q[0-9]|BF16|F16|F32|MXFP4|NVFP4))", std::regex::icase);
            if (std::regex_search(d.filename().u8string(), quant_dir)) d = d.parent_path();
            folder = d / "DFlash2";
        }
        long long need = 0;
        for (const auto& f : want) need += f.size;
        {
            std::error_code ec;
            fs::create_directories(folder, ec);
            unsigned long long fr = 0, tot = 0;
            if (drive_space(folder.u8string(), fr, tot) && (long long)fr < need + (1LL << 30))
                return oai_error(res, 507, "not enough room on the models folder's drive: needs " + std::to_string((need >> 30) + 1) + " GB, has " + std::to_string(fr >> 30) + " GB");
        }
        {
            std::lock_guard<std::mutex> lk(hf_mu);
            claim.keep = true;                                         // (the download's thread gives it back)
            hf.running = true; hf.cancel = false; hf.pause = false; hf.state = "downloading"; hf.error.clear(); hf.id = id; hf.folder = folder.u8string(); hf.files = want; hf.cur = 0;
        }
        std::fprintf(stderr, "get models: %s, %zu files, %.1f GB, into %s\n", id.c_str(), want.size(), need / 1e9, folder.u8string().c_str());
        std::thread([id, folder, path_enc] {
            auto set = [](size_t i, const char* st) { std::lock_guard<std::mutex> lk(hf_mu); hf.files[i].state = st; };
            auto finish = [](const std::string& state, const std::string& why) {
                std::lock_guard<std::mutex> lk(hf_mu);
                hf.state = state; hf.error = why; hf.running = false;
                std::fprintf(stderr, "get models: %s%s%s\n", state.c_str(), why.empty() ? "" : ": ", why.c_str());
            };
            const std::string curl = download::curl_exe();
            std::vector<HfFile> files;
            { std::lock_guard<std::mutex> lk(hf_mu); files = hf.files; }
            for (size_t i = 0; i < files.size(); ++i) {
                const HfFile& f = files[i];
                std::error_code ec;
                // (a vision or draft file at the repo's top: into mmproj\ or MTP\; anything in a folder stays as the repo has it)
                std::string rel = f.path;
                if (rel.find('/') == std::string::npos) {
                    std::string low = rel;
                    for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
                    if (low.rfind("mmproj", 0) == 0) rel = "mmproj/" + rel;
                    else if (low.rfind("mtp-", 0) == 0) rel = "MTP/" + rel;
                }
                const fs::path dest = folder / fs::u8path(rel), part = folder / fs::u8path(rel + ".part");
                fs::create_directories(dest.parent_path(), ec);
                { std::lock_guard<std::mutex> lk(hf_mu); hf.cur = (int)i; }
                auto good = [&](const fs::path& p) {
                    if ((long long)fs::file_size(p, ec) != f.size || ec) return false;
                    if (f.sha.size() != 64) return true;
                    set(i, "checking");
                    return download::sha256_file(p) == f.sha;
                };
                if (fs::exists(dest, ec) && good(dest)) { set(i, "done"); continue; }     // already here and intact
                set(i, "downloading");
                const std::string url = hf_base + "/" + id + "/resolve/main/" + path_enc(f.path);
                const int rc = download::run({curl, "-sS", "-f", "-L", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", part.u8string(), url}, &hf.cancel);
                if (rc == -2) {
                    if (hf.pause) { set(i, "paused"); return finish("paused", "paused; Resume continues where it left off"); }
                    set(i, "cancelled");
                    fs::remove(part, ec);
                    return finish("cancelled", "cancelled; the unfinished file was deleted");
                }
                if (rc != 0) {
                    set(i, "error");
                    if ((long long)fs::file_size(part, ec) > f.size) fs::remove(part, ec);
                    return finish("error", rc == 22 ? "Hugging Face refused " + f.path + " (a gated model needs its license accepted and a token, which tierlm doesn't do yet)"
                                                    : "the download of " + f.path + " stopped (connection lost?); start it again to continue where it left off");
                }
                if (!good(part)) { fs::remove(part, ec); set(i, "error"); return finish("error", f.path + " didn't match Hugging Face's checksum, so it was deleted; try again"); }
                fs::rename(part, dest, ec);
                if (ec) { set(i, "error"); return finish("error", "couldn't save " + dest.u8string() + ": " + ec.message()); }
                set(i, "done");
                std::fprintf(stderr, "get models: %s saved and checked\n", dest.u8string().c_str());
            }
            finish("done", "");
        }).detach();
        res.set_content(dump(json{{"ok", true}, {"folder", folder.u8string()}}), "application/json; charset=utf-8");
    });

    svr.Post("/api/embed/unload", [&](const httplib::Request&, httplib::Response& res) {
        { std::lock_guard<std::mutex> lk(emb.mu); emb.enc.reset(); emb.id.clear(); emb.path.clear(); emb.name.clear(); }
        save_embed_choice("");
        std::fprintf(stderr, "embedding model: unloaded\n");
        res.set_content(dump({{"loaded", false}}), "application/json; charset=utf-8");
    });

    // POST /v1/embeddings, as OpenAI's: {"input": "text" | ["text", ...] | [token ids] | [[token ids], ...],
    // "encoding_format": "float" | "base64", "dimensions": n}. Each vector is normalised to length 1, as OpenAI's
    // are; "dimensions" keeps the first n numbers (for models trained for it, such as nomic-embed-text v1.5) and
    // normalises again. Texts longer than the model takes are cut to fit (as sentence-transformers does).
    svr.Post(R"(/(?:v1|api/v0)/embeddings)", [&](const httplib::Request& req, httplib::Response& res) {
        touch_use();                                                     // (someone is using tierlm)
        const json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object() || !body.contains("input")) return oai_error(res, 400, "expected a JSON body with \"input\"");
        std::vector<std::vector<int32_t>> inputs;
        std::vector<std::string> texts;
        const json& in = body["input"];
        auto is_ids = [](const json& v) { return v.is_array() && !v.empty() && std::all_of(v.begin(), v.end(), [](const json& x) { return x.is_number_integer(); }); };
        std::lock_guard<std::mutex> lk(emb.mu);
        if (!emb.enc) return oai_error(res, 400, "no embedding model is loaded: in tierlm's side menu, open Model info and choose an Embedding model");
        try {
            if (in.is_string()) texts.push_back(in.get<std::string>());
            else if (is_ids(in)) inputs.push_back(in.get<std::vector<int32_t>>());
            else if (in.is_array()) {
                for (const auto& x : in) {
                    if (x.is_string()) texts.push_back(x.get<std::string>());
                    else if (is_ids(x)) inputs.push_back(x.get<std::vector<int32_t>>());
                    else return oai_error(res, 400, "\"input\" must be a string, a list of strings, or token ids");
                }
            } else return oai_error(res, 400, "\"input\" must be a string, a list of strings, or token ids");
            if (!texts.empty() && !inputs.empty()) return oai_error(res, 400, "\"input\" mixes texts and token ids");
            if (texts.empty() && inputs.empty()) return oai_error(res, 400, "\"input\" is empty");
            const int maxn = emb.enc->max_tokens();
            for (const std::string& t : texts) {                              // [CLS] text [SEP], cut to fit
                std::vector<int32_t> ids, body_ids = emb.tok.encode(t);
                const int room = maxn - (emb.tok.cls() >= 0) - (emb.tok.sep() >= 0);
                if ((int)body_ids.size() > room) body_ids.resize(std::max(0, room));
                if (emb.tok.cls() >= 0) ids.push_back(emb.tok.cls());
                ids.insert(ids.end(), body_ids.begin(), body_ids.end());
                if (emb.tok.sep() >= 0) ids.push_back(emb.tok.sep());
                inputs.push_back(std::move(ids));
            }
            const int dims = body.value("dimensions", 0);
            const bool b64 = body.value("encoding_format", std::string("float")) == "base64";
            const int vocab = (int)emb.tok.vocab_size();
            json data = json::array();
            size_t n_tok = 0;
            const auto t0 = Clock::now();
            for (size_t i = 0; i < inputs.size(); ++i) {
                auto& ids = inputs[i];
                if (ids.empty()) return oai_error(res, 400, "input " + std::to_string(i) + " is empty");
                for (int32_t t : ids) if (t < 0 || t >= vocab) return oai_error(res, 400, "token id out of range in input " + std::to_string(i));
                if ((int)ids.size() > maxn) ids.resize(maxn);
                n_tok += ids.size();
                std::vector<float> v = emb.enc->embed(ids, eng.threads);
                if (dims > 0 && dims < (int)v.size()) v.resize(dims);
                double norm = 0; for (float x : v) norm += (double)x * x;
                norm = std::sqrt(norm);
                if (norm > 0) for (float& x : v) x = (float)(x / norm);
                json item = {{"object", "embedding"}, {"index", i}};
                if (b64) item["embedding"] = base64_encode(reinterpret_cast<const unsigned char*>(v.data()), v.size() * sizeof(float));
                else item["embedding"] = v;
                data.push_back(std::move(item));
            }
            std::fprintf(stderr, "embeddings: %zu input%s, %zu tokens in %.2f s\n", inputs.size(), inputs.size() == 1 ? "" : "s", n_tok, since(t0));
            res.set_content(dump({{"object", "list"}, {"data", data}, {"model", emb.id},
                                  {"usage", {{"prompt_tokens", n_tok}, {"total_tokens", n_tok}}}}), "application/json; charset=utf-8");
        } catch (const std::exception& e) {
            return oai_error(res, 500, e.what(), "server_error");
        }
    });
    // Load the embedding model chosen last time.
    if (settings.contains("embed_model") && settings["embed_model"].is_string()) {
        const std::string id = settings["embed_model"];
        auto file = model_file(id);
        // (Up to 0.8.7 this could be LM Studio's own copy of nomic-embed-text, "@lmstudio/..."; tierlm keeps its own now)
        if (file.empty() && id.rfind("@lmstudio/", 0) == 0)
            std::fprintf(stderr, "embedding model: LM Studio's copy of %s isn't used any more; download tierlm's own with the button in "
                                 "Model info, Embedding model (146 MB)\n", fs::u8path(id).filename().u8string().c_str());
        if (!file.empty()) {
            try { std::lock_guard<std::mutex> lk(emb.mu); embed_load(file, id); }
            catch (const std::exception& e) { std::fprintf(stderr, "embedding model %s: %s\n", id.c_str(), e.what()); }
        }
    }

    // Put away when idle (see LastLoad): checked every 20 s. Only when nothing holds the engine: a reply, a load, Find
    // the fastest settings or a request waiting in line keeps it (and replies and loads reset the clock).
    std::atomic<bool> quit_idle{false};
    std::thread idle_watch([&] {
        // A long prompt found the card nearly full (Model::vram_short_mb: Windows lending it RAM, long prompts several
        // times slower): loaded again with more kept free once nothing has used it for 2 s (between an agent's turns).
        std::map<std::string, int> room_reloads;
        auto room_reload = [&]() -> bool {
            if (loading || line.waiting() > 0) return false;
            const long long now = std::chrono::duration_cast<std::chrono::seconds>(Clock::now().time_since_epoch()).count();
            if (now - g_last_use < 2 || !mu.try_lock()) return false;
            std::lock_guard<std::shared_timed_mutex> lk(mu, std::adopt_lock);
            if (!eng.model || eng.model->vram_short_mb() <= 0 || last_load.path.empty()) return false;
            if (++room_reloads[last_load.path] > 2) return false;              // (never back and forth: twice a model, a run)
            last_load.o.max_ctx = eng.model->max_ctx();
            last_load.o.vram_reserve_mb = 0;                                   // (what the note now says)
            last_load.draft_max = eng.draft_max; last_load.lookup = eng.lookup; last_load.spec_on = eng.spec != nullptr;
            last_load.thinking = eng.thinking; last_load.effort = eng.effort;
            std::fprintf(stderr, "VRAM: loading %s again with %d MB kept free, so long prompts stay on the card\n",
                         idle_name().c_str(), eng.model->vram_short_mb());
            bool emb_freed = false;
            eject(false, emb_freed);
            idle_out = true;
            std::string err;
            bring_back(err, true);
            return true;
        };
        while (!quit_idle) {
            for (int i = 0; i < 20 && !quit_idle; ++i) { std::this_thread::sleep_for(std::chrono::seconds(1)); room_reload(); }
            const int mins = idle_minutes();
            if (quit_idle || mins <= 0 || loading || line.waiting() > 0) continue;
            const long long now = std::chrono::duration_cast<std::chrono::seconds>(Clock::now().time_since_epoch()).count();
            if (now - g_last_use < (long long)mins * 60) continue;
            if (!mu.try_lock()) continue;
            std::lock_guard<std::shared_timed_mutex> lk(mu, std::adopt_lock);
            if (!eng.model || last_load.path.empty()) continue;
            // as it is now: the context length and speculation can change without a reload
            last_load.o.max_ctx = eng.model->max_ctx();
            last_load.draft_max = eng.draft_max; last_load.lookup = eng.lookup; last_load.spec_on = eng.spec != nullptr;
            last_load.thinking = eng.thinking; last_load.effort = eng.effort;
            bool emb_freed = false;
            eject(false, emb_freed);
            idle_out = true;
            std::fprintf(stderr, "put away %s after %d minute%s with nothing to do: its memory is free again, and the next request loads it "
                                 "again (--idle-eject 0, or Settings on the page, keeps it loaded)\n", idle_name().c_str(), mins, mins == 1 ? "" : "s");
        }
    });
    struct JoinIdle { std::atomic<bool>& q; std::thread& t; ~JoinIdle() { q = true; if (t.joinable()) t.join(); } } join_idle{quit_idle, idle_watch};

    if (a.no_web)
        std::fprintf(stderr, "\n  tierlm is ready (no chat page: --no-web)\n  %s\n  OpenAI-compatible API: http://127.0.0.1:%d/v1\n"
                             "  Also: /v1/messages (Anthropic) and /v1/responses (OpenAI Responses)\n  (Ctrl+C to stop)\n\n",
                     eng.model ? "" : "No model loaded: give one on the command line (--help), or load one with POST /api/load.", a.port);
    else
    std::fprintf(stderr, "\n  tierlm is ready: open http://127.0.0.1:%d in your browser\n  %s\n  OpenAI-compatible API: http://127.0.0.1:%d/v1\n  (Ctrl+C to stop)\n\n",
                 a.port, eng.model ? "" : "No model loaded yet: the page will show the setup screen.", a.port);
    for (;;) {
        const std::string host = bind_host();
        if (host != "127.0.0.1" && host != "localhost") {
            const std::string lan = lan_address();
            std::fprintf(stderr, "  Other devices can connect: http://%s:%d (API: http://%s:%d/v1)%s\n\n", lan.empty() ? host.c_str() : lan.c_str(), a.port,
                         lan.empty() ? host.c_str() : lan.c_str(), a.port, api_key.empty() ? "  -- no API key set" : "");
        }
        relisten = false;
        if (!svr.listen(host, a.port)) {
            std::fprintf(stderr, "error: could not listen on %s:%d (is something else using that port? try --port 8041)\n", host.c_str(), a.port);
            return 1;
        }
        if (!relisten) break;
        std::fprintf(stderr, "  network setting changed: listening again\n");
    }
    return 0;
}
