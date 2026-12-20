#!/usr/bin/env python3
"""A stand-in for tierlm's server, for measuring how smoothly web/index.html draws a fast reply.

Serves web/ as tierlm does and answers POST /api/chat with Server-Sent Events in tierlm's own wire format
(tools/server.cpp: one "prompt" event, one "token" event per token with the experts picked in every layer, then
"done"; every event "data: <compact JSON, keys sorted>\\n\\n"; events that pile up go out in one write, as the
server's AsyncSink does). No model: the reply is a made-up Y1-style answer (prose, a long commented C++ class in
one code block, then a list and a table).

  python3 fake_server.py --port 8899 --tps 500 --tokens 16000 [--think 0] [--layers 40 --experts 256 --used 8]
  python3 fake_server.py --port 8898 --tps 500 --page old-index.html     (another page, e.g. from git show <rev>:web/index.html)

The rate and length can also be set per request: POST /api/chat?tps=1000&tokens=4000 (query string), or with
fields "fake_tps" / "fake_tokens" in the JSON body. Everything else under /api/ answers with a harmless
default so the page comes up as if a MoE model (Qwen4-35B-A3B's shape by default) were loaded.
"""
import argparse, base64, json, os, random, re, struct, sys, time, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.normpath(os.path.join(HERE, "..", "..", "..", "web"))
ARGS = None

def dump(o):  # nlohmann::json::dump(): compact, object keys in sorted order
    return json.dumps(o, separators=(",", ":"), sort_keys=True, ensure_ascii=False)

def reply_text(n_tokens, seed=1):
    """About n_tokens tokens of a Y1-like answer (about 3.6 characters a token)."""
    rnd = random.Random(seed)
    props = ["name", "age", "height", "weight", "eyeColor", "hairColor", "birthPlace", "nationality", "occupation", "salary",
             "address", "phone", "email", "bloodType", "married", "children", "hobbies", "languages", "education", "health"]
    types = ["std::string", "int", "double", "double", "std::string", "std::string", "std::string", "std::string", "std::string",
             "double", "std::string", "std::string", "std::string", "std::string", "bool", "int", "std::vector<std::string>",
             "std::vector<std::string>", "std::string", "int"]
    want = int(n_tokens * 3.6)
    out = ["Here is a complete C++ class called `Human` with **20 properties**, constructors, getters and setters, "
           "comparison operators and a few helper methods. It is commented throughout.\n\n",
           "## The class\n\n```cpp\n#include <string>\n#include <vector>\n#include <iostream>\n\n"
           "// Human: a person, with twenty properties and the methods a value type needs.\nclass Human {\npublic:\n"]
    size = sum(map(len, out))
    i = 0
    tail = ("```\n\n## How it works\n\n1. **Constructors** set every property, with sensible defaults.\n"
            "2. **Getters** are `const` and return by value or `const&`.\n3. **Setters** check their input "
            "(an age below 0 is refused).\n4. `operator==` compares every property; `print()` writes them all.\n\n"
            "| Part | Count | Notes |\n|---|---|---|\n| Properties | 20 | private, `m_` prefix |\n"
            "| Getters | 20 | `const` |\n| Setters | 20 | validated |\n\nThe *rule of zero* applies: the compiler's "
            "copy and move members are correct, since every member manages itself. Inline maths: $E = mc^2$.\n")
    while size < want - len(tail):
        p, t = props[i % 20], types[i % 20]
        k = i // 20
        P = p[0].upper() + p[1:]
        block = (f"    // Returns the {p} of this human (copy {k}).\n"
                 f"    {t} get{P}{k or ''}() const {{ return m_{p}; }}\n"
                 f"    // Sets the {p}; the value is checked before it is stored.\n"
                 f"    void set{P}{k or ''}(const {t}& value) {{\n"
                 f"        if (isValid{P}(value)) m_{p} = value;  // keep the old value otherwise\n"
                 f"    }}\n\n")
        if rnd.random() < 0.08:
            block += f"    /* {p}: a note about how the {p} is used elsewhere in the program, and why it is kept here. */\n\n"
        out.append(block); size += len(block); i += 1
    out.append("};\n")
    out.append(tail)
    return "".join(out)

def tokenize(text):
    # pieces like a BPE tokenizer's: a leading space with a word, runs of punctuation, newlines, indentation
    return re.findall(r" ?[A-Za-z_]+| ?\d{1,3}| {2,}|\n|[^\sA-Za-z_\d]| ", text)

THINK = ("<think>\nThe user wants a C++ class called human with 20 properties, all the required methods and comments. "
         "I'll pick twenty sensible properties, write constructors, getters, setters, comparison and a print method.\n\n")

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def info(self):
        L, E, K = ARGS.layers, ARGS.experts, ARGS.used
        return {"version": "0.9.13-fake", "loaded": True, "remote": False, "path": "Qwen/Qwen4-35B-A3B-NVFP4.gguf",
                "name": "Qwen4-35B-A3B (fake)", "arch": "qwen4exp", "vocab": 248320, "chat_format": "qwen4",
                "layers": L, "experts": E, "experts_used": K, "experts_default": K, "ctx": 262144, "n_past": 0,
                "device": "Fake RTX 5090", "device_type": "gpu", "on_gpu": True, "device_total": 32e9, "device_free": 8e9,
                "weights_bytes": 21e9, "kv_bytes": 5e9, "vram_weights": 21e9, "ram_weights": 0, "ram_table": 0,
                "kv_type": "f16", "flash_attn": True, "split_mode": "experts", "attn_gpu": L, "ffn_gpu": L,
                "kv_on_gpu": True, "kv_gpu_layers": L, "all_on_gpu": True, "hot_experts": L * E, "ffn_vram": [True] * L,
                "ssd_weights": 0, "vision": False, "thinking": False, "think_switch": False, "connections": 1,
                "saved_sampling": {}, "ram_free": 40e9, "learned_tokens": 0,
                **({"new_engine_families": ["qwen4exp"], "engine_v2": True, "engine_v2_drafter": True, "engine_v2_accept": False,
                    "engine_running": "new"} if ARGS.new_engine else {})}

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith("/api/"):
            p = u.path
            if p == "/api/info": return self.send_json(self.info())
            if p == "/api/models":
                m = {"models": [], "bundled": []}
                if ARGS.new_engine: m["new_engine_families"] = ["qwen4exp"]
                return self.send_json(m)
            if p == "/api/chats": return self.send_json({"chats": [], "folder": "/tmp/fake-chats"})
            if p == "/api/activity": return self.send_json({"recs": [], "now": int(time.time() * 1000), "totals": {}})
            if p == "/api/log": return self.send_json({"lines": []})
            return self.send_json({})
        path = u.path if u.path != "/" else "/index.html"
        f = os.path.normpath(os.path.join(WEB, path.lstrip("/")))
        if path == "/index.html" and ARGS.page: f = os.path.abspath(ARGS.page)
        elif not f.startswith(WEB): f = ""
        if not f or not os.path.isfile(f):
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
        b = open(f, "rb").read()
        ct = {".html": "text/html; charset=utf-8", ".js": "application/javascript", ".woff2": "font/woff2",
              ".css": "text/css"}.get(os.path.splitext(f)[1], "application/octet-stream")
        self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def do_DELETE(self): self.send_json({})

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        if u.path != "/api/chat": return self.send_json({"ok": True})
        try: req = json.loads(body or b"{}")
        except Exception: req = {}
        q = parse_qs(u.query)
        tps = float(q.get("tps", [req.get("fake_tps", ARGS.tps)])[0])
        ntok = int(q.get("tokens", [req.get("fake_tokens", ARGS.tokens)])[0])
        self.stream(tps, ntok, bool(req.get("merge_tokens")) and not ARGS.no_merge)

    def stream(self, tps, ntok, merge=False):
        L, E, K = ARGS.layers, ARGS.experts, ARGS.used
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        def write(s):
            b = s.encode()
            self.wfile.write(b"%x\r\n" % len(b) + b + b"\r\n"); self.wfile.flush()
        rnd = random.Random(7)
        text = (THINK * max(1, ARGS.think // 40) + "</think>\n\n" if ARGS.think else "") + reply_text(ntok)
        toks = tokenize(text)[:ntok]
        n_prompt = 60
        counts = [0] * (L * E)
        for _ in range(n_prompt * K * L // 4): counts[rnd.randrange(L * E)] += 1
        write("data: " + dump({"type": "prompt", "n_prompt": n_prompt, "n_new": n_prompt, "reused": 0, "prompt_s": 0.02,
                               "prompt_tps": 3000.0, "counts": counts, "n_past": n_prompt}) + "\n\n")
        # routing: each layer picks K of E, a few popular experts more often (like a real router)
        hot = [[rnd.randrange(E) for _ in range(K * 3)] for _ in range(L)]
        # every event is made before the clock starts, so making them costs the measured page nothing
        evs = []
        for j, tk in enumerate(toks):
            picks = [[(hot[l][rnd.randrange(len(hot[l]))] if rnd.random() < 0.5 else rnd.randrange(E)) for _ in range(K)] for l in range(L)]
            evs.append((tk, j, picks))
        t0 = time.perf_counter(); sent = 0
        try:
            while sent < len(evs):
                due = min(len(evs), int((time.perf_counter() - t0) * tps) + 1)
                batch = []
                el = time.perf_counter() - t0
                while sent < due:
                    tk, j, picks = evs[sent]
                    if merge: batch.append((tk, j, picks, t0 + j / tps))
                    else: batch.append("data: " + dump({"type": "token", "text": tk, "tps": round(j / el, 3) if el > 0 else 0.0,
                                                        "n_past": n_prompt + j + 1, "routing": picks}) + "\n\n")
                    sent += 1
                if batch and merge:   # tools/server.cpp's TokenBatch: one "tokens" event per write
                    last = batch[-1]
                    write("data: " + dump({"type": "tokens", "n": len(batch), "texts": [b[0] for b in batch],
                                           "tps": round(last[1] / el, 3) if el > 0 else 0.0, "n_past": n_prompt + last[1] + 1,
                                           "pasts": [n_prompt + b[1] + 1 for b in batch],
                                           "ago": [round((last[3] - b[3]) * 1e4) / 10 for b in batch],
                                           "layers": L, "picks": base64.b64encode(b"".join(struct.pack("<%dH" % (L * K), *[e for l in range(L) for e in b[2][l]])
                                                                                        for b in batch)).decode()}) + "\n\n")
                elif batch: write("".join(batch))
                d = t0 + sent / tps - time.perf_counter()
                # (merged: at most one write per 8 ms, as tools/server.cpp's AsyncSink slice)
                time.sleep(max(0.008 if merge else 0.0005, min(d, 0.01)))
            gen_s = time.perf_counter() - t0
            write("data: " + dump({"type": "done", "n_gen": sent, "gen_s": gen_s, "gen_tps": sent / gen_s, "stop": "stop",
                                   "n_past": n_prompt + sent, "n_prompt": n_prompt, "reused": 0, "prompt_s": 0.02,
                                   "from_drive": 0}) + "\n\n")
            self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8899); ap.add_argument("--tps", type=float, default=500)
    ap.add_argument("--tokens", type=int, default=16000); ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--layers", type=int, default=40); ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--used", type=int, default=8)
    ap.add_argument("--no-merge", action="store_true", help="one event per token even when the page asks for merged events (to measure the merge alone)")
    ap.add_argument("--new-engine", action="store_true", help="act as a build with the new ggml-free engine (the page's Engine setting)")
    ap.add_argument("--page", default="", help="serve this file as index.html (the rest from web/): the page before a change, side by side")
    ap.add_argument("--web", default="", help="serve this folder instead of the repo's web/ (e.g. a copy of the page before a change)")
    ARGS = ap.parse_args()
    global WEB
    if ARGS.web: WEB = os.path.abspath(ARGS.web)
    s = ThreadingHTTPServer(("127.0.0.1", ARGS.port), H); s.daemon_threads = True
    print(f"fake tierlm on http://127.0.0.1:{ARGS.port}/ serving {WEB}", flush=True)
    s.serve_forever()

if __name__ == "__main__": main()
