"""Seeded chats through tierlm-server on the CPU, for comparing a build before and after the sampler move.
usage: python seeded_chat.py <tierlm-server> <model.gguf> <port> > out.jsonl
Each line: the settings, then the reply text and token count. Two runs whose files are identical gave the same
tokens (byte-level vocabulary: one token per byte, so equal text and counts mean equal tokens)."""
import json, os, subprocess, sys, tempfile, time, urllib.request

exe, model, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
home = tempfile.mkdtemp()
env = {**os.environ, "HOME": home, "XDG_CONFIG_HOME": home, "TIERLM_DEVICE": "cpu"}
srv = subprocess.Popen([exe, model, "--port", str(port), "-d", "cpu", "-t", "1", "-c", "1024"],
                       stdout=subprocess.DEVNULL, stderr=open(os.path.join(home, "server.log"), "w"), env=env)
base = f"http://127.0.0.1:{port}"

def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())

try:
    for _ in range(600):
        try:
            if json.loads(urllib.request.urlopen(base + "/api/info", timeout=5).read()).get("loaded"): break
        except Exception: pass
        time.sleep(0.5)
    else: raise SystemExit("server did not load the model; log in " + home)
    prompts = ["Hello there, tell me a story.", "abc abc abc abc abc", "Write C++ code for a class called human."]
    settings = [dict(temperature=0.0), dict(temperature=0.7), dict(temperature=0.7, top_k=5, top_p=0.5),
                dict(temperature=1.2, top_k=0, top_p=1.0, min_p=0.0), dict(temperature=0.7, repeat_penalty=1.3, presence_penalty=1.5,
                frequency_penalty=0.5), dict(temperature=0.9, min_p=0.2)]
    for lookup in (0, 4):                                  # prompt lookup off, then on (the check / accept path)
        print(json.dumps({"lookup": post("/api/spec", {"lookup": lookup})}), flush=True)
        for p in prompts:
            for s in settings:
                for seed in (1, 42, 4242):
                    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 96, "seed": seed, "stream": False, **s}
                    r = post("/v1/chat/completions", body)
                    out = {"lookup": lookup, "prompt": p, "seed": seed, **s, "text": r["choices"][0]["message"].get("content"),
                           "n": r.get("usage", {}).get("completion_tokens")}
                    print(json.dumps(out, ensure_ascii=False), flush=True)
finally:
    srv.terminate(); srv.wait()
