#!/usr/bin/env python3
"""A stand-in for tierlm's tools (self-test only): the same command lines and output formats as tools/logits.cpp,
tools/run.cpp, tools/chat_check.cpp and tools/tok_test.cpp, with a made-up deterministic "model". Installed under the
tools' names by selftest.py. tierlm-logits insists on its model file as the first argument, as the real one does.

Switches for the candidates in the self-test:
  FAKE_SLOW=f        every step takes f times as long
  FAKE_PERTURB=x     adds x * a fixed pattern to the logits (an inaccurate kernel); a tenth of it to the engine's traces
  FAKE_JITTER=x      adds x * random noise to the logits (a nondeterministic one)
  FAKE_LAYER_BUG=L   the engine's traced vectors go wrong from layer L's ffn_out on; the logits don't change
  FAKE_GRAPH=x       the graphs it reports have another hash (check G)
  FAKE_HOMES=x       one layer's experts placed elsewhere (check P)
  FAKE_NO_CTX=1      ignores TIERLM_CTX (an old build: no "context:" line)
  FAKE_OLD_FORMAT=1  prints the contract v2 P and G lines CHECK_LINES.md replaced ("place NAME home=...",
                     "graph KIND WIDTH HEX") and a trace line without "sum": the referee must call them bad format
The check lines P, G and L are printed exactly as engine/include/tlm/CHECK_LINES.md defines them (the per-tensor P lines
as tlm::placement_line writes them). The ggml side spells the final norm's trace "final--1", as src/model/build.cpp and
the fork's engine do today (the referee reads it as "final"); the engine side prints "final" and " pos P".
Whole traced vectors (TIERLM_TRACE_DIR) are written only for a model whose file name has NVFP4, so the other setup
exercises check L's summary-only path.
"""
import json
import math
import os
import random
import struct
import sys
import time

V = 512
NL, NE, K = 4, 64, 8                         # layers, experts, experts a token
WIDTH = 64                                   # traced vector length
CONTROL = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3}
name = os.path.basename(sys.argv[0]).replace(".py", "")
SLOW = float(os.environ.get("FAKE_SLOW", "1"))
PERT = float(os.environ.get("FAKE_PERTURB", "0")) + (0.05 if os.environ.get("TIERLM_DEVICE") == "cpu" else 0.0)   # (the CPU rounds differently)
JIT = float(os.environ.get("FAKE_JITTER", "0"))
T0 = time.perf_counter()


def logits(ctx):
    h = 2166136261
    for t in ctx[-6:]:
        h = ((h ^ (t + 1)) * 16777619) & 0xffffffff
    rnd = random.Random(h)
    v = [rnd.gauss(0, 2.0) for _ in range(V)]
    v[h % V] += 6.0                           # a clear favourite most of the time
    if PERT:
        for i in range(V):
            v[i] += PERT * math.sin(i * 0.37 + len(ctx))
    if JIT:
        for i in range(V):
            v[i] += JIT * random.gauss(0, 1)
    return v


def argmax(v):
    return max(range(len(v)), key=v.__getitem__)


def read_ids(args):
    ids = []
    for a in args:
        if a.startswith("@"):
            with open(a[1:]) as f:
                ids += [int(x) for x in f.read().split()]
        else:
            ids.append(int(a))
    return ids


def err(s):
    sys.stderr.write(s + "\n")
    sys.stderr.flush()


def timing(what, n, sec):
    if os.environ.get("TIERLM_TIMING"):
        err("time: %s %d tokens %.6f s" % (what, n, sec))


def load(n_ids):
    time.sleep(random.uniform(0.25, 0.45))   # loading: varies from run to run, must never count
    if os.environ.get("TIERLM_TIMING"):
        err("time: load %.6f s" % (time.perf_counter() - T0))
    if os.environ.get("TIERLM_CTX") and not os.environ.get("FAKE_NO_CTX"):
        err("context: %d tokens" % max(int(os.environ["TIERLM_CTX"]), n_ids + 8))
    if os.environ.get("TIERLM_SHOW_PLACEMENT"):
        err("CUDA0: experts, VRAM 20000.00 MiB, RAM 0.00 MiB, KV 40/40, attention 40/40, ffn 40/40 layers in VRAM")
        err("working memory on the GPU: 812.00 MiB")
    if os.environ.get("TIERLM_SHOW_HOMES"):
        err("home weights: vram 20971520000 ram 0 pinned 0 ssd 0 bytes, mode experts")
        for l in range(NL):
            moved = os.environ.get("FAKE_HOMES") and l == 2
            err("home layer %d: ffn %s, hot experts %d" % (l, "split" if moved else "vram", 32 if moved else 0))
        err("home context: %s tokens, kv f16, 123456 bytes" % os.environ.get("TIERLM_CTX", "512"))
        homes_per_tensor()


def homes_per_tensor():
    """CHECK_LINES.md "P": one line per tensor in file order, "home experts" runs after a split one."""
    if os.environ.get("FAKE_OLD_FORMAT"):
        err("place token_embd.weight home=vram dev=0 file_type=12 type=12 layout=file bytes=1048576 pinned=0")
        return
    err("home tensor token_embd.weight vram device 0 pinned 0 layout file file_type 12 type 12 bytes 1048576")
    for l in range(NL):
        err("home tensor blk.%d.attn_q.weight vram device 0 pinned 0 layout q8_from_bf16 file_type 30 type 8 bytes 278528" % l)
        if os.environ.get("FAKE_HOMES") and l == 2:
            err("home tensor blk.%d.ffn_up_exps.weight split device 0 pinned 0 layout file file_type 12 type 12 bytes 9437184" % l)
            err("home experts blk.%d.ffn_up_exps.weight 0-31 vram" % l)
            err("home experts blk.%d.ffn_up_exps.weight 32-63 ram" % l)
        else:
            err("home tensor blk.%d.ffn_up_exps.weight vram device 0 pinned 0 layout file file_type 12 type 12 bytes 9437184" % l)
    err("home tensor output.weight ram device -1 pinned 1 layout file file_type 14 type 14 bytes 430080")


def graphs(spec):
    if not os.environ.get("TIERLM_GRAPH_HASH"):
        return
    tag = os.environ.get("FAKE_GRAPH", "a")
    for kind, n in (("decode", 1),) + ((("check", 3),) if spec else ()):
        h = 1469598103934665603
        for ch in "%s%d%s" % (kind, n, tag):
            h = ((h ^ ord(ch)) * 1099511628211) & 0xffffffffffffffff
        if os.environ.get("FAKE_OLD_FORMAT"):
            err("graph %s %d %016x" % (kind, n, h))
        else:
            err("graph: %s tokens %d nodes %d hash %016x" % (kind, n, 900 + n, h))


def step_time(n, per):
    time.sleep(n * per * SLOW)


def trace_vec(pos, nm, engine):
    rnd = random.Random("%d/%s" % (pos, nm))
    v = [rnd.gauss(0, 1.0) for _ in range(WIDTH)]
    if engine:
        layer = int(nm.rsplit("-", 1)[1]) if nm[-1].isdigit() else NL
        bug = os.environ.get("FAKE_LAYER_BUG")
        nz = random.Random("e%d/%s" % (pos, nm))
        for i in range(WIDTH):
            v[i] += 1e-4 * nz.gauss(0, 1) + 0.1 * PERT * math.sin(i * 0.5)
            if bug is not None and (layer > int(bug) or (layer == int(bug) and nm.startswith("ffn_out"))):
                v[i] += 0.3 * math.cos(i * 0.3)
    return v


def step_traces(pos, model):
    """One decode step's traces, as TIERLM_TRACE (ggml's graph, TIERLM_ENGINE=0) or TIERLM_ENGINE_TRACE print them."""
    ggml = bool(os.environ.get("TIERLM_TRACE")) and os.environ.get("TIERLM_ENGINE") == "0"
    engine = bool(os.environ.get("TIERLM_ENGINE_TRACE")) and os.environ.get("TIERLM_ENGINE") != "0"
    if not (ggml or engine):
        return
    names = ["%s-%d" % (w, l) for l in range(NL) for w in ("attn_out", "ffn_out")] + ["final"]
    if ggml:
        names += ["res-%d" % l for l in range(NL)]               # (ggml names more results than the engine)
    dump = os.environ.get("TIERLM_TRACE_DIR")
    want = {int(x) for x in os.environ.get("TIERLM_TRACE_POS", "").split(",") if x.strip()}
    for nm in names:
        v = trace_vec(pos, nm, engine)
        s = sum(v)
        rms = math.sqrt(sum(x * x for x in v) / len(v))
        shown = "final--1" if nm == "final" and ggml else nm             # (today's spelling on the ggml side)
        if os.environ.get("FAKE_OLD_FORMAT"):
            err("trace %-16s [%d,1,1] %.6g %.6g | last: %.5g %.5g %.5g %.5g" % (shown, WIDTH, s, rms, v[0], v[1], v[2], v[3]))
        elif engine:
            err("trace %-16s [%d,1,1] sum %.6g rms %.6g pos %d | last: %.5g %.5g %.5g %.5g" % (shown, WIDTH, s, rms, pos, v[0], v[1], v[2], v[3]))
        else:
            err("trace %-16s [%d,1,1] sum %.6g rms %.6g | last: %.5g %.5g %.5g %.5g" % (shown, WIDTH, s, rms, v[0], v[1], v[2], v[3]))
        if dump and pos in want and "NVFP4" in os.path.basename(model):
            d = os.path.join(dump, "p%d" % pos)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, shown + ".f32"), "wb") as f:
                f.write(struct.pack("<%df" % len(v), *v))


def routing(t):
    # token t, layer l: experts (4t + 7l + j) % 64, j < 8: neighbours share exactly 4 of 8
    return " | ".join(" ".join(str((4 * t + 7 * l + j) % NE) for j in range(K)) for l in range(NL))


def tokenize(text):
    """The stand-in tokenizer: control tokens as their ids, every other byte b as b % 400 + 100 (as tok_test_main)."""
    out, i = [], 0
    while i < len(text):
        hit = next((s for s in CONTROL if text.startswith(s, i)), None)
        if hit:
            out.append(CONTROL[hit])
            i += len(hit)
            continue
        out += [b % 400 + 100 for b in text[i].encode("utf-8")]
        i += 1
    return out


def logits_main(a):
    if not a or not os.path.isfile(a[0]) or not a[0].endswith(".gguf"):
        err("error: can't open %s (the model file comes first)" % (a[0] if a else "nothing"))
        return 1
    model, a = a[0], a[1:]
    if os.environ.get("TIERLM_TEXT"):
        with open(os.environ["TIERLM_TEXT"], encoding="utf-8") as f:
            text = f.read()
        if not os.environ.get("TIERLM_TEXT_SPECIAL"):
            return 1                              # (not needed by the gate)
        ids = tokenize(text)
        err("TIERLM_TEXT: %d tokens" % len(ids))
        if os.environ.get("TIERLM_IDS_ONLY"):
            print(" ".join(map(str, ids)))
            return 0
    mode = a[0] if a and a[0].startswith("--") else ""
    if mode in ("--gen", "--gen-spec"):
        n, ids = int(a[1]), read_ids(a[2:])
    elif mode == "--step":
        n, ids = 0, read_ids(a[1:])
    else:
        n, ids = 0, read_ids(a)
    load(len(ids) + n)
    if os.environ.get("TIERLM_TRACE") and mode != "--step":
        for l in range(4):
            for what in ("attn_out", "ffn_out"):
                r = 1.0 + 0.1 * l + PERT
                err("trace %-16s [64,%d,1] sum %.6g rms %.6g | last: 0.1 0.2 0.3 0.4" % ("%s-%d" % (what, l), len(ids), r * 3, r))
    if mode in ("--gen", "--gen-spec") and os.environ.get("TIERLM_SAMPLE_RUNS"):
        seed = int(os.environ.get("TIERLM_SAMPLE_SEED", "0"))
        rnd = random.Random(seed * 7919 + (12345 if mode == "--gen-spec" else 777))
        t0 = time.perf_counter()
        step_time(len(ids), 0.0002)
        t1 = time.perf_counter()
        step_time(1, 0.05)
        out = [rnd.randrange(V) for _ in range(n)]
        step_time(n, 0.003)
        timing("prompt", len(ids), t1 - t0)
        timing("reply", n, time.perf_counter() - t1)
        if mode == "--gen-spec":
            steps = n // 2
            if os.environ.get("TIERLM_SAMPLE_SPEC"):
                err("steps %d, drafted %d, accepted %d, lookup %d/%d" % (steps, 2 * steps, n - steps, 2, 9))
            else:
                err("steps %d, drafted %d, accepted %d" % (steps, 2 * steps, n - steps))
        print(",".join(map(str, out)))
        return 0
    if mode in ("--gen", "--gen-spec"):
        graphs(mode == "--gen-spec")
        t0 = time.perf_counter()
        step_time(len(ids), 0.0002)          # the prompt
        t1 = time.perf_counter()
        ctx, out = list(ids), []
        per = 0.004 if mode == "--gen" else 0.0025
        step_time(1, 0.05)                   # the first step's graph capture: must drop out
        for _ in range(n):
            t = argmax(logits(ctx))
            out.append(t)
            ctx.append(t)
        step_time(n, per)
        timing("prompt", len(ids), t1 - t0)
        timing("reply", n, time.perf_counter() - t1)
        if mode == "--gen-spec":
            steps = n * 10 // 24                 # 2.4 tokens a check: accepted = n - steps
            err("steps %d, drafted %d, accepted %d, lookup %d/%d" % (steps, 2 * steps, n - steps, 3, 10))
        sys.stdout.write("".join("%d\n" % t for t in out))
        sys.stdout.flush()
        time.sleep(random.uniform(0.05, 0.08))   # freeing the model
        return 0
    if mode == "--step":
        k = int(os.environ.get("TIERLM_STEP_TOP", "0"))
        mark = os.environ.get("TIERLM_STEP_MARK")
        for t in range(len(ids)):
            if mark:
                err("step-pos %d" % t)
            step_traces(t, model)
            if not k:
                continue
            v = logits(ids[: t + 1])
            m = max(v)
            lse = m + math.log(sum(math.exp(x - m) for x in v))
            order = sorted(range(V), key=lambda i: -v[i])[:k]
            sys.stdout.write("%d %s\n" % (t, " ".join("%d:%.6f" % (i, v[i] - lse) for i in order)))
        if not k:
            sys.stdout.write("".join("%.6g\n" % x for x in logits(ids)))
        return 0
    if os.environ.get("TIERLM_SHOW_ROUTING"):
        for t in range(len(ids)):
            err("routing: " + routing(t))
    t0 = time.perf_counter()
    step_time(len(ids), 0.0002)
    timing("prompt", len(ids), time.perf_counter() - t0)
    sys.stdout.write("".join("%.6g\n" % x for x in logits(ids)))
    return 0


def chat_check_main(a):
    req = json.loads(sys.stdin.read())
    if a[0] == "qwen4-detect":
        sys.stdout.write("1" * len(req))
        return 0
    for c in req:
        eff = c.get("effort") or "high"
        s = "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n" % eff
        for m in c["messages"]:
            s += "<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"])
        sys.stdout.write(s + "<|im_start|>assistant\n<think>\x01")
    return 0


def tok_test_main(a):
    fails = 0
    with open(a[1], encoding="ascii") as f:
        for line in f:
            hx, want = line.rstrip("\n").split("\t")
            text = bytes.fromhex(hx).decode("utf-8")
            parts = text.split("<think>")       # an added token (type 4) is matched in plain text too
            got = []
            for i, part in enumerate(parts):
                got += ([3] if i else []) + [b % 400 + 100 for b in part.encode("utf-8")]
            fails += 1
            print('FAIL "%s"\n  want: %s \n  got:  %s \n  round-trip: ok' % (text, want, " ".join(map(str, got))))
    print("0 passed, %d failed (vocab %d)" % (fails, V))
    return 1


def run_main(a):
    n = int(a[a.index("-n") + 1])
    time.sleep(0.3)
    err("prompt: 40 tokens in 0.01s")
    step_time(n, 0.004)
    err("\nprompt 3999.0 tok/s | generation: %d tokens in %.1fs (%.2f tok/s)" % (n, n * 0.004 * SLOW, 1 / (0.004 * SLOW)))
    print("generated text")
    return 0


if __name__ == "__main__":
    fn = {"tierlm-logits": logits_main, "tierlm-chat-check": chat_check_main, "tierlm-tok-test": tok_test_main, "tierlm-run": run_main}
    sys.exit(fn[name](sys.argv[1:]))
