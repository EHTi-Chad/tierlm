#!/usr/bin/env python3
"""A stand-in for tierlm's tools (self-test only): the same command lines and output formats as tools/logits.cpp,
tools/run.cpp, tools/chat_check.cpp and tools/tok_test.cpp, with a made-up deterministic "model". Installed under the
tools' names by selftest.py. Switches for the candidates in the self-test:
  FAKE_SLOW=f       every step takes f times as long
  FAKE_PERTURB=x    adds x * a fixed pattern to the logits (an inaccurate kernel)
  FAKE_JITTER=x     adds x * random noise to the logits (a nondeterministic one)
"""
import json
import math
import os
import random
import sys
import time

V = 512
name = os.path.basename(sys.argv[0]).replace(".py", "")
SLOW = float(os.environ.get("FAKE_SLOW", "1"))
PERT = float(os.environ.get("FAKE_PERTURB", "0")) + (0.05 if os.environ.get("TIERLM_DEVICE") == "cpu" else 0.0)   # (the CPU rounds differently)
JIT = float(os.environ.get("FAKE_JITTER", "0"))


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


def load():
    time.sleep(random.uniform(0.25, 0.45))   # loading: varies from run to run, must never count
    if os.environ.get("TIERLM_SHOW_PLACEMENT"):
        err("CUDA0: experts, VRAM 20000.00 MiB, RAM 0.00 MiB, KV 40/40, attention 40/40, ffn 40/40 layers in VRAM")
        err("working memory on the GPU: 812.00 MiB")


def err(s):
    sys.stderr.write(s + "\n")
    sys.stderr.flush()


def step_time(n, per):
    time.sleep(n * per * SLOW)


def logits_main(a):
    mode = a[0] if a and a[0].startswith("--") else ""
    if mode in ("--gen", "--gen-spec"):
        n, ids = int(a[1]), read_ids(a[2:])
    elif mode == "--step":
        n, ids = 0, read_ids(a[1:])
    else:
        n, ids = 0, read_ids(a)
    load()
    if os.environ.get("TIERLM_TRACE"):
        for l in range(4):
            for what in ("attn_out", "ffn_out"):
                r = 1.0 + 0.1 * l + PERT
                err("trace %-16s [64,%d,1] sum %.6g rms %.6g | last: 0.1 0.2 0.3 0.4" % ("%s-%d" % (what, l), len(ids), r * 3, r))
    if mode in ("--gen", "--gen-spec"):
        step_time(len(ids), 0.0002)          # the prompt
        ctx, out = list(ids), []
        per = 0.004 if mode == "--gen" else 0.0025
        step_time(1, 0.05)                   # the first step's graph capture: must drop out
        for _ in range(n):
            t = argmax(logits(ctx))
            out.append(t)
            ctx.append(t)
        step_time(n, per)
        if mode == "--gen-spec":
            err("steps %d, drafted %d, accepted %d, lookup %d/%d" % (n // 2, n, int(n * 0.7), 3, 10))
        sys.stdout.write("".join("%d\n" % t for t in out))
        sys.stdout.flush()
        time.sleep(random.uniform(0.05, 0.08))   # freeing the model
        return 0
    if mode == "--step":
        k = int(os.environ.get("TIERLM_STEP_TOP", "0"))
        for t in range(len(ids)):
            v = logits(ids[: t + 1])
            m = max(v)
            lse = m + math.log(sum(math.exp(x - m) for x in v))
            order = sorted(range(V), key=lambda i: -v[i])[:k]
            sys.stdout.write("%d %s\n" % (t, " ".join("%d:%.6f" % (i, v[i] - lse) for i in order)))
        return 0
    step_time(len(ids), 0.0002)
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
            got = [b % 400 + 100 for b in text.encode("utf-8")]
            if text.startswith("<think>"):        # an added token (type 4) is matched in plain text too
                got = [3] + [b % 400 + 100 for b in text[7:].encode("utf-8")]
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
