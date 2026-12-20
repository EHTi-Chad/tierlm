#!/usr/bin/env python3
"""Runs the whole gate (gate/gate.py) against stand-in tools and models, with no GPU: checks that the reference is
captured, that an inaccurate candidate fails before its speed is reported, that a slower one is called slower and a
faster one accepted, and that the results files are written. Linux/macOS (the stand-ins are scripts).
    python3 rebuild/referee/selftest/selftest.py
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gate"))
from gguf_meta import write_minimal  # noqa: E402


def main():
    tmp = tempfile.mkdtemp(prefix="referee-selftest-")
    bin_dir = os.path.join(tmp, "bin")
    os.makedirs(bin_dir)
    for n in ("tierlm-logits", "tierlm-chat-check", "tierlm-tok-test", "tierlm-run"):
        p = os.path.join(bin_dir, n)
        shutil.copy(os.path.join(HERE, "fake_tierlm.py"), p)
        os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
    toks = ["tok%d" % i for i in range(512)]
    types = [1] * 512
    for i, s in ((1, "<|im_start|>"), (2, "<|im_end|>"), (3, "<think>")):
        toks[i], types[i] = s, 3
    models = os.path.join(tmp, "Models", "pub")
    os.makedirs(models)
    for f in ("Qwen4-35B-A3B-NVFP4.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"):
        write_minimal(os.path.join(models, f), {"general.architecture": "qwen4exp", "tokenizer.ggml.tokens": toks,
                                                "tokenizer.ggml.token_type": types, "tokenizer.chat_template": "x"})
    cands = os.path.join(tmp, "candidates.txt")
    with open(cands, "w") as f:
        f.write("# test candidates\nfaster | FAKE_SLOW=0.6 | should be accepted\nslower | FAKE_SLOW=1.5 | should be called slower\n"
                "wrong | FAKE_PERTURB=1.5 | should fail accuracy\nprecise | FAKE_PERTURB=0.05 | differs from the GPU reference, matches the CPU one\n")
    env = dict(os.environ, GATE_BIN=bin_dir, REFEREE_HOME=os.path.join(tmp, "home"), MODELS_ROOT=os.path.join(tmp, "Models"),
               MODEL_NVFP4="FILL_IN", MODEL_Q4KXL="FILL_IN", CANDIDATES_FILE=cands, REPS="3", REPLY_TOKENS="300", N_ACC="48",
               FAMILIES="0", PROMPT_SHORT_IDS="64")
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "gate", "gate.py")], env=env, capture_output=True, text=True)
    print(r.stdout[-3000:])
    if r.returncode != 0:
        print(r.stderr[-3000:])
        return fail("gate.py exited %d" % r.returncode)
    latest = os.path.join(tmp, "home", "results", "latest")
    with open(os.path.join(latest, "gate-results.json")) as f:
        R = json.load(f)
    rows = {(x["yardstick"], x["candidate"]): x for x in R["rows"]}
    checks = [
        ("4 yardsticks x 5 candidates", len(rows) == 20),
        ("baseline passes its own reference", all(rows[(y, "baseline")]["accuracy_pass"] for y in ("Y1", "Y2", "Y3", "Y4"))),
        ("'wrong' fails accuracy everywhere", all(not rows[(y, "wrong")]["accuracy_pass"] for y in ("Y1", "Y2", "Y3", "Y4"))),
        ("'wrong' has no speed", all(rows[(y, "wrong")]["reply_tps"] is None for y in ("Y1", "Y2", "Y3", "Y4"))),
        ("'slower' flagged slower on Y2", rows[("Y2", "slower")]["gates"].get("no_regress_reply") == "FAIL"),
        ("'faster' not flagged", rows[("Y2", "faster")]["gates"].get("no_regress_reply") == "PASS"),
        ("Y2 plain reply ~250 tok/s (stand-in: 4 ms a token)", 200 < (rows[("Y2", "baseline")]["reply_tps"] or 0) < 270),
        ("Y1 guessing reply ~400 tok/s (2.5 ms)", 330 < (rows[("Y1", "baseline")]["reply_tps"] or 0) < 420),
        ("verdict names 'faster' ACCEPT", "faster: ACCEPT" in R.get("verdict", "")),
        ("'precise' fails the GPU reference alone", R["accuracy"]["nvfp4"]["precise"]["steptop"]["pass"] is False),
        ("'precise' passes: closer to the CPU reference", rows[("Y2", "precise")]["accuracy_pass"]),
        ("'wrong' is further from the CPU reference", R["accuracy"]["nvfp4"]["wrong"]["vs_cpu"]["mean_dlp"] > R["accuracy"]["nvfp4"]["baseline"]["vs_cpu"]["mean_dlp"]),
        ("reference saved", os.path.isfile(os.path.join(tmp, "home", "reference", "nvfp4", "meta.json"))),
        ("markdown written", os.path.getsize(os.path.join(latest, "gate-results.md")) > 1000),
    ]
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print("%s  %s" % ("ok  " if ok else "FAIL", n))
    print("files in", latest)
    # a second run must reuse the saved reference
    r2 = subprocess.run([sys.executable, os.path.join(HERE, "..", "gate", "gate.py")], env=dict(env, YARDSTICKS="Y2", REPS="1",
                        CANDIDATES_FILE=os.path.join(tmp, "none.txt"), GATE_SRC=os.path.abspath(os.path.join(HERE, "..", "..", ".."))),
                        capture_output=True, text=True)
    reused = "capturing the reference" not in r2.stdout and r2.returncode == 0
    with open(os.path.join(latest, "gate-results.json")) as f:
        R2 = json.load(f)
    fz = len((R2.get("fences") or {}).get("fences", [])) == 3
    print("%s  fence summary in the results" % ("ok  " if fz else "FAIL"))
    if not fz:
        bad.append("fences")
    print("%s  second run reuses the reference" % ("ok  " if reused else "FAIL"))
    if not reused:
        bad.append("reuse")
    return fail(", ".join(bad)) if bad else (print("SELFTEST PASS") or 0)


def fail(msg):
    print("SELFTEST FAIL: " + msg)
    return 1


if __name__ == "__main__":
    sys.exit(main())
