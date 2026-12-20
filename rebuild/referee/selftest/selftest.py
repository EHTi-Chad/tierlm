#!/usr/bin/env python3
"""Runs the whole gate (gate/gate.py) against stand-in tools and models, with no GPU: checks that the reference is
captured, that an inaccurate candidate fails before its speed is reported, that a slower one is called slower and a
faster one accepted, that check L names a layer that went wrong without changing the tokens, that a declared-identical
candidate with another graph fails check G, the guessing figures (tokens and ms a check, the seeded sampled reply), the
context and tool timer, the expert overlap, and that the results files are written. Then the pieces on their own: the
C:\\tierlm guard, checks P / G / L on made-up inputs, and the Q1_0 / Q2_0 reference decoders.
Linux/macOS (the stand-ins are scripts).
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
        f.write("# test candidates\nfaster | FAKE_SLOW=0.6 | should be accepted | expect: P G\nslower | FAKE_SLOW=1.5 | should be called slower\n"
                "wrong | FAKE_PERTURB=1.5 | should fail accuracy\nprecise | FAKE_PERTURB=0.05 | differs from the GPU reference, matches the CPU one\n"
                "layerbug | FAKE_LAYER_BUG=2 | the engine's layer 2 goes wrong, the tokens don't: check L must catch it\n"
                "regraph | FAKE_GRAPH=b | declares identical graphs but has another | expect: G\n")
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
    A = R["accuracy"]
    y1, y2 = rows[("Y1", "baseline")], rows[("Y2", "baseline")]
    ov = (R.get("overlap") or {}).get("nvfp4") or {}
    checks = [
        ("4 yardsticks x 7 candidates", len(rows) == 28),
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
        ("check L's ggml side saved with the reference", os.path.isfile(os.path.join(tmp, "home", "reference", "nvfp4", "layers", "steps.json.gz"))),
        ("check L: baseline engine matches ggml, whole vectors (NVFP4)", A["nvfp4"]["baseline"]["layers"]["pass"] and A["nvfp4"]["baseline"]["layers"]["compared_whole"] > 0
         and A["nvfp4"]["baseline"]["layers"]["level"].startswith("whole vectors")),
        ("check L: summary-only path on the other setup", A["q4kxl"]["baseline"]["layers"]["pass"] and A["q4kxl"]["baseline"]["layers"]["level"] == "summary only"),
        ("check L: 'layerbug' fails, names ffn_out-2, tokens untouched", not A["nvfp4"]["layerbug"]["pass"] and A["nvfp4"]["layerbug"]["gen"]["pass"]
         and A["nvfp4"]["layerbug"]["steptop"]["pass"] and (A["nvfp4"]["layerbug"]["layers"]["first_bad"] or {}).get("name") == "ffn_out-2"),
        ("check L: 'layerbug' fails on the summary path too", not A["q4kxl"]["layerbug"]["layers"]["pass"]),
        ("'layerbug' gets no speed", rows[("Y2", "layerbug")]["reply_tps"] is None),
        ("check G: 'regraph' rejected (declared G)", not A["nvfp4"]["regraph"]["pass"] and A["nvfp4"]["regraph"]["structure"]["G"]["state"] == "differs"),
        ("checks P/G: 'faster' identical and passes", A["nvfp4"]["faster"]["structure"]["P"]["state"] == "same"
         and A["nvfp4"]["faster"]["structure"]["G"]["state"] == "same" and A["nvfp4"]["faster"]["structure"]["pass"]),
        ("Y1 tokens a check ~2.4 (1 + accepted/steps)", 2.3 < (y1.get("tokens_per_check") or 0) < 2.5),
        ("Y1 ms a check ~6.0 (2.5 ms x 2.4)", 5.3 < (y1.get("ms_per_check") or 0) < 6.8),
        ("Y1 seeded sampled reply ~333 tok/s, 2 tokens a check", 280 < (y1.get("sampled_reply_tps") or 0) < 380
         and abs(((y1.get("sampled") or {}).get("tokens_per_check") or 0) - 2.0) < 0.01 and not y1.get("sampled_note")),
        ("speed from the tool's own timer", y1.get("timer") == "tool" and y2.get("timer") == "tool"),
        ("runs reserve the 256K context", y1.get("context") == 262144 and y2.get("context") == 262144),
        ("expert overlap: neighbours share half, 4 tokens read 20", ov.get("ok") and abs(ov["mean"]["shared"] - 0.5) < 1e-9
         and abs(ov["mean"]["union_4"] - 20) < 1e-9),
        ("Y1 ids from tierlm-logits's parse_special, equal to the split method", "same ids" in R["models"]["nvfp4"].get("tokenized_by", "")),
        ("markdown written", os.path.getsize(os.path.join(latest, "gate-results.md")) > 1000),
    ]
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print("%s  %s" % ("ok  " if ok else "FAIL", n))
    print("files in", latest)
    # a second run must reuse the saved reference
    r2 = subprocess.run([sys.executable, os.path.join(HERE, "..", "gate", "gate.py")], env=dict(env, YARDSTICKS="Y2", REPS="1", FAKE_NO_CTX="1",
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
    noctx = any("ignores TIERLM_CTX" in n for n in R2.get("notes", []))
    print("%s  a build without TIERLM_CTX is noted" % ("ok  " if noctx else "FAIL"))
    if not noctx:
        bad.append("no-ctx note")
    r3 = subprocess.run([sys.executable, os.path.join(HERE, "..", "gate", "gate.py")], env=dict(env, REFEREE_HOME="C:/TierLM/sub/"),
                        capture_output=True, text=True)
    guard = r3.returncode != 0 and "C:\\tierlm" in (r3.stderr + r3.stdout) and not os.path.exists("C:")
    print("%s  gate.py refuses a home inside C:\\tierlm" % ("ok  " if guard else "FAIL"))
    if not guard:
        bad.append("guard")
    bad += units()
    return fail(", ".join(bad)) if bad else (print("SELFTEST PASS") or 0)


def units():
    """The pieces on their own, on made-up inputs."""
    import gate as G
    import layers
    import overlap
    import structure
    sys.path.insert(0, os.path.join(HERE, "..", "parity"))
    import ref_decoders
    bad = []

    def ok(name, cond):
        print("%s  %s" % ("ok  " if cond else "FAIL", name))
        if not cond:
            bad.append(name)

    inside = ["C:\\tierlm", "c:\\TIERLM\\", "C:/tierlm", "C:/tierlm/", "C:\\tierlm\\build", "C:\\dev\\..\\tierlm\\x",
              "\\\\?\\C:\\tierlm", "C:\\\\tierlm\\\\", "\"C:\\tierlm\""]
    outside = ["C:\\tierlm-rebuild", "C:\\dev\\referee", "C:\\tierlmx", "D:\\tierlm", "C:\\dev\\tierlm", ""]
    ok("C:\\tierlm guard: %d spellings inside caught, %d others allowed" % (len(inside), len(outside)),
       all(G.under_running_copy(p) for p in inside) and not any(G.under_running_copy(p) for p in outside))
    base = {"ok": True, "placement": ["CUDA0: a"], "homes": ["home layer 0: ffn vram, hot experts 0"], "graphs": [("decode", 1, 900, "ab")]}
    moved = dict(base, homes=["home layer 0: ffn split, hot experts 32"])
    r = structure.compare(base, moved, [])
    ok("check P: a moved layer is reported, not judged when undeclared", r["P"]["state"] == "differs" and r["pass"])
    ok("check P: fails when declared", not structure.compare(base, moved, ["P"])["pass"])
    ok("check G: no hook reported as such", structure.compare(dict(base, graphs=[]), dict(base, graphs=[]), ["G"])["G"]["state"] == "no hook")
    g = {"steps": {0: {"ffn_out-0": ("[4,1,1]", 1.0, 1.0, [1, 0, 0, 0])}, 1: {"ffn_out-0": ("[4,1,1]", 1.0, 1.0, [1, 0, 0, 0])}},
         "final": [0.0, 1.0, 2.0], "dump": "/nonexistent"}
    e = {"ok": True, "steps": {0: g["steps"][0]}, "final": [0.0, 1.0, 2.0], "dump": "/nonexistent"}
    r = layers.compare(g, e, {})
    ok("check L: a position the engine skipped fails", not r["pass"] and r["missing_positions"] == [1])
    r = layers.compare(g, {"ok": True, "steps": {}, "final": [], "dump": "", "notes": ["engine: not used for this model (x)"]}, {})
    ok("check L: no engine trace is a skip, with the engine's reason", r["pass"] and r.get("skipped") and "not used" in r["why"])
    rows = [[frozenset({1, 2}), frozenset()], [frozenset({2, 3}), frozenset()], [frozenset({3, 4}), frozenset()]]
    o = overlap.overlap(rows)
    ok("overlap: layers without experts left out, shared 0.5", o["ok"] and len(o["layers"]) == 1 and abs(o["mean"]["shared"] - 0.5) < 1e-9)
    ok("Q1_0 / Q2_0 reference decoders: hand-made blocks", ref_decoders.selfcheck() == [])
    return bad


def fail(msg):
    print("SELFTEST FAIL: " + msg)
    return 1


if __name__ == "__main__":
    sys.exit(main())
