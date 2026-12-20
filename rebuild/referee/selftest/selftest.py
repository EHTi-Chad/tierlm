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
    for f in ("Qwen4-35B-A3B-NVFP4.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", "Qwen4-35B-A3B-Q4_K_M.gguf"):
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
    # gate.sh's yardsticks (Y5 at 128K, Y7 experts in RAM at 32K, Y8 128K with 8-bit context memory and its 60 tok/s goal)
    r4 = subprocess.run([sys.executable, os.path.join(HERE, "..", "gate", "gate.py")], env=dict(env, YARDSTICKS="Y5 Y7 Y8", REPS="1",
                        REPLY_TOKENS="96", CANDIDATES_FILE=os.path.join(tmp, "none.txt"), REFEREE_HOME=os.path.join(tmp, "home-linux"),
                        CPU_REFERENCE="0", LAYERS="0", STRUCTURE="0", OVERLAP="0"), capture_output=True, text=True)
    R4 = {}
    if r4.returncode == 0:
        with open(os.path.join(tmp, "home-linux", "results", "latest", "gate-results.json")) as f:
            R4 = json.load(f)
    rw = {x["yardstick"]: x for x in R4.get("rows", [])}
    st4 = R4.get("setups", {})
    y58 = (r4.returncode == 0 and set(rw) == {"Y5", "Y7", "Y8"} and all(rw[y]["accuracy_pass"] and rw[y]["reply_tps"] for y in rw)
           and rw["Y5"].get("context") == 131072 and rw["Y7"].get("context") == 32768 and rw["Y8"].get("context") == 131072
           and st4["q4km-ram"]["env"].get("TIERLM_SPLIT") == "experts" and st4["q4km-ram"]["spec_env"].get("TIERLM_LOOKUP") == "4"
           and st4["q4km-128k-q8kv"]["env"].get("TIERLM_KV_TYPE") == "q8_0" and rw["Y8"]["gates"].get("target_reply") == "PASS"
           and "Q4_K_M" in R4["models"]["q4km"]["path"])
    print("%s  Y5 / Y7 / Y8 (gate.sh's): contexts 128K / 32K / 128K, experts in RAM, q8_0 context memory, Y8 goal judged" % ("ok  " if y58 else "FAIL"))
    if not y58:
        print(r4.stdout[-1500:], r4.stderr[-1500:])
        bad.append("Y5-Y8")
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
    contract_formats(ok, structure, layers)
    return bad


ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CHECK_LINES_MD = os.path.join(ROOT, "engine", "include", "tlm", "CHECK_LINES.md")
# CHECK_LINES.md's placeholders -> a value of the right kind, word by word (the doc's templates must then parse)
PLACEHOLDERS = {"NAME": "blk.0.ffn_up_exps.weight", "HOME": "vram", "D": "0", "P": "0", "LAYOUT": "file", "F": "12", "T": "12",
                "B": "4096", "FIRST-LAST": "0-7", "KIND": "decode", "N": "1", "M": "917", "H": "00ab00cd00ef0012",
                "[n0,n1,n2]": "[64,1,1]", "S": "1.5", "R": "0.25", "a": "0.1", "b": "-0.2", "c": "3e-05", "d": "4"}


def _doc_lines():
    """(templates, examples) from CHECK_LINES.md's code blocks: lines starting like a P, G or L line."""
    with open(CHECK_LINES_MD, encoding="utf-8") as f:
        text = f.read()
    blocks = text.split("```")[1::2]
    lines = [l.strip() for b in blocks for l in b.splitlines() if l.strip().startswith(("home tensor", "home experts", "graph:", "trace "))]
    templ = [l for l in lines if " NAME " in l or "KIND" in l]
    return templ, [l for l in lines if l not in templ]


def _fill(line):
    out = []
    for w in line.split(" "):
        if w == "HOME" and line.startswith("home experts"):
            out.append("ram")
        else:
            out.append(PLACEHOLDERS.get(w, w))
    return " ".join(out)


def contract_formats(ok, structure, layers):
    """R3: the referee reads exactly CHECK_LINES.md's P, G and L lines, and what the contract's helpers write."""
    import check_lines as C
    import tempfile as tf
    ok2 = ok

    templ, examples = _doc_lines()
    filled = [_fill(t) for t in templ]
    kinds = {"P tensor": [C.P_TENSOR.match(l) for l in filled if l.startswith("home tensor")],
             "P experts": [C.P_EXPERTS.match(l) for l in filled if l.startswith("home experts")],
             "G": [C.parse_graph_line(l) for l in filled if l.startswith("graph:")],
             "L": [C.parse_trace_line(l) for l in filled if l.startswith("trace ")]}
    ok("CHECK_LINES.md templates (P tensor, P experts, G, L with pos) parse: %s" % ", ".join("%s %d" % (k, len(v)) for k, v in kinds.items()),
       all(v and all(v) for v in kinds.values()))
    homes, tensors, errs = C.read_homes(examples)
    ok("CHECK_LINES.md's example (a split tensor and its runs) reads without errors", len(examples) >= 3 and not errs and
       tensors and tensors[0]["home"] == "split" and len(tensors[0].get("runs", [])) == 2)
    # what tlm::placement_line / placement_experts_line (engine/include/tlm/tensor.h) actually write
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        ok("contract helpers' P lines (skipped: no C++ compiler)", True)
    else:
        d = tf.mkdtemp(prefix="referee-p-")
        src = os.path.join(d, "p.cpp")
        with open(src, "w") as f:
            f.write('#include "tlm/tensor.h"\n#include <cstdio>\nusing namespace tlm;\nint main() {\n'
                    '  TensorDesc a; a.name = "token_embd.weight"; a.home = Home::Vram; a.device = 0; a.file_type = T_Q4_K; a.type = T_Q4_K; a.bytes = 1048576;\n'
                    '  TensorDesc b; b.name = "output.weight"; b.home = Home::Ram; b.pinned = true; b.layout = Layout::Q8FromBf16; b.file_type = T_BF16; b.type = T_Q8_0; b.bytes = 99;\n'
                    '  TensorDesc c; c.name = "blk.3.ffn_up_exps.weight"; c.home = Home::Split; c.device = 0; c.bytes = 150994944;\n'
                    '  std::puts(placement_line(a).c_str()); std::puts(placement_line(b).c_str()); std::puts(placement_line(c).c_str());\n'
                    '  std::puts(placement_experts_line(c, 0, 95, Home::Vram).c_str()); std::puts(placement_experts_line(c, 96, 127, Home::Ssd).c_str());\n'
                    '}\n')
        exe = os.path.join(d, "p")
        r = subprocess.run([cxx, "-std=c++17", "-I", os.path.join(ROOT, "engine"), "-I", os.path.join(ROOT, "engine", "include"), src, "-o", exe],
                           capture_output=True, text=True)
        out = subprocess.run([exe], capture_output=True, text=True).stdout.splitlines() if r.returncode == 0 else []
        h, t, e = C.read_homes(out)
        ok2("contract helpers' P lines (tensor.h, compiled here) read without errors: %d lines, %d tensors" % (len(h), len(t)),
            r.returncode == 0 and len(h) == 5 and len(t) == 3 and not e)
        if r.returncode != 0:
            print(r.stderr[-800:])
    # the stand-in run as the gate runs it: every P, G, L line in the contract format; the contract v2 lines refused
    fake = os.path.join(HERE, "fake_tierlm.py")
    d = tf.mkdtemp(prefix="referee-fmt-")
    model = os.path.join(d, "x.gguf")
    open(model, "wb").close()
    ids = os.path.join(d, "ids.txt")
    with open(ids, "w") as f:
        f.write("1 5 9 13\n")
    base_env = dict(os.environ, TIERLM_SHOW_HOMES="1", TIERLM_GRAPH_HASH="1", FAKE_HOMES="1")

    def as_logits(extra, mode):        # (fake_tierlm.py picks its role from its file name)
        exe = os.path.join(d, "tierlm-logits")
        if not os.path.exists(exe):
            shutil.copy(fake, exe)
        r = subprocess.run([sys.executable, exe, model] + mode + ["@" + ids], env=dict(base_env, **extra), capture_output=True, text=True)
        return r.stderr.splitlines()

    spec = as_logits({}, ["--gen-spec", "4"])
    h, t, pe = C.read_homes(spec)
    g, ge = C.read_graphs(spec)
    eng = as_logits({"TIERLM_ENGINE_TRACE": "1", "TIERLM_STEP_MARK": "1"}, ["--step"])
    ggm = as_logits({"TIERLM_TRACE": "1", "TIERLM_ENGINE": "0", "TIERLM_STEP_MARK": "1"}, ["--step"])
    tr_e = [C.parse_trace_line(l) for l in eng if l.startswith("trace ")]
    tr_g = [C.parse_trace_line(l) for l in ggm if l.startswith("trace ")]
    ok2("stand-in P lines in the contract format: %d tensors, a split one with 2 runs, no errors" % len(t),
        len(t) == 2 + 2 * 4 and not pe and any(len(x.get("runs", [])) == 2 for x in t))
    ok2("stand-in G lines in the contract format: %d graphs, no errors" % len(g), len(g) == 2 and not ge)
    ok2("stand-in L lines in the contract format: engine prints pos, ggml's final--1 read as final",
        tr_e and all(tr_e) and all(x["pos"] is not None for x in tr_e) and tr_g and all(tr_g) and
        any(x["name"] == "final" and x["raw_name"] == "final--1" for x in tr_g) and not C.trace_errors(eng + ggm))
    old_spec = as_logits({"FAKE_OLD_FORMAT": "1"}, ["--gen-spec", "4"])
    old_eng = as_logits({"FAKE_OLD_FORMAT": "1", "TIERLM_ENGINE_TRACE": "1"}, ["--step"])
    ok2("contract v2 lines refused: P %d, G %d, L %d format errors" % (len(C.read_homes(old_spec)[2]), len(C.read_graphs(old_spec)[1]),
                                                                       len(C.trace_errors(old_eng))),
        C.read_homes(old_spec)[2] and C.read_graphs(old_spec)[1] and C.trace_errors(old_eng))
    # the checks themselves on a format error
    good = {"ok": True, "placement": [], "homes": h, "tensors": len(t), "graphs": g, "p_errors": [], "g_errors": []}
    hb, tb, peb = C.read_homes(old_spec)
    gb, geb = C.read_graphs(old_spec)
    badc = dict(good, homes=hb, graphs=gb, p_errors=peb, g_errors=geb)
    r = structure.compare(good, badc, ["P", "G"])
    ok2("checks P/G: a candidate in the old format is 'bad format' and fails when declared",
        r["P"]["state"] == "bad format" and r["G"]["state"] == "bad format" and not r["pass"])
    ok2("checks P/G: identical contract-format runs are 'same'", structure.compare(good, good, ["P", "G"])["pass"])
    lr = layers.compare({"steps": {0: {"final": ("[4,1,1]", 1.0, 1.0, [1, 0, 0, 0])}}, "final": [0.0], "dump": ""},
                        {"ok": True, "steps": {0: {"final": ("[4,1,1]", 1.0, 1.0, [1, 0, 0, 0])}}, "final": [0.0], "dump": "",
                         "format_errors": C.trace_errors(old_eng)}, {})
    ok2("check L: trace lines not in the L format fail the check", not lr["pass"] and "L format" in lr["why"])
    weird = ["home tensor x vram device 0 pinned 0 layout file type 12 bytes 5", "home experts x 0-3 vram", "graph: decode tokens 1 nodes 3 hash ABCDEF0012345678",
             "home tensor y split device 0 pinned 0 layout file file_type 1 type 1 bytes 8", "home experts y 1-3 vram"]
    ok2("P/G: a missing field, an orphan run, upper-case hash, a run not starting at 0 are each refused",
        len(C.read_homes(weird)[2]) == 3 and len(C.read_graphs(weird)[1]) == 1)
    return []


def fail(msg):
    print("SELFTEST FAIL: " + msg)
    return 1


if __name__ == "__main__":
    sys.exit(main())
