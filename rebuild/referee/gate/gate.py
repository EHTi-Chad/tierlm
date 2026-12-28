"""tierlm's referee: accuracy first, then speed, for the baseline and every candidate, on the yardsticks this PC runs.

Normally started by gate.bat, which builds tierlm and passes its settings as environment variables (see the top of
gate.bat). By hand:
    python gate.py --bin C:\\dev\\tierlm-rebuild\\build-gate-cu12.9 --src C:\\dev\\tierlm-rebuild
Writes gate-results.md and gate-results.json (and gate-log.txt with every command) into a new folder under
RESULTS_DIR, and copies the two results files to RESULTS_DIR\\latest.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import accuracy  # noqa: E402
import layers  # noqa: E402
import machine  # noqa: E402
import measure  # noqa: E402
import overlap  # noqa: E402
import report  # noqa: E402
import structure  # noqa: E402
from report import YARDSTICKS  # noqa: E402
from gguf_meta import read_kv  # noqa: E402
from tools import Tools, parse_ids, parse_routing, write_ids  # noqa: E402

REFEREE = os.path.dirname(HERE)
with open(os.path.join(REFEREE, "prompts", "y1.txt"), encoding="utf-8") as _f:
    Y1_TEXT = _f.read().strip()             # PLAN.md's Y1 prompt, word for word

FIND = {"nvfp4": "*Qwen4*35B*A3B*NVFP4*.gguf", "q4kxl": "*Qwen4*35B*A3B*UD-Q4_K_XL*.gguf", "q4km": "*Qwen4*35B*A3B*Q4_K_M*.gguf"}
MODEL_VAR = {"nvfp4": "MODEL_NVFP4", "q4kxl": "MODEL_Q4KXL", "q4km": "MODEL_Q4KM"}
# setup -> model, VRAM limit (MB, 0 none), default context (CTX_<SETUP> overrides; 0 = CTX), extra environment, whether
# the experts sit (partly) in RAM (then SPEC_ENV_SPLIT is added, as tierlm-server lowers its lookup there)
SETUPS = {
    "nvfp4": ("nvfp4", 0, 0, {}, False),
    "q4kxl": ("q4kxl", 0, 0, {}, False),
    "q4kxl-16g": ("q4kxl", "Y4_VRAM_MB", 0, {}, True),
    "q4kxl-128k": ("q4kxl", 0, 131072, {}, False),                                   # Y5: RTX 5080, 128K
    "q4km-ram": ("q4km", 0, 32768, {"TIERLM_SPLIT": "experts"}, True),             # Y6 / Y7: experts in RAM, 32K
    "q4km-128k-q8kv": ("q4km", 0, 131072, {"TIERLM_KV_TYPE": "q8_0"}, False),      # Y8: 128K, 8-bit context memory
}


def env(name, default=None):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def env_int(name, default):
    return int(env(name, default))


PROGRESS = []                               # (the results folder's gate-progress.txt, once it exists)


def say(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if PROGRESS:
        with open(PROGRESS[0], "a", encoding="utf-8") as f:
            f.write(line + "\n")


def parse_env_list(s):
    out = {}
    for part in (s or "").split():
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


RUNNING_COPY = "c:\\tierlm"


def under_running_copy(path):
    """True when path is C:\\tierlm or inside it, however written (case, / or \\, trailing separators, .., a \\\\?\\
    prefix). The copy Chad runs is never written to (gate.bat checks the same before it starts)."""
    if not path:
        return False
    p = str(path).replace("/", "\\").strip().strip('"')
    if p.startswith("\\\\?\\") or p.startswith("\\\\.\\"):
        p = p[4:]
    parts = []
    for part in p.split("\\"):
        if part in ("", "."):
            continue
        if part == "..":
            if len(parts) > 1:
                parts.pop()
            continue
        parts.append(part)
    norm = "\\".join(parts).lower()
    return norm == RUNNING_COPY or norm.startswith(RUNNING_COPY + "\\")


def load_candidates(path):
    """candidates.txt: "name | VAR=value ... | note | expect: P G" (the 4th field optional: checks the candidate declares
    it passes, structure.py)."""
    cands = [{"name": "baseline", "env": {}, "note": "the current default path", "expect": []}]
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split("|")]
                name = parts[0]
                if name == "baseline" or any(c["name"] == name for c in cands):
                    continue
                exp = parts[3].split(":", 1)[-1].split() if len(parts) > 3 else []
                cands.append({"name": name, "env": parse_env_list(parts[1] if len(parts) > 1 else ""),
                              "note": parts[2] if len(parts) > 2 else "", "expect": [x.upper() for x in exp if x.upper() in ("P", "G")]})
    return cands


def find_model(setting, pattern, root):
    """The setting if it names a file; else the one file under root matching pattern (draft and vision files left out;
    a split model's first part)."""
    if setting and "FILL_IN" not in setting and os.path.isfile(setting):
        return setting, None
    hits = []
    for p in glob.glob(os.path.join(root, "**", pattern), recursive=True):
        low = p.lower().replace("\\", "/")
        base = os.path.basename(low)
        if base.startswith(("mtp-", "mmproj")) or "/mtp/" in low or "/mmproj/" in low:
            continue
        if "-of-" in base and "-00001-of-" not in base:
            continue
        hits.append(p)
    if len(hits) == 1:
        return hits[0], "found by searching %s for %s" % (root, pattern)
    if not hits:
        return None, "no file: set it in gate.bat or gate.sh (searched %s for %s)" % (root, pattern)
    return None, "%d files match %s, set one in gate.bat or gate.sh: %s" % (len(hits), pattern, "; ".join(hits[:6]))


def file_sig(path):
    st = os.stat(path)
    return {"path": path, "bytes": st.st_size, "mtime": int(st.st_mtime)}


def ids_hash(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()[:16]


def main():
    for stream in (sys.stdout, sys.stderr):           # (a Windows console that can't show a character gets a "?")
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=env("GATE_BIN"), help="the build folder with tierlm-logits etc.")
    ap.add_argument("--src", default=env("GATE_SRC"), help="the source checkout (for the build info and the fence check)")
    ap.add_argument("--home", default=env("REFEREE_HOME", os.path.join(REFEREE, "_home")))
    ap.add_argument("--recapture", action="store_true", default=env("RECAPTURE", "0") == "1")
    args = ap.parse_args()
    if not args.bin:
        sys.exit("say where the build is: --bin or GATE_BIN")

    quick = env("QUICK", "0") == "1"
    S = {
        "yardsticks": env("YARDSTICKS", "Y1 Y2 Y3 Y4").split(),
        "reply_tokens": env_int("REPLY_TOKENS", 256 if quick else 1024),
        "reply_short": env_int("REPLY_SHORT", 32),
        "reps": env_int("REPS", 1 if quick else 3),
        "n_acc": env_int("N_ACC", 64 if quick else 256),
        "top_k": env_int("TOP_K", 8),
        "prompt_short_ids": env_int("PROMPT_SHORT_IDS", 256),
        "run_256k": env("RUN_256K", "0") == "1",
        "ctx": env_int("CTX", 262144),          # TIERLM_CTX for every GPU run of Y1-Y4 (0: sized to the run, as before)
        "layers": env("LAYERS", "1") == "1",    # check L: engine against ggml, layer by layer, on decode steps
        "layer_steps": env_int("LAYER_STEPS", 16 if quick else 64),
        "structure": env("STRUCTURE", "1") == "1",   # checks P and G
        "sampled": env("SAMPLED", "1") == "1",  # a seeded sampled Y1 beside the greedy one
        "sample": {"TIERLM_SAMPLE_TEMP": env("SAMPLE_TEMP", "1.0"), "TIERLM_SAMPLE_TOPK": env("SAMPLE_TOPK", "20"),
                   "TIERLM_SAMPLE_TOPP": env("SAMPLE_TOPP", "0.95"), "TIERLM_SAMPLE_SEED": env("SAMPLE_SEED", "1")},
        "overlap": env("OVERLAP", "1") == "1",
        "overlap_tokens": env_int("OVERLAP_TOKENS", 0),
        "ctx_256k": env_int("CTX_256K", 262144),
        "y4_vram_mb": env_int("Y4_VRAM_MB", 16384),
        "spec_env": parse_env_list(env("SPEC_ENV", "TIERLM_DRAFT_N=2 TIERLM_DRAFT_ADAPT=8 TIERLM_LOOKUP=6 TIERLM_LOOKUP_MIN=3")),
        "spec_env_split": parse_env_list(env("SPEC_ENV_SPLIT", "TIERLM_LOOKUP=4")),
        "threads": env("THREADS"),
        "effort": env("EFFORT", ""),
        "trace": env("TRACE", "1") == "1",
        "truth": env("CPU_REFERENCE", "1") == "1",
        "families": env("FAMILIES", "0") == "1",
        "regress_tol_pct": float(env("REGRESS_TOL_PCT", "2")),
        "goals": {"Y8": {"reply": float(env("GOAL_Y8_REPLY", "60"))}},
        "basalt": {"Y1": {"prompt": float(env("BASALT_Y1_PROMPT", "12000")), "reply": float(env("BASALT_Y1_REPLY", "580"))},
                   "Y2": {"reply": float(env("BASALT_Y2_REPLY", "313"))}},
        "y1_reply_target": float(env("Y1_REPLY_TARGET", "500")),
        "timeout_s": env_int("TIMEOUT_S", 1800),
        "quick": quick,
        "tolerances": accuracy.tol_from_env(),
        "prompt_file": env("PROMPT_FILE", os.path.join(REFEREE, "prompts", "prompt-1800.txt")),
    }
    if not S["overlap_tokens"]:
        S["overlap_tokens"] = S["reply_tokens"]
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    res_root = env("RESULTS_DIR", os.path.join(args.home, "results"))
    for what, pth in (("REFEREE_HOME", args.home), ("RESULTS_DIR", res_root), ("REF_DIR", env("REF_DIR"))):
        if under_running_copy(pth):
            sys.exit("%s is %s: inside C:\\tierlm, the copy you run. The referee never writes there." % (what, pth))
    out_dir = os.path.join(res_root, stamp)
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, "work")
    os.makedirs(work, exist_ok=True)
    ref_root = env("REF_DIR", os.path.join(args.home, "reference"))
    log = open(os.path.join(out_dir, "gate-log.txt"), "w", encoding="utf-8")
    PROGRESS.append(os.path.join(out_dir, "gate-progress.txt"))
    T = Tools(args.bin, log=log, timeout=S["timeout_s"])
    awake = machine.keep_awake()

    R = {"schema": 1, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": S, "problems": [], "notes": [],
         "machine": {}, "build": {}, "models": {}, "setups": {}, "candidates": [], "accuracy": {}, "speed": {},
         "rows": [], "out_dir": out_dir}

    def save():
        report.write(R, out_dir)

    say("referee: results go to " + out_dir)
    R["machine"] = {"gpu_start": machine.gpu_state(), "host": machine.cpu_ram(), "python": sys.version.split()[0], "kept_awake": awake}
    R["build"] = machine.build_info(args.src, args.bin)
    others = [a for a in R["machine"]["gpu_start"]["other_processes"] if a.get("mib", "0").isdigit() and int(a["mib"]) > 500]
    if others:
        R["problems"].append("The GPU was not idle at the start: " + ", ".join("%s (%s MiB)" % (a["process"], a["mib"]) for a in others) +
                             ". Speed figures may be low; close other GPU programs and run again.")
    for need in ("logits", "chat-check", "tok-test"):
        if not T.have(need):
            R["problems"].append("tierlm-%s is missing from %s: build it first." % (need, args.bin))
    if R["problems"] and any("missing" in p for p in R["problems"]):
        save()
        return 1
    R["candidates"] = load_candidates(env("CANDIDATES_FILE", os.path.join(REFEREE, "candidates.txt")))
    if os.environ.get("Q4X", "").upper() == "OFF" and any(c["env"].get("TIERLM_ENGINE") == "2" for c in R["candidates"]):
        R["problems"].append("This build has no new Qwen4 step (gate.bat's Q4X build failed and it built without it: see the "
                             "gate-bat log). The TIERLM_ENGINE=2 candidates ran the old engine.")
    say("candidates: " + ", ".join(c["name"] for c in R["candidates"]))

    # ---- models and their prompts as token ids ----
    want_setups = []
    for y in S["yardsticks"]:
        if y not in YARDSTICKS:
            R["notes"].append("%s needs another PC; left out here." % y)
            continue
        if YARDSTICKS[y][0] not in want_setups:
            want_setups.append(YARDSTICKS[y][0])
    setup_def = {k: (v[0], S["y4_vram_mb"] if v[1] == "Y4_VRAM_MB" else v[1]) for k, v in SETUPS.items()}
    with open(S["prompt_file"], encoding="utf-8") as f:
        long_text = f.read()
    root = env("MODELS_ROOT", r"G:\Models")
    for key in sorted({setup_def[s][0] for s in want_setups}):
        path, how = find_model(env(MODEL_VAR[key]), FIND[key], root)
        if not path:
            R["problems"].append("Model %s: %s" % (key, how))
            continue
        say("model %s: %s" % (key, path))
        M = {"path": path, "found": how, "sig": file_sig(path)}
        try:
            meta = read_kv(path, want={"general.architecture", "general.name", "tokenizer.chat_template", "tokenizer.ggml.tokens",
                                       "tokenizer.ggml.token_type"})
            M["arch"] = meta.get("general.architecture")
            M["name"] = meta.get("general.name")
            tmpl = meta.get("tokenizer.chat_template") or ""
            M["qwen4_template"] = T.qwen4_detect(tmpl) if tmpl else False
            if not M["qwen4_template"]:
                R["notes"].append("%s: tierlm doesn't take its chat template for Qwen4's; the Y1 prompt uses Qwen4's layout anyway." % key)
            text = T.qwen4_prompt(Y1_TEXT, S["effort"])
            ids, n_ctl = T.tokenize_with_specials(path, text, meta)
            direct = T.tokenize_special_direct(path, text)        # tierlm-logits's own parse_special (TIERLM_TEXT_SPECIAL)
            if direct is None:
                M["tokenized_by"] = "split at the control tokens + tierlm-tok-test (this tierlm-logits has no TIERLM_TEXT_SPECIAL)"
            elif direct == ids:
                M["tokenized_by"] = "tierlm-logits TIERLM_TEXT_SPECIAL (the same ids as the split method)"
            else:
                M["tokenized_by"] = "tierlm-logits TIERLM_TEXT_SPECIAL"
                R["notes"].append("%s: the Y1 prompt's ids from tierlm-logits's parse_special (%d) differ from the split method's (%d); "
                                  "using tierlm-logits's (as tierlm-server encodes)." % (key, len(direct), len(ids)))
                ids = direct
            long_ids = T.tokenize_plain(path, [long_text])[0]
        except Exception as e:  # noqa: BLE001
            R["problems"].append("Model %s: could not read it or make its prompt (%s)" % (key, e))
            continue
        d = os.path.join(work, key)
        os.makedirs(d, exist_ok=True)
        M["y1_ids"] = os.path.join(d, "y1_ids.txt")
        write_ids(M["y1_ids"], ids)
        with open(os.path.join(d, "y1_prompt.txt"), "w", encoding="utf-8") as f:
            f.write(text)
        M["y1_tokens"], M["y1_control_tokens"], M["y1_hash"] = len(ids), n_ctl, ids_hash(ids)
        ns = min(S["prompt_short_ids"], len(long_ids) // 2)
        M["long_ids"], M["short_ids"] = os.path.join(d, "long_ids.txt"), os.path.join(d, "short_ids.txt")
        write_ids(M["long_ids"], long_ids)
        write_ids(M["short_ids"], long_ids[:ns])
        M["long_n"], M["short_n"] = len(long_ids), ns
        R["models"][key] = M
    save()

    base_env = {}
    caps = {}                               # (setup, candidate) -> its accuracy capture (speed runs are checked against it)
    if S["threads"]:
        base_env["TIERLM_THREADS"] = S["threads"]
    tol = S["tolerances"]

    for sname in want_setups:
        mkey, vram = setup_def[sname]
        if mkey not in R["models"]:
            R["problems"].append("Setup %s skipped: model %s unavailable." % (sname, mkey))
            continue
        M = R["models"][mkey]
        senv = dict(base_env, **SETUPS[sname][3])
        if vram:
            senv["TIERLM_VRAM_MB"] = vram
        ctx = env_int("CTX_" + sname.upper().replace("-", "_"), SETUPS[sname][2] or S["ctx"])
        if ctx > 0:
            senv["TIERLM_CTX"] = ctx
        spec_env = dict(S["spec_env"], **(S["spec_env_split"] if SETUPS[sname][4] else {}))
        modes = sorted({YARDSTICKS[y][1] for y in S["yardsticks"] if y in YARDSTICKS and YARDSTICKS[y][0] == sname})
        if S["sampled"] and "Y1" in S["yardsticks"] and YARDSTICKS["Y1"][0] == sname:
            modes.append("sampled")
        R["setups"][sname] = {"model": mkey, "vram_mb": vram, "env": senv, "spec_env": spec_env, "modes": modes}
        plen = M["y1_tokens"]

        # ---- the reference (captured once, kept in REF_DIR) ----
        rdir = os.path.join(ref_root, sname)
        ref = None if args.recapture else accuracy.load_reference(rdir)
        if ref:
            m = ref["meta"]
            stale = []
            if m.get("model") != M["sig"]:
                stale.append("the model file changed")
            if m.get("y1_hash") != M["y1_hash"]:
                stale.append("the Y1 prompt's ids changed")
            if m.get("n_acc") != S["n_acc"] or m.get("top_k") != S["top_k"] or m.get("env") != {k: str(v) for k, v in senv.items()}:
                stale.append("the capture settings changed")
            if stale:
                R["notes"].append("Reference for %s captured again: %s." % (sname, ", ".join(stale)))
                ref = None
        if ref is None:
            say("%s: capturing the reference (baseline, twice)" % sname)
            capA = accuracy.run_captures(T, M["path"], senv, M["y1_ids"], S["n_acc"], S["top_k"], os.path.join(work, sname), "refA", S["trace"])
            if not capA["ok"]:
                R["problems"].append("Setup %s: the reference capture failed: %s" % (sname, "; ".join(capA["errors"])))
                save()
                continue
            capB = accuracy.run_captures(T, M["path"], senv, M["y1_ids"], S["n_acc"], S["top_k"], os.path.join(work, sname), "refB", S["trace"],
                                         tf_gen=capA["gen"])
            refA = {"gen": capA["gen"], "steptop": capA["steptop"], "final": capA["final"], "trace": capA.get("trace", [])}
            floor = accuracy.compare_all(refA, capB, plen, tol)
            meta = {"model": M["sig"], "y1_hash": M["y1_hash"], "n_acc": S["n_acc"], "top_k": S["top_k"],
                    "env": {k: str(v) for k, v in senv.items()}, "commit": R["build"].get("commit"), "captured": R["started"],
                    "floor": floor}
            accuracy.save_reference(rdir, capA, meta)
            ref = accuracy.load_reference(rdir)
            R["accuracy"].setdefault(sname, {})["baseline"] = dict(floor, from_capture=True)
            caps[(sname, "baseline")] = capB
        # ---- check L's ggml side: kept with the reference (captured again if missing or its settings changed) ----
        lay_ref, lay_ids, lay_pos = None, None, []
        if S["layers"]:
            lay_ids = os.path.join(work, sname, "layers_ids.txt")
            os.makedirs(os.path.dirname(lay_ids), exist_ok=True)
            n_lay = min(S["layer_steps"], len(ref["gen"]))
            write_ids(lay_ids, accuracy.read_ids(M["y1_ids"]) + ref["gen"][:n_lay])
            lay_pos = layers.positions(plen, n_lay)
            lay_ref = layers.load(rdir)
            lmeta = os.path.join(rdir, "layers", "meta.json")
            want = {"n_steps": n_lay, "positions": lay_pos}
            if lay_ref is not None:
                with open(lmeta, encoding="utf-8") as f:
                    if {k: v for k, v in json.load(f).items() if k in want} != want:
                        lay_ref = None
            if lay_ref is None:
                say("%s: check L, the ggml side (per-layer trace on %d decode steps)" % (sname, plen + n_lay))
                gcap = layers.capture(T, M["path"], senv, lay_ids, os.path.join(work, sname), "ref", "ggml", lay_pos)
                if gcap["ok"]:
                    layers.save(rdir, gcap)
                    with open(lmeta, encoding="utf-8") as f:
                        lm = json.load(f)
                    lm.update(want)
                    with open(lmeta, "w", encoding="utf-8") as f:
                        json.dump(lm, f)
                    lay_ref = layers.load(rdir)
                else:
                    R["problems"].append("Setup %s: check L's ggml-side run failed (%s); check L skipped." % (sname, gcap.get("why")))
        R["setups"][sname]["reference"] = {"dir": rdir, "commit": ref["meta"].get("commit"), "captured": ref["meta"].get("captured"),
                                           "floor": ref["meta"].get("floor")}

        # ---- the CPU reference (optional): the same ids on the CPU with a 32-bit context memory, the yardstick for
        # "never less accurate": a candidate's distance from it may not be larger than the baseline's ----
        truth = None
        if S["truth"]:
            tdir = os.path.join(ref_root, sname + "-cpu")
            truth = accuracy.load_truth(tdir, ref)
            if truth is None:
                say("%s: capturing the CPU reference (slow: the whole model on the CPU)" % sname)
                cenv = {k: v for k, v in senv.items() if k != "TIERLM_CTX"}     # (the CPU's 32-bit context memory: sized to the run)
                truth = accuracy.capture_truth(T, M["path"], dict(cenv, TIERLM_DEVICE="cpu", TIERLM_KV_F32=1), M["y1_ids"], ref, tdir)
                if not truth.get("ok"):
                    R["problems"].append("Setup %s: the CPU reference failed (%s); accuracy judged against the GPU reference only." %
                                         (sname, "; ".join(truth.get("errors", []))))
                    truth = None

        # ---- accuracy for every candidate ----
        passing = []
        for c in R["candidates"]:
            done = R["accuracy"].setdefault(sname, {}).get(c["name"])
            if done is None or (sname, c["name"]) not in caps:
                say("%s: accuracy, %s" % (sname, c["name"]))
                cap = accuracy.run_captures(T, M["path"], dict(senv, **c["env"]), M["y1_ids"], S["n_acc"], S["top_k"],
                                            os.path.join(work, sname), c["name"], S["trace"], tf_gen=ref["gen"])
                caps[(sname, c["name"])] = cap
                done = accuracy.compare_all(ref, cap, plen, tol)
                R["accuracy"][sname][c["name"]] = done
            if truth is not None and caps[(sname, c["name"])].get("ok"):
                done["vs_cpu"] = accuracy.distance(truth, caps[(sname, c["name"])])
        if truth is not None:
            base_d = R["accuracy"][sname]["baseline"].get("vs_cpu")
            for c in R["candidates"]:
                done = R["accuracy"][sname][c["name"]]
                verdict = accuracy.judge_vs_cpu(base_d, done.get("vs_cpu"), tol) if c["name"] != "baseline" else None
                if verdict:
                    done["vs_cpu_verdict"] = verdict
                    if verdict["less_accurate"] and done["pass"]:
                        done["pass"] = False
                        done["why"] = "less accurate than the baseline against the CPU reference: " + verdict["why"]
                    elif not verdict["less_accurate"] and not done["pass"] and verdict["closer"]:
                        done["pass"] = True
                        done["why"] = "differs from the GPU reference but is closer to the CPU reference than the baseline: " + verdict["why"]
                    elif not verdict["less_accurate"] and not done["pass"]:
                        # A new engine rounds differently from today's, so its replies part from today's after a few
                        # dozen words. What counts is distance from the CPU reference: within the margins of the
                        # baseline's own distance it's as accurate, and it gets measured (flagged in the report).
                        done["pass"] = True
                        done["rounding_differs"] = True
                        done["why"] = ("rounds differently from today's engine (" + done["why"] + "), but is as accurate as the "
                                       "baseline against the CPU reference: " + verdict["why"])
        # ---- check L (engine against ggml per layer, decode steps) and checks P / G (against the baseline) ----
        st_base = None
        for c in R["candidates"]:
            done = R["accuracy"][sname][c["name"]]
            if lay_ref is not None:
                say("%s: check L, %s" % (sname, c["name"]))
                ecap = layers.capture(T, M["path"], dict(senv, **c["env"]), lay_ids, os.path.join(work, sname), c["name"], "engine", lay_pos)
                done["layers"] = layers.compare(lay_ref, ecap, tol)
                if c["name"] == "baseline":
                    base_layers = done["layers"]
                # A finding the baseline itself has (today's engine against ggml's graph) is reported, but doesn't stop a
                # candidate from being measured unless the candidate is clearly worse than the baseline on it.
                bl = locals().get("base_layers")
                if not done["layers"]["pass"] and done.get("rounding_differs"):
                    done["layers"]["pass"] = True
                    done["layers"]["why"] = "reported only (rounds differently; judged against the CPU reference): " + done["layers"]["why"]
                if (not done["layers"]["pass"] and c["name"] != "baseline" and bl is not None and not bl.get("pass")
                        and done["layers"].get("kl", 1.0) <= max(bl.get("kl", 0.0) * 2.0, tol.get("layer_kl", 0.005))
                        and (done["layers"].get("worst") or {}).get("rms_rel", 1.0)
                            <= ((bl.get("worst") or {}).get("rms_rel", 0.0) * 1.5 + 0.01)):
                    done["layers"]["pass"] = True
                    done["layers"]["why"] = "same finding as the baseline (" + done["layers"]["why"] + ")"
                if not done["layers"]["pass"]:
                    done["why"] = ("" if done["pass"] else done["why"] + "; ") + "check L: " + done["layers"]["why"]
                    done["pass"] = False
            if S["structure"]:
                say("%s: checks P and G, %s" % (sname, c["name"]))
                cs = structure.capture(T, M["path"], dict(senv, **c["env"]), M["y1_ids"], spec_env)
                if c["name"] == "baseline":
                    st_base = cs
                    want_ctx = senv.get("TIERLM_CTX")
                    if want_ctx and cs.get("context") is not None and cs["context"] < int(want_ctx):
                        R["problems"].append("Setup %s: asked for a %s-token context, the model reserved %d." % (sname, want_ctx, cs["context"]))
                    elif want_ctx and cs.get("ok") and cs.get("context") is None:
                        R["notes"].append("Setup %s: tierlm-logits printed no 'context:' line: this build ignores TIERLM_CTX, so runs are "
                                          "sized to the prompt and reply." % sname)
                done["structure"] = structure.compare(st_base or cs, cs, c.get("expect", []))
                done["structure"]["load_s"] = cs.get("load_s")
                done["structure"]["context"] = cs.get("context")
                if not done["structure"]["pass"]:
                    done["why"] = ("" if done["pass"] else done["why"] + "; ") + "checks P/G: " + done["structure"]["why"]
                    done["pass"] = False
        for c in R["candidates"]:
            done = R["accuracy"][sname][c["name"]]
            if done["pass"]:
                passing.append(c)
            elif c["name"] == "baseline":
                # The baseline is what every candidate is measured against: its speed is always taken, and its
                # accuracy findings are reported as findings about today's code, not a reason to skip it.
                passing.append(c)
                say("  baseline has accuracy findings on %s (measured anyway): %s" % (sname, done["why"]))
            else:
                say("  %s FAILS accuracy on %s: %s" % (c["name"], sname, done["why"]))
        save()

        # ---- speed, interleaved: every rep measures every passing candidate, so drift hits them all alike ----
        sp = R["speed"].setdefault(sname, {})
        if passing:
            ok, wr = measure.warmup(T, M["path"], dict(senv, **passing[0]["env"]), M["y1_ids"])
            if not ok:
                R["problems"].append("Setup %s: the warm-up run failed (exit %s); speed not measured." % (sname, wr.rc))
                save()
                continue
        acc_raw = {}
        for rep in range(S["reps"]):
            for c in passing:
                for mode in modes:
                    say("%s: %s reply, %s, rep %d/%d" % (sname, mode, c["name"], rep + 1, S["reps"]))
                    e = dict(senv, **(spec_env if mode in ("spec", "sampled") else {}))
                    if mode == "sampled":
                        e.update(S["sample"], TIERLM_SAMPLE_RUNS=1, TIERLM_SAMPLE_SPEC=1)
                    e.update(c["env"])
                    rate, ids, st, why, info = measure.reply_pair(T, M["path"], e, M["y1_ids"], mode != "plain", S["reply_tokens"],
                                                                  S["reply_short"], long_first=rep % 2 == 1)
                    d = sp.setdefault(c["name"], {}).setdefault(mode, {"rates": [], "notes": [], "spec": []})
                    d["rates"].append(rate)
                    d["timer"], d["context"] = info.get("timer"), info.get("context")
                    if why:
                        d["notes"].append(why)
                    if st:
                        d["spec"].append(st)
                    if ids and mode == "sampled":         # (no greedy reference to compare with; the same seed must repeat)
                        d.setdefault("first_ids_hash", ids_hash(ids))
                        if d["first_ids_hash"] != ids_hash(ids):
                            d["nondeterministic"] = True
                    elif ids:
                        own = caps.get((sname, c["name"])) or {}
                        g = accuracy.compare_gen({"gen": own.get("gen", ref["gen"]), "steptop": own.get("steptop", ref["steptop"]),
                                                  "tf_gen": own.get("tf_gen", ref["gen"])}, ids, plen, tol, n=S["n_acc"])
                        prev = acc_raw.get((c["name"], mode))
                        if prev is None or (prev["pass"] and not g["pass"]):
                            acc_raw[(c["name"], mode)] = g
                        d.setdefault("first_ids_hash", ids_hash(ids))
                        if d["first_ids_hash"] != ids_hash(ids):
                            d["nondeterministic"] = True
            save()
        for rep in range(S["reps"]):
            for c in passing:
                say("%s: prompt, %s, rep %d/%d" % (sname, c["name"], rep + 1, S["reps"]))
                rate, why = measure.prompt_pair(T, M["path"], dict(senv, **c["env"]), M["long_ids"], M["long_n"], M["short_ids"],
                                                M["short_n"], long_first=rep % 2 == 1)
                d = sp.setdefault(c["name"], {}).setdefault("prompt", {"rates": [], "notes": []})
                d["rates"].append(rate)
                if why:
                    d["notes"].append(why)
            save()
        if S["run_256k"] and T.have("run"):
            for c in passing:
                say("%s: tierlm-run at %d context, %s" % (sname, S["ctx_256k"], c["name"]))
                sp.setdefault(c["name"], {})["run_256k"] = measure.run_256k(T, M["path"], dict(senv, **c["env"]), Y1_TEXT,
                                                                           S["reply_tokens"], S["ctx_256k"], vram)
            save()
        # ---- expert overlap over the baseline's greedy Y1 reply (routing read in one call over prompt + reply) ----
        if S["overlap"] and any(c["name"] == "baseline" for c in passing):
            say("%s: expert overlap over the reply (%d tokens)" % (sname, S["overlap_tokens"]))
            reply = ref["gen"][:S["overlap_tokens"]]
            if S["overlap_tokens"] > len(reply):
                r = T.call("logits", [M["path"], "--gen", S["overlap_tokens"], "@" + M["y1_ids"]], senv)
                reply = parse_ids(r.stdout) if r.rc == 0 else reply
            ov_ids = os.path.join(work, sname, "overlap_ids.txt")
            write_ids(ov_ids, accuracy.read_ids(M["y1_ids"]) + reply)
            r = T.call("logits", [M["path"], "@" + ov_ids], dict(senv, TIERLM_SHOW_ROUTING=1))
            rows_r = parse_routing(l for _, l in r.stderr)
            R.setdefault("overlap", {})[sname] = overlap.overlap(rows_r, plen) if r.rc == 0 else {"ok": False, "why": "exit %s" % r.rc}
            with open(os.path.join(work, sname, "routing.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(l for _, l in r.stderr if l.startswith("routing:")) + "\n")
            save()
        for (cn, mode), g in acc_raw.items():
            sp[cn][mode]["ids_check"] = g
        for cn, modes_d in sp.items():
            for mode, d in modes_d.items():
                if isinstance(d, dict) and "rates" in d:
                    d.update({k: v for k, v in measure._summary(d["rates"], d["notes"]).items() if k not in ("reps", "notes")})

    # ---- extras: fences, families, parity ----
    if args.src and os.path.isdir(args.src):
        fp = os.path.join(REFEREE, "fences", "fences.py")
        r = subprocess.run([sys.executable, fp, "--root", args.src, "--json"], capture_output=True, text=True, errors="replace")
        try:
            R["fences"] = json.loads(r.stdout)
        except ValueError:
            R["fences"] = {"error": (r.stdout + r.stderr)[-500:]}
    if S["families"]:
        say("family coverage: running the tiny-model tests")
        fp = os.path.join(REFEREE, "families", "families.py")
        jf = os.path.join(out_dir, "families.json")
        subprocess.run([sys.executable, fp, "run", "--bin", args.bin, "--src", args.src or os.path.dirname(os.path.dirname(REFEREE)),
                        "--json", jf], stdout=log, stderr=log)
        if os.path.isfile(jf):
            with open(jf, encoding="utf-8") as f:
                R["families"] = json.load(f)
    for name in ("parity-cpu.txt", "parity-gpu.txt", "kernels-gpu.txt"):
        p = os.path.join(env("PARITY_OUT", out_dir), name)
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                txt = f.read()
            R.setdefault("parity", {})[name] = {"pass": "PARITY PASS" in txt, "tail": txt[-1500:]}

    R["machine"]["gpu_end"] = machine.gpu_state()
    R["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report.build_rows(R)
    save()
    latest = os.path.join(res_root, "latest")
    os.makedirs(latest, exist_ok=True)
    for n in ("gate-results.md", "gate-results.json"):
        shutil.copy(os.path.join(out_dir, n), os.path.join(latest, n))
    say("done: " + os.path.join(out_dir, "gate-results.md"))
    say(R.get("verdict", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
