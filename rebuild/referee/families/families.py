#!/usr/bin/env python3
"""Family coverage: every model family tierlm supports (PLAN rule 4) against the tiny-model tests in tests/.

    python families.py list [--src REPO]                       the coverage table (what exists, what is missing)
    python families.py run --bin BUILD [--src REPO] [--json F] [--only TEST ...] [--logs DIR] [--show] [--env K=V ...]
    (--env TIERLM_FAM_DIAG=1: also the diagnoses in DIAGS, e.g. gdn_diag.py for tiny_qwen35's GPU error)
        runs each tiny test with this Python against BUILD's tools, on the build's GPU (the tests' "normal" pass uses
        the default device: CUDA0 on an NVIDIA build, ROCm0 on an AMD one; their "exact" pass stays on the CPU), and
        records PASS / FAIL / SKIP (a Python module the test needs is missing) per test. Each test's whole output
        (its stdout and stderr in the order they came: its result lines, the tierlm stderr it quotes, tracebacks) goes to <logs>/<test>.log. One test, watched as it runs:
            python families.py run --bin C:\\dev\\tierlm-rebuild\\build-gate-cu12.9 --only tiny_qwen35 --show --logs C:\\dev\\referee\\results\\fam

Each test builds tiny random models of its families, writes them as GGUF files the way the real converters do,
and compares tierlm-logits with an independent reference (NumPy written from the architecture, or Hugging Face's
own code). They pass on the CPU today; the GPU legs are what this adds to the gate.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

EXE = ".exe" if os.name == "nt" else ""
# test file -> (families (GGUF arch names), its argument: "logits" = path of tierlm-logits, "dir" = the build folder,
#               the reference it compares with, Python modules it needs beyond numpy and gguf)
TESTS = {
    "tiny_models.py": (["llama", "qwen2", "qwen3", "qwen3moe", "olmoe", "gpt-oss", "flint"], "logits", "NumPy, from each architecture's definition", []),
    "tiny_qwen35.py": (["qwen35", "qwen35moe", "qwen3next"], "logits", "NumPy version of Hugging Face's Qwen3.5", []),
    "tiny_flashnext.py": (["qwen4exp"], "logits", "Hugging Face's Qwen4Exp", ["torch", "transformers"]),
    "tiny_flashnext_mtp.py": (["qwen4exp (MTP draft block)"], "logits", "Hugging Face's layers", ["torch", "transformers"]),
    "tiny_dflash.py": (["qwen4exp (DFlash drafter)"], "dir", "dflash_ref.py (NumPy)", ["torch", "safetensors"]),
    "tiny_deepseek.py": (["deepseek2"], "logits", "Hugging Face's DeepseekV3", ["torch", "transformers"]),
    "tiny_deepseek4.py": (["deepseek4"], "logits", "NumPy, following Hugging Face's modeling_deepseek_v4", []),
    "tiny_gemma3.py": (["gemma3"], "logits", "Hugging Face's Gemma3", ["torch", "transformers"]),
    "tiny_gemma4.py": (["gemma4"], "logits", "Hugging Face's Gemma4", ["torch", "transformers"]),
    "tiny_inkling2.py": (["inkling2", "inkling2_loop"], "logits", "Hugging Face's Inkling2", ["torch", "transformers"]),
    "tiny_sensenova.py": (["sensenova_loop"], "logits", "NumPy version of SenseNova's code", []),
    "tiny_nemotron.py": (["nemotron_h_moe"], "logits", "NumPy (Mamba-2, NemotronH router)", []),
    "tiny_nemochonk.py": (["nemochonk"], "logits", "NumPy transcription of Mistral's code", []),
    "tiny_encoders.py": (["bert", "nomic-bert"], "dir", "tokenizers / NumPy", ["tokenizers"]),
    "tiny_vision.py": (["mmproj (qwen35 vision)"], "dir", "Hugging Face's Qwen3_5 vision", ["torch", "transformers", "PIL"]),
    "tiny_flashnext_vision.py": (["mmproj (qwen4exp vision)"], "dir", "Hugging Face's Qwen4Exp vision", ["torch", "transformers", "PIL"]),
}
# Diagnoses (in this folder): run after the tests when TIERLM_FAM_DIAG=1 is in the environment (--env TIERLM_FAM_DIAG=1)
# or when named in --only; they report (result INFO) and never fail the run.
DIAGS = {
    "gdn_diag.py": (["qwen35", "qwen3next"], "logits", "tiny_qwen35's GPU error by prompt length, switch, op and layer", []),
    "exit_probe.py": (["qwen3next"], "logits", "CPU-device runs repeated: where a run that prints nothing stopped", []),
}
# PLAN rule 4's list
FAMILIES = ["llama", "qwen2", "qwen3", "qwen3moe", "olmoe", "qwen35", "qwen35moe", "qwen3next", "qwen4exp", "flint", "gpt-oss",
            "deepseek2", "deepseek4", "gemma3", "gemma4", "inkling2", "inkling2_loop", "sensenova_loop", "nemotron_h_moe",
            "nemochonk", "bert", "nomic-bert", "mmproj"]


def coverage(src):
    rows = []
    for fam in FAMILIES:
        tests = [t for t, v in TESTS.items() if any(f == fam or f.startswith(fam + " ") for f in v[0])]
        present = [t for t in tests if os.path.isfile(os.path.join(src, "tests", t))]
        rows.append({"family": fam, "tests": present, "missing_test": not present})
    return rows


def cmd_list(a):
    rows = coverage(a.src)
    print("%-16s %-48s" % ("family", "tiny test(s)"))
    for r in rows:
        print("%-16s %-48s%s" % (r["family"], ", ".join(r["tests"]) or "-", "  NO TEST" if r["missing_test"] else ""))
    print("\nEvery family has a tiny load-and-match test (F32 weights; an exact pass on the CPU, a normal pass on the default")
    print("device). Missing for all of them (README, 'Model families'):")
    print("  quantized tiny weights (the kernel paths), a GPU leg in the gate (this script's 'run'), ROCm runs, and a check")
    print("  that the new engine's path ran rather than falling back to ggml's graph.")
    return 0


# Tools a test runs from the build folder besides tierlm-logits (the gate builds them when FAMILIES=1)
NEEDS = {"tiny_dflash.py": ["tierlm-logits", "tierlm-dflash-check"], "tiny_encoders.py": ["tierlm-tok-test", "tierlm-embed"],
         "tiny_vision.py": ["tierlm-vision"], "tiny_flashnext_vision.py": ["tierlm-vision"]}
FAIL_LINE = re.compile(r"->\s*FAIL\b|^FAIL\b|^Traceback ", re.M)


def verdict(rc, text):
    """PASS: exit code 0 and no line saying FAIL. (Not every test prints a last "PASS" line: tiny_gemma3/4 don't, and
    the first GPU run counted them as failures although every pass was ok.)"""
    return "PASS" if rc == 0 and not FAIL_LINE.search(text) else "FAIL"


def cmd_run(a):
    src = a.src
    out = {"bin": a.bin, "python": sys.executable, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "tests": []}
    logs = a.logs or os.path.join(os.path.dirname(os.path.abspath(a.json)) if a.json else os.getcwd(), "families-logs")
    os.makedirs(logs, exist_ok=True)
    out["logs"] = logs
    # The tests' children: UTF-8 text on Windows too (Python's default there is the ANSI code page), unbuffered so
    # the saved log keeps the test's lines and tierlm's stderr in the order they came; plus any --env K=V given.
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    for kv in a.env or []:
        k, _, v = kv.partition("=")
        env[k] = v
    diag_on = env.get("TIERLM_FAM_DIAG", "") not in ("", "0")
    items = [(t, v, os.path.join(src, "tests", t), False) for t, v in TESTS.items()]
    items += [(t, v, os.path.join(os.path.dirname(os.path.abspath(__file__)), t), True) for t, v in DIAGS.items()]
    for t, (fams, arg, ref, mods), path, diag in items:
        named = a.only and (t in a.only or t.removesuffix(".py") in a.only)
        if (a.only and not named and not diag) or (diag and not named and not diag_on):
            continue
        rec = {"test": t, "families": fams, "reference": ref}
        if not os.path.isfile(path):
            rec.update(result="MISSING", detail="no such test")
            out["tests"].append(rec)
            continue
        miss = [m for m in ["numpy", "gguf"] + mods if subprocess.run([sys.executable, "-c", "import " + m], capture_output=True).returncode]
        if miss:
            rec.update(result="SKIP", detail="needs Python modules: " + ", ".join(miss))
            out["tests"].append(rec)
            print("%-26s SKIP (%s)" % (t, rec["detail"]), flush=True)
            continue
        tools = NEEDS.get(t, ["tierlm-logits"])
        unbuilt = [x for x in tools if not os.path.isfile(os.path.join(a.bin, x + EXE))]
        if unbuilt:
            rec.update(result="FAIL", detail="not built in %s: %s" % (a.bin, ", ".join(unbuilt)))
            out["tests"].append(rec)
            print("%-26s FAIL (%s)" % (t, rec["detail"]), flush=True)
            continue
        target = os.path.join(a.bin, "tierlm-logits" + EXE) if arg == "logits" else a.bin
        logf = os.path.join(logs, t.removesuffix(".py") + ".log")
        cmd = [sys.executable, path, target]
        t0 = time.time()
        # stderr into stdout: one stream, in order (the first GPU run's tails had all of stdout, then all of stderr,
        # cut to 1,200 characters)
        with open(logf, "w", encoding="utf-8", errors="replace", newline="\n") as lf:
            lf.write("# %s\n# command: %s\n# extra env: %s\n\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), subprocess.list2cmdline(cmd),
                                                                  " ".join(a.env or []) or "-"))
            lf.flush()
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                 errors="replace", cwd=src, env=env)
            killer = threading.Timer(a.timeout, p.kill)         # (a test that hangs, printing or not)
            killer.start()
            lines = []
            for line in p.stdout:
                lines.append(line)
                lf.write(line)
                lf.flush()
                if a.show:
                    sys.stdout.write("  | " + line)
                    sys.stdout.flush()
            rc = p.wait()
            killer.cancel()
            text = "".join(lines)
            if time.time() - t0 >= a.timeout:
                rec.update(result="FAIL", detail="timed out after %d s" % a.timeout, tail=text[-a.tail:], log=logf)
                lf.write("\n# timed out after %d s\n" % a.timeout)
            else:
                normal = [] if diag else [l for l in text.splitlines() if re.search(r"\bnormal\b", l)]
                rec.update(result=("INFO" if rc == 0 else "FAIL") if diag else verdict(rc, text), seconds=round(time.time() - t0, 1), exit=rc,
                           gpu_lines=len(normal), gpu_fail=sum("FAIL" in l for l in normal), tail=text[-a.tail:], log=logf)
                lf.write("\n# exit code %d, %.1f s, %s\n" % (rc, time.time() - t0, rec["result"]))
        out["tests"].append(rec)
        print("%-26s %s (%.0f s)  %s" % (t, rec["result"], time.time() - t0, logf), flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return 0 if all(t["result"] in ("PASS", "SKIP", "INFO") for t in out["tests"]) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["list", "run"])
    ap.add_argument("--src", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    ap.add_argument("--bin")
    ap.add_argument("--json")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--logs", help="folder for each test's whole output, <test>.log (default: families-logs beside --json, "
                                   "else in the current folder)")
    ap.add_argument("--show", action="store_true", help="also print each test's output as it runs")
    ap.add_argument("--env", nargs="*", metavar="K=V", help="extra environment for the tests (e.g. TIERLM_VERBOSE=1 CUDA_LAUNCH_BLOCKING=1)")
    ap.add_argument("--tail", type=int, default=4000, help="characters of output kept in the JSON (the log has all of it)")
    a = ap.parse_args()
    if a.what == "run" and not a.bin:
        sys.exit("run needs --bin")
    return cmd_list(a) if a.what == "list" else cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
