#!/usr/bin/env python3
"""Family coverage: every model family tierlm supports (PLAN rule 4) against the tiny-model tests in tests/.

    python families.py list [--src REPO]                       the coverage table (what exists, what is missing)
    python families.py run --bin BUILD [--src REPO] [--json F] [--only TEST ...]
        runs each tiny test with this Python against BUILD's tools, on the build's GPU (the tests' "normal" pass uses
        the default device: CUDA0 on an NVIDIA build, ROCm0 on an AMD one; their "exact" pass stays on the CPU), and
        records PASS / FAIL / SKIP (a Python module the test needs is missing) per test.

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


def cmd_run(a):
    src = a.src
    out = {"bin": a.bin, "python": sys.executable, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "tests": []}
    for t, (fams, arg, ref, mods) in TESTS.items():
        if a.only and t not in a.only:
            continue
        path = os.path.join(src, "tests", t)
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
        target = os.path.join(a.bin, "tierlm-logits" + EXE) if arg == "logits" else a.bin
        t0 = time.time()
        try:
            r = subprocess.run([sys.executable, path, target], capture_output=True, text=True, errors="replace", timeout=a.timeout, cwd=src)
            text = r.stdout + r.stderr
            last = [l for l in r.stdout.splitlines() if l.strip()]
            verdict = "PASS" if r.returncode == 0 and last and last[-1].strip().startswith("PASS") else "FAIL"
            # the GPU legs: lines the tests print for their "normal" pass (default device)
            normal = [l for l in text.splitlines() if re.search(r"\bnormal\b", l)]
            rec.update(result=verdict, seconds=round(time.time() - t0, 1), exit=r.returncode,
                       gpu_lines=len(normal), gpu_fail=sum("FAIL" in l for l in normal), tail=text[-1200:])
        except subprocess.TimeoutExpired:
            rec.update(result="FAIL", detail="timed out after %d s" % a.timeout)
        out["tests"].append(rec)
        print("%-26s %s (%.0f s)" % (t, rec["result"], time.time() - t0), flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return 0 if all(t["result"] in ("PASS", "SKIP") for t in out["tests"]) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["list", "run"])
    ap.add_argument("--src", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    ap.add_argument("--bin")
    ap.add_argument("--json")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    if a.what == "run" and not a.bin:
        sys.exit("run needs --bin")
    return cmd_list(a) if a.what == "list" else cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
