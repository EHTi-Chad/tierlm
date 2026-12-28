#!/usr/bin/env python3
"""Problem 3 (GPU_TRIAGE.md): on the 5090 (Windows, CUDA build) some tierlm-logits runs on the CPU device exited 0
with nothing on stdout. This repeats such runs many times and sorts every outcome by what stderr shows, so the log
says where the process stopped. Every run has TIERLM_TIMING=1: "time: load" is written (stderr, unbuffered) after
loading and "time: prompt" after the step, before the logits are printed.

  ok           the logits came
  no-logits    "error: no logits ..." (tools/logits.cpp since w4-fam): the step returned an empty vector (a src/ bug)
  lost-output  exit 0, nothing on stdout, "time: prompt" seen: the step finished and the printed numbers were lost on
               the way out (stdout is a pipe, fully buffered; a teardown that ends the process before the C runtime
               flushes it). Can't happen with w4-fam's fflush in print_logits: if this shows up, the binary is older.
  died-step    exit 0, nothing on stdout, "time: load" but no "time: prompt": the process ended inside the step with
               exit code 0 (something called exit(0) / ExitProcess(0), or a thread ended the process)
  died-load    exit 0, nothing, not even "time: load": the same during loading
  crash        a non-zero exit code (Windows: 0xC0000005 access violation, 0xC0000409 stack buffer overrun / abort, 3 = abort())

Variants of each run: plain; one CPU thread (OMP_NUM_THREADS=1 TIERLM_THREADS=1: is it a thread pool at exit?);
CUDA_VISIBLE_DEVICES=-1 (CUDA loaded but no device: is it the CUDA backend being there?); and the GPU as a control.

    python rebuild/referee/families/exit_probe.py BUILD/tierlm-logits           (TIERLM_PROBE_N=25 runs each)
    families.py run --bin BUILD --only exit_probe ...   or   --env TIERLM_FAM_DIAG=1
Run it against the build of 2026-12-19 too (before print_logits' fflush): there "lost-output" vs "died-*" is the answer.
"""
import collections
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "tests"))
src_path = os.path.join(TESTS, "tiny_qwen35.py")
src = open(src_path, encoding="utf-8").read()
sys.path.insert(0, TESTS)
T = {"__file__": src_path, "__name__": "tiny_qwen35_model"}
exec(compile(src[:src.index("\n# Two passes:")], src_path, "exec"), T)

if len(sys.argv) < 2:
    sys.exit(__doc__)
EXE = sys.argv[1]
N = int(os.environ.get("TIERLM_PROBE_N", "25"))
TEN = ["7", "42", "99", "0", "13", "13", "64", "8", "21", "55"]
CPU_EXACT = {"TIERLM_DEVICE": "cpu", "TIERLM_KV_F32": "1"}
RUNS = [   # (label, args, env, rows)
    ("exact, 1 id (tiny_models/tiny_deepseek's first run)", ["5"], CPU_EXACT, 1),
    ("exact, 10 ids", TEN, CPU_EXACT, 1),
    ("kv 8-bit, --parallel 3 (tiny_qwen35's)", ["--parallel", "3", *TEN], {"TIERLM_DEVICE": "cpu", "TIERLM_KV_TYPE": "q8_0"}, 3),
    ("exact, --mtp (tiny_sensenova's)", ["--mtp", *TEN], CPU_EXACT, 1),
    ("exact, 1 id, one CPU thread", ["5"], {**CPU_EXACT, "OMP_NUM_THREADS": "1", "TIERLM_THREADS": "1"}, 1),
    ("exact, 1 id, CUDA_VISIBLE_DEVICES=-1", ["5"], {**CPU_EXACT, "CUDA_VISIBLE_DEVICES": "-1"}, 1),
    ("default device (control), 10 ids", TEN, {}, 1),
]
BASE_ENV = {k: v for k, v in os.environ.items() if k not in ("TIERLM_DEVICE", "TIERLM_KV_F32", "TIERLM_KV_TYPE", "TIERLM_TRACE")}


def classify(r, rows):
    if r.returncode != 0:
        code = r.returncode & 0xFFFFFFFF
        return "crash %s" % ("0x%08X" % code if code > 255 else str(r.returncode))
    words = r.stdout.split()
    if words:
        try:
            [float(w) for w in words]
        except ValueError:
            return "garbled stdout"
        return "ok" if len(words) % rows == 0 else "short stdout"
    if "error: no logits" in r.stderr:
        return "no-logits"
    if "time: prompt" in r.stderr or "time: steps" in r.stderr:
        return "lost-output"
    if "time: load" in r.stderr:
        return "died-step"
    return "died-load"


def main():
    path = T["write_gguf"]("next")
    print("exit_probe: %s, %d runs each, model %s" % (EXE, N, path), flush=True)
    for label, args, env, rows in RUNS:
        tally, example = collections.Counter(), {}
        for _ in range(N):
            try:
                r = subprocess.run([EXE, path, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   env={**BASE_ENV, **env, "TIERLM_TIMING": "1"}, timeout=300)
            except subprocess.TimeoutExpired:
                tally["timed out (300 s)"] += 1
                continue
            k = classify(r, rows)
            tally[k] += 1
            if k != "ok" and k not in example:
                example[k] = r
        print("  %-52s %s" % (label, ", ".join("%s %d" % kv for kv in tally.most_common())), flush=True)
        for k, r in example.items():
            tail = [l for l in r.stderr.splitlines() if l.strip()][-12:]
            print("    first '%s': exit %d, stdout %d bytes; stderr ends:\n      %s" % (k, r.returncode, len(r.stdout), "\n      ".join(tail)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
