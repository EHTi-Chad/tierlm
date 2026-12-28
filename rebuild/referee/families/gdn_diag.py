#!/usr/bin/env python3
"""Pins down GPU bug 2 (GPU_TRIAGE.md): tiny_qwen35's `normal` pass is 0.75 off on the GPU for whole prompts and
save/restore, fine one token at a time. One run of this on the PC answers, from the logs alone:

  1. which prompt lengths fail (1, 2, 3, 4, 5, 8, 10, 16, 17, 33, 64, 256, 257, 300 tokens), against the same NumPy
     reference tiny_qwen35.py uses;
  2. which switch makes the failure go away: CPU device, f32 KV, flash attention off, ggml-cuda's fusions off, CUDA
     graphs off, CUDA_LAUNCH_BLOCKING, 32-token prompt steps, and each op type moved to the CPU (TIERLM_CPU_OPS);
  3. the first layer and tensor where the GPU leaves the CPU: TIERLM_TRACE=1 on both devices at the shortest failing
     length, every traced tensor's RMS and last numbers side by side.

    python rebuild/referee/families/gdn_diag.py BUILD/tierlm-logits
    python rebuild/referee/families/families.py run --bin BUILD --only tiny_qwen35 --env TIERLM_FAM_DIAG=1 ...
        (families.py runs this after the tests and keeps its output in <logs>/gdn_diag.log)

Environment: TIERLM_DIAG_VARIANTS=next,dense (default; also moe, moe_fused, next_legacy), TIERLM_DIAG_LENGTHS=1,3,...
Exit code 0 unless it can't run at all: it reports, it doesn't judge (families.py lists it as INFO).
"""
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "tests"))
LIMIT = 6e-2            # tiny_qwen35's `normal` limit

# ---- the test's model and reference, without running the test (it runs at import): its source up to the passes ----
src_path = os.path.join(TESTS, "tiny_qwen35.py")
src = open(src_path, encoding="utf-8").read()
cut = src.index("\n# Two passes:")
sys.path.insert(0, TESTS)
T = {"__file__": src_path, "__name__": "tiny_qwen35_model"}
exec(compile(src[:cut], src_path, "exec"), T)
long_ids = [int(x) for x in np.random.default_rng(7).integers(0, T["V"], 300)]   # as tiny_qwen35.py
NAMES = {"dense": "qwen35", "moe": "qwen35moe", "moe_fused": "qwen35moe fused", "next": "qwen3next", "next_legacy": "qwen3next old"}
TEST_IDS = {"5": [5], "1,2,3": [1, 2, 3], "10 (test's)": [7, 42, 99, 0, 13, 13, 64, 8, 21, 55]}

if len(sys.argv) < 2:
    sys.exit(__doc__)
EXE = sys.argv[1]
VARIANTS = os.environ.get("TIERLM_DIAG_VARIANTS", "next,dense").split(",")
LENGTHS = [int(x) for x in os.environ.get("TIERLM_DIAG_LENGTHS", "1,2,3,4,5,8,10,16,17,33,64,256,257,300").split(",")]
# Op types that can run on either device. (Not CPY / SET_ROWS: they write into the card's cache and states.)
OPS = ["MUL_MAT", "GATED_DELTA_NET", "SSM_CONV", "FLASH_ATTN_EXT", "SOFT_MAX", "ROPE", "RMS_NORM", "UNARY", "GLU",
       "MUL", "ADD", "SCALE", "CONCAT", "CONT", "GET_ROWS", "REPEAT", "MUL_MAT_ID", "ARGSORT", "SUM_ROWS", "DIV"]
CONFIGS = [
    ("cpu f32 KV (exact)", {"TIERLM_DEVICE": "cpu", "TIERLM_KV_F32": "1"}),
    ("cpu f16 KV", {"TIERLM_DEVICE": "cpu"}),
    ("gpu (normal)", {}),
    ("gpu f32 KV", {"TIERLM_KV_F32": "1"}),
    ("gpu no flash attn", {"TIERLM_NO_FA": "1"}),
    ("gpu no fusion", {"GGML_CUDA_DISABLE_FUSION": "1"}),
    ("gpu no CUDA graphs", {"GGML_CUDA_DISABLE_GRAPHS": "1"}),
    ("gpu launch blocking", {"CUDA_LAUNCH_BLOCKING": "1"}),
    ("gpu prompt steps 32", {"TIERLM_BATCH": "32"}),
    ("gpu cuBLAS f32", {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}),
    ("gpu, all ops above on cpu", {"TIERLM_CPU_OPS": ",".join(OPS)}),
] + [("gpu, %s on cpu" % op, {"TIERLM_CPU_OPS": op}) for op in OPS]
BASE_ENV = {k: v for k, v in os.environ.items() if k not in ("TIERLM_DEVICE", "TIERLM_KV_F32", "TIERLM_TRACE", "TIERLM_CPU_OPS")}


def run(path, ids, env, extra=()):
    """(logits or None, stderr, seconds)"""
    t0 = time.time()
    try:
        r = subprocess.run([EXE, path, *extra, *map(str, ids)], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env={**BASE_ENV, **env}, timeout=600)
    except subprocess.TimeoutExpired:
        return None, "timed out", time.time() - t0
    try:
        vals = np.array([float(w) for w in r.stdout.split()])
    except ValueError:
        vals = np.array([])
    if r.returncode != 0 or vals.size == 0:
        last = [l for l in r.stderr.splitlines() if l.strip()][-1:] or ["(no stderr)"]
        return None, "exit %d: %s" % (r.returncode, last[0][:160]), time.time() - t0
    return vals, r.stderr, time.time() - t0


def err_of(got, want):
    return float(np.abs(got - want).max() / np.abs(want).max())


def fmt(e):
    return "   ERROR" if e is None else ("%8.1e" % e) + ("*" if e >= LIMIT else " ")


TRACE = re.compile(r"^trace (\S+)\s+\[(\d+),(\d+),(\d+)\] sum (\S+) rms (\S+) \| last: (\S+) (\S+) (\S+) (\S+)")


def traces(stderr):
    """[(name#occurrence, rms, last4, shape)] in the order computed"""
    seen, out = {}, []
    for line in stderr.splitlines():
        m = TRACE.match(line)
        if not m:
            continue
        name = m.group(1)
        k = seen.get(name, 0)
        seen[name] = k + 1
        out.append(("%s#%d" % (name, k), float(m.group(6)), np.array([float(m.group(i)) for i in range(7, 11)]),
                    tuple(int(m.group(i)) for i in range(2, 5))))
    return out


def compare_traces(gpu_err, cpu_tr, gpu_tr):
    cpu = {n: (r, l, s) for n, r, l, s in cpu_tr}
    rows, first = [], None
    for n, r, l, s in gpu_tr:
        if n not in cpu:
            continue
        cr, cl, cs = cpu[n]
        scale = max(abs(cr), 1e-30)
        d_rms = abs(r - cr) / scale
        d_last = float(np.abs(l - cl).max()) / max(float(np.abs(cl).max()), scale)
        bad = max(d_rms, d_last) > 3e-2
        rows.append((n, s, cr, r, d_rms, d_last, bad))
        if bad and first is None:
            first = len(rows) - 1
    print("  traced tensors: %d on the GPU, %d on the CPU, %d paired by name and order" % (len(gpu_tr), len(cpu_tr), len(rows)))
    if not rows:
        print("  (no trace lines: TIERLM_TRACE printed nothing?)")
        return
    found = first is not None
    if not found:
        print("  no traced tensor differs by more than 3%% (logits error with the trace on: %s)" % fmt(gpu_err).strip())
        print("  -> if the logits are still wrong, the error is after the last traced tensor (output norm / head) or in"
              " a tensor not traced; if they are right, tracing (which splits the graph at every traced tensor) hides it")
        first = len(rows) - 1
    else:
        n = rows[first][0]
        print("  FIRST DIFFERENCE: %s (layer %s), shape %s: rms cpu %.5g gpu %.5g" % (n, n.split("#")[0].rsplit("-", 1)[-1], rows[first][1],
                                                                                 rows[first][2], rows[first][3]))
    print("  %-22s %-14s %12s %12s %9s %9s" % ("tensor#step", "shape", "rms cpu", "rms gpu", "d rms", "d last"))
    lo, hi = max(0, first - 12), min(len(rows), first + 12)
    for i in range(lo, hi):
        n, s, cr, r, dr, dl, bad = rows[i]
        print("  %-22s %-14s %12.5g %12.5g %9.1e %9.1e%s" % (n, "%dx%dx%d" % s, cr, r, dr, dl, "  <-- first" if i == first and found else ("  *" if bad else "")))
    worst = {}
    for n, s, cr, r, dr, dl, bad in rows:
        layer = n.split("#")[0].rsplit("-", 1)[-1]
        worst[layer] = max(worst.get(layer, 0.0), dr, dl)
    print("  worst difference per layer: " + ", ".join("%s: %.1e" % (k, v) for k, v in sorted(worst.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)))


def main():
    print("gdn_diag: %s, variants %s" % (EXE, ",".join(VARIANTS)), flush=True)
    for variant in VARIANTS:
        path = T["write_gguf"](variant)
        print("\n==== %s (%s) ====" % (NAMES.get(variant, variant), path), flush=True)
        sets = [("%d" % n, long_ids[:n]) for n in LENGTHS] + list(TEST_IDS.items())
        want = {k: T["reference"](np.array(ids), variant) for k, ids in sets}
        # 1. baseline, every length, on both devices
        base = {}
        for name, env in CONFIGS[:3]:
            row = {}
            for k, ids in sets:
                got, why, _ = run(path, ids, env)
                row[k] = None if got is None or got.size != want[k].size else err_of(got, want[k])
                if got is None:
                    print("  %s, %s tokens: %s" % (name, k, why))
            base[name] = row
        keys = [k for k, _ in sets]
        print("relative error by prompt length (whole prompt in one call; * = over the %.0e limit, ERROR = no logits)" % LIMIT)
        print("  %-28s" % "tokens" + "".join("%9s" % k[:8] for k in keys))
        for name, row in base.items():
            print("  %-28s" % name + "".join(fmt(row[k]) for k in keys), flush=True)
        gpu = base["gpu (normal)"]
        failing = [k for k in keys if gpu[k] is None or gpu[k] >= LIMIT]
        if not failing:
            print("  the GPU passes every length here: nothing to bisect (compare tiny_qwen35's own log)")
            pick = ["300"] if "300" in keys else keys[-1:]
        else:
            num = [k for k in failing if k.isdigit()]
            shortest = min(num, key=int) if num else failing[0]
            print("  failing lengths on the GPU: %s; shortest: %s" % (", ".join(failing), shortest))
            pick = [shortest] + [k for k in ("10 (test's)", "300") if k in failing and k != shortest]
        # 2. each switch, at the failing lengths
        print("\nwith each switch, at %s tokens (cleared = every one under the limit while the plain GPU run fails)" % ", ".join(pick))
        print("  %-36s" % "switch" + "".join("%12s" % k[:10] for k in pick))
        cleared = []
        for name, env in CONFIGS[3:]:
            errs, why_note = [], "wrong number of logits"
            for k in pick:
                ids = dict(sets)[k]
                got, why, _ = run(path, ids, env)
                errs.append(None if got is None or got.size != want[k].size else err_of(got, want[k]))
                if got is None:
                    errs[-1] = None
                    why_note = why
            line = "  %-36s" % name + "".join("%11s " % fmt(e).strip() for e in errs)
            if any(e is None for e in errs):
                line += "  (" + why_note + ")"
            ok = all(e is not None and e < LIMIT for e in errs)
            if ok and failing:
                cleared.append(name)
                line += "  <- cleared"
            print(line, flush=True)
        if failing:
            print("  cleared by: " + ("; ".join(cleared) if cleared else "nothing (not one op type alone, not a ggml-cuda switch)"))
        # 3. per-tensor trace at the shortest failing length
        k = pick[0]
        ids = dict(sets)[k]
        print("\nTIERLM_TRACE=1 at %s tokens: each traced tensor, CPU (f32 KV) against GPU (normal settings)" % k)
        g_got, g_err, _ = run(path, ids, {"TIERLM_TRACE": "1"})
        c_got, c_err, _ = run(path, ids, {"TIERLM_TRACE": "1", "TIERLM_DEVICE": "cpu", "TIERLM_KV_F32": "1"})
        if g_got is None or c_got is None:
            print("  trace run failed: gpu: %s / cpu: %s" % ("ok" if g_got is not None else g_err, "ok" if c_got is not None else c_err))
            continue
        ge = err_of(g_got, want[k]) if g_got.size == want[k].size else None
        print("  logits error with the trace on: gpu %s, cpu %s" % (fmt(ge).strip(), fmt(err_of(c_got, want[k])).strip()))
        compare_traces(ge, traces(c_err), traces(g_err))
    return 0


if __name__ == "__main__":
    sys.exit(main())
