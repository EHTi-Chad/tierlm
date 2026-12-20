"""The accuracy check: a reference captured once from the current path, and a comparison every candidate must pass
before any of its speed is reported.

What is captured for one setup (model + its settings), all greedy, all from tierlm-logits:
  gen        the first N_ACC reply tokens for the Y1 prompt (--gen N_ACC), token ids
  steptop    teacher-forced: the Y1 prompt and those reply tokens fed one at a time (--step with TIERLM_STEP_TOP=K):
             at every position the K likeliest next tokens with their log-probabilities (the token-at-a-time path,
             the one replies use)
  final      the same ids read in one call (the prompt path): the last position's full logits
  trace      TIERLM_TRACE=1 with TIERLM_ENGINE=0 (the trace exists only on ggml's graph): each named per-layer result's
             sum, RMS and first numbers, for the Y1 prompt read in one call
The baseline is captured twice; the difference between its two captures is the run-to-run floor, saved beside it.

A candidate passes when (tolerances in TOL, settable from gate.bat):
  gen      its greedy reply equals the reference's, or first differs where the reference's top two were a near tie
           (log-prob gap < tie_eps) -- after that the texts differ honestly and comparing further means nothing
  steptop  at every position the same top token unless the reference's gap there is < tie_eps; the reference top
           token's log-prob differs by at most mean_dlp on average and max_dlp at worst
  final    KL(reference || candidate) over the whole vocabulary <= kl_max, same top token (unless a near tie)
  trace    each traced result's RMS within trace_rms_rel (relative) of the reference's, when both have a trace
           (the prompt path through ggml's graph; check L, in layers.py, compares the token engine on decode steps)
Speculative replies (Y1, Y3, Y4) are greedy too: the timed runs' ids are checked against the candidate's own `gen` by
the same tie rule (guessing must not change the reply).

"Never less accurate" (PLAN rule 6) is judged against a CPU reference when CPU_REFERENCE=1 (the default): the same
steptop and final captures on the CPU with a 32-bit context memory. A candidate further from it than the baseline
(beyond the cpu_margin_* margins) fails even if it is close to the GPU reference; a candidate that differs from the GPU
reference but is no further from the CPU one than the baseline passes (e.g. a more precise kernel).
"""
import gzip
import json
import math
import os

from tools import parse_floats, parse_ids, parse_steptop, parse_trace, read_ids, write_ids

TOL = {
    "tie_eps": 0.25,       # nats: a top-1 flip where the reference's top-2 gap is below this is a near tie, allowed
    "mean_dlp": 0.02,      # nats: mean |change| of the reference top token's log-prob over all positions
    "max_dlp": 0.50,       # nats: the largest such change anywhere
    "kl_max": 0.005,       # nats: KL(reference || candidate) of the prompt path's last logits
    "trace_rms_rel": 0.05, # relative: a traced per-layer result's RMS
    "layer_rel": 0.03,     # check L: max |engine - ggml| / max |ggml| of one traced vector (or of its first numbers)
    "layer_cos": 0.999,    # check L: cosine of a whole traced vector against ggml's
    "cpu_margin_rel": 0.25,  # against the CPU reference: further than the baseline by more than 25% ...
    "cpu_margin_dlp": 0.002, # ... plus 0.002 nats (mean change) ...
    "cpu_margin_kl": 0.0002, # ... or plus 0.0002 nats (KL) counts as less accurate
}


def tol_from_env():
    t = dict(TOL)
    for k in t:
        v = os.environ.get("ACC_" + k.upper())
        if v:
            t[k] = float(v)
    return t


# ---- running the four captures ----
def run_captures(tools, model, env, y1_ids_path, n_acc, top_k, workdir, tag, with_trace=True, tf_gen=None):
    """Runs gen, steptop, final (and trace) with env; writes their raw outputs into workdir as <tag>.*; returns them.
    steptop and final read the Y1 prompt followed by tf_gen (the reference's reply) when given, else by this run's own
    reply, so that every capture compared with the reference has read exactly the same ids."""
    os.makedirs(workdir, exist_ok=True)
    out = {"ok": True, "errors": []}
    r = tools.call("logits", [model, "--gen", n_acc, "@" + y1_ids_path], env)
    gen = parse_ids(r.stdout)
    if r.rc != 0 or len(gen) != n_acc:
        out["ok"] = False
        out["errors"].append("--gen %d: exit %s, %d ids. %s" % (n_acc, r.rc, len(gen), r.stderr_text()[-400:]))
        return out
    out["gen"] = gen
    out["tf_gen"] = list(tf_gen) if tf_gen is not None else gen
    tf = read_ids(y1_ids_path) + out["tf_gen"]
    tf_path = os.path.join(workdir, tag + ".tf_ids.txt")
    write_ids(tf_path, tf)
    r = tools.call("logits", [model, "--step", "@" + tf_path], dict(env, TIERLM_STEP_TOP=top_k))
    st = parse_steptop(r.stdout)
    if r.rc != 0 or len(st) != len(tf):
        out["ok"] = False
        out["errors"].append("--step (TIERLM_STEP_TOP): exit %s, %d rows for %d ids. %s" % (r.rc, len(st), len(tf), r.stderr_text()[-400:]))
        return out
    out["steptop"] = st
    r = tools.call("logits", [model, "@" + tf_path], env)
    fl = parse_floats(r.stdout)
    if r.rc != 0 or len(fl) < 2:
        out["ok"] = False
        out["errors"].append("final logits: exit %s, %d numbers. %s" % (r.rc, len(fl), r.stderr_text()[-400:]))
        return out
    out["final"] = fl
    if with_trace:
        r = tools.call("logits", [model, "@" + y1_ids_path], dict(env, TIERLM_TRACE=1, TIERLM_ENGINE=0))
        out["trace"] = parse_trace([l for _, l in r.stderr])
        if r.rc != 0:
            out["errors"].append("trace run: exit %s (trace left out)" % r.rc)
            out["trace"] = []
    return out


def save_reference(ref_dir, cap, meta):
    os.makedirs(ref_dir, exist_ok=True)
    write_ids(os.path.join(ref_dir, "gen.txt"), cap["gen"])
    with open(os.path.join(ref_dir, "steptop.txt"), "w", encoding="ascii") as f:
        for t, row in enumerate(cap["steptop"]):
            f.write("%d %s\n" % (t, " ".join("%d:%.6f" % (i, lp) for i, lp in row)))
    with gzip.open(os.path.join(ref_dir, "final_logits.txt.gz"), "wt", encoding="ascii") as f:
        f.write("\n".join("%.6g" % v for v in cap["final"]) + "\n")
    with open(os.path.join(ref_dir, "trace.txt"), "w", encoding="utf-8") as f:
        for name, shape, s, rms, last in cap.get("trace") or []:
            f.write("trace %s %s sum %.6g rms %.6g | last: %s\n" % (name, shape, s, rms, " ".join("%.5g" % x for x in last)))
    with open(os.path.join(ref_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)


def load_reference(ref_dir):
    p = lambda n: os.path.join(ref_dir, n)
    if not os.path.isfile(p("meta.json")):
        return None
    with open(p("meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(p("steptop.txt"), encoding="ascii") as f:
        st = parse_steptop(f.read())
    with gzip.open(p("final_logits.txt.gz"), "rt", encoding="ascii") as f:
        fl = parse_floats(f.read())
    tr = []
    if os.path.isfile(p("trace.txt")):
        with open(p("trace.txt"), encoding="utf-8") as f:
            tr = parse_trace(f.read().splitlines())
    return {"meta": meta, "gen": read_ids(p("gen.txt")), "steptop": st, "final": fl, "trace": tr}


# ---- comparing ----
def _gap(row):
    return row[0][1] - row[1][1] if len(row) > 1 else float("inf")


def compare_gen(ref, cand_ids, prompt_len, tol, n=None):
    """Greedy ids against the reference's. The reference's steptop row prompt_len + j - 1 predicted reply token j
    (valid only while the ids that steptop read, ref["tf_gen"], are the same as ref["gen"] up to j)."""
    rg = ref["gen"][:n] if n else ref["gen"]
    m = min(len(rg), len(cand_ids))
    j = next((i for i in range(m) if rg[i] != cand_ids[i]), None)
    if j is None:
        if len(cand_ids) < len(rg):
            return {"pass": False, "why": "only %d of %d tokens" % (len(cand_ids), len(rg)), "same": len(cand_ids)}
        return {"pass": True, "same": len(rg), "why": "identical"}
    row_i = prompt_len + j - 1
    st = ref["steptop"]
    tg = ref.get("tf_gen")
    if tg is not None and list(tg[:j]) != list(rg[:j]):
        return {"pass": True, "same": j, "unjudged": True,
                "why": "first differs at reply token %d, past where the step check's ids match (not judged)" % j}
    if 0 <= row_i < len(st):
        g = _gap(st[row_i])
        if g < tol["tie_eps"]:
            return {"pass": True, "same": j, "why": "first differs at reply token %d, a near tie (gap %.3f nats)" % (j, g)}
        return {"pass": False, "same": j, "why": "first differs at reply token %d where the reference was sure (gap %.3f nats)" % (j, g)}
    return {"pass": False, "same": j, "why": "first differs at reply token %d (no reference row to judge it)" % j}


def compare_steptop(ref_rows, cand_rows, tol):
    n = min(len(ref_rows), len(cand_rows))
    if n == 0 or len(cand_rows) != len(ref_rows):
        return {"pass": False, "why": "%d rows against the reference's %d" % (len(cand_rows), len(ref_rows))}
    flips, ties, dlps, worst_at = 0, 0, [], -1
    for t in range(n):
        r, c = ref_rows[t], cand_rows[t]
        top = r[0][0]
        if c[0][0] != top:
            if _gap(r) < tol["tie_eps"]:
                ties += 1
            else:
                flips += 1
        cd = dict(c)
        # the reference top token's log-prob in the candidate (if it fell out of the candidate's top K, at most its
        # K-th: the difference counted is then a lower bound)
        lp = cd.get(top, c[-1][1])
        d = abs(lp - r[0][1])
        if not dlps or d > max(dlps):
            worst_at = t
        dlps.append(d)
    mean = sum(dlps) / len(dlps)
    mx = max(dlps)
    ok = flips == 0 and mean <= tol["mean_dlp"] and mx <= tol["max_dlp"]
    why = []
    if flips:
        why.append("%d top-token changes where the reference was sure" % flips)
    if mean > tol["mean_dlp"]:
        why.append("mean log-prob change %.4f > %.4f" % (mean, tol["mean_dlp"]))
    if mx > tol["max_dlp"]:
        why.append("largest log-prob change %.4f > %.4f (position %d)" % (mx, tol["max_dlp"], worst_at))
    return {"pass": ok, "positions": n, "flips": flips, "near_tie_flips": ties, "mean_dlp": mean, "max_dlp": mx,
            "worst_at": worst_at, "why": "; ".join(why) or "within tolerance"}


def _log_softmax(v):
    m = max(v)
    s = sum(math.exp(x - m) for x in v)
    lse = m + math.log(s)
    return [x - lse for x in v]


def compare_final(ref_logits, cand_logits, tol):
    if len(ref_logits) != len(cand_logits):
        return {"pass": False, "why": "%d logits against the reference's %d" % (len(cand_logits), len(ref_logits))}
    lp, lq = _log_softmax(ref_logits), _log_softmax(cand_logits)
    kl = sum(math.exp(a) * (a - b) for a, b in zip(lp, lq) if a > -60)
    r1 = max(range(len(lp)), key=lp.__getitem__)
    c1 = max(range(len(lq)), key=lq.__getitem__)
    srt = sorted(lp, reverse=True)
    gap = srt[0] - srt[1]
    same_top = r1 == c1 or gap < tol["tie_eps"]
    ok = kl <= tol["kl_max"] and same_top
    why = []
    if kl > tol["kl_max"]:
        why.append("KL %.5f > %.5f" % (kl, tol["kl_max"]))
    if not same_top:
        why.append("top token %d instead of %d" % (c1, r1))
    return {"pass": ok, "kl": kl, "top_same": r1 == c1, "why": "; ".join(why) or "within tolerance"}


def compare_trace(ref_tr, cand_tr, tol):
    if not ref_tr or not cand_tr:
        return {"pass": True, "skipped": True, "why": "no trace on one side"}
    n = min(len(ref_tr), len(cand_tr))
    worst, worst_name = 0.0, ""
    for a, b in zip(ref_tr[:n], cand_tr[:n]):
        if a[0] != b[0]:
            return {"pass": False, "why": "traces name different results at the same place (%s / %s)" % (a[0], b[0])}
        rel = abs(a[3] - b[3]) / max(abs(a[3]), 1e-12)
        if rel > worst:
            worst, worst_name = rel, a[0]
    ok = worst <= tol["trace_rms_rel"] and len(ref_tr) == len(cand_tr)
    why = "within tolerance" if ok else ("RMS of %s off by %.1f%%" % (worst_name, 100 * worst) if worst > tol["trace_rms_rel"]
                                         else "%d traced results against the reference's %d" % (len(cand_tr), len(ref_tr)))
    return {"pass": ok, "results": n, "worst_rms_rel": worst, "worst": worst_name, "why": why}


def compare_all(ref, cap, prompt_len, tol):
    if not cap.get("ok"):
        return {"pass": False, "why": "; ".join(cap.get("errors") or ["the captures did not run"])}
    g = compare_gen(ref, cap["gen"], prompt_len, tol)
    s = compare_steptop(ref["steptop"], cap["steptop"], tol)
    f = compare_final(ref["final"], cap["final"], tol)
    t = compare_trace(ref.get("trace"), cap.get("trace"), tol)
    ok = g["pass"] and s["pass"] and f["pass"] and t["pass"]
    why = "; ".join("%s: %s" % (k, v["why"]) for k, v in (("reply", g), ("steps", s), ("prompt logits", f), ("trace", t)) if not v["pass"])
    return {"pass": ok, "gen": g, "steptop": s, "final": f, "trace": t, "why": why or "all within tolerance"}


# ---- the CPU reference: the yardstick for "never less accurate" ----
def capture_truth(tools, model, env, y1_ids_path, ref, tdir):
    """steptop and final for the Y1 prompt + the reference's reply, with env (the CPU, 32-bit context memory)."""
    os.makedirs(tdir, exist_ok=True)
    tf = read_ids(y1_ids_path) + ref["gen"]
    tf_path = os.path.join(tdir, "tf_ids.txt")
    write_ids(tf_path, tf)
    top_k = len(ref["steptop"][0]) if ref["steptop"] else 8
    r = tools.call("logits", [model, "--step", "@" + tf_path], dict(env, TIERLM_STEP_TOP=top_k), timeout=4 * 3600)
    st = parse_steptop(r.stdout)
    if r.rc != 0 or len(st) != len(tf):
        return {"ok": False, "errors": ["CPU steps: exit %s, %d rows for %d ids" % (r.rc, len(st), len(tf))]}
    r = tools.call("logits", [model, "@" + tf_path], env, timeout=4 * 3600)
    fl = parse_floats(r.stdout)
    if r.rc != 0 or len(fl) != len(ref["final"]):
        return {"ok": False, "errors": ["CPU final logits: exit %s, %d numbers" % (r.rc, len(fl))]}
    cap = {"gen": ref["gen"], "steptop": st, "final": fl, "trace": []}
    save_reference(tdir, cap, {"ref_gen": _h(ref["gen"]), "env": {k: str(v) for k, v in env.items()}})
    cap["ok"] = True
    return cap


def load_truth(tdir, ref):
    t = load_reference(tdir)
    if t is None or t["meta"].get("ref_gen") != _h(ref["gen"]):
        return None
    t["ok"] = True
    return t


def _h(ids):
    import hashlib
    return hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()[:16]


def distance(truth, cap):
    """How far a capture is from the CPU reference: mean |change| of the CPU's top token's log-prob over the steps,
    and KL(CPU || capture) of the prompt path's logits. (Both read the same ids: the reference's reply.)"""
    s = compare_steptop(truth["steptop"], cap["steptop"], {"tie_eps": 1e9, "mean_dlp": 1e9, "max_dlp": 1e9})
    f = compare_final(truth["final"], cap["final"], {"tie_eps": 1e9, "kl_max": 1e9})
    return {"mean_dlp": s.get("mean_dlp"), "max_dlp": s.get("max_dlp"), "kl": f.get("kl")}


def judge_vs_cpu(base, cand, tol):
    """less_accurate: further from the CPU reference than the baseline by more than the margins; closer: no further
    on either measure."""
    if not base or not cand or None in (base.get("mean_dlp"), cand.get("mean_dlp"), base.get("kl"), cand.get("kl")):
        return None
    rel = tol.get("cpu_margin_rel", 0.25)
    worse_dlp = cand["mean_dlp"] > base["mean_dlp"] * (1 + rel) + tol.get("cpu_margin_dlp", 0.002)
    worse_kl = cand["kl"] > base["kl"] * (1 + rel) + tol.get("cpu_margin_kl", 0.0002)
    closer = cand["mean_dlp"] <= base["mean_dlp"] and cand["kl"] <= base["kl"]
    why = "mean change from the CPU %.4f (baseline %.4f), KL %.2e (baseline %.2e)" % (cand["mean_dlp"], base["mean_dlp"], cand["kl"], base["kl"])
    return {"less_accurate": worse_dlp or worse_kl, "closer": closer, "why": why}
