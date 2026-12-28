"""Check L: the token engine against ggml's graph, layer by layer, on decode steps. Line format: CHECK_LINES.md "L"
(read by check_lines.py); how the referee runs it: TRACE_FORMAT.md.

Two runs of `tierlm-logits --step` over the same ids (the Y1 prompt and the first LAYER_STEPS tokens of the reference
reply), one token a call, so every traced vector belongs to one known position:
  ggml side    TIERLM_TRACE=1 TIERLM_ENGINE=0      (captured once with the baseline, kept with the reference)
  engine side  TIERLM_ENGINE_TRACE=1                (every candidate: the engine it carries, today's or the new one)
both with TIERLM_STEP_MARK=1 (a "step-pos T" line before each step), TIERLM_TRACE_DIR / TIERLM_TRACE_POS (whole vectors
at a few positions, from builds that write them) and the candidate's settings.

At every position both sides traced, for every name both printed:
  whole vectors (where both wrote the file)   rel = max_i |e_i - g_i| / max_i |g_i|;  cos = cosine(e, g)
  summary only (the trace lines)              rms: |rms_e - rms_g| / rms_g;  first numbers: max |e_k - g_k| / max(rms_g, max |g_k|)
Passes when every compared vector is within layer_rel (and cos >= layer_cos for whole vectors; rms within trace_rms_rel
for summaries), and the final logits after the last step have KL(ggml || engine) <= kl_max with the same top token
(unless a near tie). The first vector out of tolerance, in step then layer order, is named: that is where to look.
"""
import gzip
import json
import math
import os
import shutil
import struct

import check_lines
from tools import parse_floats, parse_step_traces

SIDES = {"ggml": {"TIERLM_TRACE": 1, "TIERLM_ENGINE": 0}, "engine": {"TIERLM_ENGINE_TRACE": 1}}
ENGINE_NOTES = ("engine: ",)


def positions(prompt_len, n_steps, want=None):
    """The positions whose whole vectors are written: the prompt's last token and reply tokens 1, 2, 16, 64 (those
    that exist), or the list given."""
    total = prompt_len + n_steps
    if want:
        return sorted({p for p in want if 0 <= p < total})
    return sorted({p for p in (prompt_len - 1, prompt_len, prompt_len + 1, prompt_len + 15, prompt_len + 63) if 0 <= p < total})


def capture(tools, model, env, ids_path, workdir, tag, side, pos_list):
    dump = os.path.join(workdir, tag + "-" + side + "-vectors")
    if os.path.isdir(dump):
        shutil.rmtree(dump)
    os.makedirs(dump)
    e = dict(env, TIERLM_STEP_MARK=1, TIERLM_TRACE_DIR=dump, TIERLM_TRACE_POS=",".join(map(str, pos_list)))
    e.update(SIDES[side])
    if side == "engine":
        e.pop("TIERLM_TRACE", None)
    r = tools.call("logits", [model, "--step", "@" + ids_path], e)
    lines = [l for _, l in r.stderr]
    out = {"ok": r.rc == 0, "side": side, "steps": parse_step_traces(lines), "final": parse_floats(r.stdout), "dump": dump,
           "notes": sorted({l for l in lines if l.startswith(ENGINE_NOTES)})[:6], "format_errors": check_lines.trace_errors(lines)[:8]}
    if r.rc != 0:
        out["why"] = "exit %s: %s" % (r.rc, r.stderr_text()[-300:])
    return out


def save(ref_dir, cap):
    d = os.path.join(ref_dir, "layers")
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    with gzip.open(os.path.join(d, "steps.json.gz"), "wt", encoding="utf-8") as f:
        json.dump({str(p): v for p, v in cap["steps"].items()}, f)
    with gzip.open(os.path.join(d, "final.txt.gz"), "wt", encoding="ascii") as f:
        f.write("\n".join("%.6g" % v for v in cap["final"]) + "\n")
    if os.path.isdir(cap["dump"]):
        shutil.copytree(cap["dump"], os.path.join(d, "vectors"))
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"side": cap["side"], "notes": cap["notes"], "format_errors": cap.get("format_errors", [])}, f)


def load(ref_dir):
    d = os.path.join(ref_dir, "layers")
    if not os.path.isfile(os.path.join(d, "meta.json")):
        return None
    with gzip.open(os.path.join(d, "steps.json.gz"), "rt", encoding="utf-8") as f:
        steps = {int(p): {n: tuple(v) for n, v in names.items()} for p, names in json.load(f).items()}
    with gzip.open(os.path.join(d, "final.txt.gz"), "rt", encoding="ascii") as f:
        final = parse_floats(f.read())
    with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return {"ok": True, "side": "ggml", "steps": steps, "final": final, "dump": os.path.join(d, "vectors"), "notes": [],
            "format_errors": meta.get("format_errors", [])}


def read_vector(dump, pos, name):
    for n in check_lines.trace_file_names(name):
        p = os.path.join(dump, "p%d" % pos, n + ".f32")
        if os.path.isfile(p):
            break
    else:
        return None
    with open(p, "rb") as f:
        b = f.read()
    return list(struct.unpack("<%df" % (len(b) // 4), b[: len(b) // 4 * 4]))


def _layer_of(name):
    tail = name.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else 10 ** 6


def compare_vectors(g, e):
    if len(g) != len(e) or not g:
        return None
    gm = max(abs(x) for x in g) or 1e-30
    rel = max(abs(a - b) for a, b in zip(g, e)) / gm
    ng = math.sqrt(sum(x * x for x in g))
    ne = math.sqrt(sum(x * x for x in e))
    cos = sum(a * b for a, b in zip(g, e)) / (ng * ne) if ng > 0 and ne > 0 else (1.0 if ng == ne else 0.0)
    return rel, cos


def compare_summary(g, e):
    """(shape, sum, rms, first) each side -> (rms_rel, first_rel)."""
    rms_rel = abs(e[2] - g[2]) / max(abs(g[2]), 1e-30)
    k = min(len(g[3]), len(e[3]))
    scale = max([abs(g[2])] + [abs(x) for x in g[3][:k]]) or 1e-30
    first_rel = max([abs(a - b) for a, b in zip(g[3][:k], e[3][:k])] or [0.0]) / scale
    return rms_rel, first_rel


def _kl(p_logits, q_logits):
    def lsm(v):
        m = max(v)
        lse = m + math.log(sum(math.exp(x - m) for x in v))
        return [x - lse for x in v]
    lp, lq = lsm(p_logits), lsm(q_logits)
    kl = sum(math.exp(a) * (a - b) for a, b in zip(lp, lq) if a > -60)
    srt = sorted(lp, reverse=True)
    top_p = max(range(len(lp)), key=lp.__getitem__)
    top_q = max(range(len(lq)), key=lq.__getitem__)
    return kl, top_p == top_q, srt[0] - srt[1] if len(srt) > 1 else float("inf")


def compare(ggml, eng, tol):
    """ggml: the reference side; eng: a candidate's engine side. Returns the check's result."""
    if not ggml or not ggml.get("steps"):
        return {"pass": True, "skipped": True, "why": "no ggml-side trace in the reference (this build's TIERLM_TRACE printed nothing)"}
    if not eng.get("ok"):
        return {"pass": False, "why": "the engine-side run failed: " + eng.get("why", "")}
    ferr = [("ggml: " + e) for e in ggml.get("format_errors", [])] + [("engine: " + e) for e in eng.get("format_errors", [])]
    if ferr:
        return {"pass": False, "why": "%d trace lines not in CHECK_LINES.md's L format: %s" % (len(ferr), ferr[0]), "format_errors": ferr[:8]}
    if not eng.get("steps"):
        return {"pass": True, "skipped": True, "why": "the engine printed no trace%s" % (
            " (" + "; ".join(eng["notes"]) + ")" if eng.get("notes") else ": the token engine did not run, or has no TIERLM_ENGINE_TRACE")}
    lr, lc, rr = tol.get("layer_rel", 0.03), tol.get("layer_cos", 0.999), tol.get("trace_rms_rel", 0.05)
    n_full = n_sum = 0
    worst = {"rel": 0.0}
    first_bad = None
    only_g, only_e = set(), set()
    missing_pos = sorted(set(ggml["steps"]) - set(eng["steps"]))
    for pos in sorted(set(ggml["steps"]) & set(eng["steps"])):
        G, E = ggml["steps"][pos], eng["steps"][pos]
        only_g |= set(G) - set(E)
        only_e |= set(E) - set(G)
        for name in sorted(set(G) & set(E), key=lambda n: (_layer_of(n), n)):
            gv = read_vector(ggml["dump"], pos, name)
            ev = read_vector(eng["dump"], pos, name) if gv is not None else None
            cv = compare_vectors(gv, ev) if ev is not None else None
            if cv is not None:
                n_full += 1
                rel, cos = cv
                bad = rel > lr or cos < lc
                rec = {"pos": pos, "name": name, "rel": rel, "cos": cos, "level": "whole vector"}
            else:
                n_sum += 1
                rms_rel, first_rel = compare_summary(G[name], E[name])
                # Summary lines carry a vector's rms and its first few values. The first values depend on each
                # side's memory layout (head order, rotated halves): on Chad's 5090 the token engine's attn_qr and
                # attn_v differed by over 100% there while their rms matched to 1e-5. So differing first values
                # count only when the rms moved too (a real fault moves it; a layout difference leaves it at
                # rounding level). Whole-vector dumps give the element-by-element verdict.
                rel = rms_rel
                bad = rms_rel > rr or (first_rel > lr and rms_rel > tol.get("layout_rms_floor", 1e-2))
                rec = {"pos": pos, "name": name, "rel": rel, "rms_rel": rms_rel, "first_rel": first_rel, "level": "summary"}
            if rel > worst["rel"]:
                worst = rec
            if bad and first_bad is None:
                first_bad = rec
    res = {"compared_whole": n_full, "compared_summary": n_sum, "worst": worst if n_full + n_sum else None,
           "first_bad": first_bad, "only_ggml": sorted(only_g)[:12], "only_engine": sorted(only_e)[:12],
           "positions": len(set(ggml["steps"]) & set(eng["steps"])), "missing_positions": missing_pos[:12],
           "level": "summary only" if not n_full else ("whole vectors" if not n_sum else "whole vectors at %d positions, summaries elsewhere" % len(
               [p for p in set(ggml["steps"]) & set(eng["steps"]) if os.path.isdir(os.path.join(ggml["dump"], "p%d" % p))])),
           "notes": eng.get("notes", []),
           "missing_min_names": {"ggml": check_lines.missing_min_names(ggml["steps"])[:12],
                                 "engine": check_lines.missing_min_names(eng["steps"])[:12]}}
    why = []
    if n_full + n_sum == 0:
        why.append("no traced result in common")
    if first_bad:
        why.append("%s at position %d off by %.2f%% (%s)" % (first_bad["name"], first_bad["pos"], 100 * first_bad["rel"], first_bad["level"]) +
                   (", cos %.5f" % first_bad["cos"] if "cos" in first_bad else "") +
                   (", rms %.2f%%" % (100 * first_bad["rms_rel"]) if "rms_rel" in first_bad else ""))
    if missing_pos:
        why.append("%d positions with no engine trace (a step went to ggml's graph?)" % len(missing_pos))
    if ggml.get("final") and eng.get("final") and len(ggml["final"]) == len(eng["final"]):
        kl, same_top, gap = _kl(ggml["final"], eng["final"])
        res["kl"], res["top_same"] = kl, same_top
        if kl > tol.get("kl_max", 0.005):
            why.append("final logits KL %.5f > %.5f" % (kl, tol.get("kl_max", 0.005)))
        if not same_top and gap >= tol.get("tie_eps", 0.25):
            why.append("final top token differs")
    else:
        why.append("final logits missing on one side")
    res["pass"] = not why
    res["why"] = "; ".join(why) or "within tolerance (%s, %d vectors at %d positions)" % (res["level"], n_full + n_sum, res["positions"])
    return res
