"""Checks P (placement) and G (identical graphs) for a candidate against the baseline, from one short guessing run
each. The line formats are engine/include/tlm/CHECK_LINES.md's, read by check_lines.py and nothing else.

  P  the placement report (TIERLM_SHOW_PLACEMENT's lines) and every "home ..." line (TIERLM_SHOW_HOMES: today's
     per-layer lines, and one "home tensor ..." line per tensor with "home experts ..." runs after a split one) are the
     same as the baseline's, byte for byte, in order. No times: those differ every run.
  G  the set of graphs the run recorded, as "graph: KIND tokens N nodes M hash H" lines (TIERLM_GRAPH_HASH=1), is the
     same as the baseline's. Until a build prints them G reports "no hook".
A line that starts like a P or G line but is not in the format makes that check "bad format" on either side.

A candidate that declares them in candidates.txt (4th field "expect: P G") fails when they differ: refactors that must
not move anything (SPLIT_PLAN S0-S8). For every other candidate the result is reported, not judged.
"""
import check_lines
from tools import parse_context, parse_times

PLACEMENT_PREFIXES = ("working memory on the GPU:", "  hot experts in VRAM:")


def _placement_lines(lines):
    out = []
    for l in lines:
        if l.startswith(PLACEMENT_PREFIXES) or (" layers in VRAM" in l and ", VRAM " in l):
            out.append(l.rstrip())
    return out


def capture(tools, model, env, ids_path, spec_env, n=16):
    e = dict(env, **spec_env)
    e.update(TIERLM_SHOW_PLACEMENT=1, TIERLM_SHOW_HOMES=1, TIERLM_GRAPH_HASH=1, TIERLM_TIMING=1)
    r = tools.call("logits", [model, "--gen-spec", n, "@" + ids_path], e)
    lines = [l for _, l in r.stderr]
    homes, tensors, p_err = check_lines.read_homes(lines)
    graphs, g_err = check_lines.read_graphs(lines)
    return {"ok": r.rc == 0, "placement": _placement_lines(lines), "homes": homes, "tensors": len(tensors), "graphs": graphs,
            "p_errors": p_err, "g_errors": g_err,
            "context": parse_context(lines), "load_s": parse_times(lines).get("load"),
            "why": None if r.rc == 0 else "exit %s: %s" % (r.rc, r.stderr_text()[-300:])}


def _diff(a, b, limit=4):
    sa, sb = set(a), set(b)
    return ["- " + x for x in a if x not in sb][:limit] + ["+ " + x for x in b if x not in sa][:limit]


def compare(base, cand, expect=()):
    """-> {"P": {...}, "G": {...}, "pass": bool, "why": str}; pass is False only for a declared check that differs."""
    out = {}
    if not base.get("ok") or not cand.get("ok"):
        why = "run failed: " + (base.get("why") or cand.get("why") or "")
        out["P"] = {"state": "error", "why": why}
        out["G"] = {"state": "error", "why": why}
    else:
        pb, pc = base["placement"] + base["homes"], cand["placement"] + cand["homes"]
        perr = [("baseline: " + e) for e in base.get("p_errors", [])] + [("candidate: " + e) for e in cand.get("p_errors", [])]
        gerr = [("baseline: " + e) for e in base.get("g_errors", [])] + [("candidate: " + e) for e in cand.get("g_errors", [])]
        if perr:
            out["P"] = {"state": "bad format", "why": "%d lines not in CHECK_LINES.md's P format" % len(perr), "diff": perr[:6]}
        elif not pb:
            out["P"] = {"state": "no report", "why": "the baseline printed no placement lines"}
        elif pb == pc:
            out["P"] = {"state": "same", "why": "%d placement lines identical (%d home lines, %d per tensor)" % (
                len(pb), len(base["homes"]), base.get("tensors", 0))}
        else:
            out["P"] = {"state": "differs", "why": "placement differs", "diff": _diff(pb, pc)}
        gb, gc = base["graphs"], cand["graphs"]
        if gerr:
            out["G"] = {"state": "bad format", "why": "%d lines not in CHECK_LINES.md's G format" % len(gerr), "diff": gerr[:6]}
        elif not gb and not gc:
            out["G"] = {"state": "no hook", "why": "no 'graph:' lines: this build has no TIERLM_GRAPH_HASH (CHECK_LINES.md, G)"}
        elif gb == gc:
            out["G"] = {"state": "same", "why": "%d graphs identical" % len(gb)}
        else:
            out["G"] = {"state": "differs", "why": "graphs differ", "diff": _diff(["%s/%d/%d/%s" % g for g in gb], ["%s/%d/%d/%s" % g for g in gc])}
    bad = [k for k in ("P", "G") if k in expect and out[k]["state"] != "same"]
    out["expect"] = sorted(expect)
    out["pass"] = not bad
    out["why"] = "; ".join("%s declared identical but %s%s" % (k, out[k]["state"], (": " + " | ".join(out[k].get("diff", [])[:2])) if out[k].get("diff") else "")
                           for k in bad) or "ok"
    return out
