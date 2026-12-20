"""Speed, from the times tierlm-logits's lines arrive (no tool in the tree times a templated, greedy, speculative reply
itself; see the README's "What the tools can't do yet").

Every timed run sets TIERLM_SHOW_PLACEMENT=1, so tierlm-logits prints "working memory on the GPU: ..." once the model is
loaded and placed, before any token is read. That line is the start mark: loading never counts.
  speculative reply (--gen-spec N):  end mark = its "steps ..., drafted ..., accepted ..." line, printed as soon as
                                     the reply is done (before the ids, before the model is freed)
  plain reply (--gen N):             end mark = the process's exit (it prints nothing on stderr at the end)
  prompt (--gen 1 on a long prompt): end mark = the process's exit
Each figure is the difference of two runs, a long one and a short one, so what both share drops out: the prompt, the
first step's graph capture, and (for exit marks) freeing the model.
  reply tok/s  = (N_long - N_short) / (time_long - time_short)        (tokens N_short+1 .. N_long: warm)
  prompt tok/s = (ids_long - ids_short) / (time_long - time_short)    (ids_short+1 .. ids_long, read in batches)
A rep is one long and one short run (their order alternates); the result is the median rep, with the spread of all
reps beside it.
"""
import re
import statistics

from tools import parse_ids

START = "working memory on the GPU:"
SPEC_END = re.compile(r"^steps (\d+), drafted (\d+), accepted (\d+)(?:, lookup (\d+)/(\d+))?")
RUN_LINE = re.compile(r"prompt ([\d.]+) tok/s \| generation: (\d+) tokens in ([\d.]+)s \(([\d.]+) tok/s\)")


def _span(res, spec):
    """Seconds from the start mark to the end mark, or None (and why)."""
    if res.rc != 0 or res.timed_out:
        return None, "exit %s%s" % (res.rc, " (timed out)" if res.timed_out else "")
    t0 = res.first_time(START)
    if t0 is None:
        return None, "no '%s' line: not on a GPU, or TIERLM_SHOW_PLACEMENT not honoured" % START
    if spec:
        for t, line in res.stderr:
            if SPEC_END.match(line):
                return t - t0, None
        return None, "no 'steps ...' line"
    return res.t_exit - t0, None


def spec_stats(res):
    for _, line in res.stderr:
        m = SPEC_END.match(line)
        if m:
            g = [int(x) if x else 0 for x in m.groups()]
            return {"steps": g[0], "drafted": g[1], "accepted": g[2], "lookup_ok": g[3], "looked": g[4]}
    return None


def _summary(rates, notes):
    good = [r for r in rates if r is not None and r > 0]
    if not good:
        return {"ok": False, "median": None, "reps": rates, "notes": notes}
    med = statistics.median(good)
    spread = (max(good) - min(good)) / med * 100 if len(good) > 1 else 0.0
    return {"ok": True, "median": med, "reps": rates, "spread_pct": spread, "notes": notes}


def reply_pair(tools, model, env, ids_path, spec, n_long, n_short, long_first):
    """One rep: a long and a short reply. Returns (rate or None, long run's ids, spec stats, note)."""
    flag = "--gen-spec" if spec else "--gen"
    env = dict(env, TIERLM_SHOW_PLACEMENT=1)
    runs = {}
    for n in ((n_long, n_short) if long_first else (n_short, n_long)):
        runs[n] = tools.call("logits", [flag, n, "@" + ids_path], env)
    dl, wl = _span(runs[n_long], spec)
    ds, ws = _span(runs[n_short], spec)
    ids = parse_ids(runs[n_long].stdout)
    st = spec_stats(runs[n_long]) if spec else None
    if dl is None or ds is None:
        return None, ids, st, "long run: %s; short run: %s" % (wl or "ok", ws or "ok")
    if dl <= ds:
        return None, ids, st, "long run (%.3f s) not longer than short run (%.3f s)" % (dl, ds)
    return (n_long - n_short) / (dl - ds), ids, st, None


def prompt_pair(tools, model, env, long_path, n_long_ids, short_path, n_short_ids, long_first):
    env = dict(env, TIERLM_SHOW_PLACEMENT=1)
    runs = {}
    order = (("L", long_path), ("S", short_path)) if long_first else (("S", short_path), ("L", long_path))
    for k, p in order:
        runs[k] = tools.call("logits", ["--gen", 1, "@" + p], env)
    dl, wl = _span(runs["L"], False)
    ds, ws = _span(runs["S"], False)
    if dl is None or ds is None:
        return None, "long run: %s; short run: %s" % (wl or "ok", ws or "ok")
    if dl <= ds:
        return None, "long prompt (%.3f s) not longer than short prompt (%.3f s)" % (dl, ds)
    return (n_long_ids - n_short_ids) / (dl - ds), None


def warmup(tools, model, env, ids_path):
    """One untimed run: reads the model file into the OS's file cache and lets the driver settle."""
    r = tools.call("logits", ["--gen", 4, "@" + ids_path], dict(env, TIERLM_SHOW_PLACEMENT=1))
    return r.rc == 0, r


def run_256k(tools, model, env, prompt_text, n, ctx, vram_mb):
    """tierlm-run at the full context (it times its own reply; plain greedy; the prompt is plain text with no chat
    template, because tierlm-run doesn't parse control tokens). Its prompt figure is a cold first call."""
    args = [model, prompt_text, "-n", n, "-c", ctx, "--split", "auto"]
    if vram_mb:
        args += ["--vram", vram_mb]
    r = tools.call("run", args, env)
    for _, line in r.stderr:
        m = RUN_LINE.search(line)
        if m:
            return {"ok": True, "prompt_cold_tps": float(m.group(1)), "tokens": int(m.group(2)), "seconds": float(m.group(3)),
                    "reply_tps": float(m.group(4))}
    return {"ok": False, "why": "exit %s, no timing line. %s" % (r.rc, r.stderr_text()[-300:])}
