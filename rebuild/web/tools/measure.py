#!/usr/bin/env python3
"""Measures how smoothly tierlm's page draws a streamed reply, in headless Chrome (Playwright).

Needs fake_server.py running (same folder). For each rate: opens the page, sends a message, and while the reply
streams records every screen frame (requestAnimationFrame gaps), long animation frames (Chrome's LoAF entries,
with the script that ran in them), style recalcs and layouts (CDP Performance metrics), a CPU profile (self time
by function), JS heap and DOM size. Then scrolls the finished reply with the mouse wheel and records frames again.

  python3 measure.py --url http://127.0.0.1:8899/ --rates 50,200,500,1000 --tokens 16000 --out before.json
"""
import argparse, json, statistics, sys, time
from playwright.sync_api import sync_playwright

INSTR = r"""
(() => {
  const M = window.__m = { frames: [], loaf: [], longtask: [], on: false, first: 0, end: 0 };
  let prev = 0;
  const tick = t => { if (M.on && prev) M.frames.push(t - prev); prev = t; requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
  try {
    new PerformanceObserver(l => { if (!M.on) return; for (const e of l.getEntries()) M.loaf.push({ d: e.duration,
      block: e.blockingDuration, render: e.renderStart ? e.startTime + e.duration - e.renderStart : 0,
      style: e.styleAndLayoutStart ? e.startTime + e.duration - e.styleAndLayoutStart : 0,
      scripts: (e.scripts || []).map(s => ({ f: s.sourceFunctionName || s.invoker || "", d: s.duration, fl: s.forcedStyleAndLayoutDuration || 0 })) }); })
      .observe({ type: "long-animation-frame", buffered: false });
  } catch (e) {}
  try { new PerformanceObserver(l => { if (M.on) for (const e of l.getEntries()) M.longtask.push(e.duration); }).observe({ type: "longtask" }); } catch (e) {}
})();
"""

SHOW_MAP = True

def pct(a, p):
    if not a: return 0
    a = sorted(a); k = min(len(a) - 1, max(0, int(round(p / 100 * (len(a) - 1)))))
    return a[k]

def frame_stats(fr):
    if not fr: return {}
    return {"frames": len(fr), "fps": round(1000 * len(fr) / sum(fr), 1), "p50_ms": round(pct(fr, 50), 1),
            "p95_ms": round(pct(fr, 95), 1), "p99_ms": round(pct(fr, 99), 1), "max_ms": round(max(fr), 1),
            "over_20ms_pct": round(100 * sum(1 for f in fr if f > 20) / len(fr), 1),
            "over_50ms": sum(1 for f in fr if f > 50)}

def metrics(cdp):
    return {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}

def profile_top(prof, n=12):
    nodes = {x["id"]: x for x in prof["nodes"]}
    self_us = {}
    samples, deltas = prof.get("samples", []), prof.get("timeDeltas", [])
    for sid, dt in zip(samples, deltas):
        cf = nodes[sid]["callFrame"]
        key = (cf["functionName"] or "(anon)") + (":" + str(cf["lineNumber"] + 1) if cf.get("url", "").endswith("index.html") else "")
        if cf["functionName"] in ("(idle)", "(program)"): key = cf["functionName"]
        self_us[key] = self_us.get(key, 0) + dt
    tot = sum(v for k, v in self_us.items() if k != "(idle)")
    top = sorted(((k, v) for k, v in self_us.items() if k != "(idle)"), key=lambda kv: -kv[1])[:n]
    return {"busy_ms": round(tot / 1000), "top": [(k, round(v / 1000, 1)) for k, v in top]}

MAIN_CATS = {"FunctionCall": "script", "UpdateLayoutTree": "style", "Layout": "layout", "Paint": "paint", "PrePaint": "paint",
             "Layerize": "paint", "Commit": "commit", "MinorGC": "gc", "MajorGC": "gc", "ParseHTML": "parse"}

def trace_window(browser, pg, secs):
    browser.start_tracing(page=pg, categories=["devtools.timeline", "disabled-by-default-devtools.timeline", "toplevel", "cc"])
    pg.wait_for_timeout(int(secs * 1000))
    raw = browser.stop_tracing()
    tr = json.loads(raw); ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    tn = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name"}
    main = [e for e in ev if e.get("ph") == "X" and "tdur" in e and tn.get((e["pid"], e["tid"])) == "CrRendererMain"]
    top = [e for e in main if e["name"] == "ThreadControllerImpl::RunTask"]
    cats = {}
    for e in main:
        c = MAIN_CATS.get(e["name"])
        if c: cats[c] = cats.get(c, 0) + e["tdur"] / 1000
    # nested events (a forced layout inside a script call) are counted in both: script is shown less what it forced
    busy = sum(e["tdur"] for e in top) / 1000
    # main-thread CPU in each frame: the top-level tasks between one BeginMainFrame and the next
    bmf = sorted(e["ts"] for e in main if e["name"] == "ProxyMain::BeginMainFrame")
    per = []
    for i in range(len(bmf) - 1):
        a0, a1 = bmf[i], bmf[i + 1]
        per.append(sum(e["tdur"] for e in top if a0 <= e["ts"] < a1) / 1000)
    return {"secs": secs, "main_cpu_ms_per_s": round(busy / secs, 1), "by_kind_ms_per_s": {k: round(v / secs, 1) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])},
            "frames": len(bmf), "cpu_per_frame_ms": {"p50": round(pct(per, 50), 2), "p95": round(pct(per, 95), 2), "max": round(max(per or [0]), 2),
                                                     "over_8ms_pct": round(100 * sum(1 for x in per if x > 8) / max(1, len(per)), 1)}}

def run_rate(browser, url, rate, tokens, scroll=True, profile=False, trace=True):
    ctx = browser.new_context(viewport={"width": 1600, "height": 950})
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.add_init_script(INSTR)
    pg.goto(url)
    pg.wait_for_selector("#app:not([hidden])", timeout=15000)
    pg.wait_for_timeout(800)
    if SHOW_MAP:   # Model info opened and the expert map scrolled into view, as when watching it during a reply
        pg.click("button.sechead:has-text('Model info')"); pg.wait_for_timeout(300)
        pg.evaluate("document.getElementById('map').scrollIntoView({block: 'center'})"); pg.wait_for_timeout(300)
    # every request this page makes for a reply asks the fake server for this rate and length
    pg.evaluate("""([r, n]) => { const f = window.fetch; window.fetch = (u, o) => (String(u).startsWith("/api/chat") ?
                  f(u + "?tps=" + r + "&tokens=" + n, o) : f(u, o)); }""", [rate, tokens])
    cdp = ctx.new_cdp_session(pg)
    cdp.send("Performance.enable", {"timeDomain": "threadTicks"})
    cdp.send("Profiler.enable"); cdp.send("Profiler.setSamplingInterval", {"interval": 500})
    pg.fill("#input", "Create a C++ class called human. It must have 20 properties and all of the required methods to make it a class. Please comment throughout it.")
    pg.click("#send")
    # wait for the first word, then measure until the reply is done
    pg.wait_for_function("document.querySelector('.msg.assistant.streaming .md') && document.querySelector('.msg.assistant.streaming .md').textContent.length > 0", timeout=120000)
    heap0 = pg.evaluate("performance.memory ? performance.memory.usedJSHeapSize : 0")
    m0 = metrics(cdp)
    if profile: cdp.send("Profiler.start")
    pg.evaluate("window.__m.on = true; window.__m.first = performance.now()")
    traces = {}
    if trace:
        want = tokens * 3.6
        for name, frac in (("early", 0.15), ("late", 0.8)):
            try:
                pg.wait_for_function(f"(document.querySelector('.msg.assistant.streaming .md')?.textContent.length || 1e12) >= {want * frac}", timeout=tokens / rate * 1000 * 4 + 60000, polling=250)
                if pg.evaluate("!!document.querySelector('.msg.assistant.streaming')"): traces[name] = trace_window(browser, pg, 2.5 if rate >= 200 else 4)
            except Exception as e:
                traces[name] = {"error": str(e)[:200]}
    pg.wait_for_function("!document.querySelector('.msg.assistant.streaming')", timeout=tokens / rate * 1000 * 4 + 60000, polling=250)
    pg.evaluate("window.__m.on = false; window.__m.end = performance.now()")
    prof = cdp.send("Profiler.stop")["profile"] if profile else None
    m1 = metrics(cdp)
    heap1 = pg.evaluate("performance.memory ? performance.memory.usedJSHeapSize : 0")
    M = pg.evaluate("window.__m")
    dom = pg.evaluate("document.getElementsByTagName('*').length")
    secs = (M["end"] - M["first"]) / 1000
    d = lambda k: m1.get(k, 0) - m0.get(k, 0)
    loaf = M["loaf"]
    by_fn = {}
    for e in loaf:
        for s in e["scripts"]:
            by_fn[s["f"]] = by_fn.get(s["f"], 0) + s["d"]
    res = {"rate": rate, "tokens": tokens, "stream_s": round(secs, 2), "errors": errs[:5],
           "frames": frame_stats(M["frames"]),
           "long_frames": {"n": len(loaf), "total_ms": round(sum(e["d"] for e in loaf)), "blocking_ms": round(sum(e["block"] for e in loaf)),
                           "max_ms": round(max([e["d"] for e in loaf] or [0])),
                           "style_layout_ms": round(sum(e["style"] for e in loaf)),
                           "scripts_ms_by_fn": sorted(((k, round(v)) for k, v in by_fn.items()), key=lambda kv: -kv[1])[:8]},
           "longtasks": {"n": len(M["longtask"]), "total_ms": round(sum(M["longtask"]))},
           "per_second": {"layouts": round(d("LayoutCount") / secs, 1), "style_recalcs": round(d("RecalcStyleCount") / secs, 1),
                          "layout_ms": round(1000 * d("LayoutDuration") / secs, 1), "style_ms": round(1000 * d("RecalcStyleDuration") / secs, 1),
                          "script_ms": round(1000 * d("ScriptDuration") / secs, 1), "task_ms": round(1000 * d("TaskDuration") / secs, 1)},
           "per_token_us": {"layout": round(1e6 * d("LayoutDuration") / tokens), "style": round(1e6 * d("RecalcStyleDuration") / tokens),
                            "script": round(1e6 * d("ScriptDuration") / tokens)},
           "heap_mb": [round(heap0 / 1e6, 1), round(heap1 / 1e6, 1)], "dom_nodes": dom,
           "profile": profile_top(prof) if prof else None, "trace": traces}
    if scroll:
        pg.evaluate("window.__m.frames = []; window.__m.loaf = []; window.__m.on = true")
        pg.mouse.move(700, 500)
        for i in range(60):
            pg.mouse.wheel(0, -400 if i < 30 else 400); pg.wait_for_timeout(33)
        pg.evaluate("window.__m.on = false")
        S = pg.evaluate("window.__m")
        res["scroll"] = frame_stats(S["frames"]); res["scroll"]["long_frames"] = len(S["loaf"])
    ctx.close()
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8899/")
    ap.add_argument("--rates", default="50,200,500,1000"); ap.add_argument("--tokens", type=int, default=16000)
    ap.add_argument("--out", default=""); ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    ap.add_argument("--noscroll", action="store_true"); ap.add_argument("--profile", action="store_true"); ap.add_argument("--notrace", action="store_true")
    ap.add_argument("--nomap", action="store_true", help="leave Model info (the expert map) closed")
    a = ap.parse_args()
    global SHOW_MAP
    SHOW_MAP = not a.nomap
    out = []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=a.chrome or None, args=["--no-sandbox", "--enable-precise-memory-info"])
        for r in [float(x) for x in a.rates.split(",")]:
            n = a.tokens if r >= 200 else min(a.tokens, int(r * 40))   # (50 tok/s: 40 s of it, not 5 minutes)
            res = run_rate(b, a.url, r, n, not a.noscroll, a.profile, not a.notrace)
            print(json.dumps(res), flush=True)
            out.append(res)
        b.close()
    if a.out: json.dump(out, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
