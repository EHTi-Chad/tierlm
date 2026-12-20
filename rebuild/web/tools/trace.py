#!/usr/bin/env python3
"""A Chrome trace of a few seconds of a streamed reply, summed by event and thread: where each frame's time goes
(script, style, layout, paint, raster, GPU/compositor). Needs fake_server.py running.
  python3 trace.py --rate 500 --tokens 6000 --secs 3 [--save trace.json]"""
import argparse, json, collections
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8899/"); ap.add_argument("--rate", type=float, default=500)
ap.add_argument("--tokens", type=int, default=6000); ap.add_argument("--secs", type=float, default=3)
ap.add_argument("--save", default=""); ap.add_argument("--chrome", default="/usr/bin/google-chrome")
ap.add_argument("--args", default="")
a = ap.parse_args()
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=a.chrome, args=["--no-sandbox"] + [x for x in a.args.split(",") if x])
    ctx = b.new_context(viewport={"width": 1600, "height": 950}); pg = ctx.new_page()
    pg.goto(a.url); pg.wait_for_selector("#app:not([hidden])"); pg.wait_for_timeout(800)
    pg.click("button.sechead:has-text('Model info')"); pg.wait_for_timeout(300)
    pg.evaluate("document.getElementById('map').scrollIntoView({block: 'center'})"); pg.wait_for_timeout(300)
    pg.evaluate("""([r, n]) => { const f = window.fetch; window.fetch = (u, o) => (String(u).startsWith("/api/chat") ? f(u + "?tps=" + r + "&tokens=" + n, o) : f(u, o)); }""", [a.rate, a.tokens])
    pg.fill("#input", "Create a C++ class called human."); pg.click("#send")
    pg.wait_for_function("document.querySelector('.msg.assistant.streaming .md') && document.querySelector('.msg.assistant.streaming .md').textContent.length > 2000", timeout=120000)
    b.start_tracing(page=pg, categories=["devtools.timeline", "disabled-by-default-devtools.timeline", "blink", "cc", "gpu", "viz", "toplevel"])
    pg.wait_for_timeout(int(a.secs * 1000))
    raw = b.stop_tracing()
    b.close()
tr = json.loads(raw)
ev = tr["traceEvents"] if isinstance(tr, dict) else tr
if a.save: open(a.save, "w").write(raw.decode() if isinstance(raw, bytes) else raw)
tn = {}
for e in ev:
    if e.get("ph") == "M" and e.get("name") == "thread_name": tn[(e["pid"], e["tid"])] = e["args"]["name"]
tot = collections.defaultdict(float)
for e in ev:
    if e.get("ph") == "X" and "dur" in e:
        tot[(tn.get((e["pid"], e["tid"]), "?"), e["name"])] += e["dur"] / 1000
frames = sum(1 for e in ev if e.get("name") in ("DrawFrame",))
print("DrawFrame events:", frames, "in", a.secs, "s")
for (t, n), v in sorted(tot.items(), key=lambda kv: -kv[1])[:40]:
    print(f"{v:9.1f} ms  {t:28s} {n}")
fn = collections.defaultdict(float); cnt = collections.Counter()
for e in ev:
    if e.get("ph") == "X" and e.get("name") in ("FunctionCall", "TimerFire", "FireAnimationFrame", "EventDispatch") and "dur" in e:
        d = e.get("args", {}).get("data", {})
        k = e["name"] + ":" + str(d.get("functionName") or d.get("type") or d.get("id") or "") + ":" + str(d.get("lineNumber", ""))
        fn[k] += e.get("tdur", e["dur"]) / 1000; cnt[k] += 1
print("-- script entry points (thread CPU ms)")
for k, v in sorted(fn.items(), key=lambda kv: -kv[1])[:15]: print(f"{v:9.1f} ms  x{cnt[k]:5d}  {k}")
cpu = collections.defaultdict(float)
for e in ev:
    if e.get("ph") == "X" and "tdur" in e and tn.get((e["pid"], e["tid"])) == "CrRendererMain":
        cpu[e["name"]] += e["tdur"] / 1000
print("-- main thread CPU (thread time), ms in", a.secs, "s")
for k in ["ThreadControllerImpl::RunTask", "ProxyMain::BeginMainFrame", "FireAnimationFrame", "FunctionCall", "UpdateLayoutTree", "Layout", "Paint", "PrePaint", "Commit", "Layerize", "ParseHTML", "MajorGC", "MinorGC", "V8.GC_SCAVENGER", "EventDispatch", "TimerFire"]:
    print(f"{cpu.get(k, 0):9.1f}  {k}")
thr = collections.defaultdict(float)
for e in ev:
    if e.get("ph") == "X" and "tdur" in e and e["name"] in ("ThreadControllerImpl::RunTask", "ThreadPool_RunTask"):
        thr[tn.get((e["pid"], e["tid"]), "?")] += e["tdur"] / 1000
print("-- CPU by thread:", {k: round(v) for k, v in sorted(thr.items(), key=lambda kv: -kv[1])[:8]})
