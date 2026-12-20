#!/usr/bin/env python3
"""Before/after table from two measure.py result files.  python3 compare.py ../results/before.json ../results/after.json"""
import json, sys
B, A = (json.load(open(f)) for f in sys.argv[1:3])
def g(r, *k, d="-"):
    for x in k:
        if not isinstance(r, dict) or x not in r: return d
        r = r[x]
    return r
rows = [("frames/s while streaming", ("frames", "fps")), ("frame gap p95 (ms)", ("frames", "p95_ms")), ("frame gap max (ms)", ("frames", "max_ms")),
        ("frames over 50 ms", ("frames", "over_50ms")), ("long frames (LoAF)", ("long_frames", "n")), ("longest frame (ms)", ("long_frames", "max_ms")),
        ("main-thread CPU ms/s", ("per_second", "task_ms")), ("script ms/s", ("per_second", "script_ms")), ("layout ms/s", ("per_second", "layout_ms")),
        ("layouts/s", ("per_second", "layouts")), ("style ms/s", ("per_second", "style_ms")),
        ("late: main CPU ms/s (trace)", ("trace", "late", "main_cpu_ms_per_s")), ("late: CPU per frame p95 (ms)", ("trace", "late", "cpu_per_frame_ms", "p95")),
        ("late: frames (2.5-4 s window)", ("trace", "late", "frames")),
        ("JS heap start→end (MB)", ("heap_mb",)), ("scroll after: frames/s", ("scroll", "fps")), ("scroll after: p95 (ms)", ("scroll", "p95_ms"))]
print("| | " + " | ".join(f"{int(b['rate'])} tok/s before | after" for b in B) + " |")
print("|---|" + "---|---|" * len(B))
for name, k in rows:
    cells = []
    for b, a in zip(B, A):
        cells += [str(g(b, *k)), str(g(a, *k))]
    print(f"| {name} | " + " | ".join(cells) + " |")
for b, a in zip(B, A):
    print(f"\n{int(b['rate'])} tok/s errors before {b['errors'][:1]} after {a['errors'][:1]}; long-frame scripts before {b['long_frames']['scripts_ms_by_fn'][:4]} after {a['long_frames']['scripts_ms_by_fn'][:4]}")
