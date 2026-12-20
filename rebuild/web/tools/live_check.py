#!/usr/bin/env python3
"""Checks that a reply drawn piece by piece while it streams (liveReply) shows the same text as the reply drawn
whole (renderMd), at every step, for replies with code blocks, a web page, thinking, lists, tables and maths.
Needs fake_server.py running.  python3 live_check.py --url http://127.0.0.1:8899/"""
import argparse, json, sys
from playwright.sync_api import sync_playwright
sys.path.insert(0, __import__("os").path.dirname(__file__))
from fake_server import reply_text, tokenize

SAMPLES = {
 "y1": reply_text(3000),
 "page": "Here is a page:\n```\n<!doctype html>\n<html><body>\n<h1>Hi</h1>\n\n<p>x</p>\n</body></html>\n```\n\nDone.\n",
 "think": "<think>\nLet me think.\n\n```py\nprint(1)\n\nprint(2)\n```\nok\n</think>\n\nAnswer:\n```cpp\nint a;\n\nint b;\n```\nEnd.",
 "mixed": "# Title\n\nPara with `code` and **bold**.\n\n1. one\n2. two\n   ```\n   indented\n   ```\n3. three\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
          "Maths $x^2$ and $$\\int_0^1 x\\,dx$$\n\nText right before a fence:\n~~~js\nconst x = 1;\n\n// ``` inside\nconst y = 2;\n~~~\n"
          "After.\n\n```\nunclosed at the end\n\nstill code\n",
 "crlf": "Intro\r\n\r\n```c\r\nint main() {\r\n\r\n  return 0;\r\n}\r\n```\r\n\r\nBye\r\n",
}

JS = r"""([text, step]) => {
  const norm = el => { const c = el.cloneNode(true); c.querySelectorAll("button, .codelang, summary").forEach(b => b.remove()); return c.textContent.replace(/\s+/g, " ").trim(); };
  const bubble = document.createElement("div"); bubble.className = "msg assistant"; document.getElementById("messages").appendChild(bubble);
  let bad = 0, first = null, n = 0, codeBad = 0, liveSteps = 0, firstCode = null;
  const codes = el => [...el.querySelectorAll("pre code")].map(c => c.textContent).join("\u0001");
  const ref = document.createElement("div");
  for (let i = step; ; i += step) {
    const t = text.slice(0, Math.min(i, text.length));
    liveReply(bubble, t); n++;
    const md = bubble.querySelector(".md");
    ref.innerHTML = renderMd(t.replace(/\r/g, ""));
    const a = norm(md), b = norm(ref);
    if (a !== b) { bad++; if (!first) first = { at: t.length, live: a.slice(-160), whole: b.slice(-160) }; }
    else if (codes(md) !== codes(ref)) { codeBad++; if (!firstCode) firstCode = { at: t.length, live: JSON.stringify(codes(md).slice(-80)), whole: JSON.stringify(codes(ref).slice(-80)) }; }
    if (md.querySelector(".livecode")) liveSteps++;
    if (i >= text.length) break;
  }
  bubble.remove();
  return { steps: n, mismatches: bad, code_mismatches: codeBad, steps_drawn_incrementally: liveSteps, first, firstCode };
}"""

ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8899/"); a = ap.parse_args()
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
    pg = b.new_page(); pg.goto(a.url); pg.wait_for_selector("#app:not([hidden])"); pg.wait_for_timeout(500)
    for name, text in SAMPLES.items():
        for step in (1, 7, 64):
            if name == "y1" and step == 1: continue
            r = pg.evaluate(JS, [text, step])
            print(name, "step", step, json.dumps(r))
    b.close()
