"""Runs the repo's tiny-model tests (tests/tiny_*.py) only to collect the GGUF files they write.

usage: python collect_tiny.py <repo root> <out dir>

Each script runs in its own process with two hooks: gguf.GGUFWriter.close copies the files it wrote, and
subprocess.run (the call into a tierlm binary) copies every .gguf beside its arguments and then stops the script
(there is no tierlm binary here). Scripts that take case names on the command line are run once per case so every
case's file is written. Identical files are kept once.
"""
import hashlib, os, re, shutil, subprocess, sys

root, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(out, exist_ok=True)

HOOK = r'''
import glob, os, shutil, subprocess, sys
OUT, TAG = sys.argv[1], sys.argv[2]
script = sys.argv[3]
sys.argv = [script] + sys.argv[4:]
n = [0]
def grab(d):
    n[0] += 1   # one number a snapshot, so a split model's parts keep one stem
    for f in sorted(glob.glob(os.path.join(d, "*.gguf"))):
        shutil.copy(f, os.path.join(OUT, "%s.%03d.%s" % (TAG, n[0], os.path.basename(f))))
import gguf
_close = gguf.GGUFWriter.close
def close(self):
    _close(self)
    p = getattr(self, "path", None)
    if p: grab(os.path.dirname(os.path.abspath(str(p))))
gguf.GGUFWriter.close = close
class Stop(BaseException): pass
def run(args, *a, **k):
    for x in args:
        if isinstance(x, str) and x.endswith(".gguf") and os.path.exists(x): grab(os.path.dirname(os.path.abspath(x)))
    raise Stop()
subprocess.run = run
subprocess.check_output = run
os.remove = lambda *a, **k: None
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
src = open(script).read()
name = "__main__"
cut, after = os.environ.get("TINY_CUT"), os.environ.get("TINY_AFTER")
if after:   # only the script's definitions, then our own calls of its writers
    name = "tiny_collect"
    if cut: src = src[:src.index(cut)]
    src += "\n" + after + "\n"
try:
    exec(compile(src, script, "exec"), {"__name__": name, "__file__": script})
except (Stop, SystemExit):
    pass
'''

hook = os.path.join(out, "_hook.py")
open(hook, "w").write(HOOK)


def cases(script):
    """Case names a script takes on its command line (argv[2:]), or [None] for one run."""
    name = os.path.basename(script)
    src = open(script).read()
    if name in ("tiny_models.py", "tiny_gemma4.py", "tiny_inkling2.py"):
        m = re.search(r"^CASES = \{(.*?)^\}", src, re.S | re.M)
        return re.findall(r'^\s*"([^"]+)"\s*:', m.group(1), re.M)
    return [None]


# Writers the drivers reach only after a passing run: called directly (cut the driver off at the marker).
EXTRA = {
    "tiny_models.py": ("names = sys.argv[2:]",
                       "for i, n in enumerate(CASES): make(CASES[n][0], CASES[n][1], 100 + i, parts=3)"),
    "tiny_qwen35.py": ("for variant in NAMES:", "for v in NAMES: write_gguf(v)"),
    "tiny_sensenova.py": ("for name, var in VARIANTS.items():", "for n, v in VARIANTS.items(): write_gguf(n, v)"),
    "tiny_nemotron.py": (None, "write_gguf(scales=False)"),
}

raw = os.path.join(out, "_raw")
shutil.rmtree(raw, ignore_errors=True)
os.makedirs(raw)
summary = []
for script in sorted(os.listdir(os.path.join(root, "tests"))):
    if not (script.startswith("tiny_") and script.endswith(".py")):
        continue
    path = os.path.join(root, "tests", script)
    for case in cases(path):
        tag = script[:-3] + ("." + case if case else "")
        args = [sys.executable, hook, raw, tag, path, "/nonexistent/tierlm-logits"] + ([case] if case else [])
        r = subprocess.run(args, capture_output=True, text=True, timeout=600, cwd=out)
        got = len([f for f in os.listdir(raw) if f.startswith(tag + ".")])
        err = (r.stderr.strip().splitlines() or [""])[-1][:120]
        summary.append("%-40s files=%d%s" % (tag, got, "" if got else "  (" + err + ")"))
    if script in EXTRA:
        cut, after = EXTRA[script]
        tag = script[:-3] + ".extra"
        env = dict(os.environ, TINY_AFTER=after, **({"TINY_CUT": cut} if cut else {}))
        r = subprocess.run([sys.executable, hook, raw, tag, path, "/nonexistent/tierlm-logits"], capture_output=True,
                           text=True, timeout=600, cwd=out, env=env)
        got = len([f for f in os.listdir(raw) if f.startswith(tag + ".")])
        err = (r.stderr.strip().splitlines() or [""])[-1][:120]
        summary.append("%-40s files=%d%s" % (tag, got, "" if got else "  (" + err + ")"))

# keep each distinct file once (the split parts keep their -0000k-of-0000N names together)
seen = {}
for f in sorted(os.listdir(raw)):
    h = hashlib.sha256(open(os.path.join(raw, f), "rb").read()).hexdigest()
    if h in seen and not re.search(r"-\d{5}-of-\d{5}\.gguf$", f):
        continue
    seen[h] = f
    shutil.move(os.path.join(raw, f), os.path.join(out, f))
shutil.rmtree(raw)
print("\n".join(summary))
print("distinct files:", len([f for f in os.listdir(out) if f.endswith(".gguf")]))
