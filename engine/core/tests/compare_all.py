"""Compares gguf_diff (the engine's reader) with gguf-py on every .gguf in the given folders.

usage: python compare_all.py [--ggml <gguf_diff built with ggml>] <gguf_diff> <folder> [folder ...]
With --ggml the reference is ggml's reader instead of gguf-py (a file ggml refuses is counted, not failed: ggml
refuses arrays of arrays, which gguf-py and the engine's reader read).

Each file is compared on its own (--one); the first part of a split model is also compared as the whole model.
A file gguf-py can't read (tensor types it doesn't know) is compared with a <name>.expect file beside it instead.
Prints one line a file and a total; exit 1 on any difference.
"""
import collections, os, re, subprocess, sys

args = sys.argv[1:]
ggml = None
if args[0] == "--ggml":
    ggml = args[1]; args = args[2:]
exe, folders = args[0], args[1:]
refused = 0
here = os.path.dirname(os.path.abspath(__file__))
py = [sys.executable, "-I", os.path.join(here, "gguf_py_dump.py")]


def run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    return r.returncode, r.stdout.decode("latin-1"), r.stderr.decode("latin-1")


files = sorted(os.path.join(d, f) for d in folders for f in os.listdir(d) if f.endswith(".gguf"))
bad, n_kv, n_t, n_cmp, types = 0, 0, 0, 0, collections.Counter()
for f in files:
    modes = [["--one"]]
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", f)
    if m and m.group(1) == "00001":
        modes.append([])
    for mode in modes:
        rc, a, err = run([exe, *mode, f])
        expect = f[:-5] + ".expect"
        if ggml:
            rb, b, berr = run([ggml, "--ggml", *mode, f])
            src = "ggml"
            if rb != 0 and rc == 0:
                refused += 1
                print("GGML-REFUSES %s: %s" % (os.path.basename(f), berr.strip().splitlines()[0][:150]))
                continue
        elif os.path.exists(expect):
            b, rb, src = open(expect, encoding="latin-1").read(), 0, "expect"
        else:
            rb, b, berr = run([*py, *mode, f])
            src = "gguf-py"
        label = os.path.basename(f) + (" (whole model)" if mode == [] else "")
        if rc != 0 or rb != 0 or a != b:
            bad += 1
            print("DIFF %s rc=%d %s=%d %s" % (label, rc, src, rb, err.strip()[:200]))
            al, bl = a.splitlines(), b.splitlines()
            shown = 0
            for i in range(max(len(al), len(bl))):
                x = al[i] if i < len(al) else "<none>"
                y = bl[i] if i < len(bl) else "<none>"
                if x != y and shown < 4:
                    print("   tlm:  " + x[:200]); print("   %s: %s" % (src, y[:200])); shown += 1
            continue
        kv = sum(1 for l in a.splitlines() if l.startswith("kv "))
        t = [l for l in a.splitlines() if l.startswith("tensor ")]
        for l in t:
            types[l.split()[3]] += 1
        n_cmp += 1
        if mode == ["--one"]:
            n_kv += kv; n_t += len(t)
        print("SAME %-60s kv=%d tensors=%d (%s)" % (label, kv, len(t), src))
print("reference=%s files=%d comparisons=%d same=%d differ=%d keys=%d tensors=%d%s" % (
    "ggml" if ggml else "gguf-py", len(files), n_cmp + bad, n_cmp, bad, n_kv, n_t,
    " ggml-refused=%d" % refused if ggml else ""))
print("tensor types seen: " + " ".join("%s:%d" % kv for kv in sorted(types.items())))
sys.exit(1 if bad else 0)
