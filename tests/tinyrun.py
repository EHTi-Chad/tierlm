"""Shared by the tiny-model tests: read the logits tierlm-logits printed.

A run that printed no numbers (or something that isn't a number) stops the test with a message naming the command,
its exit code and the end of its stderr, instead of a NumPy broadcast error a few lines later. (First GPU run,
RTX 5090 / Windows, 2026-12-19: several runs exited 0 with nothing on stdout, and the tests died on a 0-length array.)
"""
import sys

import numpy as np


def _fail(run, why):
    cmd = " ".join(str(a) for a in (run.args if isinstance(run.args, (list, tuple)) else [run.args]))
    err = (run.stderr or "").strip()
    out = (run.stdout or "")
    sys.stdout.flush()
    sys.exit(f"FAIL: tierlm-logits {why} (exit code {run.returncode})\n"
             f"  command: {cmd[:600]}\n"
             f"  stdout (start): {out[:300]!r}\n"
             f"  stderr (end):\n    " + "\n    ".join(err[-2500:].splitlines()))


def logits_of(run, rows=1, n=None):
    """The numbers run.stdout holds, as a vector (rows=1) or rows x vocab (rows=3 for --parallel 3).
    n: the vocabulary size, if the caller wants it checked."""
    words = (run.stdout or "").split()
    try:
        vals = [float(w) for w in words]
    except ValueError:
        bad = next(w for w in words if not _num(w))
        _fail(run, f"printed something that isn't a number ({bad[:60]!r})")
    if not vals:
        _fail(run, "printed no logits")
    if len(vals) % rows:
        _fail(run, f"printed {len(vals)} numbers, not a multiple of {rows} conversations")
    if n is not None and len(vals) != n * rows:
        _fail(run, f"printed {len(vals)} numbers, want {n * rows}")
    a = np.array(vals)
    return a.reshape(rows, -1) if rows > 1 else a


def _num(w):
    try:
        float(w)
        return True
    except ValueError:
        return False
