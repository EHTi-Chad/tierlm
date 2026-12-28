#!/usr/bin/env python3
"""Summarise `ptxas -v` output: one line per kernel with registers, stack frame and spill bytes.

    ptxas -arch=sm_86 -O3 -v file.ptx -o /dev/null 2>&1 | python3 -I tools/ptxas_regs.py [--only-issues]

Names are demangled with c++filt when it is installed. The last line counts kernels with spills.
"""
import re
import shutil
import subprocess
import sys


def demangle(names):
    if not names or not shutil.which("c++filt"):
        return names
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
    return out if len(out) == len(names) else names


def short(name):
    name = name.replace("tlm::", "")
    return re.sub(r"\((?:const )?[A-Za-z]+Args\)$", "", name)


def main():
    only = "--only-issues" in sys.argv
    rows, cur = [], None
    for line in sys.stdin:
        m = re.search(r"Compiling entry function '([^']+)' for '(\w+)'", line)
        if m:
            cur = {"name": m.group(1), "arch": m.group(2), "regs": 0, "stack": 0, "st": 0, "ld": 0}
            rows.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            cur["stack"], cur["st"], cur["ld"] = (int(x) for x in m.groups())
        m = re.search(r"Used (\d+) registers", line)
        if m:
            cur["regs"] = int(m.group(1))
    names = demangle([r["name"] for r in rows])
    spills = 0
    for r, n in zip(rows, names):
        bad = r["st"] or r["ld"]
        spills += 1 if bad else 0
        if only and not bad and not r["stack"]:
            continue
        print(f"{r['arch']:7} {short(n)[:60]:60} regs {r['regs']:3}  stack {r['stack']:4}  spill {r['st']}/{r['ld']}")
    print(f"{len(rows)} kernels, {spills} with spills")


if __name__ == "__main__":
    main()
