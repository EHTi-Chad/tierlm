#!/usr/bin/env python3
"""Summarise an AMDGPU assembly file (clang -x hip -S): VGPRs and private (scratch, i.e. spilled) bytes per kernel.

    python3 -I tools/amdgpu_regs.py build/compile_check_w3_gfx1100.s [--only-issues]
"""
import re
import shutil
import subprocess
import sys


def main():
    path = sys.argv[1]
    only = "--only-issues" in sys.argv
    s = open(path).read()
    rows = []
    for b in s.split(".end_amdhsa_kernel"):
        mn = re.search(r"\.amdhsa_kernel (\S+)", b)
        if not mn:
            continue
        priv = re.search(r"\.amdhsa_private_segment_fixed_size (\d+)", b)
        vg = re.search(r"\.amdhsa_next_free_vgpr (\d+)", b)
        rows.append([mn.group(1), int(vg.group(1)) if vg else 0, int(priv.group(1)) if priv else 0])
    if shutil.which("c++filt") and rows:
        out = subprocess.run(["c++filt"], input="\n".join(r[0] for r in rows), capture_output=True, text=True).stdout.splitlines()
        if len(out) == len(rows):
            for r, n in zip(rows, out):
                r[0] = n.replace("tlm::", "")
    for r in rows:
        if only and not r[2]:
            continue
        print(f"{r[0][:60]:60} vgpr {r[1]:3}  scratch {r[2]}")
    print(f"{len(rows)} kernels, {sum(1 for r in rows if r[2])} with scratch, max vgpr {max((r[1] for r in rows), default=0)}")


if __name__ == "__main__":
    main()
