#!/usr/bin/env python3
"""Registers, spills and occupancy of the prompt (prefill) kernels from `ptxas -v` output (tests/gemm.mk regs).

    python3 -I tests/gemm_regs.py build/p5/gemm_sm_75.ptxas build/p5/gemm_sm_120.ptxas ...

Occupancy = resident blocks an SM, the smallest of: registers (65,536 an SM, allocated per warp in units of 256),
threads (1,024 an SM on sm_75, 1,536 on sm_86 / sm_89 / sm_120), shared memory (64 KB an SM on sm_75, 100 KB on
sm_86 / 89 / 120; 1 KB reserved a block) and 16 / 24 blocks. Block sizes and dynamic shared memory are the launches'
(gemm.cuh, prefill_*.cuh); code-book formats add their table (IQ2_S 8 KB, IQ1_S/M 16 KB) to the product's 20-41 KB.
k_gemm: Q8_0, Q4_K, Q6_K, NVFP4 and Q2_K (the most registers) by name, the other formats as the largest; other kernels
one line a family; every instantiation with spills is listed.
"""
import re
import shutil
import subprocess
import sys

SM = {"sm_75": (1024, 64 * 1024, 16), "sm_86": (1536, 100 * 1024, 16), "sm_89": (1536, 100 * 1024, 24), "sm_120": (1536, 100 * 1024, 24)}
TAB = {16: 256 * 8, 17: 512 * 8, 22: 1024 * 8, 18: 256 * 4, 21: 512 * 4, 19: 2048 * 8, 29: 2048 * 8}   # code books, bytes


def demangle(names):
    if not names or not shutil.which("c++filt"):
        return names
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
    return out if len(out) == len(names) else names


def launch(name):
    """threads, dynamic shared memory bytes"""
    m = re.search(r"k_gemm<(\d+), (\d+), (true|false)>", name)
    if m:
        return (256 if m.group(2) == "128" else 128), TAB.get(int(m.group(1)), 0)
    if "k_gemm_f" in name or "k_pf_gdn_scan" in name or "k_pf_gdn_prep" in name or "k_pf_gdn_norm" in name:
        return 128, 0
    m = re.search(r"k_pf_attn<(\d+),", name)
    if m:
        hd = int(m.group(1))
        return 256, 32 * 4 * (hd // 4 + 4) * 4
    return 256, 0


def main():
    for path in sys.argv[1:]:
        rows, cur = [], None
        for line in open(path):
            m = re.search(r"Compiling entry function '([^']+)' for '(\w+)'", line)
            if m:
                cur = {"name": m.group(1), "arch": m.group(2), "regs": 0, "smem": 0, "spill": 0}
                rows.append(cur)
            m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m and cur:
                cur["spill"] = int(m.group(1)) + int(m.group(2))
            m = re.search(r"Used (\d+) registers", line)
            if m and cur:
                cur["regs"] = int(m.group(1))
            m = re.search(r"(\d+) bytes smem", line)
            if m and cur:
                cur["smem"] = int(m.group(1))
        names = demangle([r["name"] for r in rows])
        for r, n in zip(rows, names):
            r["name"] = n.replace("tlm::", "").replace("(GemmArgs)", "").replace("void ", "")
        families = {}
        for r in rows:
            thr, dyn = launch(r["name"])
            maxthr, smem_sm, maxblk = SM.get(r["arch"], SM["sm_120"])
            regs_warp = (max(r["regs"], 1) * 32 + 255) // 256 * 256
            by_regs = 65536 // (regs_warp * (thr // 32))
            by_thr = maxthr // thr
            sm_blk = r["smem"] + dyn + 1024
            by_smem = smem_sm // sm_blk
            r["occ"] = min(by_regs, by_thr, by_smem, maxblk)
            r["warps"] = r["occ"] * thr // 32
            r["lim"] = "regs" if r["occ"] == by_regs else "smem" if r["occ"] == by_smem else "threads"
            r["thr"], r["sm_blk"] = thr, sm_blk
            m = re.search(r"k_gemm<(\d+),", r["name"])
            key = {8: "Q8_0", 12: "Q4_K", 14: "Q6_K", 40: "NVFP4", 10: "Q2_K"}
            if m and int(m.group(1)) in key:
                fam = r["name"].replace("k_gemm<" + m.group(1) + ",", "k_gemm<" + key[int(m.group(1))] + ",")
            else:
                fam = re.sub(r"<\d+, ", "<T, ", r["name"])
                if m:
                    fam += " (max)"
            if fam not in families or r["regs"] > families[fam]["regs"]:
                families[fam] = r
        arch = rows[0]["arch"] if rows else "?"
        print(f"== {arch}: {len(rows)} kernels, {sum(1 for r in rows if r['spill'])} with spills")
        for fam, r in sorted(families.items()):
            print(f"  {fam:44s} max regs {r['regs']:3d}  smem {r['sm_blk'] / 1024:5.1f} KB  {r['thr']:3d} thr  "
                  f"{r['occ']:2d} blocks/SM = {r['warps']:2d} warps ({r['lim']})")
        for r in rows:
            if r["spill"]:
                print(f"  spill: {r['name']} {r['spill']} bytes")


if __name__ == "__main__":
    main()
