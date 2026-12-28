#!/usr/bin/env python3
"""Per-kernel resource table from AMDGPU assembly (clang -x hip --cuda-device-only -S, real ROCm headers or the shim).

    python3 -I tools/amdgpu_report.py build/rocm/q4x_engine_gfx1100.s [more.s ...] [--summary]

Columns: VGPRs, SGPRs, scratch bytes (private segment: spills / stack), LDS bytes, the compiler's occupancy (waves per
SIMD it reports for the kernel's registers and LDS), int8 WMMA and v_dot4 counts, and the f32 denormal mode (3 = kept,
0 = flushed). --summary prints one line per file instead.
"""
import re
import shutil
import subprocess
import sys


def parse(path):
    s = open(path).read()
    arch = re.search(r'\.amdgcn_target "amdgcn-amd-amdhsa--(\w+)', s)
    arch = arch.group(1) if arch else "?"
    rows = []
    # the function body runs from "-- Begin function" to its stats comments; .amdhsa_kernel blocks follow later
    for m in re.finditer(r"; -- Begin function (\S+)(.*?); Occupancy: (\d+)", s, re.S):
        name, body, occ = m.group(1), m.group(2), int(m.group(3))
        g = lambda k: int(re.search(r"; %s: (\d+)" % k, body).group(1)) if re.search(r"; %s: (\d+)" % k, body) else 0
        lds = re.search(r"; LDSByteSize: (\d+)", body)
        rows.append(dict(name=name, vgpr=g("NumVgprs"), sgpr=g("NumSgprs"), scratch=g("ScratchSize"),
                         lds=int(lds.group(1)) if lds else 0, occ=occ,
                         wmma=len(re.findall(r"v_wmma_i32_16x16x16_iu8", body)),
                         dot4=len(re.findall(r"v_dot4_i32_iu8", body))))
    denorm = {}
    for b in s.split(".end_amdhsa_kernel"):
        mn = re.search(r"\.amdhsa_kernel (\S+)", b)
        md = re.search(r"\.amdhsa_float_denorm_mode_32 (\d+)", b)
        if mn and md:
            denorm[mn.group(1)] = int(md.group(1))
    kernels = [r for r in rows if r["name"] in denorm]
    for r in kernels:
        r["denorm32"] = denorm[r["name"]]
    # the WMMA form: gfx11 takes 4-register A/B (16 bytes a lane, data repeated in lanes 16-31), gfx12 2-register
    forms = set(re.findall(r"v_wmma_i32_16x16x16_iu8 v\[\d+:\d+\], (v\[\d+:\d+\])", s))
    widths = sorted({int(f.split(":")[1][:-1]) - int(f.split(":")[0][2:]) + 1 for f in forms})
    return arch, kernels, widths


def demangle(names):
    if not shutil.which("c++filt") or not names:
        return names
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
    return [n.replace("tlm::", "").replace("q4x::", "") for n in out] if len(out) == len(names) else names


def main():
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    summary = "--summary" in sys.argv
    for f in files:
        arch, ks, widths = parse(f)
        if summary:
            if not ks:
                print(f"{f}: {arch}: no kernels")
                continue
            sc = [k for k in ks if k["scratch"]]
            low = min(ks, key=lambda k: k["occ"])
            nd = sum(1 for k in ks if k["denorm32"] != 3)
            print(f"{f.split('/')[-1]}: {arch} kernels {len(ks)}, VGPR max {max(k['vgpr'] for k in ks)}, "
                  f"SGPR max {max(k['sgpr'] for k in ks)}, scratch in {len(sc)} (max {max([k['scratch'] for k in sc] or [0])} B), "
                  f"occupancy min {low['occ']}, wmma {sum(k['wmma'] for k in ks)} (A/B regs {widths or '-'}), "
                  f"dot4 {sum(k['dot4'] for k in ks)}, f32 denormals flushed in {nd}")
            continue
        names = demangle([k["name"] for k in ks])
        print(f"# {f} ({arch})")
        print("vgpr\tsgpr\tscratch\tlds\tocc\twmma\tdot4\tdenorm32\tkernel")
        for k, n in zip(ks, names):
            print(f"{k['vgpr']}\t{k['sgpr']}\t{k['scratch']}\t{k['lds']}\t{k['occ']}\t{k['wmma']}\t{k['dot4']}\t{k['denorm32']}\t{n[:150]}")


if __name__ == "__main__":
    main()
