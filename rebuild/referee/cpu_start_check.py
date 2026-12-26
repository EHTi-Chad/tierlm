#!/usr/bin/env python3
"""cpu_start_check.py FILE.dll|FILE.exe ...: does the program use AVX before it has looked at the processor?

Windows runs a table of small functions while a program or DLL loads. One AVX-512 instruction there stops tierlm at once, without a
message, on a PC that lacks it (preview 8 on a Ryzen 5000, Dec 26, 2026). This follows every function of that table, and the
functions those call directly, and fails when it finds AVX (VEX or EVEX) code. Needs dumpbin of Visual Studio 2022.
"""
import glob, re, struct, subprocess, sys

DUMPBIN = sorted(glob.glob(r"C:\Program Files*\Microsoft Visual Studio\2022\*\VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe"))[-1]
AVX = re.compile(r"\b[yz]mm\d|\{k[0-7]\}|\bv[a-z]{2,}[a-z0-9]*\s+[xyz]mm|\bvzero")


def sections(b):
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    n = struct.unpack_from("<H", b, pe + 6)[0]
    opt = pe + 24
    first = opt + struct.unpack_from("<H", b, pe + 20)[0]
    base = struct.unpack_from("<Q", b, opt + 24)[0]
    out = {}
    for i in range(n):
        q = first + 40 * i
        size, rva, raw, at = struct.unpack_from("<IIII", b, q + 8)
        out[b[q:q + 8].rstrip(b"\0").decode()] = (base + rva, size, at, raw)
    return out


def check(path):
    b = open(path, "rb").read()
    s = sections(b)
    tx, rd = s[".text"], s[".rdata"]
    asm, order = {}, []
    out = subprocess.run([DUMPBIN, "-disasm:nobytes", path], capture_output=True, text=True, errors="replace").stdout
    for l in out.splitlines():
        m = re.match(r"\s+([0-9A-F]{16}): (.*)", l)
        if m:
            asm[int(m[1], 16)] = m[2]
            order.append(int(m[1], 16))
    where = {a: i for i, a in enumerate(order)}
    # the start-up tables: runs of 3 or more code addresses in the read-only data, a zero before the first
    d, tables, run = b[rd[2]:rd[2] + rd[3]], [], []
    vals = [struct.unpack_from("<Q", d, k)[0] for k in range(0, len(d) - 7, 8)]
    for i, v in enumerate(vals + [0]):
        if v in where:
            run.append(v)
        else:
            if run and i - len(run) > 0 and vals[i - len(run) - 1] == 0 and v == 0 and min(run) < tx[0] + 0x4000:
                tables.append(run)
            run = []
    todo, seen, bad = [(v, v) for t in tables for v in t], set(), []
    starts = len(todo)
    while todo:
        f, root = todo.pop()
        if f in seen or f not in where:
            continue
        seen.add(f)
        for a in order[where[f]:where[f] + 4000]:
            t = asm[a]
            if t.startswith("int         3"):
                break
            if AVX.search(t):
                bad.append((root, a, t))
                break
            m = re.match(r"(call|jmp)\s+([0-9A-F]{16})$", t)
            if m and f == root:                    # (one level: deeper is the C runtime, which asks the processor itself)
                todo.append((int(m[2], 16), root))
    print(f"{path}: {starts} functions run while it loads, {len(bad)} with AVX")
    for root, a, t in bad:
        print(f"    {root:x}: at {a:x}  {t}")
    if not starts:
        print("    no start-up table found: this check saw nothing")
    return bool(bad) or not starts


sys.exit(max([check(p) for p in sys.argv[1:]] or [2]))
