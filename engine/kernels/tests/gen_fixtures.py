"""Parity fixtures for every GGUF weight format engine/quant.h reads (compartment 3's copy; the referee's
rebuild/referee/parity/gen_fixtures.py writes the same file format, without Q1_0/Q2_0 and with IQ1_M's scale possibly
non-finite).

    python3 -I gen_fixtures.py OUT_DIR          (needs: pip install gguf numpy)

Per format NAME: NAME.bin = "TLMF", int32 type, rows, cols, then the raw blocks; NAME.f32 = rows x cols floats, the
reference values. manifest.txt lists them. Random block bits (seeded by the type number) with the half-precision scale
fields kept finite (5% zeros and 5% subnormals mixed in).

References: gguf-py's decoders (llama.cpp's Python: independent of tierlm's C++) for every format it decodes. Q1_0 and
Q2_0 (ggml type numbers 41 and 42) are not decoded by gguf-py 0.19, so their references are written here from the
formats' definitions:
  Q1_0: 128 numbers a block, 18 bytes: f16 d, then 16 bytes of bits; number j is +d if bit j%8 of byte j/8 is set, else -d.
  Q2_0: 64 numbers a block, 18 bytes: f16 d, then 16 bytes; number j = (((byte j/4) >> 2*(j%4)) & 3) - 1, times d.
"""
import os
import struct
import sys

import numpy as np
from gguf import GGMLQuantizationType as Q, GGML_QUANT_SIZES
from gguf.quants import dequantize

ROWS, COLS = 16, 2048

F16_FIELDS = {
    "Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "Q8_0": [0], "Q2_K": [80, 82], "Q3_K": [108], "Q4_K": [0, 2],
    "Q5_K": [0, 2], "Q6_K": [208], "IQ4_NL": [0], "IQ4_XS": [0], "IQ2_XXS": [0], "IQ2_XS": [0], "IQ2_S": [0], "IQ3_XXS": [0],
    "IQ3_S": [0], "IQ1_S": [0], "TQ1_0": [52], "TQ2_0": [64], "Q1_0": [0], "Q2_0": [0],
}
SKIP = {"F64", "I8", "I16", "I32", "I64", "Q8_1", "Q8_K"}
OWN = {"Q1_0": (41, 128, 18), "Q2_0": (42, 64, 18)}       # (type number, numbers a block, bytes a block)


def f16_scales(rng, n):
    v = (rng.uniform(1e-4, 0.1, n) * rng.choice([-1.0, 1.0], n, p=[0.1, 0.9])).astype(np.float16).view(np.uint16)
    pick = rng.random(n)
    v = np.where(pick < 0.05, np.uint16(0), v)
    v = np.where((pick >= 0.05) & (pick < 0.10), rng.integers(1, 0x400, n).astype(np.uint16), v)
    return v


def blocks(name, blk, nbytes, rng):
    n = ROWS * COLS // blk
    if name == "F32":
        return rng.standard_normal(ROWS * COLS).astype(np.float32).view(np.uint8)
    if name == "F16":
        v = rng.standard_normal(ROWS * COLS).astype(np.float16).view(np.uint16)
        v[::97] = rng.integers(1, 0x400, v[::97].size)
        v[::89] = 0x8000
        return v.view(np.uint8)
    if name == "BF16":
        v = (rng.standard_normal(ROWS * COLS).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        v[::97] = rng.integers(1, 0x80, v[::97].size)
        return v.view(np.uint8)
    b = rng.integers(0, 256, (n, nbytes), dtype=np.uint8)
    for off in F16_FIELDS.get(name, []):
        b[:, off:off + 2] = f16_scales(rng, n).view(np.uint8).reshape(n, 2)
    if name == "IQ1_M":           # d is spread over the top nibbles of the four uint16 scale words at bytes 48..55
        d = f16_scales(rng, n).astype(np.uint16)
        for k in range(4):
            w = b[:, 48 + 2 * k].astype(np.uint16) | (b[:, 49 + 2 * k].astype(np.uint16) << 8)
            w = (w & 0x0FFF) | (((d >> (4 * k)) & 0xF) << 12)
            b[:, 48 + 2 * k] = (w & 0xFF).astype(np.uint8)
            b[:, 49 + 2 * k] = (w >> 8).astype(np.uint8)
    if name == "MXFP4":
        b[:, 0] = rng.integers(100, 151, n)
        b[:6, 0] = [0, 1, 2, 3, 127, 128]
    return b.reshape(-1)


def own_decode(name, raw):
    _, blk, nbytes = OWN[name]
    b = raw.reshape(-1, nbytes)
    d = b[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
    qs = b[:, 2:]
    j = np.arange(blk)
    if name == "Q1_0":
        bit = (qs[:, j // 8] >> (j % 8)) & 1
        return np.where(bit == 1, d, -d).reshape(-1)
    q = ((qs[:, j // 4] >> (2 * (j % 4))) & 3).astype(np.float32) - 1.0
    return (q * d).reshape(-1)


def f8e4m3_decode(x):
    x = x.astype(np.int32)
    e, m = (x >> 3) & 15, x & 7
    v = np.where(e == 0, m * 2.0 ** -9, (1 + m / 8.0) * 2.0 ** (e - 7))
    v = np.where((e == 15) & (m == 7), 0.0, v)
    return np.where(x & 0x80, -v, v).astype(np.float32)


def write(out, name, tnum, raw, ref):
    with open(os.path.join(out, name + ".bin"), "wb") as f:
        f.write(b"TLMF" + struct.pack("<iii", tnum, ROWS, COLS) + raw.tobytes())
    ref.astype(np.float32).tofile(os.path.join(out, name + ".f32"))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "fixtures"
    os.makedirs(out, exist_ok=True)
    names = []
    for qt in Q:
        name = qt.name
        if name in SKIP or name in OWN:
            continue
        blk, nbytes = GGML_QUANT_SIZES[qt]
        rng = np.random.default_rng(1000 + qt.value)
        raw = blocks(name, blk, nbytes, rng)
        try:
            ref = dequantize(raw, qt).reshape(-1)
        except NotImplementedError:
            print("%-8s gguf-py can't decode it: left out" % name)
            continue
        bad = ~np.isfinite(ref)
        if bad.any():
            print("%-8s %d decoded numbers not finite (the test skips them)" % (name, int(bad.sum())))
        write(out, name, qt.value, raw, ref)
        names.append(name)
    for name, (tnum, blk, nbytes) in OWN.items():
        rng = np.random.default_rng(1000 + tnum)
        raw = blocks(name, blk, nbytes, rng)
        write(out, name, tnum, raw, own_decode(name, raw))
        names.append(name)
    rng = np.random.default_rng(1043)
    raw = rng.integers(0, 256, ROWS * COLS, dtype=np.uint8)
    raw[:256] = np.arange(256)
    write(out, "F8_E4M3", 43, raw, f8e4m3_decode(raw))
    names.append("F8_E4M3")
    with open(os.path.join(out, "manifest.txt"), "w") as f:
        f.write("\n".join(names) + "\n")
    print("%d fixtures in %s (%d rows x %d numbers each)" % (len(names), out, ROWS, COLS))


if __name__ == "__main__":
    main()
