"""Writes the kernel parity fixtures: for every GGUF weight format, rows of blocks with random bits (scales kept
finite, with zeros and half-precision subnormals mixed in) and their values as decoded by gguf-py, llama.cpp's own
Python reader: the formats' definitions, independent of tierlm's code.

    python gen_fixtures.py OUT_DIR            (needs: pip install gguf numpy)

Per format NAME: NAME.bin = int32 "TLMF", type number, rows, cols, then the raw blocks; NAME.f32 = rows x cols floats.
manifest.txt lists them. Deterministic: the same files every time (seeded by the type number).
Formats gguf-py has but engine/quant.h doesn't are written too: the parity test lists them as missing.
Q1_0 and Q2_0 (types 41, 42), which gguf-py 0.19 can't decode, are decoded by ref_decoders.py (written from the formats'
definitions); gguf-py is used instead for any of them it can decode.
"""
import os
import struct
import sys

import numpy as np
from gguf import GGMLQuantizationType as Q, GGML_QUANT_SIZES
from gguf.quants import dequantize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_decoders  # noqa: E402

ROWS, COLS = 16, 2048

# The byte offsets of each block's half-precision scale fields (they must stay finite), from the formats' layouts.
F16_FIELDS = {
    "Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "Q8_0": [0], "Q2_K": [80, 82], "Q3_K": [108], "Q4_K": [0, 2],
    "Q5_K": [0, 2], "Q6_K": [208], "IQ4_NL": [0], "IQ4_XS": [0], "IQ2_XXS": [0], "IQ2_XS": [0], "IQ2_S": [0], "IQ3_XXS": [0],
    "IQ3_S": [0], "IQ1_S": [0], "TQ1_0": [52], "TQ2_0": [64], "Q1_0": [0],
}
SKIP = {"F64", "I8", "I16", "I32", "I64", "Q8_1", "Q8_K"}     # not weight formats a GGUF model ships


def f16_scales(rng, n):
    """Finite half-precision bits: mostly +-1e-4..1e-1, some zeros, some subnormals."""
    v = (rng.uniform(1e-4, 0.1, n) * rng.choice([-1.0, 1.0], n, p=[0.1, 0.9])).astype(np.float16).view(np.uint16)
    pick = rng.random(n)
    v = np.where(pick < 0.05, np.uint16(0), v)
    v = np.where((pick >= 0.05) & (pick < 0.10), rng.integers(1, 0x400, n).astype(np.uint16), v)
    return v


def blocks_for(name, qt, rng):
    blk, nbytes = GGML_QUANT_SIZES[qt]
    n = ROWS * COLS // blk
    if name == "F32":
        return rng.standard_normal(ROWS * COLS).astype(np.float32).view(np.uint8)
    if name == "F16":
        v = rng.standard_normal(ROWS * COLS).astype(np.float16).view(np.uint16)
        v[::97] = rng.integers(1, 0x400, v[::97].size)            # subnormals
        v[::89] = 0x8000                                           # -0
        return v.view(np.uint8)
    if name == "BF16":
        v = (rng.standard_normal(ROWS * COLS).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        v[::97] = rng.integers(1, 0x80, v[::97].size)              # subnormals
        return v.view(np.uint8)
    b = rng.integers(0, 256, (n, nbytes), dtype=np.uint8)
    for off in F16_FIELDS.get(name, []):
        b[:, off:off + 2] = f16_scales(rng, n).view(np.uint8).reshape(n, 2)
    if name == "MXFP4":                                            # E8M0 block scale: 2^-27..2^23, and the
        b[:, 0] = rng.integers(100, 151, n)                        # lowest codes (0 and 1 are special-cased)
        b[:6, 0] = [0, 1, 2, 3, 127, 128]
    return b.reshape(-1)


def f8e4m3_decode(x):
    """Signed E4M3 (bias 7), written here from the format's definition (OCP 8-bit floats): S.EEEE.MMM; exponent 0 is
    subnormal (m * 2^-9); S.1111.111 is NaN, which tierlm reads as 0."""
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
        if name in SKIP:
            continue
        rng = np.random.default_rng(1000 + qt.value)
        raw = blocks_for(name, qt, rng)
        try:
            ref = dequantize(raw, qt).reshape(-1)
        except NotImplementedError:
            print("%-8s gguf-py can't decode it: left out" % name)
            continue
        if ref.size != ROWS * COLS:
            print("%-8s decoded to %d numbers, expected %d: left out" % (name, ref.size, ROWS * COLS))
            continue
        bad = ~np.isfinite(ref)
        if bad.any():
            print("%-8s %d of the decoded numbers are not finite (kept: the test skips them)" % (name, int(bad.sum())))
        write(out, name, qt.value, raw, ref)
        names.append(name)
    # Q1_0, Q2_0: from ref_decoders where gguf-py couldn't
    for name, (tnum, blk, nbytes) in ref_decoders.FORMATS.items():
        if name in names:
            continue
        rng = np.random.default_rng(1000 + tnum)
        n = ROWS * COLS // blk
        b = rng.integers(0, 256, (n, nbytes), dtype=np.uint8)
        b[:, 0:2] = f16_scales(rng, n).view(np.uint8).reshape(n, 2)
        raw = b.reshape(-1)
        write(out, name, tnum, raw, ref_decoders.DECODE[name](raw))
        names.append(name)
        print("%-8s decoded by ref_decoders.py (gguf-py can't)" % name)
    # F8_E4M3: tierlm's own type number 43 (not a ggml type; Flash-Next's n-gram table), decoded per the format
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
