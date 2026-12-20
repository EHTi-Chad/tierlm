"""Reference decoders for the two weight formats gguf-py 0.19 can't decode: Q1_0 (GGUF type 41) and Q2_0 (type 42).

Written here from the formats' definitions (the block layouts in the ggml fork tierlm pins, ggml-common.h, and what each
code means), not from any engine's code, so the parity fixtures for them are independent of tierlm's own decoders.

  Q1_0  128 weights a block, 18 bytes: d (IEEE half), then 16 bytes of signs, weight j in bit (j % 8) of byte j / 8
        (lowest bit first). Bit 1: +d, bit 0: -d.
  Q2_0  64 weights a block, 18 bytes: d (IEEE half), then 16 bytes of 2-bit codes, weight j in bits 2(j % 4)..2(j % 4)+1
        of byte j / 4 (lowest pair first). Code q stands for (q - 1) d: 0 -> -d, 1 -> 0, 2 -> +d, 3 -> +2d.

Caution: the type numbers 41 and 42 are the fork's (ggml.h there: GGML_TYPE_Q1_0 = 41, GGML_TYPE_Q2_0 = 42). Before
the engine reads files that carry them, check that published GGUF files use the same numbers and layouts.
Needs numpy. `python ref_decoders.py` runs the hand-made checks.
"""
import numpy as np

FORMATS = {"Q1_0": (41, 128, 18), "Q2_0": (42, 64, 18)}       # name: (GGUF type, weights a block, bytes a block)


def _half(raw):
    """The blocks' first two bytes as IEEE half floats, as float32."""
    return raw[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)


def decode_q1_0(data):
    raw = np.frombuffer(bytes(data), dtype=np.uint8).reshape(-1, 18)
    d = _half(raw)
    bits = (raw[:, 2:, None] >> np.arange(8, dtype=np.uint8)) & 1          # [blocks, 16 bytes, 8 bits], lowest bit first
    sign = bits.reshape(-1, 128).astype(np.float32) * 2.0 - 1.0
    return (sign * d[:, None]).reshape(-1).astype(np.float32)


def decode_q2_0(data):
    raw = np.frombuffer(bytes(data), dtype=np.uint8).reshape(-1, 18)
    d = _half(raw)
    codes = (raw[:, 2:, None] >> (2 * np.arange(4, dtype=np.uint8))) & 3  # [blocks, 16 bytes, 4 codes], lowest pair first
    q = codes.reshape(-1, 64).astype(np.float32) - 1.0
    return (q * d[:, None]).reshape(-1).astype(np.float32)


DECODE = {"Q1_0": decode_q1_0, "Q2_0": decode_q2_0}


def selfcheck():
    """Hand-made blocks with known values. Returns the failures (empty: all good)."""
    bad = []
    # Q1_0: d = 0.5 (0x3800); first byte 0b00000101: weights 0 and 2 are +0.5, 1 and 3..7 are -0.5; last byte 0x80:
    # weight 127 is +0.5
    blk = bytearray(18)
    blk[0:2] = (0x3800).to_bytes(2, "little")
    blk[2] = 0b00000101
    blk[17] = 0x80
    v = decode_q1_0(blk)
    want = np.full(128, -0.5, np.float32)
    want[[0, 2, 127]] = 0.5
    if v.shape != (128,) or not np.array_equal(v, want):
        bad.append("Q1_0 hand block")
    # Q2_0: d = 2.0 (0x4000); first byte 0b11100100: codes 0, 1, 2, 3 -> -2, 0, 2, 4; second byte 0x55: codes 1 -> 0
    blk = bytearray(18)
    blk[0:2] = (0x4000).to_bytes(2, "little")
    blk[2] = 0b11100100
    blk[3] = 0x55
    blk[17] = 0b00000011                                     # weight 60: code 3 -> 4; 61..63 code 0 -> -2
    v = decode_q2_0(blk)
    want = np.full(64, -2.0, np.float32)
    want[0:4] = [-2.0, 0.0, 2.0, 4.0]
    want[4:8] = 0.0
    want[60] = 4.0
    if v.shape != (64,) or not np.array_equal(v, want):
        bad.append("Q2_0 hand block")
    # Two blocks keep their own scales; a half subnormal scale decodes exactly
    two = bytearray(36)
    two[0:2] = (0x0001).to_bytes(2, "little")                # smallest subnormal, 2^-24
    two[18:20] = (0xC000).to_bytes(2, "little")              # -2.0
    v = decode_q2_0(two)
    if not (np.all(v[:64] == -(2.0 ** -24)) and np.all(v[64:] == 2.0)):
        bad.append("Q2_0 two blocks / subnormal scale")
    return bad


if __name__ == "__main__":
    b = selfcheck()
    print("ref_decoders: " + ("ok" if not b else "FAIL: " + ", ".join(b)))
