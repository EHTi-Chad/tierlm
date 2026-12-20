"""Writes GGUF files that exercise every corner of the format the tiny models don't reach.

usage: python make_edge_cases.py <out dir>

Files written:
  edge_all_kv.gguf        every value type, boundary numbers, odd strings, empty / nested arrays (hand-written)
  edge_all_kv_flat.gguf   the same without arrays of arrays (ggml refuses those) and text holding a NUL
  edge_all_types.gguf     one tensor of every tensor type gguf-py knows (except Q8_1, whose size gguf-py has as 40
                          bytes a block while ggml's block is 36), 1-4 dimensions, filled with a known byte pattern
  edge_align8.gguf        general.alignment = 8
  edge_split-0000k-of-00003.gguf   a 3-part model (gguf-py's split writer)
  edge_v2.gguf            a version-2 file (hand-written; same layout as v3)
  edge_new_types.gguf     tensor types 42 (Q2_0) and 43 (F8_E4M3), which gguf-py can't name: hand-written, with
                          edge_new_types.expect (the dump gguf_diff should print) written beside it
Tensor bytes: byte j of tensor number k (in file order) is (k * 31 + j) % 251.
"""
import os, struct, sys

import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q, GGUFValueType as VT
from gguf.constants import GGML_QUANT_SIZES

out = sys.argv[1]
os.makedirs(out, exist_ok=True)


def pattern(k, n):
    return ((np.arange(n, dtype=np.int64) + k * 31) % 251).astype(np.uint8)


# ---------------------------------------------------------------- hand-written files
def gstr(s: bytes):
    return struct.pack("<Q", len(s)) + s


def raw_file(path, version, kvs, tensors, alignment=32):
    """kvs: [(key, type, payload bytes)]; tensors: [(name, ne list, type id, data bytes)]."""
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs))
    for key, t, payload in kvs:
        head += gstr(key.encode()) + struct.pack("<I", t) + payload
    offs, data = [], b""
    for name, ne, t, blob in tensors:
        data += b"\0" * ((-len(data)) % alignment)
        offs.append(len(data)); data += blob
    for (name, ne, t, blob), off in zip(tensors, offs):
        head += gstr(name.encode()) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", e) for e in ne)
        head += struct.pack("<IQ", t, off)
    head += b"\0" * ((-len(head)) % alignment)
    data_offset = len(head)
    with open(path, "wb") as f:
        f.write(head + data)
    return data_offset, offs


# ---------------------------------------------------------------- every value type (hand-written: gguf-py's writer
# refuses empty arrays)
FMT = {VT.UINT8: "<B", VT.INT8: "<b", VT.UINT16: "<H", VT.INT16: "<h", VT.UINT32: "<I", VT.INT32: "<i",
       VT.FLOAT32: "<f", VT.BOOL: "<?", VT.UINT64: "<Q", VT.INT64: "<q", VT.FLOAT64: "<d"}


def val(t, v, sub=None):
    """Payload of a value of type t (sub: element type of an array; nested arrays as (VT.ARRAY, inner sub))."""
    if t == VT.STRING:
        return gstr(v.encode() if isinstance(v, str) else v)
    if t == VT.ARRAY:
        et, inner = (sub if isinstance(sub, tuple) else (sub, None))
        return struct.pack("<IQ", et, len(v)) + b"".join(val(et, x, inner) for x in v)
    return struct.pack(FMT[t], v)


A = VT.ARRAY
kv = [("general.architecture", VT.STRING, "edgearch"),
      ("t.u8", VT.UINT8, 255), ("t.i8", VT.INT8, -128), ("t.u16", VT.UINT16, 65535), ("t.i16", VT.INT16, -32768),
      ("t.u32", VT.UINT32, 4294967295), ("t.i32", VT.INT32, -2147483648),
      ("t.u64.max", VT.UINT64, 18446744073709551615), ("t.u64.small", VT.UINT64, 7),
      ("t.i64.min", VT.INT64, -9223372036854775808),
      ("t.f32", VT.FLOAT32, 0.1), ("t.f32.negzero", VT.FLOAT32, -0.0), ("t.f32.denorm", VT.FLOAT32, 1e-45),
      ("t.f32.inf", VT.FLOAT32, float("inf")), ("t.f32.nan", VT.FLOAT32, float("nan")),
      ("t.f64", VT.FLOAT64, 1.0 / 3.0), ("t.f64.big", VT.FLOAT64, 1.7976931348623157e308),
      ("t.bool.true", VT.BOOL, True), ("t.bool.false", VT.BOOL, False),
      ("t.str.empty", VT.STRING, ""), ("t.str.unicode", VT.STRING, "caf\u00e9 \u4e2d\u6587 \U0001F600"),
      ("t.str.escapes", VT.STRING, 'quote" back\\ tab\t nl\n del\x7f end'),
      ("t.str.nul", VT.STRING, "nul\x00 inside"),   # ggml's C API ends such text at the NUL: left out of _flat
      ("key with spaces and \u00fcnicode", VT.STRING, "v"),
      ("t.arr.u8", A, [0, 1, 255], VT.UINT8), ("t.arr.i8", A, [-1, 2, -128], VT.INT8),
      ("t.arr.u16", A, [1, 65535], VT.UINT16), ("t.arr.i16", A, [-32768, 5], VT.INT16),
      ("t.arr.u32", A, [1, 2, 4294967295], VT.UINT32), ("t.arr.i32", A, [-5, 6], VT.INT32),
      ("t.arr.u64", A, [18446744073709551615, 0], VT.UINT64), ("t.arr.i64", A, [-9223372036854775808, 9], VT.INT64),
      ("t.arr.f32", A, [0.5, -1.25, 3.4e38], VT.FLOAT32), ("t.arr.f64", A, [0.1, -2.5e-300], VT.FLOAT64),
      ("t.arr.bool", A, [True, False, True], VT.BOOL), ("t.arr.str", A, ["a", "", "\u00e9", 'x"y'], VT.STRING),
      ("t.arr.empty.i32", A, [], VT.INT32), ("t.arr.empty.str", A, [], VT.STRING),
      ("t.arr.nested.i32", A, [[1, 2], [3], []], (A, VT.INT32)),
      ("t.arr.nested.str", A, [["a", "b"], ["c"]], (A, VT.STRING)),
      ("t.arr.nested3", A, [[[1], [2, 3]], [[4]]], (A, (A, VT.INT32)))]
raw_file(os.path.join(out, "edge_all_kv.gguf"), 3,
         [(e[0], e[1], val(e[1], e[2], e[3] if len(e) > 3 else None)) for e in kv],
         [("w", [4, 3], 0, np.arange(12, dtype=np.float32).tobytes())])
# the same without arrays of arrays, which ggml's reader refuses (so gguf_diff --ggml can check every other type)
raw_file(os.path.join(out, "edge_all_kv_flat.gguf"), 3,
         [(e[0], e[1], val(e[1], e[2], e[3] if len(e) > 3 else None)) for e in kv
          if not e[0].startswith("t.arr.nested") and e[0] != "t.str.nul"],
         [("w", [4, 3], 0, np.arange(12, dtype=np.float32).tobytes())])

# ---------------------------------------------------------------- every tensor type
w = gguf.GGUFWriter(os.path.join(out, "edge_all_types.gguf"), "edgearch")
w.add_uint32("general.quantization_version", 2)
k = 0
for qt, (blk, nbytes) in sorted(GGML_QUANT_SIZES.items(), key=lambda x: x[0].value):
    if qt == Q.Q8_1:
        continue
    for dims in ((2 * blk,), (blk, 3), (blk, 2, 3), (blk, 1, 2, 2)):
        ne0 = dims[0]
        rows = int(np.prod(dims[1:])) if len(dims) > 1 else 1
        row_bytes = ne0 // blk * nbytes
        data = pattern(k, rows * row_bytes).reshape(tuple(reversed(dims[1:])) + (row_bytes,))
        w.add_tensor("t%d.%s.%dd" % (k, qt.name, len(dims)), data, raw_dtype=qt)
        k += 1
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

# ---------------------------------------------------------------- alignment 8
w = gguf.GGUFWriter(os.path.join(out, "edge_align8.gguf"), "edgearch")
w.add_custom_alignment(8)
for i in range(5):
    w.add_tensor("a%d" % i, pattern(i, 3 + i).astype(np.int8), raw_dtype=Q.I8)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

# ---------------------------------------------------------------- split model
w = gguf.GGUFWriter(os.path.join(out, "edge_split.gguf"), "edgearch", split_max_tensors=2)
w.add_string("general.name", "split test")
for i in range(5):
    w.add_tensor("s%d" % i, np.full((2, 32), i, dtype=np.float16))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


arch = ("general.architecture", 8, gstr(b"edgearch"))
raw_file(os.path.join(out, "edge_v2.gguf"), 2, [arch, ("v2.n", 4, struct.pack("<I", 2))],
         [("x", [4, 2], 0, pattern(0, 32).tobytes())])

new = [("q2_0", [128, 2], 42, 18, 64), ("f8", [5, 3], 43, 1, 1)]
blobs = []
for k, (name, ne, t, nbytes, blk) in enumerate(new):
    rows = int(np.prod(ne[1:]))
    blobs.append((name, ne, t, pattern(k, ne[0] // blk * nbytes * rows).tobytes()))
path = os.path.join(out, "edge_new_types.gguf")
d0, offs = raw_file(path, 3, [arch], blobs)
size = os.path.getsize(path)
names = {42: "Q2_0", 43: "F8_E4M3"}
lines = ["model parts=1 tensors=2",
         'part 0 file="edge_new_types.gguf" version=3 alignment=32 kv=1 tensors=2 data=%d size=%d' % (d0, size),
         'kv 0 "general.architecture" str:"edgearch"']
for (name, ne, t, blob), off in zip(blobs, offs):
    lines.append('tensor 0 "%s" %s ne=[%s] offset=%d rel=%d bytes=%d' % (
        name, names[t], ",".join(map(str, ne)), d0 + off, off, len(blob)))
open(path[:-5] + ".expect", "w").write("\n".join(lines) + "\n")
print("edge cases written to", out)
