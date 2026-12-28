"""gguf-py's view of a GGUF model in gguf_diff's format (see tools/gguf_diff.cpp for the format).

usage: python gguf_py_dump.py [--one] [--hash-arrays N] model.gguf

Settings are rebuilt from the parts gguf-py's GGUFReader parsed (field.parts), so arrays of arrays keep their shape
(ReaderField.contents() flattens them).
"""
import math, os, re, struct, sys

import numpy as np
from gguf import GGUFReader, GGUFValueType as VT

NAMES = {VT.UINT8: "u8", VT.INT8: "i8", VT.UINT16: "u16", VT.INT16: "i16", VT.UINT32: "u32", VT.INT32: "i32",
         VT.FLOAT32: "f32", VT.BOOL: "bool", VT.STRING: "str", VT.ARRAY: "arr", VT.UINT64: "u64", VT.INT64: "i64",
         VT.FLOAT64: "f64"}


def quote(b: bytes) -> str:
    out = ['"']
    for c in b:
        out.append(chr(c) if 0x20 <= c < 0x7f and c not in (0x22, 0x5c) else "\\x%02x" % c)
    return "".join(out) + '"'


def scalar(t, a) -> str:
    v = a.tolist()[0]
    if t == VT.BOOL:
        return "true" if v else "false"
    if t == VT.FLOAT32:
        bits = struct.unpack("<I", a.tobytes())[0]
        f = float(v)
        if math.isnan(f): return "nan:0x%08x" % bits
        if math.isinf(f): return "inf" if f > 0 else "-inf"
        return "%.9g" % f
    if t == VT.FLOAT64:
        bits = struct.unpack("<Q", a.tobytes())[0]
        f = float(v)
        if math.isnan(f): return "nan:0x%016x" % bits
        if math.isinf(f): return "inf" if f > 0 else "-inf"
        return "%.17g" % f
    return str(int(v))


def fnv1a(s: str) -> int:
    h = 1469598103934665603
    for c in s.encode("latin-1"):
        h = ((h ^ c) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def walk(parts, i, t, prefix, hash_over):
    """Value of type t starting at parts[i]; returns (text, next i)."""
    if t == VT.STRING:
        s = quote(parts[i + 1].tobytes())
        return ("str:" if prefix else "") + s, i + 2
    if t != VT.ARRAY:
        return (NAMES[t] + ":" if prefix else "") + scalar(t, parts[i]), i + 1
    et = VT(int(parts[i][0])); n = int(parts[i + 1][0]); i += 2
    items = []
    for _ in range(n):
        txt, i = walk(parts, i, et, False, hash_over)
        items.append(txt)
    head = "arr<%s>[%d]" % (NAMES[et], n)
    body = ",".join(items)
    if hash_over is not None and hash_over >= 0 and n > hash_over:
        return head + "#%016x" % fnv1a(body), i
    return head + "{" + body + "}", i


SPLIT = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def part_paths(path):
    r = GGUFReader(path)
    f = r.fields.get("split.count")
    count = int(f.parts[-1][0]) if f is not None else 1
    if count <= 1:
        return [path], [r]
    m = SPLIT.match(path)
    paths = ["%s-%05d-of-%05d.gguf" % (m.group(1), k, count) for k in range(1, count + 1)]
    if paths[0] != path:
        r = GGUFReader(paths[0])
    return paths, [r] + [GGUFReader(p) for p in paths[1:]]


def main():
    args = sys.argv[1:]
    one = "--one" in args
    hash_over = None
    if "--hash-arrays" in args:
        k = args.index("--hash-arrays"); hash_over = int(args[k + 1]); del args[k:k + 2]
    path = [a for a in args if not a.startswith("--")][0]
    if one:
        paths, readers = [path], [GGUFReader(path)]
    else:
        m = SPLIT.match(path)
        if m and int(m.group(2)) != 1 and int(m.group(3)) > 1:
            path = "%s-%05d-of-%s.gguf" % (m.group(1), 1, m.group(3))
        paths, readers = part_paths(path)
    out = ["model parts=%d tensors=%d" % (len(readers), sum(len(r.tensors) for r in readers))]
    for p, (pp, r) in enumerate(zip(paths, readers)):
        kvs = [f for name, f in r.fields.items() if not name.startswith("GGUF.")]
        version = int(r.fields["GGUF.version"].parts[-1][0])
        out.append("part %d file=%s version=%d alignment=%d kv=%d tensors=%d data=%d size=%d" % (
            p, quote(os.path.basename(pp).encode()), version, r.alignment, len(kvs), len(r.tensors), r.data_offset,
            os.path.getsize(pp)))
        for f in kvs:
            t = VT(int(f.parts[2][0]))
            txt, end = walk(f.parts, 3, t, True, hash_over)
            assert end == len(f.parts), f.name
            out.append("kv %d %s %s" % (p, quote(bytes(f.parts[1].tobytes())), txt))
        for t in r.tensors:
            dims = [int(x) for x in t.field.parts[3]]
            out.append("tensor %d %s %s ne=[%s] offset=%d rel=%d bytes=%d" % (
                p, quote(bytes(t.field.parts[1].tobytes())), t.tensor_type.name, ",".join(map(str, dims)),
                t.data_offset, t.data_offset - r.data_offset, t.n_bytes))
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
