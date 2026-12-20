"""Hand-made broken GGUF files: each must be refused by gguf_diff with exit code 2 and a message naming the problem.

usage: python corrupt_cases.py <gguf_diff> <scratch dir> [<gguf_diff built with ggml>]
With the third argument, also prints whether ggml's reader refuses each file (for information; not a pass/fail).
"""
import os, struct, subprocess, sys

exe, out = sys.argv[1], sys.argv[2]
ggml = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(out, exist_ok=True)


def s(b):
    b = b.encode() if isinstance(b, str) else b
    return struct.pack("<Q", len(b)) + b


def kv(key, t, payload):
    return s(key) + struct.pack("<I", t) + payload


def tinfo(name, ne, t, off):
    return s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", e) for e in ne) + struct.pack("<IQ", t, off)


def gguf(kvs=(), tensors=(), data=b"", version=3, n_kv=None, n_t=None, align=32, magic=b"GGUF", pad=True):
    h = magic + struct.pack("<IQQ", version, len(tensors) if n_t is None else n_t, len(kvs) if n_kv is None else n_kv)
    h += b"".join(kvs) + b"".join(tensors)
    if pad:
        h += b"\0" * ((-len(h)) % align)
    return h + data


ARCH = kv("general.architecture", 8, s("x"))
F32x4 = tinfo("w", [4], 0, 0)
D16 = b"\0" * 16


def nested(depth):
    p = struct.pack("<I", 5) + struct.pack("<Q", 1) + struct.pack("<i", 1)   # innermost: arr<i32>[1]
    for _ in range(depth - 1):
        p = struct.pack("<IQ", 9, 1) + p
    return kv("deep", 9, p)


CASES = [  # name, bytes, expected words in the message
    ("empty", b"", "ends inside the magic"),
    ("bad_magic", b"GGUX" + b"\0" * 40, "not a GGUF file"),
    ("big_endian", b"GGUF" + struct.pack(">I", 3) + b"\0" * 16, "big-endian"),
    ("version1", gguf(version=1), "version 1 is too old"),
    ("version4", gguf(version=4), "unknown GGUF version 4"),
    ("huge_kv_count", gguf(n_kv=1 << 40), "settings"),
    ("kv_count_past_end", gguf([ARCH], n_kv=3, pad=False), "the file ends inside"),
    ("huge_tensor_count", gguf(n_t=1 << 50), "tensors"),
    ("string_too_long", b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 62) + b"abc" + b"\0" * 32,
     "bytes long"),
    ("unknown_kv_type", gguf([kv("k", 13, b"\0" * 8)]), "unknown value type 13"),
    ("unknown_array_type", gguf([kv("k", 9, struct.pack("<IQ", 77, 1) + b"\0" * 8)]), "unknown array element type 77"),
    ("array_too_long", gguf([kv("k", 9, struct.pack("<IQ", 6, 1 << 60))]), "can't fit"),
    ("string_array_count", gguf([kv("k", 9, struct.pack("<IQ", 8, 1 << 30) + b"\0" * 64)]), "can't fit"),
    ("nested_too_deep", gguf([nested(9)]), "nested more than 8 deep"),
    ("nested_ok_8", None, None),   # filled below: 8 levels is accepted
    ("duplicate_key", gguf([ARCH, ARCH]), "appears twice"),
    ("alignment_type", gguf([kv("general.alignment", 5, struct.pack("<i", 32))]), "should be a u32"),
    ("alignment_zero", gguf([kv("general.alignment", 4, struct.pack("<I", 0))]), "not a power of two"),
    ("alignment_odd", gguf([kv("general.alignment", 4, struct.pack("<I", 48))]), "not a power of two"),
    ("tensor_dims_5", gguf([ARCH], [tinfo("w", [1, 1, 1, 1, 1], 0, 0)], D16), "5 dimensions"),
    ("tensor_type_unknown", gguf([ARCH], [tinfo("w", [4], 99, 0)], D16), "unknown or retired type number 99"),
    ("tensor_type_retired", gguf([ARCH], [tinfo("w", [32], 31, 0)], D16), "unknown or retired type number 31"),
    ("tensor_not_blocks", gguf([ARCH], [tinfo("w", [33], 2, 0)], b"\0" * 64), "not a whole number of Q4_0 blocks"),
    ("tensor_misaligned", gguf([ARCH], [tinfo("w", [4], 0, 8)], b"\0" * 32), "not a multiple of the alignment"),
    ("tensor_past_end", gguf([ARCH], [tinfo("w", [8], 0, 0)], D16), "runs past the end"),
    ("tensor_offset_huge", gguf([ARCH], [tinfo("w", [4], 0, (1 << 64) - 32)], D16), "runs past the end"),
    ("tensor_elems_overflow", gguf([ARCH], [tinfo("w", [1 << 40, 1 << 40], 0, 0)], D16), "overflows"),
    ("tensor_dim_negative", gguf([ARCH], [tinfo("w", [1 << 63], 0, 0)], D16), "too large"),
    ("tensor_overlap", gguf([ARCH], [tinfo("a", [8], 0, 0), tinfo("b", [8], 0, 0)], b"\0" * 64), "overlap"),
    ("tensor_duplicate", gguf([ARCH], [tinfo("a", [8], 0, 0), tinfo("a", [8], 0, 32)], b"\0" * 64), "appears twice"),
    ("tensor_info_cut", gguf([ARCH], n_t=1, pad=False) + b"\0" * 12, "the file ends inside"),
]
CASES[[c[0] for c in CASES].index("nested_ok_8")] = ("nested_ok_8", gguf([nested(8)]), None)

# split models: a missing part, a part with the wrong split.count, a name that doesn't follow the pattern
def split_part(no, count, total=None, name="t"):
    kvs = [ARCH, kv("split.no", 2, struct.pack("<H", no)), kv("split.count", 2, struct.pack("<H", count))]
    if total is not None:
        kvs.append(kv("split.tensors.count", 5, struct.pack("<i", total)))
    return gguf(kvs, [tinfo(name, [4], 0, 0)], D16)


SPLITS = [
    ("split_missing", {"-00001-of-00002": split_part(0, 2)}, "split_missing-00001-of-00002.gguf", "can't open"),
    ("split_count", {"-00001-of-00002": split_part(0, 2), "-00002-of-00002": split_part(1, 3, name="u")},
     "split_count-00001-of-00002.gguf", "split.count"),
    ("split_no", {"-00001-of-00002": split_part(0, 2), "-00002-of-00002": split_part(0, 2, name="u")},
     "split_no-00001-of-00002.gguf", "split.no should be 1"),
    ("split_total", {"-00001-of-00002": split_part(0, 2, total=5), "-00002-of-00002": split_part(1, 2, name="u")},
     "split_total-00001-of-00002.gguf", "split.tensors.count"),
    ("split_dup", {"-00001-of-00002": split_part(0, 2), "-00002-of-00002": split_part(1, 2)},
     "split_dup-00001-of-00002.gguf", "appears twice"),
    ("split_badname", {"": split_part(0, 2)}, "split_badname.gguf", "doesn't end in"),
    ("split_ok", {"-00001-of-00002": split_part(0, 2, total=2), "-00002-of-00002": split_part(1, 2, name="u")},
     "split_ok-00002-of-00002.gguf", None),
]

ok = True
results = []


def check(label, path, words):
    global ok
    r = subprocess.run([exe, path], capture_output=True, text=True, errors="replace")
    msg = r.stderr.strip().splitlines()[0] if r.stderr.strip() else ""
    if words is None:
        good = r.returncode == 0
    else:
        good = r.returncode == 2 and msg.startswith("error: ") and words in msg
    g = ""
    if ggml:
        rg = subprocess.run([ggml, "--ggml", path], capture_output=True, text=True, errors="replace")
        g = "  [ggml: %s]" % ("accepts" if rg.returncode == 0 else "refuses")
    ok &= good
    print("%s %-22s rc=%d %s%s" % ("ok  " if good else "FAIL", label, r.returncode, msg[:150], g))


for name, data, words in CASES:
    p = os.path.join(out, name + ".gguf")
    open(p, "wb").write(data)
    check(name, p, words)
for name, files, open_name, words in SPLITS:
    for tail, data in files.items():
        open(os.path.join(out, name + tail + ".gguf"), "wb").write(data)
    check(name, os.path.join(out, open_name), words)
print("corrupt_cases: %s (%d cases)" % ("passed" if ok else "FAILED", len(CASES) + len(SPLITS)))
sys.exit(0 if ok else 1)
