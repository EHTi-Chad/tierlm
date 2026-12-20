"""Reads the key/value part of a GGUF file (no tensors), with the Python standard library only.

    meta = read_kv("model.gguf")              # every key
    meta = read_kv("model.gguf", want={"tokenizer.ggml.tokens", "general.architecture"})

GGUF v2/v3 layout: "GGUF", u32 version, u64 tensor count, u64 key count, then each key: u64 length + UTF-8 name,
u32 value type, value. Arrays: u32 item type, u64 count, items. Strings: u64 length + bytes.
"""
import struct

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_SIZE = {k: struct.calcsize(v) for k, v in _SCALAR.items()}
T_STRING, T_ARRAY = 8, 9


class _Reader:
    def __init__(self, f):
        self.f = f

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("GGUF file ends early")
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode("utf-8", errors="replace")

    def skip_string(self):
        self.f.seek(self.u64(), 1)

    def value(self, t, keep=True):
        if t in _SCALAR:
            b = self.take(_SIZE[t])
            return struct.unpack(_SCALAR[t], b)[0] if keep else None
        if t == T_STRING:
            if keep:
                return self.string()
            self.skip_string()
            return None
        if t == T_ARRAY:
            it, n = self.u32(), self.u64()
            if it in _SCALAR:
                raw = self.take(_SIZE[it] * n) if keep else self.f.seek(_SIZE[it] * n, 1)
                return list(struct.unpack("<%d%s" % (n, _SCALAR[it][1]), raw)) if keep else None
            out = [] if keep else None
            for _ in range(n):
                v = self.value(it, keep)
                if keep:
                    out.append(v)
            return out
        raise ValueError("unknown GGUF value type %d" % t)


def read_kv(path, want=None):
    """The file's keys and values (only those in `want`, if given; the rest are skipped without decoding)."""
    with open(path, "rb") as f:
        r = _Reader(f)
        if r.take(4) != b"GGUF":
            raise ValueError("%s is not a GGUF file" % path)
        ver = r.u32()
        if ver < 2:
            raise ValueError("GGUF version %d is not supported here (needs 2 or newer)" % ver)
        r.u64()                                   # tensor count
        n_kv = r.u64()
        out = {"_version": ver}
        for _ in range(n_kv):
            key = r.string()
            t = r.u32()
            keep = want is None or key in want
            v = r.value(t, keep)
            if keep:
                out[key] = v
        return out


def control_tokens(meta):
    """{text: id} of the tokens the engine treats as control tokens (matched in a prompt only when special tokens are
    parsed): GGUF token type 3, less the six marks src/tokenizer.cpp turns into ordinary added tokens."""
    toks = meta.get("tokenizer.ggml.tokens") or []
    types = meta.get("tokenizer.ggml.token_type") or []
    plain_marks = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"}
    out = {}
    if len(types) != len(toks):
        return out
    for i, (s, ty) in enumerate(zip(toks, types)):
        if ty == 3 and s and s not in plain_marks:
            out[s] = i
    return out


def write_minimal(path, kv):
    """Writes a GGUF with keys only and no tensors (the self-test's stand-in model). kv: {key: value} with str, int
    (written as u32 or i32), float (f32), bool, or a list of one of those."""
    def enc_val(v):
        if isinstance(v, bool):
            return struct.pack("<I", 7) + struct.pack("<?", v)
        if isinstance(v, int):
            return (struct.pack("<I", 4) + struct.pack("<I", v)) if v >= 0 else (struct.pack("<I", 5) + struct.pack("<i", v))
        if isinstance(v, float):
            return struct.pack("<I", 6) + struct.pack("<f", v)
        if isinstance(v, str):
            b = v.encode("utf-8")
            return struct.pack("<I", T_STRING) + struct.pack("<Q", len(b)) + b
        if isinstance(v, list):
            if all(isinstance(x, str) for x in v):
                body = b"".join(struct.pack("<Q", len(x.encode())) + x.encode() for x in v)
                return struct.pack("<I", T_ARRAY) + struct.pack("<IQ", T_STRING, len(v)) + body
            if all(isinstance(x, int) for x in v):
                return struct.pack("<I", T_ARRAY) + struct.pack("<IQ", 5, len(v)) + struct.pack("<%di" % len(v), *v)
        raise TypeError("can't write %r" % (v,))
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)))
        for k, v in kv.items():
            kb = k.encode()
            f.write(struct.pack("<Q", len(kb)) + kb + enc_val(v))
