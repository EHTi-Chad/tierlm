"""The referee's one reader of the check lines P, G and L, exactly as engine/include/tlm/CHECK_LINES.md defines them.

Every producer (the ggml path, the new engine) prints these; the referee accepts nothing else. A line that starts like
a check line but is not in the format is a format error, never silently dropped: checks P, G and L report it and a
declared check fails on it. selftest.py feeds this module the examples written in CHECK_LINES.md and the output of the
contract's own helpers (tlm::placement_line, tlm::placement_experts_line), so a change on either side fails the
selftest until the other follows.

  P  home tensor NAME HOME device D pinned P layout LAYOUT file_type F type T bytes B
     home experts NAME FIRST-LAST HOME                  (after a `split` tensor; runs cover every expert once, in order)
     plus today's per-layer lines (home weights: / home layers: / home layer L: / home gpu / home context:), unchanged
  G  graph: KIND tokens N nodes M hash H                (H: exactly 16 lowercase hex digits)
  L  trace NAME [n0,n1,n2] sum S rms R [pos P] | last: a b c d
"""
import re

# ---- P -------------------------------------------------------------------------------------------------------------
HOMES = ("vram", "ram", "ssd", "split")
LAYOUTS = ("file", "q8_from_bf16", "f16_from_bf16", "interleave", "fp4_swizzled", "cpu_repack")
P_TENSOR = re.compile(r"^home tensor (\S+) (vram|ram|ssd|split) device (-?\d+) pinned ([01]) layout (%s) file_type (\d+) type (\d+) "
                      r"bytes (\d+)$" % "|".join(LAYOUTS))
P_EXPERTS = re.compile(r"^home experts (\S+) (\d+)-(\d+) (vram|ram|ssd)$")
# today's per-layer lines (CHECK_LINES "P": unchanged): only their lead words are fixed
P_LEGACY = ("home weights: ", "home layers: ", "home layer ", "home gpu ", "home context: ")
# the contract v2 format CHECK_LINES replaced: named so the error says what it is
P_OLD = re.compile(r"^place \S+ home=")

# ---- G -------------------------------------------------------------------------------------------------------------
G_LINE = re.compile(r"^graph: (\S+) tokens (\d+) nodes (\d+) hash ([0-9a-f]{16})$")
G_OLD = re.compile(r"^graph \S+ \d+ [0-9a-fA-F]+$")       # contract v2: "graph <kind> <width> <hex>"

# ---- L -------------------------------------------------------------------------------------------------------------
_NUM = r"(\S+)"
L_LINE = re.compile(r"^trace (\S+) +\[(\d+),(\d+),(\d+)\] sum %s rms %s(?: pos (\d+))? \| last: %s %s %s %s$" % ((_NUM,) * 6))
# names the producers print today that CHECK_LINES spells otherwise (both the ggml path and the fork's engine print
# "final--1": a layer of -1). Read as the contract's name; NEEDS_FROM_SRC.md asks for the fix.
L_ALIASES = {"final--1": "final"}
MIN_NAMES = ("attn_out", "ffn_out")                      # at every layer, plus "final"


def canonical_trace_name(name):
    return L_ALIASES.get(name, name)


def trace_file_names(name):
    """The file names a whole vector may have been written under: the contract's name first, then a legacy spelling."""
    return [name] + [k for k, v in L_ALIASES.items() if v == name]


def _f(s):
    return float(s)          # (accepts nan / inf as %.6g prints them)


def parse_trace_line(line):
    """-> dict(name, shape, ne, sum, rms, pos, last) or None when the line is not in the L format."""
    m = L_LINE.match(line.rstrip("\r\n"))
    if not m:
        return None
    try:
        name = canonical_trace_name(m.group(1))
        ne = [int(m.group(i)) for i in (2, 3, 4)]
        return {"name": name, "raw_name": m.group(1), "ne": ne, "shape": "[%d,%d,%d]" % tuple(ne), "sum": _f(m.group(5)),
                "rms": _f(m.group(6)), "pos": int(m.group(7)) if m.group(7) is not None else None,
                "last": [_f(m.group(i)) for i in (8, 9, 10, 11)]}
    except ValueError:
        return None


def parse_graph_line(line):
    """-> (kind, tokens, nodes, hash) or None."""
    m = G_LINE.match(line.rstrip("\r\n"))
    return (m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)) if m else None


def read_homes(lines):
    """Every "home ..." line in order (P compares them byte for byte), the per-tensor records, and format errors:
    a `home tensor` / `home experts` line not in the format, a contract v2 `place ...` line, an unknown `home` line,
    and split tensors whose expert runs are missing, out of order, overlapping or not starting at 0."""
    homes, tensors, errors = [], [], []
    open_split = None                              # [name, next expected expert] while a split tensor's runs are read

    def close_split():
        if open_split is not None and open_split[1] == 0:
            errors.append("split tensor %s has no 'home experts' lines" % open_split[0])

    for raw in lines:
        l = raw.rstrip("\r\n")
        if P_OLD.match(l):
            errors.append("contract v2 placement line (CHECK_LINES.md replaced it): " + l[:120])
            continue
        if not l.startswith("home "):
            continue
        homes.append(l.rstrip())
        if l.startswith("home tensor"):
            close_split()
            open_split = None
            m = P_TENSOR.match(l)
            if not m:
                errors.append("not in the P format: " + l[:160])
                continue
            rec = {"name": m.group(1), "home": m.group(2), "device": int(m.group(3)), "pinned": int(m.group(4)),
                   "layout": m.group(5), "file_type": int(m.group(6)), "type": int(m.group(7)), "bytes": int(m.group(8))}
            if rec["home"] == "vram" and rec["device"] < 0:
                errors.append("vram tensor without a card: " + l[:160])
            if rec["home"] in ("ram", "ssd") and rec["device"] != -1:
                errors.append("%s tensor with device %d (must be -1): %s" % (rec["home"], rec["device"], l[:160]))
            if rec["pinned"] and rec["home"] in ("vram", "ssd"):
                errors.append("pinned must be 0 for %s: %s" % (rec["home"], l[:160]))
            tensors.append(rec)
            if rec["home"] == "split":
                open_split = [rec["name"], 0]
            continue
        if l.startswith("home experts"):
            m = P_EXPERTS.match(l)
            if not m:
                errors.append("not in the P format: " + l[:160])
                continue
            name, a, b = m.group(1), int(m.group(2)), int(m.group(3))
            if open_split is None or open_split[0] != name:
                errors.append("'home experts' line not straight after its split tensor: " + l[:160])
                continue
            if a != open_split[1] or b < a:
                errors.append("expert runs of %s not in order from 0 without gaps or overlaps: %s" % (name, l[:160]))
            open_split[1] = b + 1
            tensors[-1].setdefault("runs", []).append((a, b, m.group(4)))
            continue
        close_split()
        open_split = None
        if not l.startswith(P_LEGACY):
            errors.append("unknown 'home' line: " + l[:160])
    close_split()
    return homes, tensors, errors


def read_graphs(lines):
    """-> (sorted unique (kind, tokens, nodes, hash), format errors)."""
    out, errors = set(), []
    for raw in lines:
        l = raw.rstrip("\r\n")
        if not l.startswith("graph"):
            continue
        g = parse_graph_line(l)
        if g:
            out.add(g)
        elif G_OLD.match(l):
            errors.append("contract v2 graph line (CHECK_LINES.md replaced it): " + l[:120])
        elif l.startswith("graph:") or l.startswith("graph "):
            errors.append("not in the G format: " + l[:160])
    return sorted(out), errors


def trace_errors(lines):
    """The `trace ` lines that are not in the L format."""
    return ["not in the L format: " + l.rstrip()[:160] for l in lines if l.startswith("trace ") and parse_trace_line(l) is None]


def missing_min_names(names_by_pos):
    """CHECK_LINES "L" minimum names (attn_out-L, ffn_out-L at every layer seen, and final) absent at some traced
    position -> sorted list (reported, not judged: today's producers may lack some)."""
    miss = set()
    for names in names_by_pos.values():
        layers = {int(n.rsplit("-", 1)[1]) for n in names if n.rsplit("-", 1)[-1].isdigit() and "-" in n}
        for L in layers:
            for w in MIN_NAMES:
                if "%s-%d" % (w, L) not in names:
                    miss.add("%s-%d" % (w, L))
        if "final" not in names:
            miss.add("final")
    return sorted(miss)
