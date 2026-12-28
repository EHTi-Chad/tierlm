"""Tiny gpt-oss models for the gpt-oss family's parity tests, and their numpy references.

tests/tiny_models.py's gpt-oss case is the architecture at shapes below what the engine's kernels take (width 48, heads
16 wide). This writes it at the smallest shapes the kernels take (width 256, heads 64 wide as gpt-oss, 8 query heads on
2 KV heads, 8 experts of width 128, 4 picked), with the GGUF names, layouts and settings llama.cpp's converter writes
(q/k/v/out biases, attn_sinks, router bias, per-expert biases [expert][rows], YaRN keys, a sliding window of 8 on the
even layers so 16-token windows cross it):

  base  MXFP4 experts with gate and up apart (as the released files), Q8_0 attention, F32 router, f16 context memory,
        every layer's keys and values one row a position (TIERLM_SWA_RING=0); sliding pattern from the default (every
        other layer)
  ring  experts with gate_up joined (Q8_0; biases apart, as load.cpp reads them), F16 / BF16 attention products, BF16 router, F16 head, q8_0
        context memory (TIERLM_GPO_KV=q8_0), sliding layers in a ring of window + 32 rows (cell = position mod 40: the
        scenario goes round it); sliding pattern as the file's bool list

and steps each in numpy two ways:

  model   the model's arithmetic in float32 (16-bit keys/values)
  engine  the same, with every product's input rounded to 8-bit blocks of 32 exactly where the engine rounds it, and the
          engine's context memory (f16 or q8_0, by cell)

Writes OUT/<variant>/tiny.gguf, scenario.txt (the steps: width 1, plain windows, undoable checks with how many are
kept), expect_{model,engine}.bin (per token: attn_out-L, ffn_out-L for each layer, final, then the logits) and the
greedy test's prompt (greedy.txt).

usage: python3 -I make_tiny.py OUT [tierlm-logits]      (with tierlm-logits: the model reference against ggml's CPU path)
       python3 -I make_tiny.py --forced DIR GOT.bin STATE.bin   (per-point parity of emu_test's dump, state forced)
"""
import copy, math, os, subprocess, sys
import numpy as np
import gguf
from gguf import quants

Q = gguf.GGMLQuantizationType
VARIANTS = ("base", "ring")
C = dict(V=300, E=256, L=4, NH=8, NKV=2, HD=64, NE=8, NU=4, F=128, CTX=256, EPS=1e-5, BASE=150000.0,
         SWA=8, YF=32.0, YO=256, ALPHA=1.702, LIMIT=7.0)
WMAX = 16
f32 = np.float32


def sliding(i): return i % 2 == 0
def ring_of(variant): return C["SWA"] + 2 * WMAX if variant == "ring" else 0
def kv_of(variant): return "q8_0" if variant == "ring" else "f16"


def build(variant, seed=120):
    rng = np.random.default_rng(seed + VARIANTS.index(variant))
    E, NH, NKV, HD, V, NE, F = C["E"], C["NH"], C["NKV"], C["HD"], C["V"], C["NE"], C["F"]
    T, RAW, W = {}, {}, {}           # T: float tensors for the file; RAW: (bytes, type); W: the values the reference uses

    def quant(name, x, qt):
        if qt in (Q.F16, Q.BF16, Q.F32):
            dt = {Q.F16: np.float16, Q.F32: f32}.get(qt)
            if dt is not None:
                T[name] = np.ascontiguousarray(x, dtype=f32).astype(dt); W[name] = T[name].astype(f32); return
        raw = quants.quantize(np.ascontiguousarray(x, dtype=f32), qt)
        RAW[name] = (raw, qt)
        W[name] = quants.dequantize(raw, qt).astype(f32).reshape(x.shape)

    def dense(name, rows, cols, qt=Q.Q8_0, scale=1.0):
        quant(name, (rng.standard_normal((rows, cols)) * scale / np.sqrt(cols)).astype(f32), qt)

    def plain(name, x):
        T[name] = np.ascontiguousarray(x, dtype=f32)
        W[name] = T[name]

    def norm(name, n): plain(name, 1 + 0.1 * rng.standard_normal(n))

    ring = variant == "ring"
    dense("token_embd.weight", V, E, Q.Q8_0, np.sqrt(E))
    dense("output.weight", V, E, Q.F16 if ring else Q.Q8_0)
    norm("output_norm.weight", E)
    for i in range(C["L"]):
        b = f"blk.{i}."
        norm(b + "attn_norm.weight", E)
        norm(b + "post_attention_norm.weight", E)
        qa, qo = (Q.F16, Q.BF16) if ring else (Q.Q8_0, Q.Q4_1)
        dense(b + "attn_q.weight", NH * HD, E, qa, 2.0)
        dense(b + "attn_k.weight", NKV * HD, E, qa, 2.0)
        dense(b + "attn_v.weight", NKV * HD, E, qa)
        dense(b + "attn_output.weight", E, NH * HD, qo)
        plain(b + "attn_q.bias", rng.standard_normal(NH * HD) * 0.3)
        plain(b + "attn_k.bias", rng.standard_normal(NKV * HD) * 0.3)
        plain(b + "attn_v.bias", rng.standard_normal(NKV * HD) * 0.3)
        plain(b + "attn_output.bias", rng.standard_normal(E) * 0.3)
        plain(b + "attn_sinks.weight", rng.standard_normal(NH) * 2)
        quant(b + "ffn_gate_inp.weight", (rng.standard_normal((NE, E)) * 2 / np.sqrt(E)).astype(f32), Q.BF16 if ring else Q.F32)
        plain(b + "ffn_gate_inp.bias", rng.standard_normal(NE) * 0.5)
        gb = (rng.standard_normal((NE, F)) * 2.5).astype(f32)    # big enough that the clamp at 7 is reached sometimes
        ub = (rng.standard_normal((NE, F)) * 2.5).astype(f32)
        if ring:
            quant(b + "ffn_gate_up_exps.weight", (rng.standard_normal((NE, 2 * F, E)) * 2 / np.sqrt(E)).astype(f32), Q.Q8_0)
            W[b + "ffn_gate_exps.weight"] = W[b + "ffn_gate_up_exps.weight"][:, :F]
            W[b + "ffn_up_exps.weight"] = W[b + "ffn_gate_up_exps.weight"][:, F:]
        else:
            for nm in ("ffn_gate_exps", "ffn_up_exps"):
                quant(b + nm + ".weight", (rng.standard_normal((NE, F, E)) * 2 / np.sqrt(E)).astype(f32), Q.MXFP4)
        plain(b + "ffn_gate_exps.bias", gb)        # (apart even when the weights are joined: what src/model/load.cpp reads)
        plain(b + "ffn_up_exps.bias", ub)
        quant(b + "ffn_down_exps.weight", (rng.standard_normal((NE, E, F)) / np.sqrt(F)).astype(f32), Q.Q8_0 if ring else Q.MXFP4)
        plain(b + "ffn_down_exps.bias", rng.standard_normal((NE, E)) * 0.3)
    return T, RAW, W


def write(path, variant, T, RAW):
    w = gguf.GGUFWriter(path, "gpt-oss")
    w.add_block_count(C["L"]); w.add_context_length(C["CTX"]); w.add_embedding_length(C["E"])
    w.add_head_count(C["NH"]); w.add_head_count_kv(C["NKV"]); w.add_key_length(C["HD"]); w.add_value_length(C["HD"])
    w.add_rope_dimension_count(C["HD"]); w.add_rope_freq_base(C["BASE"]); w.add_layer_norm_rms_eps(C["EPS"])
    w.add_feed_forward_length(C["F"]); w.add_expert_feed_forward_length(C["F"])
    w.add_expert_count(C["NE"]); w.add_expert_used_count(C["NU"])
    w.add_sliding_window(C["SWA"])
    if variant == "ring": w.add_array("gpt-oss.attention.sliding_window_pattern", [sliding(i) for i in range(C["L"])])
    w.add_rope_scaling_type(gguf.RopeScalingType.YARN); w.add_rope_scaling_factor(C["YF"]); w.add_rope_scaling_orig_ctx_len(C["YO"])
    names = sorted(set(T) | set(RAW), key=lambda n: (0 if not n.startswith("blk.") else 1, int(n.split(".")[1]) if n.startswith("blk.") else 0, n))
    for n in names:
        if n in RAW: w.add_tensor(n, RAW[n][0], raw_dtype=RAW[n][1])
        else: w.add_tensor(n, T[n])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def rnd(x): return np.sign(x) * np.floor(np.abs(x) + f32(0.5))
def q8(x):
    sh = x.shape
    b = np.asarray(x, f32).reshape(-1, 32)
    amax = np.abs(b).max(1, keepdims=True)
    d = (amax / f32(127)).astype(f32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(amax == 0, 0, rnd((b / d).astype(f32)))
    return (q * d).astype(f32).reshape(sh)
def kv8(x):                                       # q8_0 context memory: d = max / 127 kept as f16, codes round(x / d)
    sh = x.shape
    b = np.asarray(x, f32).reshape(-1, 32)
    amax = np.abs(b).max(1, keepdims=True)
    d = (amax / f32(127)).astype(f32)
    with np.errstate(divide="ignore", invalid="ignore"):
        idd = np.where(d != 0, f32(1) / d, f32(0)).astype(f32)
    q = rnd((b * idd).astype(f32))
    return (q * d.astype(np.float16).astype(f32)).astype(f32).reshape(sh)
def h16(x): return np.asarray(x, f32).astype(np.float16).astype(f32)
def rms(x, w, eps): return (x / np.sqrt(np.mean(x * x, -1, keepdims=True) + f32(eps)) * w).astype(f32)
def softmax(x): x = x - x.max(); e = np.exp(x); return e / e.sum()


def yarn():
    """per-pair divisors and the cos/sin scale (src/model/load.cpp's gpt-oss YaRN, "truncate": false)"""
    HD, base, orig, fac = C["HD"], C["BASE"], C["YO"], C["YF"]
    corr = lambda rot: HD * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
    lo, hi = max(corr(32.0), 0.0), min(corr(1.0), HD - 1)
    if lo == hi: hi += 0.001
    ff = []
    for i in range(HD // 2):
        ramp = min(1.0, max(0.0, (i - lo) / (hi - lo))); e = 1.0 - ramp
        ff.append(np.float32(1.0 / ((1.0 - e) / fac + e)))
    return np.array(ff, f32), 0.1 * math.log(fac) + 1.0


FF, MSCALE = yarn()
INV = np.array([np.float32(C["BASE"] ** (-2.0 * i / C["HD"]) / float(FF[i])) for i in range(C["HD"] // 2)], f32)   # the engine's table


def rope(x, pos, engine):                         # NeoX pairs (i, i + HD / 2), cos and sin times the YaRN scale
    half = C["HD"] // 2
    if engine:
        th = (f32(pos) * INV).astype(f32)
        cs, sn = (np.cos(th) * f32(MSCALE)).astype(f32), (np.sin(th) * f32(MSCALE)).astype(f32)
    else:
        th = pos * (C["BASE"] ** (-2.0 * np.arange(half) / C["HD"])) / FF.astype(np.float64)
        cs, sn = np.cos(th) * MSCALE, np.sin(th) * MSCALE
    a, b = x[..., :half].copy(), x[..., half:].copy()
    return np.concatenate([a * cs - b * sn, a * sn + b * cs], -1).astype(f32)


def names():
    return [f"{k}-{l}" for l in range(C["L"]) for k in ("attn_out", "ffn_out")] + ["final"]


class Ref:
    def __init__(self, W, variant, engine):
        self.W, self.v, self.eng = W, variant, engine
        self.force = None                # {name: vector}: block outputs to put into the stream instead of our own
        self.kv = kv8 if (engine and kv_of(variant) == "q8_0") else h16
        NKV, HD, CTX = C["NKV"], C["HD"], C["CTX"]
        R = ring_of(variant)
        self.rows = {i: (R if (R and sliding(i)) else CTX) for i in range(C["L"])}
        self.K = {i: np.zeros((self.rows[i], NKV, HD), f32) for i in range(C["L"])}
        self.Vc = {i: np.zeros((self.rows[i], NKV, HD), f32) for i in range(C["L"])}
        self.clamps = 0
        self.kv_next = None              # forced mode: {layer: (K, V)} the engine's caches after the step (its own rows)
        self.kv_stats = [0, 0, 0.0]      # rows compared, rows identical, worst difference in units of the row's step

    def a(self, x): return q8(x) if self.eng else np.asarray(x, f32)
    def mm(self, name, x): return (self.W[name] @ self.a(x)).astype(f32)
    def cell(self, li, p): return p % self.rows[li] if self.rows[li] != C["CTX"] else p

    def step(self, tok, pos):
        W, eps = self.W, C["EPS"]
        out = {}
        X = W["token_embd.weight"][tok].astype(f32)
        for li in range(C["L"]):
            b = f"blk.{li}."
            h = rms(X, W[b + "attn_norm.weight"], eps)
            y = self.attention(li, h, pos)
            out[f"attn_out-{li}"] = y
            if self.force is not None: y = self.force[f"attn_out-{li}"]
            X = (X + y).astype(f32)
            h = rms(X, W[b + "post_attention_norm.weight"], eps)
            ffn = self.ffn(b, h)
            out[f"ffn_out-{li}"] = ffn
            if self.force is not None: ffn = self.force[f"ffn_out-{li}"]
            X = (X + ffn).astype(f32)
        h = rms(X, W["output_norm.weight"], eps)
        out["final"] = h
        if self.force is not None: h = self.force["final"]
        out["logits"] = self.mm("output.weight", h)
        return out

    def attention(self, li, h, pos):
        W, b = self.W, f"blk.{li}."
        NH, NKV, HD = C["NH"], C["NKV"], C["HD"]
        q = (self.mm(b + "attn_q.weight", h) + W[b + "attn_q.bias"]).astype(f32).reshape(NH, HD)
        k = (self.mm(b + "attn_k.weight", h) + W[b + "attn_k.bias"]).astype(f32).reshape(NKV, HD)
        v = (self.mm(b + "attn_v.weight", h) + W[b + "attn_v.bias"]).astype(f32).reshape(NKV, HD)
        q, k = rope(q, pos, self.eng), rope(k, pos, self.eng)
        c = self.cell(li, pos)
        self.K[li][c] = self.kv(k); self.Vc[li][c] = self.kv(v)
        if self.kv_next is not None:     # the engine's own rows replace ours (8-bit cache rounding flips counted here)
            for mine, theirs in ((self.K[li], self.kv_next[li][0]), (self.Vc[li], self.kv_next[li][1])):
                ra, rb = mine[c], theirs[c]
                step = np.abs(ra).reshape(-1, 32).max(1).repeat(32).reshape(ra.shape) / 127 + 1e-30
                self.kv_stats[0] += 1; self.kv_stats[1] += int(np.array_equal(ra, rb))
                self.kv_stats[2] = max(self.kv_stats[2], float((np.abs(ra - rb) / step).max()))
                mine[c] = rb
        lo = max(0, pos - C["SWA"] + 1) if sliding(li) else 0
        cells = [self.cell(li, p) for p in range(lo, pos + 1)]
        G, scale = NH // NKV, 1.0 / math.sqrt(HD)
        o = np.zeros((NH, HD), f32)
        for hh in range(NH):
            g = hh // G
            Ks, Vs = self.K[li][cells, g], self.Vc[li][cells, g]
            s = np.concatenate([(Ks @ q[hh]) * f32(scale), [W[b + "attn_sinks.weight"][hh]]])   # the sink: one more score
            w = softmax(s.astype(np.float64))[:-1]
            o[hh] = w @ Vs
        return (self.mm(b + "attn_output.weight", o.reshape(-1)) + W[b + "attn_output.bias"]).astype(f32)

    def ffn(self, b, h):
        W = self.W
        ah = self.a(h)
        # the router: float weights read the float input (k_router's float path); bias added; top k, softmax over them
        lg = (W[b + "ffn_gate_inp.weight"] @ h + W[b + "ffn_gate_inp.bias"]).astype(f32)
        top = np.argsort(-lg, kind="stable")[:C["NU"]]
        srt = np.sort(lg)[::-1]
        self.tie = min(getattr(self, "tie", 1e9), float(srt[C["NU"] - 1] - srt[C["NU"]]))
        wts = softmax(lg[top].astype(np.float64))
        ys = np.zeros(C["E"], f32)
        lim, al = f32(C["LIMIT"]), f32(C["ALPHA"])
        for j, e in enumerate(top):
            g = (W[b + "ffn_gate_exps.weight"][e] @ ah + W[b + "ffn_gate_exps.bias"][e]).astype(f32)
            u = (W[b + "ffn_up_exps.weight"][e] @ ah + W[b + "ffn_up_exps.bias"][e]).astype(f32)
            self.clamps += int((g > lim).sum() + (np.abs(u) > lim).sum())
            x = np.minimum(g, lim); yv = np.clip(u, -lim, lim)
            act = (x / (f32(1) + np.exp(al * (-x))) * (yv + f32(1))).astype(f32)
            d = (W[b + "ffn_down_exps.weight"][e] @ self.a(act) + W[b + "ffn_down_exps.bias"][e]).astype(f32)
            ys = (ys + d * f32(wts[j])).astype(f32)
        return ys


# The steps the test runs: (pos0, tokens, undo, n_keep). Positions continue from the kept tokens.
def scenario(rng):
    V = C["V"]
    t = lambda n: [int(x) for x in rng.integers(0, V, n)]
    steps, pos = [], 0
    def add(n, undo=False, keep=None, toks=None):
        nonlocal pos
        toks = toks or t(n)
        keep = len(toks) if keep is None else keep
        steps.append((pos, toks, undo, keep)); pos += keep
    for x in t(10): add(1, toks=[x])                 # width 1 (crosses the window of 8)
    add(4)                                           # a plain 4-token window
    add(6, True, 3)                                  # a check: 3 of 6 kept
    add(1); add(1)
    add(16, True, 16)                                # the widest check, all kept
    add(5, True, 0)                                  # nothing kept
    add(2)
    add(8, True, 7)
    add(3, True, 1)
    add(16)                                          # a plain 16-token window (round the ring of 40 again)
    add(12, True, 5)
    add(1); add(1)
    return steps


def run_ref(W, variant, steps, engine):
    ref = Ref(W, variant, engine)
    rows = []
    for pos0, toks, undo, keep in steps:
        r = copy.deepcopy(ref) if undo else ref
        outs = [r.step(x, pos0 + i) for i, x in enumerate(toks)]
        if undo:
            for i in range(keep): ref.step(toks[i], pos0 + i)
        for o in outs:
            rows.append(np.concatenate([o[n] for n in names()] + [o["logits"]]).astype(f32))
    return np.stack(rows), ref.clamps


def load_state(ref, raw):
    """The engine's caches (emu_test GPO_DUMP_STATE, describe() order: layer by layer, keys then values) into the reference."""
    NKV, HD = C["NKV"], C["HD"]
    q8kv = kv_of(ref.v) == "q8_0"
    at = 0
    for i in range(C["L"]):
        for part in (0, 1):
            rows = ref.rows[i]
            if q8kv:
                rb = NKV * HD // 32 * 34
                buf = np.frombuffer(raw, dtype=np.uint8, count=rows * rb, offset=at).reshape(rows, NKV * HD // 32, 34)
                d = buf[:, :, :2].copy().view(np.float16).astype(f32)
                qv = buf[:, :, 2:].copy().view(np.int8).astype(f32)
                vals = (qv * d).reshape(rows, NKV, HD)
                at += rows * rb
            else:
                vals = np.frombuffer(raw, dtype=np.float16, count=rows * NKV * HD, offset=at).reshape(rows, NKV, HD).astype(f32)
                at += rows * NKV * HD * 2
            (ref.K if part == 0 else ref.Vc)[i] = vals.copy()
    return at


def forced(W, variant, steps, got, states):
    """Per-point parity with the engine's block outputs and caches fed into the engine-shaped reference, so an 8-bit
    rounding flip shows at the one point where it happens instead of compounding."""
    ref = Ref(W, variant, True)
    E, nm = C["E"], names()
    errs = {n.split("-")[0]: [] for n in nm + ["logits"]}
    first = {k: [] for k in errs}
    r, at = 0, 0
    per = len(states) // len(steps)              # (each step's dump: every cache, the same size)
    for si, (pos0, toks, undo, keep) in enumerate(steps):
        at += load_state(ref, states[at:])
        ref.kv_next = None
        if si + 1 < len(steps):                  # the next step's dump holds this step's rows as the engine wrote them
            nxt = Ref(W, variant, True)
            load_state(nxt, states[(si + 1) * per:])
            ref.kv_next = {li: (nxt.K[li], nxt.Vc[li]) for li in range(C["L"])}
        for i, x in enumerate(toks):
            row = got[r + i]
            f = {n: row[j * E:(j + 1) * E] for j, n in enumerate(nm)}
            ref.force = f
            o = ref.step(x, pos0 + i)
            for n in nm + ["logits"]:
                g = f[n] if n != "logits" else row[len(nm) * E:]
                w = o[n]; e = float(np.abs(g - w).max() / np.abs(w).max())
                errs[n.split("-")[0]].append(e)
                if i == 0: first[n.split("-")[0]].append(e)
        r += len(toks)
    return errs, first, ref.kv_stats


def main_forced(d, got_path, state_path):
    variant = open(os.path.join(d, "variant.txt")).read().strip()
    T, RAW, W = build(variant)
    steps = scenario(np.random.default_rng(17))
    n = sum(len(s[1]) for s in steps)
    got = np.fromfile(got_path, dtype=f32).reshape(n, -1)
    states = open(state_path, "rb").read()
    errs, first, kvs = forced(W, variant, steps, got, states)
    ok = True
    print(f"{variant}: per-point parity, engine-shaped reference with the stream and the caches forced ({n} tokens x {len(names())} points + logits)")
    print(f"  {'point':9s} | {'first column of each window':34s} | all columns")
    for k in errs:
        v, f0 = np.array(errs[k]), np.array(first[k])
        b0, b1 = int((f0 > 1e-4).sum()), int((v > 1e-4).sum())
        good = np.median(v) < 1e-5 and v.max() < 2e-2 and f0.max() < 2e-2 and b0 <= max(1, len(f0) // 50)
        ok &= good
        print(f"  {k:9s} | median {np.median(f0):7.1e} worst {f0.max():7.1e} {b0:3d}/{len(f0):3d} >1e-4 | median {np.median(v):7.1e} worst {v.max():7.1e} {b1:3d}/{len(v):3d} >1e-4 -> {'ok' if good else 'FAIL'}")
    kv_ok = kvs[2] <= 1.0 + 1e-3                 # at most one rounding step apart (a flip), never more
    ok &= kv_ok
    print(f"  cache rows the step wrote ({kv_of(variant)}), engine vs reference: {kvs[1]}/{kvs[0]} identical, worst {kvs[2]:.2f} of a "
          f"{'q8_0 step' if kv_of(variant) == 'q8_0' else '1/127 block step'} -> {'ok' if kv_ok else 'FAIL'} (the engine's rows are then used)")
    print("  limits: median 1e-5, worst 2e-2 (one 8-bit step is ~1/127 of a block's largest number), first columns: at most 2% over 1e-4")
    return ok


def check_ggml(exe, path, W, variant, steps):
    """The model reference against tierlm's ggml path (CPU, 32-bit cache): the last token's logits of prompts. ggml rounds
    products' inputs to 8 bits as well, so the bar is the spread that rounding alone makes (model reference against the
    engine-shaped one, same prompt), with a floor of 3e-2."""
    ok = True
    for n in (1, 2, 6, 11, 17):
        ids = [s[1][0] for s in steps[:n]]
        o, ties = [None, None], []
        for e in (0, 1):
            ref = Ref(W, variant, bool(e))
            for i, x in enumerate(ids):
                ref.tie = 1e9               # (the last token's picks only)
                o[e] = ref.step(x, i)
            ties.append(ref.tie)
        want = o[0]["logits"].astype(np.float64)
        if min(ties) < 2e-2:    # (a router pick within 0.02 of the next expert's score: 8-bit rounding may swap them)
            print(f"  {variant}: {n:2d} tokens: skipped, a router near-tie ({min(ties):.1e} apart) in the last token")
            continue
        spread = float(np.abs(o[1]["logits"] - want).max() / np.abs(want).max())
        for mode in ([], ["--step"]):
            r = subprocess.run([exe, path, *mode, *map(str, ids)], capture_output=True, text=True,
                               env={**os.environ, "TIERLM_KV_F32": "1", "TIERLM_DEVICE": "cpu"})
            if r.returncode: sys.exit(f"tierlm-logits failed: {r.stderr[-600:]}")
            got = np.array([float(v) for v in r.stdout.split()])
            d = float(np.abs(got - want).max() / np.abs(want).max())
            bar = max(3e-2, 1.5 * spread)
            good = d < bar and got.argmax() == want.argmax()
            ok &= good
            print(f"  {variant}: numpy model vs tierlm-logits {' '.join(mode) or 'batch':6s} {n:2d} tokens: {d:.1e} (bar {bar:.1e}; 8-bit spread {spread:.1e}), top {got.argmax()}/{want.argmax()} -> {'ok' if good else 'FAIL'}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[1] == "--forced":
        sys.exit(0 if main_forced(sys.argv[2], sys.argv[3], sys.argv[4]) else 1)
    out = sys.argv[1]
    exe = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("TIERLM_LOGITS")
    only = os.environ.get("GPO_VARIANTS", ",".join(VARIANTS)).split(",")
    ok = True
    for variant in only:
        d = os.path.join(out, variant)
        os.makedirs(d, exist_ok=True)
        T, RAW, W = build(variant)
        path = os.path.join(d, "tiny.gguf")
        write(path, variant, T, RAW)
        open(os.path.join(d, "variant.txt"), "w").write(variant + "\n")
        steps = scenario(np.random.default_rng(17))
        with open(os.path.join(d, "scenario.txt"), "w") as f:
            for pos0, toks, undo, keep in steps: f.write(f"{pos0} {int(undo)} {keep} {' '.join(map(str, toks))}\n")
        # greedy test prompt: a repeated phrase, so prompt lookup finds guesses
        g = [int(x) for x in np.random.default_rng(5).integers(0, C["V"], 6)]
        open(os.path.join(d, "greedy.txt"), "w").write(" ".join(map(str, g * 3)) + "\n")
        clamps = 0
        for mode in ("model", "engine"):
            rows, cl = run_ref(W, variant, steps, mode == "engine")
            rows.tofile(os.path.join(d, f"expect_{mode}.bin"))
            clamps = max(clamps, cl)
        open(os.path.join(d, "kv.txt"), "w").write(kv_of(variant) + "\n")
        open(os.path.join(d, "ring.txt"), "w").write(("1" if ring_of(variant) else "0") + "\n")
        print(f"make_tiny: {path} (gpt-oss {variant}), {len(steps)} steps, {sum(len(s[1]) for s in steps)} tokens, "
              f"SwiGLU clamp reached {clamps} times")
        if exe: ok &= check_ggml(exe, path, W, variant, steps)
    sys.exit(0 if ok else 1)
