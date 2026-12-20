"""Tiny Gemma 4 models for the gemma4 family's parity tests, and their numpy references.

tests/tiny_gemma4.py's models are the same architecture at shapes below what the engine's kernels take (width 64, heads
16 / 32 wide, per-layer inputs 8 wide). This writes two variants at the smallest shapes the kernels take, with the GGUF
names, layouts and settings llama.cpp's converter writes for Gemma 4 (norm weights as they are, rope_freqs for the full
layers' proportional rotation, a bool array of sliding layers, per-layer key/value heads, ffn_gate_up_exps joined, the
router's scale and the per-expert scale beside the experts):

  e4b  as E2B / E4B: per-layer inputs (32 wide), the last 2 layers reading earlier layers' caches with a twice as wide MLP,
       separate value projections, sliding heads 128 wide (2 KV heads), full heads 256 wide (1 KV head, a quarter rotated),
       tied embeddings, final softcap 30; Q8_0 / Q4_0 / Q5_1 / Q4_1 / Q5_0 / F16 weights
  moe  as 26B-A4B: a dense MLP beside 8 experts (2 picked, 64 wide, MXFP4, gate and up joined), the router F32 on its own
       norm, keys as values on full layers (no attn_v), sliding heads 256 wide, full heads 512 wide (the family's own
       attention kernel), no softcap

Both: width 256, 2 query heads, a sliding window of 8 (so the rings of 8 + 16 cells wrap in the scenario's 60 tokens),
layer_output_scale on every layer. And steps each in numpy two ways:

  model   the model's arithmetic in float32 (16-bit keys/values, as the cache holds them)
  engine  the same, with every product's input rounded to 8-bit blocks of 32 exactly where the engine rounds it

Writes OUT/<variant>/tiny.gguf, scenario.txt (the steps: width 1, plain windows, checks with how many are kept) and
expect_{model,engine}.bin (per token: attn_out-L, ffn_out-L for each layer, final, then the logits).

usage: python3 -I make_tiny.py OUT [tierlm-logits]      (with tierlm-logits: the model reference against ggml's CPU path)
       python3 -I make_tiny.py --forced DIR GOT.bin STATE.bin   (per-point parity of emu_test's dump, caches forced)
"""
import copy, os, subprocess, sys
import numpy as np
import gguf
from gguf import quants

Q = gguf.GGMLQuantizationType
VARIANTS = ("e4b", "moe")
f32 = np.float32
BASE = dict(V=300, E=256, NH=2, NSWA=8, CTX=256, EPS=1e-6, BASE=1e6, BASE_SWA=1e4)
CFG = {
    "e4b": dict(NL=6, SWA=[1, 1, 0, 1, 1, 0], SHARED=2, HD_SWA=128, HD_FULL=256, KV_SWA=2, KV_FULL=1, ROT_PAIRS=32, FF=128,
                P=32, SOFTCAP=30.0, TIED=True, KEQV=False, NE=0),
    "moe": dict(NL=5, SWA=[1, 1, 0, 1, 0], SHARED=0, HD_SWA=256, HD_FULL=512, KV_SWA=2, KV_FULL=1, ROT_PAIRS=64, FF=128,
                P=0, SOFTCAP=0.0, TIED=False, KEQV=True, NE=8, NU=2, F=64),
}


def cfg(v):
    c = dict(BASE); c.update(CFG[v])
    NL = c["NL"]
    c["KV_FROM"] = NL - c["SHARED"] if c["SHARED"] else 0
    return c


def kv_src(c, il):
    if not c["KV_FROM"] or il < c["KV_FROM"]: return -1
    for j in range(c["KV_FROM"] - 1, -1, -1):
        if c["SWA"][j] == c["SWA"][il]: return j
    return -1


def geom(c, il):          # head size, KV heads, rotated size of layer il
    if c["SWA"][il]: return c["HD_SWA"], c["KV_SWA"], c["HD_SWA"]
    return c["HD_FULL"], c["KV_FULL"], c["HD_FULL"]


def ff_of(c, il): return 2 * c["FF"] if c["KV_FROM"] and il >= c["KV_FROM"] else c["FF"]


def ring_of(c): return min(c["CTX"], c["NSWA"] + 16)


def build(variant, seed=40):
    c = cfg(variant)
    rng = np.random.default_rng(seed + VARIANTS.index(variant))
    E, V, NH, NL, P = c["E"], c["V"], c["NH"], c["NL"], c["P"]
    T, RAW, W = {}, {}, {}

    def quant(name, x, qt):
        raw = quants.quantize(np.ascontiguousarray(x, dtype=f32), qt)
        RAW[name] = (raw, qt)
        W[name] = quants.dequantize(raw, qt).astype(f32).reshape(x.shape)

    def dense(name, rows, cols, qt=Q.Q8_0, scale=1.0):
        quant(name, (rng.standard_normal((rows, cols)) * scale / np.sqrt(cols)).astype(f32), qt)

    def plain(name, x, dt=f32):
        T[name] = np.ascontiguousarray(x, dtype=f32).astype(dt)
        W[name] = T[name].astype(f32)

    def norm(name, n): plain(name, 1 + 0.1 * rng.standard_normal(n))

    dense("token_embd.weight", V, E, Q.Q8_0)
    if not c["TIED"]: dense("output.weight", V, E, Q.Q8_0)
    norm("output_norm.weight", E)
    ghd = c["HD_FULL"]
    rot = c["ROT_PAIRS"]
    plain("rope_freqs.weight", np.array([1.0] * rot + [1e30] * (ghd // 2 - rot)))
    if P:
        dense("per_layer_token_embd.weight", V, P * NL, Q.Q8_0, np.sqrt(P * NL) * 0.5)
        dense("per_layer_model_proj.weight", P * NL, E, Q.Q8_0)
        norm("per_layer_proj_norm.weight", P)
    for i in range(NL):
        b = f"blk.{i}."
        hd, kvh, _ = geom(c, i)
        norm(b + "attn_norm.weight", E)
        norm(b + "post_attention_norm.weight", E)
        norm(b + "ffn_norm.weight", E)
        norm(b + "post_ffw_norm.weight", E)
        dense(b + "attn_q.weight", NH * hd, E, Q.Q8_0)
        qk = hd ** -0.25                 # (q / k norm weights near hd^-1/4: scores of about unit size at scale 1, as trained models
        plain(b + "attn_q_norm.weight", qk * (1 + 0.1 * rng.standard_normal(hd)))     # have; ~1 makes attention near-hard and chaotic)
        dense(b + "attn_output.weight", E, NH * hd, Q.Q4_1 if i % 2 else Q.Q5_1)
        if kv_src(c, i) < 0:
            dense(b + "attn_k.weight", kvh * hd, E, Q.Q8_0)
            plain(b + "attn_k_norm.weight", qk * (1 + 0.1 * rng.standard_normal(hd)))
            if not (c["KEQV"] and not c["SWA"][i]): dense(b + "attn_v.weight", kvh * hd, E, Q.Q4_0)
        F = ff_of(c, i)
        gt = Q.F16 if i == 1 else Q.Q8_0
        dense(b + "ffn_gate.weight", F, E, gt) if gt != Q.F16 else plain(b + "ffn_gate.weight", rng.standard_normal((F, E)) / np.sqrt(E), np.float16)
        dense(b + "ffn_up.weight", F, E, gt) if gt != Q.F16 else plain(b + "ffn_up.weight", rng.standard_normal((F, E)) / np.sqrt(E), np.float16)
        dense(b + "ffn_down.weight", E, F, Q.Q5_0)
        plain(b + "layer_output_scale.weight", np.array([0.7 + 0.6 * rng.random()]))
        if c["NE"]:
            NE, Fx = c["NE"], c["F"]
            plain(b + "ffn_gate_inp.weight", 8.0 * rng.standard_normal((NE, E)))        # (clear picks: few near-ties)
            plain(b + "ffn_gate_inp.scale", 1 + 0.1 * rng.standard_normal(E))
            quant(b + "ffn_gate_up_exps.weight", (rng.standard_normal((NE, 2 * Fx, E)) / np.sqrt(E)).astype(f32), Q.MXFP4)
            W[b + "ffn_gate_exps.weight"] = W[b + "ffn_gate_up_exps.weight"][:, :Fx]
            W[b + "ffn_up_exps.weight"] = W[b + "ffn_gate_up_exps.weight"][:, Fx:]
            quant(b + "ffn_down_exps.weight", (rng.standard_normal((NE, E, Fx)) / np.sqrt(Fx)).astype(f32), Q.MXFP4)
            plain(b + "ffn_down_exps.scale", 1 + 0.1 * rng.standard_normal(NE))
            norm(b + "pre_ffw_norm_2.weight", E)
            norm(b + "post_ffw_norm_1.weight", E)
            norm(b + "post_ffw_norm_2.weight", E)
        if P:
            dense(b + "inp_gate.weight", P, E, Q.Q8_0)
            dense(b + "proj.weight", E, P, Q.Q8_0)
            norm(b + "post_norm.weight", E)
    return T, RAW, W


def write(path, variant, T, RAW):
    c = cfg(variant)
    A, NL = "gemma4", c["NL"]
    w = gguf.GGUFWriter(path, A)
    w.add_block_count(NL); w.add_context_length(c["CTX"]); w.add_embedding_length(c["E"])
    w.add_feed_forward_length(c["FF"])          # (one number, as the converter writes; the wider layers by their shapes)
    w.add_head_count(c["NH"]); w.add_head_count_kv([geom(c, i)[1] for i in range(NL)])
    w.add_key_length(c["HD_FULL"]); w.add_value_length(c["HD_FULL"])
    w.add_uint32(f"{A}.attention.key_length_swa", c["HD_SWA"]); w.add_uint32(f"{A}.attention.value_length_swa", c["HD_SWA"])
    w.add_layer_norm_rms_eps(c["EPS"]); w.add_sliding_window(c["NSWA"])
    w.add_array(f"{A}.attention.sliding_window_pattern", [bool(s) for s in c["SWA"]])
    w.add_rope_freq_base(c["BASE"]); w.add_float32(f"{A}.rope.freq_base_swa", c["BASE_SWA"])
    w.add_rope_dimension_count(c["HD_FULL"]); w.add_uint32(f"{A}.rope.dimension_count_swa", c["HD_SWA"])
    if c["SHARED"]: w.add_uint32(f"{A}.attention.shared_kv_layers", c["SHARED"])
    if c["P"]: w.add_uint32(f"{A}.embedding_length_per_layer_input", c["P"])
    if c["NE"]:
        w.add_expert_count(c["NE"]); w.add_expert_used_count(c["NU"]); w.add_expert_feed_forward_length(c["F"])
    if c["SOFTCAP"]: w.add_float32(f"{A}.final_logit_softcapping", c["SOFTCAP"])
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
def gelu(x):
    x = np.asarray(x, f32)
    return (f32(0.5) * x * (f32(1) + np.tanh(f32(0.79788456080286535587989211986876) * x * (f32(1) + f32(0.044715) * x * x)))).astype(f32)
def rmsr(x, eps): return (f32(1) / np.sqrt(np.mean(np.asarray(x, np.float64) ** 2, -1, keepdims=True) + eps)).astype(f32)
def rms(x, w, eps): return ((np.asarray(x, f32) * rmsr(x, eps)) * w).astype(f32)
def h16(x): return np.asarray(x, f32).astype(np.float16).astype(f32)
def gelu_table(x):                                   # ggml's CPU GELU: a 16-bit table, input and output in f16
    x = np.asarray(x, f32)
    g = gelu(x.astype(np.float16).astype(f32)).astype(np.float16).astype(f32)
    return np.where(x <= -10, f32(0), np.where(x >= 10, x, g)).astype(f32)


def rope(x, pos, nrot, base, ff=None, fscale=1.0):   # NeoX: pairs (i, i + nrot / 2), theta = fscale pos base^(-2i/nrot) / ff[i]
    x = x.copy(); half = nrot // 2
    i = np.arange(half)
    th = fscale * pos * base ** (-2.0 * i / nrot)
    if ff is not None: th = th / ff[:half]
    cs, sn = np.cos(th).astype(f32), np.sin(th).astype(f32)
    a, b = x[..., :half].copy(), x[..., half:nrot].copy()
    x[..., :half] = a * cs - b * sn
    x[..., half:nrot] = a * sn + b * cs
    return x


def names(c):
    return [f"{k}-{l}" for l in range(c["NL"]) for k in ("attn_out", "ffn_out")] + ["final"]


class Ref:
    def __init__(self, W, variant, engine, exact=False):
        self.W, self.v, self.eng, self.c = W, variant, engine, cfg(variant)
        self.exact = exact                 # ggml's CPU path on F32 weights: no 8-bit inputs, f32 cache, GELU from its table
        self.gelu = gelu_table if exact else gelu
        self.kv = (lambda x: np.asarray(x, f32)) if exact else h16
        self.force = None
        self.K, self.Vc = {}, {}           # by source layer: {position: [kvh][hd]}
        self.tie = 1.0

    def a(self, x): return q8(x) if self.eng else np.asarray(x, f32)
    def mm(self, name, x): return (self.W[name] @ self.a(x)).astype(f32)

    def step(self, tok, pos):
        W, c = self.W, self.c
        E, NL, P, eps = c["E"], c["NL"], c["P"], c["EPS"]
        out = {}
        X = (W["token_embd.weight"][tok] * f32(np.sqrt(E))).astype(f32)
        if P:
            pr = (self.mm("per_layer_model_proj.weight", X) * f32(1 / np.sqrt(E))).astype(f32).reshape(NL, P)
            pe = (W["per_layer_token_embd.weight"][tok].reshape(NL, P) * f32(np.sqrt(P))).astype(f32)
            pl = ((rms(pr, W["per_layer_proj_norm.weight"], eps) + pe) * f32(1 / np.sqrt(2))).astype(f32)
        for li in range(NL):
            b = f"blk.{li}."
            h = rms(X, W[b + "attn_norm.weight"], eps)
            ao = rms(self.attention(li, h, pos), W[b + "post_attention_norm.weight"], eps)
            out[f"attn_out-{li}"] = ao
            if self.force is not None: ao = self.force[f"attn_out-{li}"]
            X = (X + ao).astype(f32)
            hn = rms(X, W[b + "ffn_norm.weight"], eps)
            mlp = self.mlp(b, hn)
            if c["NE"]:
                fo = (rms(mlp, W[b + "post_ffw_norm_1.weight"], eps) + rms(self.experts(b, X), W[b + "post_ffw_norm_2.weight"], eps)).astype(f32)
            else: fo = mlp
            fo = rms(fo, W[b + "post_ffw_norm.weight"], eps)
            out[f"ffn_out-{li}"] = fo
            if self.force is not None: fo = self.force[f"ffn_out-{li}"]
            X = (X + fo).astype(f32)
            if P:
                g = self.mm(b + "inp_gate.weight", X)
                p = (self.gelu(g) * pl[li]).astype(f32)
                X = (X + rms(self.mm(b + "proj.weight", p), W[b + "post_norm.weight"], eps)).astype(f32)
            X = (X * W[b + "layer_output_scale.weight"][0]).astype(f32)
        h = rms(X, W["output_norm.weight"], eps)
        out["final"] = h
        if self.force is not None: h = self.force["final"]
        lg = self.mm("output.weight" if "output.weight" in W else "token_embd.weight", h)
        if c["SOFTCAP"]: lg = (np.tanh(lg * f32(1 / c["SOFTCAP"])) * f32(c["SOFTCAP"])).astype(f32)
        out["logits"] = lg
        return out

    def mlp(self, b, hn):
        W = self.W
        ah = self.a(hn)
        act = (self.gelu(W[b + "ffn_gate.weight"] @ ah) * (W[b + "ffn_up.weight"] @ ah)).astype(f32)
        return self.mm(b + "ffn_down.weight", act)

    def experts(self, b, X):
        W, c, eps = self.W, self.c, self.c["EPS"]
        rin = (rms(X, W[b + "ffn_gate_inp.scale"], eps) * f32(1 / np.sqrt(c["E"]))).astype(f32)
        lg = (W[b + "ffn_gate_inp.weight"] @ rin).astype(f32)          # (an F32 router reads the float input)
        p = np.exp(lg - lg.max()); p /= p.sum()
        NU = c["NU"]
        top = np.argsort(-p, kind="stable")[:NU]
        ps = np.sort(p)[::-1]
        self.tie = min(self.tie, float((ps[NU - 1] - ps[NU]) / ps[NU - 1]))
        wts = p[top] / max(p[top].sum(), 6.103515625e-5)
        ax = self.a(rms(X, W[b + "pre_ffw_norm_2.weight"], eps))
        ys = np.zeros(c["E"], f32)
        for j, e in enumerate(top):
            act = (self.gelu(W[b + "ffn_gate_exps.weight"][e] @ ax) * (W[b + "ffn_up_exps.weight"][e] @ ax)).astype(f32)
            d = ((W[b + "ffn_down_exps.weight"][e] @ self.a(act)) * W[b + "ffn_down_exps.scale"][e]).astype(f32)
            ys = (ys + d * f32(wts[j])).astype(f32)
        return ys

    def attention(self, li, h, pos):
        W, c, b = self.W, self.c, f"blk.{li}."
        NH, eps = c["NH"], c["EPS"]
        hd, kvh, nrot = geom(c, li)
        swa = c["SWA"][li]
        base = c["BASE_SWA"] if swa else c["BASE"]
        ff = None if swa else W["rope_freqs.weight"]
        q = self.mm(b + "attn_q.weight", h).reshape(NH, hd)
        q = rope(rms(q, W[b + "attn_q_norm.weight"], eps), pos, nrot, base, ff)
        src = kv_src(c, li)
        owner = li if src < 0 else src
        K = self.K.setdefault(owner, {}); Vc = self.Vc.setdefault(owner, {})
        if src < 0:
            kr = self.mm(b + "attn_k.weight", h).reshape(kvh, hd)
            vr = self.mm(b + "attn_v.weight", h).reshape(kvh, hd) if b + "attn_v.weight" in W else kr
            K[pos] = self.kv(rope(rms(kr, W[b + "attn_k_norm.weight"], eps), pos, nrot, base, ff))
            Vc[pos] = self.kv(rms(vr, f32(1), eps))
        G = NH // kvh
        lo = max(0, pos - c["NSWA"] + 1) if swa else 0
        o = np.zeros((NH, hd), f32)
        for hh in range(NH):
            g = hh // G
            Ks = np.stack([K[t][g] for t in range(lo, pos + 1)]); Vs = np.stack([Vc[t][g] for t in range(lo, pos + 1)])
            s = (Ks @ q[hh]).astype(f32)
            w = np.exp(s - s.max()); w /= w.sum()
            o[hh] = w @ Vs
        return self.mm(b + "attn_output.weight", o.reshape(-1))


# The steps the test runs: (pos0, tokens, undo, n_keep). Positions continue from the kept tokens.
def scenario(rng):
    V = BASE["V"]
    t = lambda n: [int(x) for x in rng.integers(0, V, n)]
    steps, pos = [], 0
    def add(n, undo=False, keep=None, toks=None):
        nonlocal pos
        toks = toks or t(n)
        keep = len(toks) if keep is None else keep
        steps.append((pos, toks, undo, keep)); pos += keep
    for x in t(10): add(1, toks=[x])                 # width 1 (past the window of 8)
    add(4)                                           # a plain 4-token window
    add(6, True, 3)                                  # a check: 3 of 6 kept
    add(1); add(1)
    add(16, True, 16)                                # the widest check, all kept (the ring of 24 wraps)
    add(5, True, 0)                                  # nothing kept
    add(2)
    add(8, True, 7)
    add(3, True, 1)
    add(1); add(1)
    return steps


def run_ref(W, variant, steps, engine):
    ref = Ref(W, variant, engine)
    rows, nm = [], names(cfg(variant))
    for pos0, toks, undo, keep in steps:
        r = copy.deepcopy(ref) if undo else ref
        outs = [r.step(x, pos0 + i) for i, x in enumerate(toks)]
        if undo:
            for i in range(keep): ref.step(toks[i], pos0 + i)
        for o in outs:
            rows.append(np.concatenate([o[n] for n in nm] + [o["logits"]]).astype(f32))
    return np.stack(rows)


def load_state(ref, raw, pos0):
    """The engine's caches (emu_test G4_DUMP_STATE, describe() order: per layer with its own cache, keys then values) into
    the reference: positions pos0 - NSWA - 1 .. pos0 - 1 of ring layers (cell p % ring), 0 .. pos0 - 1 of the others."""
    c, at = ref.c, 0
    R = ring_of(c)
    def take(n):
        nonlocal at
        v = np.frombuffer(raw, dtype=np.float16, count=n, offset=at); at += n * 2
        return v.astype(f32)
    for i in range(c["NL"]):
        if kv_src(c, i) >= 0: continue
        hd, kvh, _ = geom(c, i)
        rows = R if (c["SWA"][i] and R < c["CTX"]) else c["CTX"]
        K = take(rows * kvh * hd).reshape(rows, kvh, hd); V = take(rows * kvh * hd).reshape(rows, kvh, hd)
        lo = max(0, pos0 - c["NSWA"] - 1) if rows < c["CTX"] else 0
        ref.K[i] = {p: K[p % rows] for p in range(lo, pos0)}; ref.Vc[i] = {p: V[p % rows] for p in range(lo, pos0)}
    return at


def forced(W, variant, steps, got, states):
    """Per-point parity with the engine's block outputs and caches fed into the engine-shaped reference, so an 8-bit
    rounding flip shows at the one point where it happens instead of compounding."""
    ref = Ref(W, variant, True)
    c = ref.c
    E, nm = c["E"], names(c)
    errs = {n.split("-")[0]: [] for n in nm + ["logits"]}
    first = {k: [] for k in errs}
    r, at = 0, 0
    for pos0, toks, undo, keep in steps:
        at += load_state(ref, states[at:], pos0)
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
    return errs, first


def main_forced(d, got_path, state_path):
    variant = open(os.path.join(d, "variant.txt")).read().strip()
    T, RAW, W = build(variant)
    steps = scenario(np.random.default_rng(17))
    n = sum(len(s[1]) for s in steps)
    got = np.fromfile(got_path, dtype=f32).reshape(n, -1)
    states = open(state_path, "rb").read()
    errs, first = forced(W, variant, steps, got, states)
    ok = True
    print(f"{variant}: per-point parity, engine-shaped reference with the stream and the caches forced ({n} tokens x {len(names(cfg(variant)))} points + logits)")
    print(f"  {'point':9s} | {'first column of each window':34s} | all columns")
    for k in errs:
        v, f0 = np.array(errs[k]), np.array(first[k])
        b0, b1 = int((f0 > 1e-4).sum()), int((v > 1e-4).sum())
        good = np.median(v) < 1e-5 and v.max() < 2e-2 and f0.max() < 2e-2 and b0 <= max(1, len(f0) // 50)
        ok &= good
        print(f"  {k:9s} | median {np.median(f0):7.1e} worst {f0.max():7.1e} {b0:3d}/{len(f0):3d} >1e-4 | median {np.median(v):7.1e} worst {v.max():7.1e} {b1:3d}/{len(v):3d} >1e-4 -> {'ok' if good else 'FAIL'}")
    print("  limits: median 1e-5, worst 2e-2 (one 8-bit step is ~1/127 of a block's largest number), first columns: at most 2% over 1e-4")
    return ok


def check_ggml(exe, path, W, variant, steps):
    """The model reference against tierlm's ggml path (CPU, 32-bit cache): the last token's logits of prompts. ggml rounds
    products' inputs to 8 bits as well (and reads GELU from a 16-bit table), so the bar is the spread that 8-bit rounding
    alone makes (model reference against the engine-shaped one, same prompt), with a floor of 3e-2."""
    ok = True
    for n in (1, 2, 6, 12, 20):                 # (12, 20: past the sliding window of 8)
        ids = [s[1][0] for s in steps[:n]] if n <= 10 else [s[1][0] for s in steps[:10]] + [t for s in steps[10:] for t in s[1]][:n - 10]
        o = [None, None]
        for e in (0, 1):
            ref = Ref(W, variant, bool(e))
            for i, x in enumerate(ids): o[e] = ref.step(x, i)
            if e == 0: tie = ref.tie        # (the closest router pick of the whole prompt: it shapes every later token)
        want = o[0]["logits"].astype(np.float64)
        if tie < 5e-2:
            print(f"  {variant}: {n:2d} tokens: skipped, a router near-tie ({tie:.1e} apart) in the prompt: 8-bit rounding may swap it")
            continue
        spread = float(np.abs(o[1]["logits"] - want).max() / np.abs(want).max())
        for mode in ([], ["--step"]):
            r = subprocess.run([exe, path, *mode, *map(str, ids)], capture_output=True, text=True,
                               env={**os.environ, "TIERLM_KV_F32": "1", "TIERLM_DEVICE": "cpu"})
            if r.returncode: sys.exit(f"tierlm-logits failed: {r.stderr[-600:]}")
            got = np.array([float(v) for v in r.stdout.split()])
            d = float(np.abs(got - want).max() / np.abs(want).max())
            bar = max(3e-2, 1.5 * spread)
            good = d < bar                  # (top token reported only: with random weights the 8-bit spread itself moves it)
            ok &= good
            print(f"  {variant}: numpy model vs tierlm-logits {' '.join(mode) or 'batch':6s} {n:2d} tokens: {d:.1e} (bar {bar:.1e}; 8-bit spread {spread:.1e}), top {got.argmax()}/{want.argmax()} -> {'ok' if good else 'FAIL'}")
    return ok


def write_f32(path, variant, W):
    """The same model with every weight as F32 (the dequantized values): ggml's CPU path then reads float inputs."""
    T = {}
    _, RAW0, _ = build(variant)
    for n, v in W.items():
        if n in RAW0 or n in ("rope_freqs.weight",) or n.endswith(".weight") or n.endswith(".scale"):
            if n.endswith("ffn_gate_exps.weight") or n.endswith("ffn_up_exps.weight"): continue   # (views of gate_up)
            T[n] = np.ascontiguousarray(v, dtype=f32)
    write(path, variant, T, {})


def check_ggml_exact(exe, path, W, variant, steps):
    """The model reference against tierlm's ggml CPU path on the all-F32 copy (no 8-bit inputs, f32 cache, GELU table):
    the structure check, to 1e-3 (a wrong weight or a missing step is 1e-2 or more)."""
    ok = True
    for n in (1, 3, 12, 20, 30):
        ids = [t for s in steps for t in s[1]][:n]
        ref = Ref(W, variant, False, exact=True)
        for i, x in enumerate(ids): o = ref.step(x, i)
        want = o["logits"].astype(np.float64)
        for mode in ([], ["--step"]):
            r = subprocess.run([exe, path, *mode, *map(str, ids)], capture_output=True, text=True,
                               env={**os.environ, "TIERLM_KV_F32": "1", "TIERLM_DEVICE": "cpu"})
            if r.returncode: sys.exit(f"tierlm-logits failed: {r.stderr[-600:]}")
            got = np.array([float(v) for v in r.stdout.split()])
            d = float(np.abs(got - want).max() / np.abs(want).max())
            good = d < 1e-3 and got.argmax() == want.argmax()
            ok &= good
            print(f"  {variant}: exact (F32 weights) numpy model vs tierlm-logits {' '.join(mode) or 'batch':6s} {n:2d} tokens: {d:.1e} (limit 1e-3), top {got.argmax()}/{want.argmax()} -> {'ok' if good else 'FAIL'}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[1] == "--forced":
        sys.exit(0 if main_forced(sys.argv[2], sys.argv[3], sys.argv[4]) else 1)
    out = sys.argv[1]
    exe = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("TIERLM_LOGITS")
    only = os.environ.get("G4_VARIANTS", ",".join(VARIANTS)).split(",")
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
        for mode in ("model", "engine"):
            run_ref(W, variant, steps, mode == "engine").tofile(os.path.join(d, f"expect_{mode}.bin"))
        print(f"make_tiny: {path} (gemma4 {variant}), {len(steps)} steps, {sum(len(s[1]) for s in steps)} tokens")
        if exe:
            p32 = os.path.join(d, "tiny_f32.gguf")
            write_f32(p32, variant, W)
            ok &= check_ggml_exact(exe, p32, W, variant, steps)
            ok &= check_ggml(exe, path, W, variant, steps)
    sys.exit(0 if ok else 1)
