"""Tiny Qwen3.5 / Qwen3.6 / Qwen3-Next models for the qwen35 family's parity tests, and their numpy references.

tests/tiny_qwen35.py's models are the same architectures at shapes below what the engine's kernels take (width 64,
DeltaNet heads 16 wide, attention heads 64 wide). This writes its four variants at the smallest shapes the kernels take
(width 256, DeltaNet heads 128 wide, attention heads 128 wide, rotated size a quarter of the head as Qwen3.5), with the
GGUF names, layouts and settings the converter writes (norm weights stored as 1 + w, ssm_a as -exp(A_log), value heads
tiled for qwen35 / qwen35moe and grouped for qwen3next, an MTP block after the real layers that must be ignored):

  dense      qwen35: attn_qkv + attn_gate, ssm_beta + ssm_alpha, dense SwiGLU (Q8_0 / Q5_1 / Q4_1 weights)
  moe        qwen35moe: attn_qkv_gate and ssm_beta_alpha joined, routed experts MXFP4 (gate, up apart), a shared expert
             of another type and width (Q8_0, made apart from the routed ones), its gate row F32 in the router's launch
  moe_fused  qwen35moe: ffn_gate_up_exps joined, shared expert of the routed experts' type and width (it rides in their
             launches), the shared gate row in F16 (a product of its own, the router being F32)
  next       qwen3next: value heads grouped by key head, beta/alpha per key head (ssm_ba), MoE with Q5_0 experts

and steps each in numpy two ways:

  model   the model's arithmetic in float32 (16-bit keys/values, as the cache holds them)
  engine  the same, with every product's input rounded to 8-bit blocks of 32 exactly where the engine rounds it

Writes OUT/<variant>/tiny.gguf, scenario.txt (the steps: width 1, plain windows, undoable checks with how many are
kept) and expect_{model,engine}.bin (per token: attn_out-L, ffn_out-L for each layer, final, then the logits).

usage: python3 -I make_tiny.py OUT [tierlm-logits]      (with tierlm-logits: the model reference against ggml's CPU path)
       python3 -I make_tiny.py --forced DIR GOT.bin STATE.bin   (per-point parity of emu_test's dump, state forced)
"""
import copy, os, subprocess, sys
import numpy as np
import gguf
from gguf import quants

Q = gguf.GGMLQuantizationType
VARIANTS = ("dense", "moe", "moe_fused", "next")
C = dict(V=300, E=256, L=4, S=128, HK=2, HV=4, KC=4, NH=4, NKV=2, HD=128, NROT=32, FF=256, NE=8, NU=2, F=64,
         CTX=256, EPS=1e-6, BASE=10000.0)
f32 = np.float32


def arch_of(v): return "qwen35" if v == "dense" else "qwen3next" if v == "next" else "qwen35moe"
def recurrent(i): return (i + 1) % 4 != 0
def F2_of(v): return 96 if v == "moe" else C["F"]


def build(variant, seed=35):
    rng = np.random.default_rng(seed + VARIANTS.index(variant))
    E, S, HK, HV, KC, NH, NKV, HD, V = C["E"], C["S"], C["HK"], C["HV"], C["KC"], C["NH"], C["NKV"], C["HD"], C["V"]
    CD, R, NE, F, F2, FF = 2 * S * HK + S * HV, HV // HK, C["NE"], C["F"], F2_of(variant), C["FF"]
    T, RAW, W = {}, {}, {}           # T: float tensors for the file; RAW: (bytes, type); W: the values the reference uses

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

    def experts(b, n_ff, qt_gu, qt_d, fused):
        if fused:
            x = (rng.standard_normal((NE, 2 * n_ff, E)) / np.sqrt(E)).astype(f32)
            quant(b + "ffn_gate_up_exps.weight", x, qt_gu)
            W[b + "ffn_gate_exps.weight"] = W[b + "ffn_gate_up_exps.weight"][:, :n_ff]
            W[b + "ffn_up_exps.weight"] = W[b + "ffn_gate_up_exps.weight"][:, n_ff:]
        else:
            for nm in ("ffn_gate_exps", "ffn_up_exps"):
                quant(b + nm + ".weight", (rng.standard_normal((NE, n_ff, E)) / np.sqrt(E)).astype(f32), qt_gu)
        quant(b + "ffn_down_exps.weight", (rng.standard_normal((NE, E, n_ff)) / np.sqrt(n_ff)).astype(f32), qt_d)

    dense("token_embd.weight", V, E, Q.Q8_0, np.sqrt(E))
    dense("output.weight", V, E, Q.Q8_0)
    norm("output_norm.weight", E)
    for i in range(C["L"] + 1):                     # (layer L: the MTP block)
        b, mtp = f"blk.{i}.", i == C["L"]
        norm(b + "attn_norm.weight", E)
        norm(b + "post_attention_norm.weight", E)
        if recurrent(i) and not mtp:
            if variant == "moe" or variant == "moe_fused":
                dense(b + "attn_qkv_gate.weight", CD + S * HV, E)
                dense(b + "ssm_beta_alpha.weight", 2 * HV, E)
                W[b + "attn_qkv.weight"] = W[b + "attn_qkv_gate.weight"][:CD]
                W[b + "attn_gate.weight"] = W[b + "attn_qkv_gate.weight"][CD:]
                W[b + "ssm_beta.weight"] = W[b + "ssm_beta_alpha.weight"][:HV]
                W[b + "ssm_alpha.weight"] = W[b + "ssm_beta_alpha.weight"][HV:]
            else:
                dense(b + "attn_qkv.weight", CD, E)
                dense(b + "attn_gate.weight", S * HV, E, Q.Q5_0)
                if variant == "next":
                    dense(b + "ssm_ba.weight", 2 * HV, E)
                    ba = W[b + "ssm_ba.weight"].reshape(HK, 2 * R, E)      # per key head [R betas | R alphas]
                    W[b + "ssm_beta.weight"] = ba[:, :R].reshape(HV, E)
                    W[b + "ssm_alpha.weight"] = ba[:, R:].reshape(HV, E)
                else:
                    dense(b + "ssm_beta.weight", HV, E)
                    dense(b + "ssm_alpha.weight", HV, E)
            plain(b + "ssm_conv1d.weight", rng.standard_normal((CD, KC)) * 0.5)
            plain(b + "ssm_dt.bias", 0.5 + 0.1 * rng.standard_normal(HV))
            plain(b + "ssm_a", -np.exp(np.log(rng.uniform(0.5, 4, HV))))
            norm(b + "ssm_norm.weight", S)
            dense(b + "ssm_out.weight", E, S * HV, Q.Q5_1)
        else:
            dense(b + "attn_q.weight", 2 * NH * HD, E)
            dense(b + "attn_k.weight", NKV * HD, E)
            dense(b + "attn_v.weight", NKV * HD, E, Q.Q4_0)
            dense(b + "attn_output.weight", E, NH * HD, Q.Q4_1)
            norm(b + "attn_q_norm.weight", HD)
            norm(b + "attn_k_norm.weight", HD)
        if variant == "dense":
            dense(b + "ffn_gate.weight", FF, E)
            dense(b + "ffn_up.weight", FF, E)
            dense(b + "ffn_down.weight", E, FF, Q.Q5_1)
        else:
            plain(b + "ffn_gate_inp.weight", rng.standard_normal((NE, E)) / np.sqrt(E))
            sh_qt = {"moe": Q.Q8_0, "moe_fused": Q.Q8_0, "next": Q.Q5_0}[variant]
            if variant == "moe": experts(b, F, Q.MXFP4, Q.MXFP4, False)
            elif variant == "moe_fused": experts(b, F, Q.Q8_0, Q.Q8_0, True)
            else: experts(b, F, Q.Q5_0, Q.Q5_0, False)
            dense(b + "ffn_gate_shexp.weight", F2, E, sh_qt)
            dense(b + "ffn_up_shexp.weight", F2, E, sh_qt)
            dense(b + "ffn_down_shexp.weight", E, F2, sh_qt)
            plain(b + "ffn_gate_inp_shexp.weight", rng.standard_normal(E) / np.sqrt(E), np.float16 if variant == "moe_fused" else f32)
        if mtp:
            dense(b + "nextn.eh_proj.weight", E, 2 * E)
            norm(b + "nextn.enorm.weight", E)
            norm(b + "nextn.hnorm.weight", E)
            norm(b + "nextn.shared_head_norm.weight", E)
    return T, RAW, W


def write(path, variant, T, RAW):
    A = arch_of(variant)
    w = gguf.GGUFWriter(path, A)
    w.add_block_count(C["L"] + 1); w.add_nextn_predict_layers(1)
    w.add_context_length(C["CTX"]); w.add_embedding_length(C["E"])
    w.add_head_count(C["NH"]); w.add_head_count_kv(C["NKV"]); w.add_key_length(C["HD"]); w.add_value_length(C["HD"])
    w.add_rope_dimension_count(C["NROT"]); w.add_rope_freq_base(C["BASE"]); w.add_layer_norm_rms_eps(C["EPS"])
    w.add_feed_forward_length(C["FF"])
    w.add_ssm_conv_kernel(C["KC"]); w.add_ssm_state_size(C["S"]); w.add_ssm_group_count(C["HK"]); w.add_ssm_time_step_rank(C["HV"])
    w.add_ssm_inner_size(C["HV"] * C["S"]); w.add_full_attention_interval(4)
    if variant != "dense":
        w.add_expert_count(C["NE"]); w.add_expert_used_count(C["NU"]); w.add_expert_feed_forward_length(C["F"])
        w.add_expert_shared_feed_forward_length(F2_of(variant))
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
def silu(x): return (x / (1 + np.exp(-x))).astype(f32)
def sigm(x): return (1 / (1 + np.exp(-x))).astype(f32)
def softplus(x): return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20)))).astype(f32)
def rms(x, w, eps): return (x / np.sqrt(np.mean(x * x, -1, keepdims=True) + f32(eps)) * w).astype(f32)
def h16(x): return np.asarray(x, f32).astype(np.float16).astype(f32)


def rope(x, pos, nrot, base):                    # NeoX rotation of the first nrot numbers (pairs i, i + nrot / 2)
    x = x.copy(); half = nrot // 2
    i = np.arange(half)
    th = pos * base ** (-2.0 * i / nrot)
    c, s = np.cos(th).astype(f32), np.sin(th).astype(f32)
    a, b = x[..., :half].copy(), x[..., half:nrot].copy()
    x[..., :half] = a * c - b * s
    x[..., half:nrot] = a * s + b * c
    return x


def names():
    return [f"{k}-{l}" for l in range(C["L"]) for k in ("attn_out", "ffn_out")] + ["final"]


class Ref:
    def __init__(self, W, variant, engine):
        self.W, self.v, self.eng = W, variant, engine
        self.force = None                # {name: vector}: block outputs to put into the stream instead of our own
        S, HV, KC, CD = C["S"], C["HV"], C["KC"], 2 * C["S"] * C["HK"] + C["S"] * C["HV"]
        self.ssm = {i: np.zeros((HV, S, S), f32) for i in range(C["L"]) if recurrent(i)}
        self.conv = {i: np.zeros((CD, KC - 1), f32) for i in self.ssm}
        self.K, self.Vc = {}, {}

    def a(self, x): return q8(x) if self.eng else np.asarray(x, f32)
    def mm(self, name, x): return (self.W[name] @ self.a(x)).astype(f32)

    def step(self, tok, pos):
        W, E, S, HK, HV, KC, eps = self.W, C["E"], C["S"], C["HK"], C["HV"], C["KC"], C["EPS"]
        CD, R = 2 * S * HK + S * HV, HV // HK
        out = {}
        X = W["token_embd.weight"][tok].astype(f32)
        for li in range(C["L"]):
            b = f"blk.{li}."
            h = rms(X, W[b + "attn_norm.weight"], eps)
            if recurrent(li):
                x = self.mm(b + "attn_qkv.weight", h)
                z = self.mm(b + "attn_gate.weight", h).reshape(HV, S)
                br, ar = self.mm(b + "ssm_beta.weight", h), self.mm(b + "ssm_alpha.weight", h)
                cw = W[b + "ssm_conv1d.weight"]
                st = self.conv[li]
                o = (st * cw[:, :KC - 1]).sum(1) + x * cw[:, KC - 1]
                self.conv[li] = np.concatenate([st[:, 1:], x[:, None]], 1)
                cv = silu(o)
                q = cv[:HK * S].reshape(HK, S); k = cv[HK * S:2 * HK * S].reshape(HK, S); v = cv[2 * HK * S:].reshape(HV, S)
                q = q / np.sqrt((q * q).sum(1, keepdims=True) + eps); k = k / np.sqrt((k * k).sum(1, keepdims=True) + eps)
                on = np.zeros((HV, S), f32)
                for iv in range(HV):
                    kh = iv // R if self.v == "next" else iv % HK        # grouped (Qwen3-Next) or tiled value heads
                    bt = sigm(br[iv]); eg = np.exp(softplus(ar[iv] + W[b + "ssm_dt.bias"][iv]) * W[b + "ssm_a"][iv])
                    M = self.ssm[li][iv] * eg
                    d = (v[iv] - M @ k[kh]) * bt
                    M = M + np.outer(d, k[kh])
                    self.ssm[li][iv] = M
                    oo = (M @ q[kh]) / np.sqrt(S)
                    on[iv] = oo / np.sqrt(np.mean(oo * oo) + eps) * W[b + "ssm_norm.weight"] * silu(z[iv])
                y = self.mm(b + "ssm_out.weight", on.reshape(-1))
            else:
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

    def ffn(self, b, h):
        W = self.W
        ah = self.a(h)
        if self.v == "dense":
            act = silu(W[b + "ffn_gate.weight"] @ ah) * (W[b + "ffn_up.weight"] @ ah)
            return self.mm(b + "ffn_down.weight", act)
        lg = (W[b + "ffn_gate_inp.weight"] @ h).astype(f32)           # (an F32 router reads the float input)
        p = np.exp(lg - lg.max()); p /= p.sum()
        top = np.argsort(-p, kind="stable")[:C["NU"]]
        ps = np.sort(p)[::-1]
        self.tie = min(getattr(self, "tie", 1.0), float((ps[C["NU"] - 1] - ps[C["NU"]]) / ps[C["NU"] - 1]))
        wts = p[top] / max(p[top].sum(), 6.103515625e-5)
        ys = np.zeros(C["E"], f32)
        for j, e in enumerate(top):
            act = silu(W[b + "ffn_gate_exps.weight"][e] @ ah) * (W[b + "ffn_up_exps.weight"][e] @ ah)
            ys = ys + (W[b + "ffn_down_exps.weight"][e] @ self.a(act)) * f32(wts[j])
        act = silu(W[b + "ffn_gate_shexp.weight"] @ ah) * (W[b + "ffn_up_shexp.weight"] @ ah)
        ysh = self.mm(b + "ffn_down_shexp.weight", act)
        # the shared gate row: in the router's launch (same type: float input) or a product of its own (8-bit input)
        gin = h if self.v != "moe_fused" else ah
        gs = sigm(np.dot(W[b + "ffn_gate_inp_shexp.weight"], gin))
        return (ys + gs * ysh).astype(f32)

    def attention(self, li, h, pos):
        W, b = self.W, f"blk.{li}."
        NH, NKV, HD, eps, base, nrot = C["NH"], C["NKV"], C["HD"], C["EPS"], C["BASE"], C["NROT"]
        qg = self.mm(b + "attn_q.weight", h).reshape(NH, 2, HD)
        kk = self.mm(b + "attn_k.weight", h).reshape(NKV, HD)
        vv = self.mm(b + "attn_v.weight", h).reshape(NKV, HD)
        q = rope(rms(qg[:, 0], W[b + "attn_q_norm.weight"], eps), pos, nrot, base)
        k = rope(rms(kk, W[b + "attn_k_norm.weight"], eps), pos, nrot, base)
        K = self.K.setdefault(li, {}); Vc = self.Vc.setdefault(li, {})
        K[pos] = h16(k); Vc[pos] = h16(vv)
        G = NH // NKV
        o = np.zeros((NH, HD), f32)
        for hh in range(NH):
            g = hh // G
            Ks = np.stack([K[t][g] for t in range(pos + 1)]); Vs = np.stack([Vc[t][g] for t in range(pos + 1)])
            s = (Ks @ q[hh]) / np.sqrt(HD)
            w = np.exp(s - s.max()); w /= w.sum()
            o[hh] = (w @ Vs) * sigm(qg[hh, 1])
        return self.mm(b + "attn_output.weight", o.reshape(-1))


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
    for x in t(10): add(1, toks=[x])                 # width 1
    add(4)                                           # a plain 4-token window (no undo)
    add(6, True, 3)                                  # a check: 3 of 6 kept
    add(1); add(1)
    add(16, True, 16)                                # the widest check, all kept
    add(5, True, 0)                                  # nothing kept
    add(2)
    add(8, True, 7)
    add(3, True, 1)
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
    return np.stack(rows)


def load_state(ref, raw):
    """The engine's caches (emu_test Q35_DUMP_STATE, describe() order) into the reference."""
    S, HK, HV, KC, NKV, HD, CTX = C["S"], C["HK"], C["HV"], C["KC"], C["NKV"], C["HD"], C["CTX"]
    CD, at = 2 * S * HK + S * HV, 0
    def take(n, dt):
        nonlocal at
        v = np.frombuffer(raw, dtype=dt, count=n, offset=at); at += n * np.dtype(dt).itemsize
        return v
    for i in range(C["L"]):
        if recurrent(i):
            ref.ssm[i] = take(HV * S * S, f32).reshape(HV, S, S).copy()
            ref.conv[i] = take(CD * (KC - 1), f32).reshape(CD, KC - 1).copy()
        else:
            K = take(CTX * NKV * HD, np.float16).reshape(CTX, NKV, HD).astype(f32)
            V = take(CTX * NKV * HD, np.float16).reshape(CTX, NKV, HD).astype(f32)
            ref.K[i] = {p: K[p] for p in range(CTX)}; ref.Vc[i] = {p: V[p] for p in range(CTX)}
    return at


def forced(W, variant, steps, got, states):
    """Per-point parity with the engine's block outputs and conversation state fed into the engine-shaped reference, so
    an 8-bit rounding flip shows at the one point where it happens instead of compounding."""
    ref = Ref(W, variant, True)
    E, nm = C["E"], names()
    errs = {n.split("-")[0]: [] for n in nm + ["logits"]}
    first = {k: [] for k in errs}
    r, at = 0, 0
    for pos0, toks, undo, keep in steps:
        at += load_state(ref, states[at:])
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
    print(f"{variant}: per-point parity, engine-shaped reference with the stream and the conversation state forced ({n} tokens x {len(names())} points + logits)")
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
    products' inputs to 8 bits as well, so the bar is the spread that rounding alone makes (model reference against the
    engine-shaped one, same prompt), with a floor of 3e-2."""
    ok = True
    for n in (1, 2, 6, 17):
        ids = [s[1][0] for s in steps[:n]]
        o = [None, None]
        for e in (0, 1):
            ref = Ref(W, variant, bool(e))
            for i, x in enumerate(ids):
                ref.tie = 1.0           # (the last token's picks only)
                o[e] = ref.step(x, i)
            if e == 0: r0 = ref
        want = o[0]["logits"].astype(np.float64)
        tie = min(getattr(ref, "tie", 1.0) for ref in [r0])
        if tie < 1e-2:          # (a router pick within 1% of the next expert: 8-bit rounding may swap them; not compared)
            print(f"  {variant}: {n:2d} tokens: skipped, a router near-tie ({tie:.1e} apart) in the last token")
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
    only = os.environ.get("Q35_VARIANTS", ",".join(VARIANTS)).split(",")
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
        print(f"make_tiny: {path} ({arch_of(variant)}), {len(steps)} steps, {sum(len(s[1]) for s in steps)} tokens")
        if exe: ok &= check_ggml(exe, path, W, variant, steps)
    sys.exit(0 if ok else 1)
