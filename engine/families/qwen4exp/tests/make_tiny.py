"""A tiny qwen4exp model for the family's parity tests, and its numpy reference.

tests/tiny_flashnext.py builds its models with Hugging Face's own code (torch), at shapes the token engine's kernels
don't take (width 64, DeltaNet heads 8 wide). This writes the same architecture (hyper-connections with joined
down/inject, Gated DeltaNet with joined qkv+gate and beta+alpha, gated attention with the QSA indexer past a small
budget, NVFP4 experts with per-expert scales and a gated shared expert, the n-gram embedding with its dilated
convolution, the last mixer) at the smallest shapes the kernels take, with the GGUF names and settings tierlm reads,
straight from numpy, and steps it in numpy two ways:

  model   the model's arithmetic in float32 (16-bit keys/values as the cache holds them)
  engine  the same, with every product's input rounded to 8-bit blocks of 32 exactly where the engine rounds it

Writes OUT/tiny.gguf, OUT/scenario.txt (the steps: width 1, plain windows, undoable checks with how many are kept) and
OUT/expect_{model,engine}.bin (per step and token: attn_out-L, ffn_out-L for each layer, final, then the logits).
With TIERLM_LOGITS=<path to tierlm-logits> it also checks the model reference against tierlm's ggml path on the CPU.

usage: python3 -I make_tiny.py OUT [tierlm-logits]
"""
import copy, os, subprocess, sys
import numpy as np
import gguf
from gguf import quants

Q = gguf.GGMLQuantizationType
A = "qwen4exp"
C = dict(V=300, E=256, HC=4, R=32, L=8, S=128, HK=2, HV=4, KC=4, NH=2, NKV=1, HD=128, NROT=32, QH=2, QD=32, BUDGET=8, RATIO=4,
         NE=8, NU=2, F=int(os.environ.get("TINY_F", 64)), F2=int(os.environ.get("TINY_F", 64)), PLE_LAYER=1, NGRAM=3, HPN=2, PLE_DIM=32, PLE_K=4, EOS=1, CTX=256, EPS=1e-6, BASE=10000.0)
f32 = np.float32
if os.environ.get("TINY_E"): C["E"] = int(os.environ["TINY_E"])   # (another width: 1024 is the narrowest k_hc_read takes)


def nvfp4(x):
    """[..., n] (n a multiple of 64) as NVFP4 bytes and the values they hold (as tests/tiny_flashnext.py)."""
    N = quants.NVFP4
    s = np.ascontiguousarray(x, dtype=f32).reshape(-1, 4, 16)
    code = N.fp32_to_ue4m3(np.abs(s).max(-1) / 6)
    kv = np.array(N.kvalues, f32)
    q = np.abs(s[..., None] - N.ue4m3_to_fp32(code)[..., None, None] * kv).argmin(-1).astype(np.uint8)
    qs = (q[..., :8] | (q[..., 8:] << 4)).reshape(-1, 32)
    raw = np.concatenate([code.reshape(-1, 4).astype(np.uint8), qs], 1).reshape(*x.shape[:-1], -1)
    return raw, quants.dequantize(raw, Q.NVFP4).astype(f32)


def splitmix64(v):
    M = (1 << 64) - 1
    v = (v + 0x9E3779B97F4A7C15) & M
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M
    return v ^ (v >> 31)


def primes_from(base, n):
    out, p = [], base
    while len(out) < n:
        if p > 1 and all(p % d for d in range(2, int(p ** 0.5) + 1)): out.append(p)
        p += 1
    return out


def build(seed=5, mtp=False, q8x=False):
    rng = np.random.default_rng(seed)
    E, HC, R, S, HK, HV, KC = C["E"], C["HC"], C["R"], C["S"], C["HK"], C["HV"], C["KC"]
    NH, NKV, HD, QH, QD, NE, F, F2, V = C["NH"], C["NKV"], C["HD"], C["QH"], C["QD"], C["NE"], C["F"], C["F2"], C["V"]
    CD = 2 * S * HK + S * HV
    NHEAD = (C["NGRAM"] - 1) * C["HPN"]
    T, RAW, W = {}, {}, {}           # T: float tensors for the file; RAW: (bytes, type); W: the values the reference uses

    def dense(name, rows, cols, scale=1.0):
        x = (rng.standard_normal((rows, cols)) * scale / np.sqrt(cols)).astype(f32)
        raw = quants.quantize(x, Q.Q8_0)
        RAW[name] = (raw, Q.Q8_0)
        W[name] = quants.dequantize(raw, Q.Q8_0).astype(f32).reshape(rows, cols)

    def plain(name, x):
        T[name] = np.ascontiguousarray(x, dtype=f32)
        W[name] = T[name]

    def norm(name, n):
        plain(name, 1 + 0.1 * rng.standard_normal(n))

    dense("token_embd.weight", V, E, np.sqrt(E))
    dense("output.weight", V, E)
    norm("output_hc_norm.weight", HC * E)
    dense("output_hc_down.weight", R, HC * E)
    dense("output_hc_up.weight", HC * E, R)
    for i in range(C["L"] + (1 if mtp else 0)):
        b = f"blk.{i}."
        is_mtp = i == C["L"]
        for blk in ("attn", "ffn"):
            norm(b + f"hc_{blk}_norm.weight", HC * E)
            dense(b + f"hc_{blk}_down_inject.weight", R + HC, HC * E)
            dense(b + f"hc_{blk}_up.weight", HC * E, R)
        if (i + 1) % 4 and not is_mtp:
            dense(b + "attn_qkv_gate.weight", CD + S * HV, E)
            dense(b + "ssm_beta_alpha.weight", 2 * HV, E)
            plain(b + "ssm_conv1d.weight", rng.standard_normal((CD, KC)) * 0.5)
            plain(b + "ssm_dt.bias", 0.5 + 0.1 * rng.standard_normal(HV))
            plain(b + "ssm_a", -np.exp(np.log(rng.uniform(0.5, 4, HV))))
            norm(b + "ssm_norm.weight", S)
            dense(b + "ssm_out.weight", E, S * HV)
        else:
            dense(b + "attn_q.weight", 2 * NH * HD, E)
            dense(b + "attn_k.weight", NKV * HD, E)
            dense(b + "attn_v.weight", NKV * HD, E)
            dense(b + "attn_output.weight", E, NH * HD)
            norm(b + "attn_q_norm.weight", HD)
            norm(b + "attn_k_norm.weight", HD)
            dense(b + "indexer.q_proj.weight", QH * QD, E)
            dense(b + "indexer.k_proj.weight", QD, E)
            norm(b + "indexer.q_norm.weight", QD)
            norm(b + "indexer.k_norm.weight", QD)
        plain(b + "ffn_gate_inp.weight", rng.standard_normal((NE, E)) / np.sqrt(E))
        for nm, shape in (("ffn_gate_exps", (NE, F, E)), ("ffn_up_exps", (NE, F, E)), ("ffn_down_exps", (NE, E, F))):
            if q8x:                      # Q8_0 experts every side computes exactly (see --q8x below): no scales
                x = np.zeros(shape, dtype=f32)   # one number a row: +-127 2^-k (k 5..7), so its block scale is 2^-k
                at = rng.integers(0, shape[2], (NE, shape[1]))
                val = rng.choice([-127.0, 127.0], (NE, shape[1])) * 2.0 ** -rng.integers(5, 8, (NE, shape[1]))
                for e in range(NE):
                    x[e, np.arange(shape[1]), at[e]] = val[e]
                raw = quants.quantize(x, Q.Q8_0)
                RAW[b + nm + ".weight"] = (raw, Q.Q8_0)
                W[b + nm + ".weight"] = quants.dequantize(raw, Q.Q8_0).astype(f32).reshape(shape)
                assert np.array_equal(W[b + nm + ".weight"], x)
                continue
            x = (rng.standard_normal(shape) / np.sqrt(shape[2])).astype(f32)
            sc = rng.uniform(0.3, 3.0, NE).astype(f32)
            raw, held = nvfp4(x / sc[:, None, None])
            RAW[b + nm + ".weight"] = (raw, Q.NVFP4)
            plain(b + nm + ".scale", sc)
            W[b + nm + ".weight"] = held * sc[:, None, None]
        dense(b + "ffn_gate_shexp.weight", F2, E)
        dense(b + "ffn_up_shexp.weight", F2, E)
        dense(b + "ffn_down_shexp.weight", E, F2)
        plain(b + "ffn_gate_inp_shexp.weight", rng.standard_normal(E) / np.sqrt(E))
        if is_mtp:                       # the MTP block's own pieces (as tests/tiny_flashnext_mtp.py lays them out)
            dense(b + "nextn.eh_proj.weight", E, 2 * E)
            norm(b + "nextn.enorm.weight", E)
            norm(b + "nextn.hnorm.weight", HC * E)
            norm(b + "nextn.hc_head_norm.weight", HC * E)
            dense(b + "nextn.hc_head_down.weight", R, HC * E)
            dense(b + "nextn.hc_head_up.weight", HC * E, R)
        if i == C["PLE_LAYER"]:
            K = NHEAD * C["PLE_DIM"]
            dense(b + "ple_key.weight", HC * E, K)
            dense(b + "ple_value.weight", E, K)
            norm(b + "ple_norm_key.weight", HC * E)
            norm(b + "ple_norm_query.weight", HC * E)
            norm(b + "ple_norm_conv.weight", HC * E)
            plain(b + "ple_conv1d.weight", rng.standard_normal((HC * E, C["PLE_K"])) * 0.3)
    # the n-gram tables (one PLE layer): heads_per_ngram tables per n-gram, prime sizes from the base on
    sizes = primes_from(97, NHEAD)
    offs = list(np.cumsum([0] + sizes[:-1]))
    mult = [2 * (splitmix64(1234 + 0x9E3779B97F4A7C15 * (i + 1) & ((1 << 64) - 1)) % ((((1 << 63) - 1) // V) // 2)) + 1 for i in range(C["NGRAM"])]
    plain("per_layer_token_embd.weight", rng.standard_normal((sum(sizes), C["PLE_DIM"])))
    ng = dict(mult=mult, size=sizes, off=offs)
    return T, RAW, W, ng


def write(path, T, RAW, ng, mtp=False):
    w = gguf.GGUFWriter(path, A)
    w.add_block_count(C["L"] + (1 if mtp else 0)); w.add_context_length(C["CTX"]); w.add_embedding_length(C["E"])
    w.add_head_count(C["NH"]); w.add_head_count_kv(C["NKV"])
    w.add_rope_freq_base(C["BASE"]); w.add_layer_norm_rms_eps(C["EPS"])
    w.add_expert_count(C["NE"]); w.add_expert_used_count(C["NU"])
    w.add_key_length(C["HD"]); w.add_value_length(C["HD"])
    w.add_expert_feed_forward_length(C["F"]); w.add_uint32(f"{A}.expert_shared_feed_forward_length", C["F2"])
    w.add_uint32(f"{A}.ssm.conv_kernel", C["KC"]); w.add_uint32(f"{A}.ssm.state_size", C["S"])
    w.add_uint32(f"{A}.ssm.group_count", C["HK"]); w.add_uint32(f"{A}.ssm.time_step_rank", C["HV"]); w.add_uint32(f"{A}.ssm.inner_size", C["HV"] * C["S"])
    w.add_uint32(f"{A}.full_attention_interval", 4)
    w.add_rope_dimension_count(C["NROT"])
    w.add_uint32(f"{A}.hyper_connection.count", C["HC"]); w.add_uint32(f"{A}.hyper_connection.low_rank", C["R"])
    w.add_uint32(f"{A}.attention.indexer.head_count", C["QH"]); w.add_uint32(f"{A}.attention.indexer.key_length", C["QD"])
    w.add_uint32(f"{A}.attention.indexer.top_k", C["BUDGET"])
    w.add_array(f"{A}.attention.compress_ratios", [0 if (i + 1) % 4 else C["RATIO"] for i in range(C["L"])] + ([C["RATIO"]] if mtp else []))
    if mtp: w.add_uint32(f"{A}.nextn_predict_layers", 1)
    w.add_array(f"{A}.ple.layers", [C["PLE_LAYER"]])
    w.add_uint32(f"{A}.ple.ngram_size", C["NGRAM"]); w.add_uint32(f"{A}.ple.heads_per_ngram", C["HPN"])
    w.add_uint32(f"{A}.ple.conv_kernel", C["PLE_K"]); w.add_uint32(f"{A}.ple.eos_token_id", C["EOS"])
    w.add_uint32(f"{A}.embedding_length_per_layer_input", C["PLE_DIM"])
    u64 = lambda k, v: w.add_key_value(k, [int(x) for x in v], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
    u64(f"{A}.ple.layer_multipliers", ng["mult"]); u64(f"{A}.ple.head_offsets", ng["off"]); u64(f"{A}.ple.head_vocab_sizes", ng["size"])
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


def rope(x, pos, nrot, base):
    x = x.copy(); half = nrot // 2
    i = np.arange(half)
    th = pos * base ** (-2.0 * i / nrot)
    c, s = np.cos(th).astype(f32), np.sin(th).astype(f32)
    a, b = x[..., :half].copy(), x[..., half:nrot].copy()
    x[..., :half] = a * c - b * s
    x[..., half:nrot] = a * s + b * c
    return x


class Ref:
    def __init__(self, W, ng, engine):
        self.W, self.ng, self.eng = W, ng, engine
        self.force = None                # {name: vector}: block outputs to put into the stream instead of our own
        S, HV, KC, CD = C["S"], C["HV"], C["KC"], 2 * C["S"] * C["HK"] + C["S"] * C["HV"]
        self.ssm = {i: np.zeros((HV, S, S), f32) for i in range(C["L"]) if (i + 1) % 4}
        self.conv = {i: np.zeros((CD, KC - 1), f32) for i in self.ssm}
        self.K, self.Vc, self.kc = {}, {}, {}
        self.ple = np.zeros(((C["PLE_K"] - 1) * C["NGRAM"], C["HC"] * C["E"]), f32)
        self.hist = []

    def a(self, x): return q8(x) if self.eng else np.asarray(x, f32)
    def mm(self, name, x): return (self.W[name] @ self.a(x)).astype(f32)

    def ple_rows(self, p):
        t = [self.hist[p]]; cut = False
        for s in range(1, C["NGRAM"]):
            q = p - s
            if q < 0 or self.hist[q] == C["EOS"]: cut = True
            t.append(C["EOS"] if cut else self.hist[q])
        rows, k = [], 0
        M = (1 << 64) - 1
        for n in range(2, C["NGRAM"] + 1):
            mixed = (t[0] * self.ng["mult"][0]) & M
            for s in range(1, n): mixed ^= (t[s] * self.ng["mult"][s]) & M
            x = mixed - (1 << 64) if mixed >= 1 << 63 else mixed
            for h in range(C["HPN"]):
                rows.append(x % self.ng["size"][k] + self.ng["off"][k]); k += 1
        return np.concatenate([self.W["per_layer_token_embd.weight"][r] for r in rows]).astype(f32)

    def mixer(self, X, pre, inject):
        E, HC, R = C["E"], C["HC"], C["R"]
        s = f32(1.0 / HC)
        xn = rms(X, self.W[pre + "_norm.weight"].reshape(HC, E), C["EPS"]).reshape(-1)
        di = pre + ("_down_inject.weight" if inject else "_down.weight")
        z = self.mm(di, xn) * s
        sd = silu(z[:R])
        g = sigm(self.mm(pre + "_up.weight", sd))
        h = (s * (g.reshape(HC, E) * xn.reshape(HC, E)).sum(0)).astype(f32)
        injf = (2 * sigm(z[R:R + HC])) if inject else None
        return h, injf

    def step(self, tok, pos):
        W, E, HC, S, HK, HV, KC = self.W, C["E"], C["HC"], C["S"], C["HK"], C["HV"], C["KC"]
        CD, eps = 2 * S * HK + S * HV, C["EPS"]
        del self.hist[pos:]
        self.hist.append(tok)
        out = {}
        X = np.tile(W["token_embd.weight"][tok], (HC, 1)).astype(f32)
        for li in range(C["L"]):
            b = f"blk.{li}."
            if li == C["PLE_LAYER"]:
                xp = self.ple_rows(pos)
                key = self.mm(b + "ple_key.weight", xp).reshape(HC, E)
                val = self.mm(b + "ple_value.weight", xp)
                nk, nq, nc = (W[b + n].reshape(HC, E) for n in ("ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"))
                SL, DIL, K = (C["PLE_K"] - 1) * C["NGRAM"], C["NGRAM"], C["PLE_K"]
                gvn = np.zeros((HC, E), f32); gvs = np.zeros((HC, E), f32)
                for k in range(HC):
                    rk = 1 / np.sqrt(np.mean(key[k] ** 2) + eps); rq = 1 / np.sqrt(np.mean(X[k] ** 2) + eps)
                    dot = np.sum(key[k] * rk * nk[k] * X[k] * rq * nq[k]) / np.sqrt(E)
                    gt = sigm(np.sign(dot) * np.sqrt(max(abs(dot), 1e-6)))
                    gv = val * gt
                    gvs[k] = gv
                    gvn[k] = gv / np.sqrt(np.mean(gv * gv) + eps) * nc[k]
                seq = np.concatenate([self.ple, gvn.reshape(1, -1)], 0)          # [SL + 1, C]
                conv = W[b + "ple_conv1d.weight"]                                # [C, K]
                acc = sum(seq[t * DIL] * conv[:, t] for t in range(K))
                self.ple = seq[1:]
                X = X + gvs + silu(acc).reshape(HC, E)
            h, injf = self.mixer(X, b + "hc_attn", True)
            if (li + 1) % 4:
                proj = self.mm(b + "attn_qkv_gate.weight", h)
                ba = self.mm(b + "ssm_beta_alpha.weight", h)
                x = proj[:CD]
                cw = W[b + "ssm_conv1d.weight"]
                st = self.conv[li]
                o = (st * cw[:, :KC - 1]).sum(1) + x * cw[:, KC - 1]
                self.conv[li] = np.concatenate([st[:, 1:], x[:, None]], 1)
                cv = silu(o)
                q = cv[:HK * S].reshape(HK, S); k = cv[HK * S:2 * HK * S].reshape(HK, S); v = cv[2 * HK * S:].reshape(HV, S)
                q = q / np.sqrt((q * q).sum(1, keepdims=True) + eps); k = k / np.sqrt((k * k).sum(1, keepdims=True) + eps)
                on = np.zeros((HV, S), f32)
                z = proj[CD:].reshape(HV, S)
                for iv in range(HV):
                    kh = iv % HK
                    bt = sigm(ba[iv]); eg = np.exp(softplus(ba[HV + iv] + W[b + "ssm_dt.bias"][iv]) * W[b + "ssm_a"][iv])
                    M = self.ssm[li][iv] * eg
                    d = (v[iv] - M @ k[kh]) * bt
                    M = M + np.outer(d, k[kh])
                    self.ssm[li][iv] = M
                    oo = (M @ q[kh]) / np.sqrt(S)
                    on[iv] = oo / np.sqrt(np.mean(oo * oo) + eps) * W[b + "ssm_norm.weight"] * sigm(z[iv])
                y = self.mm(b + "ssm_out.weight", on.reshape(-1))
            else:
                y = self.attention(li, h, pos)
            out[f"attn_out-{li}"] = y
            if self.force is not None: y = self.force[f"attn_out-{li}"]
            X = X + y[None, :] * injf[:, None]
            h, injf = self.mixer(X, b + "hc_ffn", True)
            lg = (W[b + "ffn_gate_inp.weight"] @ h).astype(f32)
            p = np.exp(lg - lg.max()); p /= p.sum()
            top = np.argsort(-p, kind="stable")[:C["NU"]]
            wts = p[top] / max(p[top].sum(), 6.103515625e-5)
            ys = np.zeros(E, f32)
            xa = h16 if self.eng and os.environ.get("TINY_X16") else self.a      # (TINY_X16=1: TIERLM_Q4X_EXP2's 16-bit activations)
            ah = xa(h)
            for j, e in enumerate(top):
                gv = W[b + "ffn_gate_exps.weight"][e] @ ah; uv = W[b + "ffn_up_exps.weight"][e] @ ah
                act = silu(gv) * uv
                ys = ys + (W[b + "ffn_down_exps.weight"][e] @ xa(act)) * f32(wts[j])
            sg = (W[b + "ffn_gate_shexp.weight"] @ ah).astype(f32); su = (W[b + "ffn_up_shexp.weight"] @ ah).astype(f32)
            ysh = (W[b + "ffn_down_shexp.weight"] @ xa(silu(sg) * su)).astype(f32)
            gs = sigm(np.dot(W[b + "ffn_gate_inp_shexp.weight"], h))
            ffn = (ys + gs * ysh).astype(f32)
            out[f"ffn_out-{li}"] = ffn
            if self.force is not None: ffn = self.force[f"ffn_out-{li}"]
            X = X + ffn[None, :] * injf[:, None]
        h, _ = self.mixer(X, "output_hc", False)
        out["final"] = h
        if self.force is not None: h = self.force["final"]
        out["logits"] = self.mm("output.weight", h)
        return out

    def attention(self, li, h, pos):
        W, b = self.W, f"blk.{li}."
        NH, NKV, HD, QH, QD, R = C["NH"], C["NKV"], C["HD"], C["QH"], C["QD"], C["RATIO"]
        eps, base, nrot = C["EPS"], C["BASE"], C["NROT"]
        qg = self.mm(b + "attn_q.weight", h).reshape(NH, 2, HD)
        kk = self.mm(b + "attn_k.weight", h).reshape(NKV, HD)
        vv = self.mm(b + "attn_v.weight", h).reshape(NKV, HD)
        q = rope(rms(qg[:, 0], W[b + "attn_q_norm.weight"], eps), pos, nrot, base)
        k = rope(rms(kk, W[b + "attn_k_norm.weight"], eps), pos, nrot, base)
        K = self.K.setdefault(li, {}); Vc = self.Vc.setdefault(li, {}); kc = self.kc.setdefault(li, {})
        K[pos] = h16(k); Vc[pos] = h16(vv)
        iq = self.mm(b + "indexer.q_proj.weight", h).reshape(QH, QD)
        ik = self.mm(b + "indexer.k_proj.weight", h)
        kc[pos] = h16(ik)
        iqr = rope(rms(iq, W[b + "indexer.q_norm.weight"], eps), pos, nrot, base)
        if (pos + 1) % R == 0:
            mean = np.mean([kc[pos - R + 1 + j] for j in range(R)], 0).astype(f32)
            kc[pos] = h16(rope(rms(mean, W[b + "indexer.k_norm.weight"], eps), pos - R + 1, nrot, base))
        nb, top = (pos + 1) // R, C["BUDGET"] // R
        if nb <= top: span = list(range(pos + 1))
        else:
            sc = np.array([np.sum(np.maximum(iqr @ kc[bb * R + R - 1], 0)) / np.sqrt(QD) for bb in range(nb)])
            keep = sorted(np.argsort(-sc, kind="stable")[:top])
            span = [bb * R + j for bb in keep for j in range(R)] + list(range(nb * R, pos + 1))
        G = NH // NKV
        o = np.zeros((NH, HD), f32)
        for hh in range(NH):
            g = hh // G
            Ks = np.stack([K[t][g] for t in span]); Vs = np.stack([Vc[t][g] for t in span])
            s = (Ks @ q[hh]) / np.sqrt(HD)
            w = np.exp(s - s.max()); w /= w.sum()
            o[hh] = (w @ Vs) * sigm(qg[hh, 1])
        return self.mm(b + "attn_output.weight", o.reshape(-1))


# The steps the test runs: (pos0, tokens, undo, n_keep). Positions continue from the kept tokens.
def scenario(rng):
    V = C["V"]
    t = lambda n: [int(x) for x in rng.integers(2, V, n)]
    steps, pos = [], 0
    def add(n, undo=False, keep=None, toks=None):
        nonlocal pos
        toks = toks or t(n)
        keep = len(toks) if keep is None else keep
        steps.append((pos, toks, undo, keep)); pos += keep
    p = t(20); p[9] = C["EOS"]
    for x in p: add(1, toks=[x])                     # width 1 (an end-of-text token cuts the n-grams)
    add(4)                                           # a plain 4-token window (no undo)
    add(6, True, 3)                                  # a check: 3 of 6 kept
    add(1); add(1)
    add(16, True, 16)                                # the widest check, all kept
    add(5, True, 0)                                  # nothing kept
    add(2)
    add(8, True, 7)
    add(1, toks=[C["EOS"]]); add(1); add(1)
    return steps


def names():
    return [f"{k}-{l}" for l in range(C["L"]) for k in ("attn_out", "ffn_out")] + ["final"]


def load_state(ref, raw, pos0):
    """The engine's caches (emu_test Q4X_DUMP_STATE, describe() order) into the reference, positions before pos0."""
    E, HC, S, HK, HV, KC, NKV, HD, QD, CTX = C["E"], C["HC"], C["S"], C["HK"], C["HV"], C["KC"], C["NKV"], C["HD"], C["QD"], C["CTX"]
    CD, SL, at = 2 * S * HK + S * HV, (C["PLE_K"] - 1) * C["NGRAM"], 0
    def take(n, dt):
        nonlocal at
        v = np.frombuffer(raw, dtype=dt, count=n, offset=at); at += n * np.dtype(dt).itemsize
        return v
    for i in range(C["L"]):
        if (i + 1) % 4:
            ref.ssm[i] = take(HV * S * S, f32).reshape(HV, S, S).copy()
            ref.conv[i] = take(CD * (KC - 1), f32).reshape(CD, KC - 1).copy()
        else:
            K = take(CTX * NKV * HD, np.float16).reshape(CTX, NKV, HD).astype(f32)
            V = take(CTX * NKV * HD, np.float16).reshape(CTX, NKV, HD).astype(f32)
            kc = take(CTX * QD, np.float16).reshape(CTX, QD).astype(f32)
            ref.K[i] = {p: K[p] for p in range(pos0)}; ref.Vc[i] = {p: V[p] for p in range(pos0)}; ref.kc[i] = {p: kc[p] for p in range(pos0)}
        if i == C["PLE_LAYER"]:
            ref.ple = take(SL * HC * E, f32).reshape(SL, HC * E).copy()
    return at


def forced(W, ng, steps, got, states=None):
    """Per-point parity with the engine's block outputs fed into the reference's stream (got: the engine's rows, as
    expect_*.bin), so an 8-bit rounding flip shows at the one point where it happens instead of compounding."""
    ref = Ref(W, ng, True)
    E, V, nm = C["E"], C["V"], names()
    errs = {n.split("-")[0]: [] for n in nm + ["logits"]}
    first = {k: [] for k in errs}           # the window's first column: computed from the forced state alone
    r, at = 0, 0
    for pos0, toks, undo, keep in steps:
        if states is not None: at += load_state(ref, states[at:], pos0)
        rr = copy.deepcopy(ref) if undo else ref
        for i, x in enumerate(toks):
            row = got[r + i]
            f = {n: row[j * E:(j + 1) * E] for j, n in enumerate(nm)}
            rr.force = f
            o = rr.step(x, pos0 + i)
            for n in nm:
                w = o[n]; e = float(np.abs(f[n] - w).max() / np.abs(w).max())
                errs[n.split("-")[0]].append(e)
                if i == 0: first[n.split("-")[0]].append(e)
            lg = row[len(nm) * E:]; w = o["logits"]
            e = float(np.abs(lg - w).max() / np.abs(w).max())
            errs["logits"].append(e)
            if i == 0: first["logits"].append(e)
        if undo:
            for i in range(keep):
                ref.force = {n: got[r + i][j * E:(j + 1) * E] for j, n in enumerate(nm)}
                ref.step(toks[i], pos0 + i)
        r += len(toks)
    return errs, first


def run_ref(W, ng, steps, engine):
    ref = Ref(W, ng, engine)
    rows = []
    for pos0, toks, undo, keep in steps:
        r = copy.deepcopy(ref) if undo else ref
        outs = [r.step(x, pos0 + i) for i, x in enumerate(toks)]
        if undo:
            for i in range(keep): ref.step(toks[i], pos0 + i)
        for o in outs:
            pts = [o[f"{k}-{l}"] for l in range(C["L"]) for k in ("attn_out", "ffn_out")] + [o["final"], o["logits"]]
            rows.append(np.concatenate(pts).astype(f32))
    return np.stack(rows)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--forced":
    # python3 -I make_tiny.py --forced DIR GOT.bin: the per-point (teacher-forced) parity of the engine's dump
    T, RAW, W, ng = build()
    steps = scenario(np.random.default_rng(17))
    got = np.fromfile(sys.argv[3], dtype=f32)
    n = sum(len(s[1]) for s in steps)
    got = got.reshape(n, -1)
    states = open(sys.argv[4], "rb").read() if len(sys.argv) > 4 else None
    errs, first = forced(W, ng, steps, got, states)
    ok = True
    what = "the stream and the conversation state" if states else "the stream"
    print(f"per-point parity, engine-shaped reference with {what} forced ({n} tokens x {len(names())} points + logits)")
    print("relative difference max|got - want| / max|want| per vector; over 1e-4 = an 8-bit rounding flip (see README)")
    print(f"  {'point':9s} | {'first column of each window':38s} | all columns")
    print(f"  {'':9s} | {'median':>8s} {'worst':>8s} {'over 1e-4':>14s}    | {'median':>8s} {'worst':>8s} {'over 1e-4':>14s}")
    for k in errs:
        v, f0 = np.array(errs[k]), np.array(first[k])
        b0, b1 = int((f0 > 1e-4).sum()), int((v > 1e-4).sum())
        good = np.median(v) < 1e-5 and v.max() < 5e-2 and f0.max() < 5e-2 and b0 <= max(1, (3 * len(f0)) // 100)
        ok &= good
        print(f"  {k:9s} | {np.median(f0):8.1e} {f0.max():8.1e} {b0:5d} of {len(f0):5d}    | {np.median(v):8.1e} {v.max():8.1e} {b1:5d} of {len(v):5d}  -> {'ok' if good else 'FAIL'}")
    print("  limits: median 1e-5; worst 5e-2; first columns: at most 3% over 1e-4 (later columns carry an earlier column's flip")
    print("  through the window's own state; emu_test's bit-identity check covers their arithmetic)")
    sys.exit(0 if ok else 1)

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--pf":
    # python3 -I make_tiny.py --pf OUT.gguf: the same model with a QSA budget of 128 cells, so prompts of up to 128 tokens
    # see every cell (the prompt kernels' dense attention is then the decode path's span; emu_test part 6)
    C["BUDGET"] = 128
    T, RAW, W, ng = build()
    write(sys.argv[2], T, RAW, ng)
    print(f"make_tiny: {sys.argv[2]} (QSA budget 128)")
    sys.exit(0)

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--q8x":
    # python3 -I make_tiny.py --q8x OUT.gguf: the same model with Q8_0 experts whose rows hold one nonzero number
    # (+-127 codes, a power-of-two scale): every product of them is then one rounding of the same real number however a
    # side splits its sums (the card's lanes, the CPU's 8-lane vectors), so experts in RAM can be checked bit for bit
    # against all on the card (emu_test part 5)
    T, RAW, W, ng = build(q8x=True)
    write(sys.argv[2], T, RAW, ng)
    print(f"make_tiny: {sys.argv[2]} (exact Q8_0 experts)")
    sys.exit(0)

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--mtp":
    # python3 -I make_tiny.py --mtp OUT.gguf: the same model with an MTP draft block (layer 8)
    T, RAW, W, ng = build(mtp=True)
    write(sys.argv[2], T, RAW, ng, mtp=True)
    print(f"make_tiny: {sys.argv[2]} (with an MTP block)")
    sys.exit(0)

if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    T, RAW, W, ng = build()
    path = os.path.join(out, "tiny.gguf")
    write(path, T, RAW, ng)
    steps = scenario(np.random.default_rng(17))
    with open(os.path.join(out, "scenario.txt"), "w") as f:
        for pos0, toks, undo, keep in steps: f.write(f"{pos0} {int(undo)} {keep} {' '.join(map(str, toks))}\n")
    for mode in ("model", "engine"):
        run_ref(W, ng, steps, mode == "engine").tofile(os.path.join(out, f"expect_{mode}.bin"))
    print(f"make_tiny: {path}, {len(steps)} steps, {sum(len(s[1]) for s in steps)} tokens")
    exe = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("TIERLM_LOGITS")
    if exe:
        # The model reference against tierlm's ggml path (CPU, 32-bit cache): the last token's logits of prompts. ggml
        # rounds products' inputs to 8 bits as well, so the bar is the spread that rounding alone makes here (the model
        # reference against the engine-shaped one, same prompt), with a floor of 3e-2.
        ok = True
        for n in (1, 5, 13, 22, 30):
            ids = [s[1][0] for s in steps[:n]]
            o = [None, None]
            for e in (0, 1):
                ref = Ref(W, ng, bool(e))
                for i, x in enumerate(ids): o[e] = ref.step(x, i)
            want = o[0]["logits"].astype(np.float64)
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
                print(f"numpy model vs tierlm-logits {' '.join(mode) or 'batch':6s} {n:2d} tokens: relative diff {d:.1e} (bar {bar:.1e}: 8-bit rounding spread {spread:.1e}), top {got.argmax()}/{want.argmax()} -> {'ok' if good else 'FAIL'}")
        sys.exit(0 if ok else 1)
