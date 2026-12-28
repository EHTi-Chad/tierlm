"""Correctness test for the Qwen3.5 / 3.6 / 3.8 hybrid architecture (GGUF archs "qwen35" and "qwen35moe") and its
predecessor Qwen3-Next / Qwen3-Coder-Next ("qwen3next"), with no real model.

Builds a tiny random Qwen3.5 in Hugging Face's own parameterisation, writes it to GGUF the way the converter
does (norm weights stored as 1 + w, A_log stored as -exp(A_log), linear-attention value heads reordered from
grouped to tiled order, plus a multi-token-prediction block that must be ignored), then compares tierlm with a
plain NumPy implementation of Hugging Face's Qwen3_5 forward pass (Gated DeltaNet + gated attention).
Variants: dense; MoE (Qwen3.6-35B-A3B style: routed experts plus a sigmoid-gated shared expert); MoE with the experts'
gate and up weights stored as one tensor, as newer conversions do; and Qwen3-Next, which is the same model math stored
differently: value heads left grouped by key head, beta and alpha in one tensor (per key head), and in older files
q, k, v and z in one tensor (per key head).

usage: python tests/tiny_qwen35.py build/tierlm-logits
"""
import os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinyrun import logits_of
import gguf

rng = np.random.default_rng(35)
# Sizes are tiny but shaped like the real models where GPU kernels care: the CUDA DeltaNet kernel needs a head
# size of 16, 32, 64 or 128, its convolution a channel count that's a multiple of 128, and flash attention a
# head size of at least 64. (Real Qwen3.8-27B: head size 128 everywhere.)
V, E, H, KV, HD, FF, CTX = 120, 64, 2, 1, 64, 48, 512
ROT = HD // 4                          # partial rotary factor 0.25
HK, HV, S, KC = 2, 4, 16, 4            # linear attention: key heads, value heads, head size, conv width
L, INTERVAL, NEXTN, EPS, BASE = 8, 4, 1, 1e-6, 10000.0
CD = 2 * HK * S + HV * S
R = HV // HK
r = lambda *s: (rng.standard_normal(s) * 0.2).astype(np.float32)
small = lambda n: (rng.standard_normal(n) * 0.1).astype(np.float32)    # HF zero-centred norm weights
recurrent = [(i + 1) % INTERVAL != 0 for i in range(L)]

# ---- Hugging Face parameterisation ----
NE, NU, FE, FS = 8, 2, 32, 48          # MoE: experts, experts per token, expert width, shared-expert width
mrng = np.random.default_rng(36)
m = lambda *s: (mrng.standard_normal(s) * 0.2).astype(np.float32)
P = {"embed": r(V, E), "norm": small(E), "lm_head": r(V, E)}
M = {i: {"router": m(NE, E), "eg": m(NE, FE, E), "eu": m(NE, FE, E), "ed": m(NE, E, FE),
         "sg": m(FS, E), "su": m(FS, E), "sd": m(E, FS), "sgate": m(1, E)} for i in range(L)}
for i in range(L):
    p = {"in_norm": small(E), "post_norm": small(E), "gate": r(FF, E), "up": r(FF, E), "down": r(E, FF)}
    if recurrent[i]:
        p.update({"qkv": r(CD, E), "z": r(HV * S, E), "b": r(HV, E), "a": r(HV, E), "conv": r(CD, KC),
                  "dt_bias": small(HV) + 0.5, "A_log": np.log(rng.uniform(0.5, 4, HV)).astype(np.float32),
                  "gnorm": (1 + small(S)).astype(np.float32), "out": r(E, HV * S)})
    else:
        p.update({"q": r(H * HD * 2, E), "k": r(KV * HD, E), "v": r(KV * HD, E), "o": r(E, H * HD),
                  "q_norm": small(HD), "k_norm": small(HD)})
    P[i] = p
# The MTP draft block (Hugging Face's mtp.*): a full-attention decoder layer, fed by fc([norm(embedding) ; norm(hidden)]),
# with its own final norm; it shares the model's output head. Stored in the file as layer L, with nextn.* tensors.
P[L] = {"in_norm": small(E), "post_norm": small(E), "gate": r(FF, E), "up": r(FF, E), "down": r(E, FF),
        "q": r(H * HD * 2, E), "k": r(KV * HD, E), "v": r(KV * HD, E), "o": r(E, H * HD), "q_norm": small(HD), "k_norm": small(HD),
        "fc": r(E, 2 * E), "enorm": small(E), "hnorm": small(E), "mnorm": small(E)}
M[L] = {"router": m(NE, E), "eg": m(NE, FE, E), "eu": m(NE, FE, E), "ed": m(NE, E, FE),
        "sg": m(FS, E), "su": m(FS, E), "sd": m(E, FS), "sgate": m(1, E)}

# ---- write the GGUF the way the converter does ----
def tiled(x, axis, head):              # value heads: grouped by key head [g0v0 g0v1 g1v0 g1v1] -> tiled [g0v0 g1v0 g0v1 g1v1]
    x = np.moveaxis(x, axis, 0)
    sh = x.shape
    x = x.reshape(HK, R, head, *sh[1:]).transpose(1, 0, 2, *range(3, len(sh) + 2)).reshape(sh)
    return np.ascontiguousarray(np.moveaxis(x, 0, axis))

def write_gguf(variant):
    T = {"token_embd.weight": P["embed"], "output_norm.weight": 1 + P["norm"], "output.weight": P["lm_head"]}
    for i in range(L + NEXTN):
        p, b = P[i], f"blk.{i}."
        rec = i < L and recurrent[i]
        T.update({b + "attn_norm.weight": 1 + p["in_norm"], b + "post_attention_norm.weight": 1 + p["post_norm"],
                  })
        if variant == "dense":
            T.update({b + "ffn_gate.weight": p["gate"], b + "ffn_up.weight": p["up"], b + "ffn_down.weight": p["down"]})
        else:
            q = M[i]
            T.update({b + "ffn_gate_inp.weight": q["router"], b + "ffn_down_exps.weight": q["ed"],
                      b + "ffn_gate_shexp.weight": q["sg"], b + "ffn_up_shexp.weight": q["su"],
                      b + "ffn_down_shexp.weight": q["sd"], b + "ffn_gate_inp_shexp.weight": q["sgate"][0]})
            if variant == "moe_fused":
                T[b + "ffn_gate_up_exps.weight"] = np.concatenate([q["eg"], q["eu"]], axis=1)   # gate rows, then up rows
            else:
                T.update({b + "ffn_gate_exps.weight": q["eg"], b + "ffn_up_exps.weight": q["eu"]})
        if rec and variant.startswith("next"):
            # Qwen3-Next: Hugging Face's grouped head order, kept as is
            qk = 2 * HK * S
            q_, k_, v_, z_ = p["qkv"][:HK * S], p["qkv"][HK * S:qk], p["qkv"][qk:], p["z"]
            ba = np.concatenate([np.concatenate([p["b"][g * R:(g + 1) * R], p["a"][g * R:(g + 1) * R]]) for g in range(HK)])
            T.update({b + "ssm_ba.weight": ba, b + "ssm_conv1d.weight": p["conv"], b + "ssm_dt.bias": p["dt_bias"],
                      b + "ssm_a": -np.exp(p["A_log"]), b + "ssm_norm.weight": p["gnorm"], b + "ssm_out.weight": p["out"]})
            if variant == "next_legacy":    # older files: in_proj_qkvz as Hugging Face stores it, [q k v z] per key head
                T[b + "ssm_in.weight"] = np.concatenate([np.concatenate([q_[g * S:(g + 1) * S], k_[g * S:(g + 1) * S],
                                                                         v_[g * R * S:(g + 1) * R * S], z_[g * R * S:(g + 1) * R * S]])
                                                         for g in range(HK)])
            else:
                T.update({b + "attn_qkv.weight": p["qkv"], b + "attn_gate.weight": z_})
        elif rec:
            qk = 2 * HK * S
            T.update({b + "attn_qkv.weight": np.concatenate([p["qkv"][:qk], tiled(p["qkv"][qk:], 0, S)]),
                      b + "attn_gate.weight": tiled(p["z"], 0, S),
                      b + "ssm_beta.weight": tiled(p["b"], 0, 1), b + "ssm_alpha.weight": tiled(p["a"], 0, 1),
                      b + "ssm_conv1d.weight": np.concatenate([p["conv"][:qk], tiled(p["conv"][qk:], 0, S)]),
                      b + "ssm_dt.bias": tiled(p["dt_bias"], 0, 1), b + "ssm_a": tiled(-np.exp(p["A_log"]), 0, 1),
                      b + "ssm_norm.weight": p["gnorm"], b + "ssm_out.weight": tiled(p["out"], 1, S)})
        else:
            T.update({b + "attn_q.weight": p["q"], b + "attn_k.weight": p["k"], b + "attn_v.weight": p["v"],
                      b + "attn_output.weight": p["o"], b + "attn_q_norm.weight": 1 + p["q_norm"],
                      b + "attn_k_norm.weight": 1 + p["k_norm"]})
    # the draft (MTP) block's own tensors; it only runs when speculative decoding loads it
    b, p = f"blk.{L}.", P[L]
    T.update({b + "nextn.eh_proj.weight": p["fc"], b + "nextn.enorm.weight": 1 + p["enorm"],
              b + "nextn.hnorm.weight": 1 + p["hnorm"], b + "nextn.shared_head_norm.weight": 1 + p["mnorm"]})

    arch = "qwen35" if variant == "dense" else "qwen3next" if variant.startswith("next") else "qwen35moe"
    path = os.path.join(tempfile.mkdtemp(), f"tiny-{variant}.gguf")
    w = gguf.GGUFWriter(path, arch)
    w.add_block_count(L + NEXTN); w.add_nextn_predict_layers(NEXTN)
    w.add_embedding_length(E); w.add_head_count(H); w.add_head_count_kv(KV); w.add_key_length(HD); w.add_value_length(HD)
    w.add_rope_dimension_count(ROT); w.add_rope_freq_base(BASE); w.add_layer_norm_rms_eps(EPS)
    w.add_feed_forward_length(FF); w.add_context_length(CTX)
    w.add_ssm_conv_kernel(KC); w.add_ssm_state_size(S); w.add_ssm_group_count(HK); w.add_ssm_time_step_rank(HV)
    w.add_ssm_inner_size(HV * S); w.add_full_attention_interval(INTERVAL)
    if variant != "dense":
        w.add_expert_count(NE); w.add_expert_used_count(NU); w.add_expert_feed_forward_length(FE)
        w.add_expert_shared_feed_forward_length(FS)
    for name, t in T.items(): w.add_tensor(name, np.ascontiguousarray(t, dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return path

# ---- NumPy reference: Hugging Face's Qwen3_5 text model ----
def rms(x, wt, eps=EPS): return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * wt
def norm1(x, wt): return rms(x, 1 + wt)                      # Qwen3_5RMSNorm: weight is zero-centred
def silu(x): return x / (1 + np.exp(-x))
def softplus(x): return np.log1p(np.exp(x))
def softmax(x): x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)
def l2n(x): return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)

def rope(x, pos):                                            # partial NeoX rotation of the first ROT dims
    inv = BASE ** (-np.arange(0, ROT, 2) / ROT)
    ang = pos[:, None] * inv[None, :]
    cos = np.concatenate([np.cos(ang)] * 2, -1)[:, None, :]; sin = np.concatenate([np.sin(ang)] * 2, -1)[:, None, :]
    xr, xp = x[..., :ROT], x[..., ROT:]
    rot = np.concatenate([-xr[..., ROT // 2:], xr[..., :ROT // 2]], -1)
    return np.concatenate([xr * cos + rot * sin, xp], -1)

def deltanet(p, h):
    Tn = h.shape[0]
    mixed = h @ p["qkv"].T                                   # [T, CD]
    pad = np.concatenate([np.zeros((KC - 1, CD)), mixed])
    conv = np.stack([(pad[t:t + KC] * p["conv"].T).sum(0) for t in range(Tn)])
    conv = silu(conv)
    q = conv[:, :HK * S].reshape(Tn, HK, S); k = conv[:, HK * S:2 * HK * S].reshape(Tn, HK, S)
    v = conv[:, 2 * HK * S:].reshape(Tn, HV, S)
    z = (h @ p["z"].T).reshape(Tn, HV, S)
    beta = 1 / (1 + np.exp(-(h @ p["b"].T)))
    g = -np.exp(p["A_log"]) * softplus(h @ p["a"].T + p["dt_bias"])
    q, k = np.repeat(q, R, axis=1), np.repeat(k, R, axis=1)  # repeat_interleave: value head j uses key head j // R
    q, k = l2n(q) / np.sqrt(S), l2n(k)
    st = np.zeros((HV, S, S))
    out = np.zeros((Tn, HV, S))
    for t in range(Tn):
        st = st * np.exp(g[t])[:, None, None]
        kv_mem = (st * k[t][:, :, None]).sum(1)
        delta = (v[t] - kv_mem) * beta[t][:, None]
        st = st + k[t][:, :, None] * delta[:, None, :]
        out[t] = (st * q[t][:, :, None]).sum(1)
    out = rms(out, p["gnorm"]) * silu(z)
    return out.reshape(Tn, HV * S) @ p["out"].T

def attention(p, h, pos):
    Tn = h.shape[0]
    qg = (h @ p["q"].T).reshape(Tn, H, 2 * HD)
    q, gate = qg[..., :HD], qg[..., HD:].reshape(Tn, H * HD)
    q = norm1(q, p["q_norm"])
    k = norm1((h @ p["k"].T).reshape(Tn, KV, HD), p["k_norm"])
    v = (h @ p["v"].T).reshape(Tn, KV, HD)
    q, k = rope(q, pos), rope(k, pos)
    k, v = np.repeat(k, H // KV, axis=1), np.repeat(v, H // KV, axis=1)
    att = softmax(np.einsum("qhd,khd->hqk", q, k) / np.sqrt(HD) + np.triu(np.full((Tn, Tn), -np.inf), 1))
    o = np.einsum("hqk,khd->qhd", att, v).reshape(Tn, H * HD)
    return (o * (1 / (1 + np.exp(-gate)))) @ p["o"].T

def moe(i, h):
    q = M[i]
    probs = softmax(h @ q["router"].T)                       # [T, NE]
    out = np.zeros_like(h)
    for t in range(h.shape[0]):
        top = np.argsort(-probs[t], kind="stable")[:NU]
        wts = probs[t, top] / probs[t, top].sum()            # norm_topk_prob
        for e, wt in zip(top, wts):
            out[t] += wt * ((silu(h[t] @ q["eg"][e].T) * (h[t] @ q["eu"][e].T)) @ q["ed"][e].T)
    shared = (silu(h @ q["sg"].T) * (h @ q["su"].T)) @ q["sd"].T
    return out + shared * (1 / (1 + np.exp(-(h @ q["sgate"].T))))

def ffn(i, h, variant):
    p = P[i]
    return (silu(h @ p["gate"].T) * (h @ p["up"].T)) @ p["down"].T if variant == "dense" else moe(i, h)

def hidden_states(ids, variant):                            # final-norm hidden state of every position
    x = P["embed"][ids].astype(np.float64); pos = np.arange(len(ids), dtype=np.float64)
    for i in range(L):
        p = P[i]
        h = norm1(x, p["in_norm"])
        x = x + (deltanet(p, h) if recurrent[i] else attention(p, h, pos))
        x = x + ffn(i, norm1(x, p["post_norm"]), variant)
    return norm1(x, P["norm"])

def reference(ids, variant):
    return hidden_states(ids, variant)[-1] @ P["lm_head"].T

def mtp_reference(ids, variant):
    # Hugging Face's MTP: at position t, fc(cat(norm(embed(x_t)), norm(h_{t-1}))) -> decoder layer -> norm -> lm_head,
    # predicting x_{t+1}. Position 0 has no earlier hidden state: zeros.
    H = hidden_states(ids, variant)
    hprev = np.concatenate([np.zeros((1, E)), H[:-1]])
    p = P[L]; pos = np.arange(len(ids), dtype=np.float64)
    x = np.concatenate([norm1(P["embed"][ids].astype(np.float64), p["enorm"]), norm1(hprev, p["hnorm"])], -1) @ p["fc"].T
    x = x + attention(p, norm1(x, p["in_norm"]), pos)
    x = x + ffn(L, norm1(x, p["post_norm"]), variant)
    return norm1(x, p["mnorm"])[-1] @ P["lm_head"].T


# Two passes:
#   exact   on the CPU with an f32 KV cache: the math itself, which must match the reference to ~1e-5.
#           (With a stand-in RPC GPU for split tests, on that device: it computes exactly too.)
#   kv 8-bit  the KV cache stored at 8 bits (q8_0): close to exact.
#   normal  the usual settings on the default device (a GPU if there is one): f16 KV cache, and GPU kernels that
#           round (flash attention in f16, TF32 tensor cores for small batches on RTX 30-series and newer), so
#           differences up to a few % of the logit range are expected; the top token must still match. Real bugs
#           show up as errors of 100% or more.
def PASSES(extra):
    exact_env = {"TIERLM_KV_F32": "1", **extra}
    if not os.environ.get("TIERLM_RPC") and "TIERLM_DEVICE" not in os.environ:
        exact_env["TIERLM_DEVICE"] = "cpu"
    passes = [("exact", exact_env, 1e-4, True), ("normal", dict(extra), 6e-2, True)]
    if not extra:
        # 8-bit KV cache: about 1% from exact. On these tiny random models the top two tokens are often nearly tied,
        # so only the size of the difference is checked.
        passes.append(("kv 8-bit", {"TIERLM_KV_TYPE": "q8_0", "TIERLM_DEVICE": os.environ.get("TIERLM_DEVICE", "cpu")}, 6e-2, False))
        # 5-bit: coarser (measured on these models: see the printed worst difference); a wrong cache layout would be 100%+
        passes.append(("kv 5-bit", {"TIERLM_KV_TYPE": "q5_0", "TIERLM_DEVICE": os.environ.get("TIERLM_DEVICE", "cpu")}, 3e-1, False))
    return passes
long_ids = list(np.random.default_rng(7).integers(0, V, 300))   # > 256: the running memory must carry across batches
# With TIERLM_RPC set (a tierlm-rpc-server standing in for a GPU), each variant also runs split between that
# "GPU" and the CPU, in both split modes, at several VRAM budgets (fractions of the file size).
SPLITS = [(mode, f) for mode in ("layers", "experts") for f in (0.0, 0.15, 0.4, 0.7, 2.0)] if os.environ.get("TIERLM_RPC") else [None]
ok = True
NAMES = {"dense": "qwen35", "moe": "qwen35moe", "moe_fused": "qwen35moe fused", "next": "qwen3next", "next_legacy": "qwen3next old"}
for variant in NAMES:
    path = write_gguf(variant)
    name = NAMES[variant]
    for split in SPLITS:
        split_env = {} if split is None else {"TIERLM_SPLIT": split[0], "TIERLM_VRAM_BYTES": str(int(os.path.getsize(path) * split[1]))}
        tag = "" if split is None else f" {split[0]}@{split[1]:.2f}"
        for label, env, tol, need_top in PASSES(split_env):
            worst_mode = {}
            all_top = True
            for mode in ([], ["--step"], ["snapshot"]):   # snapshot: saved half way, restored after another conversation
                worst = 0.0
                for ids in ([5], [1, 2, 3], [7, 42, 99, 0, 13, 13, 64, 8, 21, 55], long_ids):
                    want = reference(np.array(ids), variant)
                    run = subprocess.run([sys.argv[1], path, *[m for m in mode if m != "snapshot"], *map(str, ids)], capture_output=True, text=True,
                                         encoding="utf-8", errors="replace", env={**os.environ, **env, **({"TIERLM_SNAPSHOT": "1"} if mode == ["snapshot"] else {})})
                    if run.returncode != 0:
                        sys.exit(f"tierlm-logits failed: {run.stderr.strip()}")
                    got = logits_of(run)
                    err = float(np.abs(got - want).max() / np.abs(want).max())
                    if os.environ.get("TIERLM_VERBOSE"):
                        print(f"   {'step ' if mode else 'whole'} {len(ids):3d} tokens: {err:.1e}")
                    worst = max(worst, err)
                    all_top &= bool(got.argmax() == want.argmax())
                worst_mode["one token at a time" if mode == ["--step"] else "saved and restored" if mode else "whole prompt"] = worst
            # Several conversations at once (--parallel 3), each with its own running memory: each must match on its own.
            worst = 0.0
            for ids in ([7, 42, 99, 0, 13, 13, 64, 8, 21, 55], long_ids):
                run = subprocess.run([sys.argv[1], path, "--parallel", "3", *map(str, ids)], capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", env={**os.environ, **env})
                if run.returncode != 0:
                    sys.exit(f"tierlm-logits --parallel failed: {run.stderr.strip()}")
                got = logits_of(run, rows=3)
                n = len(ids)
                for sq in range(3):
                    want = reference(np.array([ids[(i + 3 * sq) % n] for i in range(max(1, n - sq))]), variant)
                    worst = max(worst, float(np.abs(got[sq] - want).max() / np.abs(want).max()))
                    all_top &= bool(got[sq].argmax() == want.argmax())
            worst_mode["3 at once"] = worst
            worst = max(worst_mode.values())
            passed = worst < tol and (all_top or not need_top)
            ok &= passed
            detail = ", ".join(f"{k} {v:.1e}" for k, v in worst_mode.items())
            print(f"{name + tag:16s}{label:7s}: worst relative diff {worst:.1e} (limit {tol:.0e}; {detail}), top token matches: {all_top}  ->  {'ok' if passed else 'FAIL'}")
        if split is None or split[1] in (0.0, 0.4):
            # The MTP draft block, all at once and one position at a time (exact settings).
            env = PASSES(split_env)[0][1]
            worst = 0.0
            for mode in (["--mtp"], ["--mtp-step"]):
                for ids in ([5], [1, 2, 3], [7, 42, 99, 0, 13, 13, 64, 8, 21, 55], long_ids):
                    want = mtp_reference(np.array(ids), variant)
                    run = subprocess.run([sys.argv[1], path, *[m for m in mode if m != "snapshot"], *map(str, ids)], capture_output=True, text=True,
                                         encoding="utf-8", errors="replace", env={**os.environ, **env, **({"TIERLM_SNAPSHOT": "1"} if mode == ["snapshot"] else {})})
                    if run.returncode != 0:
                        sys.exit(f"tierlm-logits failed: {run.stderr.strip()}")
                    got = logits_of(run)
                    worst = max(worst, float(np.abs(got - want).max() / np.abs(want).max()))
            passed = worst < 1e-4
            ok &= passed
            print(f"{name + tag:16s}{'MTP':7s}: worst relative diff {worst:.1e} (limit 1e-04)  ->  {'ok' if passed else 'FAIL'}")
            # Speculative decoding: greedy output must not change, with the real draft block (poor guesses on random
            # weights) and with scripted guesses that are partly wrong (every 3rd or 5th), exercising undo at every depth.
            def gen(mode, extra=None):
                run = subprocess.run([sys.argv[1], path, mode, "80", "5", "9", "13"], capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", env={**os.environ, **env, **(extra or {})})
                if run.returncode != 0:
                    sys.exit(f"tierlm-logits failed: {run.stderr.strip()}")
                # (the speculation summary only: a GPU build adds ggml_cuda_init lines to stderr)
                return run.stdout.split(), next((l for l in run.stderr.splitlines() if l.startswith("steps ")), "")
            plain, _ = gen("--gen")
            checks = [gen("--gen-spec")] + [gen("--gen-spec", {"TIERLM_DRAFT_SCRIPT": ",".join(plain), "TIERLM_DRAFT_CORRUPT": k})
                                            for k in ("3", "5")]
            # Long guesses, as prompt lookup makes: 8 at a time, wrong at different depths; and the lookup guesser itself.
            checks += [gen("--gen-spec", {"TIERLM_DRAFT_N": "8", "TIERLM_DRAFT_SCRIPT": ",".join(plain), "TIERLM_DRAFT_CORRUPT": k})
                       for k in ("2", "7", "9")]
            checks += [gen("--gen-spec", {"TIERLM_LOOKUP": "8"})]
            same = all(c[0] == plain for c in checks)
            ok &= same
            print(f"{name + tag:16s}{'spec':7s}: greedy output with speculation {'identical' if same else 'DIFFERENT'} "
                  f"({'; '.join(c[1] for c in checks)})  ->  {'ok' if same else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
