"""Correctness test for Mistral's NemoChonk (Mistral 5 Nano, GGUF arch "nemochonk"), with no real model.

A NemoChonk block is a mixer and, in most blocks, a feed-forward part, around a residual kept as 3 streams:
  wide residual  the stream is 3 copies; each part reads a weighted mix of them (then an RMS norm) and writes its
                 output back to each with its own weight, each stream keeping a share of what it had
  GDP            gated linear attention: a running state per head updated by 3 delta-rule steps a token (each with
                 its own key, value and strength), decayed once a token, read with the query after the last step
  sparse MQA     attention with one key/value head and no positions over at most top_k earlier tokens, picked by
                 an indexer (a few small heads scoring each earlier token)
  latent MoE     experts working in a narrow latent width on a second read of the streams taken at the start of
                 the block, plus a shared expert on the read after the mixer
  dense FFN      in the first and last blocks: one wide feed-forward part, no experts
All feed-forward parts use relu(16 tanh(x / 16))^2 and no gate.

This builds a tiny random model with each kind of block, writes it to GGUF with the names and layouts of Unsloth's
files (as llama.cpp's converter writes them: the stream weights already put through their sigmoids, the stream
retention as a diagonal 3x3 matrix, A as -exp(A_log), and each GDP key, value and strength laid out update by
update), and compares tierlm with a plain NumPy transcription of Mistral's reference code (github.com/mistral/
Mistral5-NemoChonk-Preview, vllm/models/mistral/mistral_large5/nvidia: model.py, wide_residual.py, gdp.py,
sparse_mqa.py, indexer.py, moe.py, mlp.py).

usage: python tests/tiny_nemochonk.py build/tierlm-logits
       python tests/tiny_nemochonk.py --write out.gguf      (just writes the file)
       python tests/tiny_nemochonk.py --selftest            (checks the reference's own pieces; no tierlm)
"""
import os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinyrun import logits_of
import gguf

rng = np.random.default_rng(55)
V, E, CTX, EPS, LN_EPS = 96, 32, 512, 1e-5, 1e-6
NS, MAX_FORGET, CLAMP = 3, 0.5, 16.0         # streams; retention's max forget; the activation's tanh clamp
# GDP: heads (query/key heads = value heads), key size, value size, updates a token, convolution width
GH, GK, GV, NH, KC = 2, 16, 4, 3, 4   # (key size 16: the smallest the CUDA delta-net kernel has)
GQ, GKD, GVD = GH * GK, GH * NH * GK, GH * NH * GV    # q, k, v widths
GO = GH * GV                                         # the output width (before attn_output)
# sparse MQA: query heads, head size (one key/value head); indexer: heads, head size, how many tokens it keeps
H, HD, IH, ID, TOPK = 4, 8, 16, 8, 5   # (16 indexer heads: with few, a score is often exactly 0 for
#   several tokens, and which of the tied ones top_k keeps is up to the implementation; GAPS reports the closest call)
# latent MoE: experts, used, latent width, expert width, shared width, routed scale; dense FFN width
NE, NU, LAT, FE, FS, RSCALE, FD = 6, 2, 16, 12, 20, 3.16, 24
BLOCKS = ["M-", "M", "*E", "ME", "M", "*E", "ME", "M-"]
L = len(BLOCKS)
r = lambda *s: (rng.standard_normal(s) * 0.2).astype(np.float32)
nw = lambda n: (1 + rng.standard_normal(n) * 0.1).astype(np.float32)
logit = lambda *s: (rng.standard_normal(s) * 1.0).astype(np.float32)

P = {"embed": r(V, E), "head_read": logit(NS), "norm": nw(E), "head": r(V, E)}
for i, b in enumerate(BLOCKS):
    p = {"attn_read": logit(NS), "attn_write": logit(NS), "attn_ret": logit(NS), "attn_norm": nw(E)}
    if b[0] == "M":
        # (the reference's layout: k [heads, updates, dim], v likewise, beta [heads, updates])
        p.update({"q": r(GQ, E), "k": r(GKD, E), "v": r(GVD, E), "gate": r(GO, E),
                  "conv": r(GQ + GKD + GVD, KC) * 2, "decay": r(GH, E), "beta": r(GH * NH, E),
                  "A_log": np.log(rng.uniform(0.5, 4, GH)).astype(np.float32), "dt_bias": r(GH) + 0.5,
                  "o_norm": nw(GV), "out": r(E, GO)})
    else:
        p.update({"q": r(H * HD, E), "k": r(HD, E), "v": r(HD, E), "out": r(E, H * HD),
                  "iq_norm_w": nw(E), "iq_norm_b": r(E), "iq": r(IH * ID, E), "ik": r(ID, E),
                  "ik_norm_w": nw(ID), "ik_norm_b": r(ID), "iw": r(IH, E)})
    if len(b) > 1:
        p.update({"ffn_read": logit(NS), "ffn_write": logit(NS), "ffn_ret": logit(NS), "ffn_norm": nw(E)})
    if b.endswith("-"):
        p.update({"up": r(FD, E), "down": r(E, FD)})
    elif b.endswith("E"):
        p.update({"moe_read": logit(NS), "short_norm": nw(E), "router": r(NE, E), "rbias": r(NE) * 0.5,
                  "lat_down": r(LAT, E), "eu": r(NE, FE, LAT), "ed": r(NE, LAT, FE), "routed_norm": nw(LAT),
                  "lat_up": r(E, LAT), "su": r(FS, E), "sd": r(E, FS)})
    P[i] = p

# The MTP draft block (mtp.py): one stream; the embedding and the model's last normed hidden state, each normed, joined
# and projected (eagle_linear); sparse MQA with its indexer; latent experts on the block's input (shortcut) and a shared
# expert after the attention; a final norm; the model's output head.
P["mtp"] = {"enorm": nw(E), "hnorm": nw(E), "eh": r(E, 2 * E), "attn_norm": nw(E), "ffn_norm": nw(E), "head_norm": nw(E),
            "q": r(H * HD, E), "k": r(HD, E), "v": r(HD, E), "out": r(E, H * HD),
            "iq_norm_w": nw(E), "iq_norm_b": r(E), "iq": r(IH * ID, E), "ik": r(ID, E), "ik_norm_w": nw(ID), "ik_norm_b": r(ID), "iw": r(IH, E),
            "short_norm": nw(E), "router": r(NE, E), "rbias": r(NE) * 0.5, "lat_down": r(LAT, E), "eu": r(NE, FE, LAT),
            "ed": r(NE, LAT, FE), "routed_norm": nw(LAT), "lat_up": r(E, LAT), "su": r(FS, E), "sd": r(E, FS)}

sigmoid = lambda x: 1 / (1 + np.exp(-x))

# ---- writing the file as the converter does ----
def by_update(w, heads, dim):            # [heads, updates, dim] rows -> [updates, heads, dim] (conversion/nemochonk.py)
    return w.reshape(heads, NH, dim, -1).transpose(1, 0, 2, 3).reshape(w.shape)

def write_gguf(path=None, tok=None):        # tok: a real file's tokenizer.* settings (the vocabulary's size then V)
    T = {"token_embd.weight": P["embed"], "hc_head_read.weight": sigmoid(P["head_read"]),
         "output_norm.weight": P["norm"], "output.weight": P["head"]}
    for i, b in enumerate(BLOCKS):
        p, n = P[i], f"blk.{i}."
        T.update({n + "hc_attn_read.weight": sigmoid(p["attn_read"]), n + "hc_attn_write.weight": 2 * sigmoid(p["attn_write"]),
                  n + "hc_attn_mix.weight": np.diag(1 - MAX_FORGET * sigmoid(-p["attn_ret"])), n + "attn_norm.weight": p["attn_norm"]})
        if b[0] == "M":
            k, v = by_update(p["k"], GH, GK), by_update(p["v"], GH, GV)
            beta = by_update(p["beta"], GH, 1)
            conv = np.concatenate([p["conv"][:GQ], by_update(p["conv"][GQ:GQ + GKD], GH, GK), by_update(p["conv"][GQ + GKD:], GH, GV)])
            T.update({n + "attn_q.weight": p["q"], n + "attn_k.weight": k, n + "attn_v.weight": v, n + "attn_gate.weight": p["gate"],
                      n + "ssm_conv1d.weight": conv, n + "ssm_alpha.weight": p["decay"], n + "ssm_beta.weight": beta,
                      n + "ssm_a.weight": -np.exp(p["A_log"]), n + "ssm_dt.bias": p["dt_bias"],
                      n + "ssm_norm.weight": np.tile(p["o_norm"], GH), n + "attn_output.weight": p["out"]})
        else:
            T.update({n + "attn_q.weight": p["q"], n + "attn_k.weight": p["k"], n + "attn_v.weight": p["v"], n + "attn_output.weight": p["out"],
                      n + "indexer.q_norm.weight": p["iq_norm_w"], n + "indexer.q_norm.bias": p["iq_norm_b"],
                      n + "indexer.attn_q_b.weight": p["iq"], n + "indexer.attn_k.weight": p["ik"],
                      n + "indexer.k_norm.weight": p["ik_norm_w"], n + "indexer.k_norm.bias": p["ik_norm_b"],
                      n + "indexer.proj.weight": p["iw"]})
        if len(b) > 1:
            T.update({n + "hc_ffn_read.weight": sigmoid(p["ffn_read"]), n + "hc_ffn_write.weight": 2 * sigmoid(p["ffn_write"]),
                      n + "hc_ffn_mix.weight": np.diag(1 - MAX_FORGET * sigmoid(-p["ffn_ret"])), n + "ffn_norm.weight": p["ffn_norm"]})
        if b.endswith("-"):
            T.update({n + "ffn_up.weight": p["up"], n + "ffn_down.weight": p["down"]})
        elif b.endswith("E"):
            T.update({n + "hc_moe_read.weight": sigmoid(p["moe_read"]), n + "ffn_pre_exp_norm.weight": p["short_norm"],
                      n + "ffn_gate_inp.weight": p["router"], n + "exp_probs_b.bias": p["rbias"],
                      n + "ffn_latent_down.weight": p["lat_down"], n + "ffn_up_exps.weight": p["eu"], n + "ffn_down_exps.weight": p["ed"],
                      n + "ffn_routed_norm.weight": p["routed_norm"], n + "ffn_latent_up.weight": p["lat_up"],
                      n + "ffn_up_shexp.weight": p["su"], n + "ffn_down_shexp.weight": p["sd"]})
    path = path or os.path.join(tempfile.mkdtemp(), "tiny-nemochonk.gguf")
    arch = "nemochonk"
    w = gguf.GGUFWriter(path, arch)
    per = lambda f: [int(f(i, b)) for i, b in enumerate(BLOCKS)]
    w.add_block_count(L); w.add_context_length(CTX); w.add_embedding_length(E); w.add_vocab_size(V)
    w.add_array(f"{arch}.feed_forward_length", per(lambda i, b: FD if b.endswith("-") else 0))
    w.add_head_count(H); w.add_array(f"{arch}.attention.head_count_kv", per(lambda i, b: 1 if b[0] == "*" else 0))
    w.add_rope_freq_base(10000.0); w.add_layer_norm_rms_eps(EPS)
    w.add_key_length(HD); w.add_value_length(HD)
    w.add_expert_count(NE); w.add_expert_used_count(NU); w.add_expert_shared_count(1)
    w.add_array(f"{arch}.expert_feed_forward_length", per(lambda i, b: FE if b.endswith("E") else 0))
    w.add_expert_weights_scale(RSCALE); w.add_expert_weights_norm(True); w.add_uint32(f"{arch}.expert_gating_func", 2)
    w.add_uint32(f"{arch}.moe_latent_size", LAT)
    w.add_uint32(f"{arch}.attention.indexer.head_count", IH); w.add_uint32(f"{arch}.attention.indexer.key_length", ID)
    w.add_uint32(f"{arch}.attention.indexer.top_k", TOPK); w.add_layer_norm_eps(LN_EPS)
    w.add_ssm_conv_kernel(KC); w.add_ssm_group_count(GH); w.add_ssm_state_size(GK); w.add_ssm_time_step_rank(GH)
    w.add_ssm_inner_size(GH * GV); w.add_string(f"{arch}.router_bias_space", "score")
    w.add_uint32(f"{arch}.hyper_connection.count", NS)
    if tok is None:
        w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("default")
        w.add_token_list([f"t{i}" for i in range(V)]); w.add_token_types([1] * V); w.add_token_merges(["t 0", "t 1"])
        w.add_bos_token_id(1); w.add_eos_token_id(2)
    else:
        w.add_tokenizer_model(tok["tokenizer.ggml.model"]); w.add_tokenizer_pre(tok["tokenizer.ggml.pre"])
        w.add_token_list(tok["tokenizer.ggml.tokens"]); w.add_token_types(tok["tokenizer.ggml.token_type"])
        w.add_token_merges(tok["tokenizer.ggml.merges"])
        for k, f in (("bos", w.add_bos_token_id), ("eos", w.add_eos_token_id), ("unknown", w.add_unk_token_id), ("padding", w.add_pad_token_id)):
            if f"tokenizer.ggml.{k}_token_id" in tok: f(tok[f"tokenizer.ggml.{k}_token_id"])
        w.add_add_bos_token(bool(tok.get("tokenizer.ggml.add_bos_token", False)))
        w.add_chat_template(tok["tokenizer.chat_template"])
        n = len(tok["tokenizer.ggml.tokens"])
        T["token_embd.weight"] = np.random.default_rng(3).standard_normal((n, E)).astype(np.float32) * 0.2
        T["output.weight"] = np.random.default_rng(4).standard_normal((n, E)).astype(np.float32) * 0.2
    for name, t in T.items(): w.add_tensor(name, np.ascontiguousarray(t, dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return path

def write_mtp(main_path):              # "mtp-<model>.gguf" beside the model, as Unsloth's: block L only, nextn_predict_layers 1
    p, n = P["mtp"], f"blk.{L}."
    T = {"token_embd.weight": P["embed"], "output.weight": P["head"],
         n + "nextn.eh_proj.weight": p["eh"], n + "nextn.enorm.weight": p["enorm"], n + "nextn.hnorm.weight": p["hnorm"],
         n + "nextn.shared_head_norm.weight": p["head_norm"], n + "attn_norm.weight": p["attn_norm"], n + "ffn_norm.weight": p["ffn_norm"],
         n + "attn_q.weight": p["q"], n + "attn_k.weight": p["k"], n + "attn_v.weight": p["v"], n + "attn_output.weight": p["out"],
         n + "indexer.q_norm.weight": p["iq_norm_w"], n + "indexer.q_norm.bias": p["iq_norm_b"], n + "indexer.attn_q_b.weight": p["iq"],
         n + "indexer.attn_k.weight": p["ik"], n + "indexer.k_norm.weight": p["ik_norm_w"], n + "indexer.k_norm.bias": p["ik_norm_b"],
         n + "indexer.proj.weight": p["iw"], n + "ffn_pre_exp_norm.weight": p["short_norm"], n + "ffn_gate_inp.weight": p["router"],
         n + "exp_probs_b.bias": p["rbias"], n + "ffn_latent_down.weight": p["lat_down"], n + "ffn_up_exps.weight": p["eu"],
         n + "ffn_down_exps.weight": p["ed"], n + "ffn_routed_norm.weight": p["routed_norm"], n + "ffn_latent_up.weight": p["lat_up"],
         n + "ffn_up_shexp.weight": p["su"], n + "ffn_down_shexp.weight": p["sd"]}
    path = os.path.join(os.path.dirname(main_path), "mtp-" + os.path.basename(main_path))
    arch = "nemochonk"
    w = gguf.GGUFWriter(path, arch)
    w.add_block_count(L + 1); w.add_context_length(CTX); w.add_embedding_length(E); w.add_vocab_size(V)
    w.add_uint32(f"{arch}.nextn_predict_layers", 1)
    w.add_head_count(H); w.add_array(f"{arch}.attention.head_count_kv", [0] * L + [1])
    w.add_key_length(HD); w.add_value_length(HD); w.add_layer_norm_rms_eps(EPS); w.add_layer_norm_eps(LN_EPS)
    w.add_expert_count(NE); w.add_expert_used_count(NU); w.add_expert_shared_count(1)
    w.add_array(f"{arch}.expert_feed_forward_length", [0] * L + [FE])
    w.add_uint32(f"{arch}.attention.indexer.head_count", IH); w.add_uint32(f"{arch}.attention.indexer.key_length", ID)
    w.add_uint32(f"{arch}.attention.indexer.top_k", TOPK)
    for name, t in T.items(): w.add_tensor(name, np.ascontiguousarray(t, dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return path

# ---- NumPy reference (Mistral's code, in float64, one token after another where it loops) ----
def rms(x, wt, eps=EPS): return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * wt
def layer_norm(x, wt, bias, eps=LN_EPS):
    mu = x.mean(-1, keepdims=True); var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * wt + bias
def silu(x): return x / (1 + np.exp(-x))
def softplus(x): return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)
def relu2c(x): return np.maximum(CLAMP * np.tanh(x / CLAMP), 0) ** 2          # mlp.py / moe.py clamped_relu2
def l2n(x): return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)          # FLA's use_qk_l2norm_in_kernel

def wide_read(streams, read_logit, norm):          # wide_residual.py: sum_s sigmoid(read_s) x_s, then RMSNorm
    return rms(np.einsum("s,stE->tE", sigmoid(read_logit), streams), norm)

def wide_write(streams, update, write_logit, ret_logit):
    keep = 1 - MAX_FORGET * sigmoid(-ret_logit)
    return streams * keep[:, None, None] + 2 * sigmoid(write_logit)[:, None, None] * update[None]

def gdp(p, u):                                     # gdp.py: conv + silu, decay, 3 delta-rule updates, read, gated norm
    T_ = u.shape[0]
    mixed = u @ np.concatenate([p["q"], p["k"], p["v"]]).T
    pad = np.concatenate([np.zeros((KC - 1, mixed.shape[1])), mixed])
    mixed = silu(np.stack([(pad[t:t + KC] * p["conv"].T).sum(0) for t in range(T_)]))
    q = mixed[:, :GQ].reshape(T_, GH, GK)
    k = mixed[:, GQ:GQ + GKD].reshape(T_, GH, NH, GK)
    v = mixed[:, GQ + GKD:].reshape(T_, GH, NH, GV)
    g = -np.exp(p["A_log"].astype(np.float64)) * softplus(u @ p["decay"].T + p["dt_bias"])   # [T, GH] log decays
    beta = sigmoid(u @ p["beta"].T).reshape(T_, GH, NH)
    S = np.zeros((GH, GV, GK))
    out = np.zeros((T_, GH, GV))
    for t in range(T_):
        for h in range(GH):
            S[h] *= np.exp(g[t, h])
            for j in range(NH):
                kk = l2n(k[t, h, j])
                S[h] += beta[t, h, j] * np.outer(v[t, h, j] - S[h] @ kk, kk)
            out[t, h] = S[h] @ (l2n(q[t, h]) * GK ** -0.5)
    gate = (u @ p["gate"].T).reshape(T_, GH, GV)
    y = rms(out * silu(gate), p["o_norm"])         # RMSNormGated, group = one head, norm_before_gate=False
    return y.reshape(T_, GO) @ p["out"].T

PICKED = {}                                        # the last reference() run: block -> each token's kept positions
GAPS = []                                          # its indexer's margins: the last kept score minus the next one
def sparse_mqa(p, u, i=-1):                        # sparse_mqa.py + indexer.py, NoPE
    T_ = u.shape[0]
    q = (u @ p["q"].T).reshape(T_, H, HD); k = u @ p["k"].T; v = u @ p["v"].T
    iq = (layer_norm(u, p["iq_norm_w"], p["iq_norm_b"]) @ p["iq"].T).reshape(T_, IH, ID)
    ik = layer_norm(u @ p["ik"].T, p["ik_norm_w"], p["ik_norm_b"])
    iw = (u @ p["iw"].T) * (ID ** -0.5 * IH ** -0.5)
    out = np.zeros((T_, H, HD))
    for t in range(T_):
        score = (iw[t][:, None] * np.maximum(iq[t] @ ik[:t + 1].T, 0)).sum(0)      # [t+1]
        order = np.argsort(-score, kind="stable")
        if len(order) > TOPK: GAPS.append(float(score[order[TOPK - 1]] - score[order[TOPK]]))
        keep = np.sort(order[:TOPK])
        PICKED.setdefault(i, []).append(keep.tolist())
        for h in range(H):
            s = k[keep] @ q[t, h] * HD ** -0.5
            s = np.exp(s - s.max()); s /= s.sum()
            out[t, h] = s @ v[keep]
    return out.reshape(T_, H * HD) @ p["out"].T

PICKS = {}
def latent_moe(p, short_normed, i=-1):             # moe.py: router and down projection on the shortcut read
    probs = sigmoid(short_normed @ p["router"].T)
    lat = short_normed @ p["lat_down"].T
    routed = np.zeros((short_normed.shape[0], LAT))
    for t in range(short_normed.shape[0]):
        top = np.argsort(-(probs[t] + p["rbias"]), kind="stable")[:NU]   # chosen with the bias, weighted without it
        PICKS.setdefault(i, []).append([int(e) for e in top])
        wt = probs[t, top]; wt = wt / wt.sum() * RSCALE
        for e, we in zip(top, wt):
            routed[t] += we * (relu2c(lat[t] @ p["eu"][e].T) @ p["ed"][e].T)
    return rms(routed, p["routed_norm"]) @ p["lat_up"].T

def reference(ids, hidden=False):
    PICKS.clear(); PICKED.clear(); GAPS.clear()
    x = P["embed"][ids].astype(np.float64)
    streams = np.stack([x] * NS)                   # model.py: the embedding repeated into each stream
    for i, b in enumerate(BLOCKS):
        p = P[i]
        mixer_in = wide_read(streams, p["attn_read"], p["attn_norm"])
        short = wide_read(streams, p["moe_read"], p["short_norm"]) if b.endswith("E") else None   # at the block's start
        mix_out = gdp(p, mixer_in) if b[0] == "M" else sparse_mqa(p, mixer_in, i)
        streams = wide_write(streams, mix_out, p["attn_write"], p["attn_ret"])
        if len(b) > 1:
            ffn_in = wide_read(streams, p["ffn_read"], p["ffn_norm"])
            if b.endswith("-"):
                upd = relu2c(ffn_in @ p["up"].T) @ p["down"].T
            else:
                upd = latent_moe(p, short, i) + relu2c(ffn_in @ p["su"].T) @ p["sd"].T
            streams = wide_write(streams, upd, p["ffn_write"], p["ffn_ret"])
    h = wide_read(streams, P["head_read"], P["norm"])
    return (h[-1] @ P["head"].T, h) if hidden else h[-1] @ P["head"].T

def mtp_reference(ids):              # the draft block at every position t: the token at t, the model's state at t - 1 (0 at t = 0)
    _, Hs = reference(ids, hidden=True)
    p = P["mtp"]
    hin = np.concatenate([np.zeros((1, E)), Hs[:-1]])
    x = np.concatenate([rms(P["embed"][ids].astype(np.float64), p["enorm"]), rms(hin, p["hnorm"])], axis=1) @ p["eh"].T
    sh = rms(x, p["short_norm"])
    x = x + sparse_mqa(p, rms(x, p["attn_norm"]))
    fh = rms(x, p["ffn_norm"])
    x = x + latent_moe(p, sh) + relu2c(fh @ p["su"].T) @ p["sd"].T
    return rms(x, p["head_norm"])[-1] @ P["head"].T

def selftest():
    # the converted file reproduces the reference's own weights where it changed their layout
    p = P[0]
    k2 = by_update(p["k"], GH, GK).reshape(NH, GH, GK, E)
    assert np.array_equal(k2[1, 0], p["k"].reshape(GH, NH, GK, E)[0, 1])
    # with TOPK >= the prompt, sparse attention is plain causal attention: every earlier token kept
    lg = reference(np.array([3, 1, 4, 1, 5]))
    assert np.isfinite(lg).all() and len(lg) == V and all(len(kp) == t + 1 for t, kp in enumerate(PICKED[2]))
    long = reference(np.random.default_rng(1).integers(0, V, 20))
    assert np.isfinite(long).all() and any(len(kp) < t + 1 for t, kp in enumerate(PICKED[2]))   # the indexer dropped some
    print("reference selftest ok; logits range", float(np.abs(long).max()))

if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        selftest(); sys.exit(0)
    if len(sys.argv) >= 3 and sys.argv[1] == "--write":
        write_gguf(sys.argv[2]); sys.exit(0)
    exe = sys.argv[1]
    path = write_gguf()
    long_ids = list(np.random.default_rng(7).integers(0, V, 60))
    exact = {"TIERLM_KV_F32": "1"}
    if "TIERLM_DEVICE" not in os.environ: exact["TIERLM_DEVICE"] = "cpu"
    ok = True
    for label, env, tol in (("exact", exact, 1e-4), ("normal", {}, 6e-2)):
        worst, all_top = {}, True
        for mode in ([], ["--step"]):
            w_ = 0.0
            for ids in ([5], [1, 2, 3], [7, 42, 91, 0, 13, 13, 64, 8, 21, 55], long_ids):
                want = reference(np.array(ids))
                if GAPS and min(GAPS) < 1e-4: sys.exit(f"the test model's indexer has a near tie ({min(GAPS):.1e}): change its seed")
                run = subprocess.run([exe, path, *mode, *map(str, ids)], capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", env={**os.environ, **env})
                if run.returncode != 0: sys.exit(f"tierlm-logits failed: {run.stderr.strip()[-800:]}")
                got = logits_of(run)
                w_ = max(w_, float(np.abs(got - want).max() / np.abs(want).max()))
                all_top &= bool(got.argmax() == want.argmax())
            worst["one token at a time" if mode else "whole prompt"] = w_
        # three conversations in one batch (each its own memory and cache cells)
        w_ = 0.0
        for ids in ([7, 42, 91, 0, 13, 13, 64, 8, 21, 55], long_ids):
            run = subprocess.run([exe, path, "--parallel", "3", *map(str, ids)], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", env={**os.environ, **env})
            if run.returncode != 0: sys.exit(f"tierlm-logits --parallel failed: {run.stderr.strip()[-800:]}")
            got = logits_of(run, rows=3)
            n = len(ids)
            for sq in range(3):
                want = reference(np.array([ids[(i + 3 * sq) % n] for i in range(max(1, n - sq))]))
                w_ = max(w_, float(np.abs(got[sq] - want).max() / np.abs(want).max()))
                all_top &= bool(got[sq].argmax() == want.argmax())
        worst["3 at once"] = w_
        # a check of guesses partly undone (speculative decoding): B tokens as an undoable step, the first KEEP kept;
        # the GDP memories go back to where they were then (3 steps of the delta rule a token)
        w_ = 0.0
        base = [7, 42, 91, 0, 13, 13, 64, 8, 21, 55, 3, 77]
        for B in (1, 3, 5):
            for keep in range(1, B + 1):
                want = reference(np.array(base[:len(base) - B - 1] + base[len(base) - B - 1:len(base) - 1][:keep] + base[-1:]))
                run = subprocess.run([exe, path, "--rollback", str(B), str(keep), *map(str, base)], capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", env={**os.environ, **env})
                if run.returncode != 0: sys.exit(f"tierlm-logits --rollback failed: {run.stderr.strip()[-800:]}")
                got = logits_of(run)
                w_ = max(w_, float(np.abs(got - want).max() / np.abs(want).max()))
                all_top &= bool(got.argmax() == want.argmax())
        worst["guesses undone"] = w_
        m = max(worst.values()); passed = m < tol and all_top; ok &= passed
        print(f"nemochonk {label:7s}: worst relative diff {m:.1e} (limit {tol:.0e}; " +
              ", ".join(f"{k} {v:.1e}" for k, v in worst.items()) + f"), top token matches: {all_top}  ->  {'ok' if passed else 'FAIL'}")
    # The MTP draft block from its separate file: its predictions at every position (whole, and one at a time), and greedy
    # output with speculation the same as without
    write_mtp(path)
    for label, env, tol in (("exact", exact, 1e-4), ("normal", {}, 6e-2)):
        w_, top = 0.0, True
        for mode in (["--mtp"], ["--mtp-step"]):
            for ids in ([5], [1, 2, 3], [7, 42, 91, 0, 13, 13, 64, 8, 21, 55], long_ids):
                want = mtp_reference(np.array(ids))
                run = subprocess.run([exe, path, *mode, *map(str, ids)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                                     env={**os.environ, **env})
                if run.returncode != 0: sys.exit(f"tierlm-logits {mode[0]} failed: {run.stderr.strip()[-800:]}")
                got = logits_of(run)
                w_ = max(w_, float(np.abs(got - want).max() / np.abs(want).max()))
                top &= bool(got.argmax() == want.argmax())
        passed = w_ < tol and top; ok &= passed
        print(f"nemochonk mtp {label:7s}: worst relative diff {w_:.1e} (limit {tol:.0e}), top token matches: {top}  ->  {'ok' if passed else 'FAIL'}")
        def gen(mode, extra=None):
            run = subprocess.run([exe, path, mode, "40", "5", "9", "13"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                                 env={**os.environ, **env, **(extra or {})})
            if run.returncode != 0: sys.exit(f"tierlm-logits {mode} failed: {run.stderr.strip()[-800:]}")
            return run.stdout.split()
        plain = gen("--gen")
        same = all(gen("--gen-spec", x) == plain for x in ({}, {"TIERLM_DRAFT_SCRIPT": ",".join(plain), "TIERLM_DRAFT_CORRUPT": "3"},
                                                           {"TIERLM_DRAFT_N": "6", "TIERLM_DRAFT_SCRIPT": ",".join(plain), "TIERLM_DRAFT_CORRUPT": "5"}))
        ok &= same
        print(f"nemochonk mtp {label:7s}: greedy output with speculation {'identical' if same else 'DIFFERENT'}  ->  {'ok' if same else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
