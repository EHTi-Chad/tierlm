"""Qwen3.8 Flash-Next (GGUF arch "qwen4exp") against Hugging Face's own code.

Builds tiny random Flash-Next models with transformers' Qwen4ExpForCausalLM (hyper-connections, the per-layer n-gram
embedding with its dilated convolution, Gated DeltaNet and gated attention layers, experts with a gated shared
expert), writes each as a GGUF laid out as the real Unsloth files are (tensor names and settings checked against
Qwen3.8-Flash-Next-Q4_K_M: norm weights stored as 1 + w, ssm_a as -exp(A_log), linear-attention value heads in
tiled order), runs tierlm-logits on it and compares the logits with transformers' for the same tokens.

The first cases stay within the sparse attention's token budget (plain attention); the qsa ones go far past it.
"nvidia": stored as NVIDIA's own 4-bit files are (nvidia-Qwen4-35B.NVFP4): the experts in NVFP4 with a scale for each
expert beside them, the n-gram table in 8-bit floats (FP8 E4M3) with one scale for the whole table.

usage: python tests/tiny_flashnext.py build/tierlm-logits
"""
import os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinyrun import logits_of
import torch
import gguf
from gguf import quants
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

V, EOS = 300, 1
BASE = dict(vocab_size=V, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
            moe_intermediate_size=24, shared_expert_intermediate_size=24, num_experts=16, num_experts_per_tok=4,
            hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=64, ngram_size=3, heads_per_ngram=2,
            ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=1,
            indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=512, indexer_compress_ratio=4,
            eos_token_id=EOS, max_position_embeddings=1024, rms_norm_eps=1e-6,
            output_gate_type="sigmoid",   # as the released model's config (the file doesn't record it; HF defaults to silu)
            rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5, mrope_section=[2, 1, 1]),
            attn_implementation="eager")
CASES = {
    "flashnext":   dict(),
    "two-ple":     dict(ple_layer_ids=[1, 3], num_hidden_layers=4),        # PLE on two layers, the first one at layer 0
    "eight-layer": dict(num_hidden_layers=8, ple_layer_ids=[2]),
    # QSA past its budget: each query attends only to the blocks its indexer ranks highest (tiny budgets, so the
    # test contexts are far past them)
    "qsa-8":       dict(indexer_budget=8),
    # (16 indexer heads: with 2, a block's score, a sum of relu'd products, is often exactly 0 for several blocks, and
    # which tied block top-k keeps is up to the implementation; with 16-wide DeltaNet heads this case hit such a tie)
    "qsa-16":      dict(indexer_budget=16, num_hidden_layers=8, indexer_n_heads=16),
    "fp8-table":   dict(),
    "nvidia":      dict(moe_intermediate_size=64),                         # (NVFP4 rows: 64 values to a block)
}
Q = gguf.GGMLQuantizationType
F8_E4M3 = 43                                                              # (ggml's number for the type; gguf-py 0.19 has no name for it)
gguf.constants.GGML_QUANT_SIZES.setdefault(F8_E4M3, (1, 1))               # a value to a byte

def nvfp4(x):
    """[..., n] (n a multiple of 64) as NVFP4: the type's bytes, and the values they hold (as tests/tiny_inkling2.py)."""
    N = quants.NVFP4
    s = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 4, 16)
    code = N.fp32_to_ue4m3(np.abs(s).max(-1) / 6)
    kv = np.array(N.kvalues, np.float32)
    q = np.abs(s[..., None] - N.ue4m3_to_fp32(code)[..., None, None] * kv).argmin(-1).astype(np.uint8)
    qs = (q[..., :8] | (q[..., 8:] << 4)).reshape(-1, 32)
    raw = np.concatenate([code.reshape(-1, 4).astype(np.uint8), qs], 1).reshape(*x.shape[:-1], -1)
    return raw, quants.dequantize(raw, Q.NVFP4)

def fp8(x):
    """x as FP8 E4M3 (a sign bit, 4 bits of exponent, 3 of mantissa; up to 448, no infinity): the bytes, and the
    values they hold. Each value goes to the nearest one the type has."""
    b = np.arange(127)                                                    # (0x7F is not a number)
    e, m = b >> 3, b & 7
    held = np.where(e == 0, m / 512.0, (1 + m / 8.0) * 2.0 ** (e - 7)).astype(np.float32)   # rising with the byte
    a = np.abs(np.ascontiguousarray(x, dtype=np.float32))
    i = np.clip(np.searchsorted(held, a), 1, 126)
    i = np.where(a - held[i - 1] <= held[i] - a, i - 1, i).astype(np.uint8)
    return i | (np.signbit(x).astype(np.uint8) << 7), np.where(np.signbit(x), -held[i], held[i])

def build(over, seed):
    torch.manual_seed(seed)
    cfg = Qwen4ExpTextConfig(**{**BASE, **over})
    m = Qwen4ExpForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("A_log"): p.copy_(torch.log(torch.empty_like(p).uniform_(0.5, 4)))
            elif n.endswith("dt_bias"): p.copy_(0.5 + 0.1 * torch.randn_like(p))
            elif "linear_attn.norm" in n: p.copy_(1 + 0.1 * torch.randn_like(p))          # gated norm: plain weight
            elif "norm" in n: p.copy_(0.1 * torch.randn_like(p))                          # (1 + w) norms: around 0
            else: p.copy_(0.2 * torch.randn_like(p))
    return cfg, m

def write(cfg, m, image_tok=None, joined=False, nvidia=False):
    sd = {k: v.detach().float().numpy() for k, v in m.state_dict().items()}
    E, HC, HK, HV, S = cfg.hidden_size, cfg.hc_count, cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim
    R = HV // HK
    def tiled(x, axis, head):          # value heads: grouped by key head -> tiled (as Qwen3.5's converter)
        x = np.moveaxis(x, axis, 0); sh = x.shape
        x = x.reshape(HK, R, head, *sh[1:]).transpose(1, 0, 2, *range(3, len(sh) + 2)).reshape(sh)
        return np.ascontiguousarray(np.moveaxis(x, 0, axis))
    T = {"token_embd.weight": sd["model.embed_tokens.weight"], "output.weight": sd["lm_head.weight"],
         "output_hc_norm.weight": 1 + sd["model.hyper_connection_mixer.hc_norm.weight"],
         "output_hc_down.weight": sd["model.hyper_connection_mixer.input_mix_weight_down.weight"],
         "output_hc_up.weight": sd["model.hyper_connection_mixer.input_mix_weight_up.weight"]}
    ple_layers = []
    for i in range(cfg.num_hidden_layers):
        p, b = f"model.layers.{i}.", f"blk.{i}."
        for blk, nm in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
            T[b + f"hc_{blk}_norm.weight"] = 1 + sd[p + nm + ".hc_norm.weight"]
            T[b + f"hc_{blk}_down.weight"] = sd[p + nm + ".input_mix_weight_down.weight"]
            T[b + f"hc_{blk}_up.weight"] = sd[p + nm + ".input_mix_weight_up.weight"]
            T[b + f"hc_{blk}_inject.weight"] = sd[p + nm + ".block_inject_weight.weight"]
        if cfg.layer_types[i] == "linear_attention":
            a = p + "linear_attn."
            qk = 2 * HK * S
            qkv, conv = sd[a + "in_proj_qkv.weight"], sd[a + "conv1d.weight"][:, 0, :]
            T.update({b + "attn_qkv.weight": np.concatenate([qkv[:qk], tiled(qkv[qk:], 0, S)]),
                      b + "attn_gate.weight": tiled(sd[a + "in_proj_z.weight"], 0, S),
                      b + "ssm_beta.weight": tiled(sd[a + "in_proj_b.weight"], 0, 1), b + "ssm_alpha.weight": tiled(sd[a + "in_proj_a.weight"], 0, 1),
                      b + "ssm_conv1d.weight": np.concatenate([conv[:qk], tiled(conv[qk:], 0, S)]),
                      b + "ssm_dt.bias": tiled(sd[a + "dt_bias"], 0, 1), b + "ssm_a": tiled(-np.exp(sd[a + "A_log"]), 0, 1),
                      b + "ssm_norm.weight": sd[a + "norm.weight"], b + "ssm_out.weight": tiled(sd[a + "out_proj.weight"], 1, S)})
        else:
            a = p + "self_attn."
            T.update({b + "attn_q.weight": sd[a + "q_proj.weight"], b + "attn_k.weight": sd[a + "k_proj.weight"],
                      b + "attn_v.weight": sd[a + "v_proj.weight"], b + "attn_output.weight": sd[a + "o_proj.weight"],
                      b + "attn_q_norm.weight": 1 + sd[a + "q_norm.weight"], b + "attn_k_norm.weight": 1 + sd[a + "k_norm.weight"]})
            qk = sd[a + "indexer.index_qk_proj.weight"]; nq = cfg.indexer_n_heads * cfg.indexer_head_dim
            T.update({b + "indexer.q_proj.weight": qk[:nq], b + "indexer.k_proj.weight": qk[nq:],
                      b + "indexer.q_norm.weight": 1 + sd[a + "indexer.q_layernorm.weight"], b + "indexer.k_norm.weight": 1 + sd[a + "indexer.k_layernorm.weight"]})
        mp = p + "mlp."
        gu = sd[mp + "experts.gate_up_proj"]; F = gu.shape[1] // 2
        T.update({b + "ffn_gate_inp.weight": sd[mp + "gate.weight"], b + "ffn_gate_exps.weight": np.ascontiguousarray(gu[:, :F, :]),
                  b + "ffn_up_exps.weight": np.ascontiguousarray(gu[:, F:, :]), b + "ffn_down_exps.weight": sd[mp + "experts.down_proj"],
                  b + "ffn_gate_shexp.weight": sd[mp + "shared_expert.gate_proj.weight"], b + "ffn_up_shexp.weight": sd[mp + "shared_expert.up_proj.weight"],
                  b + "ffn_down_shexp.weight": sd[mp + "shared_expert.down_proj.weight"], b + "ffn_gate_inp_shexp.weight": sd[mp + "shared_expert_gate.weight"].reshape(-1)})
        if p + "ple.key_proj.weight" in sd:
            ple_layers.append(i)
            q = p + "ple."
            T.update({b + "ple_key.weight": sd[q + "key_proj.weight"], b + "ple_value.weight": sd[q + "value_proj.weight"],
                      b + "ple_norm_key.weight": 1 + sd[q + "norm_key.weight"], b + "ple_norm_query.weight": 1 + sd[q + "norm_query.weight"],
                      b + "ple_norm_conv.weight": 1 + sd[q + "norm_conv.weight"], b + "ple_conv1d.weight": sd[q + "conv1d.weight"][:, 0, :]})
    if joined:
        # As Qwen4-35B-A3B's files: a mixer's down and inject weights in one tensor (down's rows first), the DeltaNet
        # layers' q, k, v with the gate, and beta with alpha
        for i in range(cfg.num_hidden_layers):
            b = f"blk.{i}."
            for blk in ("attn", "ffn"):
                T[b + f"hc_{blk}_down_inject.weight"] = np.concatenate([T.pop(b + f"hc_{blk}_down.weight"), T.pop(b + f"hc_{blk}_inject.weight")])
            if b + "attn_qkv.weight" in T:
                T[b + "attn_qkv_gate.weight"] = np.concatenate([T.pop(b + "attn_qkv.weight"), T.pop(b + "attn_gate.weight")])
                T[b + "ssm_beta_alpha.weight"] = np.concatenate([T.pop(b + "ssm_beta.weight"), T.pop(b + "ssm_alpha.weight")])
    # one table holding every PLE layer's rows (the real file has one PLE layer; with more, they follow each other)
    emb = [m.model.layers[i].ple.ple_embedding for i in ple_layers]
    T["per_layer_token_embd.weight"] = np.concatenate([e.ngram_embedding.weight.detach().float().numpy() for e in emb])
    RAW = {}
    if nvidia:
        # The model is given the numbers the file holds, so the comparison is of the arithmetic alone.
        rng = np.random.default_rng(11)
        with torch.no_grad():
            for i in range(cfg.num_hidden_layers if nvidia == "all" else 0):
                b, mp = f"blk.{i}.", f"model.layers.{i}.mlp.experts."
                held = {}
                for nm in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                    sc = rng.uniform(0.3, 3.0, size=cfg.num_experts).astype(np.float32)
                    raw, h = nvfp4(T[b + nm + ".weight"] / sc[:, None, None])
                    RAW[b + nm + ".weight"] = (raw, Q.NVFP4)
                    T[b + nm + ".scale"] = sc
                    held[nm] = h * sc[:, None, None]
                m.state_dict()[mp + "gate_up_proj"].copy_(torch.from_numpy(np.concatenate([held["ffn_gate_exps"], held["ffn_up_exps"]], 1)))
                m.state_dict()[mp + "down_proj"].copy_(torch.from_numpy(held["ffn_down_exps"]))
            table = T["per_layer_token_embd.weight"]
            sc = np.float32(np.abs(table).max() / 448)                    # (the table's largest number on the type's largest)
            raw, h = fp8(table / sc)
            RAW["per_layer_token_embd.weight"] = (raw, F8_E4M3)
            T["per_layer_token_embd.scale"] = np.array([sc], np.float32)
            at = 0
            for e in emb:
                n = e.ngram_embedding.weight.shape[0]
                e.ngram_embedding.weight.copy_(torch.from_numpy((h[at:at + n] * sc).astype(np.float32))); at += n
    path = os.path.join(tempfile.mkdtemp(), "tiny-flashnext.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp"); A = "qwen4exp"
    w.add_block_count(cfg.num_hidden_layers); w.add_context_length(cfg.max_position_embeddings); w.add_embedding_length(E)
    w.add_head_count(cfg.num_attention_heads); w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_array(f"{A}.rope.dimension_sections", list(cfg.rope_parameters["mrope_section"]) + [0])
    w.add_rope_freq_base(cfg.rope_parameters["rope_theta"]); w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_expert_count(cfg.num_experts); w.add_expert_used_count(cfg.num_experts_per_tok)
    w.add_key_length(cfg.head_dim); w.add_value_length(cfg.head_dim)
    w.add_expert_feed_forward_length(cfg.moe_intermediate_size); w.add_uint32(f"{A}.expert_shared_feed_forward_length", cfg.shared_expert_intermediate_size)
    w.add_uint32(f"{A}.ssm.conv_kernel", cfg.linear_conv_kernel_dim); w.add_uint32(f"{A}.ssm.state_size", S)
    w.add_uint32(f"{A}.ssm.group_count", HK); w.add_uint32(f"{A}.ssm.time_step_rank", HV); w.add_uint32(f"{A}.ssm.inner_size", HV * S)
    w.add_uint32(f"{A}.full_attention_interval", 4)
    w.add_rope_dimension_count(int(cfg.head_dim * cfg.rope_parameters["partial_rotary_factor"]))
    w.add_uint32(f"{A}.hyper_connection.count", HC); w.add_uint32(f"{A}.hyper_connection.low_rank", cfg.hc_lowrank)
    w.add_uint32(f"{A}.attention.indexer.head_count", cfg.indexer_n_heads); w.add_uint32(f"{A}.attention.indexer.key_length", cfg.indexer_head_dim)
    w.add_uint32(f"{A}.attention.indexer.top_k", cfg.indexer_budget)
    w.add_array(f"{A}.attention.compress_ratios", [cfg.indexer_compress_ratio if t != "linear_attention" else 0 for t in cfg.layer_types])
    w.add_array(f"{A}.ple.layers", ple_layers)
    w.add_uint32(f"{A}.ple.ngram_size", cfg.ngram_size); w.add_uint32(f"{A}.ple.heads_per_ngram", cfg.heads_per_ngram)
    w.add_uint32(f"{A}.ple.conv_kernel", cfg.ple_conv_kernel_size); w.add_uint32(f"{A}.ple.eos_token_id", EOS)
    w.add_uint32(f"{A}.embedding_length_per_layer_input", cfg.ple_embed_dim // ((cfg.ngram_size - 1) * cfg.heads_per_ngram))
    # the hash numbers, one PLE layer's at a time in the real file; here the first one's (all layers share the layout
    # check below) and the per-layer offsets into the joined table
    e0 = emb[0]
    u64 = lambda k, v: w.add_key_value(k, [int(x) for x in v], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
    u64(f"{A}.ple.layer_multipliers", e0.layer_multipliers)          # (as the real file: 64-bit numbers)
    u64(f"{A}.ple.head_offsets", e0.ngram_heads_offsets)
    u64(f"{A}.ple.head_vocab_sizes", e0.ngram_heads_vocab_sizes)
    if image_tok is not None: w.add_uint32(f"{A}.ple.image_token_id", image_tok)   # (as the real file)
    for name, t in T.items():
        if name in RAW: w.add_tensor(name, RAW[name][0], raw_dtype=RAW[name][1])
        else: w.add_tensor(name, np.ascontiguousarray(t).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return path, len(ple_layers)

def ref_logits(m, ids):
    with torch.no_grad():
        return m(torch.tensor([ids])).logits[0, -1].double().numpy()

if __name__ == "__main__":
    exe = sys.argv[1]
    long_ids = [int(x) for x in np.random.default_rng(3).integers(2, V, 200)]
    long_ids[37] = long_ids[120] = EOS                                  # end-of-text tokens cut the n-grams
    tests = [[5], [1, 2, 3], [7, 42, 99, 0, 13, 13, 64, 8, 21, 55, 117, EOS, 4, 4, 9], long_ids]
    ok = True
    for ci, (name, over) in enumerate(CASES.items()):
        cfg, m = build(over, 30 + ci)
        path, n_ple = write(cfg, m, nvidia={"nvidia": "all", "fp8-table": "table"}.get(name, False))
        if n_ple != 1:
            print(f"{name:12s}: skipped (tierlm reads one PLE layer's hash settings, as the real file has)"); os.remove(path); continue
        for label, env, tol in (("exact", {"TIERLM_KV_F32": "1", "TIERLM_DEVICE": "cpu"}, 1e-4),
                                ("normal", {}, 6e-2)):
            worst, top, diffs = 0.0, True, []
            for mode in ([], ["--step"], ["snapshot"]):
                for ids in tests:
                    want = ref_logits(m, ids)
                    r = subprocess.run([exe, path, *[x for x in mode if x != "snapshot"], *map(str, ids)], capture_output=True, text=True,
                                       env={**os.environ, **env, **({"TIERLM_SNAPSHOT": "1"} if mode == ["snapshot"] else {})})
                    if r.returncode != 0: sys.exit(f"{name}: tierlm-logits failed: {r.stderr.strip()[-800:]}")
                    got = logits_of(r)
                    diffs.append(float(np.abs(got - want).max() / np.abs(want).max()))
                    worst = max(worst, diffs[-1])
                    top &= bool(got.argmax() == want.argmax())
            for ids in (tests[2], long_ids):                    # three conversations at once
                r = subprocess.run([exe, path, "--parallel", "3", *map(str, ids)], capture_output=True, text=True, env={**os.environ, **env})
                if r.returncode != 0: sys.exit(f"{name}: tierlm-logits --parallel failed: {r.stderr.strip()[-800:]}")
                got = logits_of(r, rows=3)
                n = len(ids)
                for sq in range(3):
                    want = ref_logits(m, [ids[(i + 3 * sq) % n] for i in range(max(1, n - sq))])
                    worst = max(worst, float(np.abs(got[sq] - want).max() / np.abs(want).max()))
                    top &= bool(got[sq].argmax() == want.argmax())
            if name == "nvidia":
                # NVFP4 weights are multiplied with what they read rounded as well (to 8 bits), which the reference does
                # not do: a few thousandths a matrix, and in a model this small now and then an expert picked
                # differently. So this case goes by the typical difference over the prompts, with a loose cap on the
                # worst (as tests/tiny_inkling2.py): a type or a scale read wrongly gives differences near 1 everywhere.
                mid = float(np.median(diffs))
                passed = mid < 6e-2 and worst < 0.6
                ok &= passed
                print(f"{name:12s} {label:7s}: typical relative diff {mid:.1e} (limit 6e-02), worst {worst:.1e} (limit 6e-01)  ->  {'ok' if passed else 'FAIL'}")
            else:
                passed = worst < tol and top
                ok &= passed
                print(f"{name:12s} {label:7s}: worst relative diff {worst:.1e} (limit {tol:.0e}), top token matches: {top}  ->  {'ok' if passed else 'FAIL'}")
            # Speculative decoding (scripted guesses wrong at different depths, and prompt lookup): greedy output must not
            # change, so undoing the guesses that weren't kept restores every running state (DeltaNet's, the PLE
            # convolution's, the n-gram history, QSA's keys). The prompt is past the QSA budget in the qsa cases.
            prompt = [str(x) for x in long_ids[:40]]
            def gen(mode, extra=None):
                r = subprocess.run([exe, path, mode, "50", *prompt], capture_output=True, text=True, env={**os.environ, **env, **(extra or {})})
                if r.returncode != 0: sys.exit(f"{name}: tierlm-logits {mode} failed: {r.stderr.strip()[-800:]}")
                return r.stdout.split()
            plain = gen("--gen")
            checks = [gen("--gen-spec", {"TIERLM_DRAFT_N": n, "TIERLM_DRAFT_SCRIPT": ",".join(plain), "TIERLM_DRAFT_CORRUPT": k})
                      for n, k in (("1", "1"), ("3", "3"), ("3", "5"), ("8", "2"), ("8", "7"))]
            checks.append(gen("--gen-spec", {"TIERLM_LOOKUP": "8"}))
            same = all(c == plain for c in checks)
            ok &= same
            print(f"{name:12s} {label:7s}: greedy output with speculation {'identical' if same else 'DIFFERENT'}  ->  {'ok' if same else 'FAIL'}")
        os.remove(path)
    # Long prompts far into a long context are read fewer tokens at a time (Model::batch_at: the step's tokens x the
    # cache span stay within what was planned for). However a prompt is cut into steps, the result is the same.
    cfg, m = build(dict(indexer_budget=16, max_position_embeddings=4096), 77)
    path, _ = write(cfg, m)
    ids = [int(x) for x in np.random.default_rng(9).integers(2, V, 1500)]
    want = ref_logits(m, ids)
    worst = 0.0
    for env in ({"TIERLM_BATCH": "2048", "TIERLM_BATCH_SPAN": "0"}, {"TIERLM_BATCH": "1024", "TIERLM_BATCH_SPAN": "256"},
                {"TIERLM_BATCH": "512", "TIERLM_BATCH_SPAN": "512"}, {}):
        r = subprocess.run([exe, path, *map(str, ids)], capture_output=True, text=True,
                           env={**os.environ, "TIERLM_KV_F32": "1", "TIERLM_DEVICE": "cpu", **env})
        if r.returncode != 0: sys.exit(f"batch steps: tierlm-logits failed: {r.stderr.strip()[-800:]}")
        got = logits_of(r)
        worst = max(worst, float(np.abs(got - want).max() / np.abs(want).max()))
    passed = worst < 1e-4
    ok &= passed
    print(f"a 1,500-token prompt in steps of different sizes: worst relative diff {worst:.1e} (limit 1e-04)  ->  {'ok' if passed else 'FAIL'}")
    os.remove(path)
    # Qwen4-35B-A3B's files join some tensors (see write): the same model written that way gives the same results
    cfg, m = build(next(iter(CASES.values())), 91)
    path, _ = write(cfg, m, joined=True)
    worst = 0.0
    for mode in ([], ["--step"]):
        for ids in tests:
            want = ref_logits(m, ids)
            r = subprocess.run([exe, path, *mode, *map(str, ids)], capture_output=True, text=True,
                               env={**os.environ, "TIERLM_KV_F32": "1", "TIERLM_DEVICE": "cpu"})
            if r.returncode != 0: sys.exit(f"joined tensors: tierlm-logits failed: {r.stderr.strip()[-800:]}")
            got = logits_of(r)
            worst = max(worst, float(np.abs(got - want).max() / np.abs(want).max()))
    passed = worst < 1e-4
    ok &= passed
    print(f"joined tensors (as Qwen4-35B-A3B's files): worst relative diff {worst:.1e} (limit 1e-04)  ->  {'ok' if passed else 'FAIL'}")
    os.remove(path)
    sys.exit(0 if ok else 1)
