"""A DFlash 2 drafter beside a tiny random Qwen3.8 Flash-Next ("qwen4exp", hyper-connections) model: speculative
decoding with it must write the same greedy reply as without (every guess is checked by the model), whatever the
drafter guesses. Also runs the drafter's graph against tests/dflash_ref.py's numpy recomputation.

usage: python tests/tiny_dflash.py build-dir   (with tierlm-logits and tierlm-dflash-check built there)
"""
import json, os, subprocess, sys, tempfile
import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(__file__))
import tiny_flashnext as tf

bdir = sys.argv[1]
EXE = (".exe" if os.name == "nt" else "")
exe = os.path.join(bdir, "tierlm-logits" + EXE)

# 1. the drafter's graph against numpy
with tempfile.TemporaryDirectory() as td:
    out = os.path.join(td, "dfl.bin")
    chk = os.path.join(bdir, "tierlm-dflash-check" + EXE)
    if not os.path.isfile(chk): sys.exit(f"FAIL: {chk} is not built (cmake --build ... --target tierlm-dflash-check)")
    r = subprocess.run([chk, out], capture_output=True, text=True, errors="replace")
    if r.returncode: sys.exit(f"FAIL: tierlm-dflash-check failed ({r.returncode}): {r.stderr.strip()[-1500:]}")
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "dflash_ref.py"), out], capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0: sys.exit("FAIL: the drafter's graph doesn't match the reference")

# 2. speculative decoding with a random drafter on a tiny model
cfg, m = tf.build(dict(num_hidden_layers=4), 40)
path, _ = tf.write(cfg, m)
H, V = cfg.hidden_size, cfg.vocab_size
rng = torch.Generator().manual_seed(7)
def r(*shape, s=0.2): return (s * torch.randn(*shape, generator=rng)).to(torch.bfloat16)
L, NH, KV, D, F, TAPS, G, RANK, K = 2, 4, 2, 16, 96, [1, 2], H // 16, 8, 4
T = {"fc.weight": r(H, len(TAPS) * H), "hidden_norm.weight": (1 + r(H, s=0.1).float()).to(torch.bfloat16),
     "norm.weight": (1 + r(H, s=0.1).float()).to(torch.bfloat16),
     "candidate_selector.hidden_projection.weight": r(RANK, H),
     "candidate_selector.predecessor_codebook": r(V, RANK), "candidate_selector.successor_codebook": r(V, RANK)}
for l in range(L):
    p = f"layers.{l}."
    T.update({p + "input_layernorm.weight": torch.ones(H, dtype=torch.bfloat16), p + "post_attention_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
              p + "self_attn.q_proj.weight": r(NH * D, H), p + "self_attn.k_proj.weight": r(KV * D, H), p + "self_attn.v_proj.weight": r(KV * D, H),
              p + "self_attn.o_proj.weight": r(H, NH * D), p + "self_attn.q_norm.weight": torch.ones(D, dtype=torch.bfloat16),
              p + "self_attn.k_norm.weight": torch.ones(D, dtype=torch.bfloat16),
              p + "mlp.gate_proj.weight": r(F, H), p + "mlp.up_proj.weight": r(F, H), p + "mlp.down_proj.weight": r(H, F),
              p + "attention_conv.base_kernel": r(2, 2, H), p + "attention_conv.kernel_projection.weight": r(2 * 2 * G, H, s=0.05),
              p + "mlp_conv.base_kernel": r(2, 2, H), p + "mlp_conv.kernel_projection.weight": r(2 * 2 * G, H, s=0.05)})
cfgj = {"hidden_size": H, "vocab_size": V, "num_hidden_layers": L, "intermediate_size": F, "num_attention_heads": NH,
        "num_key_value_heads": KV, "head_dim": D, "rms_norm_eps": 1e-6, "rope_theta": 10000000, "sliding_window": 64,
        "dflash_config": {"block_size": 8, "target_layer_ids": TAPS, "mask_token_id": V - 1, "attention_mode": "gqa",
                          "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": RANK, "selector_top_k": K,
                          "output_multiplier": 1.0, "final_logit_softcapping": None}}
ok = True
with tempfile.TemporaryDirectory() as dd:
    ddir = os.path.join(dd, "DFlash2")
    os.makedirs(ddir)
    save_file({k: v.contiguous() for k, v in T.items()}, os.path.join(ddir, "model.safetensors"))
    json.dump(cfgj, open(os.path.join(ddir, "config.json"), "w"))
    prompt = [str(x) for x in np.random.default_rng(5).integers(2, V, 90)]
    def gen(mode, extra):
        res = subprocess.run([exe, path, mode, "60", *prompt], capture_output=True, text=True,
                             env={**os.environ, "TIERLM_DEVICE": "cpu", **extra})
        if res.returncode != 0: sys.exit(f"tierlm-logits {mode} failed: {res.stderr.strip()[-1500:]}")
        return res.stdout.split(), res.stderr
    plain, _ = gen("--gen", {})
    spec, err = gen("--gen-spec", {"TIERLM_DFLASH": ddir})
    used = "DFlash 2 drafter" in err
    if not used or os.environ.get("TIERLM_TEST_VERBOSE"): print(err[-2500:])
    stats = [l for l in err.splitlines() if l.startswith("steps ")]
    same = plain == spec
    ok &= used and same
    print(f"random drafter: loaded {used}, {stats[-1] if stats else '(no stats)'}, same reply as without: {same}")
    # a window shorter than the prompt: the ring wraps around
    cfgj["sliding_window"] = 16
    json.dump(cfgj, open(os.path.join(ddir, "config.json"), "w"))
    spec2, err2 = gen("--gen-spec", {"TIERLM_DFLASH": ddir})
    ok &= spec2 == plain
    print(f"window 16: same reply as without: {spec2 == plain}")
os.remove(path)
print("ok" if ok else "FAIL")
sys.exit(0 if ok else 1)
