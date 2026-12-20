"""A random DFlash 2 drafter for make_tiny.py's model (E 256, vocabulary 300, 8 layers): config.json and
model.safetensors (BF16, written without torch) in OUT, for TIERLM_DFLASH=OUT. Its guesses are random: the end-to-end
runs (e2e_tierlm.sh) check that guessing with it gives the reply without guesses, on the engine and on ggml's graphs.
usage: python make_tiny_dflash.py OUT [window]"""
import json, os, struct, sys
import numpy as np

out = sys.argv[1]
window = int(sys.argv[2]) if len(sys.argv) > 2 else 64
H, V, L, NH, KV, D, F, TAPS, GS, RANK, K = 256, 300, 2, 4, 2, 64, 512, [1, 3, 5], 16, 32, 8
G = H // GS
rng = np.random.default_rng(11)


def bf16(a):  # float32 -> BF16 bits, rounded to nearest even
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def r(*shape, s=0.2):
    return rng.normal(0.0, s, shape).astype(np.float32)


T = {"fc.weight": r(H, len(TAPS) * H, s=0.05), "hidden_norm.weight": 1 + r(H, s=0.1), "norm.weight": 1 + r(H, s=0.1),
     "candidate_selector.hidden_projection.weight": r(RANK, H, s=0.1),
     "candidate_selector.predecessor_codebook": r(V, RANK, s=0.3), "candidate_selector.successor_codebook": r(V, RANK, s=0.3)}
for l in range(L):
    p = f"layers.{l}."
    T.update({p + "input_layernorm.weight": 1 + r(H, s=0.1), p + "post_attention_layernorm.weight": 1 + r(H, s=0.1),
              p + "self_attn.q_proj.weight": r(NH * D, H, s=0.06), p + "self_attn.k_proj.weight": r(KV * D, H, s=0.06),
              p + "self_attn.v_proj.weight": r(KV * D, H, s=0.06), p + "self_attn.o_proj.weight": r(H, NH * D, s=0.06),
              p + "self_attn.q_norm.weight": 1 + r(D, s=0.1), p + "self_attn.k_norm.weight": 1 + r(D, s=0.1),
              p + "mlp.gate_proj.weight": r(F, H, s=0.06), p + "mlp.up_proj.weight": r(F, H, s=0.06), p + "mlp.down_proj.weight": r(H, F, s=0.04),
              p + "attention_conv.base_kernel": r(2, 2, H, s=0.5), p + "attention_conv.kernel_projection.weight": r(2 * 2 * G, H, s=0.05),
              p + "mlp_conv.base_kernel": r(2, 2, H, s=0.5), p + "mlp_conv.kernel_projection.weight": r(2 * 2 * G, H, s=0.05)})
os.makedirs(out, exist_ok=True)
hdr, blobs, off = {}, [], 0
for name, a in T.items():
    b = bf16(a).tobytes()
    hdr[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
    blobs.append(b)
    off += len(b)
h = json.dumps(hdr).encode()
h += b" " * ((8 - len(h) % 8) % 8)
with open(os.path.join(out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(h)))
    f.write(h)
    for b in blobs:
        f.write(b)
cfg = {"hidden_size": H, "vocab_size": V, "num_hidden_layers": L, "intermediate_size": F, "num_attention_heads": NH,
       "num_key_value_heads": KV, "head_dim": D, "rms_norm_eps": 1e-6, "rope_theta": 10000000, "sliding_window": window,
       "dflash_config": {"block_size": 8, "target_layer_ids": TAPS, "mask_token_id": V - 1, "attention_mode": "gqa",
                         "conv_kernel_size": 2, "conv_group_size": GS, "selector_rank": RANK, "selector_top_k": K,
                         "output_multiplier": 1.0, "final_logit_softcapping": None}}
json.dump(cfg, open(os.path.join(out, "config.json"), "w"))
print(f"make_tiny_dflash: {out} (window {window})")
