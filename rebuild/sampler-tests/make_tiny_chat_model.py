"""A tiny llama-architecture GGUF with random weights and a byte-level vocabulary (256 bytes + chat specials), for
seeded tierlm-server chats before/after the sampler move. Output logits are spread wide enough that sampling at 0.7
has many live candidates. usage: python make_tiny_chat_model.py out.gguf  (needs numpy and gguf-py)"""
import sys
import numpy as np
import gguf

V_BYTES = 256
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
V = V_BYTES + len(SPECIAL)
E, H, KV, HD, FF, L = 64, 4, 2, 16, 96, 2
rng = np.random.default_rng(1219)
r = lambda *sh, s=0.25: (rng.standard_normal(sh) * s).astype(np.float32)
nw = lambda n: (1.0 + rng.standard_normal(n) * 0.1).astype(np.float32)

T = {"token_embd.weight": r(V, E, s=1.0), "output_norm.weight": nw(E), "output.weight": r(V, E, s=0.35)}
for i in range(L):
    b = f"blk.{i}."
    T.update({b + "attn_norm.weight": nw(E), b + "ffn_norm.weight": nw(E),
              b + "attn_q.weight": r(H * HD, E), b + "attn_k.weight": r(KV * HD, E), b + "attn_v.weight": r(KV * HD, E),
              b + "attn_output.weight": r(E, H * HD), b + "ffn_gate.weight": r(FF, E), b + "ffn_up.weight": r(FF, E),
              b + "ffn_down.weight": r(E, FF)})

g = gguf.GGUFWriter(sys.argv[1], "llama")
g.add_string("general.name", "Tiny sampler test llama")
g.add_block_count(L); g.add_embedding_length(E); g.add_head_count(H); g.add_head_count_kv(KV)
g.add_rope_dimension_count(HD); g.add_rope_freq_base(10000.0); g.add_layer_norm_rms_eps(1e-5)
g.add_feed_forward_length(FF); g.add_context_length(1024)
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n = bs[:], 0
for b_ in range(256):
    if b_ not in bs: bs.append(b_); cs.append(256 + n); n += 1
byte_char = dict(zip(bs, map(chr, cs)))                        # GPT-2's bytes-as-characters
g.add_tokenizer_model("gpt2"); g.add_tokenizer_pre("qwen2")
g.add_token_list([byte_char[b_] for b_ in range(256)] + SPECIAL)
g.add_token_types([1] * 256 + [3] * len(SPECIAL))
g.add_eos_token_id(V_BYTES + 2)
g.add_chat_template("{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}"
                    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
for k, t in T.items(): g.add_tensor(k, np.ascontiguousarray(t, dtype=np.float32))
g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()
print(sys.argv[1])
