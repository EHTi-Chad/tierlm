"""Recomputes tierlm-dflash-check's DFlash 2 drafter run with numpy, from the published format's description
(SGLang's DFlash2DraftModel semantics), and compares. Usage: python tests/dflash_ref.py out.bin [--a8]
--a8: every product's input rounded to 8-bit blocks of 32 first (the qwen4exp engine's activations, and ggml's with
Q8_0 weights), for a run that computes that way (engine/families/qwen4exp/tests/dfl_test.cpp)"""
import struct
import sys

import numpy as np


def load(path):
    t = {}
    with open(path, "rb") as f:
        while True:
            b = f.read(4)
            if not b:
                break
            n = struct.unpack("<i", b)[0]
            name = f.read(n).decode()
            nd = struct.unpack("<i", f.read(4))[0]
            ne = struct.unpack("<" + "q" * nd, f.read(8 * nd))
            cnt = int(np.prod(ne))
            t[name] = (np.frombuffer(f.read(4 * cnt), dtype=np.float32).copy(), ne)
    return t


T = load(sys.argv[1])


def q8(x):  # 8-bit blocks of 32 numbers along the last axis: scale amax / 127, rounded to nearest
    b = x.reshape(-1, 32)
    d = np.abs(b).max(1, keepdims=True) / 127
    q = np.round(np.divide(b, d, out=np.zeros_like(b), where=d > 0))
    return (q * d).reshape(x.shape)


A = q8 if "--a8" in sys.argv[2:] else (lambda x: x)


def mat(name):  # ggml [in, out] -> torch [out, in]
    v, ne = T[name]
    return v.reshape(ne[1], ne[0])


def vec(name):
    return T[name][0]


H, NT, D, NH, KV, R, B, TAPS, GS = 256, 3, 64, 4, 2, 32, 8, 2, 16
G = H // GS
if "l0.k_ring" in T: R = int(T["l0.k_ring"][1][1])     # (the window the dump was made with: dfl_test's DFL_TEST_R)
eps, theta = 1e-6, 10000.0


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rope(x, pos):  # x [..., n, heads, D] with pos [n]: NeoX halves
    half = D // 2
    inv = theta ** (-np.arange(half) * 2.0 / D)
    ang = pos[:, None] * inv[None, :]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


def conv(h, delta, base):  # h [B, H]; delta [B, TAPS, G]; base [TAPS, H]
    blocks = h.reshape(B, G, GS)
    coef = base.reshape(1, TAPS, G, GS) + delta[..., None]
    out = coef[:, 0] * blocks
    for tap in range(1, TAPS):
        shifted = np.zeros_like(blocks)
        shifted[tap:] = blocks[:-tap]
        out = out + coef[:, tap] * shifted
    return out.reshape(B, H)


N = T["taps"][0].size // (NT * H)                    # (dfl_test's context rows: 20, or DFL_TEST_N)
taps = T["taps"][0].reshape(N, NT * H)
ctx = rms(A(taps) @ mat("fc").T, vec("hidden_norm"))
emb = T["emb"][0].reshape(B, H)
bpos = np.arange(N, N + B, dtype=np.float64)
cpos = np.arange(N, dtype=np.float64)
hidden, residual = emb, None
worst = 0.0
for l in range(2):
    p = f"l{l}."
    # context keys and values, as the ring should hold them
    kc = rope(rms((A(ctx) @ mat(p + "wk").T).reshape(N, KV, D), vec(p + "k_norm")), cpos)
    vc = (A(ctx) @ mat(p + "wv").T).reshape(N, KV, D)
    ring_k = T[p + "k_ring"][0].reshape(R, KV, D)[:N]
    worst = max(worst, np.abs(ring_k - kc).max() / (np.abs(kc).max() + 1e-9))
    if residual is None:
        residual = hidden
        x = rms(hidden, vec(p + "in_norm"))
    else:
        residual = hidden + residual
        x = rms(residual, vec(p + "in_norm"))
    abase = T[p + "aconv_base"][0].reshape(2, TAPS, H)
    ca = (A(x) @ mat(p + "aconv_proj").T).reshape(B, 2, TAPS, G)
    x = conv(x, ca[:, 0], abase[0])
    q = rope(rms((A(x) @ mat(p + "wq").T).reshape(B, NH, D), vec(p + "q_norm")), bpos)
    k = rope(rms((A(x) @ mat(p + "wk").T).reshape(B, KV, D), vec(p + "k_norm")), bpos)
    v = (A(x) @ mat(p + "wv").T).reshape(B, KV, D)
    K = np.concatenate([kc, k], 0)
    V = np.concatenate([vc, v], 0)
    o = np.zeros((B, NH, D))
    for h in range(NH):
        kv = h // (NH // KV)
        s = q[:, h] @ K[:, kv].T / np.sqrt(D)  # [B, N + B]
        for t in range(B):
            s[t, N + t + 1:] = -np.inf  # causal within the block
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o[:, h] = s @ V[:, kv]
    a = A(o.reshape(B, NH * D)) @ mat(p + "wo").T
    a = conv(a, ca[:, 1], abase[1])
    residual = a + residual
    x = rms(residual, vec(p + "post_norm"))
    mbase = T[p + "mconv_base"][0].reshape(2, TAPS, H)
    cm = (A(x) @ mat(p + "mconv_proj").T).reshape(B, 2, TAPS, G)
    x = conv(x, cm[:, 0], mbase[0])
    g = A(x) @ mat(p + "gate").T
    m = (g / (1 + np.exp(-g))) * (A(x) @ mat(p + "up").T)
    hidden = conv(A(m) @ mat(p + "down").T, cm[:, 1], mbase[1])
ref = rms(hidden + residual, vec("norm"))
got = T["out_hidden"][0].reshape(B, H)
err = np.abs(ref - got).max() / np.abs(ref).max()
print(f"context ring: worst relative error {worst:.2e}")
print(f"block hidden: relative error {err:.2e}")
sys.exit(0 if err < 5e-3 and worst < 5e-3 else 1)
