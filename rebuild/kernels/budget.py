#!/usr/bin/env python3
"""Qwen4-35B-A3B decode budget: bytes a token, memory floors, launch overhead, drafting maths.
CPU arithmetic only. Every constant says where it comes from: READ (a file or commit), DERIVED (worked out here)
or ASSUMED (a guess to be measured). Run: python3 budget.py"""
import math

# ---------------- geometry (READ: Basalt include/.../qwen4exp/shape.hpp kA3b; tierlm GETTING_STARTED; kbench shapes) ----
E, NL, HC, RANK = 2048, 40, 4, 256
N_ATT = NL // 4                 # every 4th layer is gated attention with QSA (READ: layout.hpp qsa_interval 4)
N_GDN = NL - N_ATT
S, HK, HV, KC = 128, 16, 32, 4  # DeltaNet head width, key heads, value heads, conv taps
CONV = 2 * S * HK + S * HV      # 8192 conv channels (q, k, v)
NH, NKV, HD = 16, 2, 256        # attention heads (q and gate: 2*16*256 = 8192 rows)
IQH, IQD, QSA_R, QSA_BUDGET = 4, 128, 4, 2048
NEXP, TOPK, F, FS = 256, 8, 512, 512
VOCAB = 248320
PLE_IN, PLE_KEY_OUT, PLE_VAL_OUT = 16 * 128, HC * E, E   # PLE on layer 1 only (READ: Basalt meta.hpp)

# ---------------- bytes a weight ----------------
B = dict(F32=4.0, BF16=2.0, F16=2.0, Q8_0=34/32, NVFP4=36/64, Q4_K=144/256, Q5_K=176/256, Q6_K=210/256, IQ4_XS=136/256)

def mats():
    """(name, layers it occurs in, weights, role) for every product a token reads."""
    m = []
    # hyper-connection mixers: 2 a layer, each down+inject [HC*E -> RANK+HC] and up [RANK -> HC*E]; one more at the end
    m.append(("hc mixer down+inject", 2 * NL + 1, HC * E * (RANK + HC), "hc"))
    m.append(("hc mixer up", 2 * NL + 1, RANK * HC * E, "hc"))
    m.append(("GDN qkv+z", N_GDN, E * (CONV + S * HV), "dense"))
    m.append(("GDN beta/alpha", N_GDN, E * 2 * HV, "dense"))
    m.append(("GDN out", N_GDN, S * HV * E, "dense"))
    m.append(("attn q+gate", N_ATT, E * 2 * NH * HD, "dense"))
    m.append(("attn k, v", N_ATT, E * 2 * NKV * HD, "dense"))
    m.append(("QSA indexer q, k", N_ATT, E * (IQH * IQD + IQD), "dense"))
    m.append(("attn out", N_ATT, NH * HD * E, "dense"))
    m.append(("router", NL, E * NEXP, "router"))
    m.append(("shared expert gate+up+down", NL, 3 * E * FS, "shared"))
    m.append(("routed experts gate+up (8)", NL, TOPK * 2 * E * F, "experts"))
    m.append(("routed experts down (8)", NL, TOPK * F * E, "experts"))
    m.append(("PLE key+value (layer 1)", 1, PLE_IN * (PLE_KEY_OUT + PLE_VAL_OUT), "dense"))
    m.append(("output head", 1, E * VOCAB, "head"))
    return m

# file (a): NVIDIA's NVFP4 GGUF as tierlm loads it (READ: ENGINE_PLAN, model.cpp bf16_q8): experts NVFP4, BF16 parts as Q8_0,
#           router F32 (ASSUMED: llama.cpp's converter keeps ffn_gate_inp F32)
NVFP4_FILE = dict(hc="Q8_0", dense="Q8_0", router="F32", shared="Q8_0", experts="NVFP4", head="Q8_0")
# file (b): Unsloth UD-Q4_K_XL. Experts ~5.3 bits a weight (READ: Basalt docs/precision/calibrated-nvfp4.md "Q4_K to Q6_K by
#           layer"). Dense, shared and head types ASSUMED (Q8_0 dense/shared, Q6_K head); check with tierlm-inspect.
UD_FILE = dict(hc="Q8_0", dense="Q8_0", router="F32", shared="Q8_0", experts=5.3 / 8, head="Q6_K")
UD_FILE_LO = dict(UD_FILE, dense="Q6_K", shared="Q6_K")   # the lower case if Unsloth's dense parts are Q6_K

def bpw(f, role):
    v = f[role]
    return v if isinstance(v, float) else B[v]

def state_bytes(ctx):
    """Non-weight bytes a token: DeltaNet memories (F32, read+write), conv states, KV and indexer reads, activations."""
    dn = N_GDN * HV * S * S * 4 * 2                   # 2.1 MB a layer each way
    conv = N_GDN * CONV * (KC - 1) * 4 * 2
    span = min(ctx, QSA_BUDGET + QSA_R)                 # QSA: past 2,048 cells only the selected blocks (+ own block)
    kv = N_ATT * span * NKV * HD * 2 * 2                # f16 K and V
    idx = N_ATT * (ctx // QSA_R) * IQD * 2 if ctx > QSA_BUDGET else 0   # block keys scored
    act = NL * 200e3                                    # ASSUMED: activations, q8 copies, partial sums (~200 KB a layer)
    return dict(deltanet=dn, conv=conv, kv=kv, indexer=idx, act=act)

def table(f, ctx=4096):
    rows, tot = [], 0.0
    for name, n, w, role in mats():
        b = n * w * bpw(f, role)
        rows.append((name, n, w, f[role] if not isinstance(f[role], float) else "%.2f bpw" % (f[role] * 8), b))
        tot += b
    st = state_bytes(ctx)
    for k, v in st.items():
        rows.append(("state: " + k, "", "", "", v))
        tot += v
    return rows, tot

CARDS = [  # name, peak GB/s (READ: vendor specs), practical GB/s (ASSUMED ~80-84%; 5090 from kbench 1.3-1.5 TB/s, READ)
    ("RTX 5090", 1792, 1500), ("RTX 5080", 960, 800), ("RTX 3070 Laptop", 448, 370),
    ("RTX 2070 Super", 448, 370), ("RX 9070 XT", 645, 520)]

# ---------------- launch overhead (DERIVED calibration) ----------------
# ggml-fork engine: ~660 launches a word (counted from tlm-engine.cu record()), 3.06-3.19 ms a word on Q4 (READ: commit
# 3b90cbb8). Bytes ~2.9-3.2 GB -> 1.9-2.1 ms at 1.5 TB/s, so ~1.0-1.2 ms is not bandwidth: ~1.6-1.9 us a launch.
T_LAUNCH_US = 1.8     # per dependent kernel boundary with graphs + PDL (sm_90+)
T_LAUNCH_US_NOPDL = 3.5   # ASSUMED: plain graph launches (sm_75-89, AMD)
HOST_MS = 0.12        # ASSUMED: per-word host work with token pick on the GPU (inputs, 8-byte readback, sampler bookkeeping)

def plain_ms(tot_bytes, bw_gbs, launches, t_launch_us=T_LAUNCH_US, eff=1.0):
    return tot_bytes / (bw_gbs * 1e9 * eff) * 1e3 + launches * t_launch_us * 1e-3 + HOST_MS

# ---------------- drafting ----------------
def union(k, reuse=0.0):
    """Expected distinct experts a layer over k tokens (random top-8 of 256; reuse = extra overlap between tokens)."""
    p = TOPK / NEXP
    r = NEXP * (1 - (1 - p) ** k)
    return TOPK + (r - TOPK) * (1 - reuse)

def accepted(alpha, k):
    """Tokens a check gives (the kept guesses plus the model's own), k-1 guesses each kept with chance alpha in a row."""
    return (1 - alpha ** k) / (1 - alpha)

def verify_ms(k, f, bw, launches, reuse=0.0, per_tok_ms=0.06, ctx=4096):
    rows, tot = table(f, ctx)
    exp_b = sum(r[4] for r in rows if r[0].startswith("routed"))
    other = tot - exp_b
    st = state_bytes(ctx)
    other_tok = st["kv"] + st["indexer"] + st["act"]     # read once per token in the window
    b = (other - other_tok) + other_tok * k + exp_b * union(k, reuse) / TOPK
    return b / (bw * 1e9) * 1e3 + launches * T_LAUNCH_US * 1e-3 + HOST_MS + per_tok_ms * (k - 1)

def dflash_ms(bw, full_head, f):
    w = 270e6 * 34 / 32                     # drafter's projections (DERIVED from dflash.h sizes: 5 layers, fc) as Q8_0
    head = E * (VOCAB if full_head else 24000 + 1024) * bpw(f, "head")
    return (w + head + 15e6) / (bw * 1e9) * 1e3 + 45 * T_LAUNCH_US * 1e-3 + 0.10   # 45 launches; selector walk 0.1 ms

def mtp_step_ms(bw, full_head, f):
    w = (29e6 + 8 * 3.15e6 + 3.15e6 + 0.5e6 + 4096 * 2048) * 34 / 32 + 2 * 4.3e6 * 34 / 32   # attn+8 experts+shared+router+eh_proj+hc
    head = E * (VOCAB if full_head else 24000 + 512) * bpw(f, "head")
    return (w + head) / (bw * 1e9) * 1e3 + 14 * T_LAUNCH_US * 1e-3 + 0.01

def main():
    print("== bytes a token at a 4,096-token context ==")
    for label, f in (("NVFP4 GGUF as loaded", NVFP4_FILE), ("UD-Q4_K_XL (dense Q8_0 assumed)", UD_FILE), ("UD-Q4_K_XL (dense Q6_K case)", UD_FILE_LO)):
        rows, tot = table(f)
        print("\n--", label)
        for r in rows:
            print("  %-30s %4s %12s %10s %9.1f MB" % (r[0], r[1], ("%.2fM" % (r[2] / 1e6)) if r[2] != "" else "", r[3], r[4] / 1e6))
        print("  %-30s %50.1f MB" % ("TOTAL", tot / 1e6))
        for name, peak, prac in CARDS:
            print("  floor %-16s peak %.2f ms (%4.0f tok/s)  practical %.2f ms (%4.0f tok/s)" %
                  (name, tot / (peak * 1e9) * 1e3, peak * 1e9 / tot, tot / (prac * 1e9) * 1e3, prac * 1e9 / tot))
    for ctx in (2048, 16384, 65536, 262144):
        st = state_bytes(ctx)
        print("ctx %6d: KV %.1f MB, indexer %.1f MB" % (ctx, st["kv"] / 1e6, st["indexer"] / 1e6))

    print("\n== plain decode on the 5090 (NVFP4 file, 1.5 TB/s) by launch count ==")
    _, tot = table(NVFP4_FILE)
    for n in (2500, 660, 300, 200, 160):
        ms = plain_ms(tot, 1500, n)
        print("  %5d launches: %.2f ms  %4.0f tok/s" % (n, ms, 1e3 / ms))

    print("\n== verify window cost (NVFP4 file, 5090, 200 launches) ==")
    for reuse in (0.0, 0.3):
        print("  expert reuse %.1f:" % reuse, " ".join("k=%d %.2fms(U=%.0f)" % (k, verify_ms(k, NVFP4_FILE, 1500, 200, reuse), union(k, reuse)) for k in (1, 2, 4, 6, 8, 12, 16)))
    print("  DFlash 2 block: full head %.2f ms, draft vocab %.2f ms" % (dflash_ms(1500, True, NVFP4_FILE), dflash_ms(1500, False, NVFP4_FILE)))
    print("  MTP guess: full head %.2f ms, draft vocab %.2f ms" % (mtp_step_ms(1500, True, NVFP4_FILE), mtp_step_ms(1500, False, NVFP4_FILE)))

    # Basalt calibration: structured output 1,080 tok/s at "over 7 tokens a window" (READ) -> window ~6.8 ms (DERIVED)
    print("\n== Basalt calibration (DERIVED) ==")
    for A in (7.0, 7.3, 7.6):
        print("  structured: %.1f tokens a window at 1080 tok/s -> %.2f ms a window" % (A, A / 1080 * 1e3))
    win = 7.3 / 1080 * 1e3
    for name, tps in (("code (Y1)", 580), ("conversation", 445), ("prose", 369)):
        A = tps * win / 1e3
        a = next(x / 1000 for x in range(1, 1000) if accepted(x / 1000, 8) >= A)
        print("  %-13s %4d tok/s -> %.2f tokens a window -> alpha %.3f (window 8)" % (name, tps, A, a))

    print("\n== Y1: tok/s by plain step, drafter, window, acceptance (5090, NVFP4 file) ==")
    for reuse in (0.0, 0.3):
        print("-- expert reuse %.1f" % reuse)
        for launches, label in ((660, "today's engine launches"), (200, "target launches"), (140, "Basalt-like")):
            for alpha in (0.75, 0.78, 0.82):
                best = []
                for drafter in ("dflash full", "dflash vocab", "mtp vocab"):
                    rates = []
                    for k in range(2, 17):
                        v = verify_ms(k, NVFP4_FILE, 1500, launches, reuse)
                        if drafter.startswith("dflash"):
                            if k > 8: continue
                            d = dflash_ms(1500, drafter.endswith("full"), NVFP4_FILE)
                            a = alpha
                        else:
                            d = (k - 1) * mtp_step_ms(1500, False, NVFP4_FILE)
                            a = alpha - 0.13      # ASSUMED: MTP keeps fewer guesses on code than DFlash 2
                        rates.append((accepted(a, k) / (v + d) * 1e3, k))
                    r, k = max(rates)
                    best.append("%s %4.0f (k=%d)" % (drafter, r, k))
                print("  %-24s alpha %.2f: %s" % (label, alpha, " | ".join(best)))

    print("\n== what 500 tok/s needs: tokens a check A >= 0.5 * (draft + verify ms) ==")
    for t1 in (4.26, 3.70, 3.19):
        # scale the verify model so that k=1 equals t1
        base = verify_ms(1, NVFP4_FILE, 1500, 200)
        for k in (5, 8):
            v = verify_ms(k, NVFP4_FILE, 1500, 200) + (t1 - base)
            for d, lab in ((dflash_ms(1500, True, NVFP4_FILE), "DFlash full head"), (dflash_ms(1500, False, NVFP4_FILE), "DFlash vocab")):
                need = 0.5 * (v + d)
                a = next((x / 1000 for x in range(1, 1000) if accepted(x / 1000, k) >= need), None)
                print("  plain %.2f ms, window %d (verify %.2f ms), %-16s (%.2f ms): A >= %.2f  (alpha >= %s)" %
                      (t1, k, v, lab, d, need, "%.3f" % a if a else "impossible"))

# ---------------- additive window model, calibrated on Basalt (DERIVED) ----------------
# window(k) = plain + delta(k) + draft. Basalt: structured 1,080 tok/s at ~7.3 tokens a window -> 6.76 ms; minus its plain
# step 3.19 ms (313 tok/s, READ) and a DFlash 2 pass with the draft vocabulary (~0.42 ms, modelled) leaves delta(8) ~3.15 ms.
# The bandwidth model gives delta(8) = 3.0 ms with 0.06 ms a token of extras; 0.081 ms a token makes it 3.15.
PER_TOK = 0.081

def delta(k, reuse=0.0, f=NVFP4_FILE):
    return verify_ms(k, f, 1500, 200, reuse, PER_TOK) - verify_ms(1, f, 1500, 200, reuse, PER_TOK)

def best_rate(t1, alpha, drafter, reuse=0.0, kmax=16):
    out = []
    for k in range(2, kmax + 1):
        if drafter == "dflash_full":   d, km = dflash_ms(1500, True, NVFP4_FILE), 8
        elif drafter == "dflash_vocab": d, km = dflash_ms(1500, False, NVFP4_FILE), 8
        elif drafter == "mtp_vocab":   d, km = (k - 1) * mtp_step_ms(1500, False, NVFP4_FILE), 16
        else:                          d, km = (k - 1) * mtp_step_ms(1500, True, NVFP4_FILE), 16
        if k > km: continue
        out.append((accepted(alpha, k) / (t1 + delta(k, reuse) + d) * 1e3, k))
    return max(out)

def main2():
    print("\n== additive model: delta(k) (NVFP4 file, 5090) ==")
    print("  " + " ".join("k=%d %.2f" % (k, delta(k)) for k in (2, 4, 5, 6, 8, 12, 16)) + "  (reuse 0)")
    print("  " + " ".join("k=%d %.2f" % (k, delta(k, 0.3)) for k in (2, 4, 5, 6, 8, 12, 16)) + "  (reuse 0.3)")
    # Basalt's MTP acceptance per kind, solved from its MTP tok/s with its plain 3.19 ms (DERIVED)
    print("\n== Basalt acceptance solved per kind (plain 3.19 ms, best window) ==")
    for kind, tps_mtp, tps_df in (("structured", 529, 1080), ("conversation", 392, 445), ("prose", 346, 369)):
        am = next(a / 1000 for a in range(300, 999) if best_rate(3.19, a / 1000, "mtp_vocab")[0] >= tps_mtp)
        ad = next(a / 1000 for a in range(300, 999) if best_rate(3.19, a / 1000, "dflash_vocab")[0] >= tps_df)
        print("  %-12s MTP %4d tok/s -> alpha %.3f   DFlash 2 %4d tok/s -> alpha %.3f" % (kind, tps_mtp, am, tps_df, ad))
    ad = next(a / 1000 for a in range(300, 999) if best_rate(3.19, a / 1000, "dflash_vocab")[0] >= 580)
    print("  code (Y1)    DFlash 2 580 tok/s -> alpha %.3f" % ad)
    print("\n== Y1 tok/s: plain step x drafter x acceptance (best window) ==")
    for t1 in (4.26, 3.70, 3.40, 3.19, 2.90):
        for alpha in (0.70, 0.75, 0.78, 0.82):
            cells = []
            for dr in ("dflash_full", "dflash_vocab", "mtp_full", "mtp_vocab"):
                r, k = best_rate(t1, alpha if dr.startswith("dflash") else alpha - 0.10, dr)
                cells.append("%s %4.0f(k%d)" % (dr, r, k))
            print("  plain %.2f ms (%3.0f tok/s) alpha %.2f: %s" % (t1, 1e3 / t1, alpha, "  ".join(cells)))
    print("\n== 500 tok/s: smallest DFlash acceptance needed, by plain step ==")
    for t1 in (4.26, 3.70, 3.40, 3.19, 2.90):
        for dr in ("dflash_full", "dflash_vocab"):
            a = next((x / 1000 for x in range(300, 999) if best_rate(t1, x / 1000, dr)[0] >= 500), None)
            r, k = best_rate(t1, a, dr)
            print("  plain %.2f ms %-13s alpha >= %.3f (window %d, %.2f tokens a check, check+draft %.2f ms)" %
                  (t1, dr, a, k, accepted(a, k), accepted(a, k) / r * 1e3))
    print("\n== today's checks (ggml graph): +1 ms to build and place, +2-3 ms logits to the CPU (READ: ENGINE_PLAN) ==")
    for extra in (0.0, 1.5, 3.0, 4.0):
        r = max((accepted(0.78, k) / (3.19 + delta(k) + dflash_ms(1500, True, NVFP4_FILE) + extra) * 1e3, k) for k in range(2, 9))
        print("  +%.1f ms a check: %4.0f tok/s (k=%d)" % (extra, r[0], r[1]))

if __name__ == "__main__":
    main()
    main2()
