"""Expert overlap over Y1's reply: how many routed experts neighbouring tokens share, per layer.

The numbers that decide whether a check window (the token and its guesses, read together) can share expert weight
reads (rebuild/kernels, measurement #2): if the tokens of a window pick mostly the same experts, a window of w tokens
reads far fewer than w times one token's experts.

Input: tierlm-logits's TIERLM_SHOW_ROUTING lines ("routing: e e e | e e e | ...", one a token, layers split by "|",
-1 where a layer has no experts) for the Y1 prompt followed by its reply, read in one call. Only the reply's tokens count.

Per layer (layers with experts only):
  shared     mean |E_t & E_t+1| / K          (K = experts a token; 1.0 = neighbours pick the same experts)
  union_w    mean |E_t | ... | E_t+w-1| for w = 2, 4, 8: distinct experts a window of w tokens reads
  ratio_w    union_w / (w K): the share of a window's expert reads that are distinct (1.0 = no sharing)
By hand on a saved run:  python overlap.py routing-lines.txt PROMPT_TOKENS
"""
import os
import sys

WINDOWS = (2, 4, 8)


def overlap(rows, skip=0):
    """rows: parse_routing() output; skip: the prompt's tokens (not counted)."""
    rows = rows[skip:]
    if len(rows) < 2:
        return {"ok": False, "why": "%d reply tokens with routing" % len(rows)}
    n_layers = len(rows[0])
    layers = []
    for l in range(n_layers):
        sets = [r[l] for r in rows if l < len(r)]
        if not sets or not any(sets):
            continue
        k = max(len(s) for s in sets)
        if k == 0:
            continue
        shared = [len(a & b) / k for a, b in zip(sets, sets[1:])]
        rec = {"layer": l, "k": k, "shared": sum(shared) / len(shared)}
        for w in WINDOWS:
            if len(sets) >= w:
                u = [len(frozenset().union(*sets[i:i + w])) for i in range(len(sets) - w + 1)]
                rec["union_%d" % w] = sum(u) / len(u)
                rec["ratio_%d" % w] = rec["union_%d" % w] / (w * k)
        layers.append(rec)
    if not layers:
        return {"ok": False, "why": "no layer with experts in the routing lines"}
    mean = lambda key: sum(r[key] for r in layers if key in r) / max(1, sum(1 for r in layers if key in r))
    summary = {"shared": mean("shared")}
    for w in WINDOWS:
        if any("union_%d" % w in r for r in layers):
            summary["union_%d" % w] = mean("union_%d" % w)
            summary["ratio_%d" % w] = mean("ratio_%d" % w)
    return {"ok": True, "tokens": len(rows), "layers": layers, "mean": summary, "k": max(r["k"] for r in layers)}


def table(res):
    if not res.get("ok"):
        return ["(no overlap: %s)" % res.get("why")]
    ws = [w for w in WINDOWS if "union_%d" % w in res["mean"]]
    L = ["| Layer | K | Shared with the next token | " + " | ".join("Distinct in %d tokens (share)" % w for w in ws) + " |",
         "|---|---|---|" + "---|" * len(ws)]
    for r in res["layers"] + [dict(res["mean"], layer="mean", k=res["k"])]:
        L.append("| %s | %d | %.2f | %s |" % (r["layer"], r["k"], r["shared"],
                                             " | ".join("%.1f (%.2f)" % (r["union_%d" % w], r["ratio_%d" % w]) if "union_%d" % w in r else "-" for w in ws)))
    return L


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tools import parse_routing
    with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
        rows = parse_routing(f.read().splitlines())
    print("\n".join(table(overlap(rows, int(sys.argv[2]) if len(sys.argv) > 2 else 0))))
