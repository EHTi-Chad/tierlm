# routing.py FILE [NE]: what a prompt's pieces pick. FILE: tierlm-logits' TIERLM_SHOW_ROUTING lines ("routing: e e .. | e e .. | ..", a line a token).
# For pieces of 256, 1024 and 4096 tokens: experts a layer picked at least once, how unevenly, how many are new against the piece before,
# and what share of the picked experts have at most c tokens (those a processor could work out where they lie, instead of a copy to the card).
import sys, collections
rows = []
for l in open(sys.argv[1], errors='replace'):
    if l.startswith('routing:'):
        rows.append([[int(x) for x in p.split()] for p in l[8:].split('|')])
NL = len(rows[0]); T = len(rows)
NE = int(sys.argv[2]) if len(sys.argv) > 2 else max(e for r in rows for p in r for e in p) + 1
lay = [l for l in range(NL) if any(e >= 0 for e in rows[0][l])]
print('%d tokens, %d layers (%d with experts), %d experts a layer, %d picks a token' % (T, NL, len(lay), NE, len(rows[0][lay[0]])))
tot = collections.Counter()
for r in rows:
    for l in lay:
        for e in r[l]:
            if e >= 0: tot[(l, e)] += 1
for n in (256, 1024, 4096):
    prev = None; D = []; new = []; few = {c: [] for c in (1, 2, 4, 8, 16, 32)}; fewp = {c: [] for c in few}; top = {h: [] for h in (64, 89, 128)}
    for p0 in range(0, T - n + 1, n):
        cur = {}
        for l in lay:
            c = collections.Counter(e for r in rows[p0:p0 + n] for e in r[l] if e >= 0)
            cur[l] = c
            D.append(len(c))
            pairs = sum(c.values())
            for k in few:
                few[k].append(sum(1 for v in c.values() if v <= k) / len(c)); fewp[k].append(sum(v for v in c.values() if v <= k) / pairs)
            for h in top: top[h].append(sum(sorted(c.values(), reverse=True)[:h]) / pairs)
            if prev: new.append(sum(1 for e in c if e not in prev[l]) / len(c))
        prev = cur
    m = lambda v: sum(v) / max(1, len(v))
    print('\npieces of %d tokens (%d pieces): experts picked a layer: mean %.1f of %d (least %d, most %d); not picked by the piece before: %.1f%%' % (n, T // n, m(D), NE, min(D), max(D), 100 * m(new)))
    print('  experts with at most c tokens, share of the picked experts (and of the pairs): ' + ', '.join('c=%d: %.0f%% (%.1f%%)' % (k, 100 * m(few[k]), 100 * m(fewp[k])) for k in few))
    print('  share of the pairs that go to a piece\'s own busiest h experts: ' + ', '.join('h=%d: %.0f%%' % (h, 100 * m(top[h])) for h in top))
# the whole prompt's busiest experts: how much of each piece's pairs would they serve (a fixed VRAM set chosen from the prompt itself)
for h in (64, 89, 128):
    best = {l: set(e for (ll, e), v in sorted(((k, v) for k, v in tot.items() if k[0] == l), key=lambda kv: -kv[1])[:h]) for l in lay}
    hit = sum(1 for r in rows for l in lay for e in r[l] if e in best[l]); allp = sum(tot.values())
    print('the whole prompt\'s %d busiest experts a layer serve %.0f%% of its pairs' % (h, 100 * hit / allp))
